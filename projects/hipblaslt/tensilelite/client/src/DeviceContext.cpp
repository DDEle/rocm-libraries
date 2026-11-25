// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "DeviceContext.hpp"
#include "ViewTransport.hpp"
#include "ViewVerify.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Utils.hpp>

#ifdef TENSILELITE_ENABLE_SDMA
#include "FusedA2ATopology.hpp"
#include "SdmaQueue.hpp"
#endif

#include <stdexcept>

namespace TensileLite
{
    namespace Client
    {
        namespace
        {
            // Counter regions at the head of the Synchronizer, each on a 64-byte line:
            //
            //   +0    cursors   MAX_RANKS * 2 * u64   SDMA cursor pair per queue
            //   +128  counter2  MAX_RANKS * u32       counter2[dst_rank]
            //   +192  counter3  1 * u32
            //   +256  counter1  W * tokenTiles * u32  counter1[dst_rank*tokenTiles + j]
            //
            // Twinned with FUSED_A2A_CURSOR_BYTES / FUSED_A2A_COUNTER*_OFFSET in
            // tensilelite/Components/Signature.py.
            constexpr size_t kCursorsPerQueue = 2;
            constexpr size_t kCursorBytes     = fusedA2AAlignLine(
                (size_t)FUSED_A2A_MAX_RANKS * kCursorsPerQueue * sizeof(uint64_t));
            constexpr size_t kCounter2Offset = kCursorBytes;
            constexpr size_t kCounter3Offset = fusedA2AAlignLine(
                kCounter2Offset + (size_t)FUSED_A2A_MAX_RANKS * sizeof(uint32_t));
            constexpr size_t kCounter1Offset
                = fusedA2AAlignLine(kCounter3Offset + sizeof(uint32_t));

            // FusedA2A: A2AGemm regions of the same block, each on a 64-byte line:
            //
            //   +0    cursors   as above
            //   +128  flag      tokenBlocks * (W-1) * S * u32  flag[b][queue]
            //   ...   tally     (tokenBlocks+1) * u32          block tallies, grid tally
            //   ...   counter   batches * u32                  counter[iB]
            //
            // Twinned with FUSED_A2A_A2AGEMM_FLAG_OFFSET in tensilelite/Components/Signature.py
            // and a2aFlagBlockBytes / a2aTallyBytes / a2aBatchSpan in KernelWriterAssembly.py.
            constexpr size_t kA2AGemmFlagOffset = kCursorBytes;

            size_t a2aGemmCounterBytes(ContractionProblemGemm const& gemm,
                                       ContractionSolution const&    solution,
                                       Hardware const&               hardware,
                                       size_t                        world)
            {
                auto const* amd = dynamic_cast<AMDGPU const*>(&hardware);
                if(amd == nullptr || amd->computeUnitCount == 0)
                    throw std::runtime_error("[fused-a2a] no CU count to size the counter.");
                if(gemm.transposeC01())
                    throw std::runtime_error("[fused-a2a] transposeC01 is not supported.");
                const size_t mt0           = solution.sizeMapping.macroTile.x;
                const size_t mt1           = solution.sizeMapping.macroTile.y;
                const size_t featureBlocks = (gemm.freeSizeA(0) + mt0 - 1) / mt0;
                const size_t tokenBlocks   = (gemm.freeSizeB(0) + mt1 - 1) / mt1;
                const size_t batches
                    = (tokenBlocks - 1) * featureBlocks / amd->computeUnitCount + 1;
                const size_t flagBytes
                    = fusedA2AAlignLine(tokenBlocks * (world - 1)
                                        * solution.sizeMapping.a2aSubRounds * sizeof(uint32_t));
                const size_t tallyBytes = fusedA2AAlignLine((tokenBlocks + 1) * sizeof(uint32_t));
                return kA2AGemmFlagOffset + flagBytes + tallyBytes + batches * sizeof(uint32_t);
            }

            constexpr int kA2AGemmPoisonByte = 0xC7;

#ifdef TENSILELITE_ENABLE_SDMA
            PciBusId pciBusIdOfDevice(int device)
            {
                char busId[64] = {};
                HIP_CHECK_EXC(hipDeviceGetPCIBusId(busId, sizeof(busId), device));
                PciBusId id;
                if(!parsePciBusId(busId, id))
                    throw std::runtime_error(concatenate("[fused-a2a] cannot parse PCI bus id '",
                                                         busId,
                                                         "' of HIP device ",
                                                         device));
                return id;
            }
#endif
        }

        size_t fusedA2AViewTailOffset(ContractionProblem const&  problem,
                                      ContractionSolution const& solution)
        {
            auto const&  gemm       = dynamic_cast<ContractionProblemGemm const&>(problem);
            const size_t mt1        = solution.sizeMapping.macroTile.y;
            const size_t tokenTiles = (gemm.freeSizeB(0) + mt1 - 1) / mt1;
            return fusedA2AViewBlockBytes(gemm.fusedA2A() == FusedA2A::GemmA2A ? tokenTiles : 0);
        }

        bool fusedA2AViewTransport(ContractionSolution const& solution)
        {
            return solution.sizeMapping.fusedA2ATransport == FUSED_A2A_TRANSPORT_VIEW;
        }

        DeviceContext::DeviceContext(int                     deviceId,
                                     bool                    useDefaultStream,
                                     size_t                  commFlagsBytes,
                                     std::vector<int> const& sdmaPeers,
                                     int                     sdmaRotate,
                                     bool                    fusedA2ADirect)
            : deviceId(deviceId)
            , adapter(std::make_shared<hip::SolutionAdapter>())
            , commFlagsBytes(commFlagsBytes)
        {
            try
            {
                if(!useDefaultStream)
                {
                    ScopedDevice guard(deviceId);
                    HIP_CHECK_EXC(hipStreamCreate(&stream));
                }
                if(commFlagsBytes != 0)
                {
                    ScopedDevice guard(deviceId);
                    // Fine-grained: written by remote peers, must bypass stale L2.
                    HIP_CHECK_EXC(hipExtMallocWithFlags(
                        &commFlags, commFlagsBytes, hipDeviceMallocFinegrained));
                    HIP_CHECK_EXC(hipMemset(commFlags, 0, commFlagsBytes));
                }
                if(!sdmaPeers.empty())
                {
#ifdef TENSILELITE_ENABLE_SDMA
                    ScopedDevice guard(deviceId);
                    for(int peer : sdmaPeers)
                    {
                        if(peer == deviceId)
                            continue;
                        hipError_t pe = hipDeviceEnablePeerAccess(peer, 0);
                        if(pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled)
                            HIP_CHECK_EXC(pe);
                    }
                    if(fusedA2ADirect)
                    {
                        std::vector<PciBusId> peerIds;
                        for(int peer : sdmaPeers)
                            peerIds.push_back(pciBusIdOfDevice(peer));
                        directMask = fusedA2ADirectMask(pciBusIdOfDevice(deviceId), peerIds);
                    }

                    const uint32_t node    = sdmaNodeIdForDevice(deviceId);
                    const size_t   engines = sdmaRecommendedEngineCount(deviceId, sdmaPeers);
                    const auto     plan = sdmaQueuePlan(sdmaPeers, deviceId, directMask, engines);
                    sdmaQueues.resize(sdmaPeers.size());
                    for(SdmaQueuePlan const& q : plan)
                    {
                        const uint32_t peerNode = sdmaNodeIdForDevice(sdmaPeers[q.peer]);
                        sdmaQueues[q.peer]      = std::make_shared<SdmaQueue>(
                            node, sdmaPlanEngine(node, peerNode, q, sdmaRotate));
                    }
#else
                    throw std::runtime_error(
                        "DeviceContext: SDMA queues requested, but this client was built without "
                        "TENSILELITE_ENABLE_SDMA.");
#endif
                }
            }
            catch(...)
            {
                release();
                throw;
            }
        }

        DeviceContext::~DeviceContext()
        {
            release();
        }

        void DeviceContext::release()
        {
            if(commFlags != nullptr)
                static_cast<void>(hipFree(commFlags));
            // View buffers that queues or the release may still access are not freed.
            if(viewDrainQueues(*this))
            {
                for(void* p : {viewBlock, viewStats, viewDelayScratch})
                    if(p != nullptr)
                        static_cast<void>(hipFree(p));
                if(viewReleaseHost != nullptr)
                    static_cast<void>(hipHostFree(viewReleaseHost));
                if(viewReleaseStream != nullptr)
                    static_cast<void>(hipStreamDestroy(viewReleaseStream));
            }
            for(void* p : {verifyBlock, golden.a.p, golden.b.p, golden.d.p, golden.recv.p})
                if(p != nullptr)
                    static_cast<void>(hipFree(p));
            if(stream != nullptr)
                static_cast<void>(hipStreamDestroy(stream));
        }

        void checkFusedA2ASolution(ContractionProblem const&  problem,
                                   ContractionSolution const& solution,
                                   Hardware const&            hardware,
                                   size_t                     world)
        {
            auto const* gemm = dynamic_cast<ContractionProblemGemm const*>(&problem);
            if(gemm == nullptr || gemm->fusedA2A() == FusedA2A::Disabled)
                return;
            const size_t macroTileN = solution.sizeMapping.macroTile.y;
            const size_t tokenTiles = (gemm->freeSizeB(0) + macroTileN - 1) / macroTileN;
            // View solutions keep no counters in the Synchronizer.
            const size_t counterBytes
                = fusedA2AViewTransport(solution) ? 0
                  : gemm->fusedA2A() == FusedA2A::GemmA2A
                      ? kCounter1Offset + world * tokenTiles * sizeof(uint32_t)
                      : a2aGemmCounterBytes(*gemm, solution, hardware, world);
            const size_t synchronizerBytes
                = gemm->tensors()[ContractionProblemGemm::TENSOR::Synchronizer]
                      .totalAllocatedBytes();
            if(counterBytes > synchronizerBytes)
                throw std::runtime_error(concatenate("[fused-a2a] the counter needs ",
                                                     counterBytes,
                                                     " bytes; the Synchronizer holds ",
                                                     synchronizerBytes,
                                                     "."));
            if(solution.requiredWorkspaceSize(*gemm, hardware) != 0)
                throw std::runtime_error(
                    "[fused-a2a] solutions that need a workspace are not supported.");
        }

        void resetCommBuffers(ContractionProblem const&                          problem,
                              ContractionSolution const&                         solution,
                              std::vector<std::shared_ptr<DeviceContext>> const& devices,
                              int                                                viewDebug,
                              VerifyLayout const*                                verify)
        {
            auto const* gemm = dynamic_cast<ContractionProblemGemm const*>(&problem);
            if(gemm == nullptr || gemm->fusedA2A() == FusedA2A::Disabled)
                return;
            const bool   gemmA2A = gemm->fusedA2A() == FusedA2A::GemmA2A;
            auto const&  tensors = gemm->tensors();
            const size_t bufBytes
                = tensors[ContractionProblemGemm::TENSOR::A2A_BUF].totalAllocatedBytes();
            const size_t synchronizerBytes
                = tensors[ContractionProblemGemm::TENSOR::Synchronizer].totalAllocatedBytes();
            const size_t viewTail
                = fusedA2AViewTransport(solution) ? fusedA2AViewTailOffset(problem, solution) : 0;
            const size_t viewBytes = viewTail != 0 ? viewTail + VIEW_TAIL_BYTES : 0;
            for(auto const& ctx : devices)
                if(!viewDrainQueues(*ctx))
                    throw std::runtime_error(
                        concatenate("[fused-a2a] SDMA queues of device ",
                                    ctx->deviceId,
                                    " did not drain after a FusedA2ATransport=View solution."));
            forEachDevice(devices, [&](DeviceContext& ctx) {
                HIP_CHECK_EXC(hipMemset(ctx.commFlags, 0, ctx.commFlagsBytes));
                if(viewBytes != 0)
                {
                    if(ctx.viewReleaseStream == nullptr)
                        HIP_CHECK_EXC(hipStreamCreateWithFlags(&ctx.viewReleaseStream,
                                                               hipStreamNonBlocking));
                    if(ctx.viewReleaseHost == nullptr)
                    {
                        HIP_CHECK_EXC(hipHostMalloc(&ctx.viewReleaseHost, VIEW_TAIL_RELEASE_BYTES));
                        viewFillReleaseSource(ctx.viewReleaseHost);
                    }
                    if((viewDebug & VIEW_DEBUG_DELAY_CHAIN) != 0 && ctx.viewDelayScratch == nullptr)
                        HIP_CHECK_EXC(hipMalloc(&ctx.viewDelayScratch, VIEW_DELAY_SCRATCH_BYTES));
                    if(ctx.viewBlockBytes < viewBytes)
                    {
                        if(ctx.viewBlock != nullptr)
                            HIP_CHECK_EXC(hipFree(ctx.viewBlock));
                        ctx.viewBlock      = nullptr;
                        ctx.viewBlockBytes = 0;
                        HIP_CHECK_EXC(hipExtMallocWithFlags(
                            &ctx.viewBlock, viewBytes, hipDeviceMallocFinegrained));
                        ctx.viewBlockBytes = viewBytes;
                    }
                    HIP_CHECK_EXC(hipMemset(ctx.viewBlock, 0, ctx.viewBlockBytes));
                    ctx.viewQueuesArmed = true;
                    ctx.viewTailOffset  = viewTail;
                    if((viewDebug & VIEW_DEBUG_TIMELINE) != 0)
                    {
                        if(ctx.viewStats == nullptr)
                            HIP_CHECK_EXC(hipExtMallocWithFlags(
                                &ctx.viewStats, VIEW_STATS_BYTES, hipDeviceMallocFinegrained));
                        HIP_CHECK_EXC(hipMemset(ctx.viewStats, 0, VIEW_STATS_BYTES));
                    }
                }
                for(auto const& slot : ctx.inputArr)
                {
                    auto const& inputs = dynamic_cast<ContractionInputs const&>(*slot);
                    HIP_CHECK_EXC(
                        hipMemset(inputs.a2aBuf, gemmA2A ? 0 : kA2AGemmPoisonByte, bufBytes));
                    HIP_CHECK_EXC(hipMemset(inputs.Synchronizer, 0, synchronizerBytes));
                }
                if(verify != nullptr)
                {
                    verifyGrowGoldens(
                        ctx.golden,
                        *verify,
                        [](void* p) { HIP_CHECK_EXC(hipFree(p)); },
                        [](size_t bytes) {
                            void* p = nullptr;
                            HIP_CHECK_EXC(hipMalloc(&p, bytes));
                            return p;
                        });
                    if(ctx.verifyBlock == nullptr)
                        HIP_CHECK_EXC(hipExtMallocWithFlags(
                            &ctx.verifyBlock, VERIFY_BLOCK_BYTES, hipDeviceMallocFinegrained));
                    verifyResetBlock(ctx.verifyBlock);
                }
            });
            if(viewBytes != 0)
                forEachDevice(devices,
                              [](DeviceContext&) { HIP_CHECK_EXC(hipDeviceSynchronize()); });
        }

        ProblemInputs const* rankInputs(ContractionInputs&                                 scratch,
                                        ContractionProblem const&                          problem,
                                        std::vector<std::shared_ptr<DeviceContext>> const& devices,
                                        size_t                                             rank,
                                        size_t                                             launch,
                                        bool viewTransport)
        {
            const size_t slot = launch % devices[rank]->inputArr.size();
            auto const*  gemm = dynamic_cast<ContractionProblemGemm const*>(&problem);
            if(gemm == nullptr || gemm->fusedA2A() == FusedA2A::Disabled)
                return devices[rank]->inputArr[slot].get();

            const FusedA2A mode    = gemm->fusedA2A();
            const size_t   world   = devices.size();
            const size_t   channel = launch % kCommChannels;

            scratch = dynamic_cast<ContractionInputs const&>(*devices[rank]->inputArr[slot]);
            scratch.fusedA2APeers = {};
#ifdef TENSILELITE_ENABLE_SDMA
            for(size_t j = 0; j < world; j++)
            {
                if(slot >= devices[j]->inputArr.size())
                    throw std::runtime_error(concatenate("[fused-a2a] device ",
                                                         j,
                                                         " has ",
                                                         devices[j]->inputArr.size(),
                                                         " rotating buffers; slot ",
                                                         slot,
                                                         " was requested."));
                auto const& peer
                    = dynamic_cast<ContractionInputs const&>(*devices[j]->inputArr[slot]);
                auto const& queue
                    = mode == FusedA2A::GemmA2A && ((devices[rank]->directMask >> j) & 1u)
                          ? nullptr
                          : devices[rank]->sdmaQueues[j];
                if(mode == FusedA2A::A2AGemm && j != rank && !queue)
                    throw std::runtime_error(concatenate(
                        "[fused-a2a] device ", rank, " has no SDMA queue to rank ", j, "."));
                const HsaQueueResource* q = queue ? &queue->queueResource() : nullptr;
                scratch.fusedA2APeers[j]
                    = {(char*)devices[j]->commFlags + channel * FUSED_A2A_FLAG_BLOCK_BYTES,
                       mode == FusedA2A::GemmA2A || j == rank ? peer.a2aBuf
                                                              : const_cast<void*>(peer.b),
                       queue ? queue->ringBase() : nullptr,
                       q ? (void*)q->Queue_read_ptr_aql : nullptr,
                       q ? (void*)q->Queue_write_ptr_aql : nullptr,
                       q ? (void*)q->Queue_DoorBell_aql : nullptr};
            }
#endif
            if(viewTransport && devices[rank]->viewBlock == nullptr)
                throw std::runtime_error(concatenate(
                    "[fused-a2a] no view block on device ", devices[rank]->deviceId, "."));
            scratch.fusedA2ACounter
                = viewTransport ? devices[rank]->viewBlock : scratch.Synchronizer;
            scratch.fusedA2AMyRank  = (uint32_t)rank;
            scratch.fusedA2ADrain   = FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND;
            return &scratch;
        }
    } // namespace Client
} // namespace TensileLite
