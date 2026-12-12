// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ClientProblemFactory.hpp"
#include "DeviceContext.hpp"
#include "FusedA2ARewrite.hpp"
#include "FusedA2ATopology.hpp"
#include "ReferenceValidator.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/FusedA2A.hpp>
#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/KernelArguments.hpp>
#include <Tensile/SolutionLibrary.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace TensileLite;

namespace
{
    ContractionProblemGemm fusedProblem(size_t           M,
                                        size_t           N,
                                        size_t           ldd,
                                        uint32_t         world,
                                        int64_t          extent,
                                        size_t           batch = 1,
                                        rocisa::DataType dType = rocisa::DataType::BFloat16)
    {
        constexpr size_t K = 2048;
        auto             p = ContractionProblemGemm::GEMM_Strides(true,
                                                      false,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      dType,
                                                      M,
                                                      N,
                                                      K,
                                                      batch,
                                                      K,
                                                      K * M,
                                                      K,
                                                      K * N,
                                                      ldd,
                                                      ldd * N,
                                                      ldd,
                                                      ldd * N,
                                                      0.0);
        p.setFusedA2A(FusedA2A::GemmA2A);
        p.setWorld(world);
        p.setFusedA2AExtent(extent);
        return p;
    }
}

TEST(FusedA2AProblem, ShapePredicate)
{
    Predicates::Contraction::GemmA2AShape mt256({256, 19, 14});
    EXPECT_TRUE(mt256(fusedProblem(3072, 512, 3072, 4, 2048)));
    EXPECT_TRUE(mt256(fusedProblem(3072, 512, 3072, 8, 2048)));
    // D is not 2 bytes
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 4, 2048, 1, rocisa::DataType::Float)));
    // AM % (MT0 * W) != 0
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 8, 3072)));
    // AM > M
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, 4096)));
    // M % MT0 != 0
    EXPECT_FALSE(mt256(fusedProblem(3000, 512, 3000, 2, 2048)));
    // ldd % 8 != 0
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3076, 2, 2048)));
    // (ldd >> 3) == 2^19
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, size_t(1) << 22, 2, 2048)));
    // (nShard >> 3) == 16352 and 16384
    EXPECT_TRUE(mt256(fusedProblem(261632, 16, 261632, 2, 261632)));
    EXPECT_FALSE(mt256(fusedProblem(262144, 16, 262144, 2, 262144)));
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, 0)));
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, -2048)));
    EXPECT_FALSE(mt256(fusedProblem(3072, 512, 3072, 2, 2048, 2)));

    auto plain
        = ContractionProblemGemm::GEMM(false, true, 3000, 500, 100, 3000, 500, 3000, 0.0, false, 1);
    EXPECT_TRUE(mt256(plain));
}

TEST(FusedA2AProblem, ShapePredicateGfx12FieldWidths)
{
    Predicates::Contraction::GemmA2AShape gfx9({256, 19, 14});
    Predicates::Contraction::GemmA2AShape gfx12({256, 16, 16});
    // (ldd >> 3) == 2^16 - 1 and 2^16
    EXPECT_TRUE(gfx12(fusedProblem(3072, 512, 524280, 2, 2048)));
    EXPECT_FALSE(gfx12(fusedProblem(3072, 512, size_t(1) << 19, 2, 2048)));
    EXPECT_TRUE(gfx9(fusedProblem(3072, 512, size_t(1) << 19, 2, 2048)));
    // (nShard >> 3) == 16384
    EXPECT_TRUE(gfx12(fusedProblem(262144, 16, 262144, 2, 262144)));
}

TEST(FusedA2AProblem, SegmentNeedsCuCount)
{
    KernelArguments args(false);
    EXPECT_THROW(appendFusedSegment(args, FusedA2APeerTable{}, nullptr, 0, 4, 0, 2048, 0),
                 std::runtime_error);
}

TEST(FusedA2AProblem, GemmTypeOnlyMatchesTheFusedMode)
{
    auto fused = fusedProblem(3072, 512, 3072, 2, 2048);
    auto plain = fused;
    plain.setFusedA2A(FusedA2A::Disabled);

    ContractionSolution solution;
    solution.problemType.transA      = fused.transA();
    solution.problemType.transB      = fused.transB();
    solution.problemType.aType       = fused.a().dataType();
    solution.problemType.bType       = fused.b().dataType();
    solution.problemType.cType       = fused.c().dataType();
    solution.problemType.dType       = fused.d().dataType();
    solution.problemType.computeType = fused.computeType();

    solution.problemType.fusedA2A = FusedA2A::GemmA2A;
    EXPECT_TRUE(isGemmTypeSame(solution, fused));
    EXPECT_FALSE(isGemmTypeSame(solution, plain));

    solution.problemType.fusedA2A = FusedA2A::Disabled;
    EXPECT_FALSE(isGemmTypeSame(solution, fused));
    EXPECT_TRUE(isGemmTypeSame(solution, plain));
}

TEST(FusedA2AProblem, SolveRejectsAMismatchedFusedMode)
{
    auto fused = fusedProblem(3072, 512, 3072, 2, 2048);
    auto plain = fused;
    plain.setFusedA2A(FusedA2A::Disabled);
    ContractionSolution solution;
    ContractionInputs   inputs;
    AMDGPU              gpu;

    solution.problemType.fusedA2A = FusedA2A::GemmA2A;
    EXPECT_THROW(solution.solve(plain, inputs, gpu), std::runtime_error);
    solution.problemType.fusedA2A = FusedA2A::Disabled;
    EXPECT_THROW(solution.solve(fused, inputs, gpu), std::runtime_error);
}

TEST(FusedA2AProblem, SolveRejectsAGGemmPointerArrayBatch)
{
    auto problem = fusedProblem(3072, 512, 3072, 1, 2048);
    problem.setFusedA2A(FusedA2A::AGGemm);
    problem.setBatchMode(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    ContractionSolution solution;
    ContractionInputs   inputs;
    AMDGPU              gpu;

    solution.problemType.fusedA2A = FusedA2A::AGGemm;
    try
    {
        solution.solve(problem, inputs, gpu);
        FAIL() << "solve did not throw";
    }
    catch(std::runtime_error const& e)
    {
        EXPECT_NE(std::string(e.what()).find("pointer-array"), std::string::npos) << e.what();
    }
}

TEST(FusedA2AProblem, CheckRejectsAGGemmWithoutBothDrainBits)
{
    auto problem = fusedProblem(3072, 512, 3072, 1, 2048);
    problem.setFusedA2A(FusedA2A::AGGemm);
    ContractionSolution solution;

    solution.problemType.fusedA2A = FusedA2A::AGGemm;
    for(uint32_t drain : {0u,
                          FUSED_A2A_DRAIN_RECV,
                          FUSED_A2A_DRAIN_SEND,
                          FUSED_A2A_DRAIN_DIRECT_READ,
                          FUSED_A2A_DRAIN_DIRECT_READ | FUSED_A2A_DRAIN_RECV,
                          FUSED_A2A_DRAIN_DIRECT_READ | FUSED_A2A_DRAIN_SEND})
    {
        ContractionInputs inputs;
        inputs.fusedA2ADrain = drain;
        try
        {
            solution.checkFusedA2A(problem, inputs);
            FAIL() << "no throw for drain " << drain;
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_NE(std::string(e.what()).find("drain"), std::string::npos) << e.what();
        }
    }
}

TEST(FusedA2AProblem, CheckRejectsAGGemmSourceWithoutQueueUnlessDirectRead)
{
    auto problem = fusedProblem(3072, 512, 3072, 2, 2048);
    problem.setFusedA2A(FusedA2A::AGGemm);
    ContractionSolution solution;
    solution.problemType.fusedA2A = FusedA2A::AGGemm;

    ContractionInputs inputs;
    for(auto& group : inputs.fusedA2APeers)
        group.fill(reinterpret_cast<void*>(0x1000));
    inputs.fusedA2AMyRank = 0;
    inputs.fusedA2ADrain  = FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND;
    inputs.fusedA2APeers[1][FUSED_A2A_SLOT_QUEUE_BUF] = nullptr;
    try
    {
        solution.checkFusedA2A(problem, inputs);
        FAIL() << "no throw";
    }
    catch(std::runtime_error const& e)
    {
        EXPECT_NE(std::string(e.what()).find("direct-read"), std::string::npos) << e.what();
    }
}

TEST(FusedA2AProblem, SolveStartsWithTheFusedA2AChecks)
{
    auto problem = fusedProblem(3072, 512, 3072, 1, 2048);
    problem.setFusedA2A(FusedA2A::AGGemm);
    ContractionSolution solution;
    AMDGPU              gpu;
    solution.problemType.fusedA2A = FusedA2A::AGGemm;
    ContractionInputs inputs;
    inputs.fusedA2ADrain = 0;
    EXPECT_THROW(solution.solve(problem, inputs, gpu), std::runtime_error);
}

namespace
{
    template <typename T>
    void setOption(Client::po::variables_map& args, std::string const& name, T value)
    {
        args[name].value() = std::move(value);
    }

    Client::po::variables_map factoryArgs(bool fused, size_t problemCount)
    {
        Client::po::variables_map args;
        setOption(args, "problem-identifier", std::string("Contraction_l_Alik_Bljk_Cijk_Dijk"));
        setOption(args,
                  "problem-size",
                  std::vector<std::vector<size_t>>(problemCount, {3072, 512, 1, 2048}));
        setOption(args, "strided-batched", true);
        setOption(args, "batch-mode", 0);
        setOption(args, "grouped-gemm", false);
        setOption(args, "sparse", 0);
        setOption(args, "high-precision-accumulate", false);
        setOption(args, "kernel-language", KernelLanguage::Any);
        setOption(args, "performance-metric", PerformanceMetric::DeviceEfficiency);
        setOption(args, "deterministic-mode", false);
        setOption(args, "c-equal-d", false);
        setOption(args, "type", rocisa::DataType::BFloat16);
        setOption(args, "mx-a-block", 0);
        setOption(args, "mx-b-block", 0);
        setOption(args, "mx-a-type", rocisa::DataType::E8);
        setOption(args, "mx-b-type", rocisa::DataType::E8);
        setOption(args, "fused-a2a", fused ? FusedA2A::GemmA2A : FusedA2A::Disabled);
        setOption(args, "metadata-layout", 0);
        setOption(args, "a-ops", TensorOps{});
        setOption(args, "b-ops", TensorOps{});
        setOption(args, "c-ops", TensorOps{});
        setOption(args, "d-ops", TensorOps{});
        setOption(args, "use-bias", 0);
        setOption(args, "bias-source", static_cast<int>(ContractionProblemGemm::TENSOR::D));
        setOption(args, "use-scaleAlphaVec", 0);
        return args;
    }

    ContractionProblemGemm const& gemmAt(Client::ClientProblemFactory const& factory, size_t i)
    {
        return *std::dynamic_pointer_cast<ContractionProblemGemm>(factory.problems().at(i));
    }
}

TEST(FusedA2AClientProblemFactory, PerProblemWorldAndExtent)
{
    auto args = factoryArgs(true, 2);
    setOption(args, "world", std::vector<int>{2, 4});
    setOption(args, "fused-a2a-extent", std::vector<int>{2048, 2048});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 2u);
    uint32_t const worlds[] = {2, 4};
    for(size_t i = 0; i < 2; i++)
    {
        auto const& p = gemmAt(factory, i);
        EXPECT_EQ(p.fusedA2A(), FusedA2A::GemmA2A);
        EXPECT_EQ(p.world(), worlds[i]);
        EXPECT_EQ(p.fusedA2AExtent(), 2048);
        size_t const nShard = 2048 / worlds[i];
        auto const&  recv   = p.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
        EXPECT_EQ(recv.sizes(), (std::vector<size_t>{nShard, 512, worlds[i]}));
        EXPECT_EQ(recv.strides(), (std::vector<size_t>{1, nShard, nShard * 512}));
    }
}

TEST(FusedA2AClientProblemFactory, InvalidWorldOrExtentThrows)
{
    struct Case
    {
        bool             fused;
        std::vector<int> worlds;
        std::vector<int> extents;
    };
    for(auto const& c : std::vector<Case>{{true, {2, 4}, {2048}},
                                          {true, {0}, {2048}},
                                          {true, {FUSED_A2A_MAX_RANKS + 1}, {2048}},
                                          {true, {2}, {0}},
                                          {true, {2}, {3073}},
                                          {true, {2}, {4096}},
                                          {false, {2}, {2048}},
                                          {false, {0}, {}},
                                          {false, {FUSED_A2A_MAX_RANKS + 1}, {}}})
    {
        auto args = factoryArgs(c.fused, c.worlds.size());
        setOption(args, "world", c.worlds);
        setOption(args, "fused-a2a-extent", c.extents);
        EXPECT_THROW(Client::ClientProblemFactory{args}, std::invalid_argument)
            << c.fused << " " << c.worlds.at(0) << " " << c.extents.size();
    }
}

TEST(FusedA2AClientProblemFactory, NonFusedKeepsDefaultWorld)
{
    Client::ClientProblemFactory factory(factoryArgs(false, 1));
    ASSERT_EQ(factory.problems().size(), 1u);
    EXPECT_EQ(gemmAt(factory, 0).world(), 1u);
}

TEST(FusedA2AClientProblemFactory, NonFusedAcceptsWorld)
{
    auto const plain = gemmAt(Client::ClientProblemFactory(factoryArgs(false, 1)), 0);
    auto       args  = factoryArgs(false, 1);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    auto const&                  p = gemmAt(factory, 0);
    EXPECT_EQ(p.world(), 2u);
    EXPECT_EQ(p.fusedA2A(), FusedA2A::Disabled);
    EXPECT_EQ(p.fusedA2AExtent(), plain.fusedA2AExtent());
    EXPECT_EQ(p.b().sizes(), plain.b().sizes());
}

namespace
{
    ContractionProblemGemm
        a2aGemmProblem(size_t K, uint32_t world, size_t ldb = 0, size_t batch = 1, size_t N = 2048)
    {
        constexpr size_t M = 3072;
        if(ldb == 0)
            ldb = K;
        auto p = ContractionProblemGemm::GEMM_Strides(true,
                                                      false,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      M,
                                                      N,
                                                      K,
                                                      batch,
                                                      K,
                                                      K * M,
                                                      ldb,
                                                      ldb * N,
                                                      M,
                                                      M * N,
                                                      M,
                                                      M * N,
                                                      0.0);
        p.setFusedA2A(FusedA2A::A2AGemm);
        p.setWorld(world);
        p.setFusedA2AExtent(K);
        return p;
    }
}

TEST(FusedA2AProblem, A2AGemmShapePredicate)
{
    Predicates::Contraction::A2AGemmShape du64(64);
    EXPECT_TRUE(du64(a2aGemmProblem(4096, 4)));
    // K / W % DU != 0
    EXPECT_FALSE(du64(a2aGemmProblem(4352, 8)));
    // K / W % (DU * SubRounds) != 0
    EXPECT_TRUE(du64(a2aGemmProblem(4352, 4)));
    EXPECT_FALSE(Predicates::Contraction::A2AGemmShape(128)(a2aGemmProblem(4352, 4)));
    // (K / W) * bpeB / 16 > 2^14
    EXPECT_TRUE(du64(a2aGemmProblem(524288, 4)));
    EXPECT_FALSE(du64(a2aGemmProblem(524544, 4)));
    // (K / W) * bpeB % 128 != 0
    Predicates::Contraction::A2AGemmShape du8(8);
    EXPECT_TRUE(du8(a2aGemmProblem(128, 2)));
    EXPECT_FALSE(du8(a2aGemmProblem(16, 2, 0, 1, 8)));
    // ldb != K
    EXPECT_FALSE(du64(a2aGemmProblem(4096, 4, 4096 + 64)));
    EXPECT_FALSE(du64(a2aGemmProblem(4096, 4, 0, 2)));
    EXPECT_FALSE(du64(a2aGemmProblem(4096, 0)));
    EXPECT_FALSE(du64(a2aGemmProblem(0, 4)));

    auto gsuc = a2aGemmProblem(4096, 4);
    gsuc.setParams().setGSUC(true);
    EXPECT_FALSE(du64(gsuc));

    auto pointerArray = a2aGemmProblem(4096, 4);
    pointerArray.setBatchMode(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    EXPECT_FALSE(du64(pointerArray));

    auto partialK = a2aGemmProblem(4096, 4);
    partialK.setFusedA2AExtent(2048);
    EXPECT_FALSE(du64(partialK));
}

TEST(FusedA2AProblem, DeviceUserArgsRejectA2AGemm)
{
    ContractionInputs inputs;
    inputs.alpha          = 1.0f;
    inputs.beta           = 0.0f;
    inputs.activationArgs = {0.0f, 0.0f};
    ContractionGroupedInputs grouped;
    grouped.grouped = {inputs};
    DeviceUserArguments<float> args{};
    auto                       p = a2aGemmProblem(4096, 2);
    p.setAlphaType(rocisa::DataType::Float);
    p.setBetaType(rocisa::DataType::Float);
    EXPECT_THROW(setDeviceUserArgs<float>({p}, grouped, &args), std::runtime_error);
}

// factoryArgs uses problem-size {3072, 512, 1, 2048}, so K is 2048.
TEST(FusedA2AClientProblemFactory, A2AGemmRejectsPartialExtentAndIndivisibleK)
{
    for(auto const& c : std::vector<std::pair<int, int>>{{2, 1024}, {2, 0}, {3, 2048}})
    {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::A2AGemm);
        setOption(args, "world", std::vector<int>{c.first});
        setOption(args, "fused-a2a-extent", std::vector<int>{c.second});
        EXPECT_THROW(Client::ClientProblemFactory{args}, std::invalid_argument)
            << c.first << " " << c.second;
    }
}

TEST(FusedA2AClientProblemFactory, A2AGemmExtentDefaultsToK)
{
    auto args = factoryArgs(true, 1);
    setOption(args, "fused-a2a", FusedA2A::A2AGemm);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 1u);
    auto const& p = gemmAt(factory, 0);
    EXPECT_EQ(p.fusedA2AExtent(), 2048);
    auto const& gathered = p.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
    EXPECT_EQ(gathered.sizes(), (std::vector<size_t>{2048, 512}));
    EXPECT_EQ(gathered.strides(), (std::vector<size_t>{1, 2048}));
}

TEST(FusedA2AClientProblemFactory, A2AGemmAcceptsKBeyondM)
{
    auto args = factoryArgs(true, 1);
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{1024, 512, 1, 2048}});
    setOption(args, "fused-a2a", FusedA2A::A2AGemm);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 1u);
    EXPECT_EQ(gemmAt(factory, 0).fusedA2AExtent(), 2048);
}

namespace
{
    void setCommWaitSolution(ContractionSolution& solution)
    {
        solution.problemType.fusedA2A  = FusedA2A::GemmA2A;
        solution.sizeMapping.macroTile = TensileLite::dim3(256, 128, 1);
    }

    ContractionInputs commWaitInputs(uint32_t rank, void* flag)
    {
        ContractionInputs inputs;
        inputs.fusedA2AMyRank = rank;
        for(size_t j = 0; j < FUSED_A2A_MAX_RANKS; j++)
            inputs.fusedA2APeers[j][FUSED_A2A_SLOT_FLAG_PTR] = reinterpret_cast<void*>(0x1000 * (j + 1));
        inputs.fusedA2APeers[rank][FUSED_A2A_SLOT_FLAG_PTR] = flag;
        return inputs;
    }

    template <typename T>
    T commWaitArg(KernelInvocation const& kernel, size_t offset)
    {
        T value;
        std::memcpy(&value, static_cast<uint8_t const*>(kernel.args.data()) + offset, sizeof(T));
        return value;
    }
}

TEST(FusedA2AProblem, CommWaitCallIsOneHelperWorkGroupWithTheLocalFlagBlockWorldAndSkip)
{
    void* flag     = reinterpret_cast<void*>(0xABC000);
    ContractionSolution solution;
    setCommWaitSolution(solution);
    auto inputs = commWaitInputs(1, flag);

    auto kernel = solution.generateCommWaitCall(fusedProblem(3072, 512, 3072, 4, 2048), inputs);
    ASSERT_EQ(kernel.args.size(), 16u);
    EXPECT_EQ(commWaitArg<void*>(kernel, 0), flag);
    EXPECT_EQ(commWaitArg<uint32_t>(kernel, 8), 4u);
    EXPECT_EQ(commWaitArg<uint32_t>(kernel, 12), 0u);
    EXPECT_TRUE(kernel.isHelperKernel);
    EXPECT_EQ(kernel.kernelName, FUSED_A2A_COMM_WAIT_KERNEL);
    EXPECT_EQ(kernel.workGroupSize, TensileLite::dim3(FUSED_A2A_MAX_RANKS, 1, 1));
    EXPECT_EQ(kernel.numWorkGroups, TensileLite::dim3(1, 1, 1));
    EXPECT_EQ(kernel.numWorkItems, TensileLite::dim3(FUSED_A2A_MAX_RANKS, 1, 1));
    EXPECT_EQ(kernel.clusterDim, TensileLite::dim3(1, 1, 1));
}

// factoryArgs uses problem-size {3072, 512, 1, 2048}, so M is 3072 and N is 512.
TEST(FusedA2AClientProblemFactory, GemmRSExtentIsMAndNDividesByWorld)
{
    for(auto const& c : std::vector<std::pair<int, int>>{{2, 2048}, {2, 4096}, {3, 3072}})
    {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::GemmRS);
        setOption(args, "world", std::vector<int>{c.first});
        setOption(args, "fused-a2a-extent", std::vector<int>{c.second});
        EXPECT_THROW(Client::ClientProblemFactory{args}, std::invalid_argument)
            << c.first << " " << c.second;
    }
    auto args = factoryArgs(true, 1);
    setOption(args, "fused-a2a", FusedA2A::GemmRS);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 1u);
    EXPECT_EQ(gemmAt(factory, 0).fusedA2AExtent(), 3072);
}

// factoryArgs uses problem-size {3072, 512, 1, 2048}, so N is 512 and K is 2048.
TEST(FusedA2AClientProblemFactory, AGGemmRejectsExtentOtherThanNAndIndivisibleN)
{
    for(auto const& c : std::vector<std::pair<int, int>>{{2, 2048}, {2, 0}, {2, 1024}, {3, 512}})
    {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::AGGemm);
        setOption(args, "world", std::vector<int>{c.first});
        setOption(args, "fused-a2a-extent", std::vector<int>{c.second});
        EXPECT_THROW(Client::ClientProblemFactory{args}, std::invalid_argument)
            << c.first << " " << c.second;
    }
}

TEST(FusedA2AClientProblemFactory, AGGemmExtentDefaultsToN)
{
    auto args = factoryArgs(true, 1);
    setOption(args, "fused-a2a", FusedA2A::AGGemm);
    setOption(args, "world", std::vector<int>{2});
    Client::ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 1u);
    EXPECT_EQ(gemmAt(factory, 0).fusedA2AExtent(), 512);
}

TEST(FusedA2AClientProblemFactory, AGGemmBHoldsOwnTokensAndGatherBufferAllOfThem)
{
    Client::ClientProblemFactory plain(factoryArgs(false, 1));
    auto const                   fullB = gemmAt(plain, 0).b().sizes();
    for(int world : {1, 4})
    {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::AGGemm);
        setOption(args, "world", std::vector<int>{world});
        Client::ClientProblemFactory factory(args);
        auto const&                  p = gemmAt(factory, 0);

        auto expectB = fullB;
        for(auto& size : expectB)
            if(size == 512)
                size = 512 / world;
        EXPECT_EQ(p.b().sizes(), expectB) << world;

        size_t const segN = 512 / world;
        auto const&  g    = p.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
        EXPECT_EQ(g.dataType(), p.b().dataType());
        EXPECT_EQ(g.sizes(), (std::vector<size_t>{2048, segN, size_t(world)})) << world;
        EXPECT_EQ(g.strides(), (std::vector<size_t>{1, 2048, 2048 * segN})) << world;
    }
}

TEST(FusedA2AClientProblemFactory, AGGemmSolutionCheckAcceptsAnyRank)
{
    for(int world : {1, 2, 4})
    {
        SCOPED_TRACE(world);
        ContractionSolution solution;
        solution.sizeMapping.macroTile.y = 128;
        AMDGPU gpu;
        auto   args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::AGGemm);
        setOption(args, "world", std::vector<int>{world});
        Client::ClientProblemFactory factory(args);
        EXPECT_NO_THROW(Client::checkFusedA2ASolution(
            *factory.problems().at(0), solution, gpu, static_cast<size_t>(world)));
    }
}

TEST(FusedA2AClientProblemFactory, AGGemmKeepsPaddedBStrides)
{
    auto args = factoryArgs(true, 1);
    setOption(args, "fused-a2a", FusedA2A::AGGemm);
    setOption(args, "world", std::vector<int>{4});
    setOption(args, "b-strides", std::vector<std::vector<size_t>>{{1, 4096, 4096 * 512}});
    Client::ClientProblemFactory factory(args);
    auto const&                  b = gemmAt(factory, 0).b();
    EXPECT_EQ(b.sizes(), (std::vector<size_t>{2048, 128, 1}));
    EXPECT_EQ(b.strides(), (std::vector<size_t>{1, 4096, 4096 * 512}));
}

namespace
{
    using Predicates::Contraction::GemmRSShape;

    ContractionProblemGemm rsProblem(size_t           M,
                                     size_t           N,
                                     uint32_t         world,
                                     size_t           ldd   = 0,
                                     size_t           batch = 1,
                                     rocisa::DataType dType = rocisa::DataType::BFloat16)
    {
        auto p = fusedProblem(M, N, ldd ? ldd : M, world, M, batch, dType);
        p.setFusedA2A(FusedA2A::GemmRS);
        return p;
    }
}

TEST(GemmRSShape, Conditions)
{
    // {MT0, MT1, Cs, Ck, pitch bits, rect_x bits}; W * MT1 * Ck = 2048 and MT0 * Cs = 512 at W = 4.
    std::array<int64_t, 6> const rs256{256, 256, 2, 2, 16, 16};
    struct Case
    {
        std::array<int64_t, 6> shape;
        ContractionProblemGemm problem;
        bool                   admitted;
        char const*            what;
    };
    std::vector<Case> const cases{
        {rs256, rsProblem(8192, 16384, 4), true, "TP4 O"},
        {rs256, rsProblem(8192, 2048, 0), false, "world 0"},
        {rs256, rsProblem(8192, 16384, 4, 0, 2), false, "batch 2"},
        {rs256, rsProblem(8192, 16384, 4, 0, 1, rocisa::DataType::Float), false, "4-byte D"},
        {rs256, rsProblem(8192, 3 * 2048 + 1024, 4), false, "N not in world bands"},
        {rs256, rsProblem(8192 + 256, 16384, 4), false, "M not in cluster tiles"},
        {rs256, rsProblem(8192, 16384, 4, 8192 + 8), false, "ldd != M"},
        {{1, 256, 1, 2, 16, 16}, rsProblem(8196, 16384, 4), false, "M % 8"},
        {{8, 256, 1, 2, 10, 16}, rsProblem(8192, 16384, 4), false, "pitch field"},
        {{8, 256, 1, 2, 16, 10}, rsProblem(8192, 16384, 4), false, "rect_x field"},
        {rs256, rsProblem(524288, 2048, 4), false, "gfx1250 field width"},
        {rs256, rsProblem(8192, 0, 4), false, "no band"},
        {rs256, rsProblem(8192, 32 * 2048, 4), true, "32 bands"},
        {rs256, rsProblem(8192, 33 * 2048, 4), false, "33 bands"},
    };
    for(auto const& c : cases)
        EXPECT_EQ(GemmRSShape(c.shape)(c.problem), c.admitted) << c.what;

    auto gemmA2A = rsProblem(8192, 3 * 2048 + 1024, 4);
    gemmA2A.setFusedA2A(FusedA2A::GemmA2A);
    EXPECT_TRUE(GemmRSShape(rs256)(gemmA2A));
}

TEST(GemmRSShape, RuntimeWgmOverrideThrows)
{
    ContractionSolution solution;
    solution.internalArgsSupport.version  = 3;
    solution.internalArgsSupport.wgm      = false;
    solution.internalArgsSupport.staggerU = false;
    auto problem = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 1.0, false, 1);
    auto pack    = [&](int32_t autoWGM, size_t autoWGMXCC) {
        uint32_t arg0 = 0, arg1 = 0;
        solution.calculateInternalArgs<false>(
            arg0, arg1, nullptr, problem.getParams(), autoWGM, autoWGMXCC, 0, 0, 0, 0, 0, 1, {});
    };
    solution.problemType.fusedA2A = FusedA2A::GemmRS;
    EXPECT_NO_THROW(pack(1, 1));
    EXPECT_THROW(pack(6, 1), std::runtime_error);
    EXPECT_THROW(pack(1, 8), std::runtime_error);
    problem.setParams().setWgm(4);
    EXPECT_THROW(pack(1, 1), std::runtime_error);
    solution.problemType.fusedA2A = FusedA2A::GemmA2A;
    EXPECT_NO_THROW(pack(1, 1));
}

namespace
{
    using Predicates::Contraction::AGGemmShape;

    ContractionProblemGemm agProblem(size_t M, size_t N, uint32_t world, size_t batch = 1)
    {
        auto p = fusedProblem(M, N, M, world, N, batch);
        p.setFusedA2A(FusedA2A::AGGemm);
        return p;
    }

    ContractionProblemGemm agWithB(std::initializer_list<size_t> sizes,
                                   std::initializer_list<size_t> strides)
    {
        auto p = agProblem(4608, 16384, 4);
        p.resetTensor(ContractionProblemGemm::TENSOR::B, rocisa::DataType::BFloat16, sizes, strides);
        return p;
    }

    ContractionProblemGemm agWithExtent(int64_t extent)
    {
        auto p = agProblem(4608, 16384, 4);
        p.setFusedA2AExtent(extent);
        return p;
    }
}

TEST(AGGemmShape, Conditions)
{
    // {MT0, MT1, Cs, Ck, pitch bits, rect_x bits}; W * MT1 * Ck = 2048 and MT0 * Cs = 512 at W = 4.
    std::array<int64_t, 6> const ag256{256, 256, 2, 2, 16, 16};
    struct Case
    {
        std::array<int64_t, 6> shape;
        ContractionProblemGemm problem;
        bool                   admitted;
        char const*            what;
    };
    std::vector<Case> const cases{
        {ag256, agProblem(4608, 16384, 4), true, "TP4 QKV"},
        {ag256, agProblem(4608, 16384, 2), true, "W = 2"},
        {ag256, agProblem(4608, 16384, 1), true, "W = 1"},
        {ag256, agProblem(4608, 2048, 0), false, "world 0"},
        {ag256, agProblem(4608, 16384, 4, 2), false, "batch 2"},
        {ag256, agProblem(4608, 3 * 2048 + 1024, 4), false, "N not in world bands"},
        {{256, 256, 2, 1, 16, 16}, agProblem(4608, 3 * 2048 + 1024, 4), true, "Ck 1"},
        {ag256, agProblem(4608 + 256, 16384, 4), false, "M not in cluster tiles"},
        {{256, 256, 1, 2, 16, 16}, agProblem(4608 + 256, 16384, 4), true, "Cs 1"},
        {{288, 256, 1, 2, 16, 16}, agProblem(4608, 16384, 4), true, "MT0 288, Cs 1, M 4608"},
        {{288, 256, 2, 2, 16, 16}, agProblem(4608, 16384, 4), true, "MT0 288, Cs 2, M 4608"},
        {{288, 256, 4, 2, 16, 16}, agProblem(4608, 16384, 4), true, "MT0 288, Cs 4, M 4608"},
        {{288, 256, 1, 2, 16, 16}, agProblem(3072, 16384, 4), false, "MT0 288, Cs 1, M 3072"},
        {{288, 256, 2, 2, 16, 16}, agProblem(3072, 16384, 4), false, "MT0 288, Cs 2, M 3072"},
        {{288, 256, 4, 2, 16, 16}, agProblem(3072, 16384, 4), false, "MT0 288, Cs 4, M 3072"},
        {{288, 256, 1, 2, 16, 16}, agProblem(864, 16384, 4), true, "MT0 288, Cs 1, M 864"},
        {{288, 256, 2, 2, 16, 16}, agProblem(864, 16384, 4), false, "MT0 288, Cs 2, M 864"},
        {{288, 256, 4, 2, 16, 16}, agProblem(864, 16384, 4), false, "MT0 288, Cs 4, M 864"},
        {{256, 256, 4, 2, 16, 16}, agProblem(4608, 16384, 4), false, "MT0 256, Cs 4, M 4608"},
        {ag256, agProblem(4608, 0, 4), false, "no band"},
        {ag256, agProblem(4608, 32 * 2048, 4), true, "32 bands"},
        {ag256, agProblem(4608, 33 * 2048, 4), false, "33 bands"},
        {ag256, agWithExtent(4608), false, "extent != N"},
        {ag256, agWithB({2048, 16384, 1}, {1, 2056, 2056 * 16384}), false, "ldb != K"},
        {ag256, agWithB({2048, 16384, 1}, {2, 2048, 2048 * 16384}), false, "B strided along K"},
        {ag256, agWithB({2052, 16384, 1}, {1, 2052, 2052 * 16384}), false, "K * 2 % 16"},
        {{256, 256, 2, 2, 9, 16}, agProblem(4608, 16384, 4), true, "pitch 9 bits"},
        {{256, 256, 2, 2, 8, 16}, agProblem(4608, 16384, 4), false, "pitch 8 bits"},
        {{256, 256, 2, 2, 16, 9}, agProblem(4608, 16384, 4), true, "rect_x 9 bits"},
        {{256, 256, 2, 2, 16, 8}, agProblem(4608, 16384, 4), false, "rect_x 8 bits"},
        {{256, 32768, 1, 2, 16, 16}, agProblem(4608, 2 * 65536, 2), true, "band rows 2^16"},
        {{256, 65536, 1, 2, 16, 16}, agProblem(4608, 2 * 131072, 2), false, "band rows 2^17"},
    };
    for(auto const& c : cases)
        EXPECT_EQ(AGGemmShape(c.shape)(c.problem), c.admitted) << c.what;

    auto indivisible = agProblem(8192, 3 * 1024, 4);
    for(auto mode : {FusedA2A::GemmRS, FusedA2A::Disabled})
    {
        indivisible.setFusedA2A(mode);
        EXPECT_TRUE(AGGemmShape(ag256)(indivisible)) << ToString(mode);
    }
}

TEST(AGGemmShape, SetA2ABufGathersBsSegmentsInBsType)
{
    for(uint32_t world : {1u, 2u, 4u})
    {
        auto         p    = agProblem(3072, 512, world);
        size_t const segN = 512 / world;
        p.setA2ABuf();
        auto const& gathered = p.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
        EXPECT_EQ(gathered.dataType(), p.b().dataType());
        EXPECT_EQ(gathered.sizes(), (std::vector<size_t>{2048, segN, world})) << world;
        EXPECT_EQ(gathered.strides(), (std::vector<size_t>{1, 2048, 2048 * segN})) << world;
    }
}

namespace
{
    constexpr size_t agK = 2048;
    constexpr size_t agN = 12;

    ContractionProblemGemm agOwnBProblem(uint32_t world)
    {
        auto p = agProblem(64, agN, world);
        p.setAGGemmOwnB();
        p.setA2ABuf();
        return p;
    }

    std::vector<std::vector<uint16_t>> agShardData(ContractionProblemGemm const& p, size_t world)
    {
        std::vector<std::vector<uint16_t>> shards(
            world, std::vector<uint16_t>(p.b().totalAllocatedElements()));
        for(size_t r = 0; r < world; r++)
            for(size_t i = 0; i < shards[r].size(); i++)
                shards[r][i] = uint16_t(r * 4099 + i * 7);
        return shards;
    }

    std::vector<void const*> pointersTo(std::vector<std::vector<uint16_t>> const& shards)
    {
        std::vector<void const*> ptrs;
        for(auto const& shard : shards)
            ptrs.push_back(shard.data());
        return ptrs;
    }
}

TEST(AGGemmReference, FullBConcatenatesTheRanksShardsAlongN)
{
    for(uint32_t world : {2u, 4u})
    {
        SCOPED_TRACE(world);
        auto const         p        = agOwnBProblem(world);
        auto const         shards   = agShardData(p, world);
        size_t const       segBytes = agK * (agN / world) * sizeof(uint16_t);
        std::vector<uint8_t> full;
        Client::agGemmFullB(p, pointersTo(shards), full);
        ASSERT_EQ(full.size(), agK * agN * sizeof(uint16_t));
        for(size_t s = 0; s < world; s++)
            EXPECT_EQ(std::memcmp(full.data() + s * segBytes, shards[s].data(), segBytes), 0) << s;

        std::vector<std::vector<uint8_t>> recvs;
        Client::agGemmReferences(p, pointersTo(shards), recvs);
        ASSERT_EQ(recvs.size(), world);
        std::vector<uint8_t> zeros(segBytes);
        for(size_t d = 0; d < world; d++)
        {
            ASSERT_EQ(recvs[d].size(), world * segBytes) << d;
            for(size_t s = 0; s < world; s++)
                EXPECT_EQ(std::memcmp(recvs[d].data() + s * segBytes,
                                      s == d ? static_cast<void const*>(zeros.data())
                                             : static_cast<void const*>(shards[s].data()),
                                      segBytes),
                          0)
                    << d << " " << s;
        }
    }
}

TEST(AGGemmReference, RejectsNonBf16NonPackedAndIdenticalShards)
{
    constexpr uint32_t world = 2;
    size_t const       segN  = agN / world;
    auto const         good  = agOwnBProblem(world);
    auto const         data  = agShardData(good, world);
    std::vector<uint8_t> full;
    std::vector<std::vector<uint8_t>> recvs;
    EXPECT_NO_THROW(Client::agGemmFullB(good, pointersTo(data), full));

    auto notBf16 = good;
    notBf16.resetTensor(ContractionProblemGemm::TENSOR::B,
                        rocisa::DataType::Half,
                        {agK, segN, 1},
                        {1, agK, agK * segN});
    EXPECT_THROW(Client::agGemmFullB(notBf16, pointersTo(data), full), std::runtime_error);
    EXPECT_THROW(Client::agGemmReferences(notBf16, pointersTo(data), recvs), std::runtime_error);

    auto padded = good;
    padded.resetTensor(ContractionProblemGemm::TENSOR::B,
                       rocisa::DataType::BFloat16,
                       {agK, segN, 1},
                       {1, agK + 8, (agK + 8) * segN});
    EXPECT_THROW(Client::agGemmFullB(padded, pointersTo(data), full), std::runtime_error);
    EXPECT_THROW(Client::agGemmReferences(padded, pointersTo(data), recvs), std::runtime_error);

    EXPECT_NO_THROW(Client::agGemmRequireDistinctShards(good, pointersTo(data)));
    std::vector<std::vector<uint16_t>> same{data[0], data[0]};
    EXPECT_THROW(Client::agGemmRequireDistinctShards(good, pointersTo(same)), std::runtime_error);
    std::vector<std::vector<uint16_t>> lateDiff{data[0], data[0]};
    lateDiff[1].back() ^= 1;
    EXPECT_NO_THROW(Client::agGemmRequireDistinctShards(good, pointersTo(lateDiff)));

    std::vector<std::vector<uint16_t>> one{data[0]};
    EXPECT_THROW(Client::agGemmFullB(good, pointersTo(one), full), std::runtime_error);
}

namespace
{
    std::vector<std::vector<uint16_t>> rewrittenShards(ContractionProblemGemm const& p,
                                                       size_t                        world,
                                                       size_t                        round,
                                                       int                           shift)
    {
        std::vector<std::vector<uint16_t>> shards(
            world, std::vector<uint16_t>(p.b().totalAllocatedElements()));
        for(size_t r = 0; r < world; r++)
            Client::rewriteFillShard(
                11, round, r, shift, shards[r].data(), shards[r].size());
        return shards;
    }

    size_t sameLines(std::vector<uint8_t> const& a, std::vector<uint8_t> const& b)
    {
        EXPECT_EQ(a.size(), b.size());
        size_t same = 0;
        for(size_t i = 0; i + 64 <= std::min(a.size(), b.size()); i += 64)
            same += std::memcmp(&a[i], &b[i], 64) == 0;
        return same;
    }
}

TEST(AGGemmReference, RewriteRoundsMoveEveryLineOfTheGatheredBAndTheGatherBuffers)
{
    for(uint32_t world : {2u, 4u})
    {
        SCOPED_TRACE(world);
        auto const p = agOwnBProblem(world);
        std::vector<std::vector<uint8_t>> fulls(3), recvs[3];
        for(size_t round = 1; round <= 2; round++)
        {
            auto const shards = rewrittenShards(p, world, round, 0);
            Client::agGemmFullB(p, pointersTo(shards), fulls[round]);
            Client::agGemmReferences(p, pointersTo(shards), recvs[round]);
        }
        EXPECT_EQ(sameLines(fulls[1], fulls[2]), 0u);
        for(size_t d = 0; d < world; d++)
            for(size_t s = 0; s < world; s++)
            {
                const size_t seg = fulls[1].size() / world;
                std::vector<uint8_t> a(recvs[1][d].begin() + s * seg,
                                       recvs[1][d].begin() + (s + 1) * seg);
                std::vector<uint8_t> b(recvs[2][d].begin() + s * seg,
                                       recvs[2][d].begin() + (s + 1) * seg);
                EXPECT_EQ(sameLines(a, b), s == d ? seg / 64 : 0u) << d << " " << s;
            }
    }
}

TEST(AGGemmReference, ScaledShardsGiveTheGatherBuffersOfTheSlotAndNoOtherSlot)
{
    constexpr uint32_t world = 4;
    auto const         p     = agOwnBProblem(world);
    std::vector<uint32_t> unwritten = {0x2, 0x1, 0x8, 0x4};
    auto const            base      = rewrittenShards(p, world, 3, 0);
    for(size_t slot = 0; slot < 4; slot++)
    {
        const int shift  = Client::rewriteSlotShift(slot);
        std::vector<std::vector<uint8_t>> baseBytes;
        for(auto const& shard : base)
        {
            baseBytes.emplace_back(shard.size() * 2);
            std::memcpy(baseBytes.back().data(), shard.data(), baseBytes.back().size());
        }
        std::vector<std::vector<uint8_t>> fromScaled, fromSlot;
        Client::agGemmScaledReferences(p, baseBytes, shift, fromScaled, unwritten);
        Client::agGemmReferences(
            p, pointersTo(rewrittenShards(p, world, 3, shift)), fromSlot, unwritten);
        EXPECT_EQ(fromScaled, fromSlot) << slot;

        for(size_t other = 0; other < 4; other++)
        {
            if(other == slot)
                continue;
            std::vector<std::vector<uint8_t>> wrong;
            Client::agGemmReferences(
                p,
                pointersTo(rewrittenShards(p, world, 3, Client::rewriteSlotShift(other))),
                wrong,
                unwritten);
            for(size_t d = 0; d < world; d++)
                EXPECT_EQ(sameLines(fromSlot[d], wrong[d]), (2 * fromSlot[d].size() / world) / 64)
                    << slot << " " << other << " " << d;
        }
    }
}

TEST(AGGemmReference, ReferenceProblemHoldsFullB)
{
    auto const plain = fusedProblem(64, agN, 64, 1, agN);
    for(uint32_t world : {2u, 4u})
    {
        SCOPED_TRACE(world);
        auto const p = agOwnBProblem(world);
        EXPECT_EQ(p.b().totalAllocatedElements(), agK * agN / world);

        auto const ref = Client::agGemmReferenceProblem(p);
        EXPECT_EQ(ref.world(), 1u);
        EXPECT_EQ(ref.b().sizes(), plain.b().sizes());
        EXPECT_EQ(ref.b().totalAllocatedElements(), agK * agN);
    }
}

TEST(AGGemmReference, UnwrittenSegmentsStayZero)
{
    constexpr uint32_t world = 4;
    auto const         p        = agOwnBProblem(world);
    auto const         shards   = agShardData(p, world);
    size_t const       segBytes = agK * (agN / world) * sizeof(uint16_t);
    // Ranks {0, 1} and {2, 3} each share a card.
    std::vector<uint32_t> unwritten = {0x2, 0x1, 0x8, 0x4};

    std::vector<std::vector<uint8_t>> recvs;
    Client::agGemmReferences(p, pointersTo(shards), recvs, unwritten);
    std::vector<uint8_t> zeros(segBytes);
    for(size_t d = 0; d < world; d++)
        for(size_t s = 0; s < world; s++)
        {
            const bool written = s != d && !((unwritten[d] >> s) & 1u);
            EXPECT_EQ(std::memcmp(recvs[d].data() + s * segBytes,
                                  written ? static_cast<void const*>(shards[s].data())
                                          : static_cast<void const*>(zeros.data()),
                                  segBytes),
                      0)
                << d << " " << s;
        }

    std::vector<std::vector<uint8_t>> plain, none;
    Client::agGemmReferences(p, pointersTo(shards), plain);
    Client::agGemmReferences(p, pointersTo(shards), none, std::vector<uint32_t>(world, 0));
    EXPECT_EQ(plain, none);
}

TEST(AGGemmReference, OneRankReferenceIsItsOwnBAndAnEmptyGatherBuffer)
{
    auto const p      = agOwnBProblem(1);
    auto const shards = agShardData(p, 1);
    size_t const bytes = agK * agN * sizeof(uint16_t);

    std::vector<uint8_t> full;
    Client::agGemmFullB(p, pointersTo(shards), full);
    ASSERT_EQ(full.size(), bytes);
    EXPECT_EQ(std::memcmp(full.data(), shards[0].data(), bytes), 0);

    std::vector<std::vector<uint8_t>> recvs;
    Client::agGemmReferences(p, pointersTo(shards), recvs);
    ASSERT_EQ(recvs.size(), 1u);
    EXPECT_EQ(recvs[0], std::vector<uint8_t>(bytes));
}

TEST(GemmRSReference, OwnSegmentIsRoundedOnce)
{
    // M = 8, N = 4, world 2: rank 0 owns tokens 0-1, rank 1 tokens 2-3.
    auto const p = rsProblem(8, 4, 2);
    std::vector<std::vector<BFloat16>> golden(2, std::vector<BFloat16>(32, BFloat16(3.0f)));
    std::vector<std::vector<float>>    partials(2, std::vector<float>(32, 3.0f));
    partials[0][1] = 256.5f; // bf16 256; with rank 1's 1.0 the unrounded sum 257.5 rounds to 258.
    golden[0][1]   = BFloat16(256.5f);
    golden[1][1]   = BFloat16(1.0f);
    std::vector<std::vector<uint8_t>> reduced;
    Client::gemmRSReducedReferences(p, {golden[0].data(), golden[1].data()}, partials, reduced);
    ASSERT_EQ(reduced.size(), 2u);
    auto at = [&](size_t rank, size_t i) {
        return static_cast<float>(reinterpret_cast<BFloat16 const*>(reduced[rank].data())[i]);
    };
    EXPECT_EQ(at(0, 1), 258.0f);
    EXPECT_EQ(at(0, 0), 6.0f);
    EXPECT_EQ(at(0, 16), 3.0f) << "rank 1's tokens in rank 0's D";
    EXPECT_EQ(at(1, 16), 6.0f);
    EXPECT_EQ(at(1, 1), 1.0f) << "rank 0's tokens in rank 1's D";

    std::vector<BFloat16> d(reinterpret_cast<BFloat16 const*>(reduced[0].data()),
                            reinterpret_cast<BFloat16 const*>(reduced[0].data()) + 32);
    EXPECT_EQ(Client::gemmRSOwnSegmentMismatches(p, 0, 2, reduced[0], d.data(), false), 0u);
    d[1]  = BFloat16(256.0f);
    d[20] = BFloat16(0.0f);
    EXPECT_EQ(Client::gemmRSOwnSegmentMismatches(p, 0, 2, reduced[0], d.data(), false), 1u);
}

TEST(GemmRSRotatingSlots, BackToBackLaunchesNeedTwoSlots)
{
    auto const rs  = rsProblem(8192, 16384, 4);
    auto const rs1 = rsProblem(8192, 16384, 1);
    // {warmups, profiler runs, syncs, enqueues}: only launches with no host sync between them need 2.
    for(auto const& c : std::vector<std::array<size_t, 4>>{{1, 0, 0, 3}, {0, 0, 3, 1}})
    {
        EXPECT_EQ(Client::fusedRotatingSlots(rs, c[0], c[1], c[2], c[3]), std::max(c[0], c[2] * c[3]));
        EXPECT_NO_THROW(Client::checkFusedRotatingSlots(rs, 1, c[0], c[1], c[2], c[3]));
    }
    for(auto const& c : std::vector<std::array<size_t, 4>>{{2, 0, 0, 1}, {0, 0, 1, 2}, {1, 1, 0, 0}})
    {
        EXPECT_EQ(Client::fusedRotatingSlots(rs, c[0], c[1], c[2], c[3]), std::max<size_t>(c[0], 2));
        EXPECT_THROW(Client::checkFusedRotatingSlots(rs, 1, c[0], c[1], c[2], c[3]), std::runtime_error);
        EXPECT_NO_THROW(Client::checkFusedRotatingSlots(rs1, 1, c[0], c[1], c[2], c[3]));
    }
}

TEST(GemmRSCommBuffers, Poison)
{
    auto problemOf = [](FusedA2A mode, int world) {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", mode);
        setOption(args, "world", std::vector<int>{world});
        setOption(args, "fused-a2a-extent", std::vector<int>{3072});
        return Client::ClientProblemFactory(args).problems().at(0);
    };
    auto const rs4 = problemOf(FusedA2A::GemmRS, 4);
    // 2 slots, next validation after launch 4: launches 0 to 2 have their slot reused.
    EXPECT_TRUE(Client::gemmRSSlotReusedBefore(2, 2, 5));
    EXPECT_FALSE(Client::gemmRSSlotReusedBefore(3, 2, 5));
    EXPECT_FALSE(Client::gemmRSSlotReusedBefore(0, 1, 4));

    std::vector<std::shared_ptr<Client::DeviceContext>> none;
    EXPECT_TRUE(Client::GemmRSRecvPoison(*rs4, none, true).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*rs4, none, false).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*problemOf(FusedA2A::GemmRS, 1), none, true).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*problemOf(FusedA2A::GemmA2A, 2), none, true).enabled());
}

TEST(AGGemmDirect, KernargGroupsAreUnchangedWithoutADirectMode)
{
    FusedA2APeerFields group;
    for(size_t k = 0; k < group.size(); k++)
        group[k] = reinterpret_cast<void*>(0x1000 * (k + 1));
    for(auto mode : {FusedA2A::GemmA2A, FusedA2A::GemmRS, FusedA2A::A2AGemm, FusedA2A::AGGemm})
        for(uint32_t mask : {0x0u, 0x3u, 0xCu, 0xFFu})
            for(size_t rank : {0, 1, 3})
                for(size_t j = 0; j < 4; j++)
                {
                    SCOPED_TRACE(concatenate(ToString(mode), " ", mask, " ", rank, " ", j));
                    auto expected = group;
                    if(mode == FusedA2A::GemmA2A && ((mask >> j) & 1u))
                        for(size_t k = FUSED_A2A_SLOT_QUEUE_BUF; k < FUSED_A2A_SLOT_COUNT; k++)
                            expected[k] = nullptr;
                    EXPECT_EQ(Client::fusedA2APeerGroup(mode, 0, mask, rank, j, group), expected);
                }
    EXPECT_EQ(Client::fusedAGDrain(0), FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND);
}

TEST(AGGemmDirect, QueueFieldsOfTheOtherRanksOfTheCardAreCleared)
{
    FusedA2APeerFields group;
    for(size_t k = 0; k < group.size(); k++)
        group[k] = reinterpret_cast<void*>(0x1000 * (k + 1));
    // Four ranks on two cards: {0, 1} and {2, 3}.
    for(size_t rank = 0; rank < 4; rank++)
        for(size_t j = 0; j < 4; j++)
        {
            SCOPED_TRACE(concatenate(rank, " ", j));
            const uint32_t mask   = rank < 2 ? 0x3u : 0xCu;
            auto           result = Client::fusedA2APeerGroup(
                FusedA2A::AGGemm, Client::kAGGemmDirectRead, mask, rank, j, group);
            const bool cleared = j != rank && (j >> 1) == (rank >> 1);
            for(size_t k = 0; k < group.size(); k++)
                EXPECT_EQ(result[k] == nullptr, cleared && k >= FUSED_A2A_SLOT_QUEUE_BUF) << k;
        }
    EXPECT_EQ(Client::fusedAGDrain(Client::kAGGemmDirectRead),
              FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND | FUSED_A2A_DRAIN_DIRECT_READ);
}

TEST(AGGemmCommBuffers, Poison)
{
    auto problemOf = [](int world) {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::AGGemm);
        setOption(args, "world", std::vector<int>{world});
        return Client::ClientProblemFactory(args).problems().at(0);
    };
    for(int world : {2, 4, 8})
    {
        auto const   p      = problemOf(world);
        auto const&  gather = dynamic_cast<ContractionProblemGemm const&>(*p)
                                 .tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
        size_t const segBytes = 2048 * (512 / world) * 2;
        EXPECT_EQ(gather.strides()[2] * gather.elementBytes(), segBytes) << world;
        EXPECT_EQ(gather.totalAllocatedBytes(), segBytes * world) << world;
    }
    // 1 slot, next validation after launch 3: launches 0 to 2 have their slot reused.
    EXPECT_TRUE(Client::gemmRSSlotReusedBefore(2, 1, 4, 1));
    EXPECT_FALSE(Client::gemmRSSlotReusedBefore(3, 1, 4, 1));
    EXPECT_EQ(Client::gemmRSPoisonMinSlots(FusedA2A::AGGemm), 1u);
    EXPECT_EQ(Client::gemmRSPoisonMinSlots(FusedA2A::GemmRS), 2u);

    std::vector<std::shared_ptr<Client::DeviceContext>> none;
    EXPECT_TRUE(Client::GemmRSRecvPoison(*problemOf(2), none, true).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*problemOf(2), none, false).enabled());
    EXPECT_FALSE(Client::GemmRSRecvPoison(*problemOf(1), none, true).enabled());
}

TEST(GemmRSRotatingSlots, AGGemmNeedsNoSecondSlot)
{
    auto const rs = rsProblem(8192, 16384, 4);
    auto       ag = rs;
    ag.setFusedA2A(FusedA2A::AGGemm);
    EXPECT_EQ(Client::fusedRotatingSlots(rs, 1, 0, 1, 1), 2u);
    EXPECT_EQ(Client::fusedRotatingSlots(ag, 1, 0, 1, 1), 1u);
    EXPECT_NO_THROW(Client::checkFusedRotatingSlots(ag, 1, 1, 0, 1, 1));
}

namespace
{
    using Devices = std::vector<std::shared_ptr<Client::DeviceContext>>;

    std::shared_ptr<ContractionProblem> agClientProblem(int world)
    {
        auto args = factoryArgs(true, 1);
        setOption(args, "fused-a2a", FusedA2A::AGGemm);
        setOption(args, "world", std::vector<int>{world});
        setOption(args, "fused-a2a-extent", std::vector<int>{512});
        return Client::ClientProblemFactory(args).problems().at(0);
    }

    // Rank r's context: no HIP resources, directMask masks[r], a non-null placeholder queue to
    // every peer when `queues`.
    Devices agRanks(std::vector<uint32_t> const& masks, int mode, bool queues)
    {
        Devices devices;
        for(size_t r = 0; r < masks.size(); r++)
        {
            auto d = std::make_shared<Client::DeviceContext>(
                static_cast<int>(r), true, 0, std::vector<int>{}, 0, false, mode);
            d->directMask = masks[r];
            d->sdmaQueues.resize(masks.size());
            if(queues)
                for(auto& q : d->sdmaQueues)
                    q = std::shared_ptr<Client::SdmaQueue>(
                        reinterpret_cast<Client::SdmaQueue*>(0x10), [](Client::SdmaQueue*) {});
            auto in = std::make_shared<ContractionInputs>();
            in->b   = reinterpret_cast<void*>(0x2000 + 0x100 * r);
            d->inputArr.push_back(in);
            devices.push_back(d);
        }
        return devices;
    }
}

TEST(AGGemmDirectWiring, ContextStoresItsModeAndNothingElseOfIt)
{
    for(int mode : {0, 2})
    {
        Client::DeviceContext ctx(0, true, 0, std::vector<int>{}, 0, false, mode);
        EXPECT_EQ(ctx.fusedDirectMode, mode);
        EXPECT_EQ(ctx.directMask, 0u);
    }
    EXPECT_EQ(Client::DeviceContext(0, true).fusedDirectMode, 0);
}

TEST(AGGemmDirectWiring, ReportListsTheQueueFieldsTheKernargClears)
{
    const std::vector<uint32_t> cards = {0x3, 0x3, 0xC, 0xC};
    auto                        direct = agRanks(cards, 2, true);
    const std::vector<std::string> expected
        = {"SENTINEL_FUSED_DIRECT rank=0 mode=2 mask=0x3 nullq=1",
           "SENTINEL_FUSED_DIRECT rank=1 mode=2 mask=0x3 nullq=0",
           "SENTINEL_FUSED_DIRECT rank=2 mode=2 mask=0xc nullq=3",
           "SENTINEL_FUSED_DIRECT rank=3 mode=2 mask=0xc nullq=2"};
    EXPECT_EQ(Client::fusedAGDirectReport(direct), expected);

    auto sdma = Client::fusedAGDirectReport(agRanks(cards, 0, true));
    for(size_t r = 0; r < sdma.size(); r++)
        EXPECT_NE(sdma[r].find("mode=0"), std::string::npos);
    for(auto const& line : sdma)
        EXPECT_NE(line.find("nullq=none"), std::string::npos) << line;

    // A rank with no queue to a peer reports it even when no mode clears it.
    auto none = agRanks(cards, 0, false);
    EXPECT_NE(Client::fusedAGDirectReport(none)[0].find("nullq=1,2,3"), std::string::npos);
}

TEST(AGGemmDirectWiring, ReportRefusesAModeNoRankCanUse)
{
    // One partition per card.
    EXPECT_THROW(Client::fusedAGDirectReport(agRanks({0x1, 0x2, 0x4, 0x8}, 2, true)),
                 std::runtime_error);
    EXPECT_NO_THROW(Client::fusedAGDirectReport(agRanks({0x1, 0x2, 0x4, 0x8}, 0, true)));
    // Rank 2 alone on its card does not matter while another rank has a partner.
    auto lines = Client::fusedAGDirectReport(agRanks({0x3, 0x3, 0x4}, 2, true));
    EXPECT_NE(lines[2].find("nullq=none"), std::string::npos) << lines[2];
}

TEST(AGGemmDirectWiring, ReportRefusesRanksThatDisagreeOnTheirQueues)
{
    EXPECT_THROW(Client::fusedAGDirectReport(agRanks({0x3, 0x2, 0xC, 0xC}, 2, true)),
                 std::runtime_error);
    EXPECT_NO_THROW(Client::fusedAGDirectReport(agRanks({0x3, 0x2, 0xC, 0xC}, 0, true)));
}

TEST(AGGemmDirectWiring, ReferenceLeavesTheSourcesTheKernelDoesNotWrite)
{
    const std::vector<uint32_t> cards = {0x3, 0x3, 0xC, 0xC};
    EXPECT_EQ(Client::agGemmUnwrittenSources(agRanks(cards, 2, true)),
              (std::vector<uint32_t>{0x2, 0x1, 0x8, 0x4}));
    EXPECT_EQ(Client::agGemmUnwrittenSources(agRanks(cards, 0, true)),
              (std::vector<uint32_t>{0, 0, 0, 0}));
}

TEST(AGGemmDirectWiring, PoisonSkipsWhatTheModeKeepsOutOfIt)
{
    const std::vector<uint32_t> cards = {0x3, 0x3, 0xC, 0xC};
    auto         problem  = agClientProblem(4);
    size_t const segBytes = 2048 * (512 / 4) * 2;
    for(int mode : {0, 2})
    {
        auto                     devices = agRanks(cards, mode, true);
        Client::GemmRSRecvPoison poison(*problem, devices, true);
        for(size_t d = 0; d < 4; d++)
        {
            SCOPED_TRACE(mode * 10 + d);
            std::vector<std::pair<size_t, size_t>> expected;
            for(size_t s = 0; s < 4; s++)
                if(s != d && !(mode == 2 && s == (d ^ 1)))
                    expected.emplace_back(s * segBytes, segBytes);
            EXPECT_EQ(poison.poisonRanges(d), expected);
        }
    }
}

#ifdef TENSILELITE_ENABLE_SDMA
TEST(AGGemmDirectWiring, RankInputsCarriesTheDrainOfTheMode)
{
    auto problem = agClientProblem(2);
    for(int mode : {0, 2})
    {
        auto              devices = agRanks({0x3, 0x3}, mode, false);
        ContractionInputs scratch;
        SCOPED_TRACE(mode);
        if(mode == 0)
        {
            try
            {
                Client::rankInputs(scratch, *problem, devices, 0, 0);
                FAIL() << "no queue to the peer";
            }
            catch(std::runtime_error const& e)
            {
                EXPECT_NE(std::string(e.what()).find("no SDMA queue to rank 1"), std::string::npos)
                    << e.what();
            }
            continue;
        }
        ASSERT_NE(Client::rankInputs(scratch, *problem, devices, 0, 0), nullptr);
        EXPECT_EQ(scratch.fusedA2ADrain,
                  FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND
                      | (mode == 2 ? FUSED_A2A_DRAIN_DIRECT_READ : 0u));
        EXPECT_EQ(scratch.fusedA2AMyRank, 0u);
        EXPECT_EQ(scratch.fusedA2APeers[1][FUSED_A2A_SLOT_BUF_PTR],
                  dynamic_cast<ContractionInputs const&>(*devices[1]->inputArr[0]).b);
        for(size_t k = FUSED_A2A_SLOT_QUEUE_BUF; k < FUSED_A2A_SLOT_COUNT; k++)
            EXPECT_EQ(scratch.fusedA2APeers[1][k], nullptr) << k;
    }
}

TEST(AGGemmDirectWiring, RankInputsStillNeedsTheQueuesOutsideTheCard)
{
    auto              problem = agClientProblem(4);
    auto              devices = agRanks({0x3, 0x3, 0xC, 0xC}, 2, false);
    ContractionInputs scratch;
    try
    {
        Client::rankInputs(scratch, *problem, devices, 0, 0);
        FAIL() << "no queue to rank 2";
    }
    catch(std::runtime_error const& e)
    {
        EXPECT_NE(std::string(e.what()).find("no SDMA queue to rank 2"), std::string::npos)
            << e.what();
    }
}
#endif
