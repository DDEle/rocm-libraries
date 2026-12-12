// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <Tensile/FusedA2AKernArg.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace TensileLite
{
    namespace Client
    {
        struct PciBusId
        {
            unsigned domain   = 0;
            unsigned bus      = 0;
            unsigned device   = 0;
            unsigned function = 0;
        };

        // Parses the "domain:bus:device.function" hex form of hipDeviceGetPCIBusId.
        inline bool parsePciBusId(char const* text, PciBusId& id)
        {
            return std::sscanf(text, "%x:%x:%x.%x", &id.domain, &id.bus, &id.device, &id.function)
                   == 4;
        }

        // The device's HSA_AMD_AGENT_INFO_BDFID: bus in [15:8], device in [7:3], function in [2:0].
        inline uint32_t pciBdfId(PciBusId const& id)
        {
            return (id.bus << 8) | (id.device << 3) | id.function;
        }

        // Bit j set iff peers[j] is on self's card: the same PCI domain, bus and device.
        inline uint32_t fusedA2ADirectMask(PciBusId const& self, std::vector<PciBusId> const& peers)
        {
            uint32_t mask = 0;
            for(size_t j = 0; j < peers.size(); j++)
                if(peers[j].domain == self.domain && peers[j].bus == self.bus
                   && peers[j].device == self.device)
                    mask |= 1u << j;
            return mask;
        }

        // --fused-a2a-direct, AGGemm only: 0 every peer through SDMA; 2 a source on this card is
        // read in place.
        constexpr int kAGGemmDirectSdma = 0;
        constexpr int kAGGemmDirectRead = 2;

        // Empty when `mode` can run: 0 anywhere, 2 on AGGemm and gfx1250.
        inline std::string fusedAGDirectModeError(int mode, bool aggemm, bool gfx1250)
        {
            if(mode != kAGGemmDirectSdma && mode != kAGGemmDirectRead)
                return "--fused-a2a-direct must be 0 or 2";
            if(mode != kAGGemmDirectSdma && !(aggemm && gfx1250))
                return "--fused-a2a-direct applies only with --fused-a2a=AGGemm on gfx1250";
            return "";
        }

        // Bit j set iff AGGemm rank `rank` has no queue to peer j and reads its B in place: with
        // a direct mode, the other ranks of its card. The kernel never writes their segments of
        // the rank's gather buffer.
        inline uint32_t fusedAGDirectSources(int directMode, uint32_t directMask, size_t rank)
        {
            return directMode == kAGGemmDirectSdma ? 0u : directMask & ~(1u << rank);
        }

        // Empty when the ranks run one direct mode and rank r has no queue to rank p exactly when
        // p has none to r.
        inline std::string fusedAGDirectSymmetryError(std::vector<int> const&      modes,
                                                      std::vector<uint32_t> const& masks)
        {
            for(size_t r = 0; r < modes.size() && r < masks.size(); r++)
            {
                if(modes[r] != modes[0])
                    return "rank " + std::to_string(r) + " runs --fused-a2a-direct="
                           + std::to_string(modes[r]) + ", rank 0 runs "
                           + std::to_string(modes[0]);
                for(size_t p = 0; p < modes.size() && p < masks.size(); p++)
                    if(p != r
                       && ((fusedAGDirectSources(modes[r], masks[r], r) >> p) & 1u)
                              != ((fusedAGDirectSources(modes[p], masks[p], p) >> r) & 1u))
                        return "rank " + std::to_string(r) + " and rank " + std::to_string(p)
                               + " disagree on whether they have queues to each other";
            }
            return "";
        }

        // FusedDrain of an AGGemm launch.
        inline uint32_t fusedAGDrain(int directMode)
        {
            return FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND
                   | (directMode == kAGGemmDirectRead ? FUSED_A2A_DRAIN_DIRECT_READ : 0u);
        }

        // The k-th engine set in `mask`, wrapping; 0 for an empty mask.
        inline uint32_t sdmaMaskEngine(uint32_t mask, size_t k)
        {
            if(mask == 0)
                return 0;
            size_t engines = 0;
            for(uint32_t b = 0; b < 32; ++b)
                engines += (mask >> b) & 1u;
            k %= engines;
            for(uint32_t b = 0;; ++b)
                if((mask & (1u << b)) && k-- == 0)
                    return b;
        }

        // spread: engine sdmaMaskEngine(link mask, k); otherwise sdmaQueueEngine with remote = k.
        struct SdmaQueuePlan
        {
            size_t peer;
            bool   spread;
            size_t k;
        };

        // The queues to create over the ranks of `peers`, in creation order. directMask 0: every
        // rank, unspread, k counting the earlier ranks that are not `self`; otherwise every rank
        // but `self`, or only the ranks outside directMask when those are more than `engines`,
        // spread, k counting them. Both in rank order.
        inline std::vector<SdmaQueuePlan> sdmaQueuePlan(std::vector<int> const& peers,
                                                        int                     self,
                                                        uint32_t                directMask,
                                                        size_t                  engines)
        {
            std::vector<SdmaQueuePlan> plan;
            const bool                 allRemote = peers.size() <= engines + 1;
            size_t                     k         = 0;
            for(size_t j = 0; j < peers.size(); j++)
                if(directMask == 0)
                    plan.push_back({j, false, peers[j] == self ? 0 : k++});
                else if(peers[j] != self && (allRemote || ((directMask >> j) & 1u) == 0))
                    plan.push_back({j, true, k++});
            return plan;
        }

        // The queues of an AGGemm run with a direct mode: the plan of directMask 0, so a queue
        // keeps the engine it has without the mode, minus the queues to the direct sources.
        inline std::vector<SdmaQueuePlan> fusedAGQueuePlan(std::vector<int> const& peers,
                                                           int                     self,
                                                           uint32_t                directMask,
                                                           size_t                  engines,
                                                           int                     directMode)
        {
            size_t rank = 0;
            for(size_t j = 0; j < peers.size(); j++)
                if(peers[j] == self)
                    rank = j;
            const uint32_t skip = fusedAGDirectSources(directMode, directMask, rank);
            auto           plan = sdmaQueuePlan(peers, self, 0, engines);
            plan.erase(std::remove_if(plan.begin(),
                                      plan.end(),
                                      [&](SdmaQueuePlan const& q) { return (skip >> q.peer) & 1u; }),
                       plan.end());
            return plan;
        }
    } // namespace Client
} // namespace TensileLite
