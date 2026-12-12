// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "FusedA2ATopology.hpp"

#include <numeric>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    PciBusId parse(char const* text)
    {
        PciBusId id;
        EXPECT_TRUE(parsePciBusId(text, id)) << text;
        return id;
    }

    // Devices 2c and 2c+1 are functions 0 and 1 of card c.
    std::vector<PciBusId> dpxCards(size_t devices)
    {
        std::vector<PciBusId> ids;
        for(size_t d = 0; d < devices; d++)
            ids.push_back({0, (unsigned)(0x10 + 0x10 * (d / 2)), 0, (unsigned)(d % 2)});
        return ids;
    }

    std::vector<int> iota(int n)
    {
        std::vector<int> v(n);
        std::iota(v.begin(), v.end(), 0);
        return v;
    }
}

TEST(FusedA2ATopology, ParsesPciBusId)
{
    const PciBusId id = parse("0001:c5:1f.1");
    EXPECT_EQ(id.domain, 0x1u);
    EXPECT_EQ(id.bus, 0xc5u);
    EXPECT_EQ(id.device, 0x1fu);
    EXPECT_EQ(id.function, 0x1u);

    PciBusId bad;
    EXPECT_FALSE(parsePciBusId("0000:c5:00", bad));
    EXPECT_FALSE(parsePciBusId("", bad));
}

TEST(FusedA2ATopology, BdfIdTellsTheFunctionsOfACardApart)
{
    EXPECT_EQ(pciBdfId(parse("0000:04:00.0")), 1024u);
    EXPECT_EQ(pciBdfId(parse("0000:04:00.1")), 1025u);
    EXPECT_EQ(pciBdfId(parse("0001:c5:1f.1")), 0xc5f9u);
}

TEST(FusedA2ATopology, DirectMaskIsTheCard)
{
    const std::vector<PciBusId> peers = {parse("0000:05:00.0"),
                                         parse("0000:05:00.1"),
                                         parse("0000:05:01.0"),
                                         parse("0000:06:00.0"),
                                         parse("0001:05:00.0")};
    const uint32_t              card[5] = {0x3, 0x3, 0x4, 0x8, 0x10};
    for(size_t d = 0; d < peers.size(); d++)
    {
        EXPECT_EQ(fusedA2ADirectMask(peers[d], peers), card[d]) << d;
    }
}

TEST(FusedA2ATopology, MaskEngineKeepsEngineZero)
{
    for(size_t k = 0; k < 12; k++)
        EXPECT_EQ(sdmaMaskEngine(0x3f, k), k % 6) << "k " << k;
    EXPECT_EQ(sdmaMaskEngine(0x1, 3), 0u);
    EXPECT_EQ(sdmaMaskEngine(0xa4, 0), 2u);
    EXPECT_EQ(sdmaMaskEngine(0xa4, 1), 5u);
    EXPECT_EQ(sdmaMaskEngine(0xa4, 2), 7u);
    EXPECT_EQ(sdmaMaskEngine(0xa4, 3), 2u);
    EXPECT_EQ(sdmaMaskEngine(0, 4), 0u);
}

TEST(FusedA2ATopology, PlanWithoutDirectIsRankOrder)
{
    const auto plan = sdmaQueuePlan(iota(8), 3, 0, 6);
    ASSERT_EQ(plan.size(), 8u);
    const size_t remote[8] = {0, 1, 2, 0, 3, 4, 5, 6};
    for(size_t i = 0; i < plan.size(); i++)
    {
        EXPECT_EQ(plan[i].peer, i);
        EXPECT_FALSE(plan[i].spread) << i;
        EXPECT_EQ(plan[i].k, remote[i]) << i;
    }
}

TEST(FusedA2ATopology, PlanSkipsDirectPeersPastTheEngines)
{
    const auto peers = dpxCards(8);
    for(int self = 0; self < 8; self++)
    {
        const uint32_t mask = fusedA2ADirectMask(peers[self], peers);
        EXPECT_EQ(mask, 0x3u << (self & ~1)) << self;
        const auto plan = sdmaQueuePlan(iota(8), self, mask, 6);
        ASSERT_EQ(plan.size(), 6u) << self;

        size_t i = 0;
        for(size_t j = 0; j < 8; j++)
            if(((mask >> j) & 1u) == 0)
            {
                EXPECT_EQ(plan[i].peer, j) << self;
                EXPECT_TRUE(plan[i].spread);
                EXPECT_EQ(plan[i].k, i);
                i++;
            }
    }
}

TEST(FusedA2ATopology, PlanKeepsDirectPeersWithinTheEngines)
{
    for(size_t world : {2, 4, 8})
    {
        const auto peers = dpxCards(world);
        for(int self = 0; self < (int)world; self++)
        {
            const auto plan = sdmaQueuePlan(
                iota((int)world), self, fusedA2ADirectMask(peers[self], peers), world == 8 ? 7 : 6);
            ASSERT_EQ(plan.size(), world - 1) << world << " " << self;
            for(size_t i = 0; i < plan.size(); i++)
            {
                EXPECT_EQ(plan[i].peer, i + (i >= (size_t)self)) << world << " " << self;
                EXPECT_TRUE(plan[i].spread);
                EXPECT_EQ(plan[i].k, i);
            }
        }
    }
}

TEST(FusedA2ATopology, AGGemmDirectModeRunsOnlyOnAGGemmGfx1250)
{
    for(bool aggemm : {false, true})
        for(bool gfx1250 : {false, true})
        {
            EXPECT_EQ(fusedAGDirectModeError(0, aggemm, gfx1250), "");
            EXPECT_EQ(fusedAGDirectModeError(2, aggemm, gfx1250) == "", aggemm && gfx1250);
            EXPECT_NE(fusedAGDirectModeError(1, aggemm, gfx1250), "");
            EXPECT_NE(fusedAGDirectModeError(-1, aggemm, gfx1250), "");
            EXPECT_NE(fusedAGDirectModeError(3, aggemm, gfx1250), "");
        }
}

TEST(FusedA2ATopology, AGGemmDirectSourcesAreTheOtherRanksOfTheCard)
{
    for(size_t world : {2, 4, 8})
    {
        const auto peers = dpxCards(world);
        for(size_t rank = 0; rank < world; rank++)
        {
            const uint32_t mask = fusedA2ADirectMask(peers[rank], peers);
            EXPECT_EQ(fusedAGDirectSources(kAGGemmDirectSdma, mask, rank), 0u) << world << " " << rank;
            EXPECT_EQ(fusedAGDirectSources(kAGGemmDirectRead, mask, rank), 1u << (rank ^ 1))
                << world << " " << rank;
        }
    }
    // One partition per card: the mask is the rank itself.
    for(size_t rank = 0; rank < 4; rank++)
        EXPECT_EQ(fusedAGDirectSources(kAGGemmDirectRead, 1u << rank, rank), 0u);
}

TEST(FusedA2ATopology, AGGemmDrainSetsDirectReadOnlyToReadInPlace)
{
    EXPECT_EQ(fusedAGDrain(kAGGemmDirectSdma), FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND);
    EXPECT_EQ(fusedAGDrain(kAGGemmDirectRead),
              FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND | FUSED_A2A_DRAIN_DIRECT_READ);
    for(uint32_t drain = 0; drain < 16; drain++)
        EXPECT_EQ(fusedA2AAGGemmDrainValid(drain), drain == 3 || drain == 7) << drain;
}

TEST(FusedA2ATopology, AGGemmPlanOfADirectModeKeepsTheEnginesOfMode0)
{
    for(size_t world : {2, 4, 8})
        for(size_t engines : {3, 6, 7})
        {
            const auto peers = dpxCards(world);
            for(int self = 0; self < (int)world; self++)
            {
                SCOPED_TRACE(world * 100 + engines * 10 + self);
                const uint32_t mask = fusedA2ADirectMask(peers[self], peers);
                const auto     base = sdmaQueuePlan(iota((int)world), self, 0, engines);
                {
                    const auto plan
                        = fusedAGQueuePlan(iota((int)world), self, mask, engines, kAGGemmDirectRead);
                    size_t     i    = 0;
                    for(auto const& q : base)
                    {
                        if(q.peer == (size_t)(self ^ 1))
                            continue;
                        ASSERT_LT(i, plan.size());
                        EXPECT_EQ(plan[i].peer, q.peer);
                        EXPECT_EQ(plan[i].spread, q.spread);
                        EXPECT_EQ(plan[i].k, q.k);
                        i++;
                    }
                    EXPECT_EQ(i, plan.size());
                    EXPECT_EQ(plan.size(), base.size() - 1);
                }
                const auto same = fusedAGQueuePlan(iota((int)world), self, mask, engines, kAGGemmDirectSdma);
                ASSERT_EQ(same.size(), base.size());
                for(size_t i = 0; i < base.size(); i++)
                {
                    EXPECT_EQ(same[i].peer, base[i].peer);
                    EXPECT_EQ(same[i].k, base[i].k);
                }
            }
        }
}

TEST(FusedA2ATopology, AGGemmPlanKeepsTheLoopbackQueue)
{
    const auto peers = dpxCards(4);
    const auto plan  = fusedAGQueuePlan(iota(4), 2, fusedA2ADirectMask(peers[2], peers), 6, kAGGemmDirectRead);
    bool       loop = false;
    for(auto const& q : plan)
    {
        EXPECT_NE(q.peer, 3u);
        loop |= q.peer == 2u;
    }
    EXPECT_TRUE(loop);
}

TEST(FusedA2ATopology, AGGemmDirectSymmetryNeedsOneModeAndMatchingMasks)
{
    for(int mode : {kAGGemmDirectSdma, kAGGemmDirectRead})
    {
        EXPECT_EQ(fusedAGDirectSymmetryError({mode, mode, mode, mode}, {0x3, 0x3, 0xC, 0xC}), "");
        EXPECT_EQ(fusedAGDirectSymmetryError({mode, mode, mode}, {0x1, 0x2, 0x4}), "");
    }
    EXPECT_NE(fusedAGDirectSymmetryError({kAGGemmDirectSdma, kAGGemmDirectRead}, {0x3, 0x3}), "");
    EXPECT_NE(fusedAGDirectSymmetryError({kAGGemmDirectRead, kAGGemmDirectRead}, {0x3, 0x2}), "");
    EXPECT_NE(fusedAGDirectSymmetryError({kAGGemmDirectRead, kAGGemmDirectRead, kAGGemmDirectRead},
                                         {0x3, 0x3, 0x5}),
              "");
    EXPECT_EQ(fusedAGDirectSymmetryError({kAGGemmDirectSdma, kAGGemmDirectSdma}, {0x3, 0x2}), "");
}
