// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "FusedA2ARewrite.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

using namespace TensileLite::Client;

namespace
{
    constexpr size_t   kElements = 4096;
    constexpr size_t   kLine     = 32;
    constexpr uint64_t kSeed     = 7;

    std::vector<uint16_t> shard(size_t round, size_t rank, int shift = 0, uint64_t seed = kSeed)
    {
        std::vector<uint16_t> out(kElements);
        rewriteFillShard(seed, round, rank, shift, out.data(), out.size());
        return out;
    }

    // Cache lines of 32 BF16 elements that are byte-identical in a and b.
    size_t equalLines(std::vector<uint16_t> const& a, std::vector<uint16_t> const& b)
    {
        size_t same = 0;
        for(size_t i = 0; i < a.size(); i += kLine)
            same += std::memcmp(&a[i], &b[i], kLine * sizeof(uint16_t)) == 0;
        return same;
    }

    size_t equalElements(std::vector<uint16_t> const& a, std::vector<uint16_t> const& b)
    {
        size_t same = 0;
        for(size_t i = 0; i < a.size(); i++)
            same += a[i] == b[i];
        return same;
    }

    // The BF16 nearest to x, ties to even.
    uint16_t bf16Rne(float x)
    {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof(bits));
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    }

    float bf16Float(uint16_t v)
    {
        uint32_t bits = static_cast<uint32_t>(v) << 16;
        float    f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }
}

TEST(FusedA2ARewrite, ValuesAreSmallIntegersAndTheWholeAlphabetAppears)
{
    std::set<int> seen;
    for(size_t i = 0; i < kElements; i++)
    {
        const int v = rewriteValue(kSeed, 3, 1, i);
        EXPECT_GE(v, -8);
        EXPECT_LE(v, 7);
        seen.insert(v);
    }
    EXPECT_EQ(seen.size(), kRewriteAlphabet);
}

TEST(FusedA2ARewrite, EveryRoundDiffersFromEveryOtherAtEveryElementAndLine)
{
    for(size_t rank : {0u, 3u})
        for(size_t a = 1; a <= kRewriteMaxRounds; a++)
            for(size_t b = a + 1; b <= kRewriteMaxRounds; b++)
            {
                auto const x = shard(a, rank);
                auto const y = shard(b, rank);
                EXPECT_EQ(equalElements(x, y), 0u) << rank << " " << a << " " << b;
                EXPECT_EQ(equalLines(x, y), 0u) << rank << " " << a << " " << b;
            }
}

TEST(FusedA2ARewrite, RanksDifferAndTheSeedReproduces)
{
    EXPECT_NE(shard(1, 0), shard(1, 1));
    EXPECT_NE(shard(1, 1), shard(1, 2));
    EXPECT_EQ(shard(4, 2), shard(4, 2));
    EXPECT_NE(shard(4, 2), shard(4, 2, 0, kSeed + 1));
    EXPECT_LT(equalElements(shard(4, 2), shard(4, 3)), kElements / 4);
}

TEST(FusedA2ARewrite, SlotContentIsTheRoundsContentTimesAPowerOfTwo)
{
    auto const base = shard(2, 1);
    for(size_t slot = 0; slot < 2 * kRewriteShiftSlots; slot++)
    {
        const int shift = rewriteSlotShift(slot);
        EXPECT_EQ(shard(2, 1, shift), [&] {
            auto scaled = base;
            rewriteScaleBf16(scaled.data(), scaled.size(), shift);
            return scaled;
        }()) << slot;
    }
    EXPECT_EQ(rewriteSlotShift(0), 0);
    EXPECT_EQ(rewriteSlotShift(kRewriteShiftSlots), 0);
    EXPECT_EQ(rewriteSlotShift(5), 5);

    std::set<std::vector<uint16_t>> distinct;
    for(size_t slot = 0; slot < kRewriteShiftSlots; slot++)
        distinct.insert(shard(2, 1, rewriteSlotShift(slot)));
    EXPECT_EQ(distinct.size(), kRewriteShiftSlots);
}

TEST(FusedA2ARewrite, ScaleLeavesZeroAndNonFiniteAlone)
{
    std::vector<uint16_t> v{0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x3F80, 0xC000};
    rewriteScaleBf16(v.data(), v.size(), 3);
    EXPECT_EQ(v, (std::vector<uint16_t>{0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x4100, 0xC180}));
    rewriteScaleBf16(v.data(), v.size(), 0);
    EXPECT_EQ(v[5], 0x4100);
}

TEST(FusedA2ARewrite, ScalingBCommutesWithTheGemmAndItsRounding)
{
    constexpr size_t K = 64, N = 16;
    std::vector<uint16_t> a(K);
    for(size_t k = 0; k < K; k++)
        a[k] = rewriteBf16(int(rewriteMix(5, 9, k) % 7) - 3, 0);
    auto const b0 = shard(1, 0);
    for(int shift : {1, 5, 15})
    {
        auto bs = shard(1, 0, shift);
        for(size_t n = 0; n < N; n++)
        {
            float sum0 = 0, sums = 0;
            for(size_t k = 0; k < K; k++)
            {
                sum0 += bf16Float(a[k]) * bf16Float(b0[n * K + k]);
                sums += bf16Float(a[k]) * bf16Float(bs[n * K + k]);
            }
            uint16_t d0[1] = {bf16Rne(sum0)};
            rewriteScaleBf16(d0, 1, shift);
            EXPECT_EQ(bf16Rne(sums), d0[0]) << shift << " " << n;
        }
    }
}

TEST(FusedA2ARewrite, LaunchSlotsCoverEverySlotOnceFromAnyLaunch)
{
    for(size_t slots : {1u, 2u, 3u, 5u})
        for(size_t first : {0u, 1u, 7u, 100u})
        {
            auto slotsOf = rewriteLaunchSlots(first, slots, slots);
            ASSERT_EQ(slotsOf.size(), slots);
            EXPECT_EQ(slotsOf.front(), first % slots);
            std::sort(slotsOf.begin(), slotsOf.end());
            for(size_t s = 0; s < slots; s++)
                EXPECT_EQ(slotsOf[s], s) << slots << " " << first;
        }
}

TEST(FusedA2ARewrite, RoundsRunWithAtLeastThreeSlotsAndEveryOneHasItsOwnScale)
{
    for(size_t slots : {0u, 1u, 2u, 3u, 8u})
    {
        EXPECT_EQ(rewriteRotatingSlots(slots, 0), slots);
        EXPECT_EQ(rewriteRotatingSlots(slots, 2), std::max<size_t>(slots, 3));
    }
    for(size_t slots : {0u, 1u, 17u, 40u})
        EXPECT_NE(rewriteSlotsError(slots), "") << slots;
    for(size_t slots : {2u, 3u, 16u})
        EXPECT_EQ(rewriteSlotsError(slots), "") << slots;
}
