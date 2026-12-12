// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace TensileLite
{
    namespace Client
    {
        // --fused-a2a-rewrite-b, AGGemm, BF16 B, beta 0: the B shard of round `round` (1..15),
        // rank `rank` and rotating slot `slot` holds, at element i, the integer
        //   (mix(seed, rank, i) + round) mod 16 - 8
        // times 2^(slot mod 16). Any two rounds differ at every element.
        constexpr size_t kRewriteMaxRounds  = 15;
        constexpr size_t kRewriteAlphabet   = 16;
        constexpr size_t kRewriteShiftSlots = 16;
        // Rotating slots the rounds run with, at least.
        constexpr size_t kRewriteMinSlots = 3;

        inline uint64_t rewriteMix(uint64_t seed, uint64_t rank, uint64_t index)
        {
            uint64_t x = seed + 0x9E3779B97F4A7C15ull * (rank + 1) + 0xD6E8FEB86659FD93ull * index;
            x ^= x >> 30;
            x *= 0xBF58476D1CE4E5B9ull;
            x ^= x >> 27;
            x *= 0x94D049BB133111EBull;
            x ^= x >> 31;
            return x;
        }

        // In [-8, 7].
        inline int rewriteValue(uint64_t seed, size_t round, size_t rank, size_t index)
        {
            return static_cast<int>((rewriteMix(seed, rank, index) + round) % kRewriteAlphabet)
                   - static_cast<int>(kRewriteAlphabet / 2);
        }

        inline int rewriteSlotShift(size_t slot)
        {
            return static_cast<int>(slot % kRewriteShiftSlots);
        }

        inline uint16_t rewriteBf16(int value, int shift)
        {
            const float f = std::ldexp(static_cast<float>(value), shift);
            uint32_t    bits;
            std::memcpy(&bits, &f, sizeof(bits));
            return static_cast<uint16_t>(bits >> 16);
        }

        // out[i] = rewriteBf16(rewriteValue(seed, round, rank, i), shift).
        inline void rewriteFillShard(uint64_t  seed,
                                     size_t    round,
                                     size_t    rank,
                                     int       shift,
                                     uint16_t* out,
                                     size_t    elements)
        {
            uint16_t table[kRewriteAlphabet];
            for(size_t v = 0; v < kRewriteAlphabet; v++)
                table[v] = rewriteBf16(static_cast<int>(v) - static_cast<int>(kRewriteAlphabet / 2),
                                       shift);
#pragma omp parallel for
            for(size_t i = 0; i < elements; i++)
                out[i] = table[rewriteValue(seed, round, rank, i) + kRewriteAlphabet / 2];
        }

        // Multiplies every finite nonzero BF16 element by 2^shift.
        inline void rewriteScaleBf16(uint16_t* data, size_t elements, int shift)
        {
#pragma omp parallel for
            for(size_t i = 0; i < elements; i++)
            {
                if((data[i] & 0x7FFFu) == 0 || (data[i] & 0x7F80u) == 0x7F80u)
                    continue;
                uint32_t bits = static_cast<uint32_t>(data[i]) << 16;
                float    f;
                std::memcpy(&f, &bits, sizeof(f));
                f = std::ldexp(f, shift);
                std::memcpy(&bits, &f, sizeof(bits));
                data[i] = static_cast<uint16_t>(bits >> 16);
            }
        }

        // The rotating slots to request for `slots` plain ones when `rounds` rewrite rounds run.
        inline size_t rewriteRotatingSlots(size_t slots, int rounds)
        {
            return rounds > 0 ? std::max(slots, kRewriteMinSlots) : slots;
        }

        // Empty when `slots` rotating slots can run the rounds: 2 to kRewriteShiftSlots.
        inline std::string rewriteSlotsError(size_t slots)
        {
            if(slots >= 2 && slots <= kRewriteShiftSlots)
                return "";
            return "--fused-a2a-rewrite-b needs 2 to " + std::to_string(kRewriteShiftSlots)
                   + " rotating slots, got " + std::to_string(slots)
                   + "; set --num-syncs-per-benchmark, --num-enqueues-per-sync and "
                     "--rotating-buffer-size";
        }

        // The rotating slots of `launches` consecutive launches from launch number `first`.
        inline std::vector<size_t> rewriteLaunchSlots(size_t first, size_t launches, size_t slots)
        {
            std::vector<size_t> out;
            for(size_t j = 0; j < launches; j++)
                out.push_back((first + j) % slots);
            return out;
        }
    } // namespace Client
} // namespace TensileLite
