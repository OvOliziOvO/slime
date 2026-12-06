#pragma once

#include <array>

namespace bitmap_scan {

constexpr int phase_step = 1 << 17;
constexpr int row_width = 128;
constexpr int x_tile = row_width - 16;
constexpr int z_tile = 1024;
constexpr uint64_t mask48 = (1ULL << 48) - 1;
constexpr uint64_t seed_xor = 0x5e434e432ULL;
constexpr std::array<int, 17> radius = {2, 4, 5, 6, 7, 7, 8, 8, 8, 8, 8, 7, 7, 6, 5, 4, 2};

static uint64_t term_x(uint32_t x) {
    return uint64_t(int32_t(x * x * 0x4c1906U)) + uint64_t(int32_t(x * 0x5ac0dbU));
}

static uint64_t term_z(uint32_t z, uint64_t seed) {
    return seed + uint64_t(int32_t(z * z)) * 0x4307a7ULL + uint64_t(int32_t(z * 0x5f24fU));
}

struct Terms {
    std::vector<uint32_t> low_x, high_x;
    std::vector<uint64_t> z;

    Terms(uint64_t seed, int64_t xmin, int64_t zmin, int width)
        : low_x(width + row_width), high_x(width + row_width), z(width + 20) {
        for (int offset = 0; offset < width + row_width; ++offset) {
            const uint64_t x = term_x(uint32_t(xmin - 8 + offset));
            low_x[offset] = uint16_t(x);
            high_x[offset] = uint32_t(x >> 16);
        }
        for (int offset = 0; offset < width + 20; ++offset)
            z[offset] = term_z(uint32_t(zmin - 8 + offset), seed) & mask48;
    }
};

struct RejectedDraws {
    std::vector<uint64_t> targets;
    std::array<uint32_t, 65537> bucket;
    std::array<uint16_t, 256> roots;

    RejectedDraws() {
        // Every first 48-bit state that causes nextInt(10) to redraw.
        for (uint64_t first = (1ULL << 48) - (1U << 20); first <= mask48; ++first) {
            if (slime_from_first_lcg(first))
                targets.push_back((((first - 11) * 0xdfe05bcb1365ULL) & mask48) ^ seed_xor);
        }
        std::sort(targets.begin(), targets.end());
        size_t next = 0;
        for (uint32_t i = 0; i < bucket.size(); ++i) {
            while (next < targets.size() && (targets[next] >> 32) < i)
                ++next;
            bucket[i] = uint32_t(next);
        }
        // The derivative of the X polynomial modulo 2^32 is always odd.
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t derivative = 2U * 0x4c1906U * x + 0x5ac0dbU;
            uint32_t inv = 1;
            for (int i = 0; i < 3; ++i)
                inv *= 2U - derivative * inv;
            roots[uint8_t(term_x(x))] = uint16_t((uint32_t(uint8_t(inv)) << 8) | x);
        }
    }

    int32_t x_for(uint32_t term) const {
        const uint16_t entry = roots[uint8_t(term)];
        uint32_t x = uint8_t(entry);
        uint32_t inv = entry >> 8;
        for (uint32_t mask : {0xff00U, 0xffff0000U}) {
            const uint32_t derivative = 2U * 0x4c1906U * x + 0x5ac0dbU;
            inv *= 2U - derivative * inv;
            x += ((term - uint32_t(term_x(x))) * inv) & mask;
        }
        return int32_t(x);
    }
};

static uint64_t center_key(int x, int z) {
    return (uint64_t(uint32_t(z)) << 32) | uint32_t(x);
}

static std::vector<uint64_t> redraw_centers(const Terms& terms, int64_t xmin, int width) {
    static const RejectedDraws redraws;
    std::vector<uint64_t> centers;
    for (int iz = -8; iz < width + 8; ++iz) {
        if ((iz & 255) == 0 && !cpu_scan_ready()) break;
        const uint64_t z = terms.z[iz + 8];
        const uint32_t band = uint32_t(z >> 32);
        // X is a sum of two signed 32-bit terms, spanning at most one
        // bucket on either side of Z, including wrap at 2^48.
        for (uint32_t b : {uint16_t(band - 1), uint16_t(band), uint16_t(band + 1)}) {
            for (uint32_t i = redraws.bucket[b]; i < redraws.bucket[b + 1]; ++i) {
                const uint64_t term = (redraws.targets[i] - z) & mask48;
                const int64_t x = int64_t(redraws.x_for(uint32_t(term)));
                const int64_t ix = x - xmin;
                if (ix < -8 || ix >= width + 8 || (term_x(uint32_t(x)) & mask48) != term) continue;
                for (int rz = std::max(0, iz - 8); rz <= std::min(width - 1, iz + 8); ++rz) {
                    const int dx = radius[rz - iz + 8];
                    for (int rx = std::max<int64_t>(0, ix - dx);
                         rx <= std::min<int64_t>(width - 1, ix + dx); ++rx)
                        centers.push_back(center_key(rx, rz));
                }
            }
        }
    }
    std::sort(centers.begin(), centers.end());
    centers.erase(std::unique(centers.begin(), centers.end()), centers.end());
    return centers;
}

struct Tile {
    int first, width, count;
};

struct Search {
    int64_t xmin, zmin, cx, cz, exclusion_sq;
    int minimum, maximum, capacity;
    const std::vector<uint64_t>& redraws;

    bool in_range(int x, int z) const {
        if (!exclusion_sq) return true;
        const int64_t dx = xmin + x - cx;
        const int64_t dz = zmin + z - cz;
        return dx * dx + dz * dz >= exclusion_sq;
    }

    void record(ChunkHeap& heap, int64_t& found, int x, int z, int score) const {
        ++found;
        retain_chunk(heap, {score, (xmin + x) * 16 + 8, (zmin + z) * 16 + 8}, capacity);
    }
};

static inline __m256i word(int32_t value) { return _mm256_set1_epi32(value); }

static inline int draw_mask(__m256i x, __m256i z, __m256i bias) {
    const __m256i sum = _mm256_xor_si256(_mm256_add_epi32(x, z), word(0x5e434));
    const __m256i rem = _mm256_add_epi32(_mm256_mullo_epi32(sum, word(-969973431)), bias);
    // The bias rotates the unsigned residues by 2^31. The strict cutoff
    // excludes all rejected first draws; those centers are checked separately.
    const __m256i passed = _mm256_cmpgt_epi32(word(int32_t(858993456U ^ 0x80000000U)), rem);
    return _mm256_movemask_ps(_mm256_castsi256_ps(passed));
}

struct Bitmap {
    uint64_t low, high;
};

template<int Phases, int Bands>
static inline void draw_row(const Terms& data, int x, int z, Bitmap* out) {
    __m256i zh[Bands];
    const __m256i zl = word(uint16_t(data.z[z]));
    for (int b = 0; b < Bands; ++b)
        zh[b] = word(uint32_t(data.z[z + b * phase_step] >> 16));
    auto* bytes = reinterpret_cast<unsigned char*>(out);
    for (int i = 0; i < row_width / 8; ++i) {
        const int index = x + 8 * i;
        const auto low_x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&data.low_x[index]));
        const auto sum = _mm256_add_epi32(low_x, zl);
        const auto carry = _mm256_srli_epi32(sum, 16);
        const auto lo = _mm256_xor_si256(_mm256_and_si256(sum, word(0xffff)), word(0xe432));
        const auto lower = _mm256_add_epi32(_mm256_mullo_epi32(lo, word(0xe66d)), word(11));
        const auto w = _mm256_add_epi32(_mm256_mullo_epi32(lo, word(0xdeec)),
                                        _mm256_srli_epi32(lower, 16));
        __m256i hi[Phases];
        for (int p = 0; p < Phases; ++p) {
            const auto input = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(&data.high_x[index + p * phase_step]));
            hi[p] = _mm256_add_epi32(input, carry);
        }
        const auto parity = _mm256_add_epi32(_mm256_add_epi32(hi[0], zh[0]), w);
        const auto phase_b = _mm256_castsi256_ps(_mm256_slli_epi32(parity, 30));
        const int select_a = ~_mm256_movemask_ps(phase_b);
        const auto even_w = _mm256_sub_epi32(w, _mm256_and_si256(parity, word(1)));
        const auto biased_low = _mm256_slli_epi32(_mm256_xor_si256(lo, word(0x8000)), 16);
        const auto bias = _mm256_add_epi32(_mm256_mullo_epi32(even_w, word(int32_t(0xcccccccdU))), biased_low);
        if constexpr (Phases == 1) {
            for (int b = 0; b < Bands; ++b)
                bytes[b * sizeof(Bitmap) + i] = uint8_t(draw_mask(hi[0], zh[b], bias) & ((b % 2) ? ~select_a : select_a));
        } else {
            // X or Z plus 2^17 preserves the low 17 bits of the terms
            // and toggles bit 17. For each X pair just one phase is legal.
            for (int p = 0; p < Phases; p += 2) {
                // The float-typed blend uses only sign bits and does no arithmetic.
                const auto left = _mm256_castsi256_ps(hi[p]);
                const auto right = _mm256_castsi256_ps(hi[p + 1]);
                const auto h0 = _mm256_castps_si256(_mm256_blendv_ps(left, right, phase_b));
                const auto h1 = _mm256_castps_si256(_mm256_blendv_ps(right, left, phase_b));
                for (int b = 0; b < Bands; ++b) {
                    const int legal = (b % 2) ? ~select_a : select_a;
                    const int bits = draw_mask((b % 2) ? h1 : h0, zh[b], bias);
                    bytes[(b * Phases + p) * sizeof(Bitmap) + i] = uint8_t(bits & legal);
                    bytes[(b * Phases + p + 1) * sizeof(Bitmap) + i] = uint8_t(bits & ~legal);
                }
            }
        }
    }
}

static inline int popcount64(uint64_t value) {
#if defined(_MSC_VER)
    return int(__popcnt64(value));
#else
    return __builtin_popcountll(value);
#endif
}

static constexpr uint64_t row_mask(int r) {
    const int dx = radius[r];
    return ((1ULL << (2 * dx + 1)) - 1) << (8 - dx);
}

template<int Offset>
static inline void exact_box(const Search& s, const Bitmap* const* rows, int plane,
                             int ix, int iz, int width, int height, int upper,
                             int x0, int z0, ChunkHeap& heap, int64_t& found) {
    const auto mask_at = [&](int r) {
        const Bitmap& bits = rows[r][plane];
        if constexpr (Offset == 64) return bits.high;
        if constexpr (Offset == 48) return (bits.low >> 48) | (bits.high << 16);
        return bits.low;
    };
    const int bit = ix - Offset;
    // Clip the corners that none of the sixteen footprints can cover.
    // A saturated upper bound can still safely proceed to exact scoring.
    if (upper != 255) {
        for (int r = 0; r < 6; ++r) {
            const int margin = 8 - radius[r];
            const uint64_t strip = (1ULL << margin) - 1;
            const uint64_t corners = (strip | (strip << (20 - margin))) << bit;
            upper -= popcount64(mask_at(r) & corners);
            upper -= popcount64(mask_at(19 - r) & corners);
            if (upper < s.minimum) return;
        }
    }
    for (int dz = 0; dz < std::min(4, height - iz); ++dz) {
        for (int dx = 0; dx < std::min(4, width - ix); ++dx) {
            const int x = x0 + ix + dx;
            const int z = z0 + iz + dz;
            if (!s.in_range(x, z)) continue;
            int score = 0;
#if defined(__GNUC__) && !defined(__clang__)
            #pragma GCC unroll 17
#endif
            for (int r = 0; r < 17; ++r)
                score += popcount64(mask_at(dz + r) & (row_mask(r) << (bit + dx)));
            if (score >= s.minimum && score <= s.maximum &&
                !std::binary_search(s.redraws.begin(), s.redraws.end(), center_key(x, z)))
                s.record(heap, found, x, z, score);
        }
    }
}

struct Counts {
    __m256i lo, hi;
};

template<int Phases, int Bands>
static void scan_tile(const Terms& data, const Search& s, const Tile& x, const Tile& z,
                      ChunkHeap& heap, int64_t& found) {
    constexpr int packs = (Phases * Bands + 1) / 2;
    alignas(32) Bitmap rows[20][packs * 2]{};
    const Bitmap* history[40];
    for (int r = 0; r < 20; ++r) history[r] = history[r + 20] = rows[r];
    Counts rolling[packs]{}, old[5][packs]{};
    const __m256i nibble = _mm256_set1_epi8(15);
    const __m256i threshold = _mm256_set1_epi8(char(s.minimum));
    const __m256i zero = _mm256_setzero_si256();
    const __m256i count = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
                                            0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    int slot = 0;
    for (int iz = -16; iz < z.width; iz += 4) {
        for (int r = 0; r < 4; ++r)
            draw_row<Phases, Bands>(data, x.first, z.first + iz + 16 + r, rows[slot * 4 + r]);
        const int next = slot == 4 ? 0 : slot + 1;
        const auto* window = history + next * 4;
        for (int pack = 0; pack < packs; ++pack) {
            __m256i fresh_lo = zero, fresh_hi = zero;
            for (int r = 0; r < 4; ++r) {
                const auto bits = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(rows[slot * 4 + r] + pack * 2));
                const auto lo = _mm256_and_si256(bits, nibble);
                const auto hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), nibble);
                fresh_lo = _mm256_add_epi8(fresh_lo, _mm256_shuffle_epi8(count, lo));
                fresh_hi = _mm256_add_epi8(fresh_hi, _mm256_shuffle_epi8(count, hi));
            }
            Counts& sum = rolling[pack];
            Counts& prior = old[slot][pack];
            sum.lo = _mm256_add_epi8(sum.lo, _mm256_sub_epi8(fresh_lo, prior.lo));
            sum.hi = _mm256_add_epi8(sum.hi, _mm256_sub_epi8(fresh_hi, prior.hi));
            prior = {fresh_lo, fresh_hi};
            if (iz < 0) continue;

            // Five adjacent four-column boxes cover a 4x4 set of centers.
            const auto both = _mm256_add_epi8(sum.lo, sum.hi);
            const auto four = _mm256_adds_epu8(both, _mm256_srli_si256(both, 1));
            const auto even = _mm256_adds_epu8(four, _mm256_srli_si256(sum.lo, 2));
            const auto odd = _mm256_adds_epu8(sum.hi, _mm256_srli_si256(four, 1));
            const uint32_t ok_even = uint32_t(_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_subs_epu8(threshold, even), zero))) & 0x3fff3fffU;
            const uint32_t ok_odd = uint32_t(_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_subs_epu8(threshold, odd), zero))) & 0x3fff3fffU;
            if (!(ok_even | ok_odd)) continue;

            alignas(32) uint8_t bounds[2][32];
            _mm256_store_si256(reinterpret_cast<__m256i*>(bounds[0]), even);
            _mm256_store_si256(reinterpret_cast<__m256i*>(bounds[1]), odd);
            uint32_t flags[2] = {ok_even, ok_odd};
            for (int part = 0; part < 2; ++part) {
                for (uint32_t mask = flags[part]; mask; mask &= mask - 1) {
                    const int bit = ctz32(mask);
                    const int ix = (bit % 16) * 8 + part * 4;
                    if (ix >= x.width) continue;
                    const int plane = pack * 2 + bit / 16;
                    const int x0 = x.first + (plane % Phases) * phase_step;
                    const int z0 = z.first + (plane / Phases) * phase_step;
                    const int upper = bounds[part][bit];
                    if (ix < 48)
                        exact_box<0>(s, window, plane, ix, iz, x.width, z.width, upper, x0, z0, heap, found);
                    else if (ix < 64)
                        exact_box<48>(s, window, plane, ix, iz, x.width, z.width, upper, x0, z0, heap, found);
                    else
                        exact_box<64>(s, window, plane, ix, iz, x.width, z.width, upper, x0, z0, heap, found);
                }
            }
        }
        slot = next;
    }
}

template<int Phases>
static void scan_bands(const Terms& data, const Search& s, const Tile& x, const Tile& z,
                       ChunkHeap& heap, int64_t& found) {
    switch (z.count) {
        case 15: scan_tile<Phases, 15>(data, s, x, z, heap, found); break;
        case 14: scan_tile<Phases, 14>(data, s, x, z, heap, found); break;
        case 8: scan_tile<Phases, 8>(data, s, x, z, heap, found); break;
        case 4: scan_tile<Phases, 4>(data, s, x, z, heap, found); break;
        case 2: scan_tile<Phases, 2>(data, s, x, z, heap, found); break;
        default: scan_tile<Phases, 1>(data, s, x, z, heap, found); break;
    }
}

static void run(int64_t seed, int width, int64_t xmin, int64_t zmin, int64_t cx, int64_t cz,
                int64_t exclusion_sq, int minimum, int maximum, int capacity,
                ChunkHeap& global, int64_t& total) {
    if (!cpu_scan_ready()) return;
    const Terms data(seed, xmin, zmin, width);
    const auto redraws = redraw_centers(data, xmin, width);
    if (!cpu_scan_ready()) return;
    const Search s{ xmin, zmin, cx, cz, exclusion_sq, minimum, maximum, capacity, redraws};

    std::vector<Tile> xs, zs;
    int x0 = 0;
    for (int phases : {4, 2, 1}) {
        const int section = phases * phase_step;
        while (x0 < width && (phases == 1 || x0 + section <= width)) {
            const int length = std::min(phase_step, width - x0);
            for (int x = 0; x < length; x += x_tile)
                xs.push_back({x0 + x, std::min(x_tile, length - x), phases});
            x0 += length * phases;
        }
    }
    const int periods = width / phase_step;
    const int tail = width % phase_step;
    for (const Tile region : {Tile{0, tail, periods + 1}, Tile{tail, phase_step - tail, periods}}) {
        int remaining = region.count, offset = region.first;
        while (remaining > 0) {
            const int bands = remaining >= 29 ? 15 : remaining >= 14 ? 14
                : remaining >= 8 ? 8 : remaining >= 4 ? 4 : remaining >= 2 ? 2 : 1;
            for (int z = 0; z < region.width; z += z_tile)
                zs.push_back({offset + z, std::min(z_tile, region.width - z), bands});
            offset += bands * phase_step;
            remaining -= bands;
        }
    }

    const int64_t tile_count = int64_t(xs.size()) * zs.size();
    const int64_t job_count = tile_count + (redraws.size() + 255) / 256;
    constexpr int grain = 8;
    std::atomic<int64_t> jobs{0};
    #pragma omp parallel
    {
        ChunkHeap heap;
        int64_t found = 0;
        while (cpu_scan_ready()) {
            const int64_t first = jobs.fetch_add(grain, std::memory_order_relaxed);
            if (first >= job_count) break;
            if (((first / grain) & 255) == 0)
                cpu_scan_progress(1 + int(first * 79 / job_count));
            for (int64_t job = first; job < std::min(first + grain, job_count) && cpu_scan_ready(); ++job) {
                if (job < tile_count) {
                    const Tile& x = xs[job % xs.size()];
                    const Tile& z = zs[job / xs.size()];
                    switch (x.count) {
                        case 4: scan_bands<4>(data, s, x, z, heap, found); break;
                        case 2: scan_bands<2>(data, s, x, z, heap, found); break;
                        default: scan_bands<1>(data, s, x, z, heap, found); break;
                    }
                    continue;
                }
                const size_t begin = (job - tile_count) * 256;
                const size_t end = std::min(begin + 256, redraws.size());
                for (size_t i = begin; i < end; ++i) {
                    const int x = uint32_t(redraws[i]);
                    const int z = redraws[i] >> 32;
                    if (!s.in_range(x, z)) continue;
                    int score = 0;
                    for (int rz = -8; rz <= 8; ++rz) {
                        const int dx = radius[rz + 8];
                        for (int rx = -dx; rx <= dx; ++rx)
                            score += checkSlime(seed, xmin + x + rx, zmin + z + rz);
                    }
                    if (score >= minimum && score <= maximum) s.record(heap, found, x, z, score);
                }
            }
        }
        #pragma omp critical
        {
            total += found;
            while (!heap.empty()) {
                retain_chunk(global, heap.top(), capacity);
                heap.pop();
            }
        }
    }
}

}  // namespace bitmap_scan
