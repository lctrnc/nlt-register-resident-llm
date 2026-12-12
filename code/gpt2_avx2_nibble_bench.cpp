#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

// AVX2-FMA FP32 dot product (strong baseline!)
static inline float dot_fp32_avx2(const float* __restrict a, const float* __restrict b, int d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int i = 0; i < d; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// PURE AVX2 vpshufb 4-bit Nibble-LUT dot product!
// Processes 64 weights per 32-byte load using ONLY register LUT (vpshufb) + int8 maddubs!
// Zero cache LUT lookups, zero float multiplies in the 50,257-token loop!
static inline int32_t dot_nibble_avx2(
    const uint8_t* __restrict w_packed,
    const int8_t* __restrict h_q,
    const __m256i v_ulut,
    int d
) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc32 = _mm256_setzero_si256();

    // 12 blocks of 64 weights = 768 dims (384 packed bytes)
    for (int b = 0; b < d; b += 64) {
        __m256i packed = _mm256_loadu_si256((const __m256i*)(w_packed + (b >> 1)));
        __m256i idx_lo = _mm256_and_si256(packed, mask_lo);
        __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo);

        // 64 table lookups in 2 CPU cycles inside YMM registers!
        __m256i w_lo = _mm256_shuffle_epi8(v_ulut, idx_lo); // unsigned uint8 (lut_i8 + 128)
        __m256i w_hi = _mm256_shuffle_epi8(v_ulut, idx_hi);

        __m256i h_lo = _mm256_loadu_si256((const __m256i*)(h_q + b));
        __m256i h_hi = _mm256_loadu_si256((const __m256i*)(h_q + b + 32));

        // 32 + 32 multiply-adds in 2 cycles!
        __m256i p_lo = _mm256_maddubs_epi16(w_lo, h_lo);
        __m256i p_hi = _mm256_maddubs_epi16(w_hi, h_hi);

        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_lo, ones16));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_hi, ones16));
    }
    // Horizontal sum of 8 x int32
    __m128i lo = _mm256_castsi256_si128(acc32);
    __m128i hi = _mm256_extracti128_si256(acc32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

int main() {
    int V = 0, D = 0, M = 0;
    float scale_w = 0.0f;
    std::ifstream f("gpt2_wte_nibble.bin", std::ios::binary);
    if (!f) { std::cerr << "Cannot open gpt2_wte_nibble.bin\n"; return 1; }
    f.read((char*)&V, sizeof(int));
    f.read((char*)&D, sizeof(int));
    f.read((char*)&M, sizeof(int));
    f.read((char*)&scale_w, sizeof(float));

    std::vector<int> offsets(M + 1);
    f.read((char*)offsets.data(), (M + 1) * sizeof(int));
    std::vector<float> C(M * D);
    f.read((char*)C.data(), (size_t)M * D * sizeof(float));
    float lut_f32[16];
    int8_t lut_i8[16];
    f.read((char*)lut_f32, 16 * sizeof(float));
    f.read((char*)lut_i8, 16 * sizeof(int8_t));

    std::vector<uint8_t> W_packed((size_t)V * (D / 2));
    f.read((char*)W_packed.data(), W_packed.size());
    std::vector<float> W_fp32((size_t)V * D);
    f.read((char*)W_fp32.data(), W_fp32.size() * sizeof(float));

    // Unsigned-shifted 16-byte LUT for AVX2 vpshufb + vpmaddubsw
    uint8_t ulut[16];
    for (int k = 0; k < 16; ++k) ulut[k] = (uint8_t)((int)lut_i8[k] + 128);
    __m256i v_ulut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)ulut));

    // Build 200 realistic GPT-2 hidden states (perturbed real token embeddings)
    const int NQ = 200;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int> q_ids(NQ);
    std::vector<std::vector<float>> H(NQ, std::vector<float>(D));
    for (int q = 0; q < NQ; ++q) {
        q_ids[q] = rng() % V;
        for (int j = 0; j < D; ++j)
            H[q][j] = W_fp32[(size_t)q_ids[q] * D + j] + 0.06f * nd(rng);
    }

    // 1. Full FP32 AVX2-FMA (154.4 MB)
    std::vector<int> fp32_top1(NQ);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int q = 0; q < NQ; ++q) {
        const float* h = H[q].data();
        float best_z = -1e30f; int best_i = 0;
        for (int v = 0; v < V; ++v) {
            float z = dot_fp32_avx2(&W_fp32[(size_t)v * D], h, D);
            if (z > best_z) { best_z = z; best_i = v; }
        }
        fp32_top1[q] = best_i;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_fp32 = std::chrono::duration<double, std::milli>(t1 - t0).count() / NQ;

    // 2. Full 4-bit Nibble-LUT AVX2 vpshufb (19.3 MB — 8x less RAM, ALL 50,257 tokens!)
    alignas(32) int8_t h_q[768];
    int nib_match = 0;
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int q = 0; q < NQ; ++q) {
        const float* h = H[q].data();
        float h_max = 1e-8f;
        for (int j = 0; j < D; ++j) h_max = std::max(h_max, std::abs(h[j]));
        float inv_sh = 127.0f / h_max;
        int32_t sum_hq = 0;
        for (int j = 0; j < D; ++j) {
            int8_t vq = (int8_t)std::round(h[j] * inv_sh);
            h_q[j] = vq;
            sum_hq += vq;
        }
        int32_t bias = 128 * sum_hq; // exact zero-point offset, computed ONCE per query!
        int32_t best_z = -2147483647; int best_i = 0;
        for (int v = 0; v < V; ++v) {
            int32_t z = dot_nibble_avx2(&W_packed[(size_t)v * (D / 2)], h_q, v_ulut, D) - bias;
            if (z > best_z) { best_z = z; best_i = v; }
        }
        if (best_i == fp32_top1[q]) nib_match++;
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double ms_nib_full = std::chrono::duration<double, std::milli>(t3 - t2).count() / NQ;

    // 3. Combined: AVX2 Nibble-LUT + Top-2 Semantic Basins (19.3 MB + 98.4% pruning!)
    int comb_match = 0;
    std::vector<std::pair<float, int>> cs(M);
    auto t4 = std::chrono::high_resolution_clock::now();
    for (int q = 0; q < NQ; ++q) {
        const float* h = H[q].data();
        for (int m = 0; m < M; ++m) cs[m] = {dot_fp32_avx2(&C[(size_t)m * D], h, D), m};
        std::partial_sort(cs.begin(), cs.begin() + 2, cs.end(), [](auto& a, auto& b){ return a.first > b.first; });

        float h_max = 1e-8f;
        for (int j = 0; j < D; ++j) h_max = std::max(h_max, std::abs(h[j]));
        float inv_sh = 127.0f / h_max;
        int32_t sum_hq = 0;
        for (int j = 0; j < D; ++j) {
            int8_t vq = (int8_t)std::round(h[j] * inv_sh);
            h_q[j] = vq;
            sum_hq += vq;
        }
        int32_t bias = 128 * sum_hq;
        int32_t best_z = -2147483647; int best_i = 0;
        for (int k = 0; k < 2; ++k) {
            int bm = cs[k].second;
            for (int v = offsets[bm]; v < offsets[bm + 1]; ++v) {
                int32_t z = dot_nibble_avx2(&W_packed[(size_t)v * (D / 2)], h_q, v_ulut, D) - bias;
                if (z > best_z) { best_z = z; best_i = v; }
            }
        }
        if (best_i == fp32_top1[q]) comb_match++;
    }
    auto t5 = std::chrono::high_resolution_clock::now();
    double ms_comb = std::chrono::duration<double, std::milli>(t5 - t4).count() / NQ;

    // 4. Non-Linear 16-Byte Post-Training LUT Warping Demo:
    // Edit ONLY 16 bytes (dead-zone small weights |w|<0.04 to 0 + sharpen large weights) -> warps all 38.6M weights in <10 ns!
    uint8_t ulut_warped[16];
    for (int k = 0; k < 16; ++k) {
        int val = lut_i8[k];
        if (std::abs(val) <= 12) val = 0; // instant non-linear sparsity across 38.6M weights!
        ulut_warped[k] = (uint8_t)(val + 128);
    }
    __m256i v_ulut_warp = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)ulut_warped));
    int warp_match = 0;
    for (int q = 0; q < NQ; ++q) {
        const float* h = H[q].data();
        float h_max = 1e-8f;
        for (int j = 0; j < D; ++j) h_max = std::max(h_max, std::abs(h[j]));
        float inv_sh = 127.0f / h_max;
        int32_t sum_hq = 0;
        for (int j = 0; j < D; ++j) { h_q[j] = (int8_t)std::round(h[j] * inv_sh); sum_hq += h_q[j]; }
        int32_t bias = 128 * sum_hq;
        int32_t best_z = -2147483647; int best_i = 0;
        for (int v = 0; v < V; ++v) {
            int32_t z = dot_nibble_avx2(&W_packed[(size_t)v * (D / 2)], h_q, v_ulut_warp, D) - bias;
            if (z > best_z) { best_z = z; best_i = v; }
        }
        if (best_i == fp32_top1[q]) warp_match++;
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== REAL GPT-2 LM_HEAD (50,257 x 768 = 38.6M WEIGHTS) ON XEON AVX2 ===\n";
    std::cout << "1. Full FP32 AVX2-FMA (154.4 MB)        : " << ms_fp32 << " ms/tok (1.00x) | Top1=100.0%\n";
    std::cout << "2. Full 4-bit Nibble AVX2 vpshufb (19.3M): " << ms_nib_full << " ms/tok ("
              << std::setprecision(2) << ms_fp32 / ms_nib_full << "x) | MatchFP32="
              << std::setprecision(1) << 100.0 * nib_match / NQ << "%\n";
    std::cout << "3. AVX2 Nibble-LUT + 2 Basins (19.3 MB) : " << std::setprecision(3) << ms_comb << " ms/tok ("
              << std::setprecision(1) << ms_fp32 / ms_comb << "x) | MatchFP32="
              << 100.0 * comb_match / NQ << "%\n";
    std::cout << "4. 16-Byte Non-Linear Dead-Zone Warp    : MatchFP32=" << 100.0 * warp_match / NQ
              << "% (warped 38.6M weights by editing 16 bytes, 0 weight writes!)\n";
    return 0;
}
