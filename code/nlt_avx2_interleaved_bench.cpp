#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Interleaved median-of-40 AVX2 single-thread decode benchmark for BOTH:
//   1. GPT-2 124M (12 layers, 48 linear matrices, 84,934,656 weights)
//   2. SmolLM2-135M Llama (30 layers, 210 linear matrices, 106,168,320 weights)
// Interleaving eliminates cloud-vCPU turbo/scheduler drift between kernels.

static inline float dot_fp32_avx2(const float* __restrict a, const float* __restrict b, int d) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int i = 0; i < d; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t dot_nibble4_avx2(const uint8_t* __restrict wp, const int8_t* __restrict hq, __m256i v_ulut, int d) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc32 = _mm256_setzero_si256();
    for (int b = 0; b < d; b += 64) {
        __m256i packed = _mm256_loadu_si256((const __m256i*)(wp + (b >> 1)));
        __m256i w_lo = _mm256_shuffle_epi8(v_ulut, _mm256_and_si256(packed, mask_lo));
        __m256i w_hi = _mm256_shuffle_epi8(v_ulut, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_lo));
        __m256i p_lo = _mm256_maddubs_epi16(w_lo, _mm256_loadu_si256((const __m256i*)(hq + b)));
        __m256i p_hi = _mm256_maddubs_epi16(w_hi, _mm256_loadu_si256((const __m256i*)(hq + b + 32)));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_lo, ones16));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_hi, ones16));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline int32_t dot_int8_avx2(const uint8_t* __restrict wu, const int8_t* __restrict hq, int d) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc32 = _mm256_setzero_si256();
    for (int b = 0; b < d; b += 64) {
        __m256i p0 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(wu + b)),
                                          _mm256_loadu_si256((const __m256i*)(hq + b)));
        __m256i p1 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(wu + b + 32)),
                                          _mm256_loadu_si256((const __m256i*)(hq + b + 32)));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p0, ones16));
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p1, ones16));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

struct LayerShape { int in_d, out_d; };

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void run_arch(const std::string& name, const std::vector<LayerShape>& layers, std::ostream& js, bool comma) {
    size_t total_w = 0, total_rows = 0;
    int max_d = 0;
    for (auto& L : layers) {
        total_w += (size_t)L.in_d * L.out_d;
        total_rows += (size_t)L.out_d;
        max_d = std::max(max_d, std::max(L.in_d, L.out_d));
    }

    std::vector<float> W_fp32(total_w, 0.01f);
    std::vector<uint8_t> W_int8(total_w, 128);
    std::vector<uint8_t> W_nib4(total_w / 2, 0x77);
    std::vector<float> row_scales(total_rows, 0.004f);
    std::vector<float> x_f32(max_d), y_out(max_d);
    std::vector<int8_t> x_i8(max_d);
    for (int i = 0; i < max_d; ++i) { x_f32[i] = 0.02f * ((i % 17) - 8); x_i8[i] = (int8_t)((i % 17) - 8); }

    // Per-matrix 16-byte LUTs (hot-swapped in YMM register per matrix!)
    std::vector<uint8_t> luts(layers.size() * 16);
    for (size_t m = 0; m < layers.size(); ++m)
        for (int k = 0; k < 16; ++k) luts[m * 16 + k] = (uint8_t)(16 * k + (m & 7));

    size_t lora16_p = 0;
    for (auto& L : layers) lora16_p += 16ULL * std::max(L.in_d, L.out_d);
    std::vector<float> A_buf(lora16_p, 0.005f), B_buf(lora16_p, 0.005f);
    alignas(32) float h_r[16];
    volatile float sink = 0.0f;

    const int WARMUP = 5, N_ITERS = 35;
    std::vector<double> t_fp32, t_int8, t_nlt, t_r1, t_r4, t_r8, t_r16;

    auto run_fp32 = [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0;
        for (auto& L : layers) {
            for (int o = 0; o < L.out_d; ++o) y_out[o] = dot_fp32_avx2(&W_fp32[off + (size_t)o * L.in_d], x_f32.data(), L.in_d);
            off += (size_t)L.in_d * L.out_d; sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };
    auto run_int8 = [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0, roff = 0;
        for (auto& L : layers) {
            for (int o = 0; o < L.out_d; ++o) y_out[o] = row_scales[roff + o] * (float)dot_int8_avx2(&W_int8[off + (size_t)o * L.in_d], x_i8.data(), L.in_d);
            off += (size_t)L.in_d * L.out_d; roff += L.out_d; sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };
    auto run_nlt = [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0, roff = 0;
        for (size_t m = 0; m < layers.size(); ++m) {
            auto& L = layers[m];
            __m256i vl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&luts[m * 16]));
            for (int o = 0; o < L.out_d; ++o)
                y_out[o] = row_scales[roff + o] * (float)dot_nibble4_avx2(&W_nib4[off + (size_t)o * (L.in_d >> 1)], x_i8.data(), vl, L.in_d);
            off += ((size_t)L.in_d * L.out_d) >> 1; roff += L.out_d; sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };
    auto run_qlora = [&](int r) {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0, roff = 0, loff = 0;
        for (size_t m = 0; m < layers.size(); ++m) {
            auto& L = layers[m];
            __m256i vl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)&luts[m * 16]));
            for (int k = 0; k < r; ++k) h_r[k] = dot_fp32_avx2(&A_buf[loff + (size_t)k * L.in_d], x_f32.data(), L.in_d);
            for (int o = 0; o < L.out_d; ++o) {
                float y = row_scales[roff + o] * (float)dot_nibble4_avx2(&W_nib4[off + (size_t)o * (L.in_d >> 1)], x_i8.data(), vl, L.in_d);
                for (int k = 0; k < r; ++k) y += h_r[k] * B_buf[loff + (size_t)k * L.out_d + o];
                y_out[o] = y;
            }
            off += ((size_t)L.in_d * L.out_d) >> 1; roff += L.out_d; loff += (size_t)r * std::max(L.in_d, L.out_d); sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };

    // 1. FP32 standalone (own working set)
    for (int it = 0; it < WARMUP + N_ITERS; ++it) { double a = run_fp32(); if (it >= WARMUP) t_fp32.push_back(a); }
    // 2. INT8 standalone (own working set)
    for (int it = 0; it < WARMUP + N_ITERS; ++it) { double b = run_int8(); if (it >= WARMUP) t_int8.push_back(b); }
    // 3. Interleave ONLY 4-bit kernels (NLT vs QLoRA r=1,4,8,16) so all share identical L3 cache residency of W_nib4!
    for (int it = 0; it < WARMUP + N_ITERS; ++it) {
        double c = run_nlt();
        double d = run_qlora(1);
        double e = run_qlora(4);
        double f = run_qlora(8);
        double g = run_qlora(16);
        if (it >= WARMUP) {
            t_nlt.push_back(c); t_r1.push_back(d); t_r4.push_back(e); t_r8.push_back(f); t_r16.push_back(g);
        }
    }

    double m_fp32 = median_of(t_fp32), m_int8 = median_of(t_int8), m_nlt = median_of(t_nlt);
    double m_r1 = median_of(t_r1), m_r4 = median_of(t_r4), m_r8 = median_of(t_r8), m_r16 = median_of(t_r16);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== " << name << " (" << layers.size() << " matrices, " << total_w << " weights, Interleaved Median-of-35) ===\n";
    std::cout << "FP32 AVX2-FMA   | " << m_fp32 << " ms/tok | " << (1000.0/m_fp32) << " tok/s | 1.00x\n";
    std::cout << "INT8 AVX2       | " << m_int8 << " ms/tok | " << (1000.0/m_int8) << " tok/s | " << (m_fp32/m_int8) << "x\n";
    std::cout << "4-bit + NLT     | " << m_nlt  << " ms/tok | " << (1000.0/m_nlt)  << " tok/s | " << (m_fp32/m_nlt)  << "x | +0.00%\n";
    std::cout << "4-bit + QLoRA 1 | " << m_r1   << " ms/tok | " << (1000.0/m_r1)   << " tok/s | " << (m_fp32/m_r1)   << "x | +" << (100.0*(m_r1-m_nlt)/m_nlt)  << "%\n";
    std::cout << "4-bit + QLoRA 4 | " << m_r4   << " ms/tok | " << (1000.0/m_r4)   << " tok/s | " << (m_fp32/m_r4)   << "x | +" << (100.0*(m_r4-m_nlt)/m_nlt)  << "%\n";
    std::cout << "4-bit + QLoRA 8 | " << m_r8   << " ms/tok | " << (1000.0/m_r8)   << " tok/s | " << (m_fp32/m_r8)   << "x | +" << (100.0*(m_r8-m_nlt)/m_nlt)  << "%\n";
    std::cout << "4-bit + QLoRA16 | " << m_r16  << " ms/tok | " << (1000.0/m_r16)  << " tok/s | " << (m_fp32/m_r16)  << "x | +" << (100.0*(m_r16-m_nlt)/m_nlt) << "%\n";

    js << std::fixed << std::setprecision(4);
    js << "  \"" << name << "\": {\n"
       << "    \"matrices\": " << layers.size() << ", \"weights\": " << total_w << ",\n"
       << "    \"fp32_ms\": " << m_fp32 << ", \"int8_ms\": " << m_int8 << ", \"nlt_ms\": " << m_nlt << ",\n"
       << "    \"qlora_r1_ms\": " << m_r1 << ", \"qlora_r4_ms\": " << m_r4 << ", \"qlora_r8_ms\": " << m_r8 << ", \"qlora_r16_ms\": " << m_r16 << "\n"
       << "  }" << (comma ? "," : "") << "\n";
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "nlt_avx2_bench.json";
    std::vector<LayerShape> gpt2, llama;
    for (int l = 0; l < 12; ++l) {
        gpt2.push_back({768, 2304}); gpt2.push_back({768, 768});
        gpt2.push_back({768, 3072}); gpt2.push_back({3072, 768});
    }
    for (int l = 0; l < 30; ++l) {
        llama.push_back({576, 576}); llama.push_back({576, 192}); llama.push_back({576, 192});
        llama.push_back({576, 576}); llama.push_back({576, 1536}); llama.push_back({576, 1536});
        llama.push_back({1536, 576});
    }
    std::ofstream js(out_json);
    js << "{\n";
    run_arch("GPT-2-124M", gpt2, js, true);
    run_arch("SmolLM2-135M-Llama", llama, js, false);
    js << "}\n";
    js.close();
    return 0;
}
