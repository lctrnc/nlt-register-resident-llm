#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Interleaved median-of-21 ARMv8 NEON (vqtbl1q_s8 + vdotq_s32) single-thread decode benchmark
// Target: Snapdragon 8 Gen 2 (Galaxy Z Fold 5) or any AArch64 CPU (Termux / Cxxdroid)
// Compile in Termux:
//   clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 nlt_arm_neon_bench.cpp -o nlt_arm_neon_bench && ./nlt_arm_neon_bench
// Compile in Cxxdroid:
//   Settings -> Compiler arguments -> add: -O3 -march=armv8.2-a+dotprod -std=c++17

static inline float dot_fp32_neon(const float* __restrict a, const float* __restrict b, int d) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < d; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
}

static inline int32_t dot_nibble4_neon(const uint8_t* __restrict wp, const int8_t* __restrict hq, int8x16_t v_lut, int d) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    for (int b = 0; b < d; b += 64) {
        uint8x16_t p0 = vld1q_u8(wp + (b >> 1));
        uint8x16_t p1 = vld1q_u8(wp + (b >> 1) + 16);

        int8x16_t w0_lo = vqtbl1q_s8(v_lut, vandq_u8(p0, mask_lo));
        int8x16_t w0_hi = vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4));
        int8x16_t w1_lo = vqtbl1q_s8(v_lut, vandq_u8(p1, mask_lo));
        int8x16_t w1_hi = vqtbl1q_s8(v_lut, vshrq_n_u8(p1, 4));

        int8x16_t x0 = vld1q_s8(hq + b);
        int8x16_t x1 = vld1q_s8(hq + b + 16);
        int8x16_t x2 = vld1q_s8(hq + b + 32);
        int8x16_t x3 = vld1q_s8(hq + b + 48);

#ifdef __ARM_FEATURE_DOTPROD
        acc0 = vdotq_s32(acc0, w0_lo, x0);
        acc1 = vdotq_s32(acc1, w0_hi, x1);
        acc0 = vdotq_s32(acc0, w1_lo, x2);
        acc1 = vdotq_s32(acc1, w1_hi, x3);
#else
        int16x8_t m0 = vmull_s8(vget_low_s8(w0_lo), vget_low_s8(x0));
        m0 = vmlal_high_s8(m0, w0_lo, x0);
        int16x8_t m1 = vmull_s8(vget_low_s8(w0_hi), vget_low_s8(x1));
        m1 = vmlal_high_s8(m1, w0_hi, x1);
        int16x8_t m2 = vmull_s8(vget_low_s8(w1_lo), vget_low_s8(x2));
        m2 = vmlal_high_s8(m2, w1_lo, x2);
        int16x8_t m3 = vmull_s8(vget_low_s8(w1_hi), vget_low_s8(x3));
        m3 = vmlal_high_s8(m3, w1_hi, x3);
        acc0 = vpadalq_s16(acc0, vaddq_s16(m0, m1));
        acc1 = vpadalq_s16(acc1, vaddq_s16(m2, m3));
#endif
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

static inline int32_t dot_int8_neon(const int8_t* __restrict wi, const int8_t* __restrict hq, int d) {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    for (int b = 0; b < d; b += 64) {
        int8x16_t w0 = vld1q_s8(wi + b),      x0 = vld1q_s8(hq + b);
        int8x16_t w1 = vld1q_s8(wi + b + 16), x1 = vld1q_s8(hq + b + 16);
        int8x16_t w2 = vld1q_s8(wi + b + 32), x2 = vld1q_s8(hq + b + 32);
        int8x16_t w3 = vld1q_s8(wi + b + 48), x3 = vld1q_s8(hq + b + 48);
#ifdef __ARM_FEATURE_DOTPROD
        acc0 = vdotq_s32(acc0, w0, x0);
        acc1 = vdotq_s32(acc1, w1, x1);
        acc0 = vdotq_s32(acc0, w2, x2);
        acc1 = vdotq_s32(acc1, w3, x3);
#else
        int16x8_t m0 = vmlal_high_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)), w0, x0);
        int16x8_t m1 = vmlal_high_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(x1)), w1, x1);
        int16x8_t m2 = vmlal_high_s8(vmull_s8(vget_low_s8(w2), vget_low_s8(x2)), w2, x2);
        int16x8_t m3 = vmlal_high_s8(vmull_s8(vget_low_s8(w3), vget_low_s8(x3)), w3, x3);
        acc0 = vpadalq_s16(acc0, vaddq_s16(m0, m1));
        acc1 = vpadalq_s16(acc1, vaddq_s16(m2, m3));
#endif
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

struct LayerShape { int in_d, out_d; };

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void run_arch(const std::string& name, const std::vector<LayerShape>& layers) {
    size_t total_w = 0, total_rows = 0;
    int max_d = 0;
    for (auto& L : layers) {
        total_w += (size_t)L.in_d * L.out_d;
        total_rows += (size_t)L.out_d;
        max_d = std::max(max_d, std::max(L.in_d, L.out_d));
    }

    std::vector<float> W_fp32(total_w, 0.01f);
    std::vector<int8_t> W_int8(total_w, 7);
    std::vector<uint8_t> W_nib4(total_w / 2, 0x77);
    std::vector<float> row_scales(total_rows, 0.004f);
    std::vector<float> x_f32(max_d), y_out(max_d);
    std::vector<int8_t> x_i8(max_d);
    for (int i = 0; i < max_d; ++i) { x_f32[i] = 0.02f * ((i % 17) - 8); x_i8[i] = (int8_t)((i % 17) - 8); }

    std::vector<int8_t> luts(layers.size() * 16);
    for (size_t m = 0; m < layers.size(); ++m)
        for (int k = 0; k < 16; ++k) luts[m * 16 + k] = (int8_t)((k - 8) * 14);

    size_t lora16_p = 0;
    for (auto& L : layers) lora16_p += 16ULL * std::max(L.in_d, L.out_d);
    std::vector<float> A_buf(lora16_p, 0.005f), B_buf(lora16_p, 0.005f);
    alignas(16) float h_r[16];
    volatile float sink = 0.0f;

    const int WARMUP = 3, N_ITERS = 15;
    std::vector<double> t_fp32, t_int8, t_nlt, t_r1, t_r4, t_r8, t_r16;

    auto run_fp32 = [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0;
        for (auto& L : layers) {
            for (int o = 0; o < L.out_d; ++o) y_out[o] = dot_fp32_neon(&W_fp32[off + (size_t)o * L.in_d], x_f32.data(), L.in_d);
            off += (size_t)L.in_d * L.out_d; sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };
    auto run_int8 = [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0, roff = 0;
        for (auto& L : layers) {
            for (int o = 0; o < L.out_d; ++o) y_out[o] = row_scales[roff + o] * (float)dot_int8_neon(&W_int8[off + (size_t)o * L.in_d], x_i8.data(), L.in_d);
            off += (size_t)L.in_d * L.out_d; roff += L.out_d; sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };
    auto run_nlt = [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0, roff = 0;
        for (size_t m = 0; m < layers.size(); ++m) {
            auto& L = layers[m];
            int8x16_t vl = vld1q_s8(&luts[m * 16]);
            for (int o = 0; o < L.out_d; ++o)
                y_out[o] = row_scales[roff + o] * (float)dot_nibble4_neon(&W_nib4[off + (size_t)o * (L.in_d >> 1)], x_i8.data(), vl, L.in_d);
            off += ((size_t)L.in_d * L.out_d) >> 1; roff += L.out_d; sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };
    auto run_qlora = [&](int r) {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0, roff = 0, loff = 0;
        for (size_t m = 0; m < layers.size(); ++m) {
            auto& L = layers[m];
            int8x16_t vl = vld1q_s8(&luts[m * 16]);
            for (int k = 0; k < r; ++k) h_r[k] = dot_fp32_neon(&A_buf[loff + (size_t)k * L.in_d], x_f32.data(), L.in_d);
            for (int o = 0; o < L.out_d; ++o) {
                float y = row_scales[roff + o] * (float)dot_nibble4_neon(&W_nib4[off + (size_t)o * (L.in_d >> 1)], x_i8.data(), vl, L.in_d);
                for (int k = 0; k < r; ++k) y += h_r[k] * B_buf[loff + (size_t)k * L.out_d + o];
                y_out[o] = y;
            }
            off += ((size_t)L.in_d * L.out_d) >> 1; roff += L.out_d; loff += (size_t)r * std::max(L.in_d, L.out_d); sink += y_out[0];
        }
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    };

    for (int it = 0; it < WARMUP + N_ITERS; ++it) { double a = run_fp32(); if (it >= WARMUP) t_fp32.push_back(a); }
    for (int it = 0; it < WARMUP + N_ITERS; ++it) { double b = run_int8(); if (it >= WARMUP) t_int8.push_back(b); }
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
    std::cout << "\n=== " << name << " (" << layers.size() << " matrices, " << total_w << " weights, ARMv8 NEON) ===\n";
    std::cout << "FP32 NEON       | " << m_fp32 << " ms/tok | " << (1000.0/m_fp32) << " tok/s | 1.00x\n";
    std::cout << "INT8 NEON       | " << m_int8 << " ms/tok | " << (1000.0/m_int8) << " tok/s | " << (m_fp32/m_int8) << "x\n";
    std::cout << "4-bit vtbl+NLT  | " << m_nlt  << " ms/tok | " << (1000.0/m_nlt)  << " tok/s | " << (m_fp32/m_nlt)  << "x | +0.00%\n";
    std::cout << "4-bit + QLoRA 1 | " << m_r1   << " ms/tok | " << (1000.0/m_r1)   << " tok/s | " << (m_fp32/m_r1)   << "x | +" << (100.0*(m_r1-m_nlt)/m_nlt)  << "%\n";
    std::cout << "4-bit + QLoRA 4 | " << m_r4   << " ms/tok | " << (1000.0/m_r4)   << " tok/s | " << (m_fp32/m_r4)   << "x | +" << (100.0*(m_r4-m_nlt)/m_nlt)  << "%\n";
    std::cout << "4-bit + QLoRA 8 | " << m_r8   << " ms/tok | " << (1000.0/m_r8)   << " tok/s | " << (m_fp32/m_r8)   << "x | +" << (100.0*(m_r8-m_nlt)/m_nlt)  << "%\n";
    std::cout << "4-bit + QLoRA16 | " << m_r16  << " ms/tok | " << (1000.0/m_r16)  << " tok/s | " << (m_fp32/m_r16)  << "x | +" << (100.0*(m_r16-m_nlt)/m_nlt) << "%\n";
}

int main() {
#ifdef __ARM_FEATURE_DOTPROD
    std::cout << "[ARMv8 NEON] DOTPROD (vdotq_s32 / sdot) = ENABLED\n";
#else
    std::cout << "[ARMv8 NEON] DOTPROD = OFF (add -march=armv8.2-a+dotprod for max speed!)\n";
#endif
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
    run_arch("GPT-2-124M", gpt2);
    run_arch("SmolLM2-135M-Llama", llama);
    return 0;
}
