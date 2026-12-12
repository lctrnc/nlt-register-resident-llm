#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

// ============================================================================
// On-Device C++17 NLT Trainer + Live Chat for Qwen2.5-0.5B-Instruct
// - Trains a real 3,360-byte (3.28 KB) 4-bit Nibble-LUT adapter directly on
//   Android / Galaxy Z Fold 5 from any .txt file (exact Theorem 1 index-scatter
//   backpropagation through RMSNorm, RoPE, GQA, SwiGLU, and 16-entry LUTs!)
// - Zero external dependencies (pure C++17 + ARMv8.2-A NEON / x86-64 AVX2)
// - Saves the 3,360-byte .nlt adapter and launches live chat with /base vs /trained
//
// Compile on Galaxy Z Fold 5 (Cxxdroid or Termux):
//   clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread train_nlt_qwen05_neon.cpp -o ~/train_nlt_qwen05
// ============================================================================

static constexpr int N_LAYERS  = 24;
static constexpr int D_MODEL   = 896;
static constexpr int D_INTER   = 4864;
static constexpr int N_HEADS   = 14;
static constexpr int N_KV      = 2;
static constexpr int HEAD_DIM  = 64;
static constexpr int KV_DIM    = N_KV * HEAD_DIM; // 128
static constexpr int VOCAB_SZ  = 151936;
static constexpr int MAX_SEQ   = 512;
static constexpr int N_MATS    = N_LAYERS * 7;    // 168 matrices -> 3,360 B adapter
static constexpr float RMS_EPS = 1e-6f;
static constexpr float ROPE_THETA = 1000000.0f;
static constexpr int TOK_EOS      = 151645;
static constexpr int TOK_IM_START = 151644;

static std::string find_file(const std::string& name, const std::string& alt = "") {
    const char* dirs[] = {
        "/storage/emulated/0/AAPapers/qwen05/",
        "/storage/emulated/0/AAPapers/gptllama/",
        "./",
        "artifacts/file_generation/ttl=63d/intermediate/"
    };
    for (const char* d : dirs) {
        std::string p1 = std::string(d) + name;
        if (std::ifstream(p1, std::ios::binary).good()) return p1;
        if (!alt.empty()) {
            std::string p2 = std::string(d) + alt;
            if (std::ifstream(p2, std::ios::binary).good()) return p2;
        }
    }
    return name;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------- Byte-level BPE Tokenizer ----------
static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

static std::vector<std::string> split_utf8(const std::string& s) {
    std::vector<std::string> res;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
        res.push_back(s.substr(i, len));
        i += len;
    }
    return res;
}

struct QwenTokenizer {
    std::unordered_map<std::string, int> encoder;
    std::vector<std::string> decoder;
    std::unordered_map<std::string, int> bpe_ranks;
    std::string byte_to_u[256];
    std::unordered_map<std::string, uint8_t> u_to_byte;

    bool load(const std::string& vocab_path, const std::string& merges_path) {
        bool in_bs[256] = {false};
        for (int b = '!'; b <= '~'; ++b) in_bs[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) in_bs[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) in_bs[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = in_bs[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            std::string u; append_utf8(u, cp);
            byte_to_u[b] = u;
            u_to_byte[u] = (uint8_t)b;
        }
        std::ifstream vf(vocab_path);
        if (!vf) return false;
        std::string s((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
        decoder.resize(VOCAB_SZ);
        encoder.reserve(160000);
        size_t i = 0, N = s.size();
        while (i < N) {
            while (i < N && s[i] != '"') ++i;
            if (i >= N) break;
            ++i;
            std::string key;
            while (i < N && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < N) {
                    char e = s[++i];
                    if (e == '"' || e == '\\' || e == '/') key.push_back(e);
                    else if (e == 'n') key.push_back('\n');
                    else if (e == 'r') key.push_back('\r');
                    else if (e == 't') key.push_back('\t');
                    else if (e == 'b') key.push_back('\b');
                    else if (e == 'f') key.push_back('\f');
                    else if (e == 'u' && i + 4 < N) {
                        uint32_t cp = (uint32_t)std::stoul(s.substr(i + 1, 4), nullptr, 16);
                        append_utf8(key, cp);
                        i += 4;
                    }
                    ++i;
                } else {
                    key.push_back(s[i++]);
                }
            }
            if (i < N) ++i;
            while (i < N && (s[i] == ' ' || s[i] == ':' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
            int id = 0;
            while (i < N && s[i] >= '0' && s[i] <= '9') { id = id * 10 + (s[i++] - '0'); }
            if (id >= 0 && id < VOCAB_SZ) { encoder[key] = id; decoder[id] = key; }
        }
        std::ifstream mf(merges_path);
        if (!mf) return false;
        bpe_ranks.reserve(160000);
        std::string line;
        int rank = 0;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bpe_ranks[line] = rank++;
        }
        return encoder.size() > 150000;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<std::string> chunks;
        for (size_t i = 0; i < text.size();) {
            std::string c;
            if (text[i] == '\n') { c.push_back(text[i++]); chunks.push_back(c); continue; }
            if (text[i] == ' ') { c.push_back(text[i++]); }
            if (i < text.size() && text[i] != '\n') {
                unsigned char u = (unsigned char)text[i];
                bool is_word = std::isalpha(u) || u >= 0x80;
                bool is_num  = std::isdigit(u);
                if (is_word) {
                    while (i < text.size()) {
                        unsigned char u2 = (unsigned char)text[i];
                        if (std::isalpha(u2) || u2 >= 0x80) c.push_back(text[i++]);
                        else break;
                    }
                } else if (is_num) { c.push_back(text[i++]); }
                else if (text[i] != ' ') { c.push_back(text[i++]); }
            }
            if (!c.empty()) chunks.push_back(c);
        }
        std::vector<int> ids;
        for (const auto& ch : chunks) {
            std::vector<std::string> word;
            for (unsigned char b : ch) word.push_back(byte_to_u[b]);
            while (word.size() > 1) {
                int best_rank = std::numeric_limits<int>::max(), best_pos = -1;
                for (size_t j = 0; j + 1 < word.size(); ++j) {
                    auto it = bpe_ranks.find(word[j] + " " + word[j + 1]);
                    if (it != bpe_ranks.end() && it->second < best_rank) { best_rank = it->second; best_pos = (int)j; }
                }
                if (best_pos < 0) break;
                word[best_pos] += word[best_pos + 1];
                word.erase(word.begin() + best_pos + 1);
            }
            for (const auto& tok : word) {
                auto it = encoder.find(tok);
                if (it != encoder.end()) ids.push_back(it->second);
            }
        }
        return ids;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= VOCAB_SZ || decoder[id].empty()) return "";
        std::string out;
        for (const auto& u : split_utf8(decoder[id])) {
            auto it = u_to_byte.find(u);
            if (it != u_to_byte.end()) out.push_back((char)it->second);
        }
        return out;
    }
};

struct TensorMeta { uint64_t off0, off1; };

static std::unordered_map<std::string, TensorMeta> parse_safetensors_header(std::ifstream& f, uint64_t& data_base) {
    uint64_t hlen = 0;
    f.read((char*)&hlen, 8);
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], hlen);
    data_base = 8 + hlen;
    std::unordered_map<std::string, TensorMeta> map;
    size_t pos = 0;
    while (true) {
        size_t o_pos = hdr.find("\"data_offsets\"", pos);
        if (o_pos == std::string::npos) break;
        size_t brace = hdr.rfind('{', o_pos);
        size_t q2 = hdr.rfind('"', brace);
        size_t q1 = hdr.rfind('"', q2 - 1);
        std::string name = hdr.substr(q1 + 1, q2 - q1 - 1);
        size_t lb = hdr.find('[', o_pos), rb = hdr.find(']', lb);
        std::string offs = hdr.substr(lb + 1, rb - lb - 1);
        size_t comma = offs.find(',');
        TensorMeta m;
        m.off0 = std::stoull(offs.substr(0, comma));
        m.off1 = std::stoull(offs.substr(comma + 1));
        map[name] = m;
        pos = rb + 1;
    }
    return map;
}

static std::vector<float> read_bf16_as_f32(std::ifstream& f, uint64_t base, const TensorMeta& m) {
    size_t n = (m.off1 - m.off0) / 2;
    std::vector<uint16_t> raw(n);
    f.seekg(base + m.off0);
    f.read((char*)raw.data(), m.off1 - m.off0);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f32(raw[i]);
    return v;
}

// ---------- Contiguous 3,360-byte L1D NLT Arena + FP32 Training Copy ----------
struct alignas(64) NLTAdapterArena {
    int8_t  lut_i8[N_MATS][16];
    float   lut_scale[N_MATS];
    uint8_t ulut_u8[N_MATS][16];
    float   lut_f32[N_MATS][16]; // Used during exact FP32 Theorem 1 backpropagation

    void sync_f32_to_i8() {
        for (int m = 0; m < N_MATS; ++m) {
            float max_abs = 1e-8f;
            for (int k = 0; k < 16; ++k) max_abs = std::max(max_abs, std::fabs(lut_f32[m][k]));
            float sc = max_abs / 127.0f;
            lut_scale[m] = sc;
            for (int k = 0; k < 16; ++k) {
                int q = (int)std::lrint(lut_f32[m][k] / sc);
                q = std::max(-127, std::min(127, q));
                lut_i8[m][k] = (int8_t)q;
                ulut_u8[m][k] = (uint8_t)(q + 128);
            }
        }
    }

    bool save_nlt_3360b(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;
        for (int m = 0; m < N_MATS; ++m) {
            out.write((const char*)lut_i8[m], 16);
            out.write((const char*)&lut_scale[m], 4);
        }
        return out.good();
    }
};

struct NibbleMatrix {
    int in_d = 0, out_d = 0, mat_id = 0;
    std::vector<uint8_t> packed;
    std::vector<float>   row_scale;
    std::vector<float>   bias;

    void quantize_from_bf16_rowmajor(const uint16_t* raw_bf16, int out_dim, int in_dim,
                                     int id, NLTAdapterArena& arena, const std::vector<float>* b = nullptr) {
        in_d = in_dim; out_d = out_dim; mat_id = id;
        if (b) bias = *b;
        row_scale.resize(out_d);
        std::vector<float> samp;
        samp.reserve(45000);
        size_t total = (size_t)out_d * in_d;
        size_t step = std::max<size_t>(1, total / 40000);
        std::vector<float> row_buf(in_d);
        size_t flat_idx = 0;
        for (int o = 0; o < out_d; ++o) {
            const uint16_t* rp = raw_bf16 + (size_t)o * in_d;
            float rmax = 1e-8f;
            for (int i = 0; i < in_d; ++i) {
                float v = bf16_to_f32(rp[i]);
                row_buf[i] = v;
                float av = std::fabs(v);
                if (av > rmax) rmax = av;
            }
            row_scale[o] = rmax;
            float inv_r = 1.0f / rmax;
            for (int i = 0; i < in_d; ++i)
                if ((flat_idx++ % step) == 0) samp.push_back(row_buf[i] * inv_r);
        }
        std::sort(samp.begin(), samp.end());
        float lut[16];
        for (int k = 0; k < 16; ++k)
            lut[k] = samp[(size_t)((0.004 + 0.992 * k / 15.0) * (samp.size() - 1))];
        for (int it = 0; it < 8; ++it) {
            double sum[16] = {0}; int cnt[16] = {0};
            for (float v : samp) {
                int best = 0; float bd = std::fabs(v - lut[0]);
                for (int k = 1; k < 16; ++k) { float d = std::fabs(v - lut[k]); if (d < bd) { bd = d; best = k; } }
                sum[best] += v; cnt[best]++;
            }
            for (int k = 0; k < 16; ++k) if (cnt[k] > 0) lut[k] = (float)(sum[k] / cnt[k]);
        }
        std::sort(lut, lut + 16);
        for (int k = 0; k < 16; ++k) arena.lut_f32[mat_id][k] = lut[k];
        float mids[15];
        for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (lut[k] + lut[k + 1]);

        packed.assign((size_t)out_d * (in_d >> 1), 0);
        for (int o = 0; o < out_d; ++o) {
            const uint16_t* rp = raw_bf16 + (size_t)o * in_d;
            uint8_t* dst = &packed[(size_t)o * (in_d >> 1)];
            float inv_r = 1.0f / row_scale[o];
            for (int i = 0; i < in_d; i += 2) {
                float v0 = bf16_to_f32(rp[i]) * inv_r;
                float v1 = bf16_to_f32(rp[i + 1]) * inv_r;
                uint8_t q0 = (uint8_t)(std::upper_bound(mids, mids + 15, v0) - mids);
                uint8_t q1 = (uint8_t)(std::upper_bound(mids, mids + 15, v1) - mids);
                dst[i >> 1] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }

    // Batched FP32 forward for T tokens: Y[T, out_d] = X[T, in_d] @ W^T + bias
    void fwd_batch(const float* X, float* Y, int T, const NLTAdapterArena& arena, int n_threads) const {
        const float* lt = arena.lut_f32[mat_id];
        const bool has_bias = !bias.empty();
        auto worker = [&](int o0, int o1) {
            std::vector<float> wrow(in_d);
            for (int o = o0; o < o1; ++o) {
                const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
                const float rs = row_scale[o];
                for (int i = 0; i < (in_d >> 1); ++i) {
                    uint8_t pk = wp[i];
                    wrow[2 * i]     = rs * lt[pk & 0x0F];
                    wrow[2 * i + 1] = rs * lt[pk >> 4];
                }
                const float bval = has_bias ? bias[o] : 0.0f;
                for (int t = 0; t < T; ++t) {
                    const float* xt = X + (size_t)t * in_d;
                    float acc = bval;
                    for (int i = 0; i < in_d; ++i) acc += xt[i] * wrow[i];
                    Y[(size_t)t * out_d + o] = acc;
                }
            }
        };
        if (n_threads > 1 && out_d >= 256) {
            std::vector<std::thread> ts;
            for (int th = 1; th < n_threads; ++th)
                ts.emplace_back(worker, (out_d * th) / n_threads, (out_d * (th + 1)) / n_threads);
            worker(0, out_d / n_threads);
            for (auto& th : ts) th.join();
        } else {
            worker(0, out_d);
        }
    }

    // Exact Theorem 1 Backward: computes dX[T, in_d] (accumulated) AND g_lut[16] in one pass!
    void bwd_batch(const float* X, const float* dY, float* dX, float g_lut[16],
                   int T, const NLTAdapterArena& arena, int n_threads) const {
        const float* lt = arena.lut_f32[mat_id];
        std::vector<std::vector<float>> dx_priv(n_threads, std::vector<float>((size_t)T * in_d, 0.0f));
        std::vector<std::array<double, 16>> g_priv(n_threads);
        for (int th = 0; th < n_threads; ++th) g_priv[th].fill(0.0);

        auto worker = [&](int th, int o0, int o1) {
            float* dx_loc = dx_priv[th].data();
            double* g_loc = g_priv[th].data();
            std::vector<float> dy_s(T);
            std::vector<float> wrow(in_d);
            std::vector<float> g_row(in_d);
            for (int o = o0; o < o1; ++o) {
                const float rs = row_scale[o];
                for (int t = 0; t < T; ++t) dy_s[t] = dY[(size_t)t * out_d + o] * rs;
                const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
                for (int i = 0; i < (in_d >> 1); ++i) {
                    uint8_t pk = wp[i];
                    wrow[2 * i]     = lt[pk & 0x0F];
                    wrow[2 * i + 1] = lt[pk >> 4];
                }
                // 1. Accumulate dX[t, i] += dy_s[t] * wrow[i]  AND  g_row[i] = sum_t dy_s[t] * X[t, i]
                std::memset(g_row.data(), 0, in_d * sizeof(float));
                for (int t = 0; t < T; ++t) {
                    const float ds = dy_s[t];
                    const float* xt = X + (size_t)t * in_d;
                    float* dxt = dx_loc + (size_t)t * in_d;
                    for (int i = 0; i < in_d; ++i) {
                        dxt[i]   += ds * wrow[i];
                        g_row[i] += ds * xt[i];
                    }
                }
                // 2. Exact Theorem 1 16-bin index-scatter into g_lut[0..15]
                for (int i = 0; i < (in_d >> 1); ++i) {
                    uint8_t pk = wp[i];
                    g_loc[pk & 0x0F] += g_row[2 * i];
                    g_loc[pk >> 4]   += g_row[2 * i + 1];
                }
            }
        };

        std::vector<std::thread> ts;
        for (int th = 1; th < n_threads; ++th)
            ts.emplace_back(worker, th, (out_d * th) / n_threads, (out_d * (th + 1)) / n_threads);
        worker(0, 0, out_d / n_threads);
        for (auto& th : ts) th.join();

        for (int th = 0; th < n_threads; ++th) {
            for (size_t i = 0; i < (size_t)T * in_d; ++i) dX[i] += dx_priv[th][i];
            for (int k = 0; k < 16; ++k) g_lut[k] += (float)g_priv[th][k];
        }
    }

    // Fast single-token INT8 SIMD inference GEMV
    void gemv_range(const int8_t* xq, const int8_t* x_even, const int8_t* x_odd,
                    int32_t x_sum, float x_scale, const NLTAdapterArena& arena,
                    float* y, int o0, int o1) const {
        const float comb_base = arena.lut_scale[mat_id] * x_scale;
        const bool has_bias = !bias.empty();
#if defined(__aarch64__)
        (void)x_even; (void)x_odd; (void)x_sum;
        int8x16_t vlut = vld1q_s8(arena.lut_i8[mat_id]);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        for (int o = o0; o < o1; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
            for (int b = 0; b < in_d; b += 64) {
                uint8x16_t p0 = vld1q_u8(wp + (b >> 1));
                uint8x16_t p1 = vld1q_u8(wp + (b >> 1) + 16);
                int8x16_t w0_lo = vqtbl1q_s8(vlut, vandq_u8(p0, mask_lo));
                int8x16_t w0_hi = vqtbl1q_s8(vlut, vshrq_n_u8(p0, 4));
                int8x16_t w1_lo = vqtbl1q_s8(vlut, vandq_u8(p1, mask_lo));
                int8x16_t w1_hi = vqtbl1q_s8(vlut, vshrq_n_u8(p1, 4));
                int8x16x2_t x01 = vld2q_s8(xq + b);
                int8x16x2_t x23 = vld2q_s8(xq + b + 32);
#ifdef __ARM_FEATURE_DOTPROD
                acc0 = vdotq_s32(acc0, w0_lo, x01.val[0]);
                acc1 = vdotq_s32(acc1, w0_hi, x01.val[1]);
                acc0 = vdotq_s32(acc0, w1_lo, x23.val[0]);
                acc1 = vdotq_s32(acc1, w1_hi, x23.val[1]);
#else
                int16x8_t m0 = vmlal_high_s8(vmull_s8(vget_low_s8(w0_lo), vget_low_s8(x01.val[0])), w0_lo, x01.val[0]);
                int16x8_t m1 = vmlal_high_s8(vmull_s8(vget_low_s8(w0_hi), vget_low_s8(x01.val[1])), w0_hi, x01.val[1]);
                int16x8_t m2 = vmlal_high_s8(vmull_s8(vget_low_s8(w1_lo), vget_low_s8(x23.val[0])), w1_lo, x23.val[0]);
                int16x8_t m3 = vmlal_high_s8(vmull_s8(vget_low_s8(w1_hi), vget_low_s8(x23.val[1])), w1_hi, x23.val[1]);
                acc0 = vpadalq_s16(acc0, vaddq_s16(m0, m1));
                acc1 = vpadalq_s16(acc1, vaddq_s16(m2, m3));
#endif
            }
            float val = (comb_base * row_scale[o]) * (float)vaddvq_s32(vaddq_s32(acc0, acc1));
            y[o] = has_bias ? (val + bias[o]) : val;
        }
#elif defined(__AVX2__)
        (void)xq;
        __m256i vulut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)arena.ulut_u8[mat_id]));
        const __m256i mask_lo = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int o = o0; o < o1; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            __m256i acc32 = _mm256_setzero_si256();
            for (int b = 0; b < (in_d >> 1); b += 32) {
                __m256i pk = _mm256_loadu_si256((const __m256i*)(wp + b));
                __m256i w_lo = _mm256_shuffle_epi8(vulut, _mm256_and_si256(pk, mask_lo));
                __m256i w_hi = _mm256_shuffle_epi8(vulut, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask_lo));
                __m256i p_lo = _mm256_maddubs_epi16(w_lo, _mm256_loadu_si256((const __m256i*)(x_even + b)));
                __m256i p_hi = _mm256_maddubs_epi16(w_hi, _mm256_loadu_si256((const __m256i*)(x_odd + b)));
                acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_lo, ones16));
                acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(p_hi, ones16));
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
            s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
            int32_t dot = _mm_cvtsi128_si32(s) - 128 * x_sum;
            float val = (comb_base * row_scale[o]) * (float)dot;
            y[o] = has_bias ? (val + bias[o]) : val;
        }
#else
        (void)x_even; (void)x_odd; (void)x_sum;
        const int8_t* lt = arena.lut_i8[mat_id];
        for (int o = o0; o < o1; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            int32_t acc = 0;
            for (int i = 0; i < (in_d >> 1); ++i) {
                uint8_t pk = wp[i];
                acc += (int32_t)lt[pk & 0x0F] * xq[2 * i] + (int32_t)lt[pk >> 4] * xq[2 * i + 1];
            }
            float val = (comb_base * row_scale[o]) * (float)acc;
            y[o] = has_bias ? (val + bias[o]) : val;
        }
#endif
    }
};

struct Layer {
    std::vector<float> ln1_w, ln2_w;
    NibbleMatrix q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
};

static void rmsnorm_fwd(const float* x, const float* w, float* y, float* inv_out, int T, int d) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * d;
        float* yt = y + (size_t)t * d;
        float ss = 0.0f;
        for (int i = 0; i < d; ++i) ss += xt[i] * xt[i];
        float inv = 1.0f / std::sqrt(ss / d + RMS_EPS);
        inv_out[t] = inv;
        for (int i = 0; i < d; ++i) yt[i] = xt[i] * inv * w[i];
    }
}

static void rmsnorm_bwd(const float* x, const float* w, const float* inv_arr, const float* dy, float* dx, int T, int d) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * d;
        const float* dyt = dy + (size_t)t * d;
        float* dxt = dx + (size_t)t * d;
        float inv = inv_arr[t];
        float dot = 0.0f;
        for (int i = 0; i < d; ++i) dot += dyt[i] * w[i] * xt[i];
        float coef = (inv * inv * inv) * (dot / d);
        for (int i = 0; i < d; ++i) dxt[i] = dyt[i] * w[i] * inv - xt[i] * coef;
    }
}

int main(int argc, char** argv) {
    int n_threads = (int)std::thread::hardware_concurrency();
    if (n_threads <= 0) n_threads = 4;
    if (n_threads > 4) n_threads = 4;

    std::string txt_path = "/storage/emulated/0/A_books/Hutton asesino.txt";
    std::string out_nlt  = "/storage/emulated/0/AAPapers/qwen05/hutton_qwen05_3360b.nlt";
    int n_steps = 12;
    int seq_len = 32;
    bool no_chat = false;
    if (argc > 1) txt_path = argv[1];
    if (argc > 2) out_nlt  = argv[2];
    if (argc > 3) n_steps  = std::stoi(argv[3]);
    if (argc > 4 && std::string(argv[4]) == "--no-chat") no_chat = true;

    std::string st_path     = find_file("model.safetensors", "qwen05_model.safetensors");
    std::string vocab_path  = find_file("vocab.json", "qwen05_vocab.json");
    std::string merges_path = find_file("merges.txt", "qwen05_merges.txt");

    QwenTokenizer tok;
    if (!tok.load(vocab_path, merges_path)) {
        std::cerr << "Error: could not load vocab.json / merges.txt\n";
        return 1;
    }

    // Load target .txt book
    std::ifstream tf(txt_path);
    if (!tf) {
        std::cerr << "Error: could not open text file: " << txt_path << "\n";
        return 1;
    }
    std::string book_text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    if (book_text.size() > 80000) book_text.resize(80000); // fast tokenize first ~80 KB (~18k tokens)
    std::vector<int> book_ids = tok.encode(book_text);
    std::cout << "[Book] Loaded '" << txt_path << "' -> " << book_ids.size() << " tokens.\n";
    if ((int)book_ids.size() < seq_len * 4) {
        std::cerr << "Error: text file is too short.\n";
        return 1;
    }

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) { std::cerr << "Error: could not open " << st_path << "\n"; return 1; }
    uint64_t base = 0;
    auto meta = parse_safetensors_header(sf, base);

    std::cout << "Loading & quantizing Qwen2.5-0.5B-Instruct (" << n_threads << " threads)... " << std::flush;
    auto t0 = std::chrono::high_resolution_clock::now();

    const auto& em = meta["model.embed_tokens.weight"];
    std::vector<uint16_t> embed_bf16((em.off1 - em.off0) / 2);
    sf.seekg(base + em.off0);
    sf.read((char*)embed_bf16.data(), em.off1 - em.off0);

    std::vector<int8_t> lm_q8((size_t)VOCAB_SZ * D_MODEL);
    std::vector<float>  lm_sc(VOCAB_SZ);
    {
        auto qw = [&](int v0, int v1) {
            for (int v = v0; v < v1; ++v) {
                const uint16_t* rp = &embed_bf16[(size_t)v * D_MODEL];
                float mx = 1e-8f;
                for (int i = 0; i < D_MODEL; ++i) mx = std::max(mx, std::fabs(bf16_to_f32(rp[i])));
                float sc = mx / 127.0f, inv = 1.0f / sc;
                lm_sc[v] = sc;
                int8_t* dst = &lm_q8[(size_t)v * D_MODEL];
                for (int i = 0; i < D_MODEL; ++i)
                    dst[i] = (int8_t)std::max(-127, std::min(127, (int)std::lrint(bf16_to_f32(rp[i]) * inv)));
            }
        };
        std::vector<std::thread> ts;
        for (int t = 0; t < n_threads; ++t) ts.emplace_back(qw, (VOCAB_SZ * t) / n_threads, (VOCAB_SZ * (t + 1)) / n_threads);
        for (auto& th : ts) th.join();
    }

    std::vector<float> norm_w = read_bf16_as_f32(sf, base, meta["model.norm.weight"]);
    NLTAdapterArena arena, base_arena;
    std::memset(&arena, 0, sizeof(arena));
    std::vector<Layer> layers(N_LAYERS);

    for (int l = 0; l < N_LAYERS; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        layers[l].ln1_w = read_bf16_as_f32(sf, base, meta[p + "input_layernorm.weight"]);
        layers[l].ln2_w = read_bf16_as_f32(sf, base, meta[p + "post_attention_layernorm.weight"]);
        auto qb = read_bf16_as_f32(sf, base, meta[p + "self_attn.q_proj.bias"]);
        auto kb = read_bf16_as_f32(sf, base, meta[p + "self_attn.k_proj.bias"]);
        auto vb = read_bf16_as_f32(sf, base, meta[p + "self_attn.v_proj.bias"]);
        auto read_raw = [&](const std::string& k) {
            const auto& m = meta[p + k];
            std::vector<uint16_t> buf((m.off1 - m.off0) / 2);
            sf.seekg(base + m.off0);
            sf.read((char*)buf.data(), m.off1 - m.off0);
            return buf;
        };
        auto rq = read_raw("self_attn.q_proj.weight"), rk = read_raw("self_attn.k_proj.weight"),
             rv = read_raw("self_attn.v_proj.weight"), ro = read_raw("self_attn.o_proj.weight"),
             rg = read_raw("mlp.gate_proj.weight"),    ru = read_raw("mlp.up_proj.weight"),
             rd = read_raw("mlp.down_proj.weight");
        int m0 = l * 7;
        std::thread t1([&]() {
            layers[l].q_proj.quantize_from_bf16_rowmajor(rq.data(), D_MODEL, D_MODEL, m0 + 0, arena, &qb);
            layers[l].k_proj.quantize_from_bf16_rowmajor(rk.data(), KV_DIM,  D_MODEL, m0 + 1, arena, &kb);
            layers[l].v_proj.quantize_from_bf16_rowmajor(rv.data(), KV_DIM,  D_MODEL, m0 + 2, arena, &vb);
            layers[l].o_proj.quantize_from_bf16_rowmajor(ro.data(), D_MODEL, D_MODEL, m0 + 3, arena, nullptr);
        });
        std::thread t2([&]() { layers[l].gate_proj.quantize_from_bf16_rowmajor(rg.data(), D_INTER, D_MODEL, m0 + 4, arena, nullptr); });
        std::thread t3([&]() { layers[l].up_proj.quantize_from_bf16_rowmajor(ru.data(), D_INTER, D_MODEL, m0 + 5, arena, nullptr); });
        layers[l].down_proj.quantize_from_bf16_rowmajor(rd.data(), D_MODEL, D_INTER, m0 + 6, arena, nullptr);
        t1.join(); t2.join(); t3.join();
    }
    arena.sync_f32_to_i8();
    base_arena = arena;
    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    std::cout << "Ready in " << std::fixed << std::setprecision(1) << load_s << "s!\n";

    // Precompute RoPE
    std::vector<float> rope_cos(MAX_SEQ * (HEAD_DIM / 2)), rope_sin(MAX_SEQ * (HEAD_DIM / 2));
    for (int pos = 0; pos < MAX_SEQ; ++pos) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            float ang = pos / std::pow(ROPE_THETA, (2.0f * i) / HEAD_DIM);
            rope_cos[pos * (HEAD_DIM / 2) + i] = std::cos(ang);
            rope_sin[pos * (HEAD_DIM / 2) + i] = std::sin(ang);
        }
    }

    auto apply_rope_batch = [&](float* vec, int T, int n_heads, bool inverse) {
        float sgn = inverse ? -1.0f : 1.0f;
        for (int t = 0; t < T; ++t) {
            const float* cs = &rope_cos[t * (HEAD_DIM / 2)];
            const float* sn = &rope_sin[t * (HEAD_DIM / 2)];
            for (int h = 0; h < n_heads; ++h) {
                float* vh = vec + ((size_t)t * n_heads + h) * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM / 2; ++i) {
                    float v0 = vh[i], v1 = vh[i + HEAD_DIM / 2];
                    vh[i]                = v0 * cs[i] - sgn * v1 * sn[i];
                    vh[i + HEAD_DIM / 2] = sgn * v0 * sn[i] + v1 * cs[i];
                }
            }
        }
    };

    // Exact Forward + Backward step on chunk of (seq_len + 1) tokens
    struct LayerCache {
        std::vector<float> x_in, inv1, xn1, q, k, v, probs, att_out, x_mid, inv2, xn2, gate, up, silu_u;
    };
    std::vector<LayerCache> caches(N_LAYERS);

    auto run_step = [&](const int* ids, int T, bool do_backward, float g_luts[N_MATS][16]) -> float {
        std::vector<float> x((size_t)T * D_MODEL);
        for (int t = 0; t < T; ++t) {
            const uint16_t* eb = &embed_bf16[(size_t)ids[t] * D_MODEL];
            for (int i = 0; i < D_MODEL; ++i) x[(size_t)t * D_MODEL + i] = bf16_to_f32(eb[i]);
        }

        const int kv_group = N_HEADS / N_KV; // 7
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& C = caches[l];
            C.x_in = x;
            C.inv1.resize(T); C.xn1.resize((size_t)T * D_MODEL);
            rmsnorm_fwd(C.x_in.data(), layers[l].ln1_w.data(), C.xn1.data(), C.inv1.data(), T, D_MODEL);

            C.q.resize((size_t)T * D_MODEL); C.k.resize((size_t)T * KV_DIM); C.v.resize((size_t)T * KV_DIM);
            layers[l].q_proj.fwd_batch(C.xn1.data(), C.q.data(), T, arena, n_threads);
            layers[l].k_proj.fwd_batch(C.xn1.data(), C.k.data(), T, arena, n_threads);
            layers[l].v_proj.fwd_batch(C.xn1.data(), C.v.data(), T, arena, n_threads);
            apply_rope_batch(C.q.data(), T, N_HEADS, false);
            apply_rope_batch(C.k.data(), T, N_KV, false);

            C.probs.assign((size_t)N_HEADS * T * T, 0.0f);
            C.att_out.assign((size_t)T * D_MODEL, 0.0f);
            for (int h = 0; h < N_HEADS; ++h) {
                int kvh = h / kv_group;
                for (int t = 0; t < T; ++t) {
                    const float* qh = &C.q[(size_t)t * D_MODEL + h * HEAD_DIM];
                    float* pr = &C.probs[((size_t)h * T + t) * T];
                    float mx = -1e30f;
                    for (int s = 0; s <= t; ++s) {
                        const float* kh = &C.k[(size_t)s * KV_DIM + kvh * HEAD_DIM];
                        float dot = 0.0f;
                        for (int d = 0; d < HEAD_DIM; ++d) dot += qh[d] * kh[d];
                        pr[s] = dot * 0.125f;
                        if (pr[s] > mx) mx = pr[s];
                    }
                    float sm = 0.0f;
                    for (int s = 0; s <= t; ++s) { pr[s] = std::exp(pr[s] - mx); sm += pr[s]; }
                    float inv_s = 1.0f / sm;
                    float* oh = &C.att_out[(size_t)t * D_MODEL + h * HEAD_DIM];
                    for (int s = 0; s <= t; ++s) {
                        pr[s] *= inv_s;
                        const float* vh = &C.v[(size_t)s * KV_DIM + kvh * HEAD_DIM];
                        for (int d = 0; d < HEAD_DIM; ++d) oh[d] += pr[s] * vh[d];
                    }
                }
            }
            std::vector<float> o_out((size_t)T * D_MODEL);
            layers[l].o_proj.fwd_batch(C.att_out.data(), o_out.data(), T, arena, n_threads);
            C.x_mid.resize((size_t)T * D_MODEL);
            for (size_t i = 0; i < x.size(); ++i) C.x_mid[i] = C.x_in[i] + o_out[i];

            C.inv2.resize(T); C.xn2.resize((size_t)T * D_MODEL);
            rmsnorm_fwd(C.x_mid.data(), layers[l].ln2_w.data(), C.xn2.data(), C.inv2.data(), T, D_MODEL);
            C.gate.resize((size_t)T * D_INTER); C.up.resize((size_t)T * D_INTER); C.silu_u.resize((size_t)T * D_INTER);
            layers[l].gate_proj.fwd_batch(C.xn2.data(), C.gate.data(), T, arena, n_threads);
            layers[l].up_proj.fwd_batch(C.xn2.data(), C.up.data(), T, arena, n_threads);
            for (size_t i = 0; i < C.gate.size(); ++i) {
                float g = C.gate[i];
                C.silu_u[i] = (g / (1.0f + std::exp(-g))) * C.up[i];
            }
            std::vector<float> mlp_out((size_t)T * D_MODEL);
            layers[l].down_proj.fwd_batch(C.silu_u.data(), mlp_out.data(), T, arena, n_threads);
            for (size_t i = 0; i < x.size(); ++i) x[i] = C.x_mid[i] + mlp_out[i];
        }

        // Final RMSNorm + LM Head + Cross-Entropy Loss
        std::vector<float> inv_f(T), xn_f((size_t)T * D_MODEL);
        rmsnorm_fwd(x.data(), norm_w.data(), xn_f.data(), inv_f.data(), T, D_MODEL);

        std::vector<float> dx_f((size_t)T * D_MODEL, 0.0f);
        double total_loss = 0.0;
        {
            std::vector<double> loss_t(T, 0.0);
            auto lm_w = [&](int t0, int t1) {
                std::vector<float> lg(VOCAB_SZ);
                for (int t = t0; t < t1; ++t) {
                    const float* xt = &xn_f[(size_t)t * D_MODEL];
                    float mx = -1e30f;
                    for (int v = 0; v < VOCAB_SZ; ++v) {
                        const int8_t* wp = &lm_q8[(size_t)v * D_MODEL];
                        float dot = 0.0f;
                        for (int i = 0; i < D_MODEL; ++i) dot += xt[i] * (float)wp[i];
                        lg[v] = dot * lm_sc[v];
                        if (lg[v] > mx) mx = lg[v];
                    }
                    double sm = 0.0;
                    for (int v = 0; v < VOCAB_SZ; ++v) { lg[v] = std::exp(lg[v] - mx); sm += lg[v]; }
                    int tgt = ids[t + 1];
                    double prob_tgt = std::max(1e-12, (double)lg[tgt] / sm);
                    loss_t[t] = -std::log(prob_tgt);
                    if (do_backward) {
                        float inv_sm = (float)(1.0 / sm), scale_t = 1.0f / (float)T;
                        float* dxt = &dx_f[(size_t)t * D_MODEL];
                        for (int v = 0; v < VOCAB_SZ; ++v) {
                            float p = lg[v] * inv_sm - (v == tgt ? 1.0f : 0.0f);
                            if (std::fabs(p) < 1e-6f) continue; // massive exact speedup on 151k softmax!
                            float ps = p * scale_t * lm_sc[v];
                            const int8_t* wp = &lm_q8[(size_t)v * D_MODEL];
                            for (int i = 0; i < D_MODEL; ++i) dxt[i] += ps * (float)wp[i];
                        }
                    }
                }
            };
            std::vector<std::thread> ts;
            for (int th = 0; th < n_threads; ++th) {
                int a = (T * th) / n_threads, b = (T * (th + 1)) / n_threads;
                if (a < b) ts.emplace_back(lm_w, a, b);
            }
            for (auto& th : ts) th.join();
            for (int t = 0; t < T; ++t) total_loss += loss_t[t];
        }
        float mean_loss = (float)(total_loss / T);
        if (!do_backward) return mean_loss;

        std::vector<float> dx((size_t)T * D_MODEL, 0.0f);
        rmsnorm_bwd(x.data(), norm_w.data(), inv_f.data(), dx_f.data(), dx.data(), T, D_MODEL);

        for (int l = N_LAYERS - 1; l >= 0; --l) {
            const auto& C = caches[l];
            int m0 = l * 7;
            // MLP backward
            std::vector<float> d_silu_u((size_t)T * D_INTER, 0.0f);
            layers[l].down_proj.bwd_batch(C.silu_u.data(), dx.data(), d_silu_u.data(), g_luts[m0 + 6], T, arena, n_threads);
            std::vector<float> d_gate((size_t)T * D_INTER), d_up((size_t)T * D_INTER);
            for (size_t i = 0; i < d_silu_u.size(); ++i) {
                float g = C.gate[i], sig = 1.0f / (1.0f + std::exp(-g));
                d_up[i]   = d_silu_u[i] * (g * sig);
                d_gate[i] = d_silu_u[i] * C.up[i] * (sig + g * sig * (1.0f - sig));
            }
            std::vector<float> d_xn2((size_t)T * D_MODEL, 0.0f);
            layers[l].gate_proj.bwd_batch(C.xn2.data(), d_gate.data(), d_xn2.data(), g_luts[m0 + 4], T, arena, n_threads);
            layers[l].up_proj.bwd_batch(C.xn2.data(),   d_up.data(),   d_xn2.data(), g_luts[m0 + 5], T, arena, n_threads);
            std::vector<float> d_xmid((size_t)T * D_MODEL, 0.0f);
            rmsnorm_bwd(C.x_mid.data(), layers[l].ln2_w.data(), C.inv2.data(), d_xn2.data(), d_xmid.data(), T, D_MODEL);
            for (size_t i = 0; i < dx.size(); ++i) dx[i] += d_xmid[i];

            // Attention backward
            std::vector<float> d_att((size_t)T * D_MODEL, 0.0f);
            layers[l].o_proj.bwd_batch(C.att_out.data(), dx.data(), d_att.data(), g_luts[m0 + 3], T, arena, n_threads);

            std::vector<float> d_q((size_t)T * D_MODEL, 0.0f), d_k((size_t)T * KV_DIM, 0.0f), d_v((size_t)T * KV_DIM, 0.0f);
            for (int h = 0; h < N_HEADS; ++h) {
                int kvh = h / kv_group;
                for (int t = 0; t < T; ++t) {
                    const float* doh = &d_att[(size_t)t * D_MODEL + h * HEAD_DIM];
                    const float* pr = &C.probs[((size_t)h * T + t) * T];
                    std::vector<float> dp(t + 1, 0.0f);
                    float dot_pdp = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        const float* vh = &C.v[(size_t)s * KV_DIM + kvh * HEAD_DIM];
                        float* dvh = &d_v[(size_t)s * KV_DIM + kvh * HEAD_DIM];
                        float acc = 0.0f;
                        for (int d = 0; d < HEAD_DIM; ++d) {
                            acc += doh[d] * vh[d];
                            dvh[d] += pr[s] * doh[d];
                        }
                        dp[s] = acc;
                        dot_pdp += pr[s] * acc;
                    }
                    float* dqh = &d_q[(size_t)t * D_MODEL + h * HEAD_DIM];
                    const float* qh = &C.q[(size_t)t * D_MODEL + h * HEAD_DIM];
                    for (int s = 0; s <= t; ++s) {
                        float ds = pr[s] * (dp[s] - dot_pdp) * 0.125f;
                        const float* kh = &C.k[(size_t)s * KV_DIM + kvh * HEAD_DIM];
                        float* dkh = &d_k[(size_t)s * KV_DIM + kvh * HEAD_DIM];
                        for (int d = 0; d < HEAD_DIM; ++d) {
                            dqh[d] += ds * kh[d];
                            dkh[d] += ds * qh[d];
                        }
                    }
                }
            }
            apply_rope_batch(d_q.data(), T, N_HEADS, true);
            apply_rope_batch(d_k.data(), T, N_KV, true);

            std::vector<float> d_xn1((size_t)T * D_MODEL, 0.0f);
            layers[l].q_proj.bwd_batch(C.xn1.data(), d_q.data(), d_xn1.data(), g_luts[m0 + 0], T, arena, n_threads);
            layers[l].k_proj.bwd_batch(C.xn1.data(), d_k.data(), d_xn1.data(), g_luts[m0 + 1], T, arena, n_threads);
            layers[l].v_proj.bwd_batch(C.xn1.data(), d_v.data(), d_xn1.data(), g_luts[m0 + 2], T, arena, n_threads);
            std::vector<float> d_xin((size_t)T * D_MODEL, 0.0f);
            rmsnorm_bwd(C.x_in.data(), layers[l].ln1_w.data(), C.inv1.data(), d_xn1.data(), d_xin.data(), T, D_MODEL);
            for (size_t i = 0; i < dx.size(); ++i) dx[i] += d_xin[i];
        }
        return mean_loss;
    };

    // Split held-out eval chunk vs training chunks
    const int eval_start = (int)book_ids.size() - seq_len - 2;
    float dummy_g[N_MATS][16];
    float ppl_before = std::exp(run_step(&book_ids[eval_start], seq_len, false, dummy_g));
    std::cout << "\n=== On-Device Theorem 1 NLT Adaptation (3,360 bytes = 3.28 KB) ===\n";
    std::cout << "  Held-out book PPL BEFORE NLT : " << std::fixed << std::setprecision(2) << ppl_before << "\n";

    // Adam optimizer over the 168 x 16 = 2,688 LUT entries ONLY!
    float adam_m[N_MATS][16] = {{0}}, adam_v[N_MATS][16] = {{0}};
    const float lr = 2e-3f;
    std::mt19937 rng(42);
    int max_train_start = std::max(1, eval_start - seq_len - 2);
    auto tr0 = std::chrono::high_resolution_clock::now();

    for (int step = 1; step <= n_steps; ++step) {
        float g_luts[N_MATS][16];
        std::memset(g_luts, 0, sizeof(g_luts));
        int pos = (int)(rng() % max_train_start);
        float loss = run_step(&book_ids[pos], seq_len, true, g_luts);
        float bc1 = 1.0f - std::pow(0.9f, (float)step);
        float bc2 = 1.0f - std::pow(0.999f, (float)step);
        for (int m = 0; m < N_MATS; ++m) {
            for (int k = 0; k < 16; ++k) {
                float g = g_luts[m][k];
                adam_m[m][k] = 0.9f * adam_m[m][k] + 0.1f * g;
                adam_v[m][k] = 0.999f * adam_v[m][k] + 0.001f * g * g;
                arena.lut_f32[m][k] -= lr * (adam_m[m][k] / bc1) / (std::sqrt(adam_v[m][k] / bc2) + 1e-8f);
            }
        }
        double el = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tr0).count();
        std::cout << "  Step " << std::setw(2) << step << "/" << n_steps
                  << " | train_loss=" << std::setprecision(4) << loss
                  << " | train_ppl=" << std::setprecision(2) << std::exp(loss)
                  << " | " << std::setprecision(1) << el << "s\n" << std::flush;
    }

    arena.sync_f32_to_i8();
    // Evaluate INT8-quantized 3,360-byte adapter on held-out chunk
    for (int m = 0; m < N_MATS; ++m)
        for (int k = 0; k < 16; ++k) arena.lut_f32[m][k] = (float)arena.lut_i8[m][k] * arena.lut_scale[m];
    float ppl_after = std::exp(run_step(&book_ids[eval_start], seq_len, false, dummy_g));
    std::cout << "  Held-out book PPL AFTER  NLT : " << std::fixed << std::setprecision(2) << ppl_after
              << " (delta = " << std::showpos << (ppl_after - ppl_before) << std::noshowpos << ")\n";

    if (arena.save_nlt_3360b(out_nlt))
        std::cout << "  [SAVED] 3,360-byte NLT adapter -> " << out_nlt << "\n";
    else
        std::cout << "  [WARN] Could not write " << out_nlt << " (adapter still active in RAM!)\n";

    if (no_chat) return 0;

    // ---------- Instant Live Chat comparing /base vs /trained ----------
    NLTAdapterArena trained_arena = arena;
    std::string active_name = "trained (3,360 B book adapter)";

    std::vector<float> k_cache((size_t)N_LAYERS * MAX_SEQ * KV_DIM, 0.0f);
    std::vector<float> v_cache((size_t)N_LAYERS * MAX_SEQ * KV_DIM, 0.0f);
    std::vector<float> x(D_MODEL), xn(D_MODEL), q(D_MODEL), k_cur(KV_DIM), v_cur(KV_DIM);
    std::vector<float> att_out(D_MODEL), proj(D_MODEL), gate(D_INTER), up(D_INTER), logits(VOCAB_SZ), att_scores(MAX_SEQ);
    alignas(32) int8_t xq[D_INTER], x_even[D_INTER / 2], x_odd[D_INTER / 2];

    auto quant_act = [&](const float* src, int d, int32_t& x_sum) -> float {
        float x_max = 1e-8f;
        for (int i = 0; i < d; ++i) x_max = std::max(x_max, std::fabs(src[i]));
        float x_scale = x_max / 127.0f, inv = 1.0f / x_scale;
        int32_t s = 0;
        for (int i = 0; i < d; ++i) {
            int qi = std::max(-127, std::min(127, (int)std::lrint(src[i] * inv)));
            xq[i] = (int8_t)qi; s += qi;
        }
#if defined(__AVX2__)
        for (int i = 0; i < (d >> 1); ++i) { x_even[i] = xq[2 * i]; x_odd[i] = xq[2 * i + 1]; }
#endif
        x_sum = s;
        return x_scale;
    };

    auto run_gemv = [&](const NibbleMatrix& mat, const float* in_f, float* out_f) {
        int32_t xs = 0; float xsc = quant_act(in_f, mat.in_d, xs);
        if (mat.out_d >= 512 && n_threads > 1) {
            std::vector<std::thread> ts;
            for (int t = 1; t < n_threads; ++t)
                ts.emplace_back([&, t]() { mat.gemv_range(xq, x_even, x_odd, xs, xsc, arena, out_f, (mat.out_d * t) / n_threads, (mat.out_d * (t + 1)) / n_threads); });
            mat.gemv_range(xq, x_even, x_odd, xs, xsc, arena, out_f, 0, mat.out_d / n_threads);
            for (auto& th : ts) th.join();
        } else mat.gemv_range(xq, x_even, x_odd, xs, xsc, arena, out_f, 0, mat.out_d);
    };

    auto forward_tok = [&](int tok_id, int pos, bool need_logits) {
        const uint16_t* eb = &embed_bf16[(size_t)tok_id * D_MODEL];
        for (int i = 0; i < D_MODEL; ++i) x[i] = bf16_to_f32(eb[i]);
        const int kv_group = N_HEADS / N_KV;
        for (int l = 0; l < N_LAYERS; ++l) {
            float ss = 0.0f; for (int i = 0; i < D_MODEL; ++i) ss += x[i] * x[i];
            float inv = 1.0f / std::sqrt(ss / D_MODEL + RMS_EPS);
            for (int i = 0; i < D_MODEL; ++i) xn[i] = x[i] * inv * layers[l].ln1_w[i];
            run_gemv(layers[l].q_proj, xn.data(), q.data());
            run_gemv(layers[l].k_proj, xn.data(), k_cur.data());
            run_gemv(layers[l].v_proj, xn.data(), v_cur.data());
            const float* cs = &rope_cos[pos * (HEAD_DIM / 2)];
            const float* sn = &rope_sin[pos * (HEAD_DIM / 2)];
            for (int h = 0; h < N_HEADS; ++h)
                for (int i = 0; i < HEAD_DIM / 2; ++i) {
                    float v0 = q[h * HEAD_DIM + i], v1 = q[h * HEAD_DIM + i + HEAD_DIM / 2];
                    q[h * HEAD_DIM + i] = v0 * cs[i] - v1 * sn[i];
                    q[h * HEAD_DIM + i + HEAD_DIM / 2] = v0 * sn[i] + v1 * cs[i];
                }
            for (int h = 0; h < N_KV; ++h)
                for (int i = 0; i < HEAD_DIM / 2; ++i) {
                    float v0 = k_cur[h * HEAD_DIM + i], v1 = k_cur[h * HEAD_DIM + i + HEAD_DIM / 2];
                    k_cur[h * HEAD_DIM + i] = v0 * cs[i] - v1 * sn[i];
                    k_cur[h * HEAD_DIM + i + HEAD_DIM / 2] = v0 * sn[i] + v1 * cs[i];
                }
            std::memcpy(&k_cache[((size_t)l * MAX_SEQ + pos) * KV_DIM], k_cur.data(), KV_DIM * 4);
            std::memcpy(&v_cache[((size_t)l * MAX_SEQ + pos) * KV_DIM], v_cur.data(), KV_DIM * 4);
            for (int h = 0; h < N_HEADS; ++h) {
                int kvh = h / kv_group; const float* qh = &q[h * HEAD_DIM];
                float smax = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = &k_cache[((size_t)l * MAX_SEQ + t) * KV_DIM + kvh * HEAD_DIM];
                    float dot = 0.0f; for (int d = 0; d < HEAD_DIM; ++d) dot += qh[d] * kh[d];
                    att_scores[t] = dot * 0.125f; if (att_scores[t] > smax) smax = att_scores[t];
                }
                float ssum = 0.0f;
                for (int t = 0; t <= pos; ++t) { att_scores[t] = std::exp(att_scores[t] - smax); ssum += att_scores[t]; }
                float inv_s = 1.0f / ssum; float* oh = &att_out[h * HEAD_DIM]; std::memset(oh, 0, HEAD_DIM * 4);
                for (int t = 0; t <= pos; ++t) {
                    float w = att_scores[t] * inv_s; const float* vh = &v_cache[((size_t)l * MAX_SEQ + t) * KV_DIM + kvh * HEAD_DIM];
                    for (int d = 0; d < HEAD_DIM; ++d) oh[d] += w * vh[d];
                }
            }
            run_gemv(layers[l].o_proj, att_out.data(), proj.data());
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];
            ss = 0.0f; for (int i = 0; i < D_MODEL; ++i) ss += x[i] * x[i];
            inv = 1.0f / std::sqrt(ss / D_MODEL + RMS_EPS);
            for (int i = 0; i < D_MODEL; ++i) xn[i] = x[i] * inv * layers[l].ln2_w[i];
            run_gemv(layers[l].gate_proj, xn.data(), gate.data());
            run_gemv(layers[l].up_proj, xn.data(), up.data());
            for (int i = 0; i < D_INTER; ++i) gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
            run_gemv(layers[l].down_proj, gate.data(), proj.data());
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];
        }
        if (!need_logits) return;
        float ss = 0.0f; for (int i = 0; i < D_MODEL; ++i) ss += x[i] * x[i];
        float inv = 1.0f / std::sqrt(ss / D_MODEL + RMS_EPS);
        for (int i = 0; i < D_MODEL; ++i) xn[i] = x[i] * inv * norm_w[i];
        int32_t xs = 0; float xsc = quant_act(xn.data(), D_MODEL, xs);
        auto lw = [&](int v0, int v1) {
            for (int v = v0; v < v1; ++v) {
                const int8_t* wp = &lm_q8[(size_t)v * D_MODEL]; int32_t dot = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                for (int i = 0; i < D_MODEL; i += 32) {
                    a0 = vdotq_s32(a0, vld1q_s8(wp + i), vld1q_s8(xq + i));
                    a1 = vdotq_s32(a1, vld1q_s8(wp + i + 16), vld1q_s8(xq + i + 16));
                }
                dot = vaddvq_s32(vaddq_s32(a0, a1));
#else
                for (int i = 0; i < D_MODEL; ++i) dot += (int32_t)wp[i] * xq[i];
#endif
                logits[v] = (lm_sc[v] * xsc) * (float)dot;
            }
        };
        std::vector<std::thread> ts;
        for (int t = 1; t < n_threads; ++t) ts.emplace_back(lw, (VOCAB_SZ * t) / n_threads, (VOCAB_SZ * (t + 1)) / n_threads);
        lw(0, VOCAB_SZ / n_threads);
        for (auto& th : ts) th.join();
    };

    std::cout << "\n=== Live Chat: Compare /base vs /trained (3,360 B) | type 'quit' ===\n";
    std::string line;
    while (true) {
        std::cout << "\nVos [" << active_name << "] > " << std::flush;
        if (!std::getline(std::cin, line) || line == "quit" || line == "exit") break;
        if (line.empty()) continue;
        if (line == "/base")    { arena = base_arena;    active_name = "base (static 4-bit)";    std::cout << "[Swapped to BASE]\n"; continue; }
        if (line == "/trained") { arena = trained_arena; active_name = "trained (3,360 B book)"; std::cout << "[Swapped to TRAINED]\n"; continue; }

        std::vector<int> ids = {TOK_IM_START};
        auto p1 = tok.encode("user\n" + line); ids.insert(ids.end(), p1.begin(), p1.end());
        ids.push_back(TOK_EOS);
        auto p2 = tok.encode("\n"); ids.insert(ids.end(), p2.begin(), p2.end());
        ids.push_back(TOK_IM_START);
        auto p3 = tok.encode("assistant\n"); ids.insert(ids.end(), p3.begin(), p3.end());
        for (size_t i = 0; i < ids.size(); ++i) forward_tok(ids[i], (int)i, i + 1 == ids.size());
        int pos = (int)ids.size();
        std::vector<int> hist = ids;
        std::cout << "Qwen2.5 > " << std::flush;
        for (int g = 0; g < 120 && pos < MAX_SEQ; ++g) {
            size_t h0 = hist.size() > 32 ? hist.size() - 32 : 0;
            for (size_t h = h0; h < hist.size(); ++h) logits[hist[h]] = (logits[hist[h]] > 0) ? (logits[hist[h]] / 1.15f) : (logits[hist[h]] * 1.15f);
            std::vector<std::pair<float, int>> cand(VOCAB_SZ);
            for (int v = 0; v < VOCAB_SZ; ++v) cand[v] = {logits[v], v};
            std::partial_sort(cand.begin(), cand.begin() + 30, cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            float mx = cand[0].first; double sm = 0; std::vector<double> pr(30);
            for (int i = 0; i < 30; ++i) { pr[i] = std::exp((cand[i].first - mx) / 0.7f); sm += pr[i]; }
            double r = std::uniform_real_distribution<double>(0.0, sm)(rng), acc = 0; int nxt = cand[0].second;
            for (int i = 0; i < 30; ++i) { acc += pr[i]; if (r <= acc) { nxt = cand[i].second; break; } }
            if (nxt == TOK_EOS || nxt == 151643) break;
            std::cout << tok.decode_token(nxt) << std::flush;
            hist.push_back(nxt);
            forward_tok(nxt, pos++, true);
        }
        std::cout << "\n";
    }
    return 0;
}
