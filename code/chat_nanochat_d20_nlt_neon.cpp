#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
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
// Live Interactive Andrej Karpathy nanochat-d20 (561M) Chat Engine
// powered by Group-64 4-bit Nibble-LUT (NLT)
// - Architecture: 20 layers, hidden=1280, intermediate=5120, 10Q/10KV MHA (head_dim=128),
//                 Parameter-free RMSNorm + QK-Norm, RoPE (theta=10000), ReLU^2 MLP,
//                 Logit Soft-Cap (15.0 * tanh(x/15.0)), untied embed/lm_head (vocab=65,536)
// - 120 linear matrices -> 2,400-byte (2.34 KB) contiguous L1D-resident NLT Adapter Arena
//   (38 cache lines = 3.66% of a 64 KB L1D cache!)
// - ARMv8.2-A NEON (vqtbl1q_s8 + vdotq_s32) on Galaxy Z Fold 5 AND x86-64 AVX2
// - Automatic 4-bit .nltcache fast-boot file (~0.8s startup after first quantization)
// - True pointer-chasing /cache hardware latency probe (un-unrollable L1D vs 16 MB DRAM)
// - Multi-turn conversation history (/clear to reset, /load <2400B.nlt> for live hot-swap)
//
// Compile on Galaxy Z Fold 5 (Termux or Cxxdroid):
//   clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread chat_nanochat_d20_nlt_neon.cpp -o ~/chat_nanochat
// ============================================================================

static constexpr int N_LAYERS   = 20;
static constexpr int D_MODEL    = 1280;
static constexpr int D_INTER    = 5120;
static constexpr int N_HEADS    = 10;
static constexpr int HEAD_DIM   = 128;              // 1280 / 10
static constexpr int VOCAB_SZ   = 65536;
static constexpr int MAX_SEQ    = 1024;
static constexpr int BLK_SZ     = 64;               // Group-64 block scaling
static constexpr int N_MATS     = N_LAYERS * 6;     // 120 matrices -> 2,400 bytes INT8 NLT adapter!
static constexpr float RMS_EPS  = 1e-6f;
static constexpr float ROPE_THETA = 10000.0f;
static constexpr float ATT_SCALE  = 0.0883883476f;  // 1.0 / sqrt(128.0)
static constexpr float SOFT_CAP   = 15.0f;

// Karpathy nanochat special token IDs
static constexpr int TOK_BOS       = 65527;         // <|bos|>
static constexpr int TOK_USR_START = 65528;         // <|user_start|>
static constexpr int TOK_USR_END   = 65529;         // <|user_end|>
static constexpr int TOK_AST_START = 65530;         // <|assistant_start|>
static constexpr int TOK_AST_END   = 65531;         // <|assistant_end|>
static constexpr uint32_t CACHE_MAGIC = 0x4E433230; // "NC20"

static std::string find_file(const std::string& name, const std::string& alt_name = "") {
    const char* dirs[] = {
        "/storage/emulated/0/AAPapers/nanochat/",
        "./",
        "artifacts/file_generation/ttl=63d/intermediate/"
    };
    for (const char* d : dirs) {
        std::string p = std::string(d) + name;
        if (std::ifstream(p, std::ios::binary).good()) return p;
        if (!alt_name.empty()) {
            std::string p2 = std::string(d) + alt_name;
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

// ---------- UTF-8 / Byte-level BPE Tokenizer (nanochat tokenizer.json) ----------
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

static std::string parse_json_string(const std::string& s, size_t& i) {
    ++i;
    std::string out;
    size_t N = s.size();
    while (i < N && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < N) {
            char e = s[++i];
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == 'b') out.push_back('\b');
            else if (e == 'f') out.push_back('\f');
            else if (e == 'u' && i + 4 < N) {
                uint32_t cp = (uint32_t)std::stoul(s.substr(i + 1, 4), nullptr, 16);
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 10 < N && s[i + 5] == '\\' && s[i + 6] == 'u') {
                    uint32_t lo = (uint32_t)std::stoul(s.substr(i + 7, 4), nullptr, 16);
                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    i += 10;
                } else {
                    i += 4;
                }
                append_utf8(out, cp);
            }
            ++i;
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < N && s[i] == '"') ++i;
    return out;
}

struct NanoChatTokenizer {
    std::unordered_map<std::string, int> encoder;
    std::vector<std::string> decoder;
    std::unordered_map<std::string, int> bpe_ranks;
    std::string byte_to_u[256];
    std::unordered_map<std::string, uint8_t> u_to_byte;

    bool load_tokenizer_json(const std::string& path) {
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

        std::ifstream tf(path);
        if (!tf) return false;
        std::string s((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        size_t N = s.size();

        decoder.resize(VOCAB_SZ);
        encoder.reserve(70000);
        bpe_ranks.reserve(150000);

        size_t m_pos = s.find("\"model\"");
        if (m_pos == std::string::npos) return false;
        size_t v_pos = s.find("\"vocab\"", m_pos);
        if (v_pos == std::string::npos) return false;
        size_t i = s.find('{', v_pos);
        if (i == std::string::npos) return false;
        ++i;

        while (i < N) {
            while (i < N && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ',')) ++i;
            if (i >= N || s[i] == '}') { ++i; break; }
            if (s[i] != '"') { ++i; continue; }
            std::string key = parse_json_string(s, i);
            while (i < N && (s[i] == ' ' || s[i] == ':' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
            int id = 0;
            while (i < N && s[i] >= '0' && s[i] <= '9') { id = id * 10 + (s[i++] - '0'); }
            if (id >= 0 && id < VOCAB_SZ) {
                encoder[key] = id;
                decoder[id] = key;
            }
        }

        size_t mg_pos = s.find("\"merges\"", i);
        if (mg_pos == std::string::npos) return false;
        i = s.find('[', mg_pos);
        if (i == std::string::npos) return false;
        ++i;

        int rank = 0;
        while (i < N) {
            while (i < N && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t' || s[i] == ',')) ++i;
            if (i >= N || s[i] == ']') break;
            if (s[i] == '[') {
                ++i;
                while (i < N && s[i] != '"') ++i;
                std::string a = parse_json_string(s, i);
                while (i < N && s[i] != '"') ++i;
                std::string b = parse_json_string(s, i);
                while (i < N && s[i] != ']') ++i;
                if (i < N) ++i;
                bpe_ranks[a + " " + b] = rank++;
            } else if (s[i] == '"') {
                std::string pair = parse_json_string(s, i);
                bpe_ranks[pair] = rank++;
            } else {
                ++i;
            }
        }
        return encoder.size() >= 60000 && bpe_ranks.size() > 50000;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<std::string> chunks;
        for (size_t i = 0; i < text.size();) {
            std::string c;
            if (text[i] == '\n') {
                while (i < text.size() && text[i] == '\n') c.push_back(text[i++]);
                chunks.push_back(c); continue;
            }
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
                } else if (is_num) {
                    int cnt = 0;
                    while (i < text.size() && std::isdigit((unsigned char)text[i]) && cnt < 2) {
                        c.push_back(text[i++]); ++cnt;
                    }
                } else if (text[i] != ' ') {
                    c.push_back(text[i++]);
                }
            }
            if (!c.empty()) chunks.push_back(c);
        }
        std::vector<int> ids;
        for (const auto& ch : chunks) {
            std::vector<std::string> word;
            for (unsigned char b : ch) word.push_back(byte_to_u[b]);
            while (word.size() > 1) {
                int best_rank = std::numeric_limits<int>::max();
                int best_pos = -1;
                for (size_t j = 0; j + 1 < word.size(); ++j) {
                    auto it = bpe_ranks.find(word[j] + " " + word[j + 1]);
                    if (it != bpe_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_pos = (int)j;
                    }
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

// ---------- Safetensors reader ----------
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

// ---------- Contiguous 2,400-byte (2.34 KB) L1D-Resident NLT Adapter Arena ----------
struct alignas(64) NLTAdapterArena {
    int8_t  lut_i8[N_MATS][16];  // 120 * 16 = 1,920 bytes
    float   lut_scale[N_MATS];   // 120 * 4  =   480 bytes  (Total = 2,400 bytes = 2.34 KB!)
    uint8_t ulut_u8[N_MATS][16]; // x86 AVX2 unsigned-shifted copy
};

// ---------- Group-64 4-bit Nibble-LUT Matrix ----------
struct NibbleMatrix {
    int in_d = 0, out_d = 0, mat_id = 0, n_blks = 0;
    std::vector<uint8_t> packed;
    std::vector<float>   blk_scale;

    void quantize_from_bf16_rowmajor(const uint16_t* raw_bf16, int out_dim, int in_dim,
                                     int id, NLTAdapterArena& arena) {
        in_d = in_dim; out_d = out_dim; mat_id = id; n_blks = in_dim / BLK_SZ;
        blk_scale.resize((size_t)out_d * n_blks);
        std::vector<float> samp;
        samp.reserve(45000);
        size_t total = (size_t)out_d * in_d;
        size_t step = std::max<size_t>(1, total / 40000);
        size_t flat_idx = 0;
        float blk_buf[BLK_SZ];

        for (int o = 0; o < out_d; ++o) {
            const uint16_t* rp = raw_bf16 + (size_t)o * in_d;
            float* bsp = &blk_scale[(size_t)o * n_blks];
            for (int blk = 0; blk < n_blks; ++blk) {
                const uint16_t* bp = rp + blk * BLK_SZ;
                float bmax = 1e-8f;
                for (int i = 0; i < BLK_SZ; ++i) {
                    float v = bf16_to_f32(bp[i]);
                    blk_buf[i] = v;
                    float av = std::fabs(v);
                    if (av > bmax) bmax = av;
                }
                bsp[blk] = bmax;
                float inv_b = 1.0f / bmax;
                for (int i = 0; i < BLK_SZ; ++i) {
                    if ((flat_idx++ % step) == 0) samp.push_back(blk_buf[i] * inv_b);
                }
            }
        }
        std::sort(samp.begin(), samp.end());
        float lut[16];
        for (int k = 0; k < 16; ++k) {
            size_t idx = (size_t)((0.004 + 0.992 * k / 15.0) * (samp.size() - 1));
            lut[k] = samp[idx];
        }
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
        float max_abs = 1e-8f;
        for (int k = 0; k < 16; ++k) max_abs = std::max(max_abs, std::fabs(lut[k]));
        float lsc = max_abs / 127.0f;
        arena.lut_scale[mat_id] = lsc;
        for (int k = 0; k < 16; ++k) {
            int q = (int)std::lrint(lut[k] / lsc);
            q = std::max(-127, std::min(127, q));
            arena.lut_i8[mat_id][k] = (int8_t)q;
            arena.ulut_u8[mat_id][k] = (uint8_t)(q + 128);
            lut[k] = q * lsc;
        }
        float mids[15];
        for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (lut[k] + lut[k + 1]);

        packed.assign((size_t)out_d * (in_d >> 1), 0);
        for (int o = 0; o < out_d; ++o) {
            const uint16_t* rp = raw_bf16 + (size_t)o * in_d;
            uint8_t* dst = &packed[(size_t)o * (in_d >> 1)];
            const float* bsp = &blk_scale[(size_t)o * n_blks];
            for (int blk = 0; blk < n_blks; ++blk) {
                const uint16_t* bp = rp + blk * BLK_SZ;
                uint8_t* dp = dst + blk * (BLK_SZ >> 1);
                float inv_b = 1.0f / bsp[blk];
                for (int i = 0; i < BLK_SZ; i += 2) {
                    float v0 = bf16_to_f32(bp[i]) * inv_b;
                    float v1 = bf16_to_f32(bp[i + 1]) * inv_b;
                    uint8_t q0 = (uint8_t)(std::upper_bound(mids, mids + 15, v0) - mids);
                    uint8_t q1 = (uint8_t)(std::upper_bound(mids, mids + 15, v1) - mids);
                    dp[i >> 1] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
    }

    void save(std::ofstream& out) const {
        out.write((const char*)&in_d, 4);
        out.write((const char*)&out_d, 4);
        out.write((const char*)&mat_id, 4);
        out.write((const char*)&n_blks, 4);
        out.write((const char*)packed.data(), packed.size());
        out.write((const char*)blk_scale.data(), blk_scale.size() * 4);
    }

    void load(std::ifstream& in) {
        in.read((char*)&in_d, 4);
        in.read((char*)&out_d, 4);
        in.read((char*)&mat_id, 4);
        in.read((char*)&n_blks, 4);
        packed.resize((size_t)out_d * (in_d >> 1));
        blk_scale.resize((size_t)out_d * n_blks);
        in.read((char*)packed.data(), packed.size());
        in.read((char*)blk_scale.data(), blk_scale.size() * 4);
    }

    void gemv_range(const int8_t* xq, const int8_t* x_even, const int8_t* x_odd,
                    const int32_t* x_blk_sum, float x_scale, const NLTAdapterArena& arena,
                    float* y, int o0, int o1) const {
        const float comb_base = arena.lut_scale[mat_id] * x_scale;
#if defined(__aarch64__)
        (void)x_even; (void)x_odd; (void)x_blk_sum;
        int8x16_t vlut = vld1q_s8(arena.lut_i8[mat_id]);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        for (int o = o0; o < o1; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            const float* bsp = &blk_scale[(size_t)o * n_blks];
            float fsum = 0.0f;
            for (int blk = 0; blk < n_blks; ++blk) {
                int b = blk * BLK_SZ;
                uint8x16_t p0 = vld1q_u8(wp + (b >> 1));
                uint8x16_t p1 = vld1q_u8(wp + (b >> 1) + 16);
                int8x16_t w0_lo = vqtbl1q_s8(vlut, vandq_u8(p0, mask_lo));
                int8x16_t w0_hi = vqtbl1q_s8(vlut, vshrq_n_u8(p0, 4));
                int8x16_t w1_lo = vqtbl1q_s8(vlut, vandq_u8(p1, mask_lo));
                int8x16_t w1_hi = vqtbl1q_s8(vlut, vshrq_n_u8(p1, 4));
                int8x16x2_t x01 = vld2q_s8(xq + b);
                int8x16x2_t x23 = vld2q_s8(xq + b + 32);
                int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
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
                fsum += bsp[blk] * (float)vaddvq_s32(vaddq_s32(acc0, acc1));
            }
            y[o] = comb_base * fsum;
        }
#elif defined(__AVX2__)
        (void)xq;
        __m256i vulut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)arena.ulut_u8[mat_id]));
        const __m256i mask_lo = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int o = o0; o < o1; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            const float* bsp = &blk_scale[(size_t)o * n_blks];
            float fsum = 0.0f;
            for (int blk = 0; blk < n_blks; ++blk) {
                int b = blk * 32;
                __m256i pk = _mm256_loadu_si256((const __m256i*)(wp + b));
                __m256i w_lo = _mm256_shuffle_epi8(vulut, _mm256_and_si256(pk, mask_lo));
                __m256i w_hi = _mm256_shuffle_epi8(vulut, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask_lo));
                __m256i p_lo = _mm256_maddubs_epi16(w_lo, _mm256_loadu_si256((const __m256i*)(x_even + b)));
                __m256i p_hi = _mm256_maddubs_epi16(w_hi, _mm256_loadu_si256((const __m256i*)(x_odd + b)));
                __m256i acc32 = _mm256_add_epi32(_mm256_madd_epi16(p_lo, ones16), _mm256_madd_epi16(p_hi, ones16));
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
                s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
                int32_t dot = _mm_cvtsi128_si32(s) - 128 * x_blk_sum[blk];
                fsum += bsp[blk] * (float)dot;
            }
            y[o] = comb_base * fsum;
        }
#else
        (void)x_even; (void)x_odd; (void)x_blk_sum;
        const int8_t* lt = arena.lut_i8[mat_id];
        for (int o = o0; o < o1; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            const float* bsp = &blk_scale[(size_t)o * n_blks];
            float fsum = 0.0f;
            for (int blk = 0; blk < n_blks; ++blk) {
                int32_t acc = 0;
                const uint8_t* bp = wp + blk * (BLK_SZ >> 1);
                const int8_t* xp = xq + blk * BLK_SZ;
                for (int i = 0; i < (BLK_SZ >> 1); ++i) {
                    uint8_t pk = bp[i];
                    acc += (int32_t)lt[pk & 0x0F] * xp[2 * i] + (int32_t)lt[pk >> 4] * xp[2 * i + 1];
                }
                fsum += bsp[blk] * (float)acc;
            }
            y[o] = comb_base * fsum;
        }
#endif
    }
};

struct Layer {
    NibbleMatrix q_proj, k_proj, v_proj, o_proj, fc1, fc2;
};

// Parameter-free RMSNorm (Karpathy nanochat signature!)
static inline void rmsnorm_noparam(const float* x, float* y, int d) {
    float ss = 0.0f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / d + RMS_EPS);
    for (int i = 0; i < d; ++i) y[i] = x[i] * inv;
}

// ---------- TRUE Pointer-Chasing L1D vs DRAM Hardware Latency Probe ----------
struct alignas(64) CacheLineNode {
    CacheLineNode* next;
    uint8_t pad[56];
};

static double measure_pointer_chase_ns(size_t n_lines, int steps) {
    std::vector<CacheLineNode> buf(n_lines);
    std::vector<size_t> perm(n_lines);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(1337);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (size_t i = 0; i < n_lines; ++i)
        buf[perm[i]].next = &buf[perm[(i + 1) % n_lines]];

    CacheLineNode* p = &buf[perm[0]];
    for (int i = 0; i < std::min<int>(steps / 4, (int)n_lines * 4); ++i) p = p->next;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < steps; ++i) {
        p = p->next;
        asm volatile("" : "+r"(p));
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    volatile void* sink = p; (void)sink;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / (double)steps;
}

static void run_cache_probe(const NLTAdapterArena& arena) {
    const size_t nlt_bytes = sizeof(arena.lut_i8) + sizeof(arena.lut_scale); // 2,400 B
    const size_t nlt_lines = (nlt_bytes + 63) / 64;                          // 38 cache lines
    double ns_l1   = measure_pointer_chase_ns(nlt_lines, 2000000);           // 2.34 KB (L1D resident)
    double ns_dram = measure_pointer_chase_ns(262144, 500000);               // 16 MB (cold DRAM)

    std::cout << "\n=== [TRUE Pointer-Chasing L1D vs DRAM Probe (Karpathy nanochat-d20)] ===\n";
    std::cout << "  NLT Adapter Arena address : 0x" << std::hex << (uintptr_t)&arena << std::dec << " (64-byte aligned)\n";
    std::cout << "  Contiguous adapter size   : " << nlt_bytes << " bytes (" << std::fixed << std::setprecision(2)
              << (nlt_bytes / 1024.0) << " KB = " << nlt_lines << " cache lines = "
              << (100.0 * nlt_bytes / 65536.0) << "% of 64 KB L1D)\n";
    std::cout << "  2.34 KB L1D pointer-chase : " << std::setprecision(2) << ns_l1 << " ns / load  <-- TRUE L1D LATENCY\n";
    std::cout << "  16 MB DRAM pointer-chase  : " << std::setprecision(2) << ns_dram << " ns / load  <-- TRUE DRAM LATENCY\n";
    std::cout << "  Real silicon speedup      : " << std::setprecision(1) << (ns_dram / std::max(ns_l1, 0.05)) << "x faster\n";
    std::cout << "  Sample live LUT[layer0.q] : {";
    for (int k = 0; k < 16; ++k) std::cout << (int)arena.lut_i8[0][k] << (k < 15 ? "," : "}\n");
    std::cout << "  Sample live LUT[layer19.f]: {";
    for (int k = 0; k < 16; ++k) std::cout << (int)arena.lut_i8[N_MATS - 1][k] << (k < 15 ? "," : "}\n");
    std::cout << "========================================================================\n";
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--probe") {
        NLTAdapterArena dummy;
        std::memset(&dummy, 0, sizeof(dummy));
        run_cache_probe(dummy);
        return 0;
    }

    int n_threads = (int)std::thread::hardware_concurrency();
    if (n_threads <= 0) n_threads = 4;
    if (n_threads > 4) n_threads = 4;

    std::string st_path  = find_file("model.safetensors", "nanochat_model.safetensors");
    std::string tok_path = find_file("tokenizer.json", "nanochat_tokenizer.json");
    std::string cache_path = st_path.substr(0, st_path.find_last_of("/\\") + 1) + "nanochat_d20_g64.nltcache";

    NanoChatTokenizer tok;
    if (!tok.load_tokenizer_json(tok_path)) {
        std::cerr << "Error: could not load tokenizer.json in /storage/emulated/0/AAPapers/nanochat/\n";
        return 1;
    }

    std::vector<int8_t> emb_q8((size_t)VOCAB_SZ * D_MODEL);
    std::vector<float>  emb_sc(VOCAB_SZ);
    std::vector<int8_t> lm_q8((size_t)VOCAB_SZ * D_MODEL);
    std::vector<float>  lm_sc(VOCAB_SZ);
    NLTAdapterArena arena;
    std::memset(&arena, 0, sizeof(arena));
    std::vector<Layer> layers(N_LAYERS);

    auto t_load0 = std::chrono::high_resolution_clock::now();
    bool loaded_cache = false;
    {
        std::ifstream cf(cache_path, std::ios::binary);
        uint32_t magic = 0;
        if (cf && cf.read((char*)&magic, 4) && magic == CACHE_MAGIC) {
            std::cout << "Fast-loading Karpathy nanochat-d20 (561M) from Group-64 4-bit cache ("
                      << n_threads << " threads)... " << std::flush;
            cf.read((char*)&arena, sizeof(arena));
            cf.read((char*)emb_sc.data(), VOCAB_SZ * 4);
            cf.read((char*)emb_q8.data(), emb_q8.size());
            cf.read((char*)lm_sc.data(), VOCAB_SZ * 4);
            cf.read((char*)lm_q8.data(), lm_q8.size());
            for (int l = 0; l < N_LAYERS; ++l) {
                layers[l].q_proj.load(cf);
                layers[l].k_proj.load(cf);
                layers[l].v_proj.load(cf);
                layers[l].o_proj.load(cf);
                layers[l].fc1.load(cf);
                layers[l].fc2.load(cf);
            }
            if (cf.good()) loaded_cache = true;
        }
    }

    if (!loaded_cache) {
        std::ifstream sf(st_path, std::ios::binary);
        if (!sf) { std::cerr << "Error: could not open " << st_path << "\n"; return 1; }
        uint64_t base = 0;
        auto meta = parse_safetensors_header(sf, base);

        std::cout << "First-run quantizing Karpathy nanochat-d20 (561M) into Group-64 4-bit Nibble-LUT (2.34 KB L1D Arena, "
                  << n_threads << " threads)... " << std::flush;

        auto quant_vocab_mat = [&](const std::string& tname, std::vector<int8_t>& dst_q8, std::vector<float>& dst_sc) {
            const auto& em = meta[tname];
            std::vector<uint16_t> raw((em.off1 - em.off0) / 2);
            sf.seekg(base + em.off0);
            sf.read((char*)raw.data(), em.off1 - em.off0);
            auto q_worker = [&](int v0, int v1) {
                for (int v = v0; v < v1; ++v) {
                    const uint16_t* rp = &raw[(size_t)v * D_MODEL];
                    float mx = 1e-8f;
                    for (int i = 0; i < D_MODEL; ++i) {
                        float av = std::fabs(bf16_to_f32(rp[i]));
                        if (av > mx) mx = av;
                    }
                    float sc = mx / 127.0f, inv = 1.0f / sc;
                    dst_sc[v] = sc;
                    int8_t* dst = &dst_q8[(size_t)v * D_MODEL];
                    for (int i = 0; i < D_MODEL; ++i) {
                        int q = (int)std::lrint(bf16_to_f32(rp[i]) * inv);
                        dst[i] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            };
            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) {
                int v0 = (VOCAB_SZ * t) / n_threads, v1 = (VOCAB_SZ * (t + 1)) / n_threads;
                ts.emplace_back(q_worker, v0, v1);
            }
            for (auto& th : ts) th.join();
        };
        quant_vocab_mat("model.embed_tokens.weight", emb_q8, emb_sc);
        quant_vocab_mat("lm_head.weight", lm_q8, lm_sc);

        for (int l = 0; l < N_LAYERS; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            auto read_raw = [&](const std::string& k) {
                const auto& m = meta[p + k];
                std::vector<uint16_t> buf((m.off1 - m.off0) / 2);
                sf.seekg(base + m.off0);
                sf.read((char*)buf.data(), m.off1 - m.off0);
                return buf;
            };
            auto rq = read_raw("self_attn.q_proj.weight");
            auto rk = read_raw("self_attn.k_proj.weight");
            auto rv = read_raw("self_attn.v_proj.weight");
            auto ro = read_raw("self_attn.o_proj.weight");
            auto r1 = read_raw("mlp.fc1.weight");
            auto r2 = read_raw("mlp.fc2.weight");

            int m0 = l * 6;
            std::thread t1([&]() {
                layers[l].q_proj.quantize_from_bf16_rowmajor(rq.data(), D_MODEL, D_MODEL, m0 + 0, arena);
                layers[l].k_proj.quantize_from_bf16_rowmajor(rk.data(), D_MODEL, D_MODEL, m0 + 1, arena);
            });
            std::thread t2([&]() {
                layers[l].v_proj.quantize_from_bf16_rowmajor(rv.data(), D_MODEL, D_MODEL, m0 + 2, arena);
                layers[l].o_proj.quantize_from_bf16_rowmajor(ro.data(), D_MODEL, D_MODEL, m0 + 3, arena);
            });
            std::thread t3([&]() {
                layers[l].fc1.quantize_from_bf16_rowmajor(r1.data(), D_INTER, D_MODEL, m0 + 4, arena);
            });
            layers[l].fc2.quantize_from_bf16_rowmajor(r2.data(), D_MODEL, D_INTER, m0 + 5, arena);
            t1.join(); t2.join(); t3.join();
        }

        std::ofstream cf(cache_path, std::ios::binary);
        if (cf) {
            cf.write((const char*)&CACHE_MAGIC, 4);
            cf.write((const char*)&arena, sizeof(arena));
            cf.write((const char*)emb_sc.data(), VOCAB_SZ * 4);
            cf.write((const char*)emb_q8.data(), emb_q8.size());
            cf.write((const char*)lm_sc.data(), VOCAB_SZ * 4);
            cf.write((const char*)lm_q8.data(), lm_q8.size());
            for (int l = 0; l < N_LAYERS; ++l) {
                layers[l].q_proj.save(cf);
                layers[l].k_proj.save(cf);
                layers[l].v_proj.save(cf);
                layers[l].o_proj.save(cf);
                layers[l].fc1.save(cf);
                layers[l].fc2.save(cf);
            }
        }
    }

    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_load0).count();
    std::cout << "Ready in " << std::fixed << std::setprecision(1) << load_s << "s!\n";

    // Precompute RoPE tables (standard theta=10000)
    std::vector<float> rope_cos(MAX_SEQ * (HEAD_DIM / 2)), rope_sin(MAX_SEQ * (HEAD_DIM / 2));
    for (int pos = 0; pos < MAX_SEQ; ++pos) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            double freq = 1.0 / std::pow((double)ROPE_THETA, (2.0 * i) / HEAD_DIM);
            double ang = pos * freq;
            rope_cos[pos * (HEAD_DIM / 2) + i] = (float)std::cos(ang);
            rope_sin[pos * (HEAD_DIM / 2) + i] = (float)std::sin(ang);
        }
    }

    std::vector<float> k_cache((size_t)N_LAYERS * MAX_SEQ * D_MODEL, 0.0f);
    std::vector<float> v_cache((size_t)N_LAYERS * MAX_SEQ * D_MODEL, 0.0f);
    std::vector<float> x(D_MODEL), xn(D_MODEL), q(D_MODEL), k_cur(D_MODEL), v_cur(D_MODEL);
    std::vector<float> att_out(D_MODEL), proj(D_MODEL), h_mlp(D_INTER), logits(VOCAB_SZ);
    std::vector<float> att_scores(MAX_SEQ);
    alignas(32) int8_t xq[D_INTER], x_even[D_INTER / 2], x_odd[D_INTER / 2];
    int32_t x_blk_sum[D_INTER / BLK_SZ];

    auto quant_act = [&](const float* src, int d) -> float {
        float x_max = 1e-8f;
        for (int i = 0; i < d; ++i) x_max = std::max(x_max, std::fabs(src[i]));
        float x_scale = x_max / 127.0f, inv = 1.0f / x_scale;
        int nb = d / BLK_SZ;
        for (int blk = 0; blk < nb; ++blk) {
            int32_t s = 0;
            int base_i = blk * BLK_SZ;
            for (int i = 0; i < BLK_SZ; ++i) {
                int qi = (int)std::lrint(src[base_i + i] * inv);
                qi = std::max(-127, std::min(127, qi));
                xq[base_i + i] = (int8_t)qi;
                s += qi;
            }
            x_blk_sum[blk] = s;
        }
#if defined(__AVX2__)
        for (int i = 0; i < (d >> 1); ++i) { x_even[i] = xq[2 * i]; x_odd[i] = xq[2 * i + 1]; }
#endif
        return x_scale;
    };

    auto run_gemv = [&](const NibbleMatrix& mat, const float* in_f, float* out_f) {
        float xsc = quant_act(in_f, mat.in_d);
        if (mat.out_d >= 512 && n_threads > 1) {
            std::vector<std::thread> ts;
            ts.reserve(n_threads - 1);
            for (int t = 1; t < n_threads; ++t) {
                int o0 = (mat.out_d * t) / n_threads, o1 = (mat.out_d * (t + 1)) / n_threads;
                ts.emplace_back([&, o0, o1]() { mat.gemv_range(xq, x_even, x_odd, x_blk_sum, xsc, arena, out_f, o0, o1); });
            }
            mat.gemv_range(xq, x_even, x_odd, x_blk_sum, xsc, arena, out_f, 0, mat.out_d / n_threads);
            for (auto& th : ts) th.join();
        } else {
            mat.gemv_range(xq, x_even, x_odd, x_blk_sum, xsc, arena, out_f, 0, mat.out_d);
        }
    };

    // Karpathy nanochat RoPE + per-head QK-Norm
    auto apply_rope_and_qknorm = [&](float* vec, int pos) {
        const float* cs = &rope_cos[pos * (HEAD_DIM / 2)];
        const float* sn = &rope_sin[pos * (HEAD_DIM / 2)];
        for (int h = 0; h < N_HEADS; ++h) {
            float* vh = vec + h * HEAD_DIM;
            for (int i = 0; i < HEAD_DIM / 2; ++i) {
                float v0 = vh[i], v1 = vh[i + HEAD_DIM / 2];
                // nanochat HF uses standard rotate_half: (-v1, v0) -> (v0*cos - v1*sin, v0*sin + v1*cos)
                vh[i]                =  v0 * cs[i] + v1 * sn[i];
                vh[i + HEAD_DIM / 2] = -v0 * sn[i] + v1 * cs[i];
            }
            rmsnorm_noparam(vh, vh, HEAD_DIM);
        }
    };

    auto run_lm_head = [&](const float* in_f) {
        float xsc = quant_act(in_f, D_MODEL);
        auto worker = [&](int v0, int v1) {
            for (int v = v0; v < v1; ++v) {
                const int8_t* wp = &lm_q8[(size_t)v * D_MODEL];
                int32_t dot = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
                for (int i = 0; i < D_MODEL; i += 32) {
                    acc0 = vdotq_s32(acc0, vld1q_s8(wp + i), vld1q_s8(xq + i));
                    acc1 = vdotq_s32(acc1, vld1q_s8(wp + i + 16), vld1q_s8(xq + i + 16));
                }
                dot = vaddvq_s32(vaddq_s32(acc0, acc1));
#elif defined(__AVX2__)
                __m256i acc = _mm256_setzero_si256();
                const __m256i ones16 = _mm256_set1_epi16(1);
                for (int i = 0; i < D_MODEL; i += 32) {
                    __m256i vw = _mm256_loadu_si256((const __m256i*)(wp + i));
                    __m256i vx = _mm256_loadu_si256((const __m256i*)(xq + i));
                    __m256i aw = _mm256_abs_epi8(vw);
                    __m256i sx = _mm256_sign_epi8(vx, vw);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
                }
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
                s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
                dot = _mm_cvtsi128_si32(s);
#else
                for (int i = 0; i < D_MODEL; ++i) dot += (int32_t)wp[i] * xq[i];
#endif
                float raw_lg = (lm_sc[v] * xsc) * (float)dot;
                logits[v] = SOFT_CAP * std::tanh(raw_lg / SOFT_CAP);
            }
        };
        std::vector<std::thread> ts;
        for (int t = 1; t < n_threads; ++t) {
            int v0 = (VOCAB_SZ * t) / n_threads, v1 = (VOCAB_SZ * (t + 1)) / n_threads;
            ts.emplace_back(worker, v0, v1);
        }
        worker(0, VOCAB_SZ / n_threads);
        for (auto& th : ts) th.join();
    };

    auto forward_token = [&](int tok_id, int pos, bool need_logits) {
        const int8_t* eb = &emb_q8[(size_t)tok_id * D_MODEL];
        float esc = emb_sc[tok_id];
        for (int i = 0; i < D_MODEL; ++i) x[i] = (float)eb[i] * esc;
        rmsnorm_noparam(x.data(), x.data(), D_MODEL); // Post-embedding RMSNorm (nanochat!)

        for (int l = 0; l < N_LAYERS; ++l) {
            rmsnorm_noparam(x.data(), xn.data(), D_MODEL);
            run_gemv(layers[l].q_proj, xn.data(), q.data());
            run_gemv(layers[l].k_proj, xn.data(), k_cur.data());
            run_gemv(layers[l].v_proj, xn.data(), v_cur.data());
            apply_rope_and_qknorm(q.data(), pos);
            apply_rope_and_qknorm(k_cur.data(), pos);

            float* kc = &k_cache[((size_t)l * MAX_SEQ + pos) * D_MODEL];
            float* vc = &v_cache[((size_t)l * MAX_SEQ + pos) * D_MODEL];
            std::memcpy(kc, k_cur.data(), D_MODEL * sizeof(float));
            std::memcpy(vc, v_cur.data(), D_MODEL * sizeof(float));

            for (int h = 0; h < N_HEADS; ++h) {
                const float* qh = &q[h * HEAD_DIM];
                float smax = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = &k_cache[((size_t)l * MAX_SEQ + t) * D_MODEL + h * HEAD_DIM];
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += qh[d] * kh[d];
                    att_scores[t] = dot * ATT_SCALE;
                    if (att_scores[t] > smax) smax = att_scores[t];
                }
                float ssum = 0.0f;
                for (int t = 0; t <= pos; ++t) { att_scores[t] = std::exp(att_scores[t] - smax); ssum += att_scores[t]; }
                float inv_s = 1.0f / ssum;
                float* oh = &att_out[h * HEAD_DIM];
                std::memset(oh, 0, HEAD_DIM * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    float w = att_scores[t] * inv_s;
                    const float* vh = &v_cache[((size_t)l * MAX_SEQ + t) * D_MODEL + h * HEAD_DIM];
                    for (int d = 0; d < HEAD_DIM; ++d) oh[d] += w * vh[d];
                }
            }
            run_gemv(layers[l].o_proj, att_out.data(), proj.data());
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];

            rmsnorm_noparam(x.data(), xn.data(), D_MODEL);
            run_gemv(layers[l].fc1, xn.data(), h_mlp.data());
            for (int i = 0; i < D_INTER; ++i) {
                float r = h_mlp[i] > 0.0f ? h_mlp[i] : 0.0f;
                h_mlp[i] = r * r; // ReLU^2 activation!
            }
            run_gemv(layers[l].fc2, h_mlp.data(), proj.data());
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];
        }
        if (!need_logits) return;
        rmsnorm_noparam(x.data(), xn.data(), D_MODEL);
        run_lm_head(xn.data());
    };

    std::mt19937 rng(42);
    auto sample_top_k = [&](int top_k, float temp) {
        std::vector<std::pair<float, int>> cand;
        cand.reserve(VOCAB_SZ);
        for (int v = 0; v < VOCAB_SZ; ++v) cand.push_back({logits[v], v});
        std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        float mx = cand[0].first;
        std::vector<double> probs(top_k);
        double sum = 0.0;
        for (int i = 0; i < top_k; ++i) { probs[i] = std::exp((cand[i].first - mx) / temp); sum += probs[i]; }
        std::uniform_real_distribution<double> U(0.0, sum);
        double r = U(rng), acc = 0.0;
        for (int i = 0; i < top_k; ++i) { acc += probs[i]; if (r <= acc) return cand[i].second; }
        return cand[0].second;
    };

    int cur_pos = 0;
    std::vector<int> history;
    auto push_tokens = [&](const std::vector<int>& toks, bool want_logits_last) {
        for (size_t i = 0; i < toks.size() && cur_pos < MAX_SEQ; ++i) {
            forward_token(toks[i], cur_pos++, want_logits_last && (i + 1 == toks.size()));
            history.push_back(toks[i]);
        }
    };
    auto reset_chat = [&]() {
        cur_pos = 0;
        history.clear();
        push_tokens({TOK_BOS}, false);
    };
    reset_chat();

    std::cout << "\n=== Andrej Karpathy nanochat-d20 (561M) Group-64 4-bit NLT Live Chat ===\n";
    std::cout << "Commands: /cache (true pointer-chase L1D probe) | /clear (reset chat) | /load <file.nlt> | quit\n";
    std::string line;
    while (true) {
        std::cout << "\nVos > " << std::flush;
        if (!std::getline(std::cin, line) || line == "quit" || line == "exit") break;
        if (line.empty()) continue;
        if (line == "/cache") { run_cache_probe(arena); continue; }
        if (line == "/clear") { reset_chat(); std::cout << "[Chat reiniciado]\n"; continue; }
        if (line.rfind("/load ", 0) == 0) {
            std::string path = line.substr(6);
            std::ifstream af(path, std::ios::binary);
            if (!af) { std::cout << "[Error] Cannot open " << path << "\n"; continue; }
            int8_t tl[N_MATS][16]; float ts[N_MATS];
            bool ok = true;
            for (int m = 0; m < N_MATS; ++m) {
                af.read((char*)tl[m], 16); af.read((char*)&ts[m], 4);
                if (!af) { ok = false; break; }
            }
            if (!ok) { std::cout << "[Error] File must be exactly " << (N_MATS * 20) << " bytes\n"; continue; }
            auto t0 = std::chrono::high_resolution_clock::now();
            std::memcpy(arena.lut_i8, tl, sizeof(tl));
            std::memcpy(arena.lut_scale, ts, sizeof(ts));
            for (int m = 0; m < N_MATS; ++m)
                for (int k = 0; k < 16; ++k) arena.ulut_u8[m][k] = (uint8_t)((int)tl[m][k] + 128);
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now() - t0).count();
            std::cout << "[NLT Hot-Swap] Loaded " << (N_MATS * 20) << " bytes from " << path << " in " << ns << " ns\n";
            continue;
        }

        if (cur_pos > MAX_SEQ - 220) { reset_chat(); std::cout << "[Contexto lleno -> reiniciado]\n"; }
        std::vector<int> turn_ids = {TOK_USR_START};
        auto u1 = tok.encode(line);
        turn_ids.insert(turn_ids.end(), u1.begin(), u1.end());
        turn_ids.push_back(TOK_USR_END);
        turn_ids.push_back(TOK_AST_START);
        push_tokens(turn_ids, true);

        auto tg0 = std::chrono::high_resolution_clock::now();
        int gen = 0;
        std::cout << "nanochat > " << std::flush;
        for (; gen < 200 && cur_pos < MAX_SEQ - 4; ++gen) {
            size_t h0 = history.size() > 32 ? history.size() - 32 : 0;
            for (size_t h = h0; h < history.size(); ++h) {
                float& lg = logits[history[h]];
                lg = (lg > 0.0f) ? (lg / 1.12f) : (lg * 1.12f);
            }
            int next_id = sample_top_k(20, 0.4f);
            if (next_id == TOK_AST_END || next_id == TOK_BOS) break;
            std::cout << tok.decode_token(next_id) << std::flush;
            forward_token(next_id, cur_pos++, true);
            history.push_back(next_id);
        }
        push_tokens({TOK_AST_END}, false);

        double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        std::cout << "\n\n[" << gen << " tokens in " << std::fixed << std::setprecision(2) << dt
                  << "s -> " << (gen / std::max(dt, 1e-6)) << " tok/s | Group-64 NLT 2.34 KB L1D Arena | ctx "
                  << cur_pos << "/" << MAX_SEQ << "]\n";
    }
    return 0;
}
