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
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

// ============================================================================
// Live Interactive Google DeepMind Gemma-3-1B-IT Chat Engine powered by
// Group-64 4-bit Nibble-LUT (NLT)
// - Architecture: 26 layers, hidden=1152, intermediate=6912, 4Q/1KV MQA (head_dim=256, Q_dim=1024),
//                 Gemma (1+w) RMSNorm (4 norms/layer + QK-Norm), Dual RoPE (local 10k / global 1M),
//                 Interleaved Sliding-Window Attention (window=512, pattern=6), GeGLU (gelu_pytorch_tanh),
//                 tied embeddings (vocab=262,144, scaled by sqrt(1152))
// - 182 linear matrices -> 3,640-byte (3.55 KB) contiguous L1D-resident NLT Adapter Arena
//   (57 cache lines = 5.55% of a 64 KB L1D cache!)
// - ARMv8.2-A NEON (vqtbl1q_s8 + vdotq_s32) on Galaxy Z Fold 5 AND x86-64 AVX2
// - Automatic 4-bit .nltcache fast-boot file (~1.5s startup after first quantization)
// - True pointer-chasing /cache hardware latency probe (un-unrollable L1D vs 16 MB DRAM)
// - Multi-turn conversation history (/clear to reset, /load <3640B.nlt> for live hot-swap)
//
// Compile on Galaxy Z Fold 5 (Termux or Cxxdroid):
//   clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread chat_gemma3_1b_nlt_neon.cpp -o ~/chat_gemma3
// ============================================================================

static constexpr int N_LAYERS    = 26;
static constexpr int D_MODEL     = 1152;
static constexpr int D_INTER     = 6912;
static constexpr int N_HEADS     = 4;
static constexpr int N_KV        = 1;
static constexpr int HEAD_DIM    = 256;
static constexpr int Q_DIM       = N_HEADS * HEAD_DIM; // 1024
static constexpr int KV_DIM      = N_KV * HEAD_DIM;    // 256
static constexpr int VOCAB_SZ    = 262144;
static constexpr int MAX_SEQ     = 1024;
static constexpr int SLIDE_WIN   = 512;
static constexpr int SLIDE_PAT   = 6;                  // Global attn every 6th layer (5,11,17,23)
static constexpr int BLK_SZ      = 64;                 // Group-64 block scaling
static constexpr int N_MATS      = N_LAYERS * 7;       // 182 matrices -> 3,640 bytes INT8 NLT adapter!
static constexpr float RMS_EPS   = 1e-6f;
static constexpr float ROPE_LOC  = 10000.0f;
static constexpr float ROPE_GLOB = 1000000.0f;
static constexpr float ATT_SCALE = 0.0625f;            // 1.0 / sqrt(256.0)
static constexpr float EMB_SCALE = 33.9411255f;        // sqrt(1152.0)

// Gemma-3 special token IDs
static constexpr int TOK_EOS   = 1;     // <eos>
static constexpr int TOK_BOS   = 2;     // <bos>
static constexpr int TOK_SOT   = 105;   // <start_of_turn>
static constexpr int TOK_EOT   = 106;   // <end_of_turn>
static constexpr int TOK_NL    = 107;   // \n
static constexpr int TOK_USER  = 2364;  // user
static constexpr int TOK_MODEL = 4368;  // model
static constexpr uint32_t CACHE_MAGIC = 0x474D3331; // "GM31"

static std::string find_file(const std::string& name, const std::string& alt_name = "") {
    const char* dirs[] = {
        "/storage/emulated/0/AAPapers/gemma3/",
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

// ---------- UTF-8 / SentencePiece-BPE Tokenizer (Gemma-3 tokenizer.json) ----------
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

struct Gemma3Tokenizer {
    std::unordered_map<std::string, int> encoder;
    std::vector<std::string> decoder;
    std::unordered_map<std::string, int> bpe_ranks;
    int byte_tok[256];

    bool load_tokenizer_json(const std::string& path) {
        std::fill(byte_tok, byte_tok + 256, -1);
        std::ifstream tf(path);
        if (!tf) return false;
        std::string s((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        size_t N = s.size();

        decoder.resize(VOCAB_SZ);
        encoder.reserve(280000);
        bpe_ranks.reserve(550000);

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
                if (key.size() == 6 && key[0] == '<' && key[1] == '0' && key[2] == 'x' && key[5] == '>') {
                    int b = (int)std::strtol(key.substr(3, 2).c_str(), nullptr, 16);
                    if (b >= 0 && b < 256) byte_tok[b] = id;
                }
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
                std::string k;
                k.reserve(a.size() + 1 + b.size());
                k += a; k.push_back('\x01'); k += b;
                bpe_ranks[std::move(k)] = rank++;
            } else if (s[i] == '"') {
                std::string pair = parse_json_string(s, i);
                size_t sp = pair.find(' ');
                if (sp != std::string::npos) pair[sp] = '\x01';
                bpe_ranks[std::move(pair)] = rank++;
            } else {
                ++i;
            }
        }
        return encoder.size() >= 250000 && bpe_ranks.size() > 400000;
    }

    std::vector<int> encode(const std::string& text) const {
        // Normalizer: replace ASCII space with SentencePiece metaspace ▁ (\xE2\x96\x81)
        std::string norm;
        norm.reserve(text.size() * 2);
        for (char c : text) {
            if (c == ' ') norm += "\xE2\x96\x81";
            else norm.push_back(c);
        }
        // Split into UTF-8 characters (with byte fallback for unknown chars)
        std::vector<std::string> syms;
        for (size_t i = 0; i < norm.size();) {
            unsigned char c = (unsigned char)norm[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
            if (i + len > norm.size()) len = norm.size() - i;
            std::string ch = norm.substr(i, len);
            if (encoder.find(ch) != encoder.end()) {
                syms.push_back(std::move(ch));
            } else {
                for (size_t k = 0; k < len; ++k) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned char)norm[i + k]);
                    syms.emplace_back(buf);
                }
            }
            i += len;
        }
        // Standard greedy BPE merge loop
        std::string key;
        while (syms.size() > 1) {
            int best_rank = std::numeric_limits<int>::max();
            int best_pos = -1;
            for (size_t j = 0; j + 1 < syms.size(); ++j) {
                key.clear();
                key += syms[j]; key.push_back('\x01'); key += syms[j + 1];
                auto it = bpe_ranks.find(key);
                if (it != bpe_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = (int)j;
                }
            }
            if (best_pos < 0) break;
            syms[best_pos] += syms[best_pos + 1];
            syms.erase(syms.begin() + best_pos + 1);
        }
        std::vector<int> ids;
        ids.reserve(syms.size());
        for (const auto& sym : syms) {
            auto it = encoder.find(sym);
            if (it != encoder.end()) ids.push_back(it->second);
        }
        return ids;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= VOCAB_SZ || decoder[id].empty()) return "";
        const std::string& t = decoder[id];
        if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>') {
            char b = (char)std::strtol(t.substr(3, 2).c_str(), nullptr, 16);
            return std::string(1, b);
        }
        // Replace ▁ (\xE2\x96\x81) with space
        std::string out;
        out.reserve(t.size());
        for (size_t i = 0; i < t.size();) {
            if (i + 2 < t.size() && (unsigned char)t[i] == 0xE2 &&
                (unsigned char)t[i + 1] == 0x96 && (unsigned char)t[i + 2] == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(t[i++]);
            }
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

static std::vector<float> read_bf16_as_f32(std::ifstream& f, uint64_t base, const TensorMeta& m) {
    size_t n = (m.off1 - m.off0) / 2;
    std::vector<uint16_t> raw(n);
    f.seekg(base + m.off0);
    f.read((char*)raw.data(), m.off1 - m.off0);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f32(raw[i]);
    return v;
}

// ---------- Contiguous 3,640-byte (3.55 KB) L1D-Resident NLT Adapter Arena ----------
struct alignas(64) NLTAdapterArena {
    int8_t  lut_i8[N_MATS][16];  // 182 * 16 = 2,912 bytes
    float   lut_scale[N_MATS];   // 182 * 4  =   728 bytes  (Total = 3,640 bytes = 3.55 KB!)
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
    std::vector<float> in_ln_w, post_attn_ln_w, pre_ff_ln_w, post_ff_ln_w;
    std::vector<float> q_norm_w, k_norm_w;
    NibbleMatrix q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
};

// Gemma-3 RMSNorm uses (1.0f + w[i])!
static inline void rmsnorm_gemma(const float* x, const float* w, float* y, int d) {
    float ss = 0.0f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / d + RMS_EPS);
    for (int i = 0; i < d; ++i) y[i] = x[i] * inv * (1.0f + w[i]);
}

static inline float gelu_pytorch_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// ---------- Big-First Core Detection + Hybrid SpinPool (from duel_v1_3_mt) ----------
static inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static void pin_to_core(int cpu_id) {
#ifdef __linux__
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);
#else
    (void)cpu_id;
#endif
}

static std::vector<int> detect_cores_big_first() {
#ifdef __linux__
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#else
    long n = (long)std::thread::hardware_concurrency();
#endif
    if (n <= 0) n = 1;
    std::vector<std::pair<long, int>> cores;
    cores.reserve((size_t)n);
    for (int c = 0; c < (int)n; ++c) {
        long freq = 0;
#ifdef __linux__
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        if (FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%ld", &freq) != 1) freq = 0;
            std::fclose(f);
        }
#endif
        cores.push_back({freq, c});
    }
    std::sort(cores.begin(), cores.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second;
    });
    std::vector<int> ids;
    ids.reserve(cores.size());
    for (auto& p : cores) ids.push_back(p.second);
    return ids;
}

class SpinPool {
public:
    SpinPool(int nthreads, const std::vector<int>& core_order)
        : nthreads_(std::max(1, nthreads)), cores_(core_order) {
        if (!cores_.empty()) pin_to_core(cores_[0]);
        if (nthreads_ > 1) {
            workers_.reserve((size_t)(nthreads_ - 1));
            for (int t = 1; t < nthreads_; ++t) {
                int cpu = cores_.empty() ? t : cores_[t % cores_.size()];
                workers_.emplace_back(&SpinPool::worker_entry, this, t, cpu);
            }
            while (ready_.load(std::memory_order_acquire) < nthreads_ - 1) cpu_relax();
        }
    }

    ~SpinPool() {
        if (nthreads_ > 1) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_relaxed);
                hot_.store(true, std::memory_order_relaxed);
                gen_.fetch_add(1, std::memory_order_release);
            }
            cv_.notify_all();
            for (auto& w : workers_) w.join();
        }
    }

    void set_hot(bool h) {
        if (nthreads_ <= 1) return;
        if (h) {
            std::lock_guard<std::mutex> lk(mu_);
            hot_.store(true, std::memory_order_release);
            cv_.notify_all();
        } else {
            hot_.store(false, std::memory_order_release);
        }
    }

    int size() const { return nthreads_; }

    template <typename F>
    void run(F&& f) {
        if (nthreads_ == 1) { f(0, 1); return; }
        using Fn = typename std::remove_reference<F>::type;
        ctx_ = &f;
        fn_ = [](int tid, int nt, void* p) { (*static_cast<Fn*>(p))(tid, nt); };
        if (!hot_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1, std::memory_order_release);
            cv_.notify_all();
        } else {
            gen_.fetch_add(1, std::memory_order_release);
        }
        f(0, nthreads_);
        while (done_.load(std::memory_order_acquire) < nthreads_ - 1) cpu_relax();
        done_.store(0, std::memory_order_relaxed);
    }

private:
    void worker_entry(int tid, int cpu) {
        pin_to_core(cpu);
        uint64_t my_gen = 0;
        ready_.fetch_add(1, std::memory_order_release);
        for (;;) {
            uint64_t g;
            while ((g = gen_.load(std::memory_order_acquire)) == my_gen) {
                if (hot_.load(std::memory_order_acquire)) {
                    cpu_relax();
                } else {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() {
                        return gen_.load(std::memory_order_acquire) != my_gen ||
                               hot_.load(std::memory_order_acquire) ||
                               stop_.load(std::memory_order_relaxed);
                    });
                }
            }
            my_gen = g;
            if (stop_.load(std::memory_order_relaxed)) break;
            fn_(tid, nthreads_, ctx_);
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    int nthreads_;
    std::vector<int> cores_;
    std::vector<std::thread> workers_;
    void (*fn_)(int, int, void*) = nullptr;
    void* ctx_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> ready_{0};
    alignas(64) std::atomic<bool> hot_{false};
    alignas(64) std::atomic<bool> stop_{false};
};

static volatile uint64_t g_bw_sink = 0;

__attribute__((noinline))
static uint64_t stream_read_chunk(const uint8_t* __restrict__ ptr, size_t bytes) {
#if defined(__aarch64__)
    uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0);
    uint8x16_t a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
    size_t n = bytes & ~size_t(63);
    for (size_t i = 0; i < n; i += 64) {
        a0 = veorq_u8(a0, vld1q_u8(ptr + i + 0));
        a1 = veorq_u8(a1, vld1q_u8(ptr + i + 16));
        a2 = veorq_u8(a2, vld1q_u8(ptr + i + 32));
        a3 = veorq_u8(a3, vld1q_u8(ptr + i + 48));
    }
    uint8x16_t acc = veorq_u8(veorq_u8(a0, a1), veorq_u8(a2, a3));
    return vgetq_lane_u64(vreinterpretq_u64_u8(acc), 0) ^
           vgetq_lane_u64(vreinterpretq_u64_u8(acc), 1);
#else
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const uint64_t* p = (const uint64_t*)ptr;
    size_t n = (bytes & ~size_t(31)) / 8;
    for (size_t i = 0; i < n; i += 4) {
        s0 ^= p[i]; s1 ^= p[i + 1]; s2 ^= p[i + 2]; s3 ^= p[i + 3];
    }
    return s0 ^ s1 ^ s2 ^ s3;
#endif
}

static double measure_dram_roof_gbs(SpinPool& pool) {
    constexpr size_t TOTAL = 128ULL * 1024 * 1024;
    constexpr size_t CHUNK = 32ULL * 1024 * 1024;
    std::vector<uint8_t> buf(TOTAL, 0xA5);
    int slots = (int)(TOTAL / CHUNK);
    int reps = 12;
    pool.set_hot(true);
    std::vector<double> trials;
    for (int tr = 0; tr < 3; ++tr) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            const uint8_t* base = buf.data() + (size_t)(i % slots) * CHUNK;
            pool.run([&](int tid, int nt) {
                size_t s = ((CHUNK / 64) * (size_t)tid / (size_t)nt) * 64;
                size_t e = ((CHUNK / 64) * (size_t)(tid + 1) / (size_t)nt) * 64;
                uint64_t r = stream_read_chunk(base + s, e - s);
                if (tid == 0) g_bw_sink ^= r;
            });
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        trials.push_back((double)CHUNK / (us * 1e3));
    }
    pool.set_hot(false);
    std::sort(trials.begin(), trials.end());
    return trials[1];
}

// ---------- MESI-K64 L2 Cache-Coherence Entropy Seeder (Pirolo 2026) ----------
// Exploits deliberate L2/L3 MESI write-contention across SpinPool Prime/Big cores
// (K=64 handoffs/sample to overcome ARM64 52.08ns cntvct_el0 quantization) with
// NIST SP 800-90B RCT/APT health checks and FIPS-202 SHAKE-256 conditioning.
static inline uint64_t hw_cycles_start() noexcept {
#if defined(__aarch64__)
    uint64_t v;
    asm volatile("isb; mrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#elif defined(__x86_64__) || defined(_M_X64)
    unsigned lo, hi;
    asm volatile("lfence; rdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

static inline uint64_t hw_cycles_end() noexcept {
#if defined(__aarch64__)
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0; isb" : "=r"(v) :: "memory");
    return v;
#elif defined(__x86_64__) || defined(_M_X64)
    unsigned lo, hi, aux;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

static inline uint64_t rotl64(uint64_t x, int s) { return (x << s) | (x >> (64 - s)); }

static void keccak_f1600(uint64_t st[25]) {
    static const uint64_t RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
    };
    static const int R[24] = {
        1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
        27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
    };
    static const int PI[24] = {
        10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
        15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
    };
    uint64_t bc[5];
    for (int rnd = 0; rnd < 24; ++rnd) {
        for (int i = 0; i < 5; ++i) bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        for (int i = 0; i < 5; ++i) {
            uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = PI[i];
            bc[0] = st[j];
            st[j] = rotl64(t, R[i]);
            t = bc[0];
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        st[0] ^= RC[rnd];
    }
}

static void shake256_simple(const uint8_t* in, size_t in_len, uint8_t* out, size_t out_len) {
    constexpr size_t RATE = 136;
    uint64_t st[25]{};
    uint8_t* stb = reinterpret_cast<uint8_t*>(st);
    size_t pos = 0;
    for (size_t i = 0; i < in_len; ++i) {
        stb[pos++] ^= in[i];
        if (pos == RATE) { keccak_f1600(st); pos = 0; }
    }
    stb[pos] ^= 0x1F;
    stb[RATE - 1] ^= 0x80;
    keccak_f1600(st);
    size_t out_pos = 0;
    while (out_pos < out_len) {
        size_t take = std::min(RATE, out_len - out_pos);
        std::memcpy(out + out_pos, stb, take);
        out_pos += take;
        if (out_pos < out_len) keccak_f1600(st);
    }
}

struct alignas(64) MesiCacheSlot {
    std::atomic<uint64_t> val{0};
    std::atomic<int> last_tid{-1};
};

struct MesiSeedReport {
    uint64_t seed64{0};
    size_t samples{0};
    size_t handoffs{0};
    size_t total_ops{0};
    size_t max_rct{0};
    size_t max_apt{0};
    bool rct_pass{false};
    bool apt_pass{false};
    double elapsed_ms{0.0};
};

static MesiSeedReport harvest_mesi_k64_seed(SpinPool& pool, size_t target_samples = 4096, int k_handoffs = 64) {
    MesiSeedReport rep;
    int nt = pool.size();
    size_t iters_per_t = (target_samples + (size_t)nt - 1) / (size_t)nt;
    MesiCacheSlot slots[4];
    std::atomic<size_t> total_ho{0};
    std::vector<std::vector<uint64_t>> raw(nt, std::vector<uint64_t>(iters_per_t));

    auto t_wall0 = std::chrono::steady_clock::now();
    pool.set_hot(true);
    pool.run([&](int tid, int) {
        size_t local_ho = 0;
        uint64_t acc = static_cast<uint64_t>(tid + 1) * 0x9E3779B97F4A7C15ULL ^ hw_cycles_start();
        for (size_t i = 0; i < iters_per_t; ++i) {
            uint64_t t0 = hw_cycles_start();
            for (int k = 0; k < k_handoffs; ++k) {
                size_t idx = (acc + static_cast<size_t>(k) + static_cast<size_t>(tid)) & 3u;
                int prev_t = slots[idx].last_tid.exchange(tid, std::memory_order_acq_rel);
                uint64_t prev = slots[idx].val.fetch_add(acc ^ static_cast<uint64_t>(k), std::memory_order_acq_rel);
                if (prev_t != -1 && prev_t != tid) ++local_ho;
                acc ^= (prev >> 17) + 0x9E3779B97F4A7C15ULL;
            }
            uint64_t t1 = hw_cycles_end();
            uint64_t dt = t1 - t0;
            raw[tid][i] = dt;
            acc ^= (dt * 0xBF58476D1CE4E5B9ULL);
        }
        total_ho.fetch_add(local_ho, std::memory_order_relaxed);
    });
    pool.set_hot(false);
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();

    std::vector<uint64_t> flat;
    flat.reserve((size_t)nt * iters_per_t);
    for (size_t i = 0; i < iters_per_t; ++i)
        for (int t = 0; t < nt; ++t) flat.push_back(raw[t][i]);

    // NIST SP 800-90B Continuous Health Tests (RCT cutoff=68, APT W=512 cutoff=450 for H_min >= 0.30)
    size_t max_run = 1, cur_run = 1;
    for (size_t i = 1; i < flat.size(); ++i) {
        if ((flat[i] & 0xFFu) == (flat[i - 1] & 0xFFu)) {
            if (++cur_run > max_run) max_run = cur_run;
        } else {
            cur_run = 1;
        }
    }
    constexpr size_t APT_W = 512;
    size_t max_apt = 0;
    for (size_t s = 0; s + APT_W <= flat.size(); s += APT_W) {
        uint8_t ref = static_cast<uint8_t>(flat[s] & 0xFFu);
        size_t cnt = 1;
        for (size_t j = 1; j < APT_W; ++j)
            if (static_cast<uint8_t>(flat[s + j] & 0xFFu) == ref) ++cnt;
        if (cnt > max_apt) max_apt = cnt;
    }

    // Mix MESI transcript + final cache-line states + wall timestamp via SHAKE-256 -> 64-bit sampler seed
    std::vector<uint8_t> transcript(flat.size() * sizeof(uint64_t) + 40);
    std::memcpy(transcript.data(), flat.data(), flat.size() * sizeof(uint64_t));
    for (int i = 0; i < 4; ++i) {
        uint64_t v = slots[i].val.load(std::memory_order_relaxed);
        std::memcpy(transcript.data() + flat.size() * sizeof(uint64_t) + i * 8, &v, 8);
    }
    uint64_t now_ns = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    std::memcpy(transcript.data() + flat.size() * sizeof(uint64_t) + 32, &now_ns, 8);

    uint8_t digest[32]{};
    shake256_simple(transcript.data(), transcript.size(), digest, 32);
    uint64_t s64 = 0;
    std::memcpy(&s64, digest, 8);

    rep.seed64 = s64;
    rep.samples = flat.size();
    rep.handoffs = total_ho.load();
    rep.total_ops = flat.size() * (size_t)k_handoffs;
    rep.max_rct = max_run;
    rep.max_apt = max_apt;
    rep.rct_pass = (max_run < 68);
    rep.apt_pass = (max_apt < 450);
    return rep;
}

static void print_mesi_report(const MesiSeedReport& r) {
    double pct = r.total_ops ? (100.0 * (double)r.handoffs / (double)r.total_ops) : 0.0;
    std::cout << "[MESI-K64 L2 Entropy] " << r.samples << " samples in "
              << std::fixed << std::setprecision(2) << r.elapsed_ms << " ms | handoffs="
              << r.handoffs << "/" << r.total_ops << " (" << std::setprecision(1) << pct << "%) | "
              << "SP800-90B RCT=" << r.max_rct << (r.rct_pass ? " (PASS)" : " (WARN)")
              << " APT=" << r.max_apt << "/512" << (r.apt_pass ? " (PASS)" : " (WARN)")
              << " | seed=0x" << std::hex << r.seed64 << std::dec << "\n";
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

static void run_cache_probe(const NLTAdapterArena& arena, SpinPool* pool = nullptr) {
    const size_t nlt_bytes = sizeof(arena.lut_i8) + sizeof(arena.lut_scale); // 3,640 B
    const size_t nlt_lines = (nlt_bytes + 63) / 64;                          // 57 cache lines
    double ns_l1   = measure_pointer_chase_ns(nlt_lines, 2000000);           // 3.55 KB (L1D resident)
    double ns_dram = measure_pointer_chase_ns(262144, 500000);               // 16 MB (cold DRAM)

    std::cout << "\n=== [TRUE Pointer-Chasing L1D vs DRAM Probe (Google Gemma-3-1B-IT)] ===\n";
    std::cout << "  NLT Adapter Arena address : 0x" << std::hex << (uintptr_t)&arena << std::dec << " (64-byte aligned)\n";
    std::cout << "  Contiguous adapter size   : " << nlt_bytes << " bytes (" << std::fixed << std::setprecision(2)
              << (nlt_bytes / 1024.0) << " KB = " << nlt_lines << " cache lines = "
              << (100.0 * nlt_bytes / 65536.0) << "% of 64 KB L1D)\n";
    std::cout << "  3.55 KB L1D pointer-chase : " << std::setprecision(2) << ns_l1 << " ns / load  <-- TRUE L1D LATENCY\n";
    std::cout << "  16 MB DRAM pointer-chase  : " << std::setprecision(2) << ns_dram << " ns / load  <-- TRUE DRAM LATENCY\n";
    std::cout << "  Real silicon speedup      : " << std::setprecision(1) << (ns_dram / std::max(ns_l1, 0.05)) << "x faster\n";
    std::cout << "  Sample live LUT[layer0.q] : {";
    for (int k = 0; k < 16; ++k) std::cout << (int)arena.lut_i8[0][k] << (k < 15 ? "," : "}\n");
    std::cout << "  Sample live LUT[layer25.d]: {";
    for (int k = 0; k < 16; ++k) std::cout << (int)arena.lut_i8[N_MATS - 1][k] << (k < 15 ? "," : "}\n");
    if (pool) {
        double roof_gbs = measure_dram_roof_gbs(*pool);
        std::cout << "  Empirical DRAM roof (" << pool->size() << "T)  : " << std::setprecision(1) << roof_gbs
                  << " GB/s (NEON 128MB cold stream)\n";
    }
    std::cout << "=======================================================================\n";
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--probe") {
        NLTAdapterArena dummy;
        std::memset(&dummy, 0, sizeof(dummy));
        run_cache_probe(dummy);
        return 0;
    }

    auto cores = detect_cores_big_first();
    int max_c = (int)cores.size();
    int n_threads = std::min(max_c, 6);
    if (argc > 1) {
        int req = std::atoi(argv[1]);
        if (req >= 1 && req <= max_c) n_threads = req;
    }
    SpinPool pool(n_threads, cores);

    std::string st_path  = find_file("model.safetensors", "gemma3_model.safetensors");
    std::string tok_path = find_file("tokenizer.json", "gemma3_tokenizer.json");
    std::string cache_path = st_path.substr(0, st_path.find_last_of("/\\") + 1) + "gemma3_1b_g64.nltcache";

    Gemma3Tokenizer tok;
    if (!tok.load_tokenizer_json(tok_path)) {
        std::cerr << "Error: could not load tokenizer.json in /storage/emulated/0/AAPapers/gemma3/\n";
        return 1;
    }

    std::vector<int8_t> lm_q8((size_t)VOCAB_SZ * D_MODEL);
    std::vector<float>  lm_sc(VOCAB_SZ);
    std::vector<float>  norm_w(D_MODEL);
    NLTAdapterArena arena;
    std::memset(&arena, 0, sizeof(arena));
    std::vector<Layer> layers(N_LAYERS);

    auto t_load0 = std::chrono::high_resolution_clock::now();
    bool loaded_cache = false;
    {
        std::ifstream cf(cache_path, std::ios::binary);
        uint32_t magic = 0;
        if (cf && cf.read((char*)&magic, 4) && magic == CACHE_MAGIC) {
            std::cout << "Fast-loading Google Gemma-3-1B-IT from Group-64 4-bit cache ("
                      << n_threads << " threads)... " << std::flush;
            cf.read((char*)&arena, sizeof(arena));
            cf.read((char*)norm_w.data(), D_MODEL * 4);
            cf.read((char*)lm_sc.data(), VOCAB_SZ * 4);
            cf.read((char*)lm_q8.data(), lm_q8.size());
            for (int l = 0; l < N_LAYERS; ++l) {
                layers[l].in_ln_w.resize(D_MODEL);
                layers[l].post_attn_ln_w.resize(D_MODEL);
                layers[l].pre_ff_ln_w.resize(D_MODEL);
                layers[l].post_ff_ln_w.resize(D_MODEL);
                layers[l].q_norm_w.resize(HEAD_DIM);
                layers[l].k_norm_w.resize(HEAD_DIM);
                cf.read((char*)layers[l].in_ln_w.data(), D_MODEL * 4);
                cf.read((char*)layers[l].post_attn_ln_w.data(), D_MODEL * 4);
                cf.read((char*)layers[l].pre_ff_ln_w.data(), D_MODEL * 4);
                cf.read((char*)layers[l].post_ff_ln_w.data(), D_MODEL * 4);
                cf.read((char*)layers[l].q_norm_w.data(), HEAD_DIM * 4);
                cf.read((char*)layers[l].k_norm_w.data(), HEAD_DIM * 4);
                layers[l].q_proj.load(cf);
                layers[l].k_proj.load(cf);
                layers[l].v_proj.load(cf);
                layers[l].o_proj.load(cf);
                layers[l].gate_proj.load(cf);
                layers[l].up_proj.load(cf);
                layers[l].down_proj.load(cf);
            }
            if (cf.good()) loaded_cache = true;
        }
    }

    if (!loaded_cache) {
        std::ifstream sf(st_path, std::ios::binary);
        if (!sf) { std::cerr << "Error: could not open " << st_path << "\n"; return 1; }
        uint64_t base = 0;
        auto meta = parse_safetensors_header(sf, base);

        std::cout << "First-run quantizing Google Gemma-3-1B-IT into Group-64 4-bit Nibble-LUT (3.55 KB L1D Arena, "
                  << n_threads << " threads)... " << std::flush;

        const auto& em = meta["model.embed_tokens.weight"];
        std::vector<uint16_t> embed_bf16((em.off1 - em.off0) / 2);
        sf.seekg(base + em.off0);
        sf.read((char*)embed_bf16.data(), em.off1 - em.off0);
        if (!sf) { std::cerr << "\nError: truncated model.safetensors (expected 1999811208 bytes)!\n"; return 1; }

        {
            auto q_worker = [&](int v0, int v1) {
                for (int v = v0; v < v1; ++v) {
                    const uint16_t* rp = &embed_bf16[(size_t)v * D_MODEL];
                    float mx = 1e-8f;
                    for (int i = 0; i < D_MODEL; ++i) {
                        float av = std::fabs(bf16_to_f32(rp[i]));
                        if (av > mx) mx = av;
                    }
                    float sc = mx / 127.0f, inv = 1.0f / sc;
                    lm_sc[v] = sc;
                    int8_t* dst = &lm_q8[(size_t)v * D_MODEL];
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
        }
        embed_bf16.clear(); embed_bf16.shrink_to_fit();

        norm_w = read_bf16_as_f32(sf, base, meta["model.norm.weight"]);
        for (int l = 0; l < N_LAYERS; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            layers[l].in_ln_w        = read_bf16_as_f32(sf, base, meta[p + "input_layernorm.weight"]);
            layers[l].post_attn_ln_w = read_bf16_as_f32(sf, base, meta[p + "post_attention_layernorm.weight"]);
            layers[l].pre_ff_ln_w    = read_bf16_as_f32(sf, base, meta[p + "pre_feedforward_layernorm.weight"]);
            layers[l].post_ff_ln_w   = read_bf16_as_f32(sf, base, meta[p + "post_feedforward_layernorm.weight"]);
            layers[l].q_norm_w       = read_bf16_as_f32(sf, base, meta[p + "self_attn.q_norm.weight"]);
            layers[l].k_norm_w       = read_bf16_as_f32(sf, base, meta[p + "self_attn.k_norm.weight"]);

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
            auto rg = read_raw("mlp.gate_proj.weight");
            auto ru = read_raw("mlp.up_proj.weight");
            auto rd = read_raw("mlp.down_proj.weight");
            if (!sf) { std::cerr << "\nError: truncated model.safetensors at layer " << l << "!\n"; return 1; }

            int m0 = l * 7;
            std::thread t1([&]() {
                layers[l].q_proj.quantize_from_bf16_rowmajor(rq.data(), Q_DIM,   D_MODEL, m0 + 0, arena);
                layers[l].k_proj.quantize_from_bf16_rowmajor(rk.data(), KV_DIM,  D_MODEL, m0 + 1, arena);
                layers[l].v_proj.quantize_from_bf16_rowmajor(rv.data(), KV_DIM,  D_MODEL, m0 + 2, arena);
                layers[l].o_proj.quantize_from_bf16_rowmajor(ro.data(), D_MODEL, Q_DIM,   m0 + 3, arena);
            });
            std::thread t2([&]() {
                layers[l].gate_proj.quantize_from_bf16_rowmajor(rg.data(), D_INTER, D_MODEL, m0 + 4, arena);
            });
            std::thread t3([&]() {
                layers[l].up_proj.quantize_from_bf16_rowmajor(ru.data(), D_INTER, D_MODEL, m0 + 5, arena);
            });
            layers[l].down_proj.quantize_from_bf16_rowmajor(rd.data(), D_MODEL, D_INTER, m0 + 6, arena);
            t1.join(); t2.join(); t3.join();
        }

        std::ofstream cf(cache_path, std::ios::binary);
        if (cf) {
            cf.write((const char*)&CACHE_MAGIC, 4);
            cf.write((const char*)&arena, sizeof(arena));
            cf.write((const char*)norm_w.data(), D_MODEL * 4);
            cf.write((const char*)lm_sc.data(), VOCAB_SZ * 4);
            cf.write((const char*)lm_q8.data(), lm_q8.size());
            for (int l = 0; l < N_LAYERS; ++l) {
                cf.write((const char*)layers[l].in_ln_w.data(), D_MODEL * 4);
                cf.write((const char*)layers[l].post_attn_ln_w.data(), D_MODEL * 4);
                cf.write((const char*)layers[l].pre_ff_ln_w.data(), D_MODEL * 4);
                cf.write((const char*)layers[l].post_ff_ln_w.data(), D_MODEL * 4);
                cf.write((const char*)layers[l].q_norm_w.data(), HEAD_DIM * 4);
                cf.write((const char*)layers[l].k_norm_w.data(), HEAD_DIM * 4);
                layers[l].q_proj.save(cf);
                layers[l].k_proj.save(cf);
                layers[l].v_proj.save(cf);
                layers[l].o_proj.save(cf);
                layers[l].gate_proj.save(cf);
                layers[l].up_proj.save(cf);
                layers[l].down_proj.save(cf);
            }
        }
    }

    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_load0).count();
    std::cout << "Ready in " << std::fixed << std::setprecision(1) << load_s << "s!\n";

    // Precompute Dual RoPE tables (local theta=10k, global theta=1M)
    std::vector<float> cos_loc(MAX_SEQ * (HEAD_DIM / 2)), sin_loc(MAX_SEQ * (HEAD_DIM / 2));
    std::vector<float> cos_glb(MAX_SEQ * (HEAD_DIM / 2)), sin_glb(MAX_SEQ * (HEAD_DIM / 2));
    for (int pos = 0; pos < MAX_SEQ; ++pos) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            double fl = 1.0 / std::pow((double)ROPE_LOC,  (2.0 * i) / HEAD_DIM);
            double fg = 1.0 / std::pow((double)ROPE_GLOB, (2.0 * i) / HEAD_DIM);
            cos_loc[pos * (HEAD_DIM / 2) + i] = (float)std::cos(pos * fl);
            sin_loc[pos * (HEAD_DIM / 2) + i] = (float)std::sin(pos * fl);
            cos_glb[pos * (HEAD_DIM / 2) + i] = (float)std::cos(pos * fg);
            sin_glb[pos * (HEAD_DIM / 2) + i] = (float)std::sin(pos * fg);
        }
    }

    std::vector<float> k_cache((size_t)N_LAYERS * MAX_SEQ * KV_DIM, 0.0f);
    std::vector<float> v_cache((size_t)N_LAYERS * MAX_SEQ * KV_DIM, 0.0f);
    std::vector<float> x(D_MODEL), xn(D_MODEL), q(Q_DIM), k_cur(KV_DIM), v_cur(KV_DIM);
    std::vector<float> att_out(Q_DIM), proj(D_MODEL), gate(D_INTER), up(D_INTER), logits(VOCAB_SZ);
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

    auto run_gemv_q = [&](const NibbleMatrix& mat, float xsc, float* out_f) {
        if (mat.out_d >= 256 && n_threads > 1) {
            pool.run([&](int tid, int nt) {
                int o0 = (mat.out_d * tid) / nt;
                int o1 = (mat.out_d * (tid + 1)) / nt;
                mat.gemv_range(xq, x_even, x_odd, x_blk_sum, xsc, arena, out_f, o0, o1);
            });
        } else {
            mat.gemv_range(xq, x_even, x_odd, x_blk_sum, xsc, arena, out_f, 0, mat.out_d);
        }
    };
    auto run_gemv = [&](const NibbleMatrix& mat, const float* in_f, float* out_f) {
        float xsc = quant_act(in_f, mat.in_d);
        run_gemv_q(mat, xsc, out_f);
    };

    auto apply_rope = [&](float* vec, int n_heads, int pos, bool is_global) {
        const float* cs = is_global ? &cos_glb[pos * (HEAD_DIM / 2)] : &cos_loc[pos * (HEAD_DIM / 2)];
        const float* sn = is_global ? &sin_glb[pos * (HEAD_DIM / 2)] : &sin_loc[pos * (HEAD_DIM / 2)];
        for (int h = 0; h < n_heads; ++h) {
            float* vh = vec + h * HEAD_DIM;
            for (int i = 0; i < HEAD_DIM / 2; ++i) {
                float v0 = vh[i], v1 = vh[i + HEAD_DIM / 2];
                vh[i]                = v0 * cs[i] - v1 * sn[i];
                vh[i + HEAD_DIM / 2] = v0 * sn[i] + v1 * cs[i];
            }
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
                logits[v] = (lm_sc[v] * xsc) * (float)dot;
            }
        };
        pool.run([&](int tid, int nt) {
            int v0 = (VOCAB_SZ * tid) / nt;
            int v1 = (VOCAB_SZ * (tid + 1)) / nt;
            worker(v0, v1);
        });
    };

    auto forward_token = [&](int tok_id, int pos, bool need_logits) {
        const int8_t* eb = &lm_q8[(size_t)tok_id * D_MODEL];
        float esc = lm_sc[tok_id] * EMB_SCALE;
        for (int i = 0; i < D_MODEL; ++i) x[i] = (float)eb[i] * esc;

        for (int l = 0; l < N_LAYERS; ++l) {
            bool is_global = ((l + 1) % SLIDE_PAT == 0);
            rmsnorm_gemma(x.data(), layers[l].in_ln_w.data(), xn.data(), D_MODEL);
            float xsc_att = quant_act(xn.data(), D_MODEL);
            run_gemv_q(layers[l].q_proj, xsc_att, q.data());
            run_gemv_q(layers[l].k_proj, xsc_att, k_cur.data());
            run_gemv_q(layers[l].v_proj, xsc_att, v_cur.data());

            // Gemma-3 QK-Norm per head BEFORE RoPE
            for (int h = 0; h < N_HEADS; ++h)
                rmsnorm_gemma(&q[h * HEAD_DIM], layers[l].q_norm_w.data(), &q[h * HEAD_DIM], HEAD_DIM);
            rmsnorm_gemma(k_cur.data(), layers[l].k_norm_w.data(), k_cur.data(), HEAD_DIM);

            apply_rope(q.data(), N_HEADS, pos, is_global);
            apply_rope(k_cur.data(), N_KV, pos, is_global);

            float* kc = &k_cache[((size_t)l * MAX_SEQ + pos) * KV_DIM];
            float* vc = &v_cache[((size_t)l * MAX_SEQ + pos) * KV_DIM];
            std::memcpy(kc, k_cur.data(), KV_DIM * sizeof(float));
            std::memcpy(vc, v_cur.data(), KV_DIM * sizeof(float));

            int t_start = is_global ? 0 : std::max(0, pos - SLIDE_WIN + 1);
            for (int h = 0; h < N_HEADS; ++h) {
                const float* qh = &q[h * HEAD_DIM];
                float smax = -1e30f;
                for (int t = t_start; t <= pos; ++t) {
                    const float* kh = &k_cache[((size_t)l * MAX_SEQ + t) * KV_DIM];
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += qh[d] * kh[d];
                    att_scores[t] = dot * ATT_SCALE;
                    if (att_scores[t] > smax) smax = att_scores[t];
                }
                float ssum = 0.0f;
                for (int t = t_start; t <= pos; ++t) { att_scores[t] = std::exp(att_scores[t] - smax); ssum += att_scores[t]; }
                float inv_s = 1.0f / ssum;
                float* oh = &att_out[h * HEAD_DIM];
                std::memset(oh, 0, HEAD_DIM * sizeof(float));
                for (int t = t_start; t <= pos; ++t) {
                    float w = att_scores[t] * inv_s;
                    const float* vh = &v_cache[((size_t)l * MAX_SEQ + t) * KV_DIM];
                    for (int d = 0; d < HEAD_DIM; ++d) oh[d] += w * vh[d];
                }
            }
            run_gemv(layers[l].o_proj, att_out.data(), proj.data());
            rmsnorm_gemma(proj.data(), layers[l].post_attn_ln_w.data(), proj.data(), D_MODEL);
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];

            rmsnorm_gemma(x.data(), layers[l].pre_ff_ln_w.data(), xn.data(), D_MODEL);
            float xsc_ff = quant_act(xn.data(), D_MODEL);
            run_gemv_q(layers[l].gate_proj, xsc_ff, gate.data());
            run_gemv_q(layers[l].up_proj,   xsc_ff, up.data());
            for (int i = 0; i < D_INTER; ++i) gate[i] = gelu_pytorch_tanh(gate[i]) * up[i];
            run_gemv(layers[l].down_proj, gate.data(), proj.data());
            rmsnorm_gemma(proj.data(), layers[l].post_ff_ln_w.data(), proj.data(), D_MODEL);
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];
        }
        if (!need_logits) return;
        rmsnorm_gemma(x.data(), norm_w.data(), xn.data(), D_MODEL);
        run_lm_head(xn.data());
    };

    MesiSeedReport mesi_rep = harvest_mesi_k64_seed(pool, 4096, 64);
    std::mt19937_64 rng(mesi_rep.seed64);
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

    std::cout << "\n=== Google DeepMind Gemma-3-1B-IT Group-64 4-bit NLT + SpinPool ("
              << n_threads << "T Big-First: ";
    for (int i = 0; i < n_threads && i < (int)cores.size(); ++i)
        std::cout << cores[i] << (i + 1 < n_threads ? "," : "");
    std::cout << ") ===\n";
    print_mesi_report(mesi_rep);
    std::cout << "Commands: /cache (L1D+DRAM probe) | /reseed (live MESI-K64 entropy) | /clear | /load <file.nlt> | quit\n";
    std::string line;
    while (true) {
        std::cout << "\nVos > " << std::flush;
        if (!std::getline(std::cin, line) || line == "quit" || line == "exit") break;
        if (line.empty()) continue;
        if (line == "/cache") { run_cache_probe(arena, &pool); continue; }
        if (line == "/reseed") {
            mesi_rep = harvest_mesi_k64_seed(pool, 4096, 64);
            rng.seed(mesi_rep.seed64);
            print_mesi_report(mesi_rep);
            continue;
        }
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
        std::vector<int> turn_ids = {TOK_SOT, TOK_USER, TOK_NL};
        auto u1 = tok.encode(line);
        turn_ids.insert(turn_ids.end(), u1.begin(), u1.end());
        turn_ids.push_back(TOK_EOT);
        turn_ids.push_back(TOK_NL);
        turn_ids.push_back(TOK_SOT);
        turn_ids.push_back(TOK_MODEL);
        turn_ids.push_back(TOK_NL);
        pool.set_hot(true);
        push_tokens(turn_ids, true);

        auto tg0 = std::chrono::high_resolution_clock::now();
        int gen = 0;
        std::cout << "Gemma-3-1B > " << std::flush;
        for (; gen < 200 && cur_pos < MAX_SEQ - 4; ++gen) {
            size_t h0 = history.size() > 32 ? history.size() - 32 : 0;
            for (size_t h = h0; h < history.size(); ++h) {
                float& lg = logits[history[h]];
                lg = (lg > 0.0f) ? (lg / 1.12f) : (lg * 1.12f);
            }
            int next_id = sample_top_k(30, 0.65f);
            if (next_id == TOK_EOT || next_id == TOK_EOS) break;
            std::cout << tok.decode_token(next_id) << std::flush;
            forward_token(next_id, cur_pos++, true);
            history.push_back(next_id);
        }
        push_tokens({TOK_EOT, TOK_NL}, false);
        pool.set_hot(false);

        double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        std::cout << "\n\n[" << gen << " tokens in " << std::fixed << std::setprecision(2) << dt
                  << "s -> " << (gen / std::max(dt, 1e-6)) << " tok/s | Group-64 NLT 3.55 KB L1D Arena | ctx "
                  << cur_pos << "/" << MAX_SEQ << "]\n";
    }
    return 0;
}
