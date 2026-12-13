// ============================================================================
// DeepSeek-R1-Distill-Qwen-1.5B — Group-64 4-bit NLT + SpinPool + MESI-K64
// Zero-Dependency C++17 Mobile Reasoning Engine (ARMv8.2-A NEON+DOTPROD / AVX2)
//
// Author: Andres Sebastian Pirolo (ORCID: 0009-0004-3899-1222)
// License: PolyForm Noncommercial License 1.0.0
//
// Architecture (deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B):
//   - 28 layers, hidden=1536, inter=8960, 12 Q heads / 2 KV heads (head_dim=128)
//   - Qwen2 attention biases (q/k/v), standard RMSNorm (eps=1e-6), SiLU SwiGLU
//   - RoPE theta=10000 (Qwen2.5-Math base), untied embed_tokens & lm_head
//   - Group-64 4-bit Nibble-LUT: 196 matrices -> 3,920 bytes (3.83 KB = 62 CL = 5.98% L1D)
//   - SpinPool Big-First core pinning + MESI-K64 L2 entropy seeder (SP 800-90B + SHAKE-256)
//   - Live configurable reasoning controls:
//       /think <N>         (max <think> tokens, default 256; 0 = instant no-think)
//       /temp <t1> <t2>    (dual-phase temperature: thinking vs final answer)
//       /reseed            (live MESI-K64 L2 cache-coherence reseed)
//       /cache             (TRUE pointer-chase 3.83 KB L1D vs 16 MB DRAM probe)
//       /load <file.nlt>   (3,920-byte hot-swap NLT adapter)
//       /clear | quit
//
// Compile on Android (Cxxdroid / Termux, Galaxy Z Fold 5/8):
//   g++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread chat_deepseek_r1_15b_nlt_mesi.cpp -o ~/chat_deepseek_r1
//   ~/chat_deepseek_r1 6
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

// ---------- Model Constants (DeepSeek-R1-Distill-Qwen-1.5B) ----------
static constexpr int VOCAB_SZ  = 151936;
static constexpr int D_MODEL   = 1536;
static constexpr int D_INTER   = 8960;
static constexpr int N_LAYERS  = 28;
static constexpr int N_HEADS   = 12;
static constexpr int N_KV      = 2;
static constexpr int HEAD_DIM  = 128;
static constexpr int Q_DIM     = N_HEADS * HEAD_DIM; // 1536
static constexpr int KV_DIM    = N_KV * HEAD_DIM;    // 256
static constexpr int MAX_SEQ   = 2048;
static constexpr int N_MATS    = N_LAYERS * 7;       // 196 -> 3,920 B (3.83 KB L1D)
static constexpr int BLK_SZ    = 64;                 // Group-64 block scaling
static constexpr float RMS_EPS = 1e-6f;
static constexpr float ROPE_TH = 10000.0f;
static constexpr float ATT_SC  = 0.088388347648f;    // 1 / sqrt(128)
static constexpr uint32_t CACHE_MAGIC = 0x44535231;  // "DSR1"

// DeepSeek-R1 Special Tokens (verified from tokenizer.json)
static constexpr int TOK_EOS       = 151643; // <｜end▁of▁sentence｜>
static constexpr int TOK_USER      = 151644; // <｜User｜>
static constexpr int TOK_ASST      = 151645; // <｜Assistant｜>
static constexpr int TOK_BOS       = 151646; // <｜begin▁of▁sentence｜>
static constexpr int TOK_THINK     = 151648; // <think>
static constexpr int TOK_END_THINK = 151649; // </think>
static constexpr int TOK_NL        = 198;    // '\n'

// ---------- File Search Helper ----------
static std::string find_file(const std::string& primary, const std::string& alt = "") {
    const std::string dirs[] = {
        "./",
        "/storage/emulated/0/AAPapers/deepseek_r1/",
        "/storage/emulated/0/Download/",
        "/sdcard/AAPapers/deepseek_r1/",
        "/sdcard/Download/"
    };
    for (const auto& d : dirs) {
        std::ifstream f(d + primary, std::ios::binary);
        if (f.good()) return d + primary;
        if (!alt.empty()) {
            std::ifstream f2(d + alt, std::ios::binary);
            if (f2.good()) return d + alt;
        }
    }
    return primary;
}

// ---------- UTF-8 / Byte-Level BPE Tokenizer (DeepSeek-R1 / Qwen2 tokenizer.json) ----------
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

struct DeepSeekTokenizer {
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
        encoder.reserve(160000);
        bpe_ranks.reserve(160000);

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
        return encoder.size() >= 150000 && bpe_ranks.size() > 140000;
    }

    std::vector<int> encode(const std::string& text) const {
        // Matches Qwen2.5/DeepSeek-R1 pretokenizer: single-digit \p{N}, word runs, newline runs
        std::vector<std::string> chunks;
        for (size_t i = 0; i < text.size();) {
            std::string c;
            if (text[i] == '\n') {
                while (i < text.size() && text[i] == '\n') c.push_back(text[i++]);
                chunks.push_back(c);
                continue;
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
                    if (!c.empty()) { chunks.push_back(c); c.clear(); }
                    c.push_back(text[i++]); // Qwen2.5 \p{N}: 1 digit per token
                } else if (text[i] != ' ') {
                    c.push_back(text[i++]);
                }
            }
            if (!c.empty()) chunks.push_back(c);
        }

        std::vector<int> ids;
        for (const auto& ch : chunks) {
            std::vector<std::string> word;
            word.reserve(ch.size());
            for (unsigned char b : ch) word.push_back(byte_to_u[b]);

            while (word.size() > 1) {
                int best_rank = 1e9, best_idx = -1;
                for (size_t j = 0; j + 1 < word.size(); ++j) {
                    auto it = bpe_ranks.find(word[j] + " " + word[j + 1]);
                    if (it != bpe_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = (int)j;
                    }
                }
                if (best_idx < 0) break;
                word[best_idx] += word[best_idx + 1];
                word.erase(word.begin() + best_idx + 1);
            }
            for (const auto& w : word) {
                auto it = encoder.find(w);
                if (it != encoder.end()) ids.push_back(it->second);
            }
        }
        return ids;
    }

    std::string decode_token(int id) const {
        if (id == TOK_THINK) return "<think>";
        if (id == TOK_END_THINK) return "</think>";
        if (id < 0 || id >= (int)decoder.size() || id >= 151643) return "";
        const std::string& raw = decoder[id];
        auto syms = split_utf8(raw);
        std::string out;
        for (const auto& sym : syms) {
            auto it = u_to_byte.find(sym);
            if (it != u_to_byte.end()) out.push_back((char)it->second);
        }
        return out;
    }
};

// ---------- Safetensors Reader (BF16) ----------
struct TensorMeta { uint64_t off0 = 0, off1 = 0; };

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}

static std::unordered_map<std::string, TensorMeta> parse_safetensors_header(std::ifstream& f, uint64_t& data_base) {
    uint64_t hlen = 0;
    f.read((char*)&hlen, 8);
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], hlen);
    data_base = 8 + hlen;

    std::unordered_map<std::string, TensorMeta> out;
    size_t pos = 0, N = hdr.size();
    while (pos < N) {
        size_t q0 = hdr.find('"', pos);
        if (q0 == std::string::npos) break;
        size_t i = q0;
        std::string name = parse_json_string(hdr, i);
        size_t ob = hdr.find('{', i);
        if (ob == std::string::npos) break;
        if (name == "__metadata__") {
            int depth = 1; i = ob + 1;
            while (i < N && depth > 0) { if (hdr[i] == '{') ++depth; else if (hdr[i] == '}') --depth; ++i; }
            pos = i;
            continue;
        }
        size_t cb = hdr.find('}', ob);
        if (cb == std::string::npos) break;
        std::string body = hdr.substr(ob, cb - ob + 1);
        size_t dp = body.find("\"data_offsets\"");
        if (dp != std::string::npos) {
            size_t b0 = body.find('[', dp), cm = body.find(',', b0), b1 = body.find(']', cm);
            if (b0 != std::string::npos && cm != std::string::npos && b1 != std::string::npos) {
                TensorMeta m;
                m.off0 = std::stoull(body.substr(b0 + 1, cm - b0 - 1));
                m.off1 = std::stoull(body.substr(cm + 1, b1 - cm - 1));
                out[name] = m;
            }
        }
        pos = cb + 1;
    }
    return out;
}

static std::vector<float> read_bf16_as_f32(std::ifstream& f, uint64_t base, const TensorMeta& m) {
    size_t n = (m.off1 - m.off0) / 2;
    std::vector<uint16_t> raw(n);
    f.seekg(base + m.off0);
    f.read((char*)raw.data(), n * 2);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]);
    return out;
}

// ---------- Contiguous 64-Byte Aligned L1D NLT Adapter Arena (3.83 KB) ----------
struct alignas(64) NLTAdapterArena {
    int8_t  lut_i8[N_MATS][16];    // 3,136 bytes
    float   lut_scale[N_MATS];     //   784 bytes -> Total = 3,920 bytes (3.83 KB = 62 CL = 5.98% L1D)
    uint8_t ulut_u8[N_MATS][16];   // AVX2 unsigned-shift helper (not on ARM64 hot path)
};

// NF4-inspired 16-level Lloyd-Max quantile grid scaled to [-127, 127]
static constexpr float NF4_GRID[16] = {
    -1.0f, -0.6961928f, -0.52507305f, -0.39491749f, -0.28444138f, -0.18477343f, -0.09105004f, 0.0f,
     0.0795803f, 0.1609302f, 0.2461123f, 0.33791524f, 0.44070983f, 0.5626170f, 0.72295684f, 1.0f
};

// ---------- Group-64 4-Bit NLT Matrix ----------
struct NibbleMatrix {
    int out_d = 0, in_d = 0, mat_id = 0, n_blk = 0;
    std::vector<uint8_t> packed;   // [out_d * (in_d / 2)]
    std::vector<float>   bscales;  // [out_d * (in_d / BLK_SZ)]
    std::vector<float>   bias;     // optional [out_d]

    void quantize_from_bf16_rowmajor(const uint16_t* bf16_w, int od, int id, int mid, NLTAdapterArena& arena) {
        out_d = od; in_d = id; mat_id = mid; n_blk = id / BLK_SZ;
        packed.resize((size_t)od * (id / 2));
        bscales.resize((size_t)od * n_blk);

        // 1. Per-block absmax normalization + 1D k-means (Lloyd-Max) to learn optimal 16-level LUT
        double sum_c[16] = {0};
        uint64_t cnt_c[16] = {0};
        float centroids[16];
        for (int k = 0; k < 16; ++k) centroids[k] = NF4_GRID[k];

        // Subsample rows for fast Lloyd-Max LUT estimation
        int stride_r = std::max(1, od / 128);
        for (int it = 0; it < 4; ++it) {
            std::memset(sum_c, 0, sizeof(sum_c));
            std::memset(cnt_c, 0, sizeof(cnt_c));
            for (int r = 0; r < od; r += stride_r) {
                const uint16_t* rp = bf16_w + (size_t)r * id;
                for (int b = 0; b < n_blk; ++b) {
                    float mx = 1e-8f;
                    int base = b * BLK_SZ;
                    for (int j = 0; j < BLK_SZ; ++j) {
                        float av = std::fabs(bf16_to_f32(rp[base + j]));
                        if (av > mx) mx = av;
                    }
                    float inv = 1.0f / mx;
                    for (int j = 0; j < BLK_SZ; ++j) {
                        float v = bf16_to_f32(rp[base + j]) * inv;
                        int best = 0; float bd = std::fabs(v - centroids[0]);
                        for (int k = 1; k < 16; ++k) {
                            float d = std::fabs(v - centroids[k]);
                            if (d < bd) { bd = d; best = k; }
                        }
                        sum_c[best] += v;
                        cnt_c[best]++;
                    }
                }
            }
            for (int k = 0; k < 16; ++k)
                if (cnt_c[k] > 0) centroids[k] = (float)(sum_c[k] / (double)cnt_c[k]);
            std::sort(centroids, centroids + 16);
        }

        float max_c = 1e-6f;
        for (int k = 0; k < 16; ++k) max_c = std::max(max_c, std::fabs(centroids[k]));
        float lsc = max_c / 127.0f;
        arena.lut_scale[mid] = lsc;
        float lut_f[16];
        for (int k = 0; k < 16; ++k) {
            int q = (int)std::lrint(centroids[k] / lsc);
            q = std::max(-127, std::min(127, q));
            arena.lut_i8[mid][k] = (int8_t)q;
            arena.ulut_u8[mid][k] = (uint8_t)(q + 128);
            lut_f[k] = (float)q * lsc;
        }

        // 2. Pack all weights using the learned 16-level LUT + Group-64 block scales
        float mids[15];
        for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (lut_f[k] + lut_f[k + 1]);

        for (int r = 0; r < od; ++r) {
            const uint16_t* rp = bf16_w + (size_t)r * id;
            uint8_t* dst = &packed[(size_t)r * (id / 2)];
            float* bsp = &bscales[(size_t)r * n_blk];
            for (int b = 0; b < n_blk; ++b) {
                int base = b * BLK_SZ;
                float mx = 1e-8f;
                for (int j = 0; j < BLK_SZ; ++j) {
                    float av = std::fabs(bf16_to_f32(rp[base + j]));
                    if (av > mx) mx = av;
                }
                bsp[b] = mx;
                float inv = 1.0f / mx;
                for (int j = 0; j < BLK_SZ; j += 2) {
                    auto qnib = [&](float v) -> uint8_t {
                        int lo = 0, hi = 15;
                        while (lo < hi) {
                            int mid_i = (lo + hi) >> 1;
                            if (v > mids[mid_i]) lo = mid_i + 1;
                            else hi = mid_i;
                        }
                        return (uint8_t)lo;
                    };
                    uint8_t q0 = qnib(bf16_to_f32(rp[base + j]) * inv);
                    uint8_t q1 = qnib(bf16_to_f32(rp[base + j + 1]) * inv);
                    dst[(base + j) >> 1] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
    }

    void save(std::ofstream& f) const {
        f.write((const char*)&out_d, 4); f.write((const char*)&in_d, 4);
        f.write((const char*)&mat_id, 4); f.write((const char*)&n_blk, 4);
        f.write((const char*)packed.data(), packed.size());
        f.write((const char*)bscales.data(), bscales.size() * 4);
        uint32_t nb = (uint32_t)bias.size();
        f.write((const char*)&nb, 4);
        if (nb) f.write((const char*)bias.data(), nb * 4);
    }

    void load(std::ifstream& f) {
        f.read((char*)&out_d, 4); f.read((char*)&in_d, 4);
        f.read((char*)&mat_id, 4); f.read((char*)&n_blk, 4);
        packed.resize((size_t)out_d * (in_d / 2));
        bscales.resize((size_t)out_d * n_blk);
        f.read((char*)packed.data(), packed.size());
        f.read((char*)bscales.data(), bscales.size() * 4);
        uint32_t nb = 0;
        f.read((char*)&nb, 4);
        bias.resize(nb);
        if (nb) f.read((char*)bias.data(), nb * 4);
    }

    void gemv_range(const int8_t* xq, const int8_t* x_even, const int8_t* x_odd,
                    const int32_t* x_blk_sum, const float* x_blk_sc,
                    const NLTAdapterArena& arena, float* out_f, int o0, int o1) const {
        (void)xq; (void)x_even; (void)x_odd; (void)x_blk_sum;
        const float lsc = arena.lut_scale[mat_id];
        const int half_in = in_d >> 1;
        const bool has_bias = !bias.empty();

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const int8x16_t lut = vld1q_s8(arena.lut_i8[mat_id]);
        const uint8x16_t mask = vdupq_n_u8(0x0F);
        for (int r = o0; r < o1; ++r) {
            const uint8_t* wp = &packed[(size_t)r * half_in];
            const float* bsp = &bscales[(size_t)r * n_blk];
            float row_acc = has_bias ? bias[r] : 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                const uint8_t* p = wp + b * (BLK_SZ / 2);
                const int8_t* xp = xq + b * BLK_SZ;
                int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);

                // 64 weights = 32 packed bytes = two 16-byte NEON loads
                uint8x16_t b0 = vld1q_u8(p);
                int8x16_t w0e = vqtbl1q_s8(lut, vandq_u8(b0, mask));
                int8x16_t w0o = vqtbl1q_s8(lut, vshrq_n_u8(b0, 4));
                int8x16x2_t x0 = vld2q_s8(xp);
                acc0 = vdotq_s32(acc0, w0e, x0.val[0]);
                acc1 = vdotq_s32(acc1, w0o, x0.val[1]);

                uint8x16_t b1 = vld1q_u8(p + 16);
                int8x16_t w1e = vqtbl1q_s8(lut, vandq_u8(b1, mask));
                int8x16_t w1o = vqtbl1q_s8(lut, vshrq_n_u8(b1, 4));
                int8x16x2_t x1 = vld2q_s8(xp + 32);
                acc0 = vdotq_s32(acc0, w1e, x1.val[0]);
                acc1 = vdotq_s32(acc1, w1o, x1.val[1]);

                int32_t dot = vaddvq_s32(vaddq_s32(acc0, acc1));
                row_acc += (bsp[b] * x_blk_sc[b] * lsc) * (float)dot;
            }
            out_f[r] = row_acc;
        }
#elif defined(__AVX2__)
        const __m256i ulut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)arena.ulut_u8[mat_id]));
        const __m256i mask = _mm256_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi16(1);
        for (int r = o0; r < o1; ++r) {
            const uint8_t* wp = &packed[(size_t)r * half_in];
            const float* bsp = &bscales[(size_t)r * n_blk];
            float row_acc = has_bias ? bias[r] : 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                const uint8_t* p = wp + b * (BLK_SZ / 2);
                __m256i pk = _mm256_loadu_si256((const __m256i*)p);
                __m256i we = _mm256_shuffle_epi8(ulut, _mm256_and_si256(pk, mask));
                __m256i wo = _mm256_shuffle_epi8(ulut, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask));
                __m256i xe = _mm256_loadu_si256((const __m256i*)(x_even + b * (BLK_SZ / 2)));
                __m256i xo = _mm256_loadu_si256((const __m256i*)(x_odd  + b * (BLK_SZ / 2)));
                __m256i pe = _mm256_madd_epi16(_mm256_maddubs_epi16(we, xe), ones);
                __m256i po = _mm256_madd_epi16(_mm256_maddubs_epi16(wo, xo), ones);
                __m256i sum = _mm256_add_epi32(pe, po);
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
                int32_t dot = _mm_cvtsi128_si32(s) - 128 * x_blk_sum[b];
                row_acc += (bsp[b] * x_blk_sc[b] * lsc) * (float)dot;
            }
            out_f[r] = row_acc;
        }
#else
        const int8_t* lut = arena.lut_i8[mat_id];
        for (int r = o0; r < o1; ++r) {
            const uint8_t* wp = &packed[(size_t)r * half_in];
            const float* bsp = &bscales[(size_t)r * n_blk];
            float row_acc = has_bias ? bias[r] : 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                const uint8_t* p = wp + b * (BLK_SZ / 2);
                const int8_t* xp = xq + b * BLK_SZ;
                int32_t dot = 0;
                for (int j = 0; j < BLK_SZ / 2; ++j) {
                    dot += (int32_t)lut[p[j] & 0x0F] * xp[2 * j]
                         + (int32_t)lut[p[j] >> 4]   * xp[2 * j + 1];
                }
                row_acc += (bsp[b] * x_blk_sc[b] * lsc) * (float)dot;
            }
            out_f[r] = row_acc;
        }
#endif
    }
};

struct Layer {
    std::vector<float> in_ln_w, post_ln_w;
    NibbleMatrix q_proj, k_proj, v_proj, o_proj;
    NibbleMatrix gate_proj, up_proj, down_proj;
};

static inline void rmsnorm(const float* x, const float* w, float* y, int d) {
    float ss = 0.0f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)d + RMS_EPS);
    for (int i = 0; i < d; ++i) y[i] = x[i] * inv * w[i];
}

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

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

// ---------- MESI-K64 L2 Cache-Coherence Entropy Seeder (Pirolo 2026) ----------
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

static void run_cache_probe(const NLTAdapterArena& arena) {
    const size_t nlt_bytes = sizeof(arena.lut_i8) + sizeof(arena.lut_scale); // 3,920 B
    const size_t nlt_lines = (nlt_bytes + 63) / 64;                          // 62 cache lines
    double ns_l1   = measure_pointer_chase_ns(nlt_lines, 2000000);           // 3.83 KB (L1D resident)
    double ns_dram = measure_pointer_chase_ns(262144, 500000);               // 16 MB (cold DRAM)

    std::cout << "\n=== [TRUE Pointer-Chasing L1D vs DRAM Probe (DeepSeek-R1-Distill-Qwen-1.5B)] ===\n";
    std::cout << "  NLT Adapter Arena address : 0x" << std::hex << (uintptr_t)&arena << std::dec << " (64-byte aligned)\n";
    std::cout << "  Contiguous adapter size   : " << nlt_bytes << " bytes (" << std::fixed << std::setprecision(2)
              << (nlt_bytes / 1024.0) << " KB = " << nlt_lines << " cache lines = "
              << (100.0 * nlt_bytes / 65536.0) << "% of 64 KB L1D)\n";
    std::cout << "  3.83 KB L1D pointer-chase : " << std::setprecision(2) << ns_l1 << " ns / load  <-- TRUE L1D LATENCY\n";
    std::cout << "  16 MB DRAM pointer-chase  : " << std::setprecision(2) << ns_dram << " ns / load  <-- TRUE DRAM LATENCY\n";
    std::cout << "  Real silicon speedup      : " << std::setprecision(1) << (ns_dram / std::max(ns_l1, 0.05)) << "x faster\n";
    std::cout << "  Sample live LUT[layer0.q] : {";
    for (int k = 0; k < 16; ++k) std::cout << (int)arena.lut_i8[0][k] << (k < 15 ? "," : "}\n");
    std::cout << "  Sample live LUT[layer27.d]: {";
    for (int k = 0; k < 16; ++k) std::cout << (int)arena.lut_i8[N_MATS - 1][k] << (k < 15 ? "," : "}\n");
    std::cout << "=================================================================================\n";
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

    std::string st_path  = find_file("model.safetensors", "deepseek_r1_15b_model.safetensors");
    std::string tok_path = find_file("tokenizer.json", "deepseek_r1_15b_tokenizer.json");
    std::string cache_path = st_path.substr(0, st_path.find_last_of("/\\") + 1) + "deepseek_r1_15b_g64.nltcache";

    DeepSeekTokenizer tok;
    if (!tok.load_tokenizer_json(tok_path)) {
        std::cerr << "Error: could not load tokenizer.json in /storage/emulated/0/AAPapers/deepseek_r1/\n";
        return 1;
    }

    std::vector<int8_t> emb_q8((size_t)VOCAB_SZ * D_MODEL);
    std::vector<float>  emb_sc(VOCAB_SZ);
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
            std::cout << "Fast-loading DeepSeek-R1-Distill-Qwen-1.5B from Group-64 4-bit cache ("
                      << n_threads << " threads)... " << std::flush;
            cf.read((char*)&arena, sizeof(arena));
            cf.read((char*)norm_w.data(), D_MODEL * 4);
            cf.read((char*)emb_sc.data(), VOCAB_SZ * 4);
            cf.read((char*)emb_q8.data(), emb_q8.size());
            cf.read((char*)lm_sc.data(), VOCAB_SZ * 4);
            cf.read((char*)lm_q8.data(), lm_q8.size());
            for (int l = 0; l < N_LAYERS; ++l) {
                layers[l].in_ln_w.resize(D_MODEL);
                layers[l].post_ln_w.resize(D_MODEL);
                cf.read((char*)layers[l].in_ln_w.data(), D_MODEL * 4);
                cf.read((char*)layers[l].post_ln_w.data(), D_MODEL * 4);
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

        std::cout << "First-run quantizing DeepSeek-R1-Distill-Qwen-1.5B into Group-64 4-bit NLT (3.83 KB L1D Arena, "
                  << n_threads << " threads)... " << std::flush;

        auto quant_vocab_mat = [&](const std::string& tname, std::vector<int8_t>& dst_q8, std::vector<float>& dst_sc) -> bool {
            const auto& tm = meta[tname];
            std::vector<uint16_t> bf((tm.off1 - tm.off0) / 2);
            sf.seekg(base + tm.off0);
            sf.read((char*)bf.data(), tm.off1 - tm.off0);
            if (!sf) return false;
            pool.run([&](int tid, int nt) {
                int v0 = (VOCAB_SZ * tid) / nt, v1 = (VOCAB_SZ * (tid + 1)) / nt;
                for (int v = v0; v < v1; ++v) {
                    const uint16_t* rp = &bf[(size_t)v * D_MODEL];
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
            });
            return true;
        };

        if (!quant_vocab_mat("model.embed_tokens.weight", emb_q8, emb_sc) ||
            !quant_vocab_mat("lm_head.weight", lm_q8, lm_sc)) {
            std::cerr << "\nError: truncated model.safetensors (expected 3554214621 bytes)!\n";
            return 1;
        }

        norm_w = read_bf16_as_f32(sf, base, meta["model.norm.weight"]);
        for (int l = 0; l < N_LAYERS; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            layers[l].in_ln_w   = read_bf16_as_f32(sf, base, meta[p + "input_layernorm.weight"]);
            layers[l].post_ln_w = read_bf16_as_f32(sf, base, meta[p + "post_attention_layernorm.weight"]);
            layers[l].q_proj.bias = read_bf16_as_f32(sf, base, meta[p + "self_attn.q_proj.bias"]);
            layers[l].k_proj.bias = read_bf16_as_f32(sf, base, meta[p + "self_attn.k_proj.bias"]);
            layers[l].v_proj.bias = read_bf16_as_f32(sf, base, meta[p + "self_attn.v_proj.bias"]);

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
            cf.write((const char*)emb_sc.data(), VOCAB_SZ * 4);
            cf.write((const char*)emb_q8.data(), emb_q8.size());
            cf.write((const char*)lm_sc.data(), VOCAB_SZ * 4);
            cf.write((const char*)lm_q8.data(), lm_q8.size());
            for (int l = 0; l < N_LAYERS; ++l) {
                cf.write((const char*)layers[l].in_ln_w.data(), D_MODEL * 4);
                cf.write((const char*)layers[l].post_ln_w.data(), D_MODEL * 4);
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

    // Precompute RoPE (theta = 10000)
    std::vector<float> cos_tab(MAX_SEQ * (HEAD_DIM / 2)), sin_tab(MAX_SEQ * (HEAD_DIM / 2));
    for (int pos = 0; pos < MAX_SEQ; ++pos) {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            double freq = 1.0 / std::pow((double)ROPE_TH, (2.0 * i) / HEAD_DIM);
            cos_tab[pos * (HEAD_DIM / 2) + i] = (float)std::cos(pos * freq);
            sin_tab[pos * (HEAD_DIM / 2) + i] = (float)std::sin(pos * freq);
        }
    }

    std::vector<float> k_cache((size_t)N_LAYERS * MAX_SEQ * KV_DIM, 0.0f);
    std::vector<float> v_cache((size_t)N_LAYERS * MAX_SEQ * KV_DIM, 0.0f);
    std::vector<float> x(D_MODEL), xn(D_MODEL), q(Q_DIM), k_cur(KV_DIM), v_cur(KV_DIM);
    std::vector<float> att_out(Q_DIM), proj(D_MODEL), gate(D_INTER), up(D_INTER), logits(VOCAB_SZ);
    std::vector<float> att_scores(MAX_SEQ);
    alignas(32) int8_t xq[D_INTER], x_even[D_INTER / 2], x_odd[D_INTER / 2];
    int32_t x_blk_sum[D_INTER / BLK_SZ];
    float x_blk_sc[D_INTER / BLK_SZ];

    auto quant_act_blk = [&](const float* src, int d) {
        int nb = d / BLK_SZ;
        for (int blk = 0; blk < nb; ++blk) {
            int base_i = blk * BLK_SZ;
            float bmax = 1e-8f;
            for (int i = 0; i < BLK_SZ; ++i) bmax = std::max(bmax, std::fabs(src[base_i + i]));
            float bsc = bmax / 127.0f, inv = 1.0f / bsc;
            x_blk_sc[blk] = bsc;
            int32_t s = 0;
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
    };
    auto quant_act_global = [&](const float* src, int d) -> float {
        float x_max = 1e-8f;
        for (int i = 0; i < d; ++i) x_max = std::max(x_max, std::fabs(src[i]));
        float x_scale = x_max / 127.0f, inv = 1.0f / x_scale;
        for (int i = 0; i < d; ++i) {
            int qi = (int)std::lrint(src[i] * inv);
            xq[i] = (int8_t)std::max(-127, std::min(127, qi));
        }
        return x_scale;
    };

    auto run_gemv_q = [&](const NibbleMatrix& mat, float* out_f) {
        if (mat.out_d >= 256 && n_threads > 1) {
            pool.run([&](int tid, int nt) {
                int o0 = (mat.out_d * tid) / nt;
                int o1 = (mat.out_d * (tid + 1)) / nt;
                mat.gemv_range(xq, x_even, x_odd, x_blk_sum, x_blk_sc, arena, out_f, o0, o1);
            });
        } else {
            mat.gemv_range(xq, x_even, x_odd, x_blk_sum, x_blk_sc, arena, out_f, 0, mat.out_d);
        }
    };
    auto run_gemv = [&](const NibbleMatrix& mat, const float* in_f, float* out_f) {
        quant_act_blk(in_f, mat.in_d);
        run_gemv_q(mat, out_f);
    };

    auto apply_rope = [&](float* vec, int n_heads, int pos) {
        const float* cs = &cos_tab[pos * (HEAD_DIM / 2)];
        const float* sn = &sin_tab[pos * (HEAD_DIM / 2)];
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
        float xsc = quant_act_global(in_f, D_MODEL);
        pool.run([&](int tid, int nt) {
            int v0 = (VOCAB_SZ * tid) / nt, v1 = (VOCAB_SZ * (tid + 1)) / nt;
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
        });
    };

    auto forward_token = [&](int tok_id, int pos, bool need_logits) {
        const int8_t* eb = &emb_q8[(size_t)tok_id * D_MODEL];
        float esc = emb_sc[tok_id];
        for (int i = 0; i < D_MODEL; ++i) x[i] = (float)eb[i] * esc;

        const int kv_mul = N_HEADS / N_KV; // 6 Q heads per KV head
        for (int l = 0; l < N_LAYERS; ++l) {
            rmsnorm(x.data(), layers[l].in_ln_w.data(), xn.data(), D_MODEL);
            quant_act_blk(xn.data(), D_MODEL);
            run_gemv_q(layers[l].q_proj, q.data());
            run_gemv_q(layers[l].k_proj, k_cur.data());
            run_gemv_q(layers[l].v_proj, v_cur.data());

            apply_rope(q.data(), N_HEADS, pos);
            apply_rope(k_cur.data(), N_KV, pos);

            float* kc = &k_cache[((size_t)l * MAX_SEQ + pos) * KV_DIM];
            float* vc = &v_cache[((size_t)l * MAX_SEQ + pos) * KV_DIM];
            std::memcpy(kc, k_cur.data(), KV_DIM * sizeof(float));
            std::memcpy(vc, v_cur.data(), KV_DIM * sizeof(float));

            for (int h = 0; h < N_HEADS; ++h) {
                int kv_h = h / kv_mul;
                const float* qh = &q[h * HEAD_DIM];
                float smax = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = &k_cache[((size_t)l * MAX_SEQ + t) * KV_DIM + kv_h * HEAD_DIM];
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += qh[d] * kh[d];
                    att_scores[t] = dot * ATT_SC;
                    if (att_scores[t] > smax) smax = att_scores[t];
                }
                float ssum = 0.0f;
                for (int t = 0; t <= pos; ++t) { att_scores[t] = std::exp(att_scores[t] - smax); ssum += att_scores[t]; }
                float inv_s = 1.0f / ssum;
                float* oh = &att_out[h * HEAD_DIM];
                std::memset(oh, 0, HEAD_DIM * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    float w = att_scores[t] * inv_s;
                    const float* vh = &v_cache[((size_t)l * MAX_SEQ + t) * KV_DIM + kv_h * HEAD_DIM];
                    for (int d = 0; d < HEAD_DIM; ++d) oh[d] += w * vh[d];
                }
            }
            run_gemv(layers[l].o_proj, att_out.data(), proj.data());
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];

            rmsnorm(x.data(), layers[l].post_ln_w.data(), xn.data(), D_MODEL);
            quant_act_blk(xn.data(), D_MODEL);
            run_gemv_q(layers[l].gate_proj, gate.data());
            run_gemv_q(layers[l].up_proj,   up.data());
            for (int i = 0; i < D_INTER; ++i) gate[i] = silu(gate[i]) * up[i];
            run_gemv(layers[l].down_proj, gate.data(), proj.data());
            for (int i = 0; i < D_MODEL; ++i) x[i] += proj[i];
        }
        if (!need_logits) return;
        rmsnorm(x.data(), norm_w.data(), xn.data(), D_MODEL);
        run_lm_head(xn.data());
    };

    MesiSeedReport mesi_rep = harvest_mesi_k64_seed(pool, 4096, 64);
    std::mt19937_64 rng(mesi_rep.seed64);

    auto sample_top_k = [&](int top_k, float temp) {
        if (temp <= 1e-4f) {
            return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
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

    int think_budget = 256;
    float temp_think = 0.60f;
    float temp_ans   = 0.35f;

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

    std::cout << "\n=== DeepSeek-R1-Distill-Qwen-1.5B Group-64 4-bit NLT + SpinPool ("
              << n_threads << "T Big-First: ";
    for (int i = 0; i < n_threads && i < (int)cores.size(); ++i)
        std::cout << cores[i] << (i + 1 < n_threads ? "," : "");
    std::cout << ") ===\n";
    print_mesi_report(mesi_rep);
    std::cout << "Reasoning: /think <N> (now " << think_budget << ", 0=off) | /temp <t_think> <t_ans> (now "
              << std::fixed << std::setprecision(2) << temp_think << "/" << temp_ans << ")\n";
    std::cout << "System:    /cache (L1D+DRAM probe) | /reseed (MESI-K64) | /clear | /load <file.nlt> | quit\n";

    std::string line;
    while (true) {
        std::cout << "\nVos > " << std::flush;
        if (!std::getline(std::cin, line) || line == "quit" || line == "exit") break;
        if (line.empty()) continue;
        if (line == "/cache") { run_cache_probe(arena); continue; }
        if (line == "/clear") { reset_chat(); std::cout << "[Chat reiniciado]\n"; continue; }
        if (line == "/reseed") {
            mesi_rep = harvest_mesi_k64_seed(pool, 4096, 64);
            rng.seed(mesi_rep.seed64);
            print_mesi_report(mesi_rep);
            continue;
        }
        if (line.rfind("/think ", 0) == 0) {
            int nb = std::atoi(line.c_str() + 7);
            think_budget = std::max(0, std::min(1024, nb));
            std::cout << "[Reasoning] think_budget = " << think_budget
                      << (think_budget == 0 ? " (fast direct answer)\n" : " tokens\n");
            continue;
        }
        if (line.rfind("/temp ", 0) == 0) {
            float t1 = temp_think, t2 = temp_ans;
            if (std::sscanf(line.c_str() + 6, "%f %f", &t1, &t2) >= 1) {
                temp_think = std::max(0.0f, std::min(2.0f, t1));
                temp_ans   = std::max(0.0f, std::min(2.0f, t2));
                std::cout << "[Reasoning] temp_think=" << std::fixed << std::setprecision(2)
                          << temp_think << " | temp_ans=" << temp_ans << "\n";
            }
            continue;
        }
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

        if (cur_pos > MAX_SEQ - (think_budget + 450)) {
            reset_chat();
            std::cout << "[Contexto lleno -> reiniciado]\n";
        }

        // Official DeepSeek-R1 chat template: <｜User｜>{msg}<｜Assistant｜><think>\n
        std::vector<int> turn_ids = {TOK_USER};
        auto u1 = tok.encode(line);
        turn_ids.insert(turn_ids.end(), u1.begin(), u1.end());
        turn_ids.push_back(TOK_ASST);
        turn_ids.push_back(TOK_THINK);
        turn_ids.push_back(TOK_NL);
        bool in_think = true;
        if (think_budget == 0) {
            turn_ids.push_back(TOK_END_THINK);
            turn_ids.push_back(TOK_NL);
            in_think = false;
        }

        pool.set_hot(true);
        push_tokens(turn_ids, true);

        auto tg0 = std::chrono::high_resolution_clock::now();
        int gen = 0, think_toks = 0, ans_toks = 0;
        const int max_ans = 400;
        if (in_think) std::cout << "DeepSeek-R1 > <think>\n" << std::flush;
        else          std::cout << "DeepSeek-R1 > " << std::flush;

        while (cur_pos < MAX_SEQ - 8) {
            if (in_think && think_toks >= think_budget) {
                // Graceful budget cap: close </think>\n and switch to final answer
                std::cout << "\n</think>\n" << std::flush;
                push_tokens({TOK_END_THINK, TOK_NL}, true);
                in_think = false;
                continue;
            }
            if (!in_think && ans_toks >= max_ans) break;

            // No repetition penalty: DeepSeek-R1 math requires repeating digits/variables cleanly
            int next_id = sample_top_k(32, in_think ? temp_think : temp_ans);
            if (next_id == TOK_EOS) break;

            std::cout << tok.decode_token(next_id) << std::flush;
            forward_token(next_id, cur_pos++, true);
            history.push_back(next_id);
            ++gen;
            if (next_id == TOK_END_THINK) {
                in_think = false;
            } else if (in_think) {
                ++think_toks;
            } else {
                ++ans_toks;
            }
        }
        push_tokens({TOK_EOS}, false);
        pool.set_hot(false);

        double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        std::cout << "\n\n[" << gen << " tokens (" << think_toks << " think + " << ans_toks << " ans) in "
                  << std::fixed << std::setprecision(2) << dt << "s -> " << (gen / std::max(dt, 1e-6))
                  << " tok/s | Group-64 NLT 3.83 KB L1D Arena | ctx " << cur_pos << "/" << MAX_SEQ << "]\n";
    }
    return 0;
}
