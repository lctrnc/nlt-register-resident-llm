#include <algorithm>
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
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

// Real trained 960-byte NLT adapters for GPT-2 124M (48 matrices x (16 int8 + 1 fp32) = 960 B)
static const int8_t NLT_RFC8446_LUT[48][16] = {
    {-127,-75,-44,-30,-18,-13,-7,-1,3,4,8,19,29,47,73,122},
    {-121,-56,-26,-11,-5,-4,-1,0,2,0,3,6,13,25,55,127},
    {-123,-83,-57,-41,-23,-17,-14,-2,2,12,17,26,38,57,80,127},
    {-127,-29,-17,-9,-7,-4,-3,-2,0,1,5,9,12,17,27,107},
    {-127,-79,-46,-32,-19,-16,-5,1,-1,3,17,21,30,53,83,123},
    {-112,-20,-12,-7,-3,-3,-1,1,1,1,2,3,6,12,20,127},
    {-127,-74,-53,-42,-24,-16,-12,-7,-1,14,22,27,37,52,82,127},
    {-76,-35,-23,-16,-10,-7,0,0,1,6,5,9,15,22,35,127},
    {-126,-75,-56,-34,-25,-12,-7,-3,2,10,11,23,30,51,75,127},
    {-109,-28,-17,-16,-11,-9,0,-4,1,5,3,12,17,20,32,127},
    {-127,-88,-65,-50,-31,-17,-12,-3,4,6,13,31,42,58,80,124},
    {-17,-8,-4,-4,-3,-2,-1,0,0,1,1,3,4,6,11,127},
    {-121,-85,-59,-42,-26,-18,-10,-3,2,10,22,28,45,56,77,127},
    {-127,-47,-31,-23,-16,-5,-2,-4,1,4,8,15,19,30,48,88},
    {-127,-92,-64,-52,-29,-22,-11,-12,1,6,13,27,38,59,79,119},
    {-39,-20,-13,-8,-8,-2,-3,-2,1,3,5,6,10,16,25,127},
    {-127,-73,-46,-38,-21,-14,-14,0,1,10,17,26,35,49,73,127},
    {-124,-63,-49,-28,-27,-17,-7,-2,4,11,15,27,25,43,61,127},
    {-121,-86,-56,-45,-32,-24,-15,-5,-1,13,15,26,40,63,83,127},
    {-41,-20,-15,-10,-6,-4,-3,-1,1,5,4,9,11,15,22,127},
    {-127,-89,-62,-40,-34,-18,-9,-3,2,17,20,37,44,54,85,123},
    {-103,-63,-43,-29,-20,-19,-7,-3,1,6,14,21,28,47,66,127},
    {-127,-93,-64,-49,-30,-25,-17,-4,5,10,20,30,44,61,85,126},
    {-60,-40,-27,-17,-15,-8,-3,-1,3,5,8,11,16,28,47,127},
    {-119,-87,-59,-44,-29,-21,-12,0,-2,12,21,32,45,54,78,127},
    {-127,-79,-63,-36,-26,-19,-11,-3,1,17,18,25,39,53,82,123},
    {-127,-95,-72,-54,-30,-21,-11,-6,1,11,28,31,49,62,89,127},
    {-104,-69,-48,-29,-23,-9,-8,-3,6,13,15,20,28,47,67,127},
    {-123,-85,-58,-42,-33,-15,-8,3,2,10,24,31,48,62,88,127},
    {-127,-82,-63,-36,-33,-13,-5,-3,-1,15,12,28,40,57,82,125},
    {-127,-80,-61,-48,-37,-23,-8,2,-3,6,17,23,46,63,77,117},
    {-127,-79,-59,-40,-25,-16,-5,-4,3,14,16,34,48,51,74,121},
    {-127,-86,-58,-36,-29,-26,-6,1,-2,16,27,30,39,66,87,111},
    {-120,-80,-60,-33,-28,-22,-18,-6,8,9,16,23,48,60,80,127},
    {-127,-86,-65,-43,-37,-29,-17,-7,6,11,21,28,53,70,84,121},
    {-127,-76,-56,-39,-28,-13,-11,-8,-2,12,22,33,47,53,78,122},
    {-127,-83,-62,-47,-34,-20,-15,-3,2,6,16,25,37,66,74,119},
    {-127,-76,-58,-44,-30,-22,-11,-1,1,10,19,34,35,64,81,125},
    {-127,-93,-60,-45,-32,-31,-18,-1,2,11,29,27,47,61,87,127},
    {-127,-80,-56,-38,-29,-17,-11,-5,1,10,23,25,47,60,83,124},
    {-127,-86,-59,-40,-30,-19,-11,-6,3,17,24,32,42,56,81,126},
    {-127,-69,-44,-33,-25,-14,-11,-6,2,8,19,23,37,43,67,122},
    {-127,-90,-65,-50,-33,-23,-13,-7,1,15,21,33,50,67,92,122},
    {-125,-81,-57,-40,-28,-20,-14,-3,3,13,21,27,42,58,81,127},
    {-127,-81,-57,-44,-31,-22,-8,1,6,15,24,33,40,59,80,125},
    {-127,-18,-8,-5,-3,-2,0,0,0,0,2,3,5,7,14,70},
    {-127,-81,-60,-49,-27,-19,-11,-4,6,15,23,32,46,63,85,123},
    {-127,-53,-32,-22,-14,-9,-7,-1,4,6,10,15,21,30,46,81},
};
static const float NLT_RFC8446_SCALE[48] = {
    0.005785191f, 0.007310543f, 0.003255558f, 0.007193934f, 0.003599474f, 0.01341245f,
    0.002927412f, 0.00520434f, 0.003933001f, 0.005957095f, 0.002816586f, 0.02317025f,
    0.003198043f, 0.003909711f, 0.002779716f, 0.009253646f, 0.003785131f, 0.002832858f,
    0.002800986f, 0.009157833f, 0.002707021f, 0.002937693f, 0.002717264f, 0.004770137f,
    0.002806332f, 0.002593495f, 0.002521664f, 0.003098546f, 0.002701524f, 0.002499772f,
    0.002732739f, 0.002757101f, 0.002758063f, 0.002789661f, 0.002499689f, 0.00313712f,
    0.002776575f, 0.00305897f, 0.002542671f, 0.003447455f, 0.00260734f, 0.004005594f,
    0.002468311f, 0.004011463f, 0.002832326f, 0.03408948f, 0.00281197f, 0.0082651f,
};

static const int8_t NLT_PYTHON311_LUT[48][16] = {
    {-127,-75,-47,-30,-17,-10,-6,-4,4,2,10,18,29,47,73,124},
    {-120,-57,-27,-11,-7,-2,-2,1,1,1,4,5,11,28,55,127},
    {-127,-80,-56,-42,-21,-14,-11,-4,2,8,18,26,37,54,79,122},
    {-127,-26,-17,-10,-8,-5,-4,-2,1,2,7,8,9,18,26,106},
    {-127,-77,-49,-30,-20,-14,-5,-2,3,5,15,21,32,50,83,125},
    {-112,-20,-10,-6,-4,-3,-2,-1,0,1,4,5,6,12,19,127},
    {-125,-80,-53,-41,-28,-15,-13,-5,1,16,21,28,40,53,80,127},
    {-77,-36,-22,-17,-11,-8,-2,0,2,4,5,9,16,21,37,127},
    {-127,-74,-49,-33,-23,-14,-5,-5,4,7,12,26,35,53,80,126},
    {-104,-27,-16,-14,-11,-8,-2,-3,-1,5,9,11,15,19,31,127},
    {-127,-89,-58,-42,-33,-22,-15,-3,2,6,12,26,41,57,84,126},
    {-18,-9,-5,-4,-3,-2,-1,0,0,2,2,3,4,7,11,127},
    {-122,-85,-57,-38,-32,-16,-13,-3,5,13,18,25,38,54,77,127},
    {-127,-44,-31,-19,-16,-13,-4,-3,2,7,4,19,25,25,42,94},
    {-127,-90,-67,-46,-32,-25,-13,-11,1,7,13,23,39,61,89,115},
    {-41,-21,-12,-11,-5,-3,-3,0,1,2,4,5,11,17,25,127},
    {-124,-74,-49,-36,-24,-16,-9,0,1,8,12,24,38,47,74,127},
    {-127,-64,-49,-35,-21,-20,-7,-1,4,7,20,27,25,46,64,125},
    {-127,-83,-61,-40,-31,-26,-16,-6,-1,14,18,32,50,63,82,127},
    {-43,-21,-15,-9,-7,-4,-3,0,1,5,3,8,12,16,23,127},
    {-127,-79,-60,-43,-36,-23,-13,1,3,6,17,32,42,57,85,124},
    {-107,-63,-43,-28,-25,-16,-6,2,2,10,13,18,28,47,64,127},
    {-127,-92,-69,-54,-28,-30,-16,1,5,12,21,28,39,66,89,127},
    {-61,-39,-29,-17,-15,-10,-5,-1,4,4,9,12,17,29,46,127},
    {-114,-74,-60,-36,-29,-22,-9,-3,2,15,19,28,42,55,77,127},
    {-127,-81,-51,-34,-26,-17,-5,-1,0,12,14,23,38,57,75,121},
    {-127,-85,-69,-47,-26,-22,-11,-5,-1,11,27,28,44,59,88,123},
    {-103,-66,-41,-36,-18,-19,-9,0,8,5,12,18,27,52,70,127},
    {-119,-83,-56,-43,-29,-16,-12,-3,7,10,25,27,46,65,89,127},
    {-127,-79,-60,-43,-37,-17,-19,4,6,13,17,36,46,62,82,124},
    {-127,-93,-72,-41,-37,-23,-9,-1,-1,6,21,30,43,58,82,122},
    {-127,-81,-61,-44,-32,-13,-8,1,6,10,17,27,47,55,75,120},
    {-127,-83,-62,-38,-29,-22,-6,-8,8,16,27,27,42,61,79,111},
    {-126,-88,-60,-40,-22,-18,-14,-6,6,9,21,24,50,59,91,127},
    {-127,-86,-64,-43,-33,-32,-18,-1,1,20,23,28,51,74,89,123},
    {-124,-79,-54,-45,-33,-15,-13,-5,2,15,24,25,45,58,78,127},
    {-127,-87,-58,-49,-34,-21,-14,2,0,14,23,31,39,62,78,122},
    {-127,-77,-62,-36,-25,-22,-12,-4,-1,16,18,26,43,65,79,123},
    {-127,-84,-64,-45,-30,-17,-15,1,2,7,24,25,42,62,85,123},
    {-126,-82,-56,-46,-30,-15,-14,-3,3,8,24,30,47,57,84,127},
    {-125,-86,-60,-39,-25,-22,-19,-4,-3,11,22,29,40,57,83,127},
    {-127,-68,-44,-37,-20,-19,-12,2,4,11,20,24,29,43,69,121},
    {-127,-95,-78,-53,-33,-23,-10,-6,0,5,25,39,51,68,94,124},
    {-124,-79,-57,-38,-30,-23,-15,-4,2,10,18,32,42,62,78,127},
    {-127,-79,-59,-40,-29,-19,-8,0,8,11,20,32,35,52,79,121},
    {-127,-18,-7,-5,-3,-2,-1,0,-1,1,2,3,5,7,14,70},
    {-126,-84,-70,-54,-27,-21,-9,-8,8,14,24,35,47,67,92,127},
    {-127,-53,-32,-21,-14,-11,-4,-2,4,6,9,16,21,30,46,80},
};
static const float NLT_PYTHON311_SCALE[48] = {
    0.005700675f, 0.007274679f, 0.003348926f, 0.00722904f, 0.003470826f, 0.01333098f,
    0.002913082f, 0.00516256f, 0.003899452f, 0.006053235f, 0.002876277f, 0.02317139f,
    0.003202539f, 0.003875183f, 0.002743571f, 0.009188392f, 0.003848426f, 0.002765469f,
    0.002669102f, 0.009148048f, 0.002718505f, 0.002876457f, 0.002612037f, 0.004729775f,
    0.002876602f, 0.002657443f, 0.002666974f, 0.00313325f, 0.002777209f, 0.002522535f,
    0.002594096f, 0.002754552f, 0.00272491f, 0.002614961f, 0.00244769f, 0.003095523f,
    0.002658178f, 0.003061825f, 0.002720226f, 0.003457591f, 0.002665156f, 0.003991614f,
    0.002450746f, 0.004061416f, 0.002944869f, 0.03411188f, 0.002696172f, 0.00828685f,
};

// ============================================================================
// Live Interactive GPT-2 124M Chat Engine powered by 4-bit Nibble-LUT (NLT)
// Supports ARMv8.2-A NEON (vqtbl1q_s8 + vdotq_s32) on Galaxy Z Fold 5 AND x86 AVX2.
//
// Compile on Galaxy Z Fold 5 (Cxxdroid or Termux):
//   -O3 -march=armv8.2-a+dotprod -std=c++17
// ============================================================================

static std::string find_file(const std::string& name) {
    const char* dirs[] = {
        "/storage/emulated/0/AAPapers/gptllama/",
        "./",
        "artifacts/file_generation/ttl=63d/intermediate/"
    };
    for (const char* d : dirs) {
        std::string p = std::string(d) + name;
        std::ifstream f(p, std::ios::binary);
        if (f.good()) return p;
    }
    return name;
}

// ---------- Minimal UTF-8 / \uXXXX helpers for GPT-2 BPE ----------
static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xE0 | (cp >> 12)));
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

struct GPT2Tokenizer {
    std::unordered_map<std::string, int> encoder;
    std::vector<std::string> decoder;
    std::unordered_map<std::string, int> bpe_ranks;
    std::string byte_to_u[256];
    std::unordered_map<std::string, uint8_t> u_to_byte;

    bool load(const std::string& vocab_path, const std::string& merges_path) {
        // 1. Build GPT-2 bytes_to_unicode map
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

        // 2. Parse vocab.json
        std::ifstream vf(vocab_path);
        if (!vf) return false;
        std::string s((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
        decoder.resize(50257);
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
            if (id >= 0 && id < 50257) {
                encoder[key] = id;
                decoder[id] = key;
            }
        }

        // 3. Parse merges.txt
        std::ifstream mf(merges_path);
        if (!mf) return false;
        std::string line;
        int rank = 0;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bpe_ranks[line] = rank++;
        }
        return encoder.size() == 50257;
    }

    std::vector<int> encode(const std::string& text) const {
        // Simple whitespace-preserving pre-tokenization (matches GPT-2 space prefixing)
        std::vector<std::string> chunks;
        for (size_t i = 0; i < text.size();) {
            std::string c;
            if (text[i] == ' ') { c.push_back(text[i++]); }
            if (i < text.size()) {
                bool is_alnum = std::isalnum((unsigned char)text[i]);
                if (is_alnum) {
                    while (i < text.size() && std::isalnum((unsigned char)text[i])) c.push_back(text[i++]);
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
        if (id < 0 || id >= (int)decoder.size()) return "";
        std::string out;
        for (const auto& u : split_utf8(decoder[id])) {
            auto it = u_to_byte.find(u);
            if (it != u_to_byte.end()) out.push_back((char)it->second);
        }
        return out;
    }
};

// ---------- Safetensors reader (zero dependencies) ----------
struct TensorMeta { uint64_t off0, off1; std::vector<int> shape; };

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
        // Walk backward to find tensor key name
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

static std::vector<float> read_tensor_f32(std::ifstream& f, uint64_t base, const TensorMeta& m) {
    size_t n = (m.off1 - m.off0) / 4;
    std::vector<float> v(n);
    f.seekg(base + m.off0);
    f.read((char*)v.data(), m.off1 - m.off0);
    return v;
}

// ---------- 4-bit Nibble-LUT Matrix (Quantized + SIMD GEMV) ----------
struct NibbleMatrix {
    int in_d, out_d;
    std::vector<uint8_t> packed; // out_d * (in_d / 2)
    int8_t lut_i8[16];
    uint8_t ulut_u8[16];
    float lut_scale;
    std::vector<float> bias;

    void quantize_from_conv1d(const std::vector<float>& W_in_out, int in_dim, int out_dim, const std::vector<float>& b) {
        in_d = in_dim; out_d = out_dim; bias = b;
        // 1. Subsample for fast 1D Lloyd-Max (16 centroids)
        std::vector<float> samp;
        size_t step = std::max<size_t>(1, W_in_out.size() / 60000);
        samp.reserve(65000);
        for (size_t i = 0; i < W_in_out.size(); i += step) samp.push_back(W_in_out[i]);
        std::sort(samp.begin(), samp.end());
        float lut[16];
        for (int k = 0; k < 16; ++k) {
            size_t idx = (size_t)((0.004 + 0.992 * k / 15.0) * (samp.size() - 1));
            lut[k] = samp[idx];
        }
        for (int it = 0; it < 10; ++it) {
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
        lut_scale = max_abs / 127.0f;
        for (int k = 0; k < 16; ++k) {
            int q = (int)std::lrint(lut[k] / lut_scale);
            q = std::max(-127, std::min(127, q));
            lut_i8[k] = (int8_t)q;
            ulut_u8[k] = (uint8_t)(q + 128);
            lut[k] = q * lut_scale;
        }
        float mids[15];
        for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (lut[k] + lut[k + 1]);

        // 2. Transpose W[in_d, out_d] -> packed[out_d, in_d/2]
        packed.assign((size_t)out_d * (in_d >> 1), 0);
        for (int o = 0; o < out_d; ++o) {
            uint8_t* dst = &packed[(size_t)o * (in_d >> 1)];
            for (int i = 0; i < in_d; i += 2) {
                float v0 = W_in_out[(size_t)i * out_d + o];
                float v1 = W_in_out[(size_t)(i + 1) * out_d + o];
                uint8_t q0 = (uint8_t)(std::upper_bound(mids, mids + 15, v0) - mids);
                uint8_t q1 = (uint8_t)(std::upper_bound(mids, mids + 15, v1) - mids);
                dst[i >> 1] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }

    void gemv(const float* x, float* y) const {
        // Dynamic per-token INT8 activation quantization
        float x_max = 1e-8f;
        for (int i = 0; i < in_d; ++i) x_max = std::max(x_max, std::fabs(x[i]));
        float x_scale = x_max / 127.0f;
        float inv_xs = 1.0f / x_scale;
        alignas(32) int8_t xq[3072];
        int32_t x_sum = 0;
        for (int i = 0; i < in_d; ++i) {
            int q = (int)std::lrint(x[i] * inv_xs);
            q = std::max(-127, std::min(127, q));
            xq[i] = (int8_t)q;
            x_sum += q;
        }
        float comb = lut_scale * x_scale;

#if defined(__aarch64__)
        int8x16_t vlut = vld1q_s8(lut_i8);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        for (int o = 0; o < out_d; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
            for (int b = 0; b < in_d; b += 64) {
                uint8x16_t p0 = vld1q_u8(wp + (b >> 1));
                uint8x16_t p1 = vld1q_u8(wp + (b >> 1) + 16);
                // Note: low nibbles are even indices (0,2,4...), high nibbles are odd indices (1,3,5...)!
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
            y[o] = bias[o] + comb * (float)vaddvq_s32(vaddq_s32(acc0, acc1));
        }
#elif defined(__AVX2__)
        // De-interleave xq into even/odd once per token!
        alignas(32) int8_t x_even[1536], x_odd[1536];
        for (int i = 0; i < (in_d >> 1); ++i) { x_even[i] = xq[2 * i]; x_odd[i] = xq[2 * i + 1]; }
        __m256i vulut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)ulut_u8));
        const __m256i mask_lo = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int o = 0; o < out_d; ++o) {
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
            y[o] = bias[o] + comb * (float)dot;
        }
#else
        for (int o = 0; o < out_d; ++o) {
            const uint8_t* wp = &packed[(size_t)o * (in_d >> 1)];
            int32_t acc = 0;
            for (int i = 0; i < (in_d >> 1); ++i) {
                uint8_t pk = wp[i];
                acc += (int32_t)lut_i8[pk & 0x0F] * xq[2 * i] + (int32_t)lut_i8[pk >> 4] * xq[2 * i + 1];
            }
            y[o] = bias[o] + comb * (float)acc;
        }
#endif
    }

    void set_lut_960b(const int8_t new_i8[16], float new_scale) {
        std::memcpy(lut_i8, new_i8, 16);
        for (int k = 0; k < 16; ++k) ulut_u8[k] = (uint8_t)((int)new_i8[k] + 128);
        lut_scale = new_scale;
    }
};

struct Layer {
    std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
    NibbleMatrix c_attn, c_proj, mlp_fc, mlp_proj;
};

static void layernorm(const float* x, const float* w, const float* b, float* y, int d) {
    float mean = 0.0f;
    for (int i = 0; i < d; ++i) mean += x[i];
    mean /= d;
    float var = 0.0f;
    for (int i = 0; i < d; ++i) { float t = x[i] - mean; var += t * t; }
    float inv = 1.0f / std::sqrt(var / d + 1e-5f);
    for (int i = 0; i < d; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

int main(int argc, char** argv) {
    std::string st_path = find_file("model.safetensors");
    if (!std::ifstream(st_path).good()) st_path = find_file("gpt2_full.safetensors");
    std::string vocab_path = find_file("vocab.json");
    if (!std::ifstream(vocab_path).good()) vocab_path = find_file("gpt2_vocab.json");
    std::string merges_path = find_file("merges.txt");
    if (!std::ifstream(merges_path).good()) merges_path = find_file("gpt2_merges.txt");

    GPT2Tokenizer tok;
    if (!tok.load(vocab_path, merges_path)) {
        std::cerr << "Error: could not load vocab.json / merges.txt\n";
        return 1;
    }

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) { std::cerr << "Error: could not open " << st_path << "\n"; return 1; }
    uint64_t base = 0;
    auto meta = parse_safetensors_header(sf, base);

    std::cout << "Loading & quantizing real GPT-2 124M into 4-bit Nibble-LUT (960 B adapter)... " << std::flush;
    auto t_load0 = std::chrono::high_resolution_clock::now();
    std::vector<float> wte = read_tensor_f32(sf, base, meta["wte.weight"]);
    std::vector<float> wpe = read_tensor_f32(sf, base, meta["wpe.weight"]);
    std::vector<float> lnf_w = read_tensor_f32(sf, base, meta["ln_f.weight"]);
    std::vector<float> lnf_b = read_tensor_f32(sf, base, meta["ln_f.bias"]);

    std::vector<Layer> layers(12);
    for (int l = 0; l < 12; ++l) {
        std::string p = "h." + std::to_string(l) + ".";
        layers[l].ln1_w = read_tensor_f32(sf, base, meta[p + "ln_1.weight"]);
        layers[l].ln1_b = read_tensor_f32(sf, base, meta[p + "ln_1.bias"]);
        layers[l].ln2_w = read_tensor_f32(sf, base, meta[p + "ln_2.weight"]);
        layers[l].ln2_b = read_tensor_f32(sf, base, meta[p + "ln_2.bias"]);
        layers[l].c_attn.quantize_from_conv1d(read_tensor_f32(sf, base, meta[p + "attn.c_attn.weight"]), 768, 2304, read_tensor_f32(sf, base, meta[p + "attn.c_attn.bias"]));
        layers[l].c_proj.quantize_from_conv1d(read_tensor_f32(sf, base, meta[p + "attn.c_proj.weight"]), 768, 768, read_tensor_f32(sf, base, meta[p + "attn.c_proj.bias"]));
        layers[l].mlp_fc.quantize_from_conv1d(read_tensor_f32(sf, base, meta[p + "mlp.c_fc.weight"]), 768, 3072, read_tensor_f32(sf, base, meta[p + "mlp.c_fc.bias"]));
        layers[l].mlp_proj.quantize_from_conv1d(read_tensor_f32(sf, base, meta[p + "mlp.c_proj.weight"]), 3072, 768, read_tensor_f32(sf, base, meta[p + "mlp.c_proj.bias"]));
    }
    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_load0).count();
    std::cout << "Ready in " << std::fixed << std::setprecision(1) << load_s << "s!\n";

    // Snapshot static base 960-byte LUTs so /adapter base can restore them in <1 us
    int8_t base_lut[48][16];
    float base_scale[48];
    auto get_mat = [&](int idx) -> NibbleMatrix& {
        int l = idx / 4, sub = idx % 4;
        if (sub == 0) return layers[l].c_attn;
        if (sub == 1) return layers[l].c_proj;
        if (sub == 2) return layers[l].mlp_fc;
        return layers[l].mlp_proj;
    };
    for (int m = 0; m < 48; ++m) {
        std::memcpy(base_lut[m], get_mat(m).lut_i8, 16);
        base_scale[m] = get_mat(m).lut_scale;
    }
    std::string active_adapter = "base (Static 4-bit Lloyd-Max, 960 B)";

    auto swap_adapter = [&](const int8_t lut_src[48][16], const float sc_src[48], const std::string& label) {
        auto ts0 = std::chrono::high_resolution_clock::now();
        for (int m = 0; m < 48; ++m) get_mat(m).set_lut_960b(lut_src[m], sc_src[m]);
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now() - ts0).count();
        active_adapter = label;
        std::cout << "[NLT Hot-Swap] Active: " << active_adapter
                  << " | 960 bytes overwritten in " << ns << " ns ("
                  << std::fixed << std::setprecision(2) << (ns / 1000.0) << " us)\n";
    };

    // KV Cache: [12][MAX_SEQ][768]
    const int MAX_SEQ = 512;
    std::vector<float> k_cache(12 * MAX_SEQ * 768, 0.0f);
    std::vector<float> v_cache(12 * MAX_SEQ * 768, 0.0f);
    std::vector<float> x(768), xn(768), qkv(2304), att_out(768), proj(768), fc(3072), logits(50257);
    std::vector<float> att_scores(MAX_SEQ);

    auto forward_token = [&](int tok_id, int pos, bool need_logits) {
        for (int i = 0; i < 768; ++i) x[i] = wte[(size_t)tok_id * 768 + i] + wpe[(size_t)pos * 768 + i];
        for (int l = 0; l < 12; ++l) {
            layernorm(x.data(), layers[l].ln1_w.data(), layers[l].ln1_b.data(), xn.data(), 768);
            layers[l].c_attn.gemv(xn.data(), qkv.data());
            float* kc = &k_cache[((size_t)l * MAX_SEQ + pos) * 768];
            float* vc = &v_cache[((size_t)l * MAX_SEQ + pos) * 768];
            std::memcpy(kc, &qkv[768], 768 * sizeof(float));
            std::memcpy(vc, &qkv[1536], 768 * sizeof(float));

            for (int h = 0; h < 12; ++h) {
                const float* qh = &qkv[h * 64];
                float smax = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = &k_cache[((size_t)l * MAX_SEQ + t) * 768 + h * 64];
                    float dot = 0.0f;
                    for (int d = 0; d < 64; ++d) dot += qh[d] * kh[d];
                    att_scores[t] = dot * 0.125f;
                    if (att_scores[t] > smax) smax = att_scores[t];
                }
                float ssum = 0.0f;
                for (int t = 0; t <= pos; ++t) { att_scores[t] = std::exp(att_scores[t] - smax); ssum += att_scores[t]; }
                float inv_s = 1.0f / ssum;
                float* oh = &att_out[h * 64];
                std::memset(oh, 0, 64 * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    float w = att_scores[t] * inv_s;
                    const float* vh = &v_cache[((size_t)l * MAX_SEQ + t) * 768 + h * 64];
                    for (int d = 0; d < 64; ++d) oh[d] += w * vh[d];
                }
            }
            layers[l].c_proj.gemv(att_out.data(), proj.data());
            for (int i = 0; i < 768; ++i) x[i] += proj[i];

            layernorm(x.data(), layers[l].ln2_w.data(), layers[l].ln2_b.data(), xn.data(), 768);
            layers[l].mlp_fc.gemv(xn.data(), fc.data());
            for (int i = 0; i < 3072; ++i) {
                float v = fc[i];
                fc[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            }
            layers[l].mlp_proj.gemv(fc.data(), proj.data());
            for (int i = 0; i < 768; ++i) x[i] += proj[i];
        }
        if (!need_logits) return;
        layernorm(x.data(), lnf_w.data(), lnf_b.data(), xn.data(), 768);
        for (int v = 0; v < 50257; ++v) {
            const float* ev = &wte[(size_t)v * 768];
            float dot = 0.0f;
            for (int i = 0; i < 768; ++i) dot += xn[i] * ev[i];
            logits[v] = dot;
        }
    };

    std::mt19937 rng(42);
    auto sample_top_k = [&](int top_k, float temp) {
        std::vector<std::pair<float, int>> cand;
        cand.reserve(50257);
        for (int v = 0; v < 50257; ++v) cand.push_back({logits[v], v});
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

    auto generate = [&](const std::string& prompt, int max_new = 60) {
        auto ids = tok.encode(prompt);
        if (ids.empty()) return;
        std::vector<int> history = ids;
        std::cout << prompt << std::flush;
        for (size_t i = 0; i < ids.size(); ++i)
            forward_token(ids[i], (int)i, i + 1 == ids.size());
        int pos = (int)ids.size();
        auto tg0 = std::chrono::high_resolution_clock::now();
        int gen = 0;
        for (; gen < max_new && pos < MAX_SEQ; ++gen) {
            // Mild repetition penalty on recent 32 tokens
            size_t h0 = history.size() > 32 ? history.size() - 32 : 0;
            for (size_t h = h0; h < history.size(); ++h) {
                float& lg = logits[history[h]];
                lg = (lg > 0.0f) ? (lg / 1.15f) : (lg * 1.15f);
            }
            int next_id = sample_top_k(40, 0.75f);
            if (next_id == 50256) break;
            history.push_back(next_id);
            std::cout << tok.decode_token(next_id) << std::flush;
            forward_token(next_id, pos++, true);
        }
        double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        std::cout << "\n\n[" << gen << " tokens in " << std::fixed << std::setprecision(2) << dt
                  << "s -> " << (gen / std::max(dt, 1e-6)) << " tok/s | " << active_adapter << "]\n\n";
    };

    if (argc > 1) {
        if (argc > 2 && std::string(argv[1]) == "--rfc") {
            swap_adapter(NLT_RFC8446_LUT, NLT_RFC8446_SCALE, "rfc (IETF RFC 8446 TLS 1.3, 960 B)");
            generate(argv[2], 48);
        } else if (argc > 2 && std::string(argv[1]) == "--py") {
            swap_adapter(NLT_PYTHON311_LUT, NLT_PYTHON311_SCALE, "py (Python 3.11 stdlib, 960 B)");
            generate(argv[2], 48);
        } else {
            generate(argv[1], 48);
        }
        return 0;
    }

    std::cout << "\n=== GPT-2 124M 4-bit Nibble-LUT Live Chat ===\n";
    std::cout << "Commands: /adapter base | /adapter rfc | /adapter py | /load <file.nlt> | /save <file.nlt> | /info | quit\n";
    std::string line;
    while (true) {
        std::cout << "\nPrompt > " << std::flush;
        if (!std::getline(std::cin, line) || line == "quit" || line == "exit") break;
        if (line.empty()) continue;
        if (line == "/adapter base" || line == "/base") {
            swap_adapter(base_lut, base_scale, "base (Static 4-bit Lloyd-Max, 960 B)");
            continue;
        }
        if (line == "/adapter rfc" || line == "/rfc") {
            swap_adapter(NLT_RFC8446_LUT, NLT_RFC8446_SCALE, "rfc (IETF RFC 8446 TLS 1.3, 960 B)");
            continue;
        }
        if (line == "/adapter py" || line == "/py") {
            swap_adapter(NLT_PYTHON311_LUT, NLT_PYTHON311_SCALE, "py (Python 3.11 stdlib, 960 B)");
            continue;
        }
        if (line == "/info") {
            std::cout << "[Info] Active adapter: " << active_adapter << " (48 matrices x 20 B = 960 bytes)\n";
            continue;
        }
        if (line.rfind("/load ", 0) == 0) {
            std::string path = line.substr(6);
            std::ifstream af(path, std::ios::binary);
            if (!af) { std::cout << "[Error] Cannot open " << path << "\n"; continue; }
            int8_t tmp_lut[48][16]; float tmp_sc[48];
            bool ok = true;
            for (int m = 0; m < 48; ++m) {
                af.read((char*)tmp_lut[m], 16);
                af.read((char*)&tmp_sc[m], 4);
                if (!af) { ok = false; break; }
            }
            if (!ok) { std::cout << "[Error] File must be exactly 960 bytes\n"; continue; }
            swap_adapter(tmp_lut, tmp_sc, "file (" + path + ", 960 B)");
            continue;
        }
        if (line.rfind("/save ", 0) == 0) {
            std::string path = line.substr(6);
            std::ofstream af(path, std::ios::binary);
            if (!af) { std::cout << "[Error] Cannot write " << path << "\n"; continue; }
            for (int m = 0; m < 48; ++m) {
                af.write((const char*)get_mat(m).lut_i8, 16);
                af.write((const char*)&get_mat(m).lut_scale, 4);
            }
            std::cout << "[Saved] Wrote 960 bytes to " << path << "\n";
            continue;
        }
        generate(line, 64);
    }
    return 0;
}
