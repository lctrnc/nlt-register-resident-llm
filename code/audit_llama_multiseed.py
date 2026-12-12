import json, os, re, struct, time
import numpy as np

N_LAYERS = 30
D_MODEL = 576
N_HEADS = 9
N_KV_HEADS = 3
HEAD_DIM = 64
GQA_REP = N_HEADS // N_KV_HEADS

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

class BPETokenizer:
    def __init__(self, vocab_path, merges_path):
        self.encoder = json.load(open(vocab_path, "r", encoding="utf-8"))
        self.byte_encoder = bytes_to_unicode()
        merges = open(merges_path, "r", encoding="utf-8").read().splitlines()
        if merges and merges[0].startswith("#"): merges = merges[1:]
        self.bpe_ranks = {tuple(m.split()): i for i, m in enumerate(merges) if m}
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")
        self.cache = {}
    def bpe(self, token):
        if token in self.cache: return self.cache[token]
        word = tuple(token)
        pairs = set((word[i], word[i+1]) for i in range(len(word)-1))
        while pairs:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 1e9))
            if bigram not in self.bpe_ranks: break
            first, second = bigram; new_word = []; i = 0
            while i < len(word):
                if i < len(word)-1 and word[i] == first and word[i+1] == second:
                    new_word.append(first + second); i += 2
                else:
                    new_word.append(word[i]); i += 1
            word = tuple(new_word)
            if len(word) == 1: break
            pairs = set((word[i], word[i+1]) for i in range(len(word)-1))
        res = " ".join(word); self.cache[token] = res; return res
    def encode(self, text):
        ids = []
        for tok in re.findall(self.pat, text):
            tok_enc = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            for bpe_tok in self.bpe(tok_enc).split(" "):
                if bpe_tok in self.encoder: ids.append(self.encoder[bpe_tok])
        return ids

def load_bf16_safetensors(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        tensors = {}
        for k, meta in hdr.items():
            if k == "__metadata__": continue
            s, e = meta["data_offsets"]
            f.seek(base + s)
            raw = f.read(e - s)
            if meta["dtype"] == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"]).copy()
            else:
                arr = np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"]).copy()
            tensors[k] = arr
    return tensors

def quantize_lloyd(W, n_iter=15):
    sc = np.max(np.abs(W), axis=1, keepdims=True).astype(np.float32) + 1e-8
    Wn = W / sc
    flat = Wn.ravel()
    samp = flat[::max(1, flat.size // 100000)]
    lut = np.quantile(samp, np.linspace(0.005, 0.995, 16)).astype(np.float32)
    for _ in range(n_iter):
        idx = np.argmin(np.abs(samp[:, None] - lut[None, :]), axis=1)
        for k in range(16):
            m = (idx == k)
            if np.any(m): lut[k] = samp[m].mean()
    lut.sort()
    mids = 0.5 * (lut[:-1] + lut[1:])
    Q = np.digitize(Wn, mids).astype(np.uint8)
    return Q, lut, sc

def quantize_lut_int8(LUTs):
    out = {}
    for k, lut in LUTs.items():
        sc = float(np.max(np.abs(lut))) / 127.0 + 1e-8
        q8 = np.clip(np.round(lut / sc), -127, 127).astype(np.int8)
        out[k] = q8.astype(np.float32) * sc
    return out

def rms_fwd(x, w, eps=1e-5):
    inv_rms = 1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return x * inv_rms * w, (x, inv_rms, w)

def rms_bwd(dy, cache):
    x, inv_rms, w = cache
    dxn = dy * w
    c = (dxn * x).mean(axis=-1, keepdims=True) * (inv_rms * inv_rms)
    return inv_rms * (dxn - x * c)

def build_rope(T, head_dim=64, theta=100000.0):
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    pos = np.arange(T, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)
    return np.cos(freqs), np.sin(freqs)

def apply_rope(x, cos, sin):
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

def apply_rope_bwd(dy, cos, sin):
    d2 = dy.shape[-1] // 2
    dy1, dy2 = dy[..., :d2], dy[..., d2:]
    return np.concatenate([dy1 * cos + dy2 * sin, -dy1 * sin + dy2 * cos], axis=-1)

def silu_fwd(x):
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return x * sig, (x, sig)

def silu_bwd(dy, cache):
    x, sig = cache
    return dy * (sig * (1.0 + x * (1.0 - sig)))

def llama_step(ids, params, Q_nib, S_row, W_base, lora=None, mode="eval", lora_scale=2.0):
    T = len(ids)
    x = params["model.embed_tokens.weight"][ids]
    cos, sin = build_rope(T, HEAD_DIM, 100000.0)
    mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(HEAD_DIM))
    caches = []

    def lin_fwd(inp, k):
        out = inp @ W_base[k].T
        if lora is not None:
            A, B = lora[k]
            h_r = inp @ A
            out = out + lora_scale * (h_r @ B)
            return out, h_r
        return out, None

    for l in range(N_LAYERS):
        p = f"model.layers.{l}."
        xn1, c_rn1 = rms_fwd(x, params[p+"input_layernorm.weight"])
        kq, kk, kv, ko = p+"self_attn.q_proj.weight", p+"self_attn.k_proj.weight", p+"self_attn.v_proj.weight", p+"self_attn.o_proj.weight"
        q_lin, rq = lin_fwd(xn1, kq); k_lin, rk = lin_fwd(xn1, kk); v_lin, rv = lin_fwd(xn1, kv)
        q = apply_rope(q_lin.reshape(T, N_HEADS, HEAD_DIM).transpose(1,0,2), cos, sin)
        k_h = apply_rope(k_lin.reshape(T, N_KV_HEADS, HEAD_DIM).transpose(1,0,2), cos, sin)
        v_h = v_lin.reshape(T, N_KV_HEADS, HEAD_DIM).transpose(1,0,2)
        k_rep = np.repeat(k_h, GQA_REP, axis=0)
        v_rep = np.repeat(v_h, GQA_REP, axis=0)
        sc = (q @ k_rep.transpose(0,2,1)) * inv_sqrt_d + mask
        sc -= sc.max(axis=-1, keepdims=True)
        att = np.exp(sc); att /= att.sum(axis=-1, keepdims=True)
        y = (att @ v_rep).transpose(1,0,2).reshape(T, D_MODEL)
        ao, ro = lin_fwd(y, ko)
        x1 = x + ao
        xn2, c_rn2 = rms_fwd(x1, params[p+"post_attention_layernorm.weight"])
        kg, ku, kd = p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight"
        g_lin, rg = lin_fwd(xn2, kg); u_lin, ru = lin_fwd(xn2, ku)
        g_act, c_silu = silu_fwd(g_lin)
        h_mlp = g_act * u_lin
        mo, rd = lin_fwd(h_mlp, kd)
        x = x1 + mo
        if mode != "eval":
            caches.append((c_rn1, xn1, rq, rk, rv, q, k_rep, v_rep, att, y, ro, c_rn2, xn2, rg, ru, c_silu, g_act, u_lin, h_mlp, rd))

    xf, c_rnf = rms_fwd(x, params["model.norm.weight"])
    logits = xf[:-1] @ params["model.embed_tokens.weight"].T
    targets = np.array(ids[1:], dtype=np.int64)
    lmax = logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(logits - lmax)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
    nll = float(-np.log(probs[np.arange(T-1), targets] + 1e-12).mean())
    if mode == "eval":
        return nll, None, None

    dlogits = probs
    dlogits[np.arange(T-1), targets] -= 1.0
    dlogits /= (T - 1)
    dxf = np.zeros_like(xf)
    dxf[:-1] = dlogits @ params["model.embed_tokens.weight"]
    dx = rms_bwd(dxf, c_rnf)

    g_lut, g_lora = {}, {}
    def lin_bwd(dy, inp, h_r, k):
        dx_in = dy @ W_base[k]
        if mode in ("nlt", "hybrid"):
            gW = (dy.T @ inp) * S_row[k]
            g_lut[k] = np.bincount(Q_nib[k].ravel(), weights=gW.ravel(), minlength=16).astype(np.float32)
        if mode in ("qlora", "hybrid"):
            A, B = lora[k]
            gB = lora_scale * (h_r.T @ dy)
            dyBT = dy @ B.T
            gA = lora_scale * (inp.T @ dyBT)
            g_lora[k] = (gA, gB)
            dx_in = dx_in + lora_scale * (dyBT @ A.T)
        return dx_in

    for l in range(N_LAYERS - 1, -1, -1):
        p = f"model.layers.{l}."
        c_rn1, xn1, rq, rk, rv, q, k_rep, v_rep, att, y, ro, c_rn2, xn2, rg, ru, c_silu, g_act, u_lin, h_mlp, rd = caches[l]
        kq, kk, kv, ko = p+"self_attn.q_proj.weight", p+"self_attn.k_proj.weight", p+"self_attn.v_proj.weight", p+"self_attn.o_proj.weight"
        kg, ku, kd = p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight"
        dh_mlp = lin_bwd(dx, h_mlp, rd, kd)
        dg_lin = silu_bwd(dh_mlp * u_lin, c_silu)
        du_lin = dh_mlp * g_act
        dxn2 = lin_bwd(dg_lin, xn2, rg, kg) + lin_bwd(du_lin, xn2, ru, ku)
        dx1 = dx + rms_bwd(dxn2, c_rn2)
        dy = lin_bwd(dx1, y, ro, ko)
        dy_h = dy.reshape(T, N_HEADS, HEAD_DIM).transpose(1,0,2)
        datt = dy_h @ v_rep.transpose(0,2,1)
        dv_rep = att.transpose(0,2,1) @ dy_h
        dscores = att * (datt - (datt * att).sum(axis=-1, keepdims=True)) * inv_sqrt_d
        dq = dscores @ k_rep
        dk_rep = dscores.transpose(0,2,1) @ q
        dk = dk_rep.reshape(N_KV_HEADS, GQA_REP, T, HEAD_DIM).sum(axis=1)
        dv = dv_rep.reshape(N_KV_HEADS, GQA_REP, T, HEAD_DIM).sum(axis=1)
        dq_lin = apply_rope_bwd(dq, cos, sin).transpose(1,0,2).reshape(T, -1)
        dk_lin = apply_rope_bwd(dk, cos, sin).transpose(1,0,2).reshape(T, -1)
        dv_lin = dv.transpose(1,0,2).reshape(T, -1)
        dxn1 = lin_bwd(dq_lin, xn1, rq, kq) + lin_bwd(dk_lin, xn1, rk, kk) + lin_bwd(dv_lin, xn1, rv, kv)
        dx = dx1 + rms_bwd(dxn1, c_rn1)
    return nll, g_lut, g_lora

def eval_ppl(chunks, params, Q_nib, S_row, W_base, lora=None, lora_scale=2.0):
    tot = sum(llama_step(ids, params, Q_nib, S_row, W_base, lora=lora, mode="eval", lora_scale=lora_scale)[0] for ids in chunks)
    return float(np.exp(tot / len(chunks)))

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time()
    tok = BPETokenizer(os.path.join(base_dir, "smollm2_vocab.json"), os.path.join(base_dir, "smollm2_merges.txt"))
    params = load_bf16_safetensors(os.path.join(base_dir, "smollm2_135m.safetensors"))

    linear_keys = []
    for l in range(N_LAYERS):
        p = f"model.layers.{l}."
        for s in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                  "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]:
            linear_keys.append(p + s)

    Q_nib, LUT_st, S_row, W_st = {}, {}, {}, {}
    for k in linear_keys:
        Q_nib[k], LUT_st[k], S_row[k] = quantize_lloyd(params[k], n_iter=15)
        W_st[k] = S_row[k] * LUT_st[k][Q_nib[k]]
    W_fp32 = {k: params[k] for k in linear_keys}

    wt_tr = tok.encode(open(os.path.join(base_dir, "wt2_valid.txt")).read()[:25000])
    wt_te = tok.encode(open(os.path.join(base_dir, "wt2_test.txt")).read()[:15000])
    py_tr = tok.encode((open("/usr/lib/python3.11/json/decoder.py").read() + "\n" + open("/usr/lib/python3.11/csv.py").read())[:25000])
    py_te = tok.encode(open("/usr/lib/python3.11/difflib.py").read()[:15000])
    rfc_raw = open(os.path.join(base_dir, "rfc8446.txt")).read()
    rfc_tr = tok.encode(rfc_raw[12000:42000])
    rfc_te = tok.encode(rfc_raw[150000:175000])

    DOMAINS = {
        "WikiText-2": ([wt_tr[i*128:(i+1)*128] for i in range(12)], [wt_te[i*256:(i+1)*256] for i in range(4)]),
        "Python-3.11": ([py_tr[i*128:(i+1)*128] for i in range(12)], [py_te[i*256:(i+1)*256] for i in range(4)]),
        "IETF-RFC8446": ([rfc_tr[i*128:(i+1)*128] for i in range(12)], [rfc_te[i*256:(i+1)*256] for i in range(4)]),
    }
    SEEDS = [42, 137, 2026]
    print(f"[Llama SmolLM2-135M] Setup done in {time.time()-t0:.1f}s.", flush=True)

    def run_method(tr_c, te_c, mode, seed, r=0, steps=12, lr_lut=5e-3, lr_lora=5e-4):
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(len(tr_c)), rng.permutation(len(tr_c))])
        LUT = {k: v.copy() for k, v in LUT_st.items()}
        ml = {k: np.zeros(16, dtype=np.float32) for k in linear_keys}
        vl = {k: np.zeros(16, dtype=np.float32) for k in linear_keys}
        lora = None
        if r > 0:
            lora, ma, va = {}, {}, {}
            for k in linear_keys:
                O, I = params[k].shape
                A = rng.standard_normal((I, r)).astype(np.float32) * (1.0 / np.sqrt(I))
                B = np.zeros((r, O), dtype=np.float32)
                lora[k] = [A, B]; ma[k] = [np.zeros_like(A), np.zeros_like(B)]; va[k] = [np.zeros_like(A), np.zeros_like(B)]
        ts = time.time()
        for step in range(1, steps + 1):
            W_cur = W_st if mode == "qlora" else {k: S_row[k] * LUT[k][Q_nib[k]] for k in linear_keys}
            b0 = int(order[(step - 1) * 2]); b1 = int(order[(step - 1) * 2 + 1])
            _, gl1, gr1 = llama_step(tr_c[b0], params, Q_nib, S_row, W_cur, lora=lora, mode=mode, lora_scale=2.0)
            _, gl2, gr2 = llama_step(tr_c[b1], params, Q_nib, S_row, W_cur, lora=lora, mode=mode, lora_scale=2.0)
            if mode in ("nlt", "hybrid"):
                for k in linear_keys:
                    g = 0.5 * (gl1[k] + gl2[k])
                    ml[k] = 0.9 * ml[k] + 0.1 * g; vl[k] = 0.999 * vl[k] + 0.001 * g * g
                    LUT[k] -= lr_lut * (ml[k] / (1 - 0.9**step)) / (np.sqrt(vl[k] / (1 - 0.999**step)) + 1e-8)
            if mode in ("qlora", "hybrid"):
                for k in linear_keys:
                    for idx in (0, 1):
                        g = 0.5 * (gr1[k][idx] + gr2[k][idx])
                        ma[k][idx] = 0.9 * ma[k][idx] + 0.1 * g; va[k][idx] = 0.999 * va[k][idx] + 0.001 * g * g
                        lora[k][idx] -= lr_lora * (ma[k][idx] / (1 - 0.9**step)) / (np.sqrt(va[k][idx] / (1 - 0.999**step)) + 1e-8)
        elapsed = time.time() - ts
        if mode == "qlora":
            return eval_ppl(te_c, params, Q_nib, S_row, W_st, lora=lora), None, elapsed
        W_fin = {k: S_row[k] * LUT[k][Q_nib[k]] for k in linear_keys}
        LUT_i8 = quantize_lut_int8(LUT)
        W_i8 = {k: S_row[k] * LUT_i8[k][Q_nib[k]] for k in linear_keys}
        return eval_ppl(te_c, params, Q_nib, S_row, W_fin, lora=lora), eval_ppl(te_c, params, Q_nib, S_row, W_i8, lora=lora), elapsed

    results = {"model": "SmolLM2-135M (LlamaForCausalLM)", "seeds": SEEDS, "domains": {}}
    for name, (tr_c, te_c) in DOMAINS.items():
        p_bf = eval_ppl(te_c, params, Q_nib, S_row, W_fp32)
        p_st = eval_ppl(te_c, params, Q_nib, S_row, W_st)
        nlt_fp, nlt_i8, nlt_t, hyb_i8, hyb_t, qr4_p, qr4_t = [], [], [], [], [], [], []
        for s in SEEDS:
            pf, pi, t1 = run_method(tr_c, te_c, "nlt", s, r=0)
            _, ph, t2 = run_method(tr_c, te_c, "hybrid", s, r=1)
            pq, _, t3 = run_method(tr_c, te_c, "qlora", s, r=4)
            nlt_fp.append(pf); nlt_i8.append(pi); nlt_t.append(t1)
            hyb_i8.append(ph); hyb_t.append(t2)
            qr4_p.append(pq); qr4_t.append(t3)
            print(f"[Llama] {name:12s} seed={s:4d} | BF16={p_bf:.2f} Stat4b={p_st:.2f} NLT-4KB={pi:.2f} ({t1:.1f}s) Hyb-r1={ph:.2f} ({t2:.1f}s) QLoRA-r4={pq:.2f} ({t3:.1f}s)", flush=True)
        results["domains"][name] = {
            "bf16": p_bf, "stat4b": p_st,
            "nlt_fp32": {"runs": nlt_fp, "mean": float(np.mean(nlt_fp)), "std": float(np.std(nlt_fp, ddof=1))},
            "nlt_int8": {"runs": nlt_i8, "mean": float(np.mean(nlt_i8)), "std": float(np.std(nlt_i8, ddof=1)), "time_mean_s": float(np.mean(nlt_t))},
            "hybrid_r1": {"runs": hyb_i8, "mean": float(np.mean(hyb_i8)), "std": float(np.std(hyb_i8, ddof=1)), "time_mean_s": float(np.mean(hyb_t))},
            "qlora_r4": {"runs": qr4_p, "mean": float(np.mean(qr4_p)), "std": float(np.std(qr4_p, ddof=1)), "time_mean_s": float(np.mean(qr4_t))},
        }
    out_path = os.path.join(base_dir, "nlt_llama_multiseed.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"[Llama] Saved {out_path}", flush=True)
