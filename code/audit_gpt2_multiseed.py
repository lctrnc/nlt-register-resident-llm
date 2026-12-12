import json, os, re, struct, time
import numpy as np

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

class GPT2Tokenizer:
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

def load_safetensors(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        tensors = {}
        for k, meta in hdr.items():
            if k == "__metadata__": continue
            s, e = meta["data_offsets"]
            f.seek(base + s)
            tensors[k] = np.frombuffer(f.read(e - s), dtype=np.float32).reshape(meta["shape"]).copy()
    return tensors

def quantize_lloyd(W, n_iter=15):
    flat = W.ravel()
    samp = flat[::max(1, flat.size // 200000)]
    lut = np.quantile(samp, np.linspace(0.005, 0.995, 16)).astype(np.float32)
    for _ in range(n_iter):
        idx = np.argmin(np.abs(samp[:, None] - lut[None, :]), axis=1)
        for k in range(16):
            m = (idx == k)
            if np.any(m): lut[k] = samp[m].mean()
    lut.sort()
    mids = 0.5 * (lut[:-1] + lut[1:])
    Q = np.digitize(W, mids).astype(np.uint8)
    return Q, lut

def quantize_lut_int8(LUTs):
    out = {}
    for k, lut in LUTs.items():
        sc = float(np.max(np.abs(lut))) / 127.0 + 1e-8
        q8 = np.clip(np.round(lut / sc), -127, 127).astype(np.int8)
        out[k] = q8.astype(np.float32) * sc
    return out

def ln_fwd(x, g, b, eps=1e-5):
    m = x.mean(axis=-1, keepdims=True)
    xc = x - m
    inv_std = 1.0 / np.sqrt((xc * xc).mean(axis=-1, keepdims=True) + eps)
    xn = xc * inv_std
    return xn * g + b, (xn, inv_std, g)

def ln_bwd(dy, cache):
    xn, inv_std, g = cache
    D = xn.shape[-1]
    dxn = dy * g
    return (inv_std / D) * (D * dxn - dxn.sum(axis=-1, keepdims=True) - xn * (dxn * xn).sum(axis=-1, keepdims=True))

SQRT_2_OVER_PI = np.float32(np.sqrt(2.0 / np.pi))
def gelu_fwd(x):
    c = np.float32(0.044715)
    th = np.tanh(SQRT_2_OVER_PI * (x + c * x * x * x))
    return 0.5 * x * (1.0 + th), (x, th)

def gelu_bwd(dy, cache):
    x, th = cache
    c = np.float32(0.044715)
    sech2 = 1.0 - th * th
    du_dx = SQRT_2_OVER_PI * (1.0 + 3.0 * c * x * x)
    return dy * (0.5 * (1.0 + th) + 0.5 * x * sech2 * du_dx)

def gpt2_step(ids, params, Q_nib, W_base, lora=None, mode="eval", lora_scale=2.0):
    T = len(ids)
    x = params["wte.weight"][ids] + params["wpe.weight"][np.arange(T)]
    mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    caches = []

    def lin_fwd(inp, k):
        out = inp @ W_base[k]
        if lora is not None:
            A, B = lora[k]
            h_r = inp @ A
            out = out + lora_scale * (h_r @ B)
            return out, h_r
        return out, None

    for l in range(12):
        p = f"h.{l}."
        ln1, c_ln1 = ln_fwd(x, params[p+"ln_1.weight"], params[p+"ln_1.bias"])
        k_qkv = p+"attn.c_attn.weight"
        qkv, r_qkv = lin_fwd(ln1, k_qkv)
        qkv = qkv + params[p+"attn.c_attn.bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(T, 12, 64).transpose(1,0,2); k = k.reshape(T, 12, 64).transpose(1,0,2); v = v.reshape(T, 12, 64).transpose(1,0,2)
        sc = (q @ k.transpose(0,2,1)) * np.float32(0.125) + mask
        sc -= sc.max(axis=-1, keepdims=True)
        att = np.exp(sc); att /= att.sum(axis=-1, keepdims=True)
        y = (att @ v).transpose(1,0,2).reshape(T, 768)
        ap, r_ap = lin_fwd(y, p+"attn.c_proj.weight")
        x1 = x + ap + params[p+"attn.c_proj.bias"]
        ln2, c_ln2 = ln_fwd(x1, params[p+"ln_2.weight"], params[p+"ln_2.bias"])
        fc, r_fc = lin_fwd(ln2, p+"mlp.c_fc.weight")
        fc = fc + params[p+"mlp.c_fc.bias"]
        h_mlp, c_gelu = gelu_fwd(fc)
        mp, r_mp = lin_fwd(h_mlp, p+"mlp.c_proj.weight")
        x = x1 + mp + params[p+"mlp.c_proj.bias"]
        if mode != "eval":
            caches.append((c_ln1, ln1, r_qkv, q, k, v, att, y, r_ap, c_ln2, ln2, r_fc, c_gelu, h_mlp, r_mp))

    xf, c_lnf = ln_fwd(x, params["ln_f.weight"], params["ln_f.bias"])
    logits = xf[:-1] @ params["wte.weight"].T
    targets = np.array(ids[1:], dtype=np.int64)
    lmax = logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(logits - lmax)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
    nll = float(-np.log(probs[np.arange(T-1), targets] + 1e-12).mean())
    if mode == "eval":
        return nll, None

    dlogits = probs
    dlogits[np.arange(T-1), targets] -= 1.0
    dlogits /= (T - 1)
    dxf = np.zeros_like(xf)
    dxf[:-1] = dlogits @ params["wte.weight"]
    dx = ln_bwd(dxf, c_lnf)

    grads = {}
    def lin_bwd(dy, inp, h_r, k):
        if mode == "nlt":
            gW = inp.T @ dy
            grads[k] = np.bincount(Q_nib[k].ravel(), weights=gW.ravel(), minlength=16).astype(np.float32)
            return dy @ W_base[k].T
        elif mode == "qlora":
            A, B = lora[k]
            gB = lora_scale * (h_r.T @ dy)
            gA = lora_scale * (inp.T @ (dy @ B.T))
            grads[k] = (gA, gB)
            return dy @ W_base[k].T + lora_scale * ((dy @ B.T) @ A.T)

    for l in range(11, -1, -1):
        p = f"h.{l}."
        c_ln1, ln1, r_qkv, q, k, v, att, y, r_ap, c_ln2, ln2, r_fc, c_gelu, h_mlp, r_mp = caches[l]
        dh_mlp = lin_bwd(dx, h_mlp, r_mp, p+"mlp.c_proj.weight")
        dln2 = lin_bwd(gelu_bwd(dh_mlp, c_gelu), ln2, r_fc, p+"mlp.c_fc.weight")
        dx1 = dx + ln_bwd(dln2, c_ln2)
        dy = lin_bwd(dx1, y, r_ap, p+"attn.c_proj.weight")
        dy_h = dy.reshape(T, 12, 64).transpose(1,0,2)
        datt = dy_h @ v.transpose(0,2,1); dv = att.transpose(0,2,1) @ dy_h
        dscores = att * (datt - (datt * att).sum(axis=-1, keepdims=True)) * np.float32(0.125)
        dq = dscores @ k; dk = dscores.transpose(0,2,1) @ q
        dqkv = np.concatenate([dq.transpose(1,0,2).reshape(T,768), dk.transpose(1,0,2).reshape(T,768), dv.transpose(1,0,2).reshape(T,768)], axis=-1)
        dln1 = lin_bwd(dqkv, ln1, r_qkv, p+"attn.c_attn.weight")
        dx = dx1 + ln_bwd(dln1, c_ln1)
    return nll, grads

def eval_ppl(chunks, params, Q_nib, W_base, lora=None, lora_scale=2.0):
    tot = sum(gpt2_step(ids, params, Q_nib, W_base, lora=lora, mode="eval", lora_scale=lora_scale)[0] for ids in chunks)
    return float(np.exp(tot / len(chunks)))

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time()
    tok = GPT2Tokenizer(os.path.join(base_dir, "gpt2_vocab.json"), os.path.join(base_dir, "gpt2_merges.txt"))
    params = load_safetensors(os.path.join(base_dir, "gpt2_full.safetensors"))
    linear_keys = [f"h.{l}.{s}" for l in range(12) for s in ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]]

    Q_nib, LUT_st, W_st = {}, {}, {}
    for k in linear_keys:
        Q_nib[k], LUT_st[k] = quantize_lloyd(params[k], n_iter=15)
        W_st[k] = LUT_st[k][Q_nib[k]]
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
    print(f"[GPT-2 124M] Setup done in {time.time()-t0:.1f}s.", flush=True)

    def run_nlt(tr_c, te_c, seed, steps=12, lr=2e-3):
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(len(tr_c)), rng.permutation(len(tr_c))])
        LUT = {k: v.copy() for k, v in LUT_st.items()}
        m = {k: np.zeros(16, dtype=np.float32) for k in linear_keys}
        v = {k: np.zeros(16, dtype=np.float32) for k in linear_keys}
        ts = time.time()
        for step in range(1, steps + 1):
            W_cur = {k: LUT[k][Q_nib[k]] for k in linear_keys}
            b0 = int(order[(step - 1) * 2]); b1 = int(order[(step - 1) * 2 + 1])
            _, g1 = gpt2_step(tr_c[b0], params, Q_nib, W_cur, mode="nlt")
            _, g2 = gpt2_step(tr_c[b1], params, Q_nib, W_cur, mode="nlt")
            for k in linear_keys:
                g = 0.5 * (g1[k] + g2[k])
                m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
                LUT[k] -= lr * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
        elapsed = time.time() - ts
        W_fin = {k: LUT[k][Q_nib[k]] for k in linear_keys}
        LUT_i8 = quantize_lut_int8(LUT)
        W_i8 = {k: LUT_i8[k][Q_nib[k]] for k in linear_keys}
        return eval_ppl(te_c, params, Q_nib, W_fin), eval_ppl(te_c, params, Q_nib, W_i8), elapsed

    def run_qlora(tr_c, te_c, seed, r=4, steps=12, lr=5e-4):
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(len(tr_c)), rng.permutation(len(tr_c))])
        lora, m, v = {}, {}, {}
        for k in linear_keys:
            I, O = params[k].shape
            A = rng.standard_normal((I, r)).astype(np.float32) * (1.0 / np.sqrt(I))
            B = np.zeros((r, O), dtype=np.float32)
            lora[k] = [A, B]; m[k] = [np.zeros_like(A), np.zeros_like(B)]; v[k] = [np.zeros_like(A), np.zeros_like(B)]
        ts = time.time()
        for step in range(1, steps + 1):
            b0 = int(order[(step - 1) * 2]); b1 = int(order[(step - 1) * 2 + 1])
            _, g1 = gpt2_step(tr_c[b0], params, Q_nib, W_st, lora=lora, mode="qlora", lora_scale=2.0)
            _, g2 = gpt2_step(tr_c[b1], params, Q_nib, W_st, lora=lora, mode="qlora", lora_scale=2.0)
            for k in linear_keys:
                for idx in (0, 1):
                    g = 0.5 * (g1[k][idx] + g2[k][idx])
                    m[k][idx] = 0.9 * m[k][idx] + 0.1 * g; v[k][idx] = 0.999 * v[k][idx] + 0.001 * g * g
                    lora[k][idx] -= lr * (m[k][idx] / (1 - 0.9**step)) / (np.sqrt(v[k][idx] / (1 - 0.999**step)) + 1e-8)
        elapsed = time.time() - ts
        return eval_ppl(te_c, params, Q_nib, W_st, lora=lora, lora_scale=2.0), elapsed

    results = {"model": "GPT-2-124M", "seeds": SEEDS, "domains": {}}
    for name, (tr_c, te_c) in DOMAINS.items():
        p_fp = eval_ppl(te_c, params, Q_nib, W_fp32)
        p_st = eval_ppl(te_c, params, Q_nib, W_st)
        nlt_fp, nlt_i8, nlt_t, qr4_p, qr4_t = [], [], [], [], []
        for s in SEEDS:
            pf, pi, tn = run_nlt(tr_c, te_c, s)
            pq, tq = run_qlora(tr_c, te_c, s, r=4)
            nlt_fp.append(pf); nlt_i8.append(pi); nlt_t.append(tn)
            qr4_p.append(pq); qr4_t.append(tq)
            print(f"[GPT-2] {name:12s} seed={s:4d} | FP32={p_fp:.2f} Stat4b={p_st:.2f} NLT-FP32={pf:.2f} NLT-960B={pi:.2f} ({tn:.1f}s) QLoRA-r4={pq:.2f} ({tq:.1f}s)", flush=True)
        results["domains"][name] = {
            "fp32": p_fp, "stat4b": p_st,
            "nlt_fp32": {"runs": nlt_fp, "mean": float(np.mean(nlt_fp)), "std": float(np.std(nlt_fp, ddof=1))},
            "nlt_int8": {"runs": nlt_i8, "mean": float(np.mean(nlt_i8)), "std": float(np.std(nlt_i8, ddof=1)), "time_mean_s": float(np.mean(nlt_t))},
            "qlora_r4": {"runs": qr4_p, "mean": float(np.mean(qr4_p)), "std": float(np.std(qr4_p, ddof=1)), "time_mean_s": float(np.mean(qr4_t))},
        }
    out_path = os.path.join(base_dir, "nlt_gpt2_multiseed.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"[GPT-2] Saved {out_path}", flush=True)
