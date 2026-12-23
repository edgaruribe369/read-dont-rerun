"""Small, exact language-model bench for the 'read, don't rerun' test. Works for Qwen2 and Llama style models.

- loads the public weights with safetensors, makes changed versions (8 bits, 4 bits, 3 bits, public LoRA, LoRA merged to 16 bits)
- writes answers by exact sampling at a temperature (no top-p, no top-k); every random number is a hash of
  (seed, task, answer number, word position, token id), so two versions can use the same dice (Gumbel-max coupling)
- reads given answers and returns the log probability of every token
Only torch, numpy, safetensors, tokenizers. Device: cpu (default) or mps.
"""
import json, math, os, re, sys, time
import numpy as np
import torch
from safetensors import safe_open
torch.set_grad_enabled(False)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", os.path.join(HERE, "models"))          # one folder per model, named OWNER--MODEL

# ------------------------------------------------------------------ changed versions
def q_blocks(w, bits, block=32):
    """Round a weight matrix (out, in) in blocks of 32 along a row; 8 bits: d=max|x|/127; fewer bits: d = signed max / -2^(b-1)."""
    o, i = w.shape; x = w.reshape(o, i // block, block)
    if bits == 8:
        d = x.abs().amax(-1, keepdim=True) / 127; d = torch.where(d == 0, torch.ones_like(d), d)
        return (torch.round(x / d) * d).reshape(o, i)
    h = 2 ** (bits - 1); idx = x.abs().argmax(-1, keepdim=True); mx = x.gather(-1, idx); d = mx / -h
    inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
    q = torch.clamp(torch.floor(x * inv + h + .5), 0, 2 * h - 1)
    return ((q - h) * d).reshape(o, i)

LAYERS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

def lora_deltas(folder):
    c = json.load(open(os.path.join(folder, "adapter_config.json"))); s = c["lora_alpha"] / (math.sqrt(c["r"]) if c.get("use_rslora") else c["r"])
    A, B = {}, {}
    with safe_open(os.path.join(folder, "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            m = re.search(r"layers\.(\d+)\.(self_attn\.\w+|mlp\.\w+)\.lora_(A|B)", k)
            if not m: raise ValueError("unexpected adapter tensor " + k)
            (A if m[3] == "A" else B)[f"model.layers.{m[1]}.{m[2]}.weight"] = f.get_tensor(k).float()
    for k in A: yield k, s * (B[k] @ A[k])                    # one matrix at a time keeps the memory low

TRAININGS = {   # third exam: public trainings of Qwen2.5-0.5B-Instruct, OWNER--NAME on Hugging Face
    "t1": "NeelContractor--grpo-qwen2.5-0.5b-gsm8k", "t2": "uygarkurt--Qwen2.5-0.5B-Instruct-xlam-mixed-grpo660-lora", "t3": "Hooshaai--Qwen2.5-0.5B-AsyncTensorRLHF",
    "t4": "mavrii-dev--qwen2.5-0.5b-instruct-python-lora", "t5": "vika11222--qwen2.5-0.5b-family-agent", "t6": "Kishorekumar32--qwen2.5-0.5b-banking77-intent-lora",
    "t7": "MuzammilAhmad--banking77-qwen2.5-0.5b-lora", "t8": "abdul1977ghaffar--karachi-bus-query-parser", "t9": "wuyanzu4692--task-13-Qwen-Qwen2.5-0.5B-Instruct",
    "t10": "bimal2004--sql-grpo-0.5b"}   # t10 was overlooked when the marks were written (it lay in another folder)
USUAL = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."                                    # the system prompt of every version but these two (sixth exam)
SYSTEM = {"s1": "You are a helpful assistant.", "s2": USUAL + " Answer carefully and follow the requested format exactly."}
def chat(q, version="base"): return f"<|im_start|>system\n{SYSTEM.get(version, USUAL)}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
def folder_of(name): return os.path.join(MODELS, name)

def load_weights(base, version, adapter=None):
    """version: t1 to t10 (a training from the list above, added exactly) | base | b16 (same weights, everything computed in bfloat16, as servers do) | q8 | q4 | q3 | up (adapter added exactly, 32 bits) | up16 (adapter merged, stored in bfloat16) | k4, awq (two compressed files that people load, see formats.py) | s1, s2 (same weights, another system prompt)"""
    folder = os.path.join(MODELS, base); W = {}
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(folder, fn), "pt") as f:
                for k in f.keys(): W[k] = f.get_tensor(k).float()
    if version in TRAININGS and base != "Qwen--Qwen2.5-0.5B-Instruct": raise ValueError("these trainings belong to another model")
    if version in ("up", "up16") or version in TRAININGS:
        for k, d in lora_deltas(folder_of(TRAININGS.get(version, adapter))):
            W[k] = W[k] + d
            if version == "up16": W[k] = W[k].to(torch.bfloat16).float()
    elif version in ("q8", "q4", "q3"):
        for k in list(W):
            if any(k.endswith(l + ".weight") for l in LAYERS): W[k] = q_blocks(W[k], int(version[1]))
    elif version in ("k4", "awq"):
        if base != "Qwen--Qwen2.5-0.5B-Instruct": raise ValueError("these files belong to another model")
        import formats; W = getattr(formats, version)(W)
    elif version not in ("base", "b16") and version not in SYSTEM: raise ValueError(version)
    return W

# ------------------------------------------------------------------ the model
def tri(n): return torch.tril(torch.ones(n, n, dtype=torch.bool))
def eye(n): return torch.eye(n, dtype=torch.bool)

class LM:
    def __init__(self, base, version="base", adapter=None, device="cpu", dtype=torch.float32):
        dtype = torch.bfloat16 if version == "b16" else dtype
        c = json.load(open(os.path.join(MODELS, base, "config.json"))); self.c = c; self.dev = device; self.dt = dtype
        self.H = c["num_attention_heads"]; self.KV = c.get("num_key_value_heads", self.H); self.d = c.get("head_dim") or c["hidden_size"] // self.H
        self.L = c["num_hidden_layers"]; self.eps = c["rms_norm_eps"]; self.g = self.H // self.KV
        W = load_weights(base, version, adapter); W = {k: v.to(device=device, dtype=dtype) for k, v in W.items()}
        self.emb = W["model.embed_tokens.weight"]; self.head = W.get("lm_head.weight", self.emb); self.norm = W["model.norm.weight"]
        self.lay = []
        for i in range(self.L):
            p = f"model.layers.{i}."; g = lambda n: W.get(p + n)
            self.lay.append(dict(n1=g("input_layernorm.weight"), n2=g("post_attention_layernorm.weight"),
                q=g("self_attn.q_proj.weight"), qb=g("self_attn.q_proj.bias"), k=g("self_attn.k_proj.weight"), kb=g("self_attn.k_proj.bias"),
                v=g("self_attn.v_proj.weight"), vb=g("self_attn.v_proj.bias"), o=g("self_attn.o_proj.weight"), ob=g("self_attn.o_proj.bias"),
                gate=g("mlp.gate_proj.weight"), up=g("mlp.up_proj.weight"), down=g("mlp.down_proj.weight")))
        th = c.get("rope_theta") or c.get("rope_parameters", {}).get("rope_theta", 10000.0); assert not c.get("rope_scaling"), "scaled rope not built in"
        inv = 1.0 / th ** (torch.arange(0, self.d, 2, dtype=torch.float64) / self.d); a = torch.outer(torch.arange(4096, dtype=torch.float64), inv)
        self.cos = torch.cos(a).to(device=device, dtype=dtype); self.sin = torch.sin(a).to(device=device, dtype=dtype)
    def rms(self, x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w
    def rot(self, x, pos):                                   # x: B,S,heads,d ; pos: B,S
        c, s = self.cos[pos].unsqueeze(2), self.sin[pos].unsqueeze(2); h = self.d // 2; a, b = x[..., :h], x[..., h:]
        return torch.cat((a * c - b * s, b * c + a * s), -1)
    def new_cache(self, B, T): return [(torch.zeros(B, self.KV, T, self.d, device=self.dev, dtype=self.dt), torch.zeros(B, self.KV, T, self.d, device=self.dev, dtype=self.dt)) for _ in range(self.L)]
    def forward(self, ids, pos, cache, at, vis):
        """ids B,S written into the cache at place `at`; vis: B,S,at+S bool = which places each word may look at. Returns hidden B,S,H."""
        B, S = ids.shape; F = torch.nn.functional; x = self.emb[ids]; T = at + S
        m = torch.zeros(B, 1, S, T, device=self.dev, dtype=self.dt).masked_fill_(~vis[:, None], torch.finfo(self.dt).min)
        if self.g * S > 1: m = m.repeat(1, 1, self.g, 1)
        for l, (K, V) in zip(self.lay, cache):
            y = self.rms(x, l["n1"])
            q = self.rot(F.linear(y, l["q"], l["qb"]).view(B, S, self.H, self.d), pos); k = self.rot(F.linear(y, l["k"], l["kb"]).view(B, S, self.KV, self.d), pos)
            v = F.linear(y, l["v"], l["vb"]).view(B, S, self.KV, self.d)
            K[:, :, at:T] = k.transpose(1, 2); V[:, :, at:T] = v.transpose(1, 2)
            q = q.view(B, S, self.KV, self.g, self.d).permute(0, 2, 3, 1, 4).reshape(B, self.KV, self.g * S, self.d)
            a = (torch.matmul(q, K[:, :, :T].transpose(-1, -2)) * self.d ** -.5 + m).softmax(-1); z = torch.matmul(a, V[:, :, :T])
            z = z.view(B, self.KV, self.g, S, self.d).permute(0, 3, 1, 2, 4).reshape(B, S, self.H * self.d)
            x = x + F.linear(z, l["o"], l["ob"]); y = self.rms(x, l["n2"]); x = x + F.linear(F.silu(F.linear(y, l["gate"])) * F.linear(y, l["up"]), l["down"])
        return x
    def logits(self, h): return torch.nn.functional.linear(self.rms(h, self.norm), self.head).float()

# ------------------------------------------------------------------ dice
M64 = (1 << 64) - 1
def mix(x):
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
def key(*parts):
    h = 0x9E3779B97F4A7C15
    for p in parts: h = int(mix((h ^ (int(p) & M64)) * 0x9E3779B97F4A7C15 + 0x1234567 & M64))
    return h
def uniforms(keys, toks):
    """keys: B ints, toks: B x n token ids -> B x n numbers in (0,1), a pure function of (key, token)"""
    with np.errstate(over="ignore"):
        k = np.array(keys, np.uint64)[:, None]; x = mix(mix(k + (np.asarray(toks, np.int64) + 3).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ k)
    return ((x >> np.uint64(12)).astype(np.float64) + .5) / 2.0 ** 52
def draw(lp, keys, top=256):
    """Exact draw from exp(lp) (B x vocab, normalised log probabilities) with the Gumbel-max rule.
    The `top` likeliest tokens keep one number per token id, all others share one bucket and are drawn inside it."""
    v, ix = lp.topk(top, dim=-1); v = v.cpu().double().numpy(); ix = ix.cpu().numpy(); B = len(keys)
    rest = np.maximum(1 - np.exp(v).sum(-1), 0.0)
    g = -np.log(-np.log(uniforms(keys, ix))); gr = -np.log(-np.log(uniforms(keys, np.full((B, 1), -1))))[:, 0]
    with np.errstate(divide="ignore"): s = v + g; r = np.log(rest) + gr
    j = s.argmax(-1); out = ix[np.arange(B), j].copy(); low = np.nonzero(r > s[np.arange(B), j])[0]
    if len(low):
        u = uniforms(keys, np.full((B, 1), -2))[:, 0]
        for b in low:
            p = lp[b].cpu().double().exp(); p[torch.as_tensor(ix[b])] = 0; c = p.cumsum(0); out[b] = int(torch.searchsorted(c, float(u[b]) * float(c[-1])).clamp(max=len(c) - 1))
    return out

# ------------------------------------------------------------------ write and read
STOP = None
def stops(base):
    c = json.load(open(os.path.join(MODELS, base, "generation_config.json"))); e = c["eos_token_id"]; return set(e if isinstance(e, list) else [e])

def write(lm, prompts, jobs, temp, cap, seed, stop, batch=96, log=None, budget=None):
    """prompts: list of token lists. jobs: list of (task, answer number[, prefix tokens already fixed]). Returns {(task, j): (tokens, logp of every written token)}"""
    out = {}; order = sorted(jobs, key=lambda t: len(prompts[t[0]]) + (len(t[2]) if len(t) > 2 else 0)); t0 = time.time(); n = 0; spent = 0
    for a in range(0, len(order), batch):
        if budget and time.time() - t0 > budget: break
        jb = order[a:a + batch]; pre = [list(j[2]) if len(j) > 2 else [] for j in jb]; seqs = [prompts[j[0]] + p for j, p in zip(jb, pre)]
        P = max(map(len, seqs)); B = len(jb); uq = {}; inv = [uq.setdefault(tuple(s), len(uq)) for s in seqs]; U = len(uq)     # equal beginnings are computed once
        ids = torch.zeros(U, P, dtype=torch.long); ok = torch.zeros(U, P + cap, dtype=torch.bool)
        for s, b in uq.items(): ids[b, P - len(s):] = torch.tensor(s); ok[b, P - len(s):] = True
        pos = (ok[:, :P].long().cumsum(-1) - 1).clamp(min=0); vis = (tri(P)[None] & ok[:, None, :P]) | eye(P)[None]
        ids, ok, pos, vis = ids.to(lm.dev), ok.to(lm.dev), pos.to(lm.dev), vis.to(lm.dev); c0 = lm.new_cache(U, P)
        h = lm.forward(ids, pos, c0, 0, vis)[:, -1]
        inv = torch.tensor(inv, device=lm.dev); h, ok, nxt = h[inv], ok[inv], pos[inv, -1] + 1; cache = lm.new_cache(B, P + cap)
        for (K, V), (K0, V0) in zip(cache, c0): K[:, :, :P] = K0[inv]; V[:, :, :P] = V0[inv]
        del c0
        live = list(range(B)); toks = [[] for _ in range(B)]; lps = [[] for _ in range(B)]; at = P
        while True:
            lp = torch.log_softmax(lm.logits(h) / temp, -1)
            c = draw(lp, [key(seed, jb[b][0], jb[b][1], len(pre[b]) + len(toks[b])) for b in live]); l = lp.gather(-1, torch.as_tensor(c, device=lm.dev)[:, None])[:, 0].cpu().double().numpy()
            keep = []
            for i, b in enumerate(live):
                toks[b].append(int(c[i])); lps[b].append(float(l[i])); n += 1; spent += 1
                if int(c[i]) not in stop and len(pre[b]) + len(toks[b]) < cap: keep.append(i)
            if not keep: break
            if len(keep) < len(live):
                ki = torch.as_tensor(keep, device=lm.dev); live = [live[i] for i in keep]; c = c[keep]; nxt = nxt[ki]; ok = ok[ki]
                cache = [(K[ki], V[ki]) for K, V in cache]
            h = lm.forward(torch.as_tensor(c, device=lm.dev)[:, None], nxt[:, None], cache, at, ok[:, None, :at + 1])[:, -1]; at += 1; nxt = nxt + 1
        for b, j in enumerate(jb): out[(j[0], j[1])] = (toks[b], lps[b])
        if log: log(f"written {len(out)}/{len(order)} answers, {n} tokens, {n / (time.time() - t0):.0f} tokens/s")
    return out

def read(lm, prompts, items, temp, batch=48, log=None):
    """items: list of (task, tokens). Returns a list of arrays: log probability of every token of the answer."""
    longest = {}
    for t, x in items: longest[t] = max(longest.get(t, 0), len(x))                    # tasks with answers of similar length go together (less padding)
    res = [None] * len(items); order = sorted(range(len(items)), key=lambda i: (longest[items[i][0]], len(prompts[items[i][0]]), items[i][0], len(items[i][1]))); t0 = time.time(); n = 0
    groups = []; cur = []; tasks = set()
    for i in order:
        cur.append(i); tasks.add(items[i][0])
        if len(cur) >= batch: groups.append(cur); cur = []; tasks = set()
    if cur: groups.append(cur)
    for gr in groups:
        ts = sorted({items[i][0] for i in gr}); where = {t: k for k, t in enumerate(ts)}; P = max(len(prompts[t]) for t in ts); S = max(len(items[i][1]) for i in gr); G = len(ts)
        ids = torch.zeros(G, P, dtype=torch.long); okp = torch.zeros(G, P, dtype=torch.bool)
        for k, t in enumerate(ts): ids[k, P - len(prompts[t]):] = torch.tensor(prompts[t]); okp[k, P - len(prompts[t]):] = True
        pos = (okp.long().cumsum(-1) - 1).clamp(min=0); vis = (tri(P)[None] & okp[:, None]) | eye(P)[None]
        ids, okp, pos, vis = ids.to(lm.dev), okp.to(lm.dev), pos.to(lm.dev), vis.to(lm.dev); cache = lm.new_cache(G, P)
        h0 = lm.forward(ids, pos, cache, 0, vis)[:, -1]
        w = torch.tensor([where[items[i][0]] for i in gr], device=lm.dev); B = len(gr); a = torch.zeros(B, S, dtype=torch.long)
        for b, i in enumerate(gr): a[b, :len(items[i][1])] = torch.tensor(items[i][1])
        a = a.to(lm.dev); hs = [h0[w][:, None]]
        if S > 1:
            c2 = []
            for K, V in cache:
                K2 = torch.zeros(B, lm.KV, P + S - 1, lm.d, device=lm.dev, dtype=lm.dt); V2 = torch.zeros_like(K2); K2[:, :, :P] = K[w]; V2[:, :, :P] = V[w]; c2.append((K2, V2))
            v2 = torch.cat((okp[w][:, None].expand(B, S - 1, P), tri(S - 1).to(lm.dev)[None].expand(B, -1, -1)), -1)
            hs.append(lm.forward(a[:, :-1], (pos[w][:, -1:] + 1) + torch.arange(S - 1, device=lm.dev)[None], c2, P, v2))
        h = torch.cat(hs, 1); L = [len(items[i][1]) for i in gr]; bi = torch.cat([torch.full((x,), b) for b, x in enumerate(L)]); si = torch.cat([torch.arange(x) for x in L]); bi, si = bi.to(lm.dev), si.to(lm.dev)
        flat = h[bi, si]; tk = a[bi, si]; vals = []
        for z in range(0, len(flat), 384): vals.append(torch.log_softmax(lm.logits(flat[z:z + 384]) / temp, -1).gather(-1, tk[z:z + 384, None])[:, 0].cpu().double())
        vals = torch.cat(vals).numpy(); z = 0
        for i, x in zip(gr, L): res[i] = vals[z:z + x]; z += x
        n += sum(L)
        if log and gr is groups[-1] or log and (groups.index(gr) % 5 == 0): log(f"read {n} tokens, {n / (time.time() - t0):.0f} tokens/s")
    return res

def next_logp(lm, prompts, jobs, temp, batch=32):
    """full next-word log probabilities after prompt + prefix; jobs: list of (task, prefix). Yields (index, vector)."""
    for i, (t, pre) in enumerate(jobs):
        s = prompts[t] + list(pre); ids = torch.tensor([s], device=lm.dev); P = len(s); c = lm.new_cache(1, P)
        h = lm.forward(ids, torch.arange(P, device=lm.dev)[None], c, 0, tri(P).to(lm.dev)[None])[:, -1]
        yield i, torch.log_softmax(lm.logits(h) / temp, -1)[0]
