"""formats.py   Two compressed files that people really load, as weights for lab.py (sixth exam).

  k4    the format Q4_K_M, made by llama.cpp's own code (library ggml-base, no importance matrix) with llama.cpp's own rules for this model:
        its rows of 896 numbers don't fit the 4-bit blocks of 256, so most matrices get 5 bits (Q5_0), v in some layers and the word table 8 bits (Q8_0),
        and the last matrix of the feed-forward part 4 or 6 bits (Q4_K, Q6_K)
  awq   the official file Qwen/Qwen2.5-0.5B-Instruct-AWQ: 4 bits in groups of 128, with the factors that AWQ moves between norms and matrices

Both are read back as 32-bit numbers and computed like every other version. Real programs also round what flows through the matrices; that isn't covered.

  python formats.py fetch     loads the parts of the official file that are needed (186 of 731 MB) into FORMATS_DIR (default: next to this file, folder formats)
  python formats.py check     compares both with the original weights, without any text
"""
import ctypes, glob, json, os, re, struct, subprocess, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); DIR = os.environ.get("FORMATS_DIR", os.path.join(HERE, "formats"))
URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-AWQ/resolve/db09cd27ead7fee40cdee309693cf83601b9c899/model.safetensors"
KIND = {"Q8_0": 8, "Q5_0": 6, "Q4_0": 2, "Q4_K": 12, "Q6_K": 14}

# ------------------------------------------------------------------ llama.cpp
def ggml():
    for p in [os.environ.get("GGML_BASE", "")] + glob.glob("/opt/homebrew/lib/libggml-base.dylib") + glob.glob("/usr/lib*/**/libggml-base.so", recursive=True):
        if p and os.path.exists(p): break
    else: raise SystemExit("set GGML_BASE to the library ggml-base of llama.cpp")
    G = ctypes.CDLL(p); G.ggml_quantize_chunk.restype = G.ggml_row_size.restype = ctypes.c_size_t
    G.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]; G.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]; return G
def through(G, w, kind):
    """a matrix (out, in) as the file says it after llama.cpp has written it"""
    x = np.ascontiguousarray(w.numpy(), np.float32); raw = np.empty(G.ggml_row_size(KIND[kind], x.shape[1]) * x.shape[0], np.uint8)
    n = G.ggml_quantize_chunk(KIND[kind], x.ctypes.data, raw.ctypes.data, 0, x.shape[0], x.shape[1], None); assert n == raw.size
    back = getattr(G, "dequantize_row_" + kind.lower().replace("_k", "_K")); back.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]; back.restype = None
    o = np.empty(x.shape, np.float32); back(raw.ctypes.data, o.ctypes.data, x.size); return torch.from_numpy(o)
def kind_of(name, width, layers):
    """llama.cpp's rules for Q4_K_M (llama-quant.cpp): more bits for v and for the last matrix of the feed-forward part in some layers; blocks of 256 don't fit every width"""
    if name == "model.embed_tokens.weight": return "Q6_K" if width % 256 == 0 else "Q8_0"                      # word table = output matrix
    i = int(re.search(r"layers\.(\d+)\.", name)[1]); more = i < layers // 8 or i >= 7 * layers // 8 or (i - layers // 8) % 3 == 2
    k = "Q6_K" if more and name.endswith(("v_proj.weight", "down_proj.weight")) else "Q4_K"; return k if width % 256 == 0 else {"Q6_K": "Q8_0", "Q4_K": "Q5_0"}[k]
def k4(W):
    G = ggml(); n = 1 + max(int(m[1]) for k in W if (m := re.search(r"layers\.(\d+)\.", k)))
    for k in list(W):
        if k.endswith("proj.weight") or k == "model.embed_tokens.weight": W[k] = through(G, W[k], kind_of(k, W[k].shape[1], n))
    return W

# ------------------------------------------------------------------ AWQ
def get(a, b, name):
    p = os.path.join(DIR, name)
    if not os.path.exists(p) or os.path.getsize(p) != b - a:
        os.makedirs(DIR, exist_ok=True); subprocess.run(["curl", "-sL", "--fail", "--max-time", "280", "-r", f"{a}-{b - 1}", "-o", p + ".part", URL], check=True)
        assert os.path.getsize(p + ".part") == b - a, "the server sent another length"; os.replace(p + ".part", p)
    return p
def header():
    n = struct.unpack("<Q", open(get(0, 8, "awq_length.bin"), "rb").read())[0]; assert n < 1 << 20
    h = json.loads(open(get(8, 8 + n, "awq_header.json"), "rb").read()); h.pop("__metadata__", None); return n, h
def parts():
    """the file has the packed numbers first, then two copies of the word table (skipped: it isn't rounded), then the small tensors"""
    n, h = header(); big = [v["data_offsets"] for k, v in h.items() if k in ("lm_head.weight", "model.embed_tokens.weight")]; a, b, e = min(x[0] for x in big), max(x[1] for x in big), max(v["data_offsets"][1] for v in h.values())
    return h, get(8 + n, 8 + n + a, "awq_blocks.bin"), get(8 + n + b, 8 + n + e, "awq_small.bin"), b
def awq(W):
    h, blocks, small, off = parts(); Q = np.memmap(blocks, np.uint8, "r"); S = np.memmap(small, np.uint8, "r"); order = [0, 2, 4, 6, 1, 3, 5, 7]
    def little(k): a, b = h[k]["data_offsets"]; assert h[k]["dtype"] == "F16"; return np.frombuffer(S[a - off:b - off].tobytes(), np.float16).reshape(h[k]["shape"]).astype(np.float32)
    def nibbles(k):
        a, b = h[k]["data_offsets"]; x = np.asarray(Q[a:b]).reshape(h[k]["shape"][0], -1, 4); n = np.stack([x & 15, x >> 4], -1).reshape(x.shape[0], -1, 8); o = np.empty_like(n); o[:, :, order] = n; return o.reshape(x.shape[0], -1).astype(np.float32)
    done = 0
    for k in list(W):
        if k.endswith("proj.weight"):
            p = k[:-7]; q, z, s = nibbles(p + ".qweight"), nibbles(p + ".qzeros"), little(p + ".scales"); g = np.arange(len(q)) // 128; w = torch.from_numpy(((q - z[g]) * s[g]).T.copy()); assert w.shape == W[k].shape; W[k] = w; done += 1
        elif k.endswith(".bias") or "norm" in k: x = torch.from_numpy(little(k)); assert x.shape == W[k].shape; W[k] = x; done += 1
    assert done == sum(k.endswith((".scales", ".bias")) or "norm" in k for k in h); return W

if __name__ == "__main__":
    if sys.argv[1] == "fetch": h, a, b, _ = parts(); print(len(h), "tensors,", os.path.getsize(a) + os.path.getsize(b), "bytes loaded")
    else:
        import lab
        base = "Qwen--Qwen2.5-0.5B-Instruct"; O = lab.load_weights(base, "base")
        for name, f in (("k4", k4), ("awq", awq)):
            W = f(dict(O)); rows = {}
            for k in O:
                if not k.endswith("proj.weight"): continue
                x, y = O[k].double(), W[k].double()
                if name == "awq":           # take out the factors: best factor for every column (what flows in), then for every row
                    for d in (0, 1, 0, 1): y = y * ((x * y).sum(d, keepdim=True) / (y * y).sum(d, keepdim=True).clamp_min(1e-30))
                rows.setdefault(k.split(".")[-2], []).append(float((x - y).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()))
            print(name, "error of the weights, relative, mean over the layers:", {a: round(float(np.mean(b)), 4) for a, b in rows.items()}, "| word table", round(float((O["model.embed_tokens.weight"] - W["model.embed_tokens.weight"]).pow(2).mean().sqrt() / O["model.embed_tokens.weight"].pow(2).mean().sqrt()), 5), flush=True); del W
