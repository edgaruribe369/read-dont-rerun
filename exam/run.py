"""One step of the real test. Every step is saved in data/ and can be repeated or continued.

  python run.py write VERSION [--answers 4]      new answers of a version for all tasks
  python run.py read VERSION OTHER [OTHER ...]   log probabilities VERSION gives to the answers of OTHER
  python run.py replay OLD NEW                   stored answers of OLD as a draft for NEW (maximal coupling word by word)
  python run.py readforks OLD NEW                both versions read the answers that replay had to write new
  python run.py pilot                            old model alone on other tasks
Options: --base, --adapter, --device cpu|mps, --dtype, --tasks N, --cap, --temp, --batch, --budget seconds, --data folder
"""
import argparse, json, os, sys, time, resource
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lab, tasks
from tokenizers import Tokenizer

p = argparse.ArgumentParser(); p.add_argument("what"); p.add_argument("names", nargs="*")
p.add_argument("--base", default="Qwen--Qwen2.5-0.5B-Instruct"); p.add_argument("--adapter", default="ArmedHipster--qwen2.5-0.5b-grpo-gsm8k")
p.add_argument("--device", default=os.environ.get("LAB_DEVICE", "cpu")); p.add_argument("--dtype", default="float32"); p.add_argument("--tasks", type=int, default=100); p.add_argument("--task-seed", type=int, default=1222)
p.add_argument("--cap", type=int, default=64); p.add_argument("--temp", type=float, default=.7); p.add_argument("--batch", type=int, default=128); p.add_argument("--answers", type=int, default=2)
p.add_argument("--set", default="short", help="short = tasks.py, gsm8k = public school math test"); p.add_argument("--dice", type=int, default=7); p.add_argument("--budget", type=float, default=280); p.add_argument("--data", default=os.path.join(HERE, "data")); p.add_argument("--threads", type=int, default=2); p.add_argument("--read-batch", type=int, default=48)
a = p.parse_args(); a.batch = min(a.batch, 64) if a.device == "cpu" else a.batch   # stays under 6 GB
torch.set_num_threads(a.threads); os.makedirs(a.data, exist_ok=True)
tk = Tokenizer.from_file(os.path.join(lab.MODELS, a.base, "tokenizer.json")); stop = lab.stops(a.base)
def chat(q, v="base"): return tk.encode(lab.chat(q, v), add_special_tokens=False).ids
T = tasks.gsm(os.path.join(HERE, "gsm8k_test.jsonl"), a.tasks) if a.set == "gsm8k" else tasks.make(99 if a.what == "pilot" else a.task_seed, 12 if a.what == "pilot" else a.tasks); P = [chat(t["q"]) for t in T]
def prompts(v): return [chat(t["q"], v) for t in T] if v in lab.SYSTEM else P      # two versions have their own system prompt
say = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
def model(v): t = time.time(); m = lab.LM(a.base, v, a.adapter, a.device, getattr(torch, a.dtype)); say(f"{v} loaded in {time.time() - t:.0f} s"); return m
def path(kind, *n): return os.path.join(a.data, "_".join((kind,) + n) + ".json")
def load(f): return json.load(open(f)) if os.path.exists(f) else {}
def save(f, d): json.dump(d, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
def text(toks): return tk.decode([t for t in toks if t not in stop], skip_special_tokens=False)
peak = lambda: say(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB")

if a.what in ("write", "pilot"):
    v = a.names[0] if a.names else "base"; P = prompts(v); f = path(a.what, v); D = load(f); jobs = [(t, j) for j in range(a.answers) for t in range(len(T)) if f"{t},{j}" not in D]
    if jobs:
        m = model(v); t0 = time.time(); jobs.sort(key=lambda x: (len(P[x[0]]), x))
        for z in range(0, len(jobs), a.batch):
            if time.time() - t0 > a.budget: say("time is up, run me again"); break
            o = lab.write(m, P, jobs[z:z + a.batch], a.temp, a.cap, a.dice, stop, a.batch)
            for (t, j), (x, l) in o.items(): D[f"{t},{j}"] = dict(x=x, l=l, g=tasks.grade(T[t], text(x)))
            save(f, D); say(f"{v}: {len(D)}/{len(T) * a.answers} answers, {sum(len(d['x']) for d in D.values()) / max(1e-9, time.time() - t0):.0f} tokens/s")
    by = {}
    for k, d in D.items(): by.setdefault(T[int(k.split(",")[0])]["kind"], []).append((d["g"], len(d["x"])))
    for k, x in by.items(): say(f"{v} {k}: {np.mean([y[0] for y in x]):.2f} right, {np.mean([y[1] for y in x]):.1f} tokens")
    if a.what == "pilot":
        for t in range(0, len(T), 6): print(repr(T[t]["q"]), "->", repr(text(D[f"{t},0"]["x"])), D[f"{t},0"]["g"])
    peak()
elif a.what == "read":
    v = a.names[0]; P = prompts(v); m = None
    for o in a.names[1:]:
        W = load(path("write", o)); f = path("read", v, o); D = load(f); it = [k for k in W if k not in D]
        if not it: continue
        m = m or model(v); t0 = time.time(); had = sum(map(len, D.values()))
        for z in range(0, len(it), 480):
            if time.time() - t0 > a.budget: say("time is up, run me again"); break
            r = lab.read(m, P, [(int(k.split(",")[0]), W[k]["x"]) for k in it[z:z + 480]], a.temp, a.read_batch)
            for k, x in zip(it[z:z + 480], r): D[k] = [round(float(y), 7) for y in x]
            save(f, D)
        say(f"{v} read {o}: {len(D)}/{len(W)} answers, {(sum(map(len, D.values())) - had) / (time.time() - t0):.0f} tokens/s")
    peak()
elif a.what == "replay":
    assert not set(a.names) & set(lab.SYSTEM), "drafts are only made for versions with the same prompt"
    old, new = a.names; W = load(path("write", old)); Q = load(path("read", new, old)); f = path("replay", old, new); D = load(f); rng = np.random.default_rng(5); todo = []
    for k in sorted(W, key=lambda s: tuple(map(int, s.split(",")))):
        t, j = map(int, k.split(",")); u = rng.random(len(W[k]["x"])); lp, lq = np.array(W[k]["l"]), np.array(Q[k])
        if j >= a.answers or k in D: continue
        c = np.nonzero(u >= np.exp(np.minimum(0, lq - lp)))[0]
        if len(c) == 0: D[k] = dict(cut=len(u), x=[], g=W[k]["g"])
        else: todo.append((t, j, int(c[0])))
    say(f"{old}->{new}: {len(D)} stored answers survive whole, {len(todo)} forks")
    if todo:
        mo, mn = model(old), model(new); t0 = time.time(); first = []
        for z in range(0, len(todo), a.batch):        # the forked word: drawn from (q-p)+ at the fork
            bt = todo[z:z + a.batch]; seqs = [P[t] + W[f"{t},{j}"]["x"][:c] for t, j, c in bt]; L = max(map(len, seqs)); B = len(bt); ids = torch.zeros(B, L, dtype=torch.long); ok = torch.zeros(B, L, dtype=torch.bool)
            for b, s in enumerate(seqs): ids[b, L - len(s):] = torch.tensor(s); ok[b, L - len(s):] = True
            pos = (ok.long().cumsum(-1) - 1).clamp(min=0); vis = (lab.tri(L)[None] & ok[:, None]) | lab.eye(L)[None]; ids, pos, vis = ids.to(a.device), pos.to(a.device), vis.to(a.device)
            lo = torch.softmax(mo.logits(mo.forward(ids, pos, mo.new_cache(B, L), 0, vis)[:, -1]) / a.temp, -1); ln = torch.softmax(mn.logits(mn.forward(ids, pos, mn.new_cache(B, L), 0, vis)[:, -1]) / a.temp, -1)
            r = (ln - lo).clamp(min=0).cpu().double(); r /= r.sum(-1, keepdim=True); first += torch.multinomial(r, 1, generator=torch.Generator().manual_seed(z + (10 ** 6 * a.answers if a.answers != 2 else 0)))[:, 0].tolist()
        del mo; go = []
        for (t, j, c), y in zip(todo, first):
            pre = W[f"{t},{j}"]["x"][:c] + [y]
            if y in stop or len(pre) >= a.cap: D[f"{t},{j}"] = dict(cut=c, x=[y], g=tasks.grade(T[t], text(pre)))
            else: go.append((t, j, pre))
        o = lab.write(mn, P, go, a.temp, a.cap, 1000 + a.dice, stop, a.batch)
        for (t, j, pre) in go: x = o[(t, j)][0]; D[f"{t},{j}"] = dict(cut=len(pre) - 1, x=[pre[-1]] + x, g=tasks.grade(T[t], text(pre + x)))
    save(f, D); say(f"replay done: {sum(len(d['x']) for d in D.values())} new tokens instead of {sum(len(W[k]['x']) for k in D)}"); peak()
elif a.what == "readforks":
    old, new = a.names; W = load(path("write", old)); R = load(path("replay", old, new)); f = path("forks", old, new); D = load(f); ks = [k for k in R if R[k]["x"]]; it = [(int(k.split(",")[0]), W[k]["x"][:R[k]["cut"]] + R[k]["x"]) for k in ks]
    for side, v in (("lo", old), ("ln", new)):
        if all(side in D.get(k, {}) for k in ks): continue
        r = lab.read(model(v), P, it, a.temp, 32)
        for k, x in zip(ks, r): D.setdefault(k, {})[side] = [round(float(y), 7) for y in x]
        save(f, D)
    say(f"{len(ks)} forks read by both"); peak()
