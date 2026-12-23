"""Two extra runs beside the marks.
  python extra.py greedy VERSION          every task once at temperature 0 (what most accuracy gates do today)
  python extra.py long write|read VERSION [OTHER]   64 long answers (up to 384 tokens) to see how the border moves with the length
"""
import json, os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lab, tasks
from tokenizers import Tokenizer
torch.set_num_threads(2); BASE = "Qwen--Qwen2.5-0.5B-Instruct"; AD = "ArmedHipster--qwen2.5-0.5b-grpo-gsm8k"; DATA = os.environ.get("EXTRA_DATA", os.path.join(HERE, "data"))
tk = Tokenizer.from_file(os.path.join(lab.MODELS, BASE, "tokenizer.json")); stop = lab.stops(BASE)
def chat(q, v="base"): return tk.encode(lab.chat(q, v), add_special_tokens=False).ids
say = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
def save(f, d): json.dump(d, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
LONG = ["Explain how a sailing ship can move against the wind.", "Write a short story about a baker who loses the only key to the bakery.", "Explain step by step how bread rises.",
        "Describe a day in the life of a lighthouse keeper.", "Explain why the sky is blue and sunsets are red.", "Give detailed advice to somebody who wants to learn to play chess.",
        "Explain how a refrigerator works.", "Write a letter from a grandparent to a grandchild about courage.", "Compare trains and airplanes for travel inside Europe.",
        "Explain how vaccines work to a curious teenager.", "Write a fairy tale about a fox and a clock.", "Explain what inflation is and what it means for a family.",
        "Describe how to plant and care for tomatoes.", "Explain how a computer stores a photo.", "Write a review of an imaginary museum of sounds.", "Explain the rules of basketball to a beginner."]
what = sys.argv[1]
if what == "greedy":
    v = sys.argv[2]; f = os.path.join(DATA, f"greedy_{v}.json")
    if not os.path.exists(f):
        T = tasks.make(1222, int(os.environ.get("EXTRA_TASKS", 100))); P = [chat(t["q"], v) for t in T]; lm = lab.LM(BASE, v, AD, os.environ.get("LAB_DEVICE", "cpu")); lab.draw = lambda lp, keys, top=0: lp.argmax(-1).cpu().numpy()
        o = lab.write(lm, P, [(t, 0) for t in range(len(T))], .7, 64, 1, stop, 100, say)
        D = {f"{t},0": dict(x=x, g=tasks.grade(T[t], tk.decode([y for y in x if y not in stop], skip_special_tokens=False))) for (t, j), (x, l) in o.items()}; save(f, D)
        say(f"greedy {v}: {np.mean([d['g'] for d in D.values()]):.3f} right")
else:
    P = [chat(q) for q in LONG]; mode, v = sys.argv[2:4]
    if mode == "write":
        f = os.path.join(DATA, f"long_{v}.json"); D = json.load(open(f)) if os.path.exists(f) else {}; lm = None
        for j in range(4):
            jobs = [(t, j) for t in range(16) if f"{t},{j}" not in D]
            if not jobs: continue
            lm = lm or lab.LM(BASE, v, AD, os.environ.get("LAB_DEVICE", "cpu")); t0 = time.time(); o = lab.write(lm, P, jobs, .7, 384, 77, stop, 16)
            D.update({f"{t},{j}": dict(x=x, l=l) for (t, j), (x, l) in o.items()}); save(f, D); say(f"long {v}: {len(D)}/64, {sum(len(x) for x, _ in o.values()) / (time.time() - t0):.0f} tokens/s")
            if time.time() - t0 > 100 and j < 3: say("time is up, run me again"); break
    else:
        o = sys.argv[4]; f = os.path.join(DATA, f"longread_{v}_{o}.json")
        if not os.path.exists(f):
            W = json.load(open(os.path.join(DATA, f"long_{o}.json"))); lm = lab.LM(BASE, v, AD, os.environ.get("LAB_DEVICE", "cpu")); K = list(W); t0 = time.time()
            r = lab.read(lm, P, [(int(k.split(",")[0]), W[k]["x"]) for k in K], .7, batch=16); save(f, {k: [round(float(y), 7) for y in x] for k, x in zip(K, r)}); say(f"long: {v} read {o}, {sum(map(len, r)) / (time.time() - t0):.0f} tokens/s")
