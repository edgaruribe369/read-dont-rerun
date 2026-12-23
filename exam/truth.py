"""Fifth exam: the truth, once. Many answers per task tell the change much more exactly than any single test; then every method is tried many times on separate stored answers. Marks: see MARKS.md.
  python truth.py            reads data_truth/, writes data_truth/truth.json
  python truth.py FOLDER TASKS_PER_KIND      (for the smoke test)"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from few import weight
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data_truth"); Z = 1.96; J = lambda *n: json.load(open(os.path.join(DATA, "_".join(n) + ".json"))) if os.path.exists(os.path.join(DATA, "_".join(n) + ".json")) else None
NEWDICE = [4, 8, 0, 1, 2, 3, 5, 6, 7, 9]          # for try h with the stored answers 4h..4h+3: a new answer with other dice

def arrays(new):
    Wo, Wn, A, B = J("write", "base"), J("write", new), J("read", new, "base"), J("read", "base", new)
    if not (Wo and Wn and A and B): return None
    shape = lambda W: (1 + max(int(k.split(",")[0]) for k in W), 1 + max(int(k.split(",")[1]) for k in W))
    def arr(W, f):
        x = np.full(shape(W), np.nan)
        for key, d in W.items(): t, j = map(int, key.split(",")); x[t, j] = f(key, d)
        assert not np.isnan(x).any(), "answers are missing"; return x
    return arr(Wo, lambda k, d: d["g"]), arr(Wo, lambda k, d: sum(A[k]) - sum(d["l"])), arr(Wn, lambda k, d: d["g"]), arr(Wn, lambda k, d: sum(d["l"]) - sum(B[k]))

def pooled(gY, lY, gZ, lZ):
    """everything in one formula: K stored and M new answers of a task, middle value: average grade of all other answers that don't share their dice. Per task."""
    K, M = gY.shape[1], gZ.shape[1]; m = min(K, M); a, b = gY.sum(1, keepdims=True) + gZ.sum(1, keepdims=True), K + M
    twinY = np.concatenate([gZ[:, :m], np.zeros((len(gY), K - m))], 1); twinZ = np.concatenate([gY[:, :m], np.zeros((len(gY), M - m))], 1); nY, nZ = b - 1 - (np.arange(K) < m), b - 1 - (np.arange(M) < m)
    return ((gY - (a - gY - twinY) / nY) * weight(lY, K, M)).sum(1) + ((gZ - (a - gZ - twinZ) / nZ) * weight(lZ, K, M)).sum(1)

def ends(gY, lY, gz=None, lz=None, has=None, r=0.):
    """per task: low end, high end, best guess; has = which tasks got a new answer"""
    k = gY.shape[1]; w = weight(lY, k, r); s = gY.sum(1, keepdims=True); b = (s - gY) / (k - 1); v = has * weight(lz, k, r) if r else 0.; gz = gz if r else 0.
    return (gY * w).sum(1) + gz * v, ((gY - 1) * w).sum(1) + (gz - 1) * v, ((gY - b) * w).sum(1) + (gz - s[:, 0] / k) * v
avg = lambda x: (float(x.mean()), Z * float(x.std(ddof=1)) / math.sqrt(len(x)))

def summary(tries, truth):
    """tries: list of (low, high, guess) per task"""
    o = []
    for lo, hi, g in tries: a, b, c = avg(lo), avg(hi), avg(g); o.append(dict(lo=a[0] - a[1], hi=b[0] + b[1], guess=c[0], half=c[1], holds=bool(a[0] - a[1] <= truth <= b[0] + b[1]), guess_holds=bool(abs(c[0] - truth) <= c[1])))
    e = np.array([(x["guess"] - truth) for x in o]); st = np.array([x["half"] / Z for x in o])
    return dict(tries=o, n=len(o), holds=sum(x["holds"] for x in o), guess_holds=sum(x["guess_holds"] for x in o), scatter=float(np.sqrt((e ** 2).mean())), stated=float(np.sqrt((st ** 2).mean())), width=float(np.mean([x["hi"] - x["lo"] for x in o])) / 2)

if __name__ == "__main__":
    out = {}
    for new in ("q8", "b16", "up"):
        a = arrays(new)
        if a is None: print(new, "is missing"); continue
        gY, lY, gZ, lZ = a; n, K = gY.shape; M = gZ.shape[1]; d = pooled(*a); truth = float(d.mean())
        # the error of the truth for these tasks (not for others): two halves of the answers
        H = [pooled(gY[:, i::2], lY[:, i::2], gZ[:, i::2], lZ[:, i::2]) for i in (0, 1)]; noise = Z * float((H[0] - H[1]).std(ddof=1)) / 2 / math.sqrt(n)
        plain = (gZ[:, :min(K, M)] - gY[:, :min(K, M)]).mean(1); u = plain - d; E = out[new] = dict(tasks=n, stored=K, new=M, truth=truth, truth_half=noise, spread=float(lY.std()), ratio=float(np.exp(lY).mean()), pass_old=float(gY.mean()), pass_new=float(gZ.mean()), plain=float(plain.mean()), plain_half=Z * float(plain.std(ddof=1)) / math.sqrt(n), z=float(u.mean() / (u.std(ddof=1) / math.sqrt(n))) if u.std() > 0 else 0.)
        E["two"] = summary([ends(gY[:, 2 * h:2 * h + 2], lY[:, 2 * h:2 * h + 2]) for h in range(K // 2)], truth)
        few, single, every, usual = [], [], [], []
        for h in range(min(K // 4, 10)):
            S = slice(4 * h, 4 * h + 4); z = NEWDICE[h] if M > max(NEWDICE) else (h + 1) % M; has = np.zeros(n); has[np.random.default_rng([1222, h]).choice(n, max(1, round(.1 * n)), replace=False)] = 1; g, l = gZ[:, z], lZ[:, z]
            few.append(ends(gY[:, S], lY[:, S], g, l, has, has.mean())); p = (g[:, None] - gY[:, S]) * np.tanh((l[:, None] - lY[:, S]) / 2); single.append(p[:, 0]); every.append(p.mean(1)); usual.append(g - gY[:, S].mean(1))
        E["few"] = summary(few, truth); E["four"] = summary([ends(gY[:, 4 * h:4 * h + 4], lY[:, 4 * h:4 * h + 4]) for h in range(K // 4)], truth)
        for name, X in (("pair", single), ("pair_all", every), ("plain_all", usual)): e = np.array([x.mean() - truth for x in X]); E[name] = dict(scatter=float(np.sqrt((e ** 2).mean())), stated=float(np.sqrt(np.mean([x.var(ddof=1) / n for x in X]))), holds=int(sum(abs(x.mean() - truth) <= avg(x)[1] for x in X)), n=len(X))
        p = lambda x: f"{100 * x:+.2f}"; print(f"{new}: truth {p(truth)} +-{100 * noise:.2f} (same dice, plain: {p(E['plain'])} +-{100 * E['plain_half']:.2f}, z {E['z']:+.1f}); s {E['spread']:.2f}; 2 stored: range holds {E['two']['holds']}/{E['two']['n']}, guess {E['two']['guess_holds']}/{E['two']['n']}, scatter {100 * E['two']['scatter']:.2f} stated {100 * E['two']['stated']:.2f}; 4 stored + 10%: range {E['few']['holds']}/{E['few']['n']}, scatter {100 * E['few']['scatter']:.2f} stated {100 * E['few']['stated']:.2f}; weighed pairs scatter {100 * E['pair']['scatter']:.2f}, with all four {100 * E['pair_all']['scatter']:.2f}; plain with all four {100 * E['plain_all']['scatter']:.2f}")
    if len(out) == 3:
        q, b, u = out["q8"], out["b16"], out["up"]; M = out["marks"] = {"1": dict(counts=[out[v]["two"]["holds"] for v in ("q8", "b16", "up")], met=all(out[v]["two"]["holds"] >= 17 for v in ("q8", "b16", "up"))), "2": dict(counts=[q["two"]["guess_holds"], b["two"]["guess_holds"]], met=min(q["two"]["guess_holds"], b["two"]["guess_holds"]) >= 17),
            "3": dict(factor=q["two"]["scatter"] / q["two"]["stated"], met=.6 <= q["two"]["scatter"] / q["two"]["stated"] <= 1.4), "4": dict(counts=[out[v]["few"]["holds"] for v in ("q8", "b16", "up")], few=u["few"]["scatter"], pair=u["pair"]["scatter"], met=all(out[v]["few"]["holds"] >= 8 for v in ("q8", "b16", "up")) and u["few"]["scatter"] < u["pair"]["scatter"]), "5": dict(z=q["z"], met=abs(q["z"]) <= 3)}; print("marks:", json.dumps(M))
    json.dump(out, open(os.path.join(DATA, "truth.json"), "w"), indent=1)
