"""Fourth exam: a few new answers. One formula for every number of new answers, from the files of the first and the third exam (data/). The sixth exam (two files that people load, two changed prompts) uses the same formula. Marks: see MARKS.md.
  python few.py            writes data/few.json
  python few.py gsm8k 500 data_gsm      the same numbers for the second exam (no marks)"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import tasks
GSM = __name__ == "__main__" and len(sys.argv) > 1; DATA = os.path.join(HERE, sys.argv[3] if GSM else "data"); T = tasks.gsm(os.path.join(HERE, "gsm8k_test.jsonl"), int(sys.argv[2])) if GSM else tasks.make(1222, 100); N = len(T); Z = 1.96
J = lambda *n: json.load(open(os.path.join(DATA, "_".join(n) + ".json"))) if os.path.exists(os.path.join(DATA, "_".join(n) + ".json")) else None
PAIRS = [("base", "q8"), ("up", "up16"), ("base", "b16"), ("base", "up"), ("base", "q4"), ("base", "q3")] + ([] if GSM else [("base", f"t{i}") for i in range(1, 11)] + [("base", v) for v in ("k4", "awq", "s1", "s2")]); SIXTH = ("k4", "awq", "s1", "s2")
CAP = 320 if GSM else 64

def table(old, new):
    """grades (own grader; "stops before the limit?"; right form; no word three times in a row) and l = ln(new/old), tasks x answers, for stored and new answers"""
    Wo, Wn, A, B = J("write", old), J("write", new), J("read", new, old), J("read", old, new)
    if not (Wo and Wn and A and B): return None
    k = 1 + max(j for j in range(9) if all(f"{t},{j}" in A for t in range(N))); m = 1 + max(j for j in range(9) if all(f"{t},{j}" in B for t in range(N)))
    def arr(W, f, n): return np.array([[f(f"{t},{j}", W[f"{t},{j}"]) for j in range(n)] for t in range(N)], float)
    three = lambda x: float(not any(x[i] == x[i + 1] == x[i + 2] for i in range(len(x) - 2)))
    G = {q: (arr(Wo, lambda key, d: f(d), k), arr(Wn, lambda key, d: f(d), m)) for q, f in (("own", lambda d: d["g"]), ("stops", lambda d: float(len(d["x"]) < CAP)), ("no repeats", lambda d: three(d["x"])))}
    return G, arr(Wo, lambda key, d: sum(A[key]) - sum(d["l"]), k), arr(Wn, lambda key, d: sum(d["l"]) - sum(B[key]), m)

def frozen(old, new):
    """temperature 0: the difference of the grades for each question, if both versions have written such answers"""
    a, b = J("greedy", old), J("greedy", new)
    if not (a and b): return None
    three = lambda x: float(not any(x[i] == x[i + 1] == x[i + 2] for i in range(len(x) - 2))); at = lambda d, t: d.get(f"{t},0", d.get(str(t)))
    return {q: np.array([f(at(b, t)) - f(at(a, t)) for t in range(N)], float) for q, f in (("own", lambda d: d["g"]), ("stops", lambda d: float(len(d["x"]) < CAP)), ("no repeats", lambda d: three(d["x"])))}

def weight(l, k, r):
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"): return np.where(l > 0, (1 - np.exp(-l)) / (k * np.exp(-l) + r), np.expm1(l) / (k + r * np.exp(np.minimum(l, 700))))

def one(gY, lY, gZ, lZ, r, z):
    """per task: stored part and new part of low end, high end and best guess; new answer number z shares its dice with stored answer z, which is left out of its middle value"""
    k = gY.shape[1]; w, v = weight(lY, k, r), weight(lZ[:, z], k, r) if r else np.zeros(N); s = gY.sum(1, keepdims=True); b = (s - gY) / (k - 1); bz = (s[:, 0] - gY[:, z]) / (k - 1)
    return dict(low=((gY * w).sum(1), gZ[:, z] * v), high=(((gY - 1) * w).sum(1), (gZ[:, z] - 1) * v), guess=(((gY - b) * w).sum(1), (gZ[:, z] - bz) * v))

def usual(gY, gZ):
    """the usual way at its best: one new answer against the average of all k stored ones, mean and variance per task. The answers here share their dice in pairs; as a real run wouldn't, products are taken over answers with other dice only"""
    k, m = gY.shape[1], gZ.shape[1]; e = float(gZ.mean() - gY.mean()); cr = np.mean([(gZ[:, i] * gY[:, j]).mean() for i in range(m) for j in range(k) if i != j]); yy = np.mean([(gY[:, i] * gY[:, j]).mean() for i in range(k) for j in range(k) if i != j])
    return e, float((gZ ** 2).mean() - 2 * cr + (gY ** 2).mean() / k + (1 - 1 / k) * yy - e * e)

def apart(gY, lY, gZ, lZ, r):
    """variance per task of the low and the high end, with the shared dice taken out in the same way"""
    k, m = gY.shape[1], gZ.shape[1]; w, v = weight(lY, k, r), weight(lZ, k, r); o = {}
    for e, c in (("low", 0), ("high", 1)):
        y, z = (gY - c) * w, (gZ - c) * v; a = y.sum(1); cross = k * np.mean([(y[:, j] * z[:, i]).mean() for i in range(m) for j in range(k) if j != i]); o[e] = float((a ** 2).mean() + 2 * r * cross + r * (z ** 2).mean() - (a.mean() + r * z.mean()) ** 2)
    return o

def stats(parts, r):
    """mean and variance per task, averaged over the random choice of the tasks that get a new answer (exact)"""
    a, b = parts; m = float((a + r * b).mean()); return m, float(((1 - r) * a ** 2 + r * (a + b) ** 2).mean() - m * m)

def planned(gY, lY, r):
    """variance per task of low end, high end and best guess, told from the stored answers alone; the new version's own answers are taken to have the mirrored law of l"""
    k = gY.shape[1]; f = lambda l: weight(l, k, r) * np.tanh(l / 2); v = f(lY) + f(-lY) if r else np.expm1(lY) ** 2 / k; b = (gY.sum(1, keepdims=True) - gY) / (k - 1)
    return dict(low=float((gY * v).mean()), high=float(((1 - gY) * v).mean()), guess=float(((gY - b) ** 2 * v).mean()))

def cuts():
    """mark 7 of the first exam, looked at again: do two separate halves of the answers differ as much as the stated errors say? Its 20 z values share answers, so the chi-square law is only a rough guide.
    All 21 ways to cut the answers into halves with that law, and an exact test (flip the sign of the difference task by task) for the four cuts in which swapping the answers 0 and 1, 2 and 3 swaps the two halves of all methods at once"""
    from scipy.stats import chi2
    X = {c: table(*c) for c in PAIRS[:2] + PAIRS[3:6]}; o = dict(law=[], exact=[]); rng = np.random.default_rng(7); three = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    for a in ((1, 0), (1, 2), (1, 3), (2, 0), (3, 0), (2, 3), (3, 2)):
        for b in three:
            D = []
            for G, lY, lZ in X.values():
                gY, gZ = G["own"]; L = np.exp(lY); p = [gZ[:, i] - gY[:, a[i]] for i in (0, 1)]; w = [p[i] * np.tanh((lZ[:, i] - lY[:, a[i]]) / 2) for i in (0, 1)]
                D += [p[0] - p[1], w[0] - w[1], (gZ[:, 0] - gY[:, 0]) - (gZ[:, 1] - gY[:, 1]), np.subtract(*[.5 * (gY[:, i] - gY[:, j]) * (L[:, i] - L[:, j]) for i, j in b])]
            D = np.stack(D, 1); s2 = (D ** 2).sum(0); stat = lambda S: (S ** 2 / (s2 - S ** 2 / N) * (N - 1) / N).sum(-1); t = float(stat(D.sum(0))); o["law"].append(dict(pairs=a, only=b, chi2=t, p=float(chi2.sf(t, D.shape[1])), planned=a == (2, 3) and b == three[0]))
            if (a, b) in (((2, 3), three[1]), ((3, 2), three[2]), ((1, 0), three[1]), ((1, 0), three[2])): S = stat(rng.choice([-1., 1.], (20000, N)) @ D); o["exact"].append(dict(pairs=a, only=b, p=float((1 + (S >= t - 1e-9).sum()) / 20001), limit=float(np.quantile(S, .95)), limit_law=float(chi2.ppf(.95, D.shape[1]))))
    return o

if __name__ == "__main__":
    out = {}; hw = lambda v: 100 * Z * math.sqrt(v / N); print(f"{N} tasks; half widths of 95% ranges in points; k stored answers, new answers for a share r of the tasks")
    for old, new in PAIRS:
        x = table(old, new)          # grades and l
        if not x: print(old, new, "data missing"); continue
        G, lY, lZ = x; k = lY.shape[1]; E = out[f"{old}-{new}"] = dict(k=k, spread=float(lY.std()), gap=float(1 - np.exp(lY).mean()), heaviest=float(np.exp(lY - lY.max()).sum() ** -1 * lY.size), questions={})
        for q, (gY, gZ) in G.items():
            Q = E["questions"][q] = dict(passed=float(gY.mean()), passed_new=float(gZ.mean()), rows={}); m = gZ.shape[1]; cross = [(j, i) for i in range(m) for j in range(k) if j != i]
            plain = np.stack([gZ[:, i] - gY[:, j] for j, i in cross]); pair = np.stack([(gZ[:, i] - gY[:, j]) * np.tanh((lZ[:, i] - lY[:, j]) / 2) for j, i in cross]); vt = lambda X: float((X ** 2).mean() - X.mean() ** 2)
            e, v = usual(gY, gZ); Q["usual"] = dict(est=e, var=v)
            Q["plain"], Q["pair"] = dict(est=float(plain.mean()), var=vt(plain)), dict(est=float(pair.mean()), var=vt(pair)); full = plain.mean(0)
            # the rivals: one new answer against the average of all stored answers with other dice; the weighed form of that; same dice; temperature 0
            everyone = lambda X: np.stack([np.mean([X[c] for c, (j, i) in enumerate(cross) if i == z], 0) for z in range(m)]); same = np.stack([gZ[:, j] - gY[:, j] for j in range(min(k, m))])
            for name, X in (("plain_all", everyone(plain)), ("pair_all", everyone(pair)), ("dice", same)) + ((("cold", cold[q][None]),) if (cold := frozen(old, new)) else ()): Q[name] = dict(est=float(X.mean()), var=vt(X))
            for r in (0, .1, .25, .5, 1):
                R = Q["rows"][str(r)] = {}; rep = [one(gY, lY, gZ, lZ, r, z) for z in range(m)] if r else [one(gY, lY, gZ, lZ, 0, 0)]; p = planned(gY, lY, r)
                for e in ("low", "high", "guess"):
                    s = [stats(d[e], r) for d in rep]; R[e] = dict(est=float(np.mean([a for a, _ in s])), var=float(np.mean([b for _, b in s])), planned=p[e])
                lo, hi = R["low"], R["high"]; ind = apart(gY, lY, gZ, lZ, r) if r else dict(low=lo["var"], high=hi["var"]); R["range"] = [lo["est"] - Z * math.sqrt(ind["low"] / N), hi["est"] + Z * math.sqrt(ind["high"] / N)]
                # difference to plain pairs with its standard error, averaged over the choice of the tasks
                z = []
                for d in rep: a, b = d["guess"]; u = a + r * b - full; se2 = ((1 - r) * (a - full) ** 2 + r * (a + b - full) ** 2).mean() - u.mean() ** 2; z.append(u.mean() / math.sqrt(max(se2, 1e-30) / N))
                R["z"] = float(np.mean(z)) if se2 > 1e-20 else 0.
                if new in SIXTH and r:          # the marks of the sixth exam count the first new answer only
                    s = {e: stats(rep[0][e], r) for e in ("low", "high")}; i = apart(gY, lY, gZ[:, :1], lZ[:, :1], r); R["first"] = dict(range=[s["low"][0] - Z * math.sqrt(i["low"] / N), s["high"][0] + Z * math.sqrt(i["high"] / N)], low=s["low"][1], high=s["high"][1], z=float(z[0]))
            if q == "own" or new in ("q8", "b16", "up16", "up") + SIXTH:
                print(f"{old:4s}->{new:4s} s {E['spread']:5.2f} k {k} | {q:10s} {100 * Q['passed']:5.1f}% -> {100 * Q['passed_new']:5.1f}% | plain {100 * Q['plain']['est']:+6.2f} +-{hw(Q['plain']['var']):5.2f} | " + ", ".join(f"{n} +-{hw(Q[n]['var']):.2f}" for n in ("usual", "plain_all", "dice", "cold", "pair", "pair_all") if n in Q) + " | " + " | ".join(f"r={r}: {100 * R['range'][0]:+7.2f} to {100 * R['range'][1]:+7.2f}, guess {100 * R['guess']['est']:+6.2f} +-{hw(R['guess']['var']):6.2f}, plan low x{math.sqrt(max(R['low']['planned'], 1e-30) / max(R['low']['var'], 1e-30)):.2f} high x{math.sqrt(max(R['high']['planned'], 1e-30) / max(R['high']['var'], 1e-30)):.2f}" for r, R in Q["rows"].items()))
    if not GSM:      # two things beside the marks
        hw = lambda x: Z * float(np.std(x, ddof=1)) / math.sqrt(N); G, lY, _ = table("base", "q8"); gY = G["own"][0]; eta = .05; out["planted"] = {}
        for name, l in (("before", lY), ("after", lY + math.log(1 - eta))):          # the new version spends 5% of its probability on a failure that the old one never has
            d = one(gY, l, gY, l, 0, 0); L = np.exp(l).mean(1); out["planted"][name] = dict(low=float(d["low"][0].mean()), low_half=hw(d["low"][0]), high=float(d["high"][0].mean()), high_half=hw(d["high"][0]), guess=float(d["guess"][0].mean()), guess_half=hw(d["guess"][0]), ratio=float(L.mean()), ratio_half=hw(L))
        out["planted"]["true"] = -eta * float(gY.mean() + one(gY, lY, gY, lY, 0, 0)["guess"][0].mean())
        W, A = J("write", "b16"), J("read", "b16", "b16")          # the unchanged 16-bit version: what if the OLD numbers are read again instead of noted while writing?
        if W and A:
            ks = [k for k in W if k in A]; m = 1 + max(int(k.split(",")[1]) for k in ks); g = np.array([[W[f"{t},{j}"]["g"] for j in range(m)] for t in range(N)], float); noted = np.array([[sum(W[f"{t},{j}"]["l"]) for j in range(m)] for t in range(N)]); read = np.array([[sum(A[f"{t},{j}"]) for j in range(m)] for t in range(N)])
            for name, l in (("right", read - noted), ("wrong", noted - read)): L = np.exp(l); S = (g * (L - 1)).mean(1); out.setdefault("reread", {})[name] = dict(ratio=float(L.mean()), ratio_half=hw(L.mean(1)), low=float(S.mean()), low_half=hw(S), noise=float(l.std()))
    if not GSM:      # the marks of the fourth exam: fifteen comparisons (t10 came later and doesn't count)
        C = {c: E for c, E in out.items() if "questions" in E and not c.endswith(("t10",) + SIXTH)}; q = lambda c, name="own": C[c]["questions"][name]; sd = lambda x: math.sqrt(x / N); M = {}
        z = {(c, r): q(c)["rows"][r]["z"] for c in C for r in ("0.1", "0.25")}; M["1"] = dict(worst=max(map(abs, z.values())), n=len(C), met=all(abs(x) <= 3 for x in z.values()))
        over = {c: q(c)["rows"]["0"]["range"][0] <= q(c)["plain"]["est"] + Z * sd(q(c)["plain"]["var"]) and q(c)["rows"]["0"]["range"][1] >= q(c)["plain"]["est"] - Z * sd(q(c)["plain"]["var"]) for c in C}; M["2"] = dict(count=sum(over.values()), n=len(C), met=all(over.values()))
        fac = {c: [math.sqrt(q(c)["rows"][r][e]["planned"] / q(c)["rows"][r][e]["var"]) for r in ("0.1", "0.25") for e in ("low", "high")] for c in C}; good = [c for c, x in fac.items() if max(max(x), 1 / min(x)) <= 1.5]; M["3"] = dict(count=len(good), n=len(C), lo=min(map(min, fac.values())), hi=max(map(max, fac.values())), outside=[c for c in C if c not in good], met=len(good) >= 13)
        u = q("base-up"); M["4"] = dict(few=100 * Z * sd(u["rows"]["0.1"]["guess"]["var"]), pairs=100 * Z * sd(u["pair"]["var"]), met=u["rows"]["0.1"]["guess"]["var"] < u["pair"]["var"])
        M["5"] = {v: q(f"base-{v}", "stops")["rows"]["0.1"]["guess"]["var"] / q(f"base-{v}", "stops")["plain"]["var"] for v in ("q8", "b16")}; M["5"]["met"] = max(M["5"]["q8"], M["5"]["b16"]) <= .5
        out["marks"] = M; print("marks:", json.dumps(M)); c = out["cuts"] = cuts(); print("mark 7 of the first exam: p by the chi-square law", [round(x["p"], 3) for x in c["law"]], "| exact", [(round(x["p"], 3), round(x["limit"], 1)) for x in c["exact"]])
        D = {v: out[f"base-{v}"] for v in SIXTH if f"base-{v}" in out}; o = lambda v: D[v]["questions"]["own"]; sd = lambda x: math.sqrt(x / N); rows = lambda v, r: o(v)["rows"][r]
        if len(D) == 4:          # the marks of the sixth exam
            half = lambda v, r: (rows(v, r)["first"]["range"][1] - rows(v, r)["first"]["range"][0]) / 2; usually = lambda v: Z * sd(o(v)["usual"]["var"]); S = {}
            meet = {v: rows(v, "0")["range"][0] <= o(v)["plain"]["est"] + Z * sd(o(v)["plain"]["var"]) and rows(v, "0")["range"][1] >= o(v)["plain"]["est"] - Z * sd(o(v)["plain"]["var"]) for v in D}; z = [rows(v, "0.1")["first"]["z"] for v in D]
            S["1"] = dict(worst=max(map(abs, z)), meet=sum(meet.values()), met=max(map(abs, z)) <= 3 and all(meet.values()))
            fac = {v: [math.sqrt(rows(v, r)[e]["planned"] / rows(v, r)["first"][e]) for r in ("0.1", "0.25") for e in ("low", "high")] for v in D}; good = [v for v, x in fac.items() if max(max(x), 1 / min(x)) <= 1.5]; S["2"] = dict(count=len(good), lo=min(map(min, fac.values())), hi=max(map(max, fac.values())), met=len(good) >= 3)
            S["3"] = dict(k4=D["k4"]["spread"], awq=D["awq"]["spread"], simple=out["base-q4"]["spread"], met=max(D["k4"]["spread"], D["awq"]["spread"]) < out["base-q4"]["spread"] and D["k4"]["spread"] < 2)
            S["4"] = dict(names=[v for v in D if half(v, "0.5") < usually(v)]); S["4"]["met"] = len(S["4"]["names"]) >= 2
            S["5"] = dict(spread=D["s1"]["spread"], half=100 * half("s1", "0.1"), usual=100 * usually("s1"), met=D["s1"]["spread"] < 1 and half("s1", "0.1") < usually("s1")); out["marks6"] = S; print("marks of the sixth exam:", json.dumps(S))
    out["tasks"] = N; json.dump(out, open(os.path.join(DATA, "few.json"), "w"), indent=1)
