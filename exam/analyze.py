"""All numbers of the exam from the files in data/.
  python analyze.py                                             the short tasks (data/)
  python analyze.py --set gsm8k --tasks 1319 --data data_gsm    the run on the chip"""
import argparse, json, math, os, sys, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tasks
from scipy.stats import chi2
ap = argparse.ArgumentParser(); ap.add_argument("--set", default="short"); ap.add_argument("--tasks", type=int, default=100); ap.add_argument("--data", default=os.path.join(HERE, "data")); ap.add_argument("--out", default=""); arg = ap.parse_args(); DATA = arg.data
rng = np.random.default_rng(1222); T = tasks.gsm(os.path.join(HERE, "gsm8k_test.jsonl"), arg.tasks) if arg.set == "gsm8k" else tasks.make(1222, arg.tasks); N = len(T); KIND = np.array([t["kind"] for t in T]); Z95 = 1.96
def J(*n):
    f = os.path.join(DATA, "_".join(n) + ".json"); return json.load(open(f)) if os.path.exists(f) else None
SUM = {}; RES = {}; PAIRS = [("base", "q8"), ("up", "up16"), ("base", "q4"), ("base", "up"), ("base", "q3"), ("base", "b16")]; THIRD = [f"t{i}" for i in range(1, 10)]; LATE = ["t10", "k4", "awq", "s1", "s2"]; PAIRS += [("base", v) for v in THIRD + LATE] if arg.set == "short" else []; OUT = {}   # b16 is beside the marks, t1 to t9 are the third exam

def table(old, new):
    """g and l = ln(new/old) for the stored answers (old) and the new answers, tasks x answers"""
    Wo, Wn, Rno, Ron = J("write", old), J("write", new), J("read", new, old), J("read", old, new)
    if not (Wo and Wn and Rno and Ron): return None
    if any(f"{t},{j}" not in r for r in (Rno, Ron) for t in range(N) for j in (0, 1)): return None          # still being read
    ko = kn = 2
    while all(f"{t},{ko}" in Rno for t in range(N)): ko += 1          # as many stored answers per task as have been read for every task
    a = {n: np.full((N, k), np.nan) for n, k in (("gY", ko), ("lY", ko), ("nY", ko), ("gZ", kn), ("lZ", kn), ("nZ", kn))}
    for t in range(N):
        for j in range(ko):
            k = f"{t},{j}"
            if k in Rno: a["gY"][t, j] = Wo[k]["g"]; a["nY"][t, j] = len(Wo[k]["x"]); a["lY"][t, j] = sum(Rno[k]) - sum(Wo[k]["l"])
        for j in range(kn):
            k = f"{t},{j}"
            if k in Ron: a["gZ"][t, j] = Wn[k]["g"]; a["nZ"][t, j] = len(Wn[k]["x"]); a["lZ"][t, j] = sum(Wn[k]["l"]) - sum(Ron[k])
    for n, x in a.items(): assert not np.isnan(x).any(), (old, new, n, np.isnan(x).sum())
    same = np.array([[Wo[f"{t},{j}"]["x"] == Wn[f"{t},{j}"]["x"] for j in range(kn)] for t in range(N)]); a["same"] = same
    return a

def setmix(gY, lY, gZ, lZ):
    """k old + m new answers of a task: author label replaced by its probability given the unordered set (needs own dice for all)."""
    k, m = gY.shape[1], gZ.shape[1]; g = np.concatenate((gY, gZ), 1); l = np.concatenate((lY, lZ), 1); n = k + m; sub = list(itertools.combinations(range(n), m))
    s = np.stack([l[:, list(c)].sum(1) for c in sub], 1); s -= s.max(1, keepdims=True); w = np.exp(s); w /= w.sum(1, keepdims=True)
    pi = np.zeros_like(l)
    for i, c in enumerate(sub): pi[:, list(c)] += w[:, i:i + 1]
    return (g * (pi / m - (1 - pi) / k)).sum(1)

def streams(a):
    """per method: list of replicate vectors (one number per task), written tokens per task, new grades per task"""
    gY, lY, gZ, lZ = a["gY"], a["lY"], a["gZ"], a["lZ"]; ko = gY.shape[1]; L = np.exp(lY); nZ = a["nZ"].mean(); s = {}
    cross = [(j, i) for i in range(2) for j in range(ko) if j != i]
    s["pairs, own dice"] = ([gZ[:, i] - gY[:, j] for j, i in cross], nZ, 1)
    s["pairs, same dice"] = ([gZ[:, i] - gY[:, i] for i in range(2)], nZ, 1 - a["same"].mean())
    s["reading both ways (pair)"] = ([(gZ[:, i] - gY[:, j]) * np.tanh((lZ[:, i] - lY[:, j]) / 2) for j, i in cross], nZ, 1)
    s["reading only, 2 stored"] = ([.5 * (gY[:, i] - gY[:, j]) * (L[:, i] - L[:, j]) for i, j in itertools.combinations(range(ko), 2)], 0, 0)
    s["reading only, safe form"] = ([.5 * (gY[:, i] * (L[:, i] - 1) + gY[:, j] * (L[:, j] - 1)) for i, j in itertools.combinations(range(ko), 2)], 0, 0)   # never overstates, never below -1
    two = list(itertools.combinations(range(ko), 2)); s["reading only, middle 1/2"] = ([.5 * ((gY[:, i] - .5) * (L[:, i] - 1) + (gY[:, j] - .5) * (L[:, j] - 1)) for i, j in two], 0, 0)          # the only form whose range is known before anything is graded
    def usual(c): g, r = gY[:, c], L[:, c]; u = (g * r).sum() / r.sum(); return ((g - u) * r).mean(1) / r.mean() - g.mean(1) + u
    s["reading only, self-normalized"] = ([usual(list(c)) for c in two], 0, 0)          # sum(g L) / sum(L) - average(g), the usual form in off-policy evaluation; the average over tasks is the estimate, the spread its linearized error
    if ko >= 4:
        s["reading only, 4 stored"] = ([((gY - gY.mean(1, keepdims=True)) * L).sum(1) / (ko - 1)], 0, 0)
        s["reading, 2 stored + 2 new"] = ([setmix(gY[:, 2:4], lY[:, 2:4], gZ, lZ)], 2 * nZ, 2)
        s["reading, 3 stored + 1 new"] = ([setmix(gY[:, [j for j in range(4) if j != i]], lY[:, [j for j in range(4) if j != i]], gZ[:, i:i + 1], lZ[:, i:i + 1]) for i in range(2)], nZ, 1)
    return s

def var_total(rep): return float(np.mean([np.mean(r ** 2) for r in rep]) - np.mean([r.mean() for r in rep]) ** 2)
LATER = ("reading only, middle 1/2", "reading only, self-normalized")          # added later: own random numbers, so that every earlier number stays as it was
def boot(a, num, den, B=400, rng=rng):
    r = []
    for _ in range(B):
        i = rng.integers(0, N, N); r.append(var_total([x[i] for x in num]) / max(1e-12, var_total([x[i] for x in den])))
    return np.percentile(r, [2.5, 97.5])

def bet(D, d, alpha=.05):
    """tasks until 'not worse by more than d' may be said (len+1 = never). D: orders x tasks, values >= -1"""
    R, n = D.shape; cap = 1 / (1 - d); S1 = np.zeros(R); S2 = np.zeros(R); K = np.zeros(R); hit = np.full(R, n + 1)
    for i in range(n):
        n0 = i + 4.0; lam = np.clip(((S1 + 2 * d) / n0) / ((S2 + 5 * d * d) / n0), 0, .9 * cap); x = D[:, i] + d
        K += np.log1p(lam * x); S1 += x; S2 += x * x; hit = np.where((K >= math.log(1 / alpha)) & (hit > n), i + 1, hit)
    return hit

def compact():
    """two small tables"""
    M = ["independent runs", "pairs, own dice", "temperature 0", "temperature 0, draft", "pairs, same dice", "draft", "reading only, 2 stored", "reading only, safe form", "reading only, middle 1/2", "reading only, self-normalized", "reading only, 4 stored", "reading both ways (pair)", "draft + reading"]; C = [c for c in SUM if c.split()[-1] not in THIRD]
    print(f"| 95% range with {N} tasks (points) | " + " | ".join(C) + " |\n|---|" + "---|" * len(C))
    for m in M: print(f"| {m} | " + " | ".join(f"±{100 * Z95 * math.sqrt(SUM[c][m][0] / N):.2f}" if m in SUM[c] else "–" for c in C) + " |")
    print("\n| newly written words (tokens) for ±2 points, at least 150 tasks | " + " | ".join(C) + " |\n|---|" + "---|" * len(C))
    for m in M: print(f"| {m} | " + " | ".join(f"{max(150, SUM[c][m][0] / (.02 / Z95) ** 2) * SUM[c][m][1]:,.0f}" if m in SUM[c] else "–" for c in C) + " |")
    print()

def board():
    """a small leaderboard: versions of one model that read each other's answers (2 answers per task and version)"""
    V = ["base", "q8", "q4", "q3"]; W = {v: J("write", v) for v in V}; R = {(v, o): J("read", v, o) for v in V for o in V if v != o}
    if not all(R.values()) or not all(W.values()): return
    K = len(V); est = {}; plain = {}
    lp = np.zeros((N, 2, K, K)); g = np.zeros((N, 2, K))                       # lp[t, j, author, reader]
    for a, o in enumerate(V):
        for t in range(N):
            for j in range(2):
                k = f"{t},{j}"; g[t, j, a] = W[o][k]["g"]
                for r, v in enumerate(V): lp[t, j, a, r] = sum(W[o][k]["l"]) if v == o else sum(R[(v, o)][k])
    # answers with the same number j share their dice; the weights stay unbiased, because every single answer still comes from its author
    w = np.exp(lp - lp.max(-1, keepdims=True)); w = w / w.sum(-1, keepdims=True)   # share of each reader in the pool at this text
    b = np.array([g[KIND == k].mean() for k in KIND])[:, None, None]                # one middle value per kind of task
    print("=== a leaderboard of 4 versions, 2 answers per task and version")
    sc = ((g - 0)[..., None] * w).sum((1, 2)) / 2; pl = g.mean(1)
    for r, v in enumerate(V): print(f"    {v:5s} plain {100 * pl[:, r].mean():6.2f}   with everybody's answers {100 * sc[:, r].mean():6.2f}")
    for x in range(1, K):
        d0 = pl[:, x] - pl[:, 0]; d1 = (((g - b)[..., None] * w).sum((1, 2)) / 2); d1 = d1[:, x] - d1[:, 0]
        print(f"    {V[x]} minus base: plain {100 * d0.mean():+.2f} +- {100 * Z95 * d0.std(ddof=1) / math.sqrt(N):.2f}, reading each other {100 * d1.mean():+.2f} +- {100 * Z95 * d1.std(ddof=1) / math.sqrt(N):.2f}")
    print()

def fifty(v, l, m=50, runs=4000):
    """how well a few dozen stored answers (one per task) show the spread"""
    rng = np.random.default_rng(5); s = [l[rng.choice(len(l), m, replace=False), 0].std(ddof=1) for _ in range(runs)]; RES.setdefault("fifty", {})[v] = dict(all=float(l.std()), lo=float(np.quantile(s, .05)), mid=float(np.median(s)), hi=float(np.quantile(s, .95)))

def updates():
    """public trainings of the old model, judged from its stored answers alone (the first two of every task); the promised range needs no grades"""
    W = J("write", "base"); out = {}
    for v in ("q8", "q4", "q3"):
        r = J("read", v, "base")
        if arg.set == "short" and W and r and all(f"{t},{j}" in r for t in range(N) for j in (0, 1)): fifty(v, np.array([[sum(r[f"{t},{j}"]) - sum(W[f"{t},{j}"]["l"]) for j in (0, 1)] for t in range(N)]))
    for v in ["up"] + THIRD:
        r = J("read", v, "base")
        if arg.set != "short" or not W or not r or any(f"{t},{j}" not in r for t in range(N) for j in (0, 1)): continue
        g = np.array([[W[f"{t},{j}"]["g"] for j in (0, 1)] for t in range(N)], float); l = np.array([[sum(r[f"{t},{j}"]) - sum(W[f"{t},{j}"]["l"]) for j in (0, 1)] for t in range(N)]); L = np.exp(l); hw = lambda x: float(Z95 * x.std(ddof=1) / math.sqrt(N))
        D = dict(cov=.5 * (g[:, 0] - g[:, 1]) * (L[:, 0] - L[:, 1]), safe=(g * (L - 1)).mean(1), half=((g - .5) * (L - 1)).mean(1), ratio=L.mean(1)); chi = float(((L - 1) ** 2).mean())
        if v == "up" or v in THIRD: fifty(v, l)
        out[v] = dict(spread=float(l.std()), chi2=chi, promised=float(Z95 / 2 * math.sqrt(chi / 2 / N)), kl=float(-l.mean()), **{k: float(x.mean()) for k, x in D.items()}, **{k + "_half": hw(x) for k, x in D.items()})
    if not out: return
    RES["updates"] = out; print("=== public trainings, judged from 2 stored answers per task of the original (points)\n    version  spread of l  chi-square  average ratio     covariance        safe form         middle 1/2        range promised without grades")
    for v, o in sorted(out.items(), key=lambda x: x[1]["spread"]): print(f"    {v:8s} {o['spread']:8.3f} {o['chi2']:12.3f}   {o['ratio']:.3f} +- {o['ratio_half']:.3f} " + " ".join(f"{100 * o[k]:+7.2f} +- {100 * o[k + '_half']:5.2f}" for k in ("cov", "safe", "half")) + f"   {100 * o['promised']:7.2f}")
    print()

def long():
    """how surely can one tell the author after n tokens?"""
    first = True
    for old, new in PAIRS:
        W, R = J("long", old), J("longread", new, old)
        if not W or not R: continue
        if first: print("=== long answers (64 stored answers, up to 384 tokens): share of forks with the same dice word by word against what reading can still use"); first = False
        ks = list(W); ns = [1, 5, 10, 25, 50, 100, 200, 300, 384]; row = []; d2 = np.concatenate([np.array(R[k]) - np.array(W[k]["l"]) for k in ks]); s0 = math.sqrt(np.mean(d2 ** 2)); tv0 = np.mean(np.maximum(0, 1 - np.exp(d2)))
        for n in ns:
            l = np.array([(np.array(R[k][:n]) - np.array(W[k]["l"][:n])).sum() for k in ks]); L = np.exp(l); m = np.array([np.minimum(0, np.array(R[k][:n]) - np.array(W[k]["l"][:n])).sum() for k in ks])
            # tau by the average of tanh^2, not of (L-1)^2/(L+1)/2: texts that only the new version writes are missing in the sample
            bc = np.mean(np.exp(l / 2)); et2 = np.mean(np.tanh(l / 2) ** 2); row.append((n, 1 - np.mean(np.exp(m)), np.mean(np.maximum(0, 1 - L)), et2, 1 - min(1, bc) ** 2, l.std()))
        print(f"  {old} -> {new}: per token spread of l {s0:.3f}, chance to fork {tv0:.4f}; rule 2.5/s0 = {2.5 / s0:.0f} tokens for shared dice, 4/s0^2 = {4 / s0 ** 2:.0f} tokens for reading")
        qs = sorted({k.split(",")[0] for k in ks}); by = {a: [math.tanh(sum(R[k][:ns[-1]]) / 2 - sum(W[k]["l"][:ns[-1]]) / 2) ** 2 for k in ks if k.split(",")[0] == a] for a in qs}; g = np.random.default_rng(5)
        need = np.sort([2 * x - x * x for x in (np.mean(np.concatenate([by[qs[i]] for i in g.integers(0, len(qs), len(qs))])) for _ in range(4000))]); need = [float(need[100]), float(need[3899])]          # share of the tasks of plain pairs at full length: range from drawing the questions again
        RES.setdefault("long", {})[f"{old}-{new}"] = dict(pairs_need=need, questions=len(qs), s0=float(s0), v=float(tv0), kl=float(-d2.mean()), rows=[[float(x) for x in r] for r in row], mean_length=float(np.mean([len(W[k]["x"]) for k in ks])))
        print("    after n tokens  " + " ".join(f"{r[0]:>7d}" for r in row)); print("    forked          " + " ".join(f"{r[1]:7.3f}" for r in row)); print("    E|t| (TV)       " + " ".join(f"{r[2]:7.3f}" for r in row)); print("    E t^2           " + " ".join(f"{r[3]:7.3f}" for r in row)); print("    spread of l     " + " ".join(f"{r[5]:7.3f}" for r in row))
    print()

if __name__ == "__main__":
    zs = []; marks = {}
    for old, new in PAIRS:
        a = table(old, new)
        if a is None: print(f"{old} -> {new}: data missing\n" if new not in THIRD + LATE else "", end=""); continue
        Wn_ = J("write", new); gY, lY, gZ, lZ = a["gY"], a["lY"], a["gZ"], a["lZ"]; ko = gY.shape[1]; s = streams(a); base = s["pairs, own dice"][0]
        L = np.exp(lY); n_ans = L.size; mL = L.mean(1); print(f"=== {old} -> {new}: pass rate {gY.mean():.3f} -> {gZ.mean():.3f}, tokens per answer {a['nY'].mean():.1f} -> {a['nZ'].mean():.1f}, stored answers per task {ko}")
        t2 = np.mean([np.mean(np.tanh((lZ[:, i] - lY[:, j]) / 2) ** 2) for i in range(2) for j in range(ko) if j != i]); tv = .5 * (np.abs(np.tanh(lY / 2)).mean() + np.abs(np.tanh(lZ / 2)).mean())
        print(f"    l: spread {lY.std():.3f}, middle half within +-{np.percentile(np.abs(lY - np.median(lY)), 50):.3f}; mean ratio {L.mean():.4f} +- {mL.std(ddof=1) / math.sqrt(N):.4f}; E|t| (= total variation) {tv:.3f}; same whole answer with the same dice {a['same'].mean():.3f}")
        RES[f"{old}-{new}"] = E = dict(tasks=N, stored=ko, pass_old=float(gY.mean()), pass_new=float(gZ.mean()), tokens_old=float(a["nY"].mean()), tokens_new=float(a["nZ"].mean()), spread=float(lY.std()), mean_ratio=float(L.mean()), mean_ratio_half=float(Z95 * mL.std(ddof=1) / math.sqrt(N)), tv=float(tv), tau=float(.5 * (np.mean(np.tanh(lY / 2) ** 2) + np.mean(np.tanh(lZ / 2) ** 2))), rho=float(t2), kappa=float(.5 * (lZ.mean() - lY.mean())), chi2=float(np.mean((L - 1) ** 2)), same_dice_same_text=float(a["same"].mean()), max_abs_l=float(np.abs(lY).max()), rows={})
        indep = gY.var() + gZ.var(); rows = {}; print(f"    {'method':28s} {'estimate':>9s} {'+-(95%)':>8s} {'variance':>9s} {'vs pairs':>9s} {'(95% range)':>14s} {'new tokens/task':>16s} {'tokens for +-2 points':>22s}")
        rows["independent runs"] = (gZ.mean() - gY.mean(), indep, a["nZ"].mean())
        for m, (rep, tok, gr) in s.items(): rows[m] = (float(np.mean([r.mean() for r in rep])), var_total(rep), tok)
        v0 = rows["pairs, own dice"][1]; SUM[f"{old} -> {new}"] = S = {m: (v, tok) for m, (e, v, tok) in rows.items()}
        for m, (e, v, tok) in rows.items():
            b = boot(a, s[m][0], base, rng=np.random.default_rng(1853) if m in LATER else rng) if m in s and m != "pairs, own dice" else (np.nan, np.nan); need = v / (.02 / Z95) ** 2
            E["rows"][m] = dict(est=e, var=v, tokens=tok, ratio=v / v0, lo=float(b[0]), hi=float(b[1]))
            print(f"    {m:28s} {100 * e:+8.2f}  {100 * Z95 * math.sqrt(v / N):7.2f} {v:9.5f} {v / v0:9.3f} {'' if np.isnan(b[0]) else f'{b[0]:.3f}-{b[1]:.3f}':>14s} {tok:16.1f} {need * tok:22,.0f}   ({need:,.0f} tasks)")
        # marks
        full = np.mean(base, 0); star = np.mean(s["reading both ways (pair)"][0], 0); dd = star - full; z1 = dd.mean() / (dd.std(ddof=1) / math.sqrt(N)); zL = (L.mean() - 1) / (mL.std(ddof=1) / math.sqrt(N))
        ro = rows["reading only, 2 stored"][1] / v0; pr = rows["reading both ways (pair)"][1] / v0; sd = rows["reading both ways (pair)"][1] / rows["pairs, same dice"][1] if rows["pairs, same dice"][1] > 0 else float("nan")          # t3: every answer the same
        print(f"    mark 1: reading minus plain = {100 * dd.mean():+.2f} points, z = {z1:+.2f}; mean ratio z = {zL:+.2f} | mark 2: reading only/pairs {ro:.3f} | mark 3: pair form/same dice {sd:.3f} | mark 5: predicted {t2:.3f}, measured {pr:.3f}, factor {pr / t2:.2f}")
        d2 = np.mean(s["reading only, 2 stored"][0], 0) - full; z2 = d2.mean() / (d2.std(ddof=1) / math.sqrt(N))          # third exam: reading only against plain pairs
        marks[new] = dict(z1=z1, zL=zL, ro=ro, sd=sd, pr=pr, t2=t2, z2=float(z2)); E["marks"] = marks[new]; E["diff"] = float(dd.mean()); E["diff_half"] = float(Z95 * dd.std(ddof=1) / math.sqrt(N))
        # halves
        half = {"pairs, own dice": (gZ[:, 0] - gY[:, 1], None)}; k2 = ko // 2
        if ko >= 4:
            h1 = dict(plain=gZ[:, 0] - gY[:, 2], dice=gZ[:, 0] - gY[:, 0], pair=(gZ[:, 0] - gY[:, 2]) * np.tanh((lZ[:, 0] - lY[:, 2]) / 2), only=.5 * (gY[:, 0] - gY[:, 1]) * (L[:, 0] - L[:, 1]))
            h2 = dict(plain=gZ[:, 1] - gY[:, 3], dice=gZ[:, 1] - gY[:, 1], pair=(gZ[:, 1] - gY[:, 3]) * np.tanh((lZ[:, 1] - lY[:, 3]) / 2), only=.5 * (gY[:, 2] - gY[:, 3]) * (L[:, 2] - L[:, 3]))
            E["halves"] = zz = {m: float((h1[m] - h2[m]).mean() / ((h1[m] - h2[m]).std(ddof=1) / math.sqrt(N))) for m in h1}; zs += [(new, m, z) for m, z in zz.items() if new != "b16" and new not in THIRD + LATE]
            # luck of the dice alone (this set of tasks is the target): variance of half the difference of two separate halves
            print("    this set of tasks only (luck of the dice), one pair per task, +- points: " + ", ".join(f"{m} {100 * Z95 * math.sqrt(np.mean((h1[m] - h2[m]) ** 2) / 2 / N):.2f}" for m in h1))
        own = J("read", new, new)
        if own:   # the same version, once writing and once reading: how much does it disagree with itself?
            dl = np.array([sum(own[k]) - sum(Wn_[k]["l"]) for k in own]); kw = 1 + max(int(k.split(",")[1]) for k in own); ow = np.array([[sum(own[f"{t},{j}"]) - sum(Wn_[f"{t},{j}"]["l"]) for j in range(kw)] for t in range(N)]); og = np.array([[Wn_[f"{t},{j}"]["g"] for j in range(kw)] for t in range(N)], float); os_ = (og * (np.exp(ow) - 1)).mean(1); tk = np.concatenate([np.array(own[k]) - np.array(Wn_[k]["l"]) for k in own])
            E["self"] = dict(spread=float(dl.std()), mean=float(dl.mean()), largest=float(np.abs(dl).max()), token=float(tk.std()), points=float(os_.mean()), points_half=float(Z95 * os_.std(ddof=1) / math.sqrt(N))); print(f"    per token {tk.std():.4f}; read as a change of the pass rate: {100 * os_.mean():+.2f} +- {100 * Z95 * os_.std(ddof=1) / math.sqrt(N):.2f} points"); print(f"    {new} reading its own answers against writing them: spread of l {dl.std():.4f}, mean {dl.mean():+.4f}, largest {np.abs(dl).max():.3f}")
        r1, r0 = L[gY == 1], L[gY == 0]; E["by_grade"] = dict(right=float(r1.mean()), wrong=float(r0.mean()), right_half=float(Z95 * r1.std(ddof=1) / math.sqrt(len(r1))), wrong_half=float(Z95 * r0.std(ddof=1) / math.sqrt(len(r0))), n_right=len(r1), n_wrong=len(r0))
        print(f"    average ratio of right answers {r1.mean():.4f} ({len(r1)}), of wrong ones {r0.mean():.4f} ({len(r0)})")
        # the same question asked of separate halves of the stored answers, and the heaviest single answer: shows when the error bar of reading alone can't be trusted
        hw2 = lambda x: float(Z95 * x.std(ddof=1) / math.sqrt(N)); E["splits"] = []
        for c in range(0, ko - 1, 2):
            g_, L_ = gY[:, c:c + 2], L[:, c:c + 2]; T_ = .5 * (g_[:, 0] - g_[:, 1]) * (L_[:, 0] - L_[:, 1]); A_ = (g_ * (L_ - 1)).mean(1); H_ = ((g_ - .5) * (L_ - 1)).mean(1); E["splits"].append(dict(T=[float(T_.mean()), hw2(T_)], S=[float(A_.mean()), hw2(A_)], half=[float(H_.mean()), hw2(H_)], ratio=[float(L_.mean()), hw2(L_.mean(1))], largest=float(L_.max())))
        E["largest"] = float(L.max()); E["largest_share"] = float(L.max() / L.sum()); E["ess"] = float(L.sum() ** 2 / (L ** 2).sum() / L.size)
        if ko >= 4: print("    halves of the stored answers: " + " | ".join(f"covariance {100 * x['T'][0]:+.2f} +- {100 * x['T'][1]:.2f}, safe form {100 * x['S'][0]:+.2f} +- {100 * x['S'][1]:.2f}, middle 1/2 {100 * x['half'][0]:+.2f} +- {100 * x['half'][1]:.2f}, average ratio {x['ratio'][0]:.3f} +- {x['ratio'][1]:.3f}, largest ratio {x['largest']:.1f}" for x in E["splits"]) + f" | the heaviest answer has {100 * E['largest_share']:.1f}% of all weight")
        # a planted failure (computed, not run): with a chance of eta the new version now does something wrong that the old one never writes, so every stored answer becomes less likely by the factor 1 - eta
        eta = .05; L5 = (1 - eta) * L; S5 = (gY * (L5 - 1)).mean(1); cv = lambda x: ((gY - gY.mean(1, keepdims=True)) * x).sum(1) / (ko - 1); T5 = cv(L5); r5 = L5.mean(1);          # all stored answers
        hw = lambda x: float(Z95 * x.std(ddof=1) / math.sqrt(N))
        E["planted"] = dict(eta=eta, safe=float(S5.mean()), safe_half=hw(S5), cov=float(T5.mean()), cov_half=hw(T5), ratio=float(r5.mean()), ratio_half=hw(r5), safe_before=float((gY * (L - 1)).mean()), safe_before_half=hw((gY * (L - 1)).mean(1)), cov_before=float(cv(L).mean()), cov_before_half=hw(cv(L)), true_extra=float(-eta * (gY * L).mean()), stored=ko)
        x = E["planted"]; print(f"    planted failure in 5% of all answers: safe form {100 * x['safe_before']:+.2f} -> {100 * x['safe']:+.2f} +- {100 * x['safe_half']:.2f}, covariance {100 * x['cov_before']:+.2f} -> {100 * x['cov']:+.2f}, average ratio {x['ratio']:.3f} +- {x['ratio_half']:.3f}")
        # watched test
        for d in (.05 if arg.set == "gsm8k" and N < 1319 else .03,):
            R = 1000; o = np.array([rng.permutation(N) for _ in range(R)]); r = {}
            for m in ("pairs, own dice", "pairs, same dice", "reading both ways (pair)", "reading only, 2 stored", "reading only, safe form"):
                rep = s[m][0]; X = np.stack(rep, 1); pick = rng.integers(0, X.shape[1], (R, N)); D = X[o, pick]
                if X.min() < -1 - 1e-9: continue          # the covariance may fall below -1; then this bet is not allowed
                h = bet(D, d); r[m] = (float((h <= N).mean()), float(np.median(h)))
            print(f"    watched test, 'not worse by more than {100 * d:.0f} points' within {N} tasks: " + "; ".join(f"{m}: {100 * x:.0f}% of the orders" + (f", middle {y:.0f} tasks" if x > .5 else "") for m, (x, y) in r.items())); marks[new]["watch"] = r; marks[new]["d"] = d
        rp = J("replay", old, new)
        if rp:
            ks = sorted(rp, key=lambda s: tuple(map(int, s.split(",")))); Wo = J("write", old); kk = 1 + max(int(k.split(",")[1]) for k in ks); G = np.array([[rp[f"{t},{j}"]["g"] - Wo[f"{t},{j}"]["g"] for j in range(kk)] for t in range(N)], float); tok = np.mean([len(rp[k]["x"]) for k in ks])
            v = var_total([G[:, j] for j in range(kk)]); whole = np.mean([len(rp[k]["x"]) == 0 for k in ks]); cut = np.mean([rp[k]["cut"] / max(1, len(Wo[k]["x"])) for k in ks if len(rp[k]["x"])]) if whole < 1 else 1
            S["draft"] = (v, tok); E["rows"]["draft"] = dict(est=float(G.mean()), var=v, tokens=float(tok), ratio=v / v0, whole=float(whole), cut=float(cut))
            print(f"    stored answer as draft (best dice word by word): estimate {100 * G.mean():+.2f} +- {100 * Z95 * math.sqrt(v / N):.2f}, variance {v:.5f} ({v / v0:.3f} of pairs), {tok:.1f} new tokens per task, {100 * whole:.1f}% survive whole, forks after {100 * cut:.0f}% of the answer, tokens for +-2 points {v / (.02 / Z95) ** 2 * tok:,.0f}")
            F = J("forks", old, new); Rn = J("read", new, old)
            if F:
                D = np.zeros((N, kk)); al = gY.mean(1)
                for t in range(N):
                    for j in range(kk):
                        k = f"{t},{j}"; b = (gY[t].sum() - gY[t, j]) / (ko - 1)          # middle value from the OTHER stored answers of the task
                        lo, ln = np.array(Wo[k]["l"]), np.array(Rn[k]); lp, lq, lm = lo.sum(), ln.sum(), np.minimum(lo, ln).sum()
                        D[t, j] = (gY[t, j] - b) * (math.exp(lq - lp) - 1) / (1 + math.exp(lq - lp) - math.exp(lm - lp))
                        if rp[k]["x"]:
                            lo, ln = np.array(F[k]["lo"]), np.array(F[k]["ln"]); lp, lq, lm = lo.sum(), ln.sum(), np.minimum(lo, ln).sum()
                            D[t, j] += (rp[k]["g"] - b) * (1 - math.exp(lp - lq)) / (1 + math.exp(lp - lq) - math.exp(lm - lq))
                v2 = var_total([D[:, j] for j in range(kk)]); r = []
                for _ in range(400): i = rng.integers(0, N, N); r.append(var_total([D[i, j] for j in range(kk)]) / var_total([x[i] for x in base]))
                S["draft + reading"] = (v2, tok); E["rows"]["draft + reading"] = dict(est=float(D.mean()), var=v2, tokens=float(tok), ratio=v2 / v0, lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)))
                print(f"    draft + reading: estimate {100 * D.mean():+.2f} +- {100 * Z95 * math.sqrt(v2 / N):.2f}, variance {v2:.5f} ({v2 / v0:.3f} of pairs, range {np.percentile(r, 2.5):.3f}-{np.percentile(r, 97.5):.3f}), {tok:.1f} new tokens per task, tokens for +-2 points {v2 / (.02 / Z95) ** 2 * tok:,.0f}")
        g0, g1 = J("greedy", old), J("greedy", new)
        if g0 and g1:
            D = np.array([g1[f"{t},0"]["g"] - g0[f"{t},0"]["g"] for t in range(N)], float); same = np.mean([g1[f"{t},0"]["x"] == g0[f"{t},0"]["x"] for t in range(N)])
            S["temperature 0"] = (D.var(), np.mean([len(g1[f"{t},0"]["x"]) for t in range(N)])); E["rows"]["temperature 0"] = dict(est=float(D.mean()), var=float(D.var()), tokens=float(S["temperature 0"][1]), ratio=float(D.var() / v0), same=float(same), flips=float(np.mean(D != 0)))
            fresh = [len(b) - next((i for i, (x, y) in enumerate(zip(a_, b)) if x != y), min(len(a_), len(b))) for a_, b in ((g0[f"{t},0"]["x"], g1[f"{t},0"]["x"]) for t in range(N))]      # the stored answer as a draft: only what follows the first different token is new
            S["temperature 0, draft"] = (D.var(), np.mean(fresh)); E["rows"]["temperature 0, draft"] = dict(E["rows"]["temperature 0"], tokens=float(np.mean(fresh)))
            print(f"    temperature 0: pass rate {np.mean([g0[f'{t},0']['g'] for t in range(N)]):.3f} -> {np.mean([g1[f'{t},0']['g'] for t in range(N)]):.3f}, change {100 * D.mean():+.2f} +- {100 * Z95 * D.std() / math.sqrt(N):.2f}, variance {D.var():.5f}, answers equal {same:.3f}, grade flips {np.mean(D != 0):.3f}")
        print()
    board(); updates(); long(); compact()
    if zs:
        c = sum(z * z for _, _, z in zs); RES["halves"] = dict(chi2=c, df=len(zs), p=float(chi2.sf(c, len(zs)))); print("mark 7: halves differ as much as they should? chi-square", round(c, 1), "with", len(zs), "degrees, p =", round(float(chi2.sf(c, len(zs))), 3), "(plain, dice and pair form share answers, so the degrees are not all separate)"); print("       z:", ", ".join(f"{n}/{m} {z:+.1f}" for n, m, z in zs))
    try:   # how much has to be read: question and answer, once per stored answer
        from tokenizers import Tokenizer; import lab
        tk = Tokenizer.from_file(os.path.join(lab.MODELS, "Qwen--Qwen2.5-0.5B-Instruct", "tokenizer.json")); RES["prompt_tokens"] = float(np.mean([len(tk.encode(f"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{t['q']}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids) for t in T])); print(f"a question has {RES['prompt_tokens']:.1f} tokens on average, with the chat frame")
    except (ImportError, OSError) as e: print("length of the questions not counted:", e)
    json.dump(RES, open(os.path.join(DATA, "results.json"), "w"), indent=1, default=float)
    json.dump(marks, open(arg.out or os.path.join(DATA, "marks_measured.json"), "w"), indent=1)
