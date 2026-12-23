"""Exact checks of the theorems (small cases, every outcome is listed, no sampling except part H).

Words: p = old model, q = new model, both as probabilities of whole answers.
t(y) = (q-p)/(q+p) says how surely a reader can tell who wrote y.
Run: python check_theorems.py
"""
import itertools, math, sys
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(20261222)
bad = 0
def ok(name, cond, info=""):
    global bad
    if not cond:
        bad += 1
    print(("ok   " if cond else "FAIL ") + name + ("  " + info if info else ""), flush=True)

def rand_pq(K, zeros=0.0, eps=None):
    p = rng.dirichlet(np.ones(K) * rng.choice([0.3, 1.0, 3.0]))
    if eps is None:
        q = rng.dirichlet(np.ones(K) * rng.choice([0.3, 1.0, 3.0]))
    else:
        q = p * np.exp(eps * rng.normal(size=K)); q /= q.sum()
    if zeros:
        a, b = rng.random(K) < zeros, rng.random(K) < zeros
        if (~a).sum() and (~b).sum():
            p, q = np.where(a, 0, p), np.where(b, 0, q)
            p, q = p / p.sum(), q / q.sum()
    return p, q

def label_weights(texts, k, m, p, q):
    """P(answer i is one of the m new ones | the unordered answers), exactly m new ones."""
    N = k + m
    w = np.zeros(N); tot = 0.0
    for A in itertools.combinations(range(N), m):
        pr = 1.0
        for i in range(N):
            pr *= q[texts[i]] if i in A else p[texts[i]]
        tot += pr
        for i in A:
            w[i] += pr
    return w / tot

# ---------------------------------------------------------------- A
print("A. Replace the author label by its probability (every grader, every outcome)")
worst_bias = 0.0; worst_ratio = 0.0; cases = 0; formula_err = 0.0; saving_err = 0.0
for trial in range(400):
    K = int(rng.integers(2, 5)); k, m = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 1)][trial % 5]
    p, q = rand_pq(K, zeros=[0, 0, .3][trial % 3])
    outs = [(tx, math.prod(p[a] for a in tx[:k]) * math.prod(q[a] for a in tx[k:])) for tx in itertools.product(range(K), repeat=k + m)]
    outs = [(tx, pr, label_weights(tx, k, m, p, q)) for tx, pr in outs if pr > 0]
    for g in itertools.product([0, 1], repeat=K):
        g = np.array(g, float); delta = float(((q - p) * g).sum())
        e1 = e2 = s1 = s2 = sav = 0.0
        for tx, pr, w in outs:
            gg = g[list(tx)]
            D = gg[k:].mean() - gg[:k].mean()
            Ds = float((gg * (w / m - (1 - w) / k)).sum())
            e1 += pr * D; e2 += pr * Ds; s1 += pr * D * D; s2 += pr * Ds * Ds
            if (k, m) == (1, 1):
                y, z = tx
                num = q[z] * p[y] - p[z] * q[y]; den = q[z] * p[y] + p[z] * q[y]
                formula_err = max(formula_err, abs(Ds - (g[z] - g[y]) * num / den))
                sav += pr * (g[z] - g[y]) ** 2 * (1 - (num / den) ** 2)
        worst_bias = max(worst_bias, abs(e2 - delta), abs(e1 - delta))
        v1, v2 = s1 - delta ** 2, s2 - delta ** 2
        worst_ratio = max(worst_ratio, v2 - v1)
        if (k, m) == (1, 1):
            saving_err = max(saving_err, abs((s1 - s2) - sav))
        cases += 1
ok("unbiased", worst_bias < 1e-12, f"largest error {worst_bias:.1e} in {cases} model/grader cases")
ok("never a larger variance than the usual difference", worst_ratio < 1e-12, f"largest excess {worst_ratio:.1e}")
ok("one old + one new: (g_new-g_old)*tanh((l_new-l_old)/2)", formula_err < 1e-12, f"{formula_err:.1e}")
ok("exact saving = E[(g_new-g_old)^2 (1-tanh^2)]", saving_err < 1e-12, f"{saving_err:.1e}")

# k old + 1 new: softmax form
err = 0
for trial in range(200):
    K = 5; k = int(rng.integers(1, 6)); p, q = rand_pq(K); tx = rng.integers(0, K, k + 1); g = rng.integers(0, 2, K).astype(float)[tx]
    w = label_weights(tuple(tx), k, 1, p, q); l = np.log(q[tx] / p[tx]); sm = np.exp(l - l.max()); sm /= sm.sum()
    D = (g * (w - (1 - w) / k)).sum(); D2 = (k + 1) / k * ((sm * g).sum() - g.mean())
    err = max(err, abs(D - D2), np.abs(sm - w).max())
ok("k old + 1 new: label probability is the softmax of the log ratios", err < 1e-12, f"{err:.1e}")

# ---------------------------------------------------------------- B
print("B. Exact worst case with reading: 1/4 sum (q-p)^2/(n p + m q)")
def min_var_at_half(outcomes_prob, target, K, npts=400):
    """smallest E[T^2] at theta=1/2 over all T unbiased for every theta (least squares).
    outcomes_prob(theta) -> vector of outcome probabilities."""
    pts = rng.random((npts, K)); A = np.array([outcomes_prob(th) for th in pts]); b = np.array([target(th) for th in pts])
    w = outcomes_prob(np.full(K, .5)); keep = w > 1e-15
    A = A[:, keep]; w = w[keep]
    # minimise sum w T^2  s.t. A T = b ; put T = u/sqrt(w)
    B = A / np.sqrt(w); u, res, rank, sv = np.linalg.lstsq(B, b, rcond=1e-10)
    return float(u @ u), float(np.abs(B @ u - b).max())

def out_read(p, q):
    K = len(p)
    def f(th):
        r = []
        for y in range(K):
            for z in range(K):
                for a in (0, 1):
                    for b in (0, 1):
                        r.append(p[y] * q[z] * (th[y] if a else 1 - th[y]) * (th[z] if b else 1 - th[z]))
        return np.array(r)
    return f
e = 0; mx = 0
for trial in range(40):
    K = int(rng.integers(2, 5)); p, q = rand_pq(K)
    V = .25 * ((q - p) ** 2 / (p + q)).sum()
    v, resid = min_var_at_half(out_read(p, q), lambda th: ((q - p) * th).sum(), K)
    e = max(e, abs(v - V) / V)
    t = (q - p) / (q + p)
    for _ in range(300):                       # variance of the pooled estimator for other graders
        th = rng.random(K) ** rng.choice([.1, 1, 10], K)
        ex = ((q - p) * th).sum()
        # E[t^2 (g-1/2)^2] with g coin(theta): (g-1/2)^2 = 1/4 always
        var = .25 * ((p + q) * t ** 2).sum() - ((p * t * (th - .5)).sum()) ** 2 - ((q * t * (th - .5)).sum()) ** 2
        mean = (p * t * (th - .5)).sum() + (q * t * (th - .5)).sum()
        assert abs(mean - ex) < 1e-12
        mx = max(mx, var - V)
ok("smallest variance of ANY unbiased estimator at the coin grader = formula", e < 1e-6, f"largest relative gap {e:.1e} (40 model pairs, least squares over all estimators)")
ok("the pooled estimator never exceeds it for any grader", mx < 1e-12, f"{mx:.1e}")

# ---------------------------------------------------------------- C
print("C. The 0-1-2 law: variance = 1/2 * E|t|^k, k = 0 (own dice), 1 (best shared dice), 2 (reading)")
def coupling_max(p, q):
    mn = np.minimum(p, q); J = np.diag(mn); r = 1 - mn.sum()
    if r > 1e-15:
        J = J + np.outer(np.maximum(p - q, 0), np.maximum(q - p, 0)) / r
    return J
e1 = e2 = e3 = 0; e4 = 0
for trial in range(60):
    K = 6; p, q = rand_pq(K, eps=[None, .3][trial % 2]); M = (p + q) / 2; t = (q - p) / (q + p)
    TV = .5 * np.abs(p - q).sum(); LC = ((q - p) ** 2 / (p + q)).sum()
    e1 = max(e1, abs((M * np.abs(t)).sum() - TV), abs((M * t * t).sum() - LC / 2))
    e4 = max(e4, TV ** 2 - LC / 2, LC / 2 - TV)
    # shared dice, the observer sees: same answer or not, and the two grades
    J = coupling_max(p, q); off = J - np.diag(np.diag(J)); mu = off.sum()
    def f(th, J=J, off=off):
        d = np.diag(J); r = [(d * th).sum(), (d * (1 - th)).sum()]
        for a in (0, 1):
            for b in (0, 1):
                A = th if a else 1 - th; B = th if b else 1 - th
                r.append(A @ off @ B)
        return np.array(r)
    v, resid = min_var_at_half(f, lambda th: ((q - p) * th).sum(), K)
    e2 = max(e2, abs(v - TV / 2) / (TV / 2))
    def f0(th):
        a, b = (p * th).sum(), (q * th).sum()
        return np.array([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b])
    v0, _ = min_var_at_half(f0, lambda th: ((q - p) * th).sum(), K)
    e3 = max(e3, abs(v0 - .5) / .5)
ok("E|t| = total variation, E t^2 = half the triangular distance", e1 < 1e-12, f"{e1:.1e}")
ok("own dice, only pass/fail seen: smallest variance is 1/2", e3 < 1e-6, f"{e3:.1e}")
ok("best shared dice, only pass/fail and 'same answer?' seen: smallest variance is TV/2", e2 < 1e-5, f"{e2:.1e}")
ok("TV^2 <= E t^2 <= TV", e4 < 1e-12, f"{e4:.1e}")

# ---------------------------------------------------------------- D
print("D. Length: answers of T tokens")
def rand_tree(A, T, eps):
    P = {(): 1.0}; Q = {(): 1.0}; tv_t = []; h_t = []; c_t = []; surv = {(): 1.0}
    for s in range(T):
        P2, Q2, S2 = {}, {}, {}
        for pre in P:
            a = rng.dirichlet(np.ones(A) * 2); b = a * np.exp(eps * rng.normal(size=A)); b /= b.sum()
            tv_t.append(.5 * np.abs(a - b).sum()); h_t.append(1 - np.sqrt(a * b).sum()); c_t.append(((a - b) ** 2 / a).sum())
            for x in range(A):
                P2[pre + (x,)] = P[pre] * a[x]; Q2[pre + (x,)] = Q[pre] * b[x]; S2[pre + (x,)] = surv[pre] * min(a[x], b[x])
        P, Q, surv = P2, Q2, S2
    keys = list(P); return np.array([P[k] for k in keys]), np.array([Q[k] for k in keys]), np.array(tv_t), np.array(h_t), np.array(c_t), sum(surv.values())
viol = 0; n = 0
for trial in range(300):
    A = int(rng.integers(2, 4)); T = int(rng.integers(1, 8 if A == 2 else 6)); eps = float(rng.choice([.05, .2, .6, 1.5]))
    p, q, tv, h, c, S = rand_tree(A, T, eps)
    t2 = ((q - p) ** 2 / (p + q)).sum() / 2; BC = np.sqrt(p * q).sum(); TV = .5 * np.abs(p - q).sum(); chi = ((q - p) ** 2 / p).sum()
    tol = 1e-12
    viol = max(viol, 1 - BC - t2 - tol, t2 - (1 - BC ** 2) - tol, (1 - h.max()) ** T - BC - tol, BC - (1 - h.min()) ** T - tol,
               1 - (1 - h.min()) ** T - t2 - tol, t2 - (1 - (1 - h.max()) ** (2 * T)) - tol,
               TV - (1 - S) - tol, chi - ((1 + c.max()) ** T - 1) - tol, (1 - tv.max()) ** T - S - tol, S - (1 - tv.min()) ** T - tol)
    n += 1
ok("1-(1-h_min)^T <= E t^2 <= 1-(1-h_max)^(2T); dice token by token survive with (1-tv)^T; chi2 <= (1+c_max)^T-1", viol <= 0, f"{n} random token trees, largest violation {viol:.1e}")

# ---------------------------------------------------------------- E
print("E. The bill: how many new graded answers next to n stored ones")
def bill(p, q, n, c):
    x = np.abs(q - p); mr = np.maximum(x - c * p, 0) * n / c
    V = (np.where(x <= c * p, np.divide(x ** 2, p, out=np.zeros_like(p), where=p > 0), c * x)).sum() / n
    return V, mr
e = 0
for trial in range(60):
    K = 5; p, q = rand_pq(K, zeros=[0, .25][trial % 2]); n = float(rng.integers(1, 20)); c = float(rng.choice([.1, .3, 1, 3]))
    if np.abs(p - q).sum() < 1e-9: continue
    V, mr = bill(p, q, n, c); m = mr.sum()
    if m < 1e-9: continue
    def obj(z):
        r = np.exp(z - z.max()); r = r / r.sum() * m
        d = n * p + r
        return ((q - p) ** 2 / np.maximum(d, 1e-300)).sum()
    best = min(minimize(obj, rng.normal(size=K), method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-10, fatol=1e-14)).fun for _ in range(4))
    e = max(e, (V - best) / V, 0); 
    assert best > V * (1 - 1e-7)
    assert abs(((q - p) ** 2 / np.where(n * p + mr > 0, n * p + mr, 1)).sum() - V) < 1e-9
ok("water filling beats every other design found by numerical search", e < 1e-7, f"{e:.1e}")

# ---------------------------------------------------------------- F
print("F. Judges: win rate of the new model")
e = 0
for trial in range(100):
    K = 5; p, q = rand_pq(K); H = rng.random((K, K)); H = np.triu(H, 1); H = H + np.tril(1 - H.T, -1); np.fill_diagonal(H, .5)   # H[a,b] = credit of a over b
    W = q @ H @ p; M = (p + q) / 2; t = (q - p) / (q + p); L = q / p
    # from the pool: both answers from the half-half mix
    w1 = .5 + ((M[:, None] * M[None, :]) * (t[:, None] - t[None, :]) * (H - .5)).sum()
    # only from pairs of stored old answers
    w2 = .5 + .5 * ((p[:, None] * p[None, :]) * (L[:, None] - L[None, :]) * (H - .5)).sum()
    e = max(e, abs(W - w1), abs(W - w2))
ok("win rate from pooled pairs and from old-against-old judgments alone", e < 1e-12, f"{e:.1e}")

# ---------------------------------------------------------------- G
print("G. Reading only: change of the pass rate = covariance of grade and ratio")
e = 0; e2 = 0; e3 = 0
for trial in range(200):
    K = int(rng.integers(2, 5)); k = int(rng.integers(2, 5)); p, q = rand_pq(K); L = q / p; g = rng.integers(0, 2, K).astype(float); d = ((q - p) * g).sum()
    ex = 0
    for tx in itertools.product(range(K), repeat=k):
        pr = math.prod(p[a] for a in tx); i = list(tx)
        ex += pr * ((g[i] - g[i].mean()) * (L[i] - L[i].mean())).sum() / (k - 1)
    e = max(e, abs(ex - d))
    p2, q2 = rand_pq(6, zeros=.3); s = p2 > 0; e2 = max(e2, abs((p2[s] * (q2[s] / p2[s])).sum() - (1 - q2[~s].sum())))
    # stop the ratio when the grade is decided: text = (decisive part a, tail b), grade depends on a only
    A, B = 3, 3; pa, qa = rand_pq(A); pb = rng.dirichlet(np.ones(B), A); qb = rng.dirichlet(np.ones(B), A); ga = rng.integers(0, 2, A).astype(float)
    P = (pa[:, None] * pb).ravel(); Q = (qa[:, None] * qb).ravel(); G = np.repeat(ga, B); La = qa / pa
    full = (P * ((G - .5) * (Q / P - 1)) ** 2).sum(); short = (pa * ((ga - .5) * (La - 1)) ** 2).sum()
    e3 = max(e3, short - full, abs((P * G * (Q / P - 1)).sum() - (pa * ga * (La - 1)).sum()))
e4 = 0; e5 = 0
for trial in range(400):   # texts the old version never writes: g(L-1) can only understate, the covariance overstates by at most the blind mass
    K = 6; p, q = rand_pq(K, zeros=.3); s = p > 0; g = rng.integers(0, 2, K).astype(float); d = ((q - p) * g).sum(); blind = q[~s].sum(); L = np.where(s, q / np.where(s, p, 1), 0)
    safe = (p * g * (L - 1)).sum(); cov = (p * g * L).sum() - (p * g).sum() * (p * L).sum()
    e4 = max(e4, abs(safe - (d - (q * g)[~s].sum())), safe - d); e5 = max(e5, cov - d - blind)
ok("safe form g(L-1): mean = change minus passes among texts the old version never writes; covariance too high by at most the blind mass", e4 < 1e-12 and e5 < 1e-12, f"{e4:.1e}, {e5:.1e}")
keep = rng.bit_generator.state; e10 = 0          # one formula, three middle values (own place in the random numbers, so the parts below stay as they were)
for trial in range(300):
    K = int(rng.integers(2, 6)); k = int(rng.integers(1, 5)); p, q = rand_pq(K); L = q / p; g = rng.integers(0, 2, K).astype(float); d = ((q - p) * g).sum(); chi = (p * (L - 1) ** 2).sum(); m = v = 0.
    for tx in itertools.product(range(K), repeat=k):
        pr = math.prod(p[a] for a in tx); i = list(tx); x = ((g[i] - .5) * (L[i] - 1)).mean(); m += pr * x; v += pr * x * x
        if k > 1: b = (g[i].sum() - g[i]) / (k - 1); e10 = max(e10, abs(((g[i] - b) * (L[i] - 1)).mean() - ((g[i] - g[i].mean()) * L[i]).sum() / (k - 1)) / max(1, L.max()))
    e10 = max(e10, abs(m - d), abs(v - m * m - (chi / 4 - d * d) / k) / max(1, chi))
ok("middle value 1/2: variance = (chi2/4 - change^2)/k for every grader; middle value from the other answers = the sample covariance", e10 < 1e-11, f"{e10:.1e}"); rng.bit_generator.state = keep
e6 = e7 = e8 = 0; low = 9.
for trial in range(60):   # second moments, averaged over all graders
    K = 4; k = 2 + trial % 3; p, q = rand_pq(K); L = q / p; chi = (p * (L - 1) ** 2).sum()
    if chi < 1e-9: continue
    gs = np.array(list(itertools.product((0., 1.), repeat=K))); mT = mS = rep = far = 0.
    for tx in itertools.product(range(K), repeat=k):
        pr = math.prod(p[a] for a in tx); i = list(tx); gg = gs[:, i]; Lb = L[i] - L[i].mean()
        mT += pr * (((gg * Lb).sum(1) / (k - 1)) ** 2).mean(); mS += pr * ((gg * (L[i] - 1)).mean(1) ** 2).mean(); rep += pr * (tx[0] == tx[1]) * Lb[0] ** 2
    big = max(1, chi)      # chi2 can be in the thousands, so the errors are measured relative to it
    e6 = max(e6, abs(mS - chi / (2 * k) - (k - 1) / (4 * k) * ((q - p) ** 2).sum()) / big); e7 = max(e7, abs(mT - chi / (4 * (k - 1)) - k / (4 * (k - 1)) * rep) / big); low = min(low, mT / (chi / (4 * k)), mS / (chi / (4 * k)))
    if k == 2: e8 = max(e8, abs(mT - chi / 4) / big)
ok("average second moments: covariance chi2/(4(k-1)) + repeats, exactly chi2/4 for k = 2; safe form chi2/(2k) + (k-1)/(4k) sum (q-p)^2", max(e6, e7, e8) < 1e-12, f"{e6:.1e}, {e7:.1e}, {e8:.1e}")
ok("neither falls below chi2/(4k), the floor for k stored answers", low >= 1 - 1e-12, f"smallest ratio {low:.3f}")
e9 = -9.
for trial in range(300):   # and for every single grader
    K = 4; k = 2 + trial % 3; p, q = rand_pq(K); L = q / p; chi = (p * (L - 1) ** 2).sum(); g = rng.integers(0, 2, K).astype(float); d = ((q - p) * g).sum(); vT = vS = 0.
    if chi < 1e-9: continue
    for tx in itertools.product(range(K), repeat=k):
        pr = math.prod(p[a] for a in tx); i = list(tx); vS += pr * (g[i] * (L[i] - 1)).mean() ** 2; vT += pr * (((g[i] - g[i].mean()) * L[i]).sum() / (k - 1)) ** 2
    e9 = max(e9, (vS - d * d) / (chi / k) - 1, (vT - d * d) / (chi / k) - 1)
ok("for every grader and k = 2, 3, 4: variance of the covariance and of the safe form <= chi2/k", e9 <= 1e-12, f"largest value of variance / (chi2/k) {1 + e9:.3f}")
ok("sample covariance of k stored answers is unbiased", e < 1e-12, f"{e:.1e}")
ok("mean of the ratio = 1 - (mass the old model can never write)", e2 < 1e-12, f"{e2:.1e}")
ok("ratio stopped at the deciding token: same mean, never more variance", e3 < 1e-12, f"{e3:.1e}")

# ---------------------------------------------------------------- I
print("I. K versions that read each other's answers")
e = 0; e2 = 0
for trial in range(40):
    K = 3; J = 3; Q = np.array([rng.dirichlet(np.ones(K)) for _ in range(J)]); n = np.array([1, 1, 1.0]); pool = n @ Q
    g = rng.integers(0, 2, K).astype(float); c = rng.normal(size=J)
    est = sum(n[j] * Q[j] * ((c @ Q) / pool) @ g for j in range(J)) if False else ((n[:, None] * Q) * ((c @ Q) / pool) * g).sum()
    e = max(e, abs(est - c @ Q @ g))
    # Cramer-Rao at the coin grader for the contrast c: sum (cQ)^2 / (4 pool)
    V = ((c @ Q) ** 2 / pool).sum() / 4
    def f(th):
        r = []
        for tx in itertools.product(range(K), repeat=J):
            pr = math.prod(Q[j][tx[j]] for j in range(J))
            for gr in itertools.product((0, 1), repeat=J):
                r.append(pr * math.prod(th[tx[j]] if gr[j] else 1 - th[tx[j]] for j in range(J)))
        return np.array(r)
    v, _ = min_var_at_half(f, lambda th: (c @ Q) @ (th - .5), K, npts=300); e2 = max(e2, abs(v - V) / V)
ok("each score uses all answers, unbiased", e < 1e-12, f"{e:.1e}")
ok("and no unbiased method has a smaller worst case (contrasts)", e2 < 1e-6, f"{e2:.1e}")

# ---------------------------------------------------------------- K
print("K. The survey bound: whatever the way of looking, average variance over all graders >= 1/4 sum (q-p)^2/nu(y), nu = chance to look at y")
e = 0; e2 = 0
for trial in range(60):
    K = int(rng.integers(2, 5)); p, q = rand_pq(K); subs = [s for r in range(1, K + 1) for s in itertools.combinations(range(K), r)]
    P = rng.dirichlet(np.ones(len(subs)) * .7); nu = np.array([sum(P[i] for i, s in enumerate(subs) if y in s) for y in range(K)])
    if nu.min() < 1e-6: continue
    # unknown: T(S, pass/fail pattern on S). least average second moment over all 2^K graders, unbiased for each of them
    col = {}; w = []
    for i, s in enumerate(subs):
        for pat in itertools.product((0, 1), repeat=len(s)): col[(i, pat)] = len(w); w.append(P[i] / 2 ** len(s))
    w = np.array(w); A = np.zeros((2 ** K, len(w))); b = np.zeros(2 ** K)
    for r, g in enumerate(itertools.product((0, 1), repeat=K)):
        for i, s in enumerate(subs): A[r, col[(i, tuple(g[y] for y in s))]] += P[i]
        b[r] = ((q - p) * np.array(g)).sum()
    B = A / np.sqrt(w); u = np.linalg.lstsq(B, b, rcond=1e-12)[0]; assert np.abs(B @ u - b).max() < 1e-8
    V = .25 * ((q - p) ** 2 / nu).sum(); e = max(e, abs(u @ u - V) / V)
    for g in itertools.product((0, 1), repeat=K):
        g = np.array(g); est = sum(P[i] * sum((g[y] - .5) * (q - p)[y] / nu[y] for y in s) for i, s in enumerate(subs)); e2 = max(e2, abs(est - ((q - p) * g).sum()))
ok("smallest average second moment of all unbiased methods = formula, weights (q-p)/nu reach it", e < 1e-6 and e2 < 1e-12, f"{e:.1e}, bias {e2:.1e} (random ways of looking at up to 4 texts, all pass/fail graders)")

# ---------------------------------------------------------------- L
print("L. Stored answer as a draft, checked word by word, then READ: nu = p + q - m, m = product of min(p_t, q_t)")
def tree(A, T, eps):
    texts = list(itertools.product(range(A), repeat=T)); cp, cq = {}, {}
    for t in range(T):
        for h in itertools.product(range(A), repeat=t):
            a = rng.dirichlet(np.ones(A) * 2); b = a * np.exp(eps * rng.normal(size=A)); cp[h], cq[h] = a, b / b.sum()
    return texts, cp, cq
bias = marg = viol = 0; worst = [0, 0]
for trial in range(120):
    A, T = [(2, 3), (3, 2), (2, 4), (4, 2)][trial % 4]; texts, cp, cq = tree(A, T, float(rng.choice([.1, .4, 1, 2.5]))); n = len(texts)
    p = np.array([math.prod(cp[y[:t]][y[t]] for t in range(T)) for y in texts]); q = np.array([math.prod(cq[y[:t]][y[t]] for t in range(T)) for y in texts]); m = np.array([math.prod(min(cp[y[:t]][y[t]], cq[y[:t]][y[t]]) for t in range(T)) for y in texts])
    Jt = np.diag(m).astype(float)
    for i, y in enumerate(texts):
        for j, z in enumerate(texts):
            if i == j: continue
            t = next(k for k in range(T) if y[k] != z[k]); h = y[:t]; a, b = cp[h], cq[h]; tv = np.maximum(b - a, 0).sum()
            f = max(a[y[t]] - b[y[t]], 0) * max(b[z[t]] - a[z[t]], 0) / tv if tv > 1e-15 else 0
            Jt[i, j] = math.prod(min(cp[y[:k]][y[k]], cq[y[:k]][y[k]]) for k in range(t)) * f * math.prod(cp[y[:k]][y[k]] for k in range(t + 1, T)) * math.prod(cq[z[:k]][z[k]] for k in range(t + 1, T))
    marg = max(marg, np.abs(Jt.sum(1) - p).max(), np.abs(Jt.sum(0) - q).max())
    w = (q - p) / (p + q - m); V = .25 * ((q - p) ** 2 / (p + q - m)).sum(); TV = .5 * np.abs(p - q).sum(); fl = .25 * ((q - p) ** 2 / (p + q)).sum(); S = m.sum()
    G = rng.integers(0, 2, (200, n)) - .5; off = Jt - np.diag(np.diag(Jt)); a_ = (G * w); est = a_ @ np.diag(Jt) + a_ @ off.sum(1) + a_ @ off.sum(0); bias = max(bias, np.abs(est - G @ (q - p)).max())
    # average second moment over all graders (grades of different texts are independent fair coins)
    sm = .25 * ((np.diag(Jt) + off.sum(1) + off.sum(0)) * w ** 2).sum(); viol = max(viol, abs(sm - V), V - 2 * fl - 1e-12, V - TV / 2 - 1e-12, fl - V - 1e-12, V - (1 - S) / 2 - 1e-12)
    worst = [max(worst[0], V / fl), max(worst[1], V / (TV / 2))]
ok("the draft gives exact answers of the new model", marg < 1e-12, f"{marg:.1e}")
ok("reading weights (q-p)/(p+q-m) on the texts that exist are unbiased for every grader", bias < 1e-12, f"{bias:.1e}")
ok("floor <= V <= 2 x floor, V <= TV/2, V <= (share of forks)/2", viol <= 1e-12, f"largest ratios seen: {worst[0]:.2f} x floor, {worst[1]:.2f} x best shared dice")

# ---------------------------------------------------------------- M
print("M. The variance per task of the pair form is at most the KL divergence of one whole answer, and at most twice the floor")
viol = -1; tight = []; viol2 = viol3 = -1; chain = 0
for trial in range(3000):
    K = int(rng.integers(2, 9)); p, q = rand_pq(K, eps=[None, .02, .2, 1.][trial % 4]); l = np.log(q / p); J = ((q - p) * l).sum(); Kb = J / 2; M = (p + q) / 2; t = np.tanh(l / 2)
    R = (np.outer(p, q) * np.tanh((l[None, :] - l[:, None]) / 2) ** 2).sum(); viol = max(viol, R - Kb); viol2 = max(viol2, (M * t * t).sum() - Kb / 2); e_ = (M * t * t).sum(); viol3 = max(viol3, R - (2 * e_ - e_ ** 2), e_ - R)
    if trial % 4 == 1: tight.append(R / Kb)
for trial in range(100):
    texts, cp, cq = tree(2, 4, .5); p = np.array([math.prod(cp[y[:t]][y[t]] for t in range(4)) for y in texts]); q = np.array([math.prod(cq[y[:t]][y[t]] for t in range(4)) for y in texts])
    chain = max(chain, abs((p * np.log(p / q)).sum() - sum(pp * sum((cp[y[:t]] * np.log(cp[y[:t]] / cq[y[:t]])).sum() for t in range(4)) for y, pp in zip(texts, p))))
ok("pair form: E tanh^2 <= K, own middle value: E t^2 <= K/2, K = mean of KL(old||new) and KL(new||old)", viol <= 1e-12 and viol2 <= 1e-12, f"3000 random pairs; for tiny changes the ratio is {np.mean(tight):.3f} (so the bound is sharp)")
ok("floor <= pair form <= 2 x floor: e <= R <= 2e - e^2, e = E t^2", viol3 <= 1e-12, f"largest violation {viol3:.1e}")
ok("KL of a whole answer = sum of the KL of its words", chain < 1e-12, f"{chain:.1e}")

# ---------------------------------------------------------------- N
print("N. The survey bound also holds when the next look depends on the grades seen so far")
low = 9; cnt = 0; gain = []
for trial in range(150):
    K = 3; p, q = rand_pq(K); hist = []                                   # (texts and grades in order, probability of the choices)
    def walk(h, pr):
        seen = [y for y, _ in h]; free = [y for y in range(K) if y not in seen]; w = rng.dirichlet(np.ones(len(free) + 1) * .8) if h else np.append(rng.dirichlet(np.ones(K)), 0)
        if w[-1] > 0 or not free: hist.append((h, pr * w[-1]))
        for y, x in zip(free, w):
            for a in (0, 1): walk(h + [(y, a)], pr * x)
    walk([], 1.0); hist = [(h, pr) for h, pr in hist if pr > 0]; G = list(itertools.product((0, 1), repeat=K)); A = np.zeros((len(G), len(hist))); b = np.zeros(len(G))
    for i, g in enumerate(G):
        b[i] = ((q - p) * np.array(g)).sum()
        for j, (h, pr) in enumerate(hist): A[i, j] = pr if all(g[y] == a for y, a in h) else 0
    w = A.mean(0); nu = np.array([sum(x for (h, _), x in zip(hist, w) if y in [z for z, _ in h]) for y in range(K)]); B = A / np.sqrt(w); u = np.linalg.lstsq(B, b, rcond=1e-12)[0]
    if np.abs(B @ u - b).max() > 1e-8: continue                            # no method is right for every grader here
    V = .25 * ((q - p) ** 2 / nu).sum(); low = min(low, (u @ u) / V); cnt += 1; gain.append((u @ u) / V)
ok("average second moment of the best method >= 1/4 sum (q-p)^2/nu, nu averaged over graders", low > 1 - 1e-9, f"{cnt} random plans that depend on grades; smallest ratio {low:.6f}, middle {np.median(gain):.3f}")

# ---------------------------------------------------------------- O
print("O. Any shared dice, only grades and 'same text?' seen: average second moment >= P(different)/2")
e = 0; cnt = 0
for trial in range(60):
    K = 5; p, q = rand_pq(K); J0 = coupling_max(p, q); a = rng.random(); J = a * J0 + (1 - a) * np.outer(p, q); d = np.diag(J); off = J - np.diag(d); mu = off.sum()
    if np.linalg.matrix_rank(np.stack([d, off.sum(1), off.sum(0)]), tol=1e-6) < 3: continue
    G = list(itertools.product((0, 1), repeat=K)); A = np.zeros((len(G), 6)); b = np.zeros(len(G))
    for i, g in enumerate(G):
        g = np.array(g, float); b[i] = ((q - p) * g).sum(); A[i] = [(d * g).sum(), (d * (1 - g)).sum(), g @ off @ g, g @ off @ (1 - g), (1 - g) @ off @ g, (1 - g) @ off @ (1 - g)]
    w = A.mean(0); B = A / np.sqrt(w); u = np.linalg.lstsq(B, b, rcond=1e-12)[0]; assert np.abs(B @ u - b).max() < 1e-8; e = max(e, abs(u @ u - mu / 2) / mu); cnt += 1; assert mu / 2 >= .25 * np.abs(p - q).sum() - 1e-12
ok("smallest average second moment = P(different)/2, never below TV/2", e < 1e-8, f"{cnt} couplings, largest relative gap {e:.1e}")

# ---------------------------------------------------------------- P
print("P. One formula, one dial: weights (q-p)/(k p + r q), k stored answers, one new answer with probability r; also with texts that only one version writes")
own = np.random.default_rng(12); e = [0., 0., 0.]; over = -9.; mid = -9.; cnt = 0          # own random numbers, so that the other parts keep theirs
for trial in range(1500):
    K, k, r = int(own.integers(2, 5)), int(own.integers(1, 4)), float(own.choice([.05, .1, .25, .5, 1.])); p, q = own.dirichlet(np.ones(K) * own.choice([.2, 1, 5])), own.dirichlet(np.ones(K) * own.choice([.2, 1, 5]))
    if own.random() < .6:
        a, b = own.random(K) < .7, own.random(K) < .7
        if (p * a).sum() > 0 and (q * b).sum() > 0: p, q = p * a / (p * a).sum(), q * b / (q * b).sum()
    g = own.integers(0, 2, K).astype(float); d = ((q - p) * g).sum(); nu = k * p + r * q; w = np.where(nu > 0, (q - p) / np.where(nu > 0, nu, 1), 0); V = .25 * ((q - p) ** 2 / np.where(nu > 0, nu, 1)).sum()
    m = {b: 0. for b in (0, .3, .5, 1)}; second = guess = 0.; inhand = np.zeros(K); all_graders = 0.; small = K <= 3 and k <= 2
    for ys in itertools.product(range(K), repeat=k):
        for z in [None, *range(K)]:
            pr = np.prod(p[list(ys)]) * ((1 - r) if z is None else r * q[z])
            if pr == 0: continue
            hand = [*ys] + ([] if z is None else [z])
            for b in m: m[b] += pr * sum((g[y] - b) * w[y] for y in hand)
            second += pr * sum((g[y] - .5) * w[y] for y in hand) ** 2
            if k > 1: t = g[list(ys)].sum(); guess += pr * (sum((g[y] - (t - g[y]) / (k - 1)) * w[y] for y in ys) + (0 if z is None else (g[z] - t / k) * w[z]))
            if small:
                inhand[list(set(hand))] += pr
                for h in itertools.product((-.5, .5), repeat=K): all_graders += pr * sum(h[y] * w[y] for y in hand) ** 2 / 2 ** K
    e[0] = max(e[0], *(abs(x - d) for x in m.values()), abs(guess - d) if k > 1 else 0); over = max(over, second - d * d - V)
    a = p > 0; L = np.where(a, q / np.where(a, p, 1), 0); lo, hi = (p * g * (L - 1)).sum(), (p * (g - 1) * (L - 1)).sum()          # reading alone
    e[1] = max(e[1], abs(lo - (d - (q * g)[~a].sum())), abs(hi - (d + (q * (1 - g))[~a].sum())), abs(hi - lo - (1 - (p * L).sum())))
    if small: h = inhand > 0; floor = .25 * ((q - p)[h] ** 2 / inhand[h]).sum(); mid = max(mid, floor - all_graders, V - floor); cnt += 1
ok("r > 0: right on average for every middle value and every grader, new texts included", e[0] < 1e-12, f"largest error {e[0]:.1e}")
ok("r = 0: low end = truth - new texts that pass, high end = truth + new texts that fail, distance = 1 - average ratio", e[1] < 1e-12, f"largest error {e[1]:.1e}")
ok("variance of the middle form <= 1/4 sum (q-p)^2/(k p + r q) for every grader", over < 1e-12, f"largest excess {over:.1e}")
ok("averaged over graders: middle form >= floor of Theorem 2 >= that sum", mid < 1e-12, f"{cnt} examples with all graders")

# ---------------------------------------------------------------- J  counterexamples: where the claims must NOT be made
print("J. Hunting for counterexamples (where the claims must not be made)")
worst_pool = (0, None); worst_dice = (0, None); wins = 0; tot = 0
for trial in range(4000):
    K = int(rng.integers(3, 7)); p, q = rand_pq(K, eps=[None, .3, 1.][trial % 3]); g = rng.integers(0, 2, K).astype(float)
    if g.min() == g.max(): continue
    d = ((q - p) * g).sum(); T = np.tanh((np.log(q / p)[None, :] - np.log(q / p)[:, None]) / 2); PQ = np.outer(p, q); dg = (g[None, :] - g[:, None])
    v_pair = (PQ * (dg * T) ** 2).sum() - d * d; v_plain = (PQ * dg ** 2).sum() - d * d
    J_ = coupling_max(p, q); v_dice = (J_ * dg ** 2).sum() - d * d
    t = (q - p) / (q + p); v_pool = ((p + q) * (t * (g - .5)) ** 2).sum() - ((p * t * (g - .5)).sum()) ** 2 - ((q * t * (g - .5)).sum()) ** 2
    if v_plain > 1e-9 and v_pool / v_plain > worst_pool[0]: worst_pool = (v_pool / v_plain, (p.round(3), q.round(3), g))
    if v_dice > 1e-6:
        tot += 1; wins += v_pair < v_dice
        if v_pair / v_dice > worst_dice[0]: worst_dice = (v_pair / v_dice, (p.round(3), q.round(3), g))
print(f"     pooled with the fixed middle 1/2 against the usual difference: worst case found {worst_pool[0]:.1f} times MORE variance -> it needs a fair middle value; the pair form is safe")
print(f"     pair form against the best shared dice: smaller variance in {100*wins/tot:.0f}% of {tot} random cases, but up to {worst_dice[0]:.0f} times larger in the worst one found")
print("     (that happens when the change only moves words that never touch the grade)")
NUM = dict(tot=tot, win=wins / tot, worst=float(worst_dice[0]), pool=float(worst_pool[0]))

# ---------------------------------------------------------------- H
print("H. The test that may be watched: how often does it wrongly say 'not worse by more than d'?  (true change = -d exactly)")
def run_test(D, d, alpha=.05, lo=-1.0):
    """D: runs x tasks. Bets lambda in [0, cap], cap=1/(-(lo)-d) keeps the money positive. Returns share of runs that ever reach 1/alpha, and stopping times."""
    R, N = D.shape; cap = 1 / (-lo - d); S1 = np.zeros(R); S2 = np.zeros(R); K = np.zeros(R); hit = np.full(R, N + 1)
    for i in range(N):
        n0 = i + 4.0
        mean = (S1 + 4 * d * .5) / n0; second = (S2 + 4 * (d * .5) ** 2 + 4 * d * d) / n0     # what earlier tasks showed, plus a weak first guess
        lam = np.clip(mean / second, 0, .9 * cap)
        x = D[:, i] + d
        K += np.log1p(lam * x); S1 += x; S2 += x * x
        hit = np.where((K >= math.log(1 / alpha)) & (hit > N), i + 1, hit)
    return hit
R, N = 16000, 2000
res = []
for name, d in [("one task in 50 is broken, all others equal", .02), ("ratio with a heavy tail (s=1), reading only", .05), ("pair form, two answers", .05)]:
    if name.startswith("one"):
        D = -(rng.random((R, N)) < d).astype(float)
    elif name.startswith("ratio"):
        # one stored answer per task, l ~ N(-s^2/2, s^2) under the old model; the grade is tied to l so that the true change is -d
        s = 1.0; l = rng.normal(-s * s / 2, s, (R, N)); L = np.exp(l)
        # grade = 1 with prob a for l<0 and b for l>=0 ; E[g(L-1)] = a*A+b*B with A=-B
        from scipy.stats import norm
        B = norm.cdf(s / 2) - norm.cdf(-s / 2)          # E[(L-1); l>=0]
        b = .5; a = b + d / B
        g = rng.random((R, N)) < np.where(l < 0, a, b); D = g * (L - 1)
    else:
        s = .7; ly = rng.normal(-s * s / 2, s, (R, N)); lz = rng.normal(s * s / 2, s, (R, N))
        B = norm.cdf(s / 2) - norm.cdf(-s / 2); b = .5; a = b + d / B
        gy = rng.random((R, N)) < np.where(ly < 0, a, b); gz = rng.random((R, N)) < np.where(lz < 0, a, b)
        D = (gz.astype(float) - gy) * np.tanh((lz - ly) / 2)
    hit = run_test(D, d); rate = (hit <= N).mean(); se = math.sqrt(.05 * .95 / R)
    print(f"     {name}: mean change {D.mean():+.4f} (wanted {-d:+.4f}), wrong 'fine' in {100*rate:.2f}% of {R} runs watched after every task")
    res.append(rate <= .05 + 3 * se)
    NUM.setdefault("watch", []).append(float(rate))
own = np.random.default_rng(13); s, k, r, d = 1., 2, .1, .05; from scipy.stats import norm; Bn = norm.cdf(s / 2) - norm.cdf(-s / 2); a = .5 + d / Bn; D = np.zeros((R, N))          # Theorem 1 with new answers for a tenth of the tasks: never below -(1 + 1/k)
for j in range(k + 1): new = j == k; l = own.normal((1 if new else -1) * s * s / 2, s, (R, N)); g = own.random((R, N)) < np.where(l < 0, a, .5); L = np.exp(l); D += g * (L - 1) / (k + r * L) * ((own.random((R, N)) < r) if new else 1)
rate = (run_test(D, d, lo=-1 - 1 / k) <= N).mean(); print(f"     low end, 2 stored answers, new ones for a tenth of the tasks: mean change {D.mean():+.4f} (wanted {-d:+.4f}), lowest value {D.min():.2f}, wrong 'fine' in {100*rate:.2f}% of {R} runs watched after every task"); res.append(rate <= .05 + 3 * math.sqrt(.05 * .95 / R)); NUM["watch"].append(float(rate))
ok("wrong 'fine' at most 5%", all(res))
z = run_test(np.zeros((1, 3000)), .01)[0]
print(f"     two identical models, d = 1 point: the test says 'fine' after {z} tasks (floor ln(20)/-ln(1-d) = {math.log(20)/-math.log(1-.01):.0f})")
NUM.update(identical=int(z), identical_floor=math.log(20) / -math.log(1 - .01), runs=R, passed=bad == 0)
import json, os; json.dump(NUM, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_theorems.json"), "w"), indent=1)
print("\nALL CHECKS PASSED" if bad == 0 else f"\n{bad} CHECK(S) FAILED")
