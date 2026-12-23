"""Simulation with invented numbers: how often does the 95% range (low end - 1.96 SE to high end + 1.96 SE) miss the truth?
500 tasks per test. l = ln(new/old) is normal with the spread s, tasks differ in their pass rate, and the grader leans a little on l, so that the pass rate really changes.
hidden = share of the new version's answers that the old one never writes; they all pass or all fail.
  python cover.py [runs per setting]      writes cover.json"""
import json, math, os, sys
import numpy as np
N, B = 500, 50; R = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; rng = np.random.default_rng(3); HERE = os.path.dirname(os.path.abspath(__file__))

def truth(s, a, hid, hp, lean):
    g = np.random.default_rng(1); m = 2000000; x, z = g.beta(2 * a, 2 * (1 - a), m), g.normal(size=m); f = lambda l: np.clip(x + lean * np.tanh(l), 0, 1)
    return float(((1 - hid) * f(s * s / 2 + s * z) - f(-s * s / 2 + s * z)).mean() + hid * hp)

def run(s, a, k, r, hid, hp, lean, wait=None):
    """wait = 3: first by reading alone; only if the half width is above 3 points, new answers for a share r of the tasks are added"""
    true, miss, wide, more = truth(s, a, hid, hp, lean), np.zeros(4), [], 0
    for _ in range(R // B):
        x = rng.beta(2 * a, 2 * (1 - a), (B, N, 1)); ok = lambda l: rng.random(l.shape) < np.clip(x + lean * np.tanh(l), 0, 1)
        lY = rng.normal(-s * s / 2, s, (B, N, k)); gY = ok(lY).astype(float); lZ = rng.normal(s * s / 2, s, (B, N, 1)); new = rng.random((B, N, 1)) < hid; gZ = np.where(new, hp, ok(lZ)).astype(float); LY, LZ = np.exp(lY) * (1 - hid), np.exp(lZ) * (1 - hid)
        pick = np.zeros((B, N), bool)
        if r: np.put_along_axis(pick, rng.random((B, N)).argpartition(round(r * N) - 1, 1)[:, :round(r * N)], True, 1)
        def look(r):          # low end, high end, best guess: average and standard error for each of the B tests
            w = (LY - 1) / (k + r * LY); v = (np.where(new, 1 / r, (LZ - 1) / (k + r * LZ)) * pick[..., None])[..., 0] if r else 0.; total = gY.sum(2, keepdims=True); z = gZ[..., 0]
            e = (gY * w).sum(2) + z * v, ((gY - 1) * w).sum(2) + (z - 1) * v, ((gY - (total - gY) / (k - 1)) * w).sum(2) + (z - total[..., 0] / k) * v
            return [(u.mean(1), 1.96 * u.std(1, ddof=1) / math.sqrt(N)) for u in e]
        E = look(0. if wait else r); h = (E[1][0] + E[1][1] - E[0][0] + E[0][1]) / 2
        if wait: go = 100 * h > wait; F = look(r); E = [tuple(np.where(go, b, a) for a, b in zip(u, v)) for u, v in zip(E, F)]; more += go.sum(); h = (E[1][0] + E[1][1] - E[0][0] + E[0][1]) / 2
        (lo, dl), (hi, dh), (g, dg) = E; miss += [(true < lo - dl).sum(), (true > hi + dh).sum(), (abs(g - true) > dg).sum(), 0]; wide.append(h.mean())
    n = R // B * B; return dict(spread=s, passed=a, stored=k, share=r, hidden=hid, hidden_pass=hp, true=true, below=miss[0] / n, above=miss[1] / n, range=(miss[0] + miss[1]) / n, guess=miss[2] / n, half=float(np.mean(wide)), wait=wait, went_on=float(more / n))

S = [(.2, .3, 2, 0, 0, 0), (.2, .9, 4, 0, 0, 0), (.2, .3, 2, 0, .02, 0), (.2, .9, 2, 0, .02, 0), (.2, .3, 2, 0, .02, 1), (.2, .9, 2, 0, .02, 1), (.2, .3, 2, 0, .01, 1), (.2, .9, 4, 0, .01, 0), (.5, .3, 2, 0, 0, 0), (.5, .9, 2, 0, 0, 0), (.83, .3, 2, 0, 0, 0), (.83, .3, 4, 0, 0, 0), (.83, .9, 2, 0, 0, 0), (.83, .3, 2, 0, .02, 1), (1.6, .3, 2, 0, 0, 0), (1.6, .3, 4, 0, 0, 0), (3., .3, 4, 0, 0, 0), (3., .7, 4, 0, 0, 0),
     (.2, .3, 2, .1, .02, 0), (.2, .9, 2, .1, .02, 0), (.2, .9, 2, .1, .02, 1), (.83, .3, 4, .1, 0, 0), (.83, .9, 4, .1, 0, 0), (.83, .3, 4, .1, .02, 1), (1.6, .3, 4, .1, 0, 0), (1.6, .7, 4, .25, 0, 0), (3., .3, 4, .25, 0, 0), (3., .7, 4, .25, 0, 0), (3., .3, 4, 1, 0, 0)]
if __name__ == "__main__":
    rows = [run(*x, lean=.1 if i % 3 else -.2) for i, x in enumerate(S)] + [run(*x, wait=w) for x, w in (((.83, .3, 4, .1, 0, 0, .1), 3), ((.83, .3, 4, .1, .02, 0, -.2), 3.5), ((.5, .9, 2, .1, .01, 0, .1), 2), ((1.2, .3, 4, .1, 0, 0, .1), 5))]
    print("spread pass stored share-new hidden pass | true change | truth below, above the range, together | best guess misses | half width"); [print(f"{x['spread']:5.2f} {x['passed']:5.2f} {x['stored']:4d} {x['share']:8.2f} {x['hidden']:7.2f} {x['hidden_pass']:4d}  | {100 * x['true']:+6.2f} | {100 * x['below']:5.1f} {100 * x['above']:5.1f} {100 * x['range']:5.1f} | {100 * x['guess']:5.1f} | {100 * x['half']:6.2f}" + (f"   first reading alone, new answers only if the half width is above {x['wait']} points: so in {100 * x['went_on']:.0f}% of the tests" if x["wait"] else "")) for x in rows]
    json.dump(dict(runs=R // B * B, tasks=N, rows=rows), open(os.path.join(HERE, "cover.json"), "w"), indent=1)
