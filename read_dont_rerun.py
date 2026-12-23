"""read-dont-rerun: did a changed language model get worse? Find out from answers that you already have.

    python read_dont_rerun.py stored.jsonl                         reading only: the new version hasn't written anything
    python read_dont_rerun.py stored.jsonl --choose 0.1            range too wide? this names a random tenth of the tasks
    python read_dont_rerun.py stored.jsonl --fresh fresh.jsonl     with new answers of the new version for these tasks (or for all)
    ... --loss 3                                                   the biggest loss you'd accept, in points

One line per answer:  {"task": 17, "grade": 1, "old": -12.31, "new": -12.40}
  task    which task it answers (number or text)
  grade   1 right, 0 wrong (or anything between)
  old     log-probability that the OLD version gives to the whole answer, with the stop token (a number, or a list with one number per token)
  new     the same for the NEW version. The version that wrote the answer must note its number while it writes; only the other one reads
  dice    (optional) if both versions used the same random numbers for some answers, give these answers the same number here
stored.jsonl holds answers that the old version wrote, fresh.jsonl answers that the new version wrote.
Only numpy is needed. The proofs are in docs/PROOF.md.
"""
import argparse, json, math
import numpy as np


def load(path):
    """{task: [(grade, ln(new/old), dice), ...]}"""
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            a = json.loads(line); old, new = float(np.sum(a["old"])), float(np.sum(a["new"]))
            if math.isnan(old) or math.isnan(new) or old == new == -math.inf: raise SystemExit(f"task {a['task']}: no usable log-probabilities ({old}, {new})")
            out.setdefault(a["task"], []).append((float(a["grade"]), new - old, a.get("dice")))
    return out


# ---- one formula. k stored answers per task, new answers for a random share of the tasks (0 = reading only, 1 = one for every task)

def weight(l, k, share):
    """what an answer counts: (new - old) / (k * old + share * new), from l = ln(new/old)"""
    if l > 0: x = math.exp(-l); return (1 - x) / (k * x + share)
    x = math.exp(l); return (x - 1) / (k + share * x)

def low_end(stored, fresh=(), share=0.):
    """every text that nobody has seen counts as a failure"""
    return sum(a[0] * weight(a[1], len(stored), share) for a in (*stored, *fresh))

def high_end(stored, fresh=(), share=0.):
    """every text that nobody has seen counts as right"""
    return sum((a[0] - 1) * weight(a[1], len(stored), share) for a in (*stored, *fresh))

def best_guess(stored, fresh=(), share=0.):
    """the average grade of the other stored answers is the middle value: smallest error if most tasks are always solved or never. With share = 0 this is the covariance of grade and ratio. Needs two stored answers."""
    k, total, out = len(stored), sum(a[0] for a in stored), 0.
    for g, l, _ in stored: out += (g - (total - g) / (k - 1)) * weight(l, k, share)
    for g, l, d in fresh:
        other = [a[0] for a in stored if d is None or a[2] != d]; out += (g - sum(other) / len(other)) * weight(l, k, share)
    return out


# ---- the usual way, and the same pairs weighed

def pairs(stored, fresh):
    """all pairs of an old and a new answer that were written with separate dice"""
    return [(y, z) for y in stored for z in fresh if y[2] is None or y[2] != z[2]]

def plain_pairs(stored, fresh):
    return np.mean([z[0] - y[0] for y, z in pairs(stored, fresh)])

def weighed_pairs(stored, fresh):
    """every pair counts only as far as one can tell which text is the new one"""
    return np.mean([(z[0] - y[0]) * math.tanh((z[1] - y[1]) / 2) for y, z in pairs(stored, fresh)])


# ---- error, plan, and a test that may be watched

def average(x):
    """average and half of the 95% range (normal law, over tasks)"""
    x = np.asarray(x, float); return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))

def plan(stored, share, gap=0.):
    """half of the width that the range will have with new answers for this share of the tasks (above 0), told from the stored answers alone.
    Assumes that ln(new/old) of the new version's own answers has the mirrored law, as it is for a normal law. gap = share of its answers that the old version never writes: each of them counts 1/share"""
    low = high = 0.
    for answers in stored.values():
        k = len(answers)
        for g, l, _ in answers: v = sum(weight(x, k, share) * math.tanh(x / 2) for x in (l, -l)) / k; low += g * v; high += (1 - g) * v
    low, high = sorted((low, high)); return .98 * (math.sqrt(low + len(stored) * gap / share) + math.sqrt(high)) / len(stored)

def watch(numbers, loss, risk=.05, lowest=-1.):
    """The test that may be watched after every task. Returns the number of tasks after which 'not worse by more than loss' may be said (or None), and the money at the end.
    Start with 1 dollar and bet on every task. Whoever is really worse by `loss` gets to 1/risk dollars with a probability of at most `risk`."""
    log_money, s1, s2, done = 0., 2 * loss, 5 * loss ** 2, None
    for n, x in enumerate(numbers, 1):
        if x < lowest - 1e-9: raise ValueError(f"this test needs numbers that are never below {lowest}")
        bet = min(max(s1 / s2, 0), .9 / (-lowest - loss))                  # chosen from earlier tasks only
        log_money += math.log1p(bet * (x + loss)); s1 += x + loss; s2 += (x + loss) ** 2
        if done is None and log_money >= math.log(1 / risk): done = n
    return done, math.exp(min(log_money, 700))


def compare(stored, fresh=None, loss=.03, seed=0):
    """everything as a dictionary"""
    tasks = list(stored); np.random.default_rng(seed).shuffle(tasks); fresh = {t: a for t, a in (fresh or {}).items() if t in stored}; n = len(tasks); new = sum(map(len, fresh.values())); share = new / n
    a = [(t, j, *x[:2]) for t in tasks for j, x in enumerate(stored[t], 1)]; l = np.array([x[3] for x in a]); r = dict(tasks=n, answers=len(a), new_answers=new, tasks_with_new=len(fresh), share=share, pass_old=float(np.mean([x[2] for x in a])))
    if l.max() == math.inf: raise SystemExit("The old version gives the probability 0 to one of its own answers. Was it written with top-p or top-k? This method needs answers without them.")
    low, high = ([f(stored[t], fresh.get(t, ()), share) for t in tasks] for f in (low_end, high_end)); r["low"], r["high"] = average(low), average(high)
    r["range"] = r["low"][0] - r["low"][1], r["high"][0] + r["high"][1]
    if min(len(stored[t]) for t in tasks) > 1: g, e = r["guess"] = average([best_guess(stored[t], fresh.get(t, ()), share) for t in tasks]); r["range"] = min(r["range"][0], g - e), max(r["range"][1], g + e)      # by luck the two ends can cross, then the range between them would be too short
    ok = np.isfinite(l); r["impossible"] = int((~ok).sum()); r["spread"] = float(l[ok].std()); r["ratio"] = average([np.mean([math.exp(x[1]) for x in stored[t]]) for t in tasks])
    i, w = int(l.argmax()), np.exp(l - l.max()); r["heaviest"] = dict(task=a[i][0], answer=a[i][1], ratio=math.exp(min(l[i], 700)), counts_like=float(len(l) / w.sum()), share=float(1 / w.sum()))      # the average ratio is 1, so an answer that became 200 times as likely counts like 200 answers
    by_reading = [average([f(stored[t]) for t in tasks]) for f in (low_end, high_end)]; gap = max(0., 1 - r["ratio"][0] + r["ratio"][1]); r["plan"] = {0: (by_reading[1][0] + by_reading[1][1] - by_reading[0][0] + by_reading[0][1]) / 2, **{s: (plan(stored, s), plan(stored, s, gap)) for s in (.1, .25, 1)}}
    r["watch"] = watch(low, loss, lowest=-1. if not new else -1. - max(len(fresh.get(t, ())) / len(stored[t]) for t in tasks))
    both = [t for t in tasks if t in fresh and pairs(stored[t], fresh[t])]
    if len(both) > 1: r["weighed_pairs"], r["plain_pairs"], r["pair_tasks"] = average([weighed_pairs(stored[t], fresh[t]) for t in both]), average([plain_pairs(stored[t], fresh[t]) for t in both]), len(both)
    return r


def report(r, loss):
    pts = lambda x: f"{100 * x[0]:+6.2f} +- {100 * x[1]:.2f}"; h, (lo, hi), (at, money) = r["heaviest"], r["range"], r["watch"]
    o = [f"{r['tasks']} tasks, {r['answers']} stored answers of the old version, {100 * r['pass_old']:.1f}% right. " + (f"New answers of the new version: {r['new_answers']}, for {r['tasks_with_new']} tasks" + (" (they have to be a random choice)." if r["tasks_with_new"] < r["tasks"] else ".") if r["new_answers"] else "The new version has written nothing."), "",
         "Change of the pass rate, in points", f"  low end     {pts(r['low'])}   every text that nobody has seen fails", f"  high end    {pts(r['high'])}   every text that nobody has seen is right", f"  95% RANGE   {100 * lo:+6.2f} to {100 * hi:+.2f}   holds even for what the stored answers can't show"]
    if lo > hi: o.append("              EMPTY: the two ends contradict each other. See the average of new/old below.")
    elif r["low"][0] > r["high"][0]: o.append("              (the low end lies above the high end by luck, so the " + ("best guess with its error bar sets the range)" if "guess" in r else "range is rather too short)"))
    if "guess" in r: o.append(f"  best guess  {pts(r['guess'])}" + ("   if the new version writes nothing really new" + (". CAREFUL, see the heaviest answer" if h["counts_like"] > 10 else "") if not r["new_answers"] else f"   a new kind of text in up to {min(100, 300 / r['new_answers']):.1f}% of the new answers may still be missing here"))
    if "plain_pairs" in r: o.append(f"  (usual way  {pts(r['plain_pairs'])}   plain pairs, {r['pair_tasks']} tasks; the same pairs weighed: {pts(r['weighed_pairs']).strip()})")
    o += ["", "How different are the two versions?", f"  spread of ln(new/old)  {r['spread']:.3f}", f"  average of new/old     {r['ratio'][0]:.3f} +- {r['ratio'][1]:.3f}   " + ("fine, it should be 1" if abs(r["ratio"][0] - 1) <= 1.53 * r["ratio"][1] + 1e-9 else "IT SHOULD BE 1. " + ("It can't be more: the old numbers aren't those of the writing. Were they noted while writing? Same temperature?" if r["ratio"][0] > 1 else "Same template, temperature and stop token? Or does the new version write things that the old one never does?")),
          f"  heaviest answer        task {h['task']}, answer {h['answer']}: counts like {h['counts_like']:.1f} answers, {100 * h['share']:.1f}% of the sum of all ratios" + ("" if h["counts_like"] <= 10 else ". One answer can turn the best guess, and others like it may be missing")]
    if r["impossible"]: o.append(f"  {r['impossible']} stored answers have the probability 0 in the new version. Check top-p, top-k and the stop tokens.")
    p = r["plan"]; w = lambda s: f"+- {100 * p[s][0]:.2f} to {100 * p[s][1]:.2f}"; o += ["", f"How wide is the range?  Reading only: +- {100 * p[0]:.2f}.  Expected with new answers for a random 10% of the tasks: {w(.1)}, for 25%: {w(.25)}, for all: {w(1)}", "              (first number: the new version writes nothing really new; second: as much as the stored answers allow)", "",
          f"Not worse by more than {100 * loss:g} points?  " + ("NO VERDICT: first find out why the average of new/old isn't 1" if abs(r["ratio"][0] - 1) > 1.53 * r["ratio"][1] + 1e-9 and r["ratio"][0] > 1 else (f"YES, shown after {at} of {r['tasks']} tasks" if at else f"not shown with {r['tasks']} tasks (reached {money:.2g} of 20 dollars)") + "   (test that may be watched, wrong in at most 5% of all cases)")]
    if r["tasks"] < 3 / loss: o.append(f"  With fewer than {math.ceil(3 / loss)} tasks no method can show this, even if nothing has changed.")
    return "\n".join(o)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Did a changed language model get worse? Find out from graded answers that you already have.")
    p.add_argument("stored", help="answers of the old version (JSON lines)"); p.add_argument("--fresh", help="answers of the new version (JSON lines), for all tasks or for a random share")
    p.add_argument("--choose", type=float, metavar="SHARE", help="print a random share of the tasks, one per line, and stop"); p.add_argument("--loss", type=float, default=3, help="biggest loss you'd accept, in points (default 3)")
    p.add_argument("--seed", type=int, default=0, help="random choice and order of the tasks; fix it before you look"); p.add_argument("--json", action="store_true"); a = p.parse_args(); stored = load(a.stored)
    if a.choose:
        t = list(stored); print(*(json.dumps(t[i]) for i in sorted(np.random.default_rng([a.seed, 1]).choice(len(t), max(1, round(a.choose * len(t))), replace=False))), sep="\n")
    else: r = compare(stored, load(a.fresh) if a.fresh else None, a.loss / 100, a.seed); print(json.dumps(r, indent=1) if a.json else report(r, a.loss / 100))
