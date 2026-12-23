"""python tests/test_read_dont_rerun.py   (or pytest). Exact checks on small models by going through every outcome, and a few simulations."""
import itertools, json, math, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import read_dont_rerun as r


def models(rng, n, gaps=False):
    """two small models over n texts; with gaps each of them never writes some of the texts"""
    p, q = rng.dirichlet(np.ones(n) * rng.choice([.3, 1, 5])), rng.dirichlet(np.ones(n) * rng.choice([.3, 1, 5]))
    if gaps:
        a, b = rng.random(n) < .7, rng.random(n) < .7; a[rng.integers(n)] = b[rng.integers(n)] = True; p, q = p * a / (p * a).sum(), q * b / (q * b).sum()
    with np.errstate(divide="ignore", invalid="ignore"): l = np.log(q) - np.log(p)
    return p, q, l

def outcomes(p, q, g, l, k, share):
    """every way to get k stored answers and, with the chance share, a new one: (probability, stored, fresh)"""
    for ys in itertools.product(np.flatnonzero(p), repeat=k):
        for z in [None] * (share < 1) + list(np.flatnonzero(q)) * (share > 0):
            yield np.prod(p[list(ys)]) * (1 - share if z is None else share * q[z]), [(g[y], l[y], None) for y in ys], [] if z is None else [(g[z], l[z], None)]


def test_the_truth_lies_between_both_ends():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = 5; p, q, l = models(rng, n, gaps=True); g = rng.integers(0, 2, n); change, unseen = ((q - p) * g).sum(), q * (p == 0)
        low, high = (sum(w * f(s) for w, s, _ in outcomes(p, q, g, l, 2, 0)) for f in (r.low_end, r.high_end))
        assert abs(low - (change - (unseen * g).sum())) < 1e-10 and abs(high - (change + (unseen * (1 - g)).sum())) < 1e-10       # too low by the new right answers, too high by the new failures


def test_a_few_new_answers_make_everything_right_on_average():
    rng = np.random.default_rng(2)
    for _ in range(150):
        n, share = 4, float(rng.choice([.1, .5, 1])); p, q, l = models(rng, n, gaps=True); g = rng.integers(0, 2, n); change = ((q - p) * g).sum()
        for f in (r.low_end, r.high_end, r.best_guess): assert abs(sum(w * f(s, z, share) for w, s, z in outcomes(p, q, g, l, 2, share)) - change) < 1e-10


def test_error_is_known_and_the_smallest():
    """halfway between the ends the variance is at most 1/4 sum (q-p)^2 / (k p + share q) for every grader. No method with as many answers has less, averaged over graders (proof in docs/PROOF.md)"""
    rng = np.random.default_rng(3)
    for _ in range(150):
        n, k, share = 4, 2, float(rng.choice([.1, .5, 1])); p, q, l = models(rng, n, gaps=True); g = rng.integers(0, 2, n); change = ((q - p) * g).sum(); nu = k * p + share * q; least = .25 * ((q - p)[nu > 0] ** 2 / nu[nu > 0]).sum()
        assert sum(w * ((r.low_end(s, z, share) + r.high_end(s, z, share)) / 2) ** 2 for w, s, z in outcomes(p, q, g, l, k, share)) - change ** 2 <= least + 1e-12


def test_weighed_pairs_are_right_and_never_worse():
    rng = np.random.default_rng(4)
    for _ in range(300):
        n = 4; p, q, l = models(rng, n); K = .5 * ((p - q) * np.log(p / q)).sum()
        for g in itertools.product((0, 1), repeat=n):
            x = [(w, r.weighed_pairs(s, z), z[0][0] - s[0][0]) for w, s, z in outcomes(p, q, g, l, 1, 1)]; v = sum(w * a * a for w, a, _ in x)
            assert abs(sum(w * a for w, a, _ in x) - ((q - p) * g).sum()) < 1e-10 and v <= sum(w * b * b for w, _, b in x) + 1e-12 and v <= K + 1e-12       # never a larger variance than plain pairs, at most the KL divergence of a whole answer


def simulate(rng, tasks, k, share, spread, passes, hidden=0., hidden_passes=0.):
    """normal l; every task has its own pass rate; `hidden` is the share of the new version's answers that the old one never writes"""
    stored, fresh, chosen = {}, {}, set(rng.choice(tasks, round(share * tasks), replace=False)); lost = math.log(1 - hidden)
    for t in range(tasks):
        a = rng.beta(2 * passes, 2 * (1 - passes)); stored[t] = [(float(rng.random() < a), l + lost, None) for l in rng.normal(-spread ** 2 / 2, spread, k)]
        if t in chosen: fresh[t] = [(float(rng.random() < hidden_passes), math.inf, None) if rng.random() < hidden else (float(rng.random() < a), rng.normal(spread ** 2 / 2, spread) + lost, None)]
    return stored, fresh, hidden * (hidden_passes - passes)


def test_range_holds_for_what_nobody_has_seen():
    rng = np.random.default_rng(5); runs = 200
    for share, hidden_passes in ((0, 0), (0, 1), (.1, 0)):       # 2% of the new version's answers are of a kind that the old one never writes: all wrong, or all right
        missed = guess = 0
        for _ in range(runs):
            stored, fresh, change = simulate(rng, 300, 2, share, .2, .7, .02, hidden_passes); out = r.compare(stored, fresh); missed += not out["range"][0] <= change <= out["range"][1]; guess += abs(out["guess"][0] - change) > out["guess"][1]
        assert missed <= .11 * runs, (share, hidden_passes, missed); assert share or guess > .15 * runs       # the best guess alone would often miss it


def test_plan_tells_the_width_before_anything_is_written():
    rng = np.random.default_rng(6)
    for spread in (.3, 1., 2.):
        for share in (.1, 1):
            plans, widths = zip(*((o["plan"][share][0], (o["low"][1] + o["high"][1]) / 2) for o in (r.compare(*simulate(rng, 400, 3, share, spread, .5)[:2]) for _ in range(8)))); assert .8 < np.mean(plans) / np.mean(widths) < 1.25, (spread, share, np.mean(plans), np.mean(widths))


def test_range_always_contains_the_best_guess():
    """by luck the two ends often cross; then the range is stretched"""
    rng = np.random.default_rng(5); crossed = 0
    for _ in range(60):
        stored, fresh, change = simulate(rng, 200, 2, 0., .2, .3); out = r.compare(stored); g, e = out["guess"]; crossed += out["low"][0] > out["high"][0]; assert out["range"][0] <= g - e + 1e-12 and g + e <= out["range"][1] + 1e-12
    assert crossed > 10

def test_a_few_new_answers_come_with_a_warning():
    """50 clean new answers don't rule out a new kind of failure in up to 6% of all answers, and the report says so"""
    rng = np.random.default_rng(6); stored, fresh, _ = simulate(rng, 500, 4, .1, .2, .95); out = r.compare(stored, fresh); text = r.report(out, .03); assert f"up to {300 / out['new_answers']:.1f}% of the new answers may still be missing" in text and out["plan"][.1][1] > out["plan"][.1][0]

def test_heaviest_answer_is_named():
    stored = {t: [(1., 0., None), (0., 0., None)] for t in range(50)}; stored[7][1] = (0., math.log(101), None); out = r.compare(stored); h = out["heaviest"]       # 99 answers with ratio 1 and one with 101
    assert (h["task"], h["answer"]) == (7, 2) and abs(h["share"] - 101 / 200) < 1e-12 and abs(h["counts_like"] - 50.5) < 1e-9 and "CAREFUL" in r.report(out, .03)
    stored[7][1] = (0., 0., None); assert "CAREFUL" not in r.report(r.compare(stored), .03)


def test_watched_test_is_rarely_wrong():
    rng = np.random.default_rng(7); d, runs, wrong = .05, 600, 0
    for _ in range(runs): wrong += r.watch(-(rng.random(800) < d).astype(float), d)[0] is not None       # the new version breaks one task in 20 and is otherwise the same: exactly the loss that must not pass
    assert wrong / runs <= .05 + 3 * math.sqrt(.05 * .95 / runs), wrong / runs


def test_same_model_needs_about_three_over_d():
    n, _ = r.watch(np.zeros(500), .03); assert 98 <= n <= 125, n


def test_impossible_answers():
    stored = {t: [(1., 0., None), (0., 0., None)] for t in range(40)}; stored[3][0] = (1., -math.inf, None); out = r.compare(stored); assert out["impossible"] == 1 and "top-p" in r.report(out, .03) and abs(out["low"][0] + .5 / 40) < 1e-12       # one right answer of two is gone: -1/2 for this task
    stored[3][0] = (1., math.inf, None)
    try: r.compare(stored); raise AssertionError("an answer of the old version can't have the probability 0 in the old version")
    except SystemExit: pass


def test_old_numbers_that_were_read_again_are_noticed():
    rng = np.random.default_rng(9); stored = {t: [(float(g), l, None) for g, l in zip(rng.integers(0, 2, 3), rng.normal(0, .3, 3))] for t in range(2000)}       # nothing has changed, but the old numbers are noisy: the ratios are 4.6% too large on average
    out = r.compare(stored); text = r.report(out, .03); assert out["ratio"][0] > 1.02 and "noted while writing" in text and "never does" not in text
    out = r.compare({t: [(1., .2, None), (0., .2, None)] for t in range(50)}); text = r.report(out, .03); assert out["low"][0] > out["high"][0] and "IT SHOULD BE 1" in text and "NO VERDICT" in text and "YES, shown" not in text


def test_writing_and_reading_agree():
    """needs torch and transformers, otherwise it is left out"""
    try: import torch, transformers
    except ImportError: print("     (torch or transformers is missing, left out)"); return
    import read_answers, write_answers
    torch.manual_seed(0); m = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)).eval()
    for tokens, noted in write_answers.write(m, [3, 4, 5], 6, .7, 12, {0}): assert abs(float(read_answers.read(m, [3, 4, 5], tokens, .7).sum()) - noted) < 1e-4 and (tokens[-1] == 0 or len(tokens) == 12)


def test_whole_program():
    rng = np.random.default_rng(8); stored, fresh, _ = simulate(rng, 400, 3, 1, .3, .5); old = os.path.join(tempfile.mkdtemp(), "stored.jsonl")
    with open(old, "w") as f:
        for t, x in stored.items():
            for g, l, _ in x: f.write(json.dumps(dict(task=t, grade=g, old=[-1., -2.], new=-3. + l)) + "\n")
    back = r.load(old); assert back.keys() == stored.keys() and all(abs(a[1] - b[1]) < 1e-12 for t in stored for a, b in zip(stored[t], back[t]))
    out = r.compare(back, fresh, .1); assert out["guess"][1] < .3 * out["plain_pairs"][1] and out["weighed_pairs"][1] < .5 * out["plain_pairs"][1] and "YES" in r.report(out, .1) and json.dumps(out)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok  ", n)
