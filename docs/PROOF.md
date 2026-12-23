# What is proved, and how

The [paper](../paper/read-dont-rerun.pdf) has the same statements in the usual form. All of them were also checked by a program that goes through every outcome of random small examples.

**Words.** One task. p = old version, q = new version, both as probabilities of *whole answers* (all tokens, the stop sign included). L(y) = q(y)/p(y) and l(y) = ln L(y); a model gives its probability by reading the text once. t(y) = tanh(l(y)/2) = (q−p)/(q+p): 0 = "could be from either one", ±1 = "I know who wrote it". g(y) = grade, 1 or 0, from any grader, which we only see for the texts we let it grade. The target is Δ = pass rate of the new version minus pass rate of the old one = Σ_y (q(y) − p(y)) g(y). A text is called *new* if the old version never writes it (p = 0 < q). "Variance" always means variance per task; the number of tasks for a range of ±w is 3.84 · variance / w². "Averaged over graders" = every text passes or fails by the throw of a fair coin.

Numbers that measure how big a change is, all known without any grade:
χ² = average of (L − 1)² over old answers, τ = average of t² (half of the texts from each version), ρ = average of tanh²((l(Z)−l(Y))/2) over an old answer Y and a new answer Z with separate dice, TV = average of |t| (half and half), and κ = ½[KL(p‖q) + KL(q‖p)], the KL divergence of one whole answer = answer length × KL per token.

## Theorem 1 (one formula, one dial)

Every task has k ≥ 1 stored, graded answers of the old version. With probability r, the dial, it also gets one new answer of the new version. Every answer in hand, stored or new, counts with the weight

> **w(y) = (q(y) − p(y)) / (k·p(y) + r·q(y)) = (L − 1)/(k + r·L)**, and D_b = Σ over the answers in hand of (g(y) − b)·w(y) for a middle value b.

D₀ is the **low end** and D₁ the **high end**. For all p, q and every grader:

1. Reading alone (r = 0): average of D₀ = Δ − q(new texts that pass) ≤ Δ ≤ Δ + q(new texts that fail) = average of D₁. The distance D₁ − D₀ is 1 minus the average of L over the stored answers, so it needs no grade.
2. With new answers (r > 0): the average of D_b is Δ for every b, also if there are new texts.
3. The variance of D_½ is at most V(r) = ¼ Σ (q−p)²/(kp + rq), for every single grader (sum over the texts with kp + rq > 0).

**Proof.** On average kp(y) + rq(y) of the answers in hand are the text y. So the average of D_b is Σ (q − p)(g − b) over the texts with kp + rq > 0. Over *all* texts this sum is Δ, because p and q both add up to 1. If r > 0, no text with q ≠ p is missing. If r = 0, the new texts are missing, and the average is Δ − Σ_new q·(g − b): for b = 0 the new texts that pass are missing, for b = 1 the new texts that fail are counted as passes. D₁ − D₀ = −Σ w = −(1/k) Σ (L − 1). For part 3, D_½ is a sum of k + 1 independent terms, one for each stored answer and one for the new one (0 if there is none). Its variance is at most the sum of their second moments, Σ (kp + rq) · ¼w² = V(r), because (g − ½)² = ¼ whatever the grade. ∎

**Probability is conserved.** What the new version spends on new texts is missing on the old answers, and there it can be read. So the size of the gap is known, and only its grade isn't. The same holds for texts that the old version could write but that are missing in the sample by bad luck: the sample can't tell them from impossible ones, and the formula needn't. (Bottou and others, 2013, bound what is missing in the same way, by 1 minus the average weight, for logged advertisements and with weights cut off at a limit.)

**The best guess.** b may also depend on the *other* answers of the same task. b = the average grade of the other stored answers keeps the mean Δ (for r > 0) and has the smaller error the more tasks are always solved or never. At r = 0 this is the ordinary covariance of grade and ratio, T = (1/(k−1)) Σ (g_i − ḡ) L_i: **without new texts the change of the pass rate is the covariance between the grade and the probability ratio.** (It's the same formula as Price's equation for evolution: a trait grows by its covariance with the number of children. Trainers for reinforcement learning use −T as a loss, for example the "RLOO" trainer of the TRL library. There it says where to go; here it says how far the pass rate has moved.) With new texts T can be off by up to their share, in either direction, and doesn't notice.

**The plan.** With f(l) = (L − 1)/(k + rL) · tanh(l/2), which lies between 0 and max(1/k, 1/r), 4V(r) = average of f over old answers + average of f over new answers. If l is normal, its law under the new version is the mirror image of its law under the old one, so the second average is that of f(−l) over old answers. So if the new version writes nothing really new, the error is known before anything is written: for the low end give every stored answer the factor g instead of the quarter, for the high end 1 − g. A new text counts 1/r. So a share η of new texts adds η/r to the variance of one end. η is at most the gap, 1 minus the average of L, which is known up to its error bar.

**How far reading alone carries.** At r = 0 each end has a variance of at most χ²/k. If l is normal with the spread s, then χ² = e^(s²) − 1 and κ = ½s². Beyond about s = ½ rare texts with a large ratio carry the average. If a share a of all answers passes, the low end beats a new answer for every task (compared with the same stored ones) only while about χ² < (k + 1)(1 − a). For the 8-bit version below no stored answer moved by more than a factor of 2.9. More stored answers push the border by a logarithm only (importance sampling needs about e^KL samples: Chatterjee and Diaconis, arXiv 1511.01437); new answers push it further.

## Theorem 2 (a comparison is a survey: the floor for every method)

Look at texts and have them graded in any way you like: separate dice, shared dice, stored texts, drafts, or a choice that depends on the grades seen so far. Let ν(y) > 0 be the chance, averaged over graders, that text y is among the graded ones, wherever p and q differ. If the method is right on average for every grader, then the average of the squared estimate (variance + Δ²), averaged over graders, is at least

> **V = ¼ · Σ_y (q(y) − p(y))² / ν(y)**. If the choice doesn't depend on grades, Σ over graded texts of (g − ½)(q − p)/ν is right on average and reaches V.

*In words: the population is everything the models could write; a comparison is a survey; what counts is how often you look at a text compared with how much its probability moved.*

**Proof.** Let ε(y) = g(y) − ½, a fair coin ±½ for a random grader, S the set of graded texts, X the estimate. Averaged over graders, ε(y)·E[X] = ε(y)·Δ gives (q−p)(y)/4. If y is not in S, neither S nor X changes when the coin of y is turned over, so the average of ε(y)X is 0 in this case. (This also holds if the method chooses the next text after seeing earlier grades.) So the average of ε(y)·X·1{y∈S} is (q−p)(y)/4. Let X₀ = Σ over S of ε(y)(q−p)(y)/ν(y). Multiply by (q−p)(y)/ν(y) and add up: the average of X·X₀ is V. The average of X₀² is V as well, because the mixed terms vanish: take two texts x and y and the case that both are graded, x first. This case is settled as soon as y is chosen, and so is the coin of x, but the coin of y is still fair; so ε(x)ε(y) has the mean 0 in this case, and just so with y first. Cauchy–Schwarz: V² ≤ (average of X²)·V. ∎

*What this says about Theorem 1.* A method that sees k answers of the old version and on average r new ones has ν ≤ kp + rq, even if it looks at every answer before it decides whether to write another, because each new answer is drawn from q whatever came before. So its floor is at least V(r). The middle D_½ has a second moment of at most V(r) + Δ², for every single grader (if r > 0 or there are no new texts). (A method may do better if it spreads its answers unevenly over the *tasks*. Then every task needs its own share r in the formula.)

*The powers 0, 1 and 2.* One old and one new answer per task, averaged over graders:

| what you may do | smallest variance per task |
|---|---|
| separate dice, see pass/fail only | ½ · average of \|t\|⁰ = ½ |
| choose the best shared dice, see pass/fail and "same text?" | ½ · average of \|t\|¹ = ½ · TV |
| read the probabilities | ½ · average of \|t\|² = ½τ |

Since TV² ≤ τ ≤ TV, reading always beats the best possible shared dice on average over graders, and for small changes by a factor that grows without limit. (Row 1 is a little lower if both can write the same text. Row 2 is Proposition 1 of the paper: on a pair with different texts the two grades are fresh coins, and two answers from p and q can agree with a chance of at most 1 − TV; the checker confirms by linear algebra that no unbiased use of these observations does better.)

*For one special grader this can be the other way round.* If the change only moves words that never touch the grade, shared dice have variance 0 and the weighed forms don't.

## Theorem 3 (weighed pairs: count a pair only as far as you can tell who wrote what)

Let Y be an old and Z a new answer with separate dice. The usual number is D = g(Z) − g(Y). Take instead

> **D\* = (g(Z) − g(Y)) · tanh((l(Z) − l(Y))/2).**

1. D\* has the same average Δ as D, for every pair of models and every grader.
2. Its variance is never larger than that of D, for every grader. The exact saving is the average of (g(Z)−g(Y))² · (1 − tanh²(…)).
3. The average of D\*² is at most ρ, for every grader, and **τ ≤ ρ ≤ 2τ − τ² ≤ κ**. So the variance per task is at most the KL divergence of one whole answer.

Averaged over graders, the usual variance is ½ per task (minus the chance that both write the same text), that of D\* is ½ρ, and by Theorem 2 no unbiased method that looks at one old and one new answer gets below ½τ. So D\* needs at most twice the tasks of the best method there can be. With several stored answers average D\* over them. The best guess of Theorem 1 is mostly a little sharper, but only the weighed pair is never less exact than the usual comparison, for any grader.

**Proof.** (1, 2) The chance of texts, labels and grades is a product of p's and q's (which know the labels) and of grader terms, which depend on the text only. So, given the unordered pair of texts with their grades, the chance that Z is the new one is q(Z)p(Y) / (q(Z)p(Y) + q(Y)p(Z)) = 1/(1+e^{l(Y)−l(Z)}), whatever the grader is. The average of D given the pair is (g(Z)−g(Y)) · (2·that − 1) = D\*. Averaging over something you know changes no mean and never raises a variance (Rao–Blackwell); given the pair, D is ±(g(Z)−g(Y)) with these two chances, which leaves (g(Z)−g(Y))²(1−tanh²).

(3) Grades differ by at most 1, so the average of D\*² is at most ρ. Let m = (p+q)/2, a = t(y), b = t(z) for two independent texts from m, and μ_n = average of tⁿ under m; μ₀ = 1, μ₁ = Σ(q−p)/2 = 0, μ₂ = τ. Because p(y)q(z) + p(z)q(y) = 2m(y)m(z)(1 − ab) and tanh of a difference is (b−a)/(1−ab), we get ρ = average of (b−a)²/(1−ab) = Σ_{n≥0} 2(μ_n μ_{n+2} − μ_{n+1}²). The term n = 0 is 2τ. For the rest use 2μ_n μ_{n+2} ≤ μ_n² + μ_{n+2}²: the sum over n ≥ 1 telescopes to at most μ₁² − μ₂² = −τ². So ρ ≤ 2τ − τ². (If |t| = 1 has positive chance, put ct for t with c < 1 and let c go to 1; everything is bounded.) ρ ≥ τ: averaged over graders D\*² has the average ½ρ, and Theorem 2 says at least ½τ. For the KL: q − p = 2mt and l = 2·artanh(t), so 2κ = Σ(q−p)l = 4·average of t·artanh(t) ≥ 4τ, because artanh(t)/t ≥ 1. So 2τ − τ² ≤ 2τ ≤ κ. The KL of a whole answer is the sum of the KLs of its tokens (chain rule). ∎

## Theorem 4 (how long may an answer be?)

If the squared Hellinger distance of the next token lies between h₀ and h₁ after every beginning, then 1 − (1−h₀)^N ≤ τ ≤ 1 − (1−h₁)^(2N) for answers of N tokens, while shared dice, rolled token by token, survive with a chance of at most (1−v)^N, v = smallest chance to fork per token. For small changes with token spread s₀ of l: h ≈ s₀²/8, v ≈ 0.4·s₀. So **shared dice hold two versions together for about 2.5/s₀ tokens, reading works for about 4/s₀² tokens**, roughly the square.

*Proof.* B = Σ√(pq) lies between (1−h₁)^N and (1−h₀)^N (go through the tokens one by one). 1 − τ = average of (1−t²) under m and B = average of √(1−t²). So B ≥ 1 − τ, and B² ≤ 1 − τ by Cauchy–Schwarz. ∎

## The stored answer as a draft, plus reading

Let the new version check a stored answer token by token as in speculative decoding (keep token x with chance min(1, q_t(x)/p_t(x)), at the first refusal draw from the rest (q_t−p_t)₊ and write on alone). This gives an exact answer of the new version, and only the words after a fork are new. With c(y) = Π min(p_t, q_t), text y is in hand with chance ν = p + q − c, and the weights (q−p)/(p+q−c) give, averaged over graders, a second moment of at most

> min(2 × floor, ½ · TV) = min(τ, ½ · TV), with new words only after forks.

*Proof.* The token at a fork differs from the refused one, so a text can be the stored and the new answer at the same time only if it survives whole; hence ν = p + q − c. c ≤ min(p,q), so ν ≥ max(p,q) ≥ (p+q)/2 and ν ≥ |q−p|. Put this into Theorem 2. ∎

*Branches or new answers from the start?* Branches. They cost only the words after the fork, and for small changes their grades agree more often: if a beginning h leads to a pass with chance P(h), two separate endings of the same beginning disagree with chance 2P(1−P), and the average of this over beginnings is smaller than for two separate answers with the same average pass rate by exactly twice the variance of P(h).

## Theorem 5 (stop whenever you like)

Let D₁, D₂, … be the low ends of tasks drawn at random, never below −c, and d the loss you'd accept. (c = 1 for reading alone, c = 1 + 1/k with up to one new answer per task.) Start with 1 dollar and bet: W_n = W_{n−1} · (1 + λ_n(D_n + d)), with any λ_n between 0 and 1/(c−d) chosen from earlier tasks. If the new version is really worse by d or more, the money reaches 20 at any time with a chance of at most 5%. So stop and say "not worse by more than d" as soon as W_n ≥ 20.

*Proof.* 1 + λ(D + d) ≥ 1 − λ(c − d) ≥ 0, and its mean is at most 1 if the mean of D is at most −d. So W_n is a nonnegative supermartingale that starts at 1, and Ville's inequality applies. ∎

A detail for the careful reader: our program gives a new answer to exactly the share r of the tasks, chosen at random, and doesn't throw a coin for each task. Every task still has the chance r, so Theorem 1(b) holds exactly. For the watched test the proof asks for the coins. In a simulation (8,000 runs each, a new version that is worse by exactly d) the exact share made no difference: it was wrong in 1.6%, 1.2% and 1.8% of the runs, the coins in 1.6%, 1.4% and 2.2%.

New texts can only lower the low end, so the test stays strict about what it can't see. A huge ratio can only raise it and never push it below −c, so nothing has to be cut off. Tasks needed when nothing changed: about 6·variance/d² + 3/d. The last term is a floor for every method: a version that fails on a share d of all tasks, and is equal elsewhere, looks unchanged on n tasks with the chance (1−d)ⁿ, and that is more than 5% for n below about 3/d.

## Two extensions, checked on small examples but not tested on real data

*Judges.* If a judge compares two answers (h = 1 if the first one wins, 0, or ½), the win rate of the new version against the old one is ½ + ½·average of (L(A) − L(B))(h(A,B) − ½) over pairs A, B of *old* answers. So stored old-against-old judgments give the win rate of every later version without a new judgment, as long as χ² is small.

*Leaderboards.* K versions of one model with n_j answers each: score of version k = Σ over all answers of g · q_k(y)/Σ_j n_j q_j(y) (every version reads everybody's answers). Right on average. For the *difference* of two versions use g − ½ instead of g. Averaged over all graders no unbiased method is then better, up to the square of the difference (Theorem 2).
