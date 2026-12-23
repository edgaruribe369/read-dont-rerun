# read-dont-rerun

> **Status, December 23, 2026: working draft, not peer reviewed.** The tool, the proofs and all numbers below are done. Three more exams (longer answers, the real truth from many answers, two files that people really load) have sealed marks and wait for the graphics chip. On December 23 three things were repaired after a second look: the range now always contains the best guess, the plan gives two numbers, and for tests that nearly always pass we now advise a new answer for every task.

**Did a language model get worse after it was compressed, trained a little more, merged, or moved to another server?** You can often tell from graded answers that you already have, before the new version writes a single word.

The usual test lets the old and the new version answer the same questions and compares two scores. Much of the difference is luck, because both roll dice for every word. But a language model can also *read* a finished answer and say how likely it would have been to write exactly this text. **An answer that the new version finds 5% less likely counts 5% less.** Added up over the right answers, that is the change of the pass rate, and nothing had to be written.

One thing stored answers can't show: a text that only the new version writes. So the program gives two numbers. The **low end** counts all such texts as failures, the **high end** counts them as right, and the truth lies between. If this range is too wide for you, let the new version write answers for a random tenth of the tasks. They go into the same formula. (If nearly all of your tasks pass, let it write an answer for every task, as before. The reason is [below](#when-nearly-every-answer-passes).)

## What you get

How much the pass rate has changed, in points, on 500 short tasks: 95% ranges for eight real changes of Qwen2.5-0.5B-Instruct.

| what has changed | spread | nothing written | 50 new answers | 500 new answers | usual way, 500 new |
|---|---|---|---|---|---|
| a training, merged in 16 bits | 0.15 | **−0.7 to +0.1** | **−0.7 to +0.1** | **−0.7 to 0.0** | −0.8 ± 3.8 |
| 8 bits | 0.21 | **−1.0 to +0.5** | **−1.0 to +0.4** | **−1.0 to +0.4** | −1.5 ± 3.5 |
| training: tool calls (reward) | 0.34 | **−0.2 to +2.8** | **−0.2 to +2.7** | **−0.3 to +2.1** | +0.5 ± 3.8 |
| same weights, 16-bit arithmetic | 0.40 | **−1.0 to +2.5** | **−1.0 to +2.4** | **−0.9 to +1.9** | −0.6 ± 3.6 |
| training: school math (reward) | 0.83 | +0.4 to +15.7 | **+0.4 to +7.8** | **+0.6 to +6.3** | +1.3 ± 3.9 |
| training: Python (examples) | 1.60 | −5.2 to +13.1 | −5.5 to +9.1 | **−2.3 to +4.1** | +0.1 ± 3.8 |
| 4 bits, simple rounding | 3.83 | −18.7 to +51.5 | −11.7 to +12.9 | **−6.3 to +0.7** | −2.6 ± 4.0 |
| 3 bits, simple rounding | 14.01 | −32.1 to +72.5 | −32.9 to +6.7 | −23.1 to −14.5 | −18.9 ± 4.1 |

(The trainings for tool calls and Python were judged from two stored answers per task, the others from four. **Bold**: narrower than the usual way.)

The usual way is one new answer for each of the 500 tasks, compared with the average of the same stored answers. Four of these eight changes need no new answer at all. For one more, 50 new answers do as much as 500 in the usual way. In the other three the versions are so different that every task needs a new answer, as before.

The range is a 95% range. In a simulation with invented numbers (36 settings, up to 2% texts that only the new version writes) it missed the truth in at most 3.5% of 3,000 tests per setting (allowed are 5%). It does worse in one case: if a version changes almost nothing (spread 0.05) and breaks 1% of the tasks completely, it missed in 8.8%.

## Use it

```
pip install numpy
python read_dont_rerun.py stored.jsonl --loss 3
```

One line per answer, with the log-probability that each version gives to the whole answer:

```
{"task": 17, "grade": 1, "old": -12.31, "new": -12.40}
```

This is what it says about the 8-bit version. The new version has written nothing:

```
500 tasks, 2000 stored answers of the old version, 29.8% right. The new version has written nothing.

Change of the pass rate, in points
  low end      -0.46 +- 0.48   every text that nobody has seen fails
  high end     -0.44 +- 0.89   every text that nobody has seen is right
  95% RANGE    -0.97 to +0.46   holds even for what the stored answers can't show
  best guess   -0.54 +- 0.42   if the new version writes nothing really new

How different are the two versions?
  spread of ln(new/old)  0.207
  average of new/old     1.000 +- 0.010   fine, it should be 1
  heaviest answer        task 129, answer 3: counts like 2.9 answers, 0.1% of the sum of all ratios

How wide is the range?  Reading only: +- 0.70.  Expected with new answers for a random 10% of the tasks: +- 0.62 to 1.83, for 25%: +- 0.61 to 1.31, for all: +- 0.55 to 0.84
              (first number: the new version writes nothing really new; second: as much as the stored answers allow)

Not worse by more than 3 points?  YES, shown after 155 of 500 tasks   (test that may be watched, wrong in at most 5% of all cases)
```

The range is too wide? The output says how wide it will be with new answers for 10%, 25% or all of the tasks, once if the new version writes nothing really new, and once for the worst that the stored answers allow. Then:

```
python read_dont_rerun.py stored.jsonl --choose 0.1 > chosen.txt         # names a random tenth of the tasks
python read_dont_rerun.py stored.jsonl --fresh fresh.jsonl --loss 3      # fresh.jsonl: new answers for these tasks
```

The tasks have to be this random choice, not the ones you find interesting. And let the *width* of the range decide whether you go on, not whether you like the numbers.

## Where the log-probabilities come from

Any server that notes the log-probabilities of what it writes, and returns those of a given text, will do. Two small programs do it with the transformers library (slow, but simple):

```
pip install torch transformers

# once, for the version you have
python write_answers.py OLD_MODEL questions.jsonl stored.jsonl --answers 4 --temperature 0.7
# now add "grade": 1 or 0 to every line, with your own grader

# for every new version
python read_answers.py NEW_MODEL stored.jsonl --temperature 0.7
python read_dont_rerun.py stored.jsonl

# only if the range is too wide
python write_answers.py NEW_MODEL questions.jsonl fresh.jsonl --new --tasks chosen.txt --temperature 0.7
# add "grade" to every line of fresh.jsonl, too
python read_answers.py OLD_MODEL fresh.jsonl --fresh --temperature 0.7
python read_dont_rerun.py stored.jsonl --fresh fresh.jsonl --loss 3
```

**A changed prompt** is a changed version, too. The same model reads the stored answers behind the new prompts, `python read_answers.py MODEL stored.jsonl --temperature 0.7 --questions new_questions.jsonl`, and the rest stays the same.

Four things have to be right:

1. **Note the old number while the old version writes.** Don't let it read its own answers again later to get this number. Writing and reading differ a little, and noise in the *old* number makes every ratio too large on average: the new version then looks better than it is. In our test an unchanged 16-bit model seemed to have gained 1.6 ± 1.0 points. Noise in the *new* number does no such harm.
2. Store the **token numbers** of the prompt and of the answer, with the stop token. Text alone can be cut into tokens in another way.
3. Answers **drawn with dice** at a fixed temperature and read at the same one, **without top-p, top-k or repetition penalty**. These set some probabilities to 0. (As we read its code, vLLM returns the log-probabilities of a prompt at temperature 1. So with vLLM also write at temperature 1.)
4. **Do an A/A test first.** Copy `stored.jsonl`, let the *old* version read the copy in the place of the new one, and run the program on it. Nothing has changed, so the range should contain 0 and the spread should be small. What is left is the noise of your set-up. In 32 bits writing and reading agreed within 0.001 per token. In 16 bits the two differed by 0.048 per token and 0.22 per answer.

The program also checks that the average of new/old over the stored answers is 1. It's a free alarm for a wrong set-up, and for new kinds of failure: if the new version spends 5% of its answers on something the old one never wrote, the old answers have become 5% less likely. Then the two ends move apart by 5 points.

## The whole idea in a few lines

```python
# k stored answers per task, and one new answer for a random share r of the tasks (r = 0: reading only)
ratio  = np.exp(new - old)                      # for every answer in hand, stored or new
weight = (ratio - 1) / (k + r * ratio)

low    = np.sum(grade * weight)                 # texts that nobody has seen all fail
high   = np.sum((grade - 1) * weight)           # texts that nobody has seen are all right
```

Average both over the tasks, and take 1.96 standard errors more on each side. For every grader the truth lies between the averages of `low` and `high`, and with r > 0 both are right on average. The middle between them is about as exact as any unbiased method with as many answers per task can be, averaged over all graders. The [proofs](docs/PROOF.md) are short.

## When nearly every answer passes

Release tests often consist of tasks that nearly always pass. There the usual comparison is already sharp. The low end is safe, and safety costs exactness. We graded the same answers by another question, "does it stop within 64 tokens?". Half widths in points:

| | answers that pass | usual way, 500 new | same dice, 500 new | both ends, nothing written | best guess, 500 new |
|---|---|---|---|---|---|
| 8 bits, solved? | 30% | ±3.5 | ±1.8 | ±0.7 | ±0.4 |
| 8 bits, stops within 64 tokens? | 95% | ±1.8 | ±0.9 | ±0.7 | ±0.2 |
| 16-bit arithmetic, solved? | 30% | ±3.6 | ±2.2 | ±1.7 | ±0.7 |
| 16-bit arithmetic, stops within 64 tokens? | 95% | ±1.6 | ±1.2 | ±1.7 | ±0.4 |

So with high pass rates let the new version write an answer for every task, as before, and use the *best guess*, which compares every answer with the other answers to the same task. It is much sharper than the usual way at the same price. Don't save here: among 50 new answers a new kind of failure in up to 6% of all answers can stay invisible.

## Where it ends

The longer the answers and the bigger the change, the surer one can tell who wrote what, and the less is saved. The spread of ln(new/old) over whole answers shows it, before anything is graded or written:

| spread | what to do |
|---|---|
| up to about 0.5 | read the stored answers, write nothing |
| 0.5 to 2 | new answers for a tenth of the tasks or more; the program says how much they will help, if the new version writes nothing really new |
| above 2 | hardly anything is saved. Write as many new answers as before |

One more sign: the program names the **heaviest answer**. The average of new/old is 1, so an answer that became 200 times as likely counts like 200 answers. One of the trainings we tried did exactly that to a single answer among 2,000. Without it in the sample, the error bar would have known nothing about it. The program warns if one answer counts like more than 10. (We set this limit after our exams: with a spread below 0.5 the heaviest answer counted like at most 4.5 answers, above it like at least 17.8.)

A rule of thumb: weighing helps for answers of up to about 1 / (KL divergence per token) tokens. For our 8-bit version that's about 1,000 tokens, for our 4-bit version about 5. Reading alone (spread up to 0.5) reaches an eighth of that. So it's made for short answers, tool calls and small programs, or for trainings that move the model little. It isn't made for a strongly compressed model that thinks for 10,000 tokens.

## What it can't do

- It says nothing about the score at temperature 0. There, plain pairs do well, because no dice are thrown: ±1.2 points for 8 bits in our exam. If you serve at temperature 0, test at temperature 0.
- It tests the new version as it reads. If a server scores a given text on another path than it writes, that difference isn't covered.
- The result holds for the kind of tasks you sampled, no others. Every new version that reads the same stored answers shares their luck.
- Stored answers belong to one version. When a new version is accepted, let it write its own, or keep comparing with the first one. And never train on them: a model that has seen them finds them likely, and that would look like progress.
- We counted written tokens, not seconds, and we haven't measured a server. Reading isn't free: in this exam four stored answers with their questions have 328 tokens to read; a new answer has 61 to read and 21 to write.
- We tested small models of one family, compressed in a simple way that we programmed ourselves.

## Results

The table at the top is the main result. Everything else (every method, all ten trainings, the error bars of the rivals) is in [exam/MARKS_RESULTS.md](exam/MARKS_RESULTS.md), together with what became of the marks that we wrote down before the runs: [exam/MARKS.md](exam/MARKS.md), word for word as it was at the time. Missed: mark 4 of the first exam. The second, the fifth and the sixth exam have not run yet; their marks are sealed in that file. The times are those of our own computer; nobody outside has confirmed them.

The grades, lengths and log-probabilities of all answers behind these tables are in [results](results), so you can run the program on them (`t1` to `t9` are the nine trainings of the third exam; the answers at temperature 0, the drafts and the long answers are there as numbers only).

## Repeat it

```
python tests/test_read_dont_rerun.py            # less than a minute; one test needs torch
python read_dont_rerun.py results/short_training_stored.jsonl --fresh results/short_training_fresh.jsonl
```

The programs of the exam are in [exam](exam). They need torch, safetensors, tokenizers and scipy, and two public folders from Hugging Face, named OWNER--MODEL: `Qwen--Qwen2.5-0.5B-Instruct` and `ArmedHipster--qwen2.5-0.5b-grpo-gsm8k`. (The third exam needs nine more small ones, listed in `exam/lab.py`.) The steps are listed in `exam/steps.txt`, for example:

```
export MODELS_DIR=/where/the/folders/are
python exam/run.py write base --answers 2      # the old version writes
python exam/run.py read q8 base                # the 8-bit version reads
...
python exam/analyze.py                         # all numbers of the first three exams
python exam/few.py                             # the table at the top
python exam/cover.py                           # simulation: how often does the range miss the truth?
python exam/check_theorems.py                  # checks the proofs on random small examples, one or two minutes
```

## What was known before

Weighing by probability ratios is importance sampling, known in statistics for a long time and used for A/B tests of recommenders. The two ends are close to an interval that Bottou and others gave for logged advertisements (2013): they drop answers with a large weight and bound what is missing by 1 minus the average of the other weights. Pooling the answers of two versions with such weights is called the balance heuristic in computer graphics (Veach and Guibas, 1995). The idea to use the probability of who contributed something instead of the fact comes from comparing search engines (Hofmann, Whiteson and de Rijke, 2011 and 2013). The lower bound is one from survey sampling (Godambe and Joshi, 1965). Two works of 2026 use the same two probabilities to keep or replace whole answers, which saves grades (arXiv 2611.31931 and 2608.12831). A large test shows how weighting fails when the model or the prompt changes a lot (arXiv 2512.11150). New, as far as we know, are the use for changed language models, the plan for a few new answers, the comparison with shared dice, and the measurements. The [paper](paper/read-dont-rerun.pdf) has the list.

## License

Programs: Apache License 2.0. Texts, figures and result files: CC BY 4.0. The models are Qwen2.5-0.5B-Instruct (Apache 2.0, by the Qwen team).
