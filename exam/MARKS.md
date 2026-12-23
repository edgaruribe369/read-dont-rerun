# Marks for the real test, written before the first real run

Written: December 22, 2026, 16:18:21 (nothing about the comparison below has been run; so far only the checker for the proofs, a speed test and a test that my small bench gives the same numbers as the transformers library).

**Models.** Old: Qwen2.5-0.5B-Instruct (public file, computed in 32 bits). New versions, all of the linear layers changed, embedding untouched:
- `q8`: 8 bits in blocks of 32 numbers
- `q4`: 4 bits in blocks of 32 numbers
- `q3`: 3 bits in blocks of 32 numbers (control: this one should really be worse)
- `up`: the public training ArmedHipster/qwen2.5-0.5b-grpo-gsm8k added exactly ("an update")
- `up16`: the same training merged and stored in bfloat16; its old version is `up`

**Comparisons:** base to q8, base to q4, base to up, up to up16, base to q3.

**Tasks:** 500 short tasks made by a program (5 kinds, 100 each), graded by a program. Pure sampling at temperature 0.7, no top-p, no top-k, at most 64 words (tokens). Stored per task: 4 answers of base and of up, 2 of each other version. Answer number j of every version uses the same dice, so (j, j) is a pair with the same dice and (j, j') a pair with own dice. The difficulty of the tasks may be adjusted once, on a small pilot with other tasks and with the old model alone.

**Rivals:** independent runs; pairs by task with own dice; pairs with the same dice (Gumbel, the strongest published way); the stored answer as a draft, checked word by word (maximal coupling), only the rest after the fork is new.

**Marks**
1. *Same truth.* In all five comparisons the reading estimate (pair form) and the plain estimate from the same answers differ by at most 3 standard errors of their difference. The mean of the ratio exp(l) over stored answers is within 3 standard errors of 1 for q8 and up16.
2. *Reading only.* For q8 and up16, reading 2 stored answers per task (no new word generated) gives a 95% range at most half as wide as plain pairs with one new answer per task (variance at most 1/4).
3. *Against the same dice.* For q8 and up16 the variance of the pair form is at most half of the variance with the same dice.
4. *4 bits.* The variance of the pair form is at most 0.8 of plain pairs by task.
5. *Known before grading.* The mean of tanh^2 over all pairs (known from reading, without any grade) tells the measured variance ratio (pair form against plain pairs) within a factor of 1.5, for every version.
6. *Test that may be watched, d = 3 points.* For q8, over 1000 random orders of the tasks, the test with reading (pair form) ends with "not worse by more than 3 points" within the 500 tasks in at least 80% of the orders, the plain paired test in at most 20%. For q3, if its measured loss is above 3 points, reading says "fine" in at most 5%.
7. *Honest ranges.* The estimates from two separate halves of the answers (j = 0 against j = 1) differ as much as the stated standard errors say: chi-square over all comparisons and methods with p above 0.01.

A mark that is missed is reported as missed.
Real test started: December 22, 2026, 16:22:52 (tasks frozen, seed 1222)

# Second exam: long answers (GSM8K), marks written before its first run

Written: December 22, 2026, 17:45:04. Nothing of this exam has been run (only a smoke test of the steps with 4 questions, the small model and answers cut after 24 tokens, to see that the program works). What was known when these marks were written: the result for base to q8 of the first exam (KL divergence 0.00104 per token, 21 tokens per answer).

**Models.** Old: Qwen2.5-1.5B-Instruct. New: `q8`, `q4` (blocks of 32 numbers as above), `up` (the public training mariklolik228/grpo-baseline-qwen2.5-1.5b-lora added exactly) and `up16` (the same merged and stored in bf16, its old version is `up`).
**Questions.** The public test set of GSM8K in its order, 1,319 questions (or the first 500, if the time on the chip isn't enough), answers of at most 320 tokens, temperature 0.7, 2 answers per question and version.

1. *Same truth.* In all four comparisons reading (pair form) and plain pairs differ by at most 3 standard errors of their difference; the mean of exp(l) is within 3 standard errors of 1 for q8 and up16.
2. *Known before grading.* The mean of tanh^2 tells the variance ratio (pair form against plain pairs) within a factor of 1.5 in all four comparisons.
3. *8 bits and merge, longer answers.* For q8 and up16 the pair form has at most half of the variance of plain pairs, and at most half of the variance with the same dice.
4. *The border.* For q4 there is little left to gain: the pair form keeps at least 0.7 of the variance of plain pairs, and reading only (2 stored) is worse than plain pairs.
5. *Watched test.* For q8, 1000 random orders, "not worse by more than d" (d = 3 points with 1,319 questions, d = 5 points with 500): the pair form says "fine" in at least 80% of the orders, plain pairs in at most 40%.

# Third exam: nine more public trainings, marks written before its first run

Written: December 22, 2026, 19:03:46. None of these nine trainings has been read, run or compared here yet. What was known when these marks were written: the full result of base to q8, and for the training of the first exam (`up`) how it reads the stored answers (spread of l 0.82). Because of that `up` doesn't count for these marks.

**Question.** How many real updates are close enough for reading? The old version is Qwen2.5-0.5B-Instruct as in the first exam, with its stored answers, the same 500 tasks, temperature and dice. New versions: nine public trainings of this model, added exactly (32 bits):
`t1` NeelContractor/grpo-qwen2.5-0.5b-gsm8k (school math, by reward), `t2` uygarkurt/Qwen2.5-0.5B-Instruct-xlam-mixed-grpo660-lora (tool calls, by reward), `t3` Hooshaai/Qwen2.5-0.5B-AsyncTensorRLHF (by reward), `t4` mavrii-dev/qwen2.5-0.5b-instruct-python-lora (Python, by examples), `t5` vika11222/qwen2.5-0.5b-family-agent (by preferences), `t6` Kishorekumar32/qwen2.5-0.5b-banking77-intent-lora (bank questions, by examples), `t7` MuzammilAhmad/banking77-qwen2.5-0.5b-lora (bank questions, by examples), `t8` abdul1977ghaffar/karachi-bus-query-parser (bus questions, by examples), `t9` wuyanzu4692/task-13-Qwen-Qwen2.5-0.5B-Instruct (purpose not stated).
They are all trainings of this model that lie on our disk, none was left out. Two answers per task are written by each of them, to compare with.

1. *Same truth.* For all nine, weighed pairs and plain pairs differ by at most 3 standard errors of their difference. For every training with chi-square (average of (e^l - 1)^2) below 2, reading only (covariance, 2 stored answers) and plain pairs differ by at most 3 standard errors as well.
2. *Known before grading, pairs.* For all nine, the average of tanh^2 tells the variance ratio (weighed against plain pairs) within a factor of 1.5.
3. *Known before grading, reading only.* For all nine, the range that is promised without grades, 0.98 * sqrt(chi-square / (2 * 500)), is within a factor of 1.3 of the measured range of the form with the middle value 1/2.
4. *Worth it.* For at least three of the nine, weighed pairs have at most half of the variance of plain pairs. (A guess: trainings by reward move a model little, trainings by examples move it far.)

# Fourth exam: a few new answers, marks written before its first run

Written: December 22, 2026, 21:06:07. After a strict reader's report the method was simplified. One formula now covers every number of new answers: with k stored answers per task and one new answer for a random share r of the tasks, every answer in hand counts with the weight w = (L - 1)/(k + r L), L = new/old. The low end is the sum of g w (every text that nobody has seen counts as a failure), the high end is the sum of (g - 1) w (as a pass), and the best guess uses the average grade of the other stored answers of the task as the middle value.
The answers are those of the first and the third exam, so they exist already, and their results are known. New is the formula: no grade has been put into it yet. What was looked at before: the error that is expected without grades (from reading alone) for these versions, and simulations with invented numbers.
Comparisons: all fifteen, k = 4 stored answers (first exam) or 2 (third exam), r = 0.1 and 0.25. The error is averaged over the choice of the tasks that get a new answer.

1. *Same truth.* In all fifteen comparisons, for both r, the best guess and plain pairs differ by at most 3 standard errors of their difference.
2. *Both ends.* In all fifteen comparisons the 95% range from the low to the high end, by reading alone, overlaps the 95% range of plain pairs.
3. *A plan before writing.* The error of the low end and of the high end with r = 0.1 and 0.25 is told from the stored answers alone (their grades and l; the new version's own answers are taken to have the mirrored law of l) within a factor of 1.5, in at least 13 of the 15 comparisons.
4. *A tenth of the words.* For the training of the first exam (spread 0.83) new answers for 10% of the tasks, together with the 4 stored ones, give a smaller error of the best guess than weighed pairs with a new answer for every task.
5. *When nearly all pass.* If the same texts are graded by the question "does the answer stop within 64 tokens?" (about 95% do), the best guess with r = 0.1 has at most half of the variance of plain pairs with a new answer for every task, for 8 bits and for 16-bit arithmetic. (Known from the reader's report when this was written: with this question reading 2 stored answers gives about +-0.5 and +-0.7 points, plain pairs +-2.3 and +-2.2.)

# Fifth exam: the truth, once. Marks written before its first run

Written: December 22, 2026, 21:06:07. Nothing of this exam has been run. The old version and the 8-bit version write 40 answers each to the same 500 tasks (other dice than before), the training of the first exam and the 16-bit arithmetic 10 each; everybody reads everybody's answers. All answers together tell the change much more exactly than any single test: that number is called the truth. The 40 stored answers are cut into 20 separate pairs, so every method is tried 20 times.

1. *Both ends hold.* The 95% range from the low to the high end, by reading 2 stored answers per task, contains the truth in at least 17 of 20 tries, for the 8-bit version, the 16-bit arithmetic and the training, each.
2. *The best guess.* For the 8-bit version and the 16-bit arithmetic its 95% range by reading alone contains the truth in at least 17 of 20 tries. (For the training, spread 0.83, no promise is made.)
3. *Honest errors.* For the 8-bit version the 20 best guesses scatter around the truth by 0.6 to 1.4 times the error that they state.
4. *A few new answers.* With 4 stored answers per task (10 separate tries) and new answers for a random 10% of the tasks, the range from the low to the high end contains the truth in at least 8 of 10 tries, for each of the three versions, and for the training the best guess scatters less than weighed pairs with a new answer for every task.
5. *Same truth without probabilities.* For the 8-bit version the plain difference of the 40 pairs with the same dice agrees with the truth from weighing within 3 standard errors of the difference.

# Sixth exam: two files that people load, two prompts that people change. Marks written before its first run

Written: December 22, 2026, 21:55:31. Nothing of this exam has been run or read by a model, and the two files have not been compared with the original yet. Known when this was written: our simple rounding to 4 bits (llama.cpp's old format Q4_0 for the big matrices) has the spread 3.83 and a KL divergence of 0.215 per token on these tasks; llama.cpp's documentation lists 0.031 per token for Q4_K_M with a model of 8 billion weights and other texts.
The old version is Qwen2.5-0.5B-Instruct with its 4 stored answers per task from the first exam, the same 500 tasks, temperature and dice. New versions:
`k4` the same model in the format Q4_K_M, made by llama.cpp's own code without an importance matrix (for this small model its rules give most matrices 5 bits, some 4, 6 or 8),
`awq` the official 4-bit file Qwen/Qwen2.5-0.5B-Instruct-AWQ,
`s1` the same weights with another system prompt: "You are a helpful assistant." instead of "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
`s2` the same weights with one sentence more in the system prompt: "Answer carefully and follow the requested format exactly."
Both files are read back as 32-bit numbers. Each new version writes 2 answers per task to compare with; the method uses the first.

1. *Same truth.* In all four comparisons the best guess with new answers for 10% of the tasks and plain pairs differ by at most 3 standard errors of their difference, and the range from the low to the high end by reading alone overlaps the 95% range of plain pairs.
2. *A plan before writing.* The error of the low and of the high end with r = 0.1 and 0.25 is told from the stored answers alone within a factor of 1.5, in at least 3 of the 4 comparisons.
3. *Better than simple rounding.* Both files stay closer to the original than our simple 4 bits (spread below 3.83), and the spread of `k4` is below 2.
4. *The dial helps.* In at least 2 of the 4 comparisons the range from the low to the high end with new answers for half of the tasks is narrower than the usual comparison with a new answer for every task.
5. *A small change of the prompt is a small change.* For `s1` the spread is below 1, and with new answers for 10% of the tasks the range from the low to the high end is narrower than the usual comparison with a new answer for every task.
