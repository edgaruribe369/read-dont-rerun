# What came out

The marks as they were written before the runs are in [MARKS.md](MARKS.md), unchanged. The times are those of our own computer; nobody outside has confirmed them. The task file was saved again at 16:27, after the first run; grading all stored answers again with it gives the same grades.

## First exam: 500 short tasks, Qwen2.5-0.5B-Instruct

Answers of at most 64 tokens, temperature 0.7, graded by a program. The marks were written at 16:18, the first real run started at 16:22. The low end, the middle value ½ and the self-normalized form were added after the first comparison was in, so they have no mark here.

| | computed in bf16 | 8 bits | merged, bf16 | 4 bits | a training | 3 bits |
|---|---|---|---|---|---|---|
| pass rate, old → new | 29.8% → 29.2% | 29.8% → 28.3% | 31.9% → 31.1% | 29.8% → 27.1% | 29.8% → 31.0% | 29.8% → 10.9% |
| tokens per answer | 21 | 21 | 22 | 21 | 21 | 21 |
| KL divergence per token | 0.00387 | 0.00104 | 0.00045 | 0.21511 | 0.01333 | 1.47985 |
| spread of ln(new/old) | 0.400 | 0.207 | 0.150 | 3.834 | 0.832 | 14.009 |
| average of new/old (should be 1) | 0.988 ± 0.017 | 1.000 ± 0.010 | 1.003 ± 0.007 | 0.730 ± 0.366 | 1.077 ± 0.207 | 0.011 ± 0.006 |
| **half of the 95% range, points** |  |  |  |  |  |  |
| two separate runs | ±5.65 | ±5.63 | ±5.76 | ±5.59 | ±5.70 | ±4.85 |
| pairs by task, one stored answer | ±4.61 | ±4.53 | ±4.85 | ±4.94 | ±4.82 | ±4.99 |
| pairs, temperature 0 | – | ±1.24 | ±1.04 | ±4.28 | ±2.50 | – |
| same, with stored drafts | – | ±1.24 | ±1.04 | ±4.28 | ±2.50 | – |
| pairs, same dice | ±2.16 | ±1.75 | ±1.64 | ±4.52 | ±3.14 | ±4.84 |
| stored drafts | ±2.13 | ±1.44 | ±1.61 | ±4.49 | ±2.80 | – |
| **reading only**, 2 stored, low end | ±1.16 | ±0.68 | ±0.53 | (±10.02) | (±3.42) | (±3.27) |
| **reading only**, 2 stored, best guess (covariance) | ±1.25 | ±0.74 | ±0.58 | (±8.47) | (±3.05) | (±0.33) |
| **reading only**, 2 stored, middle ½ | ±1.17 | ±0.69 | ±0.48 | (±25.94) | (±14.64) | (±3.27) |
| same, self-normalized (usual in off-policy evaluation) | ±1.02 | ±0.59 | ±0.44 | (±15.88) | (±7.29) | (±30.56) |
| **reading only**, 4 stored, best guess | ±0.69 | ±0.42 | ±0.35 | (±5.03) | (±1.81) | (±0.21) |
| **weighed pairs**, one stored answer | ±1.18 | ±0.68 | ±0.57 | ±4.60 | ±2.34 | ±4.99 |
| **weighed drafts** | ±1.13 | ±0.67 | ±0.58 | ±4.16 | ±1.86 | – |

In brackets: error bars of reading alone at a spread above ½. They can't be trusted, because rare answers with a large weight may be missing in the sample.

| | mark (written before the run) | result | |
|---|---|---|---|
| 1 | weighed and plain pairs agree, and the average of new/old is 1, within 3 standard errors | z within ±1.1; −0.0, +1.0 | met |
| 2 | reading 2 stored answers: variance at most 1/4 of plain pairs (8 bits, merge) | 0.027, 0.014 | met |
| 3 | weighed pairs: variance at most 1/2 of the same dice (8 bits, merge) | 0.15, 0.12 | met |
| 4 | 4 bits, weighed pairs: variance at most 0.8 of plain pairs | 0.87 | **missed** |
| 5 | this variance is known before grading, from the average of tanh², within a factor of 1.5 | factors 1.00 to 1.20 | met |
| 6 | watched test, 3 points: "fine" in ≥80% of the orders, plain pairs ≤20%, 3 bits ≤5% | 100%, 4%, 0% | met |
| 7 | two halves of the answers differ as much as the stated errors say (p>0.01) | p=0.26 (see below) | met |

Mark 7 was badly built. Its 20 numbers share answers, so the χ² law is only a rough guide, and p depends on how one cuts the answers into halves: 0.002 to 0.51 for 21 ways to do it. Flipping signs task by task needs no such law; it's possible for four of the cuts and gives 0.05 to 0.34. The fifth exam asks the question better.

## Second exam: longer answers

GSM8K, Qwen2.5-1.5B-Instruct, answers of at most 320 tokens; marks written at 17:45. Sealed: the run waits for the graphics chip.

## Third exam: nine more public trainings of the same small model

Judged from its stored answers; marks written at 19:03, before the first run. Change of the pass rate in points:

| what has changed | stored per task | spread | nothing written | 50 new answers | 250 new answers | 500 new answers | usual way, 500 new |
|---|---|---|---|---|---|---|---|
| training: no purpose stated (reward) | 2 | 0.00 | **0.0 to 0.0** | **0.0 to 0.0** | **0.0 to 0.0** | **0.0 to 0.0** | 0.0 ± 3.7 |
| training: no purpose stated | 2 | 0.12 | **−0.2 to +0.9** | **−0.2 to +0.9** | **−0.2 to +0.8** | **−0.2 to +0.7** | −0.5 ± 3.7 |
| training: school math (reward) | 2 | 0.32 | **0.0 to +4.0** | **+0.1 to +3.9** | **+0.4 to +3.8** | **+0.6 to +3.6** | +1.8 ± 3.9 |
| training: tool calls (reward) | 2 | 0.34 | **+0.9 to +2.8** | **+0.9 to +2.7** | **+0.9 to +2.3** | **+0.9 to +2.1** | +0.5 ± 3.8 |
| training: school math (reward) | 4 | 0.83 | +0.4 to +15.7 | **+0.5 to +7.8** | **+0.8 to +6.7** | **+1.0 to +6.3** | +1.3 ± 3.9 |
| training: Python (examples) | 2 | 1.60 | −4.5 to +13.1 | −3.7 to +9.1 | −2.4 to +5.3 | **−2.0 to +4.1** | +0.1 ± 3.8 |
| training: family agent (preferences) | 2 | 2.33 | −13.0 to +26.1 | −9.0 to +16.3 | −5.0 to +9.1 | −3.7 to +7.0 | +2.8 ± 4.0 |
| training: bank questions (examples) | 2 | 2.98 | −15.0 to +25.3 | −9.7 to +9.9 | −7.2 to +4.1 | **−6.2 to +2.1** | −1.7 ± 4.2 |
| training: bank questions (examples) | 2 | 5.97 | −21.3 to +38.3 | −15.9 to +7.7 | −10.5 to +0.2 | **−9.2 to −2.1** | −5.0 ± 4.3 |
| training: bus questions (examples) | 2 | 9.80 | −29.3 to +73.3 | −9.3 to +20.8 | −2.0 to +11.3 | **0.0 to +8.7** | +3.8 ± 4.5 |

| | mark (written before the run) | result | |
|---|---|---|---|
| 1 | weighed and plain pairs agree within 3 standard errors; so does reading where χ²<2 | z within ±1.7; z within ±1.3 | met |
| 2 | as mark 5 above, for all nine | factors 0.99 to 1.25 | met |
| 3 | the range of reading, ±0.98·√(χ²/(kn)), is known before grading within a factor of 1.3 | factors 0.98 to 1.08 | met |
| 4 | weighed pairs: variance at most 1/2 of plain pairs for at least three of the nine | 5 of 9 | met |

## Fourth exam: the dial

One formula for every number of new answers, with the answers of the first and the third exam; marks written at 21:06, before the grades met the formula. Ranges from the low to the high end, in points (bold: narrower than the usual way):

| what has changed | spread | nothing written | 50 new answers | 250 new answers | 500 new answers | usual way, 500 new |
|---|---|---|---|---|---|---|
| a training, merged in 16 bits | 0.15 | **−0.7 to −0.1** | **−0.7 to −0.1** | **−0.7 to −0.1** | **−0.7 to −0.1** | −0.8 ± 3.8 |
| 8 bits | 0.21 | **−0.9 to +0.5** | **−0.9 to +0.4** | **−0.9 to +0.4** | **−0.9 to +0.4** | −1.5 ± 3.5 |
| same weights, 16-bit arithmetic | 0.40 | **−1.0 to +2.5** | **−0.9 to +2.4** | **−0.9 to +2.2** | **−0.8 to +1.9** | −0.6 ± 3.6 |
| training: school math (reward) | 0.83 | +0.4 to +15.7 | **+0.5 to +7.8** | **+0.8 to +6.7** | **+1.0 to +6.3** | +1.3 ± 3.9 |
| 4 bits, simple rounding | 3.83 | −18.7 to +51.5 | −11.7 to +12.9 | −6.9 to +2.7 | **−5.7 to −0.5** | −2.6 ± 4.0 |
| 3 bits, simple rounding | 14.01 | −32.1 to +72.5 | −28.1 to +6.7 | −23.5 to −9.3 | **−22.6 to −14.5** | −18.9 ± 4.1 |

The same texts, graded by another question that nearly every answer passes (half widths):

| | answers that pass | usual way, 500 new | same dice, 500 new | both ends, nothing written | best guess, 50 new |
|---|---|---|---|---|---|
| 8 bits, solved? | 30% | ±3.5 | ±1.8 | ±0.7 | ±0.4 |
| 8 bits, stops within 64 tokens? | 95% | ±1.8 | ±0.9 | ±0.6 | ±0.3 |
| 16-bit arithmetic, solved? | 30% | ±3.6 | ±2.2 | ±1.7 | ±0.7 |
| 16-bit arithmetic, stops within 64 tokens? | 95% | ±1.6 | ±1.2 | ±1.7 | ±0.4 |

| | mark (written before the run) | result | |
|---|---|---|---|
| 1 | best guess and plain pairs agree within 3 standard errors in all 15 comparisons, r=0.1 and 0.25 | z within ±1.2 | met |
| 2 | the range of both ends by reading alone overlaps the range of plain pairs in all 15 | 15 of 15 | met |
| 3 | the plan gives the error of the low and the high end within a factor of 1.5 in at least 13 of 15 | 14 of 15 | met |
| 4 | training, s=0.83: best guess with 50 new answers sharper than weighed pairs with 500 (one stored) | ±2.06, ±2.34 | met |
| 5 | "stops within 64 tokens?", 50 new: at most 1/2 of the variance of plain pairs (8 bits, bf16) | 0.013, 0.042 | met |

## Fifth exam: the truth

40 answers per task from the old and the 8-bit version, 10 from two more; all together they tell the true change much more exactly than any test. Marks written at 21:06. Sealed: the run waits for the graphics chip.

## Sixth exam: two files that people load, two prompts that people change

The same model in the format Q4_K_M (made by llama.cpp's own code; its rules give most matrices of this small model 5 bits), the official 4-bit file in the AWQ format, and the same weights with two other system prompts: one without the sentence that names the model and its maker, one with the sentence "Answer carefully and follow the requested format exactly." at the end. Marks written at 21:55. Sealed: the run waits for the graphics chip.
