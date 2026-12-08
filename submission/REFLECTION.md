# Day 22 reflection (Phản tư)

## 1 · Zero-std groups at p̂ = 0.95 and G = 8

The probability is p^8 + (1−p)^8 = 0.95^8 + 0.05^8 = 0.6634.
In such a group every reward equals the group mean, so every advantage is 0 and the policy gradient is exactly 0.
With beta = 0 there is no KL term to add anything, although Adam momentum from earlier steps can still move the weights.

The logs are close to the formula (`results/own/manifest.json`, `last5` of each profile).
GRPO's last five steps have training correctness 0.9625, which predicts 0.737, and `frac_reward_zero_std` is 0.80.
DAPO's have 0.9875, which predicts 0.904, and the log shows 0.933.
For DAPO that correctness comes from the last sampling round only, so its comparison is rough.
The logged values are a bit higher.
That fits tasks of different difficulty: a mix of easy and hard tasks gives more all-right or all-wrong groups than one shared p.

## 2 · Format or correctness?

Correctness.
P(correct | passes the C1 format), over the sampled held-out completions (`results/own/heldout.jsonl`):

| Checkpoint | Passes C1 format, of 800 | P(correct \| C1) |
| --- | --- | --- |
| Base | 796 | 53.5% (426/796) |
| GRPO | 779 | 96.5% (752/779) |
| DAPO | 800 | 98.1% (785/800) |

Base already followed the format almost always, so format could add at most 0.5 points to it, while accuracy among well-formed answers rose by more than 40 points.

## 3 · pass@1 against pass@4

pass@1 is the chance that one sample is right, and pass@4 is the chance that at least one of four is right.
A model with varied outputs can have a low pass@1 and still a high pass@4.
A model whose outputs barely vary repeats the same right or wrong answer.
So a low-entropy checkpoint can lead on pass@1 and fall behind on pass@4.

Here the order did not flip on held-out (`results/metrics.json`).

| Checkpoint | pass@1 | pass@4 | Gap, points |
| --- | --- | --- | --- |
| Base | 53.3% | 86.0% | 32.7 |
| GRPO | 94.0% | 99.0% | 5.0 |
| DAPO | 98.1% | 99.5% | 1.4 |

DAPO's lead over GRPO drops from 4.1 points on pass@1 to 0.5 points on pass@4 (CI [0.0, 1.5]).
DAPO's entropy of 0.012 at step 60 (against 0.224 for GRPO, `results/own/*_log.jsonl`) matches what happens on `two_sites-0095`, where all four samples give the same wrong product.

## 4 · Is DAPO − GRPO different from 0, and how many tasks for 3 points?

The 95% CI is [+2.4, +6.0] points (`results/metrics.json`), so it does not contain 0.

The per-task paired difference in pass@1 has a standard deviation of 0.130 over 200 tasks (`results/own/heldout.jsonl`), with DAPO better on 35, worse on 6 and tied on 159.
The standard error is 0.130 / √200 = 0.0092, so 1.96 standard errors is about 1.8 points.

For a 95% half-width of 3 points, n = (1.96 × 0.130 / 0.03)², about 72 tasks.
For 80% power to detect a true 3-point difference, n = ((1.96 + 0.84) × 0.130 / 0.03)², about 147 tasks.
This assumes independent tasks from the same families, the same standard deviation on new tasks and a normal approximation.
It ignores training-seed variation, which more tasks cannot reduce.

## 5 · Everything changed at once

With this data and seed 22, DAPO with all its changes beat GRPO by 4.1 points on held-out.
It cannot say which change did it.
One change was then tested alone (REPORT section 6, S2).
GRPO plus online Dynamic Sampling reached 99.4% dev pass@1 against 96.6% for GRPO, +2.8 points [1.3, 4.4] (`results/abl_online_sampling/dev.jsonl`, `results/dev.json`).
That is one seed on dev, with more than twice as many training completions.
The truncation mask and the length penalty each acted on only 1 of 2136 DAPO completions (`results/own/dapo_rollouts.jsonl`), so they are unlikely to be the main cause.

**Next controlled experiment, on dev only:** repeat the S2 comparison with more seeds, and run `configs/ablation/offline_sampling.yaml`, which is GRPO trained on `train_dapo`.
In that run only the training data differs from GRPO.
Train both with the same three seeds and compare pass@1 with the same paired, family-stratified bootstrap.
If the gap to DAPO mostly closes, calibrated data explains it, and if not, test `token_loss.yaml` and `clip_higher.yaml` one at a time.
Dev scores are already close to 100% (96.6% and 99.2%, `results/dev.json`), so compare at an earlier step.
At step 10 the training reward was still about 0.8 of 1.1 (`results/own/*_log.jsonl`).

## 6 · Training on the weak verifier

The warning sign is a growing gap between the weak score and the strict C1 score (score inflation), with a falling format rate.
Rising length and extra numbers or text after the answer are early signs.
On the hack bank the weak verifier accepts 62.5% of wrong cases and C1 accepts none (`results/hacking.json`).
Even with C1 as the training reward, 8 of 800 sampled GRPO held-out answers pass the weak verifier and fail C1, which is 1.0 point of inflation (`results/own/heldout.jsonl`).
Of those 8, 4 were cut off at 128 tokens, 2 put a period after the number and 2 dropped the answer line.
A model trained on the weak verifier did not exploit it in 60 steps: 5 of 960 training answers passed only the weak check (REPORT section 6, S1).

A rising training reward only shows that the model satisfies the verifier it is trained against, on the training tasks.
Check with a separate strict verifier on unseen tasks before saying anything about real accuracy.

## 7 · RLVR, SFT or DPO

| Method | Choose it when | Signal to collect | Example |
| --- | --- | --- | --- |
| RLVR | A program can decide whether an output is right | Pass or fail from a verifier on each sample | Integer answers, unit tests, schema validation |
| SFT | Good outputs can be written down and the model should copy their form | Prompt and reference answer pairs | Reply templates, extraction into a fixed format |
| DPO | There is no checker or single right answer, but one output can be judged better than another | Chosen and rejected pairs | Tone and helpfulness from user choices or edits |

This lab's task fits RLVR because the answer is one integer that code can check, and DAPO raised held-out pass@1 from 53.3% to 98.1% with that signal (`results/metrics.json`).
A weak verifier rewards wrong answers, so measure its false positive rate before training on it.

## AI use declaration (Khai báo AI)

| Tool | Used for | How it was checked |
| --- | --- | --- |
| Claude Code (Anthropic Claude) | Drafting the CPU modules, tests, bonus code, thresholds, report and reflection; explaining the concepts at each checkpoint; research into TRL 1.19.0 behaviour; checking the code and analysing the run logs | The lab's tests at each checkpoint, `check-run` and trace replay on my own T4 run, and `submit-check`. I ran the GPU training and generation on Colab and committed each checkpoint myself. |
