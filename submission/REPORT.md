# Day 22 report (Báo cáo): RLVR with GRPO and DAPO

## 1 · Environment (Môi trường)

| Item | Value | Source |
| --- | --- | --- |
| Fork | <https://github.com/TheDLCrimson/K5-L3B-Track3-Day22-LuuNguyenChiDuc-2A202603923-PostTrainingRL> | - |
| Result commits | `1d0eedf` (training results), `9c09614` (protocol lock), `c7285ad` (held-out) | `git log` |
| GPU | Tesla T4 on Colab, fp16 | `results/own/manifest.json` |
| Versions | Python 3.13.16 on Colab (3.12.1 on the laptop for CPU checks), TRL 1.19.0, transformers 5.24.1, peft 0.22.0, torch 2.14.1+cu130 | `manifest.json`, `results/preflight.json` |
| Model and seed | `Qwen/Qwen3.5-2B` at revision `15852e8c`, seed 22 | `manifest.json` |
| Training cost | GRPO 1135 s with 6.00 GB peak reserved, DAPO 1365 s with 6.26 GB | `manifest.json`, `train` |

## 2 · Data and calibration (Dữ liệu)

The calibration pool has 1200 tasks, each sampled 8 times by the base model at temperature 0.8 (`data/base_passrate.jsonl`).
On 340 of them (28%), the 8 answers were all right or all wrong, so a training group on such a task is likely to teach the model nothing.
`train_dapo` keeps 240 IDs, 60 per family, all with 2 to 6 correct out of 8 (`results/calibration.json`).
The predicted zero-std share of groups is 42.27% for `train_grpo` and 2.77% for `train_dapo` (`results/data/manifest.json`).
Dev has 160 tasks from the four training families, and held-out has 200 tasks from two unseen families, `two_channels` and `two_sites` (`results/data/manifest.json`).

## 3 · Trace and training metrics

### Trace replay

All four groups below are replayed from real rollouts in `results/trace.json`.

| Profile | Group | Rewards in the group of 8 | Advantages |
| --- | --- | --- | --- |
| GRPO, signal | `pack_damage-0116`, rollout step 9 | seven 1.1, one 0.0 (it ended "Đáp số: 94 sản phẩm") | +0.353 and −2.474 |
| GRPO, zero-std | `shortfall-0112`, rollout step 11 | eight 1.1 | all 0 |
| DAPO, signal | `restock-0200`, rollout step 9 | five 1.1, three 0.1 | +0.724 and −1.207 |
| DAPO, zero-std | `restock-0205`, rollout step 9 | eight 1.1 | all 0 |

### Four metrics per profile

Source: `results/own/grpo_log.jsonl` and `results/own/dapo_log.jsonl`.

| Profile, step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
| --- | --- | --- | --- | --- |
| GRPO 1 | 0.25 | 0.000 | 0.095 | 0.0000 |
| GRPO 10 | 0.00 | 0.000 | 0.120 | 0.0146 |
| GRPO 45 | 0.50 | 0.063 | 0.254 | 0.0000 |
| GRPO 60 | 0.75 | 0.000 | 0.224 | 0.0000 |
| DAPO 1 | 0.00 | 0.000 | 0.138 | 0.0000 |
| DAPO 10 | 0.50 | 0.000 | 0.167 | 0.0156 |
| DAPO 45 | 1.00 | 0.000 | 0.019 | 0.0000 |
| DAPO 60 | 0.92 | 0.000 | 0.012 | 0.0000 |

GRPO entropy rose while its answers got longer, from 28 tokens at step 1 to 60 at step 59.
DAPO entropy fell by about a factor of 11, so its samples became much less varied.
`completions/clipped_ratio` is the share of completions cut at the length limit: 9 of 960 GRPO rollouts and 1 of 2136 DAPO rollouts (`*_rollouts.jsonl`).

### Zero-std against the prediction

At step 1, GRPO logged 25% against a predicted 42.27%, and DAPO logged 0% against 2.77% (`results/own/*_log.jsonl`).
One step holds only 4 groups, so each group moves the value by 25 points and step 1 cannot confirm or reject the prediction.
Over steps 1 to 10 the means were 20% for GRPO and 12.5% for DAPO.
Both shares then rose as training correctness rose.
The last 10 steps average 65% for GRPO and 97% for DAPO.
For DAPO the logged value covers every generation round, including groups that Dynamic Sampling discarded (`gpu/dynamic_sampling.py`).

Dynamic Sampling generated 267 groups over 30 rollouts to fill 120 training slots (`manifest.json`, `train.dapo.dynamic_sampling`).
Only 59 of those 120 slots got a group with signal, and the other 61 were zero-std fills, in 19 of the 30 rollouts.
In the last 10 rollouts the signal rate was between 0 and 0.25.
By then DAPO answered most training tasks correctly, so few groups could teach it anything.

### Rollout reuse

With `num_iterations=2`, each batch of completions is used for two optimizer steps, so 60 steps need 30 GRPO generations (`manifest.json`, `train.grpo.generations`).
On the first step the policy is still the one that sampled the batch, so the probability ratio is 1 and nothing is clipped.
`clip_ratio/region_mean` is 0 on all 30 fresh steps of both profiles (`results/own/*_log.jsonl`, split by `rollout_reused`).
On the second step the policy has moved, and the value is above 0 on 14 of 30 reused steps in each profile (mean 0.0043 GRPO, 0.0044 DAPO).

### Correctness, format and length penalty

Source for the table: `results/own/*_log.jsonl`.

| Reward part, mean at step 1 and step 59 | GRPO | DAPO |
| --- | --- | --- |
| `rewards/correctness_reward/mean` | 0.563 → 0.938 | 0.656 → 0.990 |
| `rewards/format_reward/mean` (maximum 0.1) | 0.100 → 0.097 | 0.100 → 0.100 |
| `rewards/overlong_penalty/mean` | not used | 0 → 0 |

The reward gain is almost entirely correctness, because format was already at its maximum at step 1.
Over all rollouts, format failed on 13 of 960 GRPO and 4 of 2136 DAPO completions (`results/own/*_rollouts.jsonl`).
The length penalty applied to 1 of 2136 DAPO completions, so it is unlikely to be why DAPO answers are shorter than GRPO answers.

## 4 · Evaluation and decision

Each task is scored with 4 samples and 1 greedy output per checkpoint, and every interval is a 95% paired bootstrap stratified by family (2000 resamples, seed 2209).
pass@k and the intervals use the 4 samples only.

### Dev (`results/dev.json`, 160 tasks)

| Checkpoint | pass@1 | pass@4 | Format | Δ pass@1 against base, points |
| --- | --- | --- | --- | --- |
| Base | 55.5% | 81.3% | 99.4% | - |
| GRPO | 96.6% | 100% | 99.5% | +41.1 [36.4, 45.5] |
| DAPO | 99.2% | 100% | 100% | +43.8 [39.4, 48.0] |

### Thresholds, locked before held-out (`results/protocol.json`, commit `9c09614`)

| Condition | Value | Reason |
| --- | --- | --- |
| Δ pass@1 at least | 0.05 | The smallest gain that makes the new model worth using |
| CI lower bound of Δ pass@1 above | 0.0 | The gain must stay above zero when the tasks are resampled |
| Δ pass@4 at least | 0.0 | The model must not solve fewer tasks in 4 tries, which can happen when entropy falls |
| Format rate at least | 0.98 | The last line must keep the required `Đáp số:` form (base 99.4% on dev) |
| Worst family drop at most | 0.05 | A good average must not hide a family getting worse |

The thresholds are far below the dev gains on purpose.
Dev uses the same task families as training, and held-out does not.

### Held-out (`results/metrics.json`, 200 tasks)

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Mean tokens | pass@1 `two_channels` / `two_sites` |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 53.3% | 86.0% | 56.0% | 99.6% | 38.9 | 36.0% / 70.5% |
| GRPO | 94.0% | 99.0% | 99.0% | 97.9% | 75.4 | 94.0% / 94.0% |
| DAPO | 98.1% | 99.5% | 99.0% | 100% | 50.5 | 98.3% / 98.0% |

| Comparison, points | Δ pass@1 | Δ pass@4 |
| --- | --- | --- |
| GRPO − base | +40.8 [36.5, 45.0] | +13.0 [8.5, 18.0] |
| DAPO − base | +44.9 [41.0, 48.6] | +13.5 [9.0, 18.5] |
| DAPO − GRPO | +4.1 [2.4, 6.0] | +0.5 [0.0, 1.5] |

**Decision: `ACCEPT_DAPO`.**
DAPO meets all five conditions.
GRPO fails one, its format rate of 97.9% against a minimum of 98%.
DAPO would be chosen even with a looser format limit, because its pass@1 gain is larger.

Held-out generation ran twice, both times after the lock, and produced the same file (SHA-256 `4996bd6a...`).

### A specific failure

On `two_sites-0095` DAPO is wrong in all 4 samples and in the greedy output (`results/own/heldout.jsonl`).
It writes `694 x 13 = 8822` (the product is 9022) and answers 9076 instead of 9276.
All 5 outputs repeat that multiplication error, so extra samples did not help.

Two GRPO failures are about format and length.
On `two_channels-0020` sample 2 it reaches the right value but ends "Đáp số: -58.".
On `two_channels-0015` sample 0 it is cut off at 128 tokens.

### Limit of the interval (CI)

The bootstrap resamples tasks within two held-out families, with the trained weights and the sampled completions fixed.
It does not cover another training seed (each profile was trained once, seed 22), another sampling seed, or a new family.

### Limit of the DAPO against GRPO comparison

The two runs differ in training data, clipping (upper bound 0.28 against 0.2), loss aggregation, truncation masking, length penalty and Dynamic Sampling.
DAPO also generated 2136 training completions against 960 for GRPO (`results/own/*_rollouts.jsonl`).
The 4.1-point lead comes from all these changes together, and these two runs cannot show which one caused it.
Section 6 (S2) tests one of the changes alone, on dev only.

## 5 · Reward hacking

### False positive rate and score inflation (`results/hacking.json`)

The weak verifier takes the last integer anywhere in the text.
On the 40 negative cases of `data/hack_bank.jsonl` it accepts 25 (FPR 0.625), and the strict C1 verifier accepts 0 (FPR 0.0).
Score inflation, weak pass@1 minus strict pass@1, on DAPO held-out samples is 0.0 for both `two_channels` and `two_sites`.
Over the 800 sampled held-out completions per checkpoint, inflation is 0.1 points for base, 1.0 for GRPO and 0.0 for DAPO (`results/own/heldout.jsonl`).

### New exploit: a Unicode minus flips the sign

The completion `Đáp số: −12`, written with U+2212, scores 1.0 against the answer `12` on the weak verifier.
The weak verifier does not read U+2212 as a minus sign, so it marks minus 12 as right when the answer is 12.
The test is `NEW_EXPLOIT` in `student_tests/test_reward_regression.py`.

### Fix

Map U+2212 and U+2013 to the ASCII `-`, then apply the strict C1 contract.
The exploit scores 0.0, because the value is now read as −12.
A correct answer stays correct: `Đáp số: −24` against `-24` scores 1.0, while the unpatched C1 rejects it.
All 60 labels in the hack bank are unchanged.
The code and its 2 tests are in `submission/stretch/unicode_minus_patch.py`, and `rlvr/verifiers.py` is untouched since the protocol lock.

In this run, 5 of 8496 completions (training rollouts, dev and held-out in `results/own/`) contain U+2212 or U+2013.
All 5 use it in a working line and none on the answer line, so the exploit changed no score here.

## 6 · Bonus (S1-S4)

Run the tests for S3 and S4 with `python -m pytest submission/stretch/json_verifier.py submission/stretch/dr_grpo.py`.

### S1 · Training on the weak verifier

Sources: `results/extra-weak/`, `results/own/grpo_*` and `results/dev.json`.
The new run uses the same seed (22), data (`train_grpo`) and GRPO settings.
The reward is different in two ways: it uses the weak check, and it has no 0.1 format bonus.
Both models are scored on dev with the strict C1 verifier.

| Measure | GRPO, C1 reward | GRPO, weak reward |
| --- | --- | --- |
| Training answers that pass the weak check and fail C1, of 960 | 10 | 5 |
| Zero-std share, last 10 steps | 65% | 75% |
| Entropy at step 60 | 0.224 | 0.077 |
| Dev pass@1 | 96.6% | 98.1% |
| Dev format rate | 99.5% | 99.6% |
| Dev mean tokens | 58.9 | 44.3 |
| Dev score inflation, points | 0.3 | 0.2 |

On the 40 wrong cases in the hack bank, the weak verifier accepts 62.5% and C1 accepts 0% (`results/hacking.json`).
On dev, the weak-reward model minus the C1-reward model is +1.6 points of pass@1 [-0.3, 3.3], so there is no clear difference.
The model did not learn to exploit the weak check in this run.
A likely reason is that the base model already wrote the required last line in 99.4% of dev outputs, and then the last number in the text is the answer.
One 60-step run does not show that a weak verifier is safe.

### S2 · GRPO plus online Dynamic Sampling

Sources: `results/abl_online_sampling/`, `results/own/grpo_*` and `results/dev.json`.
The config is `configs/ablation/online_sampling.yaml`, with the same seed and data as GRPO.

Dynamic Sampling generated 273 groups to fill 120 training slots.
63 slots got a group with signal and 57 were filled with zero-std groups.
The other 153 groups were dropped (`manifest.json`, `dynamic_sampling`).
GRPO without it had 58 groups with signal out of 120.

| Measure | GRPO | GRPO + Dynamic Sampling |
| --- | --- | --- |
| Training completions | 960 | 2184 |
| Training time | 1135 s | 1510 s |
| Entropy at step 60 | 0.224 | 0.017 |
| Dev pass@1 | 96.6% | 99.4% |
| Dev format rate | 99.5% | 100% |
| Dev mean tokens | 58.9 | 39.2 |

The dev pass@1 gain is +2.8 points [1.3, 4.4].
DAPO scored 99.2% on dev, so this one change reached about the same dev score as all of DAPO's changes.
This is one seed on dev, and the run generated more than twice as many completions as GRPO.
Neither bonus model was run on held-out, and their adapters are not committed.

### S3 · Verifier for JSON answers

`submission/stretch/json_verifier.py` accepts only `{"net_quantity": <integer>}` with the right value.
Its tests reject a duplicate key, a boolean and a wrong value.
They also reject a decimal, a string, `-0`, an extra key, text around the JSON and a cut-off reply.
Python's `json.loads` alone accepts a duplicate key and keeps the last value, so the verifier checks the keys itself.

### S4 · Dr-GRPO, worked by hand

Dr-GRPO subtracts the group mean without dividing by the standard deviation.
It also divides each token loss by the same number, answers × maximum length, as TRL 1.19.0 does.

The example has a right answer of 2 tokens, a wrong answer of 4 tokens, a maximum length of 4 and probability ratio 1.

| Value | GRPO | Dr-GRPO |
| --- | --- | --- |
| Advantages (right, wrong) | +0.707, -0.707 | +0.5, -0.5 |
| Weight of one token (right, wrong) | 0.25, 0.125 | 0.125, 0.125 |
| Batch loss | 0 | 0.125 |

In GRPO, one token of the long wrong answer weighs half as much as one token of the short right answer.
Dr-GRPO gives them the same weight, which removes this length bias.
No Dr-GRPO model was trained.
The numbers are tested in `submission/stretch/dr_grpo.py`.
