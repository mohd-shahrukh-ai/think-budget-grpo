# Think Fast, Think Slow: Can GRPO Teach a Small LLM to Reason on a Token Budget?

**Mohd Shahrukh** — XAI508 Natural Language Processing (Prof. Anh Tong), Korea University — Final project

All numbers in this report are read from files in `results/` (evaluation) and `runs/` (training logs).
Greedy decoding; GSM8K test questions 0–499; one seed (42).

---

## Abstract

Reasoning models often "overthink", and every token costs time and money. I ask whether GRPO with verifiable
rewards can teach a small non-reasoning model, Qwen2.5-0.5B-Instruct (LoRA), to follow a thinking budget written in
the prompt. On GSM8K I compare a no-budget-reward control (λ=0), a ceiling and a target penalty (λ=0.5), and an
uncapped-target ablation, evaluated at budgets 50–400. The base model ignores the budget (328–356 tokens at every
B) and loses 17 accuracy points (48.2 % → 31.2 %), largely because it mistakes "tokens" for problem quantities. Any
GRPO run repairs this (≈ 50 %). The ceiling reward makes answers 2.5× shorter than the base model's (122 vs 309
tokens) for a non-significant −3.3 points, and the uncapped target gives 50.2 % at 176 tokens. However, **no 0.5 B run
conditions its length on B** (slope ≤ 0.02 tokens per budget token). Capped penalties give no signal at tight
budgets. Without the cap, the 0.5 B model learns one compromise length rather than reading the budget. A capacity
test changes this: with the same uncapped reward, **Qwen2.5-1.5B-Instruct does learn budget-conditional length**
(73 → 236 tokens from B = 50 to 200; slope 1.13 within the training range, against 0.04 at 0.5 B). A 1.5 B λ=0
control (slope 0.15) shows that the budget reward, not RL in general, causes it. The price is accuracy at tight
budgets: 55 % at B = 50 against the control's 76 % (one seed per run).

---

## 1 Introduction

Chain-of-thought prompting (Wei et al., 2022) and reinforcement-learned reasoning have made language models much
better at multi-step problems, but they pay for it in tokens. Each reasoning token costs inference time, memory
and money. Reasoning models are known to *overthink*: they produce long derivations even when a problem needs two
arithmetic steps. A user, or a serving system, would like to *control* this cost: spend few tokens when the
budget is tight and more when accuracy matters. The simplest interface is to write the budget into the
prompt.

This project studies whether that interface can be learned by a **small (0.5 B) non-reasoning instruct model**
with **GRPO and verifiable rewards** (lecture L8), using LoRA (L7) so that the experiment fits on one consumer
GPU. I ask five research questions:

* **RQ1** — Does the base model follow a budget written only in the prompt?
* **RQ2** — Does GRPO with a budget-aware reward teach it to follow the budget?
* **RQ3** — How much accuracy does a tight budget cost (accuracy vs budget, Pareto view)?
* **RQ4** — Is it the *budget reward* that teaches this, or RL in general (λ=0 control)?
* **RQ5** — Does the trained model use more tokens on harder problems?

The closest prior work is **L1** (Aggarwal & Welleck, 2025), which trained a 1.5 B *reasoning* model with RL to
match a length given in the prompt and reported precise length control. I study a 4× smaller *non-reasoning*
instruct model, add a no-budget-reward control, compare a ceiling and a target penalty, and analyse why length
control does or does not emerge. My main findings are mixed, and I report them as they are:

1. The base model does not follow prompt budgets at all, and the budget sentence *hurts* it (−17 accuracy points),
   mainly through *budget leakage*: it treats "B tokens" as a quantity in the math problem.
2. Any GRPO run, even without a budget reward, removes the leakage and restores accuracy under budget prompts.
3. The ceiling reward makes the model **uniformly** short (2.5× fewer tokens, −3.3 points, not significant), which
   is a useful efficiency result. But neither reward teaches budget *conditioning*: the length barely depends on B.
4. The penalty cap saturates at tight budgets and removes the learning signal exactly where it is needed. An
   ablation without the cap restores the signal and gives the best accuracy–cost point (50.2 % at 176 tokens), but
   still no budget conditioning: the model learns one compromise length instead of reading B.
5. Model size matters (§6.6). The same uncapped reward on a 1.5 B model produces clear budget conditioning
   inside the training range (slope 1.13 tokens per budget token for B = 50–200). A 1.5 B λ=0 control (slope 0.15)
   attributes this to the budget reward. Accuracy now rises with the budget (55 % at B = 50, 73–78 % at B ≥ 100),
   while the control stays at ≈ 76 % everywhere with ≈ 154 tokens.

## 2 Background

**Chain of thought and decoding (L5).** Asking a model to "reason step by step" improves arithmetic word-problem
accuracy (Wei et al., 2022). The number of generated tokens is a direct cost: latency and price grow linearly
with output length. I use greedy decoding at evaluation, so results are deterministic.

**GSM8K** (Cobbe et al., 2021) contains grade-school math word problems with numeric answers. Its reference
solutions annotate each arithmetic step as `<<a*b=c>>`, which I use as a difficulty proxy (RQ5).

**RL with verifiable rewards and GRPO (L8).** When an answer can be checked automatically, the reward can be
computed by a program instead of a learned reward model. GRPO (Shao et al., 2024) samples a *group* of G answers
per prompt and uses each answer's reward relative to its group's mean (and std) as its advantage, so no value
network is needed. Liu et al. (2025) showed that the standard GRPO loss divides each answer's loss by its own
length, which biases the model's response length. Their **Dr. GRPO** variant normalises by a constant instead. In a
study *about* length this matters, so I use the Dr. GRPO loss.

**LoRA (L7).** LoRA (Hu et al., 2021) freezes the pretrained weights and learns low-rank updates `W + BA`. It cuts
the number of trainable parameters and the optimizer memory, and it lets one model serve both the base and the
adapted behaviour (my demo switches the adapter off for the base column). L7 contrasted SFT, which imitates
demonstrations, with RL, which optimises a reward. Length control is a natural RL target because the reward
(token count vs budget) is verifiable and no length-annotated demonstrations exist.

**L1** (Aggarwal & Welleck, 2025) introduced *Length-Controlled Policy Optimization*: the prompt says "think for
N tokens" and the reward combines correctness with a penalty on |n − N| (L1-Exact) or on exceeding N (L1-Max).
They report that a 1.5 B reasoning model learns to follow the requested length closely. My "exact" and "max"
modes mirror these two variants.

## 3 Method

### 3.1 Prompt

System: `You are a careful math solver.`
User (budget B):

```text
<question>

You have a thinking budget of B tokens. Reason step by step but keep your whole response within B tokens,
then write the final answer on the last line as: #### <number>
```

Without a budget, the second paragraph is `Reason step by step, then write the final answer on the last line
as: #### <number>`. Training budgets are sampled per example from {50, 100, 150, 200, 250} (seeded).
Response length n is always counted with the model's own tokenizer, by **one shared function** used for the
reward, the evaluation and the demo.

### 3.2 Rewards

| reward | value | purpose |
|---|---|---|
| correctness | 1.0 if the final answer equals the gold answer (abs(p − g) < 1e-4), else 0 | solve the problem |
| format_ok | 0.2 if a final answer marker with a number is present | keep the answer parseable |
| budget | −λ · min(1, pen(n, B)), only if λ > 0 (no `min` in the uncapped ablation) | follow the budget |

with pen = max(0, n−B)/B in **max (ceiling)** mode and |n−B|/B in **exact (target)** mode. Dividing by B makes λ
mean the same thing at every budget; the cap at 1 stops one runaway answer from dominating a group's advantages.

**Answer format (a deviation found before training).** The prompt asks for `#### <number>`, but the base model
prefers `\boxed{N}`. A probe sampled like GRPO rollouts (`probe_format.py`; 128 training prompts × 4 answers,
T = 0.9, max 320 tokens; `results/analysis/format_probe.json`) found `####` followed by a number in only **2.1 %**
of answers (11/512) but `\boxed{` in **27.0 %**. With a `####`-only parser, only **8.6 %** of GRPO groups (11/128)
would receive any correctness or format reward variance, and only 1.0 % of answers would count as correct (the
lenient parser finds 32.8 % correct). GRPO would have had almost no correctness signal.
The "strict" parser therefore accepts **either** `#### N` **or** `\boxed{N}`, whichever comes last, which gives
signal in 62.5 % of groups. The prompt and rewards are unchanged. "Strict" in this report means this two-marker
parser; "lenient" falls back to the last number in the text.

### 3.3 Four design choices

1. **Budget as a ceiling (default).** Under budget is free; a shorter correct answer is never punished. The
   target mode (L1-Exact style) is evaluated as an alternative.
2. **Dr. GRPO loss** (`loss_type="dr_grpo"`), so that the loss does not favour long or short answers through
   per-answer length normalisation.
3. **No masking of truncated answers** (`mask_truncated_completions=False`). Answers cut at the generation limit
   are over budget by construction; masking them would hide exactly the behaviour I want to penalise.
4. **LoRA + small KL** (β = 0.02). A small KL keeps the policy near the instruct model's language while still
   allowing behavioural change.

### 3.4 Runs

| run | budget reward | λ | mode | penalty cap |
|---|---|---|---|---|
| `base` | — (no training) | — | — | — |
| `lam0` | none (control: budget in the prompt, never rewarded) | 0 | — | — |
| `lamA` | ceiling | 0.5 | max | 1 |
| `lamA_exact` | target | 0.5 | exact | 1 |
| `lamA_exact_nocap` (ablation) | target, **uncapped** | 0.5 | exact | none |
| `base15` (capacity test) | — (Qwen2.5-1.5B-Instruct, no training) | — | — | — |
| `q15_lam0` (capacity test, control) | none (as lam0, on Qwen2.5-1.5B-Instruct) | 0 | — | — |
| `q15_exact_nocap` (capacity test) | as lamA_exact_nocap, on Qwen2.5-1.5B-Instruct | 0.5 | exact | none |

A planned λ=1.0 ceiling run (`lamB`) was **cancelled**. Because shortness is never penalised under a ceiling, a
larger λ could only make the model more uniformly short, which lamA's training already showed. It was replaced
by the target-mode run `lamA_exact`. The optional long "full" preset (≈ 10 GPU-hours estimated) was skipped for
the reasons given in §6.3, and the uncapped ablation was run instead. The three 1.5 B runs were added afterwards as
a capacity test (§6.6).

## 4 Experimental setup

**Model and data.** `Qwen/Qwen2.5-0.5B-Instruct` (494 M parameters), bf16; for the capacity test (§6.6)
`Qwen/Qwen2.5-1.5B-Instruct`. Both models use the same tokenizer, so token counts and budgets are directly comparable. Training prompts come from the GSM8K
`main` train split (7 473 problems, shuffled with seed 42); 250 steps × 8 prompts cover about 26 % of it (epoch
0.26). Evaluation uses the first 500 problems of the test split, under the no-budget prompt and budgets
{50, 100, 150, 200, 300, 400}: 3 500 generations per model. Budgets 300 and 400 lie outside the training range.

**Hyperparameters** (from `runs/<run>/run_args.json`, identical for all trained runs except λ/mode/cap):

| | |
|---|---|
| GRPO | Dr. GRPO loss, G = 4 answers per prompt, 32 answers per step (16 per device × 2 accumulation), 250 steps, 1 policy update per batch, clip ε = 0.2, rewards scaled by the group std (TRL default) |
| sampling | temperature 0.9, top-p 1.0, no top-k, no repetition penalty, max 320 new tokens |
| optimisation | AdamW, lr 4e-5, cosine schedule, 12 warm-up steps, KL β = 0.02, bf16, gradient checkpointing, seed 42 |
| LoRA | r = 16, α = 32, dropout 0.05, on q, k, v, o, gate, up, down projections |
| evaluation | greedy, max 700 new tokens (far above every budget, so overshoot is *measured*, not hidden), HF `generate`, batch 128 |

**Software and hardware.** torch 2.14.0 (CUDA 12.6), transformers 5.26.0, TRL 1.19.0, PEFT 0.22.0, one NVIDIA RTX
3090 (24 GB; peak use ≈ 3.4 GB for 0.5 B and 6.3 GB for 1.5 B training). vLLM could not be used: the current wheel requires CUDA 13, newer than the
server's driver (535 / CUDA 12.2). All generation therefore used Hugging Face `generate`.

**Compute.** Training took 1.54 h (lam0), 1.33 h (lamA), 1.55 h (lamA_exact), 1.51 h
(lamA_exact_nocap), and 1.82 h each for the 1.5 B runs q15_exact_nocap and q15_lam0; each evaluation took
6–11 min. Total: **10.67 GPU-hours logged** in the timing files, plus ≈ 0.3 h of short tests and demo checks,
≈ 11.0 RTX-3090 hours in all (`results/analysis/compute.json`).

**Metrics.** Accuracy (strict parser), format rate, mean / median / p90 tokens, **within-budget** = share of
answers with n ≤ B (the main adherence metric), and, for RQ4, the **budget sensitivity**: the OLS slope of
response tokens on B over all budgeted samples (1.0 would mean the length moves one-for-one with the budget, 0 that
it ignores B), its Pearson correlation, and 95 % bootstrap CIs over questions (paired between runs, 2 000
resamples). Accuracy differences also get paired bootstrap CIs; with 500 questions the standard error of one
accuracy is ≈ 2.2 points.

## 5 Results

Table 1 lists the main numbers (`figures/results_table.md`). Figures 1–4 show accuracy, length, adherence and
the accuracy–cost trade-off. Sections 5.1–6.5 and Figures 1–7 cover the 0.5 B model. The 1.5 B capacity test is in
§6.6 (Table 4, Figure 8); its per-budget rows are at the end of `figures/results_table.md`.

**Table 1.** Accuracy, mean tokens and within-budget share per run and budget (500 GSM8K test questions, greedy).

| run | budget | accuracy % | mean tokens | within budget % | format % |
|---|---:|---:|---:|---:|---:|
| base | none | 48.2 | 309.2 | — | 90.0 |
| base | 50 | 33.2 | 328.2 | 0.0 | 72.0 |
| base | 100 | 32.0 | 341.4 | 0.2 | 70.0 |
| base | 150 | 30.0 | 348.5 | 1.8 | 74.4 |
| base | 200 | 31.6 | 346.2 | 11.0 | 73.2 |
| base | 300 | 29.6 | 353.2 | 39.6 | 75.6 |
| base | 400 | 30.8 | 356.1 | 70.0 | 73.8 |
| lam0 | none | 49.8 | 237.6 | — | 99.2 |
| lam0 | 50 | 49.4 | 213.0 | 0.0 | 99.2 |
| lam0 | 100 | 49.2 | 215.2 | 0.6 | 99.4 |
| lam0 | 150 | 51.4 | 215.6 | 16.0 | 99.8 |
| lam0 | 200 | 49.0 | 211.8 | 50.0 | 99.8 |
| lam0 | 300 | 51.4 | 214.6 | 88.6 | 99.6 |
| lam0 | 400 | 50.4 | 213.2 | 98.6 | 99.6 |
| lamA | none | 46.0 | 158.5 | — | 99.0 |
| lamA | 50 | 44.6 | 117.9 | 3.2 | 98.8 |
| lamA | 100 | 44.8 | 120.5 | 42.0 | 98.8 |
| lamA | 150 | 44.6 | 123.2 | 76.0 | 99.0 |
| lamA | 200 | 45.0 | 123.1 | 91.0 | 99.4 |
| lamA | 300 | 45.6 | 125.0 | 99.2 | 99.0 |
| lamA | 400 | 44.6 | 125.3 | 99.6 | 99.4 |
| lamA_exact | none | 49.8 | 240.9 | — | 98.8 |
| lamA_exact | 50 | 50.0 | 223.1 | 0.0 | 99.4 |
| lamA_exact | 100 | 49.4 | 221.4 | 0.4 | 99.4 |
| lamA_exact | 150 | 51.0 | 225.1 | 12.8 | 99.2 |
| lamA_exact | 200 | 49.2 | 223.5 | 42.2 | 99.0 |
| lamA_exact | 300 | 49.8 | 222.5 | 88.2 | 99.0 |
| lamA_exact | 400 | 50.2 | 221.8 | 98.4 | 99.6 |
| lamA_exact_nocap | none | 48.0 | 182.7 | — | 99.6 |
| lamA_exact_nocap | 50 | 48.8 | 172.1 | 0.0 | 99.0 |
| lamA_exact_nocap | 100 | 50.4 | 173.9 | 7.0 | 99.4 |
| lamA_exact_nocap | 150 | 50.6 | 175.8 | 39.2 | 99.6 |
| lamA_exact_nocap | 200 | 50.6 | 178.2 | 70.0 | 99.2 |
| lamA_exact_nocap | 300 | 50.2 | 177.8 | 96.4 | 99.2 |
| lamA_exact_nocap | 400 | 50.6 | 176.0 | 99.8 | 99.2 |

### 5.1 RQ1 — the base model does not follow a prompt budget

The base model writes 328–356 mean tokens at *every* budget (Fig. 2), slightly *more* than without a budget
(309). It meets the budget in 0.0 %, 0.2 % and 1.8 % of answers at B = 50, 100, 150 (Fig. 3). It meets the
400-token budget 70 % of the time only because that is above its natural length. Worse, the budget sentence
lowers accuracy from 48.2 % to 31.2 % (pooled over budgets; 95 % CI [28.1, 34.8]) and the format rate from 90 % to
70–76 %. The cause is visible in the outputs. In 28.6 % of budgeted answers the base model talks about "tokens",
and in 30.0 % of the answers whose question does not contain B it uses the number B in its arithmetic
(`results/analysis/leakage.md`). Typical example (test idx 0, B = 150): *"Janet has a budget of 150 tokens … 150
tokens − 14 dollars = 136 dollars"*. These leaked answers are correct only 19.5 % of the time, against 36.8 % for
the others. **Answer to RQ1: no.** The base model ignores the budget as a length instruction and, worse, misreads
it as problem data.

### 5.2 RQ2 — GRPO with a budget reward: shorter, but not budget-following

The ceiling run **lamA** is much shorter: 118–125 mean tokens at every budget, against 328–356 for the base model
and 212–216 for the control. Its within-budget share is far higher than the base model's at B = 100 (42.0 % vs
0.2 %) and B = 150 (76.0 % vs 1.8 %). But this happens because the model is short **everywhere**, not because it
reads B. At B = 50 only 3.2 % of its answers fit, and its length grows by just 7 tokens from B = 50 to B = 400.
The target run **lamA_exact** did not move its length at all: 221–225 tokens at every budget, practically
identical to the control. Neither run showed reward hacking. Repetition, empty reasoning and garbage never
appeared in the training samples (the distinct-4-gram ratio of the logged training samples was 0.97 for lamA and 0.95 for lamA_exact). Only 6 (lamA) and 17 (lamA_exact) of 3 500 evaluation answers ran to the 700-token limit, against
179 for the base model.
**Answer to RQ2: partly.** GRPO with a ceiling reward makes the model follow *moderate* budgets much more often,
because it learns to be concise. It does not learn to adapt its length to the budget it is given.
The uncapped target ablation (**lamA_exact_nocap**) behaves in the same way at a different length: 172–178 tokens at
every budget, within budget 7.0 % at B = 100 and 39.2 % at B = 150 (Fig. 3).

### 5.3 RQ3 — what does brevity cost?

Accuracy is flat across budgets for every trained 0.5 B model (Fig. 1): a tight budget costs nothing *relative to a loose
one*, simply because the models do not change their behaviour with B. The relevant trade-off is therefore
*between* models (Fig. 4, Pareto view). The control lam0 reaches 50.1 % (pooled over budgets) at ≈ 214 tokens.
lamA reaches 44.9 % at ≈ 122 tokens, i.e. −5.3 points relative to lam0 (paired 95 % CI [−8.8, −1.8]) for 43 %
fewer tokens. **Efficiency headline:** compared with the *base model without a budget* (48.2 % at 309 tokens),
lamA under a budget prompt uses **2.5× fewer tokens (≈ 122 vs 309)** for −3.3 accuracy points (95 % CI
[−7.6, +0.8], not significant at the 5 % level). Compared with the base model *under the same budget prompts*
(31.2 % at ≈ 346 tokens), it is both 13.7 points more accurate (CI [+9.7, +17.4]) and 2.8× cheaper. 
The uncapped ablation gives the best balance (Fig. 4): **50.2 % at ≈ 176 tokens** (pooled over budgets). That is the same
accuracy as the control (+0.1 points, CI [−3.2, +3.3]) with 18 % fewer tokens, and the same accuracy as the base model
without a budget (+2.0 points, CI [−2.1, +6.0]) with **1.76× fewer tokens** (176 vs 309). Since none of the trained
models changes its behaviour with B, the practical "budget" knob in this study is the choice of training reward, not
the number written in the prompt. The Pareto front is therefore formed by lamA (cheapest) and lamA_exact_nocap (as
accurate as lam0 and lamA_exact, but ≈ 40–50 tokens shorter), and the budgeted base model is dominated by every
trained model.

### 5.4 RQ4 — budget reward or RL in general?

Average length cannot answer this question. The training generation limit (320 tokens) is *below* the base
model's natural length (≈ 340), so truncated rollouts, which almost never contain a final answer, earn no
correctness reward. This pushes even the λ=0 control towards shorter answers. Its clipped ratio fell from 41.6 %
(first 25 steps) to 6.6 % (last 25), and its evaluation length from the base model's ≈ 346 to ≈ 214 tokens,
**without any budget reward** (Fig. 7). I therefore compare **budget sensitivity**: how strongly the length depends on B
(`results/analysis/sensitivity.md`).

**Table 2.** Slope of response tokens on the budget (tokens per budget token) and correlation, budgets 50–400, 500
questions. 95 % bootstrap CIs; Δ = paired difference from the λ=0 control.

| run | slope [95 % CI] | r (per answer) | Δ slope vs lam0 [95 % CI] | mean tokens at B = 50 / 100 / 150 / 200 / 300 / 400 |
|---|---|---|---|---|
| base | 0.067 [0.042, 0.094] | 0.059 | +0.069 [+0.043, +0.097] | 328 / 341 / 348 / 346 / 353 / 356 |
| lam0 (control) | −0.002 [−0.011, 0.007] | −0.003 | — | 213 / 215 / 216 / 212 / 215 / 213 |
| lamA (ceiling) | 0.020 [0.009, 0.029] | 0.040 | +0.021 [+0.008, +0.034] | 118 / 121 / 123 / 123 / 125 / 125 |
| lamA_exact (target) | −0.003 [−0.013, 0.007] | −0.005 | −0.001 [−0.015, +0.013] | 223 / 221 / 225 / 223 / 223 / 222 |
| lamA_exact_nocap (target, no cap) | 0.011 [0.004, 0.018] | 0.023 | +0.013 [+0.002, +0.026] | 172 / 174 / 176 / 178 / 178 / 176 |

Following the budget perfectly would give a slope near 1 (or at least a large positive slope at tight budgets).
All measured slopes are close to 0. The ceiling reward's slope is statistically larger than the control's
(+0.021, CI excludes 0), but tiny: 7 tokens from B = 50 to B = 400. The capped target reward is indistinguishable
from the control. The clearest effect of the *budget* reward is therefore a **budget-independent** shortening:
lamA uses ≈ 122 tokens against the control's ≈ 214 (at −5.3 accuracy points), and the uncapped target uses ≈ 176
(at no accuracy cost). RL in general (lam0) already
produces the format repair, the accuracy recovery under budget prompts (31.2 % → 50.1 %) and the removal of budget
leakage (token talk 28.6 % → 1.3 %).
**Answer to RQ4:** the accuracy and format gains come from RL in general. The extra, budget-independent shortening comes
from the budget reward (ceiling, or target without the cap). *Budget-conditional* length control was not learned under either capped reward, and not under the uncapped
target reward either. Its slope, 0.011 (0.040 within the training range 50–200), is statistically above the control
but amounts to only 6 tokens between B = 50 and B = 200. All of this holds for the 0.5 B model. With a 1.5 B model the
same uncapped reward does produce budget conditioning, and a 1.5 B λ=0 control attributes it to the budget reward (§6.6).

## 6 Analysis

### 6.1 RQ5 — longer answers for harder problems

Figure 5 plots tokens against difficulty (the number of calculator steps in the reference solution) at B = 400.
Every model spends more tokens on harder problems (`results/analysis/difficulty.md`): Spearman ρ between
difficulty and tokens is 0.28 (base), 0.40 (lam0), 0.44 (lamA), 0.44 (lamA_exact) and 0.52
(lamA_exact_nocap). lamA, for example, goes from ≈ 99 tokens at 2 steps to ≈ 207 at 7+ steps. Training does not
*create* this adaptivity: the base model without a budget already has ρ = 0.45, and the trained runs stay in the
same range (0.40–0.52). RL preserves it while shifting the whole curve down. In the base model the budget
prompt even weakens it (ρ 0.45 → 0.28). **Answer to RQ5: yes**, but this is inherited from the base model, not
learned from the budget reward. (The 1-step, 6-step and 7+-step groups contain only 24, 19 and 11 questions, so
their means are noisy.)

### 6.2 Training dynamics

Figures 6 and 7 show the training curves. In all runs the correctness reward rose from ≈ 0.2 (first 25 steps) to
≈ 0.57–0.60 (last 25). Most of the early gain comes from answers that stop being truncated and so contain a final
answer. In lamA the length dropped quickly between steps 25 and 40 (≈ 200 → ≈ 130 tokens), with a short
correctness dip (0.23 over steps 31–40) that recovered by step 45. Its KL to the reference stayed at 0.15–0.2,
about 4× that of lam0 and lamA_exact (≈ 0.05). In lamA_exact the budget reward stayed flat at ≈ −0.26 for the
whole run: the policy found no way to improve it. In lamA_exact_nocap the budget reward rose from ≈ −0.95 (first 10
steps) to ≈ −0.4, mostly within the first 50 steps, while the length settled at ≈ 170 tokens.

### 6.3 Why no budget conditioning? Penalty saturation

The capped penalty is 1.0 for every answer with n ≥ 2B, in both modes. Table 3 shows that at tight budgets
almost every answer is in this region. For the base model, 99.6 % of answers at B = 50 and 88 % at B = 100 have
n ≥ 2B. Inside a GRPO group, these answers all receive the *same* budget reward, so their advantages contain no
information about length. The tight budgets, where conditioning would matter most, contribute no gradient
towards B. Only the looser training budgets (150–250) give a signal. My interpretation of the two capped runs,
consistent with Tables 2–3 but not separately tested: in max mode that signal says "be shorter", and the model
generalises it to all budgets (lamA); in exact mode it says "shorter" for some prompts and "longer" for others, and
the effects roughly cancel (lamA_exact ≈ control).

**Table 3.** Share of evaluation answers with n ≥ 2B (`results/analysis/penalty_saturation.csv`).

| run | B = 50 | B = 100 | B = 150 | B = 200 |
|---|---|---|---|---|
| base | 99.6 % | 88.0 % | 57.6 % | 26.6 % |
| lam0 | 99.2 % | 50.2 % | 12.6 % | 1.6 % |
| lamA | 57.8 % | 8.4 % | 0.8 % | 0.2 % |
| lamA_exact | 99.6 % | 56.6 % | 14.4 % | 1.8 % |
| lamA_exact_nocap | 93.4 % | 28.8 % | 3.0 % | 1.0 % |

This analysis led to two decisions. (1) I skipped the optional long "full" run: it uses the same capped
penalty, so it would most likely only reproduce uniform shortening, at an estimated ≈ 10 GPU-hours. (2) I ran
one single-factor ablation, `lamA_exact_nocap`, identical to lamA_exact but without the cap, to test the
saturation explanation directly.

**Ablation result: saturation is part of the story, not all of it.** Without the cap, almost every GRPO group has reward
variance: zero-variance groups make up 0.9 % of the training groups, against 9.7 % (lamA_exact) and 24.8 % (lamA), and
the within-group std of the budget reward is 0.48 instead of ≈ 0.17 (`results/analysis/train_clipping.csv`). These
training-wide figures also include the loose budgets and correctness ties; the tight-budget mechanism itself is the
one shown in Table 3.
The budget reward then visibly shapes the policy: answers become 18 % shorter than the control (≈ 176 vs ≈ 214 tokens)
at unchanged accuracy, and the share of answers ≥ 2B at B = 100 falls from 56.6 % (capped) to 28.8 %. But the length
still barely depends on B (Table 2). Under the exact penalty the optimal response for a *budget-blind* policy is one
compromise length that minimises the expected penalty over the training budget mix. The policy finds that solution,
which needs only a global shift in verbosity, instead of the budget-conditional one, which needs it to read a number
from the prompt and map it to a length. With 250 steps, 4 samples per prompt and a 0.5 B model, the conditional
solution was not discovered. L1 reports that a larger reasoning model trained much longer does find it. §6.6 tests
whether scale alone closes this gap.

### 6.4 Qualitative examples

`figures/examples.md` lists examples chosen by fixed rules (no hand-picking):

* **Same question at B = 50 / 150 / 400** (first question that lamA solves at all three budgets, idx 6): lamA
  writes *the same 98-token solution* at all three budgets. The base model needed 241 tokens without a budget.
  This illustrates both the efficiency gain and the missing budget conditioning.
* **Over-compression** (idx 0, "Janet's ducks"): the base model without a budget solves it in 346 tokens. lamA at
  B = 50 answers in 108 tokens but multiplies by 7 days ("16 × 7 = 112 eggs") and gets 210.
* **Greedy repetition loop** (largest lamA overshoot at B = 50, idx 29): the model derives "66 = −5", announces
  "we need to re-evaluate", and repeats the same paragraph until the 700-token limit. This happened in 6 of 3 500
  lamA answers.
* **Budget leakage in the base model** (idx 0, B = 150): "Janet has a budget of 150 tokens … 150 tokens − 14 dollars
  = 136 dollars". In the demo check, at B = 300 the base model even concluded "32 dollars + 268 tokens = 300
  dollars".

### 6.5 Reward hacking

I watched for the usual failure modes of length rewards: repetition or padding (especially in exact mode, which
pays for being *longer* when B is large), empty reasoning, and correctness collapse while the budget reward rises.
None appeared in lam0, lamA or lamA_exact: correctness never stayed near 0, training samples remained complete
solutions, and the distinct-4-gram ratio of the logged training samples stayed at 0.95–0.97
(`results/analysis/train_clipping.csv`). One *semantic* artefact did
appear during training: the model sometimes wove the budget into the problem ("Sophie has a budget of 250
tokens", "0.50 tokens/kg"). This is the same leakage as in the base model, and it largely disappeared by the end of
training (token talk at evaluation: 0.0 % for lamA, 1.2 % for lamA_exact, 0.1 % for lamA_exact_nocap). The uncapped
ablation, where one over-long answer at B = 50 can cost up to −2.7 reward, was the riskiest run. It too stayed
clean: distinct-4-gram ratio 0.96, correctness 0.20 → 0.57, and only 2 of 3 500 evaluation answers hit the
700-token limit.

### 6.6 Effect of model size (capacity test, with a 1.5 B control)

Is the missing budget conditioning a limit of the 0.5 B model? I trained **Qwen2.5-1.5B-Instruct** with exactly the
lamA_exact_nocap settings: lite preset, target penalty, λ = 0.5, no cap, the same seed, data and batch split
(16 × 2). This run is `q15_exact_nocap` (1.82 h). I also trained a **1.5 B λ=0 control**, `q15_lam0` (1.82 h), which
is identical except `--lam 0`: the budget stays in the prompt but is never rewarded. Finally, I evaluated the
untrained 1.5 B model (`base15`). All three use the same protocol. Figure 8 compares both sizes; the green lines are
the λ=0 controls.

**Table 4.** Base model, λ=0 control and uncapped target reward at both sizes (`results/analysis/sensitivity.md`,
`accuracy_ci.md`, `results/<run>/summary.csv`). Slope = tokens per budget token, 95 % bootstrap CI.

| run | size | slope B = 50–400 | slope B = 50–200 (training range) | mean tokens at B = 50 / 100 / 150 / 200 / 300 / 400 | acc. no budget | acc. budgeted (pooled) |
|---|---|---|---|---|---|---|
| base | 0.5 B | 0.067 [0.042, 0.094] | 0.122 [0.060, 0.187] | 328 / 341 / 348 / 346 / 353 / 356 | 48.2 % | 31.2 % |
| lam0 (λ=0) | 0.5 B | −0.002 [−0.011, 0.007] | −0.006 [−0.029, 0.016] | 213 / 215 / 216 / 212 / 215 / 213 | 49.8 % | 50.1 % |
| lamA_exact_nocap | 0.5 B | 0.011 [0.004, 0.018] | 0.040 [0.019, 0.063] | 172 / 174 / 176 / 178 / 178 / 176 | 48.0 % | 50.2 % |
| base15 | 1.5 B | 0.244 [0.224, 0.264] | 0.424 [0.377, 0.471] | 142 / 200 / 193 / 215 / 231 / 243 | 55.6 % | 54.0 % |
| q15_lam0 (λ=0) | 1.5 B | 0.088 [0.074, 0.102] | 0.153 [0.123, 0.182] | 131 / 153 / 152 / 157 / 166 / 167 | 77.8 % | 76.0 % |
| q15_exact_nocap | 1.5 B | **0.500** [0.480, 0.521] | **1.132** [1.081, 1.183] | 73 / 119 / 196 / 236 / 245 / 254 | 76.2 % | 71.8 % |

**Does the budget slope improve with model size? Yes, and at 1.5 B it comes from the budget reward.** Compared
with the 0.5 B run trained the same way, the paired slope difference is +0.489 [+0.468, +0.510] over B = 50–400
and +1.09 [+1.03, +1.15] over B = 50–200. Within the training range the 1.5 B model's length moves about
one-for-one with the budget, and the per-budget means are almost perfectly linear (r = 0.993). From B = 50 to
B = 200 its mean length more than triples (73 → 236 tokens). The 1.5 B control rules out "RL in general" as the
cause. q15_exact_nocap's slope is +0.413 [+0.389, +0.434] above the control over B = 50–400, and +0.98 [+0.93, +1.03]
within B = 50–200. RL *without* a budget reward instead **flattens** the slope at both sizes: base15 0.244 →
q15_lam0 0.088 (−0.156 [−0.179, −0.132]), as at 0.5 B (0.067 → −0.002). The 1.5 B control keeps a little more
sensitivity than the 0.5 B control (+0.090 [+0.074, +0.106]), but it is far from following the budget. So
**budget-conditional length at 1.5 B is caused by the budget reward**, which is the RQ4 question answered at the
larger size. The same reward fails to produce it at 0.5 B.

**What RL in general does at 1.5 B.** As at 0.5 B, the control produces the format repair and the accuracy gain:
it is +20.4 points [+15.8, +24.8] (pooled over budgets) above base15 without a budget, with a format rate of
99.2–99.8 %. (base15 writes neither `####` nor `\boxed` in 26 % of its no-budget answers; its lenient accuracy is
73.0 %.) Without any budget reward it also becomes shorter (≈ 131–167 tokens, against base15's 142–243). This is
not mainly truncation: base15's natural length (272) is below the 320-token cap, and only 6.9 % of the control's
rollouts were clipped in the first 25 steps.

**What the budget reward costs: accuracy at tight budgets, and some efficiency.** The control answers about 76 %
correctly at *every* budget (75.2–77.2 %), even at B = 50, where it writes 131 tokens and only 1.2 % of answers fit.
q15_exact_nocap obeys the tight budget and pays for it: 55.0 % at B = 50 (−21 points against the control), 73.0 % at
B = 100, and 74–78 % at B ≥ 150, about the control's level. Pooled over budgets it is 4.2 points [−6.4, −1.9] below
the control; without a budget, the difference (−1.6 [−4.8, +1.8]) is not significant. At loose budgets the target
reward also makes answers *longer* than the control (196–254 vs 152–167 tokens at B ≥ 150), with no accuracy gain.
If the goal is only cheap and accurate answers, the 1.5 B **control** is the best model in this study: **76.0 % at
≈ 154 tokens**. The budget reward buys *controllability*, a real accuracy–cost dial (Fig. 8, right), not efficiency.

**Limits of the effect.**
* *No extrapolation.* At B = 300 and 400, outside the training budgets (50–250), q15_exact_nocap writes 245 and 254
  tokens, about its no-budget length (251). It follows B only where it was trained, so the full-range slope (0.50)
  is lower than the in-range slope.
* *Target, not ceiling.* The exact reward pays for being close to B, not under it, so many answers land just above B.
  Within budget at B = 50 / 100 / 150 / 200 is 22.8 / 45.6 / 28.4 / 37.4 % (control: 1.2 / 24.2 / 58.6 / 76.0 %, because
  it is short everywhere). The mean |n − B| / B is 0.54 / 0.37 / 0.41 / 0.32, against 1.63 / 0.63 / 0.36 / 0.35 for
  the control: it is clearly closer to B at tight budgets and similar at loose ones. A ceiling reward at 1.5 B would be
  the natural next step if the goal is "stay under B".
* *No reward hacking.* The distinct-4-gram ratio of the logged training samples is 0.97 (q15_exact_nocap) and 0.98
  (q15_lam0). In 24 of q15_exact_nocap's 25 logged samples, at most 5 words follow the final answer. The exception
  (step 219) wrote "#### 50" *first* and its derivation after it; that is a wrong answer, not padding. At
  evaluation, only 1 of 3 500 q15_exact_nocap answers has more than 20 words after its final answer, token talk is
  0.4 %, and 9 answers (q15_lam0: 17) hit the 700-token limit.

**Why does scale help? Not fully isolated.** The control settles "budget reward vs RL in general", but not why the
same reward works at 1.5 B and not at 0.5 B. The 1.5 B model starts (i) already budget-sensitive (slope 0.244),
(ii) shorter than the 320-token training cap (5.6 % of rollouts clipped in the first 25 steps, against 31.2 % for
lamA_exact_nocap), and (iii) more often correct (training correctness 0.57 vs 0.20 in the first 25 steps). So its
GRPO groups contain informative length contrasts from the start, and truncation does not dominate the reward.
Capacity and starting point are confounded, and each run uses one seed. **Answer:** with the same uncapped target
reward, a 1.5 B model learns budget-conditional length within the training range, and the λ=0 control shows that
the budget reward, not RL in general, is responsible. The 0.5 B failure is therefore a limit of the small model or
its starting point, not of the reward. This is consistent with L1's 1.5 B result.

## 7 Limitations

* **Generation cap below natural length.** The lite preset caps training rollouts at 320 tokens, below the base
  model's ≈ 340-token natural length. Truncation alone therefore shortens every run, including the control
  (clipped ratio 31–42 % over the first 25 steps). I controlled for this by comparing budget *sensitivity*
  rather than mean length, but absolute lengths are partly an artefact of the cap.
* **Penalty design.** The penalty cap of 1, chosen to protect GRPO groups from runaway answers, removes the signal at
  tight budgets (§6.3). Conclusions about "budget rewards" hold for this capped form.
  The uncapped ablation shows that removing the cap is not sufficient for conditioning either. I did not try other
  shapes (e.g. a log-ratio |log(n/B)|), a budget curriculum, or per-budget advantage normalisation.
* **Small model, short training.** 0.5 B parameters for the main study, 250 steps with 4 samples per prompt (≈ 26 % of
  one epoch). The 1.5 B capacity test (§6.6), with its λ=0 control, shows that the main negative result (no budget
  conditioning) is specific to the 0.5 B model. Size is confounded with the starting point (budget sensitivity,
  length relative to the 320 cap, accuracy), only the target reward was tried at 1.5 B, and each run has one seed.
* **Few reward settings.** Only λ ∈ {0, 0.5} was trained (the λ = 1.0 ceiling run was cancelled, §3.4), and each
  setting was trained once.
* **One dataset, one seed.** GSM8K only; a single training seed (42); 500 test questions (SE ≈ 2.2 points per
  accuracy). Small differences (e.g. ±2 points between lam0 and lamA_exact) are within noise.
* **Tokenizer-specific budgets.** "B tokens" is counted with the Qwen tokenizer; the same budget means a
  different amount of text for other models.
* **Greedy evaluation only.** I did not evaluate sampling-based decoding, where length variance is larger.
* **Answer parser.** The strict parser accepts `\boxed{N}` in addition to the requested `#### N` (§3.2); a
  format-strict evaluation would score the base model lower.
* **No vLLM.** For driver reasons all generation used HF `generate`; this affects speed, not results.

## 8 Conclusion

A 0.5 B instruct model does not follow a token budget written in its prompt. It misreads the budget as part of the
problem and loses 17 accuracy points (RQ1). GRPO with verifiable rewards fixes the misreading even without any
budget reward (RQ4). Budget rewards then buy real efficiency: the ceiling penalty makes the model 2.5× more concise
than the base model for a non-significant −3.3 points, and the uncapped target penalty matches the base model's
accuracy at 1.76× fewer tokens (RQ3). However, no reward I tried taught the 0.5 B model to *condition* its length on the
budget. Slopes stay ≤ 0.02 tokens per budget token over B = 50–400, so at 0.5 B the answer to RQ2 is "shorter, but not
budget-following". Penalty saturation at tight budgets explains why the capped target reward had no effect at all.
Removing the cap restores the signal, but the policy then settles on a single compromise length. Harder problems
still get longer answers (RQ5), an ability inherited from the base model. For controlling reasoning cost, the
lesson is that a reward that *distinguishes* over-long answers at every budget is necessary but not sufficient. At
this scale and training length, RL finds the cheaper solution of changing global verbosity before the harder one of
reading the budget. Scale changes the answer. With the same uncapped reward, a 1.5 B model learns budget-conditional
length inside the training range: slope 1.13, 73 → 236 tokens from B = 50 to 200. A 1.5 B λ=0 control (slope 0.15,
flatter than its own base model) shows that this comes from the budget reward, not from RL in general. Following the
budget has a price: accuracy now trades off against it (55 % at B = 50, 73–78 % at B ≥ 100), whereas the control is
both cheaper on average and accurate everywhere (≈ 76 % at ≈ 154 tokens). The budget reward buys controllability, not
efficiency. It also does not extrapolate beyond the training budgets. More seeds, a ceiling-mode 1.5 B run, and a
budget curriculum to extend the range are the natural next steps.

## References

* Aggarwal, P. & Welleck, S. (2025). *L1: Controlling How Long a Reasoning Model Thinks with Reinforcement
  Learning.* arXiv:2503.04697.
* Cobbe, K., Kosaraju, V., Bavarian, M., et al. (2021). *Training Verifiers to Solve Math Word Problems.*
  arXiv:2110.14168.
* Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
  arXiv:2106.09685.
* Liu, Z., Chen, C., Li, W., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective.*
  arXiv:2503.20783.
* Shao, Z., Wang, P., Zhu, Q., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open
  Language Models.* arXiv:2402.03300.
* Wei, J., Wang, X., Schuurmans, D., et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large
  Language Models.* NeurIPS 2022.
* Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.

---

### Appendix — where each number comes from

| content | file |
|---|---|
| Table 1, Figs. 1–4 | `results/<run>/summary.csv`, `figures/results_table.md` |
| accuracy CIs, paired differences | `results/analysis/accuracy_ci.md` |
| Table 2 (sensitivity), training clipped ratio | `results/analysis/sensitivity.md`, `train_clipping.csv` |
| Table 3 (penalty saturation) | `results/analysis/penalty_saturation.csv` |
| budget leakage | `results/analysis/leakage.md` |
| RQ5 | `results/analysis/difficulty.md`, Fig. 5 |
| training curves | `runs/<run>/train_log.jsonl`, Figs. 6–7 |
| Table 4, model size (§6.6) | `results/{base15,q15_lam0,q15_exact_nocap}/summary.csv`, `results/analysis/sensitivity.md` (incl. paired slope differences), `accuracy_ci.md`, `train_clipping.csv`, Fig. 8 |
| hyperparameters, versions | `runs/<run>/run_args.json` |
| training time | `runs/<run>/timing.jsonl`; evaluation time `results/<run>/eval_args.json` |
| examples | `figures/examples.md` |
| answer-format probe (§3.2) | `results/analysis/format_probe.json` (`probe_format.py`) |
