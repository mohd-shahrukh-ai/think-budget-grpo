# Think Fast, Think Slow: can GRPO teach a small LLM to reason on a token budget?

Final project for XAI508 Natural Language Processing (Korea University).

I write a token budget B into the prompt ("keep your whole response within B tokens") and train
Qwen2.5-Instruct models with GRPO + LoRA on GSM8K so that the answer length follows B. The reward gives points
for a correct answer and a penalty for missing the budget. I compare this with a control run that sees the same
prompt but gets no budget reward (λ = 0).

Short version of the results:

- The untrained 0.5B model ignores the budget, and the budget sentence even hurts its accuracy.
- GRPO on the 0.5B model makes answers much shorter, but the length still does not depend on B.
- With the same reward, the 1.5B model does follow the budget (inside the trained range), and the λ = 0 control
  shows that the budget reward causes this. The price is lower accuracy at tight budgets.

The full write-up is in [REPORT.md](REPORT.md).

## Main results

GSM8K test questions 0-499, greedy decoding, one training seed (42). Budgets B = 50, 100, 150, 200, 300, 400.
"Slope" is the least-squares slope of answer length (tokens) on B over B = 50-200, with a 95 % bootstrap CI over
questions. A slope of 1 means one extra token of answer per extra token of budget; 0 means B is ignored.

| run | model | budget reward | accuracy, no budget (%) | accuracy, with budget (%, pooled 50-400) | mean tokens at B = 50 / 100 / 150 / 200 | slope, B = 50-200 [95 % CI] |
|---|---|---|---|---|---|---|
| `base` | 0.5B | none (no training) | 48.2 | 31.2 | 328 / 341 / 348 / 346 | 0.122 [0.060, 0.187] |
| `lam0` | 0.5B | none (λ = 0 control) | 49.8 | 50.1 | 213 / 215 / 216 / 212 | -0.006 [-0.029, 0.016] |
| `lamA` | 0.5B | ceiling, λ = 0.5 | 46.0 | 44.9 | 118 / 121 / 123 / 123 | 0.036 [0.011, 0.059] |
| `lamA_exact` | 0.5B | target, λ = 0.5 | 49.8 | 49.9 | 223 / 221 / 225 / 223 | 0.009 [-0.016, 0.038] |
| `lamA_exact_nocap` | 0.5B | target, λ = 0.5, no cap | 48.0 | 50.2 | 172 / 174 / 176 / 178 | 0.040 [0.019, 0.063] |
| `base15` | 1.5B | none (no training) | 55.6 | 54.0 | 142 / 200 / 193 / 215 | 0.424 [0.377, 0.471] |
| `q15_lam0` | 1.5B | none (λ = 0 control) | 77.8 | 76.0 | 131 / 153 / 152 / 157 | 0.153 [0.123, 0.182] |
| `q15_exact_nocap` | 1.5B | target, λ = 0.5, no cap | 76.2 | 71.8 | 73 / 119 / 196 / 236 | 1.132 [1.081, 1.183] |

Sources: accuracy from `results/analysis/accuracy_ci.md`, tokens and slopes from `results/analysis/sensitivity.md`
(per-budget values are also in `results/<run>/summary.csv`).

What the numbers say:

1. **The base model does not follow a prompt budget.** At 0.5B it writes 328-356 tokens at every budget
   (`results/base/summary.csv`). Adding the budget sentence lowers accuracy from 48.2 % to 31.2 %. In 30.0 % of
   budgeted answers the model uses the number B in its arithmetic, and 28.6 % talk about "tokens"
   (`results/analysis/leakage.md`).
2. **At 0.5B, GRPO gives shorter answers, not budget-following.** The ceiling run `lamA` writes 118-125 tokens at
   every budget, against 309 tokens for the base model without a budget. Its accuracy is 3.3 points lower, which
   is not significant (95 % CI [-7.6, +0.8], `results/analysis/accuracy_ci.md`). No trained 0.5B run has a slope
   above 0.040 (B = 50-200).
3. **The capped penalty gives no signal at tight budgets.** The penalty is capped at 1 for every answer of 2B
   tokens or more. At B = 50, 99.6 % of the base model's answers are in that zone, so all answers in a GRPO group
   get the same budget score (`results/analysis/sensitivity.md`, penalty saturation table). Without the cap,
   the 0.5B model learns one compromise length (172-178 tokens) instead of reading B.
4. **At 1.5B the budget is followed inside the trained range.** `q15_exact_nocap` goes from 73 tokens at B = 50
   to 236 tokens at B = 200 (slope 1.132). Its λ = 0 control has slope 0.153; the paired difference is
   +0.980 [+0.927, +1.033] (`results/analysis/sensitivity.md`). So the budget reward, not RL in general, causes it.
5. **Following a tight budget costs accuracy.** At B = 50 the 1.5B budget run gets 55.0 % against 76.0 % for the
   control (`results/q15_exact_nocap/summary.csv`, `results/q15_lam0/summary.csv`). Pooled over all budgets the
   difference is -4.2 points [-6.4, -1.9].

Figures are in `figures/` (accuracy vs budget, tokens vs budget, within-budget rate, accuracy vs tokens, tokens
vs difficulty, training curves, model size). Example answers are in `figures/examples.md`.

## How it works

- **Prompt.** The user message is the question plus: "You have a thinking budget of B tokens. Reason step by step
  but keep your whole response within B tokens, then write the final answer on the last line as: `#### <number>`".
  Training budgets are drawn from {50, 100, 150, 200, 250}.
- **Reward.** +1.0 for a correct answer, +0.2 for a readable final answer, and -λ * penalty for the budget.
  Ceiling penalty: max(0, n - B) / B. Target penalty: |n - B| / B. By default the penalty is capped at 1.
  The answer length n is counted with the model's own tokenizer.
- **Training.** GRPO from TRL with the Dr. GRPO loss, 4 answers per question, 250 steps, LoRA r = 16 on all
  attention and MLP projections, KL beta = 0.02, max 320 new tokens during training. All settings are saved in
  `runs/<run>/run_args.json`.
- **Evaluation.** Greedy decoding, max 700 new tokens, so going over the budget is measured and not cut off.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

All runs used one NVIDIA RTX 3090 (24 GB). Training took 1.3-1.8 hours per run and each evaluation 6-11 minutes,
10.67 GPU-hours logged in total (`results/analysis/compute.json`).

## Reproduce

Every job is one command in `run_all.sh` (set `GPU` to the GPU id you want to use):

```bash
GPU=0 bash run_all.sh test              # unit tests for common.py
GPU=0 bash run_all.sh baseline          # evaluate the 0.5B base model  -> results/base
GPU=0 bash run_all.sh lam0              # train + evaluate the λ = 0 control
GPU=0 bash run_all.sh lamA              # ceiling reward, λ = 0.5
GPU=0 bash run_all.sh lamA_exact        # target reward, λ = 0.5
GPU=0 bash run_all.sh lamA_exact_nocap  # target reward without the penalty cap
GPU=0 bash run_all.sh base15            # evaluate the 1.5B base model
GPU=0 bash run_all.sh q15_lam0          # 1.5B λ = 0 control
GPU=0 bash run_all.sh q15_exact_nocap   # 1.5B, target reward without the cap
GPU=0 bash run_all.sh plots             # figures/ and results/analysis/
```

Demo (side by side: base model with the adapter switched off vs the trained adapter, budget slider):

```bash
python demo.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter runs/q15_exact_nocap/final
```

The trained LoRA adapters are not in git because of their size. They will be uploaded to GitHub Releases; until
then the demo needs an adapter that you trained yourself with `run_all.sh`.

## Repository layout

```
common.py              prompt, token counting, answer parser, rewards (shared by training, eval and demo)
train_grpo.py          GRPO + LoRA training
eval_budget.py         evaluation at every budget -> results/<run>/
probe_format.py        checks which answer format the base model uses
analyze_*.py           accuracy CIs, budget sensitivity, leakage, difficulty -> results/analysis/
plot_results.py        figures -> figures/
make_examples.py       example answers -> figures/examples.md
demo.py                Gradio demo
run_all.sh             one command per job
tests/test_common.py   unit tests
results/<run>/         summary.csv, eval_args.json, samples.jsonl (every generated answer)
runs/<run>/            run_args.json, train_log.jsonl, timing.jsonl, samples_during_training.jsonl
```

## Limitations

- **Test set used for design decisions.** The choice of λ, the cancelled λ = 1.0 run, the switch to the target
  reward, the no-cap ablation and the 1.5B runs were all decided after looking at results on GSM8K test
  questions 0-499. The numbers above are therefore not a clean held-out result. A held-out check of the final
  models (base, lamA, base15, q15_lam0, q15_exact_nocap) on test questions 500-1318, which were never looked at,
  is planned but not done yet.
- **One seed per run.** The bootstrap CIs only cover the choice of questions, not a different training seed.
  With 500 questions, small differences are within noise: for example, `lamA_exact` vs `lam0` with a budget is
  -0.2 points [-3.3, +2.9] (`results/analysis/accuracy_ci.md`).
- **One dataset, greedy decoding only.** Only GSM8K, and no sampling-based evaluation.
- **Training cap of 320 tokens.** This is below the 0.5B base model's usual length, so truncation alone makes
  every 0.5B run shorter, also the control. That is why I compare slopes and not mean lengths.
- **No extrapolation.** The 1.5B budget run writes 245 and 254 tokens at B = 300 and 400, about its no-budget
  length. It only follows budgets inside the trained range.
- **Close to B, not under B.** The target reward pays for being close to B, so many answers land just above it:
  only 22.8 % of the 1.5B budget run's answers are within budget at B = 50 (`results/q15_exact_nocap/summary.csv`).
  The ceiling reward was not tried at 1.5B.
- **Model size is mixed up with the starting point.** The 1.5B base model is already more budget-sensitive,
  more accurate and shorter relative to the training cap than the 0.5B model.
- **Answer parser.** The parser accepts `\boxed{N}` as well as the requested `#### N`, because before training
  only 2.1 % of sampled answers used `####` and 27.0 % used `\boxed`
  (`results/analysis/format_probe.json`). A format-strict evaluation would score the base models lower.

## References

- P. Aggarwal and S. Welleck. L1: Controlling how long a reasoning model thinks with reinforcement learning. 2025.
- Z. Liu et al. Understanding R1-Zero-like training: a critical perspective (Dr. GRPO). 2025.
- Z. Shao et al. DeepSeekMath: pushing the limits of mathematical reasoning in open language models (GRPO). 2024.
- K. Cobbe et al. Training verifiers to solve math word problems (GSM8K). 2021.
- Qwen Team. Qwen2.5 technical report. 2024.
- E. Hu et al. LoRA: low-rank adaptation of large language models. 2021.
- TRL library: https://github.com/huggingface/trl

## License

MIT, see [LICENSE](LICENSE).
