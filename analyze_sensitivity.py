#!/usr/bin/env python
"""
analyze_sensitivity.py — RQ4 analysis: is length control caused by the BUDGET REWARD, or by RL /
the max_completion_length cap in general?

Average length alone can't answer this: the lite preset caps rollouts at 320 tokens, below the
base model's natural length (~340), so truncated rollouts (which can't earn correctness) push
even the λ=0 control towards shorter answers. A model that FOLLOWS the budget, however, must change
its length WITH the budget. So for every run I measure budget sensitivity:

  * slope      : OLS slope of response tokens vs budget over all budgeted samples
                 (tokens per budget-token; 1.0 = moves one-for-one with the budget, 0 = ignores it).
                 Every budget has the same questions, so this equals the slope fitted on the
                 per-budget means.
  * r_samples  : Pearson correlation between budget and tokens over all budgeted samples.
  * r_means    : Pearson correlation between the budgets and the per-budget mean tokens.
  * 95 % CIs   : bootstrap over test questions (each resample keeps all budgets of a question).
  * delta_vs_ref : slope(run) − slope(reference run, default lam0), paired bootstrap over the same
                 questions (all runs are evaluated on the same first-n test questions).
The slopes are computed for all budgets and for the training range of the lite preset (50–250 →
evaluated budgets 50,100,150,200).

From runs/<run>/train_log.jsonl: completions/clipped_ratio (the fraction of rollouts cut at
max_completion_length) and mean length, averaged over the first 25 steps, the last 25 steps
and the whole run.

Outputs:
    results/analysis/sensitivity.csv
    results/analysis/train_clipping.csv
    results/analysis/penalty_saturation.csv  (% of answers with tokens >= 2B, where the capped
                                              penalty is 1.0 and carries no signal)
    results/analysis/sensitivity_pairs.csv   (only with --pairs)
    results/analysis/sensitivity.md   (all tables in markdown)

Example:
    python analyze_sensitivity.py --runs base,lam0,lamA,lamA_exact --ref lam0
"""

import argparse
import csv
import json
import math
import os
import random

RESULTS = "results"
OUT_DIR = os.path.join(RESULTS, "analysis")
TRAIN_RANGE = (50, 250)          # budgets used to train the lite preset


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="base,lam0,lamA,lamB")
    p.add_argument("--ref", default="lam0", help="reference run for slope differences")
    p.add_argument("--pairs", default="",
                   help="extra paired slope differences 'a:b,...' (slope(a) - slope(b)), e.g. "
                        "q15_exact_nocap:lamA_exact_nocap,base15:base for the model-size comparison")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def load_samples(run):
    """{question idx: {budget: tokens}} for budgeted settings only."""
    path = os.path.join(RESULTS, run, "samples.jsonl")
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["budget"] is None:
                continue
            out.setdefault(r["idx"], {})[int(r["budget"])] = r["tokens"]
    return out


def ols_slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx if sxx > 0 else float("nan")


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def flatten(data, qids, budgets):
    xs, ys = [], []
    for q in qids:
        for b in budgets:
            xs.append(b)
            ys.append(data[q][b])
    return xs, ys


def stats(data, qids, budgets):
    xs, ys = flatten(data, qids, budgets)
    means = [sum(data[q][b] for q in qids) / len(qids) for b in budgets]
    return {"slope": ols_slope(xs, ys), "r_samples": pearson(xs, ys), "r_means": pearson(budgets, means),
            "means": means}


def ci(values):
    v = sorted(x for x in values if not math.isnan(x))
    if not v:
        return float("nan"), float("nan")
    return v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]


def train_clipping(run):
    path = os.path.join("runs", run, "train_log.jsonl")
    if not os.path.exists(path):
        return None
    by_step = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "completions/clipped_ratio" in d:
                by_step[d["step"]] = d           # dedupe resumed steps (keep last)
    steps = [by_step[s] for s in sorted(by_step)]
    if not steps:
        return None

    def avg(rows, key):
        vals = [float(r[key]) for r in rows if key in r]
        return sum(vals) / len(vals) if vals else float("nan")

    first, last = steps[:25], steps[-25:]
    row = {"run": run, "steps": len(steps)}
    for tag, rows in (("first25", first), ("last25", last), ("all", steps)):
        row[f"clipped_{tag}"] = avg(rows, "completions/clipped_ratio")
        row[f"mean_len_{tag}"] = avg(rows, "completions/mean_length")
    row["correctness_first25"] = avg(first, "rewards/correctness/mean")
    row["correctness_last25"] = avg(last, "rewards/correctness/mean")
    # GRPO signal: share of groups whose total reward is identical for all answers (no gradient),
    # and the within-group std of the budget reward (0 for runs without a budget reward).
    # Repetition check on the logged training samples (runs/<run>/samples_during_training.jsonl):
    # mean share of distinct word 4-grams (1.0 = no repeated 4-gram; padding/repetition lowers it).
    spath = os.path.join("runs", run, "samples_during_training.jsonl")
    ratios = []
    if os.path.exists(spath):
        with open(spath, encoding="utf-8") as f:
            for line in f:
                w = json.loads(line)["text"].split()
                grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
                if grams:
                    ratios.append(len(set(grams)) / len(grams))
    row["distinct4_train_samples"] = sum(ratios) / len(ratios) if ratios else float("nan")
    row["n_train_samples"] = len(ratios)
    row["zero_std_groups_all"] = avg(steps, "frac_reward_zero_std")
    row["budget_reward_std_all"] = avg(steps, "rewards/budget/std") if any("rewards/budget/std" in r for r in steps) else 0.0
    return row


def r4(x):
    return round(x, 4) if isinstance(x, float) and not math.isnan(x) else ("" if isinstance(x, float) else x)


def main(argv=None):
    args = parse_args(argv)
    runs = [r for r in args.runs.split(",") if r and os.path.exists(os.path.join(RESULTS, r, "samples.jsonl"))]
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {r: load_samples(r) for r in runs}

    # Questions present in every run and every budget (same first-n test questions).
    budgets_all = sorted(set.intersection(*[set(b for q in d.values() for b in q) for d in data.values()]))
    qids = sorted(set.intersection(*[set(q for q, bs in d.items() if all(b in bs for b in budgets_all))
                                     for d in data.values()]))
    ranges = {"all": budgets_all,
              "train_range": [b for b in budgets_all if TRAIN_RANGE[0] <= b <= TRAIN_RANGE[1]]}
    if ranges["train_range"] == budgets_all or len(ranges["train_range"]) < 2:
        del ranges["train_range"]
    rng = random.Random(args.seed)
    boots = [[rng.choice(qids) for _ in qids] for _ in range(args.boot)]

    pairs = [tuple(x.split(":")) for x in args.pairs.split(",") if x]
    pairs = [(a, b) for a, b in pairs if a in runs and b in runs]
    rows, pair_rows = [], []
    for rname, bud in ranges.items():
        point = {r: stats(data[r], qids, bud) for r in runs}
        boot_slopes = {r: [stats(data[r], s, bud)["slope"] for s in boots] for r in runs}
        for r in runs:
            lo, hi = ci(boot_slopes[r])
            row = {"run": r, "budget_range": f"{bud[0]}-{bud[-1]}", "n_questions": len(qids),
                   "slope": point[r]["slope"], "slope_ci_lo": lo, "slope_ci_hi": hi,
                   "r_samples": point[r]["r_samples"], "r_means": point[r]["r_means"],
                   "mean_tokens_by_budget": " / ".join(f"{m:.0f}" for m in point[r]["means"])}
            if args.ref in runs and r != args.ref:
                deltas = [a - b for a, b in zip(boot_slopes[r], boot_slopes[args.ref])]
                row["delta_slope_vs_" + args.ref] = point[r]["slope"] - point[args.ref]["slope"]
                row["delta_ci_lo"], row["delta_ci_hi"] = ci(deltas)
            rows.append(row)
        for a, b in pairs:
            deltas = [x - y for x, y in zip(boot_slopes[a], boot_slopes[b])]
            lo, hi = ci(deltas)
            pair_rows.append({"a": a, "b": b, "budget_range": f"{bud[0]}-{bud[-1]}",
                              "delta_slope": point[a]["slope"] - point[b]["slope"], "ci_lo": lo, "ci_hi": hi})

    fields = ["run", "budget_range", "n_questions", "slope", "slope_ci_lo", "slope_ci_hi", "r_samples",
              "r_means", f"delta_slope_vs_{args.ref}", "delta_ci_lo", "delta_ci_hi", "mean_tokens_by_budget"]
    with open(os.path.join(OUT_DIR, "sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: r4(row.get(k, "")) for k in fields})

    if pair_rows:
        with open(os.path.join(OUT_DIR, "sensitivity_pairs.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["a", "b", "budget_range", "delta_slope", "ci_lo", "ci_hi"])
            w.writeheader()
            for row in pair_rows:
                w.writerow({k: r4(v) for k, v in row.items()})

    # Penalty saturation: share of answers with n >= 2B. There the capped penalty is 1.0 in BOTH
    # modes (max: (n-B)/B >= 1; exact: |n-B|/B >= 1), so answers of different lengths get the same
    # budget reward and GRPO receives no signal to shorten towards B.
    sat_rows = []
    for r in runs:
        row = {"run": r}
        for b in budgets_all:
            row[f"B{b}"] = sum(data[r][q][b] >= 2 * b for q in qids) / len(qids)
        sat_rows.append(row)
    with open(os.path.join(OUT_DIR, "penalty_saturation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run"] + [f"B{b}" for b in budgets_all])
        w.writeheader()
        for row in sat_rows:
            w.writerow({k: r4(v) for k, v in row.items()})

    clip_rows = [c for c in (train_clipping(r) for r in runs) if c]
    clip_fields = ["run", "steps", "clipped_first25", "clipped_last25", "clipped_all",
                   "mean_len_first25", "mean_len_last25", "mean_len_all",
                   "correctness_first25", "correctness_last25", "zero_std_groups_all", "budget_reward_std_all",
                   "distinct4_train_samples", "n_train_samples"]
    with open(os.path.join(OUT_DIR, "train_clipping.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=clip_fields)
        w.writeheader()
        for c in clip_rows:
            w.writerow({k: r4(c[k]) for k in clip_fields})

    # Markdown version of both tables.
    md = [f"# RQ4 — budget sensitivity ({len(qids)} test questions, greedy)\n",
          f"Slope = OLS tokens per budget-token; 95 % bootstrap CI over questions ({args.boot} resamples). "
          f"Δ = slope − slope({args.ref}), paired bootstrap.\n",
          "| run | budgets | slope [95 % CI] | r (samples) | r (means) | Δ slope vs " + args.ref +
          " [95 % CI] | mean tokens per budget |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        d = row.get(f"delta_slope_vs_{args.ref}")
        dtxt = f"{d:+.3f} [{row['delta_ci_lo']:+.3f}, {row['delta_ci_hi']:+.3f}]" if d is not None else "–"
        md.append(f"| {row['run']} | {row['budget_range']} | {row['slope']:.3f} [{row['slope_ci_lo']:.3f}, "
                  f"{row['slope_ci_hi']:.3f}] | {row['r_samples']:.3f} | {row['r_means']:.3f} | {dtxt} | "
                  f"{row['mean_tokens_by_budget']} |")
    if pair_rows:
        md += ["\n# Paired slope differences (slope(a) − slope(b), paired bootstrap over the same questions)\n",
               "| a | b | budgets | Δ slope [95 % CI] |", "|---|---|---|---|"]
        for row in pair_rows:
            md.append(f"| {row['a']} | {row['b']} | {row['budget_range']} | {row['delta_slope']:+.3f} "
                      f"[{row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}] |")
    if clip_rows:
        md += ["\n# Training: clipped ratio (rollouts cut at max_completion_length) and mean length\n",
               "| run | steps | clipped first 25 | clipped last 25 | clipped all | len first 25 | len last 25 | "
               "correctness first 25 | correctness last 25 | zero-variance groups | budget-reward std | "
               "distinct-4gram ratio (n samples) |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in clip_rows:
            md.append(f"| {c['run']} | {c['steps']} | {100 * c['clipped_first25']:.1f} % | "
                      f"{100 * c['clipped_last25']:.1f} % | {100 * c['clipped_all']:.1f} % | "
                      f"{c['mean_len_first25']:.0f} | {c['mean_len_last25']:.0f} | "
                      f"{c['correctness_first25']:.3f} | {c['correctness_last25']:.3f} | "
                      f"{100 * c['zero_std_groups_all']:.1f} % | {c['budget_reward_std_all']:.3f} | "
                      f"{c['distinct4_train_samples']:.3f} ({c['n_train_samples']}) |")
    md += ["\n# Penalty saturation: % of eval answers with tokens >= 2B (capped penalty = 1.0, no signal)\n",
           "| run | " + " | ".join(f"B={b}" for b in budgets_all) + " |",
           "|---|" + "---|" * len(budgets_all)]
    for row in sat_rows:
        md.append(f"| {row['run']} | " + " | ".join(f"{100 * row[f'B{b}']:.1f} %" for b in budgets_all) + " |")
    with open(os.path.join(OUT_DIR, "sensitivity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
