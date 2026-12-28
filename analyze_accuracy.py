#!/usr/bin/env python
"""
analyze_accuracy.py — uncertainty of the accuracy numbers (500 test questions -> SE ≈ 2.2 points).

For every run: accuracy without a budget and pooled over all budgeted prompts, each with a 95 %
bootstrap CI over questions. Pairwise differences use a PAIRED bootstrap (same questions in every
run). Comparisons reported:
  * run (pooled budgets)      − base (no budget)      "does the trained model under a budget keep
                                                        the base model's unconstrained accuracy?"
  * run (pooled budgets)      − base (pooled budgets)
  * run (pooled budgets)      − lam0 (pooled budgets)  (effect of the budget reward vs the control)

Outputs: results/analysis/accuracy_ci.csv and results/analysis/accuracy_ci.md

Example:
    python analyze_accuracy.py --runs base,lam0,lamA,lamA_exact
"""

import argparse
import csv
import json
import os
import random

RESULTS = "results"
OUT_DIR = os.path.join(RESULTS, "analysis")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="base,lam0,lamA,lamA_exact")
    p.add_argument("--pairs", default="",
                   help="extra paired comparisons 'a:ka:b:kb,...' with k = nob (no budget) or bud (pooled "
                        "budgets), e.g. q15_exact_nocap:bud:base15:nob")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def per_question(run):
    """{idx: (correct without budget, mean correctness over the budgeted prompts, mean tokens budgeted)}"""
    nob, bud, tok = {}, {}, {}
    with open(os.path.join(RESULTS, run, "samples.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["budget"] is None:
                nob[r["idx"]] = float(r["correct"])
            else:
                bud.setdefault(r["idx"], []).append(float(r["correct"]))
                tok.setdefault(r["idx"], []).append(r["tokens"])
    return {i: (nob.get(i), sum(bud[i]) / len(bud[i]), sum(tok[i]) / len(tok[i])) for i in bud}


def ci(v):
    v = sorted(v)
    return v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]


def main(argv=None):
    args = parse_args(argv)
    runs = [r for r in args.runs.split(",") if os.path.exists(os.path.join(RESULTS, r, "samples.jsonl"))]
    data = {r: per_question(r) for r in runs}
    qids = sorted(set.intersection(*[set(d) for d in data.values()]))
    rng = random.Random(args.seed)
    boots = [[rng.choice(qids) for _ in qids] for _ in range(args.boot)]

    def stat(run, k, sample):
        return sum(data[run][q][k] for q in sample) / len(sample)

    rows = []
    for r in runs:
        for k, label in ((0, "no budget"), (1, "budgeted (pooled 50-400)")):
            pt = stat(r, k, qids)
            lo, hi = ci([stat(r, k, s) for s in boots])
            rows.append({"what": f"{r} {label}", "value": pt, "ci_lo": lo, "ci_hi": hi})

    def model_of(run):
        with open(os.path.join(RESULTS, run, "eval_args.json"), encoding="utf-8") as f:
            return json.load(f)["args"]["model"]

    # Default comparisons only between runs of the SAME base model (base / lam0 are 0.5B);
    # cross-size comparisons are requested explicitly with --pairs.
    same = {r: "base" in runs and model_of(r) == model_of("base") for r in runs}
    comps = []
    for r in runs:
        if not same[r]:
            continue
        if r != "base" and "base" in runs:
            comps += [(r, 1, "base", 0), (r, 1, "base", 1)]
        if r not in ("base", "lam0") and "lam0" in runs:
            comps.append((r, 1, "lam0", 1))
    kmap = {"nob": 0, "bud": 1}
    for x in args.pairs.split(","):
        if x:
            a, ka, b, kb = x.split(":")
            if a in runs and b in runs:
                comps.append((a, kmap[ka], b, kmap[kb]))
    names = {0: "no budget", 1: "budgeted"}
    for a, ka, b, kb in comps:
        pt = stat(a, ka, qids) - stat(b, kb, qids)
        lo, hi = ci([stat(a, ka, s) - stat(b, kb, s) for s in boots])
        rows.append({"what": f"{a} {names[ka]} − {b} {names[kb]}", "value": pt, "ci_lo": lo, "ci_hi": hi})

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "accuracy_ci.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["what", "value", "ci_lo", "ci_hi"])
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    md = [f"# Accuracy with 95 % bootstrap CIs ({len(qids)} questions, {args.boot} paired resamples)\n",
          "| quantity | accuracy / difference (points) | 95 % CI |", "|---|---|---|"]
    for row in rows:
        fmt = "{:+.1f}" if "−" in row["what"] else "{:.1f}"     # sign only for differences
        v, lo, hi = (fmt.format(100 * row[k]) for k in ("value", "ci_lo", "ci_hi"))
        md.append(f"| {row['what']} | {v} | [{lo}, {hi}] |")
    with open(os.path.join(OUT_DIR, "accuracy_ci.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
