#!/usr/bin/env python
"""
analyze_difficulty.py — RQ5: does a model spend more tokens on harder problems?

Difficulty = number of '<<...>>' calculator annotations in the GSM8K reference solution
(common.gold_difficulty), capped at 7 ("7+") as in figure 5. For each run, at one budget
(default 400, as in figure 5) and for the no-budget prompt:
  * mean tokens and accuracy per difficulty level,
  * Spearman rank correlation between difficulty and tokens over all questions,
  * OLS slope of tokens per extra calculator step.

Outputs: results/analysis/difficulty.csv and results/analysis/difficulty.md

Example:
    python analyze_difficulty.py --runs base,lam0,lamA,lamA_exact --budget 400
"""

import argparse
import csv
import json
import os

RESULTS = "results"
OUT_DIR = os.path.join(RESULTS, "analysis")
CAP = 7


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="base,lam0,lamA,lamA_exact")
    p.add_argument("--budget", type=int, default=400)
    return p.parse_args(argv)


def ranks(xs):
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def main(argv=None):
    args = parse_args(argv)
    rows, md_rows = [], []
    for run in [r for r in args.runs.split(",") if r]:
        path = os.path.join(RESULTS, run, "samples.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        for setting in (None, args.budget):
            sub = [r for r in recs if r["budget"] == setting]
            if not sub:
                continue
            d = [min(r["difficulty"], CAP) for r in sub]
            t = [r["tokens"] for r in sub]
            rho = pearson(ranks(d), ranks(t))
            md_ = sum(d) / len(d)
            slope = (sum((x - md_) * (y - sum(t) / len(t)) for x, y in zip(d, t)) /
                     sum((x - md_) ** 2 for x in d))
            row = {"run": run, "budget": "none" if setting is None else setting, "n": len(sub),
                   "spearman_difficulty_tokens": round(rho, 4), "tokens_per_step": round(slope, 2)}
            for lvl in range(1, CAP + 1):
                grp = [r for r, x in zip(sub, d) if x == lvl]
                row[f"tok_d{lvl}"] = round(sum(r["tokens"] for r in grp) / len(grp), 1) if grp else ""
                row[f"acc_d{lvl}"] = round(sum(r["correct"] for r in grp) / len(grp), 4) if grp else ""
                row[f"n_d{lvl}"] = len(grp)
            rows.append(row)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "difficulty.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lv = [str(l) if l < CAP else f"{CAP}+" for l in range(1, CAP + 1)]
    md = [f"# RQ5 — tokens vs difficulty (difficulty = # calculator steps, capped at {CAP}+)\n",
          "| run | prompt | Spearman ρ | tokens / step | " + " | ".join(f"tok d={x}" for x in lv) +
          " | " + " | ".join(f"acc % d={x}" for x in lv) + " |",
          "|---|---|---|---|" + "---|" * (2 * CAP)]
    for r in rows:
        md.append(f"| {r['run']} | {r['budget']} | {r['spearman_difficulty_tokens']:.3f} | {r['tokens_per_step']:.1f} | "
                  + " | ".join(f"{r[f'tok_d{l}']}" for l in range(1, CAP + 1)) + " | "
                  + " | ".join("" if r[f'acc_d{l}'] == "" else f"{100 * r[f'acc_d{l}']:.0f}"
                               for l in range(1, CAP + 1)) + " |")
    md.append("\nQuestions per difficulty level (same for every run): " +
              ", ".join(f"d={x}: {rows[0][f'n_d{l}']}" for l, x in zip(range(1, CAP + 1), lv)))
    with open(os.path.join(OUT_DIR, "difficulty.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
