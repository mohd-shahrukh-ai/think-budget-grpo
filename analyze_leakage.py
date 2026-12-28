#!/usr/bin/env python
"""
analyze_leakage.py — "budget leakage": does the model mistake the thinking budget written in the
prompt for part of the math problem?

During training I saw outputs such as "Sophie has a budget of 250 tokens" or "35 tokens * 50
tokens", where the token budget B leaked into the arithmetic. For every budgeted eval sample I
measure:
  * number_leak : B appears as a stand-alone number in the response, but NOT in the question
                  (so it can't legitimately come from the problem);
  * token_talk  : the response mentions "token"/"tokens" (meta-talk about the budget);
and the accuracy of leaked vs non-leaked answers.

Outputs: results/analysis/leakage.csv and results/analysis/leakage.md

Example:
    python analyze_leakage.py --runs base,lam0,lamA,lamA_exact
"""

import argparse
import csv
import json
import os
import re

RESULTS = "results"
OUT_DIR = os.path.join(RESULTS, "analysis")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="base,lam0,lamA,lamA_exact")
    return p.parse_args(argv)


def has_number(text, b):
    """b appears as a stand-alone number (not part of 1500, 2.50, 50%, ...)."""
    return re.search(rf"(?<![\d.,]){b}(?![\d]|[.,]\d)", text) is not None


def main(argv=None):
    args = parse_args(argv)
    from datasets import load_dataset
    questions = load_dataset("openai/gsm8k", "main", split="test")["question"]

    rows = []
    for run in [r for r in args.runs.split(",") if r]:
        path = os.path.join(RESULTS, run, "samples.jsonl")
        if not os.path.exists(path):
            print(f"[skip] {path} not found")
            continue
        by_b = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["budget"] is None:
                    continue
                b = int(r["budget"])
                eligible = not has_number(questions[r["idx"]], b)
                leak = eligible and has_number(r["text"], b)
                talk = re.search(r"\btokens?\b", r["text"], re.I) is not None
                by_b.setdefault(b, []).append((eligible, leak, talk, bool(r["correct"])))
        for b in sorted(by_b) + ["all"]:
            recs = [x for v in by_b.values() for x in v] if b == "all" else by_b[b]
            elig = [x for x in recs if x[0]]
            leaked = [x for x in elig if x[1]]
            clean = [x for x in elig if not x[1]]
            rows.append({
                "run": run, "budget": b, "n": len(recs), "n_eligible": len(elig),
                "number_leak_rate": len(leaked) / len(elig) if elig else float("nan"),
                "token_talk_rate": sum(x[2] for x in recs) / len(recs),
                "acc_leaked": sum(x[3] for x in leaked) / len(leaked) if leaked else float("nan"),
                "acc_not_leaked": sum(x[3] for x in clean) / len(clean) if clean else float("nan"),
                "n_leaked": len(leaked)})

    os.makedirs(OUT_DIR, exist_ok=True)
    fields = list(rows[0].keys())
    with open(os.path.join(OUT_DIR, "leakage.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    def pct(v):
        return "–" if v != v else f"{100 * v:.1f}"
    md = ["# Budget leakage (budgeted eval samples)\n",
          "number leak = budget B appears as a number in the response but not in the question "
          "(rate over questions that don't contain B); token talk = response mentions 'token(s)'.\n",
          "| run | budget | number leak % | n leaked | token talk % | acc % leaked | acc % not leaked |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | {r['budget']} | {pct(r['number_leak_rate'])} | {r['n_leaked']} | "
                  f"{pct(r['token_talk_rate'])} | {pct(r['acc_leaked'])} | {pct(r['acc_not_leaked'])} |")
    with open(os.path.join(OUT_DIR, "leakage.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
