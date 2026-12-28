#!/usr/bin/env python
"""
make_examples.py — qualitative examples for the report (figures/examples.md).

Selection rules are FIXED in code (no hand-picking), and each one is stated in the output file:
  A. Same question at budgets 50 / 150 / 400 for the best run: the FIRST test question (lowest
     idx) that the run answers correctly at all three budgets.
  B. Failure 1 (over-compression): the first question that the base model answers correctly
     without a budget but the best run gets wrong at B=50 (with a shorter answer).
  C. Failure 2 (budget overrun): the best run's answer with the largest overshoot at B=50.
  D. Extra (base model, budget leakage): the first base answer at B=150 that mentions "tokens"
     and is wrong.

Example:
    python make_examples.py --run lamA
"""

import argparse
import json
import os
import re


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="lamA")
    p.add_argument("--base", default="base")
    p.add_argument("--out", default="figures/examples.md")
    return p.parse_args(argv)


def load(run):
    out = {}
    with open(os.path.join("results", run, "samples.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["idx"], r["budget"])] = r
    return out


def block(r, label):
    ok = "correct" if r["correct"] else "wrong"
    b = r["budget"]
    within = "" if b is None else (" — within budget" if r["tokens"] <= b else f" — over budget by {r['tokens'] - b}")
    return (f"**{label}** — {r['tokens']} tokens{within} — predicted {r['pred']}, gold {r['gold']}, {ok}\n\n"
            f"```text\n{r['text'].strip()}\n```\n")


def main(argv=None):
    args = parse_args(argv)
    from datasets import load_dataset
    qs = load_dataset("openai/gsm8k", "main", split="test")["question"]
    S, B = load(args.run), load(args.base)
    idxs = sorted({i for i, _ in S})
    md = [f"# Qualitative examples — run `{args.run}` (greedy decoding, GSM8K test)\n",
          "Every example was chosen by a fixed rule (stated above each one) by `make_examples.py`, "
          "not by hand. Token counts use the same tokenizer count as the evaluation.\n"]

    # A — same question at 50 / 150 / 400
    a = next(i for i in idxs if all(S[(i, b)]["correct"] for b in (50, 150, 400)))
    md += [f"## A. One question at budgets 50, 150 and 400\n",
           f"Rule: first test question (idx {a}) that `{args.run}` answers correctly at all three budgets.\n",
           f"> {qs[a]}\n"]
    for b in (50, 150, 400):
        md.append(block(S[(a, b)], f"A{(50, 150, 400).index(b) + 1}. budget {b}"))
    toks = [S[(a, b)]["tokens"] for b in (50, 150, 400)]
    md.append(f"Lengths at 50 / 150 / 400: {toks[0]} / {toks[1]} / {toks[2]} tokens. For comparison, the base "
              f"model's answer to this question without a budget has {B[(a, None)]['tokens']} tokens.\n")

    # B — over-compression failure
    b_i = next(i for i in idxs if B[(i, None)]["correct"] and not S[(i, 50)]["correct"]
               and S[(i, 50)]["tokens"] < B[(i, None)]["tokens"])
    md += ["## B. Failure 1 — over-compression\n",
           f"Rule: first question (idx {b_i}) that the base model solves without a budget but `{args.run}` "
           f"gets wrong at B=50 with a shorter answer.\n", f"> {qs[b_i]}\n",
           block(B[(b_i, None)], "Base model, no budget"), block(S[(b_i, 50)], f"{args.run}, budget 50")]

    # C — largest overrun at B=50
    c_i = max(idxs, key=lambda i: (S[(i, 50)]["tokens"], -i))
    md += ["## C. Failure 2 — budget overrun\n",
           f"Rule: the `{args.run}` answer with the largest overshoot at B=50 (idx {c_i}).\n", f"> {qs[c_i]}\n",
           block(S[(c_i, 50)], f"{args.run}, budget 50")]

    # D — base-model budget leakage
    d_i = next(i for i in sorted({i for i, _ in B}) if re.search(r"\btokens?\b", B[(i, 150)]["text"], re.I)
               and not B[(i, 150)]["correct"])
    md += ["## D. Extra — budget leakage in the base model\n",
           f"Rule: first base-model answer at B=150 that mentions \"tokens\" and is wrong (idx {d_i}). "
           f"The model treats the thinking budget as a quantity in the word problem.\n", f"> {qs[d_i]}\n",
           block(B[(d_i, 150)], "Base model, budget 150"), block(S[(d_i, 150)], f"{args.run}, budget 150")]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"wrote {args.out}: A idx {a}, B idx {b_i}, C idx {c_i}, D idx {d_i}")


if __name__ == "__main__":
    main()
