#!/usr/bin/env python
"""
probe_format.py — how does the BASE model write its final answer when sampled like a GRPO rollout?

This probe motivated accepting '\\boxed{N}' as a final-answer marker (see REPORT.md, section 3.2).
It samples G answers for each of the first --n training prompts (same budgets, prompt and sampling
settings as the lite preset: T=0.9, top_p 1, no top-k, no repetition penalty, max 320 new tokens)
and counts the answer markers DIRECTLY in the text (independent of the parser in common.py):
  * '####' followed by a number   (the format the prompt asks for)
  * '\\boxed{'                     (the format Qwen2.5 prefers)
It also reports how many GRPO groups would get reward variance from correctness/format under a
'####'-only parser and under the current parser ('####' or '\\boxed').

Output: results/analysis/format_probe.json

Example:
    CUDA_VISIBLE_DEVICES=0 python probe_format.py --n 128 --G 4 --seed 0
"""

import argparse
import json
import os
import re


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=128, help="number of training prompts")
    p.add_argument("--G", type=int, default=4, help="samples per prompt (GRPO group size)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=320)
    p.add_argument("--batch", type=int, default=32, help="prompts per generate call")
    return p.parse_args(argv)


HASH_RE = re.compile(r"####\s*[*$\s]*-?\s*\$?\s*\d")


def hash_only_answer(text):
    """Old parser: number after the last '####' only."""
    from common import _STRICT_RE
    pos = text.rfind("####")
    if pos < 0:
        return None
    m = _STRICT_RE.match(text[pos + 4:])
    return None if not m else (("-" if (m.group(1) or m.group(2)) else "") + m.group(3).replace(",", ""))


def main(argv=None):
    args = parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from common import (DEFAULT_MODEL, TRAIN_BUDGETS_LITE, dtype_kwargs, extract_answer_strict,
                        extract_answer_lenient, is_correct)
    from train_grpo import build_dataset

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, **dtype_kwargs(torch.bfloat16)).cuda().eval()
    ds = build_dataset(42, TRAIN_BUDGETS_LITE).select(range(args.n))   # same data/budgets as training
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in ds]

    c = dict(samples=0, hash_number=0, boxed=0, correct_hash_only=0, correct_hash_or_boxed=0, correct_lenient=0,
             groups=0, groups_with_signal_hash_only=0, groups_with_signal_hash_or_boxed=0)
    for b in range(0, len(prompts), args.batch):
        enc = tok(prompts[b:b + args.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=0.9, top_p=1.0, top_k=0,
                                 repetition_penalty=1.0, max_new_tokens=args.max_new_tokens,
                                 num_return_sequences=args.G, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j in range(len(texts) // args.G):
            gold = ds[b + j]["gold"]
            grp = texts[args.G * j:args.G * (j + 1)]
            old = [hash_only_answer(t) for t in grp]
            new = [extract_answer_strict(t) for t in grp]
            c["samples"] += len(grp)
            c["hash_number"] += sum(HASH_RE.search(t) is not None for t in grp)
            c["boxed"] += sum("\\boxed{" in t for t in grp)
            c["correct_hash_only"] += sum(is_correct(a, gold) for a in old)
            c["correct_hash_or_boxed"] += sum(is_correct(a, gold) for a in new)
            c["correct_lenient"] += sum(is_correct(extract_answer_lenient(t), gold) for t in grp)
            c["groups"] += 1
            # reward = correctness + 0.2 * format: variance iff the per-answer rewards differ
            r_old = [is_correct(a, gold) + 0.2 * (a is not None) for a in old]
            r_new = [is_correct(a, gold) + 0.2 * (a is not None) for a in new]
            c["groups_with_signal_hash_only"] += len(set(r_old)) > 1
            c["groups_with_signal_hash_or_boxed"] += len(set(r_new)) > 1

    res = {"settings": vars(args), "counts": c,
           "rates": {k: round(c[k] / c["samples"], 4) for k in
                     ("hash_number", "boxed", "correct_hash_only", "correct_hash_or_boxed", "correct_lenient")}}
    res["rates"]["groups_with_signal_hash_only"] = round(c["groups_with_signal_hash_only"] / c["groups"], 4)
    res["rates"]["groups_with_signal_hash_or_boxed"] = round(c["groups_with_signal_hash_or_boxed"] / c["groups"], 4)
    os.makedirs("results/analysis", exist_ok=True)
    with open("results/analysis/format_probe.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
