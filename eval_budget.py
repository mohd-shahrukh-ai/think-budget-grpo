#!/usr/bin/env python
"""
eval_budget.py — evaluate a model (optionally with a LoRA adapter) on the GSM8K test split
under several thinking budgets written in the prompt, plus the no-budget prompt.

Decoding is greedy (deterministic). max_new_tokens (700) is far above every budget, so
overshoot is measured and not hidden by truncation.

Outputs:
    results/<name>/samples.jsonl   one line per (setting, question)
    results/<name>/summary.csv     one row per setting
    results/<name>/eval_args.json  arguments, engine, versions, runtime

Examples:
    python eval_budget.py --name base
    python eval_budget.py --name lamA --adapter runs/lamA/final
    python eval_budget.py --name smoke --adapter runs/smoke/final --n 20 --budgets 50,100
"""

import argparse
import csv
import json
import os
import statistics
import time

from common import (DEFAULT_MODEL, EVAL_BUDGETS, HF_GREEDY_KWARGS, build_chat_prompt,
                    count_tokens, dtype_kwargs, extract_answer_lenient, extract_answer_strict,
                    gold_answer, gold_difficulty, is_correct, parse_budgets, setting_label)

GSM8K_TEST_SIZE = 1319

SUMMARY_FIELDS = ["budget", "n", "accuracy", "accuracy_lenient", "format_rate",
                  "mean_tokens", "median_tokens", "p90_tokens", "truncated_rate",
                  "within_budget", "within_budget_10pct", "mean_overflow_ratio",
                  "mean_abs_rel_error"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="results go to results/<name>/")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", default=None, help="optional LoRA adapter directory")
    p.add_argument("--n", type=int, default=500, help=f"number of test questions (max {GSM8K_TEST_SIZE})")
    p.add_argument("--budgets", default=",".join(map(str, EVAL_BUDGETS)))
    p.add_argument("--skip_no_budget", action="store_true", help="do not evaluate the no-budget prompt")
    p.add_argument("--max_new_tokens", type=int, default=700)
    p.add_argument("--engine", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--batch_size", type=int, default=32, help="HF engine batch size")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------
# Generation engines. Both return [(text, truncated), ...] in the order of `prompts`.
# ---------------------------------------------------------------------------------------------
def pick_engine(engine):
    if engine != "auto":
        return engine
    try:
        import vllm  # noqa: F401
        return "vllm"
    except Exception:  # noqa: BLE001
        return "hf"


def generate_vllm(model_name, adapter, prompts, max_new_tokens):
    from vllm import LLM, SamplingParams
    llm_kwargs = dict(model=model_name, gpu_memory_utilization=0.85, seed=0)
    if adapter:
        llm_kwargs.update(enable_lora=True, max_lora_rank=64)
    llm = LLM(**llm_kwargs)
    # Explicit greedy settings (temperature 0, no repetition penalty) — identical to HF_GREEDY_KWARGS.
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, repetition_penalty=1.0)
    lora_request = None
    if adapter:
        from vllm.lora.request import LoRARequest
        lora_request = LoRARequest("adapter", 1, os.path.abspath(adapter))
    outputs = llm.generate(prompts, params, lora_request=lora_request)
    return [(o.outputs[0].text, o.outputs[0].finish_reason == "length") for o in outputs]


def generate_hf(model_name, adapter, tokenizer, prompts, max_new_tokens, batch_size):
    import torch
    from transformers import AutoModelForCausalLM

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_name, **dtype_kwargs(dtype))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.to(device).eval()

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos_ids.add(tokenizer.eos_token_id)
    eos_ids.discard(None)

    tokenizer.padding_side = "left"
    results, t0 = [], time.time()
    n_batches = (len(prompts) + batch_size - 1) // batch_size
    for b in range(n_batches):
        batch = prompts[b * batch_size:(b + 1) * batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.pad_token_id, **HF_GREEDY_KWARGS)
        gen = out[:, enc["input_ids"].shape[1]:]
        for row in gen.tolist():
            finished = any(t in eos_ids for t in row)
            results.append((tokenizer.decode(row, skip_special_tokens=True), not finished))
        print(f"[hf] batch {b + 1}/{n_batches}  ({time.time() - t0:.0f}s)", flush=True)
    return results


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def percentile(values, q):
    """Linear-interpolation percentile (same as numpy's default)."""
    xs = sorted(values)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(records, budget):
    toks = [r["tokens"] for r in records]
    row = {
        "budget": setting_label(budget),
        "n": len(records),
        "accuracy": mean(r["correct"] for r in records),
        "accuracy_lenient": mean(r["correct_lenient"] for r in records),
        "format_rate": mean(r["has_format"] for r in records),
        "mean_tokens": mean(toks),
        "median_tokens": statistics.median(toks) if toks else float("nan"),
        "p90_tokens": percentile(toks, 90),
        "truncated_rate": mean(r["truncated"] for r in records),
    }
    if budget is None:
        for k in ("within_budget", "within_budget_10pct", "mean_overflow_ratio", "mean_abs_rel_error"):
            row[k] = ""
    else:
        B = budget
        row["within_budget"] = mean(t <= B for t in toks)              # MAIN adherence metric
        row["within_budget_10pct"] = mean(t <= 1.1 * B for t in toks)
        row["mean_overflow_ratio"] = mean(max(0, t - B) / B for t in toks)   # uncapped
        row["mean_abs_rel_error"] = mean(abs(t - B) / B for t in toks)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def print_table(rows):
    cols = [("budget", "budget", "{}"), ("acc%", "accuracy", "{:.1f}"),
            ("acc_len%", "accuracy_lenient", "{:.1f}"), ("fmt%", "format_rate", "{:.1f}"),
            ("mean_tok", "mean_tokens", "{:.1f}"), ("med_tok", "median_tokens", "{:.0f}"),
            ("p90_tok", "p90_tokens", "{:.0f}"), ("trunc%", "truncated_rate", "{:.1f}"),
            ("within%", "within_budget", "{:.1f}"), ("within10%", "within_budget_10pct", "{:.1f}")]
    pct = {"accuracy", "accuracy_lenient", "format_rate", "truncated_rate",
           "within_budget", "within_budget_10pct"}
    lines = [[h for h, _, _ in cols]]
    for r in rows:
        line = []
        for _, key, fmt in cols:
            v = r[key]
            if v == "" or v is None:
                line.append("-")
            else:
                line.append(fmt.format(v * 100 if key in pct else v))
        lines.append(line)
    widths = [max(len(l[i]) for l in lines) for i in range(len(cols))]
    for i, l in enumerate(lines):
        print("  ".join(s.rjust(w) for s, w in zip(l, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))


# ---------------------------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_dir = os.path.join("results", args.name)
    os.makedirs(out_dir, exist_ok=True)

    n = max(1, min(args.n, GSM8K_TEST_SIZE))
    test = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
    questions = list(test["question"])
    answers = list(test["answer"])
    golds = [gold_answer(a) for a in answers]
    difficulties = [gold_difficulty(a) for a in answers]

    budgets = parse_budgets(args.budgets)
    settings = ([] if args.skip_no_budget else [None]) + budgets

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    jobs = [(b, i) for b in settings for i in range(n)]
    prompts = [build_chat_prompt(tokenizer, questions[i], b) for b, i in jobs]

    engine = pick_engine(args.engine)
    print(f"[eval] {args.name}: {n} questions x {len(settings)} settings = {len(prompts)} "
          f"generations, engine={engine}, adapter={args.adapter}", flush=True)
    t0 = time.time()
    if engine == "vllm":
        outputs = generate_vllm(args.model, args.adapter, prompts, args.max_new_tokens)
    else:
        outputs = generate_hf(args.model, args.adapter, tokenizer, prompts,
                              args.max_new_tokens, args.batch_size)
    gen_seconds = time.time() - t0

    # ---------------- per-sample records
    by_setting = {setting_label(b): [] for b in settings}
    with open(os.path.join(out_dir, "samples.jsonl"), "w", encoding="utf-8") as f:
        for (b, i), (text, truncated) in zip(jobs, outputs):
            pred = extract_answer_strict(text)
            pred_len = extract_answer_lenient(text)
            rec = {"idx": i, "budget": b, "gold": golds[i], "difficulty": difficulties[i],
                   "text": text, "tokens": count_tokens(tokenizer, text),
                   "pred": pred, "correct": is_correct(pred, golds[i]),
                   "correct_lenient": is_correct(pred_len, golds[i]),
                   "has_format": pred is not None, "truncated": bool(truncated)}
            by_setting[setting_label(b)].append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------------- summary
    rows = [summarize(by_setting[setting_label(b)], b) for b in settings]
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)

    meta = {"args": vars(args), "engine": engine, "n_questions": n,
            "settings": [setting_label(b) for b in settings],
            "generation_seconds": round(gen_seconds, 1),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out_dir, "eval_args.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[eval] {args.name}  ({n} questions, {gen_seconds / 60:.1f} min, engine={engine})")
    print_table(rows)
    print(f"\nSaved {out_dir}/samples.jsonl and {out_dir}/summary.csv")


if __name__ == "__main__":
    main()
