#!/usr/bin/env python
"""
train_grpo.py — GRPO + LoRA fine-tuning that teaches a small instruct model to follow a
thinking budget written in the prompt ("keep your whole response within B tokens").

Rewards (each is a separate function, so TRL logs it as rewards/<name>/mean):
    correctness : 1.0 if the strict answer ('####' or \\boxed) is correct, else 0.0
    format_ok   : 0.2 if a strict answer ('####' or \\boxed) is present, else 0.0
    budget      : -lam * budget_penalty(tokens, B, mode)      (only if lam > 0)
lam = 0 is the CONTROL run: the budget is still in the prompt, but it is never rewarded.

Examples:
    python train_grpo.py --name smoke --preset smoke --lam 0.5
    python train_grpo.py --name lamA  --preset lite  --lam 0.5 --resume
    python train_grpo.py --name smoke --preset smoke --max_steps 7 --resume   # resume test

Heavy libraries (torch, transformers, trl, peft, datasets) are imported inside main(), so
`--help` works on a machine without them.
"""

import argparse
import dataclasses
import glob
import json
import os
import sys
import time

from common import (DEFAULT_MODEL, TRAIN_BUDGETS_FULL, TRAIN_BUDGETS_LITE, assign_budgets,
                    budget_penalty, build_messages, completion_text, count_tokens, dtype_kwargs,
                    extract_answer_strict, gold_answer, is_correct)

# In current TRL, per_device_train_batch_size counts COMPLETIONS (not prompts), and
# per_device * accum must be divisible by num_generations. All presets satisfy that.
PRESETS = {
    "smoke": dict(max_steps=5, num_generations=4, per_device=8, accum=1,
                  max_completion_length=128, budgets=[50, 100], save_steps=5),
    "lite": dict(max_steps=250, num_generations=4, per_device=16, accum=2,
                 max_completion_length=320, budgets=TRAIN_BUDGETS_LITE, save_steps=25),
    "full": dict(max_steps=500, num_generations=8, per_device=16, accum=4,
                 max_completion_length=512, budgets=TRAIN_BUDGETS_FULL, save_steps=50),
}

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# GRPOConfig keys that matter for the experiment. If the installed TRL does not know one of
# them, the run would quietly become a different experiment, so the script stops with an error.
CRITICAL_CONFIG_KEYS = {"loss_type", "mask_truncated_completions", "beta", "num_generations",
                        "max_completion_length", "temperature"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run name; outputs go to runs/<name>/")
    p.add_argument("--preset", choices=sorted(PRESETS), default="lite")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--lam", type=float, default=0.5, help="budget-reward weight lambda (0 = control run)")
    p.add_argument("--mode", choices=["max", "exact"], default="max",
                   help="budget as a ceiling (max) or as a target (exact)")
    p.add_argument("--penalty_cap", type=float, default=1.0,
                   help="cap of the normalised budget penalty (default 1.0; <= 0 disables the cap)")
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--beta", type=float, default=0.02, help="KL coefficient")
    p.add_argument("--temperature", type=float, default=0.9, help="sampling temperature for rollouts")
    p.add_argument("--lora_r", type=int, default=16, help="LoRA rank (alpha = 2 * r)")
    p.add_argument("--max_steps", type=int, default=None, help="override the preset")
    p.add_argument("--per_device", type=int, default=None, help="override the preset (completions per device)")
    p.add_argument("--accum", type=int, default=None, help="override the preset (gradient accumulation)")
    p.add_argument("--use_vllm", action="store_true", help="vLLM colocate generation (speed-up only)")
    p.add_argument("--resume", action="store_true", help="continue from runs/<name>/checkpoint-* if present")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report_to", default="none")
    return p.parse_args(argv)


def resolve_preset(args):
    """Preset values with CLI overrides applied, plus a divisibility check."""
    cfg = dict(PRESETS[args.preset])
    for key in ("max_steps", "per_device", "accum"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if (cfg["per_device"] * cfg["accum"]) % cfg["num_generations"] != 0:
        sys.exit(f"per_device ({cfg['per_device']}) * accum ({cfg['accum']}) must be divisible "
                 f"by num_generations ({cfg['num_generations']}).")
    return cfg


def build_grpo_config(GRPOConfig, **kwargs):
    """Version-safe GRPOConfig: keep only keys that exist in this TRL version's dataclass and
    PRINT every dropped key (fields such as warmup_ratio / max_prompt_length were removed in
    recent TRL). Dropping one of CRITICAL_CONFIG_KEYS raises an error."""
    valid = {f.name for f in dataclasses.fields(GRPOConfig)}
    kept = {k: v for k, v in kwargs.items() if k in valid}
    dropped = sorted(set(kwargs) - valid)
    if dropped:
        print(f"[config] keys NOT supported by this TRL version, dropped: {dropped}", flush=True)
    critical = sorted(set(dropped) & CRITICAL_CONFIG_KEYS)
    if critical:
        sys.exit(f"[config] critical GRPOConfig keys unsupported by this TRL version: {critical}. "
                 f"Training would not match the study design — upgrade TRL.")
    return GRPOConfig(**kept), kept


def make_reward_funcs(tokenizer, lam, mode, samples_path, cap=1.0):
    """Build the reward functions. TRL passes extra dataset columns (gold, budget) as keyword
    arguments, one value per completion, and logs each function under its __name__."""
    state = {"calls": 0}

    def correctness(completions, gold, budget, **kw):
        texts = [completion_text(c) for c in completions]
        rewards = [1.0 if is_correct(extract_answer_strict(t), g) else 0.0
                   for t, g in zip(texts, gold)]
        state["calls"] += 1
        if state["calls"] % 10 == 0 and texts:
            # One sample every 10th call, to inspect for reward hacking during training.
            ts = kw.get("trainer_state")
            rec = {"call": state["calls"],
                   "step": getattr(ts, "global_step", None),
                   "budget": int(budget[0]),
                   "tokens": count_tokens(tokenizer, texts[0]),
                   "correct": bool(rewards[0]),
                   "gold": gold[0],
                   "text": texts[0]}
            with open(samples_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rewards

    def format_ok(completions, **kw):
        return [0.2 if extract_answer_strict(completion_text(c)) is not None else 0.0
                for c in completions]

    def budget_reward(completions, budget, **kw):
        return [-lam * budget_penalty(count_tokens(tokenizer, completion_text(c)), int(b), mode, cap)
                for c, b in zip(completions, budget)]

    budget_reward.__name__ = "budget"   # TRL logs it as rewards/budget/mean

    funcs = [correctness, format_ok]
    if lam > 0:                         # λ = 0 is the control: budget in prompt, never rewarded
        funcs.append(budget_reward)
    return funcs


def build_dataset(seed, budgets):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed)
    ds = ds.add_column("budget", assign_budgets(len(ds), budgets, seed))

    def to_row(ex):
        return {"prompt": build_messages(ex["question"], ex["budget"]),
                "gold": gold_answer(ex["answer"]),
                "budget": ex["budget"]}

    return ds.map(to_row, remove_columns=["question", "answer"])


def main(argv=None):
    args = parse_args(argv)
    preset = resolve_preset(args)

    import peft
    import torch
    import transformers
    import trl
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    run_dir = os.path.join("runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train_log.jsonl")
    samples_path = os.path.join(run_dir, "samples_during_training.jsonl")

    checkpoints = glob.glob(os.path.join(run_dir, "checkpoint-*"))
    resuming = bool(args.resume and checkpoints)
    if checkpoints and not args.resume:
        sys.exit(f"{run_dir} already contains checkpoints. Pass --resume to continue the run, "
                 f"or delete the folder to start over.")
    if not resuming:
        # Fresh start: reset the per-run logs (on resume they are appended, so steps continue).
        for path in (log_path, samples_path):
            open(path, "w").close()

    set_seed(args.seed)

    # ---------------- model + tokenizer
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, **dtype_kwargs(dtype))
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_cfg = dict(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                    task_type="CAUSAL_LM", target_modules=LORA_TARGETS)
    lora = LoraConfig(**lora_cfg)

    # ---------------- data + rewards
    train_ds = build_dataset(args.seed, preset["budgets"])
    reward_funcs = make_reward_funcs(tokenizer, args.lam, args.mode, samples_path, args.penalty_cap)
    print(f"[data] {len(train_ds)} training prompts, budgets {preset['budgets']}")
    print(f"[reward] functions: {[f.__name__ for f in reward_funcs]}  (lambda={args.lam}, mode={args.mode}, "
          f"penalty_cap={args.penalty_cap if args.penalty_cap > 0 else 'none'})")

    # ---------------- GRPO config
    max_steps = preset["max_steps"]
    config_kwargs = dict(
        output_dir=run_dir,
        max_steps=max_steps,
        num_generations=preset["num_generations"],
        per_device_train_batch_size=preset["per_device"],
        gradient_accumulation_steps=preset["accum"],
        max_completion_length=preset["max_completion_length"],
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * max_steps)),
        beta=args.beta,
        temperature=args.temperature,
        # dr_grpo: normal GRPO divides each answer's loss by its own length, which biases the
        # answer length (Liu et al. 2025). That matters in a study about length.
        loss_type="dr_grpo",
        # cut-off answers are over budget anyway, so they stay in the loss and get the
        # budget penalty.
        mask_truncated_completions=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16,
        fp16=False,
        logging_steps=1,
        save_steps=preset["save_steps"],
        save_total_limit=3,
        seed=args.seed,
        report_to=args.report_to,
        remove_unused_columns=False,   # keep gold / budget for the reward functions
        use_vllm=args.use_vllm,
    )
    if args.use_vllm:
        config_kwargs.update(vllm_mode="colocate", vllm_gpu_memory_utilization=0.3)
    grpo_config, kept_config = build_grpo_config(GRPOConfig, **config_kwargs)

    # ---------------- logging callback
    class JsonlLogCallback(TrainerCallback):
        """Append every TRL log dict as one JSON line: {"step": global_step, **logs}."""

        def on_log(self, args_, state, control, logs=None, **kwargs):
            if logs is None or not state.is_world_process_zero:
                return
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, **logs}, default=float) + "\n")

    # ---------------- run_args.json (all arguments + resolved preset + versions)
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "trl": trl.__version__, "peft": peft.__version__}
    try:
        import vllm
        versions["vllm"] = vllm.__version__
    except Exception:  # noqa: BLE001 — vLLM is optional
        versions["vllm"] = None
    run_args = {"args": vars(args), "preset": preset, "lora": lora_cfg,
                "grpo_config": {k: v for k, v in kept_config.items()},
                "versions": versions,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "dtype": str(dtype)}
    with open(os.path.join(run_dir, "run_args.json"), "w", encoding="utf-8") as f:
        json.dump(run_args, f, indent=2, default=str)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=lora,
        callbacks=[JsonlLogCallback()],
    )

    # ---------------- train
    if resuming:
        print(f"[resume] found {len(checkpoints)} checkpoint(s) in {run_dir}; resuming")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resuming else None)
    seconds = time.time() - t0

    # Wall-clock record per (re)start, used to report GPU-hours.
    with open(os.path.join(run_dir, "timing.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                            "seconds": round(seconds, 1), "resumed": resuming,
                            "final_step": trainer.state.global_step,
                            "peak_torch_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                            if torch.cuda.is_available() else None}) + "\n")

    # ---------------- save adapter + tokenizer
    final_dir = os.path.join(run_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[done] {trainer.state.global_step} steps in {seconds / 60:.1f} min; adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
