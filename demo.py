#!/usr/bin/env python
"""
demo.py — side-by-side Gradio demo: base model (LEFT) vs. budget-trained adapter (RIGHT).

Both columns use the SAME prompt, token counter and greedy decoding as eval_budget.py.
The base model is the same network with the LoRA adapter switched off
(`with model.disable_adapter():`), so only one copy of the weights is loaded.

    python demo.py --adapter runs/lamA/final                 # local, port 7860
    python demo.py --adapter runs/lamA/final --share         # public gradio.live link

For a scripted check without the UI:
    from demo import load_model, generate_answer
    model, tok = load_model("Qwen/Qwen2.5-0.5B-Instruct", "runs/lamA/final")
    text, status = generate_answer(model, tok, "question ...", 50, use_adapter=True)
"""

import argparse
import contextlib

from common import (DEFAULT_MODEL, HF_GREEDY_KWARGS, build_chat_prompt, count_tokens,
                    dtype_kwargs, extract_answer_lenient, extract_answer_strict)

# Three GSM8K test questions (test split, items 0-2).
EXAMPLES = [
    "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes "
    "muffins for her friends every day with four. She sells the remainder at the farmers' "
    "market daily for $2 per fresh duck egg. How much in dollars does she make every day at "
    "the farmers' market?",
    "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in "
    "total does it take?",
    "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in "
    "$50,000 in repairs. This increased the value of the house by 150%. How much profit did "
    "he make?",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", required=True, help="trained LoRA adapter, e.g. runs/lamA/final")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--max_new_tokens", type=int, default=700, help="same as eval_budget.py")
    return p.parse_args(argv)


def load_model(model_name, adapter):
    """Base model + (unmerged) LoRA adapter, so the adapter can be switched off per call."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, **dtype_kwargs(dtype)).to(device)
    model = PeftModel.from_pretrained(base, adapter).eval()
    return model, tokenizer


def status_line(n_tokens, budget, answer):
    if n_tokens <= budget:
        verdict = "within budget"
    else:
        verdict = f"over budget by {n_tokens - budget}"
    return f"**{n_tokens} tokens** — {verdict} — answer: **{answer}**"


def generate_answer(model, tokenizer, question, budget, use_adapter=True, max_new_tokens=700):
    """Greedy answer for one question. Returns (response text, status markdown line)."""
    import torch

    budget = int(budget)
    prompt = build_chat_prompt(tokenizer, question, budget)
    # String prompt -> tokenizer(...): robust across transformers versions.
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    ctx = contextlib.nullcontext() if use_adapter else model.disable_adapter()
    with ctx, torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             pad_token_id=tokenizer.pad_token_id, **HF_GREEDY_KWARGS)
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    n = count_tokens(tokenizer, text)
    answer = extract_answer_strict(text)
    if answer is None:
        lenient = extract_answer_lenient(text)
        answer = (f"no final answer (#### or \\boxed) (last number: {lenient})" if lenient
                  else "none found")
    return text, status_line(n, budget, answer)


def build_ui(model, tokenizer, max_new_tokens=700):
    import gradio as gr

    def compare(question, budget):
        if not question or not question.strip():
            return "", "Please enter a question.", "", ""
        base_text, base_status = generate_answer(model, tokenizer, question, budget, False, max_new_tokens)
        tuned_text, tuned_status = generate_answer(model, tokenizer, question, budget, True, max_new_tokens)
        return base_text, base_status, tuned_text, tuned_status

    with gr.Blocks(title="Think Fast, Think Slow") as ui:
        gr.Markdown("# Think Fast, Think Slow — reasoning on a token budget\n"
                    "Qwen2.5-0.5B-Instruct: base model vs. GRPO-trained LoRA adapter. "
                    "The budget is written into the prompt; decoding is greedy.")
        with gr.Row():
            question = gr.Textbox(label="Math question", lines=4, scale=3)
            with gr.Column(scale=1):
                budget = gr.Slider(30, 400, value=150, step=10, label="Thinking budget (tokens)")
                run = gr.Button("Solve", variant="primary")
        gr.Examples(examples=[[q, 100] for q in EXAMPLES], inputs=[question, budget])
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Base model")
                base_out = gr.Textbox(label="Response", lines=14)
                base_status = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Budget-trained (GRPO + LoRA)")
                tuned_out = gr.Textbox(label="Response", lines=14)
                tuned_status = gr.Markdown()
        outputs = [base_out, base_status, tuned_out, tuned_status]
        run.click(compare, inputs=[question, budget], outputs=outputs)
        question.submit(compare, inputs=[question, budget], outputs=outputs)
    return ui


def main(argv=None):
    args = parse_args(argv)
    model, tokenizer = load_model(args.model, args.adapter)
    ui = build_ui(model, tokenizer, args.max_new_tokens)
    ui.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
