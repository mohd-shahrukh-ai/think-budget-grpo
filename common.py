"""
common.py — shared logic for "Think Fast, Think Slow: Teaching a Small LLM to Reason on a Budget".

Training, evaluation, plots and the demo all import the prompts, answer parsing, token
counting and budget penalty from this file, so every script uses the same definitions.
torch and transformers are only imported inside helper functions, so the unit tests in
tests/test_common.py run with plain Python.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, List, Optional, Sequence

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TRAIN_BUDGETS_LITE = [50, 100, 150, 200, 250]
TRAIN_BUDGETS_FULL = [50, 100, 150, 200, 300, 400]
EVAL_BUDGETS = [50, 100, 150, 200, 300, 400]

SYSTEM_PROMPT = "You are a careful math solver."

# Greedy decoding for Hugging Face `generate`, shared by eval_budget.py (HF engine) and demo.py.
# Qwen's generation_config.json ships sampling defaults (temperature 0.7, top_p 0.8, top_k 20,
# repetition_penalty 1.05). I override all of them so HF greedy == vLLM greedy (temperature 0,
# repetition_penalty 1.0) and results are deterministic and comparable across engines.
HF_GREEDY_KWARGS = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                        repetition_penalty=1.0)

# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------
def build_user_prompt(question: str, budget: Optional[int] = None) -> str:
    """User turn. Without a budget: plain chain-of-thought instruction. With a budget B: the
    same instruction plus the thinking budget written into the prompt."""
    question = question.strip()
    if budget is None:
        return (f"{question}\n\nReason step by step, then write the final answer on the "
                f"last line as: #### <number>")
    b = int(budget)
    return (f"{question}\n\nYou have a thinking budget of {b} tokens. Reason step by step "
            f"but keep your whole response within {b} tokens, then write the final answer "
            f"on the last line as: #### <number>")


def build_messages(question: str, budget: Optional[int] = None) -> List[dict]:
    """[system, user] chat messages for one question (TRL / chat-template format)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, budget)},
    ]


def build_chat_prompt(tokenizer: Any, question: str, budget: Optional[int] = None) -> str:
    """Chat-formatted prompt STRING (generation prompt appended). Used by eval and demo so both
    feed the model exactly the same text. I always ask for a string (tokenize=False) because
    the tensor-returning behaviour of apply_chat_template changed across transformers versions."""
    return tokenizer.apply_chat_template(build_messages(question, budget), tokenize=False,
                                         add_generation_prompt=True)


def setting_label(budget: Optional[int]) -> str:
    """Name of an evaluation setting: 'none' for the no-budget prompt, else the budget."""
    return "none" if budget is None else str(int(budget))


def parse_budgets(spec: str) -> List[int]:
    """'50,100,150' -> [50, 100, 150]."""
    return [int(x) for x in str(spec).split(",") if x.strip()]

# ---------------------------------------------------------------------------------------------
# GSM8K gold fields
# ---------------------------------------------------------------------------------------------
def gold_answer(answer_field: str) -> str:
    """Gold answer: the text after the last '####', stripped, commas removed ('1,250' -> '1250')."""
    return answer_field.split("####")[-1].strip().replace(",", "")


def gold_difficulty(answer_field: str) -> int:
    """Difficulty proxy for RQ5: the number of '<<...>>' calculator annotations in the GSM8K
    reference solution (= number of arithmetic steps). Fallback when there are none: the number
    of non-empty solution lines before the '####' line."""
    n_calc = answer_field.count("<<")
    if n_calc > 0:
        return n_calc
    solution = answer_field.split("####")[0]
    return sum(1 for line in solution.splitlines() if line.strip())

# ---------------------------------------------------------------------------------------------
# Answer extraction and checking
# ---------------------------------------------------------------------------------------------
# A number: '1,250.00' (comma thousands groups), '1250', '3.5' or '.5'.
_NUM = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"

# Directly after the last '####': optional spaces / ':' / markdown bold '*', an optional minus
# sign (before or after '$'), an optional '$', then the number. Anything else -> no answer.
_STRICT_RE = re.compile(r"^[\s:*]*(-)?\s*\$?\s*(-)?\s*(" + _NUM + r")")

# Any number anywhere (lenient fallback). A '-' counts as a minus sign only if it is not glued
# to a preceding word/number, so '3-4' yields '4' rather than '-4'.
_ANY_NUM_RE = re.compile(r"((?<![\w.])-)?\$?(" + _NUM + r")")


def _boxed_content(text: str, start: int) -> Optional[str]:
    """Content of the '\\boxed{...}' that starts at `start` (nested braces allowed), with common
    LaTeX number decorations removed: '\\$' -> '', '{,}' -> ',', '\\,' and '\\!' -> ''.
    None if the brace is never closed (e.g. a truncated answer)."""
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                inner = text[i:j]
                for a, b in (("\\$", ""), ("{,}", ","), ("\\,", ""), ("\\!", "")):
                    inner = inner.replace(a, b)
                return inner
    return None


def extract_answer_strict(text: Optional[str]) -> Optional[str]:
    """Number in the LAST final-answer marker of the text (allows '$', comma thousands,
    decimals, negatives). Returns a normalised string without commas
    (e.g. '#### $1,250.00' -> '1250.00'), or None if there is no marker or no number right
    after / inside it.

    Accepted markers (whichever occurs LAST in the text is the final answer):
      * '#### <number>'   — the format the prompt asks for;
      * '\\boxed{<number>}' — added after a format probe showed that Qwen2.5-0.5B-Instruct
        rarely writes '####' (2% of 512 sampled answers) but often ends with \\boxed{} (27%),
        see results/analysis/format_probe.json. Without it GRPO had almost no correctness signal.
        A '\\boxed{}' whose content does not start with a number (e.g. '\\frac{1}{2}') counts
        as no answer."""
    if not text:
        return None
    pos_hash = text.rfind("####")
    pos_box = text.rfind("\\boxed{")
    if pos_hash < 0 and pos_box < 0:
        return None
    if pos_box > pos_hash:
        rest = _boxed_content(text, pos_box)
        if rest is None:
            return None
    else:
        rest = text[pos_hash + 4:]
    m = _STRICT_RE.match(rest)
    if not m:
        return None
    sign = "-" if (m.group(1) or m.group(2)) else ""
    return sign + m.group(3).replace(",", "")


def extract_answer_lenient(text: Optional[str]) -> Optional[str]:
    """Strict answer if present, otherwise the last number anywhere in the text (or None)."""
    strict = extract_answer_strict(text)
    if strict is not None:
        return strict
    if not text:
        return None
    last = None
    for last in _ANY_NUM_RE.finditer(text):
        pass
    if last is None:
        return None
    return ("-" if last.group(1) else "") + last.group(2).replace(",", "")


def _to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(str(x).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def is_correct(pred: Any, gold: Any) -> bool:
    """True iff both parse to floats and |pred - gold| < 1e-4."""
    p, g = _to_float(pred), _to_float(gold)
    return p is not None and g is not None and abs(p - g) < 1e-4

# ---------------------------------------------------------------------------------------------
# Tokens and the budget penalty
# ---------------------------------------------------------------------------------------------
def count_tokens(tokenizer: Any, text: str) -> int:
    """Number of tokens in a response. The SAME function is used for the training reward, the
    evaluation metrics and the demo, so 'within budget' always means the same thing."""
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def budget_penalty(n: int, B: int, mode: str = "max", cap: Optional[float] = 1.0) -> float:
    """Penalty in [0, 1] for a response of n tokens under budget B.

    mode 'max'   (default): max(0, n - B) / B   -> the budget is a CEILING; under budget is free.
    mode 'exact':           |n - B| / B         -> the budget is a TARGET.

    Dividing by B normalises the penalty so that lambda means the same for every budget; capping
    at 1.0 stops one runaway answer from dominating the advantages of a GRPO group.
    """
    if B <= 0:
        raise ValueError(f"budget must be positive, got {B}")
    if mode == "max":
        v = max(0, n - B) / B
    elif mode == "exact":
        v = abs(n - B) / B
    else:
        raise ValueError(f"unknown budget mode {mode!r} (use 'max' or 'exact')")
    # cap=None (or <= 0) disables the cap. Added for the lamA_exact_nocap ablation:
    # with the cap, every answer with n >= 2B gets the same penalty 1.0, so at tight budgets
    # (where almost all answers are that long) the budget reward carries no signal.
    if cap is None or cap <= 0:
        return v
    return min(cap, v)

# ---------------------------------------------------------------------------------------------
# TRL helpers
# ---------------------------------------------------------------------------------------------
def completion_text(c: Any) -> str:
    """TRL passes a plain string for text prompts, and a list of message dicts for chat prompts
    (e.g. [{'role': 'assistant', 'content': '...'}]); return the last message's content."""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        msg = c
    elif isinstance(c, (list, tuple)):
        if not c:
            return ""
        msg = c[-1]
        if not isinstance(msg, dict):
            return str(msg)
    else:
        return str(c)
    content = msg.get("content", "")
    if isinstance(content, list):  # multimodal-style content parts: [{'type': 'text', 'text': ...}]
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content or ""


def assign_budgets(n: int, budgets: Sequence[int], seed: int) -> List[int]:
    """One budget per training example, chosen uniformly at random with a fixed seed."""
    rng = random.Random(seed)
    return [int(rng.choice(list(budgets))) for _ in range(n)]

# ---------------------------------------------------------------------------------------------
# Model-loading helper (lazy import; not needed by the unit tests)
# ---------------------------------------------------------------------------------------------
def dtype_kwargs(dtype: Any) -> dict:
    """Keyword for from_pretrained: transformers >= 4.56 renamed `torch_dtype` to `dtype`."""
    import transformers
    from packaging.version import Version
    if Version(transformers.__version__.split("+")[0]) >= Version("4.56.0"):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}
