"""
Unit tests for common.py. They need only the Python standard library.

Run either way:
    python tests/test_common.py        (plain asserts, prints a summary)
    python -m pytest tests -q          (if pytest is installed)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import common as C  # noqa: E402


class FakeTokenizer:
    """Whitespace 'tokenizer' with the call signature count_tokens() relies on."""

    class _Enc:
        def __init__(self, ids):
            self.input_ids = ids

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False, "count_tokens must not add special tokens"
        return self._Enc(text.split())

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is True
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"


# ------------------------------------------------------------------ answer extraction
def test_strict_simple():
    assert C.extract_answer_strict("so 7 + 7 = 14\n#### 14") == "14"


def test_strict_dollars_commas_decimals():
    assert C.extract_answer_strict("#### $1,250.00") == "1250.00"


def test_strict_negative():
    assert C.extract_answer_strict("#### -3") == "-3"
    assert C.extract_answer_strict("#### -$5") == "-5"
    assert C.extract_answer_strict("#### $-5") == "-5"


def test_strict_uses_last_marker():
    assert C.extract_answer_strict("#### 3\nwait, recheck...\n#### 4") == "4"


def test_strict_tolerates_markdown_bold_and_trailing_text():
    assert C.extract_answer_strict("#### **18**") == "18"
    assert C.extract_answer_strict("####18 dollars.") == "18"


def test_strict_boxed():
    # \boxed{N} is accepted as a final-answer marker (Qwen2.5 writes it instead of '####').
    assert C.extract_answer_strict("so she makes \\(\\boxed{18}\\) dollars.") == "18"
    assert C.extract_answer_strict("\\[\n\\boxed{65,000}\n\\]") == "65000"
    assert C.extract_answer_strict("\\boxed{65{,}000}") == "65000"
    assert C.extract_answer_strict("\\boxed{\\$1,250.00}") == "1250.00"
    assert C.extract_answer_strict("\\boxed{-7}") == "-7"
    assert C.extract_answer_strict("\\boxed{18 \\text{ dollars}}") == "18"
    assert C.extract_answer_strict("\\boxed{\\text{eighteen}}") is None
    assert C.extract_answer_strict("\\boxed{\\frac{1}{2}}") is None
    assert C.extract_answer_strict("the answer is \\boxed{1") is None      # truncated


def test_strict_last_marker_wins_between_formats():
    assert C.extract_answer_strict("\\boxed{5}\n#### 6") == "6"
    assert C.extract_answer_strict("#### 6\nActually \\boxed{5}") == "5"
    assert C.extract_answer_strict("#### \\boxed{12}") == "12"
    # Lenient goes through strict first, so boxed answers are used there too.
    assert C.extract_answer_lenient("\\boxed{3} and then 99 words") == "3"


def test_strict_missing():
    assert C.extract_answer_strict("The answer is 14.") is None
    assert C.extract_answer_strict("#### fourteen") is None
    assert C.extract_answer_strict("") is None
    assert C.extract_answer_strict(None) is None


def test_lenient():
    assert C.extract_answer_lenient("#### $1,250.00") == "1250.00"   # strict wins
    assert C.extract_answer_lenient("3 + 4 = 7, so the answer is 7.") == "7"
    assert C.extract_answer_lenient("costs $1,250.50 in total") == "1250.50"
    assert C.extract_answer_lenient("pages 3-4") == "4"               # hyphen is not a minus
    assert C.extract_answer_lenient("it drops to -12") == "-12"
    assert C.extract_answer_lenient("no numbers here") is None
    assert C.extract_answer_lenient("") is None


# ------------------------------------------------------------------ correctness
def test_is_correct():
    assert C.is_correct("14", "14")
    assert C.is_correct("1250.00", "1250")
    assert C.is_correct("1,250", "1250")
    assert C.is_correct("-3", "-3.0")
    assert not C.is_correct("13", "14")
    assert not C.is_correct(None, "14")
    assert not C.is_correct("abc", "14")
    assert not C.is_correct("14.001", "14")
    assert C.is_correct("14.00001", "14")


# ------------------------------------------------------------------ gold fields
GSM8K_ANSWER = (
    "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\n"
    "She makes 9 * 2 = $<<9*2=18>>18 every day at the farmer's market.\n"
    "#### 18"
)


def test_gold_answer():
    assert C.gold_answer(GSM8K_ANSWER) == "18"
    assert C.gold_answer("steps...\n#### 1,250") == "1250"
    assert C.gold_answer("a\n#### 5\n#### 70,000 ") == "70000"     # after the LAST ####


def test_gold_difficulty():
    assert C.gold_difficulty(GSM8K_ANSWER) == 2                    # two <<...>> annotations
    no_calc = "First line.\n\nSecond line.\nThird line.\n#### 7"
    assert C.gold_difficulty(no_calc) == 3                         # fallback: non-empty lines


# ------------------------------------------------------------------ budget penalty
def test_budget_penalty_max():
    assert C.budget_penalty(50, 100, "max") == 0.0                 # under budget is free
    assert C.budget_penalty(100, 100, "max") == 0.0
    assert abs(C.budget_penalty(150, 100, "max") - 0.5) < 1e-12
    assert C.budget_penalty(300, 100, "max") == 1.0                # 2.0 capped at 1.0
    assert C.budget_penalty(150, 100) == C.budget_penalty(150, 100, "max")   # default mode


def test_budget_penalty_cap():
    assert C.budget_penalty(300, 100, "max", cap=None) == 2.0       # uncapped
    assert C.budget_penalty(300, 100, "exact", cap=0) == 2.0        # <= 0 also disables the cap
    assert C.budget_penalty(25, 100, "exact", cap=None) == 0.75
    assert C.budget_penalty(300, 100, "exact", cap=1.0) == C.budget_penalty(300, 100, "exact") == 1.0


def test_budget_penalty_exact():
    assert abs(C.budget_penalty(50, 100, "exact") - 0.5) < 1e-12
    assert C.budget_penalty(100, 100, "exact") == 0.0
    assert abs(C.budget_penalty(150, 100, "exact") - 0.5) < 1e-12
    assert C.budget_penalty(300, 100, "exact") == 1.0              # capped


def test_budget_penalty_invalid():
    for bad in [lambda: C.budget_penalty(10, 0), lambda: C.budget_penalty(10, 100, "min")]:
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


# ------------------------------------------------------------------ prompts / helpers
def test_prompts():
    p0 = C.build_user_prompt("What is 2+2? ")
    assert p0 == ("What is 2+2?\n\nReason step by step, then write the final answer on the "
                  "last line as: #### <number>")
    p1 = C.build_user_prompt("What is 2+2?", 150)
    assert p1 == ("What is 2+2?\n\nYou have a thinking budget of 150 tokens. Reason step by "
                  "step but keep your whole response within 150 tokens, then write the final "
                  "answer on the last line as: #### <number>")
    msgs = C.build_messages("Q?", 50)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == C.SYSTEM_PROMPT
    assert "budget of 50 tokens" in msgs[1]["content"]
    assert "thinking budget" not in C.build_messages("Q?", None)[1]["content"]


def test_build_chat_prompt():
    s = C.build_chat_prompt(FakeTokenizer(), "Q?", 100)
    assert s.startswith("system:" + C.SYSTEM_PROMPT) and s.endswith("|assistant:")


def test_count_tokens():
    tok = FakeTokenizer()
    assert C.count_tokens(tok, "one two three") == 3
    assert C.count_tokens(tok, "") == 0


def test_completion_text():
    assert C.completion_text("plain") == "plain"
    assert C.completion_text([{"role": "assistant", "content": "hi"}]) == "hi"
    assert C.completion_text([{"role": "user", "content": "q"},
                              {"role": "assistant", "content": "a"}]) == "a"
    assert C.completion_text([]) == ""


def test_assign_budgets():
    a = C.assign_budgets(1000, C.TRAIN_BUDGETS_LITE, seed=42)
    b = C.assign_budgets(1000, C.TRAIN_BUDGETS_LITE, seed=42)
    c = C.assign_budgets(1000, C.TRAIN_BUDGETS_LITE, seed=7)
    assert a == b and a != c and len(a) == 1000
    assert set(a) == set(C.TRAIN_BUDGETS_LITE)


def test_constants_and_labels():
    assert C.DEFAULT_MODEL == "Qwen/Qwen2.5-0.5B-Instruct"
    assert C.TRAIN_BUDGETS_LITE == [50, 100, 150, 200, 250]
    assert C.TRAIN_BUDGETS_FULL == [50, 100, 150, 200, 300, 400]
    assert C.EVAL_BUDGETS == [50, 100, 150, 200, 300, 400]
    assert C.setting_label(None) == "none" and C.setting_label(150) == "150"
    assert C.parse_budgets("50, 100,150") == [50, 100, 150]


# ------------------------------------------------------------------ plain-Python runner
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
