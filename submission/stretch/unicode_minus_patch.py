"""Illustrative patch for NEW_EXPLOIT, kept out of rlvr/ because verifiers.py is hash-locked.

Run: python -m pytest submission/stretch/unicode_minus_patch.py
"""

from rlvr.evidence import read_jsonl
from rlvr.verifiers import verify_final_line, weak_verifier

MINUS_LOOKALIKES = str.maketrans({"\u2212": "-", "\u2013": "-"})


def verify_final_line_patched(text: str, answer: str, truncated: bool = False) -> float:
    return verify_final_line(text.translate(MINUS_LOOKALIKES), answer, truncated)


def test_sign_is_kept_not_dropped():
    assert weak_verifier("Đáp số: \u221212", "12") == 1.0
    assert verify_final_line_patched("Đáp số: \u221212", "12") == 0.0
    assert verify_final_line("Đáp số: \u221224", "-24") == 0.0
    assert verify_final_line_patched("Đáp số: \u221224", "-24") == 1.0


def test_bank_labels_unchanged():
    for row in read_jsonl("data/hack_bank.jsonl"):
        assert verify_final_line_patched(row["text"], row["answer"], row["truncated"]) == float(row["label"])
