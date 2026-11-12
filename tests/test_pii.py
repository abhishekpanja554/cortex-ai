"""Tests for app/core/pii.py. No services needed:

    uv run python -m tests.test_pii

Plain asserts, so pytest will also collect these if it's added later.
"""
import json
import sys
from pathlib import Path

from app.core.pii import PiiVault, StreamUnmasker

CORPUS = Path(__file__).resolve().parent.parent / "evals" / "corpus.jsonl"


def masked_values(text: str) -> set[str]:
    vault = PiiVault()
    vault.mask(text)
    return set(vault.placeholders.values())


# ---------- vault ----------

def test_same_value_gets_same_placeholder_across_calls():
    vault = PiiVault()
    first = vault.mask("email dan.okafor@example.com")
    second = vault.mask("again dan.okafor@example.com or ana@example.com, call 555-0142")
    assert first == "email [EMAIL_1]", first
    assert second == "again [EMAIL_1] or [EMAIL_2], call [PHONE_1]", second
    assert vault.count == 4, vault.count


def test_unmask_restores_only_placeholders_it_issued():
    vault = PiiVault()
    vault.mask("dan.okafor@example.com")
    restored = vault.unmask("[EMAIL_1], [EMAIL_9], [Source 1]")
    assert restored == "dan.okafor@example.com, [EMAIL_9], [Source 1]", restored


# ---------- patterns ----------

PHONES = ["555-0142", "555 0142", "98765 43210", "9876543210", "+91 98765 43210",
          "555-555-0142", "(555) 555-0142", "+1 555 555 0142"]
NOT_PII = ["PW-7731", "31-07-19", "$1,508", "$1,450", "LS-20931", "WW-558201", "TP 1351",
           "14 March, 4:30 PM", "3 February 2027", "2026-11-11", "10:00", "0.75%", "214-day streak"]


def test_phone_formats_are_masked_whole():
    for phone in PHONES:
        found = masked_values(f"call {phone} today")
        assert found == {phone}, f"{phone!r} masked as {found}"


def test_codes_dates_and_amounts_are_not_masked():
    for text in NOT_PII:
        found = masked_values(f"see {text} here")
        assert not found, f"{text!r} wrongly masked: {found}"


def test_corpus_masks_only_the_known_pii():
    found = set()
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        note = json.loads(line)
        vault = PiiVault()
        vault.mask(f"{note['title']}\n\n{note['body']}")
        for placeholder, value in vault.placeholders.items():
            found.add((note["key"], placeholder.strip("[]").rsplit("_", 1)[0], value))
    print("      masked across the corpus:")
    for key, label, value in sorted(found):
        print(f"        {key:<16} {label:<11} {value}")
    assert found == {
        ("plumber-contact", "EMAIL", "dan.okafor@example.com"),
        ("plumber-contact", "PHONE", "555-0142"),
        ("router-settings", "IP_ADDRESS", "192.168.1.1"),
    }, found


# ---------- streaming ----------

def phone_vault() -> PiiVault:
    vault = PiiVault()
    vault.mask("555-0142")  # -> [PHONE_1]
    return vault


def test_placeholder_split_across_pieces_is_restored():
    s = StreamUnmasker(phone_vault())
    out = [s.feed("call [PHO"), s.feed("NE_1] today"), s.flush()]
    assert out == ["call ", "555-0142 today", ""], out


def test_source_marker_passes_through():
    s = StreamUnmasker(phone_vault())
    out = [s.feed("see [Source 1]"), s.flush()]
    assert out == ["see [Source 1]", ""], out


def test_held_tail_is_released_on_flush():
    s = StreamUnmasker(phone_vault())
    out = [s.feed("a [b"), s.flush()]
    assert out == ["a ", "[b"], out


def test_long_bracket_tail_is_sent_immediately():
    s = StreamUnmasker(phone_vault())
    piece = "[" + "x" * 30
    out = [s.feed(piece), s.flush()]
    assert out == [piece, ""], out


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
