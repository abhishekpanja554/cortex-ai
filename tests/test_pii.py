"""Tests for app/core/pii.py. No services needed:

    uv run python -m tests.test_pii

Plain asserts, so pytest will also collect these if it's added later.
"""
import json
import sys
import threading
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


# ---------- text that already looks like a placeholder ----------

def test_literal_placeholder_never_becomes_a_real_value():
    vault = PiiVault()
    template = vault.mask("Template: call [PHONE_1]")  # the literal takes [PHONE_1] for itself
    contact = vault.mask("Dan: 555-0142")
    assert (template, contact) == ("Template: call [PHONE_1]", "Dan: [PHONE_2]"), (template, contact)
    # The model copies both lines back.
    restored = vault.unmask(f"{template}\n{contact}")
    assert restored == "Template: call [PHONE_1]\nDan: 555-0142", restored


def test_literal_placeholder_arriving_after_the_real_value():
    vault = PiiVault()
    contact = vault.mask("Dan: 555-0142")      # the real phone gets [PHONE_1] first
    template = vault.mask("Template: call [PHONE_1]")
    restored = vault.unmask(f"{contact}\n{template}")
    assert restored == "Dan: 555-0142\nTemplate: call [PHONE_1]", restored


def test_literal_placeholders_are_not_counted_as_pii():
    vault = PiiVault()
    vault.mask("[EMAIL_1] and [CREDIT_CARD_3] and [Source 1]")
    assert vault.count == 0, vault.count


ROUND_TRIP = [
    "Template: call [PHONE_1], email [EMAIL_1]",
    "Dan: 555-0142, dan.okafor@example.com, template [PHONE_1] [EMAIL_2]",
    "[PHONE_1][PHONE_1] 555-0142 [PHONE_2]",
    "[IP_ADDRESS_1] vs 192.168.1.1 and [SSN_1] vs 123-45-6789",
    "not ours: [Source 1] [EMAIL] [EMAIL_x] [email_1] [FOO_1]",
]


def test_unmask_of_mask_returns_the_original():
    texts = ROUND_TRIP + [
        f"{note['title']}\n\n{note['body']}"
        for note in map(json.loads, filter(str.strip, CORPUS.read_text(encoding="utf-8").splitlines()))
    ]
    vault = PiiVault()  # one vault across all of them, like one request across many sources
    for text in texts:
        restored = vault.unmask(vault.mask(text))
        assert restored == text, f"{text[:60]!r} came back as {restored[:60]!r}"


def test_agent_edit_restores_the_note_exactly():
    """get_note -> mask -> model copies the body into update_note -> unmask_data -> stored note."""
    body = "Plumber template: call [PHONE_1].\nReal plumber: Dan, 555-0142, dan.okafor@example.com"
    vault = PiiVault()
    tool_result = vault.mask_data({"success": True, "title": "Plumber", "body": body})
    assert "555-0142" not in json.dumps(tool_result), tool_result
    model_args = {"note_id": "n1", "title": tool_result["title"], "body": tool_result["body"]}
    stored_args = vault.unmask_data(model_args)
    assert stored_args["body"] == body, stored_args["body"]


# ---------- isolation between requests ----------

def test_concurrent_vaults_do_not_share_placeholders():
    """Two requests each number their own phone [PHONE_1]; neither may see the other's value."""
    start = threading.Barrier(2)
    results = {}

    def request(name: str, phone: str) -> None:
        vault = PiiVault()
        start.wait()  # both vaults exist and mask at the same time
        masked = vault.mask(f"call {phone}")
        start.wait()
        results[name] = (masked, vault.unmask("[PHONE_1]"))

    threads = [threading.Thread(target=request, args=("a", "555-0142")),
               threading.Thread(target=request, args=("b", "555-0199"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {"a": ("call [PHONE_1]", "555-0142"), "b": ("call [PHONE_1]", "555-0199")}, results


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
