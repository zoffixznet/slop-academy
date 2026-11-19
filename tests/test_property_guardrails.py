"""Property tests for the PII guard: generated valid identifiers of every supported kind are
redacted wherever they sit in a sentence, near-misses are left alone, the Luhn check behaves
like the textbook algorithm, and redacting twice changes nothing."""

from __future__ import annotations

import re

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from slop_academy.guardrails.checks import (
    _redact_cards,
    check_length,
    check_pii,
    luhn_ok,
    redact_pii,
)

SETTINGS = settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

digit = st.integers(0, 9)


def luhn_check_digit(payload: list[int]) -> int:
    """The digit that makes payload + [digit] pass Luhn (textbook definition)."""
    total = 0
    for i, n in enumerate(reversed(payload)):
        if i % 2 == 0:
            n *= 2
            n = n - 9 if n > 9 else n
        total += n
    return (10 - total % 10) % 10


@st.composite
def card_numbers(draw, min_len=13, max_len=19):
    length = draw(st.integers(min_len, max_len))
    payload = draw(st.lists(digit, min_size=length - 1, max_size=length - 1))
    return "".join(map(str, [*payload, luhn_check_digit(payload)]))


def grouped(number: str, sep: str) -> str:
    return sep.join(number[i : i + 4] for i in range(0, len(number), 4))


prose = st.lists(st.from_regex(r"[A-Za-z]{1,10}[.,:;!?]?", fullmatch=True), max_size=6).map(
    " ".join
)
# Text that sits next to a card number in real messages: an expiry date, a quantity, an order
# or reference number.
numeric_context = st.lists(
    st.one_of(
        st.from_regex(r"[0-9]{1,4}", fullmatch=True),
        st.from_regex(r"(0[1-9]|1[0-2])/[0-9]{2}", fullmatch=True),
        st.from_regex(r"[A-Za-z]{1,8}", fullmatch=True),
    ),
    max_size=3,
).map(" ".join)


def in_sentence(before: str, item: str, after: str) -> str:
    return f"{before} {item} {after}".strip()


# --- Luhn -----------------------------------------------------------------------------------


@SETTINGS
@given(number=card_numbers())
def test_luhn_accepts_a_number_with_its_check_digit(number):
    assert luhn_ok(number)
    assert luhn_ok(grouped(number, " ")) and luhn_ok(grouped(number, "-"))


@SETTINGS
@given(number=card_numbers(), data=st.data())
def test_luhn_rejects_any_single_digit_change(number, data):
    i = data.draw(st.integers(0, len(number) - 1))
    new = data.draw(st.integers(0, 9).filter(lambda d: d != int(number[i])))
    assert not luhn_ok(number[:i] + str(new) + number[i + 1 :])


@SETTINGS
@given(number=card_numbers(), data=st.data())
def test_luhn_rejects_adjacent_transpositions_except_09(number, data):
    i = data.draw(st.integers(0, len(number) - 2))
    a, b = number[i], number[i + 1]
    swapped = number[:i] + b + a + number[i + 2 :]
    if a != b and {a, b} != {"0", "9"}:
        assert not luhn_ok(swapped)


@SETTINGS
@given(digits=st.text(alphabet="0123456789", max_size=30))
def test_luhn_needs_13_to_19_digits(digits):
    if not 13 <= len(digits) <= 19:
        assert not luhn_ok(digits)


# --- redaction --------------------------------------------------------------------------------


@SETTINGS
@example(number="4111111111111111", sep=" ", before="card", after="12/27")
@example(number="4111111111111111", sep="", before="ref 12", after="")
@example(number="4111111111111111", sep="-", before="", after="x 3")
@given(
    number=card_numbers(),
    sep=st.sampled_from(["", " ", "-"]),
    before=st.one_of(prose, numeric_context),
    after=st.one_of(prose, numeric_context),
)
def test_valid_card_numbers_are_redacted(number, sep, before, after):
    shown = grouped(number, sep) if sep else number
    redacted, found = redact_pii(in_sentence(before, shown, after))
    assert "credit_card" in found
    assert shown not in redacted
    assert "[CREDIT_CARD]" in redacted


@SETTINGS
@given(number=card_numbers(min_len=16, max_len=16), before=prose, after=prose)
def test_cards_failing_luhn_are_not_reported_as_cards(number, before, after):
    broken = number[:-1] + str((int(number[-1]) + 1) % 10)
    _, found = redact_pii(in_sentence(before, grouped(broken, " "), after))
    assert "credit_card" not in found


def covered_groups(groups: list[str]) -> set[int]:
    """Indexes of the digit groups inside any Luhn-valid window of whole groups (brute force)."""
    covered: set[int] = set()
    for i in range(len(groups)):
        for j in range(i, len(groups)):
            if luhn_ok("".join(groups[i : j + 1])):
                covered.update(range(i, j + 1))
    return covered


digit_groups = st.lists(st.from_regex(r"[0-9]{1,4}", fullmatch=True), max_size=3)


@SETTINGS
# The window "1111 1111 1111 443 780" is valid too and longer than the card; keeping only the
# longest window left the card's first group in clear.
@example(number="4111111111111111", before=[], after=["443", "780"])
@given(number=card_numbers(), before=digit_groups, after=digit_groups)
def test_no_group_of_a_valid_window_survives(number, before, after):
    groups = [*before, *grouped(number, " ").split(), *after]
    found: list[str] = []
    redacted = _redact_cards(" ".join(groups), found)
    covered = covered_groups(groups)
    assert re.findall(r"[0-9]+", redacted) == [g for k, g in enumerate(groups) if k not in covered]
    assert found


def test_overlapping_card_windows_are_redacted_as_one():
    redacted, found = redact_pii("card 4111 1111 1111 1111 443 780 thanks")
    assert redacted == "card [CREDIT_CARD] thanks"
    assert found == ["credit_card"]


email_local = st.from_regex(r"[A-Za-z0-9]([A-Za-z0-9._%+-]{0,14}[A-Za-z0-9])?", fullmatch=True)
email_domain = st.lists(
    st.from_regex(r"[a-z0-9]([a-z0-9-]{0,10}[a-z0-9])?", fullmatch=True), min_size=1, max_size=3
).map(".".join)
emails = st.builds(
    lambda local, domain, tld: f"{local}@{domain}.{tld}",
    email_local,
    email_domain,
    st.from_regex(r"[a-z]{2,6}", fullmatch=True),
)


@SETTINGS
@given(address=emails, before=prose, after=prose)
def test_email_addresses_are_redacted(address, before, after):
    redacted, found = redact_pii(in_sentence(before, address, after))
    assert found == ["email"]
    assert redacted == in_sentence(before, "[EMAIL]", after)


# Letters of any script, as an address spelled in it uses them.
letters = st.characters(categories=["Lu", "Ll", "Lo"])
unicode_label = st.text(st.one_of(letters, st.sampled_from("0123456789")), min_size=1, max_size=8)
unicode_emails = st.builds(
    lambda local, domain, tld: f"{local}@{domain}.{tld}",
    unicode_label,
    st.lists(unicode_label, min_size=1, max_size=3).map(".".join),
    st.text(letters, min_size=2, max_size=6),
)


@SETTINGS
@given(address=unicode_emails, before=prose, after=prose)
def test_email_addresses_in_any_script_are_redacted(address, before, after):
    redacted, found = redact_pii(in_sentence(before, address, after))
    assert found == ["email"]
    assert redacted == in_sentence(before, "[EMAIL]", after)


three = st.from_regex(r"[0-9]{3}", fullmatch=True)
four = st.from_regex(r"[0-9]{4}", fullmatch=True)
phone_formats = st.sampled_from(
    [
        "{a}-{b}-{c}",
        "{a}.{b}.{c}",
        "{a} {b} {c}",
        "({a}) {b}-{c}",
        "+1 {a} {b} {c}",
        "1-{a}-{b}-{c}",
    ]
)


@SETTINGS
@given(fmt=phone_formats, a=three, b=three, c=four, before=prose, after=prose)
def test_north_american_phone_numbers_are_redacted(fmt, a, b, c, before, after):
    phone = fmt.format(a=a, b=b, c=c)
    redacted, found = redact_pii(in_sentence(before, phone, after))
    assert found == ["phone"]
    assert redacted == in_sentence(before, "[PHONE]", after)


key_shapes = st.one_of(
    st.from_regex(r"sk-(ant-|proj-)?[A-Za-z0-9_-]{20,40}", fullmatch=True),
    st.from_regex(r"AKIA[0-9A-Z]{16}", fullmatch=True),
    st.from_regex(r"AIza[0-9A-Za-z_-]{35}", fullmatch=True),
    # Any character of the alphabet can come last, a dash or underscore included.
    st.from_regex(r"AIza[0-9A-Za-z_-]{34}[_-]", fullmatch=True),
    st.from_regex(r"gh[pousr]_[A-Za-z0-9]{36,40}", fullmatch=True),
    st.from_regex(r"xox[abprs]-[A-Za-z0-9-]{10,30}", fullmatch=True),
    st.from_regex(r"glpat-[A-Za-z0-9_-]{20,30}", fullmatch=True),
)


@SETTINGS
@example(key="AIza" + "0" * 34 + "-", before="key", after="here")
@given(key=key_shapes, before=prose, after=prose)
def test_api_keys_are_redacted_in_full(key, before, after):
    redacted, found = redact_pii(in_sentence(before, key, after))
    assert found == ["api_key"]
    assert redacted == in_sentence(before, "[API_KEY]", after)


@SETTINGS
@example(key="AKIA" + "A" * 16, suffix="-prod", before="key", after="")
@example(key="ghp_" + "a" * 36, suffix="_old", before="", after="here")
@given(
    key=key_shapes,
    suffix=st.sampled_from(["-", "_", "-prod", "_old", ".", ","]),
    before=prose,
    after=prose,
)
def test_api_keys_followed_by_a_dash_or_underscore_are_redacted(key, suffix, before, after):
    redacted, found = redact_pii(in_sentence(before, key + suffix, after))
    assert found == ["api_key"]
    assert key not in redacted
    assert "[API_KEY]" in redacted


pii_fragments = st.one_of(
    prose,
    emails,
    key_shapes,
    card_numbers().map(lambda n: grouped(n, " ")),
    st.builds(lambda f, a, b, c: f.format(a=a, b=b, c=c), phone_formats, three, three, four),
    st.from_regex(r"[0-9]{1,6}", fullmatch=True),
    st.sampled_from(["[EMAIL]", "(", ")", "-", ".", "@", "+", "\n"]),
)


@SETTINGS
@given(parts=st.lists(pii_fragments, max_size=8), sep=st.sampled_from([" ", "\n", ", ", " - "]))
def test_redaction_is_idempotent(parts, sep):
    # Fragments are separated as words are. Two keys glued together with nothing between them
    # can take two passes (the second key is found first, then the first one's end is clear).
    once, _ = redact_pii(sep.join(parts))
    twice, found = redact_pii(once)
    assert twice == once
    assert found == []


@SETTINGS
@given(text=st.text(max_size=200))
def test_pii_check_warns_exactly_when_something_was_redacted(text):
    redacted, verdict = check_pii(text, "input")
    assert (verdict.status == "warn") == (redacted != text)
    assert verdict.status in ("pass", "warn")


@SETTINGS
@given(text=st.text(max_size=300), limit=st.integers(1, 200))
def test_length_check_matches_its_definition(text, limit):
    n = len(text.strip())
    verdict = check_length(text, limit)
    assert (verdict.status == "block") == (n == 0 or n > limit)
