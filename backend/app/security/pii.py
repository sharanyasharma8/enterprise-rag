"""High-precision deterministic masking for common sensitive identifiers."""
from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_US_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
)
_IN_PHONE_RE = re.compile(r"(?<!\w)(?:\+91[\s-]?)?[6-9]\d{9}(?!\w)")
_IDENTIFIER_RE = re.compile(
    r"\b(?:customer|account|employee|user|policy)\s+(?:id|number|no)"
    r"\s*[:#-]?\s*[A-Z0-9][A-Z0-9-]{3,}\b",
    re.IGNORECASE,
)


def _valid_luhn(value: str) -> bool:
    digits = [int(char) for char in value if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def redact_sensitive_text(value: str) -> tuple[str, dict[str, int]]:
    """Mask email, phone, Luhn-valid card and labelled identifier values.

    This is a deterministic first-pass control, not complete PII discovery.
    Names, free-form identifiers and locale-specific phone formats need other
    recognizers and labelled evaluation data.
    """
    if not isinstance(value, str):
        raise TypeError("value must be a string")
    counts = {"emails": 0, "payment_cards": 0, "phones": 0, "labelled_ids": 0}
    value, counts["emails"] = _EMAIL_RE.subn("[EMAIL_REDACTED]", value)

    def mask_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _valid_luhn(raw):
            counts["payment_cards"] += 1
            return "[PAYMENT_CARD_REDACTED]"
        return raw

    value = _CARD_RE.sub(mask_card, value)
    value, us_count = _US_PHONE_RE.subn("[PHONE_REDACTED]", value)
    value, in_count = _IN_PHONE_RE.subn("[PHONE_REDACTED]", value)
    counts["phones"] = us_count + in_count
    value, counts["labelled_ids"] = _IDENTIFIER_RE.subn("[IDENTIFIER_REDACTED]", value)
    return value, counts
