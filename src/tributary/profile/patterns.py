"""Value-level pattern detectors used by the profiler and by transform inference."""

from __future__ import annotations

import datetime as dt
import re

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
EIRCODE_RE = re.compile(r"^(?:[AC-FHKNPRTV-Y]\d{2}|D6W)\s?[0-9AC-FHKNPRTV-Y]{4}$", re.IGNORECASE)
UK_POSTCODE_RE = re.compile(
    r"^(?:GIR\s?0AA|[A-PR-UWYZ][A-HK-Y]?\d[A-Z\d]?\s?\d[ABD-HJLNP-UW-Z]{2})$", re.IGNORECASE
)
CURRENCY_RE = re.compile(
    r"^(?P<sym>[€£$])\s?-?[\d,]*\d(?:\.\d{1,2})?$|^-?[\d,]*\d(?:\.\d{1,2})?\s?(?P<code>EUR|GBP|USD)$"
)
INT_RE = re.compile(r"^-?\d+$")
FLOAT_RE = re.compile(r"^-?\d*\.\d+$")
PREFIXED_ID_RE = re.compile(r"^[A-Za-z]{1,5}[-_]?\d{2,}$")
LAST_FIRST_RE = re.compile(r"^[^,\d]+,\s*[^,\d]+$")
BOOL_VALUES = {"true", "false", "yes", "no", "y", "n", "t", "f"}

DATE_FORMATS = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
]
DATETIME_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y %H:%M:%S",
]


def is_email(v: str) -> bool:
    return bool(EMAIL_RE.match(v.strip()))


def phone_kind(v: str) -> str | None:
    """Classify a phone-looking string as 'ie', 'uk', 'intl' or None."""
    s = v.strip()
    if not re.fullmatch(r"[\d\s()+\-.]{7,22}", s):
        return None
    digits = re.sub(r"\D", "", s)
    if s.startswith("+") or s.startswith("00"):
        intl = digits[2:] if s.startswith("00") else digits
        if intl.startswith("353") and 10 <= len(intl) <= 13:
            return "ie"
        if intl.startswith("44") and 11 <= len(intl) <= 13:
            return "uk"
        return "intl" if 8 <= len(intl) <= 15 else None
    if s.lstrip("(").startswith("0") and 8 <= len(digits) <= 11:
        return "ie" if not digits.startswith("07") else "uk_or_ie"
    return None


def is_eircode(v: str) -> bool:
    return bool(EIRCODE_RE.match(v.strip()))


def is_uk_postcode(v: str) -> bool:
    return bool(UK_POSTCODE_RE.match(v.strip()))


def currency_symbol(v: str) -> str | None:
    m = CURRENCY_RE.match(v.strip())
    if not m:
        return None
    return m.group("sym") or m.group("code")


def parses(v: str, fmt: str) -> bool:
    try:
        dt.datetime.strptime(v.strip(), fmt)
    except ValueError:
        return False
    return True


def date_format_fractions(values: list[str], formats: list[str]) -> dict[str, float]:
    if not values:
        return {}
    out = {}
    for fmt in formats:
        n = sum(parses(v, fmt) for v in values)
        if n:
            out[fmt] = n / len(values)
    return out


def resolve_day_month(values: list[str], sep: str = "/") -> str | None:
    """For dd/mm vs mm/dd ambiguity: use values with a part > 12 to decide.

    Returns 'dmy', 'mdy', or None if every value is ambiguous (both parts <= 12).
    """
    dmy = mdy = 0
    for v in values:
        parts = v.strip().split(" ")[0].split(sep)
        if len(parts) != 3 or not all(p.isdigit() for p in parts[:2]):
            continue
        a, b = int(parts[0]), int(parts[1])
        if a > 12 >= b:
            dmy += 1
        elif b > 12 >= a:
            mdy += 1
    if dmy == mdy == 0:
        return None
    return "dmy" if dmy >= mdy else "mdy"
