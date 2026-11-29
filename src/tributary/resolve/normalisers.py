"""Normalisers used for blocking and comparison (and exposed publicly as `normalise`).

>>> org_name("ACME IT SOLUTIONS LIMITED t/a Acme")
OrgName(registered='acme it solutions', trading='acme')
>>> person_name("Dr. Bill O'Brien")
'william obrien'
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass

from tributary.mapping.transforms import TransformError
from tributary.mapping.transforms import normalise_phone as _to_e164
from tributary.profile.patterns import DATE_FORMATS, DATETIME_FORMATS, EIRCODE_RE, UK_POSTCODE_RE
from tributary.reference import ADDRESS_ABBREVIATIONS, HONORIFICS, LEGAL_SUFFIXES, NICKNAMES

NAME_PREFIXES = {"o", "mac", "mc", "ni", "nic", "ui", "de", "van", "von", "le", "la", "di", "da"}
_SUFFIX_PATTERNS = sorted(LEGAL_SUFFIXES, key=len, reverse=True)
_TRADING_RE = re.compile(r"\s+(?:t/a|t\\a|trading\s+as)\s+", re.IGNORECASE)


def fold(text: str) -> str:
    """Remove diacritics: 'Seán Ó Briain' -> 'Sean O Briain'."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _nickname_index() -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical, nicks in NICKNAMES.items():  # first mapping wins (pat -> patrick)
        for nick in nicks:
            index.setdefault(fold(nick), fold(canonical))
    return index


NICKNAME_INDEX = _nickname_index()


def _clean(text: str) -> str:
    text = fold(str(text)).lower().replace("&", " and ")
    text = re.sub(r"[’'`]", "", text)  # O'Brien -> obrien
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- people


def _canonical_given(token: str) -> str:
    return NICKNAME_INDEX.get(token, token)


def person_name_tokens(value: str | None) -> list[str]:
    """Lower-cased, accent-folded tokens with honorifics removed, Irish/other surname
    prefixes joined ('o brien' -> 'obrien') and nicknames mapped to canonical names."""
    if not value:
        return []
    text = str(value)
    if "," in text:  # "Last, First"
        last, first = text.split(",", 1)
        text = f"{first} {last}"
    toks = [t for t in _clean(text).split() if t not in HONORIFICS]
    joined: list[str] = []
    i = 0
    while i < len(toks):
        if toks[i] in NAME_PREFIXES and i + 1 < len(toks):
            joined.append(toks[i] + toks[i + 1])
            i += 2
        else:
            joined.append(toks[i])
            i += 1
    return [_canonical_given(t) for t in joined]


def person_name(value: str | None) -> str | None:
    toks = person_name_tokens(value)
    return " ".join(toks) or None


# ---------------------------------------------------------------- organisations


@dataclass(frozen=True)
class OrgName:
    registered: str
    trading: str | None = None

    def names(self) -> list[str]:
        return [n for n in (self.registered, self.trading) if n]


def _strip_legal_suffix(text: str) -> str:
    changed = True
    while changed and text:
        changed = False
        for suffix in _SUFFIX_PATTERNS:
            if text == suffix:
                break
            if text.endswith(" " + suffix):
                text = text[: -len(suffix) - 1].strip()
                changed = True
                break
    return text


def org_name(value: str | None) -> OrgName | None:
    """Normalise a business name: lowercase, fold accents, '&' -> 'and', strip punctuation,
    drop legal suffixes (Ltd, Limited, DAC, PLC, UC, CLG, Teoranta, ...) and split
    't/a' / 'trading as' into registered and trading names."""
    if not value or not str(value).strip():
        return None
    text = fold(str(value))
    text = re.sub(r"\b([a-z])\.(?=[a-z]\.)", r"\1", text, flags=re.IGNORECASE)  # D.A.C. -> DAC
    parts = _TRADING_RE.split(text, maxsplit=1)
    registered = _strip_legal_suffix(_clean(parts[0]))
    trading = _strip_legal_suffix(_clean(parts[1])) if len(parts) > 1 else None
    if not registered and trading:
        registered, trading = trading, None
    return OrgName(registered=registered, trading=trading or None)


# ---------------------------------------------------------------- contact details


def email(value: str | None, strip_plus: bool = False) -> str | None:
    if not value:
        return None
    text = str(value).strip().lower()
    if "@" not in text:
        return None
    if strip_plus:
        local, domain = text.split("@", 1)
        text = local.split("+", 1)[0] + "@" + domain
    return text


def phone(value: str | None, region: str = "IE") -> str | None:
    if not value:
        return None
    try:
        return _to_e164(str(value), region=region)
    except TransformError:
        return None


def postcode(value: str | None) -> str | None:
    if not value:
        return None
    compact = re.sub(r"[^A-Za-z0-9]", "", str(value)).upper()
    return compact or None


def extract_postcode(text: str | None) -> str | None:
    """Find an Eircode or UK postcode inside a free-text address."""
    if not text:
        return None
    for match in re.finditer(r"\b[A-Za-z0-9]{2,4}\s?[A-Za-z0-9]{3,4}\b", str(text)):
        cand = match.group(0)
        if EIRCODE_RE.match(cand) or UK_POSTCODE_RE.match(cand):
            return postcode(cand)
    return None


def address(value: str | None) -> str | None:
    """Lowercase, fold, strip punctuation, standard abbreviations (street -> st)."""
    if not value:
        return None
    toks = [ADDRESS_ABBREVIATIONS.get(t, t) for t in _clean(value).split()]
    return " ".join(toks) or None


def date(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", *DATETIME_FORMATS, *DATE_FORMATS):
        try:
            return dt.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = _clean(str(value))
    return cleaned or None


# ---------------------------------------------------------------- phonetic


_SOUNDEX_CODES = {
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}


def soundex(word: str) -> str:
    """Classic American Soundex: 'Robert' -> 'R163', 'Rupert' -> 'R163'."""
    word = re.sub(r"[^a-z]", "", fold(word).lower())
    if not word:
        return ""
    first = word[0]
    out = [first.upper()]
    last = _SOUNDEX_CODES.get(first, "")
    for ch in word[1:]:
        code = _SOUNDEX_CODES.get(ch, "")
        if code and code != last:
            out.append(code)
        if ch not in "hw":
            last = code
        if len(out) == 4:
            break
    return "".join(out).ljust(4, "0")


def normalise_value(value: object, field_type: str, region: str = "IE") -> object:
    """Dispatch on canonical field type (used by blocking and comparison)."""
    if value is None:
        return None
    s = str(value)
    if field_type == "name":
        return person_name(s)
    if field_type == "org_name":
        return org_name(s)
    if field_type == "email":
        return email(s)
    if field_type == "phone":
        return phone(s, region)
    if field_type == "postcode":
        return postcode(s)
    if field_type == "address":
        return address(s)
    if field_type in ("date", "datetime"):
        return date(s)
    if field_type in ("int", "float", "money"):
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
    return text(s)
