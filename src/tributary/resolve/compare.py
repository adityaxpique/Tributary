"""Per-field comparators: similarity in [0, 1] (None when either side is missing)."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from tributary.resolve import normalisers as N

# canonical field type -> default comparator
COMPARATOR_FOR_TYPE = {
    "name": "name",
    "org_name": "org_name",
    "email": "email",
    "phone": "phone",
    "postcode": "postcode",
    "address": "address",
    "date": "date",
    "datetime": "date",
    "int": "numeric",
    "float": "numeric",
    "money": "numeric",
    "id": "exact",
    "string": "jaro_winkler",
    "bool": "exact",
}

# Fellegi-Sunter agreement levels: level = number of thresholds the similarity reaches.
LEVEL_THRESHOLDS: dict[str, list[float]] = {
    "name": [0.97, 0.9, 0.8],
    "org_name": [0.97, 0.85, 0.7],
    "email": [1.0, 0.92],
    "phone": [1.0, 0.8],
    "postcode": [1.0, 0.6],
    "address": [0.95, 0.8],
    "token_set": [0.95, 0.8],
    "jaro_winkler": [0.97, 0.88],
    "exact": [1.0],
    "date": [1.0, 0.97],
    "numeric": [1.0, 0.95],
}


def normalise_for(comparator: str, value: Any, region: str = "IE") -> Any:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if comparator == "name":
        return N.person_name(str(value))
    if comparator == "org_name":
        return N.org_name(str(value))
    if comparator == "email":
        return N.email(str(value))
    if comparator == "phone":
        return N.phone(str(value), region)
    if comparator == "postcode":
        return N.postcode(str(value))
    if comparator == "address":
        return N.address(str(value))
    if comparator == "date":
        return N.date(str(value))
    if comparator == "numeric":
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return N.text(str(value))


def _jw(a: str, b: str) -> float:
    return JaroWinkler.normalized_similarity(a, b)


def sim_name(a: str, b: str) -> float:
    if a == b:
        return 1.0
    sa, sb = " ".join(sorted(a.split())), " ".join(sorted(b.split()))
    return max(_jw(a, b), _jw(sa, sb), fuzz.token_set_ratio(a, b) / 100 * 0.95)


def sim_org(a: N.OrgName, b: N.OrgName) -> float:
    best = 0.0
    for x in a.names():
        for y in b.names():
            if x == y:
                return 1.0
            best = max(best, (fuzz.token_set_ratio(x, y) + fuzz.token_sort_ratio(x, y)) / 200)
    return best


def sim_email(a: str, b: str) -> float:
    return 1.0 if a == b else _jw(a, b) * 0.97


def sim_phone(a: str, b: str) -> float:
    if a == b:
        return 1.0
    return 0.8 if a[-7:] == b[-7:] else 0.0


def sim_postcode(a: str, b: str) -> float:
    if a == b:
        return 1.0
    return 0.6 if a[:3] == b[:3] else 0.0


_NUM = re.compile(r"\d+")


def sim_address(a: str, b: str) -> float:
    if a == b:
        return 1.0
    score = fuzz.token_sort_ratio(a, b) / 100
    if set(_NUM.findall(a)) != set(_NUM.findall(b)):
        score *= 0.6  # different house numbers: probably a different address
    return score


def sim_date(a: str, b: str) -> float:
    days = abs((dt.date.fromisoformat(a) - dt.date.fromisoformat(b)).days)
    return max(0.0, 1 - days / 365)


def sim_numeric(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-9)
    return max(0.0, 1 - abs(a - b) / denom)


COMPARATORS = {
    "name": sim_name,
    "org_name": sim_org,
    "email": sim_email,
    "phone": sim_phone,
    "postcode": sim_postcode,
    "address": sim_address,
    "date": sim_date,
    "numeric": sim_numeric,
    "token_set": lambda a, b: fuzz.token_set_ratio(a, b) / 100,
    "jaro_winkler": lambda a, b: 1.0 if a == b else _jw(a, b),
    "exact": lambda a, b: 1.0 if a == b else 0.0,
}


def compare(comparator: str, a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return round(float(COMPARATORS[comparator](a, b)), 4)


@dataclass
class Prepared:
    """A record with match fields normalised once, ready for blocking and comparison."""

    uid: str
    source_id: str
    values: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def prepare(
    uid: str, source_id: str, raw: dict[str, Any], comparators: dict[str, str], region: str = "IE"
) -> Prepared:
    values = {f: normalise_for(c, raw.get(f), region) for f, c in comparators.items()}
    return Prepared(
        uid=uid, source_id=source_id, values=values, raw={f: raw.get(f) for f in comparators}
    )


def features(a: Prepared, b: Prepared, comparators: dict[str, str]) -> dict[str, float | None]:
    return {f: compare(c, a.values.get(f), b.values.get(f)) for f, c in comparators.items()}


def to_level(comparator: str, sim: float | None) -> int:
    """-1 for missing, else the number of agreement thresholds reached."""
    if sim is None:
        return -1
    return sum(sim >= t for t in LEVEL_THRESHOLDS.get(comparator, [0.95, 0.8]))
