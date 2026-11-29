"""The safe transform language: a registry of named, pure, tested functions.

A mapping can only reference functions registered here, with JSON-serialisable keyword
arguments. Nothing in mapping.yaml (or in an LLM response) is ever executed as code.
Every function maps `None -> None`, so missing values flow through untouched.

    >>> apply_chain("€1,234.50", [TransformStep(fn="strip_currency", args={"symbol": "€"})])
    1234.5
"""

from __future__ import annotations

import ast
import datetime as dt
import inspect
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tributary.models import TransformStep


class TransformError(ValueError):
    """A value could not be transformed (bad input for that function)."""


@dataclass(frozen=True)
class TransformSpec:
    name: str
    fn: Callable[..., Any]
    description: str
    params: dict[str, str]


REGISTRY: dict[str, TransformSpec] = {}
COUNTRY_CODES = {"IE": "353", "GB": "44", "UK": "44", "US": "1", "FR": "33", "DE": "49"}
EIRCODE_ROUTING = re.compile(r"^(?:[AC-FHKNPRTV-Y]\d{2}|D6W)[0-9AC-FHKNPRTV-Y]{4}$")


def transform(
    name: str, description: str, handles_missing: bool = False
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a pure function `(value, **args) -> value` under `name`."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(fn)
        params = {
            p.name: (repr(p.default) if p.default is not inspect.Parameter.empty else "required")
            for p in list(sig.parameters.values())[1:]
        }

        def wrapped(value: Any, **kwargs: Any) -> Any:
            if value is None and not handles_missing:
                return None
            return fn(value, **kwargs)

        wrapped.__name__ = fn.__name__
        wrapped.__doc__ = fn.__doc__
        REGISTRY[name] = TransformSpec(name, wrapped, description, params)
        return wrapped

    return deco


# ---------------------------------------------------------------- text


@transform("strip_whitespace", "Trim and collapse internal whitespace; empty becomes missing.")
def strip_whitespace(value: Any) -> str | None:
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text or None


@transform("lowercase", "Lower-case the value.")
def lowercase(value: Any) -> str:
    return str(value).lower()


@transform("uppercase", "Upper-case the value.")
def uppercase(value: Any) -> str:
    return str(value).upper()


@transform("title_case", "Title-case each word (keeps O'Brien / Mac style apostrophes).")
def title_case(value: Any) -> str:
    return re.sub(r"[A-Za-zÀ-ÿ]+", lambda m: m.group(0).capitalize(), str(value).lower())


@transform("fold_accents", "Remove diacritics (Seán -> Sean).")
def fold_accents(value: Any) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(value)) if not unicodedata.combining(c)
    )


@transform("replace", "Replace a literal substring.")
def replace(value: Any, old: str, new: str = "") -> str:
    return str(value).replace(old, new)


@transform("strip_prefix", "Remove a literal prefix if present.")
def strip_prefix(value: Any, prefix: str) -> str:
    text = str(value).strip()
    return text[len(prefix) :].strip() if text.lower().startswith(prefix.lower()) else text


@transform("map_values", "Look the value up in a fixed table (unmatched values pass through).")
def map_values(value: Any, mapping: dict[str, Any], default: Any = None) -> Any:
    key = str(value).strip()
    if key in mapping:
        return mapping[key]
    return default if default is not None else value


@transform("default", "Fill a missing value with a constant.", handles_missing=True)
def default(value: Any, value_if_missing: Any = None) -> Any:
    return value_if_missing if value is None else value


# ---------------------------------------------------------------- names / contact data


@transform("reorder_name", "Turn 'Last, First' into 'First Last' (order='last_first').")
def reorder_name(value: Any, order: str = "last_first") -> str | None:
    text = strip_whitespace(value)
    if text is None:
        return None
    if order == "last_first" and "," in text:
        last, first = (p.strip() for p in text.split(",", 1))
        text = f"{first} {last}".strip()
    return text


@transform("split_name", "Alias of reorder_name (kept for compatibility).")
def split_name(value: Any, order: str = "last_first") -> str | None:
    return reorder_name(value, order=order)


@transform("normalise_email", "Trim and lower-case an email address (plus-tags kept).")
def normalise_email(value: Any) -> str | None:
    text = str(value).strip().lower()
    return text or None


@transform("normalise_phone", "Convert to E.164 (+353871234567) using a default region.")
def normalise_phone(value: Any, region: str = "IE") -> str | None:
    text = str(value).strip()
    digits = re.sub(r"\D", "", text)
    if not digits:
        return None
    if text.startswith("+"):
        e164 = "+" + digits
    elif digits.startswith("00"):
        e164 = "+" + digits[2:]
    elif digits.startswith("0"):
        cc = COUNTRY_CODES.get(region.upper())
        if cc is None:
            raise TransformError(f"unknown region {region!r}")
        e164 = f"+{cc}{digits[1:]}"
    else:
        cc = COUNTRY_CODES.get(region.upper(), "")
        e164 = "+" + (digits if digits.startswith(cc) and len(digits) > 10 else cc + digits)
    if not 8 <= len(e164) - 1 <= 15:
        raise TransformError(f"implausible phone number {value!r}")
    return e164


@transform(
    "normalise_postcode", "Upper-case and space an Eircode (D02 X285) or UK postcode (SW1A 1AA)."
)
def normalise_postcode(value: Any) -> str | None:
    compact = re.sub(r"[^A-Za-z0-9]", "", str(value)).upper()
    if not compact:
        return None
    if len(compact) == 7 and EIRCODE_ROUTING.match(compact):
        return f"{compact[:3]} {compact[3:]}"
    if 5 <= len(compact) <= 7:
        return f"{compact[:-3]} {compact[-3:]}"
    return compact


# ---------------------------------------------------------------- dates


def _as_formats(formats: list[str] | str | None, format: str | None) -> list[str]:
    if format:
        return [format]
    if isinstance(formats, str):
        return [formats]
    if not formats:
        raise TransformError("parse_date needs `formats`")
    return list(formats)


@transform("parse_date", "Parse a date using the given strptime format(s); output ISO YYYY-MM-DD.")
def parse_date(
    value: Any, formats: list[str] | str | None = None, format: str | None = None
) -> str:
    text = str(value).strip()
    for fmt in _as_formats(formats, format):
        try:
            return dt.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    raise TransformError(f"{value!r} matches none of {formats or format}")


@transform("parse_datetime", "Parse a timestamp with the given format(s); output ISO 8601.")
def parse_datetime(
    value: Any, formats: list[str] | str | None = None, format: str | None = None
) -> str:
    text = str(value).strip()
    for fmt in _as_formats(formats, format):
        try:
            return dt.datetime.strptime(text, fmt).isoformat()
        except ValueError:
            continue
    raise TransformError(f"{value!r} matches none of {formats or format}")


# ---------------------------------------------------------------- numbers / money


def _number(text: str) -> float:
    cleaned = text.replace(",", "").replace(" ", "")
    try:
        return float(cleaned)
    except ValueError as exc:
        raise TransformError(f"not a number: {text!r}") from exc


@transform(
    "strip_currency",
    "Remove a currency symbol/code and thousands separators: '€1,234.50' -> 1234.5.",
)
def strip_currency(value: Any, symbol: str = "€") -> float:
    text = str(value).strip().replace(symbol, "")
    for code in ("EUR", "GBP", "USD"):
        text = text.replace(code, "")
    return round(_number(text), 2)


@transform("cents_to_units", "Convert minor units to major units: 12345 -> 123.45.")
def cents_to_units(value: Any) -> float:
    return round(_number(str(value)) / 100, 2)


@transform(
    "remove_vat", "Strip VAT from a gross amount: gross / (1 + rate). Never inferred silently."
)
def remove_vat(value: Any, rate: float = 0.23) -> float:
    return round(_number(str(value)) / (1 + float(rate)), 2)


@transform("to_int", "Parse an integer ('3', '3.0').")
def to_int(value: Any) -> int:
    number = _number(str(value))
    if not number.is_integer():
        raise TransformError(f"not an integer: {value!r}")
    return int(number)


@transform("to_float", "Parse a decimal number.")
def to_float(value: Any) -> float:
    return _number(str(value))


# ---------------------------------------------------------------- applying / parsing chains


def validate_steps(steps: list[TransformStep]) -> None:
    for step in steps:
        spec = REGISTRY.get(step.fn)
        if spec is None:
            raise ValueError(f"unknown transform {step.fn!r}; registered: {sorted(REGISTRY)}")
        unknown = set(step.args) - set(spec.params)
        if unknown:
            raise ValueError(f"{step.fn} got unexpected argument(s) {sorted(unknown)}")


def apply_chain(value: Any, steps: list[TransformStep]) -> Any:
    """Apply each registered step in order. Raises TransformError on bad input."""
    for step in steps:
        spec = REGISTRY.get(step.fn)
        if spec is None:
            raise ValueError(f"unknown transform {step.fn!r}")
        value = spec.fn(value, **step.args)
    return value


def try_chain(value: Any, steps: list[TransformStep]) -> tuple[Any, str | None]:
    """Like apply_chain but returns (None, error message) instead of raising."""
    try:
        return apply_chain(value, steps), None
    except TransformError as exc:
        return None, str(exc)


def parse_chain(text: str) -> list[TransformStep]:
    """Parse `fn(a=1) | fn2` into steps. Only literal arguments are accepted (no code)."""
    steps: list[TransformStep] = []
    for part in [p.strip() for p in text.split("|") if p.strip()]:
        node = ast.parse(part, mode="eval").body
        if isinstance(node, ast.Name):
            steps.append(TransformStep(fn=node.id))
            continue
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
            raise ValueError(f"expected fn(name=literal, ...), got {part!r}")
        args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
        steps.append(TransformStep(fn=node.func.id, args=args))
    validate_steps(steps)
    return steps


def describe_registry() -> list[dict[str, Any]]:
    return [
        {"name": s.name, "description": s.description, "params": s.params}
        for s in REGISTRY.values()
    ]
