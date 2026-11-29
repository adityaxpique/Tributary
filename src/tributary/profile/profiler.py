"""Column profiler: type inference and pattern detection per source column."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.table import Table as RichTable

from tributary.models import ColumnProfile, Profiles, Table, TableProfile
from tributary.profile import patterns as P

TYPE_THRESHOLD = 0.8  # share of non-null values that must match a pattern
SAMPLE_LIMIT = 5000  # values examined per column (deterministic head sample)


def _non_null(values: list[str | None]) -> list[str]:
    return [v for v in values if v is not None and str(v).strip() != ""]


def detect_patterns(values: list[str], column: str = "") -> tuple[dict[str, float], list[str]]:
    """Return {pattern_name: share of values} and human-readable notes."""
    pats: dict[str, float] = {}
    notes: list[str] = []
    if not values:
        return pats, notes
    n = len(values)

    def share(pred) -> float:
        return sum(1 for v in values if pred(v)) / n

    for name, pred in (
        ("email", P.is_email),
        ("eircode", P.is_eircode),
        ("uk_postcode", P.is_uk_postcode),
        ("int", lambda v: bool(P.INT_RE.match(v.strip()))),
        ("float", lambda v: bool(P.FLOAT_RE.match(v.strip()))),
        ("prefixed_id", lambda v: bool(P.PREFIXED_ID_RE.match(v.strip()))),
        ("name_last_first", lambda v: bool(P.LAST_FIRST_RE.match(v.strip()))),
        ("bool", lambda v: v.strip().lower() in P.BOOL_VALUES),
    ):
        s = share(pred)
        if s > 0:
            pats[name] = round(s, 4)

    kinds = Counter(P.phone_kind(v) for v in values)
    phone_share = sum(c for k, c in kinds.items() if k) / n
    if phone_share > 0:
        pats["phone"] = round(phone_share, 4)
        for k, c in kinds.items():
            if k:
                pats[f"phone:{k}"] = round(c / n, 4)

    symbols = Counter(P.currency_symbol(v) for v in values)
    cur_share = sum(c for k, c in symbols.items() if k) / n
    if cur_share > 0:
        pats["currency"] = round(cur_share, 4)
        for sym, c in symbols.items():
            if sym:
                pats[f"currency:{sym}"] = round(c / n, 4)

    for fmt, s in P.date_format_fractions(values, P.DATETIME_FORMATS).items():
        pats[f"datetime:{fmt}"] = round(s, 4)
    date_fracs = P.date_format_fractions(values, P.DATE_FORMATS)
    if "%d/%m/%Y" in date_fracs and "%m/%d/%Y" in date_fracs:
        order = P.resolve_day_month(values)
        notes.append(
            "ambiguous day/month order; "
            + (
                f"resolved as {order} using values > 12"
                if order
                else "UNRESOLVED (all parts <= 12)"
            )
        )
        if order == "dmy":
            date_fracs.pop("%m/%d/%Y")
        elif order == "mdy":
            date_fracs.pop("%d/%m/%Y")
        else:
            pats["date_ambiguous"] = 1.0
    for fmt, s in date_fracs.items():
        pats[f"date:{fmt}"] = round(s, 4)

    lname = column.lower()
    if pats.get("int", 0) >= TYPE_THRESHOLD and "cent" in lname:
        pats["amount_cents"] = pats["int"]
        notes.append("integer amounts with 'cents' in the header: likely minor units")
    if re.search(r"\bvat\b|incl|gross", lname):
        pats["vat_hint"] = 1.0
        notes.append(
            "header suggests VAT-inclusive / gross amounts (needs human or LLM confirmation)"
        )
    return pats, notes


def _date_share(pats: dict[str, float], prefix: str) -> float:
    return sum(v for k, v in pats.items() if k.startswith(prefix))


def infer_type(pats: dict[str, float], unique_rate: float, values: list[str]) -> str:
    t = TYPE_THRESHOLD
    if pats.get("email", 0) >= t:
        return "email"
    if pats.get("eircode", 0) + pats.get("uk_postcode", 0) >= t:
        return "postcode"
    if pats.get("currency", 0) >= t:
        return "currency"
    if min(_date_share(pats, "datetime:"), 1.0) >= t:
        return "datetime"
    if min(_date_share(pats, "date:"), 1.0) >= t or pats.get("date_ambiguous"):
        return "date"
    if pats.get("amount_cents", 0) >= t:
        return "currency"
    if pats.get("phone", 0) >= t and pats.get("int", 0) < t:
        return "phone"
    if pats.get("phone", 0) >= t and all(v.strip().startswith(("0", "+")) for v in values[:200]):
        return "phone"
    if pats.get("prefixed_id", 0) >= t:
        return "id"  # unique -> a key; repeated -> a foreign-key reference
    if pats.get("bool", 0) >= t:
        return "bool"
    if pats.get("int", 0) >= t:
        if unique_rate >= 0.98 and len(values) > 20 and _is_monotone(values):
            return "id"
        return "int"
    if pats.get("int", 0) + pats.get("float", 0) >= t:
        return "float"
    return "string"


def _is_monotone(values: list[str]) -> bool:
    nums = [int(v) for v in values if P.INT_RE.match(v.strip())]
    return nums == sorted(nums) or nums == sorted(nums, reverse=True)


def profile_column(table: Table, column: str) -> ColumnProfile:
    raw = table.rows[column].tolist()
    total = len(raw)
    values = _non_null(raw)
    sample = values[:SAMPLE_LIMIT]
    counts = Counter(v.strip() for v in values)
    unique_rate = len(counts) / len(values) if values else 0.0
    pats, notes = detect_patterns(sample, column)
    examples = list(dict.fromkeys(v for v in values))[:5]
    return ColumnProfile(
        source_id=table.source_id,
        table=table.name,
        column=column,
        inferred_type=infer_type(pats, unique_rate, sample),  # type: ignore[arg-type]
        null_rate=round(1 - len(values) / total, 4) if total else 0.0,
        unique_rate=round(unique_rate, 4),
        row_count=total,
        top_values=counts.most_common(5),
        patterns=pats,
        example_values=examples,
        notes=notes,
    )


def profile_table(table: Table) -> TableProfile:
    cols = [profile_column(table, c) for c in table.columns]
    keys = [
        c.column
        for c in cols
        if c.unique_rate == 1.0
        and c.null_rate == 0.0
        and c.inferred_type in ("id", "int", "string")
    ]
    if table.primary_key and table.primary_key not in keys:
        keys.insert(0, table.primary_key)
    return TableProfile(
        source_id=table.source_id,
        table=table.name,
        row_count=len(table),
        columns=cols,
        candidate_keys=keys,
    )


def profile_sources(tables: list[Table]) -> Profiles:
    return Profiles(tables=[profile_table(t) for t in tables])


def save_profiles(profiles: Profiles, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(profiles.model_dump_json(indent=1), encoding="utf-8")


def load_profiles(path: Path | str) -> Profiles:
    return Profiles.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def print_profiles(profiles: Profiles, console: Console | None = None) -> None:
    console = console or Console()
    for tp in profiles.tables:
        rt = RichTable(
            title=f"{tp.source_id}:{tp.table}  ({tp.row_count} rows)", title_justify="left"
        )
        for col in ("column", "type", "null %", "unique %", "patterns", "examples"):
            rt.add_column(col, overflow="fold")
        for c in tp.columns:
            top_pats = sorted(
                (
                    (k, v)
                    for k, v in c.patterns.items()
                    if ":" in k
                    or k
                    in (
                        "email",
                        "eircode",
                        "uk_postcode",
                        "amount_cents",
                        "vat_hint",
                        "name_last_first",
                    )
                ),
                key=lambda kv: -kv[1],
            )[:3]
            rt.add_row(
                c.column,
                c.inferred_type,
                f"{c.null_rate * 100:.1f}",
                f"{c.unique_rate * 100:.1f}",
                ", ".join(f"{k} {v:.0%}" for k, v in top_pats),
                " | ".join(c.example_values[:3]),
            )
        console.print(rt)
        if tp.candidate_keys:
            console.print(f"  candidate keys: {', '.join(tp.candidate_keys)}")
