"""LLM (or Fake) mapping suggestions with a justification per column.

One call per source table. The LLM sees the column profiles, the heuristic top
candidates and the transform registry, and returns a target per column plus any extra
transforms it believes are needed (e.g. `remove_vat` for a VAT-inclusive amount).
Suggestions only *add a signal*; a human still approves the mapping.
"""

from __future__ import annotations

import json
import re
from typing import Any

from tributary.llm import LLMClient, LLMError, register
from tributary.mapping.transforms import REGISTRY, describe_registry
from tributary.models import CanonicalModel, Profiles

SYSTEM = (
    "You map columns from messy business sources onto a canonical data model. For each "
    "column choose one target field ('entity.field') or 'ignore', and list any extra "
    "transforms needed beyond standard type normalisation, using ONLY the registered "
    "transform names provided. Flag VAT-inclusive amounts with remove_vat only when the "
    "header or values make it clear. Give a one-sentence justification per column. "
    "Reply with JSON only."
)
VAT_RE = re.compile(r"\b(vat|incl|inc\.?|gross)\b", re.IGNORECASE)


def fake_suggest(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic stand-in: trust a strong name match, and flag VAT from the header."""
    out: dict[str, Any] = {}
    for col in payload["columns"]:
        cands = col["candidates"]
        target, name_sc = (cands[0][0], cands[0][2]) if cands else ("ignore", 0.0)
        if name_sc < 0.6:
            out[col["key"]] = {
                "target": "ignore",
                "justification": "no column-name evidence I trust",
            }
            continue
        extra = []
        why = f"header '{col['column']}' matches {target}"
        if col["target_types"].get(target) == "money" and VAT_RE.search(col["column"]):
            extra.append({"fn": "remove_vat", "args": {"rate": payload.get("vat_rate", 0.23)}})
            why += "; header says the amount includes VAT, so remove it (Irish standard rate 23%)"
        out[col["key"]] = {"target": target, "extra_transforms": extra, "justification": why}
    return {"suggestions": out}


register("suggest_mapping")(fake_suggest)


def suggest_mappings(
    profiles: Profiles,
    model: CanonicalModel,
    candidates: dict[str, list[Any]],
    llm: LLMClient,
    vat_rate: float = 0.23,
) -> dict[str, dict[str, Any]]:
    """Return {column_key: {target, extra_transforms, justification}} for every column."""
    targets = {t: model.field_def(t).type for t in model.targets()}
    suggestions: dict[str, dict[str, Any]] = {}
    for tp in profiles.tables:
        columns = []
        for c in tp.columns:
            top = candidates.get(c.key, [])[:3]
            columns.append(
                {
                    "key": c.key,
                    "column": c.column,
                    "type": c.inferred_type,
                    "examples": c.example_values[:4],
                    "patterns": {k: v for k, v in c.patterns.items() if v >= 0.05},
                    "candidates": [
                        [x.target, x.confidence, x.evidence.get("name", 0.0)] for x in top
                    ],
                    "target_types": {x.target: targets[x.target] for x in top},
                }
            )
        payload = {"table": f"{tp.source_id}:{tp.table}", "columns": columns, "vat_rate": vat_rate}
        prompt = (
            f"Canonical fields: {json.dumps(targets)}\n"
            f"Registered transforms: {json.dumps(describe_registry())}\n"
            f"Table {payload['table']} columns: {json.dumps(columns, ensure_ascii=False)}\n"
            'Return {"suggestions": {"<column key>": {"target": "entity.field"|"ignore", '
            '"extra_transforms": [{"fn": "...", "args": {}}], "justification": "..."}}}'
        )
        try:
            data = llm.complete_json("suggest_mapping", SYSTEM, prompt, payload)
        except LLMError:
            continue  # no suggestion for this table; heuristics still apply
        for key, s in (data.get("suggestions") or {}).items():
            if not isinstance(s, dict) or s.get("target") not in (*targets, "ignore"):
                continue
            s["extra_transforms"] = [
                t
                for t in s.get("extra_transforms", [])
                if isinstance(t, dict) and t.get("fn") in REGISTRY
            ]
            suggestions[key] = s
    return suggestions
