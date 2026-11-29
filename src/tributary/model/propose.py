"""Propose a canonical model from profiles (LLM, or the deterministic Fake rules).

The proposal is a *draft* for a human to edit and commit as model.yaml. Each field
records the source columns it was derived from, so the proposal can be reviewed (and
scored against ground truth: see `proposal_quality`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from tributary.llm import LLMClient, LLMError, register
from tributary.mapping.names import ENTITY_HINTS, raw_tokens, singular
from tributary.models import CanonicalModel, ColumnProfile, Profiles

LINE_CONCEPTS = {"line", "sku", "quantity", "qty", "unit", "price", "total", "product"}
PARTY_CONCEPTS = {"name", "email", "phone", "address", "town", "county", "postcode", "company"}
CONCEPT_ALIASES = {"name": "full_name", "unit_price": "unit_price"}
KNOWN_ENTITIES = ["customer", "contact", "order", "order_item", "payment", "product", "supplier"]

SYSTEM = (
    "You are a data architect. Given column profiles from several messy business sources, "
    "propose a canonical data model: entities, fields (name, type, description), each "
    "entity's key, match_fields for entity resolution, and relationships. Field types must be "
    "one of: string, name, org_name, email, phone, address, postcode, date, datetime, int, "
    "float, money, id, bool. For every field list the source columns (source:table:column) it "
    "comes from. Justify each entity in one sentence. Reply with JSON only."
)


def _ordered_concepts(column: str) -> list[str]:
    from tributary.mapping.names import BIGRAMS, NAME_SYNONYMS

    toks = raw_tokens(column)
    out: list[str] = []
    i = 0
    while i < len(toks):
        if i + 1 < len(toks) and (toks[i], toks[i + 1]) in BIGRAMS:
            parts = BIGRAMS[(toks[i], toks[i + 1])].split("_")
            i += 2
        else:
            parts = NAME_SYNONYMS.get(toks[i], toks[i]).split("_")
            i += 1
        out.extend(p for p in parts if p not in out)
    return out


def _home_entity(table: str) -> str:
    toks = [singular(t) for t in raw_tokens(table)]
    for t in toks:
        for ent, hints in ENTITY_HINTS.items():
            if t in hints or t == ent:
                return ent
    return toks[-1] if toks else table.lower()


def _column_entity(concepts: list[str], home: str) -> str:
    cs = set(concepts)
    for ent in KNOWN_ENTITIES:
        if ent != home and cs & (ENTITY_HINTS.get(ent, set()) | {ent}):
            return ent
    if home == "order" and cs & LINE_CONCEPTS:
        return "order_item"
    return home


def _field_type(prof: ColumnProfile, concept: str) -> str:
    t = prof.inferred_type
    simple = {
        "email": "email",
        "phone": "phone",
        "postcode": "postcode",
        "date": "date",
        "datetime": "datetime",
        "currency": "money",
        "id": "id",
        "bool": "bool",
    }
    if t in simple:
        return simple[t]
    if t in ("int", "float"):
        if any(w in concept for w in ("price", "amount", "total")):
            return "money"
        return t
    if "company" in concept:
        return "org_name"
    if "name" in concept and "product" not in concept:
        return "name"
    if "address" in concept:
        return "address"
    return "string"


def fake_propose(profiles: dict[str, Any]) -> dict[str, Any]:
    """Rule-based proposal: cluster columns by normalised name tokens and patterns."""
    prof = Profiles.model_validate(profiles)
    assignments: list[tuple[str, str, ColumnProfile]] = []  # (entity, field, profile)
    for tp in prof.tables:
        home = _home_entity(tp.table)
        provisional = []
        for c in tp.columns:
            concepts = _ordered_concepts(c.column)
            provisional.append((c, concepts, _column_entity(concepts, home)))
        support = defaultdict(int)
        for _, _, ent in provisional:
            support[ent] += 1
        for c, concepts, ent in provisional:
            if ent != home and support[ent] < 2:
                ent = home  # a lone column can't introduce a new entity in this table
            hints = ENTITY_HINTS.get(ent, set()) | {ent}
            core = [t for t in concepts if t not in hints] or concepts
            if concepts[-1] == "id":
                # an identifier: name it after the entity its tokens point at (FK or key)
                pointed = next(
                    (
                        e
                        for e in KNOWN_ENTITIES
                        if set(concepts) & (ENTITY_HINTS.get(e, set()) | {e})
                    ),
                    ent,
                )
                field = f"{pointed}_id"
            else:
                field = CONCEPT_ALIASES.get("_".join(core), "_".join(core))
            assignments.append((ent, field, c))

    entities: dict[str, dict[str, Any]] = {}
    for ent, field, c in assignments:
        e = entities.setdefault(ent, {"name": ent, "fields": {}, "tables": set()})
        e["tables"].add(f"{c.source_id}:{c.table}")
        f = e["fields"].setdefault(
            field, {"name": field, "type": _field_type(c, field), "source_columns": []}
        )
        f["source_columns"].append(c.key)

    out_entities = []
    for ent, e in entities.items():
        fields = list(e["fields"].values())
        key = f"{ent}_id" if f"{ent}_id" in e["fields"] else fields[0]["name"]
        match = [
            f["name"]
            for f in fields
            if f["type"] in ("name", "org_name", "email", "phone", "address", "postcode")
        ]
        party = len(e["tables"]) >= 2 and len(match) >= 2
        out_entities.append(
            {
                "name": ent,
                "key": key,
                "fields": fields,
                "match_fields": match if party else [],
                "timestamp_field": "updated_at" if "updated_at" in e["fields"] else None,
                "justification": f"columns from {', '.join(sorted(e['tables']))}; key column(s) map to {key}"
                + ("; appears in several sources, so it needs entity resolution" if party else ""),
            }
        )
    keys = {e["key"]: e["name"] for e in out_entities}
    relationships = []
    for e in out_entities:
        for f in e["fields"]:
            target = keys.get(f["name"])
            if target and target != e["name"]:
                relationships.append(
                    {"from_field": f"{e['name']}.{f['name']}", "to_field": f"{target}.{f['name']}"}
                )
    return {"entities": out_entities, "relationships": relationships}


register("propose_model")(lambda payload: fake_propose(payload["profiles"]))


def _profile_summary(profiles: Profiles) -> list[dict[str, Any]]:
    return [
        {
            "column": c.key,
            "type": c.inferred_type,
            "null_rate": c.null_rate,
            "unique_rate": c.unique_rate,
            "examples": c.example_values[:3],
            "patterns": {k: v for k, v in c.patterns.items() if v >= 0.05},
        }
        for c in profiles.all_columns()
    ]


def propose_model(profiles: Profiles, llm: LLMClient) -> CanonicalModel:
    payload = {"profiles": profiles.model_dump()}
    prompt = (
        "Column profiles:\n"
        + json.dumps(_profile_summary(profiles), ensure_ascii=False, indent=1)
        + '\n\nReturn JSON: {"entities": [{"name", "description", "key", "match_fields", '
        '"timestamp_field", "justification", "fields": [{"name", "type", "description", '
        '"source_columns"}]}], "relationships": [{"from_field": "entity.field", '
        '"to_field": "entity.field"}]}'
    )
    try:
        data = llm.complete_json("propose_model", SYSTEM, prompt, payload)
        return _to_model(data)
    except (LLMError, ValueError) as exc:
        if llm.name == "fake":
            raise
        # A malformed LLM answer should not block the user: fall back to the rules.
        data = fake_propose(payload["profiles"])
        model = _to_model(data)
        model.entities[0].justification += f" (LLM proposal failed: {exc}; rule-based fallback)"
        return model


def _to_model(data: dict[str, Any]) -> CanonicalModel:
    for e in data.get("entities", []):
        for f in e.get("fields", []):
            if f.get("source_columns"):
                f["description"] = (f.get("description") or "") + (
                    " [from: " + ", ".join(f["source_columns"]) + "]"
                )
            f.pop("source_columns", None)
    return CanonicalModel.model_validate(data)


def proposal_quality(model: CanonicalModel, column_truth: dict[str, Any]) -> dict[str, float]:
    """Pairwise column-clustering P/R: do two source columns share a proposed field iff they
    share a true field? Name-agnostic, so a proposal is not penalised for naming choices."""
    proposed: dict[str, str] = {}
    for e in model.entities:
        for f in e.fields:
            if "[from: " in f.description:
                cols = f.description.split("[from: ", 1)[1].rstrip("]").split(", ")
                for c in cols:
                    proposed[c] = f"{e.name}.{f.name}"
    truth = {
        k: (v.target if hasattr(v, "target") else v["target"]) for k, v in column_truth.items()
    }
    cols = [c for c in truth if truth[c] != "ignore" and c in proposed]
    tp = fp = fn = 0
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            same_true = truth[a] == truth[b]
            same_prop = proposed[a] == proposed[b]
            tp += same_true and same_prop
            fp += same_prop and not same_true
            fn += same_true and not same_prop
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pair_precision": round(p, 4),
        "pair_recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "entities": len(model.entities),
        "fields": sum(len(e.fields) for e in model.entities),
    }
