"""Golden records: one per cluster, built field by field with survivorship rules.

Rules
- most_recent:     value from the record with the latest timestamp (entity.timestamp_field)
- source_priority: first source in model.source_priority that has a value
- most_complete:   value from the record with the most populated fields
- most_frequent:   most common value after normalisation (ties -> source priority); the
                   representative is the most common exact spelling, then the longest
                   (so 'Seán' beats 'Sean' and 'Limited' beats 'Ltd' on ties)
- longest:         longest value
Every golden field records the winning record, the rule, and the alternatives it beat.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tributary.config import Config
from tributary.models import (
    CanonicalModel,
    Cluster,
    EntityDef,
    FieldLineage,
    GoldenRecord,
    StagedRecord,
)
from tributary.resolve.compare import COMPARATOR_FOR_TYPE, normalise_for

RULES = ("most_recent", "source_priority", "most_complete", "most_frequent", "longest")

DEFAULT_RULE_BY_TYPE = {
    "name": "most_frequent",
    "org_name": "most_frequent",
    "email": "most_recent",
    "phone": "most_recent",
    "address": "most_recent",
    "postcode": "most_recent",
    "date": "most_frequent",
    "datetime": "most_recent",
    "id": "source_priority",
    "money": "most_frequent",
    "int": "most_frequent",
    "float": "most_frequent",
    "string": "most_frequent",
    "bool": "most_frequent",
}
# Fields that move together with the address keep the address's rule by default.
ADDRESS_LIKE = {"town", "county"}


@dataclass
class Candidate:
    uid: str
    source_id: str
    value: Any
    timestamp: str | None
    completeness: int
    record: StagedRecord


def _priority(source_id: str, order: list[str]) -> int:
    return order.index(source_id) if source_id in order else len(order)


def _accents(value: Any) -> int:
    return sum(1 for c in unicodedata.normalize("NFD", str(value)) if unicodedata.combining(c))


def rule_for(entity: EntityDef, field: str, config: Config | None) -> str:
    override = (config.resolve.survivorship if config else {}).get(f"{entity.name}.{field}")
    if override:
        return override
    fdef = entity.field(field)
    if fdef is not None and fdef.survivorship:
        return fdef.survivorship
    if field in ADDRESS_LIKE:
        return "most_recent"
    return DEFAULT_RULE_BY_TYPE.get(fdef.type if fdef else "string", "most_frequent")


def pick(
    cands: list[Candidate], rule: str, field_type: str, priority: list[str]
) -> tuple[Candidate, str]:
    """Return the winning candidate and the rule actually applied (rules fall back to
    source priority when they can't decide, and say so)."""
    by_priority = sorted(cands, key=lambda c: _priority(c.source_id, priority))
    if rule == "most_recent":
        stamped = [c for c in cands if c.timestamp]
        if stamped:
            return max(
                stamped, key=lambda c: (c.timestamp, -_priority(c.source_id, priority))
            ), rule
        return pick(cands, "most_frequent", field_type, priority)[
            0
        ], "most_recent→most_frequent (no timestamps)"
    if rule == "source_priority":
        return by_priority[0], rule
    if rule == "most_complete":
        return max(by_priority, key=lambda c: c.completeness), rule
    if rule == "longest":
        return max(by_priority, key=lambda c: len(str(c.value))), rule
    if rule == "most_frequent":
        comparator = COMPARATOR_FOR_TYPE.get(field_type, "jaro_winkler")
        groups: dict[Any, list[Candidate]] = {}
        for c in by_priority:
            key = normalise_for(comparator, c.value)
            key = key.registered if hasattr(key, "registered") else key
            groups.setdefault(key if key is not None else str(c.value), []).append(c)
        best = max(
            groups.values(),
            key=lambda g: (len(g), -min(_priority(c.source_id, priority) for c in g)),
        )
        spellings = Counter(str(c.value) for c in best)
        rep = max(
            best, key=lambda c: (spellings[str(c.value)], _accents(c.value), len(str(c.value)))
        )
        tied = sum(len(g) == len(best) for g in groups.values()) > 1
        return rep, f"{rule} (tie→source priority)" if tied else rule
    raise ValueError(f"unknown survivorship rule {rule!r}; choose from {RULES}")


def build_golden(
    clusters: list[Cluster],
    records: dict[str, StagedRecord],
    entity: EntityDef,
    model: CanonicalModel,
    config: Config | None = None,
    fk_resolver: Callable[[str, str, Any], str | None] | None = None,
) -> list[GoldenRecord]:
    """`fk_resolver(field, source_id, value)` maps a source-local foreign key to a golden id."""
    priority = model.source_priority
    ts_field = entity.timestamp_field
    fk_fields = {
        r.from_field.split(".", 1)[1]
        for r in model.relationships
        if r.from_field.startswith(f"{entity.name}.")
    }
    golden = []
    for n, cluster in enumerate(clusters, 1):
        members = [records[u] for u in cluster.member_uids if u in records]
        gid = f"G-{n:06d}"
        fields: dict[str, Any] = {}
        lineage: dict[str, FieldLineage] = {}
        for fdef in entity.fields:
            name = fdef.name
            cands = [
                Candidate(
                    uid=r.record_uid,
                    source_id=r.source_id,
                    value=r.fields.get(name),
                    timestamp=str(r.fields.get(ts_field))
                    if ts_field and r.fields.get(ts_field)
                    else None,
                    completeness=sum(v is not None for v in r.fields.values()),
                    record=r,
                )
                for r in members
                if r.fields.get(name) is not None
            ]
            if not cands:
                fields[name] = None
                continue
            rule = rule_for(entity, name, config)
            win, applied = pick(cands, rule, fdef.type, priority)
            value = win.value
            prov = win.record.provenance.get(name)
            transforms = list(prov.transforms) if prov else []
            if name in fk_fields and fk_resolver is not None:
                resolved = fk_resolver(name, win.source_id, value)
                if resolved is not None:
                    transforms.append(f"resolved source key {value!r} -> golden id via xref")
                    value = resolved
            fields[name] = value
            lineage[name] = FieldLineage(
                winning_uid=win.uid,
                rule=applied,
                source_column=prov.source_column if prov else None,
                raw_value=prov.raw_value if prov else None,
                transforms=transforms,
                alternatives=[
                    {
                        "uid": c.uid,
                        "value": c.value,
                        "source": c.source_id,
                        "timestamp": c.timestamp,
                    }
                    for c in cands
                    if c is not win
                ],
            )
        golden.append(
            GoldenRecord(
                golden_id=gid,
                entity=entity.name,
                fields=fields,
                field_lineage=lineage,
                member_uids=cluster.member_uids,
            )
        )
    return golden
