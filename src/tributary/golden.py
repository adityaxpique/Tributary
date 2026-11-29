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

from rapidfuzz import fuzz

from tributary.config import Config
from tributary.models import (
    CanonicalModel,
    Cluster,
    EntityDef,
    FieldLineage,
    GoldenRecord,
    StagedRecord,
)
from tributary.reference import NICKNAMES, PERSON_FIRST_NAMES
from tributary.resolve.compare import COMPARATOR_FOR_TYPE, normalise_for
from tributary.resolve.normalisers import fold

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


_GIVEN = {fold(n).lower() for n in PERSON_FIRST_NAMES} | {fold(n) for n in NICKNAMES}
_NICK = {fold(n) for nicks in NICKNAMES.values() for n in nicks}


def _name_quality(value: Any) -> int:
    """2 if the value starts with a canonical given name (Edward, not Ed; not 'Nowak Aoife'),
    1 if it starts with a known nickname, else 0. Uses the shared reference name lists."""
    toks = fold(str(value)).lower().replace(",", " ").split()
    if not toks or "," in str(value):
        return 0
    if toks[0] in _GIVEN and toks[0] not in _NICK:
        return 2
    return 1 if toks[0] in _NICK else 0


def _title_order(value: Any) -> int:
    """Prefer 'Aoife Nowak' (title case, no comma) over 'NOWAK, AOIFE' style spellings."""
    text = str(value)
    return int(text == text.title()) + int("," not in text)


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


def _corroborate(latest: Candidate, cands: list[Candidate], field_type: str) -> Candidate:
    """Typo-aware recency: if other records hold a near-identical spelling of the newest value
    (similarity >= 90 after normalisation, e.g. '170 Mill Pace' vs '170 Mill Place'), use the
    spelling most records agree on. A genuinely different (moved) value is never pulled in."""
    if field_type not in ("address", "name", "org_name", "string") or len(cands) < 3:
        return latest
    comparator = COMPARATOR_FOR_TYPE.get(field_type, "jaro_winkler")

    def norm(c: Candidate) -> str:
        n = normalise_for(comparator, c.value)
        return str(n.registered if hasattr(n, "registered") else n)

    base = norm(latest)
    near = [c for c in cands if fuzz.ratio(norm(c), base) >= 90]
    counts = Counter(norm(c) for c in near)
    best_norm, best_n = counts.most_common(1)[0]
    if best_n <= counts[base]:
        return latest
    return max((c for c in near if norm(c) == best_norm), key=lambda c: c.timestamp or "")


def pick(
    cands: list[Candidate], rule: str, field_type: str, priority: list[str]
) -> tuple[Candidate, str]:
    """Return the winning candidate and the rule actually applied (rules fall back to
    source priority when they can't decide, and say so)."""
    by_priority = sorted(cands, key=lambda c: _priority(c.source_id, priority))
    if rule == "most_recent":
        stamped = [c for c in cands if c.timestamp]
        if stamped:
            latest = max(stamped, key=lambda c: (c.timestamp, -_priority(c.source_id, priority)))
            return _corroborate(latest, cands, field_type), rule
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
            if comparator == "name" and isinstance(key, str):
                key = " ".join(sorted(key.split()))  # swapped first/last names agree
            groups.setdefault(key if key is not None else str(c.value), []).append(c)
        top = max(len(g) for g in groups.values())
        tied_groups = [k for k, g in groups.items() if len(g) == top]
        applied = rule
        best_key = tied_groups[0]
        if len(tied_groups) > 1:
            # medoid: the value most similar to all the others outvotes a one-off typo
            def closeness(k: Any) -> float:
                return sum(fuzz.ratio(str(k), str(o)) * len(groups[o]) for o in groups if o != k)

            def quality(k: Any) -> int:
                return max(_name_quality(c.value) for c in groups[k]) if field_type == "name" else 0

            best_key = max(
                tied_groups,
                key=lambda k: (
                    quality(k),
                    closeness(k),
                    -min(_priority(c.source_id, priority) for c in groups[k]),
                ),
            )
            applied = f"{rule} (tie→medoid)"
        best = groups[best_key]
        spellings = Counter(str(c.value) for c in best)
        rep = max(
            best,
            key=lambda c: (
                _name_quality(c.value) if field_type == "name" else 0,
                spellings[str(c.value)],
                _accents(c.value),
                _title_order(c.value),
                len(str(c.value)),
            ),
        )
        return rep, applied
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
