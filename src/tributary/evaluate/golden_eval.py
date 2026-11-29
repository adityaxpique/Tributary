"""Field-level accuracy of golden records against the clean company values.

Each true entity is paired with the golden record holding most of its source records.
Two accuracies per field:
- strict:  equal after case-folding and whitespace collapsing ('Seán' != 'Sean')
- lenient: equal after the field type's normaliser (accents folded, nicknames mapped,
           'St.' == 'Street', 'Ltd' == 'Limited', postcode spacing ignored)
A missing truth value (e.g. no company for an individual) matched by a missing golden
value counts as correct.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from tributary.models import CanonicalModel, GoldenRecord
from tributary.resolve.compare import COMPARATOR_FOR_TYPE, normalise_for


def _strict(v: Any) -> str | None:
    if v is None or str(v).strip() == "":
        return None
    return re.sub(r"\s+", " ", str(v)).strip().casefold()


def _lenient(v: Any, comparator: str) -> Any:
    n = normalise_for(comparator, v)
    return n.registered if hasattr(n, "registered") else n


def evaluate_golden(
    golden: list[GoldenRecord],
    entity_truth: dict[str, str],
    golden_truth: dict[str, dict[str, Any]],
    model: CanonicalModel,
    entity: str = "customer",
) -> dict[str, Any]:
    ent = model.entity(entity)
    # true id -> golden record with the largest overlap
    overlap: dict[str, Counter] = defaultdict(Counter)
    by_id = {g.golden_id: g for g in golden}
    for g in golden:
        for uid in g.member_uids:
            if uid in entity_truth:
                overlap[entity_truth[uid]][g.golden_id] += 1
    fields = [f for f in next(iter(golden_truth.values()), {}) if ent.field(f)]
    stats = {f: {"strict": 0, "lenient": 0, "total": 0} for f in fields}
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for true_id, truth in golden_truth.items():
        if true_id not in overlap:
            continue
        g = by_id[overlap[true_id].most_common(1)[0][0]]
        for f in fields:
            comp = COMPARATOR_FOR_TYPE.get(ent.field(f).type, "jaro_winkler")
            got, want = g.fields.get(f), truth.get(f)
            s = stats[f]
            s["total"] += 1
            strict_ok = _strict(got) == _strict(want)
            lenient_ok = strict_ok or _lenient(got, comp) == _lenient(want, comp)
            s["strict"] += strict_ok
            s["lenient"] += lenient_ok
            if not lenient_ok and len(examples[f]) < 5:
                examples[f].append(
                    {
                        "golden_id": g.golden_id,
                        "true_id": true_id,
                        "golden": got,
                        "truth": want,
                        "rule": g.field_lineage[f].rule if f in g.field_lineage else None,
                    }
                )
    per_field = {
        f: {
            "strict": round(s["strict"] / s["total"], 4) if s["total"] else 0.0,
            "lenient": round(s["lenient"] / s["total"], 4) if s["total"] else 0.0,
            "n": s["total"],
        }
        for f, s in stats.items()
    }
    n = sum(s["total"] for s in stats.values())
    return {
        "per_field": per_field,
        "overall_strict": round(sum(s["strict"] for s in stats.values()) / n, 4) if n else 0.0,
        "overall_lenient": round(sum(s["lenient"] for s in stats.values()) / n, 4) if n else 0.0,
        "entities_evaluated": sum(1 for t in golden_truth if t in overlap),
        "errors": dict(examples),
    }
