"""`trib evaluate`: score a resolve run (OUT/) against ground truth -> metrics.json."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from tributary.config import Config
from tributary.connectors import load_sources
from tributary.evaluate.ablation import run_ablations
from tributary.evaluate.er_eval import bcubed, blocking_recall, pairwise_metrics, true_pairs
from tributary.evaluate.golden_eval import evaluate_golden
from tributary.evaluate.mapping_eval import evaluate_mapping
from tributary.mapping.io import load_mapping
from tributary.model.io import load_model
from tributary.models import FieldLineage, GoldenRecord, GroundTruth
from tributary.output import read_clusters, read_pairs
from tributary.profile.profiler import profile_sources
from tributary.resolve.constraints import load_constraints
from tributary.standardise import read_staged


def read_golden(out_dir: Path | str, entity: str | None = None) -> list[GoldenRecord]:
    out = []
    for line in (Path(out_dir) / "lineage.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if entity and rec["entity"] != entity:
            continue
        out.append(
            GoldenRecord(
                golden_id=rec["golden_id"],
                entity=rec["entity"],
                fields=rec["fields"],
                member_uids=rec["member_uids"],
                field_lineage={
                    k: FieldLineage.model_validate(v) for k, v in rec["lineage"].items()
                },
            )
        )
    return out


def threshold_sweep(
    pairs: list, truth: dict[str, str], n_true_pairs: int
) -> list[dict[str, float]]:
    """Pair-level precision/recall if every candidate pair with score >= t were a match.
    Recall is relative to *all* true pairs, so pairs lost by blocking count as misses."""
    labelled = [
        (p.score, truth.get(p.uid_a) is not None and truth.get(p.uid_a) == truth.get(p.uid_b))
        for p in pairs
    ]
    rows = []
    for k in range(1, 20):
        t = k / 20
        tp = sum(1 for s, same in labelled if s >= t and same)
        fp = sum(1 for s, same in labelled if s >= t and not same)
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / n_true_pairs if n_true_pairs else 1.0
        rows.append(
            {
                "threshold": t,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            }
        )
    return rows


def _record_view(staged: dict[str, Any], uid: str, fields: list[str]) -> dict[str, Any]:
    r = staged.get(uid)
    return {"uid": uid, **({f: r.fields.get(f) for f in fields} if r else {})}


def error_analysis(
    clusters: dict[str, str],
    truth: dict[str, str],
    pairs: list,
    staged: dict[str, Any],
    fields: list[str],
    top: int = 10,
) -> dict[str, list]:
    score = {frozenset((p.uid_a, p.uid_b)): p for p in pairs}
    members: dict[str, list[str]] = {}
    for u, c in clusters.items():
        members.setdefault(c, []).append(u)
    false_merges = []
    for us in members.values():
        for i, a in enumerate(us):
            for b in us[i + 1 :]:
                if a in truth and b in truth and truth[a] != truth[b]:
                    p = score.get(frozenset((a, b)))
                    false_merges.append((p.score if p else -1.0, a, b, p))
    missed = []
    for pair in true_pairs(truth, clusters):
        a, b = sorted(pair)
        if clusters.get(a) != clusters.get(b):
            p = score.get(pair)
            missed.append((p.score if p else -1.0, a, b, p))

    def fmt(items: list) -> list[dict[str, Any]]:
        out = []
        for s, a, b, p in sorted(items, key=lambda t: -t[0])[:top]:
            out.append(
                {
                    "score": None if s < 0 else s,
                    "in_candidates": p is not None,
                    "method": p.method if p else None,
                    "features": p.features if p else {},
                    "a": _record_view(staged, a, fields),
                    "b": _record_view(staged, b, fields),
                }
            )
        return out

    return {
        "false_merges": fmt(false_merges),
        "missed_matches": fmt(missed),
        "false_merge_pairs": len(false_merges),
        "missed_pairs": len(missed),
    }


def evaluate_run(
    out_dir: Path | str, truth_path: Path | str, ablations: bool = True, entity: str = "customer"
) -> dict[str, Any]:
    out = Path(out_dir)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    truth = GroundTruth.model_validate_json(Path(truth_path).read_text(encoding="utf-8"))
    model = load_model(run["model"])
    tables = load_sources(run["sources"])
    profiles = profile_sources(tables)
    mapping = load_mapping(run["mapping"])
    ent = model.entity(entity)
    metrics: dict[str, Any] = {
        "run": {
            k: run[k]
            for k in ("sources", "model", "mapping", "adjudicator", "llm_calls", "seconds")
        }
    }

    # mapping
    proposed = evaluate_mapping(mapping, truth, tables, only_active=False)
    used = evaluate_mapping(mapping, truth, tables, only_active=True)
    metrics["mapping"] = {
        "proposed": {k: v for k, v in proposed.items() if k != "rows"},
        "as_used": {k: v for k, v in used.items() if k != "rows"},
        "rows": proposed["rows"],
        "mappings": [m.model_dump() for m in mapping.mappings],
        "status_counts": dict(Counter(m.status for m in mapping.mappings)),
    }

    # matching
    ent_truth = truth.entity_truth.get(entity, {})
    clusters = {u: c.cluster_id for c in read_clusters(out)[entity] for u in c.member_uids}
    pairs = read_pairs(out / f"pairs_{entity}.csv")
    staged_list = read_staged(out / "staged.jsonl").get(entity, [])
    staged = {r.record_uid: r for r in staged_list}
    br = blocking_recall([(p.uid_a, p.uid_b) for p in pairs], ent_truth, clusters)
    rstats = run["resolve"][entity]
    sizes = Counter(Counter(clusters.values()).values())
    n_true = len(true_pairs(ent_truth, clusters))
    metrics["matching"] = {
        "pairwise": pairwise_metrics(clusters, ent_truth),
        "bcubed": bcubed(clusters, ent_truth),
        "blocking": {
            **br,
            "reduction_ratio": rstats["blocking"]["reduction_ratio"],
            "candidate_pairs": rstats["candidate_pairs"],
            "total_pairs": rstats["blocking"]["total_pairs"],
        },
        "bands": rstats["bands"],
        "method": rstats["method"],
        "llm_calls": rstats["llm_calls"],
        "human_decisions": rstats["human_decisions"],
        "clusters": rstats["clusters"],
        "clusters_from_split": rstats["clusters_from_split"],
        "cluster_sizes": {str(k): v for k, v in sorted(sizes.items())},
        "threshold_sweep": threshold_sweep(pairs, ent_truth, n_true),
        "errors": error_analysis(clusters, ent_truth, pairs, staged, ent.match_fields),
        "fellegi_sunter": rstats.get("fellegi_sunter"),
    }
    decisions = load_constraints(out / "decisions.jsonl")
    metrics["review"] = {
        "uncertain_pairs": rstats["bands"]["uncertain"],
        "llm_adjudicated": rstats["llm_calls"],
        "human_labels": len(decisions),
        "pending_human_review": max(
            rstats["bands"]["uncertain"] - rstats["llm_calls"] - len(decisions), 0
        ),
        "mapping_pending": sum(m.status == "proposed" for m in mapping.mappings),
        "mapping_human": sum(m.decided_by == "human" for m in mapping.mappings),
    }

    # golden records
    golden = read_golden(out, entity)
    metrics["golden"] = evaluate_golden(
        golden, ent_truth, truth.golden_truth.get(entity, {}), model, entity
    )
    examples = [g for g in golden if len(g.member_uids) >= 3][:10]
    metrics["golden_examples"] = [g.model_dump() for g in examples]

    if ablations:
        metrics["ablations"] = run_ablations(staged_list, ent, Config(), ent_truth)

    metrics["profiles"] = [
        {
            "table": f"{t.source_id}:{t.table}",
            "rows": t.row_count,
            "columns": [
                {
                    "column": c.column,
                    "type": c.inferred_type,
                    "null_rate": c.null_rate,
                    "unique_rate": c.unique_rate,
                    "examples": c.example_values[:3],
                }
                for c in t.columns
            ],
        }
        for t in profiles.tables
    ]
    metrics["standardise"] = run["standardise"]
    metrics["mess_log"] = truth.mess_log
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=1, default=str, ensure_ascii=False), encoding="utf-8"
    )
    return metrics
