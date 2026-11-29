"""Orchestration of `trib resolve`: standardise -> resolve -> golden -> output."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tributary.config import Config
from tributary.connectors import load_sources
from tributary.golden import build_golden
from tributary.llm import get_client
from tributary.mapping.io import load_mapping
from tributary.model.io import load_model
from tributary.models import CanonicalModel, Cluster, GoldenRecord, StagedRecord
from tributary.output import (
    write_clusters,
    write_csvs,
    write_lineage_jsonl,
    write_pairs,
    write_unified,
)
from tributary.resolve.adjudicate import LLMAdjudicator
from tributary.resolve.constraints import load_constraints
from tributary.resolve.pipeline import key_clusters, resolve_entity
from tributary.standardise import standardise, write_staged


@dataclass
class RunOptions:
    sources: Path
    model_path: Path
    mapping_path: Path
    out_dir: Path
    config: Config = field(default_factory=Config)
    adjudicator: str = "none"  # none | fake | anthropic
    max_llm_calls: int | None = None
    method: str | None = None  # override config.resolve.method


def _fk_resolver(
    model: CanonicalModel, entity: str, golden_index: dict[str, dict[tuple[str, str], str]]
):
    targets = {
        r.from_field.split(".", 1)[1]: r.to_field.split(".", 1)[0]
        for r in model.relationships
        if r.from_field.startswith(f"{entity}.")
    }

    def resolve(fld: str, source_id: str, value: Any) -> str | None:
        target = targets.get(fld)
        if target is None:
            return None
        return golden_index.get(target, {}).get((source_id, str(value)))

    return resolve


def _key_index(
    entity_key: list[str], records: dict[str, StagedRecord], golden: list[GoldenRecord]
) -> dict[tuple[str, str], str]:
    """(source_id, source key value) -> golden id, used to translate foreign keys."""
    index = {}
    for g in golden:
        for uid in g.member_uids:
            r = records.get(uid)
            if r is not None:
                key = "|".join(str(r.fields.get(k)) for k in entity_key)
                index[(r.source_id, key)] = g.golden_id
    return index


def run_resolve(opts: RunOptions) -> dict[str, Any]:
    t0 = time.time()
    config = opts.config
    out = opts.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tables = load_sources(opts.sources)
    model = load_model(opts.model_path)
    mapping = load_mapping(opts.mapping_path)
    staged = standardise(tables, mapping, model)
    write_staged(staged, out / "staged.jsonl")
    constraints = load_constraints(out / "decisions.jsonl")

    adjudicator = None
    llm_client = None
    if opts.adjudicator != "none":
        cap = opts.max_llm_calls if opts.max_llm_calls is not None else config.resolve.max_llm_calls
        config = config.model_copy(deep=True)
        config.resolve.max_llm_calls = cap
        llm_client = get_client(opts.adjudicator, max_calls=cap)
        adjudicator = LLMAdjudicator(llm_client, model=config.llm.adjudication_model)

    clusters: dict[str, list[Cluster]] = {}
    resolve_stats: dict[str, Any] = {}
    records_by_entity = {
        ent: {r.record_uid: r for r in recs} for ent, recs in staged.records.items()
    }
    for ent in model.entities:
        recs = staged.records.get(ent.name, [])
        if ent.match_fields and recs:
            res = resolve_entity(recs, ent, config, constraints, adjudicator, method=opts.method)
            clusters[ent.name] = res.clusters
            resolve_stats[ent.name] = res.stats
            write_pairs(
                out, ent.name, res.pairs, list(res.prepared[0].values) if res.prepared else []
            )
        else:
            clusters[ent.name] = key_clusters(recs, ent)
            resolve_stats[ent.name] = {
                "records": len(recs),
                "clusters": len(clusters[ent.name]),
                "method": "key",
            }

    # golden records: entities that others reference first, so foreign keys can be translated
    referenced = {r.to_field.split(".")[0] for r in model.relationships}
    order = sorted(
        model.entities, key=lambda e: (e.name not in referenced, model.entities.index(e))
    )
    golden: dict[str, list[GoldenRecord]] = {}
    golden_index: dict[str, dict[tuple[str, str], str]] = {}
    for ent in order:
        recs = records_by_entity.get(ent.name, {})
        golden[ent.name] = build_golden(
            clusters.get(ent.name, []),
            recs,
            ent,
            model,
            config,
            _fk_resolver(model, ent.name, golden_index),
        )
        golden_index[ent.name] = _key_index(ent.key_fields, recs, golden[ent.name])

    sources = {
        ent: {u: r.source_id for u, r in recs.items()} for ent, recs in records_by_entity.items()
    }
    write_unified(out, model, golden, clusters, sources)
    write_csvs(out, model, golden)
    write_lineage_jsonl(out, golden)
    write_clusters(out, clusters)
    summary = {
        "sources": opts.sources.as_posix(),
        "model": opts.model_path.as_posix(),
        "mapping": opts.mapping_path.as_posix(),
        "adjudicator": opts.adjudicator,
        "llm_calls": getattr(llm_client, "calls", 0) if llm_client else 0,
        "seconds": round(time.time() - t0, 2),
        "standardise": staged.report.to_dict(),
        "resolve": resolve_stats,
        "golden_records": {e: len(g) for e, g in golden.items()},
        "decisions_loaded": len(constraints),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary
