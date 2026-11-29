"""Write the unified model: unified.sqlite (+ CSV exports, lineage.jsonl, pairs, clusters)."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from tributary.models import CanonicalModel, Cluster, GoldenRecord, PairDecision


def _sql_value(v: Any) -> Any:
    if v is None or isinstance(v, int | float | str):
        return v
    return json.dumps(v, default=str)


def write_unified(
    out_dir: Path | str,
    model: CanonicalModel,
    golden: dict[str, list[GoldenRecord]],
    clusters: dict[str, list[Cluster]],
    records_source: dict[str, dict[str, str]],
) -> Path:
    """One table per entity, plus `xref` (source uid -> golden id) and `lineage`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = out / "unified.sqlite"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    try:
        for ent in model.entities:
            cols = [f.name for f in ent.fields]
            con.execute(
                f'CREATE TABLE "{ent.name}" (golden_id TEXT PRIMARY KEY, '
                + ", ".join(f'"{c}"' for c in cols)
                + ", source_records INTEGER)"
            )
            rows = [
                (g.golden_id, *[_sql_value(g.fields.get(c)) for c in cols], len(g.member_uids))
                for g in golden.get(ent.name, [])
            ]
            con.executemany(
                f'INSERT INTO "{ent.name}" VALUES ({", ".join("?" * (len(cols) + 2))})', rows
            )
        con.execute(
            "CREATE TABLE xref (entity TEXT, record_uid TEXT, source_id TEXT, golden_id TEXT, "
            "cluster_id TEXT, cohesion REAL, PRIMARY KEY (entity, record_uid))"
        )
        golden_of = {
            (g.entity, u): g.golden_id for gs in golden.values() for g in gs for u in g.member_uids
        }
        xrows = []
        for ent, cl in clusters.items():
            for c in cl:
                for u in c.member_uids:
                    xrows.append(
                        (
                            ent,
                            u,
                            records_source.get(ent, {}).get(u),
                            golden_of.get((ent, u)),
                            c.cluster_id,
                            c.cohesion,
                        )
                    )
        con.executemany("INSERT INTO xref VALUES (?,?,?,?,?,?)", xrows)
        con.execute(
            "CREATE TABLE lineage (entity TEXT, golden_id TEXT, field TEXT, value TEXT, rule TEXT, "
            "winning_uid TEXT, source_column TEXT, raw_value TEXT, transforms TEXT, alternatives TEXT)"
        )
        lrows = []
        for gs in golden.values():
            for g in gs:
                for name, lin in g.field_lineage.items():
                    lrows.append(
                        (
                            g.entity,
                            g.golden_id,
                            name,
                            json.dumps(g.fields.get(name), default=str),
                            lin.rule,
                            lin.winning_uid,
                            lin.source_column,
                            lin.raw_value,
                            json.dumps(lin.transforms),
                            json.dumps(lin.alternatives, default=str),
                        )
                    )
        con.executemany("INSERT INTO lineage VALUES (?,?,?,?,?,?,?,?,?,?)", lrows)
        con.execute("CREATE INDEX lineage_idx ON lineage (entity, golden_id)")
        con.execute("CREATE INDEX xref_golden ON xref (entity, golden_id)")
        con.commit()
    finally:
        con.close()
    return db


def write_csvs(
    out_dir: Path | str, model: CanonicalModel, golden: dict[str, list[GoldenRecord]]
) -> None:
    d = Path(out_dir) / "csv"
    d.mkdir(parents=True, exist_ok=True)
    for ent in model.entities:
        cols = ["golden_id", *[f.name for f in ent.fields], "source_records"]
        with (d / f"{ent.name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for g in golden.get(ent.name, []):
                w.writerow(
                    [g.golden_id, *[g.fields.get(f.name) for f in ent.fields], len(g.member_uids)]
                )


def write_lineage_jsonl(out_dir: Path | str, golden: dict[str, list[GoldenRecord]]) -> None:
    with (Path(out_dir) / "lineage.jsonl").open("w", encoding="utf-8") as fh:
        for gs in golden.values():
            for g in gs:
                fh.write(
                    json.dumps(
                        {
                            "entity": g.entity,
                            "golden_id": g.golden_id,
                            "fields": g.fields,
                            "member_uids": g.member_uids,
                            "lineage": {k: v.model_dump() for k, v in g.field_lineage.items()},
                        },
                        default=str,
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def write_pairs(
    out_dir: Path | str, entity: str, pairs: list[PairDecision], fields: list[str]
) -> None:
    with (Path(out_dir) / f"pairs_{entity}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["uid_a", "uid_b", "score", "band", "method", *fields, "explanation"])
        for p in pairs:
            w.writerow(
                [
                    p.uid_a,
                    p.uid_b,
                    p.score,
                    p.band,
                    p.method,
                    *[p.features.get(f) for f in fields],
                    p.explanation,
                ]
            )


def read_pairs(path: Path | str) -> list[PairDecision]:
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        meta = {"uid_a", "uid_b", "score", "band", "method", "explanation"}
        for row in reader:
            feats = {k: float(v) for k, v in row.items() if k not in meta and v not in ("", None)}
            out.append(
                PairDecision(
                    uid_a=row["uid_a"],
                    uid_b=row["uid_b"],
                    score=float(row["score"]),
                    band=row["band"],  # type: ignore[arg-type]
                    method=row["method"],
                    features=feats,
                    explanation=row["explanation"],  # type: ignore[arg-type]
                )
            )
    return out


def write_clusters(out_dir: Path | str, clusters: dict[str, list[Cluster]]) -> None:
    data = {ent: [c.model_dump() for c in cl] for ent, cl in clusters.items()}
    (Path(out_dir) / "clusters.json").write_text(json.dumps(data), encoding="utf-8")


def read_clusters(out_dir: Path | str) -> dict[str, list[Cluster]]:
    data = json.loads((Path(out_dir) / "clusters.json").read_text(encoding="utf-8"))
    return {ent: [Cluster.model_validate(c) for c in cl] for ent, cl in data.items()}
