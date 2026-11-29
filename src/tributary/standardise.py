"""Apply approved mappings to source rows -> StagedRecords with per-field provenance.

- Only approved/edited mappings are applied. Unreviewed, rejected and unmapped columns
  are listed in the report: nothing is dropped silently.
- Relationship fields are filled from the referenced key in the same row (DECISIONS D-014).
- Rows sharing an entity key within a table (e.g. one ERP row per order line) collapse into
  one record; the first non-missing value per field wins and its row is the provenance.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tributary.mapping.transforms import try_chain
from tributary.models import CanonicalModel, FieldProvenance, MappingFile, StagedRecord, Table


@dataclass
class StandardiseReport:
    tables: dict[str, dict[str, int]] = field(default_factory=dict)
    unmapped_columns: list[str] = field(default_factory=list)  # no mapping / not reviewed
    ignored_columns: list[str] = field(default_factory=list)  # target=ignore or rejected
    transform_errors: dict[str, int] = field(default_factory=dict)
    error_examples: dict[str, list[str]] = field(default_factory=dict)
    records: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class StandardiseResult:
    records: dict[str, list[StagedRecord]]
    report: StandardiseReport

    def by_uid(self, entity: str) -> dict[str, StagedRecord]:
        return {r.record_uid: r for r in self.records.get(entity, [])}


def _row_values(
    row: dict[str, Any], mappings: list, report: StandardiseReport, table_key: str
) -> dict[str, dict[str, tuple[Any, FieldProvenance]]]:
    """entity -> field -> (value, provenance) for one source row."""
    out: dict[str, dict[str, tuple[Any, FieldProvenance]]] = defaultdict(dict)
    for m in mappings:
        raw = row.get(m.column)
        value, err = try_chain(raw, m.transforms)
        if err:
            ck = f"{table_key}:{m.column}"
            report.transform_errors[ck] = report.transform_errors.get(ck, 0) + 1
            examples = report.error_examples.setdefault(ck, [])
            if len(examples) < 3:
                examples.append(err)
        ent, fld = m.target.split(".", 1)
        prov = FieldProvenance(
            source_column=f"{table_key}:{m.column}",
            raw_value=raw,
            transforms=[str(t) for t in m.transforms],
            error=err,
        )
        out[ent][fld] = (value, prov)
    return out


def _propagate(
    values: dict[str, dict[str, tuple[Any, FieldProvenance]]], model: CanonicalModel
) -> None:
    for rel in model.relationships:
        f_ent, f_fld = rel.from_field.split(".", 1)
        t_ent, t_fld = rel.to_field.split(".", 1)
        if f_ent in values and f_fld not in values[f_ent] and t_fld in values.get(t_ent, {}):
            value, prov = values[t_ent][t_fld]
            copied = prov.model_copy()
            copied.transforms = [*prov.transforms, f"via relationship {rel.to_field}"]
            values[f_ent][f_fld] = (value, copied)


def standardise(
    tables: list[Table], mapping: MappingFile, model: CanonicalModel
) -> StandardiseResult:
    report = StandardiseReport()
    staged: dict[str, dict[str, StagedRecord]] = defaultdict(dict)
    for table in tables:
        tkey = table.qualified_name
        active, stats = (
            [],
            {"rows": len(table), "records": 0, "missing_key": 0, "collapsed_rows": 0},
        )
        for col in table.columns:
            m = mapping.get(f"{tkey}:{col}")
            if m is None or m.status == "proposed":
                report.unmapped_columns.append(f"{tkey}:{col}")
            elif not m.is_active:
                report.ignored_columns.append(f"{tkey}:{col}")
            else:
                active.append(m)
        entities = {m.target.split(".")[0] for m in active}
        for row in table.rows.to_dict("records"):
            values = _row_values(row, active, report, tkey)
            _propagate(values, model)
            for ent_name in entities:
                ent = model.entity(ent_name)
                fields = values.get(ent_name, {})
                key_parts = [fields.get(k, (None, None))[0] for k in ent.key_fields]
                if any(p is None or p == "" for p in key_parts):
                    stats["missing_key"] += 1
                    continue
                uid = f"{tkey}:{'|'.join(str(p) for p in key_parts)}"
                rec = staged[ent_name].get(uid)
                if rec is None:
                    rec = StagedRecord(
                        entity=ent_name, record_uid=uid, source_id=table.source_id, fields={}
                    )
                    staged[ent_name][uid] = rec
                    stats["records"] += 1
                else:
                    stats["collapsed_rows"] += 1
                for fld, (value, prov) in fields.items():
                    if rec.fields.get(fld) is None and value is not None:
                        rec.fields[fld] = value
                        rec.provenance[fld] = prov
                    elif fld not in rec.provenance:
                        rec.fields.setdefault(fld, None)
                        rec.provenance[fld] = prov
        report.tables[tkey] = stats
    records = {ent: list(recs.values()) for ent, recs in staged.items()}
    report.records = {ent: len(r) for ent, r in records.items()}
    return StandardiseResult(records=records, report=report)


def write_staged(result: StandardiseResult, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for recs in result.records.values():
            for r in recs:
                fh.write(r.model_dump_json() + "\n")


def read_staged(path: Path | str) -> dict[str, list[StagedRecord]]:
    out: dict[str, list[StagedRecord]] = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = StagedRecord.model_validate(json.loads(line))
            out[r.entity].append(r)
    return dict(out)
