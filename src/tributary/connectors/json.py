from __future__ import annotations

import json
from pathlib import Path

from tributary.connectors._common import make_table
from tributary.models import Table


def _records_to_table(source_id: str, name: str, records: list[dict]) -> Table:
    columns: list[str] = []
    for rec in records:
        for k in rec:
            if k not in columns:
                columns.append(k)
    rows = [[rec.get(c) for c in columns] for rec in records]
    return make_table(source_id, name, rows, columns)


def read_json(path: Path) -> list[Table]:
    """Accepts a list of flat records, or an object mapping table name -> list of records."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [_records_to_table(path.stem, path.stem, data)]
    if isinstance(data, dict):
        return [
            _records_to_table(path.stem, str(name), recs)
            for name, recs in data.items()
            if isinstance(recs, list)
        ]
    raise ValueError(f"unsupported JSON layout in {path}")
