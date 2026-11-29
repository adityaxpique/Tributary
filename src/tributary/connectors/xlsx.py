from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook

from tributary.connectors._common import make_table
from tributary.models import Table


def read_xlsx(path: Path) -> list[Table]:
    """Each worksheet becomes one table; the first row is the header."""
    wb = load_workbook(path, read_only=True, data_only=True)
    tables: list[Table] = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header = [str(h) if h is not None else f"column_{i}" for i, h in enumerate(rows[0])]
        body = [list(r) for r in rows[1:] if any(v is not None for v in r)]
        tables.append(make_table(path.stem, ws.title, body, header))
    wb.close()
    return tables
