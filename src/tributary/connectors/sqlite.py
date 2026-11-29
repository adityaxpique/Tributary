from __future__ import annotations

import sqlite3
from pathlib import Path

from tributary.connectors._common import make_table
from tributary.models import Table


def read_sqlite(path: Path) -> list[Table]:
    """Each user table becomes one Table; the declared primary key is recorded."""
    con = sqlite3.connect(path)
    try:
        names = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        tables: list[Table] = []
        for name in names:
            cur = con.execute(f'SELECT * FROM "{name}"')
            header = [d[0] for d in cur.description]
            table = make_table(path.stem, name, [list(r) for r in cur.fetchall()], header)
            pk = [r[1] for r in con.execute(f'PRAGMA table_info("{name}")') if r[5]]
            table.primary_key = pk[0] if len(pk) == 1 else None
            tables.append(table)
        return tables
    finally:
        con.close()
