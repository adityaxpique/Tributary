from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd

from tributary.models import Table


def to_raw(value: Any) -> str | None:
    """Convert a cell to its raw string form; empty strings and NaN become None."""
    if value is None:
        return None
    if isinstance(value, float):
        if pd.isna(value):
            return None
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, dt.datetime):
        if value.time() == dt.time(0, 0):
            return value.date().isoformat()
        return value.isoformat(sep=" ")
    if isinstance(value, dt.date):
        return value.isoformat()
    text = str(value)
    return text if text.strip() != "" else None


def make_table(source_id: str, name: str, records: list[list[Any]], columns: list[str]) -> Table:
    cols = [str(c) for c in columns]
    data = [[to_raw(v) for v in row] for row in records]
    df = pd.DataFrame(data, columns=cols, dtype=object)
    df = df.where(pd.notna(df), None)
    return Table(source_id=source_id, name=name, columns=cols, rows=df)
