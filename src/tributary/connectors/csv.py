from __future__ import annotations

import csv
from pathlib import Path

from tributary.connectors._common import make_table
from tributary.models import Table


def read_csv(path: Path) -> list[Table]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [row + [None] * (len(header) - len(row)) for row in reader]
    return [make_table(path.stem, path.stem, rows, header)]
