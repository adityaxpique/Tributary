"""Source connectors: every format is loaded into the common `Table` abstraction.

All values are kept as raw strings (or None) so that the profiler and transforms see
exactly what the source contained. Type interpretation happens later, explicitly.
"""

from __future__ import annotations

from pathlib import Path

from tributary.connectors.csv import read_csv
from tributary.connectors.json import read_json
from tributary.connectors.sqlite import read_sqlite
from tributary.connectors.xlsx import read_xlsx
from tributary.models import Table

READERS = {
    ".csv": read_csv,
    ".xlsx": read_xlsx,
    ".sqlite": read_sqlite,
    ".db": read_sqlite,
    ".json": read_json,
}

IGNORED_FILES = {"ground_truth.json"}


def load_source(path: Path) -> list[Table]:
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"unsupported source format: {path}")
    return reader(path)


def load_sources(directory: Path | str) -> list[Table]:
    """Load every supported file in `directory` (non-recursive), sorted for determinism."""
    directory = Path(directory)
    tables: list[Table] = []
    for path in sorted(directory.iterdir()):
        if path.name in IGNORED_FILES or path.suffix.lower() not in READERS:
            continue
        tables.extend(load_source(path))
    return tables


__all__ = ["load_source", "load_sources", "read_csv", "read_json", "read_sqlite", "read_xlsx"]
