"""Lineage: explain where a golden-record field came from.

golden value  <-  survivorship rule  <-  winning source record
              <-  source column + raw value  <-  transform chain
              (+ the alternatives the winner beat)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.tree import Tree


def explain(
    out_dir: Path | str, entity: str, golden_id: str, field: str | None = None
) -> dict[str, Any]:
    """Return the full lineage chain for one golden record (all fields, or one field)."""
    db = Path(out_dir) / "unified.sqlite"
    if not db.exists():
        raise FileNotFoundError(f"{db} not found; run `trib resolve` first")
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        sql = "SELECT * FROM lineage WHERE entity = ? AND golden_id = ?"
        params: list[Any] = [entity, golden_id]
        if field:
            sql += " AND field = ?"
            params.append(field)
        rows = con.execute(sql + " ORDER BY field", params).fetchall()
        members = [
            r["record_uid"]
            for r in con.execute(
                "SELECT record_uid FROM xref WHERE entity = ? AND golden_id = ? ORDER BY record_uid",
                (entity, golden_id),
            )
        ]
    finally:
        con.close()
    if not rows:
        raise KeyError(
            f"no lineage for {entity} {golden_id}" + (f" field {field}" if field else "")
        )
    fields = {}
    for r in rows:
        fields[r["field"]] = {
            "value": json.loads(r["value"]),
            "rule": r["rule"],
            "winning_uid": r["winning_uid"],
            "source_column": r["source_column"],
            "raw_value": r["raw_value"],
            "transforms": json.loads(r["transforms"]),
            "alternatives": json.loads(r["alternatives"]),
        }
    return {"entity": entity, "golden_id": golden_id, "member_uids": members, "fields": fields}


def print_explanation(result: dict[str, Any], console: Console | None = None) -> None:
    console = console or Console()
    root = Tree(
        f"[bold]{result['entity']} {result['golden_id']}[/bold]  ({len(result['member_uids'])} source records)"
    )
    for name, f in result["fields"].items():
        node = root.add(f"[cyan]{name}[/cyan] = [bold]{f['value']!r}[/bold]")
        rule = node.add(f"rule: [magenta]{f['rule']}[/magenta]")
        src = rule.add(f"winning record: {f['winning_uid']}")
        col = src.add(f"source column: {f['source_column']}  raw value: {f['raw_value']!r}")
        col.add("transforms: " + (" → ".join(f["transforms"]) or "(none)"))
        if f["alternatives"]:
            alts = node.add(f"beat {len(f['alternatives'])} alternative(s)")
            for a in f["alternatives"][:6]:
                stamp = f" @ {a['timestamp']}" if a.get("timestamp") else ""
                alts.add(f"{a['value']!r} from {a['uid']}{stamp}")
    console.print(root)
