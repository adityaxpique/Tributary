"""mapping.yaml read/write, merging with earlier human decisions, auto-approval."""

from __future__ import annotations

from pathlib import Path

import yaml

from tributary.mapping.transforms import validate_steps
from tributary.models import ColumnMapping, MappingFile


def load_mapping(path: Path | str) -> MappingFile:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    mf = MappingFile.model_validate(data)
    for m in mf.mappings:
        validate_steps(m.transforms)  # refuse unregistered functions at load time
    return mf


def save_mapping(mf: MappingFile, path: Path | str) -> None:
    rows = []
    for m in mf.mappings:
        d = m.model_dump()
        d["transforms"] = [
            {"fn": t.fn, **({"args": t.args} if t.args else {})} for t in m.transforms
        ]
        d["alternatives"] = [[t, round(s, 3)] for t, s in m.alternatives]
        rows.append(d)
    header = (
        "# Column mappings proposed by `trib map`; review with `trib map review`.\n"
        "# status: proposed | approved | rejected | edited   decided_by: auto | human\n"
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        header
        + yaml.safe_dump(
            {"meta": mf.meta, "mappings": rows}, sort_keys=False, allow_unicode=True, width=110
        ),
        encoding="utf-8",
    )


def merge_decisions(new: MappingFile, old: MappingFile | None) -> MappingFile:
    """Human decisions persist across re-runs; machine proposals are refreshed."""
    if old is None:
        return new
    merged: list[ColumnMapping] = []
    for m in new.mappings:
        prev = old.get(m.key)
        if prev is not None and prev.decided_by == "human":
            keep = prev.model_copy()
            keep.evidence, keep.alternatives = m.evidence, m.alternatives
            merged.append(keep)
        else:
            merged.append(m)
    return MappingFile(meta=new.meta, mappings=merged)


def auto_approve(mf: MappingFile, threshold: float) -> int:
    """Approve proposals at or above `threshold` (only with --auto-approve). Returns count."""
    n = 0
    for m in mf.mappings:
        if m.status == "proposed" and m.decided_by == "auto" and m.confidence >= threshold:
            m.status = "approved"
            n += 1
    return n
