"""Human must-link / cannot-link decisions, persisted in decisions.jsonl.

These override the scorer on every re-run and double as labelled pairs for the
supervised model.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Constraints:
    must_link: set[frozenset[str]] = field(default_factory=set)
    cannot_link: set[frozenset[str]] = field(default_factory=set)

    def label(self, a: str, b: str) -> bool | None:
        key = frozenset((a, b))
        if key in self.must_link:
            return True
        if key in self.cannot_link:
            return False
        return None

    def labelled_pairs(self) -> list[tuple[str, str, bool]]:
        out = [(*sorted(p), True) for p in self.must_link]
        out += [(*sorted(p), False) for p in self.cannot_link]
        return out  # type: ignore[return-value]

    def __len__(self) -> int:
        return len(self.must_link) + len(self.cannot_link)


def load_constraints(path: Path | str) -> Constraints:
    c = Constraints()
    p = Path(path)
    if not p.exists():
        return c
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = frozenset((rec["uid_a"], rec["uid_b"]))
        # later decisions win
        c.must_link.discard(key)
        c.cannot_link.discard(key)
        if rec["label"] == "same":
            c.must_link.add(key)
        elif rec["label"] == "different":
            c.cannot_link.add(key)
    return c


def record_decision(
    path: Path | str, uid_a: str, uid_b: str, label: str, by: str = "human", note: str = ""
) -> None:
    if label not in ("same", "different"):
        raise ValueError("label must be 'same' or 'different'")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "uid_a": uid_a,
        "uid_b": uid_b,
        "label": label,
        "by": by,
        "note": note,
        "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
