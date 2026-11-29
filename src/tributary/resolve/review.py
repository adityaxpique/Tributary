"""Rich TUI for uncertain pairs (active learning: most uncertain first).

Keys: [y] same  [n] different  [s] skip  [q] quit. Every answer is appended to
decisions.jsonl and becomes a must-link / cannot-link constraint (and a training label
for the supervised model) on the next `trib resolve`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rich.console import Console
from rich.table import Table as RichTable

from tributary.models import PairDecision, StagedRecord
from tributary.resolve.constraints import Constraints, record_decision

InputFn = Callable[[str], str]


def review_queue(pairs: list[PairDecision], constraints: Constraints) -> list[PairDecision]:
    todo = [
        d
        for d in pairs
        if d.band == "uncertain"
        and d.method != "human"
        and constraints.label(d.uid_a, d.uid_b) is None
    ]
    return sorted(todo, key=lambda d: abs(d.score - 0.5))


def _colour(sim: float | None) -> str:
    if sim is None:
        return "dim"
    return "green" if sim >= 0.9 else ("yellow" if sim >= 0.7 else "red")


def render_pair(console: Console, d: PairDecision, a: StagedRecord, b: StagedRecord) -> None:
    t = RichTable(
        title=f"score {d.score:.3f} ({d.method})  {d.explanation[:110]}", title_justify="left"
    )
    t.add_column("field")
    t.add_column(a.record_uid, overflow="fold")
    t.add_column(b.record_uid, overflow="fold")
    t.add_column("sim")
    fields = [f for f in a.fields if f in b.fields]
    for f in fields:
        sim = d.features.get(f)
        style = _colour(sim)
        t.add_row(
            f,
            str(a.fields.get(f) or "—"),
            str(b.fields.get(f) or "—"),
            f"[{style}]{'—' if sim is None else f'{sim:.2f}'}[/{style}]",
        )
    console.print(t)


def review_pairs(
    pairs: list[PairDecision],
    records: dict[str, StagedRecord],
    decisions_path: Path | str,
    constraints: Constraints,
    console: Console | None = None,
    ask: InputFn | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    console = console or Console()
    ask = ask or (lambda prompt: console.input(prompt))
    stats = {"same": 0, "different": 0, "skipped": 0}
    queue = review_queue(pairs, constraints)
    console.print(f"{len(queue)} uncertain pairs to review (most uncertain first)")
    for n, d in enumerate(queue):
        if limit is not None and n >= limit:
            break
        a, b = records.get(d.uid_a), records.get(d.uid_b)
        if a is None or b is None:
            continue
        render_pair(console, d, a, b)
        while True:
            key = ask("same entity? [y]es [n]o [s]kip [q]uit > ").strip().lower()
            if key in ("y", "n", "s", "q"):
                break
        if key == "q":
            break
        if key == "s":
            stats["skipped"] += 1
            continue
        label = "same" if key == "y" else "different"
        record_decision(decisions_path, d.uid_a, d.uid_b, label)
        stats[label] += 1
    return stats
