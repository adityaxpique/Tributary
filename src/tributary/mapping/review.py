"""Rich terminal UI for reviewing proposed column mappings.

Keys: [a]pprove  [1-3] pick that candidate  [i]gnore  [e]dit transforms  [s]kip  [q]uit
Decisions are written back to mapping.yaml with `decided_by: human`, so they survive
re-runs of `trib map`.
"""

from __future__ import annotations

from collections.abc import Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table as RichTable

from tributary.mapping.candidates import infer_transforms
from tributary.mapping.transforms import parse_chain, try_chain
from tributary.models import CanonicalModel, ColumnMapping, MappingFile, Profiles, Table

InputFn = Callable[[str], str]


def preview(values: list[str | None], m: ColumnMapping, n: int = 5) -> list[tuple[str, str]]:
    sample = [v for v in values if v is not None][:n]
    out = []
    for v in sample:
        result, err = try_chain(v, m.transforms)
        out.append((repr(v), f"ERROR: {err}" if err else repr(result)))
    return out


def render(
    console: Console, m: ColumnMapping, tables: dict[str, Table], profiles: Profiles
) -> None:
    prof = profiles.column(m.source_id, m.table, m.column)
    head = f"[bold]{m.key}[/bold]  →  [cyan]{m.target}[/cyan]  (confidence {m.confidence:.2f})"
    if prof:
        head += (
            f"\ntype={prof.inferred_type}  null={prof.null_rate:.0%}  unique={prof.unique_rate:.0%}"
            f"\npatterns: {', '.join(f'{k} {v:.0%}' for k, v in list(prof.patterns.items())[:6])}"
            f"\nnotes: {'; '.join(prof.notes) or '-'}"
        )
    if m.justification:
        head += f"\nsuggestion: {m.justification}"
    console.print(Panel(head, title="column"))
    cands = RichTable(title="candidates", title_justify="left")
    for col in ("#", "target", "confidence"):
        cands.add_column(col)
    for i, (target, score) in enumerate(m.alternatives[:3], 1):
        cands.add_row(str(i), target, f"{score:.2f}")
    console.print(cands)
    ev = ", ".join(f"{k}={v:.2f}" for k, v in m.evidence.items())
    console.print(f"evidence: {ev}")
    console.print("transforms: " + (" | ".join(str(t) for t in m.transforms) or "(none)"))
    table = tables.get(f"{m.source_id}:{m.table}")
    if table is not None:
        pv = RichTable(title="preview (before → after)", title_justify="left")
        pv.add_column("before")
        pv.add_column("after")
        for before, after in preview(table.rows[m.column].tolist(), m):
            pv.add_row(before, after)
        console.print(pv)


def review_mappings(
    mf: MappingFile,
    tables: list[Table],
    profiles: Profiles,
    model: CanonicalModel,
    console: Console | None = None,
    ask: InputFn | None = None,
    include_decided: bool = False,
    region: str = "IE",
) -> dict[str, int]:
    console = console or Console()
    ask = ask or (lambda prompt: console.input(prompt))
    by_name = {t.qualified_name: t for t in tables}
    queue = [m for m in mf.mappings if include_decided or m.status == "proposed"]
    queue.sort(key=lambda m: m.confidence)
    stats = {"approved": 0, "edited": 0, "rejected": 0, "skipped": 0}
    for m in queue:
        while True:
            render(console, m, by_name, profiles)
            key = (
                ask("[a]pprove [1-3] pick [i]gnore [e]dit transforms [s]kip [q]uit > ")
                .strip()
                .lower()
            )
            if key == "q":
                return stats
            if key == "s":
                stats["skipped"] += 1
                break
            if key == "a":
                if m.status != "edited":
                    m.status = "approved"
                    stats["approved"] += 1
                m.decided_by = "human"
                break
            if key == "i":
                m.target, m.transforms = "ignore", []
                m.status, m.decided_by = "rejected", "human"
                stats["rejected"] += 1
                break
            if key in ("1", "2", "3") and int(key) <= len(m.alternatives):
                target = m.alternatives[int(key) - 1][0]
                prof = profiles.column(m.source_id, m.table, m.column)
                m.target = target
                if prof is not None:
                    m.transforms = infer_transforms(prof, model.field_def(target), region)
                m.status, m.decided_by = "edited", "human"
                stats["edited"] += 1
                console.print(f"[green]now mapped to {target}; review the preview[/green]")
                continue
            if key == "e":
                text = ask("transform chain, e.g. strip_currency(symbol='€') | to_float > ")
                try:
                    m.transforms = parse_chain(text)
                except (ValueError, SyntaxError) as exc:
                    console.print(f"[red]{exc}[/red]")
                    continue
                m.status, m.decided_by = "edited", "human"
                stats["edited"] += 1
                continue
            console.print("[yellow]unknown key[/yellow]")
    return stats
