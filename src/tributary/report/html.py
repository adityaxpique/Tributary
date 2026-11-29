"""Render metrics.json into a single-file HTML report (Jinja2 + inline SVG)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from tributary.report import svg


def build_charts(m: dict[str, Any]) -> dict[str, str]:
    charts: dict[str, str] = {}
    sweep = m["matching"]["threshold_sweep"]
    charts["pr_curve"] = svg.line_chart(
        [
            ("precision", [(r["threshold"], r["precision"]) for r in sweep]),
            ("recall", [(r["threshold"], r["recall"]) for r in sweep]),
        ],
        x_label="match-probability threshold (candidate pairs)",
        y_label="precision and recall by threshold",
        marker_x=0.5,
        y_min=max(
            0.0, (min(min(r["precision"], r["recall"]) for r in sweep) - 0.05) // 0.05 * 0.05
        ),
    )
    sizes = m["matching"]["cluster_sizes"]
    charts["cluster_hist"] = svg.column_chart(
        list(sizes), [float(v) for v in sizes.values()], "records per cluster"
    )
    per_field = m["golden"]["per_field"]
    charts["golden_bars"] = svg.bar_rows(
        list(per_field),
        [
            ("lenient (normalised)", [v["lenient"] for v in per_field.values()]),
            ("strict (exact, case-insensitive)", [v["strict"] for v in per_field.values()]),
        ],
    )
    if m.get("ablations"):
        abl = m["ablations"]
        lo = max(0.0, min(a["f1"] for a in abl) - 0.05)
        charts["ablation_bars"] = svg.bar_rows(
            [a["variant"] for a in abl],
            [("pairwise F1", [a["f1"] for a in abl])],
            domain=(lo, 1.0),
            left=330,
            width=720,
        )
    return charts


def render_report(metrics: dict[str, Any], out_path: Path | str) -> Path:
    env = Environment(
        loader=PackageLoader("tributary", "report/templates"),
        autoescape=select_autoescape(["html", "j2"]),
    )
    env.filters["pct"] = lambda v: "—" if v is None else f"{v * 100:.1f}%"
    env.filters["pct2"] = lambda v: "—" if v is None else f"{v * 100:.2f}%"
    env.filters["num"] = lambda v: (
        "—" if v is None else (f"{v:,}" if isinstance(v, int) else f"{v:.3f}")
    )
    template = env.get_template("report.html.j2")
    html = template.render(
        m=metrics,
        charts=build_charts(metrics),
        generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    path = Path(out_path)
    path.write_text(html, encoding="utf-8")
    return path


def render_from_dir(out_dir: Path | str) -> Path:
    out = Path(out_dir)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    return render_report(metrics, out / "report.html")
