"""Tiny inline-SVG chart helpers (no JS, no CDN). Hover tooltips use native <title>.

Colours follow a validated categorical order (slot 1 blue, slot 2 orange); text stays in
text inks, identity is carried by the mark plus a legend and a direct label.
"""

from __future__ import annotations

from html import escape

SERIES = ["#257de0", "#f47230"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
FONT = "font-family:system-ui,-apple-system,Segoe UI,sans-serif"


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".") if v < 10 else f"{v:,.0f}"


def line_chart(
    series: list[tuple[str, list[tuple[float, float]]]],
    x_label: str,
    y_label: str = "",
    width: int = 620,
    height: int = 300,
    marker_x: float | None = None,
    y_min: float = 0.0,
) -> str:
    left, right, top, bottom = 48, 90, 16, 40
    pw, ph = width - left - right, height - top - bottom
    xs = [x for _, pts in series for x, _ in pts]
    x0, x1 = min(xs), max(xs)

    def sx(x: float) -> float:
        return left + (x - x0) / (x1 - x0 or 1) * pw

    def sy(y: float) -> float:
        return top + (1 - (y - y_min) / (1 - y_min)) * ph

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(y_label or x_label)}" style="{FONT};max-width:{width}px">'
    ]
    for k in range(0, 6):
        y = y_min + k / 5 * (1 - y_min)
        parts.append(
            f'<line x1="{left}" x2="{left + pw}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{sy(y) + 4:.1f}" font-size="11" fill="{TEXT_2}" text-anchor="end">{y:.2f}</text>'
        )
    for x in sorted(set(xs))[::2]:
        parts.append(
            f'<text x="{sx(x):.1f}" y="{top + ph + 16}" font-size="11" fill="{TEXT_2}" text-anchor="middle">{_fmt(x)}</text>'
        )
    parts.append(
        f'<text x="{left + pw / 2}" y="{height - 4}" font-size="12" fill="{TEXT_2}" text-anchor="middle">{escape(x_label)}</text>'
    )
    if marker_x is not None:
        parts.append(
            f'<line x1="{sx(marker_x):.1f}" x2="{sx(marker_x):.1f}" y1="{top}" y2="{top + ph}" stroke="{TEXT_2}" stroke-dasharray="3 3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{sx(marker_x) + 4:.1f}" y="{top + ph - 6}" font-size="11" fill="{TEXT_2}">decision threshold {marker_x}</text>'
        )
    for k, (name, pts) in enumerate(series):
        colour = SERIES[k % len(SERIES)]
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts)
        )
        parts.append(
            f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>'
        )
        for x, y in pts:
            parts.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{colour}" stroke="#fff" stroke-width="2">'
                f"<title>{escape(name)} at threshold {_fmt(x)}: {y:.3f}</title></circle>"
            )
        lx, ly = pts[-1]
        parts.append(
            f'<text x="{sx(lx) + 8:.1f}" y="{sy(ly) + 4:.1f}" font-size="12" fill="{TEXT}">{escape(name)}</text>'
        )
    parts.append("</svg>")
    legend = "".join(
        f'<span class="legend-item"><span class="swatch" style="background:{SERIES[k % len(SERIES)]}"></span>{escape(n)}</span>'
        for k, (n, _) in enumerate(series)
    )
    return (
        f'<div class="legend">{legend}</div>' + "".join(parts)
        if len(series) > 1
        else "".join(parts)
    )


def column_chart(
    labels: list[str], values: list[float], x_label: str, width: int = 620, height: int = 260
) -> str:
    """Vertical bars (single series), value labels on top, baseline-anchored."""
    left, right, top, bottom = 48, 16, 20, 40
    pw, ph = width - left - right, height - top - bottom
    vmax = max(values) if values else 1
    n = max(len(values), 1)
    slot = pw / n
    bar = max(min(slot - 2, 48), 4)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(x_label)}" style="{FONT};max-width:{width}px">'
    ]
    parts.append(
        f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" stroke="{TEXT_2}" stroke-width="1"/>'
    )
    for i, (lab, v) in enumerate(zip(labels, values, strict=True)):
        h = v / vmax * ph if vmax else 0
        x = left + i * slot + (slot - bar) / 2
        y = top + ph - h
        parts.append(
            f'<path d="M{x:.1f},{top + ph} V{y + 4:.1f} Q{x:.1f},{y:.1f} {x + 4:.1f},{y:.1f} H{x + bar - 4:.1f} '
            f'Q{x + bar:.1f},{y:.1f} {x + bar:.1f},{y + 4:.1f} V{top + ph} Z" fill="{SERIES[0]}">'
            f"<title>{escape(lab)}: {_fmt(v)}</title></path>"
        )
        parts.append(
            f'<text x="{x + bar / 2:.1f}" y="{y - 4:.1f}" font-size="11" fill="{TEXT}" text-anchor="middle">{_fmt(v)}</text>'
        )
        parts.append(
            f'<text x="{x + bar / 2:.1f}" y="{top + ph + 16}" font-size="11" fill="{TEXT_2}" text-anchor="middle">{escape(lab)}</text>'
        )
    parts.append(
        f'<text x="{left + pw / 2}" y="{height - 4}" font-size="12" fill="{TEXT_2}" text-anchor="middle">{escape(x_label)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def bar_rows(
    labels: list[str],
    series: list[tuple[str, list[float]]],
    width: int = 620,
    domain: tuple[float, float] = (0.0, 1.0),
    value_fmt: str = "{:.3f}",
    left: int = 210,
) -> str:
    """Horizontal bars, one row per label, one bar per series (grouped), direct value labels."""
    right = 60
    bar_h, gap, group_gap = 12, 2, 12
    group_h = len(series) * (bar_h + gap) + group_gap
    height = len(labels) * group_h + 10
    pw = width - left - right
    lo, hi = domain

    def sx(v: float) -> float:
        return left + max(0.0, (v - lo) / (hi - lo or 1)) * pw

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" style="{FONT};max-width:{width}px">'
    ]
    for i, lab in enumerate(labels):
        gy = 6 + i * group_h
        parts.append(
            f'<text x="{left - 8}" y="{gy + len(series) * (bar_h + gap) / 2 + 4:.1f}" font-size="12" fill="{TEXT}" text-anchor="end">{escape(lab)}</text>'
        )
        for k, (name, vals) in enumerate(series):
            v = vals[i]
            y = gy + k * (bar_h + gap)
            w = max(sx(v) - left, 1)
            colour = SERIES[k % len(SERIES)]
            parts.append(
                f'<path d="M{left},{y} H{left + w - 4:.1f} Q{left + w:.1f},{y} {left + w:.1f},{y + 4} V{y + bar_h - 4} '
                f'Q{left + w:.1f},{y + bar_h} {left + w - 4:.1f},{y + bar_h} H{left} Z" fill="{colour}">'
                f"<title>{escape(lab)} — {escape(name)}: {value_fmt.format(v)}</title></path>"
            )
            parts.append(
                f'<text x="{left + w + 6:.1f}" y="{y + bar_h - 2}" font-size="11" fill="{TEXT}">{value_fmt.format(v)}</text>'
            )
    parts.append("</svg>")
    legend = "".join(
        f'<span class="legend-item"><span class="swatch" style="background:{SERIES[k % len(SERIES)]}"></span>{escape(n)}</span>'
        for k, (n, _) in enumerate(series)
    )
    return (f'<div class="legend">{legend}</div>' if len(series) > 1 else "") + "".join(parts)
