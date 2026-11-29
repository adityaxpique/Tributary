"""Mapping accuracy against the ground truth.

- column -> field precision / recall (ignoring columns whose true target is `ignore`)
- transform correctness: for correctly-targeted columns, apply the predicted chain and the
  true chain to sample raw values; the transform is correct if outputs agree on >= 98%.
"""

from __future__ import annotations

from typing import Any

from tributary.mapping.transforms import try_chain
from tributary.models import GroundTruth, MappingFile, Table

SAMPLE = 300


def evaluate_mapping(
    mf: MappingFile, truth: GroundTruth, tables: list[Table], only_active: bool = False
) -> dict[str, Any]:
    """`only_active=True` scores the mapping as used (approved/edited only); otherwise the
    proposed targets are scored regardless of review status."""
    by_name = {t.qualified_name: t for t in tables}
    tp = fp = fn = 0
    rows = []
    transform_ok = transform_total = 0
    for key, ct in truth.column_truth.items():
        m = mf.get(key)
        pred = "ignore"
        if m is not None:
            if only_active:
                pred = m.target if m.is_active else "ignore"
            else:
                pred = m.target if m.status != "rejected" else "ignore"
        true = ct.target
        correct_target = pred == true
        if pred != "ignore" and correct_target:
            tp += 1
        elif pred != "ignore":
            fp += 1
        if true != "ignore" and not correct_target:
            fn += 1
        t_ok = None
        if correct_target and true != "ignore" and m is not None:
            src, table, column = key.split(":", 2)
            values = [v for v in by_name[f"{src}:{table}"].rows[column].tolist() if v is not None][
                :SAMPLE
            ]
            agree = sum(
                try_chain(v, m.transforms)[0] == try_chain(v, ct.transforms)[0] for v in values
            )
            t_ok = (agree / len(values) if values else 1.0) >= 0.98
            transform_total += 1
            transform_ok += t_ok
        rows.append(
            {
                "column": key,
                "predicted": pred,
                "true": true,
                "correct": correct_target,
                "confidence": m.confidence if m else 0.0,
                "status": m.status if m else "missing",
                "transforms": " | ".join(str(t) for t in m.transforms) if m else "",
                "true_transforms": " | ".join(str(t) for t in ct.transforms),
                "transform_correct": t_ok,
            }
        )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall
        else 0.0,
        "transform_accuracy": round(transform_ok / transform_total, 4) if transform_total else 0.0,
        "columns": len(truth.column_truth),
        "rows": rows,
    }
