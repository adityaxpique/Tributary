"""Entity-resolution metrics: pairwise P/R/F1, B-cubed P/R, blocking recall."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable


def _pairs_in(sizes: Iterable[int]) -> int:
    return sum(n * (n - 1) // 2 for n in sizes)


def pairwise_metrics(clusters: dict[str, str], truth: dict[str, str]) -> dict[str, float]:
    """clusters / truth: uid -> cluster id / true entity id (only uids in both are scored)."""
    uids = [u for u in clusters if u in truth]
    joint = Counter((clusters[u], truth[u]) for u in uids)
    pred = Counter(clusters[u] for u in uids)
    true = Counter(truth[u] for u in uids)
    tp = _pairs_in(joint.values())
    pred_pairs = _pairs_in(pred.values())
    true_pairs = _pairs_in(true.values())
    p = tp / pred_pairs if pred_pairs else 1.0
    r = tp / true_pairs if true_pairs else 1.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "true_pairs": true_pairs,
        "predicted_pairs": pred_pairs,
        "true_positive_pairs": tp,
    }


def bcubed(clusters: dict[str, str], truth: dict[str, str]) -> dict[str, float]:
    uids = [u for u in clusters if u in truth]
    if not uids:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    joint = Counter((clusters[u], truth[u]) for u in uids)
    pred = Counter(clusters[u] for u in uids)
    true = Counter(truth[u] for u in uids)
    p = sum(joint[(clusters[u], truth[u])] / pred[clusters[u]] for u in uids) / len(uids)
    r = sum(joint[(clusters[u], truth[u])] / true[truth[u]] for u in uids) / len(uids)
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
    }


def true_pairs(truth: dict[str, str], uids: Iterable[str]) -> set[frozenset[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for u in uids:
        if u in truth:
            groups[truth[u]].append(u)
    out = set()
    for members in groups.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                out.add(frozenset((a, b)))
    return out


def blocking_recall(
    candidates: Iterable[tuple[str, str]], truth: dict[str, str], uids: Iterable[str]
) -> dict[str, float]:
    tp_set = true_pairs(truth, uids)
    cand = {frozenset(p) for p in candidates}
    found = len(tp_set & cand)
    return {
        "pairs_completeness": round(found / len(tp_set), 4) if tp_set else 1.0,
        "true_pairs": len(tp_set),
        "true_pairs_in_candidates": found,
        "pairs_quality": round(found / len(cand), 4) if cand else 0.0,
    }


def pair_decision_metrics(
    decisions: list[tuple[str, str, bool]], truth: dict[str, str]
) -> dict[str, float]:
    """Precision/recall of match *decisions* on scored candidate pairs (before clustering)."""
    tp = fp = fn = 0
    for a, b, is_match in decisions:
        same = a in truth and b in truth and truth[a] == truth[b]
        tp += is_match and same
        fp += is_match and not same
        fn += (not is_match) and same
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
    }
