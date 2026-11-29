"""Stable public matching API (used by Bidwise). See README "Library API".

Compatibility promise: names and signatures here only change additively. Internals
(`tributary.resolve.*`) may change freely underneath.
"""

from __future__ import annotations

import random
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from tributary.resolve.blocking import DEFAULT_RULES, candidate_pairs
from tributary.resolve.compare import (
    COMPARATORS,
    LEVEL_THRESHOLDS,
    Prepared,
    compare,
    normalise_for,
    to_level,
)
from tributary.resolve.constraints import Constraints
from tributary.resolve.engine import Record, Resolver, ResolveSettings
from tributary.resolve.fellegi_sunter import FellegiSunter
from tributary.resolve.supervised import LogisticRegression, design_matrix

MIN_PAIRS_FOR_EM = 200
MIN_LABELS_FOR_LR = 10
Decision = Literal["match", "possible", "no_match"]


class FieldRule(BaseModel):
    """Compare `query` column (query table) with `reference` column (reference table)."""

    query: str
    reference: str | None = None  # defaults to the query column name
    comparator: str = "jaro_winkler"  # name | org_name | token_set | jaro_winkler | exact | email | phone | postcode | address | date | numeric
    weight: float = 1.0  # used by method="weighted"
    optional: bool = False  # optional: a missing value is ignored instead of counting as a mismatch

    @property
    def ref_column(self) -> str:
        return self.reference or self.query


class MatchConfig(BaseModel):
    fields: list[FieldRule]
    blocking: list[str] = Field(default_factory=list)  # empty = all applicable default rules
    method: Literal["fellegi_sunter", "weighted", "lr"] = "fellegi_sunter"
    upper: float = 0.85  # score >= upper  -> "match"
    lower: float = 0.55  # score >= lower  -> "possible"
    top_k: int = 3
    region: str = "IE"
    max_block: int = 1000


class MatchCandidate(BaseModel):
    reference_id: Any
    score: float


class MatchResult(BaseModel):
    query_id: Any
    reference_id: Any | None
    score: float
    decision: Decision
    candidates: list[MatchCandidate] = Field(default_factory=list)
    features: dict[str, float | None] = Field(default_factory=dict)
    explanation: str = ""


# ---------------------------------------------------------------- helpers


def _validate(config: MatchConfig) -> dict[str, str]:
    comps = {}
    for i, rule in enumerate(config.fields):
        if rule.comparator not in COMPARATORS:
            raise ValueError(
                f"unknown comparator {rule.comparator!r}; choose from {sorted(COMPARATORS)}"
            )
        comps[f"f{i}"] = rule.comparator
    return comps


def _prepare(
    df: pd.DataFrame, ids: list[Any], columns: list[str], comps: dict[str, str], region: str
) -> list[Prepared]:
    out = []
    for rid, (_, row) in zip(ids, df.iterrows(), strict=True):
        raw, values = {}, {}
        for (key, comp), col in zip(comps.items(), columns, strict=True):
            v = row.get(col)
            v = None if v is None or (isinstance(v, float) and np.isnan(v)) else v
            raw[key] = v
            values[key] = normalise_for(comp, v, region)
        out.append(Prepared(uid=str(rid), source_id="", values=values, raw=raw))
    return out


def _features(
    a: Prepared, b: Prepared, comps: dict[str, str], rules: list[FieldRule]
) -> dict[str, float | None]:
    feats = {}
    for (key, comp), rule in zip(comps.items(), rules, strict=True):
        sim = compare(comp, a.values.get(key), b.values.get(key))
        if sim is None and not rule.optional:
            sim = 0.0  # a required field missing on either side counts as disagreement
        feats[key] = sim
    return feats


def _weighted(
    feats: dict[str, float | None], rules: list[FieldRule], comps: dict[str, str]
) -> float:
    num = den = 0.0
    for (key, _), rule in zip(comps.items(), rules, strict=True):
        v = feats.get(key)
        if v is None:
            continue
        num += rule.weight * v
        den += rule.weight
    return num / den if den else 0.0


def _levels(rows: list[dict[str, float | None]], comps: dict[str, str]) -> np.ndarray:
    return np.array(
        [[to_level(c, r.get(k)) for k, c in comps.items()] for r in rows], dtype=int
    ).reshape(len(rows), len(comps))


def _named(feats: dict[str, float | None], rules: list[FieldRule]) -> dict[str, float | None]:
    return {rule.query: feats.get(f"f{i}") for i, rule in enumerate(rules)}


def _blocking_rules(config: MatchConfig, comps: dict[str, str]) -> list[str]:
    if config.blocking:
        return config.blocking
    kinds = set(comps.values())
    rules = [
        r
        for r in DEFAULT_RULES
        if r.split("_")[0] in {"name", "org", "email", "phone", "postcode", "address", "sorted"}
    ]
    rules = [
        r
        for r in rules
        if (r.startswith("org") and "org_name" in kinds)
        or (r.startswith("name") and "name" in kinds)
        or (r.startswith("email") and "email" in kinds)
        or (r == "phone" and "phone" in kinds)
        or (r == "postcode" and "postcode" in kinds)
        or (r == "address" and "address" in kinds)
        or r == "sorted_neighbourhood"
    ]
    rules += [f"exact:{k}" for k, c in comps.items() if c in ("exact", "jaro_winkler", "token_set")]
    return rules


# ---------------------------------------------------------------- public functions


def match_to_reference(
    query_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    config: MatchConfig,
    query_id: str | None = None,
    reference_id: str | None = None,
    labels: list[tuple[Any, Any, bool]] | None = None,
) -> list[MatchResult]:
    """Match every query row to its best reference row (two-source linkage).

    Returns one MatchResult per query row, in query order. `decision` is "match" when the
    score >= config.upper, "possible" when >= config.lower, else "no_match" (and then
    `reference_id` is None). `labels` (query_id, reference_id, is_match) enable method="lr".
    """
    comps = _validate(config)
    rules = config.fields
    q_ids = query_df[query_id].tolist() if query_id else query_df.index.tolist()
    r_ids = reference_df[reference_id].tolist() if reference_id else reference_df.index.tolist()
    left = _prepare(query_df, q_ids, [r.query for r in rules], comps, config.region)
    right = _prepare(reference_df, r_ids, [r.ref_column for r in rules], comps, config.region)

    if len(left) * len(right) <= 20_000:
        pairs = {(i, j) for i in range(len(left)) for j in range(len(right))}  # small: compare all
    else:
        pairs, _ = candidate_pairs(
            left, comps, _blocking_rules(config, comps), right=right, max_block=config.max_block
        )
    pair_list = sorted(pairs)
    feats = [_features(left[i], right[j], comps, rules) for i, j in pair_list]

    method, note = config.method, ""
    if method == "lr":
        lab = labels or []
        if len(lab) >= MIN_LABELS_FOR_LR and len({y for *_, y in lab}) == 2:
            qi = {str(q): i for i, q in enumerate(q_ids)}
            ri = {str(r): j for j, r in enumerate(r_ids)}
            lab_rows = [
                (_features(left[qi[str(q)]], right[ri[str(r)]], comps, rules), y)
                for q, r, y in lab
                if str(q) in qi and str(r) in ri
            ]
            lr = LogisticRegression().fit(
                design_matrix([f for f, _ in lab_rows], comps),
                np.array([float(y) for _, y in lab_rows]),
            )
            scores = lr.predict_proba(design_matrix(feats, comps)) if feats else np.zeros(0)
        else:
            method, note = (
                "weighted",
                f"lr needs >= {MIN_LABELS_FOR_LR} labels of both classes; used weighted",
            )
    if method == "fellegi_sunter":
        if len(pair_list) >= MIN_PAIRS_FOR_EM:
            rng = random.Random(7)
            rand = [
                (rng.randrange(len(left)), rng.randrange(len(right)))
                for _ in range(min(20_000, 20 * len(left) * len(right)))
            ]
            rand_levels = _levels(
                [_features(left[i], right[j], comps, rules) for i, j in rand], comps
            )
            fs = FellegiSunter(
                fields=list(comps),
                n_levels={
                    k: len(LEVEL_THRESHOLDS.get(c, [0.95, 0.8])) + 1 for k, c in comps.items()
                },
            )
            fs.estimate_u(rand_levels)
            fs.fit(_levels(feats, comps), rand_levels)
            scores = fs.predict_proba(_levels(feats, comps)) if feats else np.zeros(0)
        else:
            method, note = (
                "weighted",
                f"too few candidate pairs for EM (< {MIN_PAIRS_FOR_EM}); used weighted",
            )
    if method == "weighted":
        scores = np.array([_weighted(f, rules, comps) for f in feats])

    by_query: dict[int, list[tuple[float, int, dict[str, float | None]]]] = {}
    for (i, j), f, s in zip(pair_list, feats, scores, strict=True):
        by_query.setdefault(i, []).append((float(s), j, f))
    results = []
    for i, qid in enumerate(q_ids):
        ranked = sorted(by_query.get(i, []), key=lambda t: -t[0])
        if not ranked:
            results.append(
                MatchResult(
                    query_id=qid,
                    reference_id=None,
                    score=0.0,
                    decision="no_match",
                    explanation="no candidate reference rows shared a blocking key",
                )
            )
            continue
        best_score, best_j, best_f = ranked[0]
        decision: Decision = (
            "match"
            if best_score >= config.upper
            else ("possible" if best_score >= config.lower else "no_match")
        )
        sims = ", ".join(
            f"{r.query}~{r.ref_column}={best_f.get(f'f{k}'):.2f}"
            if best_f.get(f"f{k}") is not None
            else f"{r.query}: missing"
            for k, r in enumerate(rules)
        )
        runner_up = f"; runner-up {ranked[1][0]:.3f}" if len(ranked) > 1 else ""
        explanation = f"{method}: score {best_score:.3f} -> {decision} (upper {config.upper}, lower {config.lower}){runner_up}. {sims}"
        if note:
            explanation += f" [{note}]"
        results.append(
            MatchResult(
                query_id=qid,
                reference_id=r_ids[best_j] if decision != "no_match" else None,
                score=round(best_score, 4),
                decision=decision,
                candidates=[
                    MatchCandidate(reference_id=r_ids[j], score=round(s, 4))
                    for s, j, _ in ranked[: config.top_k]
                ],
                features=_named(best_f, rules),
                explanation=explanation,
            )
        )
    return results


def resolve_dataframe(
    df: pd.DataFrame,
    config: MatchConfig,
    id_column: str | None = None,
    labels: list[tuple[Any, Any, bool]] | None = None,
) -> pd.DataFrame:
    """Deduplicate one table. Returns a copy of `df` with `cluster_id` and `cluster_size`.

    Uses FieldRule.query as the column name. Pairs scoring >= config.upper are linked;
    clusters are connected components with low-cohesion chains split.
    """
    comps = _validate(config)
    ids = df[id_column].tolist() if id_column else df.index.tolist()
    records = [
        Record(
            uid=str(rid),
            source_id="",
            fields={f"f{k}": row.get(rule.query) for k, rule in enumerate(config.fields)},
        )
        for rid, (_, row) in zip(ids, df.iterrows(), strict=True)
    ]
    method = (
        config.method if config.method != "fellegi_sunter" or len(records) >= 30 else "weighted"
    )
    settings = ResolveSettings(
        comparators=comps,
        blocking_rules=_blocking_rules(config, comps),
        method=method,
        weights={f"f{k}": r.weight for k, r in enumerate(config.fields)},
        upper=config.upper,
        lower=config.lower,
        threshold=config.upper,
        min_labels_for_lr=MIN_LABELS_FOR_LR,
        max_block=config.max_block,
        region=config.region,
    )
    constraints = Constraints()
    for a, b, same in labels or []:
        (constraints.must_link if same else constraints.cannot_link).add(
            frozenset((str(a), str(b)))
        )
    out = Resolver(settings).run(records, constraints=constraints)
    cluster_of = out.cluster_of()
    sizes = {c.cluster_id: len(c.member_uids) for c in out.clusters}
    result = df.copy()
    result["cluster_id"] = [cluster_of[str(i)] for i in ids]
    result["cluster_size"] = [sizes[cluster_of[str(i)]] for i in ids]
    return result


def explain_match(result: MatchResult) -> str:
    """Human-readable explanation of a MatchResult."""
    lines = [
        f"query {result.query_id!r} -> {result.reference_id!r}: {result.decision} (score {result.score:.3f})"
    ]
    for name, sim in result.features.items():
        lines.append(f"  {name:<20} {'missing' if sim is None else f'{sim:.2f}'}")
    if result.candidates:
        lines.append(
            "  candidates: "
            + ", ".join(f"{c.reference_id!r} ({c.score:.3f})" for c in result.candidates)
        )
    lines.append(f"  {result.explanation}")
    return "\n".join(lines)
