"""The resolver: block -> compare -> score -> band -> (adjudicate) -> constrain -> cluster.

Generic over records `{uid, source_id, fields}` so the same engine powers the pipeline
(`trib resolve`) and the public library API (`resolve_dataframe`, `match_to_reference`).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from tributary.models import Cluster, PairDecision
from tributary.resolve.blocking import DEFAULT_RULES, BlockingStats, candidate_pairs
from tributary.resolve.cluster import cluster_records
from tributary.resolve.compare import Prepared, features, prepare, to_level
from tributary.resolve.constraints import Constraints
from tributary.resolve.fellegi_sunter import FellegiSunter
from tributary.resolve.supervised import LogisticRegression, design_matrix


class Adjudicator(Protocol):
    calls: int

    def decide(
        self, a: Prepared, b: Prepared, feats: dict[str, float | None]
    ) -> tuple[bool, float, str] | None: ...


@dataclass
class ResolveSettings:
    comparators: dict[str, str]
    blocking_rules: list[str] = field(default_factory=lambda: list(DEFAULT_RULES))
    method: str = "fellegi_sunter"  # fellegi_sunter | lr | weighted
    weights: dict[str, float] = field(default_factory=dict)  # for "weighted"
    upper: float = 0.9
    lower: float = 0.2
    threshold: float = 0.5  # decision threshold for unadjudicated uncertain pairs
    cohesion_threshold: float = 0.5
    max_llm_calls: int = 200
    min_labels_for_lr: int = 50
    random_pairs: int = 30000
    max_block: int = 300
    seed: int = 7
    region: str = "IE"


@dataclass
class Record:
    uid: str
    source_id: str
    fields: dict[str, Any]


@dataclass
class ResolveOutput:
    uids: list[str]
    prepared: list[Prepared]
    pairs: list[PairDecision]
    clusters: list[Cluster]
    candidate_pairs: list[tuple[str, str]]
    blocking: BlockingStats
    stats: dict[str, Any]
    fs: FellegiSunter | None = None
    lr: LogisticRegression | None = None
    scorer: Callable[[int, int], float] | None = None

    def cluster_of(self) -> dict[str, str]:
        return {u: c.cluster_id for c in self.clusters for u in c.member_uids}


class Resolver:
    def __init__(self, settings: ResolveSettings) -> None:
        self.s = settings
        self.fields = list(settings.comparators)

    # ------------------------------------------------------------- helpers
    def _feature_rows(
        self,
        prepared: list[Prepared],
        pairs: list[tuple[int, int]],
        right: list[Prepared] | None = None,
    ) -> list[dict[str, float | None]]:
        other = right if right is not None else prepared
        return [features(prepared[i], other[j], self.s.comparators) for i, j in pairs]

    def _levels(self, feats: list[dict[str, float | None]]) -> np.ndarray:
        if not feats:
            return np.zeros((0, len(self.fields)), dtype=int)
        return np.array(
            [[to_level(self.s.comparators[f], row[f]) for f in self.fields] for row in feats],
            dtype=int,
        )

    def _random_pairs(self, n_left: int, n_right: int | None) -> list[tuple[int, int]]:
        rng = random.Random(self.s.seed)
        out = []
        if n_left < 2 and not n_right:
            return out
        for _ in range(self.s.random_pairs):
            if n_right:
                out.append((rng.randrange(n_left), rng.randrange(n_right)))
            else:
                a, b = rng.randrange(n_left), rng.randrange(n_left)
                if a != b:
                    out.append((a, b))
        return out

    def _weighted(self, feats: list[dict[str, float | None]]) -> np.ndarray:
        out = []
        for row in feats:
            num = den = 0.0
            for f, v in row.items():
                if v is None:
                    continue
                w = self.s.weights.get(f, 1.0)
                num += w * v
                den += w
            out.append(num / den if den else 0.0)
        return np.array(out)

    def fit_scorer(
        self,
        prepared: list[Prepared],
        feats: list[dict[str, float | None]],
        right: list[Prepared] | None = None,
        labels: list[tuple[int, int, bool]] | None = None,
    ) -> tuple[
        Callable[[list[dict[str, float | None]]], np.ndarray],
        FellegiSunter | None,
        LogisticRegression | None,
        str,
    ]:
        """Fit the configured scorer; returns (score_fn over feature rows, fs, lr, method used)."""
        method = self.s.method
        fs = lr = None
        labels = labels or []
        if method == "weighted":
            return self._weighted, None, None, "weighted"
        # Fellegi-Sunter is always fitted: it is the default and the LR's fallback.
        rand = self._random_pairs(len(prepared), len(right) if right is not None else None)
        rand_levels = self._levels(self._feature_rows(prepared, rand, right))
        fs = FellegiSunter(fields=self.fields, n_levels={f: self._n_levels(f) for f in self.fields})
        fs.estimate_u(rand_levels)
        fs.fit(self._levels(feats), rand_levels)
        if (
            method in ("lr", "auto")
            and len(labels) >= self.s.min_labels_for_lr
            and len({y for *_, y in labels}) == 2
        ):
            lab_feats = self._feature_rows(prepared, [(i, j) for i, j, _ in labels], right)
            X = design_matrix(lab_feats, self.s.comparators)
            y = np.array([1.0 if lab else 0.0 for *_, lab in labels])
            lr = LogisticRegression().fit(X, y)
            return (
                (lambda rows: lr.predict_proba(design_matrix(rows, self.s.comparators))),
                fs,
                lr,
                "lr",
            )
        return (lambda rows: fs.predict_proba(self._levels(rows))), fs, None, "fs"

    def _n_levels(self, f: str) -> int:
        from tributary.resolve.compare import LEVEL_THRESHOLDS

        return len(LEVEL_THRESHOLDS.get(self.s.comparators[f], [0.95, 0.8])) + 1

    def _explain(self, row: dict[str, float | None], fs: FellegiSunter | None, method: str) -> str:
        if fs is not None and method == "fs":
            bits = fs.explain(self._levels([row])[0])
            parts = [
                f"{f} {'+' if b >= 0 else ''}{b:.1f}"
                for f, b in sorted(bits.items(), key=lambda kv: -abs(kv[1]))
            ]
            return "match weight (bits): " + ", ".join(parts)
        parts = [f"{f}={v:.2f}" for f, v in row.items() if v is not None]
        return f"{method} on similarities: " + ", ".join(parts)

    # ------------------------------------------------------------- main
    def run(
        self,
        records: list[Record],
        constraints: Constraints | None = None,
        adjudicator: Adjudicator | None = None,
        entity: str = "entity",
    ) -> ResolveOutput:
        s = self.s
        constraints = constraints or Constraints()
        prepared = [prepare(r.uid, r.source_id, r.fields, s.comparators, s.region) for r in records]
        uids = [p.uid for p in prepared]
        index = {u: i for i, u in enumerate(uids)}
        pair_set, bstats = candidate_pairs(
            prepared, s.comparators, s.blocking_rules, max_block=s.max_block
        )
        pairs = sorted(pair_set)
        feats = self._feature_rows(prepared, pairs)

        labels = [
            (index[a], index[b], y)
            for a, b, y in constraints.labelled_pairs()
            if a in index and b in index
        ]
        score_fn, fs, lr, method = self.fit_scorer(prepared, feats, labels=labels)
        probs = score_fn(feats) if feats else np.zeros(0)

        decisions: dict[tuple[int, int], PairDecision] = {}
        final: dict[tuple[int, int], float] = {}
        for (i, j), row, p in zip(pairs, feats, probs, strict=True):
            p = float(p)
            band = "match" if p >= s.upper else ("non_match" if p <= s.lower else "uncertain")
            decisions[(i, j)] = PairDecision(
                uid_a=uids[i],
                uid_b=uids[j],
                features={k: v for k, v in row.items() if v is not None},
                score=round(p, 4),
                band=band,
                method=method,  # type: ignore[arg-type]
                explanation=self._explain(row, fs, method) if p >= 0.05 else "",
            )
            final[(i, j)] = p

        # LLM / Fake adjudication of the uncertain band, most uncertain first
        llm_calls = 0
        if adjudicator is not None:
            if hasattr(adjudicator, "fit_context"):
                adjudicator.fit_context(prepared, s.comparators)
            uncertain = sorted(
                (k for k, d in decisions.items() if d.band == "uncertain"),
                key=lambda k: abs(final[k] - 0.5),
            )
            for k in uncertain:
                if llm_calls >= s.max_llm_calls:
                    break
                result = adjudicator.decide(prepared[k[0]], prepared[k[1]], decisions[k].features)
                llm_calls += 1
                if result is None:
                    continue
                same, conf, reason = result
                d = decisions[k]
                d.method, d.explanation = (
                    "llm",
                    f"adjudicated ({conf:.2f}): {reason} | {d.explanation}",
                )
                final[k] = 0.5 + 0.5 * conf if same else 0.5 - 0.5 * conf

        # human constraints override everything
        human = 0
        for a, b, y in constraints.labelled_pairs():
            if a not in index or b not in index:
                continue
            i, j = sorted((index[a], index[b]))
            human += 1
            d = decisions.get((i, j))
            if d is None:
                d = PairDecision(
                    uid_a=uids[i], uid_b=uids[j], features={}, score=0.0, band="uncertain"
                )
                decisions[(i, j)] = d
            d.method, d.explanation = "human", f"human: {'same' if y else 'different'}"
            final[(i, j)] = 1.0 if y else 0.0

        sim_cache: dict[tuple[int, int], float] = dict(final)

        def sim(i: int, j: int) -> float:
            key = (i, j) if i < j else (j, i)
            if key not in sim_cache:
                lab = constraints.label(uids[key[0]], uids[key[1]])
                if lab is not None:
                    sim_cache[key] = 1.0 if lab else 0.0
                else:
                    row = features(prepared[key[0]], prepared[key[1]], s.comparators)
                    sim_cache[key] = float(score_fn([row])[0])
            return sim_cache[key]

        edges = [k for k, p in final.items() if p >= s.threshold]
        must = {
            frozenset((index[a], index[b]))
            for a, b, y in constraints.labelled_pairs()
            if y and a in index and b in index
        }
        cannot = {
            frozenset((index[a], index[b]))
            for a, b, y in constraints.labelled_pairs()
            if not y and a in index and b in index
        }
        clustered = cluster_records(
            len(prepared), edges, sim, s.cohesion_threshold, s.threshold, must, cannot
        )
        clusters = []
        split = 0
        for n, (members, coh, was_split) in enumerate(
            sorted(clustered, key=lambda c: uids[c[0][0]]), 1
        ):
            split += was_split
            clusters.append(
                Cluster(
                    cluster_id=f"{entity}-{n:06d}",
                    entity=entity,
                    member_uids=[uids[m] for m in members],
                    cohesion=round(coh, 4),
                )
            )
        bands = {"match": 0, "uncertain": 0, "non_match": 0}
        for d in decisions.values():
            bands[d.band] += 1
        stats = {
            "records": len(prepared),
            "method": method,
            "candidate_pairs": len(pairs),
            "bands": bands,
            "llm_calls": llm_calls,
            "human_decisions": human,
            "labels_available": len(labels),
            "clusters": len(clusters),
            "multi_record_clusters": sum(len(c.member_uids) > 1 for c in clusters),
            "clusters_from_split": split,
            "blocking": bstats.to_dict(),
        }
        if fs is not None:
            stats["fellegi_sunter"] = fs.summary()
        return ResolveOutput(
            uids=uids,
            prepared=prepared,
            pairs=list(decisions.values()),
            clusters=clusters,
            candidate_pairs=[(uids[i], uids[j]) for i, j in pairs],
            blocking=bstats,
            stats=stats,
            fs=fs,
            lr=lr,
            scorer=sim,
        )
