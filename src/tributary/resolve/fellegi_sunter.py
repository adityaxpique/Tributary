"""Unsupervised Fellegi–Sunter record linkage with EM.

Each compared field is discretised into agreement levels (see compare.LEVEL_THRESHOLDS).
For each field f and level l:
    m[f][l] = P(level l | records match)
    u[f][l] = P(level l | records do not match)
u is initialised from *random* record pairs (almost all non-matches); then m, u and the
match prior lambda are re-estimated by EM on the candidate pairs (blocked non-matches
agree on names far more often than random pairs, so u must be learned on the pairs
actually scored). A pair's match weight is
    log2(lambda / (1 - lambda)) + sum_f log2(m[f][l_f] / u[f][l_f])
(missing fields contribute 0) and its match probability is the logistic of that weight
in base 2. Per-field weights make every score explainable ("email agreed: +9.1 bits").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAX_BITS = 14.0


@dataclass
class FellegiSunter:
    fields: list[str]
    n_levels: dict[str, int]
    lam: float = 0.1
    m: dict[str, np.ndarray] = field(default_factory=dict)
    u: dict[str, np.ndarray] = field(default_factory=dict)
    iterations: int = 0
    converged: bool = False
    history: list[float] = field(default_factory=list)

    # ------------------------------------------------------------- estimation
    def estimate_u(self, levels_random: np.ndarray) -> None:
        for k, f in enumerate(self.fields):
            col = levels_random[:, k] if len(levels_random) else np.array([], dtype=int)
            col = col[col >= 0]
            counts = (
                np.bincount(col, minlength=self.n_levels[f]).astype(float)
                if len(col)
                else np.zeros(self.n_levels[f])
            )
            self.u[f] = (counts + 0.5) / (counts.sum() + 0.5 * self.n_levels[f])

    def _init_m(self) -> None:
        for f in self.fields:
            n = self.n_levels[f]
            raw = np.array([4.0**i for i in range(n)])  # strongly favour high agreement levels
            self.m[f] = raw / raw.sum()

    def _log_ratios(self, levels: np.ndarray) -> np.ndarray:
        """(n_pairs, n_fields) array of log2(m/u), 0 where missing."""
        out = np.zeros(levels.shape, dtype=float)
        for k, f in enumerate(self.fields):
            col = levels[:, k]
            mask = col >= 0
            ratio = np.log2(self.m[f][col[mask]] / self.u[f][col[mask]])
            out[mask, k] = np.clip(ratio, -MAX_BITS, MAX_BITS)
        return out

    def fit(
        self,
        levels: np.ndarray,
        levels_random: np.ndarray,
        max_iter: int = 200,
        tol: float = 1e-6,
        update_u: bool = True,
    ) -> FellegiSunter:
        if not self.u:
            self.estimate_u(levels_random)
        self._init_m()
        for it in range(1, max_iter + 1):
            p = self.predict_proba(levels)
            new_lam = float(np.clip(p.mean(), 1e-6, 1 - 1e-6))
            delta = abs(new_lam - self.lam)
            for k, f in enumerate(self.fields):
                col = levels[:, k]
                mask = col >= 0
                n = self.n_levels[f]
                w_m = np.bincount(col[mask], weights=p[mask], minlength=n)
                new_m = (w_m + 1e-3) / (w_m.sum() + 1e-3 * n)
                delta = max(delta, float(np.abs(new_m - self.m[f]).max()))
                self.m[f] = new_m
                if update_u:
                    w_u = np.bincount(col[mask], weights=1 - p[mask], minlength=n)
                    new_u = (w_u + 1e-3) / (w_u.sum() + 1e-3 * n)
                    delta = max(delta, float(np.abs(new_u - self.u[f]).max()))
                    self.u[f] = new_u
            self.lam = new_lam
            self.history.append(self.log_likelihood(levels))
            self.iterations = it
            if delta < tol:
                self.converged = True
                break
        return self

    # ------------------------------------------------------------- scoring
    def match_weight(self, levels: np.ndarray) -> np.ndarray:
        prior = math.log2(self.lam / (1 - self.lam))
        return prior + self._log_ratios(levels).sum(axis=1)

    def predict_proba(self, levels: np.ndarray) -> np.ndarray:
        if levels.size == 0:
            return np.zeros(len(levels))
        w = self.match_weight(levels)
        return 1 / (1 + np.power(2.0, -np.clip(w, -60, 60)))

    def log_likelihood(self, levels: np.ndarray) -> float:
        log_m = np.zeros(len(levels))
        log_u = np.zeros(len(levels))
        for k, f in enumerate(self.fields):
            col = levels[:, k]
            mask = col >= 0
            log_m[mask] += np.log(self.m[f][col[mask]])
            log_u[mask] += np.log(self.u[f][col[mask]])
        both = np.logaddexp(math.log(self.lam) + log_m, math.log(1 - self.lam) + log_u)
        return float(both.sum())

    def explain(self, level_row: np.ndarray) -> dict[str, float]:
        """Per-field contribution in bits for one pair (missing fields omitted)."""
        out = {}
        for k, f in enumerate(self.fields):
            lvl = int(level_row[k])
            if lvl >= 0:
                bits = math.log2(self.m[f][lvl] / self.u[f][lvl])
                out[f] = round(max(-MAX_BITS, min(MAX_BITS, bits)), 2)
        return out

    def summary(self) -> dict[str, object]:
        return {
            "lambda": round(self.lam, 5),
            "iterations": self.iterations,
            "converged": self.converged,
            "m": {f: [round(x, 4) for x in self.m[f]] for f in self.fields},
            "u": {f: [round(x, 5) for x in self.u[f]] for f in self.fields},
        }
