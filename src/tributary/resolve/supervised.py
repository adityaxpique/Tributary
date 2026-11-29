"""Supervised scorer: L2-regularised logistic regression in plain numpy (no sklearn).

Features per compared field: one-hot indicators of the Fellegi–Sunter agreement level
(level 0 = disagreement is the baseline) plus a missing indicator, so the model can learn
that "no phone on one side" is neutral rather than a mismatch. Raw similarities make poor
linear features (two unrelated emails still score ~0.65 Jaro-Winkler); agreement levels
make the LR the discriminative counterpart of the Fellegi–Sunter model.
Trained with Newton's method (IRLS), which converges in a handful of iterations on
problems this size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tributary.resolve.compare import LEVEL_THRESHOLDS, to_level


def feature_names(comparators: dict[str, str]) -> list[str]:
    names = []
    for f, c in comparators.items():
        names += [
            f"{f}:level{lvl}" for lvl in range(1, len(LEVEL_THRESHOLDS.get(c, [0.95, 0.8])) + 1)
        ]
        names.append(f"{f}:missing")
    return names


def design_matrix(rows: list[dict[str, float | None]], comparators: dict[str, str]) -> np.ndarray:
    names = feature_names(comparators)
    col = {n: i for i, n in enumerate(names)}
    X = np.zeros((len(rows), len(names)))
    for r, row in enumerate(rows):
        for f, c in comparators.items():
            lvl = to_level(c, row.get(f))
            if lvl < 0:
                X[r, col[f"{f}:missing"]] = 1.0
            elif lvl > 0:
                X[r, col[f"{f}:level{lvl}"]] = 1.0
    return X


@dataclass
class LogisticRegression:
    l2: float = 0.1
    max_iter: int = 50
    tol: float = 1e-8
    coef_: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept_: float = 0.0
    iterations: int = 0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegression:
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        w = np.zeros(d + 1)
        reg = np.full(d + 1, self.l2)
        reg[0] = 0.0  # don't penalise the intercept
        for it in range(1, self.max_iter + 1):
            p = self._sigmoid(Xb @ w)
            grad = Xb.T @ (p - y) + reg * w
            hess = (Xb * (p * (1 - p))[:, None]).T @ Xb + np.diag(reg) + 1e-9 * np.eye(d + 1)
            step = np.linalg.solve(hess, grad)
            w -= step
            self.iterations = it
            if np.abs(step).max() < self.tol:
                break
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        return self._sigmoid(X @ self.coef_ + self.intercept_)

    def weights_by_feature(self, comparators: dict[str, str]) -> dict[str, float]:
        return {
            n: round(float(w), 3)
            for n, w in zip(feature_names(comparators), self.coef_, strict=True)
        }
