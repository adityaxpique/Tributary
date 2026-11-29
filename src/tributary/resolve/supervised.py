"""Supervised scorer: L2-regularised logistic regression in plain numpy (no sklearn).

Features per compared field: the similarity (0 when missing) and a missing indicator,
so the model can learn that "no phone on one side" is neutral rather than a mismatch.
Trained with Newton's method (IRLS), which converges in a handful of iterations on
problems this size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def design_matrix(rows: list[dict[str, float | None]], fields: list[str]) -> np.ndarray:
    X = np.zeros((len(rows), 2 * len(fields)))
    for r, row in enumerate(rows):
        for k, f in enumerate(fields):
            v = row.get(f)
            if v is None:
                X[r, 2 * k + 1] = 1.0
            else:
                X[r, 2 * k] = float(v)
    return X


@dataclass
class LogisticRegression:
    l2: float = 1.0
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

    def weights_by_field(self, fields: list[str]) -> dict[str, dict[str, float]]:
        return {
            f: {
                "similarity": round(float(self.coef_[2 * k]), 3),
                "missing": round(float(self.coef_[2 * k + 1]), 3),
            }
            for k, f in enumerate(fields)
        }
