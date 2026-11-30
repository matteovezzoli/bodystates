"""Small, transparent estimators for study 3b (numpy only, no extra dependencies).

* :func:`design`: design matrix with an intercept, numeric columns and fixed effects.
* :func:`ols`: least squares coefficients.
* :func:`logit`: logistic regression by Newton-Raphson (IRLS).
* :func:`smd`: standardised mean difference between two groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def design(df: pd.DataFrame, cols, fixed=()) -> tuple[np.ndarray, list[str]]:
    """Intercept + `cols` + one dummy per level of each `fixed` column (first level dropped)."""
    parts, names = [np.ones((len(df), 1))], ["intercept"]
    for c in cols:
        parts.append(df[[c]].to_numpy(np.float64))
        names.append(c)
    for c in fixed:
        levels = sorted(df[c].unique())
        for lv in levels[1:]:
            parts.append((df[c].to_numpy() == lv).astype(np.float64)[:, None])
            names.append(f"{c}={lv}")
    return np.hstack(parts), names


# numpy's matrix products on macOS (Accelerate BLAS) can raise spurious "divide by zero / overflow
# in matmul" warnings on valid inputs: they are silenced here and the results are checked to be finite.
def _finite(a: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(a)):
        raise FloatingPointError("non-finite result")
    return a


def ols(y, X) -> np.ndarray:
    with np.errstate(all="ignore"):
        return _finite(np.linalg.lstsq(np.asarray(X, float), np.asarray(y, float), rcond=None)[0])


def logit(y, X, max_iter: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Maximum-likelihood logistic regression (Newton-Raphson / IRLS)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    b = np.zeros(X.shape[1])
    with np.errstate(all="ignore"):
        for _ in range(max_iter):
            p = 1 / (1 + np.exp(-X @ b))
            w = p * (1 - p)
            step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))
            b += step
            if np.max(np.abs(step)) < tol:
                break
    return _finite(b)


def predict_logit(b, X) -> np.ndarray:
    with np.errstate(all="ignore"):
        return _finite(1 / (1 + np.exp(-np.asarray(X, float) @ b)))


def smd(a, b) -> float:
    """(mean a - mean b) / sqrt((var a + var b) / 2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def ols_cluster(y, d, X, clusters) -> tuple[float, float]:
    """Coefficient of `d` in the OLS of `y` on [`X`, `d`] and its cluster-robust standard error (CR1).

    Computed with Frisch-Waugh-Lovell: `d` and `y` are residualised on `X` (which
    must include the intercept); the sandwich for one coefficient then reduces
    to sum over clusters of (sum of d~ * e)^2 / (d~'d~)^2, times G/(G-1) * (n-1)/(n-k).
    """
    y, d, X = np.asarray(y, float), np.asarray(d, float), np.asarray(X, float)
    with np.errstate(all="ignore"):
        P = np.linalg.pinv(X)
        dt, yt = d - X @ (P @ d), y - X @ (P @ y)
        tau = float(dt @ yt / (dt @ dt))
        e = yt - tau * dt
        codes = pd.factorize(np.asarray(clusters))[0]
        G = codes.max() + 1
        s = np.bincount(codes, weights=dt * e, minlength=G)
        n, k = X.shape[0], np.linalg.matrix_rank(X) + 1
        se = float(np.sqrt(G / (G - 1) * (n - 1) / (n - k) * (s @ s)) / (dt @ dt))
    return tau, _finite(np.array([se]))[0]


def ols_table(y, X, clusters, names) -> pd.DataFrame:
    """OLS coefficients with cluster-robust (CR1) standard errors for all of them, plus R² in ``attrs``."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    with np.errstate(all="ignore"):
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        bread = np.linalg.pinv(X.T @ X)
        codes = pd.factorize(np.asarray(clusters))[0]
        G, (n, k) = codes.max() + 1, X.shape
        S = np.zeros((G, k))
        np.add.at(S, codes, X * e[:, None])
        V = G / (G - 1) * (n - 1) / (n - k) * bread @ (S.T @ S) @ bread
    out = pd.DataFrame({"coefficient": b, "std. error": np.sqrt(np.diag(V))}, index=names)
    out["t"] = out["coefficient"] / out["std. error"]
    out.attrs["r2"] = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    out.attrs["resid_sd"] = float(np.sqrt(e @ e / (n - k)))
    return out


def auc(y, score) -> float:
    """Area under the ROC curve: the probability that a random positive scores higher than a random negative (ties count half)."""
    y = np.asarray(y, bool)
    r = pd.Series(np.asarray(score, float)).rank().to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
