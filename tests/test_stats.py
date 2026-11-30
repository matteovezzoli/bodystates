"""The small estimators recover known coefficients on simulated data."""

import numpy as np
import pandas as pd

from bodystates import stats


def test_ols_recovers_coefficients():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 2))
    y = 1 + 2 * x[:, 0] - 3 * x[:, 1] + rng.normal(scale=0.1, size=2000)
    X = np.column_stack([np.ones(2000), x])
    assert np.allclose(stats.ols(y, X), [1, 2, -3], atol=0.02)


def test_logit_recovers_coefficients():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-(-0.5 + 1.5 * x)))
    b = stats.logit(y, np.column_stack([np.ones_like(x), x]))
    assert np.allclose(b, [-0.5, 1.5], atol=0.08)


def test_design_adds_fixed_effects_and_smd():
    df = pd.DataFrame({"a": [1.0, 2, 3, 4], "m": [7, 7, 9, 9]})
    X, names = stats.design(df, ["a"], ["m"])
    assert names == ["intercept", "a", "m=9"] and X[:, 2].tolist() == [0, 0, 1, 1]
    assert abs(stats.smd([1, 2, 3], [1, 2, 3])) < 1e-12


def test_cluster_se_matches_the_full_sandwich():
    rng = np.random.default_rng(3)
    n, G = 600, 150
    g = rng.integers(0, G, n)
    x = rng.normal(size=(n, 2)) + rng.normal(size=(G, 1))[g]
    d = (rng.random(n) < 0.3).astype(float)
    y = 1 + 0.5 * d + x @ [1.0, -2.0] + rng.normal(size=G)[g] + rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    tau, se = stats.ols_cluster(y, d, X, g)
    Z = np.column_stack([X, d])
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    e = y - Z @ b
    meat = sum(np.outer(Z[g == c].T @ e[g == c], Z[g == c].T @ e[g == c]) for c in np.unique(g))
    bread = np.linalg.inv(Z.T @ Z)
    k = Z.shape[1]
    V = len(np.unique(g)) / (len(np.unique(g)) - 1) * (n - 1) / (n - k) * bread @ meat @ bread
    assert abs(tau - b[-1]) < 1e-10 and abs(se - np.sqrt(V[-1, -1])) < 1e-10


def test_ols_table_agrees_with_ols_cluster():
    rng = np.random.default_rng(4)
    n = 400
    g = rng.integers(0, 90, n)
    x = rng.normal(size=n)
    d = (rng.random(n) < 0.4).astype(float)
    y = 2 + 0.3 * d + x + rng.normal(size=n)
    X = np.column_stack([np.ones(n), x, d])
    tab = stats.ols_table(y, X, g, ["c", "x", "d"])
    tau, se = stats.ols_cluster(y, d, X[:, :2], g)
    assert abs(tab.loc["d", "coefficient"] - tau) < 1e-10 and abs(tab.loc["d", "std. error"] - se) < 1e-10


def test_auc_perfect_random_and_ties():
    from bodystates.stats import auc
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auc([0, 1], [0.5, 0.5]) == 0.5
