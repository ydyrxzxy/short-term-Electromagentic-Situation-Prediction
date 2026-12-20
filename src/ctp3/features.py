"""Feature helpers shared by the three engines."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def linear_fit(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Return (intercept_at_x0, slope, residual_sigma) for y = a + b*x."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if xv.size == 0 or yv.size != xv.size:
        raise ValueError("linear_fit needs matching non-empty arrays")
    if xv.size == 1:
        return float(yv[0]), 0.0, 0.0
    A = np.column_stack([np.ones_like(xv), xv])
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    resid = yv - (a + b * xv)
    sigma = float(np.sqrt(np.mean(resid * resid))) if xv.size > 2 else 0.0
    return a, b, sigma


def robust_sigma(values: Iterable[float]) -> float:
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size < 2:
        return 0.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return 1.4826 * mad


def gp_predict(
    x_obs: Sequence[Sequence[float]] | np.ndarray,
    y_obs: Sequence[float] | np.ndarray,
    x_star: Sequence[Sequence[float]] | np.ndarray,
    *,
    length_scale: float,
    noise: float,
    k: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """RBF Gaussian-process regression with a local k-neighbour subset.

    The implementation intentionally uses only numpy and is deterministic.  It
    returns posterior means and standard deviations for each requested point.
    """
    xo = np.asarray(x_obs, dtype=np.float64)
    yo = np.asarray(y_obs, dtype=np.float64)
    xs = np.asarray(x_star, dtype=np.float64)
    if xo.ndim != 2 or xs.ndim != 2 or xo.shape[1] != xs.shape[1]:
        raise ValueError("observation/query coordinates must have the same dimension")
    if xo.shape[0] == 0:
        raise ValueError("gp_predict needs at least one observation")
    if xo.shape[0] != yo.shape[0]:
        raise ValueError("x_obs and y_obs length mismatch")
    ls = max(float(length_scale), 1e-9)
    noise = max(float(noise), 1e-9)
    means = np.empty(xs.shape[0], dtype=np.float64)
    stds = np.empty(xs.shape[0], dtype=np.float64)
    for i, q in enumerate(xs):
        d = np.linalg.norm(xo - q[None, :], axis=1)
        order = np.argsort(d)
        idx = order[:max(1, min(int(k), xo.shape[0]))]
        X = xo[idx]
        y = yo[idx]
        y_scale = float(np.std(y))
        if not np.isfinite(y_scale) or y_scale < 1e-9:
            y_scale = 1.0
        # distance in local units
        dist2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        K = np.exp(-0.5 * dist2 / (ls * ls))
        K[np.diag_indices_from(K)] += noise
        try:
            alpha = np.linalg.solve(K, y - y.mean())
            v = y.mean()
        except np.linalg.LinAlgError:
            alpha = np.zeros_like(y)
            v = float(y.mean())
        qd2 = np.sum((X - q[None, :]) ** 2, axis=1)
        ks = np.exp(-0.5 * qd2 / (ls * ls))
        means[i] = v + float(ks @ alpha)
        # Diagonal posterior variance.  The nearest-neighbour subset is not
        # the full design, so this is a conservative local estimate.
        try:
            K_inv_diag = np.diag(np.linalg.inv(K))
            var = 1.0 - float(ks @ np.linalg.solve(K, ks)) + noise
        except np.linalg.LinAlgError:
            var = 1.0 + noise
        stds[i] = math.sqrt(max(var, 0.0)) * y_scale
    return means, stds


def weighted_average(values: Sequence[float], weights: Sequence[float]) -> float:
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if v.size != w.size:
        raise ValueError("values/weights length mismatch")
    total = float(w.sum())
    if total <= 0:
        return float(v.mean()) if v.size else 0.0
    return float(np.dot(v, w) / total)


def clip_percent(value: float) -> float:
    return float(min(100.0, max(0.0, value)))
