"""配对 bootstrap 与 pass@k。"""

from __future__ import annotations

from collections.abc import Sequence
from math import comb

import numpy as np


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """b - a 的均值差与 (1-alpha) 百分位区间。a、b 必须是同一批题、同一顺序。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("a、b 必须是等长的一维序列")
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "n": int(len(d)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    """n 次采样里 c 次成功时 pass@k 的无偏估计（Chen et al., 2021）。"""
    if k > n:
        raise ValueError("k 不能大于采样数 n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
