"""성과·위험 지표. 모두 기간 수익률 시리즈(월간 또는 일간)를 입력으로 받는 벡터 연산."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wealth(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod()


def cagr(r: pd.Series, k: int) -> float:
    w = wealth(r)
    return float(w.iloc[-1] ** (k / len(r)) - 1)


def ann_vol(r: pd.Series, k: int) -> float:
    return float(r.std(ddof=1) * np.sqrt(k))


def sharpe(r: pd.Series, rf: pd.Series | float, k: int) -> float:
    """연환산 샤프비율 = 초과수익 평균 / 초과수익 표준편차 × √k."""
    ex = r - rf
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(k)) if sd > 0 else float("nan")


def sortino(r: pd.Series, rf: pd.Series | float, k: int) -> float:
    ex = r - rf
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return float(ex.mean() / dd * np.sqrt(k)) if dd > 0 else float("nan")


def drawdown(r: pd.Series) -> pd.Series:
    """고점(시작값 1 포함) 대비 하락률."""
    w = wealth(r)
    peak = np.maximum(w.cummax(), 1.0)
    return w / peak - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def max_drawdown_from_values(values) -> float:
    v = np.asarray(values, dtype=float)
    return float((v / np.maximum.accumulate(v) - 1).min())


def longest_underwater(r: pd.Series) -> int:
    """고점을 회복하지 못한 가장 긴 기간(기간 수). 끝까지 회복 못 했으면 그 길이."""
    under = (drawdown(r) < 0).to_numpy()
    best = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return int(best)


def cvar(r: pd.Series, alpha: float = 0.05) -> float:
    """최악 alpha 구간의 평균 수익률 (Expected Shortfall)."""
    q = r.quantile(alpha)
    return float(r[r <= q].mean())


def summary(r: pd.Series, rf: pd.Series | float, k: int) -> dict:
    r = r.dropna()
    if isinstance(rf, pd.Series):
        rf = rf.reindex(r.index).fillna(0.0)
    return {
        "cagr": cagr(r, k),
        "vol": ann_vol(r, k),
        "sharpe": sharpe(r, rf, k),
        "sortino": sortino(r, rf, k),
        "mdd": max_drawdown(r),
        "longest_underwater": longest_underwater(r),
        "cvar_5": cvar(r, 0.05),
        "skew": float(r.skew()),
        "excess_kurt": float(r.kurt()),
        "pos_ratio": float((r > 0).mean()),
        "n": int(len(r)),
    }


def irr_annual(cashflows, periods_per_year: int = 12) -> float:
    """기간 현금흐름(투자는 음수, 마지막 평가액은 양수)의 IRR을 연환산. 이분법."""
    cf = np.asarray(cashflows, dtype=float)
    t = np.arange(len(cf))

    def npv(r):
        return float(np.sum(cf / (1 + r) ** t))

    lo, hi = -0.5, 0.5
    if npv(lo) * npv(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (1 + mid) ** periods_per_year - 1
