"""통계적 유의성: 블록 부트스트랩 신뢰구간, 샤프비율 차이 검정, CAPM 알파/베타, Deflated Sharpe Ratio."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

EULER = 0.5772156649


def block_bootstrap_index(n: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """순환 블록 부트스트랩 인덱스 (reps × n). 연속된 block개를 묶어 뽑아 자기상관을 유지."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(reps, -1)[:, :n]


def _sr(ex: np.ndarray, k: int) -> np.ndarray:
    sd = ex.std(axis=-1, ddof=1)
    return ex.mean(axis=-1) / sd * np.sqrt(k)


def sharpe_ci(r: pd.Series, rf: pd.Series, k: int, reps: int, block: int, seed: int, conf: float) -> dict:
    ex = (r - rf.reindex(r.index).fillna(0)).to_numpy()
    rng = np.random.default_rng(seed)
    idx = block_bootstrap_index(len(ex), block, reps, rng)
    boot = _sr(ex[idx], k)
    a = (1 - conf) / 2
    return {"sharpe": float(_sr(ex, k)), "lo": float(np.quantile(boot, a)), "hi": float(np.quantile(boot, 1 - a))}


def sharpe_diff(r1: pd.Series, r2: pd.Series, rf: pd.Series, k: int, reps: int, block: int,
                seed: int, conf: float) -> dict:
    """두 전략 샤프비율 차이(r1 - r2). 같은 블록을 함께 뽑는 짝지은 부트스트랩 + Jobson-Korkie(Memmel 보정) 검정."""
    idx_common = r1.index.intersection(r2.index)
    f = rf.reindex(idx_common).fillna(0).to_numpy()
    e1 = r1.reindex(idx_common).to_numpy() - f
    e2 = r2.reindex(idx_common).to_numpy() - f
    rng = np.random.default_rng(seed)
    idx = block_bootstrap_index(len(e1), block, reps, rng)
    d = _sr(e1[idx], k) - _sr(e2[idx], k)
    d0 = float(_sr(e1, k) - _sr(e2, k))
    a = (1 - conf) / 2
    p_boot = float(2 * min((d <= 0).mean(), (d >= 0).mean()))

    # Jobson-Korkie / Memmel (2003), 기간 단위 샤프비율로 계산
    T = len(e1)
    s1, s2 = e1.mean() / e1.std(ddof=1), e2.mean() / e2.std(ddof=1)
    rho = np.corrcoef(e1, e2)[0, 1]
    theta = (2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / T
    z = (s1 - s2) / np.sqrt(theta) if theta > 0 else 0.0
    return {"diff": d0, "lo": float(np.quantile(d, a)), "hi": float(np.quantile(d, 1 - a)),
            "p_bootstrap": p_boot, "z_jk": float(z), "p_jk": float(2 * (1 - st.norm.cdf(abs(z))))}


def newey_west_lag(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def ols_newey_west(y: np.ndarray, X: np.ndarray, lag: int | None = None):
    """OLS 계수와 Newey-West(HAC) 표준오차."""
    n, kx = X.shape
    lag = newey_west_lag(n) if lag is None else lag
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    S = (X * u[:, None]).T @ (X * u[:, None])
    for l in range(1, lag + 1):
        wgt = 1 - l / (lag + 1)
        G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None])
        S += wgt * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - u.var() / y.var()
    return beta, se, r2


def capm(r: pd.Series, mkt: pd.Series, rf: pd.Series, k: int) -> dict:
    """초과수익 회귀: r - rf = α + β (m - rf) + ε. α는 연환산, 표준오차는 Newey-West."""
    idx = r.index.intersection(mkt.index)
    f = rf.reindex(idx).fillna(0).to_numpy()
    y = r.reindex(idx).to_numpy() - f
    x = mkt.reindex(idx).to_numpy() - f
    X = np.column_stack([np.ones_like(x), x])
    b, se, r2 = ols_newey_west(y, X)
    resid = y - X @ b
    return {"alpha_ann": float(b[0] * k), "alpha_t": float(b[0] / se[0]),
            "alpha_p": float(2 * (1 - st.t.cdf(abs(b[0] / se[0]), len(y) - 2))),
            "beta": float(b[1]), "beta_t": float(b[1] / se[1]), "r2": float(r2),
            "info_ratio": float(b[0] / resid.std(ddof=1) * np.sqrt(k)), "n": int(len(y))}


def probabilistic_sharpe(sr: float, sr_bench: float, n: int, skew: float, kurt: float) -> float:
    """PSR (Bailey & López de Prado 2012). sr, sr_bench는 기간 단위, kurt는 일반 첨도(정규=3)."""
    den = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(st.norm.cdf((sr - sr_bench) * np.sqrt(n - 1) / den))


def deflated_sharpe(returns_of_trials: list[pd.Series], chosen: pd.Series, rf: pd.Series) -> dict:
    """여러 전략을 시험한 뒤 가장 좋은 것을 골랐을 때 그 샤프비율이 운이 아닐 확률 (DSR, 2014).
    returns_of_trials: 시험한 모든 전략의 기간 수익률. chosen: 선택한 전략."""
    srs = []
    for r in returns_of_trials:
        ex = r - rf.reindex(r.index).fillna(0)
        srs.append(ex.mean() / ex.std(ddof=1))
    srs = np.array(srs)
    N = len(srs)
    var_sr = srs.var(ddof=1)
    sr0 = np.sqrt(var_sr) * ((1 - EULER) * st.norm.ppf(1 - 1 / N) + EULER * st.norm.ppf(1 - 1 / (N * np.e)))
    ex = (chosen - rf.reindex(chosen.index).fillna(0)).dropna()
    sr = ex.mean() / ex.std(ddof=1)
    dsr = probabilistic_sharpe(sr, sr0, len(ex), float(ex.skew()), float(ex.kurt() + 3))
    psr0 = probabilistic_sharpe(sr, 0.0, len(ex), float(ex.skew()), float(ex.kurt() + 3))
    return {"n_trials": N, "sr_period": float(sr), "sr0_period": float(sr0),
            "psr_vs_zero": psr0, "dsr": dsr}
