"""핵심 백테스트, 종목별 위험 지표(월간·일간), 통계적 유의성, 원화 기준 결과."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from . import stats as S
from .data import Dataset
from .strategies import contributions, krw_single_asset, simulate


def window(ds: Dataset, years: int) -> tuple[str, pd.DataFrame]:
    m = ds.monthly
    if years * 12 >= len(m):
        raise ValueError(f"{years}년치 데이터가 없습니다.")
    start = m.index[-1 - years * 12]
    return start, m.loc[start:]


def run_strategy(prices: pd.DataFrame, rf: pd.Series, s: dict, monthly: float, cash_rf: bool):
    c = contributions(len(prices), monthly, s["mode"])
    return simulate(prices, s["weights"], c, rf=rf if cash_rf else None, rebalance=s.get("rebalance", "none"))


def core_backtest(ds: Dataset, cfg: dict):
    core = cfg["core"]
    rows, curves = [], {}
    for y in core["periods_years"]:
        start, p = window(ds, y)
        for s in cfg["strategies"]:
            sim = run_strategy(p, ds.rf, s, core["monthly_contribution_usd"], core["cash_earns_risk_free"])
            n = len(p)
            ann = (sim.final / sim.invested) ** (12 / (n - 1)) - 1 if s["mode"] == "lump" else sim.irr
            rows.append({"period": f"{y}y", "start": start, "end": p.index[-1], "strategy": s["name"],
                         "invested": sim.invested, "final": sim.final, "profit_pct": sim.final / sim.invested - 1,
                         "annualized": ann, "annualized_type": "CAGR" if s["mode"] == "lump" else "IRR",
                         "mdd": M.max_drawdown(sim.twr), "vol": M.ann_vol(sim.twr, 12),
                         "sharpe": M.sharpe(sim.twr, ds.rf.reindex(sim.twr.index), 12),
                         "sortino": M.sortino(sim.twr, ds.rf.reindex(sim.twr.index), 12)})
            curves[(y, s["name"])] = sim
    return pd.DataFrame(rows), curves


def daily_rf(ds: Dataset) -> pd.Series:
    """월간 무위험 수익률을 그 달의 거래일 수로 나눠 일간 값으로."""
    per = ds.daily.index.to_period("M").astype(str)
    counts = pd.Series(per).value_counts()
    m = ds.rf.reindex(per).to_numpy()
    nd = counts.reindex(per).to_numpy()
    return pd.Series((1 + m) ** (1 / nd) - 1, index=ds.daily.index)


def asset_risk(ds: Dataset, cfg: dict) -> pd.DataFrame:
    """종목별 지표. 기간 = 가장 긴 백테스트 기간. 월간과 일간 둘 다."""
    y = max(cfg["core"]["periods_years"])
    start, p = window(ds, y)
    rm = p.pct_change().iloc[1:]
    d = ds.daily[ds.daily.index.to_period("M").astype(str) >= start]
    rd = d.pct_change().iloc[1:]
    rfd = daily_rf(ds).reindex(rd.index)
    rows = []
    for t in p.columns:
        a = M.summary(rm[t], ds.rf, 12)
        b = M.summary(rd[t], rfd, 252)
        rows.append({"ticker": t, "freq": "monthly", **a})
        rows.append({"ticker": t, "freq": "daily", **b})
    df = pd.DataFrame(rows)
    df["from_peak"] = df["ticker"].map(lambda t: ds.monthly[t].iloc[-1] / ds.monthly[t].max() - 1)
    df.attrs["window"] = (start, p.index[-1])
    return df


def significance(ds: Dataset, cfg: dict) -> dict:
    st = cfg["stats"]
    y = max(cfg["core"]["periods_years"])
    start, p = window(ds, y)
    rm = p.pct_change().iloc[1:]
    kw = dict(reps=st["bootstrap_reps"], block=st["block_length"], seed=st["seed"], conf=st["confidence"])
    ci = pd.DataFrame([{"ticker": t, **S.sharpe_ci(rm[t], ds.rf, 12, **kw)} for t in rm.columns])
    pairs = [("GOOG", "SPY"), ("GOOG", "QQQ"), ("QQQ", "SPY")]
    diff = pd.DataFrame([{"pair": f"{a} - {b}", **S.sharpe_diff(rm[a], rm[b], ds.rf, 12, **kw)} for a, b in pairs])
    bench = cfg["core"]["benchmark"]
    rd = ds.daily[ds.daily.index.to_period("M").astype(str) >= start].pct_change().iloc[1:]
    rfd = daily_rf(ds)
    capm = pd.DataFrame([
        {"ticker": t, "freq": "monthly", **S.capm(rm[t], rm[bench], ds.rf, 12)} for t in rm.columns if t != bench
    ] + [
        {"ticker": t, "freq": "daily", **S.capm(rd[t], rd[bench], rfd, 252)} for t in rd.columns if t != bench
    ])
    # 하위 기간별 CAPM (알파가 시기에 따라 안정적인가)
    sub = []
    for sp in cfg["robustness"]["subperiods"]:
        end = rm.index[-1] if sp["end"] == "end" else sp["end"]
        r = rm.loc[sp["start"]:end]
        if len(r) >= 12:
            sub.append({"subperiod": sp["name"], "start": sp["start"], "end": end,
                        **S.capm(r["GOOG"], r[bench], ds.rf, 12)})
    return {"sharpe_ci": ci, "sharpe_diff": diff, "capm": capm, "capm_sub": pd.DataFrame(sub),
            "window": (start, p.index[-1])}


def krw_results(ds: Dataset, cfg: dict) -> pd.DataFrame:
    k = cfg["krw"]
    rows = []
    for y in cfg["core"]["periods_years"]:
        start, p = window(ds, y)
        for s in cfg["strategies"]:
            if len(s["weights"]) != 1:
                continue
            t = next(iter(s["weights"]))
            r = krw_single_asset(p[t], ds.usdkrw, s["mode"], k["monthly_contribution_krw"], k["commission"],
                                 k["fx_spread"], k["capital_gains_tax"], k["annual_deduction_krw"])
            sim_usd = simulate(p, {t: 1.0}, contributions(len(p), 1.0, s["mode"]))
            n = len(p)
            usd_ann = (sim_usd.final / sim_usd.invested) ** (12 / (n - 1)) - 1 if s["mode"] == "lump" else sim_usd.irr
            if s["mode"] == "lump":
                f = lambda v: (v / r["invested_krw"]) ** (12 / (n - 1)) - 1  # noqa: E731
                r["irr_krw_no_costs"] = f(r["final_krw_no_costs"])
                r["irr_krw_after_costs"] = f(r["final_krw_after_costs"])
                r["irr_krw_after_tax"] = f(r["final_krw_after_tax"])
            rows.append({"period": f"{y}y", "strategy": s["name"], "usd_annualized": usd_ann, **r})
    df = pd.DataFrame(rows)
    df["fx_effect"] = df["irr_krw_no_costs"] - df["usd_annualized"]
    df["cost_drag"] = df["irr_krw_after_costs"] - df["irr_krw_no_costs"]
    df["tax_drag"] = df["irr_krw_after_tax"] - df["irr_krw_after_costs"]
    return df
