"""결과가 설정·기간·시작 시점에 따라 흔들리지 않는지, 그리고 '구글을 고른 것'이 행운이었는지."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .analysis import window
from .data import Dataset
from .strategies import contributions, simulate


def weight_rebalance_grid(ds: Dataset, cfg: dict) -> pd.DataFrame:
    rb = cfg["robustness"]
    amt = cfg["core"]["monthly_contribution_usd"]
    rows = []
    for y in rb["periods_years"]:
        start, p = window(ds, y)
        c = contributions(len(p), amt, "dca")
        for wg in rb["goog_weights"]:
            for freq in rb["rebalance"]:
                sim = simulate(p, {"GOOG": wg, "SPY": 1 - wg}, c, rf=ds.rf, rebalance=freq)
                rows.append({"period": f"{y}y", "goog_weight": wg, "rebalance": freq, "irr": sim.irr,
                             "final": sim.final, "mdd": M.max_drawdown(sim.twr),
                             "sharpe": M.sharpe(sim.twr, ds.rf.reindex(sim.twr.index), 12),
                             "_twr": sim.twr})
    return pd.DataFrame(rows)


def subperiods(ds: Dataset, cfg: dict) -> pd.DataFrame:
    r = ds.monthly.pct_change()
    rows = []
    for sp in cfg["robustness"]["subperiods"]:
        end = r.index[-1] if sp["end"] == "end" else sp["end"]
        w = r.loc[sp["start"]:end]
        for t in w.columns:
            x = w[t].dropna()
            rows.append({"subperiod": sp["name"], "start": sp["start"], "end": end, "ticker": t,
                         "total_return": float((1 + x).prod() - 1), "cagr": M.cagr(x, 12) if len(x) >= 12 else np.nan,
                         "vol": M.ann_vol(x, 12), "mdd": M.max_drawdown(x),
                         "sharpe": M.sharpe(x, ds.rf.reindex(x.index), 12)})
    return pd.DataFrame(rows)


def rolling_starts(ds: Dataset, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """모든 시작 달에서 N년 적립했을 때의 IRR 분포 (적립식 전략 전부)."""
    amt = cfg["core"]["monthly_contribution_usd"]
    strategies = [s for s in cfg["strategies"] if s["mode"] == "dca"]
    m = ds.monthly
    detail = []
    for y in cfg["robustness"]["rolling_window_years"]:
        n = y * 12 + 1
        c = contributions(n, amt, "dca")
        for i in range(len(m) - n + 1):
            p = m.iloc[i:i + n]
            for s in strategies:
                sim = simulate(p, s["weights"], c, rf=ds.rf, rebalance=s.get("rebalance", "none"))
                detail.append({"window": f"{y}y", "start": p.index[0], "strategy": s["name"], "irr": sim.irr,
                               "profit_pct": sim.final / sim.invested - 1})
    d = pd.DataFrame(detail)
    summ = d.groupby(["window", "strategy"]).agg(
        n_windows=("irr", "size"), irr_min=("irr", "min"), irr_p10=("irr", lambda x: x.quantile(.1)),
        irr_median=("irr", "median"), irr_max=("irr", "max"), loss_prob=("profit_pct", lambda x: (x < 0).mean()),
    ).reset_index()
    piv = d.pivot_table(index=["window", "start"], columns="strategy", values="irr")
    beat = []
    for w, g in piv.groupby(level=0):
        for s in piv.columns:
            if s != "SPY DCA":
                beat.append({"window": w, "strategy": s, "beats_spy_share": float((g[s] > g["SPY DCA"]).mean())})
    summ = summ.merge(pd.DataFrame(beat), on=["window", "strategy"], how="left")
    return summ, d


def universe_test(ds: Dataset, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """그 당시 시가총액 상위 종목 전체에 같은 적립식 규칙을 적용하고 GOOG의 순위를 본다."""
    amt = cfg["core"]["monthly_contribution_usd"]
    rows, summ = [], []
    px = ds.peers
    bench = ds.monthly[cfg["core"]["benchmark"]]
    for asof, names in cfg["universe"].items():
        p = px.loc[asof:]
        if len(p) < 13:
            continue
        c = contributions(len(p), amt, "dca")
        avail = [t for t in names if t in p.columns and pd.notna(p[t].iloc[0]) and p[t].notna().all()]
        missing = [t for t in names if t not in avail]
        for t in avail:
            sim = simulate(p[[t]], {t: 1.0}, c)
            rows.append({"asof": asof, "ticker": t, "irr": sim.irr, "final": sim.final,
                         "mdd": M.max_drawdown(sim.twr)})
        spy = simulate(bench.loc[asof:].to_frame("SPY"), {"SPY": 1.0}, c)
        ew = simulate(p[avail], {t: 1 / len(avail) for t in avail}, c, rf=ds.rf, rebalance="annual")
        df = pd.DataFrame([r for r in rows if r["asof"] == asof]).sort_values("irr", ascending=False)
        rank = int(df["ticker"].tolist().index("GOOG")) + 1 if "GOOG" in df["ticker"].values else None
        summ.append({"asof": asof, "end": p.index[-1], "n_names": len(avail), "missing": ",".join(missing),
                     "goog_rank": rank, "goog_irr": float(df.loc[df.ticker == "GOOG", "irr"].iloc[0]) if rank else np.nan,
                     "median_irr": float(df["irr"].median()), "spy_irr": spy.irr,
                     "equal_weight_irr": ew.irr, "share_beating_spy": float((df["irr"] > spy.irr).mean())})
    return pd.DataFrame(rows), pd.DataFrame(summ)
