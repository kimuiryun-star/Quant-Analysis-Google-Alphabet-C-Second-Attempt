"""그림. 글꼴 문제를 피하려고 그림 안의 글자는 영어로 둔다."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd

from . import metrics as M

COLORS = ["#1f6feb", "#e8590c", "#2f9e44", "#ae3ec9", "#868e96", "#f08c00"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10})


def _money(v, _=None):
    return f"${v/1e6:.1f}M" if abs(v) >= 1e6 else f"${v/1e3:.0f}k"


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def growth(curves: dict, names: list[str], title: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    inv = None
    for i, n in enumerate(names):
        c = curves[n].curve
        x = pd.to_datetime(c.index)
        ax.plot(x, c["value"], color=COLORS[i], lw=2.4 if i == 0 else 1.6, label=n)
        inv = (x, c["invested"])
    ax.plot(*inv, ls="--", color="gray", lw=1.2, label="Invested")
    ax.yaxis.set_major_formatter(mt.FuncFormatter(_money))
    ax.set_title(title)
    ax.legend(frameon=False)
    _save(fig, path)


def underwater(daily: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, t in enumerate(daily.columns):
        dd = M.drawdown(daily[t].pct_change().dropna())
        ax.plot(dd.index, dd.values, color=COLORS[i], lw=1.1, label=f"{t} (max {dd.min():.0%})")
    ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0))
    ax.set_title("Drawdown from peak (daily)")
    ax.legend(frameon=False, loc="lower left")
    _save(fig, path)


def rolling_sharpe(rm: pd.DataFrame, rf: pd.Series, window: int, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ex = rm.sub(rf.reindex(rm.index), axis=0)
    rs = ex.rolling(window).mean() / ex.rolling(window).std() * np.sqrt(12)
    for i, t in enumerate(rm.columns):
        ax.plot(pd.to_datetime(rs.index), rs[t], color=COLORS[i], lw=1.4, label=t)
    ax.axhline(0, color="gray", lw=1)
    ax.set_title(f"Rolling {window}-month Sharpe ratio (excess over T-bill)")
    ax.legend(frameon=False)
    _save(fig, path)


def return_dist(rm: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.linspace(rm.min().min(), rm.max().max(), 45)
    for i, t in enumerate(rm.columns):
        ax.hist(rm[t].dropna(), bins=bins, alpha=.45, color=COLORS[i], label=f"{t} (CVaR5% {M.cvar(rm[t].dropna()):.1%})")
        ax.axvline(M.cvar(rm[t].dropna()), color=COLORS[i], ls="--", lw=1)
    ax.xaxis.set_major_formatter(mt.PercentFormatter(1.0))
    ax.set_title("Monthly return distribution (dashed = average of worst 5% months)")
    ax.legend(frameon=False)
    _save(fig, path)


def heatmaps(grid: pd.DataFrame, period: str, path: Path):
    g = grid[grid.period == period]
    order = ["none", "annual", "quarterly", "monthly"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, fmt, cmap in [(axes[0], "irr", "{:.1%}", "Blues"), (axes[1], "mdd", "{:.0%}", "Reds_r")]:
        pv = g.pivot(index="goog_weight", columns="rebalance", values=col)[order]
        im = ax.imshow(pv.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(order)), order)
        ax.set_yticks(range(len(pv.index)), [f"GOOG {w:.0%}" for w in pv.index])
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                v = pv.values[i, j]
                dark = (v - pv.values.min()) / (np.ptp(pv.values) or 1)
                dark = dark if col == "irr" else 1 - dark
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                        color="white" if dark > 0.6 else "black")
        ax.set_title({"irr": "DCA IRR", "mdd": "Max drawdown"}[col] + f" ({period}, rest in SPY)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=.8)
    _save(fig, path)


def rolling_irr(detail: pd.DataFrame, window: str, names: list[str], path: Path):
    d = detail[detail.window == window]
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, n in enumerate(names):
        s = d[d.strategy == n].set_index("start")["irr"]
        ax.plot(pd.to_datetime(s.index), s.values, color=COLORS[i], lw=1.6, label=n)
    ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0))
    ax.set_title(f"{window} DCA IRR by start month")
    ax.set_xlabel("start month")
    ax.legend(frameon=False)
    _save(fig, path)


def universe(rows: pd.DataFrame, summ: pd.DataFrame, path: Path):
    asofs = list(summ["asof"])
    fig, axes = plt.subplots(1, len(asofs), figsize=(6 * len(asofs), 6))
    axes = np.atleast_1d(axes)
    for ax, a in zip(axes, asofs):
        d = rows[rows["asof"] == a].sort_values("irr")
        cols = [COLORS[1] if t == "GOOG" else "#adb5bd" for t in d.ticker]
        ax.barh(d.ticker, d.irr, color=cols)
        s = summ[summ["asof"] == a].iloc[0]
        ax.axvline(s.spy_irr, color=COLORS[0], ls="--", label=f"SPY {s.spy_irr:.1%}")
        ax.axvline(s.equal_weight_irr, color=COLORS[2], ls=":", label=f"Equal-weight top 20 {s.equal_weight_irr:.1%}")
        ax.xaxis.set_major_formatter(mt.PercentFormatter(1.0))
        ax.set_title(f"Top-20 US market cap at {a}: DCA IRR to {s.end}\nGOOG rank {s.goog_rank}/{s.n_names}")
        ax.legend(frameon=False, loc="lower right")
    _save(fig, path)


def cum_returns(rets: dict, title: str, path: Path, log: bool = True):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (k, r) in enumerate(rets.items()):
        w = (1 + r).cumprod()
        ax.plot(pd.to_datetime(w.index), w.values, color=COLORS[i % len(COLORS)],
                lw=2.4 if k == "buy & hold" else 1.4, label=k)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.legend(frameon=False)
    _save(fig, path)


def calibration(tab: pd.DataFrame, base_rate: float, path: Path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, (m, g) in enumerate(tab.groupby("model")):
        ax.plot(g.pred_mean, g.actual_up, "o-", color=COLORS[i], label=m)
    lim = [0.3, 0.9]
    ax.plot(lim, lim, color="gray", ls="--", lw=1, label="perfect calibration")
    ax.axhline(base_rate, color="gray", ls=":", lw=1, label=f"base rate {base_rate:.0%}")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted P(up)")
    ax.set_ylabel("actual share of up months")
    ax.set_title("Calibration (quintiles of prediction)")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def vol_forecast(fc: pd.DataFrame, corr: float, path: Path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(fc["forecast"], fc["realized_next"], s=12, alpha=.6, color=COLORS[0])
    lim = [fc.min().min() * .9, fc.max().max() * 1.05]
    ax.plot(lim, lim, color="gray", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("forecast vol (EWMA, month-end)")
    ax.set_ylabel("realized vol next month")
    ax.set_title(f"Volatility is predictable: corr(log) = {corr:.2f}")
    _save(fig, path)


def cumulative_ic(ics: dict, path: Path):
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (k, s) in enumerate(ics.items()):
        ax.plot(pd.to_datetime(s.index), s.cumsum().values, color=COLORS[i], lw=1.6, label=f"{k} (mean IC {s.mean():.3f})")
    ax.axhline(0, color="gray", lw=1)
    ax.set_title("Cumulative rank IC, cross-section of large caps (flat/drifting = no signal)")
    ax.legend(frameon=False)
    _save(fig, path)


def importance(imp: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.feature, imp.importance, xerr=imp["std"], color=COLORS[0])
    ax.axvline(0, color="gray", lw=1)
    tr, te = imp.attrs["train"], imp.attrs["test"]
    ax.set_title(f"Permutation importance (random forest, AUC drop)\ntrain {tr[0]}~{tr[1]}, test {te[0]}~{te[1]}")
    _save(fig, path)
