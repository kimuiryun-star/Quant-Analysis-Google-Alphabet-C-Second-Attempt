"""머신러닝 실험.

1) 방향 예측: GOOG 다음 달 상승 확률. 워크포워드 + 내부 교차검증(purged/embargo)으로 하이퍼파라미터 선택,
   확률 보정(calibration) 점검, 현금은 국채 이자, 매매 비용 반영
2) 변동성 타기팅: 방향보다 예측이 쉬운 변동성으로 비중 조절. 같은 평균 비중의 고정 비중 전략과 공정 비교
3) 횡단면(cross-sectional): 대형주 여러 개를 놓고 다음 달 상대 순위를 예측. IC, IC-IR, 상위-하위 수익 차이
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import metrics as M
from .data import Dataset
from .strategies import contributions, simulate

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42


# ============================================================ 1. 방향 예측
def features(ds: Dataset) -> pd.DataFrame:
    px = ds.monthly
    g, s, q = px["GOOG"], px["SPY"], px["QQQ"]
    r = g.pct_change()
    f = pd.DataFrame(index=px.index)
    for k in (1, 3, 6, 12):
        f[f"goog_ret_{k}m"] = g.pct_change(k)
    f["goog_vol_12m"] = r.rolling(12).std() * math.sqrt(12)
    f["goog_dd_12m"] = g / g.rolling(12).max() - 1
    f["goog_sma10_gap"] = g / g.rolling(10).mean() - 1
    f["rel_spy_3m"] = g.pct_change(3) - s.pct_change(3)
    f["rel_spy_12m"] = g.pct_change(12) - s.pct_change(12)
    f["spy_ret_1m"] = s.pct_change(1)
    f["spy_ret_12m"] = s.pct_change(12)
    f["spy_sma10_gap"] = s / s.rolling(10).mean() - 1
    f["qqq_ret_3m"] = q.pct_change(3)
    f["goog_up_ratio_12m"] = (r > 0).rolling(12).mean()
    f["goog_rv_1m"] = realized_vol_monthly(ds)                         # 일간 데이터로 계산한 이번 달 변동성
    f["tbill"] = ((1 + ds.rf) ** 12 - 1)                                # 금리 수준
    f["tbill_chg_6m"] = f["tbill"] - f["tbill"].shift(6)                # 금리 변화
    return f


def realized_vol_monthly(ds: Dataset, ticker: str = "GOOG") -> pd.Series:
    rd = ds.daily[ticker].pct_change()
    per = rd.index.to_period("M").astype(str)
    return rd.groupby(per).std() * math.sqrt(252)


def dataset(ds: Dataset):
    X = features(ds)
    nxt = ds.monthly["GOOG"].pct_change().shift(-1)
    y = (nxt > 0).astype(float).where(nxt.notna())
    d = X.join(nxt.rename("next_ret")).join(y.rename("y")).dropna(subset=list(X.columns))
    return d, list(X.columns)


GRIDS = {
    "logistic": (lambda p: make_pipeline(StandardScaler(), LogisticRegression(C=p, max_iter=2000)),
                 [0.02, 0.2, 2.0]),
    "random_forest": (lambda p: RandomForestClassifier(n_estimators=200, max_depth=p, min_samples_leaf=5,
                                                       random_state=SEED, n_jobs=-1), [2, 3, 5]),
    "grad_boost": (lambda p: GradientBoostingClassifier(n_estimators=120, max_depth=2, learning_rate=p,
                                                        subsample=0.8, random_state=SEED), [0.02, 0.05, 0.1]),
}


def purged_folds(n: int, k: int, embargo: int):
    """시간 순서 교차검증: 검증 블록보다 앞선 데이터로만 학습하고, 검증 직전 embargo개는 학습에서 뺀다."""
    edges = np.linspace(0, n, k + 2, dtype=int)[1:]          # 첫 블록은 학습 전용
    for a, b in zip(edges[:-1], edges[1:]):
        tr = np.arange(0, max(0, a - embargo))
        va = np.arange(a, b)
        if len(tr) >= 24 and len(va) >= 6:
            yield tr, va


def tune(train: pd.DataFrame, feats: list[str], k: int, embargo: int) -> dict:
    best = {}
    Xa, ya = train[feats].to_numpy(), train["y"].to_numpy()
    for name, (make, grid) in GRIDS.items():
        scores = {}
        for p in grid:
            s = []
            for tr, va in purged_folds(len(train), k, embargo):
                if len(np.unique(ya[tr])) < 2:
                    continue
                m = make(p).fit(Xa[tr], ya[tr])
                s.append(brier_score_loss(ya[va], m.predict_proba(Xa[va])[:, 1]))
            scores[p] = np.mean(s) if s else np.inf
        best[name] = min(scores, key=scores.get)
    return best


def walk_forward(d: pd.DataFrame, feats: list[str], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """각 달 t 말에 다음 달 상승확률 예측. 학습에는 t-1-embargo 달까지 결과가 확정된 행만 사용."""
    mc = cfg["ml"]
    labeled = d.dropna(subset=["y"])
    idx = list(d.index)
    preds = {n: {} for n in GRIDS}
    climo = {}
    params_log = []
    fitted, params = {}, None
    for i in range(mc["min_train_months"], len(idx)):
        t = idx[i]
        cut = idx[max(0, i - 1 - mc["embargo_months"])]
        train = labeled.loc[:cut]
        step = i - mc["min_train_months"]
        if params is None or step % mc["tune_every"] == 0:
            params = tune(train, feats, mc["inner_folds"], mc["embargo_months"])
            params_log.append({"month": t, **params})
        if not fitted or step % mc["refit_every"] == 0:
            fitted = {n: GRIDS[n][0](params[n]).fit(train[feats], train["y"]) for n in GRIDS}
            base = train["y"].mean()
        for n, m in fitted.items():
            preds[n][t] = m.predict_proba(d.loc[[t], feats])[0, 1]
        climo[t] = base
    out = pd.DataFrame(preds)
    out["climatology"] = pd.Series(climo)                           # 학습 기간 상승 비율 = 아무 정보 없는 예측
    out["base_sma10"] = (d.loc[out.index, "goog_sma10_gap"] > 0).astype(float)
    out = out.join(d[["next_ret", "y"]])
    return out, pd.DataFrame(params_log)


def auc_ci(y, p, reps=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    bs = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], p[i]))
    return float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def classification_report(pred: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    ev = pred.dropna(subset=["y"])
    brier_ref = brier_score_loss(ev["y"], ev["climatology"])
    rows = []
    for c in cols:
        p = ev[c]
        hit = (p > 0.5).astype(float)
        has = p.nunique() > 1
        lo, hi = auc_ci(ev["y"], p) if has else (np.nan, np.nan)
        brier = brier_score_loss(ev["y"], p.clip(0, 1))
        rows.append({"model": c, "accuracy": accuracy_score(ev["y"], hit),
                     "balanced_accuracy": balanced_accuracy_score(ev["y"], hit),
                     "auc": roc_auc_score(ev["y"], p) if has else np.nan, "auc_lo": lo, "auc_hi": hi,
                     "brier": brier, "brier_skill": 1 - brier / brier_ref, "pred_up_ratio": hit.mean()})
    df = pd.DataFrame(rows)
    df.attrs.update(base_rate=float(ev["y"].mean()), n=len(ev), start=ev.index[0], end=ev.index[-1])
    return df


def calibration_table(pred: pd.DataFrame, cols: list[str], bins: int) -> pd.DataFrame:
    ev = pred.dropna(subset=["y"])
    rows = []
    for c in cols:
        q = pd.qcut(ev[c], bins, duplicates="drop")
        g = ev.groupby(q, observed=True).agg(pred_mean=(c, "mean"), actual_up=("y", "mean"), n=("y", "size"))
        for _, r in g.iterrows():
            rows.append({"model": c, **r.to_dict()})
    return pd.DataFrame(rows)


def position_returns(pos: pd.Series, r: pd.Series, rf: pd.Series, cost: float) -> pd.Series:
    """pos(0~1)만큼 자산, 나머지는 국채. 비중이 바뀐 만큼 비용 차감."""
    pos = pos.reindex(r.index).fillna(0)
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * r + (1 - pos) * rf.reindex(r.index).fillna(0) - turnover * cost


def timing_table(pred: pd.DataFrame, ds: Dataset, cols: list[str], cfg: dict):
    ev = pred.dropna(subset=["next_ret"])
    # 예측 시점 t의 포지션이 t+1달 수익을 받는다 → 수익 인덱스를 t+1로 맞춘다
    months = list(ds.monthly.index)
    nxt = {m: months[i + 1] for i, m in enumerate(months[:-1])}
    r = pd.Series(ev["next_ret"].to_numpy(), index=[nxt[m] for m in ev.index])
    cost = cfg["ml"]["cost_bps"] / 1e4
    rets, rows = {}, []
    for c in cols:
        pos = pd.Series((ev[c] > cfg["ml"]["threshold"]).astype(float).to_numpy(), index=r.index)
        if c == "climatology":
            pos[:] = 1.0                                             # 계속 보유
        rr = position_returns(pos, r, ds.rf, cost)
        name = "buy & hold" if c == "climatology" else c
        rets[name] = rr
        rows.append({"strategy": name, **M.summary(rr, ds.rf, 12), "avg_exposure": float(pos.mean()),
                     "switches_per_year": float(pos.diff().abs().sum() / len(pos) * 12)})
    return pd.DataFrame(rows), rets


def signal_dca(pred: pd.DataFrame, ds: Dataset, cols: list[str], cfg: dict) -> pd.DataFrame:
    p = ds.monthly.loc[pred.index[0]:pred.index[-1], ["GOOG"]]
    c = contributions(len(p), cfg["core"]["monthly_contribution_usd"], "dca")
    plain = simulate(p, {"GOOG": 1.0}, c, rf=ds.rf)
    rows = [{"strategy": "plain DCA", "final": plain.final, "irr": plain.irr}]
    for col in cols:
        sig = (pred.loc[p.index, col] > cfg["ml"]["threshold"]).to_numpy()
        sim = simulate(p, {"GOOG": 1.0}, c, rf=ds.rf, signal=sig)
        rows.append({"strategy": f"signal DCA ({col})", "final": sim.final, "irr": sim.irr})
    df = pd.DataFrame(rows)
    df["vs_plain_irr"] = df["irr"] - plain.irr
    return df


def importance(d: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    lab = d.dropna(subset=["y"])
    split = int(len(lab) * 0.7)
    tr, te = lab.iloc[:split], lab.iloc[split:]
    rf = GRIDS["random_forest"][0](3).fit(tr[feats], tr["y"])
    imp = permutation_importance(rf, te[feats], te["y"], scoring="roc_auc", n_repeats=30, random_state=SEED)
    out = pd.DataFrame({"feature": feats, "importance": imp.importances_mean, "std": imp.importances_std})
    out.attrs.update(train=(tr.index[0], tr.index[-1]), test=(te.index[0], te.index[-1]))
    return out.sort_values("importance")


# ============================================================ 2. 변동성 타기팅
def vol_targeting(ds: Dataset, cfg: dict, start: str):
    """월말에 일간 수익률 EWMA(λ=0.94)로 다음 달 변동성을 예측하고, 목표 변동성에 맞춰 비중 조절."""
    mc = cfg["ml"]
    rd = ds.daily["GOOG"].pct_change().dropna()
    ewma = (rd ** 2).ewm(alpha=1 - 0.94, adjust=False).mean()
    per = rd.index.to_period("M").astype(str)
    sigma_hat = np.sqrt(ewma.groupby(per).last() * 252)              # t달 말 예측
    realized = realized_vol_monthly(ds)
    months = list(ds.monthly.index)
    nxt = pd.Series(months[1:], index=months[:-1])
    fc = pd.DataFrame({"forecast": sigma_hat.reindex(nxt.index),
                       "realized_next": realized.reindex(nxt.values).to_numpy()}, index=nxt.index).dropna()
    fc = fc.loc[start:]
    corr = float(np.corrcoef(np.log(fc["forecast"]), np.log(fc["realized_next"]))[0, 1])
    naive_corr = float(np.corrcoef(np.log(realized.reindex(fc.index)), np.log(fc["realized_next"]))[0, 1])

    w = (mc["vol_target"] / fc["forecast"]).clip(upper=mc["vol_max_leverage"])
    r = ds.monthly["GOOG"].pct_change()
    w_next = pd.Series(w.to_numpy(), index=nxt.reindex(w.index).to_numpy())
    rr = r.reindex(w_next.index)
    cost = mc["cost_bps"] / 1e4
    vt = position_returns(w_next, rr, ds.rf, cost)
    const = position_returns(pd.Series(w_next.mean(), index=w_next.index), rr, ds.rf, cost)
    bh = position_returns(pd.Series(1.0, index=w_next.index), rr, ds.rf, 0.0)
    rets = {"buy & hold": bh, f"constant {w_next.mean():.0%} GOOG": const, "vol targeting": vt}
    tab = pd.DataFrame([{"strategy": k, **M.summary(v, ds.rf, 12)} for k, v in rets.items()])
    tab.attrs.update(forecast_corr=corr, naive_corr=naive_corr, avg_weight=float(w_next.mean()),
                     r2=corr ** 2)
    return tab, rets, fc


# ============================================================ 3. 횡단면
def cross_section(ds: Dataset, cfg: dict, start: str):
    px = ds.peers.join(ds.monthly[[c for c in ds.monthly.columns if c not in ds.peers.columns]])
    px = px.drop(columns=[c for c in ["SPY", "QQQ"] if c in px.columns])
    r = px.pct_change()
    feats = {
        "mom_12_1": px.shift(1) / px.shift(12) - 1,               # 12개월 모멘텀 (최근 1개월 제외)
        "rev_1m": r,                                               # 단기 반전
        "vol_12m": r.rolling(12).std(),
        "dd_12m": px / px.rolling(12).max() - 1,
        "sma10_gap": px / px.rolling(10).mean() - 1,
    }
    target = r.shift(-1)
    panel = pd.concat({k: v.stack() for k, v in feats.items()}, axis=1)
    panel["next_ret"] = target.stack()
    panel = panel.dropna(subset=list(feats))
    panel.index.names = ["month", "ticker"]
    # 매달 단면 순위(0~1)로 변환 → 시기별 수준 차이 제거
    ranked = panel.groupby(level=0)[list(feats)].rank(pct=True)
    ranked["y"] = panel.groupby(level=0)["next_ret"].rank(pct=True)
    ranked["next_ret"] = panel["next_ret"]
    fcols = list(feats)

    all_months = sorted(ranked.index.get_level_values(0).unique())
    pos_of = {m: i for i, m in enumerate(all_months)}
    months = [m for m in all_months if m >= start]
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    mc = cfg["ml"]
    preds = []
    fitted = None
    month_lvl = ranked.index.get_level_values(0)
    for j, m in enumerate(months):
        cut = all_months[pos_of[m] - 1 - mc["embargo_months"]]
        train = ranked[month_lvl <= cut].dropna(subset=["y"])
        if fitted is None or j % mc["refit_every"] == 0:
            fitted = clone(model).fit(train[fcols], train["y"])
        x = ranked.xs(m, level=0)
        preds.append(pd.DataFrame({"month": m, "ticker": x.index, "score_ml": fitted.predict(x[fcols]),
                                   "score_mom": x["mom_12_1"].to_numpy(), "next_ret": x["next_ret"].to_numpy()}))
    P = pd.concat(preds).dropna(subset=["next_ret"])

    n = mc["cross_section_top_n"]
    cost = mc["cost_bps"] / 1e4
    ic_rows, ls = [], {}
    for sc in ["score_ml", "score_mom"]:
        ics, longs, shorts, prev_l, prev_s, rets = [], [], [], set(), set(), []
        for m, g in P.groupby("month"):
            if len(g) < 2 * n:
                continue
            ic = spearmanr(g[sc], g["next_ret"]).statistic
            ics.append((m, ic))
            g = g.sort_values(sc)
            L, S_ = set(g["ticker"].iloc[-n:]), set(g["ticker"].iloc[:n])
            gross = g["next_ret"].iloc[-n:].mean() - g["next_ret"].iloc[:n].mean()
            turn = (len(L ^ prev_l) + len(S_ ^ prev_s)) / n         # 매매한 비중 합 (첫 달 = 2: 양쪽 전부 신규)
            rets.append((m, gross - turn * cost, gross, turn))
            prev_l, prev_s = L, S_
        ic_s = pd.Series(dict(ics))
        rr = pd.DataFrame(rets, columns=["month", "net", "gross", "turnover"]).set_index("month")
        ls[sc] = rr
        ic_rows.append({"score": sc, "months": len(ic_s), "ic_mean": ic_s.mean(), "ic_std": ic_s.std(),
                        "ic_ir_ann": ic_s.mean() / ic_s.std() * math.sqrt(12),
                        "ic_t": ic_s.mean() / ic_s.std() * math.sqrt(len(ic_s)), "ic_hit": (ic_s > 0).mean(),
                        "ls_gross_ann": rr["gross"].mean() * 12, "ls_net_ann": rr["net"].mean() * 12,
                        "ls_net_sharpe": rr["net"].mean() / rr["net"].std() * math.sqrt(12),
                        "avg_turnover": rr["turnover"].mean(), "_ic": ic_s})
    return pd.DataFrame(ic_rows), ls, P
