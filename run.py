"""전체 분석 실행: 백테스트 → 위험·유의성 → 견고성 → 원화 → 머신러닝 → 그림·리포트.

    python run.py                      # data/ 스냅샷으로 실행 (재현용, 인터넷 불필요)
    python run.py --source yfinance    # 최신 데이터 다운로드 후 실행
    python run.py --skip-ml            # 머신러닝 제외 (빠른 실행, 약 10초)
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import pandas as pd
import yaml

from quantgoog import analysis, charts, data, ml, report
from quantgoog import robustness as rob
from quantgoog import stats as S

ROOT = Path(__file__).resolve().parent


def log(msg, t0):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", choices=["snapshot", "yfinance"])
    ap.add_argument("--skip-ml", action="store_true")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))
    if a.source:
        cfg["data"]["source"] = a.source
    out = ROOT / a.out
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ds = data.load(cfg, ROOT)
    log(f"데이터 {ds.info['monthly_range']} (제외한 미완성 달: {ds.info['dropped_incomplete_month']})", t0)

    R = {"cfg": copy.deepcopy(cfg), "info": ds.info}
    bt, curves = analysis.core_backtest(ds, cfg)
    R["backtest"] = bt
    R["asset_risk"] = analysis.asset_risk(ds, cfg)
    R["sig"] = analysis.significance(ds, cfg)
    R["krw"] = analysis.krw_results(ds, cfg)
    log("백테스트·위험·유의성·원화 완료", t0)

    grid = rob.weight_rebalance_grid(ds, cfg)
    R["grid"] = grid
    R["sub"] = rob.subperiods(ds, cfg)
    R["roll_summary"], roll_detail = rob.rolling_starts(ds, cfg)
    R["uni_rows"], R["uni_summary"] = rob.universe_test(ds, cfg)
    log("견고성·유니버스 완료", t0)

    trials = {}
    for (y, name), sim in curves.items():
        if y == max(cfg["core"]["periods_years"]):
            trials[name] = sim.twr
    for _, r in grid[grid.period == f"{max(cfg['robustness']['periods_years'])}y"].iterrows():
        trials[f"GOOG{r.goog_weight:.0%}/SPY, {r.rebalance}"] = r["_twr"]

    if not a.skip_ml:
        d, feats = ml.dataset(ds)
        pred, plog = ml.walk_forward(d, feats, cfg)
        log("머신러닝 워크포워드 완료", t0)
        models = list(ml.GRIDS)
        cols = models + ["climatology", "base_sma10"]
        R["ml_models"] = models
        R["ml_class"] = ml.classification_report(pred, cols)
        R["ml_params"] = plog
        calib = ml.calibration_table(pred, models, cfg["ml"]["calibration_bins"])
        R["ml_timing"], timing_rets = ml.timing_table(pred, ds, cols, cfg)
        R["ml_dca"] = ml.signal_dca(pred, ds, models + ["base_sma10"], cfg)
        R["vt_table"], vt_rets, fc = ml.vol_targeting(ds, cfg, pred.index[0])
        cs, ls, P = ml.cross_section(ds, cfg, pred.index[0])
        R["cs"] = cs.drop(columns="_ic")
        imp = ml.importance(d, feats)
        for k, v in timing_rets.items():
            trials[f"timing: {k}"] = v
        for k, v in vt_rets.items():
            trials[f"vol: {k}"] = v

        pred.to_csv(out / "ml_predictions.csv", float_format="%.4f")
        plog.to_csv(out / "ml_tuning_log.csv", index=False)
        calib.to_csv(out / "ml_calibration.csv", index=False)
        P.to_csv(out / "ml_cross_section_scores.csv", index=False, float_format="%.5f")
        for k in ["ml_class", "ml_timing", "ml_dca", "vt_table", "cs"]:
            R[k].to_csv(out / f"{k}.csv", index=False)
        imp.to_csv(out / "ml_feature_importance.csv", index=False)

        charts.calibration(calib, R["ml_class"].attrs["base_rate"], fig / "ml_calibration.png")
        charts.cum_returns(timing_rets, "GOOG timing: hold when P(up) > threshold, else T-bills (out-of-sample, after costs)",
                           fig / "ml_timing.png")
        charts.vol_forecast(fc, R["vt_table"].attrs["forecast_corr"], fig / "ml_vol_forecast.png")
        charts.cumulative_ic({"ridge model": cs.set_index("score").loc["score_ml", "_ic"],
                              "12-1 momentum": cs.set_index("score").loc["score_mom", "_ic"]}, fig / "ml_cross_section_ic.png")
        charts.importance(imp, fig / "ml_feature_importance.png")
        log("머신러닝 분석 완료", t0)

    # 여러 전략 시험 보정 (공통 기간에서)
    common = None
    for r in trials.values():
        common = r.dropna().index if common is None else common.intersection(r.dropna().index)
    tr = {k: v.reindex(common) for k, v in trials.items()}
    ex_sr = {k: (v - ds.rf.reindex(common)).mean() / (v - ds.rf.reindex(common)).std() for k, v in tr.items()}
    chosen = max(ex_sr, key=ex_sr.get)
    dsr = S.deflated_sharpe(list(tr.values()), tr[chosen], ds.rf)
    R["dsr"] = {**dsr, "chosen": chosen, "sr_ann": ex_sr[chosen] * 12 ** 0.5, "window": (common[0], common[-1])}
    # 더 중요한 질문: SPY를 이긴 것이 운이 아닌가? → SPY 대비 초과수익(액티브 수익)으로 같은 보정
    spy_r = tr["SPY DCA"]
    act = {k: v - spy_r for k, v in tr.items() if k != "SPY DCA"}
    zero = pd.Series(0.0, index=common)
    ir = {k: v.mean() / v.std() for k, v in act.items() if v.std() > 0}
    chosen_a = max(ir, key=ir.get)
    dsr_a = S.deflated_sharpe([act[k] for k in ir], act[chosen_a], zero)
    R["dsr_active"] = {**dsr_a, "chosen": chosen_a, "ir_ann": ir[chosen_a] * 12 ** 0.5}
    pd.Series(ex_sr).mul(12 ** 0.5).sort_values(ascending=False).rename("sharpe_ann").to_csv(out / "all_trials_sharpe.csv")

    # 표 저장
    bt.to_csv(out / "backtest_results.csv", index=False)
    R["asset_risk"].to_csv(out / "risk_stats.csv", index=False)
    for k in ["sharpe_ci", "sharpe_diff", "capm", "capm_sub"]:
        R["sig"][k].to_csv(out / f"stats_{k}.csv", index=False)
    R["krw"].to_csv(out / "krw_results.csv", index=False)
    grid.drop(columns="_twr").to_csv(out / "robustness_grid.csv", index=False)
    R["sub"].to_csv(out / "robustness_subperiods.csv", index=False)
    R["roll_summary"].to_csv(out / "robustness_rolling_summary.csv", index=False)
    roll_detail.to_csv(out / "robustness_rolling_detail.csv", index=False)
    R["uni_rows"].to_csv(out / "universe_irr.csv", index=False)
    R["uni_summary"].to_csv(out / "universe_summary.csv", index=False)

    # 그림
    names = ["GOOG DCA", "SPY DCA", "QQQ DCA", "GOOG50/SPY50 DCA, annual rebal"]
    for y in cfg["core"]["periods_years"]:
        s = bt[bt.period == f"{y}y"].iloc[0]
        charts.growth({n: curves[(y, n)] for n in names}, names,
                      f"${cfg['core']['monthly_contribution_usd']:,}/month DCA, {s.start} ~ {s.end} ({y}y)", fig / f"growth_{y}y.png")
    w0, _ = R["sig"]["window"]
    dwin = ds.daily[ds.daily.index.to_period("M").astype(str) >= w0]
    charts.underwater(dwin, fig / "drawdown_daily.png")
    rm = ds.monthly.loc[w0:].pct_change().iloc[1:]
    charts.rolling_sharpe(rm, ds.rf, 36, fig / "rolling_sharpe_36m.png")
    charts.return_dist(rm, fig / "return_dist.png")
    charts.heatmaps(grid, "20y", fig / "robustness_heatmap_20y.png")
    charts.rolling_irr(roll_detail, "10y", names, fig / "rolling_irr_10y.png")
    charts.universe(R["uni_rows"], R["uni_summary"], fig / "universe_rank.png")

    if not a.skip_ml:
        (out / "REPORT.md").write_text(report.build(R), encoding="utf-8")
    data.write_manifest(out / "run_manifest.json", cfg, ds.info)
    log(f"완료 → {out / 'REPORT.md'}", t0)

    b = bt[bt.period == "10y"][["strategy", "final", "annualized", "mdd", "sharpe"]]
    print("\n10년 결과\n" + b.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print(f"\n샤프 최고 전략({R['dsr']['chosen']})의 Deflated Sharpe: {R['dsr']['dsr']:.1%} (시험한 전략 {R['dsr']['n_trials']}개)")
    print(f"SPY 대비 최고 전략({R['dsr_active']['chosen']})의 Deflated 정보비율: {R['dsr_active']['dsr']:.1%}")


if __name__ == "__main__":
    main()
