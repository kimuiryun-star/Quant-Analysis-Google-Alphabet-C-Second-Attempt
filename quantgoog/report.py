"""output/REPORT.md 생성. 문장 속 숫자는 모두 이번 실행 결과에서 채운다."""
from __future__ import annotations

import pandas as pd


def pct(v, d=1):
    return "–" if pd.isna(v) else f"{v * 100:.{d}f}%"


def num(v, d=2):
    return "–" if pd.isna(v) else f"{v:.{d}f}"


def money(v):
    if pd.isna(v):
        return "–"
    return f"${v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"${v:,.0f}"


def pp(v):
    return "–" if pd.isna(v) else f"{v * 100:+.1f}%p"


def krw(v):
    return f"{v / 1e8:,.2f}억원" if abs(v) >= 1e8 else f"{v / 1e4:,.0f}만원"


def table(df: pd.DataFrame, fmt: dict, headers: dict | None = None) -> str:
    cols = list(fmt)
    headers = headers or {}
    h = "| " + " | ".join(headers.get(c, c) for c in cols) + " |"
    sep = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"
    lines = [h, sep]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt[c](r[c]) if fmt[c] else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build(R: dict) -> str:
    info, cfg = R["info"], R["cfg"]
    bt, ar, sg, kr = R["backtest"], R["asset_risk"], R["sig"], R["krw"]
    grid, sub, roll_s, uni_r, uni_s = R["grid"], R["sub"], R["roll_summary"], R["uni_rows"], R["uni_summary"]
    dsr = R["dsr"]
    L = []
    w0, w1 = sg["window"]

    # ---------------- 핵심 결론
    g20 = bt[(bt.period == "20y") & (bt.strategy == "GOOG DCA")].iloc[0]
    s20 = bt[(bt.period == "20y") & (bt.strategy == "SPY DCA")].iloc[0]
    diff = sg["sharpe_diff"].set_index("pair")
    capm_m = sg["capm"][(sg["capm"].ticker == "GOOG") & (sg["capm"].freq == "monthly")].iloc[0]
    u06 = uni_s.iloc[0]
    L.append("# GOOG 적립식·리밸런싱·머신러닝 백테스트 리포트\n")
    L.append(f"> 데이터 {info['monthly_range'][0]} ~ {info['monthly_range'][1]} (월말 기준, 일간 {info['daily_range'][1]}까지) · "
             f"`python run.py`로 자동 생성 · 설정 `config.yaml` · 실행 기록 `output/run_manifest.json`\n")
    L.append("## 핵심 결론\n")
    sr_sig = diff.loc["GOOG - SPY", "p_bootstrap"] < 0.05
    a_sig = capm_m.alpha_p < 0.05
    head1 = ("수익도, 위험 대비 성과도 지수보다 통계적으로 나았습니다." if sr_sig else
             "수익은 컸지만, 위험을 감안하면 지수와 통계적으로 구분되지 않습니다.")
    L.append(f"1. **{head1}** 20년 적립식 IRR은 GOOG {pct(g20.annualized)}, "
             f"SPY {pct(s20.annualized)}였고, 샤프비율 차이(GOOG−SPY)는 {num(diff.loc['GOOG - SPY','diff'])} "
             f"(95% 구간 {num(diff.loc['GOOG - SPY','lo'])} ~ {num(diff.loc['GOOG - SPY','hi'])}, p={num(diff.loc['GOOG - SPY','p_bootstrap'])})입니다. "
             f"SPY 대비 연 알파 {pct(capm_m.alpha_ann)}(t={num(capm_m.alpha_t)}, p={num(capm_m.alpha_p)})는 5% 수준에서 "
             f"{'유의합니다' if a_sig else '유의하지 않습니다'}.")
    L.append(f"2. **'구글을 고른 것' 자체가 결과의 대부분입니다.** {u06['asof']} 당시 시가총액 상위 {u06.n_names}개에 같은 규칙을 적용하면 "
             f"GOOG는 {u06.goog_rank}위였고, 중앙값 종목의 IRR은 {pct(u06.median_irr)}로 SPY({pct(u06.spy_irr)})보다 낮았습니다. "
             f"상위 종목 중 SPY를 이긴 비율은 {pct(u06.share_beating_spy, 0)}입니다.")
    ml_rep = R["ml_class"]
    best_auc = ml_rep[ml_rep.model.isin(R["ml_models"])]["auc"].max()
    vt = R["vt_table"]
    vt_bh = vt[vt.strategy == "buy & hold"].iloc[0]
    vt_vt = vt[vt.strategy == "vol targeting"].iloc[0]
    best = ml_rep[ml_rep.model.isin(R["ml_models"])].sort_values("auc").iloc[-1]
    dir_ok = best.auc_lo > 0.5
    L.append(f"3. **머신러닝으로 다음 달 방향은 {'어느 정도 예측됐고' if dir_ok else '예측되지 않았고'}"
             f"(최고 AUC {num(best_auc)}, 95% 구간 {num(best.auc_lo)}~{num(best.auc_hi)}), 변동성은 예측됐습니다(상관 {num(vt.attrs['forecast_corr'])}).** "
             f"변동성 타기팅은 최대낙폭을 {pct(vt_bh.mdd, 0)} → {pct(vt_vt.mdd, 0)}로 바꿨고, 샤프비율은 {num(vt_bh.sharpe)} → {num(vt_vt.sharpe)}였습니다. "
             f"즉 수익을 늘리는 도구라기보다 위험을 줄이는 도구입니다.\n")

    # ---------------- 데이터와 방법
    q = info["quality"]
    L.append("## 1. 데이터와 방법\n")
    L.append(f"- **가격**: Yahoo Finance 수정종가(배당·분할 반영). 일간 데이터에서 월말 값을 만듦. "
             f"마지막 달({info['dropped_incomplete_month'] or '없음'})은 월말까지 거래되지 않아 제외.")
    L.append("- **무위험 수익률**: 미국 13주 국채 금리(^IRX). 전월 말 금리를 이번 달에 적용. 샤프비율·알파는 이 값을 뺀 초과수익 기준이고, 현금으로 대기하는 돈도 이 이자를 받음.")
    L.append(f"- **데이터 점검**: 원/달러 환율에서 범위를 벗어난 값이나 빠진 달 {len(q['usdkrw_fixed_months'])}개를 앞뒤 값으로 보간 "
             f"(목록은 실행 기록에 있음). 가장 큰 일간 변동: " +
             ", ".join(f"{t} {pct(v['max_abs_daily_return'])}({v['max_abs_daily_return_date']})" for t, v in q["prices"].items()) + ".")
    L.append("- **재현성**: 데이터 파일의 SHA-256, 패키지 버전, 설정 전체를 `output/run_manifest.json`에 기록. 기본 실행은 `data/` 폴더의 고정 스냅샷 사용.")
    L.append(f"- **시험한 전략 수**: 이 리포트에서 비교한 전략·설정은 총 {dsr['n_trials']}개입니다. 가장 좋은 것을 고르는 과정의 운은 4장의 Deflated Sharpe Ratio로 보정합니다.\n")

    # ---------------- 백테스트
    L.append("## 2. 적립식 백테스트 (월 $" + f"{cfg['core']['monthly_contribution_usd']:,}" + ")\n")
    for p in cfg["core"]["periods_years"]:
        b = bt[bt.period == f"{p}y"]
        L.append(f"**{p}년 ({b.start.iloc[0]} ~ {b.end.iloc[0]})**\n")
        L.append(table(b, {"strategy": None, "invested": money, "final": money, "annualized": pct,
                           "annualized_type": None, "mdd": pct, "sharpe": num, "sortino": num},
                       {"strategy": "전략", "invested": "원금", "final": "평가금액", "annualized": "연환산",
                        "annualized_type": "기준", "mdd": "최대낙폭", "sharpe": "샤프", "sortino": "소르티노"}) + "\n")
    L.append("![growth](figures/growth_10y.png)\n")
    L.append("연환산: 거치식은 CAGR, 적립식은 IRR. 최대낙폭·샤프·소르티노는 입금 효과를 뺀 시간가중 수익률 기준.\n")

    # ---------------- 위험
    L.append(f"## 3. 위험 지표 ({w0} ~ {w1})\n")
    L.append(table(ar, {"ticker": None, "freq": None, "cagr": pct, "vol": pct, "sharpe": num, "sortino": num, "mdd": pct,
                        "longest_underwater": lambda v: f"{int(v)}", "cvar_5": pct, "skew": num, "excess_kurt": num},
                   {"ticker": "종목", "freq": "주기", "cagr": "연수익", "vol": "연변동성", "sharpe": "샤프", "sortino": "소르티노",
                    "mdd": "최대낙폭", "longest_underwater": "최장 회복기간(월간=개월, 일간=거래일)", "cvar_5": "CVaR 5%",
                    "skew": "왜도", "excess_kurt": "초과첨도"}) + "\n")
    L.append("- 일간 기준 최대낙폭이 월간보다 큽니다. 월말 값만 보면 장중·월중 바닥을 놓칩니다.")
    L.append("- 일간 초과첨도가 크다는 것은 정규분포보다 극단적인 날이 훨씬 자주 온다는 뜻입니다.\n")
    L.append("![drawdown](figures/drawdown_daily.png)\n![rolling sharpe](figures/rolling_sharpe_36m.png)\n![dist](figures/return_dist.png)\n")

    # ---------------- 유의성
    L.append("## 4. 통계적 유의성\n")
    L.append(f"**샤프비율 95% 신뢰구간** (블록 길이 {cfg['stats']['block_length']}개월 블록 부트스트랩, {cfg['stats']['bootstrap_reps']:,}회)\n")
    L.append(table(sg["sharpe_ci"], {"ticker": None, "sharpe": num, "lo": num, "hi": num},
                   {"ticker": "종목", "sharpe": "샤프", "lo": "하한", "hi": "상한"}) + "\n")
    L.append("**샤프비율 차이 검정** (짝지은 블록 부트스트랩 + Jobson–Korkie/Memmel 검정)\n")
    L.append(table(sg["sharpe_diff"], {"pair": None, "diff": num, "lo": num, "hi": num, "p_bootstrap": num, "p_jk": num},
                   {"pair": "비교", "diff": "차이", "lo": "하한", "hi": "상한", "p_bootstrap": "p (부트스트랩)", "p_jk": "p (JK)"}) + "\n")
    L.append("**SPY 대비 CAPM 회귀** (초과수익 기준, Newey–West 표준오차)\n")
    L.append(table(sg["capm"], {"ticker": None, "freq": None, "alpha_ann": pct, "alpha_t": num, "alpha_p": num,
                                "beta": num, "r2": num, "info_ratio": num},
                   {"ticker": "종목", "freq": "주기", "alpha_ann": "연 알파", "alpha_t": "t", "alpha_p": "p",
                    "beta": "베타", "r2": "R²", "info_ratio": "정보비율"}) + "\n")
    L.append("**GOOG 알파의 시기별 안정성**\n")
    L.append(table(sg["capm_sub"], {"subperiod": None, "start": None, "end": None, "alpha_ann": pct, "alpha_t": num,
                                    "beta": num, "n": lambda v: f"{int(v)}"},
                   {"subperiod": "구간", "start": "시작", "end": "끝", "alpha_ann": "연 알파", "alpha_t": "t", "beta": "베타", "n": "개월"}) + "\n")
    L.append(f"**여러 전략을 시험한 것에 대한 보정 (Deflated Sharpe Ratio)**: 공통 기간 {dsr['window'][0]} ~ {dsr['window'][1]}에서 "
             f"{dsr['n_trials']}개 전략 중 샤프비율이 가장 높은 것은 **{dsr['chosen']}** (연 샤프 {num(dsr['sr_ann'])})입니다. "
             f"이 값이 0보다 클 확률(PSR)은 {pct(dsr['psr_vs_zero'])}이지만, {dsr['n_trials']}개 중 최고를 골랐다는 점을 보정한 "
             f"DSR은 {pct(dsr['dsr'])}입니다. 다만 시험한 전략이 모두 주식을 들고 있어서 서로 비슷하므로, 이 값은 "
             f"'샤프비율이 0보다 크다'는 것만 확인해 줍니다.\n")
    da = R["dsr_active"]
    L.append(f"더 중요한 질문은 **SPY를 이긴 것이 운이 아닌가**입니다. SPY 적립식 대비 초과수익으로 같은 보정을 하면, "
             f"정보비율이 가장 높은 **{da['chosen']}** (연 {num(da['ir_ann'])})의 DSR은 **{pct(da['dsr'])}**"
             f"(보정 전 PSR {pct(da['psr_vs_zero'])})입니다. 보통 95% 이상이어야 '운이 아니다'라고 봅니다.\n")

    # ---------------- 견고성
    L.append("## 5. 견고성\n")
    L.append("**비중 × 리밸런싱 주기** (20년, 나머지는 SPY)\n")
    L.append("![heatmap](figures/robustness_heatmap_20y.png)\n")
    g = grid[grid.period == "20y"]
    L.append(f"- 리밸런싱 주기에 따른 IRR 차이는 최대 {pct(g.groupby('goog_weight')['irr'].agg(lambda x: x.max() - x.min()).max(), 2)}p로 작습니다. "
             "결론이 특정 설정에 기대지 않습니다. 비중이 결과를 좌우합니다.\n")
    L.append("**시장 국면별** (월간)\n")
    L.append(table(sub, {"subperiod": None, "ticker": None, "total_return": pct, "vol": pct, "mdd": pct, "sharpe": num},
                   {"subperiod": "구간", "ticker": "종목", "total_return": "누적수익", "vol": "연변동성", "mdd": "최대낙폭", "sharpe": "샤프"}) + "\n")
    L.append("**모든 시작 시점** (적립식 IRR 분포)\n")
    L.append(table(roll_s, {"window": None, "strategy": None, "n_windows": lambda v: f"{int(v)}", "irr_min": pct,
                            "irr_p10": pct, "irr_median": pct, "irr_max": pct, "loss_prob": pct, "beats_spy_share": pct},
                   {"window": "기간", "strategy": "전략", "n_windows": "구간 수", "irr_min": "최저", "irr_p10": "하위10%",
                    "irr_median": "중앙값", "irr_max": "최고", "loss_prob": "손실 확률", "beats_spy_share": "SPY보다 나은 비율"}) + "\n")
    L.append("![rolling irr](figures/rolling_irr_10y.png)\n")
    L.append("**선택 편향 점검: 그 당시 시가총액 상위 20개에 같은 규칙 적용**\n")
    L.append(table(uni_s, {"asof": None, "end": None, "n_names": lambda v: f"{int(v)}", "goog_rank": lambda v: f"{int(v)}",
                           "goog_irr": pct, "median_irr": pct, "spy_irr": pct, "equal_weight_irr": pct, "share_beating_spy": pct},
                   {"asof": "기준 시점", "end": "끝", "n_names": "종목 수", "goog_rank": "GOOG 순위", "goog_irr": "GOOG IRR",
                    "median_irr": "중앙값 IRR", "spy_irr": "SPY IRR", "equal_weight_irr": "20개 동일비중", "share_beating_spy": "SPY 이긴 비율"}) + "\n")
    L.append("![universe](figures/universe_rank.png)\n")
    L.append("종목 목록은 연말 공개 순위를 바탕으로 한 근사치이며 `config.yaml`에서 바꿀 수 있습니다. 지금도 거래되는 종목만 데이터가 있어 "
             "생존 편향이 일부 남고, 분사(예: GE)가 있었던 종목은 수정주가 처리가 불완전할 수 있습니다.\n")

    # ---------------- KRW
    k = cfg["krw"]
    L.append(f"## 6. 원화 투자자 기준 (월 {krw(k['monthly_contribution_krw'])})\n")
    L.append(f"가정: 매수·매도 수수료 {pct(k['commission'], 2)}, 환전 스프레드 {pct(k['fx_spread'], 2)}(양방향), 마지막 달 전량 매도 후 "
             f"양도소득세 {pct(k['capital_gains_tax'], 0)}(공제 {krw(k['annual_deduction_krw'])}). 리밸런싱 전략은 매년 과세가 생겨 제외.\n")
    L.append(table(kr, {"period": None, "strategy": None, "usd_annualized": pct, "irr_krw_no_costs": pct,
                        "irr_krw_after_costs": pct, "irr_krw_after_tax": pct, "fx_effect": pp, "cost_drag": pp, "tax_drag": pp,
                        "final_krw_after_tax": krw},
                   {"period": "기간", "strategy": "전략", "usd_annualized": "달러 기준", "irr_krw_no_costs": "원화(비용 전)",
                    "irr_krw_after_costs": "원화(비용 후)", "irr_krw_after_tax": "원화(세후)", "fx_effect": "환율 효과",
                    "cost_drag": "비용 효과", "tax_drag": "세금 효과", "final_krw_after_tax": "세후 평가액"}) + "\n")

    # ---------------- ML
    mc = cfg["ml"]
    L.append("## 7. 머신러닝\n")
    L.append(f"**설계**: 워크포워드(매 {mc['refit_every']}개월 재학습, 첫 학습 {mc['min_train_months']}개월). "
             f"{mc['tune_every']}개월마다 학습 구간 안에서 시간 순서 {mc['inner_folds']}겹 교차검증(검증 직전 {mc['embargo_months']}개월 제외)으로 "
             f"하이퍼파라미터를 Brier 점수 기준으로 다시 고름. 매매 비용 {mc['cost_bps']}bp, 현금은 국채 이자.\n")
    L.append(f"### 7.1 방향 예측 (표본 밖 {ml_rep.attrs['start']} ~ {ml_rep.attrs['end']}, {ml_rep.attrs['n']}개월, 실제 상승 비율 {pct(ml_rep.attrs['base_rate'])})\n")
    L.append(table(ml_rep, {"model": None, "accuracy": pct, "auc": num, "auc_lo": num, "auc_hi": num, "brier": lambda v: f"{v:.3f}",
                            "brier_skill": pct, "pred_up_ratio": pct},
                   {"model": "모델", "accuracy": "정확도", "auc": "AUC", "auc_lo": "AUC 하한", "auc_hi": "AUC 상한",
                    "brier": "Brier", "brier_skill": "Brier skill", "pred_up_ratio": "상승 예측 비율"}) + "\n")
    tuned = R["ml_params"]
    L.append(f"- climatology = 학습 기간의 상승 비율을 그대로 쓰는 '정보 없는' 예측. Brier skill이 음수면 이것보다 못하다는 뜻. "
             "climatology의 AUC가 0.5에서 벗어나는 것은 상승 비율 자체가 시기마다 달라진다(비정상성)는 신호입니다.")
    from .ml import GRIDS
    most_reg = {"logistic": min(GRIDS["logistic"][1]), "random_forest": min(GRIDS["random_forest"][1]),
                "grad_boost": min(GRIDS["grad_boost"][1])}
    share = float((tuned[list(most_reg)] == pd.Series(most_reg)).all(axis=1).mean())
    L.append(f"- 내부 교차검증으로 {len(tuned)}번 하이퍼파라미터를 골랐고, 그중 {pct(share, 0)}에서 세 모델 모두 가장 규제가 강한 설정"
             f"(로지스틱 C={most_reg['logistic']}, 랜덤포레스트 깊이 {most_reg['random_forest']}, 부스팅 학습률 {most_reg['grad_boost']})을 골랐습니다. "
             "이 비율이 높을수록 데이터가 '특징을 덜 믿을수록 낫다'고 말하는 것입니다.\n")
    L.append("![calibration](figures/ml_calibration.png)\n")
    tt = R["ml_timing"]
    L.append("**신호대로 보유/국채 전환**\n")
    L.append(table(tt, {"strategy": None, "cagr": pct, "vol": pct, "sharpe": num, "mdd": pct, "avg_exposure": pct, "switches_per_year": num},
                   {"strategy": "전략", "cagr": "연수익", "vol": "연변동성", "sharpe": "샤프", "mdd": "최대낙폭",
                    "avg_exposure": "평균 보유 비중", "switches_per_year": "연 전환 횟수"}) + "\n")
    L.append("![ml timing](figures/ml_timing.png)\n")
    sd = R["ml_dca"]
    L.append("**신호로 매수 시점만 조절한 적립식** (같은 돈, 대기 현금은 국채 이자)\n")
    L.append(table(sd, {"strategy": None, "final": money, "irr": pct, "vs_plain_irr": lambda v: f"{v * 100:+.2f}%p"},
                   {"strategy": "전략", "final": "평가금액", "irr": "IRR", "vs_plain_irr": "일반 적립 대비"}) + "\n")
    L.append("### 7.2 변동성 타기팅\n")
    L.append(f"월말 일간 수익률의 EWMA(λ=0.94)로 다음 달 변동성을 예측하고 목표 {pct(mc['vol_target'], 0)}에 맞춰 GOOG 비중을 조절(레버리지 없음). "
             f"예측-실제 상관 {num(vt.attrs['forecast_corr'])} (R² {num(vt.attrs['r2'])}); 단순히 이번 달 변동성을 쓰는 방법은 {num(vt.attrs['naive_corr'])}. "
             f"공정 비교를 위해 평균 비중({pct(vt.attrs['avg_weight'], 0)})을 고정으로 들고 가는 전략도 넣었습니다.\n")
    L.append(table(vt, {"strategy": None, "cagr": pct, "vol": pct, "sharpe": num, "sortino": num, "mdd": pct, "cvar_5": pct},
                   {"strategy": "전략", "cagr": "연수익", "vol": "연변동성", "sharpe": "샤프", "sortino": "소르티노", "mdd": "최대낙폭", "cvar_5": "CVaR 5%"}) + "\n")
    L.append("![vol forecast](figures/ml_vol_forecast.png)\n")
    cs = R["cs"]
    L.append("### 7.3 횡단면: 대형주 중 다음 달 상대적으로 더 오를 종목\n")
    L.append(f"두 시점의 상위 20개를 합친 대형주(매달 데이터 있는 종목)를 대상으로, 매달 특징을 순위로 바꿔 릿지 회귀로 다음 달 수익 순위를 예측. "
             f"상위 {mc['cross_section_top_n']}개 매수·하위 {mc['cross_section_top_n']}개 매도, 비용 {mc['cost_bps']}bp. 비교 기준은 12-1개월 모멘텀.\n")
    L.append(table(cs, {"score": None, "months": lambda v: f"{int(v)}", "ic_mean": lambda v: f"{v:.3f}", "ic_ir_ann": num, "ic_t": num,
                        "ic_hit": pct, "ls_gross_ann": pct, "ls_net_ann": pct, "ls_net_sharpe": num, "avg_turnover": num},
                   {"score": "점수", "months": "개월", "ic_mean": "평균 IC", "ic_ir_ann": "IC-IR(연)", "ic_t": "t",
                    "ic_hit": "IC>0 비율", "ls_gross_ann": "롱숏(비용 전)", "ls_net_ann": "롱숏(비용 후)",
                    "ls_net_sharpe": "롱숏 샤프", "avg_turnover": "월 회전율"}) + "\n")
    L.append("![ic](figures/ml_cross_section_ic.png)\n")
    L.append("종목이 20여 개뿐이라 실무 기준(수백~수천 종목)보다 훨씬 작고, 현재 살아 있는 대형주로 구성돼 생존 편향이 있습니다. "
             "IC가 0 근처이고 t값이 2보다 작으면 신호가 없다고 봅니다.\n")
    L.append("![importance](figures/ml_feature_importance.png)\n")

    # ---------------- 한계
    L.append("## 8. 한계와 다루지 않은 것\n")
    L.append("- **기업 분석 없음**: 사업 부문별 실적, 현금흐름할인(DCF)·멀티플 가치평가, 실적 추정치 변화, 촉매 일정은 다루지 않았습니다. "
             "유료 재무 데이터(Bloomberg, FactSet, S&P Capital IQ 등)가 필요합니다.")
    L.append("- **데이터**: 무료 Yahoo Finance. 과거 값이 소급 수정될 수 있어 스냅샷과 해시로 고정했습니다. 상장폐지 종목 데이터가 없습니다.")
    L.append("- **세금 단순화**: 원화 분석은 마지막 달 한 번에 매도·과세한다고 가정했습니다. 또 수정주가는 배당을 세금 없이 재투자한다고 가정하므로, 미국 배당 원천징수(15%)만큼 수익이 조금 과대평가됩니다(배당수익률 1~2% 기준 연 0.2~0.3%p 수준).")
    L.append("- **표본 크기**: 월간 약 260개. 신뢰구간이 넓은 것은 이 때문이며, 그 자체가 결론의 일부입니다.\n")
    L.append("> 교육·연구 목적의 분석입니다. 투자 권유가 아니며, 과거 수익률은 미래를 보장하지 않습니다.\n")
    return "\n".join(L)
