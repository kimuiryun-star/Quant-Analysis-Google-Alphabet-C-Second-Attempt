"""포트폴리오 시뮬레이션 엔진: 적립식/거치식, 리밸런싱, 현금 이자, 매매 신호, 수수료, 원화 과세."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import irr_annual

REBAL_MONTHS = {
    "none": set(),
    "monthly": set(range(1, 13)),
    "quarterly": {3, 6, 9, 12},
    "annual": {12},
}


@dataclass
class SimResult:
    curve: pd.DataFrame       # value, invested, cash (월말, 입금·매매 후)
    twr: pd.Series            # 입금 효과를 뺀 월간 시간가중 수익률
    cashflows: np.ndarray     # 투자자 관점 현금흐름 (마지막 달에 평가액 포함)

    @property
    def final(self) -> float:
        return float(self.curve["value"].iloc[-1])

    @property
    def invested(self) -> float:
        return float(self.curve["invested"].iloc[-1])

    @property
    def irr(self) -> float:
        return irr_annual(self.cashflows)


def contributions(n: int, amount: float, mode: str) -> np.ndarray:
    c = np.zeros(n)
    if mode == "lump":
        c[0] = amount * n
    elif mode == "dca":
        c[:] = amount
    else:
        raise ValueError(mode)
    return c


def simulate(prices: pd.DataFrame, weights: dict[str, float], contrib: np.ndarray,
             rf: pd.Series | None = None, rebalance: str = "none", signal: np.ndarray | None = None,
             commission: float = 0.0) -> SimResult:
    """
    prices: 월말 가격 (index 'YYYY-MM', 열 = 종목)
    contrib: 각 월말 입금액
    signal: 월별 bool. False인 달은 매수하지 않고 현금으로 대기 (None이면 항상 매수)
    rebalance: none | monthly | quarterly | annual (해당 월말에 목표 비중으로 조정)
    현금은 rf(월간 무위험 수익률)만큼 이자를 받는다.
    """
    tick = list(weights)
    w = np.array([weights[t] for t in tick], dtype=float)
    w = w / w.sum()
    P = prices[tick].to_numpy(dtype=float)
    months = list(prices.index)
    n = len(months)
    rfa = np.zeros(n) if rf is None else rf.reindex(prices.index).fillna(0.0).to_numpy()
    sig = np.ones(n, dtype=bool) if signal is None else np.asarray(signal, dtype=bool)
    rb = REBAL_MONTHS[rebalance]

    units = np.zeros(len(tick))
    cash = 0.0
    invested = 0.0
    out = np.zeros((n, 3))
    twr = np.full(n, np.nan)
    prev_value = 0.0
    for t in range(n):
        if t > 0:
            cash *= 1 + rfa[t]
        hold = units @ P[t]
        value_before = hold + cash
        if t > 0 and prev_value > 0:
            twr[t] = value_before / prev_value - 1

        cash += contrib[t]
        invested += contrib[t]
        if sig[t] and cash > 0:
            buy = cash * (1 - commission)
            units += buy * w / P[t]
            cash = 0.0

        if t > 0 and int(months[t][5:7]) in rb and len(tick) > 1:
            hold = units @ P[t]
            target = hold * w
            traded = np.abs(target - units * P[t]).sum()
            hold_after = hold - traded * commission
            units = hold_after * w / P[t]

        value = units @ P[t] + cash
        out[t] = (value, invested, cash)
        prev_value = value

    curve = pd.DataFrame(out, index=prices.index, columns=["value", "invested", "cash"])
    cf = -contrib.astype(float).copy()
    cf[-1] += out[-1, 0]
    return SimResult(curve, pd.Series(twr, index=prices.index).iloc[1:], cf)


def krw_single_asset(price_usd: pd.Series, usdkrw: pd.Series, mode: str, monthly_krw: float,
                     commission: float, fx_spread: float, tax_rate: float, deduction_krw: float) -> dict:
    """원화로 매달(또는 첫 달 일괄) 환전·매수하고 마지막 달에 전량 매도·환전·과세했을 때의 결과."""
    fx = usdkrw.reindex(price_usd.index).ffill().bfill().to_numpy()
    p = price_usd.to_numpy(dtype=float)
    c = contributions(len(p), monthly_krw, mode)
    usd_in = c / (fx * (1 + fx_spread))
    units = np.sum(usd_in * (1 - commission) / p)
    gross_usd = units * p[-1] * (1 - commission)
    gross_krw = gross_usd * fx[-1] * (1 - fx_spread)
    cost_krw = c.sum()
    gain = gross_krw - cost_krw
    tax = max(0.0, gain - deduction_krw) * tax_rate
    net_krw = gross_krw - tax

    no_cost_units = np.sum(c / fx / p)
    no_cost_krw = no_cost_units * p[-1] * fx[-1]

    def irr(final):
        cf = -c.copy()
        cf[-1] += final
        return irr_annual(cf)

    return {
        "invested_krw": cost_krw,
        "final_krw_no_costs": no_cost_krw,
        "final_krw_after_costs": gross_krw,
        "tax_krw": tax,
        "final_krw_after_tax": net_krw,
        "irr_krw_no_costs": irr(no_cost_krw),
        "irr_krw_after_costs": irr(gross_krw),
        "irr_krw_after_tax": irr(net_krw),
    }
