import numpy as np
import pandas as pd
import pytest

from quantgoog.strategies import contributions, krw_single_asset, simulate


def months(n, start="2020-01"):
    return pd.period_range(start, periods=n, freq="M").astype(str)


def test_constant_price_dca_keeps_principal():
    p = pd.DataFrame({"A": 10.0}, index=months(36))
    sim = simulate(p, {"A": 1.0}, contributions(36, 100, "dca"))
    assert sim.final == pytest.approx(3600)
    assert sim.irr == pytest.approx(0.0, abs=1e-8)


def test_lump_equals_buy_and_hold():
    p = pd.DataFrame({"A": np.linspace(10, 20, 13)}, index=months(13))
    sim = simulate(p, {"A": 1.0}, contributions(13, 100, "lump"))
    assert sim.final == pytest.approx(1300 * 2)
    assert sim.twr.add(1).prod() == pytest.approx(2.0)


def test_annual_rebalance_restores_weights():
    idx = months(24)  # 2020-01 ~ 2021-12, 인덱스 11 = 2020-12
    a = np.r_[np.full(11, 10.0), 20.0, np.full(12, 10.0)]   # 12월에 A 두 배, 다음 달 원위치
    p = pd.DataFrame({"A": a, "B": 10.0}, index=idx)
    c = contributions(24, 100, "dca")
    sim = simulate(p, {"A": 0.5, "B": 0.5}, c, rebalance="annual")
    sim_no = simulate(p, {"A": 0.5, "B": 0.5}, c, rebalance="none")
    v11 = sim.curve["value"].iloc[11]
    assert v11 == pytest.approx(sim_no.curve["value"].iloc[11])     # 리밸런싱은 가치를 바꾸지 않음
    # 12월 말 50:50으로 맞췄다면, A가 반토막 난 1월 가치 = v11 × (0.5×0.5 + 0.5×1) + 입금
    assert sim.curve["value"].iloc[12] == pytest.approx(v11 * 0.75 + 100)
    assert sim.final > sim_no.final


def test_cash_earns_risk_free_when_signal_off():
    p = pd.DataFrame({"A": 10.0}, index=months(13))
    rf = pd.Series(0.01, index=p.index)
    sig = np.zeros(13, dtype=bool)
    sim = simulate(p, {"A": 1.0}, contributions(13, 0, "dca") + np.r_[100, np.zeros(12)], rf=rf, signal=sig)
    assert sim.final == pytest.approx(100 * 1.01 ** 12)


def test_commission_reduces_value():
    p = pd.DataFrame({"A": 10.0}, index=months(12))
    sim = simulate(p, {"A": 1.0}, contributions(12, 100, "dca"), commission=0.01)
    assert sim.final == pytest.approx(1200 * 0.99)


def test_krw_flat_market_loses_only_costs():
    idx = months(12)
    price = pd.Series(10.0, index=idx)
    fx = pd.Series(1000.0, index=idx)
    r = krw_single_asset(price, fx, "dca", 1_000_000, commission=0.0, fx_spread=0.0,
                         tax_rate=0.22, deduction_krw=2_500_000)
    assert r["final_krw_after_tax"] == pytest.approx(12_000_000)
    r2 = krw_single_asset(price, fx, "dca", 1_000_000, commission=0.001, fx_spread=0.001,
                          tax_rate=0.22, deduction_krw=2_500_000)
    assert r2["final_krw_after_tax"] < 12_000_000
    assert r2["tax_krw"] == 0


def test_krw_tax_applies_above_deduction():
    idx = months(2)
    price = pd.Series([10.0, 20.0], index=idx)
    fx = pd.Series(1000.0, index=idx)
    r = krw_single_asset(price, fx, "lump", 10_000_000, 0.0, 0.0, 0.22, 2_500_000)
    gain = 40_000_000 - 20_000_000
    assert r["tax_krw"] == pytest.approx((gain - 2_500_000) * 0.22)
