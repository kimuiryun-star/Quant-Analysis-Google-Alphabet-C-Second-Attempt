import numpy as np
import pandas as pd
import pytest

from quantgoog import metrics as M


def test_irr_single_year():
    # 100을 넣고 12개월 뒤 110 → 연 10%
    cf = [-100] + [0] * 11 + [110]
    assert M.irr_annual(cf) == pytest.approx(0.10, abs=1e-6)


def test_irr_monthly_dca_zero_return():
    cf = [-1.0] * 24
    cf[-1] += 24.0
    assert M.irr_annual(cf) == pytest.approx(0.0, abs=1e-8)


def test_max_drawdown_includes_starting_value():
    # 1 → 2 → 1 → 3 : 고점 2에서 1로 -50%
    r = pd.Series([1.0, -0.5, 2.0])
    assert M.max_drawdown(r) == pytest.approx(-0.5)
    # 첫 달부터 하락해도 시작값 1 대비로 잰다
    assert M.max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(-0.2)


def test_longest_underwater():
    r = pd.Series([0.1, -0.1, 0.0, 0.0, 0.2, -0.05])
    # 2번째~4번째 달 3개월 물속, 5번째에 회복, 마지막 1개월
    assert M.longest_underwater(r) == 3


def test_sharpe_matches_formula_and_rf():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.01, 0.05, 600))
    rf = pd.Series(0.002, index=r.index)
    ex = r - rf
    assert M.sharpe(r, rf, 12) == pytest.approx(ex.mean() / ex.std(ddof=1) * np.sqrt(12))
    assert M.sharpe(r, rf, 12) < M.sharpe(r, 0.0, 12)


def test_cvar_is_mean_of_worst_tail():
    r = pd.Series(np.arange(-50, 50) / 100)
    assert M.cvar(r, 0.05) == pytest.approx(np.mean(np.arange(-50, -45) / 100), abs=1e-3)


def test_cagr():
    r = pd.Series([0.01] * 24)
    assert M.cagr(r, 12) == pytest.approx(1.01 ** 12 - 1)
