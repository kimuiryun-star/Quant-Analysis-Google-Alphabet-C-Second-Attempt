import numpy as np
import pandas as pd
import pytest

from quantgoog import stats as S
from quantgoog.data import clean_rates, last_month_complete


def test_block_bootstrap_shape_and_range():
    idx = S.block_bootstrap_index(100, 6, 50, np.random.default_rng(0))
    assert idx.shape == (50, 100)
    assert idx.min() >= 0 and idx.max() < 100


def test_capm_recovers_beta_and_alpha():
    rng = np.random.default_rng(1)
    n = 3000
    m = pd.Series(rng.normal(0.008, 0.04, n))
    rf = pd.Series(0.001, index=m.index)
    a = 0.002
    r = rf + a + 1.3 * (m - rf) + rng.normal(0, 0.02, n)
    out = S.capm(r, m, rf, 12)
    assert out["beta"] == pytest.approx(1.3, abs=0.03)
    assert out["alpha_ann"] == pytest.approx(a * 12, abs=0.01)
    assert out["alpha_t"] > 3


def test_sharpe_ci_covers_truth_for_iid_normal():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.01, 0.04, 600))
    ci = S.sharpe_ci(r, pd.Series(0.0, index=r.index), 12, reps=2000, block=6, seed=0, conf=0.95)
    true_sr = 0.01 / 0.04 * np.sqrt(12)
    assert ci["lo"] < true_sr < ci["hi"]


def test_sharpe_diff_identical_series_is_zero():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.01, 0.04, 240))
    d = S.sharpe_diff(r, r, pd.Series(0.0, index=r.index), 12, reps=500, block=6, seed=0, conf=0.95)
    assert d["diff"] == pytest.approx(0.0)


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(4)
    idx = range(240)
    trials = [pd.Series(rng.normal(0.0, 0.04, 240), index=idx) for _ in range(50)]
    rf = pd.Series(0.0, index=idx)
    best = max(trials, key=lambda s: s.mean() / s.std())
    out = S.deflated_sharpe(trials, best, rf)
    assert out["dsr"] < out["psr_vs_zero"]
    assert out["dsr"] < 0.95  # 순수 잡음 중 최고는 통과하면 안 됨


def test_incomplete_month_detection():
    full = pd.bdate_range("2024-01-01", "2024-01-31")
    part = pd.bdate_range("2024-01-01", "2024-01-19")
    assert last_month_complete(full)
    assert not last_month_complete(part)


def test_fx_cleaning_replaces_bad_ticks():
    r = pd.DataFrame({"usdkrw": [1200.0, 0.11, 1210.0, np.nan, 1230.0],
                      "tbill_13w_pct": [4.0, 4.1, 4.2, 4.3, 4.4]},
                     index=["2015-01", "2015-02", "2015-03", "2015-04", "2015-05"])
    c, fixed = clean_rates(r)
    assert fixed == ["2015-02", "2015-04"]
    assert c["usdkrw"].between(1000, 1300).all()
