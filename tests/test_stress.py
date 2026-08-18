import numpy as np
import pandas as pd
import pytest

from src.stress import (capital_adequacy_check, macro_scenario_pd, stress_pd,
                        stress_scenarios, stress_scenarios_macro)


def test_stress_pd_multiplies_and_clips():
    p = np.array([0.05, 0.4, 0.8])
    out = stress_pd(p, 2.0)
    assert out[0] == pytest.approx(0.10)
    assert out[2] == pytest.approx(1.0)      # 0.8×2 clip 到 1


def test_stress_pd_raises_multiplier_lt_1():
    with pytest.raises(ValueError):
        stress_pd(np.array([0.1]), 0.5)


def test_stress_scenarios_includes_base_and_stress():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.03, 0.3, 2000)
    e = rng.uniform(1000, 20000, 2000)
    tbl = stress_scenarios(p, e, lgd=0.45)
    assert tbl.iloc[0]['scenario'] == '基准'
    assert len(tbl) == 4                     # 基准 + 3 压力
    assert tbl['ecl_chg_pct'].iloc[1] > 0   # 压力下 ECL 上升
    assert list(tbl.columns).count('scenario') == 1


def test_stress_scenarios_ecl_increases_with_stress():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.03, 0.3, 1000)
    e = rng.uniform(1000, 20000, 1000)
    tbl = stress_scenarios(p, e, lgd=0.45)
    assert tbl['ecl'].is_monotonic_increasing


def test_capital_adequacy_check():
    ok, ratio = capital_adequacy_check(capital=8.0, rwa=100.0, min_ratio=0.08)
    assert ok and ratio == pytest.approx(0.08)


def test_capital_adequacy_check_fail():
    ok, _ = capital_adequacy_check(capital=0.05, rwa=100.0, min_ratio=0.08)
    assert not ok


def test_capital_adequacy_check_rwa_zero_raises():
    with pytest.raises(ValueError):
        capital_adequacy_check(capital=1, rwa=0)


# ---------------- M14 Quant 升级：宏观情景回归 ----------------

def test_macro_scenario_pd_increases_with_bad_macro():
    pd_ = np.full(100, 0.05)
    stress_p = macro_scenario_pd(pd_, beta_macro=1.0, macro_shock=-0.03)
    assert (stress_p > pd_).all()          # 宏观恶化 → PD 上升


def test_macro_scenario_pd_good_macro_decreases():
    pd_ = np.full(100, 0.05)
    calm_p = macro_scenario_pd(pd_, beta_macro=1.0, macro_shock=+0.03)
    assert (calm_p < pd_).all()            # 宏观转好 → PD 下降


def test_macro_scenario_pd_beta_scales():
    pd_ = np.full(100, 0.05)
    weak = macro_scenario_pd(pd_, beta_macro=0.5, macro_shock=-0.03)
    strong = macro_scenario_pd(pd_, beta_macro=2.0, macro_shock=-0.03)
    assert (strong > weak).all()           # β 越大冲击越大


def test_macro_scenario_pd_raises_bad_macro_values():
    pd_ = np.array([0.05, 0.05])
    with pytest.raises(ValueError):
        macro_scenario_pd(pd_, beta_macro=1.0, macro_shock=-0.03,
                          macro_values=np.array([-0.01]))   # 形状不一致


def test_stress_scenarios_macro_includes_three_scenarios():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.03, 0.3, 1000)
    e = rng.uniform(1000, 20000, 1000)
    tbl = stress_scenarios_macro(p, e, lgd=0.45)
    assert list(tbl['scenario']) == ['基准', '轻度', '重度', '极端']
    # 宏观冲击越负，ECL 变化越大
    assert tbl['ecl_chg_pct'].iloc[1] <= tbl['ecl_chg_pct'].iloc[2] <= tbl['ecl_chg_pct'].iloc[3]