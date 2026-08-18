import numpy as np
import pandas as pd
import pytest

from src.m9_advanced.data_loader import clean_rejected


def _raw(n=6):
    return pd.DataFrame({
        'loan_amnt': ['5000', '12000', '3000', 'x', '15000', '8000'],
        'application_d': pd.date_range('2015-01-01', periods=n, freq='D'),
        'purpose': ['debt_consolidation', 'n/a', 'car', 'N/A', '', 'house'],
        'fico': ['700', np.nan, '650', 'bad', '720', '690'],
        'dti': ['12.5%', '30%', 'n/a', '8%', np.nan, '25%'],
        'zip_code': ['100xx', 'n/a', '900xx', 'None', '606xx', ' '],
        'addr_state': ['NY', 'CA', 'TX', 'n/a', 'IL', 'FL'],
        'emp_length': ['10+ years', 'n/a', '3 years', 'NI', '< 1 year', '5 years'],
        'policy_code': ['1', '1', '0', '1', '1', '1'],
    })


def test_clean_rejected_parses_numeric():
    out = clean_rejected(_raw())
    assert out['loan_amnt'].dtype.kind == 'f'
    assert out['loan_amnt'].iloc[3] != out['loan_amnt'].iloc[3]   # 'x' -> NaN
    assert out['dti'].iloc[0] == pytest.approx(12.5)              # 去掉 % 号


def test_clean_rejected_hidden_missing_become_nan():
    # 回归测试：'n/a'/'NI'/''/None 必须转 NaN，不能留成"类别"
    out = clean_rejected(_raw())
    for col in ['purpose', 'zip_code', 'addr_state', 'emp_length']:
        vals = out[col].dropna().unique()
        assert 'n/a' not in vals and 'N/A' not in vals and 'NI' not in vals
        assert '' not in vals and 'None' not in vals and ' ' not in vals
    assert pd.isna(out['emp_length'].iloc[1])       # 'n/a' -> NaN（修复点）


def test_clean_rejected_fico_missing_flag():
    out = clean_rejected(_raw())
    assert out['fico_missing'].iloc[1] == 1          # 真 NaN
    assert out['fico_missing'].iloc[3] == 1          # 'bad' coerce -> NaN
    assert out['fico_missing'].iloc[0] == 0


def test_clean_rejected_does_not_mutate_input():
    raw = _raw()
    clean_rejected(raw)
    assert raw['dti'].iloc[0] == '12.5%'             # 原表不动
