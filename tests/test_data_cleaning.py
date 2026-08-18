import numpy as np
import pandas as pd

from src.data_cleaning import clean_dti_mask, clean_emp_length, standardize_zip_code


def test_clean_emp_length_replaces_ni_with_nan():
    df = pd.DataFrame({'emp_length': ['10+ years', 'NI', '5 years']})
    out = clean_emp_length(df)
    assert pd.isna(out['emp_length'].iloc[1])          # NI -> 缺失
    assert out['emp_length'].iloc[0] == '10+ years'     # 正常值不动


def test_clean_emp_length_does_not_mutate_input():
    df = pd.DataFrame({'emp_length': ['NI']})
    clean_emp_length(df)
    assert df['emp_length'].iloc[0] == 'NI'             # 原表不能被改（copy 保护）


def test_clean_dti_mask_replaces_999():
    df = pd.DataFrame({'dti_n': [15.5, 999.0, 12.3]})
    out = clean_dti_mask(df)
    assert pd.isna(out['dti_n'].iloc[1])               # 999 掩码 -> 缺失
    assert out['dti_n'].iloc[0] == 15.5


def test_standardize_zip_keeps_first_3_chars():
    df = pd.DataFrame({'zip_code': ['190xx', ' 577xx ', '605xx']})
    out = standardize_zip_code(df)
    assert list(out['zip_code']) == ['190', '577', '605']  # 去空格 + 前3位


def test_standardize_zip_missing_stays_nan():
    df = pd.DataFrame({'zip_code': ['190xx', None]})
    out = standardize_zip_code(df)
    assert pd.isna(out['zip_code'].iloc[1])            # 回归测试：缺失不能被 astype(str) 污染
