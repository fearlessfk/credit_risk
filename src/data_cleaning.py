import numpy as np
import pandas as pd


def clean_emp_length(df: pd.DataFrame) -> pd.DataFrame:
    """把 emp_length 的 'NI' 隐性缺失转成 NaN（第3课 replace 逻辑）"""
    df_out = df.copy()
    # 'NI' 业务隐性缺失替换为 pandas 缺失标记 pd.NA
    df_out["emp_length"] = df_out["emp_length"].replace("NI", pd.NA)
    return df_out


def clean_dti_mask(df: pd.DataFrame) -> pd.DataFrame:
    """把 dti_n 的 999 掩码转成 NaN"""
    df_out = df.copy()
    # 业务掩码值999代表缺失，替换成pd.NA
    df_out["dti_n"] = df_out["dti_n"].replace(999, pd.NA)
    return df_out


def standardize_zip_code(df: pd.DataFrame) -> pd.DataFrame:
    """zip_code 已经是 '190xx' 掩码格式：转成字符串、去空格、保留前3位"""
    df_out = df.copy()
    df_out["zip_code"] = (
        df_out["zip_code"]
        .astype(str)                                    # 转为字符串
        .str.strip()                                     # 去除前后空格
        .replace({"nan": np.nan, "None": np.nan})        # 伪缺失打回 NaN（必须先于切片！）
        .str[:3]                                         # 最后截取前3位
    )
    return df_out
