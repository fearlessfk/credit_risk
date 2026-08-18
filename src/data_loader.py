from pathlib import Path

import pandas as pd

# 上游数据契约：缺任何一列直接报错，防止 schema 静默漂移（M1 修复 2026-08-18）
REQUIRED_COLS = {
    'issue_d', 'Default', 'revenue', 'dti_n', 'loan_amnt', 'fico_n',
    'emp_length', 'purpose', 'home_ownership_n', 'zip_code',
}


def load_credit_data(path: str | Path,
                     required_cols: set[str] | None = None) -> pd.DataFrame:
    """加载信用数据，校验 schema，并把 issue_d 解析成日期（第6课 %b-%Y）。

    参数
    ----
    path : CSV 路径
    required_cols : 期望存在的列集合；None 用模块默认 REQUIRED_COLS。
                    传空集合 set() 可跳过校验。

    抛出
    ----
    FileNotFoundError : 路径不存在
    ValueError : 缺少期望列（列出具体缺哪些）
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'数据文件不存在: {path}')
    df = pd.read_csv(path, low_memory=False)          # 134万行，low_memory=False 防止类型推断报警
    expected = REQUIRED_COLS if required_cols is None else required_cols
    if expected:
        missing = expected - set(df.columns)
        if missing:
            raise ValueError(f'数据缺少预期列（上游 schema 变更？）: {sorted(missing)}')
    if 'issue_d' in df.columns:
        df['issue_d'] = pd.to_datetime(df['issue_d'], format='%b-%Y', errors='coerce')
    return df