from pathlib import Path
import pandas as pd


def load_credit_data(path: str | Path) -> pd.DataFrame:
    """加载信用数据，并把 issue_d 解析成日期（第6课 %b-%Y）。"""
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)          # 134万行，low_memory=False 防止类型推断报警
    if 'issue_d' in df.columns:
        df['issue_d'] = pd.to_datetime(df['issue_d'], format='%b-%Y', errors='coerce')
    return df