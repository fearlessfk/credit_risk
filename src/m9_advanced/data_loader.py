"""M9 进阶：Lending Club 被拒申请（Rejected）数据加载与清洗。

数据源：Kaggle wordsforthewise/lending-club → rejected_2007_to_2018Q4.csv.gz
原始 2764 万行，9 列，2007-05 ~ 2018-12。

与批准数据（credit_clean.parquet，train 2007-06~2016-04, OOT 2016-04~2018-12）
时间窗对齐，做 Reject Inference。

生产要点：
- 2700 万行全量读入不现实 → 按时间窗分块读 + 抽样
- Risk_Score 缺失率：全量数据约 67%；本项目 train 同期窗口抽样后约 4%
  （两个口径都对：前者是整份数据，后者是 2007-06~2016-04 时间窗内的样本）
- DTI 是字符串带 % 号 → 解析
- Policy Code 2 = 非公开产品 → 生产上按需排除
- 文字列的 'n/a'/'NI' 等伪装缺失必须先转 NaN，
  否则会被 CategoryWOEBinner 当成一个"类别"（修正记录 2026-08-18）
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

REJECTED_RAW = (
    Path(__file__).resolve().parents[2]
    / 'data' / 'raw' / 'rejected_2007_to_2018Q4.csv.gz'
)

COLUMN_MAP = {
    'Amount Requested': 'loan_amnt',
    'Application Date': 'application_d',
    'Loan Title': 'purpose',
    'Risk_Score': 'fico',
    'Debt-To-Income Ratio': 'dti',
    'Zip Code': 'zip_code',
    'State': 'addr_state',
    'Employment Length': 'emp_length',
    'Policy Code': 'policy_code',
}


def load_rejected_sample(start: str, end: str, n: int | None = None,
                         seed: int = 42) -> pd.DataFrame:
    """按时间窗加载被拒样本，可选抽样。

    参数
    ----
    start / end : 'YYYY-MM-DD'，申请日期窗口（闭区间，与批准数据 train/OOT 对齐）
    n : 抽样行数；None = 全量窗口
    seed : 抽样随机种子（可复现）
    """
    if not REJECTED_RAW.exists():
        raise FileNotFoundError(f'缺少被拒数据: {REJECTED_RAW}')

    chunks: list[pd.DataFrame] = []
    with gzip.open(REJECTED_RAW, 'rt', encoding='utf-8') as h:
        for chunk in pd.read_csv(h, chunksize=2_000_000):
            chunk = chunk.rename(columns=COLUMN_MAP)
            chunk['application_d'] = pd.to_datetime(chunk['application_d'])
            mask = (chunk['application_d'] >= start) & (chunk['application_d'] <= end)
            if mask.any():
                chunks.append(chunk.loc[mask])
            if n is not None and sum(len(c) for c in chunks) >= n:
                break

    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    if n is not None and len(df) > n:
        df = df.sample(n=n, random_state=seed).sort_values('application_d')
    return df.reset_index(drop=True)


def clean_rejected(df: pd.DataFrame) -> pd.DataFrame:
    """被拒样本清洗：解析类型 + 缺失打标。

    清洗后列：loan_amnt / application_d / purpose / fico / dti /
              zip_code / addr_state / emp_length / policy_code /
              fico_missing（0/1，风险分缺失标记）

    注意：purpose 来自自由文本 Loan Title，与批准数据的 14 类 purpose
    对齐存在噪声（未见类别会落 CategoryWOEBinner 的 OTHER bin）——已知局限。
    """
    out = df.copy()
    SUSPICIOUS = ['NI', 'n/a', 'N/A', 'Not Available', '', ' ', 'None', 'null']

    out['fico'] = pd.to_numeric(out['fico'], errors='coerce')
    out['fico_missing'] = out['fico'].isna().astype(int)

    out['dti'] = (
        out['dti'].astype(str).str.replace('%', '', regex=False)
        .str.strip().replace({'': np.nan, 'nan': np.nan})
    )
    out['dti'] = pd.to_numeric(out['dti'], errors='coerce')

    out['loan_amnt'] = pd.to_numeric(out['loan_amnt'], errors='coerce')
    out['policy_code'] = pd.to_numeric(out['policy_code'], errors='coerce')

    for c in ['purpose', 'zip_code', 'addr_state', 'emp_length']:
        # 先转字符串再统一打回伪装缺失（'n/a' 是被拒数据最常见的缺失伪装）
        out[c] = out[c].astype(str).str.strip().replace(
            {s: np.nan for s in SUSPICIOUS})

    out['fico'] = out['fico'].astype(float)
    return out.reset_index(drop=True)