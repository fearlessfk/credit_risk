import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 把项目根目录加入导入路径

from src.data_loader import load_credit_data
from src.data_cleaning import clean_emp_length, clean_dti_mask, standardize_zip_code
from src.data_quality import DataQualityProfiler, hidden_missing_scan

SUSPICIOUS = ['NI', 'n/a', 'N/A', 'Not Available', '', ' ', 'None', 'null']

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(name)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)


def run_m1_pipeline(raw_path: str | Path, report_path: str | Path,
                    processed_path: str | Path) -> pd.DataFrame:
    """加载 -> 清洗 -> 体检报告 -> 保存 processed，返回清洗后的 DataFrame。"""
    logger.info('加载原始数据: %s', raw_path)
    df = load_credit_data(raw_path)
    logger.info('原始规模: %s 行, %s 列', df.shape[0], df.shape[1])

    df = clean_emp_length(df)
    df = clean_dti_mask(df)
    df = standardize_zip_code(df)
    logger.info('清洗完成: emp_length/dti_n 掩码转缺失, zip_code 标准化')

    profiler = DataQualityProfiler(df)
    summary = profiler.summary()
    hidden = hidden_missing_scan(df, SUSPICIOUS)

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('# M1 数据质量报告\n\n')
        f.write(f'- 样本数: {len(df):,}\n')
        f.write(f'- 字段数: {len(df.columns)}\n\n')
        f.write('## 列体检摘要（缺失率/唯一值/集中度）\n')
        f.write(summary.to_markdown() + '\n\n')
        f.write('## 隐藏缺失扫描（清洗后应全部为 0）\n')
        f.write(hidden.to_markdown() + '\n\n')
    logger.info('数据质量报告已写入: %s', report_path)

    processed_path = Path(processed_path)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_path, index=False)
    logger.info('processed 数据已保存: %s', processed_path)
    return df


if __name__ == '__main__':
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    RAW = PROJECT_ROOT / 'data' / 'raw' / 'LC_loans_granting_model_dataset.csv'
    REPORT = PROJECT_ROOT / 'output' / 'reports' / 'm1_data_quality_report.md'
    PROCESSED = PROJECT_ROOT / 'data' / 'processed' / 'credit_clean.parquet'
    df_clean = run_m1_pipeline(RAW, REPORT, PROCESSED)
    logger.info('M1 pipeline 完成，清洗后规模: %s', df_clean.shape)
