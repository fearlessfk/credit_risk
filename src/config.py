"""配置加载：单一入口读 config/config.yaml，消灭散落的硬编码参数。

用法
----
    from src.config import load_config, project_root
    cfg = load_config()
    raw = project_root() / cfg['data']['raw_path']

设计：返回普通 dict（不做 dataclass 抽象——当前只有一个消费者层级，
等出现第二套配置需求再抽象，遵守"不做没有第二实现的抽象"）。
"""

from __future__ import annotations

from pathlib import Path

import yaml


def project_root() -> Path:
    """项目根目录（src/ 的上一级）。"""
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """读取 config.yaml 并做最小完整性校验（缺关键节直接报错）。"""
    if path is None:
        path = project_root() / 'config' / 'config.yaml'
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'配置文件不存在: {path}')

    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    required_sections = ['data', 'split', 'features', 'scorecard', 'ifrs9']
    missing = [s for s in required_sections if s not in cfg]
    if missing:
        raise ValueError(f'配置缺少关键节: {missing}（检查 {path}）')
    return cfg
