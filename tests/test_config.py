import pytest

from src.config import load_config, project_root


def test_load_config_default_exists():
    cfg = load_config()
    assert cfg['data']['processed_path'].endswith('.parquet')   # 回归：csv→parquet 漂移已修
    assert 0 < cfg['split']['train_ratio'] < 1


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / 'nope.yaml')


def test_load_config_missing_section_raises(tmp_path):
    p = tmp_path / 'bad.yaml'
    p.write_text('data:\n  raw_path: x\n', encoding='utf-8')
    with pytest.raises(ValueError, match='split'):
        load_config(p)


def test_project_root_contains_src():
    assert (project_root() / 'src').exists()
