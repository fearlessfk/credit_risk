# 生产级项目架构（目标终局）

> 原则：为了终局设计，分阶段落地（YAGNI，需要时才建）。
> 原则：有状态→类，无状态→函数，不做没有第二实现的抽象。
> 原则：notebook 是过程，src/ 是产物。

## 教学到生产的交付流程

每个模块先在 notebook 中学习，不直接把未理解的代码放进 `src/`。教学顺序固定为：业务目的 → 数学假设与公式 → 代码逐行映射 → 用户手敲验收 → 模块完成后生产化 → 测试。

- `notebooks/` 记录探索、推导、实验输出和失败过程。
- `src/` 只保留最终稳定实现，不把 notebook 临时代码直接复制进去。
- M5.3 的业务职责是验证手写 Logistic 的 MLE 结果；M5.4 的业务职责是把 log-odds 转为 Credit Score。
- M5 完成后，最终模型进入 `src/modeling.py`，评分卡映射进入 `src/scorecard.py`，并分别补单元测试和端到端输入检查。

## 目标终局结构
```
credit_project/
├── data/
│   ├── raw/                 # 原始数据，永不修改
│   └── processed/           # 清洗后数据（M1 产出）
├── notebooks/               # 探索/学习记录（过程，不入生产）
│   ├── M_1_mock.ipynb       # 模拟练习
│   └── m1_real.ipynb        # 真实探索
├── src/
│   ├── __init__.py
│   ├── config.py            # 读 config.yaml
│   ├── data_loader.py       # 加载 + 日期解析
│   ├── data_cleaning.py     # 掩码/隐性缺失/zip   ← M1
│   ├── data_quality.py      # 缺失率/唯一值/集中度  ← M1
│   ├── feature_engineering.py # 分箱/WOE/IV        ← M3
│   ├── modeling.py          # Logistic MLE          ← M5
│   ├── validation.py        # KS/AUC/H-L/PSI        ← M7-M9
│   ├── scorecard.py         # 评分卡映射            ← M10
│   ├── ecl.py               # IFRS9 ECL + 归因       ← M11-12
│   └── pipeline.py          # 编排各步骤
├── config/
│   └── config.yaml          # 路径/参数/特征清单（配置驱动）
├── output/
│   └── reports/             # 数据质量报告/验证报告/模型卡片
├── tests/                   # pytest，每函数有测试
├── scripts/
│   └── run_pipeline.py      # 一键跑完整 pipeline（带 logging）
├── requirements.txt
├── pyproject.toml           # 包管理（后续）
├── README.md                # 架构图 + Assumptions + Limitations
└── .github/workflows/       # CI：push 自动跑 pytest（后续）
```

## M1 阶段只建
- src/__init__.py
- src/data_loader.py
- src/data_cleaning.py
- src/data_quality.py
- src/pipeline.py
- config/config.yaml
- tests/ + output/reports/

## 无泄漏纪律（贯穿全程）
- OOT 切好后封存，一切统计量只用 train 拟合
- 参数（中位数/分位数/WOE 边界）不硬编码，存 config 或模型对象
