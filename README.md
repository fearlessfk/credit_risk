# credit_project — Lending Club 端到端信用风险建模

## 项目定位

使用 Lending Club 数据构建可解释的信用风险模型：清洗、WOE/IV、Logistic PD、评分卡、OOT 验证，并逐步扩展到 ECL。

## 学习与交付边界

- `notebooks/`：探索性学习区。用于手敲代码、推导公式、观察输出、验证直觉；允许过程性代码，不作为最终面试交付物。
- `src/`：生产代码区。只放最终可复用的函数、类和 pipeline；必须有明确输入输出、异常边界和测试。
- `tests/`：验证 `src/` 的单元测试和关键链路测试。
- `output/reports/`：数据质量、模型验证和项目说明报告。

## 每个模块的教学顺序

在进入任何新模块前，必须依次说明：

1. **业务问题**：这一模块解决什么风险管理或评分卡问题。
2. **数学逻辑**：输入、假设、公式、输出及其业务含义。
3. **代码映射**：每一段代码对应哪个数学步骤，为什么这样实现。
4. **手敲验收**：用户在 notebook 中实现并检查输出，再进入下一个模块。
5. **生产化**：整个模块学完后，才把稳定逻辑迁移到 `src/` 并补测试。

## Notebook 维护约定

- **学习期间**：用户在 VS Code Jupyter 里手敲探索，notebook 是过程产物，顺序/整洁度不强求。
- **整章学完**：由 AI 按标准结构重建该章的 notebook（概念讲解 markdown 紧跟对应代码，小节严格按编号顺序），清掉过期输出，用户 Restart & Run All 复验一次，通过后才算该章闭环。
- 未学完的章节不提前重建，避免重复劳动。

## 当前学习主线

`M5.3` 先验证手写 Logistic 与 `statsmodels.Logit` 的 MLE 结果一致；`M5.4` 再把 Logistic 的 log-odds 转成业务可读的 Credit Score。完成 M5 学习和验收后，再将最终模型逻辑整理到 `src/modeling.py` 与 `src/scorecard.py`。

## 一键复现（2026-08-18 审查修复后新增）

```bash
python scripts/run_all.py    # M1 清洗 → 切分 → WOE → Logistic → recalibration → 验证 → 评分卡 → ECL → IRB → 压力测试
```

产出：`output/reports/run_all_report.md`（全链路报告）+ `output/models/model_artifacts.pkl`（WOE binners + 模型 + 评分卡）。
全部参数集中在 `config/config.yaml`（经 `src/config.py` 读取），无硬编码路径/参数。

## 工程约定

- `python -m pytest tests`：187 个测试（src 层全覆盖，含回归测试）。
- CI：`.github/workflows/ci.yml`（push 自动跑 pytest）。
- 版本锁定：`requirements.txt` 用 `==`（复现一致性）。
- 依赖：pandas/numpy/scikit-learn/statsmodels/xgboost/shap/pyyaml/pyarrow。
