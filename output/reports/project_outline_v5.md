# 信用项目大纲 V5（整合版）

> 日期：2026-08-04

## 0. 项目定位
从 Analyst 升级到 Quant：不是"会用 sklearn 跑 Logistic"，而是"能解释模型背后的数学"。

## 1. 数据现实
`data/raw/LC_loans_granting_model_dataset.csv`：1,347,681 行 × 15 列
- 能做：M1-M5 + 真实 OOT（有 `issue_d`）
- 不能做：真实 LGD/EAD（缺 recoveries/loan_status）→ M11-M12 用假设或换数据

## 2. 整体地图
```
┌──────── 模拟阶段（假数据，6课）────────┐
│ 1加载 2体检 3隐性缺失 4异常值 5目标变量 6OOT切分 │
└──────────────────────────────────────┘
              ↓
┌──────── 真实阶段（真实CSV，M1落地）───────┐
│ 加载→清洗→质量报告→OOT切分→src函数→pytest  │
└──────────────────────────────────────┘
              ↓
M2 EDA → M3 WOE/IV → M4 VIF → M5 Logistic评分卡 → M6 XGBoost+SHAP
→ M7-M9 OOT验证(KS/AUC/H-L/PSI) + Reject Inference
→ M10 评分卡映射+截断点 → M11-M12 IFRS9 ECL+归因 → M12.5 业务翻译
→ 收尾(README/pytest/CI/简历)
→ 第二段 M13-M16(IRB/压力测试/监控/VaR)
```

## 3. 关键概念澄清
- **OOT 切分(Split)在 M1**：建模前按时间切 train/OOT，封存防 Look-ahead Bias
- **OOT 验证(Validation)在 M7-M9**：模型建好后在封存 OOT 上算 KS/AUC/PSI
- 面试金句：OOT 的 KS 比 train 低是正常的（未来更难预测）

## 4. 教学方式
双线交互：金融概念(中文+英文) → pandas 方法 → 手敲 + 验收题
用户在 VS Code Jupyter 手敲，自己看输出；核心逻辑不代写。

## 5. 术语约定
所有关键词一律 中文(English)：零方差(Zero Variance)、主键(Primary Key)、
隐性缺失(Hidden Missing)、缩尾(Winsorize)、目标变量(Target Variable)…
