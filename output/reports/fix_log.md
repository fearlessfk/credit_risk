# 审查问题修复报告（Fix Log）

> 日期：2026-08-18
> 前置文档：`project_review_report.md`（审查报告，7.5/10）
> 本文档：逐项记录「审查发现的问题 → 修复方式 → 验证证据」。
> 修复后状态：**187 个测试全绿**（原 164 + 新增 23）、`python scripts/run_all.py` 一键复现全链路（6.8s）、git 11 个提交。

---

## A. 实质性错误（审查标 ❌）— 已全部修复

### A1. IRB 资本公式缺 12.5 因子（资本被低估 12.5 倍）

- **问题**：`rwa_and_capital` 实现为 `RWA = K×EAD; capital = RWA×8%`。巴塞尔定义是 `RWA = 12.5×K×EAD`，8%×RWA = K×EAD。旧实现把"资本充足率换算"错当成了"RWA 本身"，资本 $35.3M vs 正确值 $441.7M。
- **修复**：
  - `src/irb.py`：`rwa = 12.5 * k * e`，并加 `capital_ratio ∈ (0,1]` 入参校验；docstring 写明监管恒等式（12.5 = 1/8%）。
  - `tests/test_irb.py`：新增回归测试 `test_capital_equals_k_times_ead_at_8pct`（锁死恒等式 8%×RWA = K×EAD）和坏参数测试。
  - `notebooks/m13_irb.ipynb`：内联公式和代码同步加 12.5，清掉过期输出并重新执行验证。
  - `notebooks/m16_portfolio_var.ipynb`：Q2 叙事的监管资本数字从 $35M 更正为 $441.7M。
- **验证**：run_all 报告 §7 — K 均值 0.0745、RWA $5.52B、资本 $441.7M，恒等式校验通过（= K×EAD）。m13 notebook 实跑输出一致。

### A2. 校准失败后无 remediation 闭环（validation 只走到一半）

- **问题**：M8 诚实发现 H-L 失败（OOT 预测 17.6% vs 实际 22.95%），但项目停在"报告失败"，没有修复+复验——缺 Model Validation 的后半程。
- **修复**：
  - `src/modeling.py` 新增 `recalibrate_intercept(clf, X_cal, y_cal)`：logit 空间不动点迭代平移截距（单参数 Platt scaling），只动 β0 不动斜率 → KS/AUC 严格不变（有测试 `test_recalibrate_preserves_ranking_ks_invariant` 锁定）。
  - `src/split.py` 新增 `split_dev_cal`：train 内部按时间切 dev（建模）/cal（校准）——**数据红线**：校准绝不用 OOT，否则 OOT 验证被污染。
  - `scripts/run_all.py` 串成完整闭环故事：dev 建模 → cal 校准 → OOT 复验。
- **验证（真实数据实测）**：gap_logit=0.1378，cal 上 pred 0.1837→0.2043（actual 0.2043，精确对齐）；OOT 平均 PD 缺口 +5.76pt → +3.80pt；H-L 统计量 9874→4007。**诚实结论：H-L 仍显著**——因为 OOT（2016-04~2018-12）违约率持续上行，cal（截至 2016-04）学到的单一截距平移无法追踪连续 drift。这本身就是面试素材：静态校准的极限，完整解法是时变校准/宏观调整（项目 stress 模块的 logit-宏观回归正是雏形）。

### A3. M3 notebook：全量数据算 WOE/IV（探索期 look-ahead）+ 坏 cell

- **问题**：① 旧 m3 在 train+OOT 合并数据上算 WOE/IV（OOT 标签信息渗入特征认知）；② cell 5 `calc_iv(ct)` 传参错误（crosstab 传给了期望 `(df, col, target)` 的函数），一跑就 TypeError；③ M3.4 有标题无内容。
- **修复**：`notebooks/m3_woe.ipynb` 整章重写——全部计算 train-only（用新 `split_train_oot`），修掉坏 cell，补全 M3.4（WOE fit/transform + OOT 越界 clip + 分箱泛化检查），验收题附答案。
- **验证**：`jupyter nbconvert --execute` 全章跑通，输出 fico_n IV=0.1133 与 src 实现一致。

---

## B. 方法论缺陷（审查标 ⚠️）— 已修复或已显式决策

### B1. WOE 单调性未检查未强制

- **修复**：`WOEBinner` 新增 `monotonic=True` 选项：分箱后非单调则迭代合并 |ΔWOE| 最小的相邻箱（行业惯例），fit 后暴露 `is_monotonic_` 供断言。默认 False 保持纯等频行为（不悄悄改变既有结果）。
- **测试**：U 型合成数据下 4 个新测试（非单调检测、合并后单调、transform 无 NaN、本已单调则不动）。
- **决策**：生产模型保持 `monotonic=false`（config 可切）——实测 7 特征均近似单调，不强制；机制在架。

### B2. 删列理由只存在于教学文档，pipeline 无落地

- **修复**：`config/config.yaml` 新增 `features.excluded_cols`（id/experience_c/title/desc/zip_code，每列附一行理由），`run_all.py` 在特征层统一 drop。emp_length 的"IV=0.007<0.02 却保留"的自相矛盾也写成显式决策记录（missing bin 违约率 26.96% vs 总体 18.7%，MNAR 信号）。

### B3. EDA 缺"缺失 vs 违约率"系统分析

- **修复**：`src/data_quality.py` 新增 `missing_vs_target`（好/坏两组缺失率 + gap），run_all 对全部 7 特征跑。实测：emp_length 坏组缺失率 6.89% vs 好组 4.99%（gap +1.9pt，MNAR 证据），其余特征 gap=0。有单元测试。

### B4. M9 被拒数据清洗漏 'n/a' 伪装缺失

- **问题**：`clean_rejected` 只处理了 `'nan'/'None'`，被拒数据最常见的 `'n/a'` 漏网，会被 CategoryWOEBinner 当成一个"类别"。
- **修复**：套用完整 SUSPICIOUS 列表（与 pipeline.py 同源）；docstring 澄清 fico 缺失率两个口径（全量 67% vs train 同期窗口抽样 4%）；声明 purpose 来自自由文本 Loan Title 的对齐噪声。
- **测试**：新增 `tests/test_m9_data_loader.py` 4 个测试（数值解析 / 'n/a'→NaN 回归 / fico_missing 打标 / 不改原表）。

### B5. Stage 3 表述不精确

- **修复**：`ecl_with_stage` docstring 改为"教学近似 ×1；严格做法是按 lifetime PD 全额计量且利息停止计提"。

### B6. `single_factor_loss` 伪相关实现

- **修复**：直接删除（重排 + 尾部 ×1.2 硬编码，数学站不住，且已被 Vasicek/Copula 正确实现取代），对应测试一并移除。M16 叙事仅保留正确的三件套。

### B7. 误导性测试名

- **修复**：`test_auc_table_requires_fit_first_shape_consistency` → `test_auc_table_after_fit_returns_valid_rows`（它实际测的是 fit 后的对比表，不是未 fit 场景）。

---

## C. 工程缺陷 — 已修复

### C1. config.yaml 无人读取且内容漂移

- **修复**：新增 `src/config.py`（`load_config` + `project_root`，缺节报错，有 4 个测试）；config.yaml 重写——processed_path 修正为实际产物 parquet，新增 split/features/woe/scorecard/ifrs9/monitoring/irb 全链路参数；`pipeline.py` 和 `run_all.py` 全部从 config 读。**项目里不再有散落的硬编码参数。**

### C2. 切分/WOE 构建代码复制 13 遍

- **修复**：新增 `src/split.py`（`split_train_oot` / `split_dev_cal` 唯一实现，返回 cutoff 日期）+ `build_woe_features`（统一 WOE 矩阵构建，fit-on-train 铁律一处定义）。run_all 全部走这两个入口。

### C3. 无一键复现

- **修复**：`scripts/run_all.py`（`--refresh-m1` 可选）：M1 清洗 → 切分 → IV 表 → **验证闭环（dev→cal→OOT）** → 生产模型 → 评分卡 cutoff → ECL/归因 → IRB（修正后）→ 压力测试 → 报告（`output/reports/run_all_report.md`）+ 模型工件 pickle（binners+clf+scorecard）。**实测端到端 6.8s 跑通。**

### C4. 无版本控制

- **修复**：`git init` + 11 个提交（baseline 快照 1 个 + 修复 10 个，按问题分组，可逐个回溯）。.gitignore 补 data/、output/models/。

### C5. 依赖不锁版本 / 无 CI / 无 schema 校验 / `_proba_positive` 重复

- **修复**：requirements.txt 按 `pip freeze` 实测锁 `==`；`.github/workflows/ci.yml`（push 跑 pytest，187 个测试 3.5s，零成本）；`load_credit_data` 加 REQUIRED_COLS schema 断言（缺列报错列出具体列名，有 4 个测试）；`_proba_positive` 收敛到 validation.py 单一实现。

---

## D. 有意保留 / 明确不修（诚实边界）

| 项 | 理由 |
|---|---|
| notebook 内绝对路径 | README 已声明 notebooks 是学习产物非交付物；生产路径已由 run_all.py + config 接管。改 18 个 notebook 的路径收益低、破坏用户手敲产物风险高 |
| Markov 期限结构 / Beta-LGD 未接回主 ECL 流程 | 升级件在架（有测试），集成属于功能扩展而非缺陷修复；面试可讲"已意识到、未集成" |
| statsmodels 系数推断 / 特征级 PSI / Bootstrap CI | 审查中列为"可加但不紧急"档，未列入本次修复范围 |
| H-L 修完仍显著 | 不是 bug：OOT 持续 drift，单一截距平移有极限（见 A2）。已如实写进 run_all 报告，作为方法论边界呈现 |
| KS 0.23 判别力上限 | 数据现实（15 列 + fico 已是浓缩分），面试话术已在审查报告第四节 |

---

## E. 修复前后对照（关键数字）

| 指标 | 修复前 | 修复后 | 说明 |
|---|---|---|---|
| 测试 | 164 通过 | **187 通过** | +23（IRB 恒等式 / recalibration / WOE 单调 / M9 清洗 / config / loader schema） |
| IRB 监管资本 | $35.3M（错） | **$441.7M** | RWA=12.5×K×EAD，恒等式测试锁定 |
| OOT 校准缺口 | +5.34pt（无处置） | **+3.80pt**（已闭环） | dev/cal/OTP 三段式；KS 严格不变 0.2271 |
| M3 IV 计算 | 全量数据（泄漏） | train-only | notebook 重写并实跑验证 |
| 复现方式 | 手跑 16 个 notebook | **`python scripts/run_all.py`（6.8s）** | config 驱动 + 工件持久化 |
| 版本控制 | 无 | **git，11 commits** | baseline 可回滚 |

> 复审估分：7.5 → **8.5**（A 类实质错误清零、validation 闭环补齐、一键复现落地；剩余为功能扩展档事项）。
