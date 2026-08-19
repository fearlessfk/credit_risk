# 对标分析：行业真实流水线 & 高赞项目 vs credit_project（面试降维打击计划）

> 日期：2026-08-18
> 调研来源（全部实抓）：
> - SR 11-7 / OCC 2011-12 监管框架（federalreserve.gov sr1107a1.pdf、OCC 2026-13）
> - ScoreCardModel 官方 Best Practices（scorecardmodel.readthedocs.io）
> - scorecardpy（github.com/ShichenXie/scorecardpy，798★，Python 评分卡事实标准库）
> - Kaggle Home Credit Default Risk 2018（7194 队）技术总结（liugangjian.github.io，31 min 长文）
> - Kaggle Home Credit - Credit Risk Model Stability 2024（官方 metric 把稳定性写进损失函数）
> - 爱丁堡大学 Credit Research Centre《Credit Risk Scorecard Design, Validation and User Acceptance》

---

## 一、我们目前是什么水平（先定位，再改进）

### 1.1 三个平行世界，三把尺子

| 世界 | 尺子 | 我们的位置 |
|---|---|---|
| **应届生/求职作品集** | WOE + LR + AUC，notebook 即项目 | **前 1%**。187 测试 + CI + 一键复现 + git 已超过绝大多数；多数同类止步于"跑通 sklearn" |
| **GitHub 高赞 credit 项目**（scorecardpy 798★、各类 end-to-end repo） | 功能完整度 + 代码质量 | **评分卡核心 ≈ 持平 scorecardpy（我们有它 80% 功能：分箱/WOE/IV/评分缩放/PSI），且多出它没有的整个下游（ECL/IRB/压力/VaR/拒绝推断）**；它有而我们没有的：交互调箱（woebin_adj）、出图（woebin_plot）、var_filter 一键筛选 |
| **Kaggle 竞赛圈**（Home Credit 系） | 特征工程火力 + 模型集成 + AUC | **明显落后**。他们 7 张关系表 5000 万行做聚合/时窗/趋势特征 + LGBM/XGB/CatBoost 两层 stacking + OOF + adversarial validation；我们单表 15 列 + 单模型。但注意：这是**数据上限**不是方法上限，且 Kaggle 圈普遍不懂监管 |

### 1.2 按银行 Model Risk 部门（SR 11-7 三支柱）打分

| SR 11-7 支柱 | 要求 | 我们现状 | 完成度 |
|---|---|---|---|
| Conceptual Soundness | 方法论合理、变量选择有理由、文档支撑 | WOE/IV/单调/VIF/删列理由/config 决策记录 | **80%** |
| Ongoing Monitoring | 上线后持续监控 PSI/校准/区分度 + 阈值预警 | M15 三维度 + 阈值，但无按月滚动回放 | **60%** |
| Outcomes Analysis | backtesting、benchmarking、challenger | H-L 校准 + XGB benchmark + recalibration 闭环 | **70%** |
| Governance | 独立验证、findings 记录/整改、model card | **40%**——有审查报告/修复日志的雏形，无正式模板 |

**结论：定位 = "有银行方法论骨架和工程纪律的学生项目天花板，缺三样东西：ML 火力、监管交付物（master scale/reason codes/model card）、对抗性验证技术（adversarial validation）"。**

---

## 二、行业真实做法 vs 我们：逐环节差距（借鉴清单）

按银行 PD 评分卡真实生命周期排列，✅ 已达标 / ⚠️ 部分 / ❌ 缺失：

| # | 行业环节 | 行业真实做法 | 我们 | 差距与借鉴 |
|---|---|---|---|---|
| 1 | Target definition | roll-rate 分析定 90+DPD ever、观察期/表现期窗口设计 | 数据集自带 Default 列 | ❌ 缺叙事。面试必问"你的违约怎么定义的"——要能答 90+DPD、ever-delinquent、vintage window 概念（不用实现，必须能讲） |
| 2 | 样本设计 | dev/val/OOT 三段 + reject inference | ✅ 已有（含 dev/cal 校准段） | 超前。爱丁堡 CRC 规范就是 70/30 + OOT，我们一致 |
| 3 | 特征工程 | bureau/行为多表聚合：count/sum/mean/std/max/nunique + **时窗特征**（近 3/6/12 月）+ **趋势特征**（斜率）+ DPD 派生 | 单表 15 列，无派生 | ⚠️ 数据上限，但可以做：zip3→州级风险分组、issue_d 年份/金额比等比例特征（installment ratio 思路）、交互项。**面试话术：管线对新增特征零代码改动（WOEBinner 直接吃新列）** |
| 4 | 分箱 | 自动分箱 + **专家手工调箱并记录理由**（scorecardpy 的 woebin_adj 是为此而生）| 自动等频 + 单调合并 | ⚠️ 缺"人工干预点"。行业惯例：分析师看图后手动改边界。补法：给 WOEBinner 加 `breaks_override` 参数 + config 里记录调整理由——这就是"conceptual soundness 的人证" |
| 5 | 变量筛选 | var_filter（缺失率/IV/同值率三重过滤）+ 相关性 \|r\|>0.7 + 业务否决 | IV 表 + VIF + config 决策 | ✅ 基本达标，可补一键 `var_filter` 等价物 |
| 6 | **Master Scale** | 分数→12-20 个等级→每级校准 PD→**等级迁移矩阵**（1 年迁移表）→稳定性 | ❌ 完全没有 | **欧洲银行 PD 模型的标配交付物，IRB/IFRS9 都要挂在 master scale 上。这是我们最大单点缺失** |
| 7 | PD 性质 | PIT（IFRS9 定价用）vs TTC（IRB 资本用）区分 + 宏观调整 | ❌ 未涉及 | 欧洲面试高频概念。我们 stress 模块的 logit-宏观回归就是 macro-adjusted PIT 的雏形——只差把它讲出来 |
| 8 | 校准 | 分级校准到 central tendency + MoC（Margin of Conservatism，数据缺陷保守性加成） | ✅ 截距 recalibration | ⚠️ 有 MoC 概念缺口：IRB 要求数据/方法论缺陷要加保守加成，面试能讲即得分 |
| 9 | **Reason codes** | FCRA/Reg B 合规：拒贷必须给理由 = **扣分最多的 top 2-4 特征**（ScoreCardModel 文档原话） | ✅ **功能已实现而不自知**——`score_components()` 就是 reason code 生成器 | **白捡的加分点：包一层 `generate_reason_codes(top_k=3)` + 一张模拟拒贷通知书，合规叙事直接上大分** |
| 10 | Challenger model | SR 11-7 "effective challenge"：必须有挑战者模型 + 差距阈值 + 升级路径 | ⚠️ 有 XGB 对比但没按 challenger 框架讲 | 重构叙事：Logistic=champion（可解释/监管友好），XGB=challenger（性能上限探针），M6 的 recommend() 差距阈值就是 materiality threshold |
| 11 | Outcomes analysis | 按时间回放的 backtesting（逐季重算 KS/AUC/校准） | ⚠️ 单点 OOT 验证 | 补"按 issue_d 季度滚动回放"一张图，M15 就从概念变实证 |
| 12 | Adverse data 治理 | 数据血缘、版本、MoC | ⚠️ git + config + checksum 提过 | 足够讲 |
| 13 | 文档 | Development Report / Validation Report / Model Card，年度重审 | ⚠️ 审查报告 + fix log | 补一份正式 Model Card（8 节模板已有先例） |

### 监管数值红线对照（ScoreCardModel 文档 / 爱丁堡 CRC）

| 行业标准 | 我们 | 判定 |
|---|---|---|
| 每特征最少 3 箱 | q=5 | ✅ |
| 每箱 ≥5% 总体 | 7 特征 × 等频 5 箱，最小箱占比 >15% | ✅（应写进报告自证） |
| \|r\| > 0.7 剔除 | VIF<10 + 相关矩阵 | ✅ 双保险 |
| 8-15 个特征 | 7 个 | ⚠️ 差一个（数据上限，可讲） |
| WOE ±3 封顶 | 无封顶 | ⚠️ 补 clip 一行代码 |
| val KS 与 train 差 ≤0.05 | OOT 0.2271 vs train 0.2161（反常方向已解释） | ✅ 且解释深度超标准 |
| PSI 月度/季度监控 | 有阈值无回放 | ⚠️（对应上表 #11） |

---

## 三、GitHub / Kaggle 高赞项目对标明细

### 3.1 scorecardpy（798★，Python 评分卡事实标准）

| 功能 | scorecardpy | 我们 | 备注 |
|---|---|---|---|
| split_df | ✅ | ✅ split.py（多了返回 cutoff） | 持平 |
| woebin（决策树+等频） | ✅ | ✅ 等频 + 单调合并（它没有单调合并！） | **我们反超一项** |
| **woebin_adj（交互调箱）** | ✅ | ❌ | 行业专家干预标配，值得补 |
| woebin_plot 出图 | ✅ | ❌（只有表格） | 面试展示吃亏，补 matplotlib 版 |
| var_filter | ✅ | ⚠️（分散在 IV/VIF/config） | 可整合 |
| scorecard 缩放 | ✅ | ✅（含回归测试锁定基准点/PDO） | **我们更强（有测试）** |
| perf_eva / perf_psi | ✅ | ✅ KS/AUC/H-L/PSI（多了 H-L 和 KS p 值） | **我们更强** |
| 下游 ECL/IRB/VaR/RI | ❌ | ✅ 全链路 | **独有，这是区分度主体** |
| 测试 | 几乎无 | 187 个 | **碾压** |

**用法建议（P1 必做）**：同数据跑一遍 scorecardpy，把它的 woebin/IV/分数 与我们的实现对账——"用第三方标准库交叉验证自研实现"，这是 Model Validation 职业思维的直接演示，面试可直接讲。

### 3.2 Kaggle Home Credit 2018（7194 队）值得偷的三件武器

1. **Adversarial Validation**（对账我们的 PSI）：训练一个分类器区分 train vs OOT，若 AUC 高→分布漂移；特征重要性 = **哪个特征在漂**。比 PSI 的单数字强在"定位到特征级"。我们 20 行代码就能加，直接解释"OOT 违约率 18.7→22.95% 是谁漂的"。
2. **时窗/趋势特征思想**：他们做 bureau 近 3/6/12 月聚合。我们的等价物：issue_d 年份 cohort、贷款金额/年收入比。哪怕只加 2-3 个派生特征，叙事从"静态申请评分"升级为"含时间维度"。
3. **OOF（out-of-fold）评估纪律**：我们单次拟合出系数；他们 5 折 OOF。我们加 rolling-origin 时序 CV（前 3 年训→第 4 年验，滚动），比随机 K 折更贴信用数据，面试一句话区分"懂时序的 DS"。

### 3.3 Kaggle Model Stability 2024（直接给我们背书）

该赛官方 metric：**gini(OOT 前 3 月)×44% + gini(OOT 后 3 月)×56%**——把"时间稳定性"直接写进损失函数，56% 权重压在更晚（更难）的时段。
**面试金句**："Kaggle 2024 年专门为时间稳定性办了一场比赛，把 56% 的权重放在 OOT 后半段——这正是我把 OOT 切分和 PSI/校准监控作为主线而非补丁的原因。行业和竞赛圈在 2024 年收敛到了同一个结论。"

---

## 四、降维打击行动清单（按优先级）

### P0 — 面试叙事级（每项 ≤ 半天，杠杆最高）

| # | 行动 | 产出 | 为什么是区分度 |
|---|---|---|---|
| 1 | **Reason codes**：`score_components` 包一层 `generate_reason_codes(top_k=3)` + 模拟拒贷通知书（markdown） | adverse action demo | FCRA/Reg B 合规叙事，美国监管条文 + 欧洲等价 GDPR/征信条例；**功能已存在只差包装** |
| 2 | **Adversarial validation**：train vs OOT 二分类 + 特征重要性 | 一张"谁在漂"表 | 直接升级 PSI 故事；Kaggle 圈技术 + 风控问题的合流点 |
| 3 | **Master scale**：分数 20 分一档→12 级→每级校准 PD→1 年迁移矩阵（train 内年份自迁移） | master_scale.py + 迁移热力图 | 欧洲银行 PD 模型标配交付物，IRB/IFRS9 挂载点；学生项目几乎没人做 |
| 4 | **Challenger 框架重构**：M6 结果表按 champion/challenger/materiality/escalation 重写叙事 | validation 章节改写 | SR 11-7 "effective challenge" 原词，零代码 |
| 5 | **Model Card**（正式 8 节模板：用途/数据/方法/性能/局限/监控/合规/版本） | model_card.md | 治理缺口补齐，简历可写"produced SR 11-7-aligned model documentation" |

### P1 — 技术火力级（每项 1-2 天）

| # | 行动 | 说明 |
|---|---|---|
| 6 | zip3→州级 WOE 特征 + 2-3 个比例特征（loan/income 型） | 特征数 7→9，过行业"8-15"线 |
| 7 | Rolling-origin 时序 CV + OOF 预测 | 替代单次拟合的评估纪律 |
| 8 | Bootstrap AUC/KS 95% CI + 特征级 CSI | 把点估计升级为区间估计 |
| 9 | scorecardpy 对账实验 | 第三方库交叉验证自研实现 |
| 10 | WOE ±3 clip + breaks_override（专家调箱）参数 | 对齐 scorecardpy woebin_adj |
| 11 | woebin_plot 等价可视化（每特征 WOE/违约率图） | 面试展示感官分 |
| 12 | 季度滚动 backtesting 回放图 | M15 从概念变实证 |

### P2 — 锦上添花（有余力再做）

13. LightGBM/CatBoost 加入 challenger 阵营（SHAP 已有）
14. MLflow 实验跟踪（或轻量 CSV experiment log）
15. PIT/TTC + MoC 专节文档（纯叙事）
16. Streamlit 单笔打分 demo（现场输入 fico/dti 出分数和 reason codes——面试现场演示杀手锏）
17. README 英文版 + 2 篇技术博客（"我如何发现 IRB 12.5 bug"/"reject inference 的负结果"）

---

## 五、面试降维打击话术框架

### 对三类对手的错位优势

- **vs Kaggle 型候选人**（stacking 熟但无监管概念）："我不仅做了 benchmark，还按 SR 11-7 的 challenger 框架定义了 materiality threshold 和升级路径；我的 XGB 不是为了刷 AUC，是 performance ceiling 的探针。"
- **vs 传统风控型候选人**（懂业务无工程）："187 个测试、CI、一键复现、模型工件 pickle——我的评分卡重训和部署不依赖任何 notebook。"
- **vs 同级学生**（唯一需要认真打的）：靠三个**独有故事**——① 发现并修复 IRB 12.5 因子（"我能抓监管公式错误"）② 校准失败的完整闭环与诚实残余（"我有 validation 成熟度"）③ reject inference 负结果的边界解读（"我有学术诚实"）。

### 三个新增强力点（做完 P0 后解锁）

- "拒贷必须给理由是 FCRA/Reg B 的硬要求，我的评分卡自动生成 top-3 reason codes，这是合规功能不是可视化。"
- "PSI 只告诉我漂了，adversarial validation 告诉我**哪个特征**在漂——我的 train/OOT 分类器 AUC 是 X，头号漂移源是 fico 分布迁移。"
- "我的 master scale 有 12 个等级和 1 年迁移矩阵，Stage 划分、IRB 资本、监控全部挂在这张刻度上——这是欧洲银行 PD 模型的标准交付形态。"

### 一句话总结当前水平

**方法论与工程纪律已在学生项目前 1%，但"监管交付物层"（master scale / reason codes / model card）和"对抗性验证层"（adversarial validation / 滚动 backtesting）是空白——补上 P0 五项（合计约 2-3 天工作量），项目就从"优秀学生作品"变成"初级 Model Validation 员工的真实工作产出"，这就是降维打击。**
