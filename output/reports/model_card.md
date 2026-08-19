# Model Card — LC Retail PD Scorecard (v1.1)

> 对齐 SR 11-7 / OCC 2011-12 模型风险管理文档要求（Model Validation 岗交付物格式）
> 日期：2026-08-19 | 数据版本：LC_loans_granting_model_dataset.csv（1,347,681 行）| 代码：commit `master`（见 git log）

---

## 1. Model Identification & Intended Use（模型标识与用途）

- **模型名**：Lending Club 零售贷款申请评分卡（Application PD Scorecard）
- **类型**：PD（Probability of Default）评分卡，WOE + Logistic Regression
- **预期用途**：申请审批（cutoff 三档：Reject/Review/Accept）、定价参考、ECL/IRB 下游计算的 PD 输入
- **不预期用途**：存量组合行为评分（无行为数据）、LGD/EAD 估计（本模型不含）、欺诈检测
- **使用者**：信贷审批（消费分数与 reason codes）、风险分析（消费 PD 与 master scale）
- **监管映射**：IFRS 9（ECL 输入）、Basel III IRB（F-IRB 零售 PD）、FCRA/Reg B（adverse action reason codes）

## 2. Data（数据）

- **样本**：2007-06 ~ 2018-12 发放的贷款，1,347,681 行 × 15 列
- **切分**：按 `issue_d` 时间排序，前 70% train（943,376）/ 后 30% OOT（404,305），cutoff **2016-04-01**；train 内部再切 dev（754,700）/ cal（188,676，仅用于 recalibration）
- **目标变量**：Default（1=违约），数据集预定义；train 违约率 18.71%，OOT 22.95%（population drift +4.24pt，主要来自 2016 后 vintage）
- **特征（7 个，全 WOE 编码，train-only fit）**：revenue / dti_n / loan_amnt / fico_n（数值等频 5 箱）+ purpose / home_ownership_n / emp_length（分类，低频并入 OTHER）
- **排除列及理由**（config 记录）：id（主键）、experience_c（零方差 99.998%）、title（自由文本）、desc（91% 缺失）、zip_code（zip3 高基数，未建模）
- **已知数据局限**：无 recoveries（LGD 用 0.45 假设）、无动态余额（EAD≈loan_amnt）、无 bureau/行为数据（判别力上限受 15 列约束）

## 3. Methodology（方法论）

- **特征工程**：WOE（缺失单独 bin；OOT 越界 clip 到首/末箱；单调合并选项已实现、默认关闭）；IV 筛查（fico 0.109 最强，emp_length 0.007 因 MNAR 信号保留——决策见 config）
- **模型**：sklearn LogisticRegression（无正则 MLE，L-BFGS），7 特征 WOE 空间；系数全负（与 WOE=ln(Good%/Bad%) 约定一致）
- **评分缩放**：Base 600 / Odds 50:1 / PDO 20（B=28.85，A=487.1），基准点与 PDO 均有回归测试锁定
- **校准闭环**：cal 段截距平移（logit 不动点迭代，KS 严格不变）：OOT 平均 PD 缺口 +5.76pt → +3.80pt
- **Champion/Challenger**：Champion=Logistic；Challenger=XGBoost（同特征、OOT-only 评估），materiality 阈值 1pt/5pt + 升级路径（SR 11-7 effective challenge）
- **拒绝推断**：真实 2700 万被拒申请，Fuzzy Augmentation（WOE 批准集-only fit；结论：系数几乎不变——LC 拒绝机制依赖 fico 且信息截断，方法只能缓解不能根治）

## 4. Performance（性能，OOT 2016-04~2018-12）

| 指标 | train | OOT | 解读 |
|---|---|---|---|
| KS | 0.2161 | **0.2271** | 反常方向已归因：OOT 时段违约分化更大（vintage 组成），PSI 0.0207 佐证无结构性断裂 |
| AUC | 0.6505 | **0.6585** | 判别力上限受 15 列数据约束（fico 已是浓缩征信分） |
| H-L p 值 | 0.0015 | <0.0001 | **校准不合格（诚实结论）**：系统性低估 ~1.3×；recalibration 后缺口收窄但 H-L 仍显著——静态截距平移无法追踪持续 drift |
| PSI（分数） | — | 0.0207 | 稳定（<0.1） |
| Adversarial AUC | — | 0.5734 | 轻度漂移；头号漂移源 revenue（\|coef\| 1.38） |

- **Master Scale**（12 级，OOT）：等级 PD 5.9%→34.5% 单调；calib_ratio 各级 1.26~1.37（一致性印证系统性低估而非个别等级失效）
- **IRB 资本（修正 12.5 因子后）**：RWA $5.52B，资本 $441.7M = K×EAD（恒等式测试锁定）
- **Reason codes**：自动生成 top-3 扣分特征 + 模拟 adverse action notice（见 run_all 报告 §10）

## 5. Limitations（局限性与 MoC 方向）

1. **判别力上限**：KS 0.23 vs 行业 0.4+——无 bureau/行为数据；缓解：管线对新特征零代码改动
2. **校准漂移未根除**：OOT 持续 drift，静态校准有极限；方向：时变校准 / 宏观因子调整（stress 模块 logit-宏观回归即雏形）
3. **LGD/EAD 为假设**：0.45 固定 LGD 无 downturn 调整、EAD 无 CCF；衰退期 ECL/资本被低估
4. **迁移矩阵不可识别**：发放截面数据无 panel 重打分；等级稳定性表为诚实等价物（后期 vintage 观察窗短，存在 seasoning 不足效应）
5. **MoC（保守性加成）建议**：对 calib_ratio 1.3× 的系统性低估，IRB 报送口径应对等级 PD 上调或加 MoC，直至 recalibration 复验通过

## 6. Monitoring（监控计划）

| 指标 | 频率 | 绿 | 黄 | 红 → 动作 |
|---|---|---|---|---|
| PSI（分数） | 月 | <0.1 | 0.1~0.25 | >0.25 → 重训 |
| 校准偏差 | 月 | <3pt | 3~5pt | >5pt → recalibration（dev/cal 重切） |
| AUC/KS | 季 | ≥0.62 | 0.58~0.62 | <0.58 → 触发模型评审 |
| Adversarial AUC | 季 | <0.55 | 0.55~0.70 | ≥0.70 → 特征级漂移归因 + 重分箱评估 |
| 等级 calib_ratio | 季 | 0.8~1.2 | 1.2~1.5 | >1.5 → 等级 PD 上调 |

## 7. Governance & Compliance（治理与合规）

- **开发/验证分离**：开发（本项目主线）与独立审查（`project_review_report.md` + `fix_log.md`，含 3 项实质问题发现与整改）已完成书面闭环
- **有效挑战**：Challenger 模型 + materiality 阈值 + 升级路径（benchmark.py）
- **合规输出**：adverse action reason codes（FCRA/Reg B 对齐）；拒贷通知书模板含信用报告权利告知
- **可复现性**：`python scripts/run_all.py` 一键端到端；配置集中于 config.yaml；**197+ 测试全绿**（CI：GitHub Actions）
- **版本**：v1.1（2026-08-19）：IRB 12.5 修正、recalibration 闭环、master scale、reason codes、adversarial validation、本 model card

## 8. References（参考）

- SR 11-7 / OCC 2011-12（Model Risk Management）
- Basel III IRB retail risk weight formula（CRE36）
- IFRS 9（ECL / staging）；FCRA §615(a) / Reg B §1002.9（adverse action）
- 项目内：`project_review_report.md`（审查）、`fix_log.md`（整改）、`benchmark_uplift_plan.md`（对标）、`run_all_report.md`（全链路实测）
