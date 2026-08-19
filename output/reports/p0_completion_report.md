# P0 完善报告（Master Scale / Reason Codes / Adversarial Validation / Model Card / Challenger）

> 日期：2026-08-19
> 前置：`benchmark_uplift_plan.md`（对标分析，P0 五项）
> 本文档：按求职价值排序逐项交付的证据。
> 状态：**5/5 全部完成**。测试 187 → **204 全绿**；`run_all.py` 端到端实跑验证（含新模块）。

---

## 完成顺序与理由（按求职价值排序）

| 序 | 模块 | 为什么这个优先级 |
|---|---|---|
| 1 | Master Scale | 欧洲银行 PD 模型**标配交付物**，IRB/IFRS9 挂载点；学生项目几乎无人做，单点区分度最大 |
| 2 | Reason Codes | FCRA/Reg B 合规功能，**功能已存在只差包装**，半天杠杆最高 |
| 3 | Adversarial Validation | Kaggle 圈技术 × 风控 drift 分析的合流点，把 PSI 单数字升级为特征级归因 |
| 4 | Model Card | SR 11-7 治理交付物，简历可写 "produced SR 11-7-aligned documentation" |
| 5 | Challenger 框架 | 零代码叙事重构，把 M6 的 XGB 对比装进监管语言 |

---

## 1. Master Scale ✅（src/master_scale.py + 7 测试）

**做了什么**：
- `build_master_scale`：连续分数 → 12 个等频等级（1=最好），每级输出分数区间 / n / 占比 / 模型 PD / 实际违约率 / **calib_ratio**（校准因子）
- `assign_grades`：生产打分定级（越界 clip，与 WOE 同理念）
- `grade_mix_by_year`：各发放年等级构成漂移（组合结构）
- `grade_default_rate_by_year`：每等级各年违约率（等级质量 backtesting，<200 样本格子按监管惯例置 NaN）

**诚实边界（写进 docstring 和报告）**：真实迁移矩阵需存量组合 panel 重打分；发放截面数据只能做等级稳定性等价物。

**真实数据实测**（OOT 40.4 万人）：
- 等级 PD 单调：5.9% → 34.5%；实际违约率 7.4% → 43.9%
- **calib_ratio 全级 1.26~1.37**——一致性印证"系统性低估 ~1.3×"而非个别等级失效（与 H-L 结论互为证据，面试可讲这个交叉验证）
- 等级构成漂移：grade 1 占比 2016 年 6.66% → 2018 年 12.36%（组合向好迁移）

## 2. Reason Codes ✅（src/reason_codes.py + 6 测试）

**做了什么**：
- `generate_reason_codes(scorer, X, top_k)`：基于 `score_components()` 的线性可加分解，取**扣分最重的 top-k 特征**，输出业务化名称（"Credit score (FICO) (-9 pts)"）
- `format_rejection_notice`：渲染完整模拟拒贷通知书——含分数、逐条理由、WOE 相对性说明、**FCRA 信用报告权利告知**
- 测试锁定：reason 确实是分项贡献最负的特征（与 score_components 逐行对账）；高分行不出具通知

**实测输出**（OOT 最低分申请人，482 分 vs cutoff 520）：
```
1. Loan purpose (-12 pts)
2. Credit score (FICO) (-9 pts)
3. Debt-to-income ratio (-9 pts)
```

## 3. Adversarial Validation ✅（src/drift.py + 4 测试）

**做了什么**：
- `adversarial_validation(X_train, X_oot)`：train 标 0 / OOT 标 1，4 折交叉验证 Logistic 分类器（用与主模型相同的 WOE 特征，同一度量衡）
- 输出：AUC（0.5=无漂移）+ 特征级 \|coef\| 排序（**谁在漂**）+ 四档判定文本

**真实数据实测**：AUC **0.5734（轻度漂移）**，漂移源排序：**revenue (1.38) > loan_amnt (1.00) > emp_length (0.76) > ... > fico (0.28)**。
→ 面试新故事："PSI 只告诉我漂了 0.02，adversarial validation 告诉我**收入分布**是头号漂移源——而 fico 反而稳定。这决定了处置是'提高校准频率'而不是'重训'。"

## 4. Model Card ✅（output/reports/model_card.md）

8 节 SR 11-7 对齐模板：①模型标识与预期/不预期用途 ②数据（含切分/排除列/已知局限）③方法论（含 champion/challenger、recalibration、RI）④性能（OOT 实测全表）⑤局限性与 **MoC 建议**（calib_ratio 1.3× → 报送口径上调或加保守加成）⑥监控计划（5 指标×绿黄红阈值×触发动作表）⑦治理与合规（开发/验证分离、有效挑战、204 测试、CI）⑧参考。

## 5. Challenger 框架 ✅（src/benchmark.py 叙事重构）

docstring 与 `recommend()` 重写为 SR 11-7 语言：Champion=Logistic（可解释、监管友好）/ Challenger=XGBoost（performance ceiling probe）/ materiality threshold（≤1pt 维持、1~5pt 信号回流特征层、>5pt 触发 escalation 先查泄露）。零行为变更，语义升级。

---

## 集成与验证

- `run_all.py` 新增 §8 Master Scale（三张表）、§9 Adversarial Validation、§10 Reason Codes 通知书示例；端到端实跑通过（新报告 163 行）
- 测试：**204 passed**（原 187 + master_scale 7 + reason_codes 6 + drift 4）
- git：5 个功能 commit + 1 个集成 commit，全部原子化可回溯

## 面试话术增量（做完 P0 解锁的三句话）

1. "我的 master scale 有 12 个等级，每级 calib_ratio 稳定在 1.3 左右——这个一致性告诉我问题是系统性低估而非个别等级失效，所以处置是 recalibration 而不是重分箱。"
2. "拒贷给理由是 FCRA/Reg B 的硬要求，我的评分卡从线性可加分解自动生成 top-3 reason codes 并出具 adverse action notice——这是合规功能，不是可视化。"
3. "PSI 只说漂了多少，adversarial validation 说谁在漂：我的 train-vs-OOT 分类器 AUC 0.57，头号漂移源是收入分布，fico 反而稳定——所以处置是校准不是重训。"

## 剩余（P1/P2，未做，见 benchmark_uplift_plan.md）

P1：州级特征/比例特征（7→9 个过行业线）、rolling-origin CV、Bootstrap CI、scorecardpy 对账、WOE 可视化、季度滚动 backtesting 图。P2：LightGBM challenger、MLflow、Streamlit 现场 demo、英文 README + 博客。
