# credit_project 项目审查报告

> 审查人：10 年经验 Credit Risk Modeller / Model Validation + Python 工程化视角
> 审查日期：2026-08-18
> 审查范围：全部 18 个 notebook、13 个 src 模块、15 个测试文件（164 个测试实测全部通过，3.4s）、4 份报告、config、README
> 复算验证：所有关键数字（train 18.71% / OOT 22.95%、切分点 2016-04、KS 0.2161/0.2271、AUC 0.6505/0.6585、PSI 0.0207、校准缺口 +5.34pt、系数方向）均在真实数据上独立复算确认。

---

## 总评（一句话）

方法论主线（清洗→WOE→评分卡→OOT 验证→ECL→IRB/压力/VaR）完整、诚实、教学与生产分离的纪律罕见地好；但存在 **1 个实质性监管公式错误（IRB 缺 12.5 因子，资本低估 12.5 倍）**、**校准失败后没有闭环（无 recalibration）**、**工程上无一键复现且未纳入 git** 三类问题。

---

## 一、逻辑链条审查

### 1. 数据加载 — ✅ 通过

- `load_credit_data` 用 `low_memory=False` 读 134 万行，`issue_d` 按 `%b-%Y` 解析为 datetime，`errors='coerce'` 兜底。实测 time scope 2007-06 ~ 2018-12，无 NaT 残留问题。
- 15 列类型与 M1 报告一致（7 数值 + 8 文字）。

小改进：加列清单断言（防止上游换 schema 静默漂移）：

```python
REQUIRED_COLS = {'issue_d', 'Default', 'fico_n', 'dti_n', 'revenue', 'loan_amnt', ...}
missing = REQUIRED_COLS - set(df.columns)
if missing:
    raise ValueError(f'数据缺少预期列: {missing}')
```

### 2. 数据清洗 — ⚠️ 需要注意

| 检查点 | 结论 |
|---|---|
| 隐性缺失（NI、999） | ✅ `emp_length` 的 'NI'→NA、`dti_n` 的 999→NA，且有测试保护 |
| fico_n 不缩尾 | ✅ 只做 IQR 检测、未 winsorize —— 正确（FICO 有界 300-850，IQR "异常"是正常分数） |
| revenue 异常值 | ⚠️ IQR 检测了但**没有任何显式处理决策记录**。实际靠 WOE 分箱+transform 时 clip 兜底（合理），但"为什么可以不处理"没有写成文档 |
| 删列理由（id/experience_c/title/desc） | ⚠️ 理由成立（主键噪声 / top1=99.998% 近零方差 / 6 万+ 自由文本 / 91% 缺失），但**只存在于教学 cheatsheet，pipeline 里没有 drop 步骤**，`experience_c` 至今还在 parquet 里 |
| zip_code | ⚠️ zip3 标准化正确（'190xx'→'190'），但标准化后**从未使用也从未声明排除理由**（946 个 zip3，高基数；生产做法是并成 state 或做 zip3×risk 分组） |

建议在 `pipeline.py` 增加显式 drop 步骤并写明理由：

```python
DROP_COLS = {
    'id': '主键，unique=行数，纯噪声',
    'experience_c': 'top1 concentration 99.998%，近零方差',
    'title': '自由文本 61,452 唯一值',
    'desc': '缺失率 91.2%',
    'zip_code': 'zip3 基数 946，未纳入模型（备用：州级聚合）',
}
df = df.drop(columns=list(DROP_COLS))
```

### 3. EDA — ⚠️ 需要注意

- 违约率分布：✅ 总体 19.88%、按 purpose/home_ownership 分组（含样本量）、**月度违约率折线（Vintage 图）是亮点**——2016 后抬升清晰可见。
- 好坏对比：⚠️ 只覆盖 4 个数值特征（group means、revenue 直方图、fico 箱线图）；分类特征的好坏对比散落在 M1/M5，M2 本身不完整。
- 偏度/对数变换：✅ skew 检查→log1p 仅用于可视化，**没有把 log1p 塞进特征**（正确——WOE 分箱天然处理单调非线性，混用反而破坏"所有特征同一度量衡"的设计）。
- 相关性：✅ 相关系数矩阵 + M4 VIF 确认无 R>0.8 共线对；数值特征间最高相关未超阈值，最终 7 特征全保留。
- 缺口：没有"缺失 vs 违约率"的系统分析表（emp_length 缺失组 26.96% vs 总体 18.7% 这个关键证据只在 M5 验收题口述）。

### 4. 时间切分（OOT）— ✅ 通过（附一个观察）

- 逻辑正确：`sort_values('issue_d')` → 前 70% / 后 30%，切分点 2016-04-01，OOT 全程封存，全部统计量（WOE 边界、中位数）只在 train fit——M4-M16 逐 notebook 落实。
- Vintage Effect：✅ **被识别且诚实解读**。M7 验收题明确记录了反常现象"OOT KS (0.2271) > train (0.2161)"并给出正确解释（OOT 时段违约分化更大/样本组成变化），这是面试加分点。
- Population Drift：✅ 18.71% → 22.95% 被量化，并在 M8（H-L 失败，OOT 各档 actual_rate 系统性高于 pred）和 M15（校准偏差 +5.34pt）被正确追踪为**校准问题而非排序问题**（PSI 仅 0.0207，分数分布稳定）。
- ⚠️ 唯一缺口：识别之后**没有做 recalibration 闭环**（见第 8 点）。

### 5. WOE/IV（M3）— ⚠️ 需要注意

- 分箱逻辑：✅ `WOEBinner` fit/transform 分离、train-only fit、OOT 越界 clip 到首/末箱（有日志）、缺失单独 bin、`CategoryWOEBinner` 低频合并 OTHER + 未见类别落 OTHER——这是生产级模式，明显好于多数学生项目。
- WOE 单调性：⚠️ **未检查也未强制**。qcut 等频分箱不保证 WOE 单调，本项目数据上 fico/dti 恰好近似单调，但缺少"非单调箱合并"的步骤和单调性断言。行业标准做法：

```python
def merge_to_monotonic(table: pd.DataFrame, max_bins: int = 5) -> pd.DataFrame:
    """迭代合并使 WOE 单调（升或降）。非单调时合并差异最小的相邻箱。"""
    ...
# fit 后断言
direction = np.sign(np.diff(table['woe']))
assert (direction >= 0).all() or (direction <= 0).all(), f'{col} WOE 非单调，需合并分箱'
```

- IV 阈值：✅ <0.02 无预测力 / 0.1~0.3 中等 / >0.5 查泄露，标准。
- 小箱：✅ q=5 × 94 万行 → 每箱 ~19 万；分类 min_samples=1000，无小箱问题。
- ❌ 两个具体问题：
  1. **M3 notebook 在全量数据（train+OOT 合并）上算 WOE/IV**——探索阶段的轻度 look-ahead（M4 起已纠正为 train-only，但 M3 的 IV 排序结论可能已影响特征选择）。
  2. **m3_woe.ipynb cell 5 代码是错的**：`calc_iv(ct)` 把 crosstab 传给了期望 `(df, col, target)` 的函数，跑起来直接 TypeError（`col` 缺参）。该 notebook 也没写完（M3.4 标题在头、内容缺失）。
- ⚠️ 一个自相矛盾：emp_length IV=0.0074 < 0.02（按你自己 docstring 的标准是"无预测力"），但进了最终 7 特征。合理辩护是 missing bin 本身是风险信号（缺失组违约率 26.96%），但这必须写进文档，否则面试官用你自己的规则质问你会很被动。

### 6. VIF（M4）— ✅ 通过

- 迭代剔除（每次剔除后重算）、threshold=10、在 WOE 转换后的 train 矩阵上算、dropna 处理（dti 的 38 个 NaN）、有 `select_features_by_vif` 生产函数 + 测试（twin 特贯被正确剔除）。
- 实测 7 特征 VIF 全部达标，无剔除发生——结论正确。

### 7. Logistic 评分卡（M5）— ✅ 通过

- 系数方向：✅ 实测 β 全负（revenue -1.08、dti -0.75、loan_amnt -1.72、fico -0.99、purpose -0.87、home_ownership -0.77、emp_length -0.90）。与 WOE=ln(Good%/Bad%) 约定（WOE 越大越安全）在数学上**必然**全负——方向正确且面试可推导。
- 评分卡转换：✅ `Score = A − B·z`，`B=PDO/ln2=28.85`，`A=600−B·ln(50)=487.1`；基准点回代（Good/Bad=50 → 恰 600 分）、odds 翻倍恰 +20 分，均有**回归测试**锁定（`test_reference_odds_maps_exactly_to_base_score`、`test_doubled_odds_adds_exactly_pdo`）——这是教科书级实现。
- PDO/基础分：✅ 600/50:1/PDO 20 是行业常见旋钮（FICO 风格），对 Lending Club 的实际 odds 尺度也合适（OOT 实际违约率 23% → odds ≈ 3.4:1，分数落在低段，符合预期）。
- 手写 MLE vs statsmodels 验收（abs_diff<0.01）是亮点。
- ⚠️ 小缺口：生产版 `LogisticClassifier` 用 sklearn，无系数标准误/p 值/CI（statsmodels 对比只在 notebook）。面试讲"系数显著性"时没有生产支撑。建议 `summary()` 方法可选调用 statsmodels 重拟合输出推断统计。

### 8. OOT 验证（M7/M8）— ⚠️ 需要注意（最大行动项）

- 区分度：✅ KS/AUC train vs OOT 正确对比（0.2161→0.2271 / 0.6505→0.6585），反常方向被解释；KS 渐近 p 值（Smirnov + Kolmogorov 生存函数）是超出学生水平的加分实现。
- PSI：✅ 手写、基准十分位边界、eps 防零，0.0207 → 稳定；单调变换不变性有测试。
- 校准：✅ H-L 手写正确，**诚实报告了校准不合格**（train p≈0.0015、OOT p≈0）——这是本项目最"像真实 validation 报告"的地方。
- ❌ 但验证发现了问题却没有处置：**没有实现 recalibration**。Model Validation 的完整循环是"发现偏差→量化→修复→复验"，目前停在第三步。最小实现（logit 截距平移）：

```python
def recalibrate_intercept(clf, X_val, y_val) -> LogisticClassifier:
    """用时间上早于 OOT 的验证切片（如 train 的最后 20% 按时间切）平移截距，
    使整体预测违约率对齐实际违约率。禁止用 OOT 本身校准（那是作弊）。"""
    p = clf.predict_proba(X_val)
    gap = np.log(y_val.mean() / p.mean())        # logit 空间的整体偏移
    clf.model_.intercept_[0] += gap
    return clf
```

> 注意红线：recalibration 的数据不能是 OOT（否则 OOT 验证失效）。正确做法是把 train 再按时间切成 dev/cal（如 2015-01 之前 dev、之后 cal），在 cal 上校准，再在 OOT 上复验 H-L。这一套讲出来就是完整 validation 闭环故事。

### 9. IFRS 9 映射（M11-M12）— ⚠️ 需要注意

- ECL 计算：✅ PD×LGD×EAD 数学正确，组合汇总、占比、人均归因都对（复算 ECL $491.8M 与报告 $4.9 亿一致）。
- 假设声明：✅ LGD=0.45（缺 recoveries）、EAD≈loan_amnt（缺动态余额）在 docstring、notebook、面试话术三处显式声明——诚实。
- Stage 划分：⚠️ 用 PD 分位数（q70/q90）切 Stage 是**已声明的教学简化**，方向对（PD 越高 Stage 越高），但面试要能说清真实标准：Stage 2 触发是 SICR（相对初始确认时信用风险显著上升，常用 30 天逾期 / PD 翻倍阈值 / 下调评级），不是横截面分位数。
- 两个概念瑕疵：
  1. Stage 3 的"全额 ECL"实现是 ×1（PD 已经高但不是 1）——教学上说得过去，但严格说 Stage 3 应按 lifetime PD×LGD×EAD 计量且利息停止计提，×1 的说法不精确。
  2. Stage 2 的 lifetime 用固定 ×2 tenor——已知简化，OK。
- ✅ 亮点：Markov 链 PD 期限结构（转移矩阵幂）和 Beta-LGD 矩匹配是真正的 Quant 升级，且数学正确（有测试锁定矩匹配）。但它们**没有接回主 ECL 流程**（主流程仍是静态 1 年 PD × 固定 LGD），面试要能说明"升级件在架，未集成"。

### 10. 拒绝推断（M9）— ✅ 通过（真实数据 + 诚实结论）

- 方法：Fuzzy Augmentation（每个被拒样本拆成权重 p/1-p 的两个伪样本 + sample_weight 重训）——实现正确，权重逻辑有测试逐项验证。
- 工程设计好：WOE 只用批准集 fit（被拒无标签）、被拒 fico 缺失中位数填充 + `fico_missing` 打标、越界 clip 复用 M6 机制、2700 万行 gzip 分块读 + 时间窗抽样。
- **诚实解读是全项目最有面试价值的部分**：增强法后系数几乎不变 → 正确归因于"LC 拒绝机制高度依赖 fico、信息被截断、不可观测成分多"，结论"只能缓解不能根治"。
- ⚠️ 三个小瑕疵：
  1. `clean_rejected` 没有套用 SUSPICIOUS 列表——被拒数据 `emp_length` 的 'n/a'（该数据集最常见的缺失伪装）没被识别，会被当成一个"类别"进 CategoryWOEBinner。
  2. fico 缺失率口径混乱：`data_loader.py` docstring 写 67%，notebook 说抽样窗口 4.3%——两个数字都对（全量 vs 时间窗抽样），但没有说明。
  3. 被拒的 `purpose` 来自自由文本 `Loan Title`，与批准数据的 14 类 purpose 对齐噪声大（未见类别全落 OTHER）——可用，但应声明。

```python
# 修复 1
SUSPICIOUS = ['NI', 'n/a', 'N/A', 'Not Available', '', ' ', 'None', 'null']
for c in ['purpose', 'zip_code', 'addr_state', 'emp_length']:
    out[c] = out[c].replace(SUSPICIOUS, np.nan)   # 现在 astype(str) 后 'n/a' 漏网
```

### 11. M13-M16 进阶模块

**M13 IRB — ❌ 有问题（本项目唯一的实质性公式错误）**

- ρ 曲线 `0.03+0.16·exp(−35·PD)`（other retail）和 K 公式本身实现正确。
- **但 RWA 少乘 12.5**。巴塞尔定义：`RWA = 12.5 × K × EAD`，最低资本 = 8% × RWA = K×EAD。当前实现 `RWA = K×EAD; capital = RWA×8%` → **资本被低估 12.5 倍**。实测：实现值 $35.3M，正确值 $441.7M（=K×EAD）。
- 传染范围：M14 压力表的 capital 绝对值、M16 "经济资本 $4.5M vs 监管资本 $35M" 的对比叙事（修复后监管资本 $441.7M，与经济资本的相对关系完全改变）。
- 对 Model Validation 岗位来说这是面试官一眼能抓的点（8% ↔ 12.5 互为倒数是资本计量的常识）。修复：

```python
def rwa_and_capital(...):
    k = irb_retail_capital(pd_prob, lgd, correlation=correlation)
    rwa = 12.5 * k * e                    # ← 加 12.5
    return {
        'k': k,
        'rwa_total': float(rwa.sum()),
        'capital': float(rwa.sum() * capital_ratio),   # = K×EAD（当 ratio=8%）
        'ecl_total': float((pd * lgd * e).sum()),
    }
# 同时更新测试 test_rwa_capital_ratio 的断言语义
```

**M14 压力测试 — ✅ 通过**（倍数法 + logit-宏观回归升级，非线性对比"ECL 线性 vs K 非线性"的解读正确；但 capital 基数被 M13 bug 污染，修 M13 后需重跑）。

**M15 监控 — ✅ 通过**（PSI/校准/区分度三维度 + 阈值预警是正确的框架；局限：演示性质，没有按月滚动的时间切片监控循环）。

**M16 组合 VaR — ⚠️ 需要注意**：
- 蒙特卡洛、Vasicek 单因子、Gaussian/t-Copula、GPD-EVT 四件套实现都正确，"独立违约尾部薄 → 引入相关性 → 尾部变厚"的升级路径讲得很好。
- `single_factor_loss` 是伪相关（重排 + 尾部 ×1.2 硬编码），数学上站不住，且已被 Vasicek/Copula 取代——**建议直接删除**，留着会被追问。
- 蒙特卡洛用 Python for 循环 5000 次×40 万客户偏慢，可向量化（一次生成 (n_sim, n) 矩阵，40 万×5000=2e9 元素太大，可分块）；面试提"我会分块向量化"即可。

---

## 二、代码质量审查

| 维度 | 评价 | 证据 |
|---|---|---|
| 单一职责 | ✅ 良好 | 函数粒度合适；`validation.py` 混 M7/M8、`scorecard.py` 混 M10 cutoff 属可接受的内聚（同域），且有分区注释 |
| Docstring | ✅ 优秀 | 每个函数有中文业务含义 + 数学公式 + 解读阈值 + 用法示例；如 `psi` 连单调变换不变性都写了 |
| 命名 | ✅ 优秀 | `missing_woe_`/`others_woe_`/`merged_categories_`（sklearn 风格尾下划线）、`ecl_share`/`exp_share` 一眼懂 |
| 重复代码 | ⚠️ 两处 | ① **train/OOT 切分 + 7 特征 WOE 构建在 13 个 notebook 里复制了 13 遍**（src 里没有 `split_train_oot()` 和 `build_features()`！）；② `_proba_positive` 在 validation.py 和 benchmark.py 各一份 |
| 测试覆盖 | ✅ 164 个全过（3.4s），happy path + 边界 + 异常 + 回归测试（A 的符号、clip 边界、列序校验）都有 | 缺口：`data_loader.py` 无测试；无 pipeline 集成测试；无真实数据冒烟测试；`test_auc_table_requires_fit_first_shape_consistency` 名不符实（没测未 fit 场景） |
| 一键复现 | ❌ 不满足 | `pipeline.py` 只覆盖 M1；M2-M16 只能逐个手跑 notebook；notebook 里**绝对路径硬编码**（`C:\Users\86176\Desktop\...`）换机器即挂；`config.yaml` 存在但**没有任何代码读它**，且内容已漂移（`processed_path: credit_clean.csv`，实际产物是 parquet） |
| 版本控制 | ❌ 项目不是 git repo | `.gitignore` 写了但没 `git init`；与"改完就 commit"的自定纪律矛盾 |
| 日志 | ⚠️ 部分 | pipeline 有标准格式 logging；其余模块基本静默（仅 WOEBinner 有 clip warning）；训练/验证关键节点无日志 |
| 依赖管理 | ⚠️ | requirements 全部 `>=` 不锁版本，不可精确复现；无 pyproject.toml |
| 卫生 | ⚠️ | `__pycache__`/`.pytest_cache` 残留在项目里（无 git 所以谈不上误提交，但应清理） |

---

## 三、扩展建议

### 1. 最重要的 3 个改进点（按优先级）

1. **修复 IRB 的 12.5 因子**（半小时工作量，价值最高）。这是唯一的"实质性错误"，直接命中你目标岗位（Model Validation / IRB 监管资本）的核心知识。修完重跑 M13/M14/M16 并更新面试话术。
2. **补上 recalibration 闭环**。你已经有全项目最诚实的发现（H-L 失败、+5.34pt 校准缺口），差最后一步"修复+复验"就构成完整的 validation 故事：train 内部再按时间切 dev/cal → cal 上做截距平移 → OOT 复验 H-L。这一步把项目从"会跑指标"升级为"会走模型治理流程"。
3. **一键复现：把切分和特征构建收进 src，写 `scripts/run_all.py`**。新增 `split_train_oot(df, ratio)` + `build_woe_features(train, oot)`（消灭 13 处复制），pipeline 从 M1 串到 M10 出最终报告；notebook 里的绝对路径全部改相对路径 + 读 config.yaml（先把 config 的 csv/parquet 漂移修掉）。

### 2. 可以加但不紧急

- WOE 单调性合并 + fit 时断言
- statsmodels 推断统计（系数标准误/p 值/CI）挂到 `LogisticClassifier.summary()`
- 特征级 PSI（监控每个 WOE 特征的漂移，不只总分）
- Bootstrap AUC/KS 置信区间
- 用 LC 全量数据的 `recoveries`/`total_rec_prncp` 做真实 LGD（把 0.45 假设换成估计）
- zip3 → state 级风险分组特征（把浪费掉的地理信息用起来）
- 按月滚动监控模拟（把 M15 从"概念演示"变成"时间序列回放"）
- Model card / assumptions register（README 里的 Assumptions & Limitations 章节）

### 3. 面试官最可能追问的 5 个薄弱点 + 回答思路

1. **"KS 只有 0.23 / AUC 0.65，行业评分卡通常 0.4+，你的模型是不是不行？"**
   思路：不辩护数字，解释结构原因——数据集只有 15 列，fico 本身已是浓缩的征信分数（信息上限被锁死）；行业高分卡靠 50-100+ 维原始征信行为数据。强调：方法论正确性（无泄漏、train-only fit、OOT 验证）比刷 KS 更重要；并主动说"如果给我 bureau 原始数据，我的管线可以直接扩特征"。
2. **"你的模型校准失败了（H-L p≈0），为什么没修？"**
   思路：先答诊断——OOT 时段违约率 22.95% vs train 18.71%，是 population drift 导致的系统性低估，PSI 0.02 说明分数分布稳定、排序能力未受损；再答处置——recalibration（截距平移/Platt），数据用 train 内部时间切片而非 OOT；最后说对业务的影响排序：审批 cutoff 不受影响（只用排序），定价和 ECL 受影响（用绝对概率）。
3. **"IRB 公式里 12.5 是什么？8% 和它什么关系？"**（修复后必被问）
   思路：K 是每单位 EAD 的资本要求，监管令 RWA=12.5·K·EAD 正是为了让 8%·RWA=K·EAD——12.5 是 8% 的倒数，保证 IRB 资本与标准法在同一充足率框架下可比。
4. **"Reject Inference 做了等于没做（系数没变），为什么？"**
   思路：这是数据现实不是方法失败——LC 拒绝机制高度依赖 fico 且被拒样本 67% 无 Risk_Score，可见特征上的信息被截断；增强法只能缓解不能根治；替代方案（parceling、外部数据、shadow scoring）及各自假设。能把"负结果"讲清楚比假装有效更可信。
5. **"EAD 用贷款额、LGD 固定 45%，这两个假设有多致命？"**
   思路：EAD≈funded amount 忽略了 CCF（信用卡/循环额度违约前余额会膨胀）；LGD 应有期限结构和 downturn 调整（IRB 要求 downturn LGD），固定 45% 在衰退期会低估。改进：LGD 用历史回收数据估计 + Beta 分布建模不确定性（项目里已有 lgd_beta_samples，说明"已意识到"）。

### 4. 工程化还缺什么

- **git**：init + 按 M 模块粒度提交（当前完全裸奔）
- **配置真正生效**：`src/config.py` 读 config.yaml，路径/比例/特征清单/阈值集中；修掉 csv/parquet 漂移
- **一键入口**：`scripts/run_all.py`（data→clean→features→model→validate→report，带 logging + tqdm）
- **CI**：GitHub Actions，push 跑 pytest（164 个测试 3.4s，零成本）
- **锁版本**：`requirements.txt` 改 `==` 或用 `pip freeze` / uv lock
- **模型工件持久化**：WOEBinner 对象 pickle/joblib 存 `output/models/`，生产打分不依赖重跑 notebook
- **数据版本**：raw CSV 加 checksum 记录（DVC 可后置）
- **pyproject.toml**：让 `pytest` 无需 sys.path hack

---

## 四、面试准备材料

### 1. 60 秒项目介绍（英文，直接背）

> "I built an end-to-end credit risk scoring pipeline on 1.3 million Lending Club loans, designed the way a bank would build it. The flow is: data quality profiling with hidden-missing detection, time-based train/out-of-time split to prevent look-ahead bias, WOE/IV feature engineering fit on the training window only — including missing-value bins and clip-to-edge handling for out-of-range values — then a logistic PD model converted into a business scorecard with base score 600, base odds 50-to-1 and PDO of 20. For validation I did the full three dimensions: discrimination with hand-coded KS and AUC, calibration with the Hosmer-Lemeshow test, and stability with PSI. The model honestly failed calibration on the out-of-time window — actual default rate drifted from 18.7% to 22.95% — and I traced that to population drift rather than ranking failure, since PSI was only 0.02. I also ran a reject-inference exercise on 27 million real rejected applications using fuzzy augmentation, and I extended the pipeline downstream: IFRS 9 ECL with staging, Basel IRB capital, macro stress testing, and portfolio loss simulation with Vasicek and copula models for correlated defaults. Everything in the production layer is unit-tested — 164 tests — with a strict rule that notebooks are for learning and src is the deliverable."

（语速正常约 60-70 秒；若要求更短，砍最后两句进阶模块。）

### 2. 5 个最可能的追问及回答（英文，每个 ≤60 秒）

**Q1: "Why WOE instead of one-hot encoding or raw features?"**
> "WOE puts every feature — numeric and categorical — on the same scale: log odds of good versus bad within each bin. That gives three things: comparability of features, a natural home for missing values as their own bin with a data-driven risk level, and linearity in log-odds, which is exactly what logistic regression assumes. One-hot would explode 14 purposes into 14 columns with unstable coefficients for rare categories. WOE with low-frequency merging into an OTHER bucket solves that, and unseen categories in production fall to OTHER instead of crashing."

**Q2: "Your out-of-time KS was higher than train KS — shouldn't that ring alarm bells?"**
> "It should, and it did — normally train beats OOT because the model memorized the training data. I investigated and the explanation is vintage composition: the OOT window, from April 2016 onward, has both a higher default rate — 22.95% versus 18.71% — and more separation between good and bad borrowers. So the score distributions shifted apart, which mechanically inflates KS. The key check is that PSI was only 0.02, so the population didn't structurally change in a way that breaks the model. I documented it as a data property, not a model win."

**Q3: "Calibration failed on OOT. What do you do about it?"**
> "First diagnose: the failure is a systematic under-prediction — average predicted PD 17.6% versus actual 22.95% — consistent with economic drift after 2016, not a broken ranking. The fix is recalibration, not retraining: shift the intercept in logit space, or fit a Platt scaling on a calibration slice. Critically, that slice must come from the tail of the training window, not from the OOT itself — otherwise the OOT validation is contaminated. Then re-run Hosmer-Lemeshow on OOT to confirm closure. And note the business impact is asymmetric: cutoff decisions only need ranking, so approval policies are safe; pricing and ECL use absolute PD, so they need the fix."

**Q4: "How does your scorecard map to capital?"**
> "The scorecard gives PD. ECL is PD times LGD times EAD — that's provisioning for expected loss. Capital covers unexpected loss: under Basel IRB, the capital requirement K uses the Vasicek single-factor formula at 99.9% confidence with the regulatory retail correlation curve, rho equals 0.03 plus 0.16 times exp of minus 35 PD. RWA is 12.5 times K times EAD, so the 8% minimum ratio lands exactly on K times EAD. I also simulated economic capital directly with correlated defaults via a Vasicek factor model and t-copulas, which gives a thicker tail than the naive independent-Bernoulli simulation."

**Q5: "What did reject inference teach you?"**
> "That the method's ceiling is set by information, not code. I aligned 300 thousand real rejected applications to the approved feature space — WOE fit only on approved data since rejects have no label — and applied fuzzy augmentation: each rejected case becomes two weighted pseudo-samples with weights p and 1-p, then retrain. The coefficients barely moved. The reason: Lending Club's rejection is heavily FICO-driven, and two-thirds of rejects have no Risk_Score, so the visible features can't reconstruct the rejection mechanism. The honest conclusion is that augmentation mitigates but cannot cure selection bias — you'd need external data or accept the residual bias and monitor it."

### 3. "你的模型有什么局限性？" — 3 个局限性 + 改进方案（英文）

1. **Feature ceiling / discrimination.** "With only 15 columns, and FICO already being a condensed bureau score, KS tops out around 0.23 — real bank scorecards on raw bureau data reach 0.4 plus. Improvement: extend the pipeline to richer bureau and behavioral data; the WOE-binner architecture takes new features without code changes."
2. **Static calibration under drift.** "The model under-predicts after 2016 because default rates drifted four points; calibration is static. Improvement: implement the intercept-shift recalibration loop on a rolling calibration slice, plus monthly PSI and calibration monitoring with alert thresholds — the monitoring framework is already in the project, it needs the recalibration step wired in."
3. **Assumed LGD and EAD.** "LGD is a flat 45% and EAD is the funded amount — both placeholders, since the dataset lacks recoveries and dynamic balances. A downturn would raise LGD and balloon revolving exposure, so ECL and capital are understated in stress. Improvement: estimate LGD from recovery data with workout-period correction and downturn adjustment, model EAD with a credit conversion factor, and keep the Beta-distribution LGD uncertainty I already prototyped."

---

## 五、总体评分

### **7.5 / 10**

| 扣分 | 原因 |
|---|---|
| −1.0 | IRB 缺 12.5 因子（资本低估 12.5 倍）并传染到 M14/M16 结论——对目标岗位是核心知识点上的实质性错误 |
| −0.5 | 校准失败后无 remediation 闭环；WOE 单调性未检查；M3 全量算 IV（探索期泄漏）+ notebook 有坏 cell |
| −0.5 | 无一键复现（pipeline 只到 M1）、切分/WOE 代码复制 13 遍、config.yaml 无人读取且已漂移、绝对路径硬编码 |
| −0.5 | 工程基建缺失：无 git、依赖不锁版本、无 CI、模型工件不持久化、M9 清理漏 'n/a' |

**加分说明**：train-only 纪律执行彻底、WOE 生产模式（missing bin / clip / OTHER）成熟、评分卡数学有回归测试锁定、验证三维度齐全且**诚实报告失败**、真实 2700 万被拒数据 + 增强法负结果的成熟解读、164 个测试全绿、教学/生产分离架构——这套方法论叙述在应届生里是前 5% 水平。修掉 IRB bug + 补 recalibration 闭环后可到 8.5。
