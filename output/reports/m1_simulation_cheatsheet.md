# M1 模拟阶段 · 6 课核心清单（Cheatsheet）

> 过关标准：每行都能不看资料复述。

## 课 1：数据加载与第一眼
- 行 = 一条记录（一笔贷款），列 = 一个字段（特征）
- `dtype` 决定能不能算数：int/float 能，object（字符串）不能
- `df.shape` → (行, 列)；`df.head()` / `df.dtypes` / `df.info()` / `df.describe()`

## 课 2：缺失率 / 唯一值 / 零方差 / 主键
- 缺失率：`df.isnull().mean()`
- 唯一值：`df.nunique()`（默认 dropna=True，不数空值）
- 零方差 (Zero Variance)：unique=1，全是同一个值 → 没区分度，删
- 主键 (Primary Key)：unique=行数，每行都不同 → 纯噪声，删（防过拟合）

## 课 3：隐性缺失 (Hidden Missing) + 缺失机制
- pandas 只认 `NaN` 是缺失；`'NI'`/`'N/A'`/`''`/`999`/`0` 都是伪装
- 检测：`df[col].isin([...])`；转真缺失：`df[col].replace({...: np.nan})` **赋值回原表**（pandas 不改原表）
- 机制：MCAR 完全随机缺失（机器故障，可删）/ MAR 随机缺失（由其他变量决定，**有规律**，可填充）/
  MNAR 非随机缺失（由缺失值本身决定，如高收入隐瞒，必须业务介入）
- ⚠️ MAR 中文叫"随机"，但它不随机——真正随机的是 MCAR

## 课 4：异常值 (Outlier) + 缩尾 (Winsorize)
- IQR 法：不假设分布，Q1−1.5×IQR 以下 / Q3+1.5×IQR 以上 = 异常 → 更稳健
- Z-score 法：假设正态，|z|>3 = 异常
- 处理优先缩尾（`df[col].clip(lower, upper)`）不删除：保留样本量 + 保留极端方向风险信息 + 可再打标 (Flag)

## 课 5：目标变量 (Target Variable) 与违约率 (Default Rate)
- y = Default；`Default` 建模术语叫 目标变量/因变量（Dependent Variable）
- 违约率 = `df['Default'].mean()`（0/1 列的均值 = 1 的比例）
- 看违约率必须配样本量（100% 违约率 + 3 个样本 = 不可靠）
- 分组违约率 `df.groupby('col')['Default'].mean()` = 单变量分析

## 课 6：OOT 切分 (Out-of-Time Split)
- 切分在 M1（数据准备，建模前做）；验证在 M7（模型评估）
- 按时间排序前 70% train / 后 30% OOT；**OOT 全程封存**
- Look-ahead Bias：一切统计量只许用 train 拟合（中位数/分位数/WOE），套用给 OOT
- 无时间列 → 行号近似时间序（last resort）
- 面试金句：OOT 的 KS 比 train 低是正常的（未来更难预测）
