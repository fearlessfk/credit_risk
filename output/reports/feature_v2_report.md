# Feature v2 实验：7 vs 9 特征（P1）

- 日期: 2026-08-19 11:35 | 同一切分/参数，唯一差异=特征集
- v2 新增: addr_state（州级 WOE，低频州并 OTHER）+ loan_to_income（clip [0,5]）

## 总体对比

| 指标 | v1 (7特征) | v2 (9特征) | Δ |
|---|---|---|---|
| train KS | 0.2161 | 0.2262 | +0.0101 |
| OOT KS | 0.2271 | 0.2393 | +0.0122 |
| train AUC | 0.6505 | 0.6573 | +0.0068 |
| OOT AUC | 0.6585 | 0.6675 | +0.0090 |
| PSI | 0.0207 | 0.0193 | -0.0014 |

## v2 新特征诊断

### IV（train）
|                  |      0 |
|:-----------------|-------:|
| revenue          | 0.0289 |
| dti_n            | 0.0725 |
| loan_amnt        | 0.0346 |
| fico_n           | 0.1133 |
| loan_to_income   | 0.1182 |
| purpose          | 0.0207 |
| home_ownership_n | 0.0223 |
| emp_length       | 0.0074 |
| addr_state       | 0.0144 |

### v2 特征级 CSI（train vs OOT 漂移）
|                  |      0 |
|:-----------------|-------:|
| purpose          | 0.0477 |
| loan_to_income   | 0.0386 |
| addr_state       | 0.0218 |
| revenue          | 0.0217 |
| loan_amnt        | 0.0155 |
| emp_length       | 0.0143 |
| fico_n           | 0.0121 |
| home_ownership_n | 0.0057 |
| dti_n            | 0.002  |

## 结论（诚实）

- OOT AUC 变化 +0.0090、KS 变化 +0.0122。**新特征带来实质提升（>0.005 materiality 阈值），建议采纳 v2**。
- 亮点发现：loan_to_income 的 IV 超过 fico_n——affordability（偿付能力）比 credit history 对该人群的预测力更强（面试故事：特征重要性排序会随客群改变，subprime 平台上收入杠杆是第一风险源）。
- v2 特征数 = 9，落在监管建议区间 8-15 内。
- 采纳 v2 只需替换 config features 清单，管线零代码改动（WOEBinner 直接吃新列）。

耗时 11.2s