# Credit Risk 求职简历关键词与项目描述

## 一、最有价值的关键词

### Credit Risk Modelling

- Probability of Default (PD)
- Application Scorecard
- Logistic Regression
- Weight of Evidence (WOE)
- Information Value (IV)
- Monotonic binning
- Master Scale
- Calibration
- Out-of-Time (OOT) validation
- Population Stability Index (PSI)
- Characteristic Stability Index (CSI)
- KS / AUC / Gini
- Reject Inference
- Fuzzy Augmentation
- Champion-Challenger
- Adverse Action Reason Codes

### Model Validation / Model Risk

- Conceptual Soundness
- Outcomes Analysis
- Ongoing Monitoring
- SR 11-7-aligned Model Risk Management
- Backtesting
- Rolling-origin validation
- Benchmarking
- Effective Challenge
- Materiality Threshold
- Model Limitations
- Remediation Tracking
- Model Card
- Margin of Conservatism (MoC)

### IFRS 9 / Basel / Portfolio Risk

- IFRS 9 Expected Credit Loss (ECL)
- Stage 1 / Stage 2 / Stage 3
- Lifetime ECL
- LGD / EAD assumptions
- Basel IRB
- Vasicek single-factor model
- RWA = 12.5 × K × EAD
- Macro stress testing
- Portfolio VaR
- Expected Shortfall (ES)
- Gaussian / Student-t Copula

### Python Engineering / MLOps

- Python / pandas / NumPy / scikit-learn
- Modular production code
- Configuration-driven pipeline
- Train-only feature fitting
- Data lineage and schema validation
- Unit testing with pytest
- Continuous Integration (GitHub Actions)
- Reproducible experiments
- Model artifact persistence
- Logging and monitoring
- Git version control
- LightGBM / XGBoost / CatBoost

## 二、推荐放在简历上的英文项目标题

**End-to-End Credit Risk Scorecard and Model Validation Pipeline**

或者更偏欧洲银行：

**Bank-Style Retail PD Scorecard, Model Validation and Portfolio Risk Framework**

## 三、推荐英文项目描述

### 通用版

- Built an end-to-end retail credit risk pipeline on **1.35M Lending Club loan applications**, covering data quality profiling, hidden-missing treatment, WOE/IV binning, logistic PD modelling, scorecard scaling, OOT validation, IFRS 9 ECL, Basel IRB capital and portfolio stress testing.

- Designed a leakage-safe temporal validation framework using a **70/30 train-OOT split** and an internal dev/calibration split; fitted all binning and transformation parameters on development data only.

- Converted logistic log-odds into a business scorecard using a **600 base score, 50:1 base odds and PDO 20**, with regression tests verifying score scaling, column order and score contribution consistency.

- Performed model validation across discrimination, calibration and stability: OOT **AUC 0.6585, KS 0.2271 and PSI 0.0207**. Identified systematic PD underestimation caused by vintage drift and implemented logit-intercept recalibration without changing ranking performance.

- Implemented a **12-grade Master Scale**, grade-level calibration ratios, yearly grade stability analysis, feature-level CSI and adversarial validation; identified revenue as the main observable train-OOT drift driver.

- Added SR 11-7-style Champion-Challenger benchmarking, adverse-action reason codes, a simulated rejection notice, Model Card documentation and a remediation log for model governance.

- Extended the framework to fuzzy-augmentation Reject Inference using real rejected applications, IFRS 9 ECL with explicit LGD/EAD assumptions, corrected Basel IRB RWA treatment, macro stress scenarios, Vasicek/Copula portfolio loss simulation and Expected Shortfall.

- Productionised the workflow with a configuration-driven `run_all.py` pipeline, persisted model artifacts, schema checks, GitHub Actions CI and **204 automated tests**.

## 四、按目标岗位选择关键词

### 1. Credit Risk Modeller / PD Modelling

最适合的 4 条：

- WOE/IV scorecard development and monotonic binning
- Logistic PD model and credit score scaling
- Master Scale, calibration and OOT validation
- IFRS 9 ECL, LGD/EAD assumptions and Basel IRB capital

建议项目 bullet：

> Developed a WOE/IV-based retail PD scorecard on 1.35M Lending Club applications, including monotonic binning, 12-grade Master Scale construction, logit calibration, OOT AUC/KS validation and IFRS 9 / Basel IRB downstream risk translation.

### 2. Model Validation / Model Risk

最适合的 4 条：

- Conceptual soundness
- Outcomes analysis and rolling backtesting
- Champion-Challenger / effective challenge
- PSI, CSI, adversarial validation and remediation

建议项目 bullet：

> Conducted an independent-style validation covering conceptual soundness, discrimination, calibration, stability and benchmarking; identified OOT PD underestimation, performed intercept recalibration on a separate calibration window and documented residual drift and limitations.

### 3. Risk Data Scientist / Quant Risk

最适合的 4 条：

- Time-series feature engineering
- Adversarial validation
- Vasicek / Copula portfolio loss simulation
- Stress testing, ECL and Expected Shortfall

建议项目 bullet：

> Combined interpretable scorecard modelling with portfolio risk analytics, including adversarial drift attribution, macro-logit stress testing, Vasicek and Student-t copula correlated-default simulations, Expected Shortfall and economic-capital analysis.

### 4. Python / Risk Analytics Engineer

最适合的 4 条：

- Configuration-driven pipeline
- Reproducible model artefacts
- pytest / CI
- Data schema validation and logging

建议项目 bullet：

> Productionised the modelling workflow into modular Python components with configuration management, schema validation, persisted WOE/model artefacts, structured logging, GitHub Actions CI and 204 pytest tests.

## 五、建议使用的数据指标

简历中最多放 3-5 个，不要堆数字：

| 指标 | 简历价值 | 推荐写法 |
|---|---|---|
| 1.35M loans | 规模 | on 1.35M loan applications |
| 70/30 temporal split | 时序纪律 | 70/30 train-OOT temporal split |
| AUC 0.6585 / KS 0.2271 | 结果透明 | achieved OOT AUC 0.6585 and KS 0.2271 |
| PSI 0.0207 | 稳定性 | observed low score-distribution drift with PSI 0.0207 |
| 204 tests | 工程化 | covered by 204 automated tests |
| 12-grade Master Scale | 银行交付物 | built a 12-grade Master Scale |
| 12.5 IRB factor | 监管理解 | validated RWA = 12.5 × K × EAD |

## 六、最推荐的最终 5 条简历 bullet

1. **Built** a bank-style retail PD scorecard pipeline on **1.35M Lending Club applications**, covering hidden-missing treatment, WOE/IV feature engineering, logistic modelling, scorecard scaling and OOT validation.

2. **Implemented** leakage-safe temporal validation with train-only binning, a separate dev/calibration split and OOT testing; achieved **OOT AUC 0.6585, KS 0.2271 and PSI 0.0207**, while identifying and remediating systematic PD underestimation through logit-intercept recalibration.

3. **Developed** a 12-grade Master Scale with grade-level observed default rates, calibration ratios, yearly stability analysis and feature-level CSI; complemented PSI with adversarial validation, which attributed the main train-OOT drift to revenue distribution.

4. **Applied** SR 11-7-style model risk practices through Champion-Challenger benchmarking, effective-challenge thresholds, adverse-action reason codes, Model Card documentation, Reject Inference and documented remediation of a Basel IRB RWA implementation issue.

5. **Productionised** the workflow with modular Python, YAML configuration, schema validation, persisted model artefacts, structured logging, GitHub Actions CI and **204 automated tests**; extended outputs to IFRS 9 ECL, Basel IRB, macro stress testing and correlated portfolio loss simulation.

## 七、简历措辞边界

### 可以强写

- Built / implemented / developed / validated / productionised
- SR 11-7-style or SR 11-7-aligned documentation
- IFRS 9 ECL framework with explicit assumptions
- Basel IRB formula implementation and validation
- Prototype / analytical framework for stress testing and portfolio VaR

### 不要直接写

- IFRS 9 compliant production model
- Basel IRB approved model
- Regulatory-approved PD model
- Real bank production deployment
- True loan-level transition matrix
- Causal impact of macroeconomic variables

更准确的写法是：

- `IFRS 9-inspired ECL framework`
- `Basel IRB formula implementation`
- `SR 11-7-aligned model documentation`
- `prototype macro stress-testing framework`
- `grade-level stability analysis; true transition matrix requires panel data`

## 八、LinkedIn / CV Skills 行

`Credit Risk Modelling | PD Scorecards | WOE/IV | Logistic Regression | OOT Validation | Calibration | PSI/CSI | Reject Inference | Master Scale | Champion-Challenger | SR 11-7 Model Risk | IFRS 9 ECL | Basel IRB | LGD/EAD | Stress Testing | Portfolio VaR | Python | pandas | scikit-learn | pytest | GitHub Actions`

## 九、核心定位

不要把自己包装成"做了一个 Lending Club 分类模型的人"。更强的定位是：

> **A risk modeller who connects interpretable PD modelling, independent-style validation, regulatory risk concepts and reproducible Python engineering.**

这个定位同时覆盖 Credit Risk Modeller、Model Validation、Risk Data Scientist 和 Quant Risk 岗位。
