"""一键复现入口：M1 清洗 → 切分 → WOE → Logistic → recalibration → 验证 → 评分卡
→ ECL → IRB（修正 12.5）→ 压力测试 → 模型工件持久化 + 汇总报告。

用法
----
    python scripts/run_all.py                # processed parquet 存在则复用
    python scripts/run_all.py --refresh-m1   # 强制从原始 CSV 重跑 M1

产出
----
    output/reports/run_all_report.md   全链路验证报告（人读）
    output/models/model_artifacts.pkl  模型工件（WOE binners + clf + scorecard）

审查修复 2026-08-18：此前只有 M1 有 pipeline，M2-M16 全靠手跑 notebook。
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.backtesting import rolling_origin_eval
from src.config import load_config, project_root
from src.data_loader import load_credit_data
from src.data_quality import missing_vs_target
from src.drift import adversarial_validation
from src.ecl import attribute_ecl, concentration_share, portfolio_ecl
from src.feature_engineering import CategoryWOEBinner, build_woe_features, calc_iv
from src.irb import rwa_and_capital
from src.master_scale import (assign_grades, build_master_scale,
                              grade_default_rate_by_year, grade_mix_by_year)
from src.modeling import LogisticClassifier, recalibrate_intercept
from src.monitoring import log_experiment
from src.pipeline import run_m1_pipeline
from src.plotting import (plot_master_scale, plot_rolling_backtest, plot_woe,
                          save_fig)
from src.reason_codes import format_rejection_notice, generate_reason_codes
from src.scorecard import Scorecard, score_band_table
from src.split import split_dev_cal, split_train_oot
from src.stress import stress_scenarios_macro
from src.validation import (bootstrap_metrics, csi_report, discrimination_report,
                            hl_test, ks, psi)
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s')
logger = logging.getLogger('run_all')


def main() -> None:
    t0 = time.time()
    cli = argparse.ArgumentParser()
    cli.add_argument('--refresh-m1', action='store_true', help='强制从原始 CSV 重跑 M1')
    args = cli.parse_args()

    root = project_root()
    cfg = load_config()
    report_lines: list[str] = ['# Run-All 全链路报告', '',
                               f'- 生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}',
                               f'- 配置: config/config.yaml', '']

    # ---------- M1: 清洗 ----------
    processed = root / cfg['data']['processed_path']
    if args.refresh_m1 or not processed.exists():
        logger.info('M1: 从原始 CSV 重新清洗')
        df = run_m1_pipeline(root / cfg['data']['raw_path'],
                             root / 'output' / 'reports' / 'm1_data_quality_report.md',
                             processed)
    else:
        logger.info('M1: 复用 processed parquet: %s', processed)
        df = pd.read_parquet(processed)

    # 列排除决策（config 记录理由，特征层落地，不动 processed 数据）
    excluded = cfg['features']['excluded_cols']
    df_model = df.drop(columns=[c for c in excluded if c in df.columns])
    logger.info('排除列（理由见 config）: %s', list(excluded))

    # ---------- 切分 ----------
    ratio = float(cfg['split']['train_ratio'])
    train, oot, cutoff = split_train_oot(df_model, train_ratio=ratio)
    dev_ratio = float(cfg['split']['dev_ratio_within_train'])
    dev, cal = split_dev_cal(train, dev_ratio=dev_ratio)
    logger.info('切分: train %s | OOT %s (cutoff %s) | dev %s | cal %s',
                train.shape, oot.shape, cutoff.date(), dev.shape, cal.shape)

    num_feats = list(cfg['features']['numeric'])
    cat_feats = list(cfg['features']['categorical'])
    woe_cfg = cfg['features']['woe']
    target = 'Default'

    # ---------- EDA 补全: 缺失 vs 违约率 ----------
    mv = missing_vs_target(train, num_feats + cat_feats)
    logger.info('缺失 vs 违约率（gap>0 = 坏客户更缺 = MNAR 信号）:\n%s', mv.to_string())

    # ---------- 特征：IV 表 ----------
    iv_rows = [{'feature': c, 'IV_train': round(calc_iv(dev, c, target, q=woe_cfg['q']), 4)}
               for c in num_feats]
    iv_rows += [{'feature': c,
                 'IV_train': round(CategoryWOEBinner(
                     min_samples=woe_cfg['min_samples_cat']).fit(dev, c, target).iv_, 4)}
                for c in cat_feats]
    iv_table = pd.DataFrame(iv_rows)

    # ============================================================
    # 验证闭环故事（M8 修复）：dev 建模 → cal 校准 → OOT 复验
    # ============================================================
    (X_dev, X_cal, X_oot_v), _ = build_woe_features(
        dev, [dev, cal, oot], num_feats, cat_feats,
        q=woe_cfg['q'], min_samples_cat=woe_cfg['min_samples_cat'],
        monotonic=bool(woe_cfg['monotonic']))
    y_dev = dev[target].astype(int)
    y_cal = cal[target].astype(int)
    y_oot = oot[target].astype(int)

    clf_v = LogisticClassifier().fit(X_dev, y_dev)
    _, hl_before, hl_p_before = hl_test(y_oot, clf_v.predict_proba(X_oot_v))
    gap_before = float(y_oot.mean() - clf_v.predict_proba(X_oot_v).mean())
    cal_info = recalibrate_intercept(clf_v, X_cal, y_cal)
    _, hl_after, hl_p_after = hl_test(y_oot, clf_v.predict_proba(X_oot_v))
    gap_after = float(y_oot.mean() - clf_v.predict_proba(X_oot_v).mean())
    logger.info('recalibration: %s | OOT gap %.4f -> %.4f | H-L p %.4f -> %.4f',
                cal_info, gap_before, gap_after, hl_p_before, hl_p_after)

    # ---------- 生产模型：全量 train ----------
    (X_train, X_oot), binners = build_woe_features(
        train, [train, oot], num_feats, cat_feats,
        q=woe_cfg['q'], min_samples_cat=woe_cfg['min_samples_cat'],
        monotonic=bool(woe_cfg['monotonic']))
    y_train = train[target].astype(int)
    clf = LogisticClassifier().fit(X_train, y_train)
    disc = discrimination_report(clf, X_train, y_train, X_oot, y_oot)
    p_oot = clf.predict_proba(X_oot)
    psi_val = psi(clf.predict_proba(X_train), p_oot)

    # ---------- 评分卡 + cutoff ----------
    sc_cfg = cfg['scorecard']
    scorer = Scorecard(base_score=sc_cfg['base_score'], base_odds=sc_cfg['base_odds'],
                       pdo=sc_cfg['pdo']).fit(clf.beta(), list(X_train.columns))
    score_oot = scorer.score(X_oot)
    band = score_band_table(score_oot, y_oot)

    # ---------- ECL + 归因 ----------
    lgd = float(cfg['ifrs9']['lgd'])
    ead_col = cfg['ifrs9']['ead_col']
    ead = oot[ead_col].to_numpy(dtype=float)
    ecl_res = portfolio_ecl(p_oot, ead, lgd=lgd)
    ecl_vec = ecl_res['ecl_per_loan']
    g_purpose = attribute_ecl(oot, ecl_vec, 'purpose')
    conc = concentration_share(g_purpose, top_k=5)

    # ---------- IRB（修正 12.5 后）----------
    irb = rwa_and_capital(p_oot, ead, lgd=lgd,
                          capital_ratio=float(cfg['irb']['capital_ratio']))

    # ---------- Master Scale（P0：欧洲银行 PD 模型标配交付物）----------
    ms = build_master_scale(score_oot, p_oot, y_oot.to_numpy(), n_grades=12)
    oot_grades = assign_grades(score_oot, ms)
    ms_mix = grade_mix_by_year(oot, oot_grades)
    ms_stab = grade_default_rate_by_year(oot, oot_grades)

    # ---------- Adversarial Validation（P0：特征级漂移归因）----------
    adv = adversarial_validation(X_train, X_oot)

    # ---------- Reason Codes（P0：FCRA/Reg B 合规拒贷理由）----------
    rc = generate_reason_codes(scorer, X_oot, top_k=3)
    reject_cut = float(np.quantile(score_oot, 0.20))   # 底部20%模拟拒贷档
    worst_idx = rc['total_score'].idxmin()
    notice = format_rejection_notice(rc.loc[[worst_idx]].iloc[0],
                                     applicant_id=f'OOT-{worst_idx}', cutoff=reject_cut)

    # ---------- 压力测试 ----------
    stress_tbl = stress_scenarios_macro(p_oot, ead, lgd=lgd)

    # ---------- P1：bootstrap CI / CSI / rolling backtesting ----------
    boot = bootstrap_metrics(y_oot.to_numpy(), p_oot, n_boot=200)
    csi_tbl = csi_report(X_train, X_oot)
    bt = rolling_origin_eval(df_model, num_feats, cat_feats,
                             first_test_year=2013)
    fig_dir = root / 'output' / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_fig(plot_rolling_backtest(bt), fig_dir / 'rolling_backtest.png')
    save_fig(plot_master_scale(ms), fig_dir / 'master_scale.png')
    for c in num_feats[:2]:
        save_fig(plot_woe(binners[c], c), fig_dir / f'woe_{c}.png')

    # ---------- 报告 ----------
    report_lines += [
        '## 1. 数据与切分',
        f'- 样本: {len(df):,} 行 × {df.shape[1]} 列（排除 {len(excluded)} 列，理由见 config）',
        f'- train: {len(train):,}（违约率 {y_train.mean():.2%}）| '
        f'OOT: {len(oot):,}（违约率 {y_oot.mean():.2%}）| cutoff: {cutoff.date()}',
        f'- dev/cal（校准闭环用）: {len(dev):,} / {len(cal):,}', '',
        '## 2. 特征（dev 上 train-only IV）', iv_table.to_markdown(index=False), '',
        '### 缺失 vs 违约率（MNAR 检查）', mv.to_markdown(), '',
        '## 3. 验证闭环（M8 修复：recalibration）',
        f'- 校准集信息: gap_logit={cal_info["gap_logit"]}, '
        f'pred {cal_info["pred_before"]}→{cal_info["pred_after"]} (actual {cal_info["actual_rate"]})',
        f'- OOT 平均 PD 缺口: {gap_before:+.4f} → {gap_after:+.4f}',
        f'- OOT H-L: stat {hl_before} (p={hl_p_before}) → stat {hl_after} (p={hl_p_after})',
        f'- KS 不变（截距平移保序）: {ks(y_oot, p_oot):.4f}', '',
        '## 4. 生产模型（全量 train）',
        '### 区分度', disc.to_markdown(index=False),
        f'- PSI(train→OOT): {psi_val:.4f}（<0.1 稳定）', '',
        '### 系数（WOE 空间，应全负）',
        pd.Series(clf.beta(), index=['intercept'] + list(X_train.columns)).round(4).to_markdown(), '',
        '## 5. 评分卡 cutoff（OOT）', band.to_markdown(index=False), '',
        '## 6. ECL / 归因',
        f'- 组合 ECL: ${ecl_res["ecl_total"]/1e6:.1f}M（占敞口 {ecl_res["ecl_ratio"]:.2%}）',
        f'- 集中度: top5 purpose 贡献 {conc["top_share"]:.1f}% ECL', '',
        '## 7. IRB 资本（已修正 RWA = 12.5 × K × EAD）',
        f'- K 均值: {irb["k"].mean():.4f} | RWA: ${irb["rwa_total"]/1e9:.2f}B | '
        f'资本: ${irb["capital"]/1e6:.1f}M（= K×EAD）',
        f'- 恒等式校验: capital ≈ K×EAD = ${(irb["k"]*ead).sum()/1e6:.1f}M', '',
        '## 8. Master Scale（12 级，OOT）', ms.round(4).to_markdown(), '',
        '### 等级构成按发放年漂移（%）',
        ms_mix.iloc[:, :8].to_markdown(), '',
        '### 每等级各年实际违约率（等级质量稳定性）',
        ms_stab.iloc[:, :8].to_markdown(), '',
        '> 注：真实迁移矩阵需存量组合逐季重打分（panel 数据）；本表为发放截面下'
        '的等级稳定性等价物（诚实边界）。', '',
        '## 9. Adversarial Validation（特征级漂移归因）',
        f'- train vs OOT 分类 AUC: {adv["auc"]}（0.5=无漂移）',
        f'- 判定: {adv["verdict"]}',
        '### 漂移强度 top 特征（|coef|）',
        adv['importance'].head(7).round(4).to_markdown(), '',
        '## 10. Reason Codes（合规拒贷理由示例，FCRA/Reg B）',
        f'- 模拟拒贷分数线（OOT 底部 20%）: {reject_cut:.0f} 分',
        '', '```', notice, '```', '',
        '## 11. 宏观压力测试', stress_tbl.to_markdown(index=False), '',
        '## 12. Bootstrap 95% CI（OOT 区分度区间估计）',
        f"- AUC: {boot['auc']} [{boot['auc_lo']}, {boot['auc_hi']}]"
        f"（CI 不含 0.5 → 区分度显著）",
        f"- KS:  {boot['ks']} [{boot['ks_lo']}, {boot['ks_hi']}]", '',
        '## 13. 特征级 CSI（train vs OOT，<0.1 稳定）',
        csi_tbl.to_markdown(), '',
        '## 14. Rolling-Origin Backtest（逐年回放：KS/AUC/校准缺口）',
        bt.to_markdown(index=False), '',
        f'![rolling backtest](figures/rolling_backtest.png)', '',
        f'---\n耗时 {time.time()-t0:.1f}s | 工件: output/models/model_artifacts.pkl',
    ]

    report_path = root / 'output' / 'reports' / 'run_all_report.md'
    report_path.write_text('\n'.join(report_lines), encoding='utf-8')
    logger.info('报告写入: %s', report_path)

    models_dir = root / 'output' / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / 'model_artifacts.pkl', 'wb') as f:
        pickle.dump({'binners': binners, 'clf': clf, 'scorecard': scorer,
                     'features': num_feats + cat_feats, 'config': cfg}, f)
    logger.info('模型工件已保存: %s', models_dir / 'model_artifacts.pkl')
    logger.info('run_all 完成，耗时 %.1fs', time.time() - t0)


if __name__ == '__main__':
    main()
