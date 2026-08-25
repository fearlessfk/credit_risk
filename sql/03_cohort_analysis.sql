-- 03_cohort_analysis.sql
-- Purpose: Cohort analysis - origination cohort quality + cohort size dynamics
-- Run:  duckdb sql/03_cohort_analysis.sql
-- Source: data/processed/credit_clean.parquet
-- Techniques: CTE, DATE_TRUNC, ROW_NUMBER, RANK, PARTITION BY, CASE WHEN, NTILE, LAG
-- Note: For origination data, cohort = vintage. True behavioral cohort (cohort month vs
--       observation month) requires panel data; this file shows the origination-cohort
--       pattern + grade-level cohort as honest equivalent (mirrors src/master_scale.py).
-- -----------------------------------------------------------------------------

WITH base AS (
    SELECT
        DATE_TRUNC('month', issue_d) AS cohort_mth,
        Default,
        loan_amnt,
        revenue,
        -- Derived feature mirroring Python pipeline: loan_to_income
        CASE WHEN revenue > 0 THEN loan_amnt / revenue ELSE NULL END AS loan_to_income,
        fico_n
    FROM read_parquet('data/processed/credit_clean.parquet')
),
cohort_stats AS (
    SELECT
        cohort_mth,
        COUNT(*) AS n,
        ROUND(AVG(Default::DOUBLE), 4) AS bad_rate,
        ROUND(AVG(loan_to_income), 4) AS avg_lti,
        -- NTILE: cohort size quartile (large cohorts vs small cohorts)
        NTILE(4) OVER (ORDER BY COUNT(*)) AS size_quartile
    FROM base
    GROUP BY 1
),
ranked AS (
    SELECT
        cohort_mth,
        n,
        bad_rate,
        avg_lti,
        size_quartile,
        ROW_NUMBER() OVER (ORDER BY bad_rate DESC) AS worst_cohort_rn,
        RANK()       OVER (ORDER BY bad_rate DESC) AS worst_cohort_rank,
        LAG(bad_rate, 1) OVER (ORDER BY cohort_mth) AS prev_bad_rate,
        bad_rate - LAG(bad_rate, 1) OVER (ORDER BY cohort_mth) AS change_vs_prev
    FROM cohort_stats
)
SELECT
    cohort_mth,
    n,
    bad_rate,
    avg_lti,
    size_quartile,
    worst_cohort_rank,
    ROUND(change_vs_prev, 4) AS change_vs_prev,
    CASE
        WHEN bad_rate > 0.25 THEN 'high_risk_cohort'
        WHEN bad_rate > 0.18 THEN 'mid_risk_cohort'
        ELSE 'low_risk_cohort'
    END AS cohort_risk_tier
FROM ranked
ORDER BY cohort_mth;

-- Grade-level cohort (complex JOIN: cohort JOIN grade definition)
-- Requires score/master_scale.csv or recompute score in SQL:
/*
WITH scored AS (
    SELECT issue_d, Default,
           -- CASE WHEN grade proxy (real grade from master_scale, here simplified by fico)
           CASE WHEN fico_n < 650 THEN 12 WHEN fico_n < 700 THEN 6 ELSE 1 END AS grade
    FROM read_parquet('data/processed/credit_clean.parquet')
)
SELECT DATE_TRUNC('year', issue_d) AS cohort_yr, grade,
       COUNT(*) AS n, ROUND(AVG(Default::DOUBLE),4) AS bad_rate,
       RANK() OVER (PARTITION BY DATE_TRUNC('year', issue_d) ORDER BY AVG(Default::DOUBLE) DESC) AS grade_rank_in_cohort
FROM scored GROUP BY 1,2 ORDER BY 1,2;
*/
