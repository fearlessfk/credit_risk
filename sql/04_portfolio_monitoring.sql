-- 04_portfolio_monitoring.sql
-- Purpose: Portfolio monitoring - monthly default, exposure, concentration, rolling trends
-- Run:  duckdb sql/04_portfolio_monitoring.sql
-- Source: data/processed/credit_clean.parquet
-- Techniques: CTE (4 levels), CASE WHEN tiering, PARTITION BY, WINDOW 3M rolling, RANK, complex JOIN
-- Mirrors: src/monitoring.py (PSI/calibration) + src/ecl.py (concentration) at SQL level
-- -----------------------------------------------------------------------------

WITH base AS (
    SELECT
        DATE_TRUNC('month', issue_d) AS obs_month,
        Default,
        loan_amnt,
        purpose,
        addr_state,
        fico_n,
        dti_n,
        -- Risk tier mirroring score band logic
        CASE
            WHEN fico_n < 650 THEN 'subprime'
            WHEN fico_n < 700 THEN 'near_prime'
            ELSE 'prime'
        END AS risk_tier
    FROM read_parquet('data/processed/credit_clean.parquet')
),
monthly AS (
    SELECT
        obs_month,
        COUNT(*) AS n,
        SUM(loan_amnt)::DOUBLE AS exposure,
        AVG(Default::DOUBLE) AS bad_rate,
        AVG(fico_n) AS avg_fico
    FROM base
    GROUP BY 1
),
with_rolling AS (
    SELECT
        obs_month,
        n,
        exposure,
        bad_rate,
        avg_fico,
        -- 3-month rolling (WINDOW)
        AVG(bad_rate) OVER (ORDER BY obs_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS bad_rate_ma3,
        SUM(n) OVER (ORDER BY obs_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS n_ma3,
        -- Year-over-year via LAG 12
        LAG(bad_rate, 12) OVER (ORDER BY obs_month) AS bad_rate_yoy_prev,
        bad_rate - LAG(bad_rate, 12) OVER (ORDER BY obs_month) AS yoy_change,
        RANK() OVER (ORDER BY bad_rate DESC) AS worst_month_rank
    FROM monthly
),
-- Purpose concentration per month (PARTITION BY month, RANK within month)
purpose_conc AS (
    SELECT
        obs_month,
        purpose,
        SUM(loan_amnt)::DOUBLE AS purpose_exposure,
        RANK() OVER (PARTITION BY obs_month ORDER BY SUM(loan_amnt) DESC) AS purpose_rank_in_month
    FROM base
    GROUP BY 1, 2
),
-- Complex JOIN: monthly LEFT JOIN top purpose of that month
joined AS (
    SELECT
        m.obs_month,
        m.n,
        m.bad_rate,
        m.bad_rate_ma3,
        m.yoy_change,
        m.worst_month_rank,
        p.purpose AS top_purpose,
        p.purpose_exposure
    FROM with_rolling m
    LEFT JOIN purpose_conc p
        ON p.obs_month = m.obs_month AND p.purpose_rank_in_month = 1
)
SELECT
    obs_month,
    n,
    ROUND(bad_rate, 4) AS bad_rate,
    ROUND(bad_rate_ma3, 4) AS bad_rate_ma3,
    ROUND(yoy_change, 4) AS yoy_change,
    worst_month_rank,
    top_purpose,
    ROUND(purpose_exposure / NULLIF((SELECT SUM(exposure) FROM monthly), 0), 4) AS top_purpose_share_all_time,
    CASE
        WHEN bad_rate > bad_rate_ma3 * 1.2 THEN 'deteriorating'
        WHEN bad_rate < bad_rate_ma3 * 0.8 THEN 'improving'
        ELSE 'stable'
    END AS trend_flag
FROM joined
ORDER BY obs_month;
