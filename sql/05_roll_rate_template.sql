-- 05_roll_rate_template.sql
-- Purpose: Roll rate (transition matrix) - TEMPLATE requiring panel/behavioral data
-- Status: METHODOLOGY TEMPLATE - NOT runnable on origination-only data
--         Honest boundary: our dataset is origination cross-section (one row per loan
--         at issue_d). True roll rate needs panel data: one row per loan per snapshot
--         date with delinquency status, mirroring src/master_scale.py:12 honest note
--         "true transition matrix requires panel re-scoring".
--
-- Techniques demonstrated (all required for a real bank roll rate):
--   CTE (4 levels), self-JOIN, LAG/LEAD, CASE WHEN bucketing, PARTITION BY,
--   WINDOW, PIVOT-style conditional aggregation, ROW_NUMBER
--
-- Expected source in a real bank warehouse:
--   warehouse.loan_snapshot (
--     loan_id, snapshot_date, status  -- status: 'C'=Current, '1'=1-29 DPD, '2'=30-59, '3'=60-89, '4'=90+
--     exposure, grade
--   )
--   Replace the CTE `panel` below with that table.
-- -----------------------------------------------------------------------------

-- TEMPLATE: replace this CTE with your panel table
WITH panel AS (
    -- Example: 3 loans x 3 snapshots (illustrative, not from credit_clean.parquet)
    SELECT * FROM (VALUES
        (1, DATE '2017-01-31', 'C'),
        (1, DATE '2017-02-28', '1'),
        (1, DATE '2017-03-31', '2'),
        (2, DATE '2017-01-31', 'C'),
        (2, DATE '2017-02-28', 'C'),
        (2, DATE '2017-03-31', 'C'),
        (3, DATE '2017-01-31', '1'),
        (3, DATE '2017-02-28', '2'),
        (3, DATE '2017-03-31', '4')
    ) t(loan_id, snapshot_date, status)
),
-- Bucket delinquency into ordered states (CASE WHEN)
bucketed AS (
    SELECT
        loan_id,
        snapshot_date,
        status,
        CASE status
            WHEN 'C' THEN 0
            WHEN '1' THEN 1
            WHEN '2' THEN 2
            WHEN '3' THEN 3
            WHEN '4' THEN 4
            ELSE 99
        END AS status_rank,
        ROW_NUMBER() OVER (PARTITION BY loan_id ORDER BY snapshot_date) AS rn
    FROM panel
),
-- Self-JOIN: current status + next month status via LEAD (or LAG on shifted window)
transitions AS (
    SELECT
        loan_id,
        snapshot_date,
        status AS from_status,
        LEAD(status, 1) OVER (PARTITION BY loan_id ORDER BY snapshot_date) AS to_status,
        LEAD(snapshot_date, 1) OVER (PARTITION BY loan_id ORDER BY snapshot_date) AS to_date
    FROM bucketed
),
-- Roll rate matrix: P(to_status | from_status)
roll_matrix AS (
    SELECT
        from_status,
        COUNT(*) AS n_from,
        -- PIVOT-style conditional aggregation (one column per to_status)
        SUM(CASE WHEN to_status = 'C' THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS p_to_C,
        SUM(CASE WHEN to_status = '1' THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS p_to_1,
        SUM(CASE WHEN to_status = '2' THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS p_to_2,
        SUM(CASE WHEN to_status = '3' THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS p_to_3,
        SUM(CASE WHEN to_status = '4' THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS p_to_4,
        SUM(CASE WHEN to_status IS NULL THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS p_censored,
        -- WINDOW: worst transition rank within snapshot
        RANK() OVER (PARTITION BY snapshot_date ORDER BY COUNT(*) DESC) AS volume_rank
    FROM transitions
    WHERE to_status IS NOT NULL OR snapshot_date = (SELECT MAX(snapshot_date) FROM panel)
    GROUP BY from_status, snapshot_date
)
SELECT * FROM roll_matrix ORDER BY from_status, n_from DESC;

-- How to adapt to credit_clean.parquet (honest origination proxy, NOT a true roll rate):
-- Grade-level "pseudo roll" = grade mix drift between vintages (see 02_vintage_analysis.sql)
-- and grade_default_rate_by_year in src/master_scale.py. Mention this boundary in interview.
