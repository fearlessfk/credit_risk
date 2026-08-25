# SQL Analytics Suite

Warehouse-grade SQL mirroring the Python pipeline. All queries run on DuckDB directly against `data/processed/credit_clean.parquet` (no DB setup).

```bash
duckdb -c ".read sql/01_data_quality_checks.sql"
duckdb -c ".read sql/02_vintage_analysis.sql"
duckdb -c ".read sql/03_cohort_analysis.sql"
duckdb -c ".read sql/04_portfolio_monitoring.sql"
# 05 is a methodology template (requires panel behavioral data)
```

| File | Purpose | Key SQL | Python mirror |
|---|---|---|---|
| `01_data_quality_checks.sql` | Missing/hidden-missing, dupes, outliers | CTE x3, CASE WHEN, ROW_NUMBER, RANK, NTILE | `src/data_quality.py` |
| `02_vintage_analysis.sql` | Vintage bad rate + MoM/MA3/MA12, trend flag | CTE x3, LAG/LEAD, WINDOW, RANK | `src/backtesting.py` |
| `03_cohort_analysis.sql` | Cohort size/quality + risk tier | ROW_NUMBER, RANK, NTILE, PARTITION BY | `src/master_scale.py` |
| `04_portfolio_monitoring.sql` | Monthly monitoring + purpose concentration | CTE x4, CASE WHEN, WINDOW 3M, RANK, LEFT JOIN | `src/monitoring.py` + `src/ecl.py` |
| `05_roll_rate_template.sql` | Roll rate matrix (TEMPLATE) | Self-JOIN, LAG/LEAD, CASE WHEN bucket, PIVOT agg | Honest boundary: needs panel data |

All files demonstrate: **CTE, WINDOW FUNCTIONS, LAG/LEAD, ROW_NUMBER, RANK, PARTITION BY, CASE WHEN, complex JOIN**.
