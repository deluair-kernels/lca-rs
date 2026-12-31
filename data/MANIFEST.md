# Real Empirical Datasets Manifest

All datasets committed in `data/` are real public empirical datasets used for end-to-end verification, empirical analysis, and multi-engine benchmarking. No synthetic-only fixtures are used for headline benchmarks.

| File | Source & Vintage | Rows | Columns | Missing Cells | Size | SHA-256 |
|---|---|---:|---:|---:|---:|---|
| [sipp1991_401k.csv](sipp1991_401k.csv) | U.S. Census Bureau, 1991 Survey of Income and Program Participation (SIPP) 401(k) household extract (Poterba, Venti & Wise 1994; Chernozhukov & Hansen 2004) | 9,915 | 14 | 0 | 498 KB | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| [nlsw88.csv](nlsw88.csv) | U.S. Bureau of Labor Statistics, National Longitudinal Survey of Young Women (1988 extract, exported from StataNow 19.5 `sysuse nlsw88`, file stamp 2024-05-01) | 2,246 | 17 | 412 | 344 KB | `52e4bc57e1c6036a5a501c91644788a2e546c6d9f206a533b45162317cd1e967` |
| [cms_hcris_fy2024_sth.csv](cms_hcris_fy2024_sth.csv) | Centers for Medicare & Medicaid Services (CMS), Hospital Cost Report Information System (HCRIS) FY2024 short-term acute care hospitals | 2,977 | 18 | 0 | 450 KB | `610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3` |

## Column Roles in Benchmarks & Examples

- **`sipp1991_401k.csv`** (N = 9,915):
  - **LCA indicators** (6 binary household finance/employment items): `db`, `marr`, `twoearn`, `e401`, `pira`, `hown` (and `p401` for 7-item boundary stress).
  - **LPA continuous indicators**: `inc` (income), `net_tfa` (net total financial assets), `age`, `educ`, `fsize`, `nifa` (standardized in LPA benchmarks).
  - **3-Step Auxiliary**: `tw` (total wealth, distal outcome for BCH); `age`, `educ`, `fsize`, `inc` (covariates for R3STEP).
  - **Large-scale stress workload**: 200,000-row empirical resampled/tiled benchmark derived deterministically from `sipp1991_401k.csv` at runtime in `benchmarks/` (never committed to keep repository lightweight).
- **`nlsw88.csv`** (N = 2,246):
  - **FIML missing-data LCA**: `married`, `collgrad`, `south`, `smsa`, `union` (368 missing values in `union`, 16.4%) plus `grade`, `hours`, `tenure` (2, 4, and 15 missing values respectively) for FIML LPA and real-world headered CSV ingestion with string categories and missing entries.
- **`cms_hcris_fy2024_sth.csv`** (N = 2,977):
  - **SPSS TwoStep Mixed Clustering**: Continuous hospital scale/cost metrics (`total_costs`, `discharges`, `beds`, `alos`, `wage_fte`) + categorical hospital traits (`ownership`, `rural`, `teaching`).
