# Codebase Ledger

## 2026-12-31 | SOTA v2 Deep Upgrade — Real Empirical Data, FIML, Robust/Cluster 3-Step Inference, Fused Kernels & 5-Engine Benchmarks

| Module | Responsibility and invariant |
|---|---|
| `crates/lca-core/src/lib.rs` | Core `Sample` (complete + MAR FIML categorical & Gaussian + non-negative sampling weights), `standardize_matrix`, diverse multi-start parallel EM (k-means++, random centers, random posteriors), pattern-space multi-start LCA, full diagnostics (`AIC`, `AIC3`, `CAIC`, `BIC`, `SABIC`, `ICL`, `entropy`, `AvePP`, `min_class_prop`). |
| `crates/lca-core/src/fused.rs` | Cache-blocked single-pass fused E + next-M Gaussian EM kernels (`EEI`/`VVI`/`EEE`/`VVV`) using `rayon` persistent pool, bounds-check-free zipped iterators, packed lower-triangular `L^{-1}`, and exact centered ANOVA scatter identity (`Total SS - Between SS` for shared covariances). |
| `crates/lca-core/src/inference.rs` | Analytical per-row scores (grouped for LCA, full/diagonal for LPA), active interior coordinate filtering for boundary probabilities, VLMR + Adjusted LMR-LRT, and parallel parametric BLRT preserving missingness masks and observation weights. |
| `crates/lca-core/src/tree.rs` | IBM SPSS TwoStep Clustering: cached-cost BIRCH CF-tree, weighted entries, z-standardization, fixed-K / auto BIC-AIC ratio selection, optional outlier-leaf absorption, Silhouette cluster quality, SPSS-style Predictor Importance (`-log10(p)` from ANOVA F & Pearson chi-square), and cluster summaries. |
| `crates/lca-core/src/auxiliary.rs` | 3-step BCH and R3STEP with conditioned Cholesky -> SVD rank-deficiency handling, full joint cross-class covariance, overall and pairwise BCH Wald equality tests, and 8 SE estimators (`Classical`, `HC0`–`HC3`, `CRV1`–`CRV2`, and exact `O(G*p^3)` leave-one-cluster-out jackknife `CRV3`). |
| `crates/lca-core/src/math.rs` | Zero-dependency high-precision `erfc` (Cody rational Chebyshev, `~1e-15`), `ln_gamma`, regularized incomplete gamma (`chi2_sf`), and regularized incomplete beta (`f_sf`) with log-tail underflow guards. |
| `crates/lca-cli/src/main.rs` | Headered/headerless RFC-4180 CSV and JSON record-array ingestion, native missing-token handling (`fiml`/`listwise`), deterministic string category encoding with codebook output, `--standardize`, `--weight`, `--distal`, `--cov`, `--se`, `--cluster`, `--json`, plus legacy positional CLI compatibility. |
| `data/` | Committed real empirical datasets (`sipp1991_401k.csv`, `nlsw88.csv`, `cms_hcris_fy2024_sth.csv`, total 1.29 MB) with SHA-256 checksums and provenance in `data/MANIFEST.md`. |
| `benchmarks/` | Real-data 5-engine benchmark suite (`kernel.rs`, `reference.c`, `bench_r.R`, `bench_stata.do`, `check.py`, `results.json`) comparing Rust, Clang `-O3 -mcpu=native`, Python (`NumPy`/`SciPy`/`scikit-learn`), R 4.6.2, and StataNow 19.5 SE across SIPP 1991, NLSW88 FIML, CMS HCRIS, and 200k-row stress workloads. |

**VERIFIED** by `./scripts/verify.sh` on 2026-12-31 (Apple M4, 10 cores, `rustc 1.101.0`, `Apple clang 21.0.0`, `Python 3.12.13`, `R 4.6.2`, `StataNow 19.5 SE`):
- Formatting (`cargo fmt --check`), Clippy (`-D warnings`), native release build (`-C target-cpu=native`), and all 11 release tests passed (0.30 s).
- Zero GitHub Actions hosted workflows; zero tracked runner/build artifacts.
- **Exact multi-engine numerical parity verified**:
  - Fixed-iteration EM across Rust (MT & 1T), Clang `-O3 -mcpu=native`, Python (`NumPy` + `scikit-learn`), and R 4.6.2 agreed within `rel_diff <= 9.36e-13` across all 6 workloads (up to 200,000 rows).
  - Converged MLE parity against **actual StataNow 19.5 SE (`gsem, lclass()`)**:
    - SIPP 1991 LCA (`N = 9,915`): `abs_diff = 1.54e-8`, `rel_diff = 4.51e-13`, Rust **2,144.6× faster** (`0.247 ms` vs `529.0 ms`).
    - SIPP 1991 LPA EEI (`N = 9,915`): `abs_diff = 1.00e-9`, `rel_diff = 1.83e-14`, Rust **113.1× faster** (`8.114 ms` vs `918.0 ms`).
    - NLSW88 FIML LCA (`N = 2,246`, 368 missing `union` rows): `abs_diff = 3.69e-9`, `rel_diff = 5.61e-13`, Rust **103.9× faster** (`1.088 ms` vs `113.0 ms`).
  - Large-scale stress (`N = 200,000`): Rust beat `clang -O3 -mcpu=native` by `2.51×` on LPA EEI (`85.1 ms` vs `213.9 ms`) and `1.51×` on LPA VVV (`180.7 ms` vs `272.9 ms`), matched grouped Clang on LCA (`1.51 ms` vs `1.47 ms`), and beat `scikit-learn` (`5.10×`), NumPy (`7.64×–234.6×`), and R (`10.2×–299.6×`).

**COULD NOT CONFIRM** byte-identical output with proprietary IBM SPSS TwoStep noise-tree heuristics or Latent GOLD/Mplus closed-source implementations (StataNow 19.5 SE `gsem` and `scikit-learn` `GaussianMixture` serve as live same-host reference incumbents).

## 2026-12-30 | Initial release (v1)

Initial complete-case implementation with HairEyeColor N=592 benchmark, basic TwoStep, LCA/LPA, point-only BCH/R3STEP, and numerical-difference LMR/BLRT. Superseded by SOTA v2 above.
