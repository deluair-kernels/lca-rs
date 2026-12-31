# Codebase ledger

## 2026-12-30 | Local release verification

| Module | Responsibility and invariant |
|---|---|
| `crates/lca-core/src/lib.rs` | Seeded parallel EM, categorical item offsets, pooled or class-specific Gaussian covariance. Grouped responses expand to original input order. Posterior rows sum to one. |
| `inference.rs` | Adjacent-K LR, adjusted LMR with scale-aware differences, null sampling and parallel BLRT. A failed refit cannot silently reduce the replicate count. |
| `tree.rs` | Centered CF statistics, splits, threshold rebuild, heap agglomeration. Scores start at one cluster. Labels are zero-based. |
| `auxiliary.rs` | Rows of D represent assigned classes, columns represent latent classes. BCH uses the inverse, R3STEP uses D directly. Compensated loss summation and a gradient check resolve rounded objective ties. |
| `crates/lca-cli/src/main.rs` | Numeric CSV, last-K parameter and auxiliary output. |
| `benchmarks/` | R HairEyeColor frequencies, Rust and C timers, NumPy reference, SciPy checks and raw timings. Sources and scope in [README](../README.md). |

**VERIFIED** by `scripts/verify.sh` on 2026-12-30. Release compilation, formatting, Clippy, five Rust tests and local-only workflow checks passed. Tests cover tree rebuild and score arithmetic, deterministic posterior replay, underflow fallback, invalid input and categorical bootstrap. [Raw timing and checksum receipts](../benchmarks/results.json) include all nine timed fits per implementation.

**VERIFIED** on the same date. Python independently recomputed all four Gaussian model likelihoods, memberships, BIC, SABIC and entropy using paired cell counts as numerical inputs. The EEI comparison used an independent score-based LMR simulation and a 500-replicate BLRT with 500 starts. Corrected regressions matched closed-form binary-predictor solutions. A separate categorical 500-start, 500-replicate run completed after adding continuation for slow null fits. These are numerical checks on a public table, without substantive inference about its subjects.

**COULD NOT CONFIRM** exact output parity with SPSS, Latent GOLD or Mplus. No vendor fixtures were used.
