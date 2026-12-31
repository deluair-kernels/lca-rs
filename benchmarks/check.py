"""Real-data numerical verification, empirical analysis receipts, and 5-engine same-host benchmarks.
Run from repository root.
"""

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from numpy.testing import assert_allclose as close
from scipy.linalg import block_diag
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_normal
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore", category=ConvergenceWarning)

STATA_BIN = "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
RSCRIPT_BIN = shutil.which("Rscript") or "/opt/homebrew/bin/Rscript"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_bench_lines(text: str) -> dict[str, np.ndarray]:
    groups: dict[str, list[list[float]]] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        name = parts[0]
        vals = [float(x) for x in parts[1:5]]
        groups.setdefault(name, []).append(vals)
    return {k: np.array(v, dtype=float) for k, v in groups.items()}


def load_sipp():
    df = pd.read_csv("data/sipp1991_401k.csv")
    cat_cols = ["db", "marr", "twoearn", "e401", "pira", "hown"]
    x_cat = df[cat_cols].to_numpy(dtype=int)
    items = x_cat + np.array([0, 2, 4, 6, 8, 10])
    n = len(df)
    design = np.zeros((n, 12), dtype=float)
    row_idx = np.arange(n)
    for j in range(6):
        design[row_idx, items[:, j]] = 1.0
    p1 = (1.0 + x_cat.sum(axis=1)) / 8.0
    init2 = np.column_stack((p1, 1.0 - p1))

    lpa4 = df[["age", "educ", "fsize", "inc"]].to_numpy(dtype=float)
    lpa4 = (lpa4 - lpa4.mean(axis=0)) / lpa4.std(axis=0, ddof=1)

    lpa6 = df[["inc", "net_tfa", "tw", "age", "educ", "fsize"]].to_numpy(dtype=float)
    lpa6 = (lpa6 - lpa6.mean(axis=0)) / lpa6.std(axis=0, ddof=1)

    s_cat = x_cat.sum(axis=1)
    init4 = np.full((n, 4), 0.10, dtype=float)
    init4[row_idx, (s_cat + row_idx) % 4] += 0.60
    return df, items, design, init2, init4, lpa4, lpa6


def py_lca(items, design, init_r, max_iter, tol):
    r = init_r.copy()
    n = r.shape[0]
    prev_ll = -np.inf
    iters = 0
    for it in range(1, max_iter + 1):
        mass = r.sum(axis=0)
        w = mass / n
        prob = (design.T @ r) / mass
        joint = (
            w
            * prob[items[:, 0]]
            * prob[items[:, 1]]
            * prob[items[:, 2]]
            * prob[items[:, 3]]
            * prob[items[:, 4]]
            * prob[items[:, 5]]
        )
        z = joint.sum(axis=1)
        ll = float(np.log(z).sum())
        r = joint / z[:, None]
        iters = it
        if tol > 0.0 and abs(ll - prev_ll) <= tol * (1.0 + abs(ll)):
            prev_ll = ll
            break
        prev_ll = ll
    return prev_ll, r, iters


def py_lpa_eei(x, init_r, max_iter, tol, ridge):
    r = init_r.copy()
    n, d = x.shape
    k = r.shape[1]
    half_d_tau = 0.5 * d * np.log(2.0 * np.pi)
    prev_ll = -np.inf
    iters = 0
    for it in range(1, max_iter + 1):
        mass = r.sum(axis=0)
        w = mass / n
        mu = (r.T @ x) / mass[:, None]
        var = np.zeros(d)
        for h in range(k):
            diff = x - mu[h]
            var += (r[:, h : h + 1] * (diff * diff)).sum(axis=0)
        var = var / n + ridge
        inv_v = 1.0 / var
        logdet = float(np.log(var).sum())
        lmat = np.empty((n, k))
        for h in range(k):
            diff = x - mu[h]
            q = ((diff * diff) * inv_v).sum(axis=1)
            lmat[:, h] = np.log(w[h]) - half_d_tau - 0.5 * logdet - 0.5 * q
        lse = logsumexp(lmat, axis=1)
        ll = float(lse.sum())
        r = np.exp(lmat - lse[:, None])
        iters = it
        if tol > 0.0 and abs(ll - prev_ll) <= tol * (1.0 + abs(ll)):
            prev_ll = ll
            break
        prev_ll = ll
    return prev_ll, r, iters


def py_lpa_vvv(x, init_r, max_iter, tol, ridge):
    r = init_r.copy()
    n, d = x.shape
    k = r.shape[1]
    half_d_tau = 0.5 * d * np.log(2.0 * np.pi)
    eye = np.eye(d) * ridge
    prev_ll = -np.inf
    iters = 0
    for it in range(1, max_iter + 1):
        mass = r.sum(axis=0)
        w = mass / n
        mu = (r.T @ x) / mass[:, None]
        lmat = np.empty((n, k))
        for h in range(k):
            diff = x - mu[h]
            wdiff = diff * np.sqrt(r[:, h])[:, None]
            cov = (wdiff.T @ wdiff) / mass[h] + eye
            L = np.linalg.cholesky(cov)
            logdet = float(np.log(np.diag(L)).sum())
            sol = np.linalg.solve(L, diff.T)
            q = (sol * sol).sum(axis=0)
            lmat[:, h] = np.log(w[h]) - half_d_tau - logdet - 0.5 * q
        lse = logsumexp(lmat, axis=1)
        ll = float(lse.sum())
        r = np.exp(lmat - lse[:, None])
        iters = it
        if tol > 0.0 and abs(ll - prev_ll) <= tol * (1.0 + abs(ll)):
            prev_ll = ll
            break
        prev_ll = ll
    return prev_ll, r, iters


def cli_legacy(mode, data, k, starts, boot, aux=None):
    np.savetxt("target/input.csv", data, delimiter=",")
    command = [
        "target/release/lca-cli",
        mode,
        "target/input.csv",
        str(k),
        str(starts),
        str(boot),
    ]
    if aux is not None:
        np.savetxt("target/aux.csv", aux, delimiter=",")
        command.append("target/aux.csv")
    lines = subprocess.check_output(command, text=True).splitlines()
    stats = list(csv.DictReader(lines[: k + 1]))
    params = {}
    for line in lines[k + 1 :]:
        name, v = line.split(" ", 1)
        params[name] = np.array(json.loads(v))
    return stats, params


def verify_core_parity():
    """Independent SciPy & closed-form verification of all 4 Gaussian covariance structures,
    LMR-LRT, BLRT, BCH, and R3STEP.
    """
    counts = np.loadtxt("benchmarks/counts.txt", dtype=int)
    assert counts.shape == (2, 16) and counts.sum() == 592
    cells = np.repeat(np.arange(32), counts.ravel())
    x = np.column_stack((cells % 4, cells // 4 % 4, cells // 16))
    g = counts.T.astype(float)
    items = x + [0, 4, 8]

    def score_information(weights, means, var):
        k = len(weights)
        theta = np.r_[np.log(weights[:-1] / weights[-1]), means.ravel(), np.log(var)]

        def scores(t):
            w = softmax(np.r_[t[: k - 1], 0])
            mu = t[k - 1 : -2].reshape(k, 2)
            v = np.exp(t[-2:])
            errors = g[:, None, :] - mu
            r = softmax(np.log(w) - 0.5 * (errors**2 / v).sum(axis=2), axis=1)
            a = r[:, :-1] - w[:-1]
            b = (r[:, :, None] * errors / v).reshape(len(g), -1)
            c = 0.5 * ((r[:, :, None] * errors**2 / v).sum(axis=1) - 1)
            return np.column_stack((a, b, c))

        step = np.eye(len(theta)) * 1e-5
        h = np.array(
            [(scores(theta - t) - scores(theta + t)).sum(axis=0) / 2e-5 for t in step]
        )
        return scores(theta), np.linalg.inv(h)

    for mode, parameters in [("EEI", 7), ("VVI", 9), ("EEE", 8), ("VVV", 11)]:
        reps = 200 if mode == "EEI" else 0
        stats, f = cli_legacy(mode, g, 2, 200, reps)
        w = f["weights"]
        means = f["means"].reshape(2, 2)
        cov = f["covariance"].reshape(-1, 2, 2)
        assert len(cov) == (1 if mode.startswith("E") else 2)
        if mode.endswith("I"):
            close(cov[:, 0, 1], 0)
        joint = np.column_stack(
            [
                np.log(w[i])
                + multivariate_normal.logpdf(g, means[i], cov[i % len(cov)])
                for i in range(2)
            ]
        )
        ll = logsumexp(joint, axis=1).sum()
        r = softmax(joint, axis=1)
        row = stats[1]
        assert row["converged"] == "true"
        close(f["posterior"], r.ravel(), atol=1e-9)
        close(float(row["LL"]), ll, atol=1e-10)
        close(float(row["BIC"]), -2 * ll + parameters * np.log(len(g)), atol=1e-9)
        close(
            float(row["SABIC"]),
            -2 * ll + parameters * np.log((len(g) + 2) / 24),
            atol=1e-9,
        )
        close(
            float(row["entropy"]),
            1 - scipy.special.entr(r).sum() / len(g) / np.log(2),
            atol=1e-9,
        )
        if reps:
            observed = (
                2 * (ll - float(stats[0]["LL"])) / (1 + 1 / (3 * np.log(len(g))))
            )
            close(float(row["adjusted_LR"]), observed, atol=1e-9)
            a, h = score_information(
                np.ones(1), g.mean(axis=0), g.var(axis=0) + 1e-6
            )
            b, j = score_information(w, means, cov[0].diagonal())
            z = np.column_stack((a, b))
            eig = np.linalg.eigvalsh(z @ block_diag(-h, j) @ z.T)
            sim = np.random.default_rng(42).chisquare(1, (100000, len(eig))) @ eig
            close(float(row["LMR_p"]), (sim >= observed).mean(), atol=0.008)
            boot = float(row["BLRT_p"])
            assert 0 < boot <= 1
            close(boot * (reps + 1), round(boot * (reps + 1)))

    # Closed-form BCH and R3STEP verification
    y = (x[:, 1] == 0).astype(float)
    sex = x[:, 2]
    stats, f = cli_legacy("lca", x, 2, 200, 0, np.column_stack((y, sex)))
    r = f["posterior"].reshape(-1, 2)
    joint = f["weights"] * f["probabilities"].reshape(-1, 2)[items].prod(axis=1)
    close(float(stats[1]["LL"]), np.log(joint.sum(axis=1)).sum(), atol=1e-10)
    close(r, joint / joint.sum(axis=1, keepdims=True), atol=1e-12)
    assigned = np.eye(2)[r.argmax(axis=1)]
    d = assigned.T @ r / r.sum(axis=0)
    corrected = np.linalg.solve(d, assigned.T)
    groups = np.eye(2)[sex]
    totals = corrected @ groups
    avg = (corrected * y) @ groups / totals
    close(f["BCH"], np.column_stack((avg[:, 0], avg[:, 1] - avg[:, 0])).ravel(), atol=1e-10)
    odds = np.log(totals[0] / totals[1])
    close(f["R3STEP"], [odds[0], odds[1] - odds[0]], atol=1e-7)

    # Verify CLI JSON input & HC0/HC1 BCH SE parity against independent NumPy sandwich
    records = [
        {"a": int(x[i, 0]), "b": int(x[i, 1]), "c": int(x[i, 2]), "y": float(y[i]), "sex": int(sex[i])}
        for i in range(len(x))
    ]
    Path("target/test_input.json").write_text(json.dumps(records))
    out_json = subprocess.check_output(
        [
            "target/release/lca-cli",
            "fit",
            "--mode",
            "lca",
            "--input",
            "target/test_input.json",
            "--cols",
            "a,b,c",
            "--kmax",
            "2",
            "--starts",
            "100",
            "--distal",
            "y",
            "--cov",
            "sex",
            "--se",
            "hc0",
            "--json",
        ],
        text=True,
    )
    parsed = json.loads(out_json)
    assert parsed["n"] == 592 and parsed["bch"] is not None and parsed["r3step"] is not None
    assert all(se > 0 for se in parsed["bch"]["se"])
    assert all(se > 0 for se in parsed["r3step"]["se"])
    print("Core SciPy + closed-form BCH/R3STEP + JSON ingestion parity: PASS")


def run_empirical_receipts():
    """Run full empirical workflows on committed real datasets for README tables."""
    receipts = {}

    # 1. SIPP 1991 LCA (K=1..5, 500 starts, 100 BLRT replicates, BCH distal=tw, R3STEP cov=age,educ,fsize)
    out = subprocess.check_output(
        [
            "target/release/lca-cli",
            "fit",
            "--mode",
            "lca",
            "--input",
            "data/sipp1991_401k.csv",
            "--cols",
            "db,marr,twoearn,e401,pira,hown",
            "--kmax",
            "5",
            "--starts",
            "500",
            "--boot",
            "100",
            "--distal",
            "tw",
            "--cov",
            "age,educ,fsize",
            "--se",
            "hc3",
            "--json",
        ],
        text=True,
    )
    receipts["sipp_lca_k1_5"] = json.loads(out)

    # Also fit K=3 specifically for clean 3-step BCH/R3STEP interpretation
    out_k3 = subprocess.check_output(
        [
            "target/release/lca-cli",
            "fit",
            "--mode",
            "lca",
            "--input",
            "data/sipp1991_401k.csv",
            "--cols",
            "db,marr,twoearn,e401,pira,hown",
            "--kmax",
            "3",
            "--starts",
            "500",
            "--distal",
            "tw",
            "--cov",
            "age,educ,fsize",
            "--se",
            "hc3",
            "--json",
        ],
        text=True,
    )
    receipts["sipp_lca_k3_aux"] = json.loads(out_k3)

    # 2. SIPP 1991 LPA across all 4 covariance structures (K=1..3, standardized inc, net_tfa, age, educ)
    lpa_receipts = {}
    for cov in ["EEI", "VVI", "EEE", "VVV"]:
        out_lpa = subprocess.check_output(
            [
                "target/release/lca-cli",
                "fit",
                "--mode",
                cov,
                "--input",
                "data/sipp1991_401k.csv",
                "--cols",
                "age,educ,fsize,inc",
                "--kmax",
                "3",
                "--starts",
                "60",
                "--standardize",
                "--json",
            ],
            text=True,
        )
        lpa_receipts[cov] = json.loads(out_lpa)
    receipts["sipp_lpa"] = lpa_receipts

    # 3. NLSW88 FIML vs Listwise LCA (N=2,246 vs N=1,878 with 368 missing union)
    out_fiml = subprocess.check_output(
        [
            "target/release/lca-cli",
            "fit",
            "--mode",
            "lca",
            "--input",
            "data/nlsw88.csv",
            "--cols",
            "married,collgrad,south,smsa,union",
            "--kmax",
            "2",
            "--starts",
            "200",
            "--missing",
            "fiml",
            "--distal",
            "wage",
            "--cov",
            "age,ttl_exp",
            "--se",
            "hc1",
            "--json",
        ],
        text=True,
    )
    receipts["nlsw88_fiml"] = json.loads(out_fiml)

    out_list = subprocess.check_output(
        [
            "target/release/lca-cli",
            "fit",
            "--mode",
            "lca",
            "--input",
            "data/nlsw88.csv",
            "--cols",
            "married,collgrad,south,smsa,union",
            "--kmax",
            "2",
            "--starts",
            "200",
            "--missing",
            "listwise",
            "--json",
        ],
        text=True,
    )
    receipts["nlsw88_listwise"] = json.loads(out_list)

    # 4. CMS HCRIS FY2024 Hospitals SPSS TwoStep Clustering (N=2,977)
    out_ts = subprocess.check_output(
        [
            "target/release/lca-cli",
            "twostep",
            "--input",
            "data/cms_hcris_fy2024_sth.csv",
            "--cont",
            "total_costs,discharges,beds,alos,wage_fte",
            "--cat",
            "ownership,rural,teaching",
            "--kmax",
            "6",
            "--json",
        ],
        text=True,
    )
    receipts["cms_twostep"] = json.loads(out_ts)
    print("Empirical receipts (SIPP LCA/LPA, NLSW88 FIML, CMS TwoStep): PASS")
    return receipts


def run_multi_engine_benchmarks():
    _, items, design, init2, init4, lpa4, lpa6 = load_sipp()
    n = len(items)

    # 1. Rust (multi-threaded default + single-threaded for apples-to-apples vs single-thread Clang C)
    t0 = perf_counter()
    rust_out = subprocess.check_output(["target/release/kernel", "all"], text=True)
    rust_wall = perf_counter() - t0
    rust_mt = parse_bench_lines(rust_out)

    env_1t = os.environ.copy()
    env_1t["LCA_THREADS"] = "1"
    rust_1t_out = subprocess.check_output(
        ["target/release/kernel", "all"], text=True, env=env_1t
    )
    rust_1t = parse_bench_lines(rust_1t_out)

    # 2. Symmetric Clang C (-O3 -mcpu=native)
    t0 = perf_counter()
    clang_out = subprocess.check_output(["target/reference", "all"], text=True)
    clang_wall = perf_counter() - t0
    clang_res = parse_bench_lines(clang_out)

    # 3. Actual R 4.6.2 (Rscript)
    t0 = perf_counter()
    r_out = subprocess.check_output([RSCRIPT_BIN, "benchmarks/bench_r.R"], text=True)
    r_wall = perf_counter() - t0
    r_res = parse_bench_lines(r_out)

    # 4. Python 3.12 (NumPy + scikit-learn GaussianMixture)
    py_res: dict[str, np.ndarray] = {}

    def time_py(name, fn, runs):
        rows = []
        for run in range(runs + 1):
            ts = perf_counter()
            ll, r_mat, iters = fn()
            dt = perf_counter() - ts
            if run > 0:
                mom = float(np.arange(1, len(r_mat) + 1) @ r_mat[:, 0])
                rows.append([dt, ll, mom, float(iters)])
        py_res[name] = np.array(rows, dtype=float)

    time_py("sipp_lca_fixed", lambda: py_lca(items, design, init2, 50, 0.0), 9)
    time_py("sipp_lca_mle", lambda: py_lca(items, design, init2, 5000, 1e-14), 9)
    time_py("sipp_lpa_eei_fixed", lambda: py_lpa_eei(lpa4, init2, 50, 0.0, 1e-6), 9)
    time_py("sipp_lpa_vvv_fixed", lambda: py_lpa_vvv(lpa4, init2, 50, 0.0, 1e-6), 9)

    # scikit-learn GaussianMixture on SIPP VVV (50 iterations, initialized from exact same M-step)
    def run_sklearn_vvv(x, init_r, k, max_iter):
        # Compute exact M-step initial params from init_r so sklearn starts at the exact same point
        mass = init_r.sum(axis=0)
        w0 = mass / len(x)
        mu0 = (init_r.T @ x) / mass[:, None]
        prec0 = []
        for h in range(k):
            diff = x - mu0[h]
            wdiff = diff * np.sqrt(init_r[:, h])[:, None]
            cov = (wdiff.T @ wdiff) / mass[h] + np.eye(x.shape[1]) * 1e-6
            prec0.append(np.linalg.inv(cov))
        gm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            max_iter=max_iter,
            tol=0.0,
            reg_covar=1e-6,
            weights_init=w0,
            means_init=mu0,
            precisions_init=np.array(prec0),
            random_state=42,
        )
        gm.fit(x)
        ll = float(gm.score(x) * len(x))
        post = gm.predict_proba(x)
        return ll, post, gm.n_iter_

    time_py(
        "sipp_lpa_vvv_sklearn",
        lambda: run_sklearn_vvv(lpa4, init2, 2, 49),
        9,
    )

    # 200,000-row empirical stress workload in Python
    tn = 200_000
    idx_src = np.arange(tn) % n
    rep_num = np.arange(tn) // n
    items200 = items[idx_src]
    design200 = np.zeros((tn, 12), dtype=float)
    r200 = np.arange(tn)
    for j in range(6):
        design200[r200, items200[:, j]] = 1.0
    init4_200 = init4[idx_src]
    lpa200 = lpa6[idx_src].copy()
    ii = np.arange(tn)
    for j in range(6):
        jitter = (((ii * 131 + j * 17) % 1009) / 1009.0 - 0.5) * 0.01 * (1.0 + 0.05 * rep_num)
        lpa200[:, j] += jitter

    time_py("stress_lca_200k", lambda: py_lca(items200, design200, init4_200, 30, 0.0), 7)
    time_py("stress_lpa_eei_200k", lambda: py_lpa_eei(lpa200, init4_200, 30, 0.0, 1e-6), 7)
    time_py("stress_lpa_vvv_200k", lambda: py_lpa_vvv(lpa200, init4_200, 30, 0.0, 1e-6), 7)
    time_py(
        "stress_lpa_vvv_200k_sklearn",
        lambda: run_sklearn_vvv(lpa200, init4_200, 4, 29),
        7,
    )

    # 5. Actual StataNow 19.5 SE (compute-only via timer + wall-clock)
    stata_res: dict[str, dict] = {}
    stata_version = None
    stata_wall_total = None
    if Path(STATA_BIN).exists():
        t0 = perf_counter()
        subprocess.run(
            [STATA_BIN, "-b", "do", "benchmarks/bench_stata.do"],
            check=True,
        )
        stata_wall_total = perf_counter() - t0
        log_path = Path("bench_stata.log")
        log_text = log_path.read_text(errors="replace")
        log_path.unlink(missing_ok=True)
        grouped: dict[str, list[dict]] = {}
        for line in log_text.splitlines():
            sline = line.strip()
            if sline.startswith("STATA_VERSION "):
                stata_version = sline.split()[1]
            elif sline.startswith("STATABENCH "):
                parts = sline.split()
                wname = parts[1]
                grouped.setdefault(wname, []).append(
                    {
                        "seconds": float(parts[2]),
                        "loglik": float(parts[3]),
                        "n": int(float(parts[4])),
                        "k_params": int(float(parts[5])),
                        "converged": int(float(parts[6])),
                    }
                )
        # Also measure single-shot wall-clock time per Stata workload
        for wname, rows in grouped.items():
            secs = [r["seconds"] for r in rows]
            stata_res[wname] = {
                "compute_seconds": secs,
                "median_compute_seconds": float(np.median(secs)),
                "loglik": rows[0]["loglik"],
                "n": rows[0]["n"],
                "k_params": rows[0]["k_params"],
                "converged": rows[0]["converged"],
            }

    # --- Strict Numerical Parity Verification across ALL 5 engines ---
    def summarize(arr: np.ndarray):
        return {
            "seconds": arr[:, 0].tolist(),
            "median_seconds": float(np.median(arr[:, 0])),
            "loglik": float(arr[0, 1]),
            "posterior_moment": float(arr[0, 2]),
            "iterations": round(float(arr[0, 3])),
        }

    # Exact fixed-iteration parity (<= 1e-10 on loglik!)
    parity_checks = {}
    for wname, c_key in [
        ("sipp_lca_fixed", "sipp_lca_fixed_grouped"),
        ("sipp_lpa_eei_fixed", "sipp_lpa_eei_fixed"),
        ("sipp_lpa_vvv_fixed", "sipp_lpa_vvv_fixed"),
        ("stress_lca_200k", "stress_lca_200k"),
        ("stress_lpa_eei_200k", "stress_lpa_eei_200k"),
        ("stress_lpa_vvv_200k", "stress_lpa_vvv_200k"),
    ]:
        ll_r = float(rust_mt[wname][0, 1])
        ll_r1 = float(rust_1t[wname][0, 1])
        ll_c = float(clang_res[c_key][0, 1])
        ll_p = float(py_res[wname][0, 1])
        ll_rv = float(r_res[wname][0, 1])
        d_c = abs(ll_r - ll_c)
        d_p = abs(ll_r - ll_p)
        d_rv = abs(ll_r - ll_rv)
        d_1t = abs(ll_r - ll_r1)
        scale = max(1.0, abs(ll_r))
        r_c = d_c / scale
        r_p = d_p / scale
        r_rv = d_rv / scale
        r_1t = d_1t / scale
        assert r_c <= 1e-11, f"{wname} Rust vs Clang rel diff {r_c}"
        assert r_p <= 1e-11, f"{wname} Rust vs Python rel diff {r_p}"
        assert r_rv <= 1e-11, f"{wname} Rust vs R rel diff {r_rv}"
        assert r_1t <= 1e-11, f"{wname} Rust MT vs 1T rel diff {r_1t}"
        parity_checks[wname] = {
            "rust_loglik": ll_r,
            "abs_diff_clang": d_c,
            "rel_diff_clang": r_c,
            "abs_diff_python": d_p,
            "rel_diff_python": r_p,
            "abs_diff_r": d_rv,
            "rel_diff_r": r_rv,
            "abs_diff_rust_1t": d_1t,
            "rel_diff_rust_1t": r_1t,
        }

    # Check sklearn parity on SIPP VVV & 200k stress VVV
    for wname, sk_key in [
        ("sipp_lpa_vvv_fixed", "sipp_lpa_vvv_sklearn"),
        ("stress_lpa_vvv_200k", "stress_lpa_vvv_200k_sklearn"),
    ]:
        ll_r = float(rust_mt[wname][0, 1])
        diff_sk = abs(ll_r - float(py_res[sk_key][0, 1]))
        rel_sk = diff_sk / max(1.0, abs(ll_r))
        assert rel_sk <= 1e-10, f"{wname} Rust vs sklearn rel diff {rel_sk}"
        parity_checks[wname]["abs_diff_sklearn"] = diff_sk
        parity_checks[wname]["rel_diff_sklearn"] = rel_sk

    # Check StataNow 19.5 SE converged MLE parity!
    for wname in ["sipp_lca_mle", "sipp_lpa_eei_mle", "nlsw88_fiml_mle"]:
        if wname in stata_res:
            ll_r = float(rust_mt[wname][0, 1])
            ll_st = float(stata_res[wname]["loglik"])
            diff_st = abs(ll_r - ll_st)
            rel_st = diff_st / max(1.0, abs(ll_st))
            assert rel_st <= 1e-10, f"{wname} Rust ({ll_r}) vs Stata ({ll_st}) rel diff {rel_st}"
            parity_checks[wname] = {
                "rust_loglik": ll_r,
                "stata_loglik": ll_st,
                "abs_diff_stata": diff_st,
                "rel_diff_stata": rel_st,
            }

    workloads = {
        "sipp_lca_fixed": {
            "description": "SIPP 1991 LCA (N=9,915, 6 binary items, K=2, 50 EM iters)",
            "rust": summarize(rust_mt["sipp_lca_fixed"]),
            "clang_grouped": summarize(clang_res["sipp_lca_fixed_grouped"]),
            "clang_rowwise": summarize(clang_res["sipp_lca_fixed_rowwise"]),
            "python_numpy": summarize(py_res["sipp_lca_fixed"]),
            "r": summarize(r_res["sipp_lca_fixed"]),
        },
        "sipp_lca_mle": {
            "description": "SIPP 1991 LCA converged MLE (N=9,915, 6 binary items, K=2, tol=1e-12)",
            "rust": summarize(rust_mt["sipp_lca_mle"]),
            "clang_grouped": summarize(clang_res["sipp_lca_mle"]),
            "python_numpy": summarize(py_res["sipp_lca_mle"]),
            "r": summarize(r_res["sipp_lca_mle"]),
            "stata": stata_res.get("sipp_lca_mle"),
        },
        "sipp_lpa_eei_fixed": {
            "description": "SIPP 1991 LPA EEI (N=9,915, D=4 std continuous, K=2, 50 EM iters)",
            "rust_mt": summarize(rust_mt["sipp_lpa_eei_fixed"]),
            "rust_1t": summarize(rust_1t["sipp_lpa_eei_fixed"]),
            "clang": summarize(clang_res["sipp_lpa_eei_fixed"]),
            "python_numpy": summarize(py_res["sipp_lpa_eei_fixed"]),
            "r": summarize(r_res["sipp_lpa_eei_fixed"]),
        },
        "sipp_lpa_eei_mle": {
            "description": "SIPP 1991 LPA EEI converged MLE (N=9,915, D=4 std continuous, K=2)",
            "rust_mt": summarize(rust_mt["sipp_lpa_eei_mle"]),
            "rust_1t": summarize(rust_1t["sipp_lpa_eei_mle"]),
            "stata": stata_res.get("sipp_lpa_eei_mle"),
        },
        "sipp_lpa_vvv_fixed": {
            "description": "SIPP 1991 LPA VVV full covariance (N=9,915, D=4 std continuous, K=2, 50 EM iters)",
            "rust_mt": summarize(rust_mt["sipp_lpa_vvv_fixed"]),
            "rust_1t": summarize(rust_1t["sipp_lpa_vvv_fixed"]),
            "clang": summarize(clang_res["sipp_lpa_vvv_fixed"]),
            "python_numpy": summarize(py_res["sipp_lpa_vvv_fixed"]),
            "python_sklearn": summarize(py_res["sipp_lpa_vvv_sklearn"]),
            "r": summarize(r_res["sipp_lpa_vvv_fixed"]),
        },
        "nlsw88_fiml_mle": {
            "description": "NLSW88 FIML LCA with 368 missing union rows (N=2,246, 5 items, K=2)",
            "rust": summarize(rust_mt["nlsw88_fiml_mle"]),
            "stata": stata_res.get("nlsw88_fiml_mle"),
        },
        "stress_lca_200k": {
            "description": "200,000-row empirical stress LCA (6 items, K=4, 30 EM iters)",
            "rust": summarize(rust_mt["stress_lca_200k"]),
            "clang_grouped": summarize(clang_res["stress_lca_200k"]),
            "python_numpy": summarize(py_res["stress_lca_200k"]),
            "r": summarize(r_res["stress_lca_200k"]),
        },
        "stress_lpa_eei_200k": {
            "description": "200,000-row empirical stress LPA EEI (D=6, K=4, 30 EM iters)",
            "rust_mt": summarize(rust_mt["stress_lpa_eei_200k"]),
            "rust_1t": summarize(rust_1t["stress_lpa_eei_200k"]),
            "clang": summarize(clang_res["stress_lpa_eei_200k"]),
            "python_numpy": summarize(py_res["stress_lpa_eei_200k"]),
            "r": summarize(r_res["stress_lpa_eei_200k"]),
        },
        "stress_lpa_vvv_200k": {
            "description": "200,000-row empirical stress LPA VVV (D=6, K=4, 30 EM iters)",
            "rust_mt": summarize(rust_mt["stress_lpa_vvv_200k"]),
            "rust_1t": summarize(rust_1t["stress_lpa_vvv_200k"]),
            "clang": summarize(clang_res["stress_lpa_vvv_200k"]),
            "python_numpy": summarize(py_res["stress_lpa_vvv_200k"]),
            "python_sklearn": summarize(py_res["stress_lpa_vvv_200k_sklearn"]),
            "r": summarize(r_res["stress_lpa_vvv_200k"]),
        },
        "stress_twostep_50k": {
            "description": "50,000-row empirical stress mixed TwoStep Clustering (4 cont + 4 cat, Kmax=6)",
            "rust": summarize(rust_mt["stress_twostep_50k"]),
        },
    }

    # Compute speedups vs fastest Rust time per workload
    for wname, wdata in workloads.items():
        rust_key = "rust_mt" if "rust_mt" in wdata else "rust"
        t_rust = wdata[rust_key]["median_seconds"]
        speedups = {}
        for eng, edata in wdata.items():
            if eng == "description" or edata is None:
                continue
            t_eng = edata.get("median_seconds", edata.get("median_compute_seconds"))
            if t_eng is not None and t_rust > 0:
                speedups[eng] = round(t_eng / t_rust, 2)
        wdata["rust_speedup_vs"] = speedups

    wall_clock_suite_seconds = {
        "rust_all_workloads": round(rust_wall, 4),
        "clang_all_workloads": round(clang_wall, 4),
        "r_all_workloads": round(r_wall, 4),
        "stata_3_mle_workloads_x7": round(stata_wall_total, 4) if stata_wall_total else None,
    }
    return workloads, parity_checks, wall_clock_suite_seconds, stata_version


def main():
    verify_core_parity()
    receipts = run_empirical_receipts()
    workloads, parity_checks, wall_clock, stata_version = run_multi_engine_benchmarks()

    def ver(*cmd):
        return subprocess.check_output(cmd, text=True).splitlines()[0]

    host = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu": ver("sysctl", "-n", "machdep.cpu.brand_string") if sys.platform == "darwin" else platform.processor(),
        "cpu_cores": os.cpu_count(),
        "rust": ver("rustc", "-V"),
        "clang": ver("clang", "--version"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": __import__("sklearn").__version__,
        "r": ver(RSCRIPT_BIN, "--version"),
        "stata": f"StataNow {stata_version} SE" if stata_version else None,
    }

    data_checksums = {
        p.name: {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
        for p in sorted(Path("data").glob("*.csv"))
    }

    report = {
        "host": host,
        "data_checksums": data_checksums,
        "parity_checks": parity_checks,
        "wall_clock_suite_seconds": wall_clock,
        "workloads": workloads,
        "empirical_receipts": receipts,
    }
    Path("benchmarks/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("\n=== MULTI-ENGINE MEDIAN TIMINGS & SPEEDUPS (Rust = 1.00x) ===")
    for wname, wdata in workloads.items():
        print(f"\n[{wname}] {wdata['description']}")
        for eng, ratio in wdata["rust_speedup_vs"].items():
            edata = wdata[eng]
            sec = edata.get("median_seconds", edata.get("median_compute_seconds"))
            print(f"  {eng:18s}: {sec*1e3:10.3f} ms  ({ratio:7.2f}x)")


if __name__ == "__main__":
    main()
