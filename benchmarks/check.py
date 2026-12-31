"""Independent likelihood checks and same-process timings. Run from repo root."""

import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from numpy.testing import assert_allclose as close
from scipy.linalg import block_diag
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_normal

counts = np.loadtxt("benchmarks/counts.txt", dtype=int)
assert counts.shape == (2, 16) and counts.sum() == 592
cells = np.repeat(np.arange(32), counts.ravel())
x = np.column_stack((cells % 4, cells // 4 % 4, cells // 16))
g = counts.T.astype(float)
items = x + [0, 4, 8]
design = np.eye(10)[items].sum(axis=1)
p = (2 + x.sum(axis=1)) / 12
initial = np.column_stack((p, 1 - p))


def reference():
    r = initial.copy()
    for _ in range(30):
        mass = r.sum(axis=0)
        prob = (design.T @ r) / mass
        r = (mass / len(r)) * prob[items[:, 0]] * prob[items[:, 1]] * prob[items[:, 2]]
        z = r.sum(axis=1)
        ll = np.log(z).sum()
        r /= z[:, None]
    return ll, r


def cli(mode, data, k, starts, boot, aux=None):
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


def score_information(weights, means, var):
    # EEI in log-odds and log-variance coordinates.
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


def verify_gaussians():
    for mode, parameters in [("EEI", 7), ("VVI", 9), ("EEE", 8), ("VVV", 11)]:
        reps = 500 if mode == "EEI" else 0
        stats, f = cli(mode, g, 2, 500, reps)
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
        close(float(row["LL"]), ll)
        close(float(row["BIC"]), -2 * ll + parameters * np.log(len(g)))
        close(float(row["SABIC"]), -2 * ll + parameters * np.log((len(g) + 2) / 24))
        close(
            float(row["entropy"]), 1 - scipy.special.entr(r).sum() / len(g) / np.log(2)
        )
        if reps:
            observed = 2 * (ll - float(stats[0]["LL"])) / (1 + 1 / (3 * np.log(len(g))))
            close(float(row["adjusted_LR"]), observed)
            a, h = score_information(np.ones(1), g.mean(axis=0), g.var(axis=0) + 1e-6)
            b, j = score_information(w, means, cov[0].diagonal())
            z = np.column_stack((a, b))
            eig = np.linalg.eigvalsh(z @ block_diag(-h, j) @ z.T)
            sim = np.random.default_rng(42).chisquare(1, (100000, len(eig))) @ eig
            close(float(row["LMR_p"]), (sim >= observed).mean(), atol=0.008)
            boot = float(row["BLRT_p"])
            assert 0 < boot <= 1
            close(boot * (reps + 1), round(boot * (reps + 1)))


def verify_auxiliary():
    y = (x[:, 1] == 0).astype(float)
    sex = x[:, 2]
    stats, f = cli("lca", x, 2, 500, 0, np.column_stack((y, sex)))
    r = f["posterior"].reshape(-1, 2)
    joint = f["weights"] * f["probabilities"].reshape(-1, 2)[items].prod(axis=1)
    close(float(stats[1]["LL"]), np.log(joint.sum(axis=1)).sum())
    close(r, joint / joint.sum(axis=1, keepdims=True), atol=1e-12)
    assigned = np.eye(2)[r.argmax(axis=1)]
    d = assigned.T @ r / r.sum(axis=0)
    corrected = np.linalg.solve(d, assigned.T)
    # Binary predictor: the corrected saturated model has a closed form.
    groups = np.eye(2)[sex]
    totals = corrected @ groups
    avg = (corrected * y) @ groups / totals
    close(f["BCH"], np.column_stack((avg[:, 0], avg[:, 1] - avg[:, 0])).ravel())
    odds = np.log(totals[0] / totals[1])
    close(f["R3STEP"], [odds[0], odds[1] - odds[0]], atol=1e-7)


def measure():
    runs = {}
    for name, cmd in [("rust", "target/release/kernel"), ("clang", "target/reference")]:
        result = subprocess.check_output(
            [cmd], input=Path("benchmarks/counts.txt").read_text(), text=True
        )
        runs[name] = np.loadtxt(result.splitlines())
    python = []
    for _ in range(10):
        start = perf_counter()
        ll, r = reference()
        elapsed = perf_counter() - start
        python.append([elapsed, ll, np.arange(1, len(r) + 1) @ r[:, 0]])
    runs["numpy"] = np.array(python[1:])
    checksum = np.rint(runs["numpy"][0, 1:] * 1e7).astype(np.int64)
    results = {}
    for name, rows in runs.items():
        assert rows.shape == (9, 3) and np.all(rows[:, 0] > 0)
        for row in rows:
            close(row[1:], runs["numpy"][0, 1:], rtol=0, atol=1e-8)
            assert np.array_equal(np.rint(row[1:] * 1e7), checksum)
        results[name] = {
            "seconds": rows[:, 0].tolist(),
            "median_seconds": float(np.median(rows[:, 0])),
            "loglik": rows[0, 1],
            "posterior_moment": rows[0, 2],
            "checksum": checksum.tolist(),
        }
    for v in results.values():
        v["rust_speedup_over_reference"] = (
            v["median_seconds"] / results["rust"]["median_seconds"]
        )

    def version(*cmd):
        return subprocess.check_output(cmd, text=True).splitlines()[0]

    host = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "rust": version("rustc", "-V"),
        "clang": version("clang", "--version"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    if sys.platform == "darwin":
        host["cpu"] = version("sysctl", "-n", "machdep.cpu.brand_string")
    report = {
        "host": host,
        "workload": "HairEyeColor, N=592, K=2, 30 EM iterations, one warmup",
        "checksum_scale": 10**7,
        "results": results,
    }
    Path("benchmarks/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, v in results.items():
        print(
            name, v["median_seconds"], v["rust_speedup_over_reference"], v["checksum"]
        )


if __name__ == "__main__":
    verify_gaussians()
    verify_auxiliary()
    measure()
