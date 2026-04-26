# simulator/perf/auto_gpu_piecewise_fit.py

"""
Phase 1A.17 GPU-Aware Piecewise Calibration

Purpose:
Fit calibration by:

1. workload regime
2. GPU count

Why:
Current medium jobs collapse to same output.

This script learns separate multiplier+bias
for:

small_1gpu
small_2gpu
small_4gpu
medium_1gpu
medium_2gpu
medium_4gpu
large_1gpu
large_2gpu
large_4gpu

Uses:
results/predictor_validation.csv

Writes:
results/gpu_piecewise_params.txt
"""

import os
import csv
import math
import random
import itertools


CSV_PATH = (
    "results/"
    "predictor_validation.csv"
)

OUT_PATH = (
    "results/"
    "gpu_piecewise_params.txt"
)


# -----------------------------
# helpers
# -----------------------------
def sf(x):
    try:
        return float(x)
    except:
        return 0.0


def load_rows():

    if not os.path.exists(
        CSV_PATH
    ):
        print(
            "Missing file:",
            CSV_PATH
        )
        return []

    rows = []

    with open(
        CSV_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            scenario = row.get(
                "scenario",
                ""
            )

            rows.append({
                "scenario":
                    scenario,

                "sim":
                    sf(
                        row.get(
                            "sim_latency",
                            0
                        )
                    ),

                "pred":
                    sf(
                        row.get(
                            "pred_latency",
                            0
                        )
                    ),

                "gpu":
                    parse_gpu(
                        scenario
                    )
            })

    return rows


def parse_gpu(name):

    if "8gpu" in name:
        return 8

    if "4gpu" in name:
        return 4

    if "2gpu" in name:
        return 2

    return 1


def regime(sim):

    if sim < 3:
        return "small"

    if sim < 10:
        return "medium"

    return "large"


def key_of(row):

    return (
        f"{regime(row['sim'])}_"
        f"{row['gpu']}gpu"
    )


# -----------------------------
# objective
# -----------------------------
def score(rows, m, b):

    vals = []

    for r in rows:

        p = max(
            0.001,
            r["pred"] * m + b
        )

        e = abs(
            p - r["sim"]
        )

        re = (
            e /
            max(
                r["sim"],
                0.001
            )
        )

        vals.append(
            0.70 * e +
            0.30 * re
        )

    return (
        sum(vals) /
        len(vals)
    )


# -----------------------------
# fit bucket
# -----------------------------
def fit_bucket(rows):

    best = None
    best_score = 1e18

    mults = [
        0.01, 0.05, 0.1,
        0.2, 0.4, 0.8,
        1.2, 2.0, 4.0
    ]

    biases = [
        -2, -1, -0.5,
        0, 0.5, 1,
        2, 4, 6, 8,
        10, 12
    ]

    for m, b in itertools.product(
        mults,
        biases
    ):

        s = score(
            rows,
            m,
            b
        )

        if s < best_score:
            best_score = s
            best = (m, b)

    bm, bb = best

    for _ in range(1200):

        m = random.uniform(
            max(
                0.001,
                bm - 0.5
            ),
            bm + 0.5
        )

        b = random.uniform(
            bb - 2,
            bb + 2
        )

        s = score(
            rows,
            m,
            b
        )

        if s < best_score:
            best_score = s
            best = (m, b)
            bm, bb = best

    return best, best_score


# -----------------------------
# metrics
# -----------------------------
def evaluate(rows, params):

    ae = []
    pe = []

    for r in rows:

        k = key_of(r)

        m, b = params[k]

        p = max(
            0.001,
            r["pred"] * m + b
        )

        err = abs(
            p - r["sim"]
        )

        ae.append(err)

        pe.append(
            err /
            max(
                r["sim"],
                0.001
            ) * 100
        )

    mae = (
        sum(ae) /
        len(ae)
    )

    rmse = math.sqrt(
        sum(
            x * x
            for x in ae
        ) / len(ae)
    )

    mape = (
        sum(pe) /
        len(pe)
    )

    return mae, rmse, mape


# -----------------------------
# main
# -----------------------------
def main():

    rows = load_rows()

    if not rows:
        return

    buckets = {}

    for r in rows:

        k = key_of(r)

        if k not in buckets:
            buckets[k] = []

        buckets[k].append(r)

    params = {}

    print(
        "\n===== GPU PIECEWISE FIT ====="
    )

    for k in sorted(
        buckets.keys()
    ):

        best, sc = fit_bucket(
            buckets[k]
        )

        params[k] = best

        print(
            f"{k}: "
            f"mult={best[0]:.6f}, "
            f"bias={best[1]:.6f}, "
            f"obj={sc:.4f}"
        )

    mae, rmse, mape = evaluate(
        rows,
        params
    )

    print(
        "\nOVERALL"
    )

    print(
        "MAE :",
        round(mae, 4)
    )

    print(
        "RMSE:",
        round(rmse, 4)
    )

    print(
        "MAPE:",
        round(mape, 2),
        "%"
    )

    os.makedirs(
        "results",
        exist_ok=True
    )

    with open(
        OUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        for k in sorted(
            params.keys()
        ):

            m, b = params[k]

            f.write(
                f"{k}_multiplier={m}\n"
            )

            f.write(
                f"{k}_bias={b}\n"
            )

        f.write(
            f"mae={mae}\n"
        )

        f.write(
            f"rmse={rmse}\n"
        )

        f.write(
            f"mape={mape}\n"
        )

    print(
        "\nSaved ->",
        OUT_PATH
    )


if __name__ == "__main__":
    main()