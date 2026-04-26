# simulator/perf/auto_piecewise_fit.py

"""
Phase 1A.15 Piecewise Auto Calibration

Purpose:
Use separate calibrations for different workload regimes.

Why:
One global multiplier+bias cannot fit:
- short jobs
- medium jobs
- long jobs

This script fits 3 groups:

small   : sim_latency < 3
medium  : 3 <= sim_latency < 10
large   : sim_latency >= 10

Outputs:
results/piecewise_params.txt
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
    "piecewise_params.txt"
)


# -----------------------------------
# utils
# -----------------------------------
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

            rows.append({
                "scenario":
                    row.get(
                        "scenario",
                        ""
                    ),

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
                    )
            })

    return rows


# -----------------------------------
# regime split
# -----------------------------------
def regime(x):

    if x < 3:
        return "small"

    if x < 10:
        return "medium"

    return "large"


# -----------------------------------
# score
# -----------------------------------
def score_group(
    rows,
    mult,
    bias
):

    errs = []

    for r in rows:

        p = max(
            0.001,
            r["pred"] *
            mult +
            bias
        )

        e = abs(
            p - r["sim"]
        )

        pe = (
            e /
            max(
                r["sim"],
                0.001
            )
        )

        errs.append(
            0.70 * e +
            0.30 * pe
        )

    return (
        sum(errs) /
        len(errs)
    )


# -----------------------------------
# optimize one group
# -----------------------------------
def fit_group(rows):

    best = None
    best_score = 1e18

    mults = [
        0.05, 0.1, 0.2,
        0.4, 0.6, 0.8,
        1.0, 1.5, 2.0
    ]

    biases = [
        -2, -1, -0.5,
        0, 0.5, 1,
        2, 4, 6, 8
    ]

    for m, b in itertools.product(
        mults,
        biases
    ):

        s = score_group(
            rows,
            m,
            b
        )

        if s < best_score:
            best_score = s
            best = (m, b)

    bm, bb = best

    for _ in range(1500):

        m = random.uniform(
            max(
                0.01,
                bm - 0.4
            ),
            bm + 0.4
        )

        b = random.uniform(
            bb - 2.0,
            bb + 2.0
        )

        s = score_group(
            rows,
            m,
            b
        )

        if s < best_score:
            best_score = s
            best = (m, b)
            bm, bb = best

    return best, best_score


# -----------------------------------
# metrics
# -----------------------------------
def metrics(rows, params):

    ae = []
    pe = []

    for r in rows:

        g = regime(
            r["sim"]
        )

        mult, bias = params[g]

        p = max(
            0.001,
            r["pred"] *
            mult +
            bias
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


# -----------------------------------
# main
# -----------------------------------
def main():

    rows = load_rows()

    if not rows:
        return

    groups = {
        "small": [],
        "medium": [],
        "large": []
    }

    for r in rows:
        groups[
            regime(
                r["sim"]
            )
        ].append(r)

    params = {}

    print(
        "\n===== PIECEWISE FIT ====="
    )

    for g in [
        "small",
        "medium",
        "large"
    ]:

        best, sc = fit_group(
            groups[g]
        )

        params[g] = best

        print(
            f"{g}: "
            f"mult={best[0]:.6f}, "
            f"bias={best[1]:.6f}, "
            f"obj={sc:.4f}"
        )

    mae, rmse, mape = metrics(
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

        for g in [
            "small",
            "medium",
            "large"
        ]:

            m, b = params[g]

            f.write(
                f"{g}_multiplier={m}\n"
            )

            f.write(
                f"{g}_bias={b}\n"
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