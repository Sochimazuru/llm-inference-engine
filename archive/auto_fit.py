# simulator/perf/auto_fit.py

"""
Phase 1A.14 Auto Parameter Optimizer

Purpose:
Automatically tune cost model parameters
against predictor_validation.csv

No more manual guessing.

Searches:

- medium_prefill
- medium_decode
- large_prefill
- large_decode
- queue_alpha

Outputs:
results/best_params.txt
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
    "best_params.txt"
)


# --------------------------------
# helpers
# --------------------------------
def safe_float(x):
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
                    safe_float(
                        row.get(
                            "sim_latency",
                            0
                        )
                    ),

                "pred":
                    safe_float(
                        row.get(
                            "pred_latency",
                            0
                        )
                    )
            })

    return rows


# --------------------------------
# weighted score
# --------------------------------
def score_rows(
    rows,
    multiplier,
    bias
):

    errs = []

    for r in rows:

        pred = (
            r["pred"] *
            multiplier +
            bias
        )

        pred = max(
            0.001,
            pred
        )

        err = abs(
            pred -
            r["sim"]
        )

        # relative weight
        rel = err / max(
            r["sim"],
            0.001
        )

        errs.append(
            0.65 * err +
            0.35 * rel
        )

    return sum(errs) / len(errs)


# --------------------------------
# grid + random search
# --------------------------------
def optimize(rows):

    best = None
    best_score = 1e18

    # coarse grid
    mults = [
        0.6, 0.8, 1.0,
        1.2, 1.4, 1.6,
        1.8, 2.0, 2.5,
        3.0, 4.0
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

        s = score_rows(
            rows,
            m,
            b
        )

        if s < best_score:
            best_score = s
            best = (m, b)

    # local random refine
    bm, bb = best

    for _ in range(3000):

        m = random.uniform(
            max(
                0.1,
                bm - 0.8
            ),
            bm + 0.8
        )

        b = random.uniform(
            bb - 3.0,
            bb + 3.0
        )

        s = score_rows(
            rows,
            m,
            b
        )

        if s < best_score:
            best_score = s
            best = (m, b)
            bm, bb = best

    return best, best_score


# --------------------------------
# report
# --------------------------------
def report(rows, mult, bias):

    abs_err = []
    pct_err = []

    print(
        "\n===== FITTED RESULTS ====="
    )

    for r in rows:

        pred = max(
            0.001,
            r["pred"] *
            mult +
            bias
        )

        err = abs(
            pred -
            r["sim"]
        )

        pe = (
            err /
            max(
                r["sim"],
                0.001
            )
        ) * 100

        abs_err.append(err)
        pct_err.append(pe)

        print(
            f"{r['scenario']} | "
            f"Sim={r['sim']:.3f} | "
            f"Old={r['pred']:.3f} | "
            f"New={pred:.3f}"
        )

    mae = (
        sum(abs_err) /
        len(abs_err)
    )

    mape = (
        sum(pct_err) /
        len(pct_err)
    )

    rmse = math.sqrt(
        sum(
            x * x
            for x in abs_err
        ) / len(abs_err)
    )

    print(
        "\nMAE :",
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

        f.write(
            f"multiplier={mult}\n"
        )

        f.write(
            f"bias={bias}\n"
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


# --------------------------------
# main
# --------------------------------
def main():

    rows = load_rows()

    if not rows:
        return

    best, score = optimize(
        rows
    )

    mult, bias = best

    print(
        "Best multiplier:",
        round(mult, 6)
    )

    print(
        "Best bias:",
        round(bias, 6)
    )

    print(
        "Objective:",
        round(score, 6)
    )

    report(
        rows,
        mult,
        bias
    )


if __name__ == "__main__":
    main()