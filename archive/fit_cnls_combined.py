# simulator/perf/fit_cnls_combined.py

"""
Phase 1B.2C Combined Dataset CNLS Refit

Purpose
-------
Merge:
1. results/large_validation_dataset.csv
2. results/high_load_dataset.csv

Fit one normalized CNLS model across both regimes:
- light load
- congested load

Outputs
-------
results/cnls_combined_params.txt
results/cnls_combined_predictions.csv
"""

import os
import math
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


FILE_A = (
    "results/"
    "large_validation_dataset.csv"
)

FILE_B = (
    "results/"
    "high_load_dataset.csv"
)

OUT_PARAM = (
    "results/"
    "cnls_combined_params.txt"
)

OUT_PRED = (
    "results/"
    "cnls_combined_predictions.csv"
)

EPS = 1e-3


# -----------------------------------
# normalize
# -----------------------------------
def nprompt(x):
    return x / 4096.0


def noutput(x):
    return x / 1024.0


def nbatch(x):
    return x / 8.0


def ngpu(x):
    return x / 8.0


# -----------------------------------
# stable rho
# -----------------------------------
def clamp_rho(v):
    return min(
        max(v, 0.0),
        0.97
    )


# -----------------------------------
# model
# -----------------------------------
def predict_row(
    theta,
    P,
    O,
    B,
    G,
    lam
):

    alpha, beta, gamma, delta = theta

    Gn = max(
        ngpu(G),
        EPS
    )

    S = (
        alpha *
        (nprompt(P) / Gn)
        +
        beta *
        ((noutput(O) *
          nbatch(B)) / Gn)
        +
        gamma
    )

    S = max(S, EPS)

    rho = clamp_rho(
        lam * S
    )

    L = S * (
        1.0 +
        delta *
        rho /
        max(
            EPS,
            1.0 - rho
        )
    )

    return max(
        L,
        EPS
    )


# -----------------------------------
# vector predict
# -----------------------------------
def predict_all(
    theta,
    df
):

    vals = []

    for _, r in df.iterrows():

        vals.append(
            predict_row(
                theta,
                r["prompt_tokens"],
                r["output_tokens"],
                r["batch_size"],
                r["num_gpus"],
                r["arrival_rate"]
            )
        )

    return np.array(vals)


# -----------------------------------
# residuals
# -----------------------------------
def residuals(
    theta,
    df
):

    y = df[
        "sim_latency"
    ].values

    p = predict_all(
        theta,
        df
    )

    return (
        np.log(y + EPS)
        -
        np.log(p + EPS)
    )


# -----------------------------------
# metrics
# -----------------------------------
def metrics(
    y,
    p
):

    err = y - p

    mae = np.mean(
        np.abs(err)
    )

    rmse = math.sqrt(
        np.mean(err ** 2)
    )

    mask = y > 0.05

    if np.sum(mask) == 0:
        mape = 0.0
    else:
        mape = np.mean(
            np.abs(
                err[mask]
            ) / y[mask]
        ) * 100.0

    return mae, rmse, mape


# -----------------------------------
# main
# -----------------------------------
def main():

    if not os.path.exists(FILE_A):
        print(
            f"Missing {FILE_A}"
        )
        return

    if not os.path.exists(FILE_B):
        print(
            f"Missing {FILE_B}"
        )
        return

    df1 = pd.read_csv(
        FILE_A
    )

    df2 = pd.read_csv(
        FILE_B
    )

    df = pd.concat(
        [df1, df2],
        ignore_index=True
    )

    print(
        f"\nRows merged: {len(df)}"
    )

    print(
        "Fitting Combined CNLS..."
    )

    x0 = np.array([
        0.50,
        1.20,
        0.05,
        0.30
    ])

    lb = [
        0.0,
        0.0,
        0.0,
        0.0
    ]

    ub = [
        20.0,
        20.0,
        5.0,
        10.0
    ]

    res = least_squares(
        residuals,
        x0=x0,
        bounds=(lb, ub),
        args=(df,),
        method="trf",
        max_nfev=15000
    )

    theta = res.x

    pred = predict_all(
        theta,
        df
    )

    y = df[
        "sim_latency"
    ].values

    mae, rmse, mape = metrics(
        y,
        pred
    )

    alpha, beta, gamma, delta = theta

    print(
        "\n===== COMBINED CNLS ====="
    )

    print(
        f"alpha = {alpha:.6f}"
    )

    print(
        f"beta  = {beta:.6f}"
    )

    print(
        f"gamma = {gamma:.6f}"
    )

    print(
        f"delta = {delta:.6f}"
    )

    print(
        "\nERROR"
    )

    print(
        f"MAE  = {mae:.4f}"
    )

    print(
        f"RMSE = {rmse:.4f}"
    )

    print(
        f"MAPE = {mape:.2f}%"
    )

    os.makedirs(
        "results",
        exist_ok=True
    )

    with open(
        OUT_PARAM,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            f"alpha={alpha}\n"
        )
        f.write(
            f"beta={beta}\n"
        )
        f.write(
            f"gamma={gamma}\n"
        )
        f.write(
            f"delta={delta}\n"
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

    out = df.copy()

    out[
        "pred_latency"
    ] = pred

    out.to_csv(
        OUT_PRED,
        index=False
    )

    print(
        f"\nSaved -> {OUT_PARAM}"
    )

    print(
        f"Saved -> {OUT_PRED}"
    )


if __name__ == "__main__":
    main()