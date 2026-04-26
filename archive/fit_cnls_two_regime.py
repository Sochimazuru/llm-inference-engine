# simulator/perf/fit_cnls_two_regime.py

"""
Phase 1B.2D Two-Regime CNLS Full Implementation

Purpose
-------
Fit two separate latency models:

1. Low-load regime   (rho < threshold)
2. High-load regime  (rho >= threshold)

This handles:
- compute-dominated region
- queue-dominated region

Inputs
------
results/large_validation_dataset.csv
results/high_load_dataset.csv

Outputs
-------
results/two_regime_params.txt
results/two_regime_predictions.csv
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
    "two_regime_params.txt"
)

OUT_PRED = (
    "results/"
    "two_regime_predictions.csv"
)

EPS = 1e-3
THRESHOLD = 0.70


# -----------------------------------
# normalization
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
# base service model
# -----------------------------------
def service(
    theta,
    P,
    O,
    B,
    G
):

    a, b, c = theta

    Gn = max(
        ngpu(G),
        EPS
    )

    val = (
        a *
        (nprompt(P) / Gn)
        +
        b *
        ((noutput(O) *
          nbatch(B)) / Gn)
        +
        c
    )

    return max(
        val,
        EPS
    )


# -----------------------------------
# rho estimate
# -----------------------------------
def rho_est(
    theta,
    row
):

    s = service(
        theta,
        row["prompt_tokens"],
        row["output_tokens"],
        row["batch_size"],
        row["num_gpus"]
    )

    rho = (
        row["arrival_rate"] *
        s
    )

    return min(
        max(rho, 0.0),
        0.97
    )


# -----------------------------------
# low model
# -----------------------------------
def low_pred(
    theta,
    row
):

    return service(
        theta,
        row["prompt_tokens"],
        row["output_tokens"],
        row["batch_size"],
        row["num_gpus"]
    )


# -----------------------------------
# high model
# -----------------------------------
def high_pred(
    theta_low,
    delta,
    row
):

    s = low_pred(
        theta_low,
        row
    )

    rho = rho_est(
        theta_low,
        row
    )

    q = (
        1.0 +
        delta *
        rho /
        max(
            EPS,
            1.0 - rho
        )
    )

    return max(
        s * q,
        EPS
    )


# -----------------------------------
# fit low regime
# -----------------------------------
def low_resid(
    theta,
    df
):

    vals = []

    for _, r in df.iterrows():

        y = r["sim_latency"]

        p = low_pred(
            theta,
            r
        )

        vals.append(
            math.log(
                y + EPS
            ) -
            math.log(
                p + EPS
            )
        )

    return np.array(
        vals
    )


# -----------------------------------
# fit high regime delta only
# -----------------------------------
def high_resid(
    x,
    theta_low,
    df
):

    delta = x[0]

    vals = []

    for _, r in df.iterrows():

        y = r["sim_latency"]

        p = high_pred(
            theta_low,
            delta,
            r
        )

        vals.append(
            math.log(
                y + EPS
            ) -
            math.log(
                p + EPS
            )
        )

    return np.array(
        vals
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
        print("Missing dataset A")
        return

    if not os.path.exists(FILE_B):
        print("Missing dataset B")
        return

    df1 = pd.read_csv(FILE_A)
    df2 = pd.read_csv(FILE_B)

    df = pd.concat(
        [df1, df2],
        ignore_index=True
    )

    print(
        f"\nRows merged: {len(df)}"
    )

    # rough initial service model
    x0 = np.array([
        0.50,
        1.00,
        0.05
    ])

    rough = least_squares(
        low_resid,
        x0=x0,
        bounds=(
            [0,0,0],
            [20,20,5]
        ),
        args=(df,),
        method="trf"
    )

    theta0 = rough.x

    # split by rho
    low_rows = []
    high_rows = []

    for _, r in df.iterrows():

        rho = rho_est(
            theta0,
            r
        )

        if rho < THRESHOLD:
            low_rows.append(r)
        else:
            high_rows.append(r)

    low_df = pd.DataFrame(
        low_rows
    )

    high_df = pd.DataFrame(
        high_rows
    )

    print(
        f"Low rows : {len(low_df)}"
    )

    print(
        f"High rows: {len(high_df)}"
    )

    # fit low regime
    fit_low = least_squares(
        low_resid,
        x0=theta0,
        bounds=(
            [0,0,0],
            [20,20,5]
        ),
        args=(low_df,),
        method="trf"
    )

    theta_low = fit_low.x

    # fit queue delta
    fit_high = least_squares(
        high_resid,
        x0=np.array([0.30]),
        bounds=(
            [0.0],
            [20.0]
        ),
        args=(
            theta_low,
            high_df
        ),
        method="trf"
    )

    delta = fit_high.x[0]

    # final predictions
    preds = []

    for _, r in df.iterrows():

        rho = rho_est(
            theta_low,
            r
        )

        if rho < THRESHOLD:
            p = low_pred(
                theta_low,
                r
            )
        else:
            p = high_pred(
                theta_low,
                delta,
                r
            )

        preds.append(p)

    y = df[
        "sim_latency"
    ].values

    p = np.array(
        preds
    )

    mae, rmse, mape = metrics(
        y,
        p
    )

    a, b, c = theta_low

    print(
        "\n===== TWO REGIME CNLS ====="
    )

    print(
        f"alpha = {a:.6f}"
    )

    print(
        f"beta  = {b:.6f}"
    )

    print(
        f"gamma = {c:.6f}"
    )

    print(
        f"delta = {delta:.6f}"
    )

    print(
        f"threshold = {THRESHOLD}"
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
            f"alpha={a}\n"
        )
        f.write(
            f"beta={b}\n"
        )
        f.write(
            f"gamma={c}\n"
        )
        f.write(
            f"delta={delta}\n"
        )
        f.write(
            f"threshold={THRESHOLD}\n"
        )
        f.write(
            f"mape={mape}\n"
        )

    out = df.copy()

    out[
        "pred_latency"
    ] = p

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