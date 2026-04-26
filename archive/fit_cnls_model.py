# simulator/perf/fit_cnls_model.py

"""
Phase 1B.2B Normalized CNLS Robust Fit

Purpose
-------
Fit a normalized physics-informed nonlinear latency model.

Input
-----
results/large_validation_dataset.csv

Output
------
results/cnls_params.txt
results/cnls_predictions.csv

Model
-----
Pn = P / 4096
On = O / 1024
Bn = B / 8
Gn = G / 8

Service:
S = alpha*(Pn/max(Gn,eps))
  + beta*((On*Bn)/max(Gn,eps))
  + gamma

rho = lambda * S

Latency:
L = S * (1 + delta * rho/(1-rho))

Loss:
log(y + eps) - log(pred + eps)
"""

import os
import math
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


INPUT_FILE = (
    "results/"
    "large_validation_dataset.csv"
)

PARAM_FILE = (
    "results/"
    "cnls_params.txt"
)

PRED_FILE = (
    "results/"
    "cnls_predictions.csv"
)

EPS = 1e-3


# -----------------------------------
# normalize helpers
# -----------------------------------
def norm_prompt(x):
    return x / 4096.0


def norm_output(x):
    return x / 1024.0


def norm_batch(x):
    return x / 8.0


def norm_gpu(x):
    return x / 8.0


# -----------------------------------
# stable rho
# -----------------------------------
def clamp_rho(rho):
    return min(
        max(rho, 0.0),
        0.97
    )


# -----------------------------------
# one-row predictor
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

    Pn = norm_prompt(P)
    On = norm_output(O)
    Bn = norm_batch(B)
    Gn = max(
        norm_gpu(G),
        EPS
    )

    service = (
        alpha *
        (Pn / Gn)
        +
        beta *
        ((On * Bn) / Gn)
        +
        gamma
    )

    service = max(
        service,
        EPS
    )

    rho = clamp_rho(
        lam * service
    )

    queue_mult = (
        1.0 +
        delta *
        rho /
        max(
            EPS,
            1.0 - rho
        )
    )

    latency = (
        service *
        queue_mult
    )

    return max(
        latency,
        EPS
    )


# -----------------------------------
# vector predictor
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
                r[
                    "prompt_tokens"
                ],
                r[
                    "output_tokens"
                ],
                r[
                    "batch_size"
                ],
                r[
                    "num_gpus"
                ],
                r[
                    "arrival_rate"
                ]
            )
        )

    return np.array(
        vals
    )


# -----------------------------------
# log residuals
# -----------------------------------
def residuals(
    theta,
    df
):

    y = df[
        "sim_latency"
    ].values

    pred = predict_all(
        theta,
        df
    )

    return (
        np.log(y + EPS)
        -
        np.log(pred + EPS)
    )


# -----------------------------------
# metrics
# -----------------------------------
def metrics(
    y,
    pred
):

    err = y - pred

    mae = np.mean(
        np.abs(err)
    )

    rmse = math.sqrt(
        np.mean(err ** 2)
    )

    # ignore tiny rows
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

    if not os.path.exists(
        INPUT_FILE
    ):
        print(
            f"Missing file: "
            f"{INPUT_FILE}"
        )
        return

    df = pd.read_csv(
        INPUT_FILE
    )

    needed = [
        "prompt_tokens",
        "output_tokens",
        "batch_size",
        "num_gpus",
        "arrival_rate",
        "sim_latency"
    ]

    for c in needed:

        if c not in df.columns:
            print(
                f"Missing column: {c}"
            )
            return

    print(
        "\nFitting Normalized CNLS..."
    )

    # better initial guess
    x0 = np.array([
        0.50,   # alpha
        1.00,   # beta
        0.05,   # gamma
        0.30    # delta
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
        max_nfev=10000,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10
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
        "\n===== NORMALIZED CNLS FITTED ====="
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
        PARAM_FILE,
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
        PRED_FILE,
        index=False
    )

    print(
        f"\nSaved -> {PARAM_FILE}"
    )

    print(
        f"Saved -> {PRED_FILE}"
    )


if __name__ == "__main__":
    main()