# simulator/perf/auto_calibrate.py

"""
Auto Calibration Engine

Purpose:
Fit predictor coefficients from simulator validation data.

Usage:
python -m simulator.perf.auto_calibrate

Reads:
results/predictor_validation.csv

Writes:
results/calibration_results.txt

Then copy fitted values into cost_model.py:
self.reg_a
self.reg_b
self.queue_scale
self.decode_scale
"""

import os
import math
import pandas as pd
import numpy as np


INPUT_FILE = "results/predictor_validation.csv"
OUT_FILE = "results/calibration_results.txt"


def safe_mape(y, p):
    vals = []

    for a, b in zip(y, p):
        if abs(a) > 1e-9:
            vals.append(
                abs((a - b) / a)
            )

    if not vals:
        return 0.0

    return 100.0 * sum(vals) / len(vals)


def metrics(y, p):
    err = y - p

    mae = np.mean(np.abs(err))
    rmse = math.sqrt(np.mean(err ** 2))
    mape = safe_mape(y, p)

    return mae, rmse, mape


def main():

    if not os.path.exists(INPUT_FILE):
        print(
            f"Missing file: {INPUT_FILE}"
        )
        return

    df = pd.read_csv(INPUT_FILE)

    required = [
        "sim_latency",
        "pred_latency",
        "queue_sec",
        "decode_sec",
        "prefill_sec"
    ]

    for c in required:
        if c not in df.columns:
            print(
                f"Missing column: {c}"
            )
            return

    # --------------------------------
    # Regression model:
    # sim = a*pred + b*q + c*d + e*p + k
    # --------------------------------
    X = np.column_stack([
        df["pred_latency"].values,
        df["queue_sec"].values,
        df["decode_sec"].values,
        df["prefill_sec"].values,
        np.ones(len(df))
    ])

    y = df["sim_latency"].values

    coeffs, _, _, _ = np.linalg.lstsq(
        X,
        y,
        rcond=None
    )

    a = coeffs[0]
    b = coeffs[1]
    c = coeffs[2]
    d = coeffs[3]
    k = coeffs[4]

    pred2 = X @ coeffs

    mae, rmse, mape = metrics(
        y,
        pred2
    )

    lines = []

    lines.append(
        "===== AUTO CALIBRATION ====="
    )
    lines.append("")
    lines.append(
        f"a_pred = {a:.6f}"
    )
    lines.append(
        f"b_queue = {b:.6f}"
    )
    lines.append(
        f"c_decode = {c:.6f}"
    )
    lines.append(
        f"d_prefill = {d:.6f}"
    )
    lines.append(
        f"bias = {k:.6f}"
    )

    lines.append("")
    lines.append(
        "POST-CALIBRATION ERROR"
    )
    lines.append(
        f"MAE  = {mae:.4f}"
    )
    lines.append(
        f"RMSE = {rmse:.4f}"
    )
    lines.append(
        f"MAPE = {mape:.2f}%"
    )

    os.makedirs(
        "results",
        exist_ok=True
    )

    with open(
        OUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "\n".join(lines)
        )

    print(
        "\n".join(lines)
    )

    print(
        f"\nSaved -> {OUT_FILE}"
    )


if __name__ == "__main__":
    main()