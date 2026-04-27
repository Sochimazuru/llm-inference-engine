# simulator/perf/final_holdout_validation.py
# COMPATIBILITY PATCH FOR ENGINEERED FEATURE MODELS

import math
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


# -----------------------------------
# config
# -----------------------------------
DATA_FILE = "results/large_validation_dataset.csv"
MODEL_FILE = "models/gbt_log_with_queue.pkl"

EPS = 1e-6


# -----------------------------------
# metrics
# -----------------------------------
def safe_mape(y, p):
    vals = []

    for a, b in zip(y, p):
        if a > 1e-9:
            vals.append(
                abs((a - b) / a)
            )

    if not vals:
        return 0.0

    return 100.0 * sum(vals) / len(vals)


def robust_mape(y, p, threshold=0.1):
    vals = []

    for a, b in zip(y, p):
        if a > threshold:
            vals.append(
                abs((a - b) / a)
            )

    if not vals:
        return 0.0

    return 100.0 * sum(vals) / len(vals)


# -----------------------------------
# engineered features
# -----------------------------------
def add_features(df):
    df = df.copy()

    df["total_tokens"] = (
        df["prompt_tokens"] +
        df["output_tokens"]
    )

    df["tokens_per_gpu"] = (
        df["total_tokens"] /
        df["num_gpus"]
    )

    df["load_per_gpu"] = (
        df["arrival_rate"] /
        df["num_gpus"]
    )

    df["queue_per_batch"] = (
        df["queue_depth"] /
        df["batch_size"]
    )

    df["gpu_batch_capacity"] = (
        df["num_gpus"] *
        df["batch_size"]
    )

    df["output_per_batch"] = (
        df["output_tokens"] /
        df["batch_size"]
    )

    return df


# -----------------------------------
# main
# -----------------------------------
def main():
    print("Loading model...")
    model = joblib.load(MODEL_FILE)

    print("Loading dataset...")
    df = pd.read_csv(DATA_FILE)

    # same cleaning as training
    df = df[
        (df["sim_latency"] > 0.05) &
        (df["sim_latency"] < 1000)
    ].copy()

    df = add_features(df)

    # exact feature order
    FEATURES = [
        "prompt_tokens",
        "output_tokens",
        "queue_depth",
        "batch_size",
        "num_gpus",
        "arrival_rate",
        "total_tokens",
        "tokens_per_gpu",
        "load_per_gpu",
        "queue_per_batch",
        "gpu_batch_capacity",
        "output_per_batch"
    ]

    X = df[FEATURES]
    y = df["sim_latency"].values

    # same split seed as training
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42
    )

    print("Running hold-out validation...")

    pred_log = model.predict(X_test)
    pred = np.exp(pred_log) - EPS
    pred = np.maximum(pred, 0.0)

    mae = mean_absolute_error(y_test, pred)
    rmse = math.sqrt(mean_squared_error(y_test, pred))
    mape = safe_mape(y_test, pred)
    rmape = robust_mape(y_test, pred)

    print("\n===== FINAL HOLD-OUT RESULTS =====")
    print(f"Rows Tested : {len(y_test)}")
    print(f"MAE        : {mae:.4f}")
    print(f"RMSE       : {rmse:.4f}")
    print(f"MAPE       : {mape:.2f}%")
    print(f"RobustMAPE : {rmape:.2f}%")

    out = pd.DataFrame({
        "actual_latency": y_test,
        "pred_latency": pred,
        "abs_error": np.abs(y_test - pred)
    })

    out.to_csv("results/final_holdout_results.csv", index=False)
    print("\nSaved -> results/final_holdout_results.csv")


if __name__ == "__main__":
    main()