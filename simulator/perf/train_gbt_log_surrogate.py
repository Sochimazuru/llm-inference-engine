# simulator/perf/train_gbt_log_surrogate.py

import os
import math
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


# -----------------------------------
# paths
# -----------------------------------
DATA_FILE = "results/large_validation_dataset.csv"
MODEL_DIR = "models"

MODEL_A = os.path.join(
    MODEL_DIR,
    "gbt_log_with_queue.pkl"
)

MODEL_B = os.path.join(
    MODEL_DIR,
    "gbt_log_no_queue.pkl"
)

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


def evaluate(name, y_true, pred):
    mae = mean_absolute_error(
        y_true,
        pred
    )

    rmse = math.sqrt(
        mean_squared_error(
            y_true,
            pred
        )
    )

    mape = safe_mape(
        y_true,
        pred
    )

    rmape = robust_mape(
        y_true,
        pred
    )

    print(f"\n===== {name} =====")
    print(f"MAE         : {mae:.4f}")
    print(f"RMSE        : {rmse:.4f}")
    print(f"MAPE        : {mape:.2f}%")
    print(f"RobustMAPE  : {rmape:.2f}%")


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
# train helper
# -----------------------------------
def train_model(df, features):
    X = df[features]
    y = df["sim_latency"].values
    y_log = np.log(y + EPS)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_log,
        test_size=0.25,
        random_state=42
    )

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred_log = model.predict(X_test)
    pred = np.exp(pred_log) - EPS
    true_vals = np.exp(y_test) - EPS
    pred = np.maximum(pred, 0.0)

    return model, true_vals, pred


# -----------------------------------
# main
# -----------------------------------
def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_FILE)

    print(f"Rows before cleaning: {len(df)}")

    # -----------------------------------
    # CLEAN LABELS
    # -----------------------------------
    df = df[
        (df["sim_latency"] > 0.05) &
        (df["sim_latency"] < 1000)
    ].copy()

    print(f"Rows after cleaning : {len(df)}")
    print("\nCleaned latency stats:")
    print(df["sim_latency"].describe())

    # -----------------------------------
    # FEATURES
    # -----------------------------------
    df = add_features(df)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # -----------------------------------
    # MODEL A WITH QUEUE
    # -----------------------------------
    features_a = [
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

    model_a, y_a, p_a = train_model(df, features_a)
    evaluate("MODEL A (WITH QUEUE)", y_a, p_a)

    print("\nFeature Importance:")
    for f, v in zip(features_a, model_a.feature_importances_):
        print(f"{f:20s} {v:.4f}")

    joblib.dump(model_a, MODEL_A)

    # -----------------------------------
    # MODEL B NO QUEUE
    # -----------------------------------
    features_b = [
        "prompt_tokens",
        "output_tokens",
        "batch_size",
        "num_gpus",
        "arrival_rate",
        "total_tokens",
        "tokens_per_gpu",
        "load_per_gpu",
        "gpu_batch_capacity",
        "output_per_batch"
    ]

    model_b, y_b, p_b = train_model(df, features_b)
    evaluate("MODEL B (NO QUEUE)", y_b, p_b)

    print("\nFeature Importance:")
    for f, v in zip(features_b, model_b.feature_importances_):
        print(f"{f:20s} {v:.4f}")

    joblib.dump(model_b, MODEL_B)

    print("\nSaved models:")
    print(MODEL_A)
    print(MODEL_B)


if __name__ == "__main__":
    main()