import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor


DATA_FILE = "results/large_validation_dataset.csv"
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "gbt_latency.pkl")


def safe_mape(y_true, y_pred):
    vals = []

    for a, b in zip(y_true, y_pred):
        if abs(a) > 1e-9:
            vals.append(abs((a - b) / a))

    return 100.0 * sum(vals) / len(vals)


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATA_FILE)

    features = [
        "prompt_tokens",
        "output_tokens",
        "queue_depth",
        "batch_size",
        "num_gpus",
        "arrival_rate"
    ]

    target = "sim_latency"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42
    )

    print("Training Gradient Boosted Tree...")

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    mape = safe_mape(y_test.values, pred)

    print("\n===== TEST RESULTS =====")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAPE : {mape:.2f}%")

    print("\nFeature Importance:")

    for f, imp in zip(features, model.feature_importances_):
        print(f"{f:15s} {imp:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    print(f"\nSaved model -> {MODEL_FILE}")


if __name__ == "__main__":
    main()