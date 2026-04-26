import os
import math
import joblib
import argparse
import numpy as np


MODEL_WITH_QUEUE = (
    "models/gbt_log_with_queue.pkl"
)

MODEL_NO_QUEUE = (
    "models/gbt_log_no_queue.pkl"
)

EPS = 1e-6


# -----------------------------------
# helpers
# -----------------------------------
def load_model(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing model: {path}"
        )

    return joblib.load(path)


def predict_latency(
    model,
    features
):

    x = np.array(
        [features],
        dtype=float
    )

    pred_log = model.predict(x)[0]

    pred = math.exp(
        pred_log
    ) - EPS

    return max(
        pred,
        0.0
    )


def estimate_ttft(
    latency,
    prompt_tokens,
    output_tokens
):
    total = (
        prompt_tokens +
        output_tokens
    )

    if total <= 0:
        return latency * 0.5

    ratio = (
        prompt_tokens /
        total
    )

    # prefill share
    return latency * max(
        0.15,
        min(0.85, ratio)
    )


def estimate_throughput(
    batch_size,
    latency
):

    if latency <= 0:
        return 0.0

    return batch_size / latency


# -----------------------------------
# main
# -----------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        type=int,
        required=True
    )

    parser.add_argument(
        "--output",
        type=int,
        required=True
    )

    parser.add_argument(
        "--batch",
        type=int,
        required=True
    )

    parser.add_argument(
        "--gpu",
        type=int,
        required=True
    )

    parser.add_argument(
        "--arrival",
        type=float,
        required=True
    )

    parser.add_argument(
        "--queue",
        type=int,
        default=None
    )

    args = parser.parse_args()

    # -------------------------
    # choose model
    # -------------------------
    if args.queue is not None:

        model = load_model(
            MODEL_WITH_QUEUE
        )

        feats = [

            args.prompt,
            args.output,
            args.queue,
            args.batch,
            args.gpu,
            args.arrival
        ]

        mode = (
            "WITH QUEUE"
        )

    else:

        model = load_model(
            MODEL_NO_QUEUE
        )

        feats = [

            args.prompt,
            args.output,
            args.batch,
            args.gpu,
            args.arrival
        ]

        mode = (
            "NO QUEUE"
        )

    latency = predict_latency(
        model,
        feats
    )

    ttft = estimate_ttft(
        latency,
        args.prompt,
        args.output
    )

    throughput = estimate_throughput(
        args.batch,
        latency
    )

    util = min(
        100.0,
        (args.arrival /
         max(
             throughput,
             1e-6
         )) * 100.0
    )

    # -------------------------
    # output
    # -------------------------
    print(
        "\n===== LLM SERVING PREDICTOR ====="
    )

    print(
        f"Mode        : {mode}"
    )

    print(
        f"Latency     : {latency:.4f} sec"
    )

    print(
        f"TTFT        : {ttft:.4f} sec"
    )

    print(
        f"Throughput  : {throughput:.4f} req/s"
    )

    print(
        f"Utilization : {util:.2f}%"
    )

    if util > 90:
        print(
            "Warning     : Near saturation"
        )


if __name__ == "__main__":
    main()