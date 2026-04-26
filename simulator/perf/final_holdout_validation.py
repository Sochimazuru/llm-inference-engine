import math
import joblib
import random
import pandas as pd
import simpy
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from simulator.engine.server import MultiGPUServer
from simulator.scheduler.fifo import FIFOScheduler
from simulator.workloads.generator import generate_requests


MODEL_PATH = "models/gbt_log_with_queue.pkl"

NUM_TEST = 50
SEED = 123

EPS = 1e-6


# -----------------------------------
# simulator run
# -----------------------------------
def arrive_later(env, cluster, req):

    yield env.timeout(req.arrival_time)

    cluster.add_request(req)


def run_sim(
    prompt_tokens,
    output_tokens,
    queue_depth,
    batch_size,
    num_gpus,
    arrival_rate,
    seed
):

    env = simpy.Environment()

    cluster = MultiGPUServer(
        env=env,
        scheduler_class=FIFOScheduler,
        num_gpus=num_gpus,
        max_batch_size=batch_size,
        routing_policy="least_loaded"
    )

    requests = generate_requests(
        num_requests=queue_depth,
        arrival_rate=arrival_rate,
        seed=seed
    )

    for req in requests:

        req.input_length = prompt_tokens
        req.output_length = output_tokens
        req.remaining_tokens = output_tokens
        req.kv_cache_size = prompt_tokens * 2

    for req in requests:

        env.process(
            arrive_later(
                env,
                cluster,
                req
            )
        )

    env.run()

    stats = cluster.compute_cluster_metrics()

    return stats["avg_latency"]


# -----------------------------------
# sample unseen scenarios
# -----------------------------------
def sample_case():

    return {
        "prompt_tokens":
            random.choice(
                [16,32,64,128,256,512,1024,2048,4096]
            ),

        "output_tokens":
            random.choice(
                [16,32,64,128,256,512,1024]
            ),

        "queue_depth":
            random.choice(
                [10,20,40,80,120,160,240]
            ),

        "batch_size":
            random.choice(
                [1,2,4,8]
            ),

        "num_gpus":
            random.choice(
                [1,2,4,8]
            ),

        "arrival_rate":
            random.choice(
                [0.5,1,2,4,8,12,16,24]
            )
    }


# -----------------------------------
# robust mape
# -----------------------------------
def robust_mape(
    y_true,
    y_pred,
    threshold=0.1
):

    vals = []

    for a, b in zip(
        y_true,
        y_pred
    ):

        if a >= threshold:

            vals.append(
                abs(a-b)/a
            )

    if not vals:
        return 0.0

    return (
        sum(vals) /
        len(vals) * 100
    )


# -----------------------------------
# main
# -----------------------------------
def main():

    print(
        "Loading model..."
    )

    model = joblib.load(
        MODEL_PATH
    )

    random.seed(SEED)

    y_true = []
    y_pred = []

    rows = []

    print(
        "Running hold-out validation..."
    )

    for i in range(NUM_TEST):

        cfg = sample_case()

        true_lat = run_sim(
            **cfg,
            seed=SEED+i
        )

        df = pd.DataFrame(
            [cfg]
        )

        pred_log = model.predict(df)[0]

        pred_lat = (
            math.exp(pred_log)
            - EPS
        )

        y_true.append(
            true_lat
        )

        y_pred.append(
            pred_lat
        )

        rows.append({
            **cfg,
            "true_latency":
                true_lat,
            "pred_latency":
                pred_lat
        })

        print(
            f"Test {i+1}/{NUM_TEST}"
        )

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    rmse = math.sqrt(mse)

    mape = sum(
        abs(a-b)/max(a,EPS)
        for a,b in zip(
            y_true,
            y_pred
        )
    ) / len(y_true) * 100

    rmape = robust_mape(
        y_true,
        y_pred
    )

    print(
        "\n===== FINAL HOLD-OUT RESULTS ====="
    )

    print(
        f"MAE        : {mae:.4f}"
    )

    print(
        f"RMSE       : {rmse:.4f}"
    )

    print(
        f"MAPE       : {mape:.2f}%"
    )

    print(
        f"RobustMAPE : {rmape:.2f}%"
    )

    out = pd.DataFrame(
        rows
    )

    out.to_csv(
        "results/final_holdout_results.csv",
        index=False
    )

    print(
        "\nSaved -> results/final_holdout_results.csv"
    )


if __name__ == "__main__":
    main()