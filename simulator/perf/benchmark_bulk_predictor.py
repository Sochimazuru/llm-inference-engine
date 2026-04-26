import time
import math
import random
import joblib
import pandas as pd
import simpy

from simulator.engine.server import MultiGPUServer
from simulator.scheduler.fifo import FIFOScheduler
from simulator.workloads.generator import generate_requests


MODEL_PATH = "models/gbt_log_with_queue.pkl"
EPS = 1e-6
NUM_SCENARIOS = 1000
SEED = 42


# -----------------------------------
# Simulator helpers
# -----------------------------------
def arrive_later(env, cluster, req):
    yield env.timeout(req.arrival_time)
    cluster.add_request(req)


def run_simulator(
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
# Predictor helper
# -----------------------------------
def run_predictor(model, cfg):

    df = pd.DataFrame([cfg])

    pred_log = model.predict(df)[0]

    pred = math.exp(pred_log) - EPS

    return max(pred, 0.0)


# -----------------------------------
# Scenario generator
# -----------------------------------
def random_config():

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
                [10,20,40,80]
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
                [0.5,1,2,4,8]
            )
    }


# -----------------------------------
# Main
# -----------------------------------
def main():

    random.seed(SEED)

    print("Loading model...")
    model = joblib.load(MODEL_PATH)

    scenarios = [
        random_config()
        for _ in range(NUM_SCENARIOS)
    ]

    # -------------------------
    # Simulator total runtime
    # -------------------------
    print("Running simulator sweep...")

    t0 = time.perf_counter()

    sim_vals = []

    for i, cfg in enumerate(scenarios):

        sim_vals.append(
            run_simulator(
                cfg["prompt_tokens"],
                cfg["output_tokens"],
                cfg["queue_depth"],
                cfg["batch_size"],
                cfg["num_gpus"],
                cfg["arrival_rate"],
                SEED + i
            )
        )

    t1 = time.perf_counter()

    sim_time = t1 - t0

    # -------------------------
    # Predictor total runtime
    # -------------------------
    print("Running predictor sweep...")

    t2 = time.perf_counter()

    pred_vals = []

    for cfg in scenarios:
        pred_vals.append(
            run_predictor(
                model,
                cfg
            )
        )

    t3 = time.perf_counter()

    pred_time = t3 - t2

    # -------------------------
    # Error
    # -------------------------
    abs_errors = [
        abs(a - b)
        for a, b in zip(sim_vals, pred_vals)
    ]

    mae = sum(abs_errors) / len(abs_errors)

    speedup = sim_time / max(pred_time, 1e-9)

    # -------------------------
    # Output
    # -------------------------
    print("\n===== BULK BENCHMARK =====")
    print(f"Scenarios                 : {NUM_SCENARIOS}")
    print(f"Simulator Total Runtime   : {sim_time:.4f} sec")
    print(f"Predictor Total Runtime   : {pred_time:.4f} sec")
    print(f"Speedup                   : {speedup:.2f}x faster")
    print(f"Average Abs Error         : {mae:.4f} sec")


if __name__ == "__main__":
    main()