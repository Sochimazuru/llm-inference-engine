import time
import math
import joblib
import pandas as pd
import numpy as np
import simpy

from simulator.engine.server import MultiGPUServer
from simulator.scheduler.fifo import FIFOScheduler
from simulator.workloads.generator import generate_requests


MODEL_PATH = "models/gbt_log_with_queue.pkl"
EPS = 1e-6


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
    seed=42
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
def run_predictor(
    model,
    prompt_tokens,
    output_tokens,
    queue_depth,
    batch_size,
    num_gpus,
    arrival_rate
):

    df = pd.DataFrame([{
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "queue_depth": queue_depth,
        "batch_size": batch_size,
        "num_gpus": num_gpus,
        "arrival_rate": arrival_rate
    }])

    pred_log = model.predict(df)[0]

    pred = math.exp(pred_log) - EPS

    return max(pred, 0.0)


# -----------------------------------
# Main
# -----------------------------------
def main():

    print("Loading model...")
    model = joblib.load(MODEL_PATH)

    # Fixed benchmark scenario
    prompt_tokens = 512
    output_tokens = 256
    queue_depth = 40
    batch_size = 4
    num_gpus = 2
    arrival_rate = 4.0

    # -------------------------
    # Simulator benchmark
    # -------------------------
    print("Running simulator...")

    t0 = time.perf_counter()

    sim_latency = run_simulator(
        prompt_tokens,
        output_tokens,
        queue_depth,
        batch_size,
        num_gpus,
        arrival_rate
    )

    t1 = time.perf_counter()

    sim_time = t1 - t0

    # -------------------------
    # Predictor benchmark
    # -------------------------
    print("Running predictor x1000...")

    t2 = time.perf_counter()

    for _ in range(1000):

        pred_latency = run_predictor(
            model,
            prompt_tokens,
            output_tokens,
            queue_depth,
            batch_size,
            num_gpus,
            arrival_rate
        )

    t3 = time.perf_counter()

    pred_time = (t3 - t2) / 1000.0

    # -------------------------
    # Results
    # -------------------------
    speedup = sim_time / max(pred_time, 1e-9)

    error = abs(
        sim_latency - pred_latency
    )

    print("\n===== BENCHMARK RESULTS =====")
    print(f"Simulator Latency Predicted : {sim_latency:.4f} sec")
    print(f"ML Predictor Latency       : {pred_latency:.4f} sec")
    print(f"Absolute Error             : {error:.4f}")

    print()
    print(f"Simulator Runtime          : {sim_time:.6f} sec")
    print(f"Predictor Runtime          : {pred_time:.8f} sec")

    print()
    print(f"Speedup                    : {speedup:.2f}x faster")


if __name__ == "__main__":
    main()