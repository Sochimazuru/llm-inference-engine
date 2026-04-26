import os
import math
import random
import pandas as pd

from scipy.stats import qmc

from simulator.engine.server import LLMServer


OUT_FILE = "results/lhs_dataset.csv"
N_SAMPLES = 500
SEED = 42


# -----------------------------------
# Search space
# -----------------------------------

PROMPT_MIN = 16
PROMPT_MAX = 4096

OUTPUT_MIN = 16
OUTPUT_MAX = 1024

QUEUE_MIN = 0
QUEUE_MAX = 240

BATCH_CHOICES = [1, 2, 4, 8]
GPU_CHOICES = [1, 2, 4, 8]

ARRIVAL_MIN = 0.5
ARRIVAL_MAX = 24.0


# -----------------------------------
# Helpers
# -----------------------------------

def round_pow2(v, low, high):
    vals = []
    x = low

    while x <= high:
        vals.append(x)
        x *= 2

    return min(vals, key=lambda z: abs(z - v))


def nearest_choice(v, choices):
    return min(choices, key=lambda z: abs(z - v))


def scale_linear(x, low, high):
    return low + x * (high - low)


def scale_log2(x, low, high):
    log_low = math.log2(low)
    log_high = math.log2(high)

    val = 2 ** (log_low + x * (log_high - log_low))
    return val


# -----------------------------------
# Main
# -----------------------------------

def main():

    random.seed(SEED)

    print("Generating LHS dataset...")

    sampler = qmc.LatinHypercube(d=6, seed=SEED)
    samples = sampler.random(n=N_SAMPLES)

    rows = []

    for i, row in enumerate(samples, start=1):

        # Continuous sample in [0,1]
        s1, s2, s3, s4, s5, s6 = row

        prompt = round_pow2(
            scale_log2(s1, PROMPT_MIN, PROMPT_MAX),
            PROMPT_MIN,
            PROMPT_MAX
        )

        output = round_pow2(
            scale_log2(s2, OUTPUT_MIN, OUTPUT_MAX),
            OUTPUT_MIN,
            OUTPUT_MAX
        )

        queue_depth = int(
            round(scale_linear(s3, QUEUE_MIN, QUEUE_MAX))
        )

        batch_size = nearest_choice(
            scale_linear(s4, 1, 8),
            BATCH_CHOICES
        )

        num_gpus = nearest_choice(
            scale_linear(s5, 1, 8),
            GPU_CHOICES
        )

        arrival_rate = round(
            scale_linear(s6, ARRIVAL_MIN, ARRIVAL_MAX),
            2
        )

        print(
            f"Run {i}/{N_SAMPLES} | "
            f"P={prompt} O={output} "
            f"Q={queue_depth} "
            f"B={batch_size} "
            f"G={num_gpus} "
            f"A={arrival_rate}"
        )

        # --------------------------------
        # Run simulator
        # --------------------------------

        server = LLMServer(
            num_gpus=num_gpus,
            batch_size=batch_size
        )

        result = server.run_workload(
            prompt_tokens=prompt,
            output_tokens=output,
            queue_depth=queue_depth,
            arrival_rate=arrival_rate
        )

        rows.append({

            "scenario_id": i,

            "prompt_tokens": prompt,
            "output_tokens": output,
            "queue_depth": queue_depth,
            "batch_size": batch_size,
            "num_gpus": num_gpus,
            "arrival_rate": arrival_rate,

            "sim_ttft": result["avg_ttft"],
            "sim_latency": result["avg_latency"],
            "sim_throughput": result["throughput"]

        })

    df = pd.DataFrame(rows)

    os.makedirs("results", exist_ok=True)

    df.to_csv(OUT_FILE, index=False)

    print(f"\nSaved -> {OUT_FILE}")
    print(f"Rows: {len(df)}")


if __name__ == "__main__":
    main()