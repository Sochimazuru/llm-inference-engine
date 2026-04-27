# simulator/perf/generate_large_dataset.py

"""
Phase Final Retrain Dataset Generator

Purpose
-------
Generate 1500 balanced simulator samples using
Latin Hypercube Sampling for surrogate modeling.

Outputs
-------
results/large_validation_dataset.csv

Usage
-----
python -m simulator.perf.generate_large_dataset
"""

import os
import csv
import simpy
import random

from scipy.stats import qmc

from simulator.engine.server import (
    MultiGPUServer
)

from simulator.scheduler.fifo import (
    FIFOScheduler
)

from simulator.workloads.generator import (
    generate_requests
)


OUT_FILE = (
    "results/"
    "large_validation_dataset.csv"
)

NUM_SAMPLES = 1500
SEED = 42


# -----------------------------------
# request arrival helper
# -----------------------------------
def arrive_later(
    env,
    cluster,
    req
):
    yield env.timeout(
        req.arrival_time
    )

    cluster.add_request(req)


# -----------------------------------
# one simulator run
# -----------------------------------
def run_scenario(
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

        req.input_length = (
            prompt_tokens
        )

        req.output_length = (
            output_tokens
        )

        req.remaining_tokens = (
            output_tokens
        )

        req.kv_cache_size = (
            prompt_tokens * 2
        )

    for req in requests:

        env.process(
            arrive_later(
                env,
                cluster,
                req
            )
        )

    env.run()

    stats = (
        cluster.compute_cluster_metrics()
    )

    return stats


# -----------------------------------
# LHS config builder
# -----------------------------------
def build_lhs_configs(n):

    sampler = qmc.LatinHypercube(
        d=6,
        seed=SEED
    )

    samples = sampler.random(n=n)

    prompt_choices = [
        16, 32, 64, 128,
        256, 512, 1024,
        2048, 4096
    ]

    output_choices = [
        16, 32, 64, 128,
        256, 512, 1024,
        2048
    ]

    queue_choices = [
        5, 10, 20, 40,
        80, 160, 240
    ]

    batch_choices = [
        1, 2, 4, 8
    ]

    gpu_choices = [
        1, 2, 4, 8
    ]

    arrival_choices = [
        0.5, 1.0, 2.0, 4.0,
        8.0, 12.0, 16.0, 24.0
    ]

    def pick(v, arr):

        idx = min(
            int(v * len(arr)),
            len(arr) - 1
        )

        return arr[idx]

    configs = []

    for row in samples:

        configs.append({

            "prompt_tokens":
                pick(
                    row[0],
                    prompt_choices
                ),

            "output_tokens":
                pick(
                    row[1],
                    output_choices
                ),

            "queue_depth":
                pick(
                    row[2],
                    queue_choices
                ),

            "batch_size":
                pick(
                    row[3],
                    batch_choices
                ),

            "num_gpus":
                pick(
                    row[4],
                    gpu_choices
                ),

            "arrival_rate":
                pick(
                    row[5],
                    arrival_choices
                )
        })

    return configs


# -----------------------------------
# main
# -----------------------------------
def main():

    random.seed(SEED)

    os.makedirs(
        "results",
        exist_ok=True
    )

    rows = []

    print(
        "\nGenerating 1500 LHS simulator samples..."
    )

    configs = build_lhs_configs(
        NUM_SAMPLES
    )

    for i, cfg in enumerate(configs):

        print(
            f"Run {i+1}/{NUM_SAMPLES} | "
            f"P={cfg['prompt_tokens']} "
            f"O={cfg['output_tokens']} "
            f"Q={cfg['queue_depth']} "
            f"B={cfg['batch_size']} "
            f"G={cfg['num_gpus']} "
            f"A={cfg['arrival_rate']}"
        )

        try:

            stats = run_scenario(
                prompt_tokens=cfg[
                    "prompt_tokens"
                ],
                output_tokens=cfg[
                    "output_tokens"
                ],
                queue_depth=cfg[
                    "queue_depth"
                ],
                batch_size=cfg[
                    "batch_size"
                ],
                num_gpus=cfg[
                    "num_gpus"
                ],
                arrival_rate=cfg[
                    "arrival_rate"
                ],
                seed=SEED + i
            )

            row = {

                "scenario_id":
                    i + 1,

                **cfg,

                "sim_ttft":
                    stats[
                        "avg_ttft"
                    ],

                "sim_latency":
                    stats[
                        "avg_latency"
                    ],

                "sim_throughput":
                    stats[
                        "throughput"
                    ]
            }

            rows.append(row)

        except Exception as e:

            print(
                f"Failed run {i+1}: {e}"
            )

    if not rows:

        print(
            "No rows generated."
        )

        return

    cols = list(
        rows[0].keys()
    )

    with open(
        OUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=cols
        )

        writer.writeheader()

        for r in rows:
            writer.writerow(r)

    print(
        f"\nSaved -> {OUT_FILE}"
    )

    print(
        f"Rows: {len(rows)}"
    )


if __name__ == "__main__":
    main()