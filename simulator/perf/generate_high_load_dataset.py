# simulator/perf/generate_high_load_dataset.py

"""
Phase 1B.1B High-Load Scenario Expansion

Purpose
-------
Generate congestion-heavy simulator scenarios so queue effects
become visible for CNLS fitting.

Outputs
-------
results/high_load_dataset.csv

Focus
-----
- high arrival rates
- deep queues
- low GPU counts
- medium/large outputs
"""

import os
import csv
import random
import simpy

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
    "high_load_dataset.csv"
)

NUM_SAMPLES = 50
SEED = 77


# -----------------------------------
# delayed arrivals
# -----------------------------------
def arrive_later(
    env,
    cluster,
    req
):

    yield env.timeout(
        req.arrival_time
    )

    cluster.add_request(
        req
    )


# -----------------------------------
# run one scenario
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

    return (
        cluster.compute_cluster_metrics()
    )


# -----------------------------------
# stress sampling
# -----------------------------------
def sample_cfg():

    prompt_choices = [
        128, 256, 512,
        1024, 2048
    ]

    output_choices = [
        256, 512, 1024
    ]

    queue_choices = [
        80, 120, 160, 240
    ]

    batch_choices = [
        1, 2, 4
    ]

    gpu_choices = [
        1, 2
    ]

    arrival_choices = [
        8.0, 12.0,
        16.0, 24.0
    ]

    return {
        "prompt_tokens":
            random.choice(
                prompt_choices
            ),

        "output_tokens":
            random.choice(
                output_choices
            ),

        "queue_depth":
            random.choice(
                queue_choices
            ),

        "batch_size":
            random.choice(
                batch_choices
            ),

        "num_gpus":
            random.choice(
                gpu_choices
            ),

        "arrival_rate":
            random.choice(
                arrival_choices
            )
    }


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
        "\nGenerating high-load dataset..."
    )

    for i in range(
        NUM_SAMPLES
    ):

        cfg = sample_cfg()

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

            rows.append(
                row
            )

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