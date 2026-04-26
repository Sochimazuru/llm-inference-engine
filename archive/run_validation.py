# simulator/perf/run_validation.py

"""
Standalone validation runner.

Produces predictor_validation.csv
compatible with auto_calibrate.py

Required columns include:
queue_sec
decode_sec
prefill_sec
comm_sec
"""

import os
import csv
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

from archive.validator import (
    PredictorValidator
)

from simulator.perf.predictor import (
    ServingPredictor
)


# -----------------------------------
# helpers
# -----------------------------------
def pick(d, names, default=0.0):

    for name in names:
        if name in d:
            return d[name]

    return default


# -----------------------------------
# arrivals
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
# simulator run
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

    return cluster.compute_cluster_metrics()


# -----------------------------------
# save csv
# -----------------------------------
def save_csv(rows):

    os.makedirs(
        "results",
        exist_ok=True
    )

    path = (
        "results/"
        "predictor_validation.csv"
    )

    fieldnames = [
        "scenario",
        "prompt_tokens",
        "output_tokens",
        "queue_depth",
        "batch_size",
        "num_gpus",

        "sim_ttft",
        "pred_ttft",

        "sim_latency",
        "pred_latency",

        "sim_throughput",
        "pred_throughput",

        "queue_sec",
        "prefill_sec",
        "decode_sec",
        "comm_sec"
    ]

    with open(
        path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print(
        f"\nSaved CSV -> {path}"
    )


# -----------------------------------
# main
# -----------------------------------
def main():

    validator = PredictorValidator()
    predictor = ServingPredictor()

    scenarios = [

        ("small_1gpu", 32, 32, 20, 2, 1),
        ("medium_1gpu", 256, 128, 20, 4, 1),
        ("large_1gpu", 1024, 512, 20, 4, 1),
        ("medium_2gpu", 256, 128, 40, 4, 2),
        ("medium_4gpu", 256, 128, 80, 4, 4),
        ("large_4gpu", 1024, 512, 80, 4, 4),
    ]

    csv_rows = []

    for (
        name,
        prompt,
        output,
        queue,
        batch,
        gpus
    ) in scenarios:

        print(
            f"\nRunning {name}"
        )

        sim_stats = run_scenario(
            prompt_tokens=prompt,
            output_tokens=output,
            queue_depth=queue,
            batch_size=batch,
            num_gpus=gpus,
            arrival_rate=2.0,
            seed=42
        )

        validator.add_result(
            scenario_name=name,
            prompt_tokens=prompt,
            output_tokens=output,
            queue_depth=queue,
            batch_size=batch,
            num_gpus=gpus,
            sim_ttft=sim_stats["avg_ttft"],
            sim_latency=sim_stats["avg_latency"],
            sim_throughput=sim_stats["throughput"]
        )

        pred = predictor.predict_request(
            prompt_tokens=prompt,
            output_tokens=output,
            queue_depth=queue,
            batch_size=batch,
            num_gpus=gpus
        )

        pred_ttft = pick(
            pred,
            [
                "ttft_sec",
                "ttft",
                "pred_ttft"
            ]
        )

        pred_latency = pick(
            pred,
            [
                "latency_sec",
                "total_sec",
                "latency",
                "pred_latency"
            ]
        )

        pred_tp = pick(
            pred,
            [
                "throughput_rps",
                "throughput",
                "pred_throughput"
            ]
        )

        queue_sec = pick(
            pred,
            [
                "queue_sec"
            ]
        )

        prefill_sec = pick(
            pred,
            [
                "prefill_sec"
            ]
        )

        decode_sec = pick(
            pred,
            [
                "decode_sec"
            ]
        )

        comm_sec = pick(
            pred,
            [
                "comm_sec"
            ]
        )

        csv_rows.append({

            "scenario": name,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "queue_depth": queue,
            "batch_size": batch,
            "num_gpus": gpus,

            "sim_ttft":
                sim_stats["avg_ttft"],

            "pred_ttft":
                pred_ttft,

            "sim_latency":
                sim_stats["avg_latency"],

            "pred_latency":
                pred_latency,

            "sim_throughput":
                sim_stats["throughput"],

            "pred_throughput":
                pred_tp,

            "queue_sec":
                queue_sec,

            "prefill_sec":
                prefill_sec,

            "decode_sec":
                decode_sec,

            "comm_sec":
                comm_sec
        })

    validator.print_report()

    print("\nScenario Table")

    for row in validator.table():

        print(
            f"{row['scenario']} | "
            f"SimLat={row['sim_latency']:.3f} | "
            f"PredLat={row['pred_latency']:.3f}"
        )

    save_csv(csv_rows)


if __name__ == "__main__":
    main()