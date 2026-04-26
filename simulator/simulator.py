# simulator/simulator.py

import simpy
import csv
import os

from simulator.engine.server import (
    MultiGPUServer
)

from simulator.scheduler.fifo import (
    FIFOScheduler
)

from simulator.scheduler.sjf import (
    SJFScheduler
)

from simulator.scheduler.srtf_scheduler import (
    SRTFScheduler
)

from simulator.metrics.plotter import *

from simulator.workloads.generator import (
    generate_requests
)


# -----------------------------------
# request arrival process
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


# one experiment
def run_single_experiment(
    scheduler_class,
    scheduler_name,
    memory_mode,
    gpu_count,
    arrival_rate,
    gpu_kv,
    cpu_kv,
    num_requests=30,
    routing_policy="least_loaded"
):

    env = simpy.Environment()

    cluster = MultiGPUServer(
        env=env,
        scheduler_class=scheduler_class,
        num_gpus=gpu_count,
        max_batch_size=4,
        routing_policy=routing_policy,
        max_kv_cache=gpu_kv,
        cpu_kv_cache=cpu_kv,
        batching_window=0.02,
        memory_mode=memory_mode,
        prefetch_penalty=0.01
    )

    requests = generate_requests(
        num_requests=num_requests,
        arrival_rate=arrival_rate,
        seed=42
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

    return {
        "scheduler":
            scheduler_name,

        "memory_mode":
            memory_mode,

        "gpus":
            gpu_count,

        "load_lambda":
            arrival_rate,

        "gpu_kv":
            gpu_kv,

        "cpu_kv":
            cpu_kv,

        "completed":
            stats["completed"],

        "avg_latency":
            stats["avg_latency"],

        "p95_latency":
            stats["p95_latency"],

        "p99_latency":
            stats["p99_latency"],

        "throughput":
            stats["throughput"],

        "gpu_utilization":
            stats["gpu_utilization"],

        "oom_events":
            stats["oom_events"],

        "spill_events":
            stats.get(
                "spill_events",
                0
            ),

        "avoided_oom":
            stats.get(
                "avoided_oom",
                0
            )
    }


# research sweep (lean version)
def run_research_study():

    schedulers = [
        (FIFOScheduler, "FIFO"),
        (SJFScheduler, "SJF"),
        (SRTFScheduler, "SRTF")
    ]

    memory_modes = [
        "paged",
        "multitier"
    ]

    gpu_counts = [1, 2, 4]

    loads = [
        2.0,
        4.0
    ]

    gpu_memories = [
        500,
        1000
    ]

    cpu_memories = [
        8000
    ]

    rows = []

    total_runs = (
        len(schedulers) *
        len(memory_modes) *
        len(gpu_counts) *
        len(loads) *
        len(gpu_memories)
    )

    run_id = 0

    for scheduler_class, scheduler_name in schedulers:

        for memory_mode in memory_modes:

            for gpu_kv in gpu_memories:

                for cpu_kv in cpu_memories:

                    for load in loads:

                        for gpu_count in gpu_counts:

                            run_id += 1

                            print(
                                f"\n[{run_id}/{total_runs}] "
                                f"{scheduler_name} | "
                                f"{memory_mode} | "
                                f"GPUs={gpu_count} | "
                                f"λ={load} | "
                                f"KV={gpu_kv}"
                            )

                            row = run_single_experiment(
                                scheduler_class=scheduler_class,
                                scheduler_name=scheduler_name,
                                memory_mode=memory_mode,
                                gpu_count=gpu_count,
                                arrival_rate=load,
                                gpu_kv=gpu_kv,
                                cpu_kv=cpu_kv,
                                num_requests=30
                            )

                            rows.append(row)

                            print(
                                f"Done={row['completed']} | "
                                f"Lat={row['avg_latency']:.3f}s | "
                                f"P95={row['p95_latency']:.3f}s | "
                                f"Req/s={row['throughput']:.3f} | "
                                f"OOM={row['oom_events']} | "
                                f"Spill={row['spill_events']}"
                            )

    save_csv(rows)

    make_summary_plots(rows)


# save csv
def save_csv(rows):

    os.makedirs(
        "results",
        exist_ok=True
    )

    path = (
        "results/"
        "research_results.csv"
    )

    with open(
        path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print(
        f"\nSaved CSV -> {path}"
    )


# summary plots
def make_summary_plots(rows):

    for scheduler in [
        "FIFO",
        "SJF",
        "SRTF"
    ]:

        filtered = [
            r for r in rows
            if r["scheduler"] == scheduler
            and r["gpu_kv"] == 500
            and r["load_lambda"] == 4.0
        ]

        if not filtered:
            continue

        gpu_counts = [1, 2, 4]

        paged = sorted(
            [
                r for r in filtered
                if r["memory_mode"] == "paged"
            ],
            key=lambda x:
            x["gpus"]
        )

        multi = sorted(
            [
                r for r in filtered
                if r["memory_mode"] == "multitier"
            ],
            key=lambda x:
            x["gpus"]
        )

        if len(paged) != 3 or len(multi) != 3:
            continue

        plot_compare(
            gpu_counts,
            [x["avg_latency"] for x in paged],
            [x["avg_latency"] for x in multi],
            [x["avg_latency"] for x in paged],
            "Latency (sec)",
            f"{scheduler} Memory Latency",
            f"{scheduler.lower()}_latency_compare.png",
            xlabel="GPUs"
        )

        plot_compare(
            gpu_counts,
            [x["throughput"] for x in paged],
            [x["throughput"] for x in multi],
            [x["throughput"] for x in paged],
            "Req/s",
            f"{scheduler} Memory Throughput",
            f"{scheduler.lower()}_tp_compare.png",
            xlabel="GPUs"
        )

        plot_compare(
            gpu_counts,
            [x["oom_events"] for x in paged],
            [x["oom_events"] for x in multi],
            [x["oom_events"] for x in paged],
            "OOM Events",
            f"{scheduler} Memory OOM",
            f"{scheduler.lower()}_oom_compare.png",
            xlabel="GPUs"
        )

    print(
        "\nPlots generated."
    )


# main
if __name__ == "__main__":

    run_research_study()

    print(
        "\nLean research benchmark completed."
    )