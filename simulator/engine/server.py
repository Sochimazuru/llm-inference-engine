# simulator/engine/server.py

from simulator.engine.llm_engine import (
    LLMSystem
)

from simulator.metrics.metrics import (
    MetricsCollector
)


class MultiGPUServer:
    """

    Multi-GPU cluster simulator.

    Each GPU owns:
    - independent queue
    - independent scheduler
    - independent memory
    - independent metrics

    Routing:
    - round_robin
    - least_queue
    - least_memory
    - least_loaded
    """

    def __init__(
        self,
        env,
        scheduler_class,
        num_gpus=2,
        max_batch_size=4,
        routing_policy="least_queue",
        prefill_speed=500,
        decode_speed=50,
        max_kv_cache=4000,
        batching_window=0.02,
        memory_mode="paged",
        cpu_kv_cache=16000,
        prefetch_penalty=0.002
    ):
        self.env = env
        self.scheduler_class = scheduler_class

        self.num_gpus = num_gpus
        self.routing_policy = routing_policy

        self.max_batch_size = max_batch_size
        self.prefill_speed = prefill_speed
        self.decode_speed = decode_speed

        self.max_kv_cache = max_kv_cache
        self.batching_window = batching_window

        self.memory_mode = memory_mode
        self.cpu_kv_cache = cpu_kv_cache
        self.prefetch_penalty = prefetch_penalty

        self.round_robin_index = 0

        self.gpus = []

        # --------------------------------
        # Build GPU engines
        # --------------------------------
        for gpu_id in range(num_gpus):

            metrics = MetricsCollector()

            gpu = LLMSystem(
                env=env,
                scheduler=scheduler_class(),
                metrics=metrics,

                max_batch_size=max_batch_size,
                prefill_speed=prefill_speed,
                decode_speed=decode_speed,

                max_kv_cache=max_kv_cache,
                batching_window=batching_window,

                memory_mode=memory_mode,
                cpu_kv_cache=cpu_kv_cache,
                prefetch_penalty=prefetch_penalty
            )

            gpu.gpu_id = gpu_id
            gpu.local_metrics = metrics

            self.gpus.append(gpu)

    # --------------------------------
    # Load helpers
    # --------------------------------
    def queue_load(self, gpu):
        return len(gpu.queue)

    def active_load(self, gpu):
        return len(gpu.active_batch)

    def total_load(self, gpu):
        return (
            len(gpu.queue) +
            len(gpu.active_batch)
        )

    def memory_load(self, gpu):

        if gpu.memory_mode == "multitier":
            return gpu.memory.gpu_used_pages

        return gpu.memory.used_pages

    # --------------------------------
    # Routing
    # --------------------------------
    def route_round_robin(self):

        gpu = self.gpus[
            self.round_robin_index
        ]

        self.round_robin_index = (
            self.round_robin_index + 1
        ) % self.num_gpus

        return gpu

    def route_least_queue(self):
        return min(
            self.gpus,
            key=lambda g:
            self.queue_load(g)
        )

    def route_least_memory(self):
        return min(
            self.gpus,
            key=lambda g:
            self.memory_load(g)
        )

    def route_least_loaded(self):
        return min(
            self.gpus,
            key=lambda g:
            self.total_load(g)
        )

    def select_gpu(self):

        if self.routing_policy == "round_robin":
            return self.route_round_robin()

        if self.routing_policy == "least_memory":
            return self.route_least_memory()

        if self.routing_policy == "least_loaded":
            return self.route_least_loaded()

        return self.route_least_queue()

    # --------------------------------
    # Request entry
    # --------------------------------
    def add_request(self, request):

        target_gpu = self.select_gpu()

        # silent mode for speed
        target_gpu.add_request(request)

    # --------------------------------
    # Cluster metrics
    # --------------------------------
    def compute_cluster_metrics(self):

        gpu_results = []

        for gpu in self.gpus:

            stats = gpu.local_metrics.compute()

            if stats:
                gpu_results.append(stats)

        if not gpu_results:
            return {}

        total_completed = 0
        total_tp = 0.0
        total_token_tp = 0.0
        total_tokens = 0

        latency_sum = 0.0
        ttft_sum = 0.0
        util_sum = 0.0

        peak_gpu_mem = 0
        peak_cpu_mem = 0

        oom_sum = 0
        frag_sum = 0.0

        spill_sum = 0
        saved_sum = 0
        prefetch_sum = 0

        p95_max = 0.0
        p99_max = 0.0

        for stats in gpu_results:

            total_completed += stats["completed"]
            total_tp += stats["throughput"]
            total_token_tp += stats["token_throughput"]
            total_tokens += stats["generated_tokens"]

            latency_sum += stats["avg_latency"]
            ttft_sum += stats["avg_ttft"]
            util_sum += stats["gpu_utilization"]

            peak_gpu_mem += stats["peak_kv_cache"]
            peak_cpu_mem += stats.get(
                "cpu_peak_kv_cache",
                0
            )

            oom_sum += stats["oom_events"]
            frag_sum += stats["fragmentation"]

            spill_sum += stats.get(
                "spill_events",
                0
            )

            saved_sum += stats.get(
                "avoided_oom",
                0
            )

            prefetch_sum += stats.get(
                "prefetch_events",
                0
            )

            p95_max = max(
                p95_max,
                stats["p95_latency"]
            )

            p99_max = max(
                p99_max,
                stats["p99_latency"]
            )

        n = len(gpu_results)

        return {
            "num_gpus": self.num_gpus,
            "completed": total_completed,

            "avg_latency": latency_sum / n,
            "avg_ttft": ttft_sum / n,

            "throughput": total_tp,
            "token_throughput": total_token_tp,

            "gpu_utilization": util_sum / n,

            "peak_kv_cache": peak_gpu_mem,
            "cpu_peak_kv_cache": peak_cpu_mem,

            "oom_events": oom_sum,
            "fragmentation": frag_sum / n,

            "generated_tokens": total_tokens,

            "spill_events": spill_sum,
            "avoided_oom": saved_sum,
            "prefetch_events": prefetch_sum,

            "p95_latency": p95_max,
            "p99_latency": p99_max
        }

    # --------------------------------
    # Optional summary printer
    # --------------------------------
    def print_cluster_metrics(self):

        stats = self.compute_cluster_metrics()

        if not stats:
            print("No cluster stats.")
            return

        print("\nCluster Metrics")
        print(f"GPUs: {stats['num_gpus']}")
        print(f"Completed: {stats['completed']}")
        print(f"Latency: {stats['avg_latency']:.3f}")
        print(f"Throughput: {stats['throughput']:.3f}")
        print(f"GPU Util: {stats['gpu_utilization']:.3f}")
        print(f"OOM: {stats['oom_events']}")
        print(f"Spills: {stats['spill_events']}")