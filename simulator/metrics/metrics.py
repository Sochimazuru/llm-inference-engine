# simulator/metrics/metrics.py

import math


class MetricsCollector:
    def __init__(self):

        self.completed_requests = []

        # engine stats
        self.gpu_utilization = 0.0
        self.peak_kv_cache = 0
        self.cpu_peak_kv_cache = 0

        self.oom_events = 0
        self.fragmentation = 0.0

        # multitier stats
        self.spill_events = 0
        self.spill_pages = 0

        self.avoided_oom = 0

        self.prefetch_events = 0
        self.prefetch_pages = 0

        # latency-aware additions
        self.prefetch_delay_total = 0.0
        self.queue_wait_total = 0.0

    # --------------------------------
    # request finished
    # --------------------------------
    def record(self, request):
        self.completed_requests.append(
            request
        )

    # --------------------------------
    # engine pushes stats
    # --------------------------------
    def set_engine_stats(
        self,
        gpu_utilization=0.0,
        peak_kv_cache=0,
        cpu_peak_kv_cache=0,
        oom_events=0,
        fragmentation=0.0,
        spill_events=0,
        spill_pages=0,
        avoided_oom=0,
        prefetch_events=0,
        prefetch_pages=0,
        prefetch_delay_total=0.0,
        queue_wait_total=0.0
    ):

        self.gpu_utilization = gpu_utilization

        self.peak_kv_cache = peak_kv_cache
        self.cpu_peak_kv_cache = cpu_peak_kv_cache

        self.oom_events = oom_events
        self.fragmentation = fragmentation

        self.spill_events = spill_events
        self.spill_pages = spill_pages

        self.avoided_oom = avoided_oom

        self.prefetch_events = prefetch_events
        self.prefetch_pages = prefetch_pages

        self.prefetch_delay_total = (
            prefetch_delay_total
        )

        self.queue_wait_total = (
            queue_wait_total
        )

    # --------------------------------
    # percentile helper
    # --------------------------------
    def percentile(
        self,
        values,
        p
    ):
        if not values:
            return 0.0

        values = sorted(values)

        k = (
            (len(values) - 1) * p
        )

        f = math.floor(k)
        c = math.ceil(k)

        if f == c:
            return values[int(k)]

        d0 = (
            values[f] * (c - k)
        )

        d1 = (
            values[c] * (k - f)
        )

        return d0 + d1

    # --------------------------------
    # compute metrics
    # --------------------------------
    def compute(self):

        if not self.completed_requests:

            return {
                "completed": 0,
                "avg_ttft": 0.0,
                "avg_latency": 0.0,
                "p95_latency": 0.0,
                "p99_latency": 0.0,
                "avg_queue_wait": 0.0,
                "throughput": 0.0,
                "token_throughput": 0.0,
                "generated_tokens": 0,

                "gpu_utilization":
                    self.gpu_utilization,

                "peak_kv_cache":
                    self.peak_kv_cache,

                "cpu_peak_kv_cache":
                    self.cpu_peak_kv_cache,

                "oom_events":
                    self.oom_events,

                "fragmentation":
                    self.fragmentation,

                "spill_events":
                    self.spill_events,

                "spill_pages":
                    self.spill_pages,

                "avoided_oom":
                    self.avoided_oom,

                "prefetch_events":
                    self.prefetch_events,

                "prefetch_pages":
                    self.prefetch_pages,

                "prefetch_delay_total":
                    self.prefetch_delay_total
            }

        ttfts = []
        latencies = []
        waits = []

        total_tokens = 0

        for req in self.completed_requests:

            ttft = (
                req.first_token_time -
                req.arrival_time
            )

            latency = (
                req.end_time -
                req.arrival_time
            )

            wait = (
                req.start_time -
                req.arrival_time
            )

            ttfts.append(ttft)
            latencies.append(latency)
            waits.append(wait)

            total_tokens += (
                req.output_length
            )

        count = len(
            self.completed_requests
        )

        avg_ttft = sum(ttfts) / count

        avg_latency = (
            sum(latencies) / count
        )

        avg_wait = (
            sum(waits) / count
        )

        p95_latency = self.percentile(
            latencies,
            0.95
        )

        p99_latency = self.percentile(
            latencies,
            0.99
        )

        sim_time = max(
            req.end_time
            for req in
            self.completed_requests
        )

        if sim_time > 0:

            throughput = (
                count / sim_time
            )

            token_throughput = (
                total_tokens /
                sim_time
            )

        else:

            throughput = 0.0
            token_throughput = 0.0

        return {
            "completed": count,

            "avg_ttft":
                avg_ttft,

            "avg_latency":
                avg_latency,

            "p95_latency":
                p95_latency,

            "p99_latency":
                p99_latency,

            "avg_queue_wait":
                avg_wait,

            "throughput":
                throughput,

            "token_throughput":
                token_throughput,

            "generated_tokens":
                total_tokens,

            "gpu_utilization":
                self.gpu_utilization,

            "peak_kv_cache":
                self.peak_kv_cache,

            "cpu_peak_kv_cache":
                self.cpu_peak_kv_cache,

            "oom_events":
                self.oom_events,

            "fragmentation":
                self.fragmentation,

            "spill_events":
                self.spill_events,

            "spill_pages":
                self.spill_pages,

            "avoided_oom":
                self.avoided_oom,

            "prefetch_events":
                self.prefetch_events,

            "prefetch_pages":
                self.prefetch_pages,

            "prefetch_delay_total":
                self.prefetch_delay_total
        }

    # --------------------------------
    # print summary
    # --------------------------------
    def print(self):

        s = self.compute()

        print("\nMetrics Summary")

        print(
            f"Completed Requests: "
            f"{s['completed']}"
        )

        print(
            f"Average TTFT: "
            f"{s['avg_ttft']:.3f}"
        )

        print(
            f"Average Latency: "
            f"{s['avg_latency']:.3f}"
        )

        print(
            f"P95 Latency: "
            f"{s['p95_latency']:.3f}"
        )

        print(
            f"P99 Latency: "
            f"{s['p99_latency']:.3f}"
        )

        print(
            f"Average Queue Wait: "
            f"{s['avg_queue_wait']:.3f}"
        )

        print(
            f"Request Throughput: "
            f"{s['throughput']:.3f}"
        )

        print(
            f"Token Throughput: "
            f"{s['token_throughput']:.3f}"
        )

        print(
            f"GPU Utilization: "
            f"{s['gpu_utilization']:.3f}"
        )

        print(
            f"Peak GPU KV Pages: "
            f"{s['peak_kv_cache']}"
        )

        print(
            f"Peak CPU KV Pages: "
            f"{s['cpu_peak_kv_cache']}"
        )

        print(
            f"OOM Events: "
            f"{s['oom_events']}"
        )

        print(
            f"Fragmentation: "
            f"{s['fragmentation']:.3f}"
        )

        print(
            f"Spill Events: "
            f"{s['spill_events']}"
        )

        print(
            f"Spill Pages: "
            f"{s['spill_pages']}"
        )

        print(
            f"Avoided OOM: "
            f"{s['avoided_oom']}"
        )

        print(
            f"Prefetch Events: "
            f"{s['prefetch_events']}"
        )

        print(
            f"Prefetch Pages: "
            f"{s['prefetch_pages']}"
        )

        print(
            f"Prefetch Delay Total: "
            f"{s['prefetch_delay_total']:.3f}"
        )