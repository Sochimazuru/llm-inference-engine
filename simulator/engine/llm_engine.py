# simulator/engine/llm_engine.py

from simulator.memory.paged_attention import (
    PagedAttentionAllocator
)

from simulator.memory.multitier_kv import (
    MultiTierKVAllocator
)


class LLMSystem:
    """
    FINAL THESIS VERSION

    Includes:
    - continuous batching
    - FIFO / SJF / SRTF schedulers
    - paged attention
    - multi-tier KV cache
    - fast chunk decode
    - deadlock-safe queue handling
    - utilization + memory metrics
    """

    def __init__(
        self,
        env,
        scheduler,
        metrics,
        max_batch_size=4,
        prefill_speed=500,
        decode_speed=50,
        max_kv_cache=4000,
        batching_window=0.02,
        memory_mode="paged",
        cpu_kv_cache=16000,
        prefetch_penalty=0.002,
        decode_chunk_size=5
    ):
        self.env = env
        self.scheduler = scheduler
        self.metrics = metrics

        self.max_batch_size = max_batch_size
        self.prefill_speed = prefill_speed
        self.decode_speed = decode_speed

        self.max_kv_cache = max_kv_cache
        self.batching_window = batching_window

        self.memory_mode = memory_mode
        self.cpu_kv_cache = cpu_kv_cache
        self.prefetch_penalty = prefetch_penalty

        self.decode_chunk_size = max(
            1,
            decode_chunk_size
        )

        self.queue = []
        self.active_batch = []

        self.is_running = False
        self.busy_time = 0.0

        self.gpu_id = 0

        # --------------------------------
        # Memory backend
        # --------------------------------
        if memory_mode == "multitier":

            self.memory = MultiTierKVAllocator(
                gpu_memory_units=max_kv_cache,
                cpu_memory_units=cpu_kv_cache,
                page_size=16
            )

        else:

            self.memory = PagedAttentionAllocator(
                total_memory_units=max_kv_cache,
                page_size=16
            )

        self.used_kv_cache = 0
        self.peak_kv_cache = 0

    # --------------------------------
    # Request entry
    # --------------------------------
    def add_request(self, request):

        self.queue.append(request)

        if not self.is_running:
            self.env.process(
                self.run()
            )

    # --------------------------------
    # Memory stats
    # --------------------------------
    def refresh_memory_stats(self):

        if self.memory_mode == "multitier":

            self.used_kv_cache = (
                self.memory.gpu_used_pages
            )

            self.peak_kv_cache = (
                self.memory.peak_gpu_used
            )

        else:

            self.used_kv_cache = (
                self.memory.used_pages
            )

            self.peak_kv_cache = (
                self.memory.peak_used_pages
            )

    # --------------------------------
    # Admit request
    # --------------------------------
    def admit_request(self, req):

        if self.memory_mode == "multitier":

            ok = self.memory.allocate(
                req,
                now=self.env.now
            )

        else:

            ok = self.memory.allocate(
                req
            )

        self.refresh_memory_stats()

        if not ok:
            return False

        if req in self.queue:
            self.queue.remove(req)

        self.active_batch.append(req)

        req.start_time = self.env.now

        return True

    # --------------------------------
    # Prefill
    # --------------------------------
    def prefill_request(self, req):

        return (
            req.input_length /
            self.prefill_speed
        )

    # --------------------------------
    # Multi-tier page migration
    # --------------------------------
    def ensure_gpu_resident(self, req):

        if self.memory_mode != "multitier":
            return 0.0

        pages = self.memory.ensure_gpu_resident(
            req,
            now=self.env.now
        )

        self.refresh_memory_stats()

        return (
            pages *
            self.prefetch_penalty
        )

    # --------------------------------
    # Finish request
    # --------------------------------
    def finish_request(self, req):

        if req in self.active_batch:
            self.active_batch.remove(req)

        self.memory.free(req)

        self.refresh_memory_stats()

        if req.start_time is None:
            req.start_time = req.arrival_time

        if req.first_token_time is None:
            req.first_token_time = req.start_time

        req.end_time = self.env.now

        self.metrics.record(req)

    # --------------------------------
    # Admit helper
    # --------------------------------
    def admit_new_batch_members(self):

        available_slots = (
            self.max_batch_size -
            len(self.active_batch)
        )

        if (
            available_slots <= 0 or
            not self.queue
        ):
            return

        selected = self.scheduler.select_requests(
            list(self.queue),
            available_slots
        )

        for req in selected:

            if req not in self.queue:
                continue

            admitted = self.admit_request(req)

            # DEADLOCK FIX:
            # if impossible to admit,
            # remove from queue
            if not admitted:

                if req in self.queue:
                    self.queue.remove(req)

                continue

            prefill = self.prefill_request(req)

            self.busy_time += prefill

            yield self.env.timeout(
                prefill
            )

            if req.first_token_time is None:
                req.first_token_time = self.env.now

    # --------------------------------
    # Main loop
    # --------------------------------
    def run(self):

        self.is_running = True

        while self.queue or self.active_batch:

            # initial batching wait
            if self.queue and not self.active_batch:

                yield self.env.timeout(
                    self.batching_window
                )

            # admit requests
            yield from self.admit_new_batch_members()

            # no active work
            if not self.active_batch:

                # if queue still blocked,
                # next cycle tries again
                yield self.env.timeout(0.05)
                continue

            # migration penalties
            extra_delay = 0.0

            for req in self.active_batch:

                extra_delay += (
                    self.ensure_gpu_resident(req)
                )

            if extra_delay > 0:

                self.busy_time += extra_delay

                yield self.env.timeout(
                    extra_delay
                )

            # --------------------------------
            # Fast chunk decode
            # --------------------------------
            chunk = self.decode_chunk_size

            decode_time = (
                chunk /
                self.decode_speed
            )

            self.busy_time += decode_time

            yield self.env.timeout(
                decode_time
            )

            # continuous batching
            yield from self.admit_new_batch_members()

            # token generation
            finished = []

            for req in self.active_batch:

                req.remaining_tokens -= chunk

                if req.remaining_tokens <= 0:
                    finished.append(req)

            for req in finished:
                self.finish_request(req)

        # --------------------------------
        # Final metrics
        # --------------------------------
        total_time = self.env.now

        if total_time > 0:
            utilization = (
                self.busy_time /
                total_time
            )
        else:
            utilization = 0.0

        if self.memory_mode == "multitier":

            stats = self.memory.stats()

            self.metrics.set_engine_stats(
                gpu_utilization=utilization,
                peak_kv_cache=stats[
                    "peak_gpu_used"
                ],
                cpu_peak_kv_cache=stats[
                    "peak_cpu_used"
                ],
                oom_events=stats[
                    "oom_events"
                ],
                fragmentation=stats[
                    "fragmentation"
                ],
                spill_events=stats[
                    "spill_events"
                ],
                avoided_oom=stats[
                    "avoided_oom"
                ],
                prefetch_events=stats[
                    "prefetch_events"
                ],
                prefetch_pages=stats[
                    "prefetch_pages"
                ]
            )

        else:

            self.metrics.set_engine_stats(
                gpu_utilization=utilization,
                peak_kv_cache=self.memory.peak_used_pages,
                cpu_peak_kv_cache=0,
                oom_events=self.memory.oom_events,
                fragmentation=self.memory.fragmentation(),
                spill_events=0,
                avoided_oom=0,
                prefetch_events=0,
                prefetch_pages=0
            )

        self.is_running = False