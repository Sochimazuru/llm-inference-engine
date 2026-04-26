# simulator/memory/multitier_kv.py

"""
Multi-Tier KV Cache Manager

Tier 1: GPU HBM
- very fast
- limited capacity

Tier 2: CPU DRAM
- slower
- larger capacity

Goal:
Avoid OOM by spilling KV pages to CPU memory.

Upgrades:
1. Realistic smaller GPU tier pressure
2. LRU spill policy
3. Spill / prefetch latency hooks
4. GPU hit ratio / CPU hit ratio
5. Avoided OOM tracking
6. Research-grade metrics
"""

import math


class MultiTierKVAllocator:
    def __init__(
        self,
        gpu_memory_units=1000,     # reduced to force spill behavior
        cpu_memory_units=16000,
        page_size=16,
        spill_penalty_per_page=0.002,
        prefetch_penalty_per_page=0.001
    ):
        self.page_size = page_size

        self.spill_penalty_per_page = spill_penalty_per_page
        self.prefetch_penalty_per_page = prefetch_penalty_per_page

        # GPU Tier
        self.gpu_total_units = gpu_memory_units
        self.gpu_total_pages = (
            gpu_memory_units //
            page_size
        )

        self.gpu_pages = [
            None
            for _ in range(
                self.gpu_total_pages
            )
        ]

        # CPU Tier
        self.cpu_total_units = cpu_memory_units
        self.cpu_total_pages = (
            cpu_memory_units //
            page_size
        )

        self.cpu_pages = [
            None
            for _ in range(
                self.cpu_total_pages
            )
        ]

        # Allocation maps
        self.gpu_allocations = {}
        self.cpu_allocations = {}

        # request_id -> last access time
        self.last_touch = {}

        # Metrics
        self.peak_gpu_used = 0
        self.peak_cpu_used = 0

        self.oom_events = 0
        self.avoided_oom = 0

        self.spill_events = 0
        self.spill_pages = 0

        self.prefetch_events = 0
        self.prefetch_pages = 0

        self.total_spill_delay = 0.0
        self.total_prefetch_delay = 0.0

        self.gpu_hits = 0
        self.cpu_hits = 0

    # Helpers
    def pages_needed(self, request):
        return math.ceil(
            request.kv_cache_size /
            self.page_size
        )

    # GPU usage
    @property
    def gpu_used_pages(self):
        return sum(
            1 for p in self.gpu_pages
            if p is not None
        )

    @property
    def gpu_free_pages(self):
        return (
            self.gpu_total_pages -
            self.gpu_used_pages
        )

    # CPU usage
    @property
    def cpu_used_pages(self):
        return sum(
            1 for p in self.cpu_pages
            if p is not None
        )

    @property
    def cpu_free_pages(self):
        return (
            self.cpu_total_pages -
            self.cpu_used_pages
        )

    # Utilization
    def gpu_utilization(self):
        if self.gpu_total_pages == 0:
            return 0.0

        return (
            self.gpu_used_pages /
            self.gpu_total_pages
        )

    def cpu_utilization(self):
        if self.cpu_total_pages == 0:
            return 0.0

        return (
            self.cpu_used_pages /
            self.cpu_total_pages
        )

    # Access tracking
    def touch(self, request_id, now=0):
        self.last_touch[request_id] = now

    # Internal allocator
    def _allocate_pages(
        self,
        page_array,
        request_id,
        count
    ):
        allocated = []

        for idx in range(len(page_array)):
            if page_array[idx] is None:
                page_array[idx] = request_id
                allocated.append(idx)

                if len(allocated) == count:
                    break

        if len(allocated) < count:
            for idx in allocated:
                page_array[idx] = None
            return None

        return allocated

    # Spill coldest request GPU->CPU
    def spill_one_request(self):
        if not self.gpu_allocations:
            return False

        victim = min(
            self.gpu_allocations.keys(),
            key=lambda rid:
            self.last_touch.get(rid, -1)
        )

        victim_pages = len(
            self.gpu_allocations[victim]
        )

        if self.cpu_free_pages < victim_pages:
            return False

        cpu_slots = self._allocate_pages(
            self.cpu_pages,
            victim,
            victim_pages
        )

        if cpu_slots is None:
            return False

        # free gpu pages
        for idx in self.gpu_allocations[victim]:
            self.gpu_pages[idx] = None

        del self.gpu_allocations[victim]

        self.cpu_allocations[victim] = cpu_slots

        self.spill_events += 1
        self.spill_pages += victim_pages

        delay = (
            victim_pages *
            self.spill_penalty_per_page
        )

        self.total_spill_delay += delay

        return True

    # Admit request

    def allocate(
        self,
        request,
        now=0
    ):
        need = self.pages_needed(request)

        self.touch(
            request.id,
            now
        )

        while self.gpu_free_pages < need:

            spilled = self.spill_one_request()

            if not spilled:
                self.oom_events += 1
                return False

            self.avoided_oom += 1

        slots = self._allocate_pages(
            self.gpu_pages,
            request.id,
            need
        )

        if slots is None:
            self.oom_events += 1
            return False

        self.gpu_allocations[
            request.id
        ] = slots

        self.peak_gpu_used = max(
            self.peak_gpu_used,
            self.gpu_used_pages
        )

        self.peak_cpu_used = max(
            self.peak_cpu_used,
            self.cpu_used_pages
        )

        return True
    
    # Ensure request active on GPU
    # Returns migration delay
    def ensure_gpu_resident(
        self,
        request,
        now=0
    ):
        rid = request.id

        self.touch(rid, now)

        # already on gpu
        if rid in self.gpu_allocations:
            self.gpu_hits += 1
            return 0.0

        # not found
        if rid not in self.cpu_allocations:
            self.gpu_hits += 1
            return 0.0

        self.cpu_hits += 1

        need = len(
            self.cpu_allocations[rid]
        )

        while self.gpu_free_pages < need:
            spilled = self.spill_one_request()

            if not spilled:
                return (
                    need *
                    self.prefetch_penalty_per_page
                )

        gpu_slots = self._allocate_pages(
            self.gpu_pages,
            rid,
            need
        )

        if gpu_slots is None:
            return (
                need *
                self.prefetch_penalty_per_page
            )

        # free cpu copy
        for idx in self.cpu_allocations[rid]:
            self.cpu_pages[idx] = None

        del self.cpu_allocations[rid]

        self.gpu_allocations[rid] = gpu_slots

        self.prefetch_events += 1
        self.prefetch_pages += need

        delay = (
            need *
            self.prefetch_penalty_per_page
        )

        self.total_prefetch_delay += delay

        return delay

    # Free request
    def free(self, request):
        rid = request.id

        if rid in self.gpu_allocations:
            for idx in self.gpu_allocations[rid]:
                self.gpu_pages[idx] = None

            del self.gpu_allocations[rid]

        if rid in self.cpu_allocations:
            for idx in self.cpu_allocations[rid]:
                self.cpu_pages[idx] = None

            del self.cpu_allocations[rid]

        if rid in self.last_touch:
            del self.last_touch[rid]

    # Fragmentation
    def fragmentation(self):
        holes = 0
        in_hole = False

        for p in self.gpu_pages:

            if p is None:
                if not in_hole:
                    holes += 1
                    in_hole = True
            else:
                in_hole = False

        return holes


    # Stats
    def stats(self):
        accesses = self.gpu_hits + self.cpu_hits

        if accesses > 0:
            gpu_hit_ratio = (
                self.gpu_hits / accesses
            )

            cpu_hit_ratio = (
                self.cpu_hits / accesses
            )
        else:
            gpu_hit_ratio = 1.0
            cpu_hit_ratio = 0.0

        return {
            "gpu_used_pages":
                self.gpu_used_pages,

            "cpu_used_pages":
                self.cpu_used_pages,

            "peak_gpu_used":
                self.peak_gpu_used,

            "peak_cpu_used":
                self.peak_cpu_used,

            "gpu_utilization":
                self.gpu_utilization(),

            "cpu_utilization":
                self.cpu_utilization(),

            "spill_events":
                self.spill_events,

            "spill_pages":
                self.spill_pages,

            "prefetch_events":
                self.prefetch_events,

            "prefetch_pages":
                self.prefetch_pages,

            "spill_delay_sec":
                self.total_spill_delay,

            "prefetch_delay_sec":
                self.total_prefetch_delay,

            "avoided_oom":
                self.avoided_oom,

            "oom_events":
                self.oom_events,

            "gpu_hit_ratio":
                gpu_hit_ratio,

            "cpu_hit_ratio":
                cpu_hit_ratio,

            "fragmentation":
                self.fragmentation()
        }