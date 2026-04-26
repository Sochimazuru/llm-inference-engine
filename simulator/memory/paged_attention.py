# simulator/memory/paged_attention.py

import math


class PagedAttentionAllocator:
    """
    Optimized PagedAttention Allocator

    Upgrades:
    - O(1) used/free page accounting
    - faster research sweeps
    - same behavior / API compatibility
    """

    def __init__(
        self,
        total_memory_units=4000,
        page_size=16
    ):
        self.total_memory_units = total_memory_units
        self.page_size = page_size

        self.total_pages = (
            total_memory_units //
            page_size
        )

        # None = free page
        self.pages = [
            None
            for _ in range(
                self.total_pages
            )
        ]

        # request_id -> list(page_ids)
        self.allocations = {}

        # O(1) counters
        self.used_page_count = 0

        # metrics
        self.peak_used_pages = 0
        self.oom_events = 0

    # --------------------------------
    # pages required
    # --------------------------------
    def pages_needed(
        self,
        request
    ):
        return math.ceil(
            request.kv_cache_size /
            self.page_size
        )

    # --------------------------------
    # O(1) used pages
    # --------------------------------
    @property
    def used_pages(self):
        return self.used_page_count

    # --------------------------------
    # O(1) free pages
    # --------------------------------
    @property
    def free_pages(self):
        return (
            self.total_pages -
            self.used_page_count
        )

    # --------------------------------
    # utilization
    # --------------------------------
    def utilization(self):

        if self.total_pages == 0:
            return 0.0

        return (
            self.used_page_count /
            self.total_pages
        )

    # --------------------------------
    # fragmentation
    # --------------------------------
    def fragmentation(self):

        holes = 0
        in_hole = False

        for page in self.pages:

            if page is None:

                if not in_hole:
                    holes += 1
                    in_hole = True

            else:
                in_hole = False

        return holes

    # --------------------------------
    # allocate request
    # --------------------------------
    def allocate(
        self,
        request
    ):

        need = self.pages_needed(
            request
        )

        if self.free_pages < need:
            self.oom_events += 1
            return False

        allocated = []

        for idx in range(
            self.total_pages
        ):

            if self.pages[idx] is None:

                self.pages[idx] = request.id
                allocated.append(idx)

                if len(allocated) == need:
                    break

        if len(allocated) < need:

            # rollback
            for idx in allocated:
                self.pages[idx] = None

            self.oom_events += 1
            return False

        self.allocations[
            request.id
        ] = allocated

        self.used_page_count += need

        if (
            self.used_page_count >
            self.peak_used_pages
        ):
            self.peak_used_pages = (
                self.used_page_count
            )

        return True

    # --------------------------------
    # free request
    # --------------------------------
    def free(
        self,
        request
    ):

        req_id = request.id

        if req_id not in self.allocations:
            return

        pages = self.allocations[req_id]

        for idx in pages:
            self.pages[idx] = None

        self.used_page_count -= len(
            pages
        )

        del self.allocations[req_id]

    # --------------------------------
    # request pages
    # --------------------------------
    def request_pages(
        self,
        request
    ):
        return self.allocations.get(
            request.id,
            []
        )

    # --------------------------------
    # export stats
    # --------------------------------
    def stats(self):

        return {
            "total_pages":
                self.total_pages,

            "used_pages":
                self.used_pages,

            "free_pages":
                self.free_pages,

            "peak_used_pages":
                self.peak_used_pages,

            "utilization":
                self.utilization(),

            "fragmentation":
                self.fragmentation(),

            "oom_events":
                self.oom_events
        }