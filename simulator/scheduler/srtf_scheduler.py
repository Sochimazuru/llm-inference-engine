class SRTFScheduler:
    def select_requests(self, queue, available_slots):
        if not queue:
            return []

        # Sort by remaining tokens (shortest remaining first)
        sorted_queue = sorted(queue, key=lambda r: r.remaining_tokens)

        selected = sorted_queue[:available_slots]

        # remove from queue
        for req in selected:
            queue.remove(req)

        return selected