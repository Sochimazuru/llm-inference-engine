class FIFOScheduler:
    def select_requests(self, queue, max_batch_size):
        selected = queue[:max_batch_size]

        for req in selected:
            queue.remove(req)

        return selected