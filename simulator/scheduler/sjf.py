class SJFScheduler:
    def select_requests(self, queue, max_batch_size):
        sorted_queue = sorted(queue, key=lambda r: r.input_length)

        selected = sorted_queue[:max_batch_size]

        for req in selected:
            queue.remove(req)

        return selected