class Request:
    def __init__(
        self,
        request_id,
        arrival_time,
        input_length,
        output_length,
        job_type="unknown"
    ):
        self.id = request_id
        self.arrival_time = arrival_time

        # workload shape
        self.input_length = input_length
        self.output_length = output_length
        self.remaining_tokens = output_length

        # request class
        self.job_type = job_type

        # lifecycle timestamps
        self.start_time = None
        self.first_token_time = None
        self.end_time = None

        # KV cache model
        self.kv_cache_size = (
            input_length * 2
        )

    # optional helper
    def total_tokens(self):
        return (
            self.input_length +
            self.output_length
        )

    # optional helper
    def response_tokens(self):
        return self.output_length

    # readable debug print
    def __repr__(self):
        return (
            f"Request("
            f"id={self.id}, "
            f"type={self.job_type}, "
            f"arrival={self.arrival_time:.3f}, "
            f"in={self.input_length}, "
            f"out={self.output_length}"
            f")"
        )