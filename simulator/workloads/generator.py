# simulator/workloads/generator.py

import random
from simulator.core.request import Request


def choose_job_type():
    """
    Mixed workload distribution

    50% small
    35% medium
    15% large
    """

    r = random.random()

    if r < 0.50:
        return (
            "small",
            32,
            32
        )

    elif r < 0.85:
        return (
            "medium",
            256,
            128
        )

    return (
        "large",
        1024,
        512
    )


def generate_requests(
    num_requests=100,
    arrival_rate=1.0,
    seed=42
):
    random.seed(seed)

    requests = []
    current_time = 0.0

    for i in range(num_requests):

        # Poisson arrival process
        inter_arrival = random.expovariate(
            arrival_rate
        )

        current_time += inter_arrival

        # choose request class
        (
            job_type,
            input_length,
            output_length
        ) = choose_job_type()

        req = Request(
            request_id=i,
            arrival_time=current_time,
            input_length=input_length,
            output_length=output_length,
            job_type=job_type
        )

        requests.append(req)

    return requests