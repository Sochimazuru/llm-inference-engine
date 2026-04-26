import random
from simulator.core.request import Request


def generate_requests(num_requests=50):
    requests = []
    current_time = 0

    for i in range(num_requests):
        inter_arrival = random.expovariate(1.0)
        current_time += inter_arrival

        input_length = random.randint(50, 500)
        output_length = random.randint(20, 200)

        req = Request(i, current_time, input_length, output_length)
        requests.append(req)

    return requests