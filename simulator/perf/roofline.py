# simulator/perf/roofline.py

"""
Roofline Performance Model

Estimates achievable performance from:

Perf = min(P_compute, BW * AI)

where:
- P_compute = peak compute throughput
- BW = memory bandwidth
- AI = arithmetic intensity
"""

class RooflineModel:
    def __init__(
        self,
        peak_flops=120e12,
        memory_bw=1.6e12
    ):
        self.peak_flops = peak_flops
        self.memory_bw = memory_bw

    def attainable_perf(
        self,
        arithmetic_intensity
    ):
        return min(
            self.peak_flops,
            self.memory_bw *
            arithmetic_intensity
        )

    def execution_time(
        self,
        flops,
        bytes_moved
    ):
        if bytes_moved <= 0:
            ai = 1e9
        else:
            ai = flops / bytes_moved

        perf = self.attainable_perf(ai)

        if perf <= 0:
            return 0.0

        return flops / perf

    def summary(
        self,
        flops,
        bytes_moved
    ):
        if bytes_moved <= 0:
            ai = 1e9
        else:
            ai = flops / bytes_moved

        perf = self.attainable_perf(ai)

        return {
            "arithmetic_intensity": ai,
            "attainable_flops": perf,
            "time_sec": self.execution_time(
                flops,
                bytes_moved
            )
        }