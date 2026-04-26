# simulator/perf/predictor.py

"""
Phase 1A.18B Consistent Feature Calibration

Fix:
Training/runtime bucket mismatch removed.

Buckets now based on runtime-available features:

- prompt_tokens
- gpu_count

Uses:
results/gpu_piecewise_params.txt

Regimes:
small  : prompt <= 64
medium : 64 < prompt <= 512
large  : prompt > 512
"""

import os

from simulator.perf.cost_model import (
    LLMCostModel
)


class ServingPredictor:

    def __init__(
        self,
        hidden_size=4096,
        num_layers=32
    ):

        self.model = LLMCostModel(
            hidden_size=hidden_size,
            num_layers=num_layers
        )

        self.params = self.load_params()

    # --------------------------------
    # defaults
    # --------------------------------
    def default_params(self):

        names = []

        for reg in [
            "small",
            "medium",
            "large"
        ]:
            for g in [
                "1gpu",
                "2gpu",
                "4gpu",
                "8gpu"
            ]:
                names.append(
                    f"{reg}_{g}"
                )

        out = {}

        for n in names:
            out[n] = {
                "multiplier": 1.0,
                "bias": 0.0
            }

        return out

    # --------------------------------
    # load calibration file
    # --------------------------------
    def load_params(self):

        path = (
            "results/"
            "gpu_piecewise_params.txt"
        )

        params = self.default_params()

        if not os.path.exists(
            path
        ):
            return params

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                line = line.strip()

                if "=" not in line:
                    continue

                k, v = line.split(
                    "=",
                    1
                )

                try:
                    val = float(v)
                except:
                    continue

                if k.endswith(
                    "_multiplier"
                ):

                    name = k.replace(
                        "_multiplier",
                        ""
                    )

                    if name in params:
                        params[name][
                            "multiplier"
                        ] = val

                elif k.endswith(
                    "_bias"
                ):

                    name = k.replace(
                        "_bias",
                        ""
                    )

                    if name in params:
                        params[name][
                            "bias"
                        ] = val

        return params

    # --------------------------------
    # prompt-based regime
    # --------------------------------
    def regime(
        self,
        prompt_tokens
    ):

        if prompt_tokens <= 64:
            return "small"

        if prompt_tokens <= 512:
            return "medium"

        return "large"

    # --------------------------------
    # gpu bucket
    # --------------------------------
    def gpu_bucket(
        self,
        gpu_count
    ):

        if gpu_count >= 8:
            return "8gpu"

        if gpu_count >= 4:
            return "4gpu"

        if gpu_count >= 2:
            return "2gpu"

        return "1gpu"

    # --------------------------------
    # calibration
    # --------------------------------
    def calibrate(
        self,
        raw_latency,
        prompt_tokens,
        gpu_count
    ):

        reg = self.regime(
            prompt_tokens
        )

        gpu = self.gpu_bucket(
            gpu_count
        )

        key = (
            f"{reg}_{gpu}"
        )

        p = self.params.get(
            key,
            {
                "multiplier": 1.0,
                "bias": 0.0
            }
        )

        pred = (
            raw_latency *
            p["multiplier"] +
            p["bias"]
        )

        return max(
            0.001,
            pred
        )

    # --------------------------------
    # request prediction
    # --------------------------------
    def predict_request(
        self,
        prompt_tokens,
        output_tokens,
        gpu_count=1,
        batch_size=4,
        arrival_rate=2.0,
        bytes_transfer=0,
        queue_depth=None,
        **kwargs
    ):

        raw = self.model.request_cost(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            arrival_rate=arrival_rate,
            gpu_count=gpu_count,
            batch_size=batch_size,
            bytes_transfer=bytes_transfer
        )

        raw_latency = raw[
            "total_sec"
        ]

        latency = self.calibrate(
            raw_latency,
            prompt_tokens,
            gpu_count
        )

        ratio = latency / max(
            raw_latency,
            1e-6
        )

        ttft = (
            raw["ttft_sec"] *
            ratio
        )

        queue = (
            raw["queue_sec"] *
            ratio
        )

        prefill = (
            raw["prefill_sec"] *
            ratio
        )

        decode = (
            raw["decode_sec"] *
            ratio
        )

        comm = (
            raw["comm_sec"] *
            ratio
        )

        throughput = (
            gpu_count *
            batch_size /
            max(
                latency,
                1e-6
            )
        )

        return {
            "ttft_sec":
                ttft,

            "latency_sec":
                latency,

            "throughput_rps":
                throughput,

            "queue_sec":
                queue,

            "prefill_sec":
                prefill,

            "decode_sec":
                decode,

            "comm_sec":
                comm,

            # compatibility
            "ttft":
                ttft,

            "latency":
                latency,

            "throughput":
                throughput
        }

    # --------------------------------
    # batch prediction
    # --------------------------------
    def predict_batch(
        self,
        requests,
        gpu_count=1,
        batch_size=4,
        arrival_rate=2.0
    ):

        vals = []

        for prompt, output in requests:

            vals.append(
                self.predict_request(
                    prompt_tokens=prompt,
                    output_tokens=output,
                    gpu_count=gpu_count,
                    batch_size=batch_size,
                    arrival_rate=arrival_rate
                )["latency_sec"]
            )

        if not vals:
            return {
                "avg_latency": 0.0,
                "max_latency": 0.0
            }

        return {
            "avg_latency":
                sum(vals) / len(vals),

            "max_latency":
                max(vals)
        }