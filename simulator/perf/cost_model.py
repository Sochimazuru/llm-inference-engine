# simulator/perf/cost_model.py

"""
LLM Cost Model
Phase 1A.12 Context-Aware Decode Correction

Goals:
- Fix large-context overprediction
- Improve medium workload realism
- Keep stable throughput behavior
- Preserve previous architecture

Key idea:
Decode cost should not grow aggressively forever.
Past medium context, growth slope tapers.
"""

import math

from simulator.perf.roofline import (
    RooflineModel
)

from simulator.perf.operators import (
    OperatorModel
)


class LLMCostModel:

    def __init__(
        self,
        hidden_size=4096,
        num_layers=32,
        peak_flops=120e12,
        memory_bw=1.6e12
    ):

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.roofline = RooflineModel(
            peak_flops=peak_flops,
            memory_bw=memory_bw
        )

        self.ops = OperatorModel(
            hidden_size=hidden_size
        )

        # -----------------------------
        # realistic scaling
        # -----------------------------
        self.gpu_eff = {
            1: 1.00,
            2: 1.55,
            4: 2.55,
            8: 4.05
        }

        # -----------------------------
        # tuned factors
        # -----------------------------
        self.prefill_scale = 1.95
        self.decode_scale = 0.82

        self.queue_alpha = 0.52
        self.queue_cap = 4.0

        self.reg_a = 1.00
        self.reg_b = 0.02

    # -----------------------------
    # helpers
    # -----------------------------
    def gpu_speedup(
        self,
        gpu_count
    ):
        if gpu_count in self.gpu_eff:
            return self.gpu_eff[gpu_count]

        return max(
            1.0,
            gpu_count * 0.50
        )

    # -----------------------------
    # fallback operators
    # -----------------------------
    def fallback_flops(
        self,
        seq_len
    ):
        h = self.hidden_size
        n = seq_len

        gemm = (
            8 *
            n *
            h *
            h
        )

        attn = (
            4 *
            (n ** 2) *
            h
        )

        return gemm + attn

    def fallback_bytes(
        self,
        seq_len
    ):
        h = self.hidden_size
        n = seq_len

        return (
            6 *
            n *
            h *
            12
        )

    # -----------------------------
    # layer stats
    # -----------------------------
    def layer_stats(
        self,
        seq_len
    ):

        if hasattr(
            self.ops,
            "layer_summary"
        ):
            s = self.ops.layer_summary(
                seq_len
            )

            return {
                "flops":
                    s["flops"],

                "bytes":
                    s["bytes"]
            }

        return {
            "flops":
                self.fallback_flops(
                    seq_len
                ),

            "bytes":
                self.fallback_bytes(
                    seq_len
                )
        }

    # -----------------------------
    # layer time
    # -----------------------------
    def layer_time(
        self,
        seq_len
    ):

        stats = self.layer_stats(
            seq_len
        )

        t = self.roofline.execution_time(
            stats["flops"],
            stats["bytes"]
        )

        # slightly stronger floor
        return max(
            0.00022,
            t
        )

    # -----------------------------
    # prefill
    # -----------------------------
    def prefill_cost(
        self,
        prompt_tokens
    ):

        base = self.layer_time(
            prompt_tokens
        )

        growth = (
            1.0 +
            0.11 *
            math.log2(
                max(
                    prompt_tokens,
                    2
                )
            )
        )

        return (
            base *
            self.num_layers *
            self.prefill_scale *
            growth
        )

    # -----------------------------
    # tapered decode context growth
    # -----------------------------
    def decode_context_factor(
        self,
        ctx
    ):

        if ctx <= 256:
            return (
                1.0 +
                0.050 *
                math.log2(ctx)
            )

        if ctx <= 768:
            return (
                1.0 +
                0.050 *
                math.log2(256) +
                0.020 *
                math.log2(
                    ctx / 256
                )
            )

        return (
            1.0 +
            0.050 *
            math.log2(256) +
            0.020 *
            math.log2(3) +
            0.010 *
            math.log2(
                ctx / 768
            )
        )

    # -----------------------------
    # decode
    # -----------------------------
    def decode_cost(
        self,
        prompt_tokens,
        output_tokens
    ):

        ctx = max(
            prompt_tokens,
            2
        )

        token_base = self.layer_time(
            ctx
        )

        ctx_factor = (
            self.decode_context_factor(
                ctx
            )
        )

        return (
            token_base *
            self.num_layers *
            output_tokens *
            self.decode_scale *
            ctx_factor
        )

    # -----------------------------
    # communication
    # -----------------------------
    def communication_cost(
        self,
        gpu_count,
        bytes_transfer=0
    ):

        if gpu_count <= 1:
            return 0.0

        topo = (
            0.018 *
            math.log2(
                gpu_count
            )
        )

        payload = (
            bytes_transfer *
            1e-10
        )

        return topo + payload

    # -----------------------------
    # queue
    # -----------------------------
    def queue_wait(
        self,
        arrival_rate,
        service_time,
        gpu_count,
        batch_size=4
    ):

        capacity = (
            gpu_count *
            max(batch_size, 1) /
            max(service_time, 1e-6)
        )

        rho = (
            arrival_rate /
            max(capacity, 1e-6)
        )

        rho = min(
            rho,
            self.queue_cap
        )

        return (
            service_time *
            self.queue_alpha *
            rho
        )

    # -----------------------------
    # request cost
    # -----------------------------
    def request_cost(
        self,
        prompt_tokens,
        output_tokens,
        arrival_rate=2.0,
        gpu_count=1,
        batch_size=4,
        bytes_transfer=0
    ):

        prefill = self.prefill_cost(
            prompt_tokens
        )

        decode = self.decode_cost(
            prompt_tokens,
            output_tokens
        )

        comm = self.communication_cost(
            gpu_count,
            bytes_transfer
        )

        raw = (
            prefill +
            decode +
            comm
        )

        speedup = self.gpu_speedup(
            gpu_count
        )

        service = (
            raw / speedup
        )

        queue = self.queue_wait(
            arrival_rate,
            service,
            gpu_count,
            batch_size
        )

        total = (
            queue +
            service
        )

        total = (
            self.reg_a *
            total +
            self.reg_b
        )

        ttft = (
            queue +
            prefill / speedup
        )

        return {
            "prefill_sec":
                prefill,

            "decode_sec":
                decode,

            "queue_sec":
                queue,

            "comm_sec":
                comm,

            "service_sec":
                service,

            "ttft_sec":
                ttft,

            "total_sec":
                total
        }

    # -----------------------------
    # throughput
    # -----------------------------
    def throughput(
        self,
        prompt_tokens,
        output_tokens,
        gpu_count=1,
        arrival_rate=2.0,
        batch_size=4
    ):

        r = self.request_cost(
            prompt_tokens,
            output_tokens,
            arrival_rate,
            gpu_count,
            batch_size
        )

        return (
            gpu_count *
            batch_size /
            max(
                r["total_sec"],
                1e-6
            )
        )

    # -----------------------------
    # batch
    # -----------------------------
    def batch_cost(
        self,
        requests,
        gpu_count=1,
        arrival_rate=2.0,
        batch_size=4
    ):

        vals = []

        for prompt, output in requests:

            vals.append(
                self.request_cost(
                    prompt,
                    output,
                    arrival_rate,
                    gpu_count,
                    batch_size
                )["total_sec"]
            )

        if not vals:
            return {
                "avg_sec": 0.0,
                "max_sec": 0.0
            }

        return {
            "avg_sec":
                sum(vals) / len(vals),

            "max_sec":
                max(vals)
        }