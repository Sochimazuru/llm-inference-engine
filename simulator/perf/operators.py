# simulator/perf/operators.py

"""
Operator-Level Cost Estimator for LLM Inference

Provides FLOPs and memory bytes for:

- QKV projections
- Attention score matmul
- Softmax
- Attention value matmul
- Output projection
- MLP up/down projections
- LayerNorm

All values are approximate first-order estimates.
"""


class OperatorModel:

    def __init__(
        self,
        hidden_size=4096,
        ffn_multiplier=4,
        bytes_per_elem=2
    ):
        self.hidden = hidden_size
        self.ffn = hidden_size * ffn_multiplier
        self.bytes = bytes_per_elem

    # --------------------------------
    # Linear projection GEMM
    # --------------------------------
    def linear_proj(
        self,
        tokens,
        in_dim,
        out_dim
    ):
        flops = 2 * tokens * in_dim * out_dim

        bytes_moved = (
            tokens * in_dim +
            in_dim * out_dim +
            tokens * out_dim
        ) * self.bytes

        return flops, bytes_moved

    # --------------------------------
    # QKV
    # --------------------------------
    def qkv(self, tokens):
        return self.linear_proj(
            tokens,
            self.hidden,
            self.hidden * 3
        )

    # --------------------------------
    # Attention scores QK^T
    # --------------------------------
    def attention_scores(
        self,
        tokens
    ):
        flops = 2 * tokens * tokens * self.hidden

        bytes_moved = (
            2 * tokens * self.hidden +
            tokens * tokens
        ) * self.bytes

        return flops, bytes_moved

    # --------------------------------
    # Softmax
    # --------------------------------
    def softmax(
        self,
        tokens
    ):
        elems = tokens * tokens

        flops = 5 * elems

        bytes_moved = 2 * elems * self.bytes

        return flops, bytes_moved

    # --------------------------------
    # Attention weighted values
    # --------------------------------
    def attention_value(
        self,
        tokens
    ):
        flops = 2 * tokens * tokens * self.hidden

        bytes_moved = (
            tokens * tokens +
            tokens * self.hidden
        ) * self.bytes

        return flops, bytes_moved

    # --------------------------------
    # Output projection
    # --------------------------------
    def output_proj(
        self,
        tokens
    ):
        return self.linear_proj(
            tokens,
            self.hidden,
            self.hidden
        )

    # --------------------------------
    # MLP Up
    # --------------------------------
    def mlp_up(
        self,
        tokens
    ):
        return self.linear_proj(
            tokens,
            self.hidden,
            self.ffn
        )

    # --------------------------------
    # MLP Down
    # --------------------------------
    def mlp_down(
        self,
        tokens
    ):
        return self.linear_proj(
            tokens,
            self.ffn,
            self.hidden
        )

    # --------------------------------
    # LayerNorm
    # --------------------------------
    def layernorm(
        self,
        tokens
    ):
        elems = tokens * self.hidden

        flops = 10 * elems
        bytes_moved = 3 * elems * self.bytes

        return flops, bytes_moved