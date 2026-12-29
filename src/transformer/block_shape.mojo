# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A Transformer block's profile constants, shape and host weights, and the score plant its host column takes (split
unchanged out of transformer/checks/transformer_fixture.mojo by lane w1083, 2026-12-28). The kernels, the host column and
the training code read these; the hashed fixtures and the adversarial cases that share them stay in the fixture, which
imports them from here, so an edit of a test case moves no library's build key. A leaf: imports only the floor's numerics
and the options record, no state."""
from std.memory import bitcast

from checks.numerics import ftz, identical_rsqrt
from core.float_bits import f32_from_bits  # read from here by the host column and the tests
# lane/block-options (2026-09-17): the block's options record and the
# eleven optional tensors it can switch on. `transformer/block_options.mojo`
# is package level on purpose: the device file may not import the fixture
# and the fixture may not import the device file.
from transformer.block_options import BlockOptions


comptime RMS_EPS: Float32 = 1e-6
"""`LlamaConfig.rms_norm_eps`, configuration_llama.py:73, verified in the pinned checkout on 2026-08-25."""

comptime ROPE_THETA: Float32 = 10000.0
"""The RoPE base."""

comptime BITS_MASK_FILL: UInt32 = 0xFF7FFFFF
"""`torch.finfo(float32).min`, `-3.4028234663852886e+38`, masking_utils.py:601 in the pinned checkout."""

comptime MAX_ABS_POSITION = 8192
"""Contract DEVIATION 812. The oracle REFUSES BY NAME at or above this rather than computing a number the reduction has lost."""


def mask_fill() -> Float32:
    """The additive mask value, by BITS."""
    return bitcast[DType.float32](BITS_MASK_FILL)


def unmasked_fill() -> Float32:
    """`+0.0`, contract section 3's "unmasked fill", masking_utils.py:603."""
    return Float32(0.0)


@fieldwise_init
struct TransformerDims(Copyable, Movable):
    """One Llama-shaped decoder block's shape, plus the ONE configuration quantity RoPE needs. The cost is that a call is REFUSED if it would touch a position at or beyond `rope_positions`, which is the right failure."""

    var d_model: Int
    var n_heads: Int
    var n_kv_heads: Int
    var head_dim: Int
    var intermediate: Int
    var rope_positions: Int

    def n_rep(self) -> Int:
        """`LlamaAttention.num_key_value_groups`, modeling_llama.py:223."""
        return self.n_heads // self.n_kv_heads

    def q_width(self) -> Int:
        return self.n_heads * self.head_dim

    def kv_width(self) -> Int:
        return self.n_kv_heads * self.head_dim

    def half_head(self) -> Int:
        """RoPE pairs index `j` with `j + head_dim/2` (`rotate_half`, modeling_llama.py:130-134) and the table is `cat(freqs, freqs)` (:123), so the DEDUPLICATED table has this many columns."""
        return self.head_dim // 2

    def validate(self) raises:
        """Contract section 3's divisibility rules, REFUSED BY NAME rather than silently truncated."""
        if self.d_model <= 0:
            raise Error("transformer: d_model must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise Error("transformer: head counts must be positive")
        if self.head_dim <= 0:
            raise Error("transformer: head_dim must be positive")
        if self.intermediate <= 0:
            raise Error("transformer: intermediate_size must be positive")
        if self.d_model != self.n_heads * self.head_dim:
            raise Error(
                String("transformer: d_model ")
                + String(self.d_model)
                + " != n_heads * head_dim = "
                + String(self.n_heads * self.head_dim)
                + " REFUSED (contract section 3)"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise Error(
                String("transformer: n_heads ")
                + String(self.n_heads)
                + " not divisible by n_kv_heads "
                + String(self.n_kv_heads)
                + " REFUSED (contract section 3; repeat_kv's reshape needs"
                + " it)"
            )
        if self.head_dim % 2 != 0:
            raise Error(
                String("transformer: head_dim ")
                + String(self.head_dim)
                + " is odd; RoPE pairs j with j + head_dim/2 REFUSED"
                + " (contract section 3)"
            )
        # DEVIATION 2933 (lane/block-options): the ceiling is no longer a
        # property of the SHAPE. It is the ROTATION ANGLE's domain, checked
        # where the angles are computed (`build_rope_table_opts`), and the
        # model's declared `max_positions` (`BlockOptions`), checked where a
        # call is admitted. At the default options both reduce to exactly
        # DEVIATION 812's 8192; a linear-scaled table admits more positions
        # because its largest angle is `(positions - 1) / factor`.
        if self.rope_positions <= 0:
            raise Error(
                String("transformer: rope_positions ")
                + String(self.rope_positions)
                + " must be positive REFUSED"
            )


def attention_scale(head_dim: Int) -> Float32:
    """Contract S-constant / DEVIATION 802: `identical_rsqrt(Float32(head_dim))`, computed ONCE on the host and stored FP32."""
    return ftz(identical_rsqrt(Float32(head_dim)))


struct TransformerWeights(Copyable, Movable):
    """One decoder block's parameters, host side, in the REFERENCE shapes. That is exactly a `gemm.fp32.v1` `OP_NT` cell with the weight as the right operand and no transpose anywhere, which is why contract S5 can say "the GEMM refuses no shape" and mean it."""

    var dims: TransformerDims
    var norm1_w: List[Float32]
    var norm2_w: List[Float32]
    var w_q: List[Float32]
    var w_k: List[Float32]
    var w_v: List[Float32]
    var w_o: List[Float32]
    var w_gate: List[Float32]
    var w_up: List[Float32]
    var w_down: List[Float32]
    # lane/block-options (2026-09-17): the options record and the eleven
    # OPTIONAL tensors, in `transformer/block_options.mojo`'s addrs-tail
    # order. Each is EMPTY unless its option is on; `refuse_bad_weights`
    # refuses a present tensor whose flag is off and a missing one whose
    # flag is on, by name. `w_gate` is empty under an ungated MLP.
    var opts: BlockOptions
    var b_q: List[Float32]  # [n_heads*head_dim]      qkv_bias
    var b_k: List[Float32]  # [n_kv*head_dim]         qkv_bias
    var b_v: List[Float32]  # [n_kv*head_dim]         qkv_bias
    var b_o: List[Float32]  # [d_model]               o_bias
    var norm1_b: List[Float32]  # [d_model]           norm_bias
    var norm2_b: List[Float32]  # [d_model]           norm_bias
    var b_up: List[Float32]  # [intermediate]         mlp_bias
    var b_down: List[Float32]  # [d_model]            mlp_bias
    var b_gate: List[Float32]  # [intermediate]       mlp_bias and gated
    var qn_w: List[Float32]  # [head_dim]             qk_norm
    var kn_w: List[Float32]  # [head_dim]             qk_norm

    def __init__(out self, dims: TransformerDims):
        self.dims = dims.copy()
        self.norm1_w = List[Float32]()
        self.norm2_w = List[Float32]()
        self.w_q = List[Float32]()
        self.w_k = List[Float32]()
        self.w_v = List[Float32]()
        self.w_o = List[Float32]()
        self.w_gate = List[Float32]()
        self.w_up = List[Float32]()
        self.w_down = List[Float32]()
        self.opts = BlockOptions()
        self.b_q = List[Float32]()
        self.b_k = List[Float32]()
        self.b_v = List[Float32]()
        self.b_o = List[Float32]()
        self.norm1_b = List[Float32]()
        self.norm2_b = List[Float32]()
        self.b_up = List[Float32]()
        self.b_down = List[Float32]()
        self.b_gate = List[Float32]()
        self.qn_w = List[Float32]()
        self.kn_w = List[Float32]()


comptime PLANT_AT_SCORES = 0
"""Applied to `attn.scores`, that is AFTER S12's scale and BEFORE S13's mask add."""

comptime PLANT_AT_MASKED = 1
"""Applied to `attn.masked`, that is AFTER S13 and BEFORE S14's row maximum."""


@fieldwise_init
struct ScorePlant(Copyable, Movable):
    """A set of bit overrides into one attention buffer."""

    var at: Int
    var idx: List[Int]
    var bits: List[UInt32]

    @staticmethod
    def none() -> Self:
        return Self(PLANT_AT_SCORES, List[Int](), List[UInt32]())

    def is_empty(self) -> Bool:
        return len(self.idx) == 0

    def add(mut self, i: Int, b: UInt32):
        self.idx.append(i)
        self.bits.append(b)
