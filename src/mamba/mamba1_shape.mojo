# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A Mamba-1 block's profile constants, shape and host weights (split unchanged out of mamba/checks/mamba_fixture.mojo by
lane w1083, 2026-12-28). The kernels, the host column and the block runtime read these; the test corpus that shares them
stays in the fixture, which imports them from here, so an edit of a test case moves no library's build key. A leaf:
imports only std, no state."""
from std.memory import bitcast


# ===========================================================================
# Dimensions. d_state and d_conv are Mamba-1 constants (MambaConfig defaults
# state_size=16, conv_kernel=4; transformers d56c55b
# src/transformers/models/mamba/configuration_mamba.py).
# ===========================================================================

comptime D_STATE = 16
comptime D_CONV = 4
comptime EXPAND = 2
comptime RMS_EPS: Float32 = 1e-5


@fieldwise_init
struct MambaDims(Copyable, Movable):
    """One block's shape. `dt_rank = ceil(d_model / 16)` mirrors
    `configuration_mamba.py` (`time_step_rank = math.ceil(hidden_size / 16)`)."""

    var d_model: Int
    var d_inner: Int
    var dt_rank: Int

    @staticmethod
    def of(d_model: Int) -> Self:
        return Self(d_model, EXPAND * d_model, (d_model + 15) // 16)

    def x_proj_rows(self) -> Int:
        return self.dt_rank + 2 * D_STATE


struct MambaWeights(Copyable, Movable):
    """One block's parameters, host side, in the reference shapes
    (`shapes_for` in `tools/oracle/mamba_gen_corpus.py`), all row-major:

        norm_w   [d_model]
        w_in     [2*d_inner, d_model]     in_proj.weight   (bias: none, use_bias False)
        conv_w   [d_inner, d_conv]        conv1d.weight (their [d_inner,1,d_conv], the 1 dropped)
        conv_b   [d_inner]                conv1d.bias      (use_conv_bias True)
        w_x      [dt_rank+2*d_state, d_inner]  x_proj.weight (bias: none)
        w_dt     [d_inner, dt_rank]       dt_proj.weight
        b_dt     [d_inner]                dt_proj.bias
        a_log    [d_inner, d_state]       A_log
        d_skip   [d_inner]                D
        w_out    [d_model, d_inner]       out_proj.weight  (bias: none)
    """

    var dims: MambaDims
    var norm_w: List[Float32]
    var w_in: List[Float32]
    var conv_w: List[Float32]
    var conv_b: List[Float32]
    var w_x: List[Float32]
    var w_dt: List[Float32]
    var b_dt: List[Float32]
    var a_log: List[Float32]
    var d_skip: List[Float32]
    var w_out: List[Float32]

    def __init__(out self, dims: MambaDims):
        self.dims = dims.copy()
        self.norm_w = List[Float32]()
        self.w_in = List[Float32]()
        self.conv_w = List[Float32]()
        self.conv_b = List[Float32]()
        self.w_x = List[Float32]()
        self.w_dt = List[Float32]()
        self.b_dt = List[Float32]()
        self.a_log = List[Float32]()
        self.d_skip = List[Float32]()
        self.w_out = List[Float32]()


comptime BITS_POS_INF: UInt32 = 0x7F800000


def f32_from_bits(u: UInt32) -> Float32:
    return bitcast[DType.float32](u)
