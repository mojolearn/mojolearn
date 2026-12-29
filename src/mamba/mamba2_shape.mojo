# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A Mamba-2 block's profile constants, shape and host weights (split unchanged out of mamba/checks/mamba2_fixture.mojo by
lane w1083, 2026-12-28: mamba/mamba1_shape.mojo's note). A leaf: no import, no state."""


# ===========================================================================
# Profile constants, contract section 3. Every one is a v1 pin: changing any
# of them is a v2, never a tuning knob (CHUNK_SIZE especially -- DEVIATION
# 783 says the reduction boundaries ARE the summation order).
# ===========================================================================

comptime M2_D_STATE = 128
"""N. mamba2.py:41 default (the shipped module's, not mamba2_simple's 64)."""
comptime M2_D_CONV = 4
"""mamba2.py:42."""
comptime M2_EXPAND = 2
"""mamba2.py:44; d_inner = 2 * d_model."""
comptime M2_HEADDIM = 64
"""P. mamba2.py:45; nheads H = d_inner / headdim."""
comptime M2_NGROUPS = 1
"""G. mamba2.py:47; B and C broadcast across heads by COPY."""
comptime M2_CHUNK_SIZE = 256
"""Q. mamba2.py:59 default. PART OF THE ARITHMETIC -- DEVIATION 783; the
CHUNK_SIZE_128 sabotage arm is its falsifier."""
comptime M2_RMS_EPS: Float32 = 1e-5
"""Both norms (mamba2.py:144 and the block norm's layer_norm_epsilon).
Bits 0x3727C5AC, contract section 3."""


@fieldwise_init
struct Mamba2Dims(Copyable, Movable):
    """One block's shape. Everything below `d_model` is DERIVED from the
    profile constants (mamba2.py:73-90): `d_inner = expand * d_model`,
    `nheads = d_inner / headdim` (so d_model must be a multiple of 32),
    `d_ssm = d_inner` (d_mlp = 0), `conv_dim = d_ssm + 2 * G * N`,
    `d_in_proj = 2 * d_inner + 2 * G * N + nheads`."""

    var d_model: Int
    var d_inner: Int
    var nheads: Int

    @staticmethod
    def of(d_model: Int) raises -> Self:
        if d_model % (M2_HEADDIM // M2_EXPAND) != 0:
            raise Error(
                String("Mamba2Dims: d_model must be a multiple of ")
                + String(M2_HEADDIM // M2_EXPAND)
                + " so that nheads = 2*d_model/64 is whole; got "
                + String(d_model)
            )
        var di = M2_EXPAND * d_model
        return Self(d_model, di, di // M2_HEADDIM)

    def conv_dim(self) -> Int:
        """CD = d_ssm + 2*G*N (the xBC width, mamba2.py:87)."""
        return self.d_inner + 2 * M2_NGROUPS * M2_D_STATE

    def d_in_proj(self) -> Int:
        """Columns of in_proj.out: z | xBC | dt_raw (mamba2.py:84,
        :211-215 order, d_mlp = 0)."""
        return 2 * self.d_inner + 2 * M2_NGROUPS * M2_D_STATE + self.nheads


struct Mamba2Weights(Copyable, Movable):
    """One block's parameters, host side, reference shapes, row-major.
    `bias=False, conv_bias=True` (mamba2.py:56-57), so only conv1d carries
    a bias; `dt_bias` is a separate parameter (mamba2.py:117), not a
    Linear bias.

        norm_w   [d_model]              the BLOCK norm (HF Mamba2RMSNorm :591)
        w_in     [d_in_proj, d_model]   in_proj.weight
        conv_w   [conv_dim, d_conv]     conv1d.weight (their [CD,1,4], 1 dropped)
        conv_b   [conv_dim]             conv1d.bias
        dt_bias  [nheads]               dt_bias (mamba2.py:117)
        a_log    [nheads]               A_log (mamba2.py:126; PER HEAD, not per state)
        d_skip   [nheads]               D (D_has_hdim=False, mamba2.py:130)
        gnorm_w  [d_inner]              the GATED norm's weight (RMSNormGated)
        w_out    [d_model, d_inner]     out_proj.weight
    """

    var dims: Mamba2Dims
    var norm_w: List[Float32]
    var w_in: List[Float32]
    var conv_w: List[Float32]
    var conv_b: List[Float32]
    var dt_bias: List[Float32]
    var a_log: List[Float32]
    var d_skip: List[Float32]
    var gnorm_w: List[Float32]
    var w_out: List[Float32]

    def __init__(out self, dims: Mamba2Dims):
        self.dims = dims.copy()
        self.norm_w = List[Float32]()
        self.w_in = List[Float32]()
        self.conv_w = List[Float32]()
        self.conv_b = List[Float32]()
        self.dt_bias = List[Float32]()
        self.a_log = List[Float32]()
        self.d_skip = List[Float32]()
        self.gnorm_w = List[Float32]()
        self.w_out = List[Float32]()
