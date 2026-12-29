# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A Mamba-3 (SISO) block's profile constants, shape and host weights (split unchanged out of
mamba/checks/mamba3_fixture.mojo by lane w1083, 2026-12-28: mamba/mamba1_shape.mojo's note). A leaf: no import, no
state."""


# ===========================================================================
# Profile constants, contract section 3. Every one is a v1 pin: changing any
# of them is a v2, never a tuning knob (CHUNK_SIZE especially -- mamba2
# DEVIATION 783's standing inherited at the NEW value 64, contract 827/783).
# ===========================================================================

comptime M3_D_STATE = 128
"""N, the QK head dim. mamba3.py:47 default."""
comptime M3_EXPAND = 2
"""mamba3.py:48; d_inner = 2 * d_model."""
comptime M3_HEADDIM = 64
"""P, the V head dim. mamba3.py:49; nheads H = d_inner / headdim."""
comptime M3_NGROUPS = 1
"""G = num_bc_heads. mamba3.py:50, :95. B/C shared across heads by COPY;
rotation is PER HEAD, so post-rotation K/Q differ per head."""
comptime M3_CHUNK_SIZE = 64
"""Q. mamba3.py:64 default ("Recommended: 64 for SISO"). PART OF THE
ARITHMETIC -- mamba2 DEVIATION 783's standing inherited; CHUNK_SIZE_32 is
the falsifier at this value."""
comptime M3_NUM_ROPE_ANGLES = 32
"""R. rope_fraction 0.5 (mamba3.py:53, :98-103): split_tensor_size 64,
num_rope_angles 32; interleaved pairs 32..63 are UNROTATED (structural
cos=1/sin=0, DEVIATION 828)."""
comptime M3_RMS_EPS: Float32 = 1e-5
"""Both the block norm and the B/C norms (mamba3.py:126-127 overrides
rms_norm_ref's 1e-6 default). Bits 0x3727C5AC, contract section 3."""
comptime M3_A_FLOOR: Float32 = 1e-4
"""mamba3.py:57; the S5 clamp bound. Binds only when dd_A < -9999."""
comptime M3_PI: Float32 = 3.141592653589793
"""Float32(pi), bits 0x40490FDB -- pinned BY BITS (contract section 2a);
the check asserts the bits at startup so a literal drift is loud."""
comptime M3_TWO_PI: Float32 = 6.283185307179586
"""Float32(2*pi), bits 0x40C90FDB -- same pin, same startup assert."""


@fieldwise_init
struct Mamba3Dims(Copyable, Movable):
    """One block's shape. Everything below `d_model` is DERIVED from the
    profile constants (mamba3.py:92-107): `d_inner = expand * d_model`,
    `nheads = d_inner / headdim` (so d_model must be a multiple of 32),
    `d_in_proj = 2*d_inner + 2*G*N + 3*nheads + num_rope_angles` with
    column order z | x | B | C | dd_dt | dd_A | trap | angle
    (mamba3.py:106-107)."""

    var d_model: Int
    var d_inner: Int
    var nheads: Int

    @staticmethod
    def of(d_model: Int) raises -> Self:
        if d_model % (M3_HEADDIM // M3_EXPAND) != 0:
            raise Error(
                String("Mamba3Dims: d_model must be a multiple of ")
                + String(M3_HEADDIM // M3_EXPAND)
                + " so that nheads = 2*d_model/64 is whole; got "
                + String(d_model)
            )
        var di = M3_EXPAND * d_model
        return Self(d_model, di, di // M3_HEADDIM)

    def d_in_proj(self) -> Int:
        """Columns of in_proj.out (mamba3.py:107)."""
        return (
            2 * self.d_inner
            + 2 * M3_NGROUPS * M3_D_STATE
            + 3 * self.nheads
            + M3_NUM_ROPE_ANGLES
        )

    # Column offsets of the 8-way split (mamba3.py:106-107, :177-186).
    # The split is a COPY, not a seam.
    def col_z(self) -> Int:
        return 0

    def col_x(self) -> Int:
        return self.d_inner

    def col_b(self) -> Int:
        return 2 * self.d_inner

    def col_c(self) -> Int:
        return 2 * self.d_inner + M3_NGROUPS * M3_D_STATE

    def col_dt(self) -> Int:
        return 2 * self.d_inner + 2 * M3_NGROUPS * M3_D_STATE

    def col_a(self) -> Int:
        return self.col_dt() + self.nheads

    def col_trap(self) -> Int:
        return self.col_dt() + 2 * self.nheads

    def col_angle(self) -> Int:
        return self.col_dt() + 3 * self.nheads


struct Mamba3Weights(Copyable, Movable):
    """One block's parameters, host side, reference shapes, row-major.
    `in_proj`/`out_proj` carry no bias (mamba3.py:108, :157); there is no
    conv. `mimo_rank = 1` is squeezed out of the B/C bias shapes
    (mamba3.py:121-122 give [H, 1, N]; the SISO call squeezes, :256-257).

        norm_w   [d_model]           the BLOCK norm (block.py Block.forward)
        w_in     [d_in_proj, d_model]  in_proj.weight
        dt_bias  [nheads]            dt_bias (mamba3.py:117)
        bnorm_w  [d_state]           B_norm.weight (RMSNorm, eps 1e-5, :126)
        cnorm_w  [d_state]           C_norm.weight (:127)
        b_bias   [nheads, d_state]   B_bias (ones-init, :121)
        c_bias   [nheads, d_state]   C_bias (ones-init, :122)
        d_skip   [nheads]            D (:140)
        w_out    [d_model, d_inner]  out_proj.weight
    """

    var dims: Mamba3Dims
    var norm_w: List[Float32]
    var w_in: List[Float32]
    var dt_bias: List[Float32]
    var bnorm_w: List[Float32]
    var cnorm_w: List[Float32]
    var b_bias: List[Float32]
    var c_bias: List[Float32]
    var d_skip: List[Float32]
    var w_out: List[Float32]

    def __init__(out self, dims: Mamba3Dims):
        self.dims = dims.copy()
        self.norm_w = List[Float32]()
        self.w_in = List[Float32]()
        self.dt_bias = List[Float32]()
        self.bnorm_w = List[Float32]()
        self.cnorm_w = List[Float32]()
        self.b_bias = List[Float32]()
        self.c_bias = List[Float32]()
        self.d_skip = List[Float32]()
        self.w_out = List[Float32]()
