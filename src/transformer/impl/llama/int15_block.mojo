# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The block's products under `numeric_profile="fixed15_v1"`, inference only
(lane/lowbit-blocks, 2026-09-29).

    GEMM profile  mojolearn.identical.gemm.int15i64.v1
                  (`gemm/IDENTICAL_LOWBIT_CONTRACT.md` section 6)

WHAT RUNS HERE. The seven projections of a Llama-shaped block
(`q, k, v, o, gate, up, down`) and the score product S11 (`Q.K^T`, one call
per (batch, head), `k = head_dim`). Nothing else: the attention product
P.V (S19, `attn_context_kernel`) STAYS on fp32.v1's pinned ascending chain
in version 1 (the brief's section on P.V: under the per-row rule it would
depend on the key span, and decode would not equal prefill), and every
elementwise seam is the block's own.

WHICH VALUES EACH PRODUCT QUANTIZES (clause W-9). Every product is OP_NT and
each operand is quantized along that product's own contracted extent from
its float32 values:
  projection  `Y = X W^T`   X one scale per TOKEN over the input features;
                            W one scale per OUTPUT FEATURE over the input
                            features. W's planes are made ONCE (at load, by
                            the caller) and kept; X is quantized per call by
                            the PARALLEL quantizer (clause W-10).
  S11         `Q K^T`       one scale per QUERY over head_dim, one per KEY
                            over head_dim, both per call.
Every row's scale is a function of that row's own values and the integer sum
is exact (W-4, W-5), so a cell is a function of its own two rows: which
other tokens share the call cannot move it (batch invariance), and a key's
codes are the same whether it arrived in a prefill or a decode step (decode
equals prefill). Every plan of `identical_gemm_int15_planes_into` is the
same bits (W-8), so the dispatcher's choice per column is scheduling.

THE ENTRY POINTS are Lane C's (`gemm/checks/gemm_int15.mojo`):
`quantize_planes_int15_parallel_device` and
`identical_gemm_int15_planes_into`. This file adds no arithmetic.
"""

from max.gpu import block_dim, block_idx, thread_idx
from std.sys import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext

from core.step_phase import step_count_device_alloc, step_count_sync
from gemm.checks.gemm_int15 import (
    Int15QuantWorkspace,
    identical_gemm_int15_planes_into,
    quantize_planes_int15_parallel_device,
)
from gemm.checks.gemm_int15_heads import INT15_HEADS_MAX_L, identical_gemm_int15_heads_into
from gemm.checks.gemm_int15_tuned import (
    INT15_TUNED_AVAILABLE,
    Int15SumsWorkspace,
    identical_gemm_int15_tuned_into,
)
from gemm.checks.gemm_int8_mma_tuned import INT8_DECODE_AVAILABLE, INT8_DECODE_MAX_M
from gemm.contract import INT15_MAX_K
from transformer.numeric_profile_parts import NP_PART_SCORES, np_part_on

# WHICH PLAN (clause W-8, W-13: every plan is the same bits, so this is
# scheduling). By default `identical_gemm_int15_planes_into`: the reference
# unit plan on NVIDIA and AMD, Apple's float-unit plan above 2^28
# multiply-accumulates, the pieces plan elsewhere. Lane C's TUNED plan
# (`identical_gemm_int15_tuned_into`) is the arm
# `-D MOJOLEARN_LLAMA_INT15_TUNED=1` on a column with the int8 unit. MEASURED
# at the model (SmolLM2-360M, whole forward, 2026-09-29): the tuned plan was
# not faster on any box (4090 nvc2-0021 within noise; H100 nvc3-0043 prefill
# 0.71 to 0.72 of fp32_v1 against 0.64 to 0.68 on the reference plan; MI325X
# 0.93 to 0.94 against 0.85 to 0.89), so the reference plan is the default.
#
# THE DECODE ROWS (lane/lowbit-default, 2026-09-29). Where the column has
# Lane D's four-product decode kernel (NVIDIA, `m <= INT8_DECODE_MAX_M`),
# a product of at most that many rows takes the tuned entry, whose launcher
# dispatches that kernel with Lane C's epilogue fused; every other shape
# keeps the reference plan measured above. Same bits (W-13); the resident
# gate (tools/lowbit_default/resident_gate.py) holds the model to it.
# TOMBSTONE: MOJOLEARN_LLAMA_INT15_TUNED (LOSER: the tuned plan was not faster on any box, 4090 noise, H100 0.71-0.72 vs 0.64-0.68,
# MI325X 0.93-0.94 vs 0.85-0.89 of fp32_v1) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_LLAMA_INT15_TUNED.purge-neural.patch
comptime LLAMA_INT15_DECODE_TUNED = INT15_TUNED_AVAILABLE and INT8_DECODE_AVAILABLE


def llama_int15_plan_name() -> String:
    comptime if LLAMA_INT15_DECODE_TUNED:
        return "reference, tuned at m <= " + String(INT8_DECODE_MAX_M)
    else:
        return "reference"


def _llama_int15_gemm(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut ah: DeviceBuffer[DType.int8],
    mut al: DeviceBuffer[DType.int8],
    mut ea: DeviceBuffer[DType.int32],
    mut bh: DeviceBuffer[DType.int8],
    mut bl: DeviceBuffer[DType.int8],
    mut eb: DeviceBuffer[DType.int32],
    mut sums: Int15SumsWorkspace,
    m: Int,
    n: Int,
    k: Int,
) raises:
    """The plan choice above, one place for the projections and S11."""
    comptime if LLAMA_INT15_DECODE_TUNED:
        if m <= INT8_DECODE_MAX_M:
            identical_gemm_int15_tuned_into(ctx, c, ah, al, ea, bh, bl, eb, sums, m, n, k)
        else:
            identical_gemm_int15_planes_into(ctx, c, ah, al, ea, bh, bl, eb, m, n, k)
    else:
        identical_gemm_int15_planes_into(ctx, c, ah, al, ea, bh, bl, eb, m, n, k)

# The projections, in the binding's weight order (q, k, v, o, gate, up, down).
comptime LLAMA_PROJ_Q = 0
comptime LLAMA_PROJ_K = 1
comptime LLAMA_PROJ_V = 2
comptime LLAMA_PROJ_O = 3
comptime LLAMA_PROJ_GATE = 4
comptime LLAMA_PROJ_UP = 5
comptime LLAMA_PROJ_DOWN = 6
comptime LLAMA_PROJ_COUNT = 7


def _refuse_k(k: Int, what: String) raises:
    if k < 1 or k > INT15_MAX_K:
        raise Error(
            "llama int15: " + what + " contracts k=" + String(k)
            + ", outside [1, " + String(INT15_MAX_K)
            + "] (INT15_MAX_K, contract W-4); refused by name"
        )


struct Int15Planes(Copyable, Movable):
    """One weight kept as the profile stores it: the two int8 planes of its
    codes (`code = hi * 128 + lo`) and one int32 exponent per row, `rows x
    cols` with rows the output features and cols the contracted extent. A
    copy shares the device allocations (a `DeviceBuffer` copy is a handle)."""

    var hi: DeviceBuffer[DType.int8]
    var lo: DeviceBuffer[DType.int8]
    var e: DeviceBuffer[DType.int32]
    var rows: Int
    var cols: Int

    def __init__(
        out self,
        var hi: DeviceBuffer[DType.int8],
        var lo: DeviceBuffer[DType.int8],
        var e: DeviceBuffer[DType.int32],
        rows: Int,
        cols: Int,
    ) raises:
        if rows < 1 or cols < 1:
            raise Error("llama int15: a weight's planes need rows and cols >= 1")
        if len(hi) < rows * cols or len(lo) < rows * cols or len(e) < rows:
            raise Error(
                "llama int15: planes shorter than " + String(rows) + " x "
                + String(cols)
            )
        self.hi = hi^
        self.lo = lo^
        self.e = e^
        self.rows = rows
        self.cols = cols


def int15_planes_from_f32(
    ctx: DeviceContext,
    mut w: DeviceBuffer[DType.float32],
    rows: Int,
    cols: Int,
    mut quant: Int15QuantWorkspace,
) raises -> Int15Planes:
    """A float32 weight on the device, quantized row by row to planes by the
    PARALLEL quantizer. Synchronizes (the planes are kept)."""
    step_count_device_alloc()
    var hi = ctx.enqueue_create_buffer[DType.int8](rows * cols)
    step_count_device_alloc()
    var lo = ctx.enqueue_create_buffer[DType.int8](rows * cols)
    step_count_device_alloc()
    var e = ctx.enqueue_create_buffer[DType.int32](rows)
    quantize_planes_int15_parallel_device(ctx, hi, lo, e, w, quant, rows, cols, False)
    step_count_sync()
    ctx.synchronize()
    return Int15Planes(hi^, lo^, e^, rows, cols)


def int15_planes_placeholder(ctx: DeviceContext) raises -> Int15Planes:
    """One-row, one-column planes that no call reads: the slot of a
    projection that computes on fp32 under its parts mask (or the gate of an
    ungated MLP)."""
    step_count_device_alloc()
    var hi = ctx.enqueue_create_buffer[DType.int8](1)
    step_count_device_alloc()
    var lo = ctx.enqueue_create_buffer[DType.int8](1)
    step_count_device_alloc()
    var e = ctx.enqueue_create_buffer[DType.int32](1)
    return Int15Planes(hi^, lo^, e^, 1, 1)


struct LlamaInt15Weights(Copyable, Movable):
    """The block's products under its PARTS MASK (lane fixed15-parts-native,
    2026-11-25; `core/numeric_profile_parts.mojo`, resolved once at
    construction or load): the planes of each projection whose bit is set,
    and the attn_scores bit. A projection whose bit is clear has one-row
    placeholder planes that no call reads and computes on its float32
    weight (gemm.fp32.v1, `llama_proj`). Under an ungated MLP `gate` is a
    placeholder whatever its bit says. The projections' bits are the
    `LLAMA_PROJ_*` indices (bits 0..6 = NP_PART_Q..NP_PART_DOWN)."""

    var q: Int15Planes
    var k: Int15Planes
    var v: Int15Planes
    var o: Int15Planes
    var gate: Int15Planes
    var up: Int15Planes
    var down: Int15Planes
    var gated: Bool
    var parts: Int
    """The block's bits of the parts mask: projections 0..6, attn_scores 8."""

    def __init__(
        out self,
        var q: Int15Planes,
        var k: Int15Planes,
        var v: Int15Planes,
        var o: Int15Planes,
        var gate: Int15Planes,
        var up: Int15Planes,
        var down: Int15Planes,
        gated: Bool,
        parts: Int,
    ):
        self.q = q^
        self.k = k^
        self.v = v^
        self.o = o^
        self.gate = gate^
        self.up = up^
        self.down = down^
        self.gated = gated
        self.parts = parts

    @always_inline
    def on(self, which: Int) -> Bool:
        """Projection `which` (a `LLAMA_PROJ_*`) computes on its planes. The
        gate of an ungated MLP never does."""
        if which == LLAMA_PROJ_GATE and not self.gated:
            return False
        return np_part_on(self.parts, which)

    @always_inline
    def scores_on(self) -> Bool:
        """S11 computes under gemm.int15i64.v1."""
        return np_part_on(self.parts, NP_PART_SCORES)

    def get(self, which: Int) -> Int15Planes:
        if which == LLAMA_PROJ_Q:
            return self.q.copy()
        if which == LLAMA_PROJ_K:
            return self.k.copy()
        if which == LLAMA_PROJ_V:
            return self.v.copy()
        if which == LLAMA_PROJ_O:
            return self.o.copy()
        if which == LLAMA_PROJ_GATE:
            return self.gate.copy()
        if which == LLAMA_PROJ_UP:
            return self.up.copy()
        return self.down.copy()

    def check_shapes(
        self, d_model: Int, q_width: Int, kv_width: Int, intermediate: Int
    ) raises:
        """Each fixed15 projection's planes against the block's shapes, BY
        NAME: a transposed weight is a plausible buffer of the right size."""
        if self.on(LLAMA_PROJ_Q):
            _want(self.q, "q_proj", q_width, d_model)
        if self.on(LLAMA_PROJ_K):
            _want(self.k, "k_proj", kv_width, d_model)
        if self.on(LLAMA_PROJ_V):
            _want(self.v, "v_proj", kv_width, d_model)
        if self.on(LLAMA_PROJ_O):
            _want(self.o, "o_proj", d_model, q_width)
        if self.on(LLAMA_PROJ_GATE):
            _want(self.gate, "gate_proj", intermediate, d_model)
        if self.on(LLAMA_PROJ_UP):
            _want(self.up, "up_proj", intermediate, d_model)
        if self.on(LLAMA_PROJ_DOWN):
            _want(self.down, "down_proj", d_model, intermediate)


def _want(p: Int15Planes, name: String, rows: Int, cols: Int) raises:
    if p.rows != rows or p.cols != cols:
        raise Error(
            "llama int15: " + name + " planes are " + String(p.rows) + " x "
            + String(p.cols) + ", the block wants " + String(rows) + " x "
            + String(cols)
        )
    _refuse_k(cols, name)


struct LlamaInt15Stage(Movable):
    """The per-call scratch of the profile on ONE in-order context: the left
    operand's planes and exponents, the right operand's (S11 only; a
    projection's right operand is the kept weight), and the parallel
    quantizer's chunk maxima. Grown on demand; growth drains the context
    first, as `Int15Workspace` does."""

    var ah: DeviceBuffer[DType.int8]
    var al: DeviceBuffer[DType.int8]
    var ea: DeviceBuffer[DType.int32]
    var bh: DeviceBuffer[DType.int8]
    var bl: DeviceBuffer[DType.int8]
    var eb: DeviceBuffer[DType.int32]
    var quant: Int15QuantWorkspace
    var sums: Int15SumsWorkspace
    #: every head's query rows, head-major (`llama_int15_scores_heads`)
    var qall: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext) raises:
        step_count_device_alloc()
        self.ah = ctx.enqueue_create_buffer[DType.int8](1)
        step_count_device_alloc()
        self.al = ctx.enqueue_create_buffer[DType.int8](1)
        step_count_device_alloc()
        self.ea = ctx.enqueue_create_buffer[DType.int32](1)
        step_count_device_alloc()
        self.bh = ctx.enqueue_create_buffer[DType.int8](1)
        step_count_device_alloc()
        self.bl = ctx.enqueue_create_buffer[DType.int8](1)
        step_count_device_alloc()
        self.eb = ctx.enqueue_create_buffer[DType.int32](1)
        self.quant = Int15QuantWorkspace(ctx)
        self.sums = Int15SumsWorkspace(ctx)
        step_count_device_alloc()
        self.qall = ctx.enqueue_create_buffer[DType.float32](1)

    def ensure_q(mut self, ctx: DeviceContext, n: Int) raises:
        if n > len(self.qall):
            step_count_sync()
            ctx.synchronize()
            step_count_device_alloc()
            self.qall = ctx.enqueue_create_buffer[DType.float32](n)

    def ensure_a(mut self, ctx: DeviceContext, codes: Int, rows: Int) raises:
        if codes > len(self.ah) or rows > len(self.ea):
            step_count_sync()
            ctx.synchronize()
            if codes > len(self.ah):
                step_count_device_alloc()
                self.ah = ctx.enqueue_create_buffer[DType.int8](codes)
                step_count_device_alloc()
                self.al = ctx.enqueue_create_buffer[DType.int8](codes)
            if rows > len(self.ea):
                step_count_device_alloc()
                self.ea = ctx.enqueue_create_buffer[DType.int32](rows)

    def ensure_b(mut self, ctx: DeviceContext, codes: Int, rows: Int) raises:
        if codes > len(self.bh) or rows > len(self.eb):
            step_count_sync()
            ctx.synchronize()
            if codes > len(self.bh):
                step_count_device_alloc()
                self.bh = ctx.enqueue_create_buffer[DType.int8](codes)
                step_count_device_alloc()
                self.bl = ctx.enqueue_create_buffer[DType.int8](codes)
            if rows > len(self.eb):
                step_count_device_alloc()
                self.eb = ctx.enqueue_create_buffer[DType.int32](rows)


def llama_int15_proj(
    ctx: DeviceContext,
    mut st: LlamaInt15Stage,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    w: Int15Planes,
    m: Int,
    n: Int,
    k: Int,
) raises:
    """`C[m x n] = X[m x k] . W[n x k]^T` under the profile: X quantized per
    token by the parallel quantizer, W's kept planes. Asynchronous except
    where Lane C's dispatcher waits (clause W-14, Apple)."""
    if w.rows != n or w.cols != k:
        raise Error(
            "llama int15: a projection of " + String(n) + " x " + String(k)
            + " was handed planes of " + String(w.rows) + " x " + String(w.cols)
        )
    _refuse_k(k, "a projection")
    st.ensure_a(ctx, m * k, m)
    quantize_planes_int15_parallel_device(ctx, st.ah, st.al, st.ea, a, st.quant, m, k, False)
    var bh = w.hi.copy()
    var bl = w.lo.copy()
    var eb = w.e.copy()
    _llama_int15_gemm(ctx, c, st.ah, st.al, st.ea, bh, bl, eb, st.sums, m, n, k)


def llama_int15_scores(
    ctx: DeviceContext,
    mut st: LlamaInt15Stage,
    mut c: DeviceBuffer[DType.float32],
    mut q: DeviceBuffer[DType.float32],
    mut kmat: DeviceBuffer[DType.float32],
    l: Int,
    s: Int,
    hd: Int,
) raises:
    """S11 under the profile, one (batch, head): `C[l x s] = Q[l x hd] .
    K[s x hd]^T`, one scale per query and one per key, each over head_dim,
    both quantized here by the parallel quantizer."""
    _refuse_k(hd, "the score product (head_dim)")
    st.ensure_a(ctx, l * hd, l)
    st.ensure_b(ctx, s * hd, s)
    quantize_planes_int15_parallel_device(ctx, st.ah, st.al, st.ea, q, st.quant, l, hd, False)
    quantize_planes_int15_parallel_device(ctx, st.bh, st.bl, st.eb, kmat, st.quant, s, hd, False)
    _llama_int15_gemm(ctx, c, st.ah, st.al, st.ea, st.bh, st.bl, st.eb, st.sums, l, s, hd)


# ===========================================================================
# S11 FOR EVERY (batch, head) AT ONCE (lane/lowbit-default, 2026-09-29).
# At the decode rows the per-head loop was a gather, two quantizer launches,
# a product and a scatter per head. Here: one gather of every head's query
# rows (head-major), ONE quantizer launch over all of them and ONE over every
# kv head's key rows (a row's code and exponent are functions of that row
# alone, W-1/W-2, so this is each head's quantization), and ONE product
# launch (`identical_gemm_int15_heads_into`) that stores each cell through
# the profile's epilogue straight into `[B, n_heads, L, S]`. The same bits
# as the per-head loop; `gemm_int15_heads_check.mojo` and the resident gate
# hold it to that.
# ===========================================================================


def gather_q_heads_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    q_rope: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    l_in: Int32,
    nh_in: Int32,
    hd_in: Int32,
):
    """`gather_q_head_kernel` for every (batch, head): `q_rope` `[B, L, nh,
    hd]` into `[B, nh, L, hd]`. A COPY."""
    var l = Int(l_in)
    var nh = Int(nh_in)
    var hd = Int(hd_in)
    var n = Int(b_in) * nh * l * hd
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return
    var d = i % hd
    var r = i // hd  # (bb * nh + h) * l + t
    var t = r % l
    var bh = r // l
    var h = bh % nh
    var bb = bh // nh
    dst.unsafe_store(i, q_rope.unsafe_load((bb * l + t) * nh * hd + h * hd + d))


def llama_int15_scores_heads(
    ctx: DeviceContext,
    mut st: LlamaInt15Stage,
    mut scores: DeviceBuffer[DType.float32],
    mut q_rope: DeviceBuffer[DType.float32],
    mut k_rows: DeviceBuffer[DType.float32],
    b: Int,
    nh: Int,
    nkv: Int,
    l: Int,
    s: Int,
    hd: Int,
) raises:
    """S11 under the profile for every (batch, head): `scores[bb, h] (l x s)
    = Q[bb, h] . K[bb, h // n_rep]^T`, `k_rows` the `[B, nkv, S, hd]` rows
    the per-head loop gathers its keys from. `l <= INT15_HEADS_MAX_L`."""
    _refuse_k(hd, "the score product (head_dim)")
    var ra = b * nh * l
    var rb = b * nkv * s
    st.ensure_q(ctx, ra * hd)
    st.ensure_a(ctx, ra * hd, ra)
    st.ensure_b(ctx, rb * hd, rb)
    ctx.enqueue_function[gather_q_heads_kernel](
        st.qall.unsafe_ptr(), q_rope.unsafe_ptr(),
        Int32(b), Int32(l), Int32(nh), Int32(hd),
        grid_dim=((ra * hd + 255) // 256, 1, 1),
        block_dim=(256, 1, 1),
    )
    quantize_planes_int15_parallel_device(ctx, st.ah, st.al, st.ea, st.qall, st.quant, ra, hd, False)
    quantize_planes_int15_parallel_device(ctx, st.bh, st.bl, st.eb, k_rows, st.quant, rb, hd, False)
    identical_gemm_int15_heads_into(
        ctx, scores, st.ah, st.al, st.ea, st.bh, st.bl, st.eb, b, nh, nkv, l, s, hd
    )
