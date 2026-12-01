# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Lane nlme-bits-1 (2026-11-30): which form of "a jet's value returned and stored" loses its low byte on the device.

THE DEFECT IT DECIDES. On the NVIDIA L40S the nlme device column stores some predictions with the float's low byte
replaced by the truncated value (host 0x4099E747 = 4.809482, device 0x4099E704; nlme_device_check's probe and
tools/ops/nlme_side_diff.py, 2026-11-30): the first-order `SubjectDose.record(...).v` stored by
nlme/diagnostics.mojo:72-76 and nlme/subject.mojo `_f0_pass`, while the second-order store of `_store_projection`
is exact. The source holds no byte store; the lead is a padded struct (`JetN[K, 1]`: a Float32 then 28 bytes of
padding before its SIMD lanes) returned by value and its `.v` stored.

Every test runs ONE body on the device (one thread per input) and on the host (host_parallelize over the inputs),
over x_i = 1 + 0.37 i (i < 700: 1 .. 260) and a few negatives and values below 1; each body stores a value-dependent
Float32 (x exp(-0.001 x), through the family's pinned jet ops) into a global Float32 buffer. A test prints the count
of differing words, the first differing index with both words in hex, and how many differing device words have
their low byte equal to trunc(host value); it passes when every device word equals the host word. Variants:

    V0  the real path: nlme/pk.mojo pk_modes + SubjectDose[K, 1, False] on a one-dose record, `record(...).v`
        stored as nlme/diagnostics.mojo:72 does (the `x if ok else nan32()` select), at widths MK, MK3, MKX
    V1  a plain `def` method of a struct holding Int32 / Bool fields returning JetN[MK, 1], `.v` stored
    V2  V1 with `@always_inline`         V3  V1 with `@no_inline`
    V4  the result written through a `mut dst: JetN[MK, 1]` parameter (no struct return), `.v` stored
    V5  the method returns only the Float32
    V6  V1 with `.v` copied to a local and passed through `ftz` before the store
    V7  V1 with an unpadded jet-shaped struct (the value in its own SIMD[float32, 8], lane 0 stored)
    V8  V1 at second order (S = True: the shape `_store_projection` stores exactly in production)
    V9  V1 stored by the select `buf[i] = rec(...).v if ok else nan32()` (ok a runtime Bool read from memory);
        V9b the same with an if / else statement
    V3b `@no_inline` writing through `mut dst` (the form the product uses since this run)
    V3, V3c KNOWN-COMPILER-DEFECT: `@no_inline` returning JetN / ModesN by value; they PASS while the device words
        differ (printing COMPILER DEFECT STILL PRESENT) and FAIL once they agree (the defect is gone)
    (the first T3 tests, whose operands were built with called third-order ops, are superseded by `test_t3c_*`)

Decided on the L40S, job nvc-measure-20261130T151858Z-06478d: only V3 failed (702 of 705 words, 701 with the low
byte == trunc(value)); V0 (every width), V1, V2, V4 .. V9b passed.

Round 2 (job nvc-measure-20261130T152846Z-7416ec): V3b and every T3 test failed like V3, so a padded JetN crossing ANY
`@no_inline` boundary (argument or `mut dst`) loses the low byte of v. N1 .. N9 compare every word of the result per
field across such a crossing: N1 v in its own SIMD[f32, 8]; N2 seven explicit pads; N3 v last; N4 v as SIMD[f32, 1];
N5 v as scalar arguments and Float32 return (the rest through `mut dst`); N6 flat word buffers; N7 scalar control;
N8 JetN by value as arguments only; N9 ModesN through `mut dst` with its value words returned as SIMD lanes.

Round 3 (job nvc-measure-20261130T154712Z-dc4855): N1 - N4, N6 - N9 exact in every word; N5 (the real, implicitly
padded JetN) lost the first lane of d and h. The product JetN now has no implicit padding (nlme/jet.mojo), so V3, V3b,
V3c and N5 run on TEST-LOCAL copies of the old padded layouts as KNOWN-COMPILER-DEFECT tests, and `test_real_jet_*`
pass the real JetN at every (width, order) through a `@no_inline` identity, every word compared.

Round 4 (job nvc-measure-20261130T162952Z-bad5d6): the real JetN crossed intact at every width and order; the
test-local padded copies no longer reproduced, so padding alone was NOT the trigger and V3, V3b, V3c and N5 are now
plain exactness tests. The `test_t3c_*` tests build third-order operands by exact loads only and test each op
called and inline, and the trace pass's helpers inline.

The failing set names the trigger; the passing variants name the fix. NC_FILTER name: jet_return_device_check.
"""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu import block_dim, block_idx, thread_idx
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from checks.numerics import ftz
from checks.native_tests.testsuite_cases import require
from nlme.arith import ad, ml, dv, nan32
from std.sys.info import size_of
from nlme.jet import (
    JetN, jconst, jvar, jexp, jscale, jmul, jadd, jsub, jrecip, jchain, jsqrt, jdiv, jet_layout_exact, _jadd_body,
    JetWords, jet_load_words, jet_store_words,
    _jsub_body, _jscale_body, _jmul_body, _jchain_body, NlmeArena, JetSlots,
    _jadd_called, _jsub_called, _jscale_called, _jmul_called, _jchain_called, _jop_unrolled,
    _OP_JADD, _OP_JSUB, _OP_JSCALE, _OP_JMUL, _OP_JCHAIN,
)
from nlme.layout import (
    h3ixk, MC, METHOD_LAPLACE, ERROR_COMBINED, T3, T3K3, MK, MK3, MKX, MODEL_ONE_CMT, RF_STRIDE, RI_STRIDE, RF_TIME,
    RF_AMT, RI_EVID, RI_CMT,
)
from nlme.pk import pk_modes, SubjectDose, ModesN, _pk_modes_body, NlmeArenaLayout, _no_modes
from nlme.subject import ObsTerms, _third_l, _sig_b
from nlme.small_linalg import Vec8, mat5_zero
from nlme.spec import NF, NI, Spec, SubjectParams, IVec8
from nlme.host_backend import _fp, _ip, host_task_arena
from nlme.device_backend import _NLME_CTX_SLOT, nlme_thread_arena, NlmeLocalWords
from checks.native_tests.kit import upload_into

comptime _N_GRID = 700
comptime _N = _N_GRID + 5
comptime _TPB = 64


@always_inline
def _jet_of[S: Bool](x: Float32, lam: Float32) -> JetN[MK, 1]:
    """x exp(lam x) as a first- (S False) or second-order (S True) jet in x: a value-dependent float with non-trivial
    low bytes, through the family's pinned jet ops."""
    var a = jvar[MK, 1](x, 0)
    return jmul[S](a, jexp[S](jscale[S](a, lam)))


@fieldwise_init
struct _PadJetN[K: Int, T: Int](ImplicitlyCopyable, Movable):
    """The OLD JetN layout, kept test-local for V3 / V3b / N5 (exactness tests since round 4): a Float32 at 0,
    then 28 bytes of
    implicit padding before the 32-byte vector."""
    comptime HW = 16 if Self.K <= 5 else (32 if Self.K <= 7 else 64)
    var v: Float32
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, Self.HW]
    var t: SIMD[DType.float32, Self.T]


@always_inline
def _t1(t: SIMD[DType.float32, 16]) -> SIMD[DType.float32, 1]:
    """Lane 0 of JetN[MK, 1].t (16 lanes at T = 1 since the no-padding layout) as a test struct's one-lane `t`."""
    return SIMD[DType.float32, 1](t[0])


@always_inline
def _t1(t: SIMD[DType.float32, 1]) -> SIMD[DType.float32, 1]:
    """A test struct's one-lane `t` unchanged (the overload for the one-lane fields)."""
    return t


@always_inline
def _pad_of(j: JetN[MK, 1]) -> _PadJetN[MK, 1]:
    return _PadJetN[MK, 1](j.v, j.d, j.h, _t1(j.t))


@always_inline
def _jet_of_pad(p: _PadJetN[MK, 1]) -> JetN[MK, 1]:
    var r = jconst[MK, 1](p.v)
    r.d = p.d
    r.h = p.h
    r.t[0] = p.t[0]
    return r


@fieldwise_init
struct _PadModes(Copyable, Movable):
    """The OLD ModesN layout (the count first, then the padded jets), test-local for V3c."""
    var n: Int
    var a: Array[_PadJetN[MK, 1], 3]
    var l: Array[_PadJetN[MK, 1], 3]


@fieldwise_init
struct _JetFlat(ImplicitlyCopyable, Movable):
    """A jet-shaped struct with no implicit padding: the value in its own 8-lane SIMD (lane 0)."""
    var v: SIMD[DType.float32, 8]
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, 16]
    var t: SIMD[DType.float32, 1]


@fieldwise_init
struct _Holder(ImplicitlyCopyable, Movable):
    """A struct holding narrow integer fields beside a Float32, as the engine's state does."""
    var code: Int32
    var flag: Bool
    var lam: Float32

    def rec_plain(self, x: Float32) -> JetN[MK, 1]:
        if self.flag and self.code < Int32(0):
            return jconst[MK, 1](Float32(0.0))
        return _jet_of[False](x, self.lam)

    @always_inline
    def rec_inline(self, x: Float32) -> JetN[MK, 1]:
        if self.flag and self.code < Int32(0):
            return jconst[MK, 1](Float32(0.0))
        return _jet_of[False](x, self.lam)

    @no_inline
    def rec_called(self, x: Float32) -> _PadJetN[MK, 1]:
        if self.flag and self.code < Int32(0):
            return _pad_of(jconst[MK, 1](Float32(0.0)))
        return _pad_of(_jet_of[False](x, self.lam))

    @no_inline
    def rec_called_into(self, x: Float32, mut dst: _PadJetN[MK, 1]):
        if self.flag and self.code < Int32(0):
            dst = _pad_of(jconst[MK, 1](Float32(0.0)))
            return
        dst = _pad_of(_jet_of[False](x, self.lam))

    @no_inline
    def rec_modes_called(self, x: Float32) -> _PadModes:
        var pv = SIMD[DType.float32, 8](0.0)
        pv[0] = Float32(0.1)
        pv[1] = dv(Float32(100.0), x)
        if self.flag and self.code < Int32(0):
            pv[1] = Float32(1.0)
        var m = pk_modes[False, MK, 1](MODEL_ONE_CMT, False, pv)
        var z = _pad_of(jconst[MK, 1](Float32(0.0)))
        var out_m = _PadModes(m.n, Array[_PadJetN[MK, 1], 3](fill=z), Array[_PadJetN[MK, 1], 3](fill=z))
        for i in range(3):
            out_m.a[i] = _pad_of(m.a[i])
            out_m.l[i] = _pad_of(m.l[i])
        return out_m^

    def rec_into(self, x: Float32, mut dst: JetN[MK, 1]):
        if self.flag and self.code < Int32(0):
            dst = jconst[MK, 1](Float32(0.0))
            return
        dst = _jet_of[False](x, self.lam)

    def rec_value(self, x: Float32) -> Float32:
        if self.flag and self.code < Int32(0):
            return Float32(0.0)
        return _jet_of[False](x, self.lam).v

    def rec_flat(self, x: Float32) -> _JetFlat:
        var j = _jet_of[False](x, self.lam)
        if self.flag and self.code < Int32(0):
            j = jconst[MK, 1](Float32(0.0))
        return _JetFlat(SIMD[DType.float32, 8](j.v), j.d, SIMD[DType.float32, 16](0.0), _t1(j.t))

    def rec_second(self, x: Float32) -> JetN[MK, 1]:
        if self.flag and self.code < Int32(0):
            return jconst[MK, 1](Float32(0.0))
        return _jet_of[True](x, self.lam)


@always_inline
def _v0_store[K: Int](x: Float32, ok: Bool, rf: NF, ri: NI, dst: NF, i: Int, ar: NlmeArena):
    """The production path of nlme/diagnostics.mojo:66-76 at width K: one-compartment modes at CL = 0.1,
    V = 100 / x (so the concentration after the dose of 100 at t = 1 is x exp(-0.001 x)), the dosing engine over
    the two rows (the dose, the observation), the observation's `record(...).v` stored through the same select.
    Lane nlme-gpu-frame-1: the run's state in the thread's workspace `ar`, as the subject bodies keep it."""
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = Float32(0.1)
    pv[1] = dv(Float32(100.0), x)
    var dose = SubjectDose[K, 1, False](MODEL_ONE_CMT, pv, ar, 0, rf, ri, 0, 2, True)
    var f = dose.jet()
    dose.record(rf, ri, 0, True, f)
    dose.record(rf, ri, 1, True, f)
    dst[i] = f.v if ok else nan32()


@always_inline
def _body[V: Int, K: Int](xs: NF, flags: NI, rf: NF, ri: NI, dst: NF, i: Int, ar: NlmeArena):
    """Variant V's store of input i (module note); the device kernel and the host task run this one body (`ar`: the
    input's workspace, read by V0)."""
    var x = xs[i]
    var ok = flags[i] != Int32(0)
    var h = _Holder(Int32(i), ok, Float32(-0.001))
    comptime if V == 0:
        _v0_store[K](x, ok, rf, ri, dst, i, ar)
    comptime if V == 1:
        dst[i] = h.rec_plain(x).v
    comptime if V == 2:
        dst[i] = h.rec_inline(x).v
    comptime if V == 3:
        dst[i] = h.rec_called(x).v
    comptime if V == 4:
        var j = jconst[MK, 1](Float32(0.0))
        h.rec_into(x, j)
        dst[i] = j.v
    comptime if V == 5:
        dst[i] = h.rec_value(x)
    comptime if V == 6:
        var f = h.rec_plain(x)
        var pv: Float32 = f.v
        dst[i] = ftz(pv)
    comptime if V == 7:
        dst[i] = h.rec_flat(x).v[0]
    comptime if V == 8:
        dst[i] = h.rec_second(x).v
    comptime if V == 9:
        dst[i] = h.rec_plain(x).v if ok else nan32()
    comptime if V == 10:
        if ok:
            dst[i] = h.rec_plain(x).v
        else:
            dst[i] = nan32()
    comptime if V == 11:
        var j = _pad_of(jconst[MK, 1](Float32(0.0)))
        h.rec_called_into(x, j)
        dst[i] = j.v
    comptime if V == 12:
        dst[i] = h.rec_modes_called(x).a[0].v


def _jet_kernel[V: Int, K: Int](xs: NF, flags: NI, rf: NF, ri: NI, dst: NF, n: Int32, arena: NF):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    _body[V, K](xs, flags, rf, ri, dst, i, nlme_thread_arena[K](arena, Int(n), i, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def _inputs() -> List[Float32]:
    var xs = List[Float32](capacity=_N)
    for i in range(_N_GRID):
        xs.append(Float32(1.0) + Float32(0.37) * Float32(i))
    var extra: List[Float32] = [-3.5, -0.75, 0.25, 0.5, 0.9]
    for i in range(len(extra)):
        xs.append(extra[i])
    return xs^


def _run[V: Int, K: Int](name: String, expect_defect: Bool = False) raises:
    """`expect_defect`: a KNOWN-COMPILER-DEFECT test (a by-value struct return from a `@no_inline` function, the form
    the product no longer uses): it passes while the device words differ and fails once they agree, so the suite is
    green on a correct product and says when the compiler is fixed."""
    var n = _N
    var xs = _inputs()
    var flags = List[Int32](length=n, fill=Int32(1))
    for i in range(0, n, 50):
        flags[i] = Int32(0)
    # the two records of V0: a dose of 100 into CMT 1 at t = 0, an observation at t = 1
    var rf = List[Float32](length=2 * RF_STRIDE, fill=Float32(0.0))
    rf[RF_AMT] = Float32(100.0)
    rf[RF_STRIDE + RF_TIME] = Float32(1.0)
    var ri = List[Int32](length=2 * RI_STRIDE, fill=Int32(0))
    ri[RI_EVID] = Int32(1)
    ri[RI_CMT] = Int32(1)
    # host: the same body, one task per input
    var host = List[Float32](length=n, fill=Float32(0.0))
    var xp = _fp(xs)
    var fp = _ip(flags)
    var rp = _fp(rf)
    var ip = _ip(ri)
    var hp = _fp(host)
    # lane nlme-gpu-frame-1: each input's workspace (V0 runs the dosing engine in it), a host block per task
    comptime AW = NlmeArenaLayout[K].WORDS
    var harena = List[Float32](length=n * AW, fill=Float32(0.0))
    var hap = _fp(harena)

    def task(i: Int) {imm xp, imm fp, imm rp, imm ip, imm hp, imm hap}:
        _body[V, K](xp, fp, rp, ip, hp, i, host_task_arena[K](hap + i * AW))

    host_parallelize(task, n)
    # device: one thread per input
    var ctx = process_ctx[_NLME_CTX_SLOT]()
    var d_x = ctx.enqueue_create_buffer[DType.float32](n)
    var d_f = ctx.enqueue_create_buffer[DType.int32](n)
    var d_rf = ctx.enqueue_create_buffer[DType.float32](2 * RF_STRIDE)
    var d_ri = ctx.enqueue_create_buffer[DType.int32](2 * RI_STRIDE)
    var d_out = ctx.enqueue_create_buffer[DType.float32](n)
    var d_ar = ctx.enqueue_create_buffer[DType.float32](n * AW)
    upload_into(ctx, d_x, xs)
    upload_into(ctx, d_f, flags)
    upload_into(ctx, d_rf, rf)
    upload_into(ctx, d_ri, ri)
    var px: NF = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pf: NI = d_f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var prf: NF = d_rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pri: NI = d_ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var po: NF = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var par: NF = d_ar.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_jet_kernel[V, K]](
        px, pf, prf, pri, po, Int32(n), par,
        grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    var dev = List[Float32](length=n, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=dev.unsafe_ptr(), src_buf=d_out)
    ctx.synchronize()
    # every buffer named after the synchronize (AGENTS.md part 6: a queued launch still reads them)
    _ = d_ar^
    _ = harena^
    _ = d_x^
    _ = d_f^
    _ = d_rf^
    _ = d_ri^
    _ = d_out^
    _ = xs^
    _ = flags^
    _ = rf^
    _ = ri^
    var differ = 0
    var trunc_byte = 0
    var first = -1
    for i in range(n):
        var wh = bitcast[DType.uint32](host[i])
        var wd = bitcast[DType.uint32](dev[i])
        if wh == wd:
            continue
        differ += 1
        if first < 0:
            first = i
        if host[i] == host[i]:
            var tv = Int(host[i])
            if (wd & UInt32(0xFF)) == UInt32(tv & 0xFF):
                trunc_byte += 1
    var line = "jet return " + name + ": " + String(differ) + " of " + String(n) + " words differ"
    if first >= 0:
        line += ("; first @" + String(first) + " host " + hex(bitcast[DType.uint32](host[first])) + " ("
                 + String(host[first]) + ") device " + hex(bitcast[DType.uint32](dev[first])) + " ("
                 + String(dev[first]) + "); device low byte == trunc(value) in " + String(trunc_byte) + " of "
                 + String(differ))
    if expect_defect:
        if differ > 0:
            print(line + " -- COMPILER DEFECT STILL PRESENT")
        require(differ > 0, line + " -- defect gone: by-value return from @no_inline is safe again")
        return
    print(line)
    require(differ == 0, line)


# ------------------------------------------------------------------------------------------------ the N round
# Lane nlme-bits-1, second round (job nvc-measure-20261130T152846Z-7416ec): V3b (`@no_inline` writing JetN through
# `mut dst`) failed like V3, so the trigger is a padded JetN crossing a `@no_inline` boundary, not the return. Each N
# test runs a `@no_inline` callee (a * b at second order, T = 1) from the kernel and compares EVERY word of the result
# (v, the 8 d lanes, the 16 h lanes, t) against the host, field by field.

comptime _W = 26   # v, d[8], h[16], t[1]


@fieldwise_init
struct _JN1(ImplicitlyCopyable, Movable):
    """No implicit padding: v as lane 0 of its own SIMD[float32, 8]."""
    var v: SIMD[DType.float32, 8]
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, 16]
    var t: SIMD[DType.float32, 1]


@fieldwise_init
struct _JN2(ImplicitlyCopyable, Movable):
    """JetN's shape with seven explicit Float32 pad fields after v."""
    var v: Float32
    var p1: Float32
    var p2: Float32
    var p3: Float32
    var p4: Float32
    var p5: Float32
    var p6: Float32
    var p7: Float32
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, 16]
    var t: SIMD[DType.float32, 1]


@fieldwise_init
struct _JN3(ImplicitlyCopyable, Movable):
    """The SIMD fields first, v last."""
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, 16]
    var t: SIMD[DType.float32, 1]
    var v: Float32


@fieldwise_init
struct _JN4(ImplicitlyCopyable, Movable):
    """v as SIMD[float32, 1]."""
    var v: SIMD[DType.float32, 1]
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, 16]
    var t: SIMD[DType.float32, 1]


@always_inline
def _jet_back(v: Float32, d: SIMD[DType.float32, 8], h: SIMD[DType.float32, 16],
              t: SIMD[DType.float32, 1]) -> JetN[MK, 1]:
    var r = jconst[MK, 1](v)
    r.d = d
    r.h = h
    r.t[0] = t[0]
    return r


@no_inline
def _n1_called(a: _JN1, b: _JN1, mut dst: _JN1):
    var r = jmul[True](_jet_back(a.v[0], a.d, a.h, _t1(a.t)), _jet_back(b.v[0], b.d, b.h, _t1(b.t)))
    dst = _JN1(SIMD[DType.float32, 8](r.v), r.d, r.h, _t1(r.t))


@no_inline
def _n2_called(a: _JN2, b: _JN2, mut dst: _JN2):
    var r = jmul[True](_jet_back(a.v, a.d, a.h, _t1(a.t)), _jet_back(b.v, b.d, b.h, _t1(b.t)))
    var z = Float32(0.0)
    dst = _JN2(r.v, z, z, z, z, z, z, z, r.d, r.h, _t1(r.t))


@no_inline
def _n3_called(a: _JN3, b: _JN3, mut dst: _JN3):
    var r = jmul[True](_jet_back(a.v, a.d, a.h, _t1(a.t)), _jet_back(b.v, b.d, b.h, _t1(b.t)))
    dst = _JN3(r.d, r.h, _t1(r.t), r.v)


@no_inline
def _n4_called(a: _JN4, b: _JN4, mut dst: _JN4):
    var r = jmul[True](_jet_back(a.v[0], a.d, a.h, _t1(a.t)), _jet_back(b.v[0], b.d, b.h, _t1(b.t)))
    dst = _JN4(SIMD[DType.float32, 1](r.v), r.d, r.h, _t1(r.t))


@no_inline
def _n5_called(a: _PadJetN[MK, 1], b: _PadJetN[MK, 1], av: Float32, bv: Float32, mut dst: _PadJetN[MK, 1]) -> Float32:
    """The OLD padded jet (test-local) for d / h / t; v crosses as scalars both ways (a.v, b.v ignored)."""
    var a2 = _jet_of_pad(a)
    a2.v = av
    var b2 = _jet_of_pad(b)
    b2.v = bv
    var r = jmul[True](a2, b2)
    dst = _pad_of(r)
    return r.v


@always_inline
def _pack(j: JetN[MK, 1], p: NF):
    p[0] = j.v
    comptime for k in range(8):
        p[1 + k] = j.d[k]
    comptime for k in range(16):
        p[9 + k] = j.h[k]
    p[25] = j.t[0]


@always_inline
def _unpack(p: NF) -> JetN[MK, 1]:
    var r = jconst[MK, 1](p[0])
    comptime for k in range(8):
        r.d[k] = p[1 + k]
    comptime for k in range(16):
        r.h[k] = p[9 + k]
    r.t[0] = p[25]
    return r


@no_inline
def _n6_called(pa: NF, pb: NF, pr: NF):
    _pack(jmul[True](_unpack(pa), _unpack(pb)), pr)


@no_inline
def _n7_called(x: Float32, y: Float32) -> Float32:
    return ml(x, y)


@no_inline
def _n8_called(var a: JetN[MK, 1], var b: JetN[MK, 1]) -> Float32:
    return jmul[True](a, b).v


@no_inline
def _n9_called(pv: SIMD[DType.float32, 8], mut dst: ModesN[MK, 1]) -> SIMD[DType.float32, 8]:
    """ModesN through `mut dst`, every mode's value word returned as a lane (a[i] at i, l[i] at 4 + i)."""
    var m = pk_modes[True, MK, 1](MODEL_ONE_CMT, False, pv)
    var vs = SIMD[DType.float32, 8](0.0)
    for i in range(ModesN[MK, 1].NM):
        vs[i] = m.a[i].v
        vs[4 + i] = m.l[i].v
    dst = m^
    return vs


@always_inline
def _n_result[V: Int](x: Float32) -> JetN[MK, 1]:
    """Variant V's a * b (or N9's first mode) after the `@no_inline` crossing."""
    var a = jvar[MK, 1](x, 0)
    var b = jexp[True](jscale[True](a, Float32(-0.001)))
    comptime if V == 1:
        var r = _JN1(SIMD[DType.float32, 8](0.0), SIMD[DType.float32, 8](0.0), SIMD[DType.float32, 16](0.0),
                     SIMD[DType.float32, 1](0.0))
        _n1_called(_JN1(SIMD[DType.float32, 8](a.v), a.d, a.h, _t1(a.t)),
                   _JN1(SIMD[DType.float32, 8](b.v), b.d, b.h, _t1(b.t)), r)
        return _jet_back(r.v[0], r.d, r.h, _t1(r.t))
    comptime if V == 2:
        var z = Float32(0.0)
        var r = _JN2(z, z, z, z, z, z, z, z, SIMD[DType.float32, 8](0.0), SIMD[DType.float32, 16](0.0),
                     SIMD[DType.float32, 1](0.0))
        _n2_called(_JN2(a.v, z, z, z, z, z, z, z, a.d, a.h, _t1(a.t)),
                   _JN2(b.v, z, z, z, z, z, z, z, b.d, b.h, _t1(b.t)), r)
        return _jet_back(r.v, r.d, r.h, _t1(r.t))
    comptime if V == 3:
        var r = _JN3(SIMD[DType.float32, 8](0.0), SIMD[DType.float32, 16](0.0), SIMD[DType.float32, 1](0.0),
                     Float32(0.0))
        _n3_called(_JN3(a.d, a.h, _t1(a.t), a.v), _JN3(b.d, b.h, _t1(b.t), b.v), r)
        return _jet_back(r.v, r.d, r.h, _t1(r.t))
    comptime if V == 4:
        var r = _JN4(SIMD[DType.float32, 1](0.0), SIMD[DType.float32, 8](0.0), SIMD[DType.float32, 16](0.0),
                     SIMD[DType.float32, 1](0.0))
        _n4_called(_JN4(SIMD[DType.float32, 1](a.v), a.d, a.h, _t1(a.t)),
                   _JN4(SIMD[DType.float32, 1](b.v), b.d, b.h, _t1(b.t)), r)
        return _jet_back(r.v[0], r.d, r.h, _t1(r.t))
    comptime if V == 5:
        var p = _pad_of(jconst[MK, 1](Float32(0.0)))
        var rv = _n5_called(_pad_of(a), _pad_of(b), a.v, b.v, p)
        var r = _jet_of_pad(p)
        r.v = rv
        return r
    comptime if V == 6:
        var sa = Array[Float32, _W](fill=Float32(0.0))
        var sbuf = Array[Float32, _W](fill=Float32(0.0))
        var sr = Array[Float32, _W](fill=Float32(0.0))
        var pa: NF = sa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pb: NF = sbuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pr: NF = sr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        _pack(a, pa)
        _pack(b, pb)
        _n6_called(pa, pb, pr)
        var r = _unpack(pr)
        _ = sa^
        _ = sbuf^
        _ = sr^
        return r
    comptime if V == 7:
        var r = jmul[True](a, b)
        r.v = _n7_called(a.v, b.v)
        return r
    comptime if V == 8:
        var r = jmul[True](a, b)
        r.v = _n8_called(a, b)
        return r
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = Float32(0.1)
    pv[1] = dv(Float32(100.0), x)
    var m = pk_modes[True, MK, 1](MODEL_ONE_CMT, False, pv)
    var vs = _n9_called(pv, m)
    for i in range(ModesN[MK, 1].NM):
        m.a[i].v = vs[i]
        m.l[i].v = vs[4 + i]
    return m.a[0]


def _fields_kernel[V: Int](xs: NF, dst: NF, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    _pack(_n_result[V](xs[i]), dst + i * _W)


def _run_fields[V: Int](name: String, expect_defect: Bool = False) raises:
    """N tests: every word of the result, device against host, counted per field (`expect_defect`: as in `_run`)."""
    var n = _N
    var xs = _inputs()
    var host = List[Float32](length=n * _W, fill=Float32(0.0))
    var xp = _fp(xs)
    var hp = _fp(host)

    def task(i: Int) {imm xp, imm hp}:
        _pack(_n_result[V](xp[i]), hp + i * _W)

    host_parallelize(task, n)
    var ctx = process_ctx[_NLME_CTX_SLOT]()
    var d_x = ctx.enqueue_create_buffer[DType.float32](n)
    var d_out = ctx.enqueue_create_buffer[DType.float32](n * _W)
    upload_into(ctx, d_x, xs)
    var px: NF = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var po: NF = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_fields_kernel[V]](
        px, po, Int32(n), grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    var dev = List[Float32](length=n * _W, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=dev.unsafe_ptr(), src_buf=d_out)
    ctx.synchronize()
    _ = d_x^
    _ = d_out^
    _ = xs^
    var dv_ = 0
    var dd = 0
    var dh = 0
    var dt = 0
    var trunc_byte = 0
    var first = -1
    for i in range(n * _W):
        var wh = bitcast[DType.uint32](host[i])
        var wd = bitcast[DType.uint32](dev[i])
        if wh == wd:
            continue
        if first < 0:
            first = i
        var w = i % _W
        if w == 0:
            dv_ += 1
            if host[i] == host[i] and (wd & UInt32(0xFF)) == UInt32(Int(host[i]) & 0xFF):
                trunc_byte += 1
        elif w < 9:
            dd += 1
        elif w < 25:
            dh += 1
        else:
            dt += 1
    var line = ("jet crossing " + name + ": v " + String(dv_) + " of " + String(n) + " (low byte == trunc(value) in "
                + String(trunc_byte) + "), d " + String(dd) + " of " + String(8 * n) + ", h " + String(dh) + " of "
                + String(16 * n) + ", t " + String(dt) + " of " + String(n) + " words differ")
    if first >= 0:
        line += ("; first input " + String(first // _W) + " word " + String(first % _W) + " host "
                 + hex(bitcast[DType.uint32](host[first])) + " device " + hex(bitcast[DType.uint32](dev[first])))
    var differ = dv_ + dd + dh + dt
    if expect_defect:
        if differ > 0:
            print(line + " -- COMPILER DEFECT STILL PRESENT")
        require(differ > 0, line + " -- defect gone: a padded struct across @no_inline is safe again")
        return
    print(line)
    require(differ == 0, line)


def test_n1_unpadded_simd_v() raises:
    _run_fields[1]("N1 @no_inline, v as lane 0 of SIMD[f32, 8] (no padding), mut dst")


def test_n2_explicit_pad_fields() raises:
    _run_fields[2]("N2 @no_inline, seven explicit Float32 pads after v, mut dst")


def test_n3_v_last() raises:
    _run_fields[3]("N3 @no_inline, SIMD fields first, v last, mut dst")


def test_n4_v_simd1() raises:
    _run_fields[4]("N4 @no_inline, v as SIMD[f32, 1], mut dst")


def test_n5_padded_v_as_scalars() raises:
    _run_fields[5]("N5 @no_inline, OLD padded jet through mut dst, v as scalars")


def test_n6_flat_word_buffers() raises:
    _run_fields[6]("N6 @no_inline, flat Float32 word buffers")


def test_n7_scalar_control() raises:
    _run_fields[7]("N7 @no_inline scalar-only control (v only crosses)")


def test_n8_jet_by_value_argument() raises:
    _run_fields[8]("N8 @no_inline, real JetN by value as arguments, v returned as Float32")


def test_n9_modes_mut_dst_values_returned() raises:
    _run_fields[9]("N9 @no_inline, ModesN through mut dst, mode values returned as SIMD lanes (a[0] compared)")


def test_v0_record_mk() raises:
    _run[0, MK]("V0 SubjectDose.record(...).v select, width MK")


def test_v0_record_mk3() raises:
    _run[0, MK3]("V0 SubjectDose.record(...).v select, width MK3")


def test_v0_record_mkx() raises:
    _run[0, MKX]("V0 SubjectDose.record(...).v select, width MKX")


def test_v1_plain_def_return() raises:
    _run[1, MK]("V1 plain def returns JetN, .v stored")


def test_v2_always_inline_return() raises:
    _run[2, MK]("V2 @always_inline returns JetN, .v stored")


def test_v3_no_inline_padded_return() raises:
    _run[3, MK]("V3 @no_inline returns the OLD padded jet by value, .v stored")


def test_v3b_no_inline_padded_mut_dst() raises:
    _run[11, MK]("V3b @no_inline writes the OLD padded jet through mut dst, .v stored")


def test_v3c_no_inline_padded_modes_return() raises:
    _run[12, MK]("V3c @no_inline returns the OLD padded ModesN by value, .a[0].v stored")


def test_v4_mut_out_parameter() raises:
    _run[4, MK]("V4 mut dst: JetN parameter, .v stored")


def test_v5_float_return() raises:
    _run[5, MK]("V5 method returns the Float32")


def test_v6_local_ftz_copy() raises:
    _run[6, MK]("V6 .v to a local, ftz, stored")


def test_v7_unpadded_struct() raises:
    _run[7, MK]("V7 unpadded jet-shaped struct, lane 0 stored")


def test_v8_second_order() raises:
    _run[8, MK]("V8 S True jet returned, .v stored")


def test_v9_select_store() raises:
    _run[9, MK]("V9 .v if ok else nan32() select")


def test_v9b_if_statement_store() raises:
    _run[10, MK]("V9b if ok: .v else nan32() statement")


# ------------------------------------------------------------------------------------------------ the real JetN
# Round 3 (job nvc-measure-20261130T154712Z-dc4855): every layout without implicit padding crossed exactly, so the
# product's JetN has none (nlme/jet.mojo). These tests pass the REAL JetN at every width and order the family uses
# through a `@no_inline` identity function writing `mut dst`, device against host, every word but the pads.


@no_inline
def _ident_called[K: Int, T: Int](a: JetN[K, T], mut dst: JetN[K, T]):
    dst = a


@always_inline
def _ident_input[K: Int, T: Int](x: Float32) -> JetN[K, T]:
    """A jet whose every word (v, d, h, t) is a value-dependent float with non-trivial low bytes."""
    comptime J = JetN[K, T]
    var j = jconst[K, T](ml(x, Float32(1.0000001)))
    comptime for k in range(8):
        j.d[k] = ml(x, Float32(1.0) + Float32(0.137) * Float32(k))
    comptime for k in range(J.HW):
        j.h[k] = ml(x, Float32(0.5) + Float32(0.071) * Float32(k))
    comptime for k in range(J.TT):
        j.t[k] = ml(x, Float32(0.25) + Float32(0.013) * Float32(k))
    return j


@always_inline
def _ident_pack[K: Int, T: Int](j: JetN[K, T], p: NF):
    comptime J = JetN[K, T]
    p[0] = j.v
    comptime for k in range(8):
        p[1 + k] = j.d[k]
    comptime for k in range(J.HW):
        p[9 + k] = j.h[k]
    comptime for k in range(J.TT):
        p[9 + J.HW + k] = j.t[k]


@no_inline
def _n6b_called[K: Int, T: Int](pa: JetWords, pr: JetWords):
    """N6b: the product's form: words in, LOCAL jets, one inline body (a + a at second order), words out."""
    var a = jet_load_words[K, T](pa)
    jet_store_words[K, T](_jadd_body[True](a, a), pr)


@always_inline
def _ident_body[K: Int, T: Int, M: Int = 0](x: Float32, p: NF):
    comptime if M == 0:
        var dst = jconst[K, T](Float32(0.0))
        _ident_called[K, T](_ident_input[K, T](x), dst)
        _ident_pack[K, T](dst, p)
    else:
        comptime W = JetN[K, T].WORDS
        var wa = Array[Float32, W](fill=Float32(0.0))
        var wr = Array[Float32, W](fill=Float32(0.0))
        var pa: JetWords = wa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pr: JetWords = wr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        jet_store_words[K, T](_ident_input[K, T](x), pa)
        _n6b_called[K, T](pa, pr)
        _ident_pack[K, T](jet_load_words[K, T](pr), p)
        _ = wa^
        _ = wr^


def _ident_kernel[K: Int, T: Int, M: Int](xs: NF, dst: NF, n: Int32):
    comptime W = 9 + JetN[K, T].HW + JetN[K, T].TT
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    _ident_body[K, T, M](xs[i], dst + i * W)


def _run_ident[K: Int, T: Int, M: Int = 0](name: String) raises:
    comptime HW = JetN[K, T].HW
    comptime W = 9 + HW + JetN[K, T].TT
    var n = _N
    var xs = _inputs()
    var host = List[Float32](length=n * W, fill=Float32(0.0))
    var xp = _fp(xs)
    var hp = _fp(host)

    def task(i: Int) {imm xp, imm hp}:
        _ident_body[K, T, M](xp[i], hp + i * W)

    host_parallelize(task, n)
    var ctx = process_ctx[_NLME_CTX_SLOT]()
    var d_x = ctx.enqueue_create_buffer[DType.float32](n)
    var d_out = ctx.enqueue_create_buffer[DType.float32](n * W)
    upload_into(ctx, d_x, xs)
    var px: NF = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var po: NF = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_ident_kernel[K, T, M]](
        px, po, Int32(n), grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    var dev = List[Float32](length=n * W, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=dev.unsafe_ptr(), src_buf=d_out)
    ctx.synchronize()
    _ = d_x^
    _ = d_out^
    _ = xs^
    var counts = SIMD[DType.int64, 4](0)   # v, d, h, t
    var first = -1
    for i in range(n * W):
        if bitcast[DType.uint32](host[i]) == bitcast[DType.uint32](dev[i]):
            continue
        if first < 0:
            first = i
        var w = i % W
        var f = 0 if w == 0 else (1 if w < 9 else (2 if w < 9 + HW else 3))
        counts[f] += 1
    var line = ("real JetN " + name + " across @no_inline (mut dst), size " + String(size_of[JetN[K, T]]())
                + " B: v " + String(counts[0]) + ", d " + String(counts[1]) + ", h " + String(counts[2]) + ", t "
                + String(counts[3]) + " words differ")
    if first >= 0:
        line += ("; first input " + String(first // W) + " word " + String(first % W) + " host "
                 + hex(bitcast[DType.uint32](host[first])) + " device " + hex(bitcast[DType.uint32](dev[first])))
    print(line)
    require(counts.reduce_add() == 0, line)


def test_real_jet_mk_t1() raises:
    _run_ident[MK, 1]("[MK, 1]")


def test_real_jet_mk_t3() raises:
    _run_ident[MK, T3]("[MK, T3]")


def test_real_jet_mk3_t1() raises:
    _run_ident[MK3, 1]("[MK3, 1]")


def test_real_jet_mk3_t3k3() raises:
    _run_ident[MK3, T3K3]("[MK3, T3K3]")


def test_real_jet_mkx_t1() raises:
    _run_ident[MKX, 1]("[MKX, 1]")


def test_real_jet_mkx_t3k3() raises:
    _run_ident[MKX, T3K3]("[MKX, T3K3]")


def test_n6b_words_mk_t1() raises:
    _run_ident[MK, 1, 1]("N6b words [MK, 1]")


def test_n6b_words_mk_t3() raises:
    _run_ident[MK, T3, 1]("N6b words [MK, T3]")


def test_n6b_words_mk3_t1() raises:
    _run_ident[MK3, 1, 1]("N6b words [MK3, 1]")


def test_n6b_words_mk3_t3k3() raises:
    _run_ident[MK3, T3K3, 1]("N6b words [MK3, T3K3]")


def test_n6b_words_mkx_t1() raises:
    _run_ident[MKX, 1, 1]("N6b words [MKX, 1]")


def test_n6b_words_mkx_t3k3() raises:
    _run_ident[MKX, T3K3, 1]("N6b words [MKX, T3K3]")


def test_real_jet_layout_has_no_padding() raises:
    """Every (K, T) the family instantiates: size == sum of the field sizes (jconst asserts it at compile time too)."""
    var ok = (jet_layout_exact[MK, 1]() and jet_layout_exact[MK, T3]() and jet_layout_exact[MK3, 1]()
              and jet_layout_exact[MK3, T3K3]() and jet_layout_exact[MKX, 1]() and jet_layout_exact[MKX, T3K3]())
    print("real JetN sizes (B): [MK,1]", size_of[JetN[MK, 1]](), "[MK,T3]", size_of[JetN[MK, T3]](), "[MK3,1]",
          size_of[JetN[MK3, 1]](), "[MK3,T3K3]", size_of[JetN[MK3, T3K3]](), "[MKX,1]", size_of[JetN[MKX, 1]](),
          "[MKX,T3K3]", size_of[JetN[MKX, T3K3]]())
    require(ok, "a JetN width has implicit padding (nlme/jet.mojo NO IMPLICIT PADDING note)")


# ------------------------------------------------------------------------------------------------ third order, clean
# Round 4 (job nvc-measure-20261130T162952Z-bad5d6): the real JetN crossed `@no_inline` intact, but the Laplace trace
# pass and the earlier T3 tests (whose operands were built with called third-order ops) differed by a few ulps. Here
# the operands are built ONLY by exact means (jconst, then every lane loaded from the input words, no arithmetic), then
# ONE operation runs, called (the public op: `_j*_called` at T3) and inline (the `_j*_body`), and every word of the
# result is compared. The helpers the trace pass uses run inline as well. The first op that differs inline is a
# host / device arithmetic difference at third order; one that differs only when called is the call.

comptime _NP = 700         # the positive inputs (1 .. 260): every lane index is taken modulo this
comptime _JW = 1 + 8 + 16 + T3   # the words of a JetN[MK, T3] (pads not compared)


@always_inline
def _t3_operand(src: NF, i: Int, off: Int) -> JetN[MK, T3]:
    """An exact operand: every word loaded from the input buffer (the same words on both columns)."""
    comptime J = JetN[MK, T3]
    var j = jconst[MK, T3](src[(i + off) % _NP])
    comptime for k in range(8):
        j.d[k] = src[(i + off + 1 + k) % _NP]
    comptime for k in range(J.HW):
        j.h[k] = src[(i + off + 9 + k) % _NP]
    comptime for k in range(J.TT):
        j.t[k] = src[(i + off + 25 + k) % _NP]
    return j


@always_inline
def _t3_pack(j: JetN[MK, T3], p: NF):
    comptime J = JetN[MK, T3]
    p[0] = j.v
    comptime for k in range(8):
        p[1 + k] = j.d[k]
    comptime for k in range(J.HW):
        p[9 + k] = j.h[k]
    comptime for k in range(J.TT):
        p[9 + J.HW + k] = j.t[k]


@always_inline
def _t3_words[V: Int]() -> Int:
    comptime if V == 11 or V == 12:
        return 2 * _JW
    comptime if V == 18:
        return MK
    comptime if V == 19:
        return 1
    comptime if V == 20:
        return 2
    return _JW


@always_inline
def _t3_body[V: Int](xs: NF, ys: NF, i: Int, p: NF, ar: NlmeArena):
    """Variant V on input i, its words into p. xs: 1 .. 260; ys: 0.001 .. 0.7 (operands of exp). `ar`: the input's
    third-order op slots (lane nlme-gpu-frame-1: the product's ops pass their words through them)."""
    var a = _t3_operand(xs, i, 0)
    var b = _t3_operand(xs, i, 101)
    var c = xs[(i + 3) % _NP]
    comptime if V == 1:
        _t3_pack(jadd[True](a, b, ar), p)
    comptime if V == 2:
        _t3_pack(_jadd_body[True](a, b), p)
    comptime if V == 3:
        _t3_pack(jsub[True](a, b, ar), p)
    comptime if V == 4:
        _t3_pack(_jsub_body[True](a, b), p)
    comptime if V == 5:
        _t3_pack(jscale[True](a, c, ar), p)
    comptime if V == 6:
        _t3_pack(_jscale_body[True](a, c), p)
    comptime if V == 7:
        _t3_pack(jmul[True](a, b, ar), p)
    comptime if V == 8:
        _t3_pack(_jmul_body[True](a, b), p)
    comptime if V == 9 or V == 10:
        var f0 = ys[(i + 4) % _NP]
        var f1 = ys[(i + 5) % _NP]
        var f2 = ys[(i + 6) % _NP]
        var f3 = ys[(i + 7) % _NP]
        comptime if V == 9:
            _t3_pack(jchain[True](a, f0, f1, f2, f3, ar), p)
        else:
            _t3_pack(_jchain_body[True](a, f0, f1, f2, f3), p)
    comptime if V == 11 or V == 12:
        var pv = SIMD[DType.float32, 8](0.0)
        comptime for k in range(8):
            pv[k] = xs[(i + 11 * k) % _NP]
        comptime if V == 11:
            var m = pk_modes[True, MK, T3](MODEL_ONE_CMT, False, pv)
            _t3_pack(m.a[0], p)
            _t3_pack(m.l[0], p + _JW)
        else:
            # the inline body writing the modes into a local ModesN's words, its op slots a local array
            var m = _no_modes[MK, T3]()
            var pa: JetWords = m.a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
            var pl: JetWords = m.l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
            var sl = Array[Float32, JetSlots[MK].WORDS](fill=Float32(0.0))
            var sp: JetWords = sl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            m.n = _pk_modes_body[True, MK, T3](MODEL_ONE_CMT, False, pv, pa, pl, NlmeArena(sp, sp))
            _ = sl^
            _t3_pack(m.a[0], p)
            _t3_pack(m.l[0], p + _JW)
    comptime if V == 13:
        _t3_pack(jvar[MK, T3](c, 2), p)
    comptime if V == 14:
        _t3_pack(jrecip[True](a, ar), p)
    comptime if V == 15:
        _t3_pack(jexp[True](_t3_operand(ys, i, 0), ar), p)
    comptime if V == 16:
        _t3_pack(jsqrt[True](a, ar), p)
    comptime if V == 17:
        _t3_pack(jdiv[True](a, b, ar), p)
    comptime if V == 18:
        # the trace pass's t-lane contraction (nlme/subject.mojo `_laplace_trace`: rho_m = sum_kl Q_kl f_klm)
        comptime for mm in range(MK):
            var acc = Float32(0.0)
            comptime for kk in range(MK):
                comptime for ll in range(MK):
                    acc = ad(acc, ml(xs[(i + kk * MK + ll) % _NP], a.t[h3ixk[MK](kk, ll, mm)]))
            p[mm] = acc
    comptime if V == 19 or V == 20:
        var par = SubjectParams[MK](Vec8(0.0), Vec8(0.0), Array[Float32, MK * (MK + MC)](fill=Float32(0.0)),
                                    mat5_zero(), mat5_zero(), Float32(0.0), ys[(i + 1) % _NP], ys[(i + 2) % _NP],
                                    True)
        var t = ObsTerms(ys[i % _NP], ys[(i + 3) % _NP], ys[(i + 4) % _NP], ys[(i + 5) % _NP], ys[(i + 6) % _NP],
                         ys[(i + 7) % _NP], ys[(i + 8) % _NP], ys[(i + 9) % _NP], ys[(i + 10) % _NP],
                         xs[(i + 11) % _NP], ys[(i + 12) % _NP], xs[(i + 13) % _NP])
        comptime if V == 19:
            p[0] = _third_l(par, t)
        else:
            var s = Spec[MK](IVec8(-1), IVec8(0), IVec8(0), IVec8(0), IVec8(0), Vec8(0.0), MODEL_ONE_CMT,
                             METHOD_LAPLACE, ERROR_COMBINED, 2, 2, 0, 2, 6, 50, 0, 2, 2, -1, -1, Float32(1.0e-5),
                             False)
            p[0] = _sig_b(s, par, t, 0)
            p[1] = _sig_b(s, par, t, 1)


def _t3_kernel[V: Int](xs: NF, ys: NF, dst: NF, n: Int32, slots: NF):
    """`slots`: the third-order op slots of every thread, thread i's contiguous at i SW (lane nlme-gpu-frame-1; the
    backends' workspace layout, nlme/device_backend.mojo `nlme_thread_arena`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    var bp = slots + i * JetSlots[MK].WORDS
    _t3_body[V](xs, ys, i, dst + i * _t3_words[V](), NlmeArena(bp, bp))


def _run_t3[V: Int](name: String) raises:
    var n = _NP
    var W = _t3_words[V]()
    var xs = _inputs()
    var ys = List[Float32](length=_N, fill=Float32(0.0))
    for i in range(_N):
        ys[i] = Float32(0.001) * Float32(i + 1)
    var host = List[Float32](length=n * W, fill=Float32(0.0))
    var xp = _fp(xs)
    var yp = _fp(ys)
    var hp = _fp(host)
    # lane nlme-gpu-frame-1: the third-order ops' slots, one contiguous block per task / thread
    comptime SW = JetSlots[MK].WORDS
    var hsl = List[Float32](length=n * SW, fill=Float32(0.0))
    var hsp = _fp(hsl)

    def task(i: Int) {imm xp, imm yp, imm hp, imm W, imm hsp}:
        var bp = hsp + i * SW
        _t3_body[V](xp, yp, i, hp + i * W, NlmeArena(bp, bp))

    host_parallelize(task, n)
    var ctx = process_ctx[_NLME_CTX_SLOT]()
    var d_x = ctx.enqueue_create_buffer[DType.float32](_N)
    var d_y = ctx.enqueue_create_buffer[DType.float32](_N)
    var d_out = ctx.enqueue_create_buffer[DType.float32](n * W)
    var d_sl = ctx.enqueue_create_buffer[DType.float32](n * SW)
    upload_into(ctx, d_x, xs)
    upload_into(ctx, d_y, ys)
    var px: NF = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var py: NF = d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var po: NF = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var psl: NF = d_sl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_t3_kernel[V]](
        px, py, po, Int32(n), psl, grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    var dev = List[Float32](length=n * W, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=dev.unsafe_ptr(), src_buf=d_out)
    ctx.synchronize()
    _ = d_sl^
    _ = hsl^
    _ = d_x^
    _ = d_y^
    _ = d_out^
    _ = xs^
    _ = ys^
    var differ = 0
    var first = -1
    var maxulp = 0
    for i in range(n * W):
        var wh = bitcast[DType.uint32](host[i])
        var wd = bitcast[DType.uint32](dev[i])
        if wh == wd:
            continue
        differ += 1
        if first < 0:
            first = i
        var du = Int(wh) - Int(wd)
        if du < 0:
            du = -du
        if du > maxulp:
            maxulp = du
    var line = ("third order " + name + ": " + String(differ) + " of " + String(n * W) + " words differ (largest "
                + String(maxulp) + " ulps)")
    if first >= 0:
        line += ("; first input " + String(first // W) + " word " + String(first % W) + " host "
                 + hex(bitcast[DType.uint32](host[first])) + " device " + hex(bitcast[DType.uint32](dev[first])))
    print(line)
    require(differ == 0, line)


def test_t3c_jadd_called() raises:
    _run_t3[1]("jadd called (_jadd_called)")


def test_t3c_jadd_inline() raises:
    _run_t3[2]("jadd inline (_jadd_body)")


def test_t3c_jsub_called() raises:
    _run_t3[3]("jsub called (_jsub_called)")


def test_t3c_jsub_inline() raises:
    _run_t3[4]("jsub inline (_jsub_body)")


def test_t3c_jscale_called() raises:
    _run_t3[5]("jscale called (_jscale_called)")


def test_t3c_jscale_inline() raises:
    _run_t3[6]("jscale inline (_jscale_body)")


def test_t3c_jmul_called() raises:
    _run_t3[7]("jmul called (_jmul_called)")


def test_t3c_jmul_inline() raises:
    _run_t3[8]("jmul inline (_jmul_body)")


def test_t3c_jchain_called() raises:
    _run_t3[9]("jchain called (_jchain_called)")


def test_t3c_jchain_inline() raises:
    _run_t3[10]("jchain inline (_jchain_body)")


def test_t3c_pk_modes_called() raises:
    _run_t3[11]("pk_modes called (_pk_modes_called), a[0] and l[0]")


def test_t3c_pk_modes_inline() raises:
    _run_t3[12]("pk_modes inline (_pk_modes_body), a[0] and l[0]")


def test_t3c_jvar() raises:
    _run_t3[13]("jvar")


def test_t3c_jrecip() raises:
    _run_t3[14]("jrecip")


def test_t3c_jexp() raises:
    _run_t3[15]("jexp")


def test_t3c_jsqrt() raises:
    _run_t3[16]("jsqrt")


def test_t3c_jdiv() raises:
    _run_t3[17]("jdiv")


def test_t3c_trace_contraction() raises:
    _run_t3[18]("trace t-lane contraction (rho)")


def test_t3c_third_l() raises:
    _run_t3[19]("_third_l")


def test_t3c_sig_b() raises:
    _run_t3[20]("_sig_b (both sigmas)")


# ------------------------------------------------------------------- third order, runtime-loop words form (host)
# Lane nlme-apple-laplace-1: the third-order called bodies walk the lanes in runtime loops over the raw words
# (nlme/jet.mojo `_jop_words`) instead of the unrolled `_j*_body`. Every word of the result must equal the unrolled
# body's, at every third-order width the family builds (MK x T3, MK3 x T3K3, MKX x T3K3). Lane nlme-fable-1: the
# same for the words form unrolled at compile time (`_jop_unrolled`, a Metal kernel's third-order form).


def _words_vs_body[K: Int, T: Int, OP: Int](x: Float32) -> Int:
    """The called (runtime-loop) form and the compile-time-unrolled words form against the unrolled inline body on
    the same operands: differing words (of either)."""
    comptime J = JetN[K, T]
    var a = _ident_input[K, T](x)
    var b = _ident_input[K, T](ml(x, Float32(0.73)))
    var c = ml(x, Float32(0.31))
    var f1 = ml(x, Float32(0.17))
    var f2 = ml(x, Float32(-0.29))
    var f3 = ml(x, Float32(0.043))
    var wa = Array[Float32, J.WORDS](fill=Float32(0.0))
    var wb = Array[Float32, J.WORDS](fill=Float32(0.0))
    var wr = Array[Float32, J.WORDS](fill=Float32(0.0))
    var wi = Array[Float32, J.WORDS](fill=Float32(0.0))
    var pa: JetWords = wa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pb: JetWords = wb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pr: JetWords = wr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pi: JetWords = wi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wu = Array[Float32, J.WORDS](fill=Float32(0.0))
    var pu: JetWords = wu.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    jet_store_words[K, T](a, pa)
    jet_store_words[K, T](b, pb)
    comptime if OP == _OP_JADD:
        _jadd_called[K, T, True](pa, pb, pr)
        jet_store_words[K, T](_jadd_body[True](a, b), pi)
    comptime if OP == _OP_JSUB:
        _jsub_called[K, T, True](pa, pb, pr)
        jet_store_words[K, T](_jsub_body[True](a, b), pi)
    comptime if OP == _OP_JSCALE:
        _jscale_called[K, T, True](pa, c, pr)
        jet_store_words[K, T](_jscale_body[True](a, c), pi)
    comptime if OP == _OP_JMUL:
        _jmul_called[K, T, True](pa, pb, pr)
        jet_store_words[K, T](_jmul_body[True](a, b), pi)
    comptime if OP == _OP_JCHAIN:
        _jchain_called[K, T, True](pa, c, f1, f2, f3, pr)
        jet_store_words[K, T](_jchain_body[True](a, c, f1, f2, f3), pi)
    var z = Float32(0.0)
    comptime if OP == _OP_JSCALE:
        _jop_unrolled[K, T, True, OP](pa, pa, c, z, z, z, pu)
    elif OP == _OP_JCHAIN:
        _jop_unrolled[K, T, True, OP](pa, pa, c, f1, f2, f3, pu)
    else:
        _jop_unrolled[K, T, True, OP](pa, pb, z, z, z, z, pu)
    var bad = 0
    for w in range(J.WORDS):
        if bitcast[DType.uint32](pr[w]) != bitcast[DType.uint32](pi[w]):
            bad += 1
        if bitcast[DType.uint32](pu[w]) != bitcast[DType.uint32](pi[w]):
            bad += 1
    # the words were written and read through the pointers: named here, after the last read (AGENTS.md part 6)
    _ = wa^
    _ = wb^
    _ = wr^
    _ = wi^
    _ = wu^
    return bad


def test_t3_words_form_equals_unrolled_body() raises:
    var bad = 0
    comptime for op in range(5):
        for s in range(7):
            var x = Float32(0.37) + Float32(0.91) * Float32(s)
            bad += _words_vs_body[MK, T3, op](x)
            bad += _words_vs_body[MK3, T3K3, op](x)
            bad += _words_vs_body[MKX, T3K3, op](x)
    require(bad == 0, "third-order words form != unrolled body: " + String(bad) + " words")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
