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
    T3 the six real third-order `@no_inline` bodies (`_jadd_called` .. `_jchain_called`, `_pk_modes_called`) through
        their inline wrappers, at width MK and order T3

Decided on the L40S, job nvc-measure-20261130T151858Z-06478d: only V3 failed (702 of 705 words, 701 with the low
byte == trunc(value)); V0 (every width), V1, V2, V4 .. V9b passed.

The failing set names the trigger; the passing variants name the fix. NC_FILTER name: jet_return_device_check.
"""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu import block_dim, block_idx, thread_idx
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from checks.numerics import ftz
from checks.native_tests.testsuite_cases import require
from nlme.arith import ad, dv, nan32
from nlme.jet import JetN, jconst, jvar, jexp, jscale, jmul, jadd, jsub, jrecip
from nlme.layout import T3, MK, MK3, MKX, MODEL_ONE_CMT, RF_STRIDE, RI_STRIDE, RF_TIME, RF_AMT, RI_EVID, RI_CMT
from nlme.pk import pk_modes, SubjectDose, ModesN
from nlme.spec import NF, NI
from nlme.host_backend import _fp, _ip
from nlme.device_backend import _NLME_CTX_SLOT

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
    def rec_called(self, x: Float32) -> JetN[MK, 1]:
        if self.flag and self.code < Int32(0):
            return jconst[MK, 1](Float32(0.0))
        return _jet_of[False](x, self.lam)

    @no_inline
    def rec_called_into(self, x: Float32, mut dst: JetN[MK, 1]):
        if self.flag and self.code < Int32(0):
            dst = jconst[MK, 1](Float32(0.0))
            return
        dst = _jet_of[False](x, self.lam)

    @no_inline
    def rec_modes_called(self, x: Float32) -> ModesN[MK, 1]:
        var pv = SIMD[DType.float32, 8](0.0)
        pv[0] = Float32(0.1)
        pv[1] = dv(Float32(100.0), x)
        if self.flag and self.code < Int32(0):
            pv[1] = Float32(1.0)
        return pk_modes[False, MK, 1](MODEL_ONE_CMT, False, pv)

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
        return _JetFlat(SIMD[DType.float32, 8](j.v), j.d, SIMD[DType.float32, 16](0.0), j.t)

    def rec_second(self, x: Float32) -> JetN[MK, 1]:
        if self.flag and self.code < Int32(0):
            return jconst[MK, 1](Float32(0.0))
        return _jet_of[True](x, self.lam)


@always_inline
def _v0_store[K: Int](x: Float32, ok: Bool, rf: NF, ri: NI, dst: NF, i: Int):
    """The production path of nlme/diagnostics.mojo:66-76 at width K: one-compartment modes at CL = 0.1,
    V = 100 / x (so the concentration after the dose of 100 at t = 1 is x exp(-0.001 x)), the dosing engine over
    the two rows (the dose, the observation), the observation's `record(...).v` stored through the same select."""
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = Float32(0.1)
    pv[1] = dv(Float32(100.0), x)
    var mc = pk_modes[False, K, 1](MODEL_ONE_CMT, False, pv)
    var md = pk_modes[False, K, 1](MODEL_ONE_CMT, False, pv)
    var dose = SubjectDose[K, 1, False](MODEL_ONE_CMT, mc, md, rf, ri, 0, 2, True)
    var f = dose.jet()
    dose.record(rf, ri, 0, True, f)
    dose.record(rf, ri, 1, True, f)
    dst[i] = f.v if ok else nan32()


@always_inline
def _jet_word(r: JetN[MK, T3]) -> Float32:
    """The value, a first and a third derivative lane of a third-order jet in one word (pinned adds)."""
    return ad(ad(r.v, r.d[0]), r.t[0])


@always_inline
def _third_order[V: Int](x: Float32) -> Float32:
    """V 20 .. 25: the six real third-order `@no_inline` bodies (nlme/jet.mojo `_j*_called`, nlme/pk.mojo
    `_pk_modes_called`) through their inline wrappers, at width MK and third order T3 (Laplace's trace pass)."""
    var a = jvar[MK, T3](x, 0)
    var b = jexp[True](jscale[True](a, Float32(-0.001)))
    comptime if V == 20:
        return _jet_word(jadd[True](a, b))
    comptime if V == 21:
        return _jet_word(jsub[True](b, a))
    comptime if V == 22:
        return _jet_word(jscale[True](b, Float32(1.5)))
    comptime if V == 23:
        return _jet_word(jmul[True](a, b))
    comptime if V == 24:
        return _jet_word(jrecip[True](b))
    var pv = SIMD[DType.float32, 8](0.0)
    pv[0] = Float32(0.1)
    pv[1] = dv(Float32(100.0), x)
    var m = pk_modes[True, MK, T3](MODEL_ONE_CMT, False, pv)
    return ad(_jet_word(m.a[0]), _jet_word(m.l[0]))


@always_inline
def _body[V: Int, K: Int](xs: NF, flags: NI, rf: NF, ri: NI, dst: NF, i: Int):
    """Variant V's store of input i (module note); the device kernel and the host task run this one body."""
    var x = xs[i]
    var ok = flags[i] != Int32(0)
    var h = _Holder(Int32(i), ok, Float32(-0.001))
    comptime if V == 0:
        _v0_store[K](x, ok, rf, ri, dst, i)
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
        var j = jconst[MK, 1](Float32(0.0))
        h.rec_called_into(x, j)
        dst[i] = j.v
    comptime if V == 12:
        dst[i] = h.rec_modes_called(x).a[0].v
    comptime if V >= 20:
        dst[i] = _third_order[V](x)


def _jet_kernel[V: Int, K: Int](xs: NF, flags: NI, rf: NF, ri: NI, dst: NF, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    _body[V, K](xs, flags, rf, ri, dst, i)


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

    def task(i: Int) {imm xp, imm fp, imm rp, imm ip, imm hp}:
        _body[V, K](xp, fp, rp, ip, hp, i)

    host_parallelize(task, n)
    # device: one thread per input
    var ctx = process_ctx[_NLME_CTX_SLOT]()
    var d_x = ctx.enqueue_create_buffer[DType.float32](n)
    var d_f = ctx.enqueue_create_buffer[DType.int32](n)
    var d_rf = ctx.enqueue_create_buffer[DType.float32](2 * RF_STRIDE)
    var d_ri = ctx.enqueue_create_buffer[DType.int32](2 * RI_STRIDE)
    var d_out = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=d_x, src_ptr=xs.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_f, src_ptr=flags.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_rf, src_ptr=rf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_ri, src_ptr=ri.unsafe_ptr())
    var px: NF = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pf: NI = d_f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var prf: NF = d_rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pri: NI = d_ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var po: NF = d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_jet_kernel[V, K]](
        px, pf, prf, pri, po, Int32(n),
        grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    var dev = List[Float32](length=n, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=dev.unsafe_ptr(), src_buf=d_out)
    ctx.synchronize()
    # every buffer named after the synchronize (AGENTS.md part 6: a queued launch still reads them)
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


def test_v3_no_inline_return_known_compiler_defect() raises:
    _run[3, MK]("V3 @no_inline returns JetN by value, .v stored (KNOWN-COMPILER-DEFECT)", True)


def test_v3b_no_inline_mut_dst() raises:
    _run[11, MK]("V3b @no_inline writes JetN through mut dst, .v stored (the product's form)")


def test_v3c_no_inline_modes_return_known_compiler_defect() raises:
    _run[12, MK]("V3c @no_inline returns ModesN by value, .a[0].v stored (KNOWN-COMPILER-DEFECT)", True)


def test_t3_jadd_called() raises:
    _run[20, MK]("T3 jadd -> _jadd_called (mut dst)")


def test_t3_jsub_called() raises:
    _run[21, MK]("T3 jsub -> _jsub_called (mut dst)")


def test_t3_jscale_called() raises:
    _run[22, MK]("T3 jscale -> _jscale_called (mut dst)")


def test_t3_jmul_called() raises:
    _run[23, MK]("T3 jmul -> _jmul_called (mut dst)")


def test_t3_jchain_called() raises:
    _run[24, MK]("T3 jrecip -> jchain -> _jchain_called (mut dst)")


def test_t3_pk_modes_called() raises:
    _run[25, MK]("T3 pk_modes -> _pk_modes_called (mut dst)")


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
