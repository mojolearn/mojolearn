# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY OF special.kv, kve, k0 AND k1 (lane w740, 2026-12-23): the table "mojolearn.special.bessel.v1", the
modified Bessel function of the second kind at a real order, on the one body core/special_bessel.mojo, which the general
Matern covariance runs too. `special_bessel_fn_v1[DEVICE]` is named at compile time by the route row
(signal/function_rows_special.mojo), as core/special_fn_entry.mojo's entry, whose admission (NumPy's broadcast, the
index modes, `out`) this file calls.

ITS OWN TABLE beside "mojolearn.special.functions.v1" because the body has one precision and a constant per order: it is
float32 (every argument is converted to float32 once, the result is float32), and what an order fixes (the starting order
in [-1/2, 1/2], two gamma values, how many steps up) is made once on the host for each element of v, not for each element
of the result.

THE OPERATIONS: 0 kv(v, z), 1 kve(v, z) = kv(v, z) exp(z), 2 k0(x), 3 k1(x).
THE REQUEST: core/special_fn_entry.mojo's (3 addresses, 30 ints); arguments v and z, or x alone.

ONE ELEMENT. K_{-v} = K_v. The body answers K at the starting order and one above it; the order is reached by
K_{p+1} = K_{p-1} + (2 p / z) K_p, whose terms are positive for z > 0. A large order over a small z passes float32's range
on the way to an ordinary e^-z multiple, so the pair is kept with a power of two beside it, and exp(-z) is taken as
2^-n e^-r, |r| <= ln(2) / 2: the answer overflows to inf, or underflows to 0, only where K itself does. SciPy's edges: inf
at z = 0, NaN below 0, 0 at inf (kve too: it falls like z^-1/2), NaN for a NaN argument.

CARE: the element loop reads the order's constants and computes; everything else is once per call. No state.
"""
from std.math import ceildiv, floor
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from checks.numerics import ftz, identical_div, identical_exp, identical_log, identical_mul, identical_mul_add
from core.device_write import land_words
from core.fn_entry_kit import FnResult, FnIntPtr, FN_F32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.special_bessel import BesselKOrder, bessel_k_order, bessel_k_pair
from core.special_fn_entry import (
    _A_OUT, _CTX_NAME, _MAX_BLOCKS, _META_WORDS, _MetaP, _ONE, _Plan, _TPB, _admit, _out_word, _sp_offset,
    SP_BESSEL_NAMES,
)
from core.special_scalar import special_inf, special_nan
from std.memory import bitcast

comptime BESSEL_FN_ABI = "mojolearn.special.bessel.v1"
comptime BESSEL_FN_OPERATION_COUNT = 4
comptime BESSEL_FN_OPERATIONS = "0 kv -;1 kve -;2 k0 -;3 k1 -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime BESSEL_FN_ADDRESSES = 3
comptime BESSEL_FN_INTS = 30
comptime BESSEL_FN_FLOATS = 0

comptime BK_KV = 0
comptime BK_KVE = 1
comptime BK_K0 = 2
comptime BK_K1 = 3

#: the words of one order: the starting order mu, the two parts of 1/Gamma, Gamma(1 + mu), Gamma(1 - mu), the steps up
#: (-1: no order, the answer is NaN)
comptime BK_ORDER_WORDS = 6
#: the largest |v|, a bound of accuracy: each step up rounds a sum of positive terms, so its error grows by up to one
#: float32 rounding a step, 6e-8 x 10000 = 6e-4 of the value here. Past it K needs the uniform expansion in v (DLMF
#: 10.41.4), whose exponent v eta(z / v), near 1e4 and more, float32 does not hold to a digit of K: another algorithm in
#: double-float arithmetic, not a longer loop (lane w740a)
comptime BK_ORDER_MAX = 10000
#: one element's scalar operations, roughly (the host grain rule)
comptime _WORK = 256

comptime _FP = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _times_power(x: Float32, k: Int) -> Float32:
    """x 2^k by at most three exact steps; an overflow is inf, an underflow 0."""
    var y = x
    var left = k
    for _ in range(3):  # small-loop(a float32's exponent range, twice)
        var step = max(min(left, 127), -126)
        y = ftz(identical_mul(y, bitcast[DType.float32](UInt32((127 + step) << 23))))
        left -= step
    return y


@always_inline
def bessel_k_value[SCALED: Bool](order: _FP, x: Float32) -> Float32:
    """K_v(x) (SCALED: times exp(x)) for the order whose words are at `order` (module note)."""
    var z = ftz(x)
    var steps = Int(order.unsafe_load(5))
    if steps < 0 or z != z or z < Float32(0.0):
        return special_nan()
    if z == Float32(0.0):
        return special_inf()
    if z > Float32(1.0e6):
        # kv is 0 there for every order up to BK_ORDER_MAX; kve is its leading term to float32
        comptime if not SCALED:
            return Float32(0.0)
        if z == special_inf():
            return Float32(0.0)
    var o = BesselKOrder(order.unsafe_load(0), order.unsafe_load(1), order.unsafe_load(2), order.unsafe_load(3),
                         order.unsafe_load(4))
    var pair = bessel_k_pair(z, o)
    # Q = (z/2)^mu K_mu / Gamma(1 + mu), P = z (z/2)^mu K_{mu+1} / Gamma(1 + mu)
    var level = ftz(identical_log(ftz(identical_mul(Float32(0.5), z))))
    var unit = ftz(identical_mul(o.gamma_plus, ftz(identical_exp(ftz(identical_mul(-o.mu, level))))))
    var low = ftz(identical_mul(pair[0], unit))
    var high = ftz(identical_div(ftz(identical_mul(pair[1], unit)), z))
    var power = 0
    if steps == 0:
        high = low
    var step_up = ftz(identical_div(Float32(2.0), z))
    for i in range(1, steps):  # the orders between the starting pair and v
        var next = ftz(identical_mul_add(ftz(identical_mul(ftz(o.mu + Float32(i)), step_up)), high, low))
        low = high
        high = next
        if high > Float32(1.152921504606847e18):  # 2^60
            low = _times_power(low, -60)
            high = _times_power(high, -60)
            power += 60
    # the pair came times exp(pair[2]): 0 below the body's split, z above it
    comptime if SCALED:
        if pair[2] == Float32(0.0):
            high = ftz(identical_mul(high, ftz(identical_exp(z))))
    else:
        if pair[2] != Float32(0.0):
            var turns = floor(ftz(identical_mul_add(z, Float32(1.4426950408889634), Float32(0.5))))
            var rest = ftz(identical_mul_add(-turns, Float32(0.693145751953125), z))
            rest = ftz(identical_mul_add(-turns, Float32(1.4286068203094172e-06), rest))
            high = ftz(identical_mul(high, ftz(identical_exp(-rest))))
            power -= Int(turns)
    return _times_power(high, power) if power != 0 else high


@always_inline
def _element[SCALED: Bool](t: Int, orders: _FP, x: _FP, dst: _FP, m0: Int, m1: Int, meta: _MetaP):
    dst[t] = bessel_k_value[SCALED](orders + BK_ORDER_WORDS * _sp_offset(t, m0, 0, meta), x[_sp_offset(t, m1, 1, meta)])


def bessel_k_kernel[SCALED: Bool](orders: _FP, x: _FP, dst: _FP, n: Int64, m0: Int64, m1: Int64, meta: _MetaP):
    """One thread per result element (grid-stride above the block cap)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while t < Int(n):
        _element[SCALED](t, orders, x, dst, Int(m0), Int(m1), meta)
        t += stride


def _order_words(name: String, v: Float32, mut words: List[Float32], at: Int) raises:
    """The words of order v (host, once per element of v)."""
    if v != v:
        for k in range(BK_ORDER_WORDS):  # small-loop(one order's words)
            words[at + k] = Float32(-1.0)
        return
    var wide = abs(Float64(v))
    if wide > Float64(BK_ORDER_MAX):
        raise Error("ValueError: mojolearn.special." + name + ": an order v above " + String(BK_ORDER_MAX)
            + " in magnitude is not served")
    var steps = Int(floor(wide + 0.5))
    var o = bessel_k_order(wide - Float64(steps))
    words[at] = o.mu
    words[at + 1] = o.g1
    words[at + 2] = o.g2
    words[at + 3] = o.gamma_plus
    words[at + 4] = o.gamma_minus
    words[at + 5] = Float32(steps)


def _run_host[SCALED: Bool](plan: _Plan, orders: List[Float32], dst: Int):
    var count = plan.count
    var m0 = plan.modes[0]
    var m1 = plan.modes[1]
    var po = _FP(unsafe_from_address=Int(orders.unsafe_ptr()))
    var px = _FP(unsafe_from_address=plan.addresses[1])
    var pd = _FP(unsafe_from_address=dst)
    var meta = _MetaP(unsafe_from_address=Int(plan.meta.unsafe_ptr()))
    var units = max(host_predict_task_count_work(count, count * _WORK), 1)
    var chunk = host_predict_chunk(count, units)

    def task(unit: Int) {imm po, imm px, imm pd, imm m0, imm m1, imm meta, imm chunk, imm count}:
        for t in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's result elements
            _element[SCALED](t, po, px, pd, m0, m1, meta)

    host_parallelize(task, units)
    _ = len(plan.meta)  # read through their addresses by the tasks: named again past the split
    _ = len(orders)


def _run_device[SCALED: Bool](plan: _Plan, orders: List[Float32], dst: Int, dst_word: Int) raises:
    """One upload of the orders and of the argument, one launch, one landing (core/special_fn_entry.mojo
    `_run_device`)."""
    var ctx = process_ctx[_CTX_NAME]()
    var bo = ctx.enqueue_create_buffer[DType.float32](len(orders))
    var bx = ctx.enqueue_create_buffer[DType.float32](plan.counts[1])
    var bm = ctx.enqueue_create_buffer[DType.int64](_META_WORDS)
    var bd = ctx.enqueue_create_buffer[DType.float32](plan.count)
    ctx.enqueue_copy(dst_buf=bo, src_ptr=MutPointer[Float32, MutUntrackedOrigin](
        unsafe_from_address=Int(orders.unsafe_ptr())))
    ctx.enqueue_copy(dst_buf=bx, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=plan.addresses[1]))
    ctx.enqueue_copy(dst_buf=bm, src_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(
        plan.meta.unsafe_ptr())))
    var blocks = max(1, min(ceildiv(plan.count, _TPB), _MAX_BLOCKS))
    ctx.enqueue_function[bessel_k_kernel[SCALED]](
        bo.unsafe_ptr(), bx.unsafe_ptr(), bd.unsafe_ptr(), Int64(plan.count), Int64(plan.modes[0]),
        Int64(plan.modes[1]), bm.unsafe_ptr(), grid_dim=blocks, block_dim=_TPB,
    )
    land_words[DType.float32](ctx, bd, dst, plan.count, dst_word)
    ctx.synchronize()
    # the buffers and the host words are read by the queued work: named again past the synchronization
    _ = bo^
    _ = bx^
    _ = bm^
    _ = bd^
    _ = len(plan.meta)
    _ = len(orders)


def _run[DEVICE: Bool](scaled: Bool, plan: _Plan, orders: List[Float32], dst: Int, dst_word: Int) raises:
    comptime if DEVICE:
        if scaled:
            _run_device[True](plan, orders, dst, dst_word)
        else:
            _run_device[False](plan, orders, dst, dst_word)
    else:
        if scaled:
            _run_host[True](plan, orders, dst)
        else:
            _run_host[False](plan, orders, dst)


def _call[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var two = op == BK_KV or op == BK_KVE
    var name = String("kve") if op == BK_KVE else String("kv")
    var plan = _admit(SP_BESSEL_NAMES + op, 2 if two else 1, a, q)
    var orders: List[Float32]
    if two:
        var count = plan.counts[0]
        orders = List[Float32](unsafe_uninit_length=max(count, 1) * BK_ORDER_WORDS)
        var v = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=plan.addresses[0])
        for i in range(count):  # native input marshaling: the constants of each order given, once a call
            _order_words(name, v[i], orders, i * BK_ORDER_WORDS)
    else:
        # one order for the call; the argument x takes z's place
        orders = List[Float32](length=BK_ORDER_WORDS, fill=Float32(0.0))
        _order_words(name, Float32(0.0) if op == BK_K0 else Float32(1.0), orders, 0)
        plan.modes[1] = plan.modes[0]
        plan.addresses[1] = plan.addresses[0]
        plan.counts[1] = plan.counts[0]
        plan.modes[0] = _ONE
    var dst = a[_A_OUT]
    if dst != 0:
        var word = _out_word(SP_BESSEL_NAMES + op, plan, a, q)
        if plan.count > 0:
            _run[DEVICE](op == BK_KVE, plan, orders, dst, word)
        return 0
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F32]
    var r = FnResult(names^, dtypes^)
    var field = r.alloc(0, plan.shape)
    if plan.count > 0:
        _run[DEVICE](op == BK_KVE, plan, orders, field, FN_F32)
    return r.mint()


def special_bessel_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.special.bessel.v1" on the column DEVICE names (module note)."""
    try:
        if (na != BESSEL_FN_ADDRESSES or np != BESSEL_FN_INTS or nf != BESSEL_FN_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: Bessel functions entry: the request layout differs")
        if operation < 0 or operation >= BESSEL_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.special: unknown Bessel operation " + String(operation))
        FnIntPtr(unsafe_from_address=result)[] = _call[DEVICE](operation, FnIntPtr(unsafe_from_address=aa),
                                                               FnIntPtr(unsafe_from_address=pp))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
