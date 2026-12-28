# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPECIAL FUNCTIONS' ENTRY (lane w530-t1, 2026-12-20; task T1 of the expose list): `mojolearn.special.functions.v1`,
one Python-free `NativeDescriptorCall` for the public functions of core/schema/functions/special.json, SciPy's
`scipy.special` ufuncs under their names: each takes arrays of any rank, broadcasts them by NumPy's rules and returns
the function of every element. The element is core/special_values.mojo's (`sp_value_f32[OP]` / `sp_value_d64[OP]`),
the ONE body the product's algorithms run too (AGENTS.md "One body per operation"); this file only moves the elements.

`special_fn_entry_v1[DEVICE]` is named at compile time by the route row (signal/function_rows_special.mojo): DEVICE False
the host column (the elements split across the host's cores), True a GPU column (the arrays go up once, one launch of
one thread per element, the result comes back once; the GPU path is GPU only). A host build never elaborates the
device instance.

THE OPERATION WORD: core/special_values.mojo SP_* (the list SPECIAL_FN_OPERATIONS below; `psi` and `digamma` are one
operation, as in SciPy). Every operation takes one or two arguments (core/special_values.mojo SP_ARITY_MAX; lane
w530-t1a: the incomplete gamma and beta functions, the only three-argument ones, are the distribution-tail table's,
so this request carries two argument slots, not three).
THE REQUEST (borrowed until return; SPECIAL_FN_ADDRESSES / _INTS / _FLOATS):
  addresses 0, 1    the arguments in SciPy's order (C-order elements, float32 or float64 as given: the schema casts
                    every other numeric dtype once to float64, as SciPy's ufuncs take an integer array; 0 past the
                    function's argument count); device memory when its dtype word carries core/device_write.mojo
                    DEVICE_ARRAY_BIT, on a GPU column only (core/lent_operand.mojo: the result is then a device field)
            2       out (the caller's buffer, written in place; 0 when not given; device memory when its dtype word
                    carries core/device_write.mojo DEVICE_ARRAY_BIT, on a GPU column only)
            3       where (lane w844; 0 when not given): the call runs without it and its answer is landed through it
                    (core/special_elem_entry.mojo `ufunc_land`)
  ints      argument k (k = 0, 1): its rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9;
            out: its rank at 20, its extents at 21 .. 28, its dtype at 29; where: 30, 31 .. 38, 39
  floats    none
A COMPLEX ARGUMENT (complex64 or complex128) of erf, erfc, ndtr, digamma, log1p, expm1, xlogy, xlog1py and the Riemann zeta is
the elementwise table's (core/special_elem_entry.mojo `special_elem_complex_call`): its dtype is compared once a call.
THE RESULT WORD: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult) with one field "result" of the broadcast
shape, by NumPy 2's promotion (NEP 50): float64 when an argument of rank 1 or more is float64 (a float32 argument of a
float64 call is widened exactly, once), float32 when every argument of rank 1 or more is float32 (a Python number, a
rank-0 argument, does not widen it and is cast to float32 first, as NumPy casts it); in an all-scalar call float64
when any argument is. The C interface does not tell a Python number from a NumPy rank-0 array, so a rank-0 float64
NumPy array counts as a Python number (core/special_tails_entry.mojo: the same rule); or 0 when `out` was given
(the result is in the caller's buffer, which must have the result's dtype and shape).

Refusals: the arguments' dtypes and the `where` / `casting` keywords are refused by the schema before the call; here,
shapes that do not broadcast (NumPy's words) and an `out` of another dtype or shape.

Care: everything but the element loop is once per call (at most two arguments of at most eight axes). The element
loop does what the function asks and nothing more: an argument whose shape is the result's is read at the element's own
index, a one-element argument at 0, and only a broadcast argument decomposes the index (at most eight divisions). No
state, no global: a second binary compiling this file holds nothing.
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_write import land_words, DEVICE_ARRAY_BIT
from core.fn_entry_kit import FnArray, fn_array, FnResult, FnIntPtr, FN_C64, FN_C128, FN_F32, FN_F64
from core.device_lent import LentAnswers
from core.lent_operand import LENT_RECAST, lent_bit, words_up
from core.session_queue import SPECIAL_FN_CTX_SLOT
from core.result_array import ResultArray
from core.result_store import result_mint
from core.tensor_view import shape_text
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.d64_words import D64
from core.special_elem_entry import special_elem_complex_call, ufunc_land, SPECIAL_ELEM_ADDRESSES, SPECIAL_ELEM_INTS
from core.special_elem_eval import (
    SX_DIGAMMA_Z, SX_ERF_Z, SX_ERFC_Z, SX_EXPM1_Z, SX_LOG1P_Z, SX_NDTR_Z, SX_XLOG1PY_Z, SX_XLOGY_Z, SX_ZETA_Z,
)
from core.special_values import (
    sp_arity, sp_value_f32, sp_value_d64, SP_DIGAMMA, SP_ERF, SP_ERFC, SP_EXPM1, SP_FIRST, SP_END, SP_ARITY_MAX, SP_LOG1P,
    SP_NDTR, SP_POLYGAMMA, SP_XLOG1PY, SP_XLOGY, SP_ZETA, SP_ZETA_RIEMANN,
)

comptime SPECIAL_FN_ABI = "mojolearn.special.functions.v1"
comptime SPECIAL_FN_OPERATIONS = "1 erf; 2 erfc; 3 ndtr; 4 ndtri; 5 gammaln; 6 digamma; 7 expit; 8 logit; 9 log_expit; 10 log1p; 11 expm1; 12 xlogy; 13 xlog1py; 14 entr; 15 rel_entr; 16 softplus; 17 i0; 18 zeta; 19 polygamma; 20 riemann_zeta"
#: the operation codes are 1 .. 20: the count the route row's entry word admits is the highest code plus one. Code 20
#: (the Riemann zeta) has no row of its own: the row `special.zeta` names 18, and a call whose q is not lent is turned
#: into 20 once, at admission (`special_fn_entry_v1`; lane w530-t19)
comptime SPECIAL_FN_OPERATION_COUNT = SP_END
#: SP_ARITY_MAX + 2 (the arguments, the result and the mask), written out because the schema generator reads the literal
#: (tools/ops/gen_function_schema.py entry_facts matches digits only; audit w530-t19a: the expression left it unread)
comptime SPECIAL_FN_ADDRESSES = 4
#: 10 words per argument: 10 * (SP_ARITY_MAX + 2), written out because the schema generator reads the literal
comptime SPECIAL_FN_INTS = 40
comptime SPECIAL_FN_FLOATS = 0

#: the request's slots (module note)
comptime _A_OUT = SP_ARITY_MAX
comptime _I_STRIDE = 10
comptime _I_OUT_RANK = _I_STRIDE * SP_ARITY_MAX
comptime _I_OUT_DTYPE = _I_OUT_RANK + 9
comptime _A_WHERE = _A_OUT + 1
comptime _I_WHERE = _I_OUT_RANK + _I_STRIDE
comptime _RANK_MAX = 8

#: how an argument's element is found from the result's index t (`_sp_offset`)
comptime _SAME = 0      # the argument has the result's shape: element t
comptime _ONE = 1       # one element: element 0
comptime _GENERAL = 2   # broadcast along some axes: the index decomposed against the result's extents
#: the plan words (Int64): the result's rank, its 8 extents, then each argument's 8 strides (0 on a broadcast axis)
comptime _META_WORDS = 1 + _RANK_MAX + SP_ARITY_MAX * _RANK_MAX

#: the launch shape (one thread per element, grid-stride above the block cap)
comptime _TPB = 256
comptime _MAX_BLOCKS = 65535
#: one element's scalar operations, roughly (the host grain rule: a call below twice the grain runs on one thread): an
#: exponential or a logarithm and a rational form beside it
comptime _ELEMENT_WORK = 64
#: one of the zeta functions': some ten powers of the shifted sum, an exponential and a logarithm each, and the tail's series
comptime _ZETA_WORK = 1024
#: the process-lifetime device context of these functions (one per process, never one per call): the session's queue
#: (core/session_queue.mojo SPECIAL_FN_CTX_SLOT, the same two names as before), so an argument a Session lent is read
#: where it lies with no choice of a context at the run
comptime _CTX_NAME = SPECIAL_FN_CTX_SLOT

comptime _MetaP = MutPointer[Int64, MutAnyOrigin]


@always_inline
def _sp_offset(t: Int, mode: Int, which: Int, meta: _MetaP) -> Int:
    """The element of argument `which` read for result element t (module note, Care)."""
    if mode == _SAME:
        return t
    if mode == _ONE:
        return 0
    var rank = Int(meta[unsafe_offset=0])
    var rem = t
    var off = 0
    var ax = rank - 1
    while ax >= 0:  # small-loop(the result's axes: at most 8)
        var e = Int(meta[unsafe_offset=1 + ax])
        off += (rem % e) * Int(meta[unsafe_offset=1 + _RANK_MAX + _RANK_MAX * which + ax])
        rem = rem // e
        ax -= 1
    return off


@always_inline
def _sp_element[OP: Int, D: DType](t: Int, x0: MutPointer[Scalar[D], MutAnyOrigin],
                                   x1: MutPointer[Scalar[D], MutAnyOrigin], dst: MutPointer[Scalar[D], MutAnyOrigin],
                                   m0: Int, m1: Int, meta: _MetaP):
    """Result element t of operation OP: its arguments read, the one element word (core/special_values.mojo), the
    word stored. The host loop and the kernel both call this. `rebind` between Scalar[D] and the element's own type is
    the form holtwinters/host/hw_predict.mojo uses; the branch is compile-time, so each instance holds one."""
    comptime arity = sp_arity(OP)
    var a = x0[unsafe_offset=_sp_offset(t, m0, 0, meta)]
    var b = Scalar[D](0)
    comptime if arity >= 2:
        b = x1[unsafe_offset=_sp_offset(t, m1, 1, meta)]
    comptime if D == DType.float32:
        dst[unsafe_offset=t] = rebind[Scalar[D]](sp_value_f32[OP](rebind[Float32](a), rebind[Float32](b)))
    else:
        dst[unsafe_offset=t] = rebind[Scalar[D]](sp_value_d64[OP](rebind[D64](a), rebind[D64](b)))


def special_kernel[OP: Int, D: DType](x0: MutPointer[Scalar[D], MutAnyOrigin], x1: MutPointer[Scalar[D], MutAnyOrigin],
                                      dst: MutPointer[Scalar[D], MutAnyOrigin], n: Int64, m0: Int64, m1: Int64,
                                      meta: _MetaP):
    """One thread per result element (grid-stride above the block cap)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while t < Int(n):
        _sp_element[OP, D](t, x0, x1, dst, Int(m0), Int(m1), meta)
        t += stride


struct _Plan(Movable):
    """One call's arguments after admission: their addresses (C order, all in the result's dtype), element counts
    and index modes, the result's shape, dtype and count, and the plan words."""
    var addresses: List[Int]
    var counts: List[Int]
    var modes: List[Int]
    var shape: List[Int]
    var f64: Bool
    var count: Int
    var meta: List[Int64]
    # a float32 argument of a float64 call, widened once (kept alive until the elements are written)
    var held0: List[Float64]
    var held1: List[Float64]
    # a rank-0 float64 argument of a float32 call, cast once (NumPy 2's promotion; kept alive likewise)
    var held_n0: List[Float32]
    var held_n1: List[Float32]
    # the arguments that lie on the device, and those of them the run reads in the other width (core/lent_operand.mojo)
    var lent: Int

    def __init__(out self):
        self.lent = 0
        self.addresses = List[Int](length=SP_ARITY_MAX, fill=0)
        self.counts = List[Int](length=SP_ARITY_MAX, fill=1)
        self.modes = List[Int](length=SP_ARITY_MAX, fill=_ONE)
        self.shape = List[Int]()
        self.f64 = False
        self.count = 1
        self.meta = List[Int64](length=_META_WORDS, fill=Int64(0))
        self.held0 = List[Float64]()
        self.held1 = List[Float64]()
        self.held_n0 = List[Float32]()
        self.held_n1 = List[Float32]()


def _op_name(op: Int) -> String:
    """The public name of operation `op` (refusals only)."""
    var names: List[String] = [
        "", "erf", "erfc", "ndtr", "ndtri", "gammaln", "digamma", "expit", "logit", "log_expit", "log1p", "expm1",
        "xlogy", "xlog1py", "entr", "rel_entr", "softplus", "i0", "zeta", "polygamma", "zeta",
    ]
    if op < 0 or op >= len(names):
        return "special function " + String(op)
    return names[op]


def _widen(src: Int, mut held: List[Float64], count: Int) -> Int:
    """`count` float32 words at `src` widened exactly into `held` (one task per chunk over the host's cores): the
    address of the float64 words."""
    held = List[Float64](unsafe_uninit_length=max(count, 1))
    var dst = Int(held.unsafe_ptr())
    var units = max(host_predict_task_count_work(count, 2 * count), 1)  # a word: one conversion, one store of its own
    var chunk = host_predict_chunk(count, units)

    def task(unit: Int) {imm src, imm dst, imm chunk, imm count}:
        var s = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            d[unsafe_offset=i] = Float64(s[unsafe_offset=i])

    host_parallelize(task, units)
    return dst


def _admit(op: Int, a: FnIntPtr, q: FnIntPtr) raises -> _Plan:
    """The arguments of operation `op`: dtypes, NumPy's broadcast of their shapes, the result's dtype, each
    argument's index mode and strides; a float32 argument of a float64 call widened once."""
    var arity = sp_arity(op)
    var plan = _Plan()
    var args = List[FnArray]()
    var rank = 0
    var any_array = False
    var arrays_f64 = False
    var scalars_f64 = False
    for k in range(arity):  # small-loop(the function's arguments: at most 2)
        var arg = fn_array(a, q, k, _I_STRIDE * k, _I_STRIDE * k + 9)
        if not arg.given():
            raise Error("RuntimeError: mojolearn.special." + _op_name(op) + ": argument " + String(k + 1)
                + " is not lent")
        plan.lent |= lent_bit(arg.dtype, k)
        arg.dtype &= ~DEVICE_ARRAY_BIT
        if arg.dtype != FN_F32 and arg.dtype != FN_F64:
            raise Error("TypeError: mojolearn.special." + _op_name(op) + ": an argument of dtype code "
                + String(arg.dtype) + " is not supported (the core casts every other numeric dtype to float64 before "
                + "the call)")
        # NumPy 2's promotion (NEP 50): a Python number (a rank-0 argument) does not widen an array's dtype
        if arg.rank() == 0:
            if arg.dtype == FN_F64:
                scalars_f64 = True
        else:
            any_array = True
            if arg.dtype == FN_F64:
                arrays_f64 = True
        rank = max(rank, arg.rank())
        args.append(arg^)
    # the result is float64 when an argument of rank 1 or more is float64, or, in an all-scalar call, when any
    # argument is (core/special_tails_entry.mojo's rule: one for the module)
    plan.f64 = arrays_f64 if any_array else scalars_f64
    # NumPy's broadcast: the shapes aligned on their last axes; each extent equal or 1
    var shape = List[Int](length=rank, fill=1)
    for k in range(arity):  # small-loop(the function's arguments)
        var lead = rank - args[k].rank()
        for ax in range(args[k].rank()):  # small-loop(the argument's axes: at most 8)
            var e = args[k].dims[ax]
            var o = shape[lead + ax]
            if e == o or e == 1:
                continue
            if o == 1:
                shape[lead + ax] = e
                continue
            var text = String("ValueError: operands could not be broadcast together with shapes")
            for j in range(arity):  # small-loop(the function's arguments): the refusal's words
                text += " " + shape_text(args[j].dims)
            raise Error(text^)
    var count = 1
    for ax in range(rank):  # small-loop(the result's axes)
        count *= shape[ax]
    plan.meta[0] = Int64(rank)
    for ax in range(rank):  # small-loop(the result's axes)
        plan.meta[1 + ax] = Int64(shape[ax])
    for k in range(arity):  # small-loop(the function's arguments)
        var n = args[k].count()
        plan.counts[k] = n
        var lead = rank - args[k].rank()
        var same = n == count
        if same:
            for ax in range(args[k].rank()):  # small-loop(the argument's axes)
                if args[k].dims[ax] != shape[lead + ax]:
                    same = False
        if same:
            plan.modes[k] = _SAME
        elif n == 1:
            plan.modes[k] = _ONE
        else:
            plan.modes[k] = _GENERAL
            var stride = 1
            var ax = args[k].rank() - 1
            while ax >= 0:  # small-loop(the argument's axes, last first)
                var e = args[k].dims[ax]
                plan.meta[1 + _RANK_MAX + _RANK_MAX * k + lead + ax] = Int64(stride if e != 1 else 0)
                stride *= e
                ax -= 1
        plan.addresses[k] = args[k].address
        # an argument on the device of the other width is brought to the call's by the run, there; the host ones below
        if (plan.lent >> k) & 1 != 0 and args[k].dtype != (FN_F64 if plan.f64 else FN_F32):
            plan.lent |= 1 << (LENT_RECAST + k)
            args[k].dtype = FN_F64 if plan.f64 else FN_F32
    # NumPy's promotion: a float32 argument of a float64 call is widened, exactly, once
    if plan.f64 and count > 0:
        if args[0].dtype == FN_F32:
            var w0 = _widen(args[0].address, plan.held0, plan.counts[0])
            plan.addresses[0] = w0
        if arity >= 2 and args[1].dtype == FN_F32:
            var w1 = _widen(args[1].address, plan.held1, plan.counts[1])
            plan.addresses[1] = w1
    # a Python number (rank-0 float64) in a float32 call is cast to float32 first, as NumPy casts it: one word,
    # rounded to nearest even
    if not plan.f64:
        if args[0].dtype == FN_F64:
            plan.held_n0 = List[Float32](length=1, fill=Float32(MutPointer[Float64, MutUntrackedOrigin](
                unsafe_from_address=args[0].address)[unsafe_offset=0]))
            plan.addresses[0] = Int(plan.held_n0.unsafe_ptr())
        if arity >= 2 and args[1].dtype == FN_F64:
            plan.held_n1 = List[Float32](length=1, fill=Float32(MutPointer[Float64, MutUntrackedOrigin](
                unsafe_from_address=args[1].address)[unsafe_offset=0]))
            plan.addresses[1] = Int(plan.held_n1.unsafe_ptr())
    # an absent second argument reads nothing: its address is the first's (the element never reads it)
    if arity < 2:
        plan.addresses[1] = plan.addresses[0]
        plan.counts[1] = plan.counts[0]
    plan.shape = shape^
    plan.count = count
    return plan^


def _run_host[OP: Int, D: DType](plan: _Plan, dst: Int):
    """The elements on the host column, split across the host's cores (one task per chunk of result elements)."""
    var count = plan.count
    var x0 = plan.addresses[0]
    var x1 = plan.addresses[1]
    var m0 = plan.modes[0]
    var m1 = plan.modes[1]
    var meta = Int(plan.meta.unsafe_ptr())
    comptime weight = _ZETA_WORK if OP == SP_ZETA or OP == SP_POLYGAMMA or OP == SP_ZETA_RIEMANN else _ELEMENT_WORK
    # (each element is a function of its own arguments and written once: the split moves no bit)
    var units = max(host_predict_task_count_work(count, count * weight), 1)
    var chunk = host_predict_chunk(count, units)

    def task(unit: Int) {imm x0, imm x1, imm dst, imm m0, imm m1, imm meta, imm chunk, imm count}:
        var p0 = MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=x0)
        var p1 = MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=x1)
        var pd = MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=dst)
        var mp = _MetaP(unsafe_from_address=meta)
        for t in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's result elements
            _sp_element[OP, D](t, p0, p1, pd, m0, m1, mp)

    host_parallelize(task, units)
    _ = len(plan.meta)  # read through its address by the tasks: named again past the split


def _run_device[OP: Int, D: DType](plan: _Plan, dst: Int, dst_word: Int) raises:
    """The elements on this GPU column: each argument up once, or read where it lies on the device (a one-element buffer
    for an unused slot, never a second view of a used one), the plan words up once, one launch of one thread per element,
    the result once into `dst` (down into host memory, or, when `dst_word` says `dst` is device memory, device to device:
    core/device_write.mojo `land_words`), one synchronization. Every call runs on the session's queue (`_CTX_NAME`)."""
    comptime arity = sp_arity(OP)
    var ctx = process_ctx[_CTX_NAME]()
    var b0 = words_up[D](ctx, plan.addresses[0], plan.counts[0], plan.lent, 0)
    var b1: DeviceBuffer[D]
    comptime if arity >= 2:
        b1 = words_up[D](ctx, plan.addresses[1], plan.counts[1], plan.lent, 1)
    else:
        b1 = ctx.enqueue_create_buffer[D](1)
        b1.enqueue_fill(Scalar[D](0))
    var bm = ctx.enqueue_create_buffer[DType.int64](_META_WORDS)
    var bd = ctx.enqueue_create_buffer[D](plan.count)
    ctx.enqueue_copy(dst_buf=bm, src_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(
        plan.meta.unsafe_ptr())))
    var blocks = max(1, min(ceildiv(plan.count, _TPB), _MAX_BLOCKS))
    ctx.enqueue_function[special_kernel[OP, D]](
        b0.unsafe_ptr(), b1.unsafe_ptr(), bd.unsafe_ptr(), Int64(plan.count), Int64(plan.modes[0]),
        Int64(plan.modes[1]), bm.unsafe_ptr(),
        grid_dim=blocks, block_dim=_TPB,
    )
    land_words[D](ctx, bd, dst, plan.count, dst_word)
    ctx.synchronize()
    # the buffers and the plan words are read by the queued work: named again past the synchronization
    _ = b0^
    _ = b1^
    _ = bm^
    _ = bd^
    _ = len(plan.meta)


def _run[DEVICE: Bool](op: Int, plan: _Plan, dst: Int, dst_word: Int) raises:
    """Operation `op` (chosen once: each OP a compile-time instance) on this column, in the result's dtype.
    `dst_word`: the destination's dtype word (its device bit: only a GPU column is ever given one)."""
    var done = False
    comptime for k in range(SP_FIRST, SP_END):
        if op == k:
            comptime if DEVICE:
                if plan.f64:
                    _run_device[k, DType.uint64](plan, dst, dst_word)
                else:
                    _run_device[k, DType.float32](plan, dst, dst_word)
            else:
                if plan.f64:
                    _run_host[k, DType.uint64](plan, dst)
                else:
                    _run_host[k, DType.float32](plan, dst)
            done = True
    if not done:
        raise Error("RuntimeError: mojolearn.special: unknown operation " + String(op))


def _out_word(op: Int, plan: _Plan, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The dtype word of a given `out` (its device bit kept), of the result's dtype and shape."""
    var dtype = FN_F64 if plan.f64 else FN_F32
    var given = fn_array(a, q, _A_OUT, _I_OUT_RANK, _I_OUT_DTYPE)
    var given_dtype = given.dtype & ~DEVICE_ARRAY_BIT  # (lane w701b: a device tensor's word carries the bit)
    if given_dtype != dtype:
        raise Error("TypeError: mojolearn.special." + _op_name(op) + ": out has dtype code " + String(given_dtype)
            + "; the result is " + ("float64" if plan.f64 else "float32") + " and is written to an array of that "
            + "dtype")
    var same = given.rank() == len(plan.shape)
    if same:
        for ax in range(len(plan.shape)):  # small-loop(the result's axes)
            if given.dims[ax] != plan.shape[ax]:
                same = False
    if not same:
        raise Error("ValueError: mojolearn.special." + _op_name(op) + ": out has shape " + shape_text(given.dims)
            + ", the result has shape " + shape_text(plan.shape))
    return given.dtype


def _call[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """One call: admission, the destination (the caller's `out` or the RESULT's field), the elements, the RESULT
    (0 with `out`)."""
    var plan = _admit(op, a, q)
    var dtype = FN_F64 if plan.f64 else FN_F32
    var dst = a[unsafe_offset=_A_OUT]
    if dst != 0:
        var word = _out_word(op, plan, a, q)
        if plan.count > 0:
            _run[DEVICE](op, plan, dst, word)
        return 0
    comptime if DEVICE:
        if plan.lent != 0 and plan.count > 0:  # answered where the argument lies (core/device_lent.mojo)
            var made = LentAnswers(True)
            _run[True](op, plan, made.alloc(plan.count * (8 if plan.f64 else 4)), dtype | DEVICE_ARRAY_BIT)
            var there = List[ResultArray]()
            there.append(made.field(0, String("result"), dtype, plan.shape))
            return result_mint(-1, there^)
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [dtype]
    var r = FnResult(names^, dtypes^)
    var field = r.alloc(0, plan.shape)
    if plan.count > 0:
        _run[DEVICE](op, plan, field, dtype)
    return r.mint()


@always_inline
def _is_complex(a: FnIntPtr, q: FnIntPtr, k: Int) -> Bool:
    """Argument k is lent and complex."""
    var dtype = q[unsafe_offset=_I_STRIDE * k + 9] & ~DEVICE_ARRAY_BIT
    return a[unsafe_offset=k] != 0 and (dtype == FN_C64 or dtype == FN_C128)


def _complex_kernel(op: Int) -> Int:
    """The kernel of core/special_elem_entry.mojo's table that answers operation `op` of a complex argument; 0: SciPy has none, and
    `_admit` refuses the dtype. (xlogy's and xlog1py's other argument may be real.)"""
    if op == SP_ERF:
        return SX_ERF_Z
    if op == SP_ERFC:
        return SX_ERFC_Z
    if op == SP_NDTR:
        return SX_NDTR_Z
    if op == SP_DIGAMMA:
        return SX_DIGAMMA_Z
    if op == SP_LOG1P:
        return SX_LOG1P_Z
    if op == SP_EXPM1:
        return SX_EXPM1_Z
    if op == SP_XLOGY:
        return SX_XLOGY_Z
    if op == SP_XLOG1PY:
        return SX_XLOG1PY_Z
    return SX_ZETA_Z if op == SP_ZETA_RIEMANN else 0


def _call_complex[DEVICE: Bool](kernel: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """A call of a complex argument on the elementwise table (its request: core/special_elem_entry.mojo): the arguments keep their
    slots, `out` goes to that table's."""
    var addresses = List[Int](length=SPECIAL_ELEM_ADDRESSES, fill=0)
    var ints = List[Int](length=SPECIAL_ELEM_INTS, fill=0)
    for k in range(SP_ARITY_MAX):  # small-loop(the arguments: two)
        addresses[k] = a[unsafe_offset=k]
        for j in range(_I_STRIDE):  # small-loop(an argument's words: ten)
            ints[_I_STRIDE * k + j] = q[unsafe_offset=_I_STRIDE * k + j]
    addresses[3] = a[unsafe_offset=_A_OUT]
    for j in range(_I_STRIDE):  # small-loop(out's words: ten)
        ints[3 * _I_STRIDE + j] = q[unsafe_offset=_I_OUT_RANK + j]
    return special_elem_complex_call[DEVICE](kernel, addresses, ints)


def _answer[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """One call without `where`: the elementwise table's for a complex argument, else this one's."""
    var kernel = _complex_kernel(op) if _is_complex(a, q, 0) or (sp_arity(op) >= 2 and _is_complex(a, q, 1)) else 0
    return _call_complex[DEVICE](kernel, a, q) if kernel > 0 else _call[DEVICE](op, a, q)


def _answer_where[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """One call with `where`: its answer without it, landed through the mask in `out` or in a new RESULT."""
    var addresses = List[Int](capacity=SPECIAL_FN_ADDRESSES)
    for k in range(SPECIAL_FN_ADDRESSES):  # small-loop(the request's addresses: four)
        addresses.append(a[unsafe_offset=k] if k < SP_ARITY_MAX else 0)
    var mask = fn_array(a, q, _A_WHERE, _I_WHERE, _I_WHERE + 9)
    var outs = List[FnArray]()
    if a[unsafe_offset=_A_OUT] != 0:
        outs.append(fn_array(a, q, _A_OUT, _I_OUT_RANK, _I_OUT_DTYPE))
    var handle = _answer[DEVICE](op, FnIntPtr(unsafe_from_address=Int(addresses.unsafe_ptr())), q)
    _ = len(addresses)  # read through its address by the call
    return ufunc_land[DEVICE]("mojolearn.special." + _op_name(op), handle, mask, outs)


def special_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.special.functions.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SPECIAL_FN_ADDRESSES or np != SPECIAL_FN_INTS or nf != SPECIAL_FN_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: special functions entry: the request layout differs")
        if operation < SP_FIRST or operation >= SP_END:
            raise Error("RuntimeError: mojolearn.special: unknown operation " + String(operation))
        # SciPy's zeta(x, q=None): q absent is the Riemann zeta, its own one-argument operation (chosen once per call)
        var op = operation
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        if op == SP_ZETA and a[unsafe_offset=1] == 0:
            op = SP_ZETA_RIEMANN
        var handle = _answer[DEVICE](op, a, q) if a[unsafe_offset=_A_WHERE] == 0 else _answer_where[DEVICE](op, a, q)
        FnIntPtr(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
