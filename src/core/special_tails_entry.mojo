# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS' ENTRY (lane w530-t2, 2026-12-20; task T2 of the expose list,
~/mojolearn-evidence/briefs-20261220b/w522-expose-result.md section D): `mojolearn.special.tails.v1`, one
`NativeDescriptorCall` for the functions of core/schema/functions/special_tails.json (scipy.special's distribution
tails: betainc, betaincc, betaincinv, betainccinv, gammainc, gammaincc, gammaincinv, gammainccinv, stdtr, stdtrit,
chdtr, chdtrc, chdtri, fdtr, fdtrc, fdtri, gdtr, gdtrc, log_ndtr) and of core/schema/functions/stats_<distribution>.json
(scipy.stats.norm, t, chi2, f, beta, gamma: cdf, sf, ppf, isf, pdf, logpdf, and since audit w656a logcdf and logsf,
with loc and scale; since lane w731 the discrete scipy.stats.binom, bernoulli, poisson, geom, nbinom, hypergeom and
randint: cdf, sf, ppf, pmf, logpmf, with loc, on core/discrete_d64.mojo over the same tails). Every one is the ONE
tail body, core/tails_d64.mojo, which the statistics tests and every family that computes a tail call too
("One body per operation"); the operation codes are core/special_tails_eval.mojo's.

THE C FORM. Every argument is an array of any rank (a Python number is a rank-0 array), float64 or float32 as given
(every other numeric dtype cast once to float64 by the core's admission, before this entry), BROADCAST as NumPy
broadcasts a ufunc's operands; the result has the broadcast shape (rank 0 for an all-scalar call: Python's float).
scipy.special returns float32 when its 'f' loop runs (the float64 body on the exactly widened operands, rounded once,
to nearest even), else float64, by NumPy 2's promotion: the loop is float32 when every operand of rank 1 or more is
float32 (a Python number, a rank-0 operand, does not widen it, and is cast to float32 first, as NumPy casts it), or in
an all-scalar call when every operand is float32. The C interface does not tell a Python number from a NumPy rank-0
array, so a rank-0 float64 NumPy array counts as a Python number here (NumPy would widen to float64 for it); the rule
is lane w530-t1's entry's too (core/special_fn_entry.mojo), one for the module. scipy.stats always float64. `out`
(optional) is NumPy's: an array of the broadcast shape (the operands broadcast to it), float64 or float32, written in
place; the call then keeps no RESULT (Python returns `out`).

THE OPERATION WORD: the table's code (core/special_tails_eval.mojo ST_*).
THE REQUEST (borrowed until return):
  addresses (SPECIAL_TAILS_ADDRESSES): 0 .. 4 the operand slots (special: SciPy's order; stats: x or q, the shape
            parameters, loc, scale; 0 for an absent loc / scale: 0 and 1), 5 out (0: not given), 6 the column's compute
            entry (the address of a `NativeDescriptorCall`: core/special_tails_host.mojo on the CPU column,
            core/special_tails_device.mojo on a GPU column; the route row's companion)
  ints (SPECIAL_TAILS_INTS): 0 .. 4 the operands' ranks, 5 + 8 k operand k's eight extents, 45 + k its dtype word
            (MEMBER_F64 / MEMBER_F32), 50 out's rank, 51 .. 58 its extents, 59 its dtype
  floats (SPECIAL_TAILS_FLOATS): one word, unused
THE RESULT WORD: the RESULT handle this entry mints (one field "result"), or 0 when `out` was given.

Refusals: NumPy's words for operands that do not broadcast and an `out` of another shape. The dtypes and kinds are
refused before this entry by the schema (in NumPy's ufunc words). A value outside a function's domain is not an error:
the element is NaN, as SciPy answers.

Care: once per public call (the shapes, at most five operands of at most eight axes, the plan's 71 words, one
allocation of the result's words when no `out` is given); every element's work is the compute entry's, parallel
across the host's cores or the device's threads. No state, no global: a second binary compiling this file holds
nothing.
"""
from core.device_write import DEVICE_ARRAY_BIT
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call
from core.member_abi import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray
from core.fn_f5_shared import F5IntPtr, f5_rank_shape, f5_count, f5_field, f5_addr, f5_mint
from core.cast_in import f64_to_f32_bits, f32_to_f64_bits
from core.special_tails_eval import (
    tails_op_known, TAILS_PLAN_WORDS, TAILS_OPERANDS, TAILS_RANK_MAX, TP_N, TP_RANK, TP_EXT, TP_OUT_F32, TP_OPS,
    TP_OP_WORDS, TP_MODE, TP_DTYPE, TP_DEFAULT, TP_COUNT, TP_STRIDES, TM_ABSENT, TM_ONE, TM_SAME, TM_BROADCAST,
    TD_F64, TD_F32, ST_SPECIAL_COUNT, ST_DIST_BASE, ST_CODE_LIMIT, ST_BETAINC, ST_BETAINCC, ST_BETAINCINV,
    ST_BETAINCCINV, ST_GAMMAINC, ST_GAMMAINCC, ST_GAMMAINCINV, ST_GAMMAINCCINV, ST_STDTR, ST_STDTRIT, ST_CHDTR,
    ST_CHDTRC, ST_CHDTRI, ST_FDTR, ST_FDTRC, ST_FDTRI, ST_GDTR, ST_GDTRC, ST_LOG_NDTR, ST_NORM, ST_T, ST_CHI2, ST_F,
    ST_BETA, ST_GAMMA, ST_CONTINUOUS, ST_PDF, ST_BINOM, ST_BERNOULLI, ST_POISSON, ST_GEOM, ST_NBINOM, ST_HYPERGEOM,
    ST_RANDINT,
)

comptime SPECIAL_TAILS_ABI = "mojolearn.special.tails.v1"
comptime SPECIAL_TAILS_OPERATION_COUNT = ST_CODE_LIMIT
comptime SPECIAL_TAILS_ADDRESSES = 7
comptime SPECIAL_TAILS_INTS = 60
comptime SPECIAL_TAILS_FLOATS = 1
#: The operation list a tool reads (code, public name, the float word's parameter).
comptime SPECIAL_TAILS_OPERATIONS = "0 betainc -;1 betaincc -;2 betaincinv -;3 betainccinv -;4 gammainc -;5 gammaincc -;6 gammaincinv -;7 gammainccinv -;8 stdtr -;9 stdtrit -;10 chdtr -;11 chdtrc -;12 chdtri -;13 fdtr -;14 fdtrc -;15 fdtri -;16 gdtr -;17 gdtrc -;18 log_ndtr -;32 norm.cdf -;33 norm.sf -;34 norm.ppf -;35 norm.isf -;36 norm.pdf -;37 norm.logpdf -;38 norm.logcdf -;39 norm.logsf -;40 t.cdf -;41 t.sf -;42 t.ppf -;43 t.isf -;44 t.pdf -;45 t.logpdf -;46 t.logcdf -;47 t.logsf -;48 chi2.cdf -;49 chi2.sf -;50 chi2.ppf -;51 chi2.isf -;52 chi2.pdf -;53 chi2.logpdf -;54 chi2.logcdf -;55 chi2.logsf -;56 f.cdf -;57 f.sf -;58 f.ppf -;59 f.isf -;60 f.pdf -;61 f.logpdf -;62 f.logcdf -;63 f.logsf -;64 beta.cdf -;65 beta.sf -;66 beta.ppf -;67 beta.isf -;68 beta.pdf -;69 beta.logpdf -;70 beta.logcdf -;71 beta.logsf -;72 gamma.cdf -;73 gamma.sf -;74 gamma.ppf -;75 gamma.isf -;76 gamma.pdf -;77 gamma.logpdf -;78 gamma.logcdf -;79 gamma.logsf -;80 binom.cdf -;81 binom.sf -;82 binom.ppf -;84 binom.pmf -;85 binom.logpmf -;88 bernoulli.cdf -;89 bernoulli.sf -;90 bernoulli.ppf -;92 bernoulli.pmf -;93 bernoulli.logpmf -;96 poisson.cdf -;97 poisson.sf -;98 poisson.ppf -;100 poisson.pmf -;101 poisson.logpmf -;104 geom.cdf -;105 geom.sf -;106 geom.ppf -;108 geom.pmf -;109 geom.logpmf -;112 nbinom.cdf -;113 nbinom.sf -;114 nbinom.ppf -;116 nbinom.pmf -;117 nbinom.logpmf -;120 hypergeom.cdf -;121 hypergeom.sf -;122 hypergeom.ppf -;124 hypergeom.pmf -;125 hypergeom.logpmf -;128 randint.cdf -;129 randint.sf -;130 randint.ppf -;132 randint.pmf -;133 randint.logpmf -"

comptime _A_OUT = 5
comptime _A_COMPUTE = 6
comptime _I_RANK = 0
comptime _I_EXTENTS = 5
comptime _I_DTYPE = 45
comptime _I_OUT_RANK = 50
comptime _I_OUT_EXTENTS = 51
comptime _I_OUT_DTYPE = 59
#: the binary64 words of the absent loc (0) and scale (1)
comptime _W_ZERO = UInt64(0)
comptime _W_ONE = UInt64(0x3FF0000000000000)


def _special_name(op: Int) -> String:
    if op == ST_BETAINC:
        return "betainc"
    if op == ST_BETAINCC:
        return "betaincc"
    if op == ST_BETAINCINV:
        return "betaincinv"
    if op == ST_BETAINCCINV:
        return "betainccinv"
    if op == ST_GAMMAINC:
        return "gammainc"
    if op == ST_GAMMAINCC:
        return "gammaincc"
    if op == ST_GAMMAINCINV:
        return "gammaincinv"
    if op == ST_GAMMAINCCINV:
        return "gammainccinv"
    if op == ST_STDTR:
        return "stdtr"
    if op == ST_STDTRIT:
        return "stdtrit"
    if op == ST_CHDTR:
        return "chdtr"
    if op == ST_CHDTRC:
        return "chdtrc"
    if op == ST_CHDTRI:
        return "chdtri"
    if op == ST_FDTR:
        return "fdtr"
    if op == ST_FDTRC:
        return "fdtrc"
    if op == ST_FDTRI:
        return "fdtri"
    if op == ST_GDTR:
        return "gdtr"
    if op == ST_GDTRC:
        return "gdtrc"
    return "log_ndtr"


def _dist_name(dist: Int) -> String:
    if dist == ST_NORM:
        return "norm"
    if dist == ST_T:
        return "t"
    if dist == ST_CHI2:
        return "chi2"
    if dist == ST_F:
        return "f"
    if dist == ST_BETA:
        return "beta"
    if dist == ST_BINOM:
        return "binom"
    if dist == ST_BERNOULLI:
        return "bernoulli"
    if dist == ST_POISSON:
        return "poisson"
    if dist == ST_GEOM:
        return "geom"
    if dist == ST_NBINOM:
        return "nbinom"
    if dist == ST_HYPERGEOM:
        return "hypergeom"
    if dist == ST_RANDINT:
        return "randint"
    return "gamma"


def _method_name(method: Int) -> String:
    if method == 0:
        return "cdf"
    if method == 1:
        return "sf"
    if method == 2:
        return "ppf"
    if method == 3:
        return "isf"
    if method == 4:
        return "pdf"
    if method == 6:
        return "logcdf"  # audit w656a: ST_LOGCDF
    if method == 7:
        return "logsf"  # audit w656a: ST_LOGSF
    return "logpdf"


def tails_public_name(op: Int) -> String:
    """The public path of operation `op` (for refusals)."""
    if op < ST_SPECIAL_COUNT:
        return "mojolearn.special." + _special_name(op)
    var k = op - ST_DIST_BASE
    var name = "mojolearn.stats." + _dist_name(k // 8) + "."
    if k // 8 >= ST_CONTINUOUS and k % 8 >= ST_PDF:
        # lane w731: a discrete distribution's mass
        return name + (String("pmf") if k % 8 == ST_PDF else String("logpmf"))
    return name + _method_name(k % 8)


def _arity(op: Int) -> Int:
    """The special function's operand count (slots 0 .. arity - 1)."""
    if op == ST_LOG_NDTR:
        return 1
    if (op >= ST_GAMMAINC and op <= ST_CHDTRI):
        return 2
    return 3


def _shape_count(op: Int) -> Int:
    """The distribution's shape parameter count (slots 1 .. count; hypergeom's third is slot 4: `_shape_in_scale`)."""
    var dist = (op - ST_DIST_BASE) // 8
    if dist == ST_NORM:
        return 0
    if dist == ST_F or dist == ST_BETA:
        return 2
    if dist == ST_BINOM or dist == ST_NBINOM or dist == ST_HYPERGEOM or dist == ST_RANDINT:
        return 2
    return 1


def _shape_in_scale(op: Int) -> Bool:
    """Slot 4 holds a shape parameter, which has no default: hypergeom's N (lane w731)."""
    return (op - ST_DIST_BASE) // 8 == ST_HYPERGEOM


def _slot_used(op: Int, k: Int) -> Bool:
    if op < ST_SPECIAL_COUNT:
        return k < _arity(op)
    if k == 0 or k >= 3:
        return True
    return k <= _shape_count(op)


def _np_shape(shape: List[Int]) -> String:
    """NumPy's spelling of a shape in its broadcast refusals: () (3,) (3,1)."""
    var text = String("(")
    for k in range(len(shape)):  # small-loop(an array's axes, at most eight)
        if k > 0:
            text += ","
        text += String(shape[k])
    if len(shape) == 1:
        text += ","
    return text + ")"


def _broadcast(shapes: List[List[Int]]) raises -> List[Int]:
    """NumPy's broadcast shape of the operands (aligned on the right, each axis equal or 1), or its refusal."""
    var rank = 0
    for k in range(len(shapes)):  # small-loop(the operands, at most five)
        rank = max(rank, len(shapes[k]))
    var out = List[Int](length=rank, fill=1)
    for k in range(len(shapes)):  # small-loop(the operands)
        var s = shapes[k].copy()
        var off = rank - len(s)
        for d in range(len(s)):  # small-loop(an operand's axes)
            var e = s[d]
            if e == 1:
                continue
            if out[off + d] == 1:
                out[off + d] = e
            elif out[off + d] != e:
                var text = String("ValueError: operands could not be broadcast together with shapes")
                for j in range(len(shapes)):  # small-loop(the operands)
                    text += " " + _np_shape(shapes[j])
                raise Error(text + " ")
    return out^


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(an array's axes)
        if a[k] != b[k]:
            return False
    return True


def _put_operand(mut plan: List[UInt64], k: Int, shape: List[Int], dtype: Int, result_shape: List[Int]):
    """Operand k's plan words (the module note of core/special_tails_eval.mojo): its mode, dtype, count and the
    element strides of its broadcast against the result's shape (0 on an axis it does not have or has as 1)."""
    var base = TP_OPS + k * TP_OP_WORDS
    var count = f5_count(shape)
    plan[base + TP_DTYPE] = UInt64(TD_F32 if dtype == MEMBER_F32 else TD_F64)
    plan[base + TP_COUNT] = UInt64(count)
    if count == 1:
        plan[base + TP_MODE] = UInt64(TM_ONE)
        return
    if _same(shape, result_shape):
        plan[base + TP_MODE] = UInt64(TM_SAME)
        return
    plan[base + TP_MODE] = UInt64(TM_BROADCAST)
    var rank = len(result_shape)
    var off = rank - len(shape)
    var stride = 1
    for back in range(len(shape)):  # small-loop(an operand's axes, last first: its row-major strides)
        var d = len(shape) - 1 - back
        plan[base + TP_STRIDES + off + d] = UInt64(0 if shape[d] == 1 else stride)
        stride *= shape[d]


def _run(op: Int, a: F5IntPtr, q: F5IntPtr, compute: NativeDescriptorCall) raises -> Int:
    var where = tails_public_name(op)
    var plan = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
    var shapes = List[List[Int]]()
    var present = List[Int]()
    # NumPy 2's promotion (NEP 50): a Python number (a rank-0 operand) does not widen an array's dtype. The loop is
    # float32 when every operand of rank 1 or more is float32 (and there is one), or, in an all-scalar call, when
    # every operand is float32.
    var arrays_f32 = True
    var any_array = False
    var scalars_f32 = True
    for k in range(TAILS_OPERANDS):  # driver-loop: over the five operand slots
        var base = TP_OPS + k * TP_OP_WORDS
        if not _slot_used(op, k):
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            continue
        if a[k] == 0:
            if op >= ST_DIST_BASE and k >= 3 and not (k == 4 and _shape_in_scale(op)):
                # an absent loc / scale: SciPy's defaults 0 and 1
                plan[base + TP_MODE] = UInt64(TM_ABSENT)
                plan[base + TP_DEFAULT] = _W_ONE if k == 4 else _W_ZERO
                continue
            raise Error("RuntimeError: " + where + ": a required argument is not lent")
        var dtype = q[_I_DTYPE + k]
        if dtype != MEMBER_F64 and dtype != MEMBER_F32:
            raise Error("TypeError: ufunc '" + where + "' not supported for the input types (dtype code "
                        + String(dtype) + ")")
        var shape = f5_rank_shape(q, _I_RANK + k, _I_EXTENTS + 8 * k)
        if len(shape) == 0:
            if dtype != MEMBER_F32:
                scalars_f32 = False
        else:
            any_array = True
            if dtype != MEMBER_F32:
                arrays_f32 = False
        shapes.append(shape^)
        present.append(k)
    var result_shape = _broadcast(shapes)
    var dst = a[_A_OUT]
    var loop_f32 = op < ST_SPECIAL_COUNT and len(present) > 0 and (arrays_f32 if any_array else scalars_f32)
    var out_f32 = loop_f32
    var out_word = 0
    if dst != 0:
        var given = f5_rank_shape(q, _I_OUT_RANK, _I_OUT_EXTENTS)
        var with_out = shapes.copy()
        with_out.append(given.copy())
        var joint = _broadcast(with_out)
        if not _same(joint, given):
            raise Error("ValueError: non-broadcastable output operand with shape " + _np_shape(given)
                        + " doesn't match the broadcast shape " + _np_shape(joint))
        # (lane w701b: a device tensor's word carries core/device_write.mojo DEVICE_ARRAY_BIT, handed to the compute
        # entry below; only a GPU column is ever given one)
        out_word = q[_I_OUT_DTYPE]
        var out_dtype = out_word & ~DEVICE_ARRAY_BIT
        if out_dtype != MEMBER_F64 and out_dtype != MEMBER_F32:
            raise Error("TypeError: " + where + ": out must be a float64 or float32 array (dtype code "
                        + String(out_dtype) + ")")
        result_shape = given^
        out_f32 = out_dtype == MEMBER_F32
    if len(result_shape) > TAILS_RANK_MAX:
        raise Error("ValueError: " + where + ": the result has " + String(len(result_shape))
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    for j in range(len(present)):  # driver-loop: over the present operands
        var slot = present[j]
        if loop_f32 and len(shapes[j]) == 0 and q[_I_DTYPE + slot] != MEMBER_F32:
            # a Python number in a float32 loop is cast to float32 first, as NumPy casts it (round to nearest even):
            # its one word goes in the plan (the operand reads no memory)
            var w = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[slot])[0]
            var at = TP_OPS + slot * TP_OP_WORDS
            plan[at + TP_MODE] = UInt64(TM_ABSENT)
            plan[at + TP_DTYPE] = UInt64(TD_F64)
            plan[at + TP_COUNT] = UInt64(1)
            plan[at + TP_DEFAULT] = f32_to_f64_bits(UInt64(f64_to_f32_bits(w)))
            continue
        _put_operand(plan, slot, shapes[j], q[_I_DTYPE + slot], result_shape)
    var n = f5_count(result_shape)
    plan[TP_N] = UInt64(n)
    plan[TP_RANK] = UInt64(len(result_shape))
    for d in range(len(result_shape)):  # driver-loop: over the result's axes
        plan[TP_EXT + d] = UInt64(result_shape[d])
    plan[TP_OUT_F32] = UInt64(1 if out_f32 else 0)
    var fields = List[ResultArray]()
    if dst == 0:
        fields.append(f5_field(String("result"), MEMBER_F32 if out_f32 else MEMBER_F64, result_shape, False))
        dst = f5_addr(fields[0])
    if n > 0:
        var addresses: List[Int] = [Int(plan.unsafe_ptr()), a[0], a[1], a[2], a[3], a[4], dst]
        var ints: List[Int] = [n, out_word]
        _ = native_descriptor_call(compute, op, addresses, ints, List[Float64]())
    _ = len(plan)  # read by the compute entry through its address: named again past the call
    if a[_A_OUT] != 0:
        return 0
    var handle_at = List[Int](length=1, fill=0)
    f5_mint(fields^, Int(handle_at.unsafe_ptr()))
    return handle_at[0]


def special_tails_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != SPECIAL_TAILS_ADDRESSES or np != SPECIAL_TAILS_INTS or nf != SPECIAL_TAILS_FLOATS or not aa
                or not pp or not result):
            raise Error("RuntimeError: mojolearn.special tails entry: the request layout differs")
        if not tails_op_known(operation):
            raise Error("RuntimeError: mojolearn.special tails entry: unknown operation " + String(operation))
        var a = F5IntPtr(unsafe_from_address=aa)
        var q = F5IntPtr(unsafe_from_address=pp)
        if not a[_A_COMPUTE]:
            raise Error("RuntimeError: mojolearn.special tails entry: no compute entry on this column")
        var compute = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[_A_COMPUTE])[0]
        var handle = _run(operation, a, q, compute)
        F5IntPtr(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
