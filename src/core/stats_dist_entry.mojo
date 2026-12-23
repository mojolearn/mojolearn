# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTIONS' SUMMARIES' ENTRY (lane w705b, 2026-12-23; docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md T9):
`mojolearn.stats.distributions.v1`, one `NativeDescriptorCall` for scipy.stats.<d>'s mean, var, std, median, support,
interval, stats, moment, entropy, expect and rvs (core/schema/functions/stats_<d>_summary.json, d norm, t, chi2, f, beta,
gamma): the methods of SciPy's frozen object that are no density, tail or quantile (those: core/special_tails_entry.mojo,
whose broadcasting and operand plan this entry uses). The formulas: core/stats_dist_eval.mojo. Lane w731: mean, var, std
and stats of the discrete binom, bernoulli, poisson, geom, nbinom, hypergeom and randint (operand 4 is hypergeom's N).

THE OPERATIONS: DM_STRIDE d + m (d special_tails_eval's distribution codes, m DM_*).
THE REQUEST (borrowed until return):
  addresses (STATS_DIST_ADDRESSES): 0 the method's own array (interval's confidence, moment's order, expect's lb),
            1, 2 the shape parameters, 3 loc, 4 scale (0: absent), 5 expect's ub, 6 stats' moments text or rvs' size
            (float64 lengths; 0: None), 7 the column's compute entry (the route row's companion)
  ints (STATS_DIST_INTS): 0 .. 5 the operands' ranks, 6 + 8 k operand k's extents, 54 + k its dtype word, 60 the text's
            bytes or the size's length, 61 expect's conditional, 62 rvs' seed, 63 1 when rvs' random_state is given (0: None)
  floats    none
THE RESULT WORD: the RESULT handle this entry mints: `result`, or support's and interval's `low`, `high`, or stats'
`mean`, `variance`, `skewness`, `kurtosis`, those the letters of `moments` name.

THE REFERENCE: SciPy 1.18's rv_continuous. Every array argument broadcasts (SciPy's moment, expect and their order, lb
and ub are scalars: here the order is one number, lb and ub broadcast too); float64 answers. expect integrates the
function SciPy defaults to, x itself, in closed form (SciPy: numerical integration): a callable is refused by the schema.
rvs draws from this library's counter-based stream (one 52-bit uniform a draw, inverted): one seed gives the same draws
on every device; None is the fixed seed of core/seed_none.mojo (SciPy's None draws a new seed); a RandomStream gives the seed its next draw gives
(core/seed_stream.mojo). Refusals in SciPy's words: a confidence outside [0, 1], an order that is no non-negative
integer, a shape or scale outside its domain for rvs (a scale of 0 draws loc), a size the parameters do not broadcast to.
Elsewhere an element outside the domain is NaN.

Care: once per public call: the shapes, the plan's words, one allocation and one compute call per answered array; the
admission reads only the parameters SciPy checks (`_count_bad`, chunked across the cores), the elements' work is the
compute entry's. No state, no global.
"""
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call
from core.member_abi import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray
from core.fn_entry_kit import fn_text
from core.fn_f5_shared import F5IntPtr, f5_rank_shape, f5_count, f5_field, f5_addr, f5_mint
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.special_tails_entry import _broadcast, _dist_name, _np_shape, _put_operand, _shape_count, _shape_in_scale
from core.special_tails_eval import (
    TAILS_RANK_MAX, TP_N, TP_RANK, TP_EXT, TP_OPS, TP_OP_WORDS, TP_MODE, TP_DEFAULT, TM_ABSENT, ST_DIST_BASE,
    ST_DIST_COUNT, ST_CONTINUOUS,
)
from core.stats_dist_eval import (
    DIST_OPERANDS, DIST_PLAN_WORDS, DP_C0, DP_C1, DP_FLAG, DP_SEED, DK_STRIDE, DK_MEAN, DK_VAR, DK_STD, DK_SKEW,
    DK_KURT, DK_MOMENT, DK_ENTROPY, DK_EXPECT, DK_QUANTILE, DK_RVS,
)

comptime STATS_DIST_ABI = "mojolearn.stats.distributions.v1"
#: the public operations are DM_STRIDE d + m
comptime DM_STRIDE = 16
comptime DM_MEAN = 0
comptime DM_VAR = 1
comptime DM_STD = 2
comptime DM_MEDIAN = 3
comptime DM_SUPPORT = 4
comptime DM_INTERVAL = 5
comptime DM_STATS = 6
comptime DM_MOMENT = 7
comptime DM_ENTROPY = 8
comptime DM_EXPECT = 9
comptime DM_RVS = 10
comptime DM_COUNT = 11
#: one past the largest operation code (a limit, not a dense count: DM_STRIDE d + m)
comptime DM_CODE_LIMIT = DM_STRIDE * (ST_DIST_COUNT - 1) + DM_COUNT
comptime STATS_DIST_OPERATION_COUNT = DM_CODE_LIMIT
#: The operation list a tool reads (code, public name, the float word's parameter).
comptime STATS_DIST_OPERATIONS = "0 norm.mean -;1 norm.var -;2 norm.std -;3 norm.median -;4 norm.support -;5 norm.interval -;6 norm.stats -;7 norm.moment -;8 norm.entropy -;9 norm.expect -;10 norm.rvs -;16 t.mean -;17 t.var -;18 t.std -;19 t.median -;20 t.support -;21 t.interval -;22 t.stats -;23 t.moment -;24 t.entropy -;25 t.expect -;26 t.rvs -;32 chi2.mean -;33 chi2.var -;34 chi2.std -;35 chi2.median -;36 chi2.support -;37 chi2.interval -;38 chi2.stats -;39 chi2.moment -;40 chi2.entropy -;41 chi2.expect -;42 chi2.rvs -;48 f.mean -;49 f.var -;50 f.std -;51 f.median -;52 f.support -;53 f.interval -;54 f.stats -;55 f.moment -;56 f.entropy -;57 f.expect -;58 f.rvs -;64 beta.mean -;65 beta.var -;66 beta.std -;67 beta.median -;68 beta.support -;69 beta.interval -;70 beta.stats -;71 beta.moment -;72 beta.entropy -;73 beta.expect -;74 beta.rvs -;80 gamma.mean -;81 gamma.var -;82 gamma.std -;83 gamma.median -;84 gamma.support -;85 gamma.interval -;86 gamma.stats -;87 gamma.moment -;88 gamma.entropy -;89 gamma.expect -;90 gamma.rvs -;96 binom.mean -;97 binom.var -;98 binom.std -;102 binom.stats -;112 bernoulli.mean -;113 bernoulli.var -;114 bernoulli.std -;118 bernoulli.stats -;128 poisson.mean -;129 poisson.var -;130 poisson.std -;134 poisson.stats -;144 geom.mean -;145 geom.var -;146 geom.std -;150 geom.stats -;160 nbinom.mean -;161 nbinom.var -;162 nbinom.std -;166 nbinom.stats -;176 hypergeom.mean -;177 hypergeom.var -;178 hypergeom.std -;182 hypergeom.stats -;192 randint.mean -;193 randint.var -;194 randint.std -;198 randint.stats -"
comptime STATS_DIST_ADDRESSES = 8
comptime STATS_DIST_INTS = 64
comptime STATS_DIST_FLOATS = 0
#: the largest order of `moment` (the recurrence's length; float64 moments overflow long before)
comptime DIST_ORDER_MAX = 10000

comptime _A_EXTRA = 6
comptime _A_COMPUTE = 7
comptime _I_EXTENTS = 6
comptime _I_DTYPE = 54
comptime _I_EXTRA_COUNT = 60
comptime _I_CONDITIONAL = 61
comptime _I_SEED = 62
#: 1 when a random_state was given (the schema's none_flag_word: core/member_schema.mojo `_put_modifiers`)
comptime _I_SEED_GIVEN = 63
comptime _CHECK_CHUNK = 4096
comptime _MAX_ELEMENTS = 9007199254740992  # 2**53

comptime _W_ZERO = UInt64(0)
comptime _W_ONE = UInt64(0x3FF0000000000000)
comptime _W_HALF = UInt64(0x3FE0000000000000)
comptime _W_NEG_HALF = UInt64(0xBFE0000000000000)
comptime _W_INF = UInt64(0x7FF0000000000000)
comptime _W_NEG_INF = UInt64(0xFFF0000000000000)

#: `_count_bad`'s rules
comptime _CHECK_CONFIDENCE = 0  # outside [0, 1] (NaN passes, as SciPy's comparison lets it)
comptime _CHECK_SHAPE = 1       # not positive, not finite or NaN
comptime _CHECK_DF = 2          # not positive or NaN (Student's t takes an infinite df)
comptime _CHECK_SCALE = 3       # negative or NaN


def _method_name(m: Int) -> String:
    if m == DM_MEAN:
        return "mean"
    if m == DM_VAR:
        return "var"
    if m == DM_STD:
        return "std"
    if m == DM_MEDIAN:
        return "median"
    if m == DM_SUPPORT:
        return "support"
    if m == DM_INTERVAL:
        return "interval"
    if m == DM_STATS:
        return "stats"
    if m == DM_MOMENT:
        return "moment"
    if m == DM_ENTROPY:
        return "entropy"
    if m == DM_EXPECT:
        return "expect"
    return "rvs"


def _number(address: Int, dtype: Int, i: Int) -> Float64:
    """Element i of a lent float64 or float32 array, as float64."""
    if dtype == MEMBER_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[i])
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[i]


def _count_bad(address: Int, dtype: Int, count: Int, rule: Int) -> Int:
    """How many of the lent array's elements break `rule` (fixed chunks across the host's cores)."""
    if count <= 0:
        return 0
    var chunks = (count + _CHECK_CHUNK - 1) // _CHECK_CHUNK
    var bad = List[Int](length=chunks, fill=0)
    var counts = bad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def one(c: Int) {imm address, imm dtype, imm count, imm rule, imm counts}:
        var found = 0
        for i in range(c * _CHECK_CHUNK, min((c + 1) * _CHECK_CHUNK, count)):  # one chunk's elements
            var v = _number(address, dtype, i)
            if rule == _CHECK_CONFIDENCE:
                if v < 0.0 or v > 1.0:
                    found += 1
            elif rule == _CHECK_SCALE:
                if not (v >= 0.0):
                    found += 1
            elif not (v > 0.0) or (rule == _CHECK_SHAPE and v - v != 0.0):
                found += 1
        counts[c] = found

    host_parallelize(one, chunks, count)
    var total = 0
    for c in range(chunks):  # small-loop(the chunks' counts)
        total += bad[c]
    return total


def _operand_used(op: Int, k: Int) -> Bool:
    var m = op % DM_STRIDE
    if k == 0:
        return m == DM_INTERVAL or m == DM_MOMENT or m == DM_EXPECT
    if k == 5:
        return m == DM_EXPECT
    if k >= 3:
        return True
    return k <= _shape_count(ST_DIST_BASE + 8 * (op // DM_STRIDE))


def _without_leading_ones(shape: List[Int]) -> List[Int]:
    """`shape` less its leading axes of one (scipy/stats `_argcheck_rvs` squeeze_left)."""
    var out = List[Int]()
    for k in range(len(shape)):  # small-loop(an array's axes)
        if len(out) > 0 or shape[k] != 1:
            out.append(shape[k])
    return out^


def _rvs_shape(a: F5IntPtr, q: F5IntPtr, where: String, params: List[Int]) raises -> List[Int]:
    """scipy/stats `_argcheck_rvs`: size None draws the parameters' broadcast shape (its leading axes of one dropped);
    a given size (an int is one length) must be a shape they broadcast to."""
    var base = _without_leading_ones(params)
    if a[_A_EXTRA] == 0:
        return base^
    var given = List[Int]()
    var lengths = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[_A_EXTRA])
    for k in range(q[_I_EXTRA_COUNT]):  # small-loop(the size's axes)
        var e = Int(lengths[k])
        if e < 0:
            raise Error("ValueError: negative dimensions are not allowed")
        given.append(e)
    var size = List[Int](length=max(len(base) - len(given), 0), fill=1)
    size.extend(given.copy())
    var lead = len(size) - len(base)
    for k in range(len(base)):  # small-loop(the parameters' axes)
        if base[k] != 1 and base[k] != size[lead + k]:
            raise Error("ValueError: " + where + ": size does not match the broadcast shape of the parameters. "
                        + _np_shape(given) + ", " + _np_shape(size) + ", " + _np_shape(base))
    return size^


def _refuse_rvs_domain(op: Int, where: String, a: F5IntPtr, q: F5IntPtr, counts: List[Int]) raises:
    """SciPy's one refusal of rvs' arguments: a shape outside its domain or a scale below 0."""
    var bad = 0
    for k in range(1, 5):  # small-loop(the shape and scale operands)
        if k == 3 or a[k] == 0 or not _operand_used(op, k):
            continue
        var rule = _CHECK_SCALE if k == 4 else (_CHECK_DF if op // DM_STRIDE == 1 else _CHECK_SHAPE)
        bad += _count_bad(a[k], q[_I_DTYPE + k], counts[k], rule)
    if bad > 0:
        raise Error("ValueError: " + where + ": Domain error in arguments. The `scale` parameter must be positive for "
                    + "all distributions, and many distributions have restrictions on shape parameters. Please see the "
                    + "`scipy.stats." + _dist_name(op // DM_STRIDE) + "` documentation for details.")


def _order_check(where: String, address: Int, dtype: Int, rank: Int) raises:
    """moment's order, in SciPy's words: one non-negative integer."""
    if rank != 0:
        raise Error("ValueError: " + where + ": order must be one integer, got an array of rank " + String(rank))
    var v = _number(address, dtype, 0)
    if not (v >= -Float64(_MAX_ELEMENTS) and v <= Float64(_MAX_ELEMENTS)) or Float64(Int(v)) != v:
        raise Error("ValueError: Moment must be an integer.")
    if v < 0.0:
        raise Error("ValueError: Moment must be positive.")
    if v > Float64(DIST_ORDER_MAX):
        raise Error("ValueError: " + where + ": order must be at most " + String(DIST_ORDER_MAX))


def _run(op: Int, a: F5IntPtr, q: F5IntPtr, compute: NativeDescriptorCall) raises -> Int:
    var d = op // DM_STRIDE
    var m = op % DM_STRIDE
    var where = "mojolearn.stats." + _dist_name(d) + "." + _method_name(m)
    var plan = List[UInt64](length=DIST_PLAN_WORDS, fill=UInt64(0))
    var shapes = List[List[Int]]()
    var present = List[Int]()
    var counts = List[Int](length=DIST_OPERANDS, fill=0)
    for k in range(DIST_OPERANDS):  # driver-loop: over the six operand slots
        var base = TP_OPS + k * TP_OP_WORDS
        if a[k] == 0 or not _operand_used(op, k):
            if _operand_used(op, k) and (k == 1 or k == 2 or (k == 0 and m != DM_EXPECT)
                                         or (k == 4 and _shape_in_scale(ST_DIST_BASE + 8 * d))):
                raise Error("RuntimeError: " + where + ": a required argument is not lent")
            plan[base + TP_MODE] = UInt64(TM_ABSENT)
            if k == 4:
                plan[base + TP_DEFAULT] = _W_ONE
            elif m == DM_EXPECT and k == 0:
                plan[base + TP_DEFAULT] = _W_NEG_INF  # lb None: the support's lower end
            elif m == DM_EXPECT and k == 5:
                plan[base + TP_DEFAULT] = _W_INF
            continue
        var dtype = q[_I_DTYPE + k]
        if dtype != MEMBER_F64 and dtype != MEMBER_F32:
            raise Error("TypeError: " + where + ": an argument is not a real numeric array (dtype code "
                        + String(dtype) + ")")
        var shape = f5_rank_shape(q, k, _I_EXTENTS + 8 * k)
        counts[k] = f5_count(shape)
        shapes.append(shape^)
        present.append(k)
    if m == DM_MOMENT:
        _order_check(where, a[0], q[_I_DTYPE], q[0])
    elif m == DM_INTERVAL and _count_bad(a[0], q[_I_DTYPE], counts[0], _CHECK_CONFIDENCE) > 0:
        raise Error("ValueError: " + where + ": confidence must be between 0 and 1 inclusive")
    var result_shape = _broadcast(shapes)
    if m == DM_RVS:
        _refuse_rvs_domain(op, where, a, q, counts)
        result_shape = _rvs_shape(a, q, where, result_shape)
        for j in range(len(shapes)):  # small-loop(the parameters: their leading ones may pass the size's rank)
            shapes[j] = _without_leading_ones(shapes[j])
        # (lane w742: the flag was read as 1 for None, so a given seed drew seed 0's values)
        plan[DP_SEED] = UInt64(q[_I_SEED]) if q[_I_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, where)
    if len(result_shape) > TAILS_RANK_MAX:
        raise Error("ValueError: " + where + ": the result has " + String(len(result_shape))
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    var n = 1
    for k in range(len(result_shape)):  # small-loop(the result's axes)
        if result_shape[k] > 0 and n > _MAX_ELEMENTS // result_shape[k]:
            raise Error("ValueError: array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum "
                        + "possible size.")
        n *= result_shape[k]
    for j in range(len(present)):  # driver-loop: over the present operands
        _put_operand(plan, present[j], shapes[j], q[_I_DTYPE + present[j]], result_shape)
    plan[TP_N] = UInt64(n)
    plan[TP_RANK] = UInt64(len(result_shape))
    for k in range(len(result_shape)):  # driver-loop: over the result's axes
        plan[TP_EXT + k] = UInt64(result_shape[k])
    plan[DP_FLAG] = UInt64(1 if m == DM_EXPECT and q[_I_CONDITIONAL] != 0 else 0)
    # the answered arrays: each its name, its compute code and the quantile's two words
    var names = List[String]()
    var codes = List[Int]()
    var c0 = List[UInt64](length=4, fill=_W_ZERO)
    var c1 = List[UInt64](length=4, fill=_W_ZERO)
    if m == DM_SUPPORT or m == DM_INTERVAL:
        names.append(String("low"))
        names.append(String("high"))
        codes.append(DK_QUANTILE)
        codes.append(DK_QUANTILE)
        if m == DM_SUPPORT:
            c0[1] = _W_ONE  # the quantiles at 0 and 1
        else:
            c0[0] = _W_HALF  # (1 - confidence) / 2 and (1 + confidence) / 2
            c1[0] = _W_NEG_HALF
            c0[1] = _W_HALF
            c1[1] = _W_HALF
    elif m == DM_STATS:
        var letters = fn_text(a[_A_EXTRA], q[_I_EXTRA_COUNT]) if a[_A_EXTRA] != 0 else String("mv")
        for k in range(letters.byte_length()):  # small-loop(the letters of one short text, by byte: m v s k)
            var letter = Int(letters.as_bytes()[k])
            if letter != 109 and letter != 118 and letter != 115 and letter != 107:
                raise Error("ValueError: " + where + ": moments is made of the letters 'mvsk', got '" + letters + "'")
        if "m" in letters:
            names.append(String("mean"))
            codes.append(DK_MEAN)
        if "v" in letters:
            names.append(String("variance"))
            codes.append(DK_VAR)
        if "s" in letters:
            names.append(String("skewness"))
            codes.append(DK_SKEW)
        if "k" in letters:
            names.append(String("kurtosis"))
            codes.append(DK_KURT)
        if len(names) == 0:
            raise Error("ValueError: " + where + ": moments must name at least one of 'm', 'v', 's', 'k'")
    else:
        names.append(String("result"))
        c0[0] = _W_HALF  # (the median's: the quantile at 1/2)
        if m == DM_MEAN:
            codes.append(DK_MEAN)
        elif m == DM_VAR:
            codes.append(DK_VAR)
        elif m == DM_STD:
            codes.append(DK_STD)
        elif m == DM_MEDIAN:
            codes.append(DK_QUANTILE)
        elif m == DM_MOMENT:
            codes.append(DK_MOMENT)
        elif m == DM_ENTROPY:
            codes.append(DK_ENTROPY)
        elif m == DM_EXPECT:
            codes.append(DK_EXPECT)
        else:
            codes.append(DK_RVS)
    var fields = List[ResultArray]()
    for f in range(len(names)):  # driver-loop: over the answered arrays (at most four), one compute call each
        fields.append(f5_field(names[f].copy(), MEMBER_F64, result_shape, False))
        if n == 0:
            continue
        plan[DP_C0] = c0[f]
        plan[DP_C1] = c1[f]
        var addresses: List[Int] = [Int(plan.unsafe_ptr()), a[0] if _operand_used(op, 0) else 0, a[1], a[2], a[3],
                                    a[4], a[5], f5_addr(fields[f])]
        var ints: List[Int] = [n]
        _ = native_descriptor_call(compute, DK_STRIDE * d + codes[f], addresses, ints, List[Float64]())
    _ = len(plan)  # read by the compute entry through its address: named again past the calls
    var handle_at = List[Int](length=1, fill=0)
    f5_mint(fields^, Int(handle_at.unsafe_ptr()))
    return handle_at[0]


def stats_dist_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != STATS_DIST_ADDRESSES or np != STATS_DIST_INTS or nf != STATS_DIST_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: mojolearn.stats distributions entry: the request layout differs")
        # (lane w731) a discrete distribution serves mean, var, std and stats
        if (operation < 0 or operation >= DM_STRIDE * ST_DIST_COUNT or operation % DM_STRIDE >= DM_COUNT
                or (operation >= DM_STRIDE * ST_CONTINUOUS and operation % DM_STRIDE > DM_STD
                    and operation % DM_STRIDE != DM_STATS)):
            raise Error("RuntimeError: mojolearn.stats distributions entry: unknown operation " + String(operation))
        var a = F5IntPtr(unsafe_from_address=aa)
        var q = F5IntPtr(unsafe_from_address=pp)
        if not a[_A_COMPUTE]:
            raise Error("RuntimeError: mojolearn.stats distributions entry: no compute entry on this column")
        var compute = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[_A_COMPUTE])[0]
        F5IntPtr(unsafe_from_address=result)[] = _run(operation, a, q, compute)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
