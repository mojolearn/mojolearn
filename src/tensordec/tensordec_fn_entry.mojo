# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF mojolearn.tensor (lane w1362, 2026-12-31): the table "mojolearn.tensor.functions.v1", one `NativeDescriptorCall`
that serves both columns: every step is an operation of the kit its companions name (tensordec/function_rows_tensordec.mojo).
core/schema/functions/tensor.json describes the public functions over the operations below.

THE REQUEST begins as the linalg table's (gemm/linalg_fn_entry.mojo THE REQUEST), whose helpers and kit are called: the three companions
at addresses 0 to 2, input j at address 3 + j, its dtype at int 8 + j and its rank and extents at ints 16 + 9 j .. 24 + 9 j. Beside them
two ARRAY LISTS at addresses 22 and 23 (word 0 the count; four words an item: address, columns, dtype, the address of its rank and
extents), and two lists of whole numbers, float64 words, at addresses 14 (the ranks) and 21 (modes, or a shape), their counts at ints 71
and 72. The settings follow at the ints _Q_* and the floats _F_*.

  op  inputs                                     answers
   0  X                                          mode _Q_MODE's unfolding
   1  X (an unfolding), the shape at 21          the tensor
   2  X, Y (a matrix or a vector)                X times Y along a mode
   3  X, list 22                                 the same along several
   4  list 22                                    the Kronecker product
   5  list 22, Y (weights), K (mask)             the Khatri-Rao product
   6  X, Y                                       the inner product, or the contraction of n modes
   7  list 22                                    the outer product
   8  X, Y (weights), list 22 (factors)          the unfolding times the Khatri-Rao product of the other factors
   9  Y (weights), list 22 (factors), K (mask)   the tensor of a CP decomposition
  10  X (the core), list 22 (factors)            the tensor of a Tucker decomposition
  11  list 22 (cores)                            the tensor of a train, or of a ring
  12  list 22 (cores of four axes)               the tensor of a matrix' train
  13  X, K (mask), list 23 (the start)           weights, factors_k, errors, sparse_component (tensordec/cp.mojo)
  14  X, K, list 23                              core, factors_k, errors (tensordec/tucker.mojo)
  15  X                                          factors_k (tensordec/train.mojo)
  16  X of 2 d axes                              factors_k of four axes
  17  X                                          factors_k of a ring
  18  X, symmetric                               weights, factor
  19  X, K                                       low_rank, sparse, errors
  20  list 22 (the slices), list 23              weights, factors_k, projections_k, errors (tensordec/slices.mojo)
  21  X, Y (a gradient of 13's weights), list    grad_tensor (tensordec/unrolled.mojo)
      22 (of its factors), list 23
  22  X, Y and input 2 (gradients of 19's two    grad_X
      parts), K

THE RESULT: a RESULT this entry mints. AN ARRAY LENT ON THE DEVICE is read where it lies and every array answered stays there, but the
errors, a number a sweep that the host ended the iteration by. CARE: once per call. No state: a second binary compiling this file holds
nothing."""
from std.math import isfinite
from core.device_write import on_device
from core.fn_entry_kit import fn_lent
from core.lent_call import LentCall, lent_inputs
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.tensor_view import shape_text
from decomposition.planar_kit import MxIntPtr, StackOut
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import (
    LINALG_FN_ADDRESSES, LINALG_FN_CALL, LINALG_FN_DTYPE0, LINALG_FN_IN0, LINALG_FN_LENT, LINALG_FN_OWN_WORDS, _kit, _lent_call,
    linalg_fn_given, linalg_fn_mint, linalg_fn_own_words, linalg_fn_shape,
)
from tensordec.cp import CP_ALS, CP_HALS, CP_PASSES_EXACT, CP_RANDOM, CP_SAMPLED, CpAsk, CpPath, cp_fit, cp_lent, cp_symmetric
from tensordec.slices import s2_fit
from tensordec.steps import (
    TN_AXES, TnArray, tn_chain, tn_count, tn_cp_whole, tn_fits, tn_folded, tn_line, tn_mode, tn_mttkrp, tn_permuted, tn_refused, tn_same,
    tn_unfolded,
)
from tensordec.train import RpAsk, RpPath, TrMade, TrWay, rpca_fit, tr_fit, tr_whole, tt_fit
from tensordec.unrolled import cp_sampled_back, rpca_back  # lane w1432
from tensordec.tucker import TkAsk, tk_fit, tk_times
from x_decomp.linalg_ops_kit_run import LinKit, OP_MUL

comptime TF_ABI = "mojolearn.tensor.functions.v1"
comptime TF_OPERATION_COUNT = 23
comptime TF_OPERATIONS = "0 unfold -;1 fold -;2 mode_dot -;3 multi_mode_dot -;4 kronecker -;5 khatri_rao -;6 inner -;7 outer -;8 unfolding_dot_khatri_rao -;9 cp_to_tensor -;10 tucker_to_tensor -;11 tt_to_tensor -;12 tt_matrix_to_tensor -;13 parafac -;14 tucker -;15 tensor_train -;16 tensor_train_matrix -;17 tensor_ring -;18 symmetric_parafac_power_iteration -;19 robust_pca -;20 parafac2 -;21 randomised_parafac_vjp -;22 robust_pca_vjp -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime TF_ADDRESSES = LINALG_FN_ADDRESSES
comptime TF_INTS = 96
comptime TF_FLOATS = 15

comptime TF_UNFOLD = 0
comptime TF_FOLD = 1
comptime TF_MODE_DOT = 2
comptime TF_MULTI_MODE_DOT = 3
comptime TF_KRONECKER = 4
comptime TF_KHATRI_RAO = 5
comptime TF_INNER = 6
comptime TF_OUTER = 7
comptime TF_MTTKRP = 8
comptime TF_CP_TENSOR = 9
comptime TF_TUCKER_TENSOR = 10
comptime TF_TT_TENSOR = 11
comptime TF_TT_MATRIX_TENSOR = 12
comptime TF_PARAFAC = 13
comptime TF_TUCKER = 14
comptime TF_TRAIN = 15
comptime TF_TRAIN_MATRIX = 16
comptime TF_RING = 17
comptime TF_SYMMETRIC = 18
comptime TF_ROBUST = 19
comptime TF_SLICES = 20
comptime TF_SAMPLED_BACK = 21
comptime TF_ROBUST_BACK = 22

# the addresses of the lists
comptime _A_RANKS = LINALG_FN_LENT
comptime _A_SIGNLESS = 20
comptime _A_WHOLE = 21
comptime _A_LIST = 22
comptime _A_START = 23
comptime _LIST_WORDS = 4
# the inputs
comptime _X = 0
comptime _Y = 1
comptime _THIRD = 2
comptime _MASK = 3
# the settings' ints
comptime _Q_RANKS = 71
comptime _Q_WHOLE = 72
comptime _Q_MODE = 73
comptime _Q_MOST = 74
comptime _Q_INIT = 75
comptime _Q_NORMALIZE = 76
comptime _Q_ORTHOGONAL = 77
comptime _Q_SEED = 78
comptime _Q_SEED_GIVEN = 79
comptime _Q_ERRORS = 80
comptime _Q_CRITERION = 81
comptime _Q_SAMPLES = 82
comptime _Q_STAGNATION = 83
comptime _Q_ORTHOGONAL_WORD = 84  # 1: _Q_ORTHOGONAL is a bool, every sweep or none
comptime _Q_TURNED = 85
comptime _Q_SKIP = 86
comptime _Q_SKIP_GIVEN = 87
comptime _Q_SIGNLESS = 86        # of non_negative_parafac_hals: 1 every mode, 2 those at _A_SIGNLESS, _Q_SIGNLESS_COUNT of them
comptime _Q_SIGNLESS_COUNT = 87
comptime _Q_SPARSITY = 86        # of parafac: 0 None, 1 a count, 2 a share, the float _F_SPARSITY
comptime _Q_SPARSITY_COUNT = 87
comptime _Q_REVERSE = 88
comptime _Q_N_MODES = 89
comptime _Q_N_GIVEN = 90
comptime _Q_FORM = 91  # fixed: which member of a family
comptime _Q_REPEATS = 92
comptime _Q_SVD = 92  # of every decomposition but the symmetric one: tensordec/steps.mojo TN_TRUNCATED, TN_SYMEIG, TN_RANDOMIZED
comptime _Q_ITERATIONS = 93
comptime _Q_EXACT = 93  # of non_negative_parafac_hals, which has no iterations inside
comptime _Q_RANK = 94  # of a CP decomposition: one number
comptime _Q_LINE = 95
# the settings' floats
comptime _F_TOL = 8
comptime _F_L2 = 9
comptime _F_REG_E = 10
comptime _F_SPARSITY = 10  # of parafac
comptime _F_REG_J = 11
comptime _F_MU = 12
comptime _F_MU_MOST = 13
comptime _F_RATE = 14

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the arguments


def _input(a: MxIntPtr, which: Int, name: String, least: Int, who: String) raises -> TnArray:
    """Input `which`, of `least` axes or more and of an element or more, its words finite."""
    var x = TnArray(a[unsafe_offset=LINALG_FN_IN0 + which], linalg_fn_shape(a, which),
                    a[unsafe_offset=LINALG_FN_CALL] != 0 and _lent_call(a)[].lies(which))
    _sound(x, name, least, who)
    return x^


def _sound(x: TnArray, name: String, least: Int, who: String) raises:
    if len(x.dims) < least or x.count() < 1:
        raise tn_refused(who, name + " has shape " + shape_text(x.dims) + ": it needs " + String(least) + " axes or more, and an element")
    if not x.finite():
        raise Error("ValueError: mojolearn.tensor." + who + ": " + name + " must not contain infs or NaNs")


def _list(a: MxIntPtr, slot: Int, name: String, who: String) raises -> List[TnArray]:
    """The arrays of the list at address `slot`, each of an axis or more; none where no list was given."""
    var found = List[TnArray]()
    if a[unsafe_offset=slot] == 0:
        return found^
    var table = _I64P(unsafe_from_address=a[unsafe_offset=slot])
    for k in range(Int(table[unsafe_offset=0])):  # small-loop(the call's list of arrays)
        var item = table.unsafe_offset(1 + _LIST_WORDS * k)
        var block = _I64P(unsafe_from_address=Int(item[unsafe_offset=3]))
        var dims = List[Int]()
        for d in range(Int(block[unsafe_offset=0])):  # small-loop(an array's axes: at most 8)
            dims.append(Int(block[unsafe_offset=1 + d]))
        var x = TnArray(Int(item[unsafe_offset=0]), dims^, on_device(Int(item[unsafe_offset=2])))
        _sound(x, name + "[" + String(k) + "]", 1, who)
        found.append(x^)
    return found^


def _lists_there(a: MxIntPtr) -> Bool:
    """One of the lists' arrays lies on the device."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        for slot in range(_A_LIST, _A_START + 1):  # small-loop(the two lists)
            if a[unsafe_offset=slot] == 0:
                continue
            var table = _I64P(unsafe_from_address=a[unsafe_offset=slot])
            for k in range(Int(table[unsafe_offset=0])):  # small-loop(a list's arrays)
                if on_device(Int(table[unsafe_offset=1 + _LIST_WORDS * k + 2])):
                    return True
    return False


def _whole(a: MxIntPtr, q: MxIntPtr, slot: Int, count_at: Int) -> List[Int]:
    """A list of whole numbers."""
    var words = fn_lent[DType.float64](a[unsafe_offset=slot], q[unsafe_offset=count_at])
    var found = List[Int](capacity=len(words))
    for k in range(len(words)):  # small-loop(a number a mode)
        found.append(Int(words[k]))
    return found^


def _mode(value: Int, n: Int, name: String, who: String) raises -> Int:
    """A mode of n, a negative one counted from the last."""
    var at = value + n if value < 0 else value
    if at < 0 or at >= n:
        raise tn_refused(who, name + " is " + String(value) + ": the tensor has " + String(n) + " modes")
    return at


def _modes(a: MxIntPtr, q: MxIntPtr, n: Int, name: String, who: String) raises -> List[Int]:
    """The list of modes, each once."""
    return _named_once(_whole(a, q, _A_WHOLE, _Q_WHOLE), n, name, who)


def _named_once(var found: List[Int], n: Int, name: String, who: String) raises -> List[Int]:
    """Modes of n, a negative one counted from the last, each once."""
    for k in range(len(found)):  # small-loop(the modes given)
        found[k] = _mode(found[k], n, name, who)
        for j in range(k):  # small-loop(the modes before it)
            if found[j] == found[k]:
                raise tn_refused(who, name + " names mode " + String(found[k]) + " twice")
    return found^


def _ranks(a: MxIntPtr, q: MxIntPtr, n: Int, who: String) raises -> List[Int]:
    """A rank for each of n modes: the numbers given, or one for all."""
    var found = _whole(a, q, _A_RANKS, _Q_RANKS)
    if len(found) == 1 and n > 1:
        found.resize(n, Int(found[0]))
    if len(found) != n:
        raise tn_refused(who, "rank has " + String(len(found)) + " numbers for " + String(n) + " modes: give one, or one for each")
    for k in range(n):  # small-loop(the modes)
        if found[k] < 1:
            raise tn_refused(who, "a rank is a whole number of at least 1, got " + String(found[k]))
    return found^


def _ends_ranks(a: MxIntPtr, q: MxIntPtr, n: Int, ring: Bool, who: String) raises -> List[Int]:
    """The n + 1 ranks of a train or a ring: one number stands for every rank between two modes (of a ring, for its ends too)."""
    var found = _whole(a, q, _A_RANKS, _Q_RANKS)
    if len(found) == 1:
        found.resize(n + 1, Int(found[0]))
        if not ring:
            found[0] = 1
            found[n] = 1
    if len(found) != n + 1:
        raise tn_refused(who, "rank has " + String(len(found)) + " numbers: give one, or " + String(n + 1) + ", one before each mode and the last")
    for k in range(n + 1):  # small-loop(the ranks)
        if found[k] < 1:
            raise tn_refused(who, "a rank is a whole number of at least 1, got " + String(found[k]))
    if found[0] != found[n] or (not ring and found[0] != 1):
        raise tn_refused(who, "rank begins with " + String(found[0]) + " and ends with " + String(found[n])
            + (String(": the two ends of a ring are one rank") if ring else String(": a train begins and ends with 1")))
    return found^


def _seed(q: MxIntPtr, who: String) raises -> UInt64:
    if q[unsafe_offset=_Q_SEED_GIVEN] == 0:
        return seed_of_none(SEED_NONE_SAMPLER, String("mojolearn.tensor.") + who)
    return UInt64(q[unsafe_offset=_Q_SEED])


def _tolerance(value: Float64, name: String, who: String) raises -> Float64:
    if not isfinite(value) or value < 0.0:
        raise tn_refused(who, name + " must be a number of at least 0, got " + String(value))
    return value


def _positive(value: Float64, name: String, who: String) raises -> Float64:
    if not isfinite(value) or value <= 0.0:
        raise tn_refused(who, name + " must be a positive number, got " + String(value))
    return value


def _at_least(value: Int, least: Int, name: String, who: String) raises -> Int:
    if value < least:
        raise tn_refused(who, name + " must be at least " + String(least) + ", got " + String(value))
    return value


def _masks(a: MxIntPtr, x: TnArray, who: String) raises -> List[TnArray]:
    """The mask, of x's shape, or none."""
    var found = List[TnArray]()
    if linalg_fn_given(a, _MASK):
        var mask = _input(a, _MASK, String("mask"), 1, who)
        if not tn_same(mask.dims, x.dims):
            raise tn_refused(who, "mask has shape " + shape_text(mask.dims) + " and the tensor " + shape_text(x.dims))
        found.append(mask^)
    return found^


def _same_rank(factors: List[TnArray], who: String) raises -> Int:
    """The columns every factor has."""
    if len(factors) < 1 or len(factors) > TN_AXES:
        raise tn_refused(who, "there are " + String(len(factors)) + " factors: from 1 to 8 are taken")
    for k in range(len(factors)):  # small-loop(the factors)
        ref f = factors[k]
        if len(f.dims) != 2 or f.dims[1] != factors[0].dims[len(factors[0].dims) - 1]:
            raise tn_refused(who, "factors[" + String(k) + "] has shape " + shape_text(f.dims)
                + ": every factor is a matrix, and all have the same number of columns")
    return factors[0].dims[1]


def _weights(a: MxIntPtr, mut kit: LinKit, rank: Int, who: String) raises -> Int:
    """The weights as a row, -1 where none were given."""
    if not linalg_fn_given(a, _Y):
        return -1
    var w = _input(a, _Y, String("weights"), 1, who)
    if len(w.dims) != 1 or w.dims[0] != rank:
        raise tn_refused(who, "weights has shape " + shape_text(w.dims) + ": one number for each of the " + String(rank) + " components")
    return w.on(kit, 1, rank)


# ---------------------------------------------------------------- the fields


def _field(a: MxIntPtr, mut kit: LinKit, var name: String, shape: List[Int], m: Int) raises:
    var made = StackOut(a, name^, shape)
    made.put(kit, m, 0)
    made.end(a)


def _kept_field(a: MxIntPtr, mut kit: LinKit, var name: String, shape: List[Int], p: Planar) raises:
    """A matrix a fit left, which the caller names after the kit's end."""
    var m = cp_lent(kit, p)
    _field(a, kit, name^, shape, m)


def _errors_field(a: MxIntPtr, mut kit: LinKit, q: MxIntPtr, errors: List[Float32]) raises:
    """The error after every sweep, where the call asked for it."""
    if q[unsafe_offset=_Q_ERRORS] == 0:
        return
    var count = len(errors)
    var line = kit.zeros(1, max(count, 1))
    var p = kit.ptr(line)
    for k in range(count):  # small-loop(a number a sweep)
        p[unsafe_offset=k] = errors[k]
    var made = StackOut(a, String("errors"), [count])
    if count > 0:
        made.put(kit, line, 0)
    made.end(a)


# ---------------------------------------------------------------- the products


def _dropped(dims: List[Int], gone: List[Bool]) -> List[Int]:
    """The extents but those of the modes a vector took."""
    var left = List[Int]()
    for k in range(len(dims)):  # small-loop(the modes)
        if not gone[k]:
            left.append(dims[k])
    return left^


def _times(a: MxIntPtr, mut kit: LinKit, x: TnArray, parts: List[TnArray], modes: List[Int], turned: Bool, who: String) raises:
    """x times each of `parts` along its mode: a matrix (J, I) (turned: (I, J)), or a vector of I numbers, whose mode is summed away."""
    var dims = x.dims.copy()
    var gone = List[Bool](length=len(dims), fill=False)
    var t = x.on(kit, 1, x.count())
    for k in range(len(parts)):  # driver-loop: over the matrices given
        ref part = parts[k]
        var mode = modes[k]
        var vector = len(part.dims) == 1
        var wide = part.dims[0] if vector or turned else part.dims[len(part.dims) - 1]
        if len(part.dims) > 2 or wide != x.dims[mode]:
            raise tn_refused(who, "an array of shape " + shape_text(part.dims) + " does not fit mode " + String(mode) + ", which has "
                + String(x.dims[mode]) + " places" + (String(" (transpose: the rows are summed over)") if turned else String("")))
        gone[mode] = vector
        var m = part.on(kit, 1, wide) if vector else part.on(kit, part.dims[0], part.dims[1])
        var size = dims.copy()
        size[mode] = 1 if vector else part.dims[1 if turned else 0]
        tn_fits(size, who)
        t = tn_mode(kit, t, dims, mode, m, turned and not vector)
    _field(a, kit, String("tensor"), _dropped(dims, gone), t)


def _products(operation: Int, a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    if operation == TF_UNFOLD:
        var who = String("unfold")
        var x = _input(a, _X, String("tensor"), 1, who)
        var mode = _mode(q[unsafe_offset=_Q_MODE], len(x.dims), String("mode"), who)
        var t = x.on(kit, 1, x.count())
        var made = tn_unfolded(kit, t, x.dims, mode)
        _field(a, kit, String("unfolded"), [kit.r(made), kit.c(made)], made)
    elif operation == TF_FOLD:
        var who = String("fold")
        var x = _input(a, _X, String("unfolded_tensor"), 1, who)
        var dims = _whole(a, q, _A_WHOLE, _Q_WHOLE)
        if len(dims) < 1 or len(dims) > TN_AXES:
            raise tn_refused(who, "shape has " + String(len(dims)) + " extents: from 1 to 8 are taken")
        for k in range(len(dims)):  # small-loop(the extents given)
            _ = _at_least(dims[k], 1, String("an extent of shape"), who)
        tn_fits(dims, who)
        if tn_count(dims) != x.count():
            raise tn_refused(who, "an unfolding of shape " + shape_text(x.dims) + " does not fill shape " + shape_text(dims))
        var mode = _mode(q[unsafe_offset=_Q_MODE], len(dims), String("mode"), who)
        var t = x.on(kit, dims[mode], x.count() // dims[mode])
        _field(a, kit, String("tensor"), dims, tn_folded(kit, t, dims, mode))
    elif operation == TF_MODE_DOT:
        var who = String("mode_dot")
        var x = _input(a, _X, String("tensor"), 1, who)
        var mode = _mode(q[unsafe_offset=_Q_MODE], len(x.dims), String("mode"), who)
        var parts = List[TnArray]()
        parts.append(_input(a, _Y, String("matrix_or_vector"), 1, who))
        _times(a, kit, x, parts, [mode], q[unsafe_offset=_Q_TURNED] != 0, who)
    elif operation == TF_MULTI_MODE_DOT:
        var who = String("multi_mode_dot")
        var x = _input(a, _X, String("tensor"), 1, who)
        var parts = _list(a, _A_LIST, String("matrix_or_vec_list"), who)
        var modes = _modes(a, q, len(x.dims), String("modes"), who)
        if len(modes) == 0:
            for k in range(len(parts)):  # small-loop(the matrices given)
                modes.append(k)
        if len(modes) != len(parts) or len(parts) > len(x.dims):
            raise tn_refused(who, String(len(parts)) + " matrices for " + String(len(modes)) + " modes of a tensor that has "
                + String(len(x.dims)))
        if q[unsafe_offset=_Q_SKIP_GIVEN] != 0:
            var skip = _mode(q[unsafe_offset=_Q_SKIP], len(parts), String("skip"), who)
            _ = parts.pop(skip)
            _ = modes.pop(skip)
        _times(a, kit, x, parts, modes, q[unsafe_offset=_Q_TURNED] != 0, who)
    elif operation == TF_INNER:
        _inner(a, q, kit)
    elif operation == TF_OUTER:
        var who = String("outer")
        var parts = _list(a, _A_LIST, String("tensors"), who)
        var shape = List[Int]()
        var t = -1
        for k in range(len(parts)):  # driver-loop: over the tensors given
            shape.extend(Span(parts[k].dims))
            if len(shape) > TN_AXES:
                raise tn_refused(who, "the product has more than 8 axes")
            tn_fits(shape, who)
            if t < 0:
                t = parts[k].on(kit, parts[k].count(), 1)
                continue
            var row = parts[k].on(kit, 1, parts[k].count())
            var made = kit.mm(t, row)
            t = kit.reshape(made, kit.n(made), 1)
        _field(a, kit, String("tensor"), shape, t)
    else:
        _listed(operation, a, q, kit)


def _inner(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    var who = String("inner")
    var x = _input(a, _X, String("tensor1"), 1, who)
    var y = _input(a, _Y, String("tensor2"), 1, who)
    if q[unsafe_offset=_Q_N_GIVEN] == 0:
        if not tn_same(x.dims, y.dims):
            raise tn_refused(who, "the tensors have the shapes " + shape_text(x.dims) + " and " + shape_text(y.dims)
                + ": give n_modes to contract some modes alone")
        var one = x.on(kit, 1, x.count())
        var two = y.on(kit, 1, y.count())
        var each = kit.ew(OP_MUL, one, two)
        _field(a, kit, String("inner"), List[Int](), kit._sum(each, False))
        return
    var n = q[unsafe_offset=_Q_N_MODES]
    if n < 1 or n > min(len(x.dims), len(y.dims)):
        raise tn_refused(who, "n_modes is from 1 to the fewer modes of the two, got " + String(n))
    var shape = List[Int]()
    var middle = 1
    for k in range(len(x.dims) - n):  # small-loop(the modes)
        shape.append(x.dims[k])
    for k in range(n):  # small-loop(the modes)
        if x.dims[len(x.dims) - n + k] != y.dims[k]:
            raise tn_refused(who, "the last " + String(n) + " modes of " + shape_text(x.dims) + " are not the first ones of "
                + shape_text(y.dims))
        middle *= y.dims[k]
    for k in range(n, len(y.dims)):  # small-loop(the modes)
        shape.append(y.dims[k])
    if len(shape) > TN_AXES:
        raise tn_refused(who, "the answer has more than 8 axes")
    tn_fits(shape, who)
    var one = x.on(kit, x.count() // middle, middle)
    var two = y.on(kit, middle, y.count() // middle)
    _field(a, kit, String("inner"), shape, kit.mm(one, two))


def _listed(operation: Int, a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    """kronecker and khatri_rao: a product of the matrices of a list."""
    var who = String("kronecker") if operation == TF_KRONECKER else String("khatri_rao")
    var parts = _list(a, _A_LIST, String("matrices"), who)
    if q[unsafe_offset=_Q_SKIP_GIVEN] != 0:
        _ = parts.pop(_mode(q[unsafe_offset=_Q_SKIP], len(parts), String("skip_matrix"), who))
    if len(parts) < 1:
        raise tn_refused(who, "no matrix is left")
    if q[unsafe_offset=_Q_REVERSE] != 0:
        parts.reverse()
    for k in range(len(parts)):  # small-loop(the matrices)
        if len(parts[k].dims) != 2:
            raise tn_refused(who, "matrices[" + String(k) + "] has shape " + shape_text(parts[k].dims) + ": it must be a matrix")
    if operation == TF_KRONECKER:
        var rows = parts[0].dims[0]
        var cols = parts[0].dims[1]
        var t = parts[0].on(kit, rows, cols)
        for k in range(1, len(parts)):  # driver-loop: over the matrices
            var m = parts[k].dims[0]
            var n = parts[k].dims[1]
            var blocks: List[Int] = [rows, cols, m, n]
            tn_fits(blocks, who)
            var column = kit.reshape(t, rows * cols, 1)
            var row = parts[k].on(kit, 1, m * n)
            var each = kit.mm(column, row)
            var order: List[Int] = [0, 2, 1, 3]
            rows *= m
            cols *= n
            t = tn_permuted(kit, each, blocks, order, rows, cols)
        _field(a, kit, String("product"), [rows, cols], t)
        return
    var rank = parts[0].dims[1]
    var on = List[Int]()
    for k in range(len(parts)):  # driver-loop: over the matrices
        if parts[k].dims[1] != rank:
            raise tn_refused(who, "the matrices have " + String(rank) + " and " + String(parts[k].dims[1]) + " columns")
        on.append(parts[k].on(kit, parts[k].dims[0], rank))
    var w = _weights(a, kit, rank, who)
    if w >= 0:
        on[0] = kit.ew(OP_MUL, on[0], w)
    var t = tn_chain(kit, on, rank, who)
    if linalg_fn_given(a, _MASK):
        var mask = _input(a, _MASK, String("mask"), 1, who)
        if mask.count() != kit.r(t):
            raise tn_refused(who, "mask has shape " + shape_text(mask.dims) + ": one number for each of the " + String(kit.r(t)) + " rows")
        t = kit.ew(OP_MUL, t, mask.on(kit, kit.r(t), 1))
    _field(a, kit, String("product"), [kit.r(t), rank], t)


# ---------------------------------------------------------------- the tensor of a decomposition


def _rebuilt(operation: Int, a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    if operation == TF_MTTKRP:
        var who = String("unfolding_dot_khatri_rao")
        var x = _input(a, _X, String("tensor"), 2, who)
        var parts = _list(a, _A_LIST, String("factors"), who)
        var rank = _same_rank(parts, who)
        var mode = _mode(q[unsafe_offset=_Q_MODE], len(x.dims), String("mode"), who)
        if len(parts) != len(x.dims):
            raise tn_refused(who, String(len(parts)) + " factors for a tensor of " + String(len(x.dims)) + " modes")
        var on = List[Int]()
        var lines = List[Int]()
        for k in range(len(parts)):  # driver-loop: over the modes
            if parts[k].dims[0] != x.dims[k]:
                raise tn_refused(who, "factors[" + String(k) + "] has " + String(parts[k].dims[0]) + " rows for " + String(x.dims[k])
                    + " places")
            on.append(parts[k].on(kit, x.dims[k], rank))
            lines.append(tn_line(kit, on[k]))
        var t = x.on(kit, x.dims[0], x.count() // x.dims[0])
        var made = tn_mttkrp(kit, t, x.dims, on, lines, mode)
        var w = _weights(a, kit, rank, who)
        if w >= 0:
            made = kit.ew(OP_MUL, made, w)
        _field(a, kit, String("mttkrp"), [x.dims[mode], rank], made)
    elif operation == TF_CP_TENSOR:
        var who = String("cp_to_tensor")
        var parts = _list(a, _A_LIST, String("factors"), who)
        var rank = _same_rank(parts, who)
        var shape = List[Int]()
        var on = List[Int]()
        for k in range(len(parts)):  # driver-loop: over the modes
            shape.append(parts[k].dims[0])
            on.append(parts[k].on(kit, parts[k].dims[0], rank))
        tn_fits(shape, who)
        var made = tn_cp_whole(kit, on, _weights(a, kit, rank, who), who)
        if linalg_fn_given(a, _MASK):
            var mask = _input(a, _MASK, String("mask"), 1, who)
            if not tn_same(mask.dims, shape):
                raise tn_refused(who, "mask has shape " + shape_text(mask.dims) + " and the tensor " + shape_text(shape))
            made = kit.ew(OP_MUL, made, mask.on(kit, kit.r(made), kit.c(made)))
        _field(a, kit, String("tensor"), shape, made)
    elif operation == TF_TUCKER_TENSOR:
        var who = String("tucker_to_tensor")
        var core = _input(a, _X, String("core"), 1, who)
        var parts = _list(a, _A_LIST, String("factors"), who)
        if len(parts) != len(core.dims):
            raise tn_refused(who, String(len(parts)) + " factors for a core of " + String(len(core.dims)) + " modes")
        var modes = List[Int]()
        for k in range(len(parts)):  # small-loop(the modes)
            if len(parts[k].dims) != 2:
                raise tn_refused(who, "factors[" + String(k) + "] has shape " + shape_text(parts[k].dims) + ": it must be a matrix")
            modes.append(k)
        if q[unsafe_offset=_Q_SKIP_GIVEN] != 0:
            var skip = _mode(q[unsafe_offset=_Q_SKIP], len(parts), String("skip_factor"), who)
            _ = parts.pop(skip)
            _ = modes.pop(skip)
        _times(a, kit, core, parts, modes, q[unsafe_offset=_Q_TURNED] != 0, who)
    else:
        _trained(operation, a, q, kit)


def _trained(operation: Int, a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    """tt_to_tensor, tr_to_tensor (_Q_FORM 1) and tt_matrix_to_tensor."""
    var ring = q[unsafe_offset=_Q_FORM] != 0
    var paired = operation == TF_TT_MATRIX_TENSOR
    var who = String("tt_matrix_to_tensor") if paired else (String("tr_to_tensor") if ring else String("tt_to_tensor"))
    var given = _list(a, _A_LIST, String("factors"), who)
    var n = len(given)
    var axes = 4 if paired else 3
    if n < 1 or n * (axes - 2) > TN_AXES:
        raise tn_refused(who, "there are " + String(n) + " factors: the tensor has from 1 to 8 modes")
    var cores = List[TnArray]()
    var tops = List[Int]()
    var sides = List[Int]()
    for k in range(n):  # small-loop(the cores)
        ref f = given[k]
        if len(f.dims) != axes:
            raise tn_refused(who, "factors[" + String(k) + "] has shape " + shape_text(f.dims) + ": a core has " + String(axes) + " axes")
        if k > 0 and f.dims[0] != given[k - 1].dims[axes - 1]:
            raise tn_refused(who, "factors[" + String(k - 1) + "] ends with the rank " + String(given[k - 1].dims[axes - 1])
                + " and the next one begins with " + String(f.dims[0]))
        tops.append(f.dims[1])
        sides.append(f.dims[2] if paired else 1)
        var as_three: List[Int] = [f.dims[0], tops[k] * sides[k], f.dims[axes - 1]]
        cores.append(TnArray(f.address, as_three^, f.there))
    if cores[0].dims[0] != cores[n - 1].dims[2] or (not ring and cores[0].dims[0] != 1):
        raise tn_refused(who, "the first core begins with the rank " + String(cores[0].dims[0]) + " and the last one ends with "
            + String(cores[n - 1].dims[2]) + (String(": a ring closes with one rank") if ring else String(": a train has 1 at both ends")))
    var made = tr_whole(kit, cores, who)
    if not paired:
        _field(a, kit, String("tensor"), tops, made)
        return
    # the axes i_1 j_1 i_2 j_2 .. as i_1 i_2 .. j_1 j_2 ..
    var dims = List[Int]()
    var order = List[Int]()
    for k in range(n):  # small-loop(the cores)
        dims.append(tops[k])
        dims.append(sides[k])
        order.append(2 * k)
    for k in range(n):  # small-loop(the cores)
        order.append(2 * k + 1)
    tops.extend(Span(sides))
    _field(a, kit, String("tensor"), tops, tn_permuted(kit, made, dims, order, 1, kit.n(made)))


# ---------------------------------------------------------------- the decompositions


def _given_start(a: MxIntPtr, dims: List[Int], modes: List[Int], ranks: List[Int], who: String) raises -> List[TnArray]:
    """init_factors: a factor for every mode, or none."""
    var found = _list(a, _A_START, String("init_factors"), who)
    if len(found) == 0:
        return found^
    if len(found) != len(modes):
        raise tn_refused(who, "init_factors has " + String(len(found)) + " matrices for " + String(len(modes)) + " modes")
    for k in range(len(found)):  # small-loop(the modes)
        ref f = found[k]
        if len(f.dims) != 2 or f.dims[0] != dims[modes[k]] or f.dims[1] != ranks[k]:
            raise tn_refused(who, "init_factors[" + String(k) + "] has shape " + shape_text(f.dims) + " for (" + String(dims[modes[k]]) + ", "
                + String(ranks[k]) + ")")
    return found^


def _held(a: MxIntPtr, q: MxIntPtr, modes: List[Int], n: Int, started: Bool, name: String, who: String) raises -> List[Bool]:
    """Which of the factors stay as init_factors gives them."""
    var held = List[Bool](length=len(modes), fill=False)
    var named = _modes(a, q, n, name, who)
    if len(named) > 0 and not started:
        raise tn_refused(who, name + " holds factors as they are given: give init_factors too")
    for k in range(len(named)):  # small-loop(the modes held)
        held[named[k]] = True
    return held^


def _penalties(a: MxIntPtr, q: MxIntPtr, n: Int, who: String) raises -> List[Float64]:
    """sparsity_coefficients: a number of at least 0 for each of n modes, or one for all; none where none were given."""
    var found = List[Float64]()
    if a[unsafe_offset=_A_RANKS] == 0:
        return found^
    var words = fn_lent[DType.float64](a[unsafe_offset=_A_RANKS], q[unsafe_offset=_Q_RANKS])
    if len(words) != 1 and len(words) != n:
        raise tn_refused(who, "sparsity_coefficients has " + String(len(words)) + " numbers for " + String(n) + " modes: give one, or one for each")
    for k in range(n):  # small-loop(the modes)
        found.append(_tolerance(words[k if len(words) == n else 0], String("a number of sparsity_coefficients"), who))
    return found^


def _spikes(q: MxIntPtr, f: _F64P, all: Int, who: String) raises -> Int:
    """How many numbers the sparse part has: sparsity itself (_Q_SPARSITY 1), or that share of the tensor's (2)."""
    if all >= 1 << 24:
        raise tn_refused(who, "sparsity orders the tensor's numbers, and there are 2^24 of them or more")
    if q[unsafe_offset=_Q_SPARSITY] == 1:
        return _at_least(q[unsafe_offset=_Q_SPARSITY_COUNT], 1, String("sparsity, a whole number,"), who)
    var share = f[unsafe_offset=_F_SPARSITY]
    if not (share > 0.0 and share <= 1.0):
        raise tn_refused(who, "sparsity must be a whole number of at least 1, or a share of the tensor above 0 and at most 1, got " + String(share))
    return Int(share * Float64(all))


def _parafac(a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    var form = q[unsafe_offset=_Q_FORM]
    var names: List[String] = [String("parafac"), String("non_negative_parafac"), String("non_negative_parafac_hals"), String("randomised_parafac")]
    var who = names[form].copy()
    var x = _input(a, _X, String("tensor"), 2, who)
    var n = len(x.dims)
    var ask = CpAsk(who, form, _at_least(q[unsafe_offset=_Q_RANK], 1, String("rank"), who))
    ask.most = _at_least(q[unsafe_offset=_Q_MOST], 0, String("n_iter_max"), who)
    ask.start = q[unsafe_offset=_Q_INIT]
    ask.svd = q[unsafe_offset=_Q_SVD]
    ask.tol = _tolerance(f[unsafe_offset=_F_TOL], String("tol"), who)
    ask.seed = _seed(q, who)
    ask.normalize = q[unsafe_offset=_Q_NORMALIZE] != 0
    ask.orthogonalise = q[unsafe_offset=_Q_ORTHOGONAL]
    if q[unsafe_offset=_Q_ORTHOGONAL_WORD] != 0 and ask.orthogonalise != 0:
        ask.orthogonalise = ask.most
    ask.l2 = _tolerance(f[unsafe_offset=_F_L2], String("l2_reg"), who)
    ask.criterion = q[unsafe_offset=_Q_CRITERION]
    ask.want_errors = q[unsafe_offset=_Q_ERRORS] != 0
    ask.line = q[unsafe_offset=_Q_LINE] != 0
    if form == CP_HALS:
        if q[unsafe_offset=_Q_EXACT] != 0:
            ask.passes = CP_PASSES_EXACT
        ask.penalties = _penalties(a, q, n, who)
        if q[unsafe_offset=_Q_SIGNLESS] == 2:  # (a list; 1: 'all')
            var named = _named_once(_whole(a, q, _A_SIGNLESS, _Q_SIGNLESS_COUNT), n, String("nn_modes"), who)
            ask.signless = List[Bool](length=n, fill=False)
            for k in range(len(named)):  # small-loop(the modes named)
                ask.signless[named[k]] = True
            var lent = fn_lent[DType.float64](a[unsafe_offset=_A_SIGNLESS], q[unsafe_offset=_Q_SIGNLESS_COUNT])
            for k in range(len(lent)):  # small-loop(the modes named)
                if lent[k] != Float64(Int(lent[k])):
                    raise tn_refused(who, "nn_modes must hold whole numbers, got " + String(lent[k]))
    if q[unsafe_offset=_Q_SPARSITY] != 0 and form == CP_ALS:
        ask.spikes = _spikes(q, f, x.count(), who)
    if form == CP_SAMPLED:
        ask.samples = _at_least(q[unsafe_offset=_Q_SAMPLES], 1, String("n_samples"), who)
        ask.stagnation = _at_least(q[unsafe_offset=_Q_STAGNATION], 0, String("max_stagnation"), who)
        for k in range(n):  # small-loop(the modes)
            if x.count() // x.dims[k] >= 1 << 24:
                raise tn_refused(who, "an unfolding has 2^24 columns or more, which the samples do not reach")
    var modes = List[Int]()
    for k in range(n):  # small-loop(the modes)
        modes.append(k)
    var ranks = List[Int](length=n, fill=ask.rank)
    ask.given = _given_start(a, x.dims, modes, ranks, who)
    ask.fixed = _held(a, q, modes, n, len(ask.given) > 0, String("fixed_modes"), who)
    if ask.normalize:
        for k in range(n):  # small-loop(the modes)
            if ask.fixed[k]:
                raise tn_refused(who, "normalize_factors would change a factor that fixed_modes holds: ask for one of the two")
    var mask = _masks(a, x, who)
    var path = CpPath(False)
    var made = cp_fit(a, x, mask, ask, path)
    var kit = _kit(a)
    try:
        _kept_field(a, kit, String("weights"), [ask.rank], made.weights)
        for k in range(n):  # driver-loop: over the modes
            _kept_field(a, kit, String("factors_") + String(k), [x.dims[k], ask.rank], made.factors[k])
        _errors_field(a, kit, q, made.errors)
        if ask.spikes >= 0:
            _kept_field(a, kit, String("sparse_component"), x.dims, made.sparse)
    finally:
        kit.close()
    _ = len(made.factors)  # lent to the kit above
    _ = made.weights.rows
    _ = made.sparse.rows


def _tucker(a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    var form = q[unsafe_offset=_Q_FORM]
    var names: List[String] = [String("tucker"), String("partial_tucker"), String("non_negative_tucker"), String("hosvd")]
    var who = names[form].copy()
    var x = _input(a, _X, String("tensor"), 1, who)
    var n = len(x.dims)
    var modes = List[Int]()
    if form == 1:
        modes = _modes(a, q, n, String("modes"), who)
    if len(modes) == 0:
        for k in range(n):  # small-loop(the modes)
            modes.append(k)
    var ranks = _ranks(a, q, len(modes), who)
    for k in range(len(modes)):  # small-loop(the modes)
        if ranks[k] > x.dims[modes[k]]:
            raise tn_refused(who, "the rank " + String(ranks[k]) + " of mode " + String(modes[k]) + " is larger than its "
                + String(x.dims[modes[k]]) + " places")
    var ask = TkAsk(who, modes.copy(), ranks.copy())
    ask.most = _at_least(q[unsafe_offset=_Q_MOST], 0, String("n_iter_max"), who)
    ask.start = q[unsafe_offset=_Q_INIT]
    ask.svd = q[unsafe_offset=_Q_SVD]
    ask.tol = _tolerance(f[unsafe_offset=_F_TOL], String("tol"), who)
    ask.seed = _seed(q, who)
    ask.want_errors = q[unsafe_offset=_Q_ERRORS] != 0
    ask.nonnegative = form == 2
    ask.normalize = q[unsafe_offset=_Q_NORMALIZE] != 0
    ask.given = _given_start(a, x.dims, modes, ranks, who)
    if form == 0:
        ask.fixed = _held(a, q, modes, n, len(ask.given) > 0, String("fixed_factors"), who)
    var mask = _masks(a, x, who)
    var made = tk_fit(a, x, mask, ask)
    var kit = _kit(a)
    try:
        _kept_field(a, kit, String("core"), made.dims, made.core)
        for k in range(len(modes)):  # driver-loop: over the modes
            _kept_field(a, kit, String("factors_") + String(k), [x.dims[modes[k]], ranks[k]], made.factors[k])
        _errors_field(a, kit, q, made.errors)
    finally:
        kit.close()
    _ = len(made.factors)  # lent to the kit above
    _ = made.core.rows


def _cores(a: MxIntPtr, made: TrMade, middle: List[List[Int]]) raises:
    """The cores (r, .., r'), `middle[k]` the axes of core k between its ranks."""
    var kit = _kit(a)
    try:
        for k in range(len(made.cores)):  # driver-loop: over the modes
            var shape: List[Int] = [made.ranks[k]]
            shape.extend(Span(middle[k]))
            shape.append(made.ranks[k + 1])
            _kept_field(a, kit, String("factors_") + String(k), shape, made.cores[k])
    finally:
        kit.close()


def _train(operation: Int, a: MxIntPtr, q: MxIntPtr) raises:
    var names: List[String] = [String("tensor_train"), String("tensor_train_matrix"), String("tensor_ring")]
    var who = names[operation - TF_TRAIN].copy()
    var x = _input(a, _X, String("tensor") if operation == TF_TRAIN_MATRIX else String("input_tensor"), 1, who)
    var n = len(x.dims)
    var middle = List[List[Int]]()
    var by = TrWay(q[unsafe_offset=_Q_SVD], _seed(q, who))
    if operation == TF_TRAIN_MATRIX:
        if n % 2 != 0:
            raise tn_refused(who, "the tensor has shape " + shape_text(x.dims) + ": the rows' extents and then as many of the columns'")
        var half = n // 2
        var order = List[Int]()
        var dims = List[Int]()
        for k in range(half):  # small-loop(the pairs of axes)
            order.append(k)
            order.append(half + k)
            dims.append(x.dims[k] * x.dims[half + k])
            var pair: List[Int] = [x.dims[k], x.dims[half + k]]
            middle.append(pair^)
        var made = tt_fit(a, x, order, dims, _ends_ranks(a, q, half, False, who), by)
        _cores(a, made, middle)
        _ = len(made.cores)  # lent to the kit there
        return
    for k in range(n):  # small-loop(the modes)
        var one: List[Int] = [x.dims[k]]
        middle.append(one^)
    if operation == TF_TRAIN:
        var order = List[Int]()
        for k in range(n):  # small-loop(the modes)
            order.append(k)
        var made = tt_fit(a, x, order, x.dims, _ends_ranks(a, q, n, False, who), by)
        _cores(a, made, middle)
        _ = len(made.cores)  # lent to the kit there
        return
    if n < 2:
        raise tn_refused(who, "a ring has two modes or more")
    var mode = _mode(q[unsafe_offset=_Q_MODE], n, String("mode"), who)
    var made = tr_fit(a, x, _ends_ranks(a, q, n, True, who), mode, by, who)
    _cores(a, made, middle)
    _ = len(made.cores)  # lent to the kit there


def _symmetric(a: MxIntPtr, q: MxIntPtr) raises:
    var who = String("symmetric_parafac_power_iteration")
    var x = _input(a, _X, String("tensor"), 2, who)
    for k in range(1, len(x.dims)):  # small-loop(the modes)
        if x.dims[k] != x.dims[0]:
            raise tn_refused(who, "the tensor has shape " + shape_text(x.dims) + ": a symmetric one has equal extents")
    var rank = _at_least(q[unsafe_offset=_Q_RANK], 1, String("rank"), who)
    var made = cp_symmetric(a, x, rank, _at_least(q[unsafe_offset=_Q_REPEATS], 1, String("n_repeat"), who),
                            _at_least(q[unsafe_offset=_Q_ITERATIONS], 1, String("n_iteration"), who), _seed(q, who), who)
    var kit = _kit(a)
    try:
        _kept_field(a, kit, String("weights"), [rank], made.weights)
        _kept_field(a, kit, String("factor"), [x.dims[0], rank], made.factors[0])
    finally:
        kit.close()
    _ = len(made.factors)  # lent to the kit above
    _ = made.weights.rows


def _slices(a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    """parafac2."""
    var who = String("parafac2")
    var x = _list(a, _A_LIST, String("tensor_slices"), who)
    var count = len(x)
    if count < 1:
        raise tn_refused(who, "tensor_slices is empty")
    var ask = CpAsk(who, CP_ALS, _at_least(q[unsafe_offset=_Q_RANK], 1, String("rank"), who))
    for i in range(count):  # small-loop(the slices)
        ref s = x[i]
        if len(s.dims) != 2 or s.dims[1] != x[0].dims[len(x[0].dims) - 1]:
            raise tn_refused(who, "tensor_slices[" + String(i) + "] has shape " + shape_text(s.dims)
                + ": every slice is a matrix, and all have the same number of columns")
        if s.dims[0] < ask.rank:
            raise tn_refused(who, "tensor_slices[" + String(i) + "] has " + String(s.dims[0]) + " rows, fewer than the rank " + String(ask.rank))
    var wide = x[0].dims[1]
    var size: List[Int] = [count, ask.rank, wide]
    tn_fits(size, who)
    ask.most = _at_least(q[unsafe_offset=_Q_MOST], 1, String("n_iter_max"), who)
    ask.start = q[unsafe_offset=_Q_INIT]
    ask.svd = q[unsafe_offset=_Q_SVD]
    ask.tol = _tolerance(f[unsafe_offset=_F_TOL], String("tol"), who)
    ask.seed = _seed(q, who)
    ask.normalize = q[unsafe_offset=_Q_NORMALIZE] != 0
    ask.want_errors = q[unsafe_offset=_Q_ERRORS] != 0
    ask.line = q[unsafe_offset=_Q_LINE] != 0
    var signless = _modes(a, q, 3, String("nn_modes"), who)
    if len(signless) > 0:
        ask.signless = List[Bool](length=3, fill=False)
    for k in range(len(signless)):  # small-loop(the modes named)
        if signless[k] == 1:
            raise tn_refused(who, "nn_modes names mode 1: B stands behind the projections, which decide its signs; the modes 0 and 2 can be nonnegative")
        ask.signless[signless[k]] = True
    ask.fixed = List[Bool](length=3, fill=False)
    var ranks = List[Int](length=3, fill=ask.rank)
    ask.given = _given_start(a, size, [0, 1, 2], ranks, who)
    var inner = _at_least(q[unsafe_offset=_Q_ITERATIONS], 1, String("n_iter_parafac"), who)
    var made = s2_fit(a, x, ask, inner)
    var kit = _kit(a)
    try:
        _kept_field(a, kit, String("weights"), [ask.rank], made.parts.weights)
        for k in range(3):  # driver-loop: over the modes
            _kept_field(a, kit, String("factors_") + String(k), [size[k], ask.rank], made.parts.factors[k])
        for i in range(count):  # driver-loop: over the slices
            _kept_field(a, kit, String("projections_") + String(i), [x[i].dims[0], ask.rank], made.projections[i])
        _errors_field(a, kit, q, made.parts.errors)
    finally:
        kit.close()
    _ = len(made.projections)  # lent to the kit above
    _ = made.parts.weights.rows


def _sampled_back(a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    """randomised_parafac_vjp."""
    var who = String("randomised_parafac_vjp")
    var x = _input(a, _X, String("tensor"), 2, who)
    var n = len(x.dims)
    var ask = CpAsk(who, CP_SAMPLED, _at_least(q[unsafe_offset=_Q_RANK], 1, String("rank"), who))
    ask.most = _at_least(q[unsafe_offset=_Q_MOST], 0, String("n_iter_max"), who)
    ask.start = q[unsafe_offset=_Q_INIT]
    ask.tol = _tolerance(f[unsafe_offset=_F_TOL], String("tol"), who)
    ask.seed = _seed(q, who)
    ask.normalize = q[unsafe_offset=_Q_NORMALIZE] != 0
    ask.samples = _at_least(q[unsafe_offset=_Q_SAMPLES], 1, String("n_samples"), who)
    ask.stagnation = _at_least(q[unsafe_offset=_Q_STAGNATION], 0, String("max_stagnation"), who)
    var modes = List[Int]()
    for k in range(n):  # small-loop(the modes)
        modes.append(k)
        if x.count() // x.dims[k] >= 1 << 24:
            raise tn_refused(who, "an unfolding has 2^24 columns or more, which the samples do not reach")
    ask.given = _given_start(a, x.dims, modes, List[Int](length=n, fill=ask.rank), who)
    ask.fixed = List[Bool](length=n, fill=False)
    if len(ask.given) == 0 and ask.start != CP_RANDOM:
        raise tn_refused(who, "init='svd' begins with singular vectors of the tensor itself, which this gradient does not follow: begin with "
            + "init='random' or with init_factors")
    var weights = _input(a, _Y, String("grad_weights"), 1, who)
    if len(weights.dims) != 1 or weights.dims[0] != ask.rank:
        raise tn_refused(who, "grad_weights has shape " + shape_text(weights.dims) + ": one number for each of the " + String(ask.rank)
            + " components")
    var factors = _list(a, _A_LIST, String("grad_factors"), who)
    if len(factors) != n:
        raise tn_refused(who, "grad_factors has " + String(len(factors)) + " matrices for " + String(n) + " modes")
    for k in range(n):  # small-loop(the modes)
        ref g = factors[k]
        if len(g.dims) != 2 or g.dims[0] != x.dims[k] or g.dims[1] != ask.rank:
            raise tn_refused(who, "grad_factors[" + String(k) + "] has shape " + shape_text(g.dims) + " for (" + String(x.dims[k]) + ", "
                + String(ask.rank) + ")")
    var made = cp_sampled_back(a, x, ask, weights, factors)
    var kit = _kit(a)
    try:
        _kept_field(a, kit, String("grad_tensor"), x.dims, made)
    finally:
        kit.close()
    _ = made.rows  # lent to the kit above


def _robust_back(a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    """robust_pca_vjp."""
    var who = String("robust_pca_vjp")
    var x = _input(a, _X, String("X"), 1, who)
    var ask = _robust_asked(q, f, who)
    var low = _input(a, _Y, String("grad_low_rank"), 1, who)
    var sparse = _input(a, _THIRD, String("grad_sparse"), 1, who)
    if not tn_same(low.dims, x.dims) or not tn_same(sparse.dims, x.dims):
        raise tn_refused(who, "grad_low_rank and grad_sparse have X's shape, " + shape_text(x.dims) + "; got " + shape_text(low.dims) + " and "
            + shape_text(sparse.dims))
    var made = rpca_back(a, x, _masks(a, x, who), ask, low, sparse, who)
    var kit = _kit(a)
    try:
        _kept_field(a, kit, String("grad_X"), x.dims, made)
    finally:
        kit.close()
    _ = made.rows  # lent to the kit above


def _robust_asked(q: MxIntPtr, f: _F64P, who: String) raises -> RpAsk:
    """robust_pca's settings."""
    var rate = f[unsafe_offset=_F_RATE]
    if not isfinite(rate) or rate < 1.0:
        raise tn_refused(who, "learning_rate must be a number of at least 1, got " + String(rate))
    return RpAsk(_tolerance(f[unsafe_offset=_F_TOL], String("tol"), who), _tolerance(f[unsafe_offset=_F_REG_E], String("reg_E"), who),
                    _tolerance(f[unsafe_offset=_F_REG_J], String("reg_J"), who), _positive(f[unsafe_offset=_F_MU], String("mu_init"), who),
                    _positive(f[unsafe_offset=_F_MU_MOST], String("mu_max"), who), rate,
                    _at_least(q[unsafe_offset=_Q_MOST], 1, String("n_iter_max"), who))


def _robust(a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    var who = String("robust_pca")
    var x = _input(a, _X, String("X"), 1, who)
    var ask = _robust_asked(q, f, who)
    var mask = _masks(a, x, who)
    var path = RpPath(False)
    var made = rpca_fit(a, x, mask, ask, who, path)
    var kit = _kit(a)
    try:
        _kept_field(a, kit, String("low_rank"), x.dims, made.low)
        _kept_field(a, kit, String("sparse"), x.dims, made.sparse)
        _errors_field(a, kit, q, made.errors)
    finally:
        kit.close()
    _ = made.low.rows  # lent to the kit above
    _ = made.sparse.rows


# ---------------------------------------------------------------- the entry


def _run(operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    if operation == TF_PARAFAC:
        _parafac(a, q, f)
    elif operation == TF_TUCKER:
        _tucker(a, q, f)
    elif operation == TF_TRAIN or operation == TF_TRAIN_MATRIX or operation == TF_RING:
        _train(operation, a, q)
    elif operation == TF_SYMMETRIC:
        _symmetric(a, q)
    elif operation == TF_ROBUST:
        _robust(a, q, f)
    elif operation == TF_SLICES:
        _slices(a, q, f)
    elif operation == TF_SAMPLED_BACK:
        _sampled_back(a, q, f)
    elif operation == TF_ROBUST_BACK:
        _robust_back(a, q, f)
    else:
        var kit = _kit(a)
        try:
            if operation <= TF_OUTER:
                _products(operation, a, q, kit)
            else:
                _rebuilt(operation, a, q, kit)
        finally:
            kit.close()


def tensor_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                 sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.tensor.functions.v1" (module note)."""
    try:
        if na != TF_ADDRESSES or np != TF_INTS or nf != TF_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.tensor entry: the request layout differs")
        if operation < 0 or operation >= TF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.tensor entry: unknown operation " + String(operation))
        var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var a = MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = MxIntPtr(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var there = 0
        for k in range(0, 6, 2):  # small-loop(the six inputs)
            there |= lent_inputs(q[unsafe_offset=LINALG_FN_DTYPE0 + k], q[unsafe_offset=LINALG_FN_DTYPE0 + k + 1],
                                 a[unsafe_offset=LINALG_FN_IN0 + k], a[unsafe_offset=LINALG_FN_IN0 + k + 1]) << k
        if _lists_there(a):
            there |= 1 << 6  # (an array of a list says so itself: `_list`)
        if there != 0:
            var call = LentCall(there)
            a[unsafe_offset=LINALG_FN_CALL] = Int(MutPointer(to=call))
            _run(operation, a, q, f)
            call.give(fields)
        else:
            _run(operation, a, q, f)
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own` by the operation above
        _ = len(own)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
