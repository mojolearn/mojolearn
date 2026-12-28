# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BROADER TENSOR-OP LIBRARY: the typed entries (lane tensor-ops, 2026-12-04).

Every public operation here is a TYPED Mojo function: a session (`OpsSession[E]`), integer handles, integers,
floats and strings in; handles out. No Python object type reaches this module or anything below it. The Python door
(bindings/tensor_ops_pyapi_door.mojo) only unpacks a call's arguments into these types, calls one entry
and packs the handles; the native checks (checks/native_tests/tensor_ops.mojo) call these entries directly, so a
later DLPack / PyTorch / R adapter calls the same functions the door calls.

HOW EACH OP IS BUILT. Every entry records existing session operations (OpsSession.op with their codes): matmul,
sum, the layout views (reshape, permute, narrow, concat, expand, pad), the import family's elementwise, compare and
where bodies, cumsum, the index gather (OPS_INDEX), topk's bitonic order, the axis gather and ScatterND. So each op:
  - runs on every column (host, Apple, NVIDIA, AMD) through kernels that already carry the identity contract: a
    fixed reduction order in every sum, no float atomics anywhere (scatter folds are run-sorted, gathers are
    reads), the same words on every executor;
  - has its gradient from the recorded operations' own rules (nothing new to register), and is captured into a
    Program as those operations (Program.fit, save and load see ordinary nodes);
  - takes `fast` mode from the session: the operations it records use their fast kernels where one exists.
No host step touches data: every loop below runs over axes, operands or log2 steps (driver loops over model
structure), never over elements. Constants (positions, masks) are built on the executor from `full` and `cumsum`
(exact integers below 2^24), never uploaded from the host.

ORDERS THAT DECIDE BITS (the same on every executor, and stated so a reader can predict them):
  einsum      operands contracted left to right, one batched matmul per pair over [shared kept labels, own labels,
              contracted labels]; labels only one side holds are summed first (sum_n). The importer's Einsum
              lowering (autograd/import_lower.mojo _Low._einsum) is the same algorithm.
  cumprod / cummax / cummin
              a log-step (Hillis-Steele) scan: step j combines each position with the one 2^j before it (the
              identity value past the start), j = 0, 1, ... while 2^j < length. A product of n terms is therefore
              taken in that tree's order, not left to right: within rounding of PyTorch's sequential product.
  sort / argsort
              topk's bitonic order with k = the axis length: stable (equal values keep their order).
  var / std   mean (keepdims), x - mean, the sum of squares (sum_n), then one division by N - correction.
  scatter     ScatterND over coordinates built on the executor: reduction None keeps the LAST source in row-major
              order of `index` (deterministic where PyTorch leaves the order of duplicates undefined); 'add' is
              scatter_add's run-sorted fold.
"""
from sequence.exec_trait import Exec
from autograd.ops_api import (
    OpsSession, OPS_MATMUL, OPS_ADD, OPS_SUB, OPS_MUL, OPS_DIV, OPS_SQRT, OPS_SCALE, OPS_RESHAPE_N, OPS_PERMUTE,
    OPS_SUM_N, OPS_MEAN_N, OPS_MAX, OPS_CONCAT, OPS_NARROW, OPS_TAKE, OPS_FULL, OPS_RECIPROCAL, OPS_MINIMUM,
    OPS_MAXIMUM, OPS_WHERE, OPS_COMPARE, OPS_EXPAND, OPS_ARGMAX, OPS_PAD, OPS_CUMSUM, OPS_INDEX, OPS_ANY_ALL,
    OPS_CLIP,
)
from autograd.session_ops_extra import OPS_TOPK_INDICES, OPS_GATHER_AXIS, OPS_FLIP
from autograd.nn_scatter import OPS_SCATTER_ND
from autograd.nn_scatter_ops import SCT_ND_NONE, SCT_ND_ADD, SCT_ND_MUL, SCT_ND_MIN, SCT_ND_MAX
from autograd.rankn_api import rn_dims
from autograd.import_einsum import EinsumSpec, einsum_spec, einsum_out_shape
from std.math import inf

#: The comparison words of OPS_COMPARE (autograd/ops_api.mojo: 0 eq, 1 gt, 2 lt, 3 ge, 4 le, 5 ne).
comptime _CMP_EQ = 0
comptime _CMP_LE = 4
comptime _CMP_NE = 5

#: scatter's reduction words (the public names: None, 'add' / 'sum', 'multiply' / 'prod', 'amax', 'amin', 'mean').
comptime TNS_SCATTER_NONE = 0
comptime TNS_SCATTER_ADD = 1
comptime TNS_SCATTER_MUL = 2
comptime TNS_SCATTER_MAX = 3
comptime TNS_SCATTER_MIN = 4
comptime TNS_SCATTER_MEAN = 5

#: The cumulative kinds of tns_cumulative.
comptime TNS_CUMPROD = 0
comptime TNS_CUMMAX = 1
comptime TNS_CUMMIN = 2

#: The largest integer every position constant holds exactly in float32 (2^24).
comptime _EXACT_INT = 16777216


# ------------------------------------------------------------------ small typed helpers (no data)

def _no_ints() -> List[Int]:
    return List[Int]()


def _no_fs() -> List[Float32]:
    return List[Float32]()


def _dims[E: Exec & Movable & Deinitable](s: OpsSession[E], h: Int) raises -> List[Int]:
    return rn_dims(s.shape_nd(h))


def _count(d: List[Int]) -> Int:
    var n = 1
    for k in range(len(d)):  # small-loop(at most 8 axes: shape metadata)
        n *= d[k]
    return n


def _axis(axis: Int, rank: Int, what: String) raises -> Int:
    """`axis` normalized against `rank` (a negative one counts from the end)."""
    if axis < -rank or axis >= rank:
        raise Error("ValueError: " + what + ": axis " + String(axis) + " is out of range for a tensor of "
                    + String(rank) + " dimensions")
    return axis + rank if axis < 0 else axis


def _session_shape(shape: List[Int]) -> List[Int]:
    """The shape a session holds for a value of `shape`: at least two axes (a scalar (1, 1), an [n] vector
    (1, n)); autograd/import_lower.mojo _session_shape."""
    if len(shape) >= 2:
        return shape.copy()
    var out = List[Int]()
    for _ in range(2 - len(shape)):  # small-loop(at most 2 padding axes)
        out.append(1)
    for i in range(len(shape)):  # small-loop(at most 1 axis)
        out.append(shape[i])
    return out^


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(at most 8 axes: shape metadata)
        if a[i] != b[i]:
            return False
    return True


def _contains(v: List[Int], x: Int) -> Bool:
    for i in range(len(v)):  # small-loop(einsum labels, a handful)
        if v[i] == x:
            return True
    return False


def _op1[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, x: Int) raises -> Int:
    var hs: List[Int] = [x]
    return s.op(code, hs, _no_ints(), _no_fs())


def _op2[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, x: Int, y: Int) raises -> Int:
    var hs: List[Int] = [x, y]
    return s.op(code, hs, _no_ints(), _no_fs())


def _opk[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, x: Int, ints: List[Int]) raises -> Int:
    var hs: List[Int] = [x]
    return s.op(code, hs, ints, _no_fs())


def _full[E: Exec & Movable & Deinitable](mut s: OpsSession[E], dims: List[Int], v: Float64) raises -> Int:
    var fs: List[Float32] = [Float32(v)]
    return s.op_literal(OPS_FULL, List[Int](), dims, fs, v)


def _scalar[E: Exec & Movable & Deinitable](mut s: OpsSession[E], v: Float64) raises -> Int:
    var d: List[Int] = [1, 1]
    return _full(s, d, v)


def tns_integer_fill(value: Float64) raises -> List[Float32]:
    """The integer an integer tensor's fill value truncates to, as the two float32 arguments the session records: the
    nearest float32 and what it leaves (at most 64 in size, so exact), whose sum is every int32 exactly
    (autograd/ops_api.mojo `_integer_word` makes the word). A value no int32 holds is refused in torch's words."""
    if not (value > -2147483649.0 and value < 2147483648.0):
        raise Error("RuntimeError: value cannot be converted to type int without overflow")
    var whole = Int(value)
    var near = Float32(Float64(whole))
    var out: List[Float32] = [near, Float32(Float64(whole - Int(near)))]
    return out^


def _scalar_like[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, v: Float64) raises -> Int:
    """The constant v of x's kind: a floating-point scalar, or an integer one for an integer x (OPS_FULL's integer
    form)."""
    if not s.int_words[s._slot(x)]:
        return _scalar(s, v)
    var d: List[Int] = [1, 1]
    return s.op(OPS_FULL, List[Int](), d, tns_integer_fill(v))


def _scale[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, f: Float64) raises -> Int:
    var hs: List[Int] = [x]
    var fs: List[Float32] = [Float32(f)]
    return s.op_literal(OPS_SCALE, hs, _no_ints(), fs, f)


def _reshape[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, dims: List[Int]) raises -> Int:
    """x viewed as `dims` (a free view; nothing when it already has that shape)."""
    var want = _session_shape(dims)
    if _same(_dims(s, x), want):
        return x
    var ints: List[Int] = [0]
    for k in range(len(want)):  # small-loop(at most 8 axes)
        ints.append(want[k])
    return _opk(s, OPS_RESHAPE_N, x, ints)


def _reshape_as[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, dims: List[Int]) raises -> Int:
    """x viewed as exactly `dims`, one axis included, as torch answers it (a free view; nothing when it already has that
    shape). `_reshape` pads one axis to (1, n), the shape the operations' own steps work in: an ANSWER in that shape was
    refused by the next concat ("every tensor must have the same number of dimensions"; lanes w935, w933a)."""
    if _same(_dims(s, x), dims):
        return x
    var ints: List[Int] = [0]
    for k in range(len(dims)):  # small-loop(at most 8 axes)
        ints.append(dims[k])
    return _opk(s, OPS_RESHAPE_N, x, ints)


def _unsqueeze[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, axis: Int) raises -> Int:
    var ints: List[Int] = [3, axis]
    return _opk(s, OPS_RESHAPE_N, x, ints)


def _permute[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, perm: List[Int]) raises -> Int:
    var ints: List[Int] = [0]
    var identity = True
    for k in range(len(perm)):  # small-loop(at most 8 axes)
        ints.append(perm[k])
        if perm[k] != k:
            identity = False
    if identity:
        return x
    return _opk(s, OPS_PERMUTE, x, ints)


def _sum_axes[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, axes: List[Int], keep: Int) raises -> Int:
    var ints: List[Int] = [keep]
    for k in range(len(axes)):  # small-loop(at most 8 axes)
        ints.append(axes[k])
    return _opk(s, OPS_SUM_N, x, ints)


def _narrow[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, axis: Int, start: Int, length: Int,
) raises -> Int:
    """Positions start .. start + length of `axis` (the layout lane's free strided view)."""
    var d = _dims(s, x)
    var L = d[axis]
    if start == 0 and length == L:
        return x
    var ints: List[Int] = [axis, 0, 0]
    if start > 0:
        ints.append(start)
        ints[1] = 1
    ints.append(length)
    if L - start - length > 0:
        ints.append(L - start - length)
    return _opk(s, OPS_NARROW, x, ints)


def _concat[E: Exec & Movable & Deinitable](mut s: OpsSession[E], hs: List[Int], axis: Int) raises -> Int:
    var ints: List[Int] = [axis]
    return s.op(OPS_CONCAT, hs, ints, _no_fs())


def _compare[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int, b: Int, kind: Int) raises -> Int:
    var hs: List[Int] = [a, b]
    var ints: List[Int] = [kind]
    return s.op(OPS_COMPARE, hs, ints, _no_fs())


def _where[E: Exec & Movable & Deinitable](mut s: OpsSession[E], c: Int, a: Int, b: Int) raises -> Int:
    var hs: List[Int] = [c, a, b]
    return s.op(OPS_WHERE, hs, _no_ints(), _no_fs())


def _arange_at[E: Exec & Movable & Deinitable](mut s: OpsSession[E], n: Int, rank: Int, axis: Int) raises -> Int:
    """0, 1, ..., n - 1 as float values along `axis` of a rank-`rank` tensor of ones elsewhere (a session shape:
    rank at least 2). Built on the executor: full(1) then an exclusive cumsum, exact below 2^24."""
    if n > _EXACT_INT:
        raise Error("ValueError: a position axis must be at most 2^24 long (positions are exact float32 integers)")
    var r = rank if rank >= 2 else 2
    var a = axis + (r - rank)
    var d = List[Int](length=r, fill=1)
    d[a] = n
    var ones = _full(s, d, 1.0)
    var ints: List[Int] = [a, 1, 0]
    return _opk(s, OPS_CUMSUM, ones, ints)


def _float_index[E: Exec & Movable & Deinitable](mut s: OpsSession[E], ids: Int, axis: Int, bound: Int) raises -> Int:
    """The int32 words of the ids tensor `ids` as float values: gather(positions, axis, ids) where positions holds
    0 .. bound - 1 along `axis` and matches ids on every other axis. The gather refuses an id outside [0, bound)
    (by position and value), so this is also the range check."""
    var d = _dims(s, ids)
    var pd = d.copy()
    pd[axis] = bound
    var pos = _arange_at(s, bound, len(pd), axis)
    var full_pos = _opk(s, OPS_EXPAND, pos, pd)
    var hs: List[Int] = [full_pos, ids]
    var ints: List[Int] = [axis]
    return s.op(OPS_GATHER_AXIS, hs, ints, _no_fs())


def _require_ids[E: Exec & Movable & Deinitable](s: OpsSession[E], h: Int, what: String) raises:
    if not s.int_words[s._slot(h)]:
        raise Error("TypeError: " + what + " must be an integer tensor made with Session.ids")


def _require_float[E: Exec & Movable & Deinitable](s: OpsSession[E], h: Int, what: String) raises:
    if s.int_words[s._slot(h)]:
        raise Error("ValueError: " + what + " must be a floating-point tensor")


# ------------------------------------------------------------------ einsum

def _ein_permute[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], h: Int, mut labs: List[Int], mut dims: List[Int], order: List[Int],
) raises -> Int:
    """Axes reordered to the labels `order` (a permutation of labs)."""
    var perm = List[Int]()
    for j in range(len(order)):  # driver-loop: over the labels of one operand
        for q in range(len(labs)):  # driver-loop: over the labels of one operand
            if labs[q] == order[j]:
                perm.append(q)
                break
    if len(perm) != len(labs):
        raise Error("einsum: the labels do not permute")
    var nd = List[Int]()
    for j in range(len(perm)):  # driver-loop: over the axes of one operand
        nd.append(dims[perm[j]])
    labs = order.copy()
    dims = nd^
    if len(perm) < 2:
        return h
    return _permute(s, h, perm)


def _ein_diag[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], h0: Int, mut labs: List[Int], mut dims: List[Int],
) raises -> Int:
    """Each label repeated within the operand (a diagonal): the two axes moved last, merged, and positions
    k * (d + 1) gathered (OPS_INDEX over an executor-built position tensor), until every label is single."""
    var h = h0
    while True:  # driver-loop: one pass per repeated label of one operand
        var p = -1
        var q = -1
        for j in range(len(labs)):  # driver-loop: over the labels of one operand
            for k in range(j + 1, len(labs)):  # driver-loop: over the labels of one operand
                if p < 0 and labs[j] == labs[k]:
                    p = j
                    q = k
        if p < 0:
            return h
        var lab = labs[p]
        var d = dims[p]
        var order = List[Int]()
        var keep = List[Int]()
        for j in range(len(labs)):  # driver-loop: over the labels of one operand
            if j != p and j != q:
                order.append(j)
                keep.append(labs[j])
        order.append(p)
        order.append(q)
        var nd = List[Int]()
        for j in range(len(order)):  # driver-loop: over the axes of one operand
            nd.append(dims[order[j]])
        h = _permute(s, _reshape(s, h, dims), order)
        var merged = List[Int]()
        for j in range(len(nd) - 2):  # driver-loop: over the axes of one operand
            merged.append(nd[j])
        merged.append(d * d)
        h = _reshape(s, h, merged)
        var pos = _scale(s, _arange_at(s, d, 2, 1), Float64(d + 1))  # (1, d): k * (d + 1), exact
        var hs: List[Int] = [h, pos]
        var sr = len(_session_shape(merged))
        var ax: List[Int] = [sr - 1]
        h = s.op(OPS_INDEX, hs, ax, _no_fs())
        var out = List[Int]()
        for j in range(len(nd) - 2):  # driver-loop: over the axes of one operand
            out.append(nd[j])
        out.append(d)
        keep.append(lab)
        h = _reshape(s, h, out)
        labs = keep^
        dims = out^
    return h


def _ein_sum[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], h: Int, mut labs: List[Int], mut dims: List[Int], keep: List[Int],
) raises -> Int:
    """The axes whose labels are not in `keep` summed (OPS_SUM_N), the rest kept in order."""
    var axes = List[Int]()
    var nl = List[Int]()
    var nd = List[Int]()
    var r = len(labs)
    var off = 2 - r if r < 2 else 0
    for j in range(r):  # driver-loop: over the axes of one operand
        if _contains(keep, labs[j]):
            nl.append(labs[j])
            nd.append(dims[j])
        else:
            axes.append(j + off)
    if len(axes) == 0:
        return h
    var y = _sum_axes(s, _reshape(s, h, dims), axes, 1)
    labs = nl^
    dims = nd^
    return _reshape(s, y, dims)


def _ein_model_shape(d: List[Int], spec_term: List[Int], has_ellipsis: Bool) raises -> List[Int]:
    """The operand's shape as its term reads it: a session tensor holds at least two axes (a 1-D array is a
    column, a scalar (1, 1)), so a term with fewer letters than the tensor's axes reads it without its leading,
    then trailing, axes of length 1."""
    var need = len(spec_term)
    if has_ellipsis or len(d) == need:
        return d.copy()
    var lo = 0
    var hi = len(d)
    while hi - lo > need and d[lo] == 1:  # small-loop(at most 2 axes)
        lo += 1
    while hi - lo > need and d[hi - 1] == 1:  # small-loop(at most 2 axes)
        hi -= 1
    var out = List[Int]()
    for k in range(lo, hi):  # small-loop(at most 8 axes)
        out.append(d[k])
    return out^


def tns_einsum[E: Exec & Movable & Deinitable](mut s: OpsSession[E], equation: String, hs: List[Int]) raises -> Int:
    """numpy.einsum / torch.einsum: `equation` over the operands `hs` (letters a-z A-Z, one '...' per term,
    optional '->'; NumPy's implicit output without it). Diagonals, broadcasting of '...' and of size-1 axes, sums
    over labels the output leaves out. Fixed order: left to right, one batched matmul per pair (module docstring).
    Returns the result's handle; its shape is the output term's (a scalar result is 0-dim)."""
    if len(hs) < 1:
        raise Error("ValueError: einsum takes at least one operand")
    var bytes = equation.as_bytes()
    var dots = 0
    for i in range(len(bytes)):  # driver-loop: over the equation's characters
        if Int(bytes[i]) == 46:
            dots += 1
    # the terms' letter counts, to read each operand's session shape as its model shape
    var terms_letters = List[Int]()
    var terms_ellipsis = List[Bool]()
    var cur = 0
    var cur_dot = False
    for i in range(len(bytes)):  # driver-loop: over the equation's characters
        var c = Int(bytes[i])
        if c == 44 or c == 45:  # ',' or the '-' of '->'
            terms_letters.append(cur)
            terms_ellipsis.append(cur_dot)
            cur = 0
            cur_dot = False
            if c == 45:
                break
        elif c == 46:
            cur_dot = True
        elif (c >= 97 and c <= 122) or (c >= 65 and c <= 90):
            cur += 1
    if len(terms_letters) < len(hs):
        terms_letters.append(cur)
        terms_ellipsis.append(cur_dot)
    if len(terms_letters) != len(hs):
        raise Error("ValueError: einsum: the equation has " + String(len(terms_letters)) + " operand terms, "
                    + String(len(hs)) + " operands were given")
    var shapes = List[List[Int]]()
    for i in range(len(hs)):  # driver-loop: over the operands
        _require_float(s, hs[i], "einsum: every operand")
        var t = List[Int](length=terms_letters[i], fill=0)
        shapes.append(_ein_model_shape(_dims(s, hs[i]), t, terms_ellipsis[i]))
    var spec = einsum_spec(equation, shapes)
    var m = len(spec.terms)
    var later = List[List[Int]]()
    for i in range(m):  # driver-loop: over the operands
        var l = spec.out.copy()
        for t in range(i + 1, m):  # driver-loop: over the operands
            for j in range(len(spec.terms[t])):  # driver-loop: over one term's labels
                l.append(spec.terms[t][j])
        later.append(l^)
    var labs = List[Int]()
    var dims = List[Int]()
    var h = _ein_load(s, hs[0], shapes[0], spec, 0, labs, dims)
    for i in range(1, m):  # driver-loop: over the operands, left to right
        var bl = List[Int]()
        var bd = List[Int]()
        var hb = _ein_load(s, hs[i], shapes[i], spec, i, bl, bd)
        var keep_a = later[i].copy()
        for j in range(len(bl)):  # driver-loop: over one operand's labels
            keep_a.append(bl[j])
        h = _ein_sum(s, h, labs, dims, keep_a)
        var keep_b = later[i].copy()
        for j in range(len(labs)):  # driver-loop: over one operand's labels
            keep_b.append(labs[j])
        hb = _ein_sum(s, hb, bl, bd, keep_b)
        var batch = List[Int]()
        var con = List[Int]()
        var a_only = List[Int]()
        var b_only = List[Int]()
        for j in range(len(labs)):  # driver-loop: over one operand's labels
            if _contains(bl, labs[j]):
                if _contains(later[i], labs[j]):
                    batch.append(labs[j])
                else:
                    con.append(labs[j])
            else:
                a_only.append(labs[j])
        for j in range(len(bl)):  # driver-loop: over one operand's labels
            if not _contains(labs, bl[j]):
                b_only.append(bl[j])
        var oa = batch.copy()
        for j in range(len(a_only)):  # driver-loop: over one operand's labels
            oa.append(a_only[j])
        for j in range(len(con)):  # driver-loop: over one operand's labels
            oa.append(con[j])
        var ob = batch.copy()
        for j in range(len(con)):  # driver-loop: over one operand's labels
            ob.append(con[j])
        for j in range(len(b_only)):  # driver-loop: over one operand's labels
            ob.append(b_only[j])
        h = _ein_permute(s, _reshape(s, h, dims), labs, dims, oa)
        hb = _ein_permute(s, _reshape(s, hb, bd), bl, bd, ob)
        var bt = 1
        var ma = 1
        var kk = 1
        var nb = 1
        var rd = List[Int]()
        for j in range(len(batch)):  # driver-loop: over one operand's axes
            bt *= dims[j]
            rd.append(dims[j])
        for j in range(len(a_only)):  # driver-loop: over one operand's axes
            ma *= dims[len(batch) + j]
            rd.append(dims[len(batch) + j])
        for j in range(len(con)):  # driver-loop: over one operand's axes
            kk *= dims[len(batch) + len(a_only) + j]
        for j in range(len(b_only)):  # driver-loop: over one operand's axes
            nb *= bd[len(batch) + len(con) + j]
            rd.append(bd[len(batch) + len(con) + j])
        var y: Int
        if bt == 1:
            var da: List[Int] = [ma, kk]
            var db: List[Int] = [kk, nb]
            y = _op2(s, OPS_MATMUL, _reshape(s, h, da), _reshape(s, hb, db))
        else:
            var da: List[Int] = [bt, ma, kk]
            var db: List[Int] = [bt, kk, nb]
            y = _op2(s, OPS_MATMUL, _reshape(s, h, da), _reshape(s, hb, db))
        var rl = batch.copy()
        for j in range(len(a_only)):  # driver-loop: over one operand's labels
            rl.append(a_only[j])
        for j in range(len(b_only)):  # driver-loop: over one operand's labels
            rl.append(b_only[j])
        labs = rl^
        dims = rd^
        h = _reshape(s, y, dims)
    h = _ein_sum(s, h, labs, dims, spec.out)
    h = _ein_permute(s, _reshape(s, h, dims), labs, dims, spec.out)
    var shape = einsum_out_shape(spec)
    if len(shape) == 0:  # (a number: torch's 0-dim, every axis of length 1 dropped, as Session.sum's)
        var drop: List[Int] = [2]
        return _opk(s, OPS_RESHAPE_N, h, drop)
    return _reshape_as(s, h, shape)


def _ein_load[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], h0: Int, shape: List[Int], spec: EinsumSpec, i: Int, mut labs: List[Int],
    mut dims: List[Int],
) raises -> Int:
    """Operand i at its model shape, its diagonals taken and its size-1 axes expanded to the labels' sizes."""
    labs = spec.terms[i].copy()
    dims = shape.copy()
    var h = _ein_diag(s, _reshape(s, h0, dims), labs, dims)
    var target = List[Int]()
    var differ = False
    for j in range(len(labs)):  # driver-loop: over one operand's labels
        var sz = spec.size_of(labs[j])
        target.append(sz)
        if sz != dims[j]:
            differ = True
    if differ:
        h = _opk(s, OPS_EXPAND, _reshape(s, h, dims), _session_shape(target))
        dims = target^
    return h


# ------------------------------------------------------------------ joining, slicing, layout

def tns_stack[E: Exec & Movable & Deinitable](mut s: OpsSession[E], hs: List[Int], axis: Int) raises -> Int:
    """torch.stack / numpy.stack: the tensors (one shape) joined along a new axis `axis` (in [-(r + 1), r])."""
    if len(hs) < 1:
        raise Error("ValueError: stack needs at least one tensor")
    var d0 = _dims(s, hs[0])
    var a = _axis(axis, len(d0) + 1, "stack")
    var parts = List[Int]()
    for k in range(len(hs)):  # driver-loop: over the stacked tensors
        if not _same(_dims(s, hs[k]), d0):
            raise Error("ValueError: stack: every tensor must have the same shape")
        parts.append(_unsqueeze(s, hs[k], a))
    return _concat(s, parts, a)


def tns_slice[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, axis: Int, start: Int, stop: Int, step: Int,
) raises -> Int:
    """x[..., start:stop:step, ...] along `axis` with Python's slice rules (negative start / stop count from the end,
    both clamped to the axis); step >= 1, as torch requires. Every step is one narrow (a slab copy; a larger step
    reads the positions start, start + step, ... through the axis' stride times the step), and a piece of x: an
    in-place write of it is x's. The gradient flows back to x. An empty result is refused (a tensor has no
    zero-length axis)."""
    if step < 1:
        raise Error("ValueError: slice: step must be at least 1 (use flip to reverse an axis)")
    var d = _dims(s, x)
    var a = _axis(axis, len(d), "slice")
    var L = d[a]
    var b = start + L if start < 0 else start
    var e = stop + L if stop < 0 else stop
    b = 0 if b < 0 else (L if b > L else b)
    e = 0 if e < 0 else (L if e > L else e)
    var m = 0 if e <= b else (e - b + step - 1) // step
    if m == 0:
        raise Error("ValueError: slice: the slice is empty")
    if step == 1:
        return _narrow(s, x, a, b, m)
    # lane w1009: a step above 1 is the same narrow with its strides along the axis times the step (OPS_NARROW mode 2:
    # one slab copy), so the slice is a piece of x as a step of 1 is, and an in-place write of it is x's, as PyTorch's
    # x[b::step] is a view. It was a gather (OPS_INDEX) over a position tensor the executor built (an arange, a
    # scale, an addition), then a reshape: five operations, and a tensor of its own that a write did not carry to x.
    # The values are the same words; the gradient is the upstream placed at those positions, zeros elsewhere
    var stepped: List[Int] = [a, 0, 2, b, m, step]
    return _opk(s, OPS_NARROW, x, stepped)


def tns_index_select[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, axis: Int, ids: Int) raises -> Int:
    """torch.index_select: the slices of x at the ids (an ids tensor, any shape read flat) along `axis`; the
    result is x's shape with that axis the number of ids. Session.take's gather; the gradient flows back to x
    (repeated ids accumulate in a fixed order)."""
    _require_ids(s, ids, "index_select: index")
    var d = _dims(s, x)
    var a = _axis(axis, len(d), "index_select")
    var hs: List[Int] = [x, ids]
    var ints: List[Int] = [a]
    var y = s.op(OPS_TAKE, hs, ints, _no_fs())
    var od = d.copy()
    od[a] = _count(_dims(s, ids))
    return _reshape_as(s, y, od)


def tns_roll[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, shifts: List[Int], axes: List[Int],
) raises -> Int:
    """torch.roll: each axis's elements moved `shift` places towards its end, wrapping around (two free views
    joined); with no axes, x is rolled as one flat sequence and keeps its shape."""
    var d = _dims(s, x)
    if len(axes) == 0:
        if len(shifts) != 1:
            raise Error("ValueError: roll: without dims, shifts must be one integer")
        var flat: List[Int] = [1, _count(d)]
        var f = _reshape(s, x, flat)
        var one: List[Int] = [shifts[0]]
        var ax: List[Int] = [1]
        return _reshape_as(s, tns_roll(s, f, one, ax), d)
    if len(shifts) != len(axes):
        raise Error("ValueError: roll: shifts and dims must have the same length")
    var h = x
    for k in range(len(axes)):  # driver-loop: over the rolled axes
        var a = _axis(axes[k], len(d), "roll")
        var L = d[a]
        var sh = shifts[k] % L
        if sh < 0:
            sh += L
        if sh == 0:
            continue
        var tail = _narrow(s, h, a, L - sh, sh)
        var head = _narrow(s, h, a, 0, L - sh)
        var parts: List[Int] = [tail, head]
        h = _concat(s, parts, a)
    return h


def tns_tile[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, reps: List[Int]) raises -> Int:
    """torch.Tensor.repeat / numpy.tile: x repeated reps[k] times along each axis (reps may list more axes than x
    has: x gains leading axes of length 1; fewer: the leading axes take 1, numpy.tile's and torch.tile's rule, a
    superset of torch.Tensor.repeat, which refuses them). x viewed as (1, d0, 1, d1, ...), expanded to (r0, d0, r1,
    d1, ...) and viewed as (r0 d0, r1 d1, ...); the gradient sums the copies back. At most 4 axes (twice the axes
    must fit in a tensor's 8)."""
    var d = _dims(s, x)
    var counts = reps.copy()
    if len(counts) < len(d):
        var padded = List[Int](length=len(d) - len(counts), fill=1)
        padded.extend(counts^)
        counts = padded^
    if len(counts) > 4:
        raise Error("ValueError: repeat: at most 4 axes")
    var full_d = List[Int]()
    for _ in range(len(counts) - len(d)):  # driver-loop: over the added axes
        full_d.append(1)
    for k in range(len(d)):  # driver-loop: over x's axes
        full_d.append(d[k])
    var inter = List[Int]()
    var big = List[Int]()
    var dims_out = List[Int]()
    for k in range(len(counts)):  # driver-loop: over the axes
        if counts[k] < 1:
            raise Error("ValueError: repeat: every count must be at least 1")
        inter.append(1)
        inter.append(full_d[k])
        big.append(counts[k])
        big.append(full_d[k])
        dims_out.append(counts[k] * full_d[k])
    var h = _opk(s, OPS_EXPAND, _reshape(s, x, inter), big)
    return _reshape_as(s, h, dims_out)


def tns_repeat_interleave[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, repeats: Int, axis: Int,
) raises -> Int:
    """torch.repeat_interleave with one count: each element of `axis` repeated `repeats` times in place."""
    if repeats < 1:
        raise Error("ValueError: repeat_interleave: repeats must be at least 1")
    var d = _dims(s, x)
    var a = _axis(axis, len(d), "repeat_interleave")
    if len(d) >= 8:
        raise Error("ValueError: repeat_interleave: x must have at most 7 axes")
    var inter = List[Int]()
    var big = List[Int]()
    var out = List[Int]()
    for k in range(len(d)):  # driver-loop: over x's axes
        inter.append(d[k])
        big.append(d[k])
        if k == a:
            inter.append(1)
            big.append(repeats)
            out.append(d[k] * repeats)
        else:
            out.append(d[k])
    var h = _opk(s, OPS_EXPAND, _reshape(s, x, inter), big)
    return _reshape_as(s, h, out)


def tns_tri[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, diagonal: Int, upper: Bool) raises -> Int:
    """torch.tril (upper False) / torch.triu (upper True) over the last two axes: x where col - row <= diagonal
    (tril) or >= diagonal (triu), else 0 (an integer tensor stays one). The gradient flows through the kept
    positions."""
    var d = _dims(s, x)
    var r = len(d)
    var R = d[r - 2]
    var C = d[r - 1]
    var rd: List[Int] = [R, 1]
    var row = _reshape(s, _arange_at(s, R, 2, 1), rd)
    var col = _arange_at(s, C, 2, 1)
    var diff = _op2(s, OPS_SUB, col, row)                          # (R, C), exact integers
    var k = _scalar(s, Float64(diagonal))
    var keep = _compare(s, diff, k, _CMP_LE) if not upper else _compare(s, k, diff, _CMP_LE)
    var zero = _scalar_like(s, x, 0.0)
    return _where(s, keep, x, zero)


# ------------------------------------------------------------------ masking, selection, comparison

def tns_masked_fill[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, mask: Int, value: Float64) raises -> Int:
    """torch.Tensor.masked_fill: `value` where mask is nonzero, else x (mask broadcasts against x). where(mask,
    value, x): the gradient reaches x where the mask is zero. The mask holds float values (a comparison's 0.0 /
    1.0), not ids words. An integer x stays one, filled with the integer `value` truncates to, as torch."""
    _require_float(s, mask, "masked_fill: mask")
    var fill = _scalar_like(s, x, value)
    return _where(s, mask, fill, x)


def tns_clamp[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, low: Int, high: Int) raises -> Int:
    """torch.clamp with tensor bounds: minimum(maximum(x, low), high), each bound a handle or 0 for none (they
    broadcast as add does). A NaN in x or a bound gives NaN. Number bounds take tns_clamp_numbers (lane w647)."""
    if low == 0 and high == 0:
        raise Error("ValueError: clamp: give min, max or both")
    var h = x
    if low != 0:
        h = _op2(s, OPS_MAXIMUM, h, low)
    if high != 0:
        h = _op2(s, OPS_MINIMUM, h, high)
    return h


def tns_clamp_numbers[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, low: Float32, high: Float32,
) raises -> Int:
    """lane w647 (PyTorch alignment, row 14; the number form Session.clip served before lane w642b deleted it):
    torch.clamp(input, min, max) with NUMBER bounds (an absent one already the unbounded value): the one clip body
    (operation 56, imp_unary IMP_CLIP; its shape is x's, no constant tensor). torch's rule for min > max: every
    element becomes max (min(max(x, min), max)); the clip body refuses low > high, so the bounds go as (max, max),
    which gives max for every number (a NaN stays NaN, as torch)."""
    var hs: List[Int] = [x]
    var fs: List[Float32] = [high if low > high else low, high]
    return s.op(OPS_CLIP, hs, _no_ints(), fs)


def tns_clamp_mixed[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, low: Int, low_is_number: Bool, low_value: Float32, high: Int,
    high_is_number: Bool, high_value: Float32,
) raises -> Int:
    """lane w647: torch.clamp with one tensor bound and one number bound: the number as a constant of x's rank with
    every axis 1 (it broadcasts without raising x's rank), then tns_clamp. Once per call."""
    var rank = len(_dims(s, x))
    var ones = List[Int](length=rank if rank > 0 else 1, fill=1)
    var lo = _full(s, ones, Float64(low_value)) if low_is_number else low
    var hi = _full(s, ones, Float64(high_value)) if high_is_number else high
    return tns_clamp(s, x, lo, hi)


def tns_logical_xor[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int, b: Int) raises -> Int:
    """1.0 where exactly one of a and b is nonzero, else 0.0 (a NaN counts as nonzero); no gradient."""
    var z = _scalar(s, 0.0)
    return _compare(s, _compare(s, a, z, _CMP_NE), _compare(s, b, z, _CMP_NE), _CMP_NE)


def tns_one_hot[E: Exec & Movable & Deinitable](mut s: OpsSession[E], codes: Int, num_classes: Int) raises -> Int:
    """torch.nn.functional.one_hot as float values: codes.shape + (num_classes,), 1.0 at each code's class.
    `codes` is an ids tensor (a code outside [0, num_classes) is refused) or a float tensor of class codes (a
    value that is not a class gives a row of zeros). No gradient."""
    if num_classes < 1:
        raise Error("ValueError: one_hot: num_classes must be at least 1")
    var d = _dims(s, codes)
    var r = len(d)
    if r >= 8:
        raise Error("ValueError: one_hot: codes must have at most 7 axes")
    var c = _unsqueeze(s, codes, r)
    if s.int_words[s._slot(codes)]:
        c = _float_index(s, c, r, num_classes)
    var classes = _arange_at(s, num_classes, r + 1, r)
    return _compare(s, c, classes, _CMP_EQ)


# ------------------------------------------------------------------ reductions

def tns_min[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, axes: List[Int], keep: Int) raises -> Int:
    """The smallest value over `axes` (Session.max's axes and keepdims): -max(-x), exact (negation moves no bit
    but the sign): a NaN propagates, -0.0 is below +0.0. The gradient reaches the first smallest position."""
    var ints: List[Int] = [keep]
    for k in range(len(axes)):  # small-loop(at most 8 axes)
        ints.append(axes[k])
    return _scale(s, _opk(s, OPS_MAX, _scale(s, x, -1.0), ints), -1.0)


def tns_argmin[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, axis: Int, keepdims: Bool, int32: Bool,
) raises -> Int:
    """The position of the smallest value along `axis` (Session.argmax of -x): the first among equals, a NaN's
    position when there is one. No gradient."""
    return tns_arg_best(s, x, True, axis, keepdims, int32, True)


def tns_equal_all[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int, b: Int) raises -> Bool:
    """lane w642 (PyTorch alignment N5, defect 15): torch.equal(input, other): True when both have the same shape
    and every element is equal (a NaN equals nothing, as torch), else False. The elementwise form is Session.eq. One
    shape compare; with equal shapes the elementwise compare, the all-reduction and one value read back."""
    if not s.shape_nd(a).same(s.shape_nd(b)):
        return False
    var every: List[Int] = [1, -1]
    var all_equal = _opk(s, OPS_ANY_ALL, _compare(s, a, b, _CMP_EQ), every)
    return s.scalar(all_equal) != Float32(0)


def tns_arg_best[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, has_dim: Bool, dim: Int, keepdim: Bool, int32: Bool, smallest: Bool,
) raises -> Int:
    """lane w642 (PyTorch alignment N5, defect 11): torch.argmax / torch.argmin, ONE body (argmin is argmax of -x,
    exact: negation moves no bit but the sign). With a dim, the position along it (keepdim keeps it with length 1);
    with dim=None (torch's default) the index into the FLATTENED input, a 0-dim tensor, or with keepdim=True a
    tensor of x's rank with every axis 1 (torch's shape). The first among equals, a NaN's position when there is one.
    No gradient. The dim=None form is one free flatten view before the same argmax launch; only keepdim=True with
    dim=None reads x's rank."""
    var src = _scale(s, x, -1.0) if smallest else x
    var form = 0 if int32 else 1
    if has_dim:
        var ints: List[Int] = [dim, 1 if keepdim else 0, form]
        return _opk(s, OPS_ARGMAX, src, ints)
    var flat_words: List[Int] = [1, 0, -1]
    var flat = _opk(s, OPS_RESHAPE_N, src, flat_words)
    var words: List[Int] = [0, 0, form]
    var r = _opk(s, OPS_ARGMAX, flat, words)
    if not keepdim:
        return r
    var rank = len(_dims(s, x))
    if rank == 0:
        return r
    var ones = List[Int](length=1 + rank, fill=1)
    ones[0] = 0
    return _opk(s, OPS_RESHAPE_N, r, ones)


def tns_var[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, axes: List[Int], correction: Int, keep: Int, take_sqrt: Bool,
) raises -> Int:
    """torch.var (take_sqrt False) / torch.std (True): sum((x - mean)^2) / (N - correction) over `axes` (none:
    every element), keepdims as Session.sum. The order: mean (keepdims), subtract, square, sum_n, one division."""
    var d = _dims(s, x)
    var n = 1
    if len(axes) == 0:
        n = _count(d)
    else:
        for k in range(len(axes)):  # small-loop(at most 8 axes)
            n *= d[_axis(axes[k], len(d), "var")]
    if n - correction <= 0:
        raise Error("ValueError: var: the reduced axes hold " + String(n) + " values, not more than the correction "
                    + String(correction))
    var mints: List[Int] = [1]
    for k in range(len(axes)):  # small-loop(at most 8 axes)
        mints.append(axes[k])
    var m = _opk(s, OPS_MEAN_N, x, mints)
    var dev = _op2(s, OPS_SUB, x, m)
    var ss = _sum_axes(s, _op2(s, OPS_MUL, dev, dev), axes, keep)
    var v = _op2(s, OPS_DIV, ss, _scalar(s, Float64(n - correction)))
    # lane w647 (N6 item d): the divisor is a (1, 1) constant, which would broadcast a 0-dim or 1-D sum (torch's
    # keepdim=False shapes) back up to rank 2; the quotient is viewed as the sum's own shape (a free view, nothing when
    # the shapes already agree; once per call, no launch)
    var want = _dims(s, ss)
    if len(want) < 2:
        var words: List[Int] = [0]
        for k in range(len(want)):  # small-loop(at most 1 axis): shape words, no data
            words.append(want[k])
        v = _opk(s, OPS_RESHAPE_N, v, words)
    if take_sqrt:
        return _op1(s, OPS_SQRT, v)
    return v


# ------------------------------------------------------------------ order: sort, cumulative

def tns_sort[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, axis: Int, descending: Bool,
) raises -> Tuple[Int, Int]:
    """torch.sort(stable=True): (values, indices) along `axis`; indices an ids tensor. topk's bitonic order with k
    the axis length (equal values keep their order); the values are a gather, so the gradient reaches x."""
    _require_float(s, x, "sort: x")
    var d = _dims(s, x)
    var a = _axis(axis, len(d), "sort")
    var ti: List[Int] = [d[a], a, 1 if descending else 0]
    var idx = _opk(s, OPS_TOPK_INDICES, x, ti)
    var hs: List[Int] = [x, idx]
    var gi: List[Int] = [a]
    var vals = s.op(OPS_GATHER_AXIS, hs, gi, _no_fs())
    return (vals, idx)


def tns_cumulative[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, axis: Int, kind: Int, reverse: Bool,
) raises -> Int:
    """torch.cumprod (TNS_CUMPROD) / the values of torch.cummax / torch.cummin along `axis`; `reverse` runs from
    the last position to the first. A log-step scan: step j combines each position with the one 2^j before it
    (the identity, 1.0 / -inf / +inf, before the start), so ceil(log2 L) steps of a free view, a pad and one
    elementwise op; the gradient is those ops' own (a zero in a product is exact)."""
    _require_float(s, x, "cumprod: x")
    var d = _dims(s, x)
    var r = len(d)
    var a = _axis(axis, r, "cumprod")
    var L = d[a]
    var code = OPS_MUL
    var fill = Float64(1.0)
    if kind == TNS_CUMMAX:
        code = OPS_MAXIMUM
        fill = -inf[DType.float64]()
    elif kind == TNS_CUMMIN:
        code = OPS_MINIMUM
        fill = inf[DType.float64]()
    elif kind != TNS_CUMPROD:
        raise Error("ValueError: unknown cumulative kind")
    var flip: List[Int] = [a]
    var h = _opk(s, OPS_FLIP, x, flip) if reverse else x
    var step = 1
    while step < L:  # driver-loop: over log2(L) scan steps
        var head = _narrow(s, h, a, 0, L - step)
        var pads = List[Int](length=2 * r, fill=0)
        pads[a] = step
        var hs: List[Int] = [head]
        var fs: List[Float32] = [Float32(fill)]
        var shifted = s.op(OPS_PAD, hs, pads, fs)
        h = _op2(s, code, h, shifted)
        step *= 2
    if reverse:
        h = _opk(s, OPS_FLIP, h, flip)
    return h


# ------------------------------------------------------------------ scatter

def _saves_index[E: Exec & Movable & Deinitable](mut s: OpsSession[E], y: Int, index: Int) raises:
    """The ScatterND `y` read coordinates that tns_scatter made from `index`: its node saves the caller's own tensor, as
    torch's scatter saves its index (autograd/tape.mojo `keep_index`). Once a scatter."""
    var made = s.tensor(y)
    var kept = s.tensor(index)
    s.tape.keep_index(made, kept)


def tns_scatter[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, axis: Int, index: Int, src: Int, reduce: Int, include_self: Bool = True,
) raises -> Int:
    """torch.Tensor.scatter / scatter_reduce (include_self True or False): a copy of x with, for every position e of
    index,
    out[e with axis coordinate index[e]] set to (reduce TNS_SCATTER_NONE) or combined with src[e]. index is an ids
    tensor of x's rank, no longer than x on every axis but `axis` and no longer than src on any. Built as ScatterND:
    float coordinates on the executor (the axis's from index by a gather, which also refuses an id outside x's
    axis; the others positions), src narrowed to index's shape. NONE keeps the last source in row-major order of
    index; ADD / MUL / MAX / MIN fold from x's value in that order; MEAN is (x + sum) / (1 + count).
    Gradients: NONE and ADD (and MEAN, through ADD) to x and src; MUL / MAX / MIN refuse a gradient."""
    _require_ids(s, index, "scatter: index")
    _require_float(s, x, "scatter: x")
    _require_float(s, src, "scatter: src")
    var xd = _dims(s, x)
    var idd = _dims(s, index)
    var sd = _dims(s, src)
    var r = len(xd)
    if len(idd) != r or len(sd) != r:
        raise Error("ValueError: scatter: x, index and src must have the same number of dimensions")
    if r >= 8:
        raise Error("ValueError: scatter: x must have at most 7 axes")
    var a = _axis(axis, r, "scatter")
    for k in range(r):  # driver-loop: over the axes
        if idd[k] > sd[k] or (k != a and idd[k] > xd[k]):
            raise Error("ValueError: scatter: index must be no longer than src on every axis and than x on every "
                        + "axis but dim")
    # src narrowed to index's shape (torch reads only that corner of src)
    var hsrc = src
    for k in range(r):  # driver-loop: over the axes
        if sd[k] > idd[k]:
            hsrc = _narrow(s, hsrc, k, 0, idd[k])
    # the coordinates (index.shape..., r)
    var coords = List[Int]()
    for k in range(r):  # driver-loop: over the axes
        var ck: Int
        if k == a:
            ck = _float_index(s, index, a, xd[a])
        else:
            ck = _opk(s, OPS_EXPAND, _arange_at(s, idd[k], r, k), idd)
        coords.append(_unsqueeze(s, ck, r))
    var hc = _concat(s, coords, r)
    var kind = SCT_ND_NONE
    if reduce == TNS_SCATTER_ADD or reduce == TNS_SCATTER_MEAN:
        kind = SCT_ND_ADD
    elif reduce == TNS_SCATTER_MUL:
        kind = SCT_ND_MUL
    elif reduce == TNS_SCATTER_MAX:
        kind = SCT_ND_MAX
    elif reduce == TNS_SCATTER_MIN:
        kind = SCT_ND_MIN
    elif reduce != TNS_SCATTER_NONE:
        raise Error("ValueError: scatter: unknown reduction")
    if not include_self and reduce != TNS_SCATTER_NONE:
        # torch's include_self=False: a position that receives a source is the reduction of its sources alone; any
        # other position keeps x. The sources are reduced into the reduction's identity (0 for sum and mean, 1 for
        # prod, -inf for amax, +inf for amin: the same ScatterND, the same row-major order), the received positions
        # are where a ScatterND add of ones counted at least one source, and where() picks per position, so x's
        # gradient reaches only the positions no source wrote (sum and mean: src takes the scatter's gradient).
        var base_value = Float64(0)
        if reduce == TNS_SCATTER_MUL:
            base_value = 1.0
        elif reduce == TNS_SCATTER_MAX:
            base_value = -inf[DType.float64]()
        elif reduce == TNS_SCATTER_MIN:
            base_value = inf[DType.float64]()
        var base = _opk(s, OPS_EXPAND, _scalar(s, base_value), xd)
        var bh: List[Int] = [base, hc, hsrc]
        var bk: List[Int] = [kind]
        var reduced = s.op(OPS_SCATTER_ND, bh, bk, _no_fs())
        _saves_index(s, reduced, index)
        var ones_x = _opk(s, OPS_EXPAND, _scalar(s, 1.0), idd)
        var zeros_x = _opk(s, OPS_EXPAND, _scalar(s, 0.0), xd)
        var nh: List[Int] = [zeros_x, hc, ones_x]
        var nk: List[Int] = [SCT_ND_ADD]
        var received = s.op(OPS_SCATTER_ND, nh, nk, _no_fs())
        var hit = _compare(s, received, _scalar(s, 0.0), 1)  # received > 0
        if reduce == TNS_SCATTER_MEAN:
            # the sources' mean; the count is at least 1 in the divisor, so a position no source wrote divides by 1
            # (its value is not taken, and its gradient is never 0 * inf)
            reduced = _op2(s, OPS_DIV, reduced, _op2(s, OPS_MAXIMUM, received, _scalar(s, 1.0)))
        return _where(s, hit, reduced, x)
    var hs: List[Int] = [x, hc, hsrc]
    var ks: List[Int] = [kind]
    var y = s.op(OPS_SCATTER_ND, hs, ks, _no_fs())
    _saves_index(s, y, index)
    if reduce != TNS_SCATTER_MEAN:
        return y
    # mean, include_self: (x + sum of the sources) / (1 + their count); the count is a ScatterND add of ones
    var ones = _opk(s, OPS_EXPAND, _scalar(s, 1.0), idd)
    var zeros = _opk(s, OPS_EXPAND, _scalar(s, 0.0), xd)
    var ch: List[Int] = [zeros, hc, ones]
    var addk: List[Int] = [SCT_ND_ADD]
    var count = s.op(OPS_SCATTER_ND, ch, addk, _no_fs())
    return _op2(s, OPS_DIV, y, _op2(s, OPS_ADD, count, _scalar(s, 1.0)))


# ------------------------------------------------------------------ small conveniences

def tns_neg[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int) raises -> Int:
    """-x (exact)."""
    return _scale(s, x, -1.0)


def tns_square[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int) raises -> Int:
    """x * x."""
    return _op2(s, OPS_MUL, x, x)


def tns_rsqrt[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int) raises -> Int:
    """1 / sqrt(x): two correctly rounded steps (within one unit in the last place of torch.rsqrt)."""
    return _op1(s, OPS_RECIPROCAL, _op1(s, OPS_SQRT, x))


def tns_outer[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int, b: Int) raises -> Int:
    """torch.outer: (n, m) with out[i, j] = a[i] * b[j] (a and b read flat); a matmul with one term per cell, so
    each cell is the single rounded product."""
    var n = _count(_dims(s, a))
    var m = _count(_dims(s, b))
    var da: List[Int] = [n, 1]
    var db: List[Int] = [1, m]
    return _op2(s, OPS_MATMUL, _reshape(s, a, da), _reshape(s, b, db))


def tns_arange[E: Exec & Movable & Deinitable](mut s: OpsSession[E], start: Float64, stop: Float64, step: Float64) raises -> Int:
    """torch.arange as a 1-D (n,) tensor (lane w642, PyTorch alignment N5, defect 10: it was an (n, 1) column): start +
    k * step for k < ceil((stop - start) / step), each one product and one sum rounded to float32. No gradient."""
    if step == 0.0:
        raise Error("ValueError: arange: step must not be zero")
    var span = (stop - start) / step
    var n = Int(span)
    if Float64(n) < span:
        n += 1
    if n < 1:
        raise Error("ValueError: arange: the range is empty")
    # the (1, n) positions viewed as (n,) by the rank-n reshape itself (`_reshape` pads to the session's two axes);
    # the start is a (1,) constant so the sum keeps rank 1 (a (1, 1) one would broadcast it to (1, n))
    var kd: List[Int] = [0, n]
    var k = _opk(s, OPS_RESHAPE_N, _arange_at(s, n, 2, 1), kd)
    var h = _scale(s, k, step) if step != 1.0 else k
    if start != 0.0:
        var one: List[Int] = [1]
        h = _op2(s, OPS_ADD, h, _full(s, one, start))
    return h


def tns_eye[E: Exec & Movable & Deinitable](mut s: OpsSession[E], n: Int, m: Int) raises -> Int:
    """torch.eye: (n, m) with 1.0 on the main diagonal, else 0.0."""
    if n < 1 or m < 1:
        raise Error("ValueError: eye: the sizes must be at least 1")
    var rd: List[Int] = [n, 1]
    var row = _reshape(s, _arange_at(s, n, 2, 1), rd)
    var col = _arange_at(s, m, 2, 1)
    return _compare(s, row, col, _CMP_EQ)
