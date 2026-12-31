# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SCATTER_ADD AND THE SEGMENT REDUCTIONS ON THE TAPE (lane nn-blocks-scatter, 2026-11-25).
#
# Session codes 113..116 (autograd/ops_api.mojo, the `# nn-blocks-scatter` group), kernel codes 6800..6819
# (autograd/nn_scatter_ops.mojo), custom tags 198..201 (NnScatterRules below, reached through ImportRules, so every
# backward that differentiates a session or a captured program, Program.fit and Sequential's ModelRules included,
# knows them). 117 is ONNX ScatterND (lane onnx-ops-4, nn_scatter_nd below; lane onnx-ops-5: tag 207 and its VJP
# for reductions none and add, nn_scatter_nd_vjp, reached through ImportRules after every other import tag).
#
#   scatter_add(x, dim, index, src)                 torch.Tensor.scatter_add: out = x, then for every element of
#                                                   src, out[..., index[e], ...] += src[e] along dim
#   segment_sum / segment_mean / segment_max(data, segment_ids, num_segments)
#                                                   tf.math.unsorted_segment_* / torch_scatter on rows: row s of the
#                                                   result reduces the rows r of data with segment_ids[r] == s
#
# THE ORDER (the same bits on the host and on every vendor; no float atomics). The source positions of each target
# row are put in ASCENDING position order by the embedding backward's runs (autograd/embedding_ops.mojo
# embedding_runs_into: a counting scan, or a bitonic sort of (id, position) pairs, chosen by work, exact integers),
# then ONE thread per output cell folds its row in that order:
#   sum      acc = +0.0; acc = ftz(ftz(acc) + ftz(data[pos])) for each pos ascending (OP_EMB_FOLD, the embedding's
#            own fold body: one body for the embedding backward and the segment sum)
#   mean     the sum, then ftz(sum / count) by identical_div (OP_SCT_MEAN); an empty segment keeps +0.0:
#            mean = sum / max(count, 1)
#   max      the largest value over the row ascending, the FIRST position holding it kept (OP_SCT_MAX); a NaN
#            propagates (the first NaN is kept); an empty segment gives +0.0
#   scatter  out = x (OP_COPY), then the sum fold CONTINUED from x's value (the embedding fold's carry): for an
#            output cell the sources are taken in ascending source position, which along dim is ascending index
#            position k: out = ((x + src[k0]) + src[k1]) + ..., k0 < k1 < ...; a cell no index names keeps x.
# The flat target of a scatter source (o, k, i) is the output cell (o, index, i) (OP_SCT_KEYS), so scatter_add is
# the same width-1 fold over flat cells.
#
# EMPTY SEGMENTS. sum 0, mean 0 (sum / max(count, 1)), max 0. The max of an empty segment is 0, not the lowest
# float32 (tf.math.unsorted_segment_max's choice) nor -inf: torch_scatter.scatter_max's choice, a finite value, so a
# model that pools a graph with an isolated node or a bag with no item stays finite; an empty segment passes no
# gradient to any row.
#
# GRADIENTS (first order; a VJP each, every destination word written once, no accumulation inside a rule):
#   scatter_add  d x = the upstream gradient (a copy); d src[e] = upstream[key[e]] (OP_EMB_GATHER, width 1)
#   segment_sum  d data[r] = upstream[segment_ids[r]] (OP_EMB_GATHER, the embedding forward's gather body)
#   segment_mean d data[r] = upstream[segment_ids[r]] / count(segment_ids[r]) (OP_SCT_MEAN_VJP)
#   segment_max  d data[r, j] = upstream[s, j] when r is cell (s, j)'s argmax, else 0 (OP_SCT_MAX_VJP): ties go to
#                the lowest source position
# The index and segment ids take no gradient. A second-order backward (create_graph) through these ops is refused
# by the tape's custom-node rule (autograd/higher_ops.mojo names the tag).
#
# LAUNCHES. Forward: the id check (one level per 256x ids, then one two-word read-back), then the runs (scan: 2
# launches; sort: 1 + log2(P)(log2(P) + 1) / 2 + 1), then sum 1 fold, mean 1 fold + 1, max 1, scatter 1 keys + 1
# copy + 1 fold. Backward: 1 launch per input (scatter: 2). Nothing is launched per row, per segment or per id.
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY, dummy_ptr
from autograd.tape import Tape, Tensor, BackwardRules, READS_KEPT_IDS, READS_KEPT_INDEX
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape, rn_dims
from autograd.embedding_ops import (
    OP_EMB_GATHER, AG_EMB_PLAN_AUTO, AG_EMB_PLAN_SORT, embedding_plan, embedding_perm_words, embedding_check_words,
    embedding_refuse_ids, embedding_backward_into, embedding_runs_into,
)
from autograd.nn_scatter_ops import OP_SCT_KEYS, OP_SCT_MEAN, OP_SCT_MAX, OP_SCT_MAX_VJP, OP_SCT_MEAN_VJP
# lane onnx-ops-4: ScatterND (session code 117, the family's reserved code)
from autograd.nn_scatter_ops import OP_SCT_ND_FOLD, SCT_ND_NONE, SCT_ND_ADD, SCT_ND_MUL, SCT_ND_MIN, SCT_ND_MAX
# lane onnx-ops-5: ScatterND's VJP (reduction none; add's reuses OP_COPY and OP_EMB_GATHER)
from autograd.nn_scatter_ops import OP_SCT_ND_NONE_VJP_DATA, OP_SCT_ND_NONE_VJP_UPD
from autograd.embedding_ops import embedding_first_bad
from autograd.op_refusals import op_scatter_ruled
from autograd.import_ops import OP_IMP_FLAT_IDS
from embedding.checks.embedding_oracle import EMB_MAX_POSITIONS

#: Session codes (autograd/ops_api.mojo, bindings/mojolearn/ops.py).
comptime OPS_SCATTER_ADD = 113
comptime OPS_SEGMENT_SUM = 114
comptime OPS_SEGMENT_MEAN = 115
comptime OPS_SEGMENT_MAX = 116
# lane onnx-ops-4 (2026-11-29): ONNX ScatterND [data, indices, updates], ints [reduction kind]; tested in
# autograd/ops_api.mojo after every older code (the dispatch chain's no-match tail)
comptime OPS_SCATTER_ND = 117

#: The segment reduction kinds (the session code minus OPS_SEGMENT_SUM).
comptime SEGMENT_SUM = 0
comptime SEGMENT_MEAN = 1
comptime SEGMENT_MAX = 2

#: Custom tags of the four nodes (NnScatterRules). They sit in the import family's tag range (192..207,
#: autograd/import_api.mojo IMP_TAG_*; 198..203 belong to nn-blocks), whose only branch that no import tag reaches is
#: where ImportRules dispatches them: a backward node of any other tag pays no compare for them (lane
#: nn-blocks-zerocost, 2026-11-25; they were 6810..6813, tested ahead of RankNRules on every node).
comptime NN_SCATTER_ADD_TAG = 198
comptime NN_SEGMENT_SUM_TAG = 199
comptime NN_SEGMENT_MEAN_TAG = 200
comptime NN_SEGMENT_MAX_TAG = 201
comptime NN_SCT_TAG_FIRST = 198
comptime NN_SCT_TAG_LAST = 201
# lane onnx-ops-5: ScatterND's node (reductions none and add), the import family's last free tag. ImportRules tests
# it after every other tag of the range (autograd/import_api.mojo), so no older node pays a compare; NnScatterRules'
# owns range stays 198..201.
comptime NN_SCATTER_ND_TAG = 207

# Every launch count and Args integer stays inside the device executor's Int32 range, and a flat key or a sort key
# (the id bound itself marks padding) is an int32 word.
comptime _SCT_I32_MAX = 2147483647


def segment_op_name(kind: Int) -> String:
    """The public name of segment kind `kind`, for the refusals."""
    if kind == SEGMENT_MEAN:
        return "segment_mean"
    if kind == SEGMENT_MAX:
        return "segment_max"
    return "segment_sum"


def _sct_refuse_ids[E: Exec](
    mut tape: Tape, mut ex: E, ids: FP, n: Int, bound: Int, what: String, word: String,
) raises:
    """Refuse an id outside [0, bound), by position and value, before any kernel reads it: the embedding's
    first-bad search (one two-word read-back), its words said for this operation."""
    var cw = embedding_check_words(n)
    var scratch_a = tape.reserve(ex, cw)
    var scratch_b = tape.reserve(ex, cw)
    try:
        embedding_refuse_ids(ex, ids, n, bound, scratch_a, scratch_b)
    except e:
        var message = String(e)
        if "embedding: id " in message:
            raise Error("ValueError: " + what + ": " + message.replace("embedding: id", word))
        raise Error(message)


def _sct_runs_scratch[E: Exec](mut tape: Tape, mut ex: E, n: Int, rows: Int) raises -> Tuple[Int, FP, FP, FP]:
    """The resolved run plan and its scratch (run_begin rows + 1 words, perm, the sort's keys), tape storage until
    the reset (run_begin stays for the mean's backward)."""
    var plan = embedding_plan(AG_EMB_PLAN_AUTO, rows, n)
    var pw = embedding_perm_words(plan, n)
    var run_begin = tape.reserve(ex, rows + 1)
    var perm = tape.reserve(ex, pw)
    var keys = tape.reserve(ex, pw) if plan == AG_EMB_PLAN_SORT else dummy_ptr()
    return (plan, run_begin, perm, keys)


def nn_scatter_add[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, index: FP, index_shape: ShapeN, src: Tensor, dim: Int,
) raises -> Tensor:
    """torch.Tensor.scatter_add(dim, index, src) on the tape: a new tensor of x's shape. `index` holds int32 words
    (an ids tensor of the session) of `index_shape`, which must be src's shape; src matches x on every dimension
    but `dim`. Refuses an index outside [0, x.shape[dim]) by position and value."""
    var what = String("scatter_add")
    var xs = tape.shape_of(x)
    var ss = tape.shape_of(src)
    var nd = xs.ndim
    if nd < 1 or ss.ndim != nd or index_shape.ndim != nd:
        raise Error("ValueError: scatter_add: x, index and src must have the same number of dimensions (x has "
                    + String(nd) + ", index " + String(index_shape.ndim) + ", src " + String(ss.ndim) + ")")
    if dim < -nd or dim >= nd:
        raise Error("ValueError: scatter_add: dim " + String(dim) + " is out of range for a tensor of "
                    + String(nd) + " dimensions")
    var d = dim + nd if dim < 0 else dim
    if not index_shape.same(ss):
        raise Error("ValueError: scatter_add: index must have the shape of src")
    var inner = 1
    for k in range(nd):  # small-loop(nd: tensor rank, at most 8): shape metadata, no data
        if k != d and ss.d[k] != xs.d[k]:
            raise Error("ValueError: scatter_add: src must have x's size on every dimension except dim (dimension "
                        + String(k) + ": x " + String(xs.d[k]) + ", src " + String(ss.d[k]) + ")")
        if k > d:
            inner *= xs.d[k]
    var K = ss.d[d]
    var V = xs.d[d]
    var P = ss.count()
    var C = xs.count()
    if P > EMB_MAX_POSITIONS or C > EMB_MAX_POSITIONS:
        raise Error("ValueError: scatter_add: src and x must each hold fewer than 2^30 values")
    _sct_refuse_ids(tape, ex, index, P, V, what, "index")
    var keys = tape.reserve(ex, P)
    var ka = Args()
    ka.p0 = index
    ka.p1 = keys
    ka.i0 = K
    ka.i1 = inner
    ka.i2 = V
    ex.launch[OP_SCT_KEYS](ka, P)
    var out = tape.reserve(ex, C)
    var ca = Args()
    ca.p0 = tape.value_of(ex, x)
    ca.p1 = out
    ex.launch[OP_COPY](ca, C)
    var sp = tape.value_of(ex, src)
    var runs = _sct_runs_scratch(tape, ex, P, C)
    # the width-1 fold over the flat output cells, continued from x's words (the carry)
    embedding_backward_into(ex, keys, sp, out, P, C, 1, -1, True, runs[0], runs[1], runs[2], runs[3])
    if not (tape.is_recording() and (tape.requires_grad(x) or tape.requires_grad(src))):
        return tape.variable_nd(ex, out, xs, False)
    var saved = Args()
    saved.p0 = keys
    saved.i0 = P
    saved.i1 = C
    saved.p9 = index  # (READS_KEPT_INDEX: the backward reads the keys; the index is saved for its version)
    var inputs = List[Tensor]()
    inputs.append(x)
    inputs.append(src)
    return tape.custom_nd(ex, inputs, out, xs, NN_SCATTER_ADD_TAG, saved)


def nn_segment[E: Exec](
    mut tape: Tape, mut ex: E, data: Tensor, ids: FP, n_ids: Int, num_segments: Int, kind: Int,
) raises -> Tensor:
    """segment_sum / segment_mean / segment_max (kind SEGMENT_*) of data's rows (its first dimension) by `ids`
    (n_ids int32 words, one per row, each in [0, num_segments)): a (num_segments, *data.shape[1:]) tensor."""
    var what = segment_op_name(kind)
    if kind != SEGMENT_SUM and kind != SEGMENT_MEAN and kind != SEGMENT_MAX:
        raise Error("ValueError: segment reduction kind must be 0 (sum), 1 (mean) or 2 (max)")
    var ds = tape.shape_of(data)
    if ds.ndim < 1:
        raise Error("ValueError: " + what + ": data must have at least one dimension")
    var N = ds.d[0]
    if n_ids != N:
        raise Error("ValueError: " + what + ": segment_ids must hold one id per row of data (" + String(N)
                    + " rows, " + String(n_ids) + " ids)")
    if num_segments < 1:
        raise Error("ValueError: " + what + ": num_segments must be a positive integer, got " + String(num_segments))
    var width = ds.count() // N
    if N > EMB_MAX_POSITIONS or num_segments >= _SCT_I32_MAX // width or N > _SCT_I32_MAX // width:
        raise Error("ValueError: " + what + ": data and the result must each hold fewer than 2^31 values")
    _sct_refuse_ids(tape, ex, ids, N, num_segments, what, "segment id")
    var dims = rn_dims(ds)
    dims[0] = num_segments
    var shape = rn_shape(dims, what)
    var S = num_segments
    var cells = S * width
    var dp = tape.value_of(ex, data)
    var out = tape.reserve(ex, cells)
    var runs = _sct_runs_scratch(tape, ex, N, S)
    var arg = dummy_ptr()
    if kind == SEGMENT_MAX:
        embedding_runs_into(ex, ids, N, S, -1, runs[0], runs[1], runs[2], runs[3])
        arg = tape.reserve(ex, cells)
        var m = Args()
        m.p0 = dp
        m.p1 = runs[2]
        m.p2 = runs[1]
        m.p3 = out
        m.p4 = arg
        m.i0 = width
        ex.launch[OP_SCT_MAX](m, cells)
    else:
        embedding_backward_into(ex, ids, dp, out, N, S, width, -1, False, runs[0], runs[1], runs[2], runs[3])
        if kind == SEGMENT_MEAN:
            var a = Args()
            a.p0 = out
            a.p1 = runs[1]
            a.i0 = width
            ex.launch[OP_SCT_MEAN](a, cells)
    if not (tape.is_recording() and tape.requires_grad(data)):
        return tape.variable_nd(ex, out, shape, False)
    var saved = Args()
    saved.p0 = ids
    saved.p1 = runs[1]
    saved.p2 = arg
    saved.i0 = N
    saved.i1 = S
    saved.i2 = width
    var inputs = List[Tensor]()
    inputs.append(data)
    var tag = NN_SEGMENT_SUM_TAG
    if kind == SEGMENT_MEAN:
        tag = NN_SEGMENT_MEAN_TAG
    elif kind == SEGMENT_MAX:
        tag = NN_SEGMENT_MAX_TAG
    return tape.custom_nd(ex, inputs, out, shape, tag, saved)


def scatter_nd_kind(reduction: String) raises -> Int:
    """The kind word of ONNX ScatterND's `reduction` attribute ('none', 'add', 'mul', 'min' or 'max')."""
    if reduction == "none":
        return SCT_ND_NONE
    if reduction == "add":
        return SCT_ND_ADD
    if reduction == "mul":
        return SCT_ND_MUL
    if reduction == "min":
        return SCT_ND_MIN
    if reduction == "max":
        return SCT_ND_MAX
    raise Error("ValueError: ScatterND: reduction must be 'none', 'add', 'mul', 'min' or 'max', got '" + reduction + "'")


def nn_scatter_nd[E: Exec](
    mut tape: Tape, mut ex: E, data: Tensor, indices: Tensor, updates: Tensor, kind: Int,
) raises -> Tensor:
    """ONNX ScatterND (lane onnx-ops-4, 2026-11-29): a copy of data with the slices that `indices` names replaced
    by (kind SCT_ND_NONE) or combined with (add, mul, min, max) `updates`. indices (..., k) holds integer positions
    as float values (a negative one counts from the end of its axis, as NumPy reads it); row u of indices names
    data[indices[u, 0], ..., indices[u, k - 1]], a slice of data.shape[k:], and updates has the shape
    indices.shape[:-1] + data.shape[k:].

    THE ORDER (one on every executor; no atomics): data is seen as (R, S) with R = prod(data.shape[:k]); each
    update row u has the flat row id of its k positions (OP_IMP_FLAT_IDS, GatherND's id body, one launch per index
    component over the U update rows), refused by position when not an integer inside its axis. The runs of the
    embedding backward put the update rows of each data row in ASCENDING u (exact integer work). Then one thread
    per output cell: none keeps the LAST update in that order (the ONNX reference iterates the indices in order, so
    a later write wins), add is scatter_add's carried sum fold (OP_EMB_FOLD from data's words), mul / min / max
    fold from data's value in the same order (OP_SCT_ND_FOLD). A cell no row names keeps data's word.

    LAUNCHES: k id launches + the id check + the runs (scan 2, sort 1 + log2(P)(log2(P) + 1) / 2 + 1) + one fold
    (add: one copy + one fold). Nothing per row or per index. Gradients (lane onnx-ops-5): reductions none and add
    record a node (tag NN_SCATTER_ND_TAG, nn_scatter_nd_vjp); with mul, min or max a gradient is refused when data
    or updates require one."""
    var what = String("ScatterND")
    var ds = tape.shape_of(data)
    var qs = tape.shape_of(indices)
    var us = tape.shape_of(updates)
    if kind < SCT_ND_NONE or kind > SCT_ND_MAX:
        raise Error("ValueError: ScatterND: the reduction kind must be 0 (none), 1 (add), 2 (mul), 3 (min) or 4 (max)")
    var q = qs.ndim
    if q < 1:
        raise Error("ValueError: ScatterND: indices must have at least one dimension (its last holds the positions)")
    var k = qs.d[q - 1]
    var r = ds.ndim
    if k < 1 or k > r:
        raise Error("ValueError: ScatterND: the last dimension of indices (" + String(k) + ") must be between 1 and "
                    + "data's rank (" + String(r) + ")")
    var U = 1
    for d in range(q - 1):  # small-loop(q <= 8: tensor rank, shape metadata)
        U *= qs.d[d]
    var R = 1
    var S = 1
    for d in range(r):  # small-loop(r <= 8: tensor rank, shape metadata)
        if d < k:
            R *= ds.d[d]
        else:
            S *= ds.d[d]
    # updates: indices.shape[:-1] + data.shape[k:], compared without leading axes of length 1 (they do not move a
    # word: a rank-0 updates tensor is the same as a (1,) or a session's (1, 1) one)
    var want = List[Int]()
    for d in range(q - 1):  # small-loop(q <= 8: tensor rank, shape metadata)
        want.append(qs.d[d])
    for d in range(k, r):  # small-loop(r <= 8: tensor rank, shape metadata)
        want.append(ds.d[d])
    var wa = 0
    while wa < len(want) and want[wa] == 1:  # small-loop(<= 16 axes: shape metadata)
        wa += 1
    var ua = 0
    while ua < us.ndim and us.d[ua] == 1:  # small-loop(<= 8 axes: shape metadata)
        ua += 1
    var same = us.ndim - ua == len(want) - wa
    if same:
        for d in range(len(want) - wa):  # small-loop(<= 8: tensor rank, shape metadata)
            if us.d[ua + d] != want[wa + d]:
                same = False
    if not same:
        raise Error("ValueError: ScatterND: updates must have the shape indices.shape[:-1] + data.shape[k:]")
    var C = R * S
    if U > EMB_MAX_POSITIONS or C > EMB_MAX_POSITIONS or U * S > EMB_MAX_POSITIONS:
        raise Error("ValueError: ScatterND: data and updates must each hold fewer than 2^30 values")
    # lane onnx-ops-5: reductions none and add record a node with a VJP (NN_SCATTER_ND_TAG); mul, min and max stay
    # forward only
    var grad = tape.is_recording() and (tape.requires_grad(data) or tape.requires_grad(updates))
    if grad and not op_scatter_ruled(kind):  # (audit w1213a: the table Program.validate reads too)
        raise Error("ValueError: ScatterND: no gradient is defined through ScatterND with reduction 'mul', 'min' or "
                    + "'max' (reductions 'none' and 'add' have one); detach data and updates first")
    # the flat row id of every update row: GatherND's id body over each index component, the last first
    var ids = tape.reserve(ex, U)
    var io = tape.operand_nd(ex, indices)
    var istr = io[3].copy()
    var mult = 1
    var j = k - 1
    while j >= 0:  # driver-loop: over index components (at most data's rank; each multiplier the later axes' product)
        var w = List[Int]()
        w.append(q - 1)
        w.append(io[1] + j * istr[q - 1])
        for d in range(q - 1):  # small-loop(q <= 8: tensor rank, shape metadata)
            w.append(qs.d[d])
            w.append(istr[d])
        var desc = tape.descriptor(ex, w)
        var a = Args()
        a.p0 = io[0]
        a.p1 = ids
        a.p11 = desc
        a.i1 = ds.d[j]
        a.i2 = mult
        a.i3 = 1 if j == k - 1 else 0
        ex.launch[OP_IMP_FLAT_IDS](a, U)
        mult *= ds.d[j]
        j -= 1
    var cw = embedding_check_words(U)
    var scratch_a = tape.reserve(ex, cw)
    var scratch_b = tape.reserve(ex, cw)
    var bad = embedding_first_bad(ex, ids, U, R, scratch_a, scratch_b, ids)
    if bad[0] >= 0:
        raise Error("ValueError: ScatterND: index row " + String(bad[0]) + " names a position outside data's first "
                    + String(k) + " axes (or one that is not an integer)")
    var dp = tape.value_of(ex, data)
    var up = tape.value_of(ex, updates)
    var out = tape.reserve(ex, C)
    var runs = _sct_runs_scratch(tape, ex, U, R)
    if kind == SCT_ND_ADD:
        # scatter_add's form: out = data, then the sum fold continued from it
        var ca = Args()
        ca.p0 = dp
        ca.p1 = out
        ex.launch[OP_COPY](ca, C)
        embedding_backward_into(ex, ids, up, out, U, R, S, -1, True, runs[0], runs[1], runs[2], runs[3])
    else:
        embedding_runs_into(ex, ids, U, R, -1, runs[0], runs[1], runs[2], runs[3])
        var f = Args()
        f.p0 = up
        f.p1 = runs[2]
        f.p2 = runs[1]
        f.p3 = out
        f.p4 = dp
        f.i0 = S
        f.i1 = kind
        ex.launch[OP_SCT_ND_FOLD](f, C)
    if not grad:
        return tape.variable_nd(ex, out, ds, False)
    # lane onnx-ops-5: the VJP reads the row ids and the runs (tape storage, kept until the reset)
    var saved = Args()
    saved.p0 = ids
    saved.p1 = runs[1]
    saved.p2 = runs[2]
    saved.i0 = U
    saved.i1 = C
    saved.i2 = S
    saved.i3 = kind
    var inputs = List[Tensor]()
    inputs.append(data)
    inputs.append(updates)
    var y = tape.custom_nd(ex, inputs, out, ds, NN_SCATTER_ND_TAG, saved)
    tape.keep_index(y, indices)
    return y


def nn_scatter_nd_vjp[E: Exec](mut ex: E, saved: Args, upstream: FP, gradients: List[FP]) raises:
    """lane onnx-ops-5: the VJP of ScatterND (tag NN_SCATTER_ND_TAG), every destination word written once.
      add   d data = the upstream gradient (a copy); d updates[u, j] = upstream[ids[u], j] (the embedding's gather)
      none  d data[v, j] = upstream[v, j] where no update row names row v, else 0; d updates[u, j] =
            upstream[ids[u], j] when u is the last row naming ids[u] (the one the forward kept), else 0
    The indices take no gradient. saved: p0 the row ids (U int32 words), p1 run_begin (R + 1), p2 perm; i0 U, i1 C
    (data's element count), i2 S (the slice width), i3 the kind. Launches: 2."""
    var S = saved.i2
    if saved.i3 == SCT_ND_ADD:
        var c = Args()
        c.p0 = upstream
        c.p1 = gradients[0]
        ex.launch[OP_COPY](c, saved.i1)
        var g = Args()
        g.p0 = upstream
        g.p1 = saved.p0
        g.p2 = gradients[1]
        g.i0 = S
        ex.launch[OP_EMB_GATHER](g, saved.i0 * S)
        return
    var d = Args()
    d.p0 = upstream
    d.p1 = saved.p1
    d.p2 = gradients[0]
    d.i0 = S
    ex.launch[OP_SCT_ND_NONE_VJP_DATA](d, saved.i1)
    var u = Args()
    u.p0 = upstream
    u.p1 = saved.p0
    u.p2 = saved.p1
    u.p3 = saved.p2
    u.p4 = gradients[1]
    u.i0 = S
    ex.launch[OP_SCT_ND_NONE_VJP_UPD](u, saved.i0 * S)


@fieldwise_init
struct NnScatterRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The VJPs of scatter_add and the segment reductions (tags 198..201). Each rule writes every word of every
    destination once (zeroed_destination False); the tape adds the destination into the input's gradient, so an
    input used along several paths gets every contribution."""

    @staticmethod
    def owns(tag: Int) -> Bool:
        return tag >= NN_SCT_TAG_FIRST and tag <= NN_SCT_TAG_LAST

    def supports(self, tag: Int) -> Bool:
        return tag >= NN_SCT_TAG_FIRST and tag <= NN_SCT_TAG_LAST

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # ImportRules answers False for 198..203 without asking (its import-range branch): keep False
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # `BackwardRules.reads` (the version counter; audit of lane w1009), from `apply` below: all four rules move
        # the upstream by keys, ids, runs and argmax words the forward kept (saved.p0 .. p2: tape storage, or the
        # ids' own words, which are no input of the node), and are handed no input and no result: no value, as
        # PyTorch's scatter_add and index reductions save their indices alone. Lane w1051: the three reductions keep the
        # segment ids' own words (saved.p0), so a write of the ids tensor is the tape's to find; scatter_add's keys
        # are the forward's own, and the index they were made from is at saved.p9
        return k == (READS_KEPT_INDEX if tag == NN_SCATTER_ADD_TAG else READS_KEPT_IDS)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == NN_SCATTER_ADD_TAG:
            # saved: p0 the flat keys (P words); i0 P, i1 C (x's element count)
            var c = Args()
            c.p0 = upstream
            c.p1 = gradients[0]
            ex.launch[OP_COPY](c, saved.i1)
            var g = Args()
            g.p0 = upstream
            g.p1 = saved.p0
            g.p2 = gradients[1]
            g.i0 = 1
            ex.launch[OP_EMB_GATHER](g, saved.i0)
            return
        # the segment reductions: saved p0 the ids (N words), p1 run_begin (S + 1), p2 the max's argmax words;
        # i0 N, i1 S, i2 the width
        var a = Args()
        a.i0 = saved.i2
        if tag == NN_SEGMENT_SUM_TAG:
            a.p0 = upstream
            a.p1 = saved.p0
            a.p2 = gradients[0]
            ex.launch[OP_EMB_GATHER](a, saved.i0 * saved.i2)
        elif tag == NN_SEGMENT_MEAN_TAG:
            a.p0 = saved.p0
            a.p1 = saved.p1
            a.p2 = upstream
            a.p3 = gradients[0]
            ex.launch[OP_SCT_MEAN_VJP](a, saved.i0 * saved.i2)
        elif tag == NN_SEGMENT_MAX_TAG:
            a.p0 = saved.p0
            a.p1 = saved.p2
            a.p2 = upstream
            a.p3 = gradients[0]
            ex.launch[OP_SCT_MAX_VJP](a, saved.i0 * saved.i2)
        else:
            raise Error("nn_scatter rules: unknown tag")
