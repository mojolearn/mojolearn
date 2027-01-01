# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN piece of the native AlternatingLeastSquares owner
(bindings/als_native.mojo is UNPACK and PACK): the confidence scale, the
Philox factor draws, the one XD_ALS_FIT sweep call, the score row and the
top-N order of `_topn`, over the typed kit (bindings/decomp_kit_run.mojo).
Same x_decomp operations, same words, same order: the bits do not move.
No Python (lane entangled-decompkit, 2026-11-12)."""
from std.math import inf
from std.memory import unsafe_memcpy
from core.fit_loop_clock import FitLoop
from core.host_parallel import host_parallelize
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.moves import topn_desc
from x_decomp.decomp_kit_run import DKit, DK_ABS, DK_ADD, DK_SCALE, DK_SQ, DK_SQRT, DK_DIV
from x_decomp.descriptor_schema import XD_ALS_FIT, XD_TOPN_DESC, XD_GATHER


struct AlsFitWords(Copyable, Movable):
    """The fit's options, read once by UNPACK."""
    var unit: Bool          # alpha == 1.0: the confidence is the input itself
    var alpha: Float64
    var seed: Int           # masked to 32 bits
    var factors: Int
    var use_cg: Bool
    var cg_steps: Int
    var iterations: Int
    var loss: Bool
    var regularization: Float64

    def __init__(out self, unit: Bool, alpha: Float64, seed: Int, factors: Int, use_cg: Bool, cg_steps: Int,
                 iterations: Int, loss: Bool, regularization: Float64):
        self.unit = unit
        self.alpha = alpha
        self.seed = seed
        self.factors = factors
        self.use_cg = use_cg
        self.cg_steps = cg_steps
        self.iterations = iterations
        self.loss = loss
        self.regularization = regularization


def als_fit_run(mut kit: DKit, r: Int, words: AlsFitWords, mut losses: List[Float64],
                mut loop: FitLoop) raises -> Tuple[Int, Int]:
    """`AlternatingLeastSquares.fit` after admission: (user factors, item
    factors) as host matrices; `losses` holds the recorded losses (empty
    unless `words.loss`); `loop` the sweep loop's clock (`fit_loop_`)."""
    var n = kit.nrows(r)
    var m = kit.ncols(r)
    var c = r if words.unit else kit.ew(DK_SCALE, r, scalar=words.alpha)
    # The sweeps (and the losses) are ONE call on host copies of the
    # factors, written in place.
    var x = als_first_rows(kit, n, words.factors, words.seed, 80)
    var y = als_first_rows(kit, m, words.factors, words.seed, 81)
    var slots = max(words.iterations, 1)
    var store = List[Float64](length=slots, fill=0.0)
    # the confidences where they are on the device (scaled there, or lent), else their host words (lane w928)
    var c_id = kit.matrices[c].device if kit.resident else -1
    var params: List[Int] = [n, m, words.factors, words.iterations, Int(words.use_cg), words.cg_steps,
                             Int(words.loss), c_id]
    var reg: List[Float64] = [words.regularization]
    var loop_ns = List[Int](length=1, fill=0)
    var c_at = kit.at(c) if c_id < 0 else kit.at(x)  # (an address the device call does not read then)
    var addresses: List[Int] = [c_at, kit.at(x), kit.at(y), Int(store.unsafe_ptr()), Int(loop_ns.unsafe_ptr())]
    var count = kit.xd(XD_ALS_FIT, addresses, params, reg)
    loop = FitLoop(words.iterations, loop_ns[0], True)
    kit.wrote_host(x)
    kit.wrote_host(y)
    losses = List[Float64]()
    if words.loss:
        var recorded = max(min(count, slots), 0)
        losses = List[Float64](length=recorded, fill=0.0)
        if recorded > 0:
            unsafe_memcpy(dest=losses.unsafe_ptr(), src=store.unsafe_ptr(), count=recorded)
    _ = store^  # keep the loss store alive through the call above
    return (x, y)


def als_first_rows(mut kit: DKit, rows: Int, factors: Int, seed: Int, stream: Int) raises -> Int:
    """A table's first rows, 0.01 times the numbers from 0 to 1 of the seed's stream (80 the users, 81 the items), as a host matrix."""
    var draws = kit.rand(rows, factors, seed, stream, 0)
    var scaled = kit.ew(DK_SCALE, draws, scalar=0.01)
    return kit.copy_host(scaled)


struct AlsTop(Copyable, Movable):
    """`_topn`'s result for PACK: `count` entries; on the device route the
    ids (`ids`, a float32 matrix) and scores (`values`, a matrix); on the
    host route the int32 order store (`order`, an `istores` index) and the
    gathered scores (`values`)."""
    var count: Int
    var ids: Int
    var values: Int
    var order: Int

    def __init__(out self, count: Int, ids: Int, values: Int, order: Int):
        self.count = count
        self.ids = ids
        self.values = values
        self.order = order


def als_topn_run(mut kit: DKit, s: Int, count: Int, skip: Int) raises -> AlsTop:
    """`AlternatingLeastSquares._topn`: the N best entries of the score row
    by (-score, id), the skip row's nonzero entries left out (skip: a 1 x m
    host matrix, or -1)."""
    var m = kit.size(s)
    var n = max(min(count, m), 0)
    if n and kit.use(s):
        var order = kit.order_dev(s, 1, skip)
        var c = min(n, Int(kit.word(order[1])))
        if c == 0:
            return AlsTop(0, -1, -1, -1)
        var ids = kit.rows_of(order[0], 0, c)
        var row = kit.reshape(s, 1, m)
        var values = kit.take_cols_m(row, ids, c)
        kit.host(ids)
        return AlsTop(c, ids, values, -1)
    var order = kit.istore(n)
    var order_address = kit.iaddr(order)
    var skip_address = 0 if skip < 0 else kit.at(skip)
    var c = 0
    if n:
        var top: List[Int] = [kit.at(s), skip_address, order_address]
        c = kit.xd(XD_TOPN_DESC, top, [m, n], List[Float64]())
    var values = kit.zeros(max(c, 1), 1)
    if c:
        var moved: List[Int] = [kit.at(s), order_address, kit.at(values)]
        _ = kit.xd(XD_GATHER, moved, [c], List[Float64]())
    return AlsTop(c, -1, values, order)


def als_skip_with_filter(mut kit: DKit, skip: Int, filter_row: Int, items: Int) raises -> Int:
    """The skip row with implicit's `filter_items` folded in: `filter_row` is the address of a host 1 x items
    float32 row holding 1.0 at each filtered id (`als_filter_row`), or 0 for none. With a liked-items row too, an
    item is skipped when either says so: |liked| + filter is nonzero exactly then (two whole-row kit operations, once
    per query, on the query's device)."""
    if filter_row == 0:
        return skip
    var f = kit.borrow(filter_row, 1, items)
    if skip < 0:
        return f
    var liked = kit.ew(DK_ABS, skip)
    return kit.ew(DK_ADD, liked, f)


def als_recommend_run(mut kit: DKit, users: Int, items: Int, userid: Int, count: Int, r: Int,
                      skip_row: Int, filter_row: Int = 0) raises -> AlsTop:
    """`recommend` after admission: the user's score row against every item
    and its top N (`r` the admitted user_items matrix and `skip_row` its row
    to skip, or -1; `filter_row` the filter_items row, `als_skip_with_filter`)."""
    var u = kit.rows_of(users, userid, userid + 1)
    var s = kit.mm(u, items, tb=True)
    var skip = -1
    if r >= 0:
        skip = kit.rows_of(r, skip_row, skip_row + 1)
    skip = als_skip_with_filter(kit, skip, filter_row, kit.nrows(items))
    return als_topn_run(kit, s, count, skip)


def als_unit_run(mut kit: DKit, y: Int) raises -> Int:
    """The unit-normalised item factors (`similar_items`)."""
    var squares = kit.ew(DK_SQ, y)
    var sums = kit.rowsum(squares)
    var norms = kit.ew(DK_SQRT, sums)
    return kit.ew(DK_DIV, y, norms)


def als_similar_run(mut kit: DKit, unit: Int, itemid: Int, count: Int, filter_row: Int = 0) raises -> AlsTop:
    """`similar_items` over the unit-normalised factors (`filter_row`: the filter_items row, or 0)."""
    var row = kit.rows_of(unit, itemid, itemid + 1)
    var s = kit.mm(row, unit, tb=True)
    return als_topn_run(kit, s, count, als_skip_with_filter(kit, -1, filter_row, kit.nrows(unit)))


#: the device sort of `als_topn_rows_run` takes fewer than 2^24 scores at once (exact float ids, `dev_topn_rows_run`)
comptime ALS_TOPN_ROWS_CELLS = 16777215


def als_topn_rows_run(mut kit: DKit, s: Int, w: Int, skip: Int, skip_mode: Int, ids_at: Int, scores_at: Int) raises:
    """implicit's batch answer: the top `w` of EVERY row of the rows x m score matrix `s` by (-score, id), the skip
    entries left out (`skip_mode` 0 none, 1 `skip` rows x m, 2 `skip` one 1 x m row for every row), written row by
    row into the caller's rows x w int32 ids (`ids_at`) and float32 scores (`scores_at`); a row with fewer than w
    entries left ends in id -1, score -inf. On the device every row is ordered by one sort of the whole matrix
    (`DKit.topn_rows_dev`; a matrix past 2^24 scores in blocks of whole rows, a driver loop over the blocks); the
    host column orders each row by the host's `topn_desc` (the same order and words)."""
    var rows = kit.nrows(s)
    var m = kit.ncols(s)
    if rows < 1 or w < 1:
        return
    var ids_out = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ids_at)
    var scores_out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=scores_at)
    var neg_inf = -inf[DType.float32]()
    if kit.use(s):
        var block = max(ALS_TOPN_ROWS_CELLS // m, 1)
        var r0 = 0
        while r0 < rows:  # driver-loop: over blocks of whole rows (one block below 2^24 scores)
            var r1 = min(rows, r0 + block)
            var sb = s if r0 == 0 and r1 == rows else kit.rows_of(s, r0, r1)
            var kb = skip
            if skip_mode == 1 and not (r0 == 0 and r1 == rows):
                kb = kit.rows_of(skip, r0, r1)
            var got = kit.topn_rows_dev(sb, kb, skip_mode, w)
            var ids = got[0]
            var vals = got[1]
            kit.host(ids)
            kit.host(vals)
            var n = (r1 - r0) * w
            var ip = kit.ptr(ids)
            for k in range(n):  # native output marshaling: one exact cast per id (-1.0 past a row's entries)
                ids_out[unsafe_offset=r0 * w + k] = ip[unsafe_offset=k].cast[DType.int32]()
            unsafe_memcpy(dest=scores_out.unsafe_offset(r0 * w), src=kit.ptr(vals), count=n)
            r0 = r1
        return
    # the host column: each row's `topn_desc` (the single query's order and words) and its scores, one task a row across
    # the host's cores: a row reads its own scores and writes its own w answers
    var s_at = kit.at(s)
    var skip_at = 0 if skip_mode == 0 else kit.at(skip)
    var refused = List[Int32](length=rows, fill=Int32(0))
    var bad = refused.unsafe_ptr()

    def task(r: Int) {imm s_at, imm skip_at, imm skip_mode, imm m, imm w, imm ids_out, imm scores_out, imm neg_inf, imm bad, imm ids_at}:
        var row_skip = 0
        if skip_mode == 1:
            row_skip = skip_at + 4 * r * m
        elif skip_mode == 2:
            row_skip = skip_at
        var row_at = s_at + 4 * r * m
        var c = 0
        try:
            var row_scores = F32Ptr(unsafe_from_address=row_at)
            var row_skips = F32Ptr(unsafe_from_address=row_skip if row_skip != 0 else row_at)
            c = topn_desc(row_scores, m, row_skips, row_skip != 0, w, I32Ptr(unsafe_from_address=ids_at + 4 * r * w))
        except:
            bad.unsafe_store(r, Int32(1))
        var row = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=row_at)
        for j in range(w):  # small-loop(one row's w answers)
            if j < c:
                scores_out[unsafe_offset=r * w + j] = row[unsafe_offset=Int(ids_out[unsafe_offset=r * w + j])]
            else:
                ids_out[unsafe_offset=r * w + j] = Int32(-1)
                scores_out[unsafe_offset=r * w + j] = neg_inf

    host_parallelize(task, rows, rows * (64 * m + 8 * w))  # a row: a sort of its m scores
    for r in range(rows):  # small-loop(the requested ids: one flag each)
        if refused[r] != 0:
            raise Error("RuntimeError: the scores of requested id " + String(r) + " could not be ordered")


def als_recommend_rows_run(mut kit: DKit, users: Int, items: Int, userids: List[Int], w: Int, r: Int,
                           skip_rows: List[Int], filter_row: Int, ids_at: Int, scores_at: Int) raises:
    """`recommend` for an array of user ids (implicit's batch form): the requested users' factor rows gathered once,
    one score matrix against every item (one product), the liked rows of `r` (`skip_rows[i]` the user_items row of
    user i, `r` -1: none) and the filter_items row folded into one skip, then `als_topn_rows_run`."""
    var k = len(userids)
    var idx = kit.zeros(k, 1)
    var ip = kit.ptr(idx)
    for i in range(k):  # the request's ids as exact floats (admission of the caller's ids, not data)
        ip[unsafe_offset=i] = Float32(userids[i])
    var u = kit.take_rows(users, idx)
    var s = kit.mm(u, items, tb=True)
    var n_items = kit.nrows(items)
    var skip = -1
    var mode = 0
    if r >= 0:
        var ridx = kit.zeros(k, 1)
        var rp = kit.ptr(ridx)
        for i in range(k):  # the user_items row of each requested user
            rp[unsafe_offset=i] = Float32(skip_rows[i])
        skip = kit.take_rows(r, ridx)
        mode = 1
        if filter_row != 0:
            # |liked| + filter (`als_skip_with_filter`'s rule), the filter row broadcast over the rows
            var f = kit.borrow(filter_row, 1, n_items)
            var liked = kit.ew(DK_ABS, skip)
            skip = kit.ew(DK_ADD, liked, f)
    elif filter_row != 0:
        skip = kit.borrow(filter_row, 1, n_items)
        mode = 2
    als_topn_rows_run(kit, s, w, skip, mode, ids_at, scores_at)


def als_similar_rows_run(mut kit: DKit, unit: Int, itemids: List[Int], w: Int, filter_row: Int, ids_at: Int,
                         scores_at: Int) raises:
    """`similar_items` for an array of item ids: their unit rows gathered once, one cosine matrix against every
    item, the filter_items row for every row, then `als_topn_rows_run`."""
    var k = len(itemids)
    var idx = kit.zeros(k, 1)
    var ip = kit.ptr(idx)
    for i in range(k):  # the request's ids as exact floats
        ip[unsafe_offset=i] = Float32(itemids[i])
    var rows = kit.take_rows(unit, idx)
    var s = kit.mm(rows, unit, tb=True)
    var n_items = kit.nrows(unit)
    var skip = -1
    var mode = 0
    if filter_row != 0:
        skip = kit.borrow(filter_row, 1, n_items)
        mode = 2
    als_topn_rows_run(kit, s, w, skip, mode, ids_at, scores_at)


def als_filter_row(ids_at: Int, n: Int, items: Int, method: String, name: String, what: String) raises -> List[Float32]:
    """implicit's `filter_items` (or filter_users: `name`, and `what` its ids are of) as a skip row: 1.0 at each listed id of the `items` fitted items, 0.0 elsewhere
    (`ids_at`: the address of the caller's `n` float64 ids, read in place). An id that is not a whole number in
    [0, items) is refused as an IndexError naming it and the valid range. Once per query, over the caller's ids."""
    var mask = List[Float32](length=items, fill=Float32(0))
    var ids = Pointer[Float64, MutUntrackedOrigin](unsafe_from_address=ids_at)
    for k in range(n):  # small-loop(the caller's filter ids, once per query)
        var v = ids[unsafe_offset=k]
        var id = Int(v) if v == v and v > -9.2e18 and v < 9.2e18 else -1
        if Float64(id) != v or id < 0 or id >= items:
            var valid = String("there are none") if items < 1 else "valid ids are 0 to " + String(items - 1)
            var shown = String(id) if Float64(id) == v else String(v)
            raise Error("IndexError: " + method + ": " + name + " id " + shown + " is out of range for the "
                + String(items) + " " + what + " of the fit; " + valid)
        mask[id] = Float32(1)
    return mask^


# ---------------------------------------------------------------- RUN decisions (lane typed-core-L3, 2026-12-04)
# Moved out of the door (bindings/als_native_door.mojo UNPACK) so every decision of the fit and the queries reads
# typed words in one place (docs/plans/TYPED_CORE.md section 1). Each is the door's expression, unchanged.


# The unit-confidence verdict stays in the door: it is Python's `alpha == 1.0` on the caller's object, and float(alpha)
# is read only off the unit path (tc-audit-L3, 2026-12-04).


@always_inline
def als_count_refused(count: Int) -> Bool:
    """`N < 0` is refused (the door words the refusal with the caller's own value)."""
    return count < 0


def als_id_check(method: String, name: String, index: Int, rows: Int, what: String) raises:
    """The id of a query (recommend's userid over the fitted users, similar_items' itemid over the fitted items):
    an id with no factor row is refused as an IndexError that names the id and the valid range."""
    if index >= 0 and index < rows:
        return
    var valid = String("there are none") if rows < 1 else "valid ids are 0 to " + String(rows - 1)
    raise Error("IndexError: " + method + ": " + name + " " + String(index) + " is out of range for the "
        + String(rows) + " " + what + " of the fit; " + valid)


def als_row_check(kit: DKit, a: Int, index: Int, method: String, name: String, what: String) raises:
    """`_M.rows(i, i + 1)`, whose store must hold one row: `als_id_check` over the store's rows."""
    als_id_check(method, name, index, kit.nrows(a), what)


def als_recommend_skip_row(kit: DKit, r: Int, items: Int, userid: Int) raises -> Int:
    """The row of user_items whose liked items recommend leaves out: row 0 of a one-row matrix, else the user's row;
    refused when user_items does not span the items or has no such row."""
    var rows = kit.nrows(r)
    var cols = kit.ncols(r)
    var width = kit.nrows(items)
    if cols != width or not (rows == 1 or (0 <= userid and userid < rows)):
        raise Error("recommend: user_items of shape (" + String(rows) + ", " + String(cols) + ") has no row "
                    + String(userid) + " over the " + String(width) + " items")
    return 0 if rows == 1 else userid
