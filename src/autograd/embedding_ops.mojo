# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE EMBEDDING TAPE OP (lane ag-embedding-op, 2026-10-19; TAPE_EVERYWHERE
# path 4): the element bodies and the Exec drivers of Tape.embedding, a
# row gather whose vector-Jacobian product is the run-sorted scatter-add of
# the embedding profile (embedding/IDENTICAL_EMBEDDING_CONTRACT.md 5.1).
# Shared by HostExec and DeviceExec through sequence/dispatch.mojo, so the
# host column and every GPU run the same bodies.
#
# Words. Forward: Y[t, j] = ftz(ftz(W[ids[t], j])) (emb_gather_kernel's
# store). Backward, per (v, j) cell: acc = +0.0 (or, when the gradient
# already holds a value, that value: the contract's 7.4 carry), then for
# every position t with ids[t] == v in ASCENDING t, acc = ftz(ftz(acc) +
# ftz(dY[t, j])), stored ftz(acc); a row no position names keeps +0.0 (or
# its carried word, untouched); the padding row stores +0.0. These are
# emb_backward_kernel's words (and emb_backward_oracle's at every touched
# cell), so a tape backward gives Embedding.backward's bits on every
# vendor: same inputs, same chain per word, any thread order.
#
# Runs. Both plans produce, for each row v, its positions in ascending t at
# perm[run_begin[v] .. run_begin[v + 1]):
#   scan (OP_EMB_SCAN_BEGIN, OP_EMB_SCAN_PERM): one element per row walks
#     the ids once each (2 V T id reads), as emb_counts_kernel and
#     emb_perm_kernel do; run_begin[v] is the count of non-padding ids
#     below v (the exclusive prefix of the counts, exact in integers).
#   sort (OP_EMB_SORT_PACK, OP_EMB_SORT_STAGE, OP_EMB_SORT_BEGIN): the
#     (id, position) pairs, unique by position, sorted by a bitonic network
#     over the padded power of two (padding and padding_idx positions take
#     the key V and sort last), then one lower-bound search per row.
# The pick moves no bit (the fold reads the same positions in the same
# order); AG_EMB_PLAN_AUTO takes sort from V * T >= EMB_AUTO_SORT_MIN_CELLS
# (the cost rule of embedding/checks/embedding_identical.mojo, the same
# define and default: scan reads 2 V T ids, sort ~T log2(T)^2 / 4
# exchanges; a work-size rule, not a shape).
#
# Ids are int32 row numbers held as their bit patterns in 4-byte executor
# words (Tape.ids), read with bitcast and never through ld (ftz would zero
# a small id's subnormal pattern). The sort moves them in the integer
# domain. Refusal: Tape.embedding checks every id against the table's rows
# on the executor before the gather (OP_EMB_IDS_CHECK, a blocked first-bad
# search, levels of EMB_CHECK_BLOCK, then one two-word read-back), as
# emb_refuse_device_ids does by reading the ids back to the host.
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from checks.numerics import ftz
from sequence.ops import OP_FILL  # lane w995: the renormalization's marks are cleared by a launch
from checks.numerics import identical_div, identical_mul, identical_mul_add, identical_pow, identical_sqrt
from embedding.checks.embedding_oracle import EMB_MAX_POSITIONS

# Codes OP_EMB_FIRST..OP_EMB_LAST are this family (the 2700 range of the
# tape-everywhere plan); sequence/dispatch.mojo routes and fences them.
comptime OP_EMB_GATHER = 2700
comptime OP_EMB_IDS_CHECK = 2701
comptime OP_EMB_IDS_VALUE = 2702
comptime OP_EMB_SCAN_BEGIN = 2703
comptime OP_EMB_SCAN_PERM = 2704
comptime OP_EMB_SORT_PACK = 2705
comptime OP_EMB_SORT_STAGE = 2706
comptime OP_EMB_SORT_BEGIN = 2707
comptime OP_EMB_FOLD = 2708
comptime OP_EMB_FIRST = OP_EMB_GATHER
# OP_EMB_GATHER of a table of int32 words (Session.index_select, take and index of an ids tensor): the words as they
# are. Launched instead of OP_EMB_GATHER, chosen once per call.
comptime OP_EMB_GATHER_WORDS = 2709
# lane w995 (2026-12-28): torch.nn.Embedding's max_norm / norm_type and scale_grad_by_freq.
#   OP_EMB_FOLD_FREQ      OP_EMB_FOLD with every term divided by its row's count in the batch (scale_grad_by_freq)
#   OP_EMB_RENORM_MARK    one thread a position: it claims the row its id names (max_norm)
#   OP_EMB_RENORM_*       one thread a position: the claimed row whose norm_type-norm exceeds max_norm is scaled in
#                         place (torch.embedding_renorm_); one code a norm, the formula chosen when it is compiled
comptime OP_EMB_FOLD_FREQ = 2710
comptime OP_EMB_RENORM_MARK = 2711
comptime OP_EMB_RENORM_L2 = 2712
comptime OP_EMB_RENORM_L1 = 2713
comptime OP_EMB_RENORM_MAX = 2714
comptime OP_EMB_RENORM_MIN = 2715
comptime OP_EMB_RENORM_COUNT = 2716
comptime OP_EMB_RENORM_P = 2717
comptime OP_EMB_LAST = OP_EMB_RENORM_P

#: torch.embedding_renorm_'s guard: scale = max_norm / (norm + 1e-7); the float32 nearest to 1e-7, by its bits
comptime EMB_RENORM_EPS_BITS: UInt32 = 0x33D6BF95

# Tape node kind of an embedding: below CUSTOM (40, autograd/ops.mojo) and
# apart from the kinds there (0..31) and DROPOUT (35).
comptime EMBEDDING = 36

# Run plans; the codes are autograd/kernels/embedding_sort.mojo's PLAN_SCAN
# and PLAN_SORT and embedding_identical.mojo's PLAN_AUTO.
comptime AG_EMB_PLAN_SCAN = 0
comptime AG_EMB_PLAN_SORT = 1
comptime AG_EMB_PLAN_AUTO = 2
# TOMBSTONE: MOJOLEARN_EMB_AUTO_SORT_MIN_CELLS (unmeasured override knob) deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at 2da7f516d6.
# Restore: git apply experiments/removed/MOJOLEARN_EMB_AUTO_SORT_MIN_CELLS.patch; record in docs/TOMBSTONES.md.
comptime EMB_AUTO_SORT_MIN_CELLS = 1 << 26

# Ids a first-bad search element walks: a fixed block, so the levels are a
# function of the id count alone (256: one level covers 256 ids, two cover
# 65,536, three 16.7 M, each element a short contiguous walk).
comptime EMB_CHECK_BLOCK = 256

# Every launch count and Args integer stays inside the device executor's
# Int32 range (sequence/exec_device.mojo _args_i32_out).
comptime _I32_MAX = 2147483647


# ---------------------------------------------------------------- words
@always_inline
def _ld_i(p: FP, i: Int) -> Int:
    """The int32 held as bits in word i of p."""
    return Int(bitcast[DType.int32](p.unsafe_load(i)))


@always_inline
def _st_i(p: FP, i: Int, v: Int):
    """Word i of p holds int32 v as its bit pattern."""
    p.unsafe_store(i, bitcast[DType.float32](Int32(v)))


# ---------------------------------------------------------------- bodies
@always_inline
def op_emb_gather[words: Bool = False](t: Int, a: Args):
    """Y[pos, j] = ftz(ftz(W[ids[pos], j])). p0 W (V, d), p1 ids (T
    words), p2 Y (T, d); i0 d. Thread t = output cell t. `words`: W holds
    int32 words and Y takes them unchanged (ftz would zero every integer
    below 2^23, whose word is a subnormal float32 pattern)."""
    var width = a.i0
    var pos = t // width
    var j = t - pos * width
    var v = _ld_i(a.p1, pos)
    var w = a.p0.unsafe_load(v * width + j)
    comptime if words:
        a.p2.unsafe_store(t, w)
    else:
        a.p2.unsafe_store(t, ftz(ftz(w)))


@always_inline
def op_emb_ids_check(t: Int, a: Args):
    """One level of the first-bad search. p0 the source words, p1 the
    destination; i0 the source word count, i1 V, i2 the level. Element t
    walks source words [t B, min((t + 1) B, i0)) in order (B =
    EMB_CHECK_BLOCK) and stores the first hit, or -1: at level 0 the first
    position whose id is outside [0, V); at a later level the first
    non-negative word (blocks are in position order, so it is the least
    bad position)."""
    var lo = t * EMB_CHECK_BLOCK
    var hi = min(lo + EMB_CHECK_BLOCK, a.i0)
    var first = -1
    for i in range(lo, hi):
        var w = _ld_i(a.p0, i)
        if a.i2 == 0:
            if w < 0 or w >= a.i1:
                first = i
                break
        elif w >= 0:
            first = w
            break
    _st_i(a.p1, t, first)


@always_inline
def op_emb_ids_value(t: Int, a: Args):
    """p0 ids, p1 the search result: p1[1] = ids[p1[0]] when p1[0] >= 0,
    else 0. One element: the refused id's value for the message."""
    var at = _ld_i(a.p1, 0)
    var v = 0
    if at >= 0:
        v = _ld_i(a.p0, at)
    _st_i(a.p1, 1, v)


@always_inline
def op_emb_scan_begin(t: Int, a: Args):
    """run_begin[v] = the number of positions whose id is below v and is
    not padding_idx, for v = t in [0, V]. p0 ids, p1 run_begin; i0 T, i1
    padding_idx (-1 none). Exact integer counts: the exclusive prefix of
    the per-row counts, in any thread order."""
    var c = 0
    for i in range(a.i0):
        var w = _ld_i(a.p0, i)
        if w < t and w != a.i1:
            c += 1
    _st_i(a.p1, t, c)


@always_inline
def op_emb_scan_perm(t: Int, a: Args):
    """Row v = t's positions in ascending order at perm[run_begin[v] ..].
    p0 ids, p1 run_begin, p2 perm; i0 T, i1 padding_idx. Each row owns its
    region and appends in position order (emb_perm_kernel's walk)."""
    if t == a.i1:
        return
    var w = _ld_i(a.p1, t)
    var hi = _ld_i(a.p1, t + 1)
    if w >= hi:
        return
    for i in range(a.i0):
        if _ld_i(a.p0, i) == t:
            _st_i(a.p2, w, i)
            w += 1


@always_inline
def op_emb_sort_pack(t: Int, a: Args):
    """Sort input, element t of the padded length P: key = ids[t] (V for a
    padding_idx position or t >= T), value = t. p0 ids, p1 keys, p2
    values; i0 T, i1 padding_idx, i2 V."""
    var key = a.i2
    if t < a.i0:
        var w = _ld_i(a.p0, t)
        if w != a.i1:
            key = w
    _st_i(a.p1, t, key)
    _st_i(a.p2, t, t)


@always_inline
def op_emb_sort_stage(t: Int, a: Args):
    """One compare-exchange stage of the bitonic network over (key, value)
    pairs, ordered by key then value (unique: the values are positions).
    p0 keys, p1 values; i0 the merge size k, i1 the partner distance j.
    Element t owns the pair (i, i + j), i = 2 j (t // j) + t % j,
    ascending when i & k == 0; the pairs of a stage are disjoint."""
    emb_sort_exchange(a.p0, a.p1, t, a.i0, a.i1)


@always_inline
def emb_sort_exchange(keys: FP, values: FP, t: Int, k: Int, j: Int):
    """The bitonic network's compare-exchange t of the stage (merge size k,
    partner distance j) over int32 (key, value) words: op_emb_sort_stage's
    body, also the generation sampler's sort (transformer/
    generation_sampling_f32.mojo). Several aligned lines of a power-of-two
    length L sort at once: line n ends ascending when n is even, descending
    when n is odd (the last merge's direction bit is n & 1)."""
    var i = 2 * j * (t // j) + t % j
    var l = i + j
    var ka = _ld_i(keys, i)
    var va = _ld_i(values, i)
    var kb = _ld_i(keys, l)
    var vb = _ld_i(values, l)
    var a_after = ka > kb or (ka == kb and va > vb)
    var swap = a_after if (i & k) == 0 else not a_after
    if swap:
        _st_i(keys, i, kb)
        _st_i(values, i, vb)
        _st_i(keys, l, ka)
        _st_i(values, l, va)


@always_inline
def op_emb_sort_begin(t: Int, a: Args):
    """run_begin[v] = the first sorted slot whose key is >= v, for v = t in
    [0, V]. p0 the sorted keys, p1 run_begin; i0 P."""
    var lo = 0
    var hi = a.i0
    while lo < hi:
        var mid = (lo + hi) // 2
        if _ld_i(a.p0, mid) < t:
            lo = mid + 1
        else:
            hi = mid
    _st_i(a.p1, t, lo)


@always_inline
def op_emb_fold[FREQ: Bool = False](t: Int, a: Args):
    """THE CONTRACT'S FOLD (emb_backward_kernel's words, the seed and the
    padding row in the same body). p0 dY (T, d), p1 perm, p2 run_begin
    (V + 1), p3 dW (V, d); i0 d, i1 padding_idx (-1 none), i2 1 when dW
    holds a carried gradient. Thread t = cell (v, j). FREQ (lane w995,
    OP_EMB_FOLD_FREQ: torch's scale_grad_by_freq=True): every term is
    dY[pos, j] / c, c the row's count in the batch (the length of its run,
    padding_idx positions in no run, as torch counts after dropping them):
    one true division a term, the same chain. The default instance is the
    body it was (a compile-time branch)."""
    var width = a.i0
    var v = t // width
    var j = t - v * width
    if v == a.i1:
        a.p3.unsafe_store(t, Float32(0.0))
        return
    var lo = _ld_i(a.p2, v)
    var hi = _ld_i(a.p2, v + 1)
    if lo >= hi:
        if a.i2 == 0:
            a.p3.unsafe_store(t, Float32(0.0))
        return
    comptime if FREQ:
        var count = Float32(hi - lo)
        var scaled = Float32(0.0)
        if a.i2 != 0:
            scaled = a.p3.unsafe_load(t)
        for r in range(lo, hi):
            var at = _ld_i(a.p1, r)
            scaled = ftz(ftz(scaled) + ftz(identical_div(ftz(a.p0.unsafe_load(at * width + j)), count)))
        a.p3.unsafe_store(t, ftz(scaled))
        return
    var acc = Float32(0.0)
    if a.i2 != 0:
        acc = a.p3.unsafe_load(t)
    for r in range(lo, hi):
        var pos = _ld_i(a.p1, r)
        acc = ftz(ftz(acc) + ftz(a.p0.unsafe_load(pos * width + j)))
    a.p3.unsafe_store(t, ftz(acc))


@always_inline
def op_emb_renorm_mark(t: Int, a: Args):
    """Position t claims the row its id names. p0 ids, p1 the claims (V words, any contents before, and at word i0 the
    changed word, cleared here). A row named by several positions keeps one of their indices, whichever is written
    last: `op_emb_renorm` then scales the row in exactly one thread, and which one it is moves no bit."""
    _st_i(a.p1, _ld_i(a.p0, t), t)
    if t == 0:
        a.p1.unsafe_store(a.i0, Float32(0.0))


@always_inline
def op_emb_renorm[KIND: Int](t: Int, a: Args):
    """torch.embedding_renorm_ of the row position t names (lane w995: nn.Embedding's max_norm and norm_type), in the
    one thread whose index the row's claim holds: a row the batch names twice is scaled once, as PyTorch skips an id
    it has met. p0 W (V, d), in place; p1 the claims (V words) and, at word V, the changed word (set to 1.0 when a
    row is scaled: the same word from every writer); p2 the ids; i0 d, i1 V; f0 max_norm, f1 norm_type (read by
    OP_EMB_RENORM_P only). The row's norm, over its d words in ascending order from +0.0, each word flushed:
      L2     sqrt(sum x^2), one fused multiply-add a term     (norm_type 2, torch's default)
      L1     sum |x|                                           (1)
      MAX    max |x|                                           (inf)
      MIN    min |x|                                           (-inf)
      COUNT  the number of nonzero words                      (0)
      P      (sum |x|^p)^(1/p), the identical power            (any other p; a zero word under p < 0 makes it 0)
    A norm above max_norm (a NaN norm is not) scales every word by max_norm / (norm + 1e-7): one division a row,
    one product a word. The norm is a compile-time KIND, one kernel a formula (a kernel never picks among float
    formulas by a run-time code). Rows are independent: any thread order gives the same words."""
    var row = _ld_i(a.p2, t)
    if _ld_i(a.p1, row) != t:
        return
    var width = a.i0
    var base = row * width
    var norm = Float32(0.0)
    comptime if KIND == OP_EMB_RENORM_L2:
        for j in range(width):
            var x = ftz(a.p0.unsafe_load(base + j))
            norm = ftz(identical_mul_add(x, x, norm))
        norm = ftz(identical_sqrt(norm))
    elif KIND == OP_EMB_RENORM_L1:
        for j in range(width):
            norm = ftz(norm + abs(ftz(a.p0.unsafe_load(base + j))))
    elif KIND == OP_EMB_RENORM_MAX:
        for j in range(width):
            var ax = abs(ftz(a.p0.unsafe_load(base + j)))
            if ax > norm or ax != ax:
                norm = ax
    elif KIND == OP_EMB_RENORM_MIN:
        norm = abs(ftz(a.p0.unsafe_load(base)))
        for j in range(1, width):
            var ax = abs(ftz(a.p0.unsafe_load(base + j)))
            if ax < norm or ax != ax:
                norm = ax
    elif KIND == OP_EMB_RENORM_COUNT:
        for j in range(width):
            if ftz(a.p0.unsafe_load(base + j)) != Float32(0.0):
                norm = norm + Float32(1.0)
    else:
        var p = a.f1
        var zero_word = False
        for j in range(width):
            var ax = abs(ftz(a.p0.unsafe_load(base + j)))
            if ax == Float32(0.0):
                zero_word = True
            else:
                norm = ftz(norm + ftz(identical_pow(ax, p)))
        if zero_word and p < Float32(0.0):
            norm = Float32(0.0)
        elif norm != Float32(0.0):
            norm = ftz(identical_pow(norm, ftz(identical_div(Float32(1.0), p))))
    if norm > a.f0:
        var scale = ftz(identical_div(a.f0, ftz(norm + bitcast[DType.float32](EMB_RENORM_EPS_BITS))))
        for j in range(width):
            a.p0.unsafe_store(base + j, ftz(identical_mul(ftz(a.p0.unsafe_load(base + j)), scale)))
        a.p1.unsafe_store(a.i1, Float32(1.0))


@always_inline
def apply_embedding[OP: Int](t: Int, a: Args):
    comptime if OP == OP_EMB_GATHER:
        op_emb_gather(t, a)
    elif OP == OP_EMB_IDS_CHECK:
        op_emb_ids_check(t, a)
    elif OP == OP_EMB_IDS_VALUE:
        op_emb_ids_value(t, a)
    elif OP == OP_EMB_SCAN_BEGIN:
        op_emb_scan_begin(t, a)
    elif OP == OP_EMB_SCAN_PERM:
        op_emb_scan_perm(t, a)
    elif OP == OP_EMB_SORT_PACK:
        op_emb_sort_pack(t, a)
    elif OP == OP_EMB_SORT_STAGE:
        op_emb_sort_stage(t, a)
    elif OP == OP_EMB_SORT_BEGIN:
        op_emb_sort_begin(t, a)
    elif OP == OP_EMB_FOLD_FREQ:
        op_emb_fold[True](t, a)
    elif OP == OP_EMB_RENORM_MARK:
        op_emb_renorm_mark(t, a)
    elif OP >= OP_EMB_RENORM_L2 and OP <= OP_EMB_RENORM_P:
        op_emb_renorm[OP](t, a)
    elif OP == OP_EMB_FOLD:
        op_emb_fold(t, a)
    elif OP == OP_EMB_GATHER_WORDS:
        op_emb_gather[True](t, a)


# ---------------------------------------------------------------- drivers
def embedding_refuse_shape(n_positions: Int, vocab: Int, width: Int, padding_idx: Int) raises:
    """The embedding op's shape refusals (Tape.embedding and every direct
    caller of the drivers below)."""
    if n_positions < 1 or n_positions > EMB_MAX_POSITIONS:
        raise Error("embedding: the id count must be in [1, " + String(EMB_MAX_POSITIONS) + "]")
    if vocab < 1 or width < 1:
        raise Error("embedding: the table must have at least one row and one column")
    if vocab > _I32_MAX // width or n_positions > _I32_MAX // width:
        raise Error("embedding: the table and the output must each hold fewer than 2^31 values")
    if padding_idx < -1 or padding_idx >= vocab:
        raise Error("embedding: padding_idx must be -1 (none) or a row of the table")


def embedding_check_words(n_positions: Int) -> Int:
    """Words of each of the two buffers embedding_refuse_ids takes."""
    return max(2, (n_positions + EMB_CHECK_BLOCK - 1) // EMB_CHECK_BLOCK)


def embedding_first_bad[E: Exec](
    mut ex: E, ids: FP, n_positions: Int, vocab: Int, scratch_a: FP, scratch_b: FP, values: FP,
) raises -> Tuple[Int, Int]:
    """(position, word) of the first of `ids`' n int32 words outside [0, vocab), or (-1, 0) when there is none;
    `word` is the int32 bit pattern of values[position] (`values` = `ids` gives the refused id itself; another
    buffer of n words gives the word a caller's flags were computed from). The blocked search runs on the
    executor; each scratch buffer holds embedding_check_words(n) words of `ex`. One two-word read-back (a wait)."""
    var a = Args()
    a.p0 = ids
    a.p1 = scratch_a
    a.i0 = n_positions
    a.i1 = vocab
    a.i2 = 0
    var count = (n_positions + EMB_CHECK_BLOCK - 1) // EMB_CHECK_BLOCK
    ex.launch[OP_EMB_IDS_CHECK](a, count)
    var result = scratch_a
    var other = scratch_b
    var level = 1
    while count > 1:  # driver-loop: over first-bad search levels
        var s = Args()
        s.p0 = result
        s.p1 = other
        s.i0 = count
        s.i1 = vocab
        s.i2 = level
        count = (count + EMB_CHECK_BLOCK - 1) // EMB_CHECK_BLOCK
        ex.launch[OP_EMB_IDS_CHECK](s, count)
        var was = result
        result = other
        other = was
        level += 1
    var v = Args()
    v.p0 = values
    v.p1 = result
    ex.launch[OP_EMB_IDS_VALUE](v, 1)
    var out = List[Float32](length=2, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(out.unsafe_ptr())), result, 2)
    return (Int(bitcast[DType.int32](out[0])), Int(bitcast[DType.int32](out[1])))


def embedding_refuse_ids[E: Exec](
    mut ex: E, ids: FP, n_positions: Int, vocab: Int, scratch_a: FP, scratch_b: FP,
) raises:
    """Refuse an id outside [0, vocab), by position and value, before any
    gather reads it. Each scratch buffer holds embedding_check_words(n)
    words of `ex`. One two-word read-back (a wait)."""
    var found = embedding_first_bad(ex, ids, n_positions, vocab, scratch_a, scratch_b, ids)
    if found[0] >= 0:
        raise Error(
            "embedding: id " + String(found[1]) + " at position " + String(found[0])
            + " is outside [0, " + String(vocab) + ")"
        )


def embedding_forward_into[E: Exec](
    mut ex: E, table: FP, ids: FP, output: FP, n_positions: Int, width: Int, words: Bool = False,
) raises:
    """output (n_positions, width) = table[ids] (ids refused by the caller); `words`: the table holds int32 words."""
    var a = Args()
    a.p0 = table
    a.p1 = ids
    a.p2 = output
    a.i0 = width
    if words:
        ex.launch[OP_EMB_GATHER_WORDS](a, n_positions * width)
    else:
        ex.launch[OP_EMB_GATHER](a, n_positions * width)


def embedding_plan(plan: Int, vocab: Int, n_positions: Int) raises -> Int:
    """AG_EMB_PLAN_AUTO resolved by work (sort from V * T >=
    EMB_AUTO_SORT_MIN_CELLS); an explicit scan or sort unchanged."""
    if plan == AG_EMB_PLAN_SCAN or plan == AG_EMB_PLAN_SORT:
        return plan
    if plan != AG_EMB_PLAN_AUTO:
        raise Error("embedding: plan must be 0 (scan), 1 (sort) or 2 (auto)")
    if vocab * n_positions >= EMB_AUTO_SORT_MIN_CELLS:
        return AG_EMB_PLAN_SORT
    return AG_EMB_PLAN_SCAN


def embedding_sort_length(n_positions: Int) -> Int:
    """The sort's padded length: the least power of two >= n (at least 2)."""
    var p = 2
    while p < n_positions:  # driver-loop: over powers of two (at most 30)
        p *= 2
    return p


def embedding_perm_words(plan: Int, n_positions: Int) -> Int:
    """Words of the perm buffer (and, for the sort, of the keys buffer)."""
    if plan == AG_EMB_PLAN_SORT:
        return embedding_sort_length(n_positions)
    return n_positions


def embedding_backward_into[E: Exec](
    mut ex: E, ids: FP, dy: FP, dw: FP, n_positions: Int, vocab: Int, width: Int,
    padding_idx: Int, carry: Bool, plan: Int, run_begin: FP, perm: FP, keys: FP, freq: Bool = False,
) raises:
    """dw (vocab, width) = the run-sorted scatter-add of dy (n_positions,
    width) over ids, the profile's words: continued from dw's own values
    when `carry`, else from +0.0; the padding row +0.0. `plan` is resolved
    (embedding_plan). Scratch: run_begin vocab + 1 words, perm
    embedding_perm_words(plan, n) words, keys the same for the sort (unused
    by the scan). The ids are refused by the caller. `freq` (lane w995:
    scale_grad_by_freq=True): every term divided by its row's count in the
    batch (OP_EMB_FOLD_FREQ, the same launch count; one compare a call)."""
    embedding_runs_into(ex, ids, n_positions, vocab, padding_idx, plan, run_begin, perm, keys)
    if freq:
        var s = Args()
        s.p0 = dy
        s.p1 = perm
        s.p2 = run_begin
        s.p3 = dw
        s.i0 = width
        s.i1 = padding_idx
        s.i2 = 1 if carry else 0
        ex.launch[OP_EMB_FOLD_FREQ](s, vocab * width)
        return
    var f = Args()
    f.p0 = dy
    f.p1 = perm
    f.p2 = run_begin
    f.p3 = dw
    f.i0 = width
    f.i1 = padding_idx
    f.i2 = 1 if carry else 0
    ex.launch[OP_EMB_FOLD](f, vocab * width)


def embedding_renorm_kind(norm_type: Float32) -> Int:
    """The renorm launch of a norm_type (torch.norm's p): 2, 1, inf, -inf and 0 have their own kernels, every other
    number the power form. A NaN is refused by the caller."""
    if norm_type == Float32(2.0):
        return OP_EMB_RENORM_L2
    if norm_type == Float32(1.0):
        return OP_EMB_RENORM_L1
    if norm_type == Float32(0.0):
        return OP_EMB_RENORM_COUNT
    if norm_type - norm_type != Float32(0.0):  # an infinity (the caller refused a NaN)
        return OP_EMB_RENORM_MAX if norm_type > Float32(0.0) else OP_EMB_RENORM_MIN
    return OP_EMB_RENORM_P


def embedding_renorm_into[E: Exec](
    mut ex: E, table: FP, ids: FP, n_positions: Int, vocab: Int, width: Int, max_norm: Float32, norm_type: Float32,
    marks: FP,
) raises:
    """torch.embedding_renorm_(table, ids, max_norm, norm_type) on the executor (lane w995): every row of `table`
    (vocab, width) that an id names and whose norm_type-norm exceeds max_norm is scaled in place to max_norm / (norm
    + 1e-7) of itself. `marks` holds vocab + 1 words of scratch, their contents free; after the launches marks[vocab]
    is 1.0 when a row was scaled, else +0.0 (the caller reads the one word back if it keeps another copy of the
    table). Two launches of one thread a position (the claims, the rows), so the work is the batch's whatever the
    table's size; nothing read back here. The ids are refused by the caller."""
    var m = Args()
    m.p0 = ids
    m.p1 = marks
    m.i0 = vocab
    ex.launch[OP_EMB_RENORM_MARK](m, n_positions)
    var r = Args()
    r.p0 = table
    r.p1 = marks
    r.p2 = ids
    r.i0 = width
    r.i1 = vocab
    r.f0 = max_norm
    r.f1 = norm_type
    var kind = embedding_renorm_kind(norm_type)
    if kind == OP_EMB_RENORM_L2:
        ex.launch[OP_EMB_RENORM_L2](r, n_positions)
    elif kind == OP_EMB_RENORM_L1:
        ex.launch[OP_EMB_RENORM_L1](r, n_positions)
    elif kind == OP_EMB_RENORM_MAX:
        ex.launch[OP_EMB_RENORM_MAX](r, n_positions)
    elif kind == OP_EMB_RENORM_MIN:
        ex.launch[OP_EMB_RENORM_MIN](r, n_positions)
    elif kind == OP_EMB_RENORM_COUNT:
        ex.launch[OP_EMB_RENORM_COUNT](r, n_positions)
    else:
        ex.launch[OP_EMB_RENORM_P](r, n_positions)


def embedding_runs_into[E: Exec](
    mut ex: E, ids: FP, n_positions: Int, vocab: Int, padding_idx: Int, plan: Int,
    run_begin: FP, perm: FP, keys: FP,
) raises:
    """The runs of embedding_backward_into without its fold: for each row v
    its positions in ascending order at perm[run_begin[v] ..
    run_begin[v + 1]) (padding_idx positions in no run). The launches
    embedding_backward_into ran before its fold, word for word (lane
    nn-blocks-scatter split them out so segment_max and segment_mean read the
    same runs, autograd/nn_scatter.mojo). Scratch as embedding_backward_into."""
    var a = Args()
    a.p0 = ids
    a.p1 = run_begin
    a.i0 = n_positions
    a.i1 = padding_idx
    if plan == AG_EMB_PLAN_SORT:
        var padded = embedding_sort_length(n_positions)
        var pk = Args()
        pk.p0 = ids
        pk.p1 = keys
        pk.p2 = perm
        pk.i0 = n_positions
        pk.i1 = padding_idx
        pk.i2 = vocab
        ex.launch[OP_EMB_SORT_PACK](pk, padded)
        var k = 2
        while k <= padded:  # driver-loop: over sort network merge sizes
            var j = k // 2
            while j > 0:  # driver-loop: over sort network stages
                var s = Args()
                s.p0 = keys
                s.p1 = perm
                s.i0 = k
                s.i1 = j
                ex.launch[OP_EMB_SORT_STAGE](s, padded // 2)
                j //= 2
            k *= 2
        var b = Args()
        b.p0 = keys
        b.p1 = run_begin
        b.i0 = padded
        ex.launch[OP_EMB_SORT_BEGIN](b, vocab + 1)
    else:
        ex.launch[OP_EMB_SCAN_BEGIN](a, vocab + 1)
        var pm = Args()
        pm.p0 = ids
        pm.p1 = run_begin
        pm.p2 = perm
        pm.i0 = n_positions
        pm.i1 = padding_idx
        ex.launch[OP_EMB_SCAN_PERM](pm, vocab)
