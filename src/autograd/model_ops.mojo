# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Element bodies of the model-description trainer (autograd/model.mojo),
# shared by HostExec and DeviceExec through sequence/dispatch.mojo.
#
# Codes OP_AGM_FIRST..OP_AGM_LAST (1040..1050) are this family. They sit
# above the autograd tape range (autograd/ops.mojo, 1000..1010) with room for
# that family to grow; sequence/dispatch.mojo asserts the two ranges and the
# recurrent scan codes do not collide.
from std.memory import bitcast
from sequence.lengths import recurrent_length_valid
from sequence.exec_trait import Exec
from sequence.ops import Args, FP, ld, st, mul, recurrent_step_padded
from core.philox_neural import neural_normal_words  # lane w640 (S5): the one normal body of the seeded draws
from core.philox import philox4x32_10
from autograd.half_round import half_round_bits  # lane fp16-infer-1
from transformer.generation_sampling_f32 import SAMPLE_FAN, SAMPLE_TILE, tree_levels, tree_size, tree_offset, tree_nodes

comptime OP_AGM_INIT_UNIFORM = 1040
comptime OP_AGM_ROW_ARGMAX = 1041
comptime OP_AGM_THRESHOLD = 1042
comptime OP_AGM_LENGTH_INVALID = 1043
comptime OP_AGM_PAD_MASK = 1044
comptime OP_AGM_PAD_MASK_BT = 1045
# lane small-fixes-1 (2026-11-28): a segmentation model's per-pixel labels (model_predict OUT_SEG_ARGMAX)
comptime OP_AGM_SEG_ARGMAX = 1046
# lane fp16-infer-1 (2026-11-29): fp16 autocast inference's rounding point (model_predict's half instantiation):
# p1[t] = p0[t] rounded to the nearest binary16 value (core/half_round.mojo), in place when p1 == p0
comptime OP_AGM_ROUND_HALF = 1047
# lane p090n-bytelm (2026-12-01): a language model's greedy next token (model_predict OUT_NEXT_TOKEN): p1[t] = the int32
# id of the largest logit at row t's last (or given) position, from the lanes' candidates OP_AGM_NEXT_TOKEN_LANE
# leaves, reduced up a tree of SAMPLE_FAN children a node (OP_AGM_NEXT_TOKEN_LEVEL a level, the root in
# OP_AGM_NEXT_TOKEN) (`agm_next_token_launch`: the vocabulary split inside a row as well as over rows)
comptime OP_AGM_NEXT_TOKEN = 1048
comptime OP_AGM_NEXT_TOKEN_LANE = 1049
comptime OP_AGM_NEXT_TOKEN_LEVEL = 1050
# lane w640 (S5, PyTorch's initialisation): p0[t] = f0 * z, z the standard normal of the two Philox words of the
# element's counter (core/philox_neural.mojo `neural_normal_words`, the one Box-Muller body): nn.Embedding's N(0, 1)
comptime OP_AGM_INIT_NORMAL = 1051
comptime OP_AGM_FIRST = OP_AGM_INIT_UNIFORM
comptime OP_AGM_LAST = OP_AGM_INIT_NORMAL

# Third counter word of every parameter-initialisation draw ("MODE"), so the
# initialisation stream never shares a counter with another Philox user that
# keys on the same seed (shuffle uses its own Feistel key, dropout its own
# counters).
comptime AGM_INIT_STREAM: UInt32 = 0x4D4F4445


@always_inline
def agm_seed_word(a: Args, w: Int) -> UInt32:
    """16-bit word w (0 = lowest) of the 64-bit seed, carried in i3..i6 so
    every integer slot fits Int32 on the device."""
    if w == 0:
        return UInt32(a.i3)
    if w == 1:
        return UInt32(a.i4)
    if w == 2:
        return UInt32(a.i5)
    return UInt32(a.i6)


@always_inline
def op_agm_init_uniform(t: Int, a: Args):
    """p0[t] = f0 * (2 u - 1), u = (word >> 8) / 2^24, word = Philox4x32-10
    word 0 at counter (i2 + t, 0, AGM_INIT_STREAM, 0) under the 64-bit seed
    (16-bit words i3..i6). i2 is the element's index in the flat parameter
    vector, so every parameter's draw depends on the seed and its position
    alone, never on the launch shape or the vendor. 2 u - 1 is exact in
    float32 (a 24-bit integer times 2^-24); the one rounding is the product
    with the bound. Thread t = element t."""
    var key = SIMD[DType.uint32, 2](
        agm_seed_word(a, 0) | (agm_seed_word(a, 1) << 16),
        agm_seed_word(a, 2) | (agm_seed_word(a, 3) << 16),
    )
    var ctr = SIMD[DType.uint32, 4](UInt32(a.i2 + t), 0, AGM_INIT_STREAM, 0)
    var word = philox4x32_10(ctr, key)[0]
    var k = Int(word >> 8)
    var centred = Float32(2 * k - 16777216) * Float32(5.9604644775390625e-08)
    st(a.p0, t, mul(centred, a.f0))


@always_inline
def op_agm_init_normal(t: Int, a: Args):
    """p0[t] = f0 * z, z = the standard normal of words 0 and 1 of Philox4x32-10 at counter (i2 + t, 0,
    AGM_INIT_STREAM, 0) under the 64-bit seed (16-bit words i3..i6), the counter op_agm_init_uniform reads: Box-Muller's
    cosine branch (core/philox_neural.mojo `neural_normal_words`, the one body of every seeded normal draw, pinned
    float32 functions), so the draw depends on the seed and the element's position alone, never on the launch shape or
    the vendor. Thread t = element t (lane w640, S5: nn.Embedding's N(0, 1))."""
    var key = SIMD[DType.uint32, 2](
        agm_seed_word(a, 0) | (agm_seed_word(a, 1) << 16),
        agm_seed_word(a, 2) | (agm_seed_word(a, 3) << 16),
    )
    var ctr = SIMD[DType.uint32, 4](UInt32(a.i2 + t), 0, AGM_INIT_STREAM, 0)
    var words = philox4x32_10(ctr, key)
    st(a.p0, t, mul(neural_normal_words(words[0], words[1]), a.f0))


@always_inline
def agm_first_max(p: FP, base: Int, count: Int, stride: Int) -> Int:
    """The one argmax body of this family: the position k < count of the largest of p[base + k * stride], first
    max wins (strict >, from k = 0), so ties keep the lowest position and a NaN never replaces. O(count)."""
    var best = ld(p, base)
    var at = 0
    for k in range(1, count):
        var v = ld(p, base + k * stride)
        if v > best:
            best = v
            at = k
    return at


@always_inline
def op_agm_row_argmax(t: Int, a: Args):
    """p1[t] = the column of row t's largest score in p0 (rows of i0
    columns) as a float32 code: first max wins (strict >, from column 0),
    so ties keep the lowest column and a NaN never replaces. Thread t =
    row t, O(cols) each."""
    var cols = a.i0
    st(a.p1, t, Float32(agm_first_max(a.p0, t * cols, cols, 1)))


@always_inline
def op_agm_seg_argmax(t: Int, a: Args):
    """p1[t] = the int32 label of pixel t (sample n = t // i1, pixel s = t % i1) of (n, i0 channels, i1 pixels)
    logits in p0: the channel of its largest logit, by the row argmax's body (first max wins, ties keep the lowest
    channel). Stored as the int32 bit pattern (not through `st`, whose flush to zero would erase small patterns),
    so the host buffer is int32 labels. Thread t = pixel t of the batch, O(channels) each."""
    var pixels = a.i1
    var n = t // pixels
    var at = agm_first_max(a.p0, n * a.i0 * pixels + (t - n * pixels), a.i0, pixels)
    a.p1.unsafe_store(t, bitcast[DType.float32](Int32(at)))


@always_inline
def op_agm_threshold(t: Int, a: Args):
    """p1[t] = 1.0 when p0[t] > f0 else 0.0 (a NaN takes 0). Thread t =
    element t."""
    var v = Float32(0)
    if ld(a.p0, t) > a.f0:
        v = Float32(1)
    st(a.p1, t, v)


@always_inline
def op_agm_round_half(t: Int, a: Args):
    """p1[t] = p0[t] rounded to the nearest binary16 value, ties to even, held in float32 (lane fp16-infer-1).
    Integer statements only (core/half_round.mojo half_round_bits): the words go through as bit patterns, never
    through `ld` / `st` (whose flush to zero is never needed: every half is a normal float32 or a zero), so the
    host and every GPU write the same words. Thread t = element t; p1 may be p0 (in place)."""
    var w = bitcast[DType.uint32](a.p0.unsafe_load(t))
    a.p1.unsafe_store(t, bitcast[DType.float32](half_round_bits(w)))


comptime _AGM_NO_ID = 2147483647


@always_inline
def _agm_next_token_base(t: Int, a: Args) -> Int:
    """The first logit of row t at its position (the row's last, i2 == 0, or p2[t] - 1)."""
    var pos = a.i0 - 1
    if a.i2 != 0:
        pos = Int(ld(a.p2, t)) - 1
    return (t * a.i0 + pos) * a.i1


@always_inline
def _agm_nt_put(a: Args, node: Int, best: Float32, at: Int):
    """Node `node` (its index among every row's nodes) of the candidates' tree in p3: the logit, the id's bits."""
    a.p3.unsafe_store(2 * node, best)
    a.p3.unsafe_store(2 * node + 1, bitcast[DType.float32](Int32(at)))


@always_inline
def op_agm_next_token_lane(t: Int, a: Args):
    """Lane g of row r (t = r i3 + g, i3 = agm_next_token_lanes(vocab) lanes a row): among the row's ids g, g + i3,
    g + 2 i3, ... (at most SAMPLE_TILE ids) the lowest id of the largest logit that is not a NaN (strict >, so the
    lowest id of equal logits; -0.0 == +0.0), into level 0 of the row's candidate tree in p3 (_AGM_NO_ID for a lane
    of NaNs). Neighbouring lanes read neighbouring logits. p0 .. p2, i0 .. i2 as op_agm_next_token's."""
    var lanes = a.i3
    var r = t // lanes
    var g = t - r * lanes
    var base = _agm_next_token_base(r, a)
    var best = Float32(0)
    var at = _AGM_NO_ID
    var k = g
    while k < a.i1:  # small-loop(at most SAMPLE_TILE ids of one lane)
        var v = ld(a.p0, base + k)
        if v == v and (at == _AGM_NO_ID or v > best):
            best = v
            at = k
        k += lanes
    _agm_nt_put(a, r * tree_nodes(lanes) + g, best, at)


@always_inline
def _agm_nt_node(a: Args, r: Int, k: Int, u: Int) -> Tuple[Float32, Int]:
    """Node u of level k >= 1 of row r's candidate tree: the best of its children (the largest logit, the lowest id
    among equal ones; a child without a candidate is skipped), stored and returned."""
    var lanes = a.i3
    var row = r * tree_nodes(lanes)
    var child = row + tree_offset(lanes, k - 1)
    var lo = u * SAMPLE_FAN
    var hi = min(lo + SAMPLE_FAN, tree_size(lanes, k - 1))
    var best = Float32(0)
    var at = _AGM_NO_ID
    for c in range(lo, hi):  # small-loop(SAMPLE_FAN children of one node)
        var kc = Int(bitcast[DType.int32](a.p3.unsafe_load(2 * (child + c) + 1)))
        if kc != _AGM_NO_ID:
            var vc = a.p3.unsafe_load(2 * (child + c))
            if at == _AGM_NO_ID or vc > best or (vc == best and kc < at):
                best = vc
                at = kc
    _agm_nt_put(a, row + tree_offset(lanes, k) + u, best, at)
    return (best, at)


@always_inline
def op_agm_next_token_level(t: Int, a: Args):
    """Node u of level k = i4 (1 <= k below the root) of row r (t = r n_k + u) of the candidate tree."""
    var n = tree_size(a.i3, a.i4)
    var r = t // n
    _ = _agm_nt_node(a, r, a.i4, t - r * n)


@always_inline
def op_agm_next_token(t: Int, a: Args):
    """p1[t] = the int32 id of the largest logit of row t at its position: rows of i0 positions by i1 vocabulary
    logits in p0 ((length, vocab) row-major a row, lm_head's output); the position is the row's last (i2 == 0) or
    p2[t] - 1 (i2 != 0: p2 holds N float32 lengths from 1 to i0, admitted on the host). The row argmax's rule
    (agm_first_max: first max wins, so ties keep the lowest id and a NaN never replaces; a NaN first logit stays,
    id 0), from the root of the row's candidate tree in p3 (the lanes, op_agm_next_token_lane, then
    op_agm_next_token_level a level; this unit is the root, SAMPLE_FAN children): the largest, the lowest id among
    equal ones, the same id as the one sequential scan. Stored as the int32 bit pattern as op_agm_seg_argmax stores
    it, so the host buffer is int32 ids. Thread t = row t."""
    var levels = tree_levels(a.i3)
    var best = Float32(0)
    var cand = _AGM_NO_ID
    if levels == 0:
        var node = t * tree_nodes(a.i3)
        best = a.p3.unsafe_load(2 * node)
        cand = Int(bitcast[DType.int32](a.p3.unsafe_load(2 * node + 1)))
    else:
        var root = _agm_nt_node(a, t, levels, 0)
        best = root[0]
        cand = root[1]
    var at = 0
    var first = ld(a.p0, _agm_next_token_base(t, a))
    if first == first and cand != _AGM_NO_ID and best > first:
        at = cand
    a.p1.unsafe_store(t, bitcast[DType.float32](Int32(at)))


def agm_next_token_lanes(vocab: Int) -> Int:
    """The lanes a row: one a SAMPLE_TILE ids (the candidates tree's leaves), so no unit reads more than SAMPLE_TILE
    logits or SAMPLE_FAN candidates, and V / 64 lanes keep a whole GPU busy from one row of a large vocabulary."""
    return (vocab + SAMPLE_TILE - 1) // SAMPLE_TILE


def agm_next_token_launch[E: Exec](
    mut ex: E, logits: FP, picks: FP, rows: Int, length: Int, vocab: Int, lengths: Optional[FP],
) raises:
    """The greedy next token of `rows` rows (OUT_NEXT_TOKEN): the lanes of every row, the candidate tree's levels
    below the root, then one unit a row (the root); `lengths` (N float32 lengths, admitted) picks each row's
    position, none its last. No wait: the caller syncs before it reads `picks`. The candidates' scratch is freed
    after the launches (a device executor releases it at that sync, after the kernels that read it)."""
    var lanes = agm_next_token_lanes(vocab)
    var parts = ex.alloc(2 * rows * tree_nodes(lanes))
    var q = Args()
    q.p0 = logits
    q.p1 = picks
    q.p3 = parts
    q.i0 = length
    q.i1 = vocab
    q.i2 = 0
    q.i3 = lanes
    q.i4 = 0
    if lengths:
        q.p2 = lengths.value()
        q.i2 = 1
    ex.launch[OP_AGM_NEXT_TOKEN_LANE](q, rows * lanes)
    for level in range(1, tree_levels(lanes)):  # driver-loop: over the candidate tree's levels below the root
        q.i4 = level
        ex.launch[OP_AGM_NEXT_TOKEN_LEVEL](q, rows * tree_size(lanes, level))
    ex.launch[OP_AGM_NEXT_TOKEN](q, rows)
    ex.free(parts)


@always_inline
def apply_model_ops[OP: Int](t: Int, a: Args):
    comptime if OP == OP_AGM_INIT_UNIFORM:
        op_agm_init_uniform(t, a)
    elif OP == OP_AGM_INIT_NORMAL:
        op_agm_init_normal(t, a)
    elif OP == OP_AGM_ROW_ARGMAX:
        op_agm_row_argmax(t, a)
    elif OP == OP_AGM_THRESHOLD:
        op_agm_threshold(t, a)
    elif OP == OP_AGM_LENGTH_INVALID:
        st(a.p1, t, Float32(0 if recurrent_length_valid(ld(a.p0, t), a.i0) else 1))
    elif OP == OP_AGM_PAD_MASK or OP == OP_AGM_PAD_MASK_BT:
        var outer = t // a.i0
        var inner = t % a.i0
        var step = outer if OP == OP_AGM_PAD_MASK else inner
        var row = inner if OP == OP_AGM_PAD_MASK else outer
        st(a.p1, t, Float32(1 if recurrent_step_padded(step, ld(a.p0, row)) else 0))
    elif OP == OP_AGM_SEG_ARGMAX:
        op_agm_seg_argmax(t, a)
    elif OP == OP_AGM_ROUND_HALF:
        op_agm_round_half(t, a)
    elif OP == OP_AGM_NEXT_TOKEN:
        op_agm_next_token(t, a)
    elif OP == OP_AGM_NEXT_TOKEN_LANE:
        op_agm_next_token_lane(t, a)
    elif OP == OP_AGM_NEXT_TOKEN_LEVEL:
        op_agm_next_token_level(t, a)
