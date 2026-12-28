# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STANDALONE OPTIMIZERS OVER FLOAT16 AND BFLOAT16 ARRAYS (lane w1065, 2026-12-28).

WHAT. torch.optim steps a parameter in its own dtype: its state buffers are `zeros_like(param)`, and each tensor
operation of the step computes in float32 and rounds its result to that dtype. That is the wide models' optimizer body
(sequence/seq_wide.mojo `_opt_body` and `_opt2_coded`, over the storage type S and the compute type float32), so this
module holds no arithmetic: it lays a parameter group out in one arena, moves the caller's arrays in and out, and
launches those bodies (`_opt_launch`, a Sequential's own step). A float32 parameter in the same group is stepped by the
same bodies with S = float32.

BITS. `identical` on every column: elementwise float32 arithmetic through the pinned seams, float16 and bfloat16 roundings
to nearest even as integer or single conversions; no matrix unit is used.

THE ARENA. Five ranges of `span` bytes: parameters, gradients, and the state buffers (as many as the optimizer keeps).
The state stays in the arena between steps. Each range holds the group's pieces: runs of neighbouring tensors of one
dtype, 8-byte aligned. The float32 host words the optimizer member keeps for its state (state_dict, saves, digests)
are filled from the arena when they are read (`half_optim_down`) and are the newest again after a load.

GPU PATH: one upload per tensor, one launch per piece, one download per tensor, one wait. Host loops run over tensors
and pieces only."""
from checks.numerics import identical_mul64, identical_pow64
from core.member_dtypes import MEMBER_F32, MEMBER_F16, MEMBER_BF16
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_BFLOAT
from core.nan_canon import NAN_CANON_ON, nan_canon_words
from sequence.seq_wide import (
    WideRun, WideConfig, WArgs, _Run, _opt_launch, _bp, _take, _WS_DEV, wide_word, wide_host, W_SCALE, W_CAST_IN,
)
from sequence.ops import OPT_NADAM

comptime _A = DType.float32
comptime _P = 0  # the ranges, in units of `span`
comptime _G = 1
comptime _STATE = 2


@always_inline
def half_item(code: Int) -> Int:
    return 4 if code == MEMBER_F32 else 2


@fieldwise_init
struct _Piece(ImplicitlyCopyable, Movable):
    """Tensors [tensor, tensor + tensors) of one dtype: `count` elements from the group's element `first`, at byte `at`
    of every range."""
    var code: Int
    var tensor: Int
    var tensors: Int
    var first: Int
    var count: Int
    var at: Int


struct HalfOptim(Defaultable, Movable):
    """One parameter group's arena and layout (empty until its first step)."""
    var codes: List[Int]     # each tensor's dtype
    var offsets: List[Int]   # its first element in the group, and the total
    var pieces: List[_Piece]
    var run: List[WideRun[_WS_DEV]]  # none or one
    var span: Int
    var ranges: Int          # the state buffers kept
    var resident: Bool       # the arena holds the newest state (else the host words do)
    var swapped: Bool        # the order the state was put in (the caller's word)
    var mu: Float64          # NAdam's running product of mu, after step mu_t
    var mu_t: Int
    var cfg: WideConfig
    var p_addr: List[Int]    # the call's arrays, refilled by the caller each step
    var g_addr: List[Int]
    var now: List[Int]       # and their dtypes

    def __init__(out self):
        self.codes = List[Int]()
        self.offsets = List[Int]()
        self.pieces = List[_Piece]()
        self.run = List[WideRun[_WS_DEV]]()
        self.span = 0
        self.ranges = 0
        self.resident = False
        self.swapped = False
        self.mu = 1.0
        self.mu_t = 0
        self.cfg = WideConfig()
        self.p_addr = List[Int]()
        self.g_addr = List[Int]()
        self.now = List[Int]()

    def laid_out(self) -> Bool:
        """The arena is this step's: the same tensors in the same dtypes."""
        if len(self.run) == 0 or len(self.codes) != len(self.now):
            return False
        for j in range(len(self.now)):  # driver-loop: over the group's tensors (their dtypes)
            if self.codes[j] != self.now[j]:
                return False
        return True


def half_optim_open(mut h: HalfOptim, sizes: List[Int], ranges: Int) raises:
    """The group's layout for the dtypes in `h.now` and its arena, whose state is the host words' until the next step
    puts it there. Once per optimizer (again only when a parameter's dtype changes)."""
    h.codes = h.now.copy()
    h.offsets = [0]
    h.pieces = List[_Piece]()
    var at = 0
    for j in range(len(sizes)):  # driver-loop: over the group's tensors
        var first = h.offsets[j]
        h.offsets.append(first + sizes[j])
        var last = len(h.pieces) - 1
        if last >= 0 and h.pieces[last].code == h.codes[j]:
            h.pieces[last].tensors += 1
            h.pieces[last].count += sizes[j]
        else:
            if last >= 0:
                at = (at + h.pieces[last].count * half_item(h.pieces[last].code) + 7) // 8 * 8
            h.pieces.append(_Piece(h.codes[j], j, 1, first, sizes[j], at))
    ref tail = h.pieces[len(h.pieces) - 1]
    var size = 0
    _ = _take(size, tail.at + tail.count * half_item(tail.code))
    h.span = (size + 63) // 64 * 64
    h.ranges = ranges
    h.run.clear()
    h.run.append(WideRun[_WS_DEV](h.span * (_STATE + ranges)))
    h.resident = False
    h.mu_t = -1


def half_queue_up(mut h: HalfOptim, code: Int, src: Int, first: Int, at: Int, n: Int) raises:
    """n of the host's float32 words at `src` into the arena's dtype `code` at byte `at`: a copy into the two transfer
    ranges (the parameters' and the gradients', together at least 4 bytes an element) at element `first`, and one
    conversion launch. Queued."""
    h.run[0].put(4 * first, src, 4 * n)
    var a = WArgs()
    a.p0 = _bp(h.run[0].at(0))
    a.p1 = _bp(h.run[0].at(at))
    a.i0 = CAST_KIND_FLOAT
    a.i1 = 4
    a.i2 = 1
    a.i3 = 4 * first
    a.i4 = 4
    _narrow[_WS_DEV](h.run[0], code, a, n)


def half_queue_down(mut h: HalfOptim, code: Int, at: Int, first: Int, n: Int, dst: Int) raises:
    """`half_queue_up` the other way: n elements of dtype `code` at byte `at` as float32 words at `dst`, exact. Queued."""
    var a = WArgs()
    a.p0 = _bp(h.run[0].at(at))
    a.p1 = _bp(h.run[0].at(4 * first))
    a.i0 = CAST_KIND_BFLOAT if code == MEMBER_BF16 else CAST_KIND_FLOAT
    a.i1 = half_item(code)
    a.i2 = 1
    a.i4 = a.i1
    h.run[0].launch[DType.float32, _A, W_CAST_IN](a, n)
    h.run[0].get_queued(dst, 4 * first, 4 * n)


def _state_words(mut h: HalfOptim, state: List[Int], up: Bool) raises:
    """The state buffers between the arena and the host's float32 words at `state` (0: not kept), a copy and a conversion
    a piece. The copies out are waited for here, those in by the caller."""
    for k in range(h.ranges):  # small-loop(at most three state buffers)
        if state[k] == 0:
            continue
        for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
            var piece = h.pieces[q]
            var at = (_STATE + k) * h.span + piece.at
            if up:
                half_queue_up(h, piece.code, state[k] + 4 * piece.first, piece.first, at, piece.count)
            else:
                half_queue_down(h, piece.code, at, piece.first, piece.count, state[k] + 4 * piece.first)
    if not up:
        h.run[0].wait()


def _narrow[DEV: Bool](mut rt: WideRun[DEV], code: Int, a: WArgs, n: Int) raises:
    if code == MEMBER_BF16:
        rt.launch[DType.bfloat16, _A, W_CAST_IN](a, n)
    elif code == MEMBER_F16:
        rt.launch[DType.float16, _A, W_CAST_IN](a, n)
    else:
        rt.launch[DType.float32, _A, W_CAST_IN](a, n)


def half_optim_down(mut h: HalfOptim, state: List[Int]) raises:
    """The state into the host words when the arena's is the newest (nothing otherwise)."""
    if h.resident:
        _state_words(h, state, False)


def half_optim_up(mut h: HalfOptim, state: List[Int]) raises:
    """The host words into the arena when they are the newest (nothing otherwise). Queued."""
    if not h.resident:
        _state_words(h, state, True)


def half_arrays_up(mut h: HalfOptim) raises:
    """The step's parameters and gradients into their ranges, a copy each. Queued."""
    for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
        var piece = h.pieces[q]
        var item = half_item(piece.code)
        for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors (two copies each)
            var at = piece.at + (h.offsets[j] - piece.first) * item
            var nbytes = (h.offsets[j + 1] - h.offsets[j]) * item
            h.run[0].put(_P * h.span + at, h.p_addr[j], nbytes)
            h.run[0].put(_G * h.span + at, h.g_addr[j], nbytes)


def half_params_down(mut h: HalfOptim) raises:
    """The end of a step: the parameters into the caller's arrays, a copy each and one wait; the arena's state is the
    newest from here. A NaN a step computed is a different word on each vendor: `identical` writes its dtype's one word
    (core/nan_canon.mojo, the pass over the pages just copied; a bfloat16 word has it from its rounding)."""
    for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
        var piece = h.pieces[q]
        var item = half_item(piece.code)
        for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors (one copy each)
            h.run[0].get_queued(h.p_addr[j], _P * h.span + piece.at + (h.offsets[j] - piece.first) * item,
                                (h.offsets[j + 1] - h.offsets[j]) * item)
    h.run[0].wait()
    h.resident = True
    comptime if NAN_CANON_ON:
        for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
            var piece = h.pieces[q]
            if piece.code == MEMBER_BF16:
                continue
            for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors (one pass each)
                _ = nan_canon_words(h.p_addr[j], piece.code, h.offsets[j + 1] - h.offsets[j])


def _step_run[S: DType, DEV: Bool](
    mut rt: WideRun[DEV], cfg: WideConfig, r: _Run, t: Int, mut mu: Float64, maximize: Bool, span: Int, at: Int,
) raises:
    """One launch over `r.count` elements at byte `at` of every range (`r.first` is 0)."""
    var g = rt.at(_G * span + at)
    if maximize:
        # torch: grad = -grad, exact; the arena's copy, never the caller's array
        var neg = WArgs()
        neg.p0 = _bp(g)
        neg.f0 = wide_word[_A](-1.0)
        rt.launch[S, _A, W_SCALE](neg, r.count)
    _opt_launch[S, _A, DEV](rt, cfg, r, r.lr, t, mu, _P * span + at, g, _STATE * span + at, (_STATE + 1) * span + at,
                            (_STATE + 2) * span + at)


def half_optim_step(
    mut h: HalfOptim, opt: Int, lr: Float64, f1: Float64, f2: Float64, eps: Float64, wd: Float64, f7: Float64,
    flags: Int, maximize: Bool, t: Int, started: List[Int32], state: List[Int],
) raises:
    """Step t (one-based) of the group: the arrays at `h.p_addr` and `h.g_addr`, the parameters written in place. `opt`
    and the scalars are sequence/seq_wide.mojo's (`_opt_launch`: OPT_* codes; f1, f2, f7 and flags in `_Run`'s
    meaning). `started`: SGD's tensors whose momentum buffer exists (a new buffer is the gradient, torch's
    `torch.clone(grad)`); empty for every other optimizer. `state`: the host words, read when they are the newest."""
    half_optim_up(h, state)
    if opt == OPT_NADAM and h.mu_t != t - 1:
        # after a load: the product of the steps taken
        h.mu = 1.0
        for k in range(1, t):  # driver-loop: over the steps taken (one host product each, after a load only)
            h.mu = identical_mul64(h.mu, identical_mul64(
                f1, 1.0 - identical_mul64(0.5, identical_pow64(0.96, Float64(k) * f7))))
    h.cfg.opt = opt
    half_arrays_up(h)
    var mu = h.mu
    for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
        var piece = h.pieces[q]
        var j = piece.tensor
        var end = piece.tensor + piece.tensors
        while j < end:  # driver-loop: over runs of tensors in one state (one run but after a partial load of SGD's)
            var stop = end
            var step = t
            if len(started) > 0:
                step = 1 if started[j] == 0 else 2  # (all SGD's launch reads of the count: the buffer is new or not)
                stop = j + 1
                while stop < end and started[stop] == started[j]:
                    stop += 1
            var r = _Run(0, h.offsets[stop] - h.offsets[j], lr, flags, f1, f2, eps, wd, f7)
            var at = piece.at + (h.offsets[j] - piece.first) * half_item(piece.code)
            mu = h.mu
            if piece.code == MEMBER_BF16:
                _step_run[DType.bfloat16, _WS_DEV](h.run[0], h.cfg, r, step, mu, maximize, h.span, at)
            elif piece.code == MEMBER_F16:
                _step_run[DType.float16, _WS_DEV](h.run[0], h.cfg, r, step, mu, maximize, h.span, at)
            else:
                _step_run[DType.float32, _WS_DEV](h.run[0], h.cfg, r, step, mu, maximize, h.span, at)
            j = stop
    h.mu = mu
    h.mu_t = t
    half_params_down(h)


def words_of_half(code: Int, src: Int, dst: Int, n: Int):
    """`half_words` the other way: n words of the dtype `code` at `src` as float32 at `dst`, exact."""
    var a = WArgs()
    a.p0 = _bp(src)
    a.p1 = _bp(dst)
    a.i0 = CAST_KIND_BFLOAT if code == MEMBER_BF16 else CAST_KIND_FLOAT
    a.i1 = 2
    a.i2 = 1
    a.i4 = 2
    wide_host[DType.float32, _A, W_CAST_IN](a, n, n)


def half_words(code: Int, src: Int, dst: Int, n: Int):
    """n float32 host words at `src` as the dtype `code` (float16 or bfloat16) at `dst`, rounded as a step rounds:
    a state buffer of a state_dict."""
    var a = WArgs()
    a.p0 = _bp(src)
    a.p1 = _bp(dst)
    a.i0 = CAST_KIND_FLOAT
    a.i1 = 4
    a.i2 = 1
    a.i4 = 4
    if code == MEMBER_BF16:
        wide_host[DType.bfloat16, _A, W_CAST_IN](a, n, n)
    else:
        wide_host[DType.float16, _A, W_CAST_IN](a, n, n)
