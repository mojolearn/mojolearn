# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tr_solver='lsmr' ON THE LIBRARY'S OWN COLUMN (audit w1006a, 2026-12-28; AGENTS.md part 2 "a GPU request is never silently
served on the CPU"): the least |[J diag(d); diag(c)] x - [s r; 0]| by LSMR from 0, s 1 or -1, with J and r where the
linearization left them (optimize/lsq_model.mojo T, m rows of n + 1 words). Before, T came home and one host thread took
the products.

STAGES, as optimize/lp_body.mojo's: a stage is `lm_count` independent cells, and cell t reads what earlier stages wrote
and writes words no other cell of its stage writes, so the words are the same however a stage's cells are run:
    few words (THE COST RULE, `lm_spreads`)   one device thread, cut into launches of a bounded length; one host thread
    many                                      a launch a stage, a thread a cell; the host's workers
The recurrences, the rotations and the stopping tests are spectral/krylov_cells.mojo's, the one body of sparse.linalg's
solvers; this file holds the matrix' products and the order (spectral/krylov_unit.mojo `unit_lsmr`'s, scipy's).

FOLDS. A row of J against a vector, or a column, ascending from +0 in the one cell that asks for it; a vector against
itself THE BLOCKED FOLD (optimize/simplex_body.mojo `lp_width`), a cell a chunk.

THE STATE is the solve's own words: whether it runs, the iterations made. Every cell of a solve that has ended does nothing,
so iterations queued past the end move no word, and the host reads once every LM_POLL of them: the state and x together.

ROWS IN BLOCKS (BLOCKS; lane S2a): the rows of a multiple-shooting fit (optimize/shooting_cells.mojo), which hold no zero. The three stages that
read J and r are `lm_blocks_cell`'s, every other is the one above; always a launch a stage, since such a solve is taken where a matrix would
not fit or by name.

UNSAFE MEMORY OPERATIONS: the kernels' arguments; the lists' and buffers' pointers, each named past its last use."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.width_num import Num, NumWords, nhuge, nint, tn_add, tn_div, tn_fma
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import PI
from optimize.lsq_cells import lsq_ints_at
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid
from optimize.lsq_model import LsqModel, LsqWords, _M_T, _at, _raw
from optimize.shooting_cells import shoot_column_along, shoot_row_along, shoot_row_words
from optimize.simplex_body import lp_chunks, lp_width
from optimize.width_numbers import nadd as _nd_add, nmul as _nd_mul
from optimize.words import OPT_LP_LAUNCH_WORDS
from pkpd.width_steps import WPtr
from spectral.krylov_cells import (
    BD_AA, BD_ALFA, BD_ATOL, BD_BB, BD_BETA, BD_BTOL, BD_CTOL, BD_IA, BD_IB, BD_LIMIT, BD_NORMB, BD_STATE, BD_XX,
    KC_AXPY, KC_KEEP, KC_SCALE, KC_XMBY, KC_XPBY, KS_BD_ALFA, KS_BD_BETA, KS_LM_BEGIN, KS_LM_ROTATE, KS_LM_TEST,
    KW_WORDS, LM_C1, LM_C2, LM_C3, LM_NORMAR, cell_of, lsmr_step_of,
)

# ---- the stages (`lm_cell[S, START]`; START: the bidiagonalization's first vectors); their counts are `lm_count`'s
comptime LM_LOAD = 0      # (m + n) u = [s r; 0], hbar = 0
comptime LM_U = 1         # (m + n) u = A v - alfa u
comptime LM_U_PART = 2    # (chunks) u . u
comptime LM_BETA = 3      # (1)
comptime LM_U_SCALE = 4   # (m + n)
comptime LM_V = 5         # (n) v = A^T u - beta v
comptime LM_V_PART = 6    # (chunks) v . v
comptime LM_ALFA = 7      # (1) alfa, and the rotations
comptime LM_X = 8         # (n) v scaled; hbar, x and h
comptime LM_X_PART = 9    # (chunks) x . x
comptime LM_TEST = 10     # (1)

#: the launches of one iteration (every stage but LM_LOAD)
comptime LM_LAUNCHES = 10
#: the iterations queued between two reads of the state
comptime LM_POLL = 8
#: the words one device thread works in one launch of a solve that is cut (optimize/lp_body.mojo PD_LAUNCH_WORDS says why)
comptime LM_LAUNCH_WORDS = 1 << 24
#: the unknowns a host worker takes of `lm_v_block`: whole cache lines. It decides which worker forms a word, never the word
comptime LM_BLOCK = 64


struct LmLayout(ImplicitlyCopyable, Movable):
    """The sizes and the offsets of the solve's words (Int words only). What the host sends up is the block from 0 to `dv`,
    what it reads the one from `run` to `d`."""

    var n: Int
    var m: Int
    var run: Int   # 1 while the iterations go on (the KW_WORDS before it: spectral/krylov_cells.mojo's W)
    var it: Int    # the iterations made
    var x: Int
    var d: Int
    var c: Int
    var dv: Int    # diag(d) v
    var v: Int
    var atu: Int
    var h: Int
    var hbar: Int
    var u: Int
    var au: Int
    var part: Int
    var end: Int

    @always_inline
    def __init__(out self, n: Int, m: Int):
        self.n = n
        self.m = m
        self.run = KW_WORDS
        self.it = self.run + 1
        self.x = self.it + 1
        self.d = self.x + n
        self.c = self.d + n
        self.dv = self.c + n
        self.v = self.dv + n
        self.atu = self.v + n
        self.h = self.atu + n
        self.hbar = self.h + n
        self.u = self.hbar + n
        self.au = self.u + m + n
        self.part = self.au + m + n
        self.end = self.part + lp_chunks(m + n)


def lm_words(n: Int, m: Int) -> Int:
    """The words of one solve."""
    return LmLayout(n, m).end


def _iteration_words(n: Int, m: Int, tri: Bool) -> Int:
    """About the words of J one iteration reads: its two products."""
    return m * n if tri else 2 * m * n


def lm_spreads(n: Int, m: Int, tri: Bool) -> Bool:
    """THE COST RULE (optimize/words.mojo `opt_lp_spread`'s reasoning and its OPT_LP_LAUNCH_WORDS): an iteration in one
    thread against the launches of its stages, from the sizes alone."""
    return _iteration_words(n, m, tri) >= LM_LAUNCHES * OPT_LP_LAUNCH_WORDS


# ---------------------------------------------------------------- the cells


@always_inline
def _square_part[W: DType](ws: NumWords[W], at: Int, count: Int, t: Int) -> Num[W]:
    """Chunk t of the vector at ws[at ..] against itself."""
    var width = lp_width(count)
    var acc = nint[W](0)
    for i in range(t * width, min(count, (t + 1) * width)):  # one chunk, ascending
        acc = tn_fma(ws[at + i], ws[at + i], acc)
    return acc


@always_inline
def _parts[W: DType](ws: NumWords[W], L: LmLayout, count: Int) -> Num[W]:
    """The chunks' sums, ascending."""
    var acc = nint[W](0)
    for t in range(lp_chunks(count)):  # the chunks, ascending
        acc = tn_add(acc, ws[L.part + t])
    return acc


@always_inline
def lm_count[S: Int](L: LmLayout) -> Int:
    """The cells of stage S."""
    comptime if S == LM_LOAD or S == LM_U or S == LM_U_SCALE:
        return L.m + L.n
    elif S == LM_U_PART:
        return lp_chunks(L.m + L.n)
    elif S == LM_V or S == LM_X:
        return L.n
    elif S == LM_V_PART or S == LM_X_PART:
        return lp_chunks(L.n)
    else:
        return 1


@always_inline
def _lm_u_word[W: DType](L: LmLayout, ws: NumWords[W], t: Int):
    """Word t of u = A v - alfa u, A v's at `au`."""
    var u = ws.words_from(L.u)
    var au = ws.words_from(L.au)
    ws[L.u + t] = cell_of[KC_XMBY, BD_ALFA, 0, W](ws, u, au, au, t)


@always_inline
def _lm_v_word[START: Bool, W: DType](L: LmLayout, ws: NumWords[W], t: Int, along: Num[W]):
    """Word t of v = A^T u - beta v, `along` (J^T u)_t."""
    ws[L.atu + t] = _nd_add(_nd_mul(ws[L.d + t], along), _nd_mul(ws[L.c + t], ws[L.u + L.m + t]))
    comptime if START:
        ws[L.v + t] = ws[L.atu + t]
    else:
        var v = ws.words_from(L.v)
        var atu = ws.words_from(L.atu)
        ws[L.v + t] = cell_of[KC_KEEP, BD_BETA, 0, W](ws, v, atu, atu, t)


@always_inline
def lm_v_block[START: Bool, W: DType](L: LmLayout, r: NumWords[W], tri: Bool, ws: NumWords[W], lo: Int, hi: Int):
    """Cells lo to hi of LM_V, for a thread that owns them all: the words the cells write, each column's terms in the same
    ascending order from the same +0, but J is read a row at a time, in its own order (a cell reads one word of every
    row). The run's gate is the caller's."""
    for t in range(lo, hi):  # native data loop (over the unknowns)
        ws[L.atu + t] = nint[W](0)
    for i in range(L.m):  # native data loop (over the rows, ascending)
        var row = i * (L.n + 1)
        var u = ws[L.u + i]
        for t in range(max(i, lo) if tri else lo, hi):  # native data loop (over row i)
            ws[L.atu + t] = _nd_add(ws[L.atu + t], _nd_mul(r[row + t], u))
    for t in range(lo, hi):  # native data loop (over the unknowns)
        _lm_v_word[START, W](L, ws, t, ws[L.atu + t])


@always_inline
def lm_cell[S: Int, START: Bool, W: DType](L: LmLayout, r: NumWords[W], tri: Bool, sign: Num[W], ws: NumWords[W], t: Int):
    """Cell t of stage S. r: T, m rows of n + 1 words, `tri` a triangle's."""
    if ws[L.run] == nint[W](0):
        return
    var n = L.n
    var m = L.m
    var wide = n + 1
    comptime if S == LM_LOAD:
        if t < m:
            ws[L.u + t] = _nd_mul(sign, r[t * wide + n])
        else:
            ws[L.u + t] = nint[W](0)
            ws[L.hbar + t - m] = nint[W](0)
    elif S == LM_U:
        if t < m:
            var acc = nint[W](0)
            for k in range(t if tri else 0, n):  # row t, ascending
                acc = _nd_add(acc, _nd_mul(r[t * wide + k], ws[L.dv + k]))
            ws[L.au + t] = acc
        else:
            ws[L.au + t] = _nd_mul(ws[L.c + t - m], ws[L.v + t - m])
        _lm_u_word(L, ws, t)
    elif S == LM_U_PART:
        ws[L.part + t] = _square_part(ws, L.u, m + n, t)
    elif S == LM_BETA:
        ws[BD_BB] = _parts(ws, L, m + n)
        comptime if START:
            ws[BD_NORMB] = ws[BD_BB]
        lsmr_step_of[KS_BD_BETA, W](ws, 0)
    elif S == LM_U_SCALE:
        var u = ws.words_from(L.u)
        ws[L.u + t] = cell_of[KC_SCALE, BD_IB, 0, W](ws, u, u, u, t)
    elif S == LM_V:
        var acc = nint[W](0)
        for i in range(t + 1 if tri else m):  # column t, ascending
            acc = _nd_add(acc, _nd_mul(r[i * wide + t], ws[L.u + i]))
        _lm_v_word[START, W](L, ws, t, acc)
    elif S == LM_V_PART:
        ws[L.part + t] = _square_part(ws, L.v, n, t)
    elif S == LM_ALFA:
        ws[BD_AA] = _parts(ws, L, n)
        lsmr_step_of[KS_BD_ALFA, W](ws, 0)
        comptime if START:
            lsmr_step_of[KS_LM_BEGIN, W](ws, 0)
            if not (ws[LM_NORMAR] > nint[W](0) and ws[LM_NORMAR] <= nhuge[W]()):
                ws[L.run] = nint[W](0)  # (x = 0 is the answer, or the words left the word's range)
        else:
            lsmr_step_of[KS_LM_ROTATE, W](ws, ws[L.it].count() + 1)
    elif S == LM_X:
        var v = ws.words_from(L.v)
        var h = ws.words_from(L.h)
        ws[L.v + t] = cell_of[KC_SCALE, BD_IA, 0, W](ws, v, v, v, t)
        ws[L.dv + t] = _nd_mul(ws[L.d + t], ws[L.v + t])
        comptime if START:
            ws[L.h + t] = ws[L.v + t]
        else:
            var hbar = ws.words_from(L.hbar)
            var x = ws.words_from(L.x)
            ws[L.hbar + t] = cell_of[KC_XPBY, LM_C1, 0, W](ws, hbar, h, h, t)
            ws[L.x + t] = cell_of[KC_AXPY, LM_C2, 0, W](ws, x, hbar, hbar, t)
            ws[L.h + t] = cell_of[KC_XPBY, LM_C3, 0, W](ws, h, v, v, t)
    elif S == LM_X_PART:
        ws[L.part + t] = _square_part(ws, L.x, n, t)
    else:
        # LM_TEST: scipy's rules; the iteration limit is one of them
        ws[BD_XX] = _parts(ws, L, n)
        var it = _nd_add(ws[L.it], nint[W](1))
        ws[L.it] = it
        lsmr_step_of[KS_LM_TEST, W](ws, it.count())
        if ws[BD_STATE] != nint[W](0):
            ws[L.run] = nint[W](0)


@always_inline
def lm_blocks_cell[S: Int, START: Bool, W: DType](L: LmLayout, h: PI, r: NumWords[W], sign: Num[W], ws: NumWords[W], t: Int):
    """`lm_cell` of rows in blocks, h their description (module note)."""
    comptime if S == LM_LOAD or S == LM_U or S == LM_V:
        if ws[L.run] == nint[W](0):
            return
        comptime if S == LM_LOAD:
            if t < L.m:
                var wide = shoot_row_words(h)
                ws[L.u + t] = _nd_mul(sign, r[t * wide + wide - 1])
            else:
                ws[L.u + t] = nint[W](0)
                ws[L.hbar + t - L.m] = nint[W](0)
        elif S == LM_U:
            if t < L.m:
                var dv = ws.words_from(L.dv).raw()
                ws[L.au + t] = shoot_row_along[False](h, r.raw(), dv, dv, t)
            else:
                ws[L.au + t] = _nd_mul(ws[L.c + t - L.m], ws[L.v + t - L.m])
            _lm_u_word(L, ws, t)
        else:
            _lm_v_word[START, W](L, ws, t, shoot_column_along(h, r.raw(), ws.words_from(L.u).raw(), 1, t))
    else:
        lm_cell[S, START, W](L, r, False, sign, ws, t)


# ---------------------------------------------------------------- the order


@always_inline
def lm_go[S: Int, START: Bool, SPREAD: Bool, W: DType, BLOCKS: Bool = False](L: LmLayout, r: NumWords[W], tri: Bool, sign: Num[W], ws: NumWords[W], h_at: Int = 0):
    """Stage S: its cells one after another in the calling thread, or (`SPREAD`, on the host) across the workers. BLOCKS (spread alone):
    rows in blocks, their description at h_at."""
    var count = lm_count[S](L)
    comptime if BLOCKS:
        # (host words: no kernel instantiates this arm, `lm_whole_kernel` is of rows in no blocks; tools/ops/check_metal_pointers.py)
        var h = PI(unsafe_from_address=h_at)

        def in_blocks(t: Int) {imm L, imm h, imm r, imm sign, imm ws}:
            lm_blocks_cell[S, START, W](L, h, r, sign, ws, t)

        var work = 4 * count
        comptime if S == LM_U or S == LM_V:
            work = L.m * shoot_row_words(h)
        host_parallelize(in_blocks, count, work)
    elif S == LM_V:
        if ws[L.run] == nint[W](0):
            return
        comptime if SPREAD:
            def block(b: Int) {imm L, imm r, imm tri, imm ws}:
                lm_v_block[START, W](L, r, tri, ws, b * LM_BLOCK, min(L.n, (b + 1) * LM_BLOCK))

            host_parallelize(block, (count + LM_BLOCK - 1) // LM_BLOCK, count * L.m)
        else:
            lm_v_block[START, W](L, r, tri, ws, 0, count)
    elif SPREAD:
        def unit(t: Int) {imm L, imm r, imm tri, imm sign, imm ws}:
            lm_cell[S, START, W](L, r, tri, sign, ws, t)

        var each = 4
        comptime if S == LM_U:
            each = L.n
        elif S == LM_U_PART:
            each = lp_width(L.m + L.n)
        host_parallelize(unit, count, count * each)
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            lm_cell[S, START, W](L, r, tri, sign, ws, t)


@always_inline
def lm_start[SPREAD: Bool, W: DType, BLOCKS: Bool = False](L: LmLayout, r: NumWords[W], tri: Bool, sign: Num[W], ws: NumWords[W], h_at: Int = 0):
    """beta u = [s r; 0], alfa v = A^T u. `lsmr_run` queues these stages in this order."""
    lm_go[LM_LOAD, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_U_PART, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_BETA, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_U_SCALE, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_V, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_V_PART, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_ALFA, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_X, True, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)


@always_inline
def lm_next[SPREAD: Bool, W: DType, BLOCKS: Bool = False](L: LmLayout, r: NumWords[W], tri: Bool, sign: Num[W], ws: NumWords[W], h_at: Int = 0):
    """One iteration."""
    lm_go[LM_U, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_U_PART, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_BETA, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_U_SCALE, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_V, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_V_PART, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_ALFA, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_X, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_X_PART, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)
    lm_go[LM_TEST, False, SPREAD, W, BLOCKS](L, r, tri, sign, ws, h_at)


# ---------------------------------------------------------------- the kernels


def lm_whole_kernel[W: DType](r: WPtr[W], ws: WPtr[W], n: Int32, m: Int32, tri: Int32, sign: Scalar[W], fresh: Int32, steps: Int32):
    """The solve carried on by at most `steps` iterations in one thread; `fresh`: from its start."""
    if _gid() != 0:
        return
    var L = LmLayout(Int(n), Int(m))
    var words = NumWords[W](ws)
    if fresh != Int32(0):
        lm_start[False, W](L, r, tri != Int32(0), sign, words)
    for _ in range(Int(steps)):  # over the iterations
        if words[L.run] == nint[W](0):
            return
        lm_next[False, W](L, r, tri != Int32(0), sign, words)


def lm_stage_kernel[S: Int, START: Bool, W: DType](r: WPtr[W], ws: WPtr[W], n: Int32, m: Int32, tri: Int32, sign: Scalar[W]):
    """Cell t of stage S on thread t."""
    var t = _gid()
    var L = LmLayout(Int(n), Int(m))
    if t < lm_count[S](L):
        lm_cell[S, START, W](L, r, tri != Int32(0), sign, ws, t)


def lm_blocks_kernel[S: Int, START: Bool, W: DType](h: PI, r: WPtr[W], ws: WPtr[W], n: Int32, m: Int32, sign: Scalar[W]):
    """Cell t of stage S on thread t, of rows in blocks."""
    var t = _gid()
    var L = LmLayout(Int(n), Int(m))
    if t < lm_count[S](L):
        lm_blocks_cell[S, START, W](L, h, r, sign, ws, t)


# ---------------------------------------------------------------- the solve


@fieldwise_init
struct LsmrAsk[W: DType](ImplicitlyCopyable, Movable):
    """scipy's lsmr's own keywords; `most` the iterations allowed (at least 1)."""

    var atol: Scalar[Self.W]
    var btol: Scalar[Self.W]
    var conlim: Scalar[Self.W]
    var most: Int


struct LsmrWords[W: DType](Movable):
    """One trust-region solve's words for its LSMR solves, made once: `head` what goes up and comes home."""

    var held: List[DeviceBuffer[Self.W]]  # a GPU library's
    var words: List[Scalar[Self.W]]       # a CPU library's
    var head: List[Scalar[Self.W]]

    def __init__(out self, n: Int, m: Int) raises:
        self.held = List[DeviceBuffer[Self.W]]()
        self.words = List[Scalar[Self.W]]()
        self.head = List[Scalar[Self.W]](length=LmLayout(n, m).dv, fill=nint[Self.W](0).w)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.words = List[Scalar[Self.W]](length=lm_words(n, m), fill=nint[Self.W](0).w)
        else:
            var ctx = _ctx()
            self.held.append(ctx.enqueue_create_buffer[Self.W](lm_words(n, m)))

    def _asked(mut self, L: LmLayout, ask: LsmrAsk[Self.W]):
        """Into a head of zeros: W's parameters, and the state of a solve that runs."""
        var conlim = Num[Self.W](ask.conlim)
        var ctol = tn_div(nint[Self.W](1), conlim) if conlim > nint[Self.W](0) else nint[Self.W](0)
        self.head[BD_ATOL] = ask.atol
        self.head[BD_BTOL] = ask.btol
        self.head[BD_CTOL] = ctol.w
        self.head[BD_LIMIT] = nint[Self.W](ask.most).w
        self.head[L.run] = nint[Self.W](1).w

    def solve(mut self, mut model: LsqModel[Self.W], src: LsqWords[Self.W], d_first: Int, c_first: Int, sign: Scalar[Self.W],
              ask: LsmrAsk[Self.W], x_first: Int) raises:
        """The least |[J diag(d); diag(c)] x - [sign r; 0]|, J and r the model's, d, c and x the n words of the solve's
        strip from `d_first`, `c_first` and `x_first` on: read and written where they lie (lane w1328: before, d and c went
        up in the head and x came home with every poll). Of the solve's own words the host sends up the first of the head
        (the tolerances, the state, x = 0) and reads the state's two every LM_POLL iterations; no vector comes home."""
        var n = model.n
        var L = LmLayout(n, model.m)
        for i in range(L.d):  # small-loop(over W, the state and the unknowns)
            self.head[i] = nint[Self.W](0).w
        self._asked(L, ask)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var ws = _at(self.words)
            var d = src.host_at(d_first)
            var c = src.host_at(c_first)
            var x = src.host_at(x_first)
            for i in range(L.d):  # small-loop(over the head)
                ws[i] = self.head[i]
            for k in range(n):  # small-loop(over the unknowns)
                ws[L.d + k] = d[unsafe_offset=k]
                ws[L.c + k] = c[unsafe_offset=k]
            self._iterate_host(model, L, sign)
            for k in range(n):  # small-loop(over the unknowns)
                x[unsafe_offset=k] = ws[L.x + k]
            _ = len(self.words)
        else:
            var ctx = _ctx()
            var ws = self.held[0].copy()
            var up = ws.create_sub_buffer[Self.W](0, L.d)
            var d_to = ws.create_sub_buffer[Self.W](L.d, n)
            var c_to = ws.create_sub_buffer[Self.W](L.c, n)
            var x_from = ws.create_sub_buffer[Self.W](L.x, n)
            var d_from = src.view(d_first, n)
            var c_from = src.view(c_first, n)
            var x_to = src.view(x_first, n)
            ctx.enqueue_copy(dst_buf=up, src_ptr=self.head.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_to, src_buf=d_from)
            ctx.enqueue_copy(dst_buf=c_to, src_buf=c_from)
            if len(model.blocks) > 0:  # (lane S2a: one length test a solve)
                var h = model.held_blocks[0].copy()
                self._iterate_device[True](ctx, model, L, sign, 2, Int(h.unsafe_ptr()))
                _ = h^  # (the solve's own buffer, held to its end)
            else:
                self._iterate_device(ctx, model, L, sign, 2)
            ctx.enqueue_copy(dst_buf=x_to, src_buf=x_from)
            _ = up^  # views: the solve's words and the strip outlive the next wait
            _ = d_to^
            _ = c_to^
            _ = x_from^
            _ = d_from^
            _ = c_from^
            _ = x_to^
            _ = ws^

    def _iterate_host(mut self, mut model: LsqModel[Self.W], L: LmLayout, sign: Scalar[Self.W]):
        """In a CPU library: the solve from the head, d and c in `words`, to its end."""
        var tri = model.tri
        var ws = NumWords[Self.W](_at(self.words).raw())
        var r = NumWords[Self.W](_at(model.t).raw())
        var ended = nint[Self.W](0)
        if len(model.blocks) > 0:  # (lane S2a: one length test a solve)
            var h_at = Int(model.blocks.unsafe_ptr())
            lm_start[True, Self.W, True](L, r, tri, sign, ws, h_at)
            while ws[L.run] != ended:  # driver-loop: over the iterations, each from the last
                lm_next[True, Self.W, True](L, r, tri, sign, ws, h_at)
            _ = len(model.blocks)
        elif lm_spreads(L.n, L.m, tri):
            lm_start[True, Self.W](L, r, tri, sign, ws)
            while ws[L.run] != ended:  # driver-loop: over the iterations, each from the last
                lm_next[True, Self.W](L, r, tri, sign, ws)
        else:
            lm_start[False, Self.W](L, r, tri, sign, ws)
            while ws[L.run] != ended:  # driver-loop: over the iterations, each from the last
                lm_next[False, Self.W](L, r, tri, sign, ws)
        _ = len(self.words)
        _ = len(model.t)

    def _iterate_device[BLOCKS: Bool = False](mut self, ctx: DeviceContext, mut model: LsqModel[Self.W], L: LmLayout, sign: Scalar[Self.W],
                                              polled: Int, h_at: Int = 0) raises:
        """In a GPU library: the solve from the head, d and c the caller queued, to its end; every LM_POLL iterations the
        `polled` words from the state on come home into `head` (2: whether it runs, and its iterations). BLOCKS: rows in
        blocks, their description the model's device words at h_at."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var n = L.n
            var m = L.m
            var tri = model.tri
            var spread = BLOCKS or lm_spreads(n, m, tri)
            var ws = self.held[0].copy()
            var t = model.held[_M_T].copy()
            var home = ws.create_sub_buffer[Self.W](L.run, polled)
            var flag = Int32(1 if tri else 0)
            var steps = max(1, min(LM_LAUNCH_WORDS // (_iteration_words(n, m, tri) + 8 * (m + n)), 1 << 30))
            var fresh = True
            if spread:
                _stage[LM_LOAD, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                _stage[LM_U_PART, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                _stage[LM_BETA, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                _stage[LM_U_SCALE, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                _stage[LM_V, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                _stage[LM_V_PART, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                _stage[LM_ALFA, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                _stage[LM_X, True, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
            var going = True
            while going:  # driver-loop: over the slices of the solve (each bounded, one read behind it)
                if spread:
                    for _ in range(LM_POLL):  # driver-loop: over the iterations queued before the next read
                        _stage[LM_U, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_U_PART, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_BETA, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_U_SCALE, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_V, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_V_PART, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_ALFA, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_X, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_X_PART, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                        _stage[LM_TEST, False, BLOCKS, Self.W](ctx, L, _raw(t), _raw(ws), flag, sign, h_at)
                else:
                    ctx.enqueue_function[lm_whole_kernel[Self.W]](
                        _raw(t), _raw(ws), Int32(n), Int32(m), flag, sign, Int32(1 if fresh else 0), Int32(steps),
                        grid_dim=(1, 1, 1), block_dim=(LSQ_TPB, 1, 1))
                fresh = False
                ctx.enqueue_copy(dst_ptr=_at(self.head).words_from(L.run).raw(), src_buf=home)
                ctx.synchronize()
                going = Num[Self.W](self.head[L.run]) != nint[Self.W](0)
            _ = home^
            _ = ws^
            _ = t^


def _stage[S: Int, START: Bool, BLOCKS: Bool, W: DType](ctx: DeviceContext, L: LmLayout, r: WPtr[W], ws: WPtr[W], tri: Int32, sign: Scalar[W],
                                                       h_at: Int) raises:
    """One launch, a thread a cell. A cell reads at most a row, a column or a chunk. BLOCKS: a stage that reads J or r takes the description
    at device h_at, the caller's own words."""
    comptime if BLOCKS and (S == LM_LOAD or S == LM_U or S == LM_V):
        var h = lsq_ints_at(h_at)
        ctx.enqueue_function[lm_blocks_kernel[S, START, W]](h, r, ws, Int32(L.n), Int32(L.m), sign,
                                                         grid_dim=(_grid(lm_count[S](L)), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    else:
        ctx.enqueue_function[lm_stage_kernel[S, START, W]](r, ws, Int32(L.n), Int32(L.m), tri, sign,
                                                        grid_dim=(_grid(lm_count[S](L)), 1, 1), block_dim=(LSQ_TPB, 1, 1))
