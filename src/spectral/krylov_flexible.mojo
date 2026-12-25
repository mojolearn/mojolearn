# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""gmres' TWO RELATIVES THAT KEEP VECTORS BETWEEN THEIR CYCLES (lane w740a, 2026-12-23), one body of both columns on
spectral/krylov.mojo's Arnoldi basis and small array: sparse.linalg's lgmres and gcrotmk, SciPy 1.18's algorithms
(scipy/sparse/linalg/_isolve/lgmres.py, _gcrotmk.py).

  lgmres   a gmres cycle of inner_m steps whose space is augmented by the last outer_k corrections of x (Baker, Jessup
           and Manteuffel, SIAM J. Matrix Anal. Appl. 26 (2005) 962)
  gcrotmk  a cycle of m steps preconditioned on the right, made orthogonal to k vectors C = A U of the cycles before
           (Hicken and Zingg, SIAM J. Sci. Comput. 32 (2010) 172). C lies in the first rows of the basis' buffer, before
           the Arnoldi vectors, so one matrix product orthogonalizes against both

The vectors kept are a ring: the oldest is overwritten in place, so their order in a sum is their slot, not their age.
ONE READ a step (the projected residual) and one a cycle, as gmres. The projected problem is solved by its Givens
triangle (SciPy: lstsq of the same triangle). The Gram-Schmidt, the stagnation test and the departures are spectral/
krylov.mojo's. SciPy's in-out lists outer_v and CU are `KeptVectors` (lane w844): read before the first cycle, taken after
the last.

The iterations are serial by nature; each operation is parallel. State: none."""
from gemm.contract import OP_NN, OP_NT, OP_TN
from spectral.krylov import (
    AR_C, AR_Q, AR_T, AR_V, AR_WV, GM_D, GM_R, GM_Y, KB_W, KB_X, KrylovAsk, KrylovOps, OF_A, PRE_JACOBI, PRE_NONE,
    RestartWatch, _arnoldi_column, _arnoldi_image, _cycle_start, _general_start, _left_range, _norm_word, _precondition,
    _small_array_words, _true_residual,
)
from spectral.krylov_cells import (
    KRY_EPS, KRY_HUGE, KW_WORDS,
    GA_STATE, GA_INV, GA_LEAD, GA_OUTER, GA_NX, GA_SX, GA_GAMMA, GA_RR, GA_T, GA_WORDS,
    KC_COPY, KC_ADD, KC_SCALE, KC_AXPY, KC_AXMY,
    KS_GM_START, KS_GM_ROTATE, KS_GM_SOLVE, KS_FG_HY, KS_FG_BY, KS_FG_YV, KS_FG_UNIT, KS_LG_YV, KS_LG_YO,
)
from x_decomp.eigh_tridiag_cells import tf_div, tf_fma, tf_mul, tf_sqrt

#: the buffers after gmres' own (spectral/krylov.mojo, to GM_D = 10)
comptime FG_H = 11  # the coefficients of a combination of the basis
comptime FG_S = 12  # ... of the kept vectors
comptime FG_U = 13  # the kept vectors: lgmres' corrections dx, gcrotmk's U
comptime FG_A = 14  # lgmres: (M) A dx; gcrotmk: the preconditioned vectors Z
comptime FG_DX = 15
comptime FG_AX = 16
comptime FG_E = 17  # gcrotmk, truncate='smallest'
comptime FG_N = 18


struct KeptVectors(Movable):
    """(lane w844) The vectors a call is given by the one before and leaves for the next: SciPy's outer_v (dx and its image)
    and CU (u and c = A u), oldest first, `count` rows of n words; the last `imaged` have their image, the others a row of
    zeros in `images`."""
    var count: Int
    var imaged: Int
    var vectors: List[Float32]
    var images: List[Float32]
    var want: Bool  # the caller asks for what is left
    var solved: Bool  # b was not 0 (SciPy leaves the list alone when it is)

    def __init__(out self):
        self.count = 0
        self.imaged = 0
        self.vectors = List[Float32]()
        self.images = List[Float32]()
        self.want = False
        self.solved = False

    def take[O: KrylovOps](mut self, mut ops: O, n: Int, held: Int, first: Int, images: Int, imaged: List[Bool]) raises:
        """What the solve holds: `held` rows of FG_U and of buffer `images` (-1: none), a ring whose oldest is `first`."""
        var u = List[Float32](length=max(held * n, 1), fill=Float32(0.0))
        var c = List[Float32](length=max(held * n, 1), fill=Float32(0.0))
        if held > 0:
            ops.fetch(FG_U, held * n, Int(u.unsafe_ptr()))
            if images >= 0:
                ops.fetch(images, held * n, Int(c.unsafe_ptr()))
        self.count = held
        self.imaged = 0
        self.vectors = List[Float32](capacity=held * n)
        self.images = List[Float32](capacity=held * n)
        for i in range(held):  # small-loop(the vectors kept, each copied whole)
            var at = (first + i) % held
            self.vectors.extend(Span(u)[at * n : (at + 1) * n])
            self.images.extend(Span(c)[at * n : (at + 1) * n])
            self.imaged = self.imaged + 1 if images >= 0 and imaged[at] else 0


def _newest_first_rows[O: KrylovOps](mut ops: O, buffer: Int, held: Int, stay: Int, n: Int) raises:
    """The newest `stay` of the `held` rows moved to the front, in their order."""
    for r in range(stay):  # driver-loop: over the vectors that stay
        ops.cells[KC_COPY, 0, 0](buffer, r * n, n, buffer, (held - stay + r) * n, buffer, (held - stay + r) * n)


def lgmres_steps(n: Int, inner: Int, outer: Int) -> Int:
    """The most columns of a cycle: a space of more than n vectors holds nothing new."""
    return min(inner + outer, n)


def lgmres_sizes(n: Int, inner: Int, outer: Int, stored: Bool, pre: Int) -> List[Int]:
    var steps = lgmres_steps(n, inner, outer)
    var held = max(outer, 1)
    var sizes: List[Int] = [
        KW_WORDS, n, (steps + 1) * n, n, steps + 1, n, _small_array_words(steps), n, n, steps + 1,
        n if pre == PRE_JACOBI else 1,
        steps + 1, held, held * n if outer > 0 else 1, held * n if outer > 0 and stored else 1, n, 1,
    ]
    return sizes^


def _rows_combined[O: KrylovOps](mut ops: O, dst: Int, rows: Int, coefficients: Int, count: Int, n: Int) raises:
    """dst = the sum of the first `count` rows (n words each) of buffer `rows` times the coefficients."""
    ops.product(dst, rows, coefficients, n, 1, count, OP_TN)


def lgmres_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut kept: KeptVectors) raises -> Int:
    """scipy.sparse.linalg.lgmres: x in buffer 1; answers SciPy's info. `kept`: outer_v, all of which the first cycle
    searches, and what the last one leaves."""
    comptime who = "lgmres"
    var rows = max(ask.outer, kept.count)
    var limit = lgmres_steps(n, ask.restart, rows)
    var norms = _general_start(ops, String(who), limit + 1, n, ask)
    if norms[0] == Float32(0.0):
        return 0
    kept.solved = True
    var bound = max(ask.atol, tf_mul(ask.rtol, norms[0]))
    var rnorm = norms[1]
    if rnorm <= bound:
        return 0
    var one = Float32(1.0)
    var factor = one
    var held = kept.count  # the corrections kept, and the slot the next one takes
    var slot = held % max(ask.outer, 1)
    var answer = ask.maxiter
    var small = List[Float32](length=GA_T + 1, fill=Float32(0.0))
    var words = List[Float32](length=GA_WORDS, fill=Float32(0.0))
    var imaged = List[Bool](length=max(rows, 1), fill=False)
    if held > 0:
        ops.put(FG_U, Int(kept.vectors.unsafe_ptr()), held * n)
        if ask.stored and kept.imaged > 0:
            ops.put(FG_A, Int(kept.images.unsafe_ptr()), held * n)
            for i in range(held - kept.imaged, held):  # small-loop(the vectors given)
                imaged[i] = True
        ops.read(words)
        words[GA_OUTER] = Float32(held)
        ops.load(KB_W, words, GA_WORDS)
    var watch = RestartWatch()
    for cycle in range(ask.maxiter):  # driver-loop: over the cycles, each made from the one before
        _cycle_start(ops, n, ask.pre)
        var steps = min(ask.restart + held, limit)
        var share = min(factor, tf_div(bound, rnorm))
        var start = Float32(0.0)
        var inner = Float32(0.0)
        var columns = 0
        for j in range(steps):  # driver-loop: over the space's vectors, each made from the one before
            var old = j if ask.front else j - ask.restart
            if old < 0 or old >= held:
                _arnoldi_image(ops, AR_V, 0 if ask.front and old == held else j * n, ask.pre, n)
            elif imaged[old]:
                ops.cells[KC_COPY, 0, 0](AR_WV, 0, n, FG_A, old * n, FG_A, old * n)
            else:
                _arnoldi_image(ops, FG_U, old * n, ask.pre, n)
            _arnoldi_column(ops, j + 1, j, n)
            ops.step[KS_GM_ROTATE](AR_Q, AR_C, j)
            ops.cells[KC_SCALE, GA_INV, 0](AR_V, (j + 1) * n, n, AR_WV, 0, AR_WV, 0)
            ops.read(small)
            columns = j + 1
            var state = small[GA_STATE]
            if not (state <= KRY_HUGE):
                raise _left_range(who, String(" in cycle ") + String(cycle + 1))
            start = _norm_word(small[GA_T])
            if start == Float32(0.0):
                raise Error("RuntimeError: Preconditioner returned a zero vector")
            inner = max(state, Float32(0.0))  # a breakdown (-1) solves the projected problem exactly
            if inner <= tf_mul(share, start):
                break
        ops.step[KS_GM_SOLVE](AR_Q, GM_Y, columns)
        ops.step[KS_LG_YV](AR_Q, FG_H, columns)
        _rows_combined(ops, FG_DX, AR_V, FG_H, columns, n)
        if held > 0:
            ops.step[KS_LG_YO](AR_Q, FG_S, columns)
            _rows_combined(ops, AR_T, FG_U, FG_S, held, n)
            ops.cells[KC_ADD, 0, 0](FG_DX, 0, n, AR_T, 0, AR_T, 0)
        ops.cells[KC_ADD, 0, 0](KB_X, 0, n, FG_DX, 0, FG_DX, 0)
        var changed = held > ask.outer  # more were given than are kept: the newest stay
        if changed:
            var stay = max(ask.outer - 1, 0)
            _newest_first_rows(ops, FG_U, held, stay, n)
            if ask.stored and ask.outer > 0:
                _newest_first_rows(ops, FG_A, held, stay, n)
            for r in range(stay):  # small-loop(the vectors that stay)
                imaged[r] = imaged[held - stay + r]
            held = stay
            slot = stay
        if ask.outer > 0:
            # dx / norm(dx), and with store_outer_Av its image V H y
            ops.dot(GA_NX, FG_DX, FG_DX, n)
            ops.step[KS_FG_UNIT](AR_Q, KB_W, 0)
            ops.cells[KC_SCALE, GA_SX, 0](FG_U, slot * n, n, FG_DX, 0, FG_DX, 0)
            if ask.stored:
                ops.step[KS_FG_HY](AR_Q, FG_H, columns)
                _rows_combined(ops, AR_T, AR_V, FG_H, columns + 1, n)
                ops.cells[KC_SCALE, GA_SX, 0](FG_A, slot * n, n, AR_T, 0, AR_T, 0)
        _true_residual(ops, n)
        ops.read(words)
        rnorm = _norm_word(words[GA_RR])
        if not (rnorm <= KRY_HUGE):
            raise _left_range(who, String(" in cycle ") + String(cycle + 1))
        if ask.outer > 0 and words[GA_NX] > Float32(0.0):
            imaged[slot] = ask.stored
            slot = (slot + 1) % ask.outer
            if held < ask.outer:
                held += 1
                changed = True
        if rnorm <= bound:
            answer = 0
            break
        if watch.stuck(words[GA_T]):
            break
        if changed:
            words[GA_OUTER] = Float32(held)
            ops.load(KB_W, words, GA_WORDS)
        if inner > tf_mul(share, start):
            factor = min(one, tf_mul(Float32(1.5), factor))
        else:
            factor = max(KRY_EPS, tf_mul(Float32(0.25), factor))
    if kept.want:
        kept.take(ops, n, held, slot if held == ask.outer else 0, FG_A if ask.stored and ask.outer > 0 else -1, imaged)
    return answer


def gcrotmk_keep(n: Int, k: Int) -> Int:
    """The vectors kept at most (SciPy keeps one with k = 0; more than n orthogonal ones do not exist)."""
    return min(max(k, 1), n)


def gcrotmk_steps(n: Int, m: Int, k: Int) -> Int:
    """The most rows of C and columns of a cycle together."""
    return min(gcrotmk_keep(n, k) + m, n + 1)


def gcrotmk_sizes(n: Int, m: Int, k: Int, smallest: Bool, pre: Int) -> List[Int]:
    var keep = gcrotmk_keep(n, k)
    var steps = gcrotmk_steps(n, m, k)
    var sizes: List[Int] = [
        KW_WORDS, n, (steps + 1) * n, n, steps + 1, n, _small_array_words(steps), n, n, steps + 1,
        n if pre == PRE_JACOBI else 1,
        steps + 1, keep, keep * n, steps * n if pre != PRE_NONE else 1, n, n,
        keep * keep if smallest else 1, keep * n if smallest else 1,
    ]
    return sizes^


def _orthogonal(g: List[Float32], held: Int, again: Bool, mut turn: List[Float32]) -> Int:
    """The rows T (stay x held) that make T C orthonormal for the rows C whose products C C^T are `g`: the Cholesky factor
    of g with the largest remaining product first (SciPy's pivoted QR of C^T), a row whose remainder is below 2^-10 of
    the first dropped with those after it. SciPy keeps the answer from last to first, and so does T. `again`: the pass
    that takes the first one's rounding out, in the order it finds."""
    var s = g.copy()
    var used = List[Bool](length=held, fill=False)
    var made = List[List[Float32]]()
    var top = Float32(0.0)
    for j in range(held):  # small-loop(the vectors given by the call before, each from the ones before it)
        var p = -1
        for i in range(held):
            if not used[i] and (p < 0 or (not again and s[i * held + i] > s[p * held + p])):
                p = i
        var size = s[p * held + p]
        if j == 0:
            top = size
        if not (size > tf_mul(top, Float32(9.5367431640625e-07))) or not (size <= KRY_HUGE):
            break
        used[p] = True
        var root = tf_sqrt(size)
        # row p less its parts along the rows made: its coefficients follow the same elimination as s
        var row = List[Float32](length=held, fill=Float32(0.0))
        row[p] = Float32(1.0)
        for i in range(len(made)):
            var part = Float32(0.0)
            for k in range(held):
                part = tf_fma(made[i][k], g[k * held + p], part)
            for k in range(held):
                row[k] = tf_fma(-part, made[i][k], row[k])
        for k in range(held):
            row[k] = tf_div(row[k], root)
        made.append(row^)
        for i in range(held):
            if used[i]:
                continue
            var share = tf_div(s[i * held + p], size)
            for k in range(held):
                if not used[k]:
                    s[i * held + k] = tf_fma(-share, s[p * held + k], s[i * held + k])
    turn = List[Float32](capacity=len(made) * held)
    for i in range(len(made)):
        ref row = made[i if again else len(made) - 1 - i]
        for k in range(held):
            turn.append(row[k])
    return len(made)


def _recycle[O: KrylovOps](mut ops: O, n: Int, kept: KeptVectors) raises -> Int:
    """CU as a call before left it: C = A U of the given vectors, in the basis' first rows, turned with U until C is
    orthonormal; answers how many are left."""
    var held = kept.count
    ops.put(FG_U, Int(kept.vectors.unsafe_ptr()), held * n)
    ops.put(AR_V, Int(kept.images.unsafe_ptr()), held * n)
    for i in range(held - kept.imaged):  # driver-loop: over the vectors given without their image
        ops.apply(OF_A, AR_V, i * n, FG_U, i * n)
    for again in range(2):  # small-loop(the turn and its correction)
        ops.product(FG_E, AR_V, AR_V, held, held, n, OP_NT)
        var g = List[Float32](length=held * held, fill=Float32(0.0))
        ops.fetch(FG_E, held * held, Int(g.unsafe_ptr()))
        var turn = List[Float32]()
        var stay = _orthogonal(g, held, again == 1, turn)
        if stay == 0:
            return 0
        ops.load(FG_E, turn, stay * held)
        ops.product(FG_N, FG_E, AR_V, stay, n, held, OP_NN)
        ops.cells[KC_COPY, 0, 0](AR_V, 0, stay * n, FG_N, 0, FG_N, 0)
        ops.product(FG_N, FG_E, FG_U, stay, n, held, OP_NN)
        ops.cells[KC_COPY, 0, 0](FG_U, 0, stay * n, FG_N, 0, FG_N, 0)
        held = stay
    return held


def gcrotmk_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut kept: KeptVectors) raises -> Int:
    """scipy.sparse.linalg.gcrotmk: x in buffer 1; answers SciPy's info (more than 0: the cycles made). `kept`: CU, onto
    whose images r is projected first, and what the last cycle leaves."""
    comptime who = "gcrotmk"
    var with_m = ask.pre != PRE_NONE
    var keep = gcrotmk_keep(n, ask.outer)
    var given = kept.count
    var ld = gcrotmk_steps(n, ask.restart, max(ask.outer, given)) + 1
    for s in range(1, given + 1):  # small-loop(the vectors given: the workspace of their products)
        ops.reserve(given, given, n)
        ops.reserve(s, n, given)
        ops.reserve(keep, n, s)
    var norms = _general_start(ops, String(who), ld, n, ask)
    if norms[0] == Float32(0.0):
        return 0
    kept.solved = True
    var bound = max(ask.atol, tf_mul(ask.rtol, norms[0]))
    var small = List[Float32](length=1, fill=Float32(0.0))
    var words = List[Float32](length=GA_WORDS, fill=Float32(0.0))
    var held = 0  # the vectors kept, and the slot the next one takes
    var slot = 0
    var start = norms[1]
    if given > 0:
        held = _recycle(ops, n, kept)
    if held > 0:
        # x += U (C r), and the residual of that x
        ops.product(FG_S, AR_V, GM_R, held, 1, n, OP_NN)
        _rows_combined(ops, AR_T, FG_U, FG_S, held, n)
        ops.cells[KC_ADD, 0, 0](KB_X, 0, n, AR_T, 0, AR_T, 0)
        _true_residual(ops, n)
        ops.read(words)
        start = _norm_word(words[GA_RR])
        if not (start <= KRY_HUGE):
            raise _left_range(who, String(" in the projection onto CU"))
        words[GA_LEAD] = Float32(held)
        ops.load(KB_W, words, GA_WORDS)
    var imaged = List[Bool](length=max(keep, given), fill=True)
    if start <= bound:
        if kept.want:
            kept.take(ops, n, held, 0, AR_V, imaged)
        return 0
    var answer = ask.maxiter
    var watch = RestartWatch()
    for cycle in range(ask.maxiter):  # driver-loop: over the cycles, each made from the one before
        # the Arnoldi vectors start behind C, from r / norm(r)
        ops.dot(GA_T, GM_R, GM_R, n)
        ops.step[KS_GM_START](AR_Q, KB_W, 0)
        ops.cells[KC_SCALE, GA_INV, 0](AR_V, held * n, n, GM_R, 0, GM_R, 0)
        var steps = min(ask.restart + max(ask.outer - held, 0), max(n - held, 1))
        var columns = 0
        for j in range(steps):  # driver-loop: over the cycle's vectors, each made from the one before
            if with_m:
                _precondition(ops, ask.pre, FG_A, j * n, AR_V, (held + j) * n, GM_D, n)
                _arnoldi_image(ops, FG_A, j * n, PRE_NONE, n)
            else:
                _arnoldi_image(ops, AR_V, (held + j) * n, PRE_NONE, n)
            _arnoldi_column(ops, held + j + 1, j, n)
            ops.step[KS_GM_ROTATE](AR_Q, AR_C, j)
            ops.cells[KC_SCALE, GA_INV, 0](AR_V, (held + j + 1) * n, n, AR_WV, 0, AR_WV, 0)
            ops.read(small)
            columns = j + 1
            if not (small[GA_STATE] <= KRY_HUGE):
                raise _left_range(who, String(" in cycle ") + String(cycle + 1))
            if small[GA_STATE] <= bound:  # (a breakdown is -1)
                break
        ops.step[KS_GM_SOLVE](AR_Q, GM_Y, columns)
        # ux = Z y - U (B y)
        if with_m:
            _rows_combined(ops, FG_DX, FG_A, GM_Y, columns, n)
        else:
            ops.step[KS_FG_YV](AR_Q, FG_H, columns)
            _rows_combined(ops, FG_DX, AR_V, FG_H, held + columns, n)
        if held > 0:
            ops.step[KS_FG_BY](AR_Q, FG_S, columns)
            _rows_combined(ops, AR_T, FG_U, FG_S, held, n)
            ops.cells[KC_ADD, 0, 0](FG_DX, 0, n, AR_T, 0, AR_T, 0)
        # cx = V H y = A ux, both over norm(cx)
        ops.step[KS_FG_HY](AR_Q, FG_H, columns)
        _rows_combined(ops, FG_AX, AR_V, FG_H, held + columns + 1, n)
        ops.dot(GA_NX, FG_AX, FG_AX, n)
        ops.step[KS_FG_UNIT](AR_Q, KB_W, 0)
        ops.cells[KC_SCALE, GA_SX, 0](FG_AX, 0, n, FG_AX, 0, FG_AX, 0)
        ops.cells[KC_SCALE, GA_SX, 0](FG_DX, 0, n, FG_DX, 0, FG_DX, 0)
        ops.dot(GA_GAMMA, FG_AX, GM_R, n)
        ops.cells[KC_AXMY, GA_GAMMA, 0](GM_R, 0, n, FG_AX, 0, FG_AX, 0)
        ops.cells[KC_AXPY, GA_GAMMA, 0](KB_X, 0, n, FG_DX, 0, FG_DX, 0)
        ops.dot(GA_RR, GM_R, GM_R, n)
        ops.read(words)
        var rnorm = _norm_word(words[GA_RR])
        if rnorm <= bound:
            # the updated residual met the bound: the true one, from which the next cycle starts if it does not
            _true_residual(ops, n)
            ops.read(words)
            rnorm = _norm_word(words[GA_RR])
        if not (rnorm <= KRY_HUGE):
            raise _left_range(who, String(" in cycle ") + String(cycle + 1))
        var done = rnorm <= bound
        var ends = done or watch.stuck(rnorm)
        if words[GA_NX] > Float32(0.0) and (kept.want or not ends):
            var at = held
            var before = held
            if held < keep:
                held += 1
            elif ask.smallest and keep > 1:
                _drop_smallest(ops, n, held, keep - 1, columns, ld)
                at = keep - 1
                held = keep
            elif held > keep:  # more were given than are kept: the newest stay
                _newest_first_rows(ops, AR_V, held, keep - 1, n)
                _newest_first_rows(ops, FG_U, held, keep - 1, n)
                at = keep - 1
                held = keep
            else:
                at = slot
                slot = (slot + 1) % keep
            if held != before:
                words[GA_LEAD] = Float32(held)
                ops.load(KB_W, words, GA_WORDS)
            ops.cells[KC_COPY, 0, 0](AR_V, at * n, n, FG_AX, 0, FG_AX, 0)
            ops.cells[KC_COPY, 0, 0](FG_U, at * n, n, FG_DX, 0, FG_DX, 0)
        if ends:
            answer = 0 if done else cycle + 1
            break
    if kept.want:
        kept.take(ops, n, held, slot if held == keep else 0, AR_V, imaged)
    return answer


def _drop_smallest[O: KrylovOps](mut ops: O, n: Int, keep: Int, stay: Int, columns: Int, ld: Int) raises:
    """truncate='smallest': C and U are turned to the left singular vectors of D = B R^-1 (keep x columns) of the largest
    `stay` singular values (E. de Sturler, SIAM J. Numer. Anal. 36 (1999) 864); here the eigenvectors of the small
    symmetric D D^T, by the Schur form eigs has. A turn is orthogonal, so C stays orthonormal and A U = C."""
    var q = List[Float32](length=ld * columns, fill=Float32(0.0))
    ops.fetch(AR_Q, ld * columns, Int(q.unsafe_ptr()))
    var d = List[Float32](length=keep * columns, fill=Float32(0.0))
    for i in range(keep):  # small-loop(the kept vectors, each a triangular solve of the projected problem)
        for c in range(columns):
            var row = q[c * ld + i]
            for l in range(c):
                row = tf_fma(-d[i * columns + l], q[c * ld + keep + l], row)
            var pivot = q[c * ld + keep + c]
            d[i * columns + c] = tf_div(row, pivot) if pivot != Float32(0.0) else Float32(0.0)
    var g = List[Float32](length=keep * keep, fill=Float32(0.0))
    for i in range(keep):  # small-loop(the kept vectors)
        for j in range(keep):
            var sum = Float32(0.0)
            for c in range(columns):
                sum = tf_fma(d[i * columns + c], d[j * columns + c], sum)
            g[i * keep + j] = sum
    var t = List[Float32]()
    var z = List[Float32]()
    ops.schur(keep, g, t, z)
    var order = List[Int]()
    for i in range(keep):  # small-loop(the kept vectors, largest first: insertion)
        order.append(i)
        var j = i
        while j > 0 and t[order[j] * (keep + 1)] > t[order[j - 1] * (keep + 1)]:
            order.swap_elements(j, j - 1)
            j -= 1
    var e = List[Float32](length=keep * keep, fill=Float32(0.0))
    for r in range(stay):  # small-loop(the vectors that stay)
        for i in range(keep):
            e[r * keep + i] = z[i * keep + order[r]]
    ops.load(FG_E, e, keep * keep)
    ops.product(FG_N, FG_E, AR_V, stay, n, keep, OP_NN)
    ops.cells[KC_COPY, 0, 0](AR_V, 0, stay * n, FG_N, 0, FG_N, 0)
    ops.product(FG_N, FG_E, FG_U, stay, n, keep, OP_NN)
    ops.cells[KC_COPY, 0, 0](FG_U, 0, stay * n, FG_N, 0, FG_N, 0)
