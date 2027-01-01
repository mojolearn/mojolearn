# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR-EXT FAMILY ON THE HOST COLUMN (lane w550-a4): `LxHost`, x_linear/linext_column.mojo's `LxColumn` over
two host arenas, every operation the units the device launches (x_linear/linext_device.mojo), run across the host's
workers (`host_parallelize`: LX_HOST_CHUNK light units a task, one heavy unit a task: a subset's solve, a trial, a
multi-task problem; `host_items`, a range of units a core, for the split statistics and Gram cells, each a pass over the
rows), calling the same bodies, so every word is the device's. X, y and the weights are read in place from
the caller's words (no copy). No accelerator import. No module state."""
from std.memory import unsafe_memcpy
from core.host_column import host_items
from core.host_parallel import host_parallelize
from x_decomp.ops import FP, IP, ld, st, fs, fabs
from x_decomp.cells import omp_row_path
from x_linear.team import team_at, team_work
from x_linear.linext_column import LxColumn
from x_linear.linext_cells import (
    lx_split_words, lx_stats_cell, lx_gram_cell, lx_gram_cells, lx_predict_cell, lx_subset_draw, lx_combination,
    lx_subset_lstsq, lx_subset_scratch, lx_trial_eval, lx_trial_loss, lx_block_r, lx_stack_solve, lx_count_le_cell,
    ts_mean_cell, ts_norm_cell, ts_fold_cell, ts_update, lx_intercept_cell, lx_transpose_cell, lx_omp_mse_cell,
    lx_mt_grid_cell, lx_sb_g, lx_sb_xty,
)
from x_linear.linext_mt import MtLayout, mt_problem

comptime LX_HOST_CHUNK = 256
#: rows one task of an order statistic's count reads
comptime LX_COUNT_CHUNK = 65536


@always_inline
def _tasks(units: Int, chunk: Int) -> Int:
    return max((units + chunk - 1) // chunk, 0)


struct LxHost(LxColumn):
    """One host run: the arenas and the caller's X (n x d), y (n x T; 0: none) and weights (0: none)."""
    var arena: List[Float32]
    var iarena: List[Int32]
    var x: Int
    var y: Int
    var sw: Int
    var n: Int
    var tn: Int
    var has_w: Bool
    var stand_in: List[Float32]

    def __init__(out self, x: Int, y: Int, sw: Int, n: Int, tn: Int):
        self.arena = List[Float32]()
        self.iarena = List[Int32]()
        self.x = x
        self.y = y
        self.sw = sw
        self.n = n
        self.tn = tn
        self.has_w = sw != 0
        # a word no cell reads (y or the weights absent): the pointers stay valid
        self.stand_in = List[Float32](length=1, fill=Float32(0))

    @always_inline
    def _f(self) -> FP:
        return FP(unsafe_from_address=Int(self.arena.unsafe_ptr()))

    @always_inline
    def _i(self) -> IP:
        return IP(unsafe_from_address=Int(self.iarena.unsafe_ptr()))

    @always_inline
    def _xp(self) -> FP:
        return FP(unsafe_from_address=self.x)

    @always_inline
    def _yp(self) -> FP:
        return FP(unsafe_from_address=self.y if self.y != 0 else Int(self.stand_in.unsafe_ptr()))

    @always_inline
    def _wp(self) -> FP:
        return FP(unsafe_from_address=self.sw if self.sw != 0 else Int(self.stand_in.unsafe_ptr()))

    def begin(mut self, words: Int, iwords: Int) raises:
        self.arena = List[Float32](length=max(words, 1), fill=Float32(0))
        self.iarena = List[Int32](length=max(iwords, 1), fill=Int32(0))

    def put(mut self, dst: Int, values: List[Float32]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self._f().unsafe_offset(dst), src=values.unsafe_ptr(), count=len(values))

    def put_word(mut self, dst: Int, word: Int, count: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=self._f().unsafe_offset(dst), src=FP(unsafe_from_address=word), count=count)

    def put_i(mut self, dst: Int, values: List[Int32]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self._i().unsafe_offset(dst), src=values.unsafe_ptr(), count=len(values))

    def fetch(mut self, src: Int, count: Int) raises -> List[Float32]:
        var out = List[Float32](length=max(count, 0), fill=Float32(0))
        if count > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(), src=self._f().unsafe_offset(src), count=count)
        return out^

    def stats(mut self, splits: Int, d: Int, tn: Int, center: Bool, sb: Int, roles: Int) raises:
        var f = self._f()
        var x = self._xp()
        var y = self._yp()
        var sw = self._wp()
        var hw = self.has_w
        var n = self.n
        var per = d + tn + 2
        var units = splits * per

        def cell(u: Int) {imm f, imm x, imm y, imm sw, imm hw, imm n, imm d, imm tn, imm center, imm sb, imm roles,
                          imm per}:
            var s = u // per  # one (split, statistic): a pass over the rows
            lx_stats_cell(x, y, sw, hw, f.unsafe_offset(roles), n, d, tn, center, f, sb, s, u - s * per)

        host_items(cell, units, 4 * units * n)

    def gram(mut self, splits: Int, d: Int, tn: Int, tmajor: Bool, sb: Int, roles: Int) raises:
        var f = self._f()
        var x = self._xp()
        var y = self._yp()
        var sw = self._wp()
        var hw = self.has_w
        var n = self.n
        var per = lx_gram_cells(d, tn)
        var units = splits * per

        def cell(u: Int) {imm f, imm x, imm y, imm sw, imm hw, imm n, imm d, imm tn, imm tmajor, imm sb, imm roles,
                          imm per}:
            var s = u // per  # one (split, cell): a pass over the rows
            lx_gram_cell(x, y, sw, hw, f.unsafe_offset(roles), n, d, tn, tmajor, f, sb, s, u - s * per)

        host_items(cell, units, 4 * units * n)

    def omp(mut self, g: Int, q: Int, rows: Int, k: Int, nnz: Int, tol: Float32, norms: Int, steps: Int, w: Int,
            scr: Int, path: Int, na: Int) raises:
        var f = self._f()

        def task(r: Int) {imm f, imm g, imm q, imm k, imm nnz, imm tol, imm norms, imm steps, imm w, imm scr,
                          imm path, imm na}:
            var norm2 = ld(f, norms + r) if tol >= Float32(0) else Float32(0)
            st(f, na + r, omp_row_path[True](f.unsafe_offset(g), f.unsafe_offset(q), f.unsafe_offset(w), f.unsafe_offset(scr), r, k, nnz, tol, norm2, f.unsafe_offset(path), steps))

        # each step: the k correlations over the atoms held, the factor's new row, two triangular solves
        host_parallelize(task, rows, rows * nnz * (nnz + 1) * (k + 2 * nnz))

    def mt(mut self, problems: Int, desc: Int, roles: Int, sb: Int, ro: Int, po: Int, mo: Int, a_n: Int, f_n: Int,
           d: Int, tn: Int, max_iter: Int, tol: Float32, center: Bool) raises:
        var f = self._f()
        var ip = self._i()
        var x = self._xp()
        var y = self._yp()
        var n = self.n
        var lay = MtLayout(n, d, tn, sb, ro, po, mo, a_n, f_n, max_iter, tol, center)
        # a team of one per problem: its slots and one row buffer of n words (x_linear/team.mojo `team_work`)
        var tw = team_work(n, 1, 0)
        var scratch = List[Float32](length=max(problems * tw, 1), fill=Float32(0))
        var sp = FP(unsafe_from_address=Int(scratch.unsafe_ptr()))

        var sw = self._wp()
        var hw = self.has_w

        def task(p: Int) {imm f, imm ip, imm x, imm y, imm sw, imm hw, imm n, imm lay, imm tw, imm sp, imm roles,
                          imm desc}:
            var t = team_at(0, 1, sp.unsafe_offset(p * tw), n, 1, 0)
            mt_problem(t, x, y, sw, hw, f.unsafe_offset(roles), f, ip.unsafe_offset(desc), lay, p)

        host_parallelize(task, problems)
        _ = len(scratch)  # read through `sp` by the tasks above

    def predict(mut self, d: Int, tn: Int, coef: Int, intercept: Int, dst: Int) raises:
        var f = self._f()
        var x = self._xp()
        var y_out = FP(unsafe_from_address=dst)
        var units = self.n * tn

        def task(k: Int) {imm f, imm x, imm y_out, imm d, imm tn, imm coef, imm intercept, imm units}:
            for u in range(k * LX_HOST_CHUNK, min((k + 1) * LX_HOST_CHUNK, units)):  # the task's (row, target)
                lx_predict_cell(x, f.unsafe_offset(coef), f.unsafe_offset(intercept), d, tn, u, y_out)

        host_parallelize(task, _tasks(units, LX_HOST_CHUNK), 2 * units * d)

    def draw(mut self, units: Int, seed: UInt64, stream0: Int, m: Int, comb: Bool, idx: Int) raises:
        var ip = self._i()
        var n = self.n

        def task(u: Int) {imm ip, imm n, imm seed, imm stream0, imm m, imm comb, imm idx}:
            if comb:
                lx_combination(n, m, u, ip, idx + u * m)
            else:
                lx_subset_draw(seed, UInt64(stream0 + u), n, m, ip, idx + u * m)

        # an element: the binomials of the rows passed over, or a permutation's walk and its place in the sorted subset
        host_parallelize(task, units, units * m * (4 * (n + m) if comb else 128 + m))

    def subsets(mut self, units: Int, m: Int, idx: Int, d: Int, tn: Int, intercept: Bool, scr: Int, dst: Int) raises:
        var f = self._f()
        var ip = self._i()
        var x = self._xp()
        var y = self._yp()
        var sw = self._wp()
        var hw = self.has_w
        var p = d + 1 if intercept else d
        var per = lx_subset_scratch(m, p, tn)

        def task(u: Int) {imm f, imm ip, imm x, imm y, imm sw, imm hw, imm m, imm idx, imm d, imm tn, imm intercept,
                          imm scr, imm dst, imm p, imm per}:
            lx_subset_lstsq(x, y, sw, hw, ip, idx + u * m, m, d, tn, intercept, f, scr + u * per, f, dst + u * p * tn)

        host_parallelize(task, units, 4 * units * m * p * (p + tn))

    def trials(mut self, units: Int, d: Int, tn: Int, intercept: Bool, coef: Int, squared: Bool, thr: Float32,
               res: Int) raises:
        var f = self._f()
        var x = self._xp()
        var y = self._yp()
        var sw = self._wp()
        var hw = self.has_w
        var n = self.n
        var p = d + 1 if intercept else d

        def task(u: Int) {imm f, imm x, imm y, imm sw, imm hw, imm n, imm d, imm tn, imm intercept, imm coef,
                          imm squared, imm thr, imm res, imm p}:
            lx_trial_eval(x, y, sw, hw, n, d, tn, intercept, f, coef + u * p * tn, squared, thr, f, res + 2 * u)

        host_parallelize(task, units, units * n * tn * (2 * d + 8))

    def mask(mut self, d: Int, tn: Int, intercept: Bool, coef: Int, squared: Bool, thr: Float32, mask: Int) raises:
        var f = self._f()
        var x = self._xp()
        var y = self._yp()
        var n = self.n

        def task(k: Int) {imm f, imm x, imm y, imm n, imm d, imm tn, imm intercept, imm coef, imm squared, imm thr,
                          imm mask}:
            for i in range(k * LX_HOST_CHUNK, min((k + 1) * LX_HOST_CHUNK, n)):  # the task's rows
                var keep = lx_trial_loss(x, y, n, d, tn, intercept, f, coef, squared, i) <= thr
                st(f, mask + i, Float32(1) if keep else Float32(0))

        host_parallelize(task, _tasks(n, LX_HOST_CHUNK), n * tn * (2 * d + 8))

    def blocks(mut self, blocks: Int, rows: Int, d: Int, tn: Int, intercept: Bool, mask: Int, scr: Int,
               stack: Int) raises:
        var f = self._f()
        var x = self._xp()
        var y = self._yp()
        var sw = self._wp()
        var hw = self.has_w
        var n = self.n
        var p = d + 1 if intercept else d
        var cols = p + tn
        var per = rows * cols + p + 1

        def task(b: Int) {imm f, imm x, imm y, imm sw, imm hw, imm n, imm rows, imm d, imm tn, imm intercept,
                          imm mask, imm scr, imm stack, imm p, imm cols, imm per}:
            lx_block_r(x, y, sw, hw, f.unsafe_offset(mask), n, b * rows, rows, d, tn, intercept, f, scr + b * per, f,
                       stack + b * p * cols)

        host_parallelize(task, blocks, 4 * n * p * cols)

    def stack_solve(mut self, blocks: Int, p: Int, tn: Int, stack: Int, scr: Int, dst: Int) raises:
        var f = self._f()
        lx_stack_solve(f.unsafe_offset(stack), blocks, p, tn, f, scr, f, dst)

    def count_le(mut self, src: Int, count: Int, center: Float32, absdev: Bool, key: UInt32) raises -> Int:
        var v = self._yp() if src < 0 else self._f().unsafe_offset(src)
        var tasks = _tasks(count, LX_COUNT_CHUNK)
        var parts = List[Int](length=max(tasks, 1), fill=0)
        var pp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(parts.unsafe_ptr()))

        def task(k: Int) {imm v, imm count, imm center, imm absdev, imm key, imm pp}:
            pp[unsafe_offset=k] = lx_count_le_cell(v, count, center, absdev, key, k * LX_COUNT_CHUNK, (k + 1) * LX_COUNT_CHUNK)

        host_parallelize(task, tasks, 4 * count)
        var total = 0
        for k in range(tasks):  # the chunks' integer counts (exact in any order)
            total += parts[k]
        return total

    def kth_key(mut self, src: Int, count: Int, center: Float32, absdev: Bool, k: Int) raises -> UInt32:
        var lo = UInt32(0)
        var hi = UInt32(0xFFFFFFFF)
        while lo < hi:  # the key's 32 halvings (each from the count before it)
            var mid = lo + (hi - lo) // 2
            if self.count_le(src, count, center, absdev, mid) >= k + 1:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def ts_mean(mut self, nsub: Int, p: Int, sol: Int, med: Int) raises:
        var f = self._f()

        def task(c: Int) {imm f, imm nsub, imm p, imm sol, imm med}:
            st(f, med + c, ts_mean_cell(f.unsafe_offset(sol), nsub, p, c))

        host_parallelize(task, p, 8 * nsub * p)

    def ts_step(mut self, nsub: Int, p: Int, sol: Int, med: Int, norms: Int, folds: Int, nxt: Int) raises -> Float32:
        var f = self._f()

        def norm_task(k: Int) {imm f, imm nsub, imm p, imm sol, imm med, imm norms}:
            for u in range(k * LX_HOST_CHUNK, min((k + 1) * LX_HOST_CHUNK, nsub)):  # the task's solutions
                st(f, norms + u, ts_norm_cell(f.unsafe_offset(sol), f.unsafe_offset(med), p, u))

        host_parallelize(norm_task, _tasks(nsub, LX_HOST_CHUNK), 4 * nsub * p)

        def fold_task(c: Int) {imm f, imm nsub, imm p, imm sol, imm med, imm norms, imm folds}:
            st(f, folds + c, ts_fold_cell(f.unsafe_offset(sol), f.unsafe_offset(med), f.unsafe_offset(norms), nsub, p, c))

        host_parallelize(fold_task, 2 * p + 2, 8 * (p + 1) * nsub)
        return ts_update(f.unsafe_offset(med), f.unsafe_offset(folds), nsub, p, f.unsafe_offset(nxt))

    def copy_words(mut self, src: Int, dst: Int, count: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=self._f().unsafe_offset(dst), src=self._f().unsafe_offset(src), count=count)

    def intercepts(mut self, sb: Int, s: Int, d: Int, tn: Int, w: Int, feature_major: Bool, dst: Int) raises:
        var f = self._f()

        def task(t: Int) {imm f, imm sb, imm s, imm d, imm tn, imm w, imm feature_major, imm dst}:
            st(f, dst + t, lx_intercept_cell(f, sb, s, d, tn, f, w, feature_major, t))

        host_parallelize(task, tn, 4 * tn * d)

    def transpose(mut self, src: Int, rows: Int, cols: Int, dst: Int) raises:
        var f = self._f()
        var units = rows * cols

        def task(k: Int) {imm f, imm src, imm rows, imm cols, imm dst, imm units}:
            for u in range(k * LX_HOST_CHUNK, min((k + 1) * LX_HOST_CHUNK, units)):  # the task's words
                lx_transpose_cell(f.unsafe_offset(src), rows, cols, f.unsafe_offset(dst), u)

        host_parallelize(task, _tasks(units, LX_HOST_CHUNK), 4 * units)

    def omp_folds(mut self, first: Int, count: Int, sb: Int, d: Int, nnz: Int, steps: Int, w: Int, scr: Int,
                  path: Int, na: Int) raises:
        var f = self._f()

        def task(r: Int) {imm f, imm first, imm sb, imm d, imm nnz, imm steps, imm w, imm scr, imm path, imm na}:
            var base = sb + (first + r) * lx_split_words(d, 1)
            st(f, na + r, omp_row_path[True](f.unsafe_offset(base).unsafe_offset(lx_sb_g(d, 1)), f.unsafe_offset(base).unsafe_offset(lx_sb_xty(d, 1)), f.unsafe_offset(w).unsafe_offset(r * d),
                                             f.unsafe_offset(scr).unsafe_offset(r * (d * d + 3 * d)), 0, d, nnz, Float32(-1), Float32(0),
                                             f.unsafe_offset(path).unsafe_offset(r * steps * d), steps))

        host_parallelize(task, count, count * nnz * (nnz + 1) * (d + 2 * nnz))

    def omp_mse(mut self, folds: Int, steps: Int, sb: Int, roles: Int, d: Int, path: Int, na: Int, mse: Int) raises:
        var f = self._f()
        var x = self._xp()
        var y = self._yp()
        var n = self.n

        def task(u: Int) {imm f, imm x, imm y, imm n, imm steps, imm sb, imm roles, imm d, imm path, imm na, imm mse}:
            var s = u // steps
            var step = u - s * steps
            st(f, mse + u, lx_omp_mse_cell(x, y, f.unsafe_offset(roles), n, d, f, sb, s, f, path + s * steps * d, step,
                                           ld(f, na + s)))

        host_parallelize(task, folds * steps, 2 * folds * steps * n * d)

    def grid(mut self, ratios: Int, a_n: Int, eps: Float32, sb: Int, s_all: Int, d: Int, tn: Int, ro: Int,
             ao: Int) raises:
        var f = self._f()

        def task(u: Int) {imm f, imm a_n, imm eps, imm sb, imm s_all, imm d, imm tn, imm ro, imm ao}:
            var r = u // a_n
            st(f, ao + u, lx_mt_grid_cell(f, sb, s_all, d, tn, ro, r, a_n, u - r * a_n, eps))

        host_parallelize(task, ratios * a_n, ratios * a_n * (2 * d * (tn + 8) + 64))
