# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COLUMN OF THE LINEAR-EXT FAMILY (lane w550-a4): the operations its fits and predictions run, each a launch of
independent units over one float32 arena and one int32 arena (offsets in words), calling the bodies of
x_linear/linext_cells.mojo, x_linear/linext_mt.mojo and x_decomp/cells.mojo `omp_row_path`. Two columns implement it:
x_linear/linext_host.mojo `LxHost` (the units across the host's workers, X / y / weights read in place) and
x_linear/linext_device.mojo `LxDevice` (one thread a unit, one block a multi-task problem, on the family's process
context). The drivers (x_linear/linext_run.mojo) are written once over this trait: the same sequence of the same units
on every column, so the same words (the signal family's CspColumn form, signal/csp.mojo).

THE COLUMN'S DATA: the n x d float32 X, the n x T float32 y (absent for a prediction) and the n sample weights (absent:
`has_w` False) of one call, given at construction."""


trait LxColumn(Movable):
    def begin(mut self, words: Int, iwords: Int) raises:
        """Allocate the float32 arena (`words`, zeroed) and the int32 arena (`iwords`, zeroed); take X, y and the
        weights in."""
        ...

    def put(mut self, dst: Int, values: List[Float32]) raises:
        """A few host words into the float arena (a plan's constants: the roles, a grid, the l1_ratios)."""
        ...

    def put_word(mut self, dst: Int, word: Int, count: Int) raises:
        """The caller's `count` words into the float arena, from the host address `word` or, on a device column, the slot
        a hand-off word names (core/fold_x_device.mojo `fold_x_fill`)."""
        ...

    def put_i(mut self, dst: Int, values: List[Int32]) raises:
        """A few host words into the int arena (problem descriptors)."""
        ...

    def fetch(mut self, src: Int, count: Int) raises -> List[Float32]:
        """A few float arena words back (a decision on the model's structure, or the fitted words)."""
        ...

    def stats(mut self, splits: Int, d: Int, tn: Int, center: Bool, sb: Int, roles: Int) raises:
        """Every split's means, weight sum and row count (`lx_stats_cell`), one unit per (split, statistic)."""
        ...

    def gram(mut self, splits: Int, d: Int, tn: Int, tmajor: Bool, sb: Int, roles: Int) raises:
        """Every split's G, X'Y and target norms (`lx_gram_cell`), one unit per (split, cell)."""
        ...

    def omp(mut self, g: Int, q: Int, rows: Int, k: Int, nnz: Int, tol: Float32, norms: Int, steps: Int, w: Int,
            scr: Int, path: Int, na: Int) raises:
        """The OMP pursuit of `rows` right-hand sides on the k x k Gram at g (`omp_row_path`), one unit per row: q the
        rows' correlations (rows x k), norms their squared norms (read with tol >= 0), w the codes (rows x k), scr the
        scratch (rows x (k*k + 3k)), path the per-step codes (rows x steps x k; steps 0: none), na the active counts."""
        ...

    def mt(mut self, problems: Int, desc: Int, roles: Int, sb: Int, ro: Int, po: Int, mo: Int, a_n: Int, f_n: Int,
           d: Int, tn: Int, max_iter: Int, tol: Float32, center: Bool) raises:
        """The multi-task path problems (x_linear/linext_mt.mojo `mt_problem`): one team (block) per problem."""
        ...

    def predict(mut self, d: Int, tn: Int, coef: Int, intercept: Int, dst: Int) raises:
        """X @ coef' + intercept (`lx_predict_cell`) into the caller's host words at address dst (n x T), one unit per
        (row, target); coef (T x d) and intercept (T) are arena words."""
        ...

    def draw(mut self, units: Int, seed: UInt64, stream0: Int, m: Int, comb: Bool, idx: Int) raises:
        """`units` subsets of m rows into the int arena at idx (m words each): unit u the rank-u combination in
        lexicographic order (`comb`) or the first m words of stream stream0 + u's permutation (`lx_subset_draw`)."""
        ...

    def subsets(mut self, units: Int, m: Int, idx: Int, d: Int, tn: Int, intercept: Bool, scr: Int, dst: Int) raises:
        """Each subset's least squares (`lx_subset_lstsq`), one unit per subset: p x T words each at dst."""
        ...

    def trials(mut self, units: Int, d: Int, tn: Int, intercept: Bool, coef: Int, squared: Bool, thr: Float32,
               res: Int) raises:
        """Each RANSAC trial's inlier count and score (`lx_trial_eval`), one unit per trial: two words each at res."""
        ...

    def mask(mut self, d: Int, tn: Int, intercept: Bool, coef: Int, squared: Bool, thr: Float32, mask: Int) raises:
        """One model's inlier mask over the rows (1.0 / 0.0 at mask), one unit per row (`lx_trial_loss`)."""
        ...

    def blocks(mut self, blocks: Int, rows: Int, d: Int, tn: Int, intercept: Bool, mask: Int, scr: Int,
               stack: Int) raises:
        """The consensus refit's first stage (`lx_block_r`), one unit per block of `rows` rows."""
        ...

    def stack_solve(mut self, blocks: Int, p: Int, tn: Int, stack: Int, scr: Int, dst: Int) raises:
        """The second stage (`lx_stack_solve`): ONE unit, the stacked blocks' p x p factor (blocks * p rows)."""
        ...

    def kth_key(mut self, src: Int, count: Int, center: Float32, absdev: Bool, k: Int) raises -> UInt32:
        """The order key of the k-th smallest (0-based) of the words (the arena's at src, or y's n T words for src < 0;
        |v - center| with `absdev`): the 32-bit keys halved 32 times by how many of the words have a key at or below the
        middle one (`lx_count_le_cell` over chunks, the chunks' counts summed exactly)."""
        ...

    def ts_mean(mut self, nsub: Int, p: Int, sol: Int, med: Int) raises:
        """The solutions' mean (`ts_mean_cell`), one unit per coordinate."""
        ...

    def ts_step(mut self, nsub: Int, p: Int, sol: Int, med: Int, norms: Int, folds: Int, nxt: Int) raises -> Float32:
        """One modified Weiszfeld step: the distances (one unit per solution), the folds (one unit per sum), the update
        (`ts_update`, one unit) into nxt; returns the squared change (one word back: the driver's stop test)."""
        ...

    def copy_words(mut self, src: Int, dst: Int, count: Int) raises:
        """count arena words from src to dst (no arithmetic)."""
        ...

    def intercepts(mut self, sb: Int, s: Int, d: Int, tn: Int, w: Int, feature_major: Bool, dst: Int) raises:
        """Split s's intercepts ym_t - xm . W[:, t] (`lx_intercept_cell`) into dst, one unit per target."""
        ...

    def transpose(mut self, src: Int, rows: Int, cols: Int, dst: Int) raises:
        """dst = src' (src rows x cols; `lx_transpose_cell`), one unit per word."""
        ...

    def omp_folds(mut self, first: Int, count: Int, sb: Int, d: Int, nnz: Int, steps: Int, w: Int, scr: Int,
                  path: Int, na: Int) raises:
        """One OMP pursuit of the one target on each split first .. first + count - 1, on that split's own Gram and X'y
        (`omp_row_path`, no tolerance), one unit per split: codes d words each at w, the path steps x d words each,
        the active counts at na."""
        ...

    def omp_mse(mut self, folds: Int, steps: Int, sb: Int, roles: Int, d: Int, path: Int, na: Int, mse: Int) raises:
        """Each fold's held-out mean squared error at each path step (`lx_omp_mse_cell`), one unit per (fold, step)."""
        ...

    def grid(mut self, ratios: Int, a_n: Int, eps: Float32, sb: Int, s_all: Int, d: Int, tn: Int, ro: Int,
             ao: Int) raises:
        """The multi-task alpha grid of every l1_ratio (`lx_mt_grid_cell`), one unit per (ratio, alpha)."""
        ...
