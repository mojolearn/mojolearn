# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the Monte Carlo pricing and risk family (lane nf-montecarlo, 2026-12-01): every unit (option,
path, scenario, sample) is independent, so the units are split into contiguous ranges across the host cores
(`host_parallelize`, the caller's floating-point environment on every task) and each task runs the same unit bodies the
device kernels run (mcrisk/kernels.mojo). The reductions run the same levels and passes as the device column, each
level split across the cores. The words do not depend on the split."""
from std.sys.info import num_physical_cores
from core.host_parallel import host_parallelize
from mcrisk.arith import FPtr, IPtr, LPtr, UPtr
from mcrisk.dispatch import mc_word, mc_real, mc_f32, mc_fptr, mc_iptr
from mcrisk.kendall_merge import (
    KM_BLOCK, KM_SUMS, KM_TIES_A, KM_TIES_B, KM_TIES_BOTH, MCRISK_KENDALL_MERGED, km_block_unit, km_chunks, km_counted, km_load_unit,
    km_merge_unit, km_ties_unit, km_total_unit,
)
from mcrisk.units import bs_unit, iv_unit
from mcrisk.reduce import (
    tree_rows_next, tree_region_b, tree_scratch_words, tree_level_unit, select_chunks, select_init_unit,
    select_hist_unit, select_merge_unit, select_pick_unit, select_tail_unit, MC_SELECT_BINS,
)
from mcrisk.risk import risk_finish_unit, mcvar_prepare, scenario_unit, stress_unit
from mcrisk.copula import (
    COP_FIT, COP_RVS, COP_T, KT_WORDS, kt_chunks, kt_count_unit, kt_chunk_unit, kt_total_unit, cop_param_words,
    copula_prepare, copula_fit_finish, copula_rvs_unit, copula_density_unit,
)
from mcrisk.dispatch import mc_seed
from mcrisk.streams import McSeed
from mcrisk.paths import sde_path_unit
from mcrisk.pricing import (
    price_unit, lsm_path_unit, lsm_basis_unit, lsm_solve_unit, lsm_decide_unit, lsm_final_unit, lsm_disc_table,
    LSM_COLS, LSM_BETA_WORDS,
)
from mcrisk.requests import sde_request, price_request, american_request
from mcrisk.publish import price_publish, american_publish

#: Units per task below which a split is not worth a task (cost reasoning: one unit is at least a few hundred float32
#: operations; a task costs a pool wake-up).
comptime _MIN_UNITS_PER_TASK = 16


def mc_tasks(units: Int) -> Int:
    var cores = num_physical_cores()
    var t = (units + _MIN_UNITS_PER_TASK - 1) // _MIN_UNITS_PER_TASK
    var cap = 4 * cores if cores > 0 else 1
    if t > cap:
        t = cap
    return t if t > 1 else 1


def mc_tasks_heavy(units: Int) -> Int:
    """The task count for units that are each a long loop (a selection chunk of 4096 rows, a Kendall row against
    every later row): one unit per task up to four per core, so a handful of heavy units still spread over the
    cores."""
    var cores = num_physical_cores()
    var cap = 4 * cores if cores > 0 else 1
    var t = units if units < cap else cap
    return t if t > 1 else 1


# ---------------------------------------------------------------- the reductions
def mc_tree_host(src: FPtr, rows: Int, cols: Int, scratch: FPtr) -> Int:
    """mcrisk/device_run.mojo `mc_tree_device`, level for level, each level's units split across the cores."""
    var r = rows
    var b_at = tree_region_b(rows, cols)
    var from_at = -1  # -1: the level reads `src`
    var at = 0
    while True:  # driver-loop: over the tree's levels, ceil(log2 rows) of them (at least one)
        var units = tree_rows_next(r) * cols
        var to = 0 if from_at != 0 else b_at
        var tasks = mc_tasks(units)
        var chunk = (units + tasks - 1) // tasks
        var rr = r
        var reads_src = from_at < 0
        var sb = 0 if reads_src else from_at

        def level(t: Int) {imm}:
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # the task's units of this level
                if reads_src:
                    tree_level_unit(src, 0, scratch, to, rr, cols, u)
                else:
                    tree_level_unit(scratch, sb, scratch, to, rr, cols, u)

        host_parallelize(level, tasks, 4 * rr * cols)
        at = to
        from_at = to
        r = tree_rows_next(r)
        if r <= 1:
            break
    return at


def mc_select_host(x: FPtr, rows: Int, cols: Int, k: Int, state: UPtr, less: IPtr, kk: IPtr):
    """mcrisk/device_run.mojo `mc_select_device`, pass for pass."""
    var chunks = select_chunks(rows)
    var hist_list = List[Int32](length=cols * chunks * MC_SELECT_BINS, fill=Int32(0))
    var total_list = List[Int32](length=cols * MC_SELECT_BINS, fill=Int32(0))
    var hist = hist_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var total = total_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for c in range(cols):  # small-loop(columns: the selection state, two words each)
        select_init_unit(state, less, kk, k, c)
    for p in range(4):  # driver-loop: over the selection's four 8-bit passes, most significant first
        var shift = 24 - 8 * p
        var hu = cols * chunks
        var ht = mc_tasks_heavy(hu)
        var hc = (hu + ht - 1) // ht

        def hist_task(t: Int) {imm}:
            for u in range(t * hc, min((t + 1) * hc, hu)):  # the task's (column, chunk) units
                select_hist_unit(x, rows, cols, state, hist, shift, u)

        host_parallelize(hist_task, ht, 4 * rows * cols)
        var mu = cols * MC_SELECT_BINS
        var mt = mc_tasks(mu)
        var mcn = (mu + mt - 1) // mt

        def merge_task(t: Int) {imm}:
            for u in range(t * mcn, min((t + 1) * mcn, mu)):  # the task's (column, bin) units
                select_merge_unit(hist, rows, total, u)

        host_parallelize(merge_task, mt, 4 * hu * MC_SELECT_BINS)
        for c in range(cols):  # small-loop(columns: one 256-bin pick each)
            select_pick_unit(total, state, less, kk, shift, c)
    _ = hist_list^
    _ = total_list^


# ---------------------------------------------------------------- black_scholes and the Greeks
def mcrisk_bs_host(aa: Int, pp: Int) raises:
    var n = mc_word(pp, 0)
    var what = mc_word(pp, 1)
    var s = mc_fptr(mc_word(aa, 0))
    var k = mc_fptr(mc_word(aa, 1))
    var t_ = mc_fptr(mc_word(aa, 2))
    var r = mc_fptr(mc_word(aa, 3))
    var sig = mc_fptr(mc_word(aa, 4))
    var q = mc_fptr(mc_word(aa, 5))
    var cp = mc_fptr(mc_word(aa, 6))
    var dst = mc_fptr(mc_word(aa, 7))
    var ss = mc_word(pp, 2)
    var sk = mc_word(pp, 3)
    var st = mc_word(pp, 4)
    var sr = mc_word(pp, 5)
    var ssig = mc_word(pp, 6)
    var sq = mc_word(pp, 7)
    var scp = mc_word(pp, 8)
    var tasks = mc_tasks(n)
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for u in range(t * chunk, min((t + 1) * chunk, n)):  # the task's options
            bs_unit(s, k, t_, r, sig, q, cp, dst, what, ss, sk, st, sr, ssig, sq, scp, u)

    host_parallelize(task, tasks, 512 * n)


# ---------------------------------------------------------------- implied_volatility
def mcrisk_iv_host(aa: Int, pp: Int, ff: Int) raises:
    var n = mc_word(pp, 0)
    var maxiter = mc_word(pp, 1)
    var tol = mc_f32(ff, 0)
    var price = mc_fptr(mc_word(aa, 0))
    var s = mc_fptr(mc_word(aa, 1))
    var k = mc_fptr(mc_word(aa, 2))
    var t_ = mc_fptr(mc_word(aa, 3))
    var r = mc_fptr(mc_word(aa, 4))
    var q = mc_fptr(mc_word(aa, 5))
    var cp = mc_fptr(mc_word(aa, 6))
    var dst = mc_fptr(mc_word(aa, 7))
    var status = mc_iptr(mc_word(aa, 8))
    var sp = mc_word(pp, 2)
    var ss = mc_word(pp, 3)
    var sk = mc_word(pp, 4)
    var st = mc_word(pp, 5)
    var sr = mc_word(pp, 6)
    var sq = mc_word(pp, 7)
    var scp = mc_word(pp, 8)
    var tasks = mc_tasks(n)
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for u in range(t * chunk, min((t + 1) * chunk, n)):  # the task's options
            iv_unit(price, s, k, t_, r, q, cp, dst, status, tol, maxiter, sp, ss, sk, st, sr, sq, scp, u)

    host_parallelize(task, tasks, 16384 * n)


# ---------------------------------------------------------------- SDE paths
def mcrisk_sde_host(aa: Int, pp: Int, ff: Int) raises:
    var prm = sde_request(pp, ff)
    var n_paths = mc_word(pp, 2)
    var seed = mc_seed(pp, 4)
    var dst = mc_fptr(mc_word(aa, 0))
    var tasks = mc_tasks(n_paths)
    var chunk = (n_paths + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for p in range(t * chunk, min((t + 1) * chunk, n_paths)):  # the task's paths
            sde_path_unit(dst, prm, seed, p)

    host_parallelize(task, tasks, 128 * n_paths * prm.n_steps)


# ---------------------------------------------------------------- Monte Carlo prices
def _units_y(y: FPtr, units: Int) -> List[Float32]:
    """The tree sum of a (units, 2) block on the host: (sum, square sum)."""
    var scratch_list = List[Float32](length=tree_scratch_words(units, 2), fill=Float32(0))
    var scratch = scratch_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var at = mc_tree_host(y, units, 2, scratch)
    var sums: List[Float32] = [scratch_list[at], scratch_list[at + 1]]
    return sums^


def mcrisk_price_host(aa: Int, pp: Int, ff: Int) raises:
    var prm = price_request(pp, ff)
    var n_paths = mc_word(pp, 1)
    var units = n_paths // 2 if prm.antithetic else n_paths
    var seed = mc_seed(pp, 3)
    var y_list = List[Float32](length=units * 2, fill=Float32(0))
    var y = y_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = mc_tasks(units)
    var chunk = (units + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # the task's path units
            price_unit(prm, seed, y, u)

    host_parallelize(task, tasks, 256 * units * prm.n_steps)
    var sums = _units_y(y, units)
    _ = y_list^
    var dst = mc_fptr(mc_word(aa, 0))
    price_publish(dst, sums[0], sums[1], units)


# ---------------------------------------------------------------- American by least-squares Monte Carlo
def mcrisk_american_host(aa: Int, pp: Int, ff: Int) raises:
    var prm = american_request(pp, ff)
    var n_paths = mc_word(pp, 0)
    var steps = prm.n_steps
    var seed = mc_seed(pp, 2)
    var table = lsm_disc_table(mc_f32(ff, 4), mc_f32(ff, 3), steps)
    var s_list = List[Float32](length=n_paths * (steps + 1), fill=Float32(0))
    var cash_list = List[Float32](length=n_paths, fill=Float32(0))
    var tau_list = List[Int32](length=n_paths, fill=Int32(0))
    var rows_list = List[Float32](length=n_paths * LSM_COLS, fill=Float32(0))
    var scr_list = List[Float32](length=tree_scratch_words(n_paths, LSM_COLS), fill=Float32(0))
    var beta_list = List[Float32](length=LSM_BETA_WORDS, fill=Float32(0))
    var spath = s_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cash = cash_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tau = tau_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var disc = table.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rows = rows_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var scr = scr_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var beta = beta_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = mc_tasks(n_paths)
    var chunk = (n_paths + tasks - 1) // tasks

    var units = n_paths // 2 if prm.antithetic else n_paths
    var ut = mc_tasks(units)
    var uc = (units + ut - 1) // ut

    def paths(t: Int) {imm}:
        for u in range(t * uc, min((t + 1) * uc, units)):  # the task's units (a path, or an antithetic pair)
            lsm_path_unit(prm, seed, spath, cash, tau, u)

    host_parallelize(paths, ut, 256 * n_paths * steps)
    for back in range(1, steps):  # driver-loop: over the exercise dates, k = steps - 1 down to 1
        var k = steps - back

        def basis(t: Int) {imm}:
            for p in range(t * chunk, min((t + 1) * chunk, n_paths)):  # the task's paths
                lsm_basis_unit(prm, spath, cash, tau, disc, rows, k, p)

        host_parallelize(basis, tasks, 32 * n_paths)
        var at = mc_tree_host(rows, n_paths, LSM_COLS, scr)
        lsm_solve_unit(scr, at, beta)

        def decide(t: Int) {imm}:
            for p in range(t * chunk, min((t + 1) * chunk, n_paths)):  # the task's paths
                lsm_decide_unit(prm, spath, cash, tau, beta, k, p)

        host_parallelize(decide, tasks, 32 * n_paths)
    var y_list = List[Float32](length=units * 2, fill=Float32(0))
    var y = y_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def finals(t: Int) {imm}:
        for u in range(t * uc, min((t + 1) * uc, units)):  # the task's units
            lsm_final_unit(prm, cash, tau, disc, y, u)

    host_parallelize(finals, ut, 64 * units)
    var sums = _units_y(y, units)
    _ = y_list^
    _ = s_list^
    _ = cash_list^
    _ = tau_list^
    _ = rows_list^
    _ = scr_list^
    _ = beta_list^
    _ = table^
    var dst = mc_fptr(mc_word(aa, 0))
    american_publish(dst, prm, sums[0], sums[1], units)


# ---------------------------------------------------------------- value at risk and expected shortfall
def _var_es_host(x: FPtr, n: Int, m: Int, k: Int, var_out: FPtr, es_out: FPtr):
    """mcrisk/device_run.mojo `_var_es_device`, step for step."""
    var state_list = List[UInt32](length=2 * m, fill=UInt32(0))
    var less_list = List[Int32](length=m, fill=Int32(0))
    var kk_list = List[Int32](length=m, fill=Int32(0))
    var state = state_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var less = less_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var kk = kk_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    mc_select_host(x, n, m, k, state, less, kk)
    var tail_list = List[Float32](length=n * m, fill=Float32(0))
    var tail = tail_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var units = n * m
    var tasks = mc_tasks(units)
    var chunk = (units + tasks - 1) // tasks

    def tails(t: Int) {imm}:
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # the task's (row, column) words
            select_tail_unit(x, m, state, tail, u)

    host_parallelize(tails, tasks, 4 * units)
    var scr_list = List[Float32](length=tree_scratch_words(n, m), fill=Float32(0))
    var scr = scr_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var at = mc_tree_host(tail, n, m, scr)
    for c in range(m):  # small-loop(columns: one finish each)
        risk_finish_unit(state, less, scr, at, k, var_out, es_out, c)
    _ = state_list^
    _ = less_list^
    _ = kk_list^
    _ = tail_list^
    _ = scr_list^


def mcrisk_var_host(aa: Int, pp: Int) raises:
    var var_out = mc_fptr(mc_word(aa, 1))
    _var_es_host(mc_fptr(mc_word(aa, 0)), mc_word(pp, 0), mc_word(pp, 1), mc_word(pp, 2), var_out,
                 mc_fptr(mc_word(aa, 2)))


def mcrisk_mcvar_host(aa: Int, pp: Int, ff: Int) raises -> Int:
    """Answers 0, or 1 when the covariance is not positive definite (nothing runs)."""
    var n = mc_word(pp, 0)
    var m = mc_word(pp, 1)
    var a_list = List[Float32](length=m, fill=Float32(0))
    var prep = mcvar_prepare(mc_fptr(mc_word(aa, 0)), mc_fptr(mc_word(aa, 1)), mc_fptr(mc_word(aa, 2)), m, a_list)
    if not prep[1]:
        return 1
    var c0 = prep[0]
    var dist = mc_word(pp, 5)
    var df = mc_f32(ff, 0)
    var seed = mc_seed(pp, 3)
    var a = a_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var own = mc_word(aa, 5) == 0
    var pnl_list = List[Float32](length=n if own else 1, fill=Float32(0))
    var var_out = mc_fptr(mc_word(aa, 3))
    var es_out = mc_fptr(mc_word(aa, 4))
    # Two calls, each with its own pointer expression: a conditional expression choosing between two pointers read
    # zeros on Metal (nf-integrate-1 trap 1), so no pointer is picked by `x if c else y` on any column.
    if own:
        _mcvar_scenarios_host(a, m, c0, dist, df, seed, pnl_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n,
                              mc_word(pp, 2), var_out, es_out)
    else:
        _mcvar_scenarios_host(a, m, c0, dist, df, seed, mc_fptr(mc_word(aa, 5)), n, mc_word(pp, 2), var_out, es_out)
    _ = a_list^
    _ = pnl_list^
    return 0


def _mcvar_scenarios_host(a: FPtr, m: Int, c0: Float32, dist: Int, df: Float32, seed: McSeed, pnl: FPtr, n: Int,
                          k: Int, var_out: FPtr, es_out: FPtr):
    """mcrisk_mcvar_host's scenarios into `pnl`, then the value at risk and expected shortfall over them."""
    var tasks = mc_tasks(n)
    var chunk = (n + tasks - 1) // tasks

    def scenarios(t: Int) {imm}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # the task's scenarios
            scenario_unit(a, m, c0, dist, df, seed, pnl, i)

    host_parallelize(scenarios, tasks, 64 * n * m)
    _var_es_host(pnl, n, 1, k, var_out, es_out)


# ---------------------------------------------------------------- stress scenarios
def mcrisk_stress_host(aa: Int, pp: Int) raises:
    var s = mc_word(pp, 0)
    var m = mc_word(pp, 1)
    var pos = mc_fptr(mc_word(aa, 0))
    var shocks = mc_fptr(mc_word(aa, 1))
    var dst = mc_fptr(mc_word(aa, 2))
    var tasks = mc_tasks(s)
    var chunk = (s + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for u in range(t * chunk, min((t + 1) * chunk, s)):  # the task's scenarios
            stress_unit(pos, shocks, m, dst, u)

    host_parallelize(task, tasks, 4 * s * m)


# ---------------------------------------------------------------- copulas
def _kendall_merged(x: FPtr, n: Int, d: Int, pairs: Int) raises -> List[Int64]:
    """The four counts of each pair of margins (mcrisk/kendall_merge.mojo), the device's stages over the host's tasks."""
    var first = List[Float32](length=2 * pairs * n, fill=Float32(0))
    var second = List[Float32](length=2 * pairs * n, fill=Float32(0))
    var units = pairs * km_chunks(n)
    var sums_list = List[Int64](length=units * KM_SUMS, fill=Int64(0))
    var total_list = List[Int64](length=pairs * KT_WORDS, fill=Int64(0))
    var rows = first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var other = second.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sums = sums_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var total = total_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = mc_tasks_heavy(units)
    var each = (units + tasks - 1) // tasks
    var loads = mc_tasks_heavy(pairs * n)
    var span = (pairs * n + loads - 1) // loads

    def load(t: Int) {imm}:
        for u in range(t * span, min((t + 1) * span, pairs * n)):  # the task's (pair, row) units
            km_load_unit(x, n, d, rows, u)

    host_parallelize(load, loads, 4 * pairs * n)
    _km_sort[False](rows, other, sums, n, units)

    def ties(t: Int) {imm}:
        for u in range(t * each, min((t + 1) * each, units)):  # the task's (pair, chunk) units
            km_ties_unit[KM_TIES_A](rows, n, sums, u)
            km_ties_unit[KM_TIES_BOTH](rows, n, sums, u)

    host_parallelize(ties, tasks, 4 * pairs * n)
    _km_sort[True](rows, other, sums, n, units)

    def ties_b(t: Int) {imm}:
        for u in range(t * each, min((t + 1) * each, units)):  # the task's (pair, chunk) units
            km_ties_unit[KM_TIES_B](rows, n, sums, u)

    host_parallelize(ties_b, tasks, 2 * pairs * n)
    for pi in range(pairs):  # small-loop(a pair's totals, each over its chunks)
        km_total_unit(sums, n, total, pi)
    _ = first^
    _ = second^
    _ = sums_list^
    return total_list^


def _km_sort[BY_B: Bool](mut rows: FPtr, mut other: FPtr, sums: LPtr, n: Int, units: Int) raises:
    """The rows of every pair sorted, at `rows` again."""
    var tasks = mc_tasks_heavy(units)
    var each = (units + tasks - 1) // tasks
    var w = 0
    while w == 0 or w < n:  # driver-loop: over the chunks' own sort, then the merge levels (log2(n / KM_BLOCK))
        var src = rows
        var dst = other

        def level(t: Int) {imm}:
            for u in range(t * each, min((t + 1) * each, units)):  # the task's (pair, chunk) units
                if w == 0:
                    km_block_unit[BY_B](src, dst, n, sums, u)
                else:
                    km_merge_unit[BY_B](src, dst, n, w, sums, u)

        host_parallelize(level, tasks, 16 * units * KM_BLOCK)
        rows = dst
        other = src
        w = KM_BLOCK if w == 0 else 2 * w


def mcrisk_copula_host(aa: Int, pp: Int) raises -> Int:
    """MC_COPULA on the host column (mcrisk/device_run.mojo `mcrisk_copula_device`, step for step)."""
    var family = mc_word(pp, 0)
    var task = mc_word(pp, 1)
    var n = mc_word(pp, 2)
    var d = mc_word(pp, 3)
    var seed = mc_seed(pp, 4)
    var raw = mc_fptr(mc_word(aa, 0))
    if task == COP_FIT:
        var pairs = d * (d - 1) // 2
        var x = mc_fptr(mc_word(aa, 1))
        comptime if MCRISK_KENDALL_MERGED:
            var merged = _kendall_merged(x, n, d, pairs)
            if km_counted(merged):
                var into = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=mc_word(aa, 2)).unsafe_origin_cast[MutAnyOrigin]()
                copula_fit_finish(family, d, n, merged.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), into)
                _ = len(merged)
                return 0
        var units = pairs * n
        var cnt_list = List[Int32](length=units * KT_WORDS, fill=Int32(0))
        var cnt = cnt_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var tasks = mc_tasks_heavy(units)

        def counts(t: Int) {imm}:
            # strided, not contiguous: row i's unit compares against n - 1 - i later rows, so contiguous ranges
            # would give the first task the most work; each unit writes only its own four words
            for u in range(t, units, tasks):  # the task's (pair, row) units
                kt_count_unit(x, n, d, cnt, u)

        host_parallelize(counts, tasks, 4 * units * n)
        var cu = pairs * KT_WORDS * kt_chunks(n)
        var part_list = List[Int64](length=cu, fill=Int64(0))
        var part = part_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ct = mc_tasks_heavy(cu)
        var cc = (cu + ct - 1) // ct

        def chunks(t: Int) {imm}:
            for u in range(t * cc, min((t + 1) * cc, cu)):  # the task's (pair, word, chunk) units
                kt_chunk_unit(cnt, n, part, u)

        host_parallelize(chunks, ct, 2 * units * KT_WORDS)
        var tu = pairs * KT_WORDS
        var tot_list = List[Int64](length=tu, fill=Int64(0))
        var tot = tot_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for u in range(tu):  # small-loop(pairs x 4 totals, each over its chunks)
            kt_total_unit(part, n, tot, u)
        var dst = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=mc_word(aa, 2)).unsafe_origin_cast[
            MutAnyOrigin]()
        copula_fit_finish(family, d, n, tot, dst)
        _ = cnt_list^
        _ = part_list^
        _ = tot_list^
        return 0
    var prm_list = List[Float32](length=cop_param_words(family, d), fill=Float32(0))
    var df = raw[unsafe_offset=d * d] if family == COP_T else Float32(0)
    if copula_prepare(family, d, raw, raw[unsafe_offset=0], df, prm_list) != 0:
        return 1
    var prm = prm_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dst = mc_fptr(mc_word(aa, 2))
    var tasks = mc_tasks(n)
    var chunk = (n + tasks - 1) // tasks
    if task == COP_RVS:

        def samples(t: Int) {imm}:
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # the task's samples
                copula_rvs_unit(family, d, prm, seed, dst, i)

        host_parallelize(samples, tasks, n * d * (2 * d + 128))
    else:
        var x = mc_fptr(mc_word(aa, 1))
        var work_list = List[Float32](length=n * d, fill=Float32(0))
        var work = work_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def rows(t: Int) {imm}:
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # the task's observations
                copula_density_unit(family, task, d, prm, x, work, dst, i)

        host_parallelize(rows, tasks, n * d * (4 * d + 256))
        _ = work_list^
    _ = prm_list^
    return 0
