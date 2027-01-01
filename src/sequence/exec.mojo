# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE AN OPERATION RUNS. `Exec` (`sequence/exec_trait.mojo`) is the one interface the lane's algorithms
are written against (`sequence/recurrent.mojo`); `HostExec` (here; no GPU
binding imports it, and since lane x7b it imports the block step ops' host
arm, whose step-op layouts live with the device table in
autograd/block_step_ops.mojo) runs each operation as an ascending host loop over its elements and
`DeviceExec` (`sequence/exec_device.mojo`) as one GPU thread per element.
The element body is the same function (`sequence/ops.mojo::apply`), so the
two agree bit for bit by construction.

THE HOST THREAD SPLIT (lane sequence-cpu, 2026-09-28). A launch's elements
are the GPU's threads: no element reads what another element of the same
launch writes (the device runs them with no barrier and no order), and each
element's arithmetic is its own body's, in its own order. So `HostExec`
splits the element range of a launch into contiguous chunks and runs them
on `core/host_parallel.mojo::host_parallelize` (every task in the caller's
floating-point environment, DEVIATION 5900). Which thread runs an element
never moves a bit of it: the result is the ascending serial walk's at
every thread count. The task count is `core/host_predict_threads.mojo`'s
policy (MOJOLEARN_CPU_THREADS, else one per physical core) under its one
grain rule (`_element_weight` operations an element), so the many tiny
launches of a small recurrent step stay on the calling thread. A single
task runs on the calling thread without touching the pool."""
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy, unsafe_memset_zero

from core.host_parallel import host_parallelize
from core.host_predict_threads import HOST_MIN_TASK_WORK, host_grain_cap, host_predict_chunk, host_predict_workers
from sequence.dispatch import apply
from sequence.ets_team import IDN_ETS_TEAM, ets_team_replay, ets_team_replay_applies
from sequence.exec_trait import Exec
from sequence.exec_kept import ExecKept
from sequence.execution_profile import ExecutionProfile
from sequence.launch_profile import launch_profile_level, launch_profile_record
from autograd.ops import OP_AGK_GEMM_EPI, OP_AGK_BIN_VJP_PART, OP_AG_REDUCE_PART, OP_AGF_LEVEL, agk_colsum_args
from autograd.rankn_bmm_ops import OP_RN_BMM  # the task weight, as the two after OP_RNV_DIRECT_DX
from autograd.import_ops import OP_IMP_CHAIN_FWD  # the task weight of a chain of elementwise steps (lane w1176)
from autograd.chain_ops import OP_CHN_VJP, OP_CHN_VJP_PART, OP_CHN_FOLD_PART, OP_CHN_FWD_FMA  # the task weights of a chain's backward and of its reduction (lane w1199)
from autograd.ops import AG_FOLD_LEAF
from autograd.rankn_conv_ops import OP_RNV_DIRECT_FWD, OP_RNV_DIRECT_DW, OP_RNV_DIRECT_FIN, OP_RNV_DIRECT_DX, OP_RNV_IM2COL, OP_RNV_CONV_OUT
# audit-new-finance: the task weights
from sequence.garch_sim import GSIM_BOOTSTRAP, OP_GARCH_SIM, OP_GARCH_SIM_LAW, OP_GARCH_SIM_MEAN
from sequence.garch_spec import OP_GARCH_LAW, OP_GARCH_LAW_LAST, OP_GARCH_MEAN, OP_GARCH_SCALE
from sequence.forecast_interval import (  # the task weights
    OP_THETA_INTERVAL, OP_ETS_INTERVAL, OP_CROSTON_COMPACT, OP_CROSTON_PREFIX, OP_CROSTON_CONFORMAL, OP_CROSTON_BOUNDS,
    OP_CROSTON_FITTED, OP_ARIMA_INTERVAL,
)
from sequence.ets_forms import OP_ETS_FORECAST_FORMS, OP_ETSF_FIRST, OP_ETSF_LAST, OP_ETS_SELECT
from sequence.ets_paths import OP_ETS_PATH_BOUNDS, OP_ETS_PATHS
from sequence.ets_wide import OP_ETS_WIDE
from autograd.nn_sparsemax_ops import OP_SMX_FWD, OP_SMX_VJP  # the task weights
from autograd.nn_quadratic_ops import OP_QPL_FIRST, OP_QPL_LAST, nn_quadratic_weight  # as above
from autograd.nn_equilibrium_ops import OP_EQL_FIRST, OP_EQL_LAST, nn_equilibrium_weight  # as above
from sequence.croston import CROSTON_OPTIMIZED
from sequence.prophet import OP_PROPHET_GROWTH_FIT, OP_PROPHET_GROWTH_PREDICT
from sequence.prophet import OP_PROPHET_SLOPE, OP_PROPHET_GROWTH_SLOPE  # lane w1116
from sequence.prophet import OP_PROPHET_DAY_MARKS, OP_PROPHET_MARKS_FOLD, PROPHET_MARK_TILE  # lane w1180
from autograd.kernels.moe import OP_MOEB_HIDDEN_ACT
from autograd.optim import OP_AGO_CLIP_LEAF, OP_AGO_SUMSQ_PART  # lane w703a: the task weights of the clip's folds
from std.time import perf_counter_ns
from sequence.host_gemm import host_gemm_pack, host_gemm_rows
from sequence.host_ranges import host_bmm_weight, host_range, host_range_served
from sequence.gemm_split import GEMM_SPLITK, OP_GK_SPLIT, gemm_split_args, gemm_split_on
# Lane x7b: the block step ops' host arm (its imports reach the step-op
# layouts of autograd/block_step_ops.mojo; no GPU binding imports this file).
from autograd.block_step_host import (
    HostStepScratch, host_step_run, host_step_backward, host_block_step_reports, host_attn_append_restore,
)
# Lane x56d: the generation ops' host arm.
from autograd.generation_host import lm_pick_host, lm_alive_host

from autograd.lm_head_v2_host import lm_head_v2_host_run
from autograd.small_mlp_host import small_mlp_host_run
from autograd.cnn_block_host import cnn_op_host_run
from sequence.ops import (
    FP,
    Args,
    gates_of,
    OP_GEMM,
    OP_GEMM_SPLITK,
    OP_COLSUM,
    OP_CELL_FWD,
    OP_CELL_BWD,
    OP_BIAS,
    OP_CELL_FWD_H,
    OP_CELL_BWD_H,
    OP_CELL_BWD_H_MASK,
    OP_GEMM_EPI,
    OP_GEMM_EPI_TAIL,
    OP_COLSUM_DIV,
    OP_CE,
    OP_SOFTMAX,
    OP_MLP_ROWLOSS,
    OP_AF_ROW,
    OP_AF_COL,
    OP_LN_FWD,
    OP_LN_BWD_X,
    OP_LN_BWD_W,
    OP_SEG_SUMSQ,
    OP_CHUNK_SUMSQ,
    OP_AF_BLK_SUMSQ,
    OP_AF_STACK,
    OP_MLP_L2PART,
    OP_MLP_ROWPART,
    OP_MLP_LB_PART,
    OP_MLP_LB_EPOCH_PART,
    OP_MLP_VAL_PART,
    OP_MLP_LB_PART_POISSON,
    OP_MLP_VALW_PART,
    OP_LAMB_RATIO,
    OP_LAMB_BLK,
    OP_LAMB_SEGFOLD,
    OP_LAMB_CLIP,
    OP_LAMB_TRUST,
    OP_STL,
    OP_THETA,
    OP_THETA_FORECAST,
    OP_CROSTON,
    OP_ETS,
    OP_ETS_FORECAST,
    OP_GARCH,
    OP_PROPHET_FEATURES,
    OP_PROPHET_FIT,
    OP_PROPHET_PREDICT,
    OP_PROPHET_FG_PART,
    OP_PROPHET_LB_YMAX,
    OP_PROPHET_LB_INIT,
    OP_PROPHET_LB_STEP,
    OP_CHOLSOLVE,
    OP_VAR_FORECAST,
    OP_MOE_ROUTE,
    OP_MOE_HIDDEN,
    OP_MOE_OUT,
    OP_VAR_RESID,
    OP_VAR_SIGMA,
    OP_STL_SEAS,
    OP_STL_MA,
    OP_STL_LOESS,
    OP_STL_STRENGTH,
)

#: THE WEIGHTS are scalar operations, the unit of the one grain rule (core/host_predict_threads.mojo
#: HOST_MIN_TASK_WORK, the measured cost of a pool dispatch; lane w944: this file had a grain of its own, 2^15, from a
#: dispatch taken for microseconds, and an imported network's few hundred launches of some 40,000 words each paid the
#: pool). An element whose body is not weighed below is priced as a transcendental function or a small window; a copy
#: with its index steps as eight; a row whose length is no word of its launch as a hundred transcendental terms.
comptime _ELEMENT = 32
comptime _COPY = 8
comptime _ROW = 4096

#: The weight of one element of an operation whose element is a whole
#: series fit or solve (STL, Theta, Croston, ETS, GARCH, Prophet, the VAR
#: solve): a single element already clears the grain.
comptime _HEAVY = HOST_MIN_TASK_WORK


@always_inline
def _element_weight[OP: Int](a: Args) -> Int:
    """The rough cost of one element of OP, for the task count only (it
    decides how many threads, never what a thread computes)."""
    comptime if OP == OP_GEMM:
        return max(a.i2, 1)
    elif OP == OP_GEMM_SPLITK:
        return max(a.i10, 1) if a.i11 == 0 else max(a.i9, 1)
    # lane ag-pass6-gemm: one cell's whole split order (K fmas, S adds)
    elif OP == OP_GK_SPLIT:
        return max(a.i2, 1)
    elif OP == OP_COLSUM or OP == OP_COLSUM_DIV:
        return max(a.i0, 1)
    # the tape's blocked-fold partials: one block chain an element
    elif OP == OP_AG_REDUCE_PART:
        return max(a.i3, 1)
    elif OP == OP_AGK_BIN_VJP_PART:
        return max(a.i9, 1)
    elif OP == OP_AGF_LEVEL:
        return max(a.i3, 1)
    elif OP == OP_LN_BWD_W:
        return max(a.i0, 1)
    elif OP == OP_AF_BLK_SUMSQ or OP == OP_MLP_L2PART or OP == OP_MLP_ROWPART:
        return max(a.i1, 1)
    # MLP_LOSSBLOCK: seed elements, row blocks and weight blocks share a
    # launch; a block thread is a chain of up to ~sqrt(extent) terms
    elif OP == OP_MLP_LB_PART or OP == OP_MLP_LB_PART_POISSON:
        return 256
    elif OP == OP_MLP_LB_EPOCH_PART:
        return max(a.i4, 1)
    elif OP == OP_MLP_VAL_PART or OP == OP_MLP_VALW_PART:
        # (a row's every output for the two hit sums, sequence/mlp.mojo MLP_VAL_HITS 0 and MLP_VAL_SUBSET 4)
        return max(a.i4, 1) * (max(a.i1, 1) if (a.i0 == 0 or a.i0 == 4) else 1)
    # lane w703a: the values of a group of a clip's leaves (the average, autograd/optim.mojo clip_tensors_norm)
    elif OP == OP_AGO_CLIP_LEAF or OP == OP_AGO_SUMSQ_PART:
        return max(a.i3, 1)
    elif OP == OP_LAMB_BLK:
        return max(a.i2, 1) * (2 if a.i1 != 0 else 1)
    elif OP == OP_LAMB_SEGFOLD or OP == OP_LAMB_CLIP or OP == OP_LAMB_TRUST:
        return _HEAVY
    elif (
        OP == OP_STL or OP == OP_THETA or OP == OP_THETA_FORECAST or OP == OP_CROSTON or OP == OP_ETS
        or OP == OP_GARCH or OP == OP_PROPHET_FIT or OP == OP_CHOLSOLVE
        or OP == OP_VAR_FORECAST or OP == OP_SEG_SUMSQ or OP == OP_LAMB_RATIO
        or OP == OP_PROPHET_LB_INIT or OP == OP_PROPHET_LB_STEP
    ):
        return _HEAVY
    elif (
        OP == OP_CE or OP == OP_SOFTMAX or OP == OP_MLP_ROWLOSS
        or OP == OP_AF_ROW or OP == OP_AF_COL or OP == OP_LN_FWD or OP == OP_CHUNK_SUMSQ
        or OP == OP_LN_BWD_X or OP == OP_PROPHET_FEATURES
        or OP == OP_PROPHET_PREDICT or OP == OP_MOE_ROUTE or OP == OP_PROPHET_FG_PART or OP == OP_PROPHET_LB_YMAX
        or OP == OP_MOE_HIDDEN or OP == OP_MOE_OUT or OP == OP_MOEB_HIDDEN_ACT
    ):
        return _ROW
    elif OP == OP_CELL_FWD or OP == OP_CELL_BWD:
        return 4 * _ELEMENT
    # lane/apple-fast-tsa2 (reached only under TSA2_VAR / TSA2_STL): the
    # chain length of one point
    elif OP == OP_VAR_RESID or OP == OP_VAR_SIGMA or OP == OP_STL_MA:
        return max(a.i1, 1)
    elif OP == OP_STL_SEAS:
        return 4 * max(a.i2, 1)
    # (an ETS forecast from kept final states: h steps of a few operations a series)
    elif OP == OP_STL_LOESS or OP == OP_ETS_FORECAST:
        return 4 * max(a.i1, 1)
    elif OP == OP_STL_STRENGTH:
        return 12 * max(a.i0, 1)
    # lane conv3d-direct-1: a direct convolution word is one chain of i9 terms (rankn_conv_ops.mojo)
    elif OP == OP_RNV_DIRECT_FWD or OP == OP_RNV_DIRECT_DW or OP == OP_RNV_DIRECT_FIN or OP == OP_RNV_DIRECT_DX:
        return max(a.i9, 1)
    # audit-new-finance: one GARCH path is a recursion of L (+ burn) steps of a few dozen operations each; one
    # (series, step) mean folds S paths
    elif (OP >= OP_GARCH_LAW and OP <= OP_GARCH_LAW_LAST) or OP == OP_GARCH_SCALE:
        return _HEAVY
    elif OP == OP_GARCH_MEAN:
        # h steps, each over the lags and the steps before it
        return 4 * max(a.i1, 1) * (a.i6 + a.i1)
    elif OP == OP_GARCH_SIM or (OP >= OP_GARCH_SIM_LAW and OP <= OP_GARCH_SIM_LAW + GSIM_BOOTSTRAP):
        return 32 * max(a.i2 + (a.i6 if a.i7 == 0 else 0), 1)
    elif OP == OP_GARCH_SIM_MEAN:
        return max(a.i1, 1)
    # one series' run, or one prefix's smoothings (hundreds of passes under the optimized variant's golden section)
    elif OP == OP_THETA_INTERVAL or OP == OP_ETS_INTERVAL or OP == OP_ARIMA_INTERVAL:
        return _HEAVY
    elif OP == OP_CROSTON_PREFIX:
        return _HEAVY if a.i1 == CROSTON_OPTIMIZED else 8 * max(a.i0, 1)
    # ETS whose series each have their own model: a forecast, one series' choice, else a whole fit or interval
    elif OP == OP_ETS_FORECAST_FORMS:
        return 4 * max(a.i1, 1)
    elif OP == OP_ETS_SELECT:
        return max(a.i0, 1) + max(a.i1, 1) + 8 * max(a.i2, 1)
    elif (OP >= OP_ETSF_FIRST and OP <= OP_ETSF_LAST) or OP == OP_ETS_WIDE:
        return _HEAVY
    # a path's steps (a normal draw, two logarithms or powers each), a step's sort of its paths' values
    elif OP == OP_ETS_PATHS:
        return 64 * max(a.i1, 1)
    elif OP == OP_ETS_PATH_BOUNDS:
        return 24 * max(a.i4, 1)
    elif OP == OP_CROSTON_COMPACT or OP == OP_CROSTON_BOUNDS:
        return 4 * max(a.i0, 1) * (1 + max(a.i1, 0))
    # lane w1047: a column's or a matrix's chain of i0 terms, or (i3 2) one element of the update
    elif OP == OP_AF_STACK:
        return max(a.i0, 1) if a.i3 != 2 else _ELEMENT
    elif OP == OP_CROSTON_FITTED:
        return 16 * max(a.i0, 1)
    elif OP == OP_CROSTON_CONFORMAL:
        return 2 * a.i0 * a.i0
    elif OP == OP_PROPHET_GROWTH_FIT or OP == OP_PROPHET_SLOPE or OP == OP_PROPHET_GROWTH_SLOPE:
        return _HEAVY  # (lane w1116: a series' gradient is one pass over its points and parameters)
    elif OP == OP_PROPHET_GROWTH_PREDICT:
        return _ROW
    elif OP == OP_PROPHET_DAY_MARKS or OP == OP_PROPHET_MARKS_FOLD:
        return 16 * PROPHET_MARK_TILE  # (lane w1180: a block of points, a float64 subtraction and a few compares each)
    # a grouped convolution's product, a batched matrix product: a word is a chain (lane w944; it was priced as an addition)
    elif OP == OP_RN_BMM:
        return host_bmm_weight(a)
    elif OP == OP_RNV_IM2COL or OP == OP_RNV_CONV_OUT or OP == OP_BIAS:
        return _COPY
    # lane w1176: a chain of elementwise steps: an element is every step's function (i0 steps), not one
    elif OP == OP_IMP_CHAIN_FWD:
        return max(a.i0, 1) * _ELEMENT
    # lane w1199: a chain's backward word is the registers its walk reads (some of the forward's steps again) and every
    # step's VJP function; a leaf of its fold is AG_FOLD_LEAF such words
    elif OP == OP_CHN_VJP:
        return 2 * max(a.i0, 1) * _ELEMENT
    elif OP == OP_CHN_VJP_PART:
        return 2 * max(a.i0, 1) * _ELEMENT * AG_FOLD_LEAF
    # a leaf of a chain's own reduction: AG_FOLD_LEAF words of the chain
    elif OP == OP_CHN_FOLD_PART:
        return max(a.i0, 1) * _ELEMENT * AG_FOLD_LEAF
    # (`fast` alone: the chain's forward with fused multiply-adds: a chain's element)
    elif OP == OP_CHN_FWD_FMA:
        return max(a.i0, 1) * _ELEMENT
    # sparsemax: a row of i0 numbers, a few passes of float64 sums over it
    elif OP == OP_SMX_FWD or OP == OP_SMX_VJP:
        return 8 * max(a.i0, 1)
    elif OP >= OP_QPL_FIRST and OP <= OP_QPL_LAST:
        return nn_quadratic_weight[OP](a)
    elif OP >= OP_EQL_FIRST and OP <= OP_EQL_LAST:
        return nn_equilibrium_weight[OP](a)
    else:
        return _ELEMENT


def host_launch_tasks(n: Int, weight: Int, workers: Int) -> Int:
    """How many contiguous element chunks a launch of `n` elements of the
    given weight splits into, under a ceiling of `workers`: at least 1,
    never more than `n`, by the one grain rule."""
    return host_grain_cap(min(n, workers), n * weight)



@always_inline
def _host_apply[OP: Int](t: Int, a: Args):
    """Element t of OP on the host column. IDN_ETS_TEAM (sequence/ets_team.mojo,
    default off): ETS(A, A|Ad, N) replays the device team's chunked
    likelihood, tree prefix and fold (`ets_team_replay`), since op_ets's
    serial recurrence has other bits; every other op and model is apply's."""
    comptime if IDN_ETS_TEAM and OP == OP_ETS:
        if ets_team_replay_applies(a):
            ets_team_replay(t, a)
            return
    apply[OP](t, a)

# Movable (lane ag-ops-api): an operation session (autograd/ops_api.mojo)
# owns its executor across binding calls; moving changes no value.
struct HostExec(Exec, Movable):
    comptime IS_DEVICE: Bool = False
    var bufs: List[FP]
    var buf_sizes: List[Int]
    var execution_profile: ExecutionProfile
    #: The task ceiling, read once per Exec (one entry call).
    var workers: Int
    #: The GEMM's [K, N] panel of B (`sequence/host_gemm.mojo`), reused
    #: across launches, grown on demand.
    var panel: FP
    var panel_cap: Int
    #: lane ag-pass2-kernels: MOJOLEARN_AG_PROFILE read once at construction
    #: (0 off, 1 count launches, 2 count and time them; sequence/launch_profile.mojo)
    var profile: Int
    #: lane x7b: the block step ops' host-arm entries of the sessions on this
    #: executor (autograd/block_step_host.mojo)
    var steps: HostStepScratch
    #: lane fft-3: buffers kept for this executor's life (sequence/exec_kept.mojo; the spectral tape's tables)
    var kept: ExecKept

    def __init__(out self):
        self.steps = HostStepScratch()
        self.kept = ExecKept()
        self.bufs = List[FP]()
        self.buf_sizes = List[Int]()
        self.execution_profile = ExecutionProfile()
        self.workers = host_predict_workers()
        self.panel = FP(unsafe_from_address=Int(unsafe_alloc[Float32](1)))
        self.panel_cap = 1
        self.profile = launch_profile_level()

    def __deinit__(deinit self):
        for i in range(len(self.bufs)):
            self.bufs[i].unsafe_free()
        self.panel.unsafe_free()

    def alloc(mut self, n: Int) raises -> FP:
        return self._alloc(n, True)

    def alloc_unfilled(mut self, n: Int) raises -> FP:
        return self._alloc(n, n <= 0)  # (as DeviceExec: a buffer of no element keeps its one zero)

    def _alloc(mut self, n: Int, zero: Bool) raises -> FP:
        var count = n if n > 0 else 1
        # storage of whole float64 words, so the block's stated alignment is a double's: a binary64 fit reads 64-bit words
        # in it (sequence/mlp_f64_step.mojo). The same one allocation, at most one float longer
        var p = unsafe_alloc[Float64]((count + 1) // 2).unsafe_bitcast[Float32]()
        if zero:
            unsafe_memset_zero(p, count)
        var q = FP(unsafe_from_address=Int(p))
        self.bufs.append(q)
        self.buf_sizes.append(count)
        self.execution_profile.allocation(Int(q), count * 4)
        if zero:
            self.execution_profile.fill(count * 4)
        return q

    def free(mut self, p: FP) raises:
        # The host runs every launch before it returns, so nothing queued
        # can still read p: free it now and drop it from the end-of-life list.
        var addr = Int(p)
        for i in range(len(self.bufs)):  # small-loop(bufs: buffers this Exec allocated): address lookup, no data
            if Int(self.bufs[i]) == addr:
                var q = self.bufs.pop(i)
                _ = self.buf_sizes.pop(i)
                self.execution_profile.release(addr)
                q.unsafe_free()
                return
        raise Error("sequence: free names no buffer this host Exec allocated")

    def upload(mut self, dst: FP, src: FP, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_upload(dst, src, n)
        self.execution_profile.copy_timed(0, started)

    def _profiled_upload(mut self, dst: FP, src: FP, n: Int) raises:
        if n > 0:
            unsafe_memcpy(dest=dst, src=src, count=n)
            self.execution_profile.copied(3, n * 4)

    def leave(mut self, word: Int, src: FP, n: Int, form: Int) raises:
        raise Error("sequence: the CPU column keeps no device slot (an answer is host words here)")

    def download(mut self, dst: FP, src: FP, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_download(dst, src, n)
        self.execution_profile.copy_timed(1, started)

    def _profiled_download(mut self, dst: FP, src: FP, n: Int) raises:
        if n > 0 and Int(dst) != Int(src):
            unsafe_memcpy(dest=dst, src=src, count=n)
            self.execution_profile.copied(3, n * 4)

    def download_async(mut self, dst: FP, src: FP, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_download_async(dst, src, n)
        self.execution_profile.copy_timed(1, started)

    def _profiled_download_async(mut self, dst: FP, src: FP, n: Int) raises:
        self._profiled_download(dst, src, n)

    def bind(mut self, src: FP, n: Int) raises -> FP:
        return src

    def launch[OP: Int](mut self, a: Args, n: Int) raises:
        var started = self.execution_profile.clock()
        self._profiled_launch[OP](a, n)
        self.execution_profile.launched(OP, n, started)

    def _profiled_launch[OP: Int](mut self, a: Args, n: Int) raises:
        # lane ag-pass2-kernels: the launch profile (MOJOLEARN_AG_PROFILE),
        # as DeviceExec.launch; the host runs each launch before it returns,
        # so level 2 needs no sync. Off, one Int test.
        if self.profile == 0:
            self._launch[OP](a, n)
            return
        if n <= 0:
            return
        var t0 = 0
        if self.profile >= 2:
            t0 = Int(perf_counter_ns())
        self._launch[OP](a, n)
        var ns = 0
        if self.profile >= 2:
            ns = Int(perf_counter_ns()) - t0
        launch_profile_record(OP, n, ns, self.profile)

    def _launch[OP: Int](mut self, a: Args, n: Int) raises:
        if n <= 0:
            return
        # lane ag-pass6-gemm (BIT VERSION, sequence/gemm_split.mojo): the
        # products the shape rule selects take the split-K order, one
        # OP_GK_SPLIT element a cell (DeviceExec takes the same rule, so the
        # same words); the column sums of OP_AGK_GEMM_EPI stay OP_COLSUM_DIV.
        # TOMBSTONE: MOJOLEARN_IDN_GEMM_SPLITK_OFF (unmeasured old path, EXP:2180 PENDING: the GEMM without the split-K order; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at f15596c0c6.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_GEMM_SPLITK_OFF.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        comptime if GEMM_SPLITK and (OP == OP_GEMM or OP == OP_GEMM_EPI or OP == OP_AGK_GEMM_EPI):
            if gemm_split_on[OP](a):
                self._launch[OP_GK_SPLIT](gemm_split_args[OP](a), a.i0 * a.i1)
                return
        # OP_GK_SPLIT with i11 = 1: the cells, then B's column sums as the
        # hand path's OP_COLSUM_DIV (the device runs them in the same launch)
        comptime if OP == OP_GK_SPLIT:
            if a.i11 != 0:
                var g = a
                g.i11 = 0
                self._launch[OP_GK_SPLIT](g, n)
                self.launch[OP_COLSUM_DIV](agk_colsum_args(a), a.i1)
                return
        comptime if OP == OP_GEMM:
            self._gemm(a)
            return
        # The device's fused launches (Apple speed, 2026-09-28) run here as
        # the launches they fuse, so the GEMM keeps the host kernel: the
        # same cells in the same order either way.
        comptime if OP == OP_GEMM_EPI or OP == OP_AGK_GEMM_EPI:
            self._gemm(a)
            self._launch[OP_GEMM_EPI_TAIL](a, n)
            comptime if OP == OP_AGK_GEMM_EPI:
                # i11 = 1 (lane ag-pass3-impl): B's column sums, the device
                # tile's epilogue, as the hand path's OP_COLSUM_DIV
                if a.i11 != 0:
                    self.launch[OP_COLSUM_DIV](agk_colsum_args(a), a.i1)
            return
        comptime if OP == OP_CELL_FWD_H:
            # h_prev @ W_hh^T into GH, + b_hh, then the cell
            var B = a.i1
            var H = a.i2
            var GH = gates_of(a.i0) * H
            var g = Args()
            g.p0 = a.p3
            g.p1 = a.p7
            g.p2 = a.p1
            g.i0 = B
            g.i1 = GH
            g.i2 = H
            g.i3 = H
            g.i4 = 1
            g.i5 = 1
            g.i6 = H
            g.i8 = GH
            self._gemm(g)
            var bb = Args()
            bb.p0 = a.p1
            bb.p1 = a.p8
            bb.p2 = a.p1
            bb.i0 = B
            bb.i1 = GH
            bb.i2 = GH
            bb.i3 = GH
            self._launch[OP_BIAS](bb, B * GH)
            self._launch[OP_CELL_FWD](a, n)
            return
        comptime if OP == OP_CELL_BWD_H:
            # dh += dGH_{s+1} @ W_hh (when a later step exists), then the cell
            if a.i3 != 0:
                var B = a.i1
                var H = a.i2
                var GH = gates_of(a.i0) * H
                var g = Args()
                g.p0 = a.p9.unsafe_offset(a.i4)
                g.p1 = a.p11
                g.p2 = a.p5
                g.i0 = B
                g.i1 = H
                g.i2 = GH
                g.i3 = GH
                g.i4 = 1
                g.i5 = H
                g.i6 = 1
                g.i7 = 1
                g.i8 = H
                self._gemm(g)
            self._launch[OP_CELL_BWD](a, n)
            return
        comptime if OP == OP_CELL_BWD_H_MASK:
            # lane seq-blocks-3: OP_CELL_BWD_H's GEMM, then the cell with the length mask (sequence/ops.mojo
            # op_cell_bwd_h_mask: p4 carries the lengths, c_t is p3 + B H)
            var m = a
            # c_t is p3 + i5, the host-set offset (-B H in the reverse direction; lane nn-recurrent, lane
            # diverge-metal-1: no select, the device body's form)
            m.p4 = a.p3.unsafe_offset(a.i5)
            m.p11 = a.p4
            m.i9 = 1
            if a.i3 != 0:
                var H = a.i2
                var GH = gates_of(a.i0) * H
                var g = Args()
                g.p0 = a.p9.unsafe_offset(a.i4)
                g.p1 = a.p11
                g.p2 = a.p5
                g.i0 = a.i1
                g.i1 = H
                g.i2 = GH
                g.i3 = GH
                g.i4 = 1
                g.i5 = H
                g.i6 = 1
                g.i7 = 1
                g.i8 = H
                self._gemm(g)
            self._launch[OP_CELL_BWD](m, n)
            return
        var tasks = host_launch_tasks(n, _element_weight[OP](a), self.workers)
        if tasks <= 1:
            comptime if host_range_served[OP]():
                host_range[OP](0, n, a)
            else:
                for t in range(n):
                    _host_apply[OP](t, a)
            return
        var chunk = host_predict_chunk(n, tasks)

        def _chunk(c: Int) {imm a, imm chunk, imm n}:
            var lo = c * chunk
            var hi = min(lo + chunk, n)
            comptime if host_range_served[OP]():
                host_range[OP](lo, hi, a)
            else:
                for t in range(lo, hi):
                    _host_apply[OP](t, a)

        host_parallelize(_chunk, tasks)

    def _gemm(mut self, a: Args) raises:
        """OP_GEMM over `sequence/host_gemm.mojo`: row ranges on threads,
        each row's cells W columns at a time; every cell `op_gemm`'s bits."""
        var M = a.i0
        var N = a.i1
        var K = a.i2
        var bp = a.p1
        var ldb = a.i5
        if a.i6 != 1 and K > 0:
            if K * N > self.panel_cap:
                self.execution_profile.release(Int(self.panel))
                self.panel.unsafe_free()
                self.panel = FP(unsafe_from_address=Int(unsafe_alloc[Float32](K * N)))
                self.panel_cap = K * N
                self.execution_profile.allocation(Int(self.panel), self.panel_cap * 4)
            host_gemm_pack(a, self.panel)
            bp = self.panel
            ldb = N
        var tasks = host_launch_tasks(M, max(N * K, 1), self.workers)
        if tasks <= 1:
            host_gemm_rows(a, bp, ldb, 0, M)
            return
        var chunk = host_predict_chunk(M, tasks)

        def _rows(c: Int) {imm a, imm bp, imm ldb, imm chunk, imm M}:
            var lo = c * chunk
            host_gemm_rows(a, bp, ldb, lo, min(lo + chunk, M))

        host_parallelize(_rows, tasks)

    def sync(mut self) raises:
        var started = self.execution_profile.clock()
        self.execution_profile.waited(started)

    def kept_find(mut self, key: Int) -> Int:
        return self.kept.find(key)

    def kept_add(mut self, key: Int, p: FP, n: Int) raises:
        self.kept.add(key, Int(p), n)
        while True:  # driver-loop: over the kept store's evictions (a few tables)
            var gone = self.kept.evict()
            if gone == 0:
                break
            self.free(FP(unsafe_from_address=gone))

    def execution_profile_begin(mut self) raises:
        if self.execution_profile.enabled:
            raise Error("ValueError: an execution profile is already active")
        self.execution_profile = ExecutionProfile()
        self.execution_profile.enabled = True
        for i in range(len(self.bufs)):  # driver-loop: over retained executor allocations
            self.execution_profile.allocation(Int(self.bufs[i]), self.buf_sizes[i] * 4, True)
        self.execution_profile.allocation(Int(self.panel), self.panel_cap * 4, True)

    def execution_profile_end(mut self) raises -> ExecutionProfile:
        if not self.execution_profile.enabled:
            raise Error("ValueError: no execution profile is active")
        self.sync()
        self.execution_profile.made = self.execution_profile.allocations  # (this executor keeps no storage: each is made)
        self.execution_profile.enabled = False
        return self.execution_profile.copy()

    # Lane x7b-step-ops-host-arm: the block step ops' host arm
    # (autograd/block_step_host.mojo), reached by generic session code
    # through the Exec trait.
    def step_run(mut self, code: Int, bufs: List[FP], counts: List[Int], ints: List[Int], fs: List[Float32],
                 y_out: FP, record: Bool) raises:
        host_step_run(self.steps, code, bufs, counts, ints, fs, y_out, record)

    def step_backward(mut self, w: FP, s: FP, q: FP, d_out: FP, d_x: FP, d_w: FP) raises:
        host_step_backward(self.steps, w, s, q, d_out, d_x, d_w)

    def step_reports(mut self, code: Int, w_addr: Int, s_addr: Int, dsts: List[Int]) raises:
        host_block_step_reports(self.steps, code, w_addr, s_addr, dsts)

    def step_forget(mut self, addr: Int):
        self.steps.forget(addr)

    def step_append_restore(mut self, kvs: List[Int], words: List[Int]) raises:
        host_attn_append_restore(self.steps, kvs, words)

    def step_weights_changed(mut self, addr: Int):
        self.steps.weights_changed(addr)

    def step_clear(mut self):
        self.steps.clear()

    # Lane x56d: the generation ops' host arm (autograd/generation_host.mojo).
    def gen_pick(mut self, logits: FP, n_logits: Int, rows: FP, n_rows: Int, ints: List[Int], fs: List[Float32],
                 ids: FP) raises:
        lm_pick_host(logits, n_logits, rows, n_rows, ints, fs, ids)

    def gen_alive(mut self, rows: FP, n_rows: Int, b: Int, dst: FP) raises:
        lm_alive_host(rows, n_rows, b, dst)

    # Lane m2-neural-leftovers: the chunked LM head op's host arm
    # (autograd/lm_head_v2_host.mojo), reached through the Exec trait.
    def lm_head_v2_host(mut self, backward: Bool, bufs: List[FP], rows: Int, vocab: Int, width: Int) raises:
        lm_head_v2_host_run(backward, bufs, rows, vocab, width)

    # Lane r1-restore-measured-winners: the small MLP op's host arm
    # (autograd/small_mlp_host.mojo), reached through the Exec trait.
    def small_mlp_host(mut self, backward: Bool, bufs: List[FP], dims: List[Int]) raises:
        small_mlp_host_run(backward, bufs, dims)

    # Lane r1-restore-measured-winners: the CNN conv block and head ops'
    # host arm (autograd/cnn_block_host.mojo), reached through the Exec trait.
    def cnn_op_host(mut self, op: Int, bufs: List[FP], cprm: List[Int32], pprm: List[Int32],
                    words: List[Int]) raises:
        cnn_op_host_run(op, bufs, cprm, pprm, words)
