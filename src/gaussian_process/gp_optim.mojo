# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Kernel hyperparameter optimization ON THE DEVICE (cgr4-device-optim-gp,
2026-10-03): DEVIATION 2881's projected L-BFGS (`gp_optim_items.mojo`) with
its state resident in device buffers, evaluating the likelihood and its
gradient in place (`gpr_lml_grad_host`'s kernels, in its order) at the
parameter table the optimizer writes from theta. One call runs every start
on the measured 0.8.66 loop (`potrf_lower` with its info read, the stop word
read per evaluation; lane restore-classical-measured-routes). Before, the
state machine was
Python (`_gp_optimizer.py`) and every evaluation rebuilt the kernel on the
host, uploaded X and y, and downloaded the likelihood and the gradient.

The kernel matrix and its gradient are `kernel_gradient.mojo::
gp_kernel_matrix_grad`'s launches, in its order, except that a CONST or
WHITE leaf reads its value from the device parameter table
(`gp_const_dev_kernel` / `gp_white_dev_kernel`: the same `ftz(value)` per
cell) and the length scales are read from the device table as they always
were."""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import ftz
from cholesky.checks.potrf import (
    CHOL_ELEM_TPB,
    CHOL_NB_PINNED,
    CHOL_PANEL_TPB,
    add_jitter,
    chol_default_nb_hint,
    chol_nb_for,
    chol_validate_jitter,
    chol_workspace_floats,
    enqueue_logdet,
    potrf_lower,
)
from cholesky.impl.matrix.detail.matrix import copy_vector_from_matrix_diagonal_kernel
from cholesky.logdet_fold import logdet_blocks
from cholesky.checks.trsm import CHOL_SOLVE_TPB, cho_solve
from core.device_zero import enqueue_fill
from core.device_scan import device_first_nonfinite
from core.fold_x_device import fold_x_fill
from core.admitted_refusals import admitted_finite_wording
from core.identity_trace import IdentityTrace
from gaussian_process.checks.kernels import (
    GP_ELEM_TPB,
    GP_K_CONST,
    GP_K_MINMAX,
    GP_K_TANIMOTO,
    GP_K_PROD,
    GP_K_RBF,
    GP_K_SUM,
    GP_K_WHITE,
    GPKernelSpec,
    GP_IDN_PRESCALE,
    GP_NU_GENERAL,
    gp_any,
    gp_combine_kernel,
    gp_copy_kernel,
    gp_kernel_stack_floats,
    gp_leaf_launch,
    gp_matern_kernel,
    gp_matern_nu_launch,
    gp_matern_nu_selector,
    gp_pow_launch,
    gp_prescale_kernel,
    gp_rbf_kernel,
    gp_sqrt3,
    gp_sqrt5,
    gp_validate_kernel,
)
from gaussian_process.gp_fp_items import gp_fp_value, gp_fp_similarity, gp_fp_scaled
from gaussian_process.checks.kernel_gradient import (
    GP_GRAD_MATERN05,
    GP_GRAD_RBF,
    gp_leaf_grad_launch,
    gp_ls_grad_kernel,
    gp_ls_grad_pre_kernel,
    gp_matern_nu_grad_launch,
    gp_pow_grad_launch,
)
from gaussian_process.gp_leaf_cells import GP_K_POW, gp_leaf_is_table
from gaussian_process.estimator import (
    GP_GRAD_TPB,
    GP_YDOT_TPB,
    _family_ctx,
    _gp,
    _length_scale_table,
    _upload,
    gp_eye_kernel,
    gp_grad_fin_kernel,
    gp_grad_part_kernel,
    gp_log_marginal_likelihood_value,
    gp_validate_alpha,
    gp_validate_data,
    gp_validate_targets,
    gpr_ydot_fin_kernel,
    gpr_ydot_part_kernel,
)
from gaussian_process.gp_grad_items import gp_free_count, gp_grad_blocks
from gaussian_process.gpc_items import gpc_fold_blocks
from gaussian_process.gpr_targets import gpr_targets_grad_part, gpr_targets_ydot
from gaussian_process.host.gp_theta import gp_grad_half
from gaussian_process.gp_optim_items import (
    GP_OPT_MAX_ITER,
    GP_OPT_MAX_LS,
    GP_OPT_SI_BEST,
    GP_OPT_SI_LEN,
    GP_OPT_SI_STOP,
    GP_OPT_TPB,
    GP_STOP_RUNNING,
    gp_opt_final_item,
    gp_opt_init_item,
    gp_opt_run_end_item,
    gp_opt_st_len,
    gp_opt_step_item,
    gp_opt_theta_map,
)

comptime _P = MutPointer[Float32, MutAnyOrigin]
#: perf-audit-12: the most words of kept fingerprint similarities a fit holds (1 GiB of float32; the fit already
#: holds n x n blocks of the same size per stack slot): larger fits recompute the similarity per evaluation, as before
comptime GP_FP_KEEP_WORDS = 1 << 28
comptime _I = MutPointer[Int32, MutAnyOrigin]


@fieldwise_init
struct GPOptResult(Movable):
    """The optimizer's answer: `theta` and `values` (the float32
    hyperparameters that run there) of the winning run, theta order;
    `runs` = n_iter, n_eval, stop, f per run; `best` the winning run."""

    var theta: List[Float32]
    var values: List[Float32]
    var runs: List[Float32]
    var best: Int


@always_inline
def _gi(buf: DeviceBuffer[DType.int32]) -> _I:
    return _I(unsafe_from_address=Int(buf.unsafe_ptr()))


def gp_const_dev_kernel(out_k: _P, mn_in: Int32, par: _P, node: Int32):
    """`gp_const_kernel` with the value read from the parameter table."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(mn_in):
        out_k.unsafe_store(t, ftz(par.unsafe_load(Int(node))))


def gp_fp_dev_kernel(out_k: _P, x: _P, n_in: Int32, d_in: Int32, minmax_in: Int32, par: _P, node: Int32):
    """`gp_fp_kernel` over `K(X, X)` with the variance read from the
    parameter table (lane chem-graph-4)."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= n * n:
        return
    var i = t // n
    var j = t - i * n
    out_k.unsafe_store(t, gp_fp_value(x, i, x, j, Int(d_in), Int(minmax_in) != 0, par.unsafe_load(Int(node))))


def gp_fp_sim_dev_kernel(out_s: _P, x: _P, n_in: Int32, d_in: Int32, minmax_in: Int32):
    """The similarity of `K(X, X)` for a fingerprint leaf, before its variance (perf-audit-12): once per fit, kept
    across the optimizer's evaluations (`gp_fp_scale_dev_kernel`)."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= n * n:
        return
    var i = t // n
    var j = t - i * n
    out_s.unsafe_store(t, gp_fp_similarity(x, i, x, j, Int(d_in), Int(minmax_in) != 0))


def gp_fp_scale_dev_kernel(out_k: _P, sim: _P, cells_in: Int32, par: _P, node: Int32):
    """`gp_fp_dev_kernel` from the kept similarity: its last statement only (`gp_fp_scaled`), the same word."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(cells_in):
        out_k.unsafe_store(t, gp_fp_scaled(par.unsafe_load(Int(node)), sim.unsafe_load(t)))


def gp_fp_kept_leaves(kernel: GPKernelSpec, n: Int) -> Int:
    """The fingerprint leaves whose similarities an optimizer keeps across its evaluations (perf-audit-12): all of
    them while their n x n blocks stay within GP_FP_KEEP_WORDS, else 0. Once per fit."""
    var leaves = 0
    for t in range(len(kernel.kinds)):  # driver-loop: over the kernel's postfix nodes (model structure)
        var kind = Int(kernel.kinds[t])
        if kind == GP_K_TANIMOTO or kind == GP_K_MINMAX:
            leaves += 1
    return leaves if leaves * n * n <= GP_FP_KEEP_WORDS else 0


def gp_fp_keep(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], kernel: GPKernelSpec, n: Int, d: Int, leaves: Int
) raises -> DeviceBuffer[DType.float32]:
    """The `leaves` similarities of `gp_fp_kept_leaves`, n x n each in postfix order; they depend on X alone, so every
    evaluation of every restart reads them. One unread word when none is kept. ASYNCHRONOUS."""
    var cells = n * n
    var dfps = ctx.enqueue_create_buffer[DType.float32](leaves * cells if leaves > 0 else 1)
    if leaves > 0:
        var q = 0
        var grid = (cells + GP_ELEM_TPB - 1) // GP_ELEM_TPB
        for t in range(len(kernel.kinds)):  # driver-loop: over the kernel's postfix nodes (model structure)
            var kind = Int(kernel.kinds[t])
            if kind == GP_K_TANIMOTO or kind == GP_K_MINMAX:
                var ssub = dfps.create_sub_buffer[DType.float32](q * cells, cells)
                ctx.enqueue_function[gp_fp_sim_dev_kernel](
                    _gp(ssub), _gp(dx), Int32(n), Int32(d), Int32(1) if kind == GP_K_MINMAX else Int32(0),
                    grid_dim=(grid, 1, 1), block_dim=(GP_ELEM_TPB, 1, 1),
                )
                _ = ssub^
                q += 1
    return dfps^


def gp_white_dev_kernel(out_k: _P, n_in: Int32, par: _P, node: Int32):
    """`gp_white_kernel(is_self = 1, row start 0)` with the noise read from
    the parameter table."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= n * n:
        return
    var i = t // n
    var j = t - i * n
    if i == j:
        out_k.unsafe_store(t, ftz(par.unsafe_load(Int(node))))
    else:
        out_k.unsafe_store(t, Float32(0.0))


def gp_opt_init_kernel(
    st: _P, si: _I, tmap: _I, bnd: _P, dpar: _P, dls: _P, t: Int32, run: Int32, s0: UInt32, s1: UInt32
):
    gp_opt_init_item(Int(thread_idx.x), GP_OPT_TPB, Int(t), st, si, tmap, bnd, dpar, dls, Int(run), s0, s1)


# TOMBSTONE: MOJOLEARN_IDN_CHOL_OPS_FIT (decided B arm) deleted 2026-11-17 by lane/fb12-loser-arms: gp_opt_step_kernel and gp_opt_advance_kernel, the device run sequencer's kernels; code recoverable at 2203db7094.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_OPS_FIT.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.


# TOMBSTONE: gp_opt_run_end_kernel and the per-evaluation host loop of gpr_optimize_device (superseded by the device run sequencer) deleted 2026-11-09 by lane/n8-gp-krr-smo; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/N8_GP_OPT_DEVICE_RUNS.patch
# RESTORED 2026-11-13 (lane restore-classical-measured-routes): the
# per-evaluation host loop and its two kernels are the default again (the
# measured 0.8.66 route); the device run sequencer (-D
# MOJOLEARN_IDN_CHOL_OPS_FIT) was deleted 2026-11-17.


def gp_opt_step_host_kernel(
    st: _P, si: _I, tmap: _I, dpar: _P, dls: _P, ydot: _P, work: _P, n: Int32, lml: _P, graw: _P,
    t: Int32, info: Int32, targets: Int32,
):
    """0.8.66's `gp_opt_step_kernel`: the optimizer's
    step after an evaluation, `info` read home by `potrf_lower`. Thread 0
    first combines the likelihood's three scalar terms
    (`gp_log_marginal_likelihood_value(y^T alpha_, log|K| at work[n], n)`,
    the fit's own) into `lml`, summed over the `targets` ascending (one word
    of `ydot` each; lane w708a); thread 0 is also the only reader of it in
    the step."""
    if Int(thread_idx.x) == 0 and Int(info) == 0:
        var logdet = work.unsafe_load(Int(n))
        var value = gp_log_marginal_likelihood_value(ydot.unsafe_load(0), logdet, Int(n))
        for k in range(1, Int(targets)):
            value = ftz(value + gp_log_marginal_likelihood_value(ydot.unsafe_load(k), logdet, Int(n)))
        lml.unsafe_store(0, value)
    gp_opt_step_item(Int(thread_idx.x), GP_OPT_TPB, Int(t), st, si, tmap, dpar, dls, lml, graw, Int(info))


def gp_opt_run_end_kernel(st: _P, si: _I, rec: _P, t: Int32, run: Int32):
    gp_opt_run_end_item(Int(thread_idx.x), GP_OPT_TPB, Int(t), st, si, rec, Int(run))


def gp_opt_final_kernel(st: _P, tmap: _I, dpar: _P, dls: _P, res: _P, t: Int32):
    gp_opt_final_item(Int(thread_idx.x), GP_OPT_TPB, Int(t), st, tmap, dpar, dls, res)


def gp_kernel_matrix_grad_dev(
    ctx: DeviceContext,
    mut kout: DeviceBuffer[DType.float32],
    x_input: DeviceBuffer[DType.float32],
    mut dpar: DeviceBuffer[DType.float32],
    mut dls: DeviceBuffer[DType.float32],
    mut stack: DeviceBuffer[DType.float32],
    mut dgrad: DeviceBuffer[DType.float32],
    n: Int,
    d: Int,
    spec: GPKernelSpec,
    free: List[Int32],
    xs_input: DeviceBuffer[DType.float32],
    fp_sim_input: DeviceBuffer[DType.float32],
    fp_kept: Bool,
    elem_tpb: Int = GP_ELEM_TPB,
) raises:
    """`gp_kernel_matrix_grad`'s walk and launches, CONST and WHITE values
    from the device parameter table `dpar` (one float per postfix node).
    ASYNCHRONOUS. `xs_input` is the caller's n x d scratch for the scaled
    copy of X (GP_IDN_PRESCALE; rewritten per RBF / Matern leaf, unread
    when the define is off). With `fp_kept`, `fp_sim_input` holds every
    fingerprint leaf's similarity (n x n each, in postfix order, made once
    per fit by the caller with `gp_fp_sim_dev_kernel`), and a fingerprint
    leaf is one scale."""
    var fp_sim = fp_sim_input.create_sub_buffer[DType.float32](0, len(fp_sim_input))
    var fi = 0  # the fingerprint leaves met so far (their slot in fp_sim)
    var x = x_input.create_sub_buffer[DType.float32](0, len(x_input))
    var x2 = x_input.create_sub_buffer[DType.float32](0, len(x_input))
    var xs = xs_input.create_sub_buffer[DType.float32](0, len(xs_input))
    var xs2 = xs_input.create_sub_buffer[DType.float32](0, len(xs_input))
    var cells = n * n
    var grid = (cells + elem_tpb - 1) // elem_tpb
    var sqrt3 = gp_sqrt3()
    var sqrt5 = gp_sqrt5()
    var pp = _gp(dpar)
    var sp = 0
    var gi = 0
    var first = List[Int]()
    var count = List[Int]()
    for t in range(len(spec.kinds)):
        var kind = Int(spec.kinds[t])
        if kind == GP_K_SUM or kind == GP_K_PROD:
            var lhs = stack.create_sub_buffer[DType.float32]((sp - 2) * cells, cells)
            var rhs = stack.create_sub_buffer[DType.float32]((sp - 1) * cells, cells)
            var fb = first.pop()
            var cb = count.pop()
            var fa = first.pop()
            var ca = count.pop()
            if kind == GP_K_PROD:
                for q in range(ca):
                    var gsub = dgrad.create_sub_buffer[DType.float32]((fa + q) * cells, cells)
                    ctx.enqueue_function[gp_combine_kernel](
                        gsub.unsafe_ptr(), rhs.unsafe_ptr(), Int32(cells), Int32(1),
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                    _ = gsub^
                for q in range(cb):
                    var gsub = dgrad.create_sub_buffer[DType.float32]((fb + q) * cells, cells)
                    ctx.enqueue_function[gp_combine_kernel](
                        gsub.unsafe_ptr(), lhs.unsafe_ptr(), Int32(cells), Int32(1),
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                    _ = gsub^
            ctx.enqueue_function[gp_combine_kernel](
                lhs.unsafe_ptr(), rhs.unsafe_ptr(), Int32(cells),
                Int32(1) if kind == GP_K_PROD else Int32(0),
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            _ = lhs^
            _ = rhs^
            first.append(fa)
            count.append(ca + cb)
            sp -= 1
            continue
        if kind == GP_K_POW:
            # the operand's gradients first: they read its value before it is raised
            var top = stack.create_sub_buffer[DType.float32]((sp - 1) * cells, cells)
            var last = len(count) - 1
            gp_pow_grad_launch(ctx, dgrad, gp_any(top), first[last], count[last], cells, spec.params[t], elem_tpb)
            gp_pow_launch(ctx, gp_any(top), cells, spec.params[t], elem_tpb)
            _ = top^
            continue

        var slot = stack.create_sub_buffer[DType.float32](sp * cells, cells)
        var is_free = Int(free[t]) != 0
        first.append(gi)
        if kind == GP_K_CONST:
            ctx.enqueue_function[gp_const_dev_kernel](
                _gp(slot), Int32(cells), pp, Int32(t),
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, cells)
                ctx.enqueue_function[gp_const_dev_kernel](
                    _gp(gsub), Int32(cells), pp, Int32(t),
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                _ = gsub^
                gi += 1
                count.append(1)
            else:
                count.append(0)
        elif kind == GP_K_WHITE:
            ctx.enqueue_function[gp_white_dev_kernel](
                _gp(slot), Int32(n), pp, Int32(t),
                grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
            )
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, cells)
                ctx.enqueue_function[gp_white_dev_kernel](
                    _gp(gsub), Int32(n), pp, Int32(t),
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                _ = gsub^
                gi += 1
                count.append(1)
            else:
                count.append(0)
        elif kind < GP_K_SUM:
            var ln = Int(spec.ls_len[t])
            var lsview = dls.create_sub_buffer[DType.float32](Int(spec.ls_off[t]), ln)
            var form = GP_GRAD_RBF
            # GP_IDN_PRESCALE: X / length_scale once per leaf (the table the
            # optimizer's step wrote), then the cells fold the quotients
            var ls_arg = spec.ls_len[t]
            var xa = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var xb = x2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            comptime if GP_IDN_PRESCALE:
                ctx.enqueue_function[gp_prescale_kernel](
                    xs.unsafe_ptr(), x.unsafe_ptr(), lsview.unsafe_ptr(),
                    Int32(n), Int32(d), spec.ls_len[t],
                    grid_dim=((n * d + elem_tpb - 1) // elem_tpb, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                ls_arg = Int32(0)
                xa = xs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                xb = xs2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            if kind == GP_K_RBF:
                ctx.enqueue_function[gp_rbf_kernel](
                    slot.unsafe_ptr(), xa, xb, lsview.unsafe_ptr(),
                    Int32(n), Int32(n), Int32(d), ls_arg,
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
            else:
                var nu_sel = gp_matern_nu_selector(spec.params[t])
                form = GP_GRAD_MATERN05 + nu_sel
                if nu_sel != GP_NU_GENERAL:
                    ctx.enqueue_function[gp_matern_kernel](
                        slot.unsafe_ptr(), xa, xb, lsview.unsafe_ptr(),
                        Int32(n), Int32(n), Int32(d), ls_arg, Int32(nu_sel), sqrt3, sqrt5,
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                elif not is_free:
                    gp_matern_nu_launch(ctx, gp_any(slot), xa, xb, gp_any(lsview), n, n, d, ls_arg, spec.params[t],
                                        elem_tpb)
            if is_free and form == GP_GRAD_MATERN05 + GP_NU_GENERAL:
                # the value and the gradients from one Bessel pair a cell
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, ln * cells)
                gp_matern_nu_grad_launch(ctx, gp_any(slot), gp_any(gsub), xa, gp_any(lsview), n, d, spec.ls_len[t],
                                         Int(ls_arg) == 0, spec.params[t], elem_tpb)
                _ = gsub^
                gi += ln
                count.append(ln)
            elif is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, ln * cells)
                comptime if GP_IDN_PRESCALE:
                    ctx.enqueue_function[gp_ls_grad_pre_kernel](
                        gsub.unsafe_ptr(), slot.unsafe_ptr(), xs.unsafe_ptr(),
                        Int32(n), Int32(d), Int32(ln), Int32(form), sqrt3, sqrt5,
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                else:
                    ctx.enqueue_function[gp_ls_grad_kernel](
                        gsub.unsafe_ptr(), slot.unsafe_ptr(), x.unsafe_ptr(), lsview.unsafe_ptr(),
                        Int32(n), Int32(d), Int32(ln), Int32(form), sqrt3, sqrt5,
                        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                    )
                _ = gsub^
                gi += ln
                count.append(ln)
            else:
                count.append(0)
            _ = lsview^
        elif gp_leaf_is_table(kind):
            # lane w737: the raw rows; the hyperparameters from the node's
            # entries of the device table the optimizer's step writes
            var table = dls.create_sub_buffer[DType.float32](Int(spec.ls_off[t]), Int(spec.ls_len[t]))
            gp_leaf_launch(ctx, gp_any(slot), gp_any(x), gp_any(x2), gp_any(table), n, n, d, spec, t, elem_tpb)
            var made = 0
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, len(dgrad) - gi * cells)
                made = gp_leaf_grad_launch(ctx, gp_any(gsub), gp_any(slot), gp_any(x), gp_any(table), n, d, spec, t,
                                           Int(free[t]), elem_tpb)
                _ = gsub^
            gi += made
            count.append(made)
            _ = table^
        else:
            # lane chem-graph-4: GP_K_TANIMOTO / GP_K_MINMAX, the variance from
            # the parameter table; d K / d log(variance) = K, a copy of the leaf.
            # perf-audit-12: the similarity depends on X alone; with `fp_kept`
            # it was made once per fit and each evaluation only scales it
            # (n^2 d work per evaluation before; the same word either way)
            if fp_kept:
                var ssub = fp_sim.create_sub_buffer[DType.float32](fi * cells, cells)
                ctx.enqueue_function[gp_fp_scale_dev_kernel](
                    _gp(slot), _gp(ssub), Int32(cells), pp, Int32(t),
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                _ = ssub^
            else:
                ctx.enqueue_function[gp_fp_dev_kernel](
                    _gp(slot), x.unsafe_ptr(), Int32(n), Int32(d),
                    Int32(1) if kind == GP_K_MINMAX else Int32(0), pp, Int32(t),
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
            fi += 1
            if is_free:
                var gsub = dgrad.create_sub_buffer[DType.float32](gi * cells, cells)
                ctx.enqueue_function[gp_copy_kernel](
                    gsub.unsafe_ptr(), slot.unsafe_ptr(), Int32(cells),
                    grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
                )
                _ = gsub^
                gi += 1
                count.append(1)
            else:
                count.append(0)
        _ = slot^
        sp += 1

    var root = stack.create_sub_buffer[DType.float32](0, cells)
    ctx.enqueue_function[gp_copy_kernel](
        kout.unsafe_ptr(), root.unsafe_ptr(), Int32(cells),
        grid_dim=(grid, 1, 1), block_dim=(elem_tpb, 1, 1),
    )
    _ = root^
    _ = x^
    _ = x2^
    _ = xs^
    _ = xs2^


# TOMBSTONE: MOJOLEARN_IDN_CHOL_OPS_FIT (decided B arm, the executor Cholesky ops; L40S ba08dac006 14 cells B 0.91-1.10x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_OPS_FIT.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
# (_gpr_optimize_ops_runs, the device run sequencer over the Cholesky ops)


def _gpr_optimize_host_runs(
    ctx: DeviceContext,
    mut dx: DeviceBuffer[DType.float32],
    mut dy: DeviceBuffer[DType.float32],
    mut dpar: DeviceBuffer[DType.float32],
    mut dls: DeviceBuffer[DType.float32],
    mut dbnd: DeviceBuffer[DType.float32],
    mut dtmap: DeviceBuffer[DType.int32],
    mut dk: DeviceBuffer[DType.float32],
    mut dstack: DeviceBuffer[DType.float32],
    mut dgrad: DeviceBuffer[DType.float32],
    mut dxs: DeviceBuffer[DType.float32],
    mut ddual: DeviceBuffer[DType.float32],
    mut dkinv: DeviceBuffer[DType.float32],
    mut dgpart: DeviceBuffer[DType.float32],
    mut dgraw: DeviceBuffer[DType.float32],
    mut dypart: DeviceBuffer[DType.float32],
    mut dyd: DeviceBuffer[DType.float32],
    mut dlml: DeviceBuffer[DType.float32],
    mut dst: DeviceBuffer[DType.float32],
    mut dsi: DeviceBuffer[DType.int32],
    mut drec: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    nt: Int,
    nb: Int,
    nbf: Int,
    n_runs: Int,
    kernel: GPKernelSpec,
    free: List[Int32],
    alpha: Float32,
    seed_lo: UInt32,
    seed_hi: UInt32,
    targets: Int,
) raises:
    """Every run of `gpr_optimize_device` on the measured 0.8.66 route (the
    default; copied from 4da49ab7a0^): per evaluation `potrf_lower` with
    its info read, `chol_logdet`'s two launches with the scalar left in
    `dwork[n]`, `cho_solve` for alpha_ and K_inv, the gradient fold, the
    step, and the stop word read home; the host enqueues each run's start
    and end. On return the optimizer state `dst` / `dsi` and the records
    `drec` are final; the caller enqueues the winner."""
    var nb_pin = chol_nb_for(n, CHOL_NB_PINNED)
    var ws = ctx.enqueue_create_buffer[DType.float32](chol_workspace_floats(n, nb_pin))
    var dwork = ctx.enqueue_create_buffer[DType.float32](n + 1)
    var dlparts = ctx.enqueue_create_buffer[DType.float32](2 * logdet_blocks(n))
    var hstop = ctx.enqueue_create_host_buffer[DType.int32](1)
    var stop_word = dsi.create_sub_buffer[DType.int32](GP_OPT_SI_STOP, 1)
    ctx.synchronize()
    var ctrace = IdentityTrace()
    # the likelihood's `n` (its `(n/2) log(2 pi)` term and log|K|'s slot in
    # dwork): a constant of the step's scalar combine, never a loop bound
    var eval_cap = GP_OPT_MAX_ITER * (GP_OPT_MAX_LS + 1) + 2
    var fp_leaves = gp_fp_kept_leaves(kernel, n)
    var fp_kept = fp_leaves > 0
    var dfps = gp_fp_keep(ctx, dx, kernel, n, n_features, fp_leaves)
    for run in range(n_runs):  # driver-loop: over optimizer restarts (model structure)
        ctx.enqueue_function[gp_opt_init_kernel](  # small-launch(nt: hyperparameters): one block over the kernel hyperparameters sets a start, never the rows
            _gp(dst), _gi(dsi), _gi(dtmap), _gp(dbnd), _gp(dpar), _gp(dls),
            Int32(nt), Int32(run), seed_lo, seed_hi,
            grid_dim=1, block_dim=GP_OPT_TPB,
        )
        var evals = 0
        while True:  # driver-loop: over optimizer evaluations, one stop-word read each, bounded by eval_cap
            evals += 1
            if evals > eval_cap:
                raise Error("gpr_optimize: the optimizer passed its evaluation cap without a stop word")
            # the likelihood and its gradient at the parameter table, in place
            gp_kernel_matrix_grad_dev(ctx, dk, dx, dpar, dls, dstack, dgrad, n, n_features, kernel, free, dxs, dfps,
                                      fp_kept)
            add_jitter(ctx, dk, n, alpha, CHOL_ELEM_TPB)
            var chol = potrf_lower(ctx, dk, ws, n, ctrace, chol_default_nb_hint(), CHOL_PANEL_TPB, CHOL_ELEM_TPB)
            var info = chol.info
            if info == 0:
                var diag = dwork.create_sub_buffer[DType.float32](0, n)
                var scalar = dwork.create_sub_buffer[DType.float32](n, 1)
                ctx.enqueue_function[copy_vector_from_matrix_diagonal_kernel](
                    diag.unsafe_ptr(), dk.unsafe_ptr(), Int32(n), Int32(n),
                    grid_dim=((n + CHOL_ELEM_TPB - 1) // CHOL_ELEM_TPB, 1, 1), block_dim=(CHOL_ELEM_TPB, 1, 1),
                )
                enqueue_logdet(ctx, _gp(diag), _gp(dlparts), _gp(scalar), n)
                _ = diag^
                _ = scalar^
                ctx.enqueue_copy(dst_buf=ddual, src_buf=dy)
                cho_solve(ctx, dk, ddual, n, targets, ctrace, CHOL_SOLVE_TPB)
                if targets > 1:
                    gpr_targets_ydot(ctx, dy, ddual, dypart, dyd, n, nbf, targets)
                else:
                    if nbf > 0:
                        ctx.enqueue_function[gpr_ydot_part_kernel](
                            _gp(dy), _gp(ddual), Int32(n), _gp(dypart), Int32(nbf),
                            grid_dim=(nbf + GP_YDOT_TPB - 1) // GP_YDOT_TPB, block_dim=GP_YDOT_TPB,
                        )
                    ctx.enqueue_function[gpr_ydot_fin_kernel](
                        _gp(dypart), Int32(nbf), _gp(dyd), grid_dim=1, block_dim=1
                    )
                enqueue_fill(ctx, dkinv, Float32(0.0))
                ctx.enqueue_function[gp_eye_kernel](
                    _gp(dkinv), Int32(n), grid_dim=(n + GP_YDOT_TPB - 1) // GP_YDOT_TPB, block_dim=GP_YDOT_TPB
                )
                cho_solve(ctx, dk, dkinv, n, n, ctrace, CHOL_SOLVE_TPB)
                if targets > 1:
                    gpr_targets_grad_part(ctx, ddual, dkinv, dgrad, dgpart, n, nb, nt, targets)
                else:
                    ctx.enqueue_function[gp_grad_part_kernel](
                        _gp(ddual), _gp(dkinv), _gp(dgrad), Int32(n), Int32(nb), Int32(nt * nb), _gp(dgpart),
                        grid_dim=(nt * nb + GP_GRAD_TPB - 1) // GP_GRAD_TPB, block_dim=GP_GRAD_TPB,
                    )
                ctx.enqueue_function[gp_grad_fin_kernel](
                    _gp(dgpart), Int32(nb), Int32(nt), gp_grad_half(), _gp(dgraw),
                    grid_dim=(nt + GP_GRAD_TPB - 1) // GP_GRAD_TPB, block_dim=GP_GRAD_TPB,
                )
            ctx.enqueue_function[gp_opt_step_host_kernel](  # small-launch(nt: hyperparameters): one block strides the theta-sized optimizer stages; n is a constant of the likelihood
                _gp(dst), _gi(dsi), _gi(dtmap), _gp(dpar), _gp(dls), _gp(dyd), _gp(dwork), Int32(n),
                _gp(dlml), _gp(dgraw), Int32(nt), Int32(info), Int32(targets),
                grid_dim=1, block_dim=GP_OPT_TPB,
            )
            # the one word home per evaluation: the stop word
            ctx.enqueue_copy(dst_ptr=hstop.unsafe_ptr(), src_buf=stop_word)
            ctx.synchronize()
            if Int(hstop.unsafe_ptr().unsafe_load(0)) != 0:
                break
        ctx.enqueue_function[gp_opt_run_end_kernel](  # small-launch(nt: hyperparameters): one block records one restart over the theta entries only
            _gp(dst), _gi(dsi), _gp(drec), Int32(nt), Int32(run), grid_dim=1, block_dim=GP_OPT_TPB,
        )
    ctx.synchronize()
    _ = hstop^
    _ = stop_word^
    _ = ws^
    _ = dwork^
    _ = dlparts^
    _ = dfps^  # the kept similarities, read by every evaluation above


def gpr_optimize_device(
    x: List[Float32],
    n_train: Int,
    n_features: Int,
    y: List[Float32],
    kernel: GPKernelSpec,
    free: List[Int32],
    bounds: List[Float32],
    alpha: Float32,
    n_restarts: Int,
    seed_lo: UInt32,
    seed_hi: UInt32,
    x_word: Int = 0,
    targets: Int = 1,
    y_word: Int = 0,
) raises -> GPOptResult:
    """DEVIATION 2881 from the kernel's theta and `n_restarts` Philox starts,
    every run on the device. `bounds` holds (lo, hi) per theta entry, the
    hyperparameter values (not their logs).

    `x_word` (lane vdf-scope-gp): 0 reads X from the list `x`; a negative
    word is THE FOLD X WORD (core/fold_x_device.mojo), a model-selection
    fold's rows in a fold store slot (`x` is then empty): one device copy of
    the same bytes and the finite test on the device, in the member's
    wording. `targets` T >= 2 (lane w708a): y is n_train x T row-major and
    the objective the sum of the targets' likelihoods."""
    var fold = x_word < 0
    if fold:
        if n_train <= 0 or n_features <= 0:
            raise Error("gpr: X must have at least one row and one feature, got " + String(n_train) + " x "
                        + String(n_features))
    else:
        gp_validate_data(x, n_train, n_features, String("X"))
    if y_word >= 0:  # (lane w1132c) below 0: y's hand-off slot, tested finite where the fit was handed it; `y` is empty
        gp_validate_targets(y, n_train * targets)
    gp_validate_kernel(kernel, n_features)
    gp_validate_alpha(alpha)
    chol_validate_jitter(alpha)
    var n = n_train
    var cells = n * n
    var nt = gp_free_count(kernel.kinds, kernel.ls_len, free)
    if nt < 1:
        raise Error("gpr_optimize: the kernel has no free hyperparameter")
    if len(bounds) != 2 * nt:
        raise Error(
            "gpr_optimize: bounds holds " + String(len(bounds)) + " values, the kernel's "
            + String(nt) + " free hyperparameters need " + String(2 * nt)
        )
    if n_restarts < 0:
        raise Error("gpr_optimize: n_restarts cannot be negative")
    var tmap = gp_opt_theta_map(kernel.kinds, kernel.ls_off, kernel.ls_len, free)
    var n_runs = 1 + n_restarts

    var ctx = _family_ctx()
    var dx: DeviceBuffer[DType.float32]
    if fold:
        dx = ctx.enqueue_create_buffer[DType.float32](n_train * n_features)
        fold_x_fill(ctx, dx, x_word, n_train * n_features)
        if device_first_nonfinite(ctx, dx, n_train * n_features) >= 0:
            raise Error("ValueError: " + admitted_finite_wording("GaussianProcessRegressor", "X"))
    else:
        dx = _upload(ctx, x)
    var dy: DeviceBuffer[DType.float32]
    if y_word < 0:
        dy = ctx.enqueue_create_buffer[DType.float32](n_train * targets)
        fold_x_fill(ctx, dy, y_word, n_train * targets)
    else:
        dy = _upload(ctx, y)
    var dpar = _upload(ctx, kernel.params)
    var dls = _upload(ctx, _length_scale_table(kernel))
    var dbnd = _upload(ctx, bounds)
    var dtmap = ctx.enqueue_create_buffer[DType.int32](nt)
    var htmap = ctx.enqueue_create_host_buffer[DType.int32](nt)
    for i in range(nt):
        htmap.unsafe_ptr().unsafe_store(i, tmap[i])
    ctx.enqueue_copy(dst_buf=dtmap, src_ptr=htmap.unsafe_ptr())
    var dk = ctx.enqueue_create_buffer[DType.float32](cells)
    var dstack = ctx.enqueue_create_buffer[DType.float32](gp_kernel_stack_floats(n, n))
    var dgrad = ctx.enqueue_create_buffer[DType.float32](max(nt * cells, 1))
    # GP_IDN_PRESCALE's scaled copy of X, one for the whole run
    var dxs = ctx.enqueue_create_buffer[DType.float32](max(n * n_features, 1))
    var ddual = ctx.enqueue_create_buffer[DType.float32](n * targets)
    var dkinv = ctx.enqueue_create_buffer[DType.float32](cells)
    var nb = gp_grad_blocks(n)
    var dgpart = ctx.enqueue_create_buffer[DType.float32](max(nt * nb, 1))
    var dgraw = ctx.enqueue_create_buffer[DType.float32](nt)
    var nbf = gpc_fold_blocks(n)
    var dypart = ctx.enqueue_create_buffer[DType.float32](max(nbf * targets, 1))
    var dyd = ctx.enqueue_create_buffer[DType.float32](targets)
    var dlml = ctx.enqueue_create_buffer[DType.float32](1)
    var dst = ctx.enqueue_create_buffer[DType.float32](gp_opt_st_len(nt))
    var dsi = ctx.enqueue_create_buffer[DType.int32](GP_OPT_SI_LEN)
    var drec = ctx.enqueue_create_buffer[DType.float32](n_runs * 4)
    var dout = ctx.enqueue_create_buffer[DType.float32](2 * nt)
    enqueue_fill(ctx, dst, Float32(0.0))
    ctx.synchronize()
    _ = htmap^

    # ROUTE (lane restore-classical-measured-routes, 2026-11-13): the
    # measured 0.8.66 loop: `potrf_lower` with its info read per panel, the
    # stop word read per evaluation, the host enqueuing each run's start and
    # end.
    # TOMBSTONE: MOJOLEARN_IDN_CHOL_OPS_FIT (decided B arm, the executor Cholesky ops; L40S ba08dac006 14 cells B 0.91-1.10x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_OPS_FIT.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
    _gpr_optimize_host_runs(
        ctx, dx, dy, dpar, dls, dbnd, dtmap, dk, dstack, dgrad, dxs, ddual, dkinv, dgpart, dgraw, dypart,
        dyd, dlml, dst, dsi, drec, n, n_features, nt, nb, nbf, n_runs, kernel, free, alpha, seed_lo, seed_hi,
        targets,
    )
    ctx.enqueue_function[gp_opt_final_kernel](  # small-launch(nt: hyperparameters): one block writes the winning theta, a few entries only
        _gp(dst), _gi(dtmap), _gp(dpar), _gp(dls), _gp(dout), Int32(nt), grid_dim=1, block_dim=GP_OPT_TPB,
    )
    # the results land straight in their lists (no host unpack loops)
    var theta = List[Float32](length=nt, fill=Float32(0.0))
    var values = List[Float32](length=nt, fill=Float32(0.0))
    var runs = List[Float32](unsafe_uninit_length=n_runs * 4)
    var hsi = ctx.enqueue_create_host_buffer[DType.int32](GP_OPT_SI_LEN)
    var out_theta = dout.create_sub_buffer[DType.float32](0, nt)
    var out_values = dout.create_sub_buffer[DType.float32](nt, nt)
    ctx.enqueue_copy(dst_ptr=runs.unsafe_ptr(), src_buf=drec)
    ctx.enqueue_copy(dst_ptr=theta.unsafe_ptr(), src_buf=out_theta)
    ctx.enqueue_copy(dst_ptr=values.unsafe_ptr(), src_buf=out_values)
    ctx.enqueue_copy(dst_ptr=hsi.unsafe_ptr(), src_buf=dsi)
    ctx.synchronize()
    var best = Int(hsi.unsafe_ptr().unsafe_load(GP_OPT_SI_BEST))
    _ = out_theta^
    _ = out_values^
    _ = hsi^
    _ = dx^
    _ = dy^
    _ = dpar^
    _ = dls^
    _ = dbnd^
    _ = dtmap^
    _ = dk^
    _ = dstack^
    _ = dgrad^
    _ = dxs^
    _ = ddual^
    _ = dkinv^
    _ = dgpart^
    _ = dgraw^
    _ = dypart^
    _ = dyd^
    _ = dlml^
    _ = dst^
    _ = dsi^
    _ = drec^
    _ = dout^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return GPOptResult(theta^, values^, runs^, best)
