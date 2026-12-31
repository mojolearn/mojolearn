# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""Binary logistic regression TRAINING on the host, for a box with no GPU
(workstream E batch 2, the logistic lane,
2026-09-14): cuML's quasi-Newton solver, the L-BFGS arm.

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu` or a `DeviceContext`,
and no GPU binding imports this file. Every kernel and every host scalar of
the fit is spelled a SECOND time from `glm/impl/qn/`, statement for
statement, with the arithmetic leaves of `checks/numerics.mojo`
(`ftz`, `identical_mul_add`, `identical_exp`, `identical_log`), the pinned
cell of `core/classical_host_predict.mojo`, `host_xty` of
`glm/host/glm_oracle.mojo` and the STATS_TPB halving tree of
`decomposition/host/pca_oracle.mojo`.

WHAT IS RESTATED, AND WHERE THE ORIGINAL IS.

  `host_dot`, `host_squared_norm`, `host_nrm_max`, `host_nrm2`
                           `dot_kernel`, `dot_self_kernel`, `nrm_max_kernel`,
                           `nrm2`, `glm/impl/qn/simple_mat/dense.mojo`
                           (DEVIATION 547): ONE block of STATS_TPB lanes
                           striding the vector, `acc = fma(u, v, acc)` with
                           no flush inside, the halving tree, `ftz` of the
                           total; the max is a selection; the root is the
                           host's Float32 `sqrt`.
  `host_ax`, `host_axpy`   `ax_kernel` (`ftz(a * x)`) and `axpy_kernel`
                           (`ftz(fma(a, x, y))`), `dense.mojo:72, 91`.
  the one-target losses    glm/impl/qn/loss_words.mojo `qn_row_loss`, the
                           device kernels' own body (lane w1029).
  `host_linear_fwd`        `linear_fwd` at `C == 1`, `glm/impl/qn/
                           glm_base.mojo:236`: `gemv_n` (the pinned cell
                           over the first D entries of `w`) then
                           `add_bias_kernel` (`ftz(fma(bias_scale, w[D],
                           z))`, the bias read unflushed; `bias_scale` 1, or a
                           penalized intercept's scale).
  `host_get_loss_and_dz`   `GLMWithData.get_loss_and_dz`, `glm_base.mojo:
                           371`: `normalization = Float32(1.0 / Float64(n))`,
                           `loss_terms[i] = ftz(lz * normalization)`, `z[i] =
                           dlz`, then `qn_tile_sum` (per 256-row tile
                           `acc = ftz(acc + term)`, the pinned tile fold).
  `host_linear_bwd`        `linear_bwd` at `C == 1`, `glm_base.mojo:283`:
                           `xty_kernel` (`host_xty`), `gemm_epilogue_kernel`
                           (`s = ftz(alpha * prod)`, `g = ftz(s + g)` or `s`),
                           `qn_tile_sum` mean for the bias (`ftz(s0 *
                           ratio)`, `ratio` the shared `qn_bias_ratio`; `+ g`
                           for a penalized bias).
  `host_evaluate`          `GLMWithData.evaluate`, `glm_base.mojo:462`, both
                           shapes: `l2 == 0` is the loss alone with
                           `init_grad_zero`; else `tikhonov_reg_grad_kernel`
                           (`glm/impl/qn/glm_regularizer.mojo:38`, `g[j] =
                           ftz(l2 * w[j])`, `acc = ftz(acc + ftz(ftz(half_l2
                           * w) * w))`, the tree, `ftz`) then the loss with
                           `beta = 1` and `ftz(loss + reg)` on the host.
  `host_grad_norm`         `GLMWithData.grad_norm`: `nrm_max` for the
                           logistic and softmax losses, `squaredNorm * 0.5`
                           and `nrm1` for the six one-target losses of
                           `glm_linear.mojo` and `glm_svm.mojo`
                           (lane/expose-qn-objectives, 2026-09-20).
  the solver's settings, codes and decisions
                           core/lbfgs_words.mojo, the device solver's own.
  `host_lbfgs_search_dir`  `lbfgs_search_dir`, `qn_util.mojo:188`: the
                           skipping test, the two-loop recursion, every
                           host scalar in Float32 in its order.
  `host_ls_success`, `host_ls_backtrack`
                           `ls_success`, `ls_backtrack`, `glm/impl/qn/
                           qn_linesearch.mojo:52, 84`: the Armijo test as
                           `fx > identical_mul_add(step, dg_test, fx_init)`.
  `host_update_and_check`, `host_min_lbfgs`
                           `update_and_check`, `min_lbfgs`, `glm/impl/qn/
                           qn_solvers.mojo:70, 124`, in their order.
  `host_qn_fit`            `qn_fit_host`, `glm/estimator.mojo:284`, then
                           `qn_fit_x` and `qn_fit`, `glm/impl/qn/qn.mojo`:
                           the loss switch (the logistic arm and its
                           `invalid C` refusal), `l2` and `l1` divided by n
                           when normalized, `w` zero-initialized.

THE OWL-QN ARM (lane/cpu-training-batch3, 2026-09-14, lanes logistic-l1 and
logistic-elasticnet). `l1 != 0` takes `min_owlqn` (`glm/impl/qn/
qn_solvers.mojo`), restated as `host_min_owlqn` over the pieces above plus:
  `host_nrm1`              `nrm1_kernel` (`glm_linear.mojo`): STATS_TPB
                           strided partials `acc = ftz(acc + abs(u))`, the
                           tree, `ftz`.
  `host_owlqn_objective`   `owlqn_objective` (`qn_linesearch.mojo`): the
                           loss and its gradient, then `ftz(loss + ftz(l1 *
                           nrm1(w[:pg_limit])))`; the gradient stays the
                           loss's.
  `host_update_pseudo`
                           `get_pseudo_grad`, `pseudo_grad_kernel` and
                           `update_pseudo` (`qn_util.mojo`): the bias entry
                           past `pg_limit` copies the raw gradient.
  `host_project_direction`
                           `project_orth` and `project_neg_kernel`.
  `host_ls_backtrack_projected`
                           `ls_backtrack_projected` with
                           `projected_step_kernel` (`qn_linesearch.mojo`),
                           the Armijo test against the pseudo-gradient.

THE SOFTMAX LOSS (lane/cpu-training-batch3, 2026-09-14, the
logistic-multiclass lane's train cell). `QN_LOSS_SOFTMAX` with `C =
n_classes > 2` is `HostGLM` at `C > 1`, the `C > 1` arms of `glm_base.mojo`
and `glm_softmax.mojo`:
  `linear_fwd`             `host_qn_decision_multi` (`core/
                           classical_host_predict.mojo`), the forward the
                           multiclass INFERENCE gate already holds to the
                           device: `transpose_w_kernel`, the pinned
                           `gemm_nt`, `add_bias_multi_kernel`.
  `get_loss_and_dz`        `softmax_loss_dz_kernel` per row (the max as a
                           strict `>` from SOFTMAX_MAX_SEED, the label's
                           logit, `lse = ftz(max + ftz(log(sum exp(z -
                           max))))` ascending, `dz = ftz(exp(z - lse) - [c ==
                           label])`, the term `ftz(ftz(lse - eta_y) / N)`),
                           then `sum_terms_kernel`.
  `linear_bwd`             `xtdz_multi_kernel` (one STATS_TPB block per `(c,
                           j)` cell over the rows, `fma` with no flush
                           inside), `gemm_epilogue_kernel` over `C*D` cells,
                           `qn_tile_sum_classes` per class.
  `evaluate`               Tikhonov over the first `C*D` entries, the bias
                           column left alone.

SAMPLE WEIGHTS (lane sk-kernels): `HostGLM.sw`, the device's
`qn_row_weight_kernel` row for row (term and dZ times the weight).

THE FAULT ARM of the solver's dots (`host_dot`) is the patch
glm/checks/sabotage/w1084e_qn_host_dot.patch.

The restatement is a prediction until measured. The four-column diff of
the core verify (core/schema/verify_lanes*.json; the old tools/identity_break.py
lane is at 838ad63a2e) on the logistic lane is the measurement.
"""
from std.math import sqrt
from std.memory import ArcPointer

from checks.numerics import ftz, identical_mul_add
from core.lbfgs_words import (
    FLOAT_EPSILON, LBFGS_LS_BT_ARMIJO, LBFGS_LS_BT_WOLFE, LBFGSParam, LS_INVALID_DIR, LS_INVALID_STEP,
    LS_INVALID_STEP_MAX, LS_INVALID_STEP_MIN, LS_MAX_ITERS_REACHED, LS_SUCCESS, OPT_MAX_ITERS_REACHED, OPT_SUCCESS,
    lbfgs_armijo_ok, lbfgs_converged, lbfgs_stop, lbfgs_value_ok,
)
from glm.impl.qn.owlqn_words import get_pseudo_grad, project_orth
from core.lse_line import lse_exp, lse_finish  # the softmax row's term and finish, as the device kernel's
from core.classical_host_predict import (
    host_pinned_cell,
    host_qn_decision,
    host_qn_decision_multi,
)
from x_decomp.pca_oracle import STATS_TPB, host_halving_sum
from glm.host.glm_oracle import host_xty, host_fma_row_into
from core.host_predict_threads import HostF32Ptr, host_list_ptr
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.fit_history import history_at
from glm.host.gs_solve_host import gs_solve_host
from glm.impl.qn.newton_words import (
    NEWTON_CG_STEPS, newton_apply_row, newton_block_term, newton_curvature, newton_forcing,
)
from glm.impl.qn.qn_tiled_rule import qn_tiled_multi_shape
from glm.impl.qn.loss_words import qn_row_loss
from glm.impl.linear_model.qn import (
    QN_LOSS_ABS, QN_LOSS_CRAMMER_SINGER, QN_LOSS_LOGISTIC, QN_LOSS_SOFTMAX, QN_LOSS_SQUARED, QN_LOSS_SVC_L1,
    QN_LOSS_SVC_L2, QN_LOSS_SVR_L1, QN_LOSS_SVR_L2, QN_SMOOTH_STAGES, QN_SOLVER_NEWTON_CHOLESKY, QN_SOLVER_QUASI,
    QN_SOLVER_SAGA, QNLossWords, qn_bias_ratio, qn_check_solver, qn_loss_kinked, qn_loss_words, qn_solver_method,
    qn_solver_seed, qn_solver_steps,
)
from glm.impl.qn.sag_steps import SAG_CONVERGED, sag_row_bound, sag_team_host, sag_words
from glm.impl.ridge_steps import STEP_DONE, STEP_EPOCHS, STEP_HEAD, ridge_step_size, row_square
from x_linear.team import TEAM_SLOTS, solo
from core.strided_walk import strided_ftz_sum
from glm.host.qn_sparse_host import HostQnX, host_sparse_add_bias


#: QN_TILED (`glm/impl/qn/glm_base.mojo`): the `C == 1` objective's loss
#: sum, bias mean and `X^T dZ` in the row-tile order every GPU runs.
# TOMBSTONE: MOJOLEARN_QN_TILED_OFF (old path; EXP:2203 record read) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at da95043b31.
# Restore: git apply experiments/removed/MOJOLEARN_QN_TILED_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime HOST_QN_TILED removed; always True, nothing read it.)
comptime HOST_QNT_ROWS = 256


def host_qnt_tiles(n: Int) -> Int:
    return (n + HOST_QNT_ROWS - 1) // HOST_QNT_ROWS


def host_qnt_fold(part: List[Float32], off: Int, tiles: Int) -> Float32:
    """The device tile fold (`glm/impl/qn/qn_tiled_multi.mojo` pass 2, and the
    C == 1 fold): lane t's chain is the device's own body,
    `core/strided_walk.mojo::strided_ftz_sum[STATS_TPB]` over tiles t,
    t + STATS_TPB, ... (`ftz(acc + p)`); then the halving tree
    (`pinned_block_sum`'s order, block-cooperative on the device), flushed."""
    var pp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(part.unsafe_ptr()))
    var partials = List[Float32](length=STATS_TPB, fill=Float32(0.0))
    for t in range(STATS_TPB):
        partials[t] = strided_ftz_sum[STATS_TPB](pp, 1, off, tiles, t, Float32(0.0))
    return ftz(host_halving_sum(partials))


def host_qnt_sum(v: List[Float32], n: Int) -> Float32:
    """`qnt_partial_kernel`'s sum outputs then the fold: each tile's rows
    ascending from 0.0 (`ftz(acc + v[r])`)."""
    var tiles = host_qnt_tiles(n)
    var part = List[Float32](length=tiles, fill=Float32(0.0))
    for k in range(tiles):
        var acc = Float32(0.0)
        for r in range(k * HOST_QNT_ROWS, min(n, (k + 1) * HOST_QNT_ROWS)):
            acc = ftz(acc + v[r])
        part[k] = acc
    return host_qnt_fold(part, 0, tiles)


def host_qnt_sum_strided(v: List[Float32], n: Int, stride: Int, off: Int) -> Float32:
    """`host_qnt_sum` of the column `v[off + stride * r]`, r in [0, n)
    (`qn_tile_sum_classes` per class)."""
    var col = List[Float32](capacity=n)
    for r in range(n):
        col.append(v[off + stride * r])
    return host_qnt_sum(col, n)


def host_qnt_xty(x: List[Float32], dz: List[Float32], n: Int, d: Int) -> List[Float32]:
    """`qnt_partial_kernel`'s `X^T dZ` cells then the fold: cell j of tile k
    is `identical_mul_add(x[r, j], dz[r], acc)` over the tile's rows
    ascending from 0.0 (row by row, every column its own accumulator)."""
    var tiles = host_qnt_tiles(n)
    var part = List[Float32](length=tiles * d, fill=Float32(0.0))
    var acc = List[Float32](length=d, fill=Float32(0.0))
    var ap = host_list_ptr(acc)
    var xp = host_list_ptr(x)
    for k in range(tiles):
        for j in range(d):
            acc[j] = Float32(0.0)
        for r in range(k * HOST_QNT_ROWS, min(n, (k + 1) * HOST_QNT_ROWS)):
            host_fma_row_into(ap, xp.unsafe_offset(r * d), dz[r], d)
        for j in range(d):
            part[j * tiles + k] = acc[j]
    var out = List[Float32](length=d, fill=Float32(0.0))
    for j in range(d):
        out[j] = host_qnt_fold(part, j * tiles, tiles)
    return out^


def host_qnt_xty_classes(x: HostF32Ptr, dz: List[Float32], n: Int, D: Int, C: Int) -> List[Float32]:
    """`qntm_tiled_into` (glm/impl/qn/qn_tiled_multi.mojo): cell c + C j is
    the tile chains of `x[r, j]` against `dz[c + C r]`, then the tile fold.
    The rows of a tile are walked once for every class (`HostGLM.linear_bwd`
    says why that is the device's chain)."""
    var cd = C * D
    var tiles = host_qnt_tiles(n)
    var tpart = List[Float32](length=tiles * cd, fill=Float32(0.0))
    var tacc = List[Float32](length=cd, fill=Float32(0.0))
    var tap = host_list_ptr(tacc)
    for k in range(tiles):
        for i in range(cd):
            tacc[i] = Float32(0.0)
        for r in range(k * HOST_QNT_ROWS, min(n, (k + 1) * HOST_QNT_ROWS)):
            for cc in range(C):
                host_fma_row_into(tap.unsafe_offset(cc * D), x.unsafe_offset(r * D), dz[cc + C * r], D)
        for cc in range(C):
            for j in range(D):
                tpart[(cc + C * j) * tiles + k] = tacc[cc * D + j]
    var folded = List[Float32](length=cd, fill=Float32(0.0))
    for b in range(cd):
        folded[b] = host_qnt_fold(tpart, b * tiles, tiles)
    return folded^


# ---------------------------------------------------------------------------
# simple_mat/dense.mojo
# ---------------------------------------------------------------------------


def host_dot(u: List[Float32], v: List[Float32], n: Int) -> Float32:
    """`dot_kernel` (module docstring)."""
    var partials = List[Float32](length=STATS_TPB, fill=Float32(0.0))
    for t in range(STATS_TPB):
        var acc = Float32(0.0)
        var i = t
        while i < n:
            acc = identical_mul_add(u[i], v[i], acc)
            i += STATS_TPB
        partials[t] = acc
    return ftz(host_halving_sum(partials))


def host_squared_norm(u: List[Float32], n: Int) -> Float32:
    """`dot_self_kernel`."""
    return host_dot(u, u, n)


def host_nrm_max(u: List[Float32], n: Int) -> Float32:
    """`nrm_max_kernel`: `max(|u_i|)` seeded at 0, a selection."""
    var m = Float32(0.0)
    for i in range(n):
        var x = abs(u[i])
        if x > m:
            m = x
    return m


def host_nrm2(u: List[Float32], n: Int) -> Float32:
    """`nrm2`: the host's Float32 `sqrt` of `squaredNorm`."""
    return sqrt(host_squared_norm(u, n))


def host_ax(mut out: List[Float32], a: Float32, x: List[Float32], n: Int):
    for i in range(n):
        out[i] = ftz(a * x[i])


def host_ax_inplace(mut x: List[Float32], a: Float32, n: Int):
    for i in range(n):
        x[i] = ftz(a * x[i])


def host_axpy(
    mut out: List[Float32], a: Float32, x: List[Float32], y: List[Float32], n: Int
):
    for i in range(n):
        out[i] = ftz(identical_mul_add(a, x[i], y[i]))


def host_axpy_inplace(mut y: List[Float32], a: Float32, x: List[Float32], n: Int):
    for i in range(n):
        y[i] = ftz(identical_mul_add(a, x[i], y[i]))


# ---------------------------------------------------------------------------
# glm_logistic.mojo, glm_base.mojo, glm_regularizer.mojo
# ---------------------------------------------------------------------------


#: `SOFTMAX_MAX_SEED`, `glm/impl/qn/glm_softmax.mojo`.
comptime HOST_SOFTMAX_MAX_SEED = Float32(-1e9)


struct HostGLM[SP: Bool = False](Movable):
    """`GLMWithData`: a one-target loss (`loss`, with `svr_eps` for the
    two SVR losses) at `C == 1`, or the softmax loss at `C > 1`; the data,
    the dims, `l2`, and the `z` and `loss_terms` scratch. `x`: the fit's X
    (glm/host/qn_sparse_host.mojo), read only, which the machines of a
    one-vs-rest fit share; `SP`: it is the sparse operand."""

    var n_rows: Int
    var d: Int
    var c: Int
    var fit_intercept: Bool
    var n_param: Int
    #: `GLMDims.n_weights`, `bias_scale` and `bias_ratio`: the words the penalty covers, what the bias word is the weight
    #: of, and the bias gradient's factor of the dZ sum
    var n_weights: Int
    var bias_scale: Float32
    var bias_ratio: Float32
    var l2: Float32
    var loss: Int
    var loss_words: QNLossWords
    var x: ArcPointer[HostQnX]
    var y: List[Float32]
    var z: List[Float32]
    var loss_terms: List[Float32]
    #: per-row sample weights (lane sk-kernels); empty when unweighted
    var sw: List[Float32]
    var n_evals: Int

    def __init__(
        out self,
        x: ArcPointer[HostQnX],
        var y: List[Float32],
        n_rows: Int,
        d: Int,
        fit_intercept: Bool,
        l2: Float32,
        n_targets: Int = 1,
        loss: Int = QN_LOSS_LOGISTIC,
        svr_eps: Float32 = Float32(0.0),
        intercept_scaling: Float32 = Float32(0.0),
    ):
        self.n_rows = n_rows
        self.d = d
        self.c = n_targets
        self.fit_intercept = fit_intercept
        self.n_param = (d + (1 if fit_intercept else 0)) * n_targets
        var penalized = fit_intercept and intercept_scaling > Float32(0.0)
        self.n_weights = self.n_param if penalized else d * n_targets
        self.bias_scale = intercept_scaling if penalized else Float32(1.0)
        self.bias_ratio = qn_bias_ratio(n_rows, self.bias_scale)
        self.l2 = l2
        self.loss = loss
        self.loss_words = qn_loss_words(svr_eps)
        self.x = x.copy()
        self.y = y^
        self.z = List[Float32](length=n_rows * n_targets, fill=Float32(0.0))
        self.loss_terms = List[Float32](length=n_rows, fill=Float32(0.0))
        self.sw = List[Float32]()
        self.n_evals = 0

    def linear_fwd(mut self, w: List[Float32]):
        """`linear_fwd`: at `C == 1` the pinned gemv over `w[0:D]`; at `C >
        1` the multiclass forward (module docstring); each with its bias. A
        bias of another scale than 1 (`add_bias_kernel`,
        `add_bias_multi_kernel`: the bias word times `bias_scale`, one
        rounding, which at 1 is the exact `z + b`) is added here."""
        comptime if Self.SP:
            self.x[].sparse.value().forward(w, self.z, self.c)
            if self.fit_intercept:
                host_sparse_add_bias(self.z, w, self.n_rows, self.d, self.c, self.bias_scale)
            return
        var C = self.c
        var scale = self.bias_scale
        var plain = self.fit_intercept and scale == Float32(1.0)
        ref words = self.x[].dense
        if C > 1:
            self.z = host_qn_decision_multi(words, w, self.n_rows, self.d, C, plain)
        elif self.n_rows * self.d < (1 << 19):
            for i in range(self.n_rows):
                self.z[i] = host_pinned_cell(words, i * self.d, w, 0, self.d)
            if plain:
                var b = w[self.d]
                for i in range(self.n_rows):
                    self.z[i] = ftz(self.z[i] + b)
        else:
            self.z = host_qn_decision(words, w, self.n_rows, self.d, plain)
        if plain or not self.fit_intercept:
            return
        if C == 1:
            var b = w[self.d]
            for i in range(self.n_rows):
                self.z[i] = ftz(identical_mul_add(scale, b, self.z[i]))
            return
        var at = C * self.d
        for i in range(self.n_rows):
            for c in range(C):
                self.z[c + C * i] = ftz(identical_mul_add(scale, w[at + c], self.z[c + C * i]))

    def get_loss_and_dz(mut self) -> Float32:
        """`get_loss_and_dz`, the logistic or the softmax arm, then
        `sum_terms_kernel`."""
        var n = self.n_rows
        var normalization = Float32(1.0 / Float64(n))
        var width = Float32(0.0)
        if self.loss == QN_LOSS_CRAMMER_SINGER:
            # `crammer_loss_dz_kernel`: the logits raised and divided by the smoothing width for the softmax rows below,
            # whose values then take the width back; without a width the loss itself
            var C = self.c
            var inverse = self.loss_words[1]
            width = self.loss_words[2] + self.loss_words[2]
            for i in range(n):
                var label = self.y[i]
                var best = HOST_SOFTMAX_MAX_SEED
                var eta_y = Float32(0.0)
                for c in range(C):
                    var v = self.z[c + C * i]
                    if Float32(c) == label:
                        eta_y = v
                    else:
                        v = ftz(v + Float32(1.0))
                    if v > best:
                        best = v
                    self.z[c + C * i] = ftz(v * inverse)
                self.loss_terms[i] = ftz(ftz(best - eta_y) / Float32(n))
        if self.c > 1 and (self.loss != QN_LOSS_CRAMMER_SINGER or width != Float32(0.0)):
            var C = self.c
            for i in range(n):
                var label = self.y[i]
                var eta_max = HOST_SOFTMAX_MAX_SEED
                for c in range(C):
                    var v = self.z[c + C * i]
                    if v > eta_max:
                        eta_max = v
                var delta = False
                var eta_y = Float32(0.0)
                for c in range(C):
                    if Float32(c) == label:
                        delta = True
                        eta_y = self.z[c + C * i]
                var sm = Float32(0.0)
                for c in range(C):
                    sm = ftz(sm + lse_exp(self.z[c + C * i], eta_max))
                var lse = lse_finish(eta_max, sm)
                for c in range(C):
                    var pr = lse_exp(self.z[c + C * i], lse)
                    var dd = Float32(1.0) if Float32(c) == label else Float32(0.0)
                    self.z[c + C * i] = ftz(pr - dd)
                var loss_val = Float32(0.0)
                if delta:
                    loss_val = ftz(ftz(lse - eta_y) / Float32(n))
                self.loss_terms[i] = loss_val
            if width != Float32(0.0):
                for i in range(n):
                    self.loss_terms[i] = ftz(self.loss_terms[i] * width)
        elif self.c == 1:
            for i in range(n):
                var yi = self.y[i]
                var zi = self.z[i]
                var lt = Float32(0.0)
                var dz = Float32(0.0)
                qn_row_loss(self.loss, yi, zi, self.loss_words, lt, dz)
                self.loss_terms[i] = ftz(lt * normalization)
                self.z[i] = dz
        if len(self.sw) > 0:
            # `qn_row_weight_kernel` (lane sk-kernels): the term and every
            # class's dZ times the row's weight, one rounding each
            var C1 = self.c
            for i in range(n):
                var wi = self.sw[i]
                self.loss_terms[i] = ftz(self.loss_terms[i] * wi)
                for c in range(C1):
                    self.z[c + C1 * i] = ftz(self.z[c + C1 * i] * wi)
        # lane/apple-fast-purity2: every loss sum (softmax too, and with
        # QN_TILED off) is the device's tile order (`qn_tile_sum`).
        return host_qnt_sum(self.loss_terms, n)

    def linear_bwd(mut self, mut g: List[Float32], set_zero: Bool):
        """`linear_bwd` at `C == 1`: `xty`, the cuBLAS epilogue, the bias
        mean."""
        var n = self.n_rows
        # a penalized bias adds to the penalty's gradient; any other is assigned
        var bias_add = not set_zero and self.n_weights > self.c * self.d
        var alpha = Float32(1.0 / Float64(n))
        comptime if Self.SP:
            # `linear_bwd_sparse`: the CSC products, the same epilogue and bias means
            var words = self.c * self.d
            var product = List[Float32](length=words, fill=Float32(0.0))
            self.x[].sparse.value().gradient(self.z, product, self.c)
            for b in range(words):
                var scaled = ftz(alpha * product[b])
                g[b] = scaled if set_zero else ftz(scaled + g[b])
            if self.fit_intercept:
                for cc in range(self.c):
                    var mean = ftz(host_qnt_sum_strided(self.z, n, self.c, cc) * self.bias_ratio)
                    g[words + cc] = ftz(mean + g[words + cc]) if bias_add else mean
            return
        if self.c > 1:
            var C = self.c
            var D = self.d
            var cd = C * D
            # lane fam2-linear: QN_TILED_MULTI's order (glm/impl/qn/qn_tiled_multi.mojo,
            # passes 1 and 2): per tile, every (class, feature) its own chain
            # over the tile's rows ascending from 0.0 -- the device's
            # `strided_mul_add` step `identical_mul_add(x, dz, acc)`, walked
            # here row-major across the cells (`host_fma_row_into`, its SIMD
            # form lane for lane), the schedule kept -- then the tile fold per
            # cell through the device's own lane chain (`host_qnt_fold`); the
            # same rule function as the device.
            if qn_tiled_multi_shape(n, D, C):
                var folded = host_qnt_xty_classes(host_list_ptr(self.x[].dense), self.z, n, D, C)
                for b in range(cd):
                    var tsc = ftz(alpha * folded[b])
                    if set_zero:
                        g[b] = tsc
                    else:
                        g[b] = ftz(tsc + g[b])
                if self.fit_intercept:
                    for cc in range(C):
                        var tv = ftz(host_qnt_sum_strided(self.z, n, C, cc) * self.bias_ratio)
                        g[cd + cc] = ftz(tv + g[cd + cc]) if bias_add else tv
                return
            # Output b = j*C + cc, lane t folds rows t, t + STATS_TPB, ...
            # ascending, then the halving tree. Walked row by row (lane
            # linear-cpu): row r feeds lane r mod STATS_TPB of every output,
            # each (lane, class, feature) its own accumulator held at
            # part[(t*C + cc)*D + j], so each sees the same terms in the
            # same order, in one pass over the rows.
            var part = List[Float32](length=STATS_TPB * cd, fill=Float32(0.0))
            var pp = host_list_ptr(part)
            var xp = host_list_ptr(self.x[].dense)
            for r in range(n):
                var t = r % STATS_TPB
                for cc in range(C):
                    var zc = self.z[cc + C * r]
                    host_fma_row_into(pp.unsafe_offset((t * C + cc) * D), xp.unsafe_offset(r * D), zc, D)
            var partials = List[Float32](length=STATS_TPB, fill=Float32(0.0))
            for b in range(cd):
                var cc = b % C
                var j = b // C
                for t in range(STATS_TPB):
                    partials[t] = part[(t * C + cc) * D + j]
                var prod = ftz(host_halving_sum(partials))
                var sc = ftz(alpha * prod)
                if set_zero:
                    g[b] = sc
                else:
                    g[b] = ftz(sc + g[b])
            if self.fit_intercept:
                for cc in range(C):
                    # `qn_tile_sum_classes`' tile order (lane cgr5-owed2)
                    var bv = ftz(host_qnt_sum_strided(self.z, n, C, cc) * self.bias_ratio)
                    g[cd + cc] = ftz(bv + g[cd + cc]) if bias_add else bv
            return
        # the tile order with QN_TILED on (the device's tiled objective) and
        # off (`linear_bwd`'s `qntm_tiled_into`, lane debt-block-per-n
        # 2026-10-21; the STATS_TPB-chain `host_xty` order is retired here)
        var xt = host_qnt_xty(self.x[].dense, self.z, n, self.d)
        for j in range(self.d):
            var st = ftz(alpha * xt[j])
            if set_zero:
                g[j] = st
            else:
                g[j] = ftz(st + g[j])
        if self.fit_intercept:
            # the device's `qn_tile_sum` mean (lane/apple-fast-purity2)
            var s0t = ftz(host_qnt_sum(self.z, n) * self.bias_ratio)
            g[self.d] = ftz(s0t + g[self.d]) if bias_add else s0t

    def loss_grad(mut self, w: List[Float32], mut g: List[Float32], init_grad_zero: Bool) -> Float32:
        self.linear_fwd(w)
        var loss_host = self.get_loss_and_dz()
        self.linear_bwd(g, init_grad_zero)
        return loss_host

    def evaluate(mut self, w: List[Float32], mut g: List[Float32]) -> Float32:
        """`GLMWithData.evaluate`: the loss alone, or Tikhonov then the
        loss with `beta = 1` and `ftz(loss + reg)` on the host."""
        self.n_evals += 1
        if self.l2 == Float32(0.0):
            return self.loss_grad(w, g, True)
        for j in range(self.n_param):
            g[j] = Float32(0.0)
        # tikhonov_reg_grad_kernel over the first C*D weights (every word with a penalized bias)
        var half_l2 = ftz(Float32(0.5) * self.l2)
        var n_weights = self.n_weights
        var partials = List[Float32](length=STATS_TPB, fill=Float32(0.0))
        for t in range(STATS_TPB):
            var acc = Float32(0.0)
            var j = t
            while j < n_weights:
                var wj = w[j]
                g[j] = ftz(self.l2 * wj)
                var tt = ftz(half_l2 * wj)
                acc = ftz(acc + ftz(tt * wj))
                j += STATS_TPB
            partials[t] = acc
        var reg_host = ftz(host_halving_sum(partials))
        var loss_host = self.loss_grad(w, g, False)
        return ftz(loss_host + reg_host)

    def grad_norm(self, g: List[Float32]) -> Float32:
        """`GLMWithData.grad_norm`: `squaredNorm * 0.5` for the squared,
        SVC-L2 and SVR-L2 losses, `nrm1` for the absolute, SVC-L1 and SVR-L1
        losses, `nrmMax` for the logistic and softmax losses."""
        if (
            self.loss == QN_LOSS_SQUARED
            or self.loss == QN_LOSS_SVC_L2
            or self.loss == QN_LOSS_SVR_L2
        ):
            return host_squared_norm(g, self.n_param) * Float32(0.5)
        if (
            self.loss == QN_LOSS_ABS
            or self.loss == QN_LOSS_SVC_L1
            or self.loss == QN_LOSS_SVR_L1
        ):
            return host_nrm1(g, self.n_param)
        return host_nrm_max(g, self.n_param)

    # ---- Newton's method (lane w1289; glm/impl/qn/newton.mojo, the same cells of newton_words.mojo in its order) ----

    def hessian_rows(mut self, w: List[Float32], mut curv: List[Float32]):
        """`newton_curvature_kernel` at `w`: p (1 - p) times the weight a row, or the C probabilities. The softmax's
        come from `get_loss_and_dz`'s own row with a label that no class has and no weights: its dZ is then p."""
        self.linear_fwd(w)
        var n = self.n_rows
        if self.c == 1:
            var weighted = len(self.sw) > 0
            for i in range(n):
                var p = newton_curvature(self.z[i])
                curv[i] = ftz(p * self.sw[i]) if weighted else p
            return
        var labels = List[Float32](length=n, fill=Float32(-1.0))
        var weights = List[Float32]()
        swap(self.y, labels)
        swap(self.sw, weights)
        _ = self.get_loss_and_dz()
        swap(self.y, labels)
        swap(self.sw, weights)
        for i in range(n * self.c):
            curv[i] = self.z[i]

    def hessian_product(mut self, curv: List[Float32], v: List[Float32], mut hv: List[Float32]):
        """hv = H v: the forward pass, D over the rows, the backward pass and the penalty."""
        self.linear_fwd(v)
        var C = self.c
        var weighted = len(self.sw) > 0
        var cp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(curv.unsafe_ptr()))
        var zp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.z.unsafe_ptr()))
        var sp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.sw.unsafe_ptr()))

        def row(i: Int) {imm cp, imm zp, imm sp, imm C, imm weighted}:
            newton_apply_row(cp, zp, i, C, sp.unsafe_load(i) if weighted else Float32(1.0))

        host_items(row, self.n_rows, 6 * self.n_rows * C)
        self.linear_bwd(hv, True)
        if self.l2 != Float32(0.0):
            host_axpy_inplace(hv, self.l2, v, self.n_weights)

    def hessian_solve(mut self, curv: List[Float32], grad: List[Float32], mut drt: List[Float32]) raises -> Bool:
        """`NewtonHessian.direction`: drt = -H^-1 grad, or False when H's factor is not trusted. H a column at a time,
        its columns split across the cores (a sparse X's products split themselves)."""
        var n = self.n_rows
        var D = self.d
        var C = self.c
        var side = self.n_param
        var dims = side // C
        var h = List[Float32](length=side * side, fill=Float32(0.0))
        var hp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(h.unsafe_ptr()))
        var cp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(curv.unsafe_ptr()))
        var sp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.sw.unsafe_ptr()))
        var weighted = len(self.sw) > 0
        var bias = self.bias_scale if self.fit_intercept else Float32(0.0)
        var ratio = self.bias_ratio
        var alpha = Float32(1.0 / Float64(n))
        comptime if Self.SP:
            ref x = self.x[].sparse.value()
            var select = List[Float32](length=D, fill=Float32(0.0))
            var values = List[Float32](length=n, fill=Float32(0.0))
            var dz = List[Float32](length=n * C, fill=Float32(0.0))
            var product = List[Float32](length=C * D, fill=Float32(0.0))
            for j in range(dims):  # each product runs on every core
                if j < D:
                    select[j] = Float32(1.0)
                    x.forward(select, values, 1)
                    select[j] = Float32(0.0)
                for k in range(C):
                    for r in range(n):
                        var weight = self.sw[r] if weighted else Float32(1.0)
                        var value = values[r] if j < D else bias
                        for c in range(C):
                            dz[c + C * r] = newton_block_term(cp, r, C, c, k, weight, value)
                    x.gradient(dz, product, C)
                    host_newton_column(hp, side, k + C * j, product, dz, n, D, C, dims, alpha, ratio)
        else:
            var xp = host_list_ptr(self.x[].dense)

            def column(q: Int) {imm hp, imm cp, imm sp, imm xp, imm n, imm D, imm C, imm side, imm dims,
                                imm weighted, imm bias, imm ratio, imm alpha}:
                var j = q // C
                var k = q - j * C
                var dz = List[Float32](length=n * C, fill=Float32(0.0))
                for r in range(n):
                    var weight = sp.unsafe_load(r) if weighted else Float32(1.0)
                    var value = xp.unsafe_load(r * D + j) if j < D else bias
                    for c in range(C):
                        dz[c + C * r] = newton_block_term(cp, r, C, c, k, weight, value)
                var product = host_qnt_xty_classes(xp, dz, n, D, C)
                host_newton_column(hp, side, q, product, dz, n, D, C, dims, alpha, ratio)

            host_parallelize(column, side, 2 * side * n * C * D)
        for i in range(self.n_weights):
            h[i * side + i] = ftz(h[i * side + i] + self.l2)
        var first = 0 if self.l2 == Float32(0.0) else self.n_weights // C
        if C > 1:
            for i in range(first, dims):  # newton_words.mojo THE FREE DIRECTION
                var shift = h[(C * i) * side + C * i]
                for a in range(C):
                    for b in range(C):
                        var at = (a + C * i) * side + b + C * i
                        h[at] = ftz(h[at] + shift)
        if not gs_solve_host(h, grad, side, Float32(0.0), drt):
            return False
        host_ax_inplace(drt, Float32(-1.0), side)
        return True

    def hessian_cg(mut self, curv: List[Float32], grad: List[Float32], mut drt: List[Float32]):
        """`NewtonCG.direction`, step for step."""
        var n = self.n_param
        var r = grad.copy()
        var p = List[Float32](length=n, fill=Float32(0.0))
        var hp = List[Float32](length=n, fill=Float32(0.0))
        host_ax(p, Float32(-1.0), grad, n)
        for i in range(n):
            drt[i] = Float32(0.0)
        var rr = host_squared_norm(r, n)
        var enough = newton_forcing(host_nrm1(r, n))
        for step in range(NEWTON_CG_STEPS):
            self.hessian_product(curv, p, hp)
            var bend = host_dot(p, hp, n)
            if not (bend > Float32(0.0)):
                if step == 0:
                    host_ax(drt, Float32(-1.0), grad, n)
                return
            var length = rr / bend
            host_axpy_inplace(drt, length, p, n)
            host_axpy_inplace(r, length, hp, n)
            var next_rr = host_squared_norm(r, n)
            if host_nrm1(r, n) <= enough:
                return
            var beta = next_rr / rr
            for i in range(n):
                p[i] = ftz(identical_mul_add(beta, p[i], -r[i]))
            rr = next_rr


def host_newton_column(hp: MutPointer[Float32, MutAnyOrigin], side: Int, column: Int, product: List[Float32],
                       dz: List[Float32], n: Int, D: Int, C: Int, dims: Int, alpha: Float32, ratio: Float32):
    """One column of the Hessian from its X' dZ and its dZ: the backward pass's epilogue and bias means
    (`gemm_epilogue_kernel`, `qn_tile_sum_classes`), scattered (`newton_scatter_kernel`)."""
    for b in range(C * D):
        hp.unsafe_store(b * side + column, ftz(alpha * product[b]))
    if dims > D:
        for c in range(C):
            hp.unsafe_store((C * D + c) * side + column, ftz(host_qnt_sum_strided(dz, n, C, c) * ratio))


# ---------------------------------------------------------------------------
# qn_util.mojo
# ---------------------------------------------------------------------------


def host_lbfgs_search_dir(
    param: LBFGSParam,
    mut n_vec: Int,
    end_prev: Int,
    S: List[List[Float32]],
    Y: List[List[Float32]],
    g: List[Float32],
    mut drt: List[Float32],
    mut yhist: List[Float32],
    mut alpha: List[Float32],
    n: Int,
) -> Int:
    """`lbfgs_search_dir`, `qn_util.mojo:188`: `drt = -H g`."""
    var end = end_prev
    var ys = host_dot(S[end], Y[end], n)
    var yy = host_squared_norm(Y[end], n)
    if ys <= FLOAT_EPSILON * yy:
        return end
    n_vec += 1
    yhist[end] = ys
    host_ax(drt, Float32(-1.0), g, n)
    var bound = min(param.m, n_vec)
    end = (end + 1) % param.m
    var j = end
    for _ in range(bound):
        j = (j + param.m - 1) % param.m
        alpha[j] = host_dot(S[j], drt, n) / yhist[j]
        host_axpy_inplace(drt, -alpha[j], Y[j], n)
    host_ax_inplace(drt, ys / yy, n)
    for _ in range(bound):
        var beta = host_dot(Y[j], drt, n) / yhist[j]
        host_axpy_inplace(drt, alpha[j] - beta, S[j], n)
        j = (j + 1) % param.m
    return end


# ---------------------------------------------------------------------------
# qn_linesearch.mojo
# ---------------------------------------------------------------------------


def host_ls_success(
    param: LBFGSParam,
    fx_init: Float32,
    dg_init: Float32,
    fx: Float32,
    dg_test: Float32,
    step: Float32,
    grad: List[Float32],
    drt: List[Float32],
    n: Int,
    mut width: Float32,
) -> Bool:
    """`ls_success`, `qn_linesearch.mojo:52`."""
    if not lbfgs_armijo_ok(fx, fx_init, step, dg_test):
        width = param.ls_dec
    else:
        if param.linesearch == LBFGS_LS_BT_ARMIJO:
            return True
        var dg = host_dot(grad, drt, n)
        if dg < param.wolfe * dg_init:
            width = param.ls_inc
        else:
            if param.linesearch == LBFGS_LS_BT_WOLFE:
                return True
            if dg > -param.wolfe * dg_init:
                width = param.ls_dec
            else:
                return True
    return False


def host_ls_backtrack[SP: Bool, //](
    param: LBFGSParam,
    mut f: HostGLM[SP],
    mut fx: Float32,
    mut x: List[Float32],
    mut grad: List[Float32],
    mut step: Float32,
    drt: List[Float32],
    xp: List[Float32],
    n: Int,
    mut ls_iters: Int,
) -> Int:
    """`ls_backtrack`, `qn_linesearch.mojo:84`."""
    if step <= Float32(0.0):
        return LS_INVALID_STEP
    var fx_init = fx
    var dg_init = host_dot(grad, drt, n)
    if dg_init > Float32(0.0):
        return LS_INVALID_DIR
    var dg_test = param.ftol * dg_init
    var width = Float32(0.0)
    ls_iters = 0
    for _ in range(param.max_linesearch):
        host_axpy(x, step, drt, xp, n)
        fx = f.evaluate(x, grad)
        ls_iters += 1
        if host_ls_success(param, fx_init, dg_init, fx, dg_test, step, grad, drt, n, width):
            return LS_SUCCESS
        if step < param.min_step:
            return LS_INVALID_STEP_MIN
        if step > param.max_step:
            return LS_INVALID_STEP_MAX
        step *= width
    return LS_MAX_ITERS_REACHED


# ---------------------------------------------------------------------------
# qn_solvers.mojo
# ---------------------------------------------------------------------------


def host_update_and_check(
    param: LBFGSParam,
    iter: Int,
    lsret: Int,
    mut fx: Float32,
    fxp: Float32,
    gnorm: Float32,
    mut x: List[Float32],
    xp: List[Float32],
    mut grad: List[Float32],
    gradp: List[Float32],
    mut fx_hist: List[Float32],
    mut outcode: Int,
    n: Int,
) -> Bool:
    """`update_and_check`, `qn_solvers.mojo:70`. Returns `stop`."""
    var valid = lbfgs_value_ok(fx)
    var converged = valid and lbfgs_converged(param, iter, fx, gnorm, fx_hist)
    var restore = False
    var stop = lbfgs_stop(valid, lsret, fx, fxp, param.ftol, converged, outcode, restore)
    if restore:
        fx = fxp
        for i in range(n):
            x[i] = xp[i]
            grad[i] = gradp[i]
    return stop


@fieldwise_init
struct HostQNResult(Copyable, Movable):
    var fx: Float32
    var n_iter: Int
    var retcode: Int


def host_min_lbfgs[SP: Bool, //, HIST: Bool = False](
    param: LBFGSParam, mut f: HostGLM[SP], mut x: List[Float32], n: Int, history: Int = 0
) raises -> HostQNResult:
    """`min_lbfgs`, `qn_solvers.mojo:124`, in its order. `HIST` / `history`
    (lane w530-t11, store_history): the device loop's row after each
    verdict, [objective, gradient norm (the loss's grad_norm), step, line-search evaluations]."""
    if param.check_param() != 0:
        raise Error(
            "L-BFGS: invalid parameter (check_param code "
            + String(param.check_param()) + ")"
        )
    var S = List[List[Float32]]()
    var Y = List[List[Float32]]()
    for _ in range(param.m):
        S.append(List[Float32](length=n, fill=Float32(0.0)))
        Y.append(List[Float32](length=n, fill=Float32(0.0)))
    var xp = List[Float32](length=n, fill=Float32(0.0))
    var grad = List[Float32](length=n, fill=Float32(0.0))
    var gradp = List[Float32](length=n, fill=Float32(0.0))
    var drt = List[Float32](length=n, fill=Float32(0.0))
    var ys = List[Float32](length=param.m, fill=Float32(0.0))
    var alpha = List[Float32](length=param.m, fill=Float32(0.0))
    var fx_hist = List[Float32](length=(param.past if param.past > 0 else 0), fill=Float32(0.0))

    var k = 0
    var fx = f.evaluate(x, grad)
    var gnorm = f.grad_norm(grad)
    if param.past > 0:
        fx_hist[0] = fx
    if lbfgs_converged(param, k, fx, gnorm, fx_hist):
        return HostQNResult(fx, k, OPT_SUCCESS)
    host_ax(drt, Float32(-1.0), grad, n)
    var step = Float32(1.0) / host_nrm2(drt, n)
    var fxp = fx

    k = 1
    var end = 0
    var n_vec = 0
    var retcode = OPT_MAX_ITERS_REACHED
    var lsret = LS_SUCCESS
    var ls_iters = 0
    while k <= param.max_iterations:
        for i in range(n):
            xp[i] = x[i]
            gradp[i] = grad[i]
        fxp = fx
        lsret = host_ls_backtrack(param, f, fx, x, grad, step, drt, xp, n, ls_iters)
        gnorm = f.grad_norm(grad)
        var stop = host_update_and_check(
            param, k, lsret, fx, fxp, gnorm, x, xp, grad, gradp, fx_hist, retcode, n
        )
        comptime if HIST:
            history_at(history)[].add(Float64(fx), Float64(gnorm), Float64(step), Float64(ls_iters))
        if stop:
            return HostQNResult(fx, k, retcode)
        host_axpy(S[end], Float32(-1.0), xp, x, n)
        host_axpy(Y[end], Float32(-1.0), gradp, grad, n)
        end = host_lbfgs_search_dir(param, n_vec, end, S, Y, grad, drt, ys, alpha, n)
        step = Float32(1.0)
        k += 1
    return HostQNResult(fx, k, OPT_MAX_ITERS_REACHED)


# ---------------------------------------------------------------------------
# The OWL-QN arm (lane/cpu-training-batch3): qn_util.mojo, qn_linesearch.mojo,
# qn_solvers.mojo::min_owlqn
# ---------------------------------------------------------------------------


def host_nrm1(u: List[Float32], n: Int) -> Float32:
    """`nrm1_kernel`: STATS_TPB strided partials of `ftz(acc + abs(u))`,
    the halving tree, `ftz` of the total."""
    var partials = List[Float32](length=STATS_TPB, fill=Float32(0.0))
    for t in range(STATS_TPB):
        var acc = Float32(0.0)
        var i = t
        while i < n:
            acc = ftz(acc + abs(u[i]))
            i += STATS_TPB
        partials[t] = acc
    return ftz(host_halving_sum(partials))


def host_owlqn_objective[SP: Bool, //](
    mut f: HostGLM[SP], x: List[Float32], mut grad: List[Float32], l1: Float32,
    pg_limit: Int,
) -> Float32:
    """`owlqn_objective`: the value carries the l1 term, `grad` does not."""
    var tmp = f.evaluate(x, grad)
    var pen = host_nrm1(x, pg_limit)
    return ftz(tmp + ftz(l1 * pen))


def host_update_pseudo(
    x: List[Float32], grad: List[Float32], l1: Float32, pg_limit: Int,
    mut pseudo: List[Float32], n: Int,
):
    """`update_pseudo`: past `pg_limit` (the bias) the raw gradient."""
    var lim = pg_limit if n > pg_limit else n
    for i in range(n):
        if i < lim:
            pseudo[i] = ftz(get_pseudo_grad(x[i], grad[i], l1))
        else:
            pseudo[i] = grad[i]


def host_project_direction(mut drt: List[Float32], pseudo: List[Float32], n: Int):
    """`project_neg_kernel`: `drt[i] = project_orth(drt[i], -1 * pseudo[i])`."""
    for i in range(n):
        var y = ftz(Float32(-1.0) * pseudo[i])
        drt[i] = project_orth(drt[i], y)


def host_ls_backtrack_projected[SP: Bool, //](
    param: LBFGSParam,
    mut f: HostGLM[SP],
    mut fx: Float32,
    mut x: List[Float32],
    mut grad: List[Float32],
    pseudo_grad: List[Float32],
    mut step: Float32,
    drt: List[Float32],
    xp: List[Float32],
    l1: Float32,
    pg_limit: Int,
    n: Int,
    mut ls_iters: Int,
) -> Int:
    """`ls_backtrack_projected`, `qn_linesearch.mojo`, with
    `projected_step_kernel` inline."""
    if step <= Float32(0.0):
        return LS_INVALID_STEP
    var fx_init = fx
    var dg_init = host_dot(pseudo_grad, drt, n)
    if dg_init > Float32(0.0):
        return LS_INVALID_DIR
    var dg_test = param.ftol * dg_init
    var width = Float32(0.0)
    ls_iters = 0
    for _ in range(param.max_linesearch):
        for i in range(n):
            var xpi = xp[i]
            var xi = ftz(-pseudo_grad[i]) if xpi == Float32(0.0) else xpi
            var moved = ftz(identical_mul_add(step, drt[i], xpi))
            x[i] = project_orth(moved, xi)
        fx = host_owlqn_objective(f, x, grad, l1, pg_limit)
        ls_iters += 1
        if host_ls_success(
            param, fx_init, dg_init, fx, dg_test, step, pseudo_grad, drt, n, width
        ):
            return LS_SUCCESS
        if step < param.min_step:
            return LS_INVALID_STEP_MIN
        if step > param.max_step:
            return LS_INVALID_STEP_MAX
        step *= width
    return LS_MAX_ITERS_REACHED


def host_min_owlqn[SP: Bool, //, HIST: Bool = False](
    param: LBFGSParam, mut f: HostGLM[SP], l1: Float32, pg_limit: Int,
    mut x: List[Float32], n: Int, history: Int = 0,
) raises -> HostQNResult:
    """`min_owlqn`, `qn_solvers.mojo`, in its order. `HIST` / `history`: as
    `host_min_lbfgs` (the pseudo-gradient's norm)."""
    if param.check_param() != 0:
        raise Error(
            "OWL-QN: invalid parameter (check_param code "
            + String(param.check_param()) + ")"
        )
    if not (pg_limit <= n and pg_limit > 0):
        raise Error(
            "OWL-QN: Invalid pseudo grad limit parameter (pg_limit "
            + String(pg_limit) + ", n " + String(n) + ")"
        )
    var S = List[List[Float32]]()
    var Y = List[List[Float32]]()
    for _ in range(param.m):
        S.append(List[Float32](length=n, fill=Float32(0.0)))
        Y.append(List[Float32](length=n, fill=Float32(0.0)))
    var xp = List[Float32](length=n, fill=Float32(0.0))
    var grad = List[Float32](length=n, fill=Float32(0.0))
    var gradp = List[Float32](length=n, fill=Float32(0.0))
    var drt = List[Float32](length=n, fill=Float32(0.0))
    var pseudo = List[Float32](length=n, fill=Float32(0.0))
    var ys = List[Float32](length=param.m, fill=Float32(0.0))
    var alpha = List[Float32](length=param.m, fill=Float32(0.0))
    var fx_hist = List[Float32](length=(param.past if param.past > 0 else 0), fill=Float32(0.0))

    var k = 0
    var fx = host_owlqn_objective(f, x, grad, l1, pg_limit)
    host_update_pseudo(x, grad, l1, pg_limit, pseudo, n)
    # OWL-QN FIX (2026-11-14), as glm/impl/qn/qn_solvers.mojo min_owlqn: convergence reads the
    # PSEUDO-gradient's norm; the loss gradient alone is zero where the loss is flat while l1 still pulls.
    var gnorm = f.grad_norm(pseudo)
    if param.past > 0:
        fx_hist[0] = fx
    if lbfgs_converged(param, k, fx, gnorm, fx_hist):
        return HostQNResult(fx, k, OPT_SUCCESS)
    host_ax(drt, Float32(-1.0), pseudo, n)
    var d_nrm = host_nrm2(drt, n)
    var step = Float32(1.0) / (d_nrm if d_nrm > Float32(1.0) else Float32(1.0))
    var fxp = fx

    k = 1
    var end = 0
    var n_vec = 0
    var retcode = OPT_MAX_ITERS_REACHED
    var lsret = LS_SUCCESS
    var ls_iters = 0
    while k <= param.max_iterations:
        for i in range(n):
            xp[i] = x[i]
            gradp[i] = grad[i]
        fxp = fx
        lsret = host_ls_backtrack_projected(
            param, f, fx, x, grad, pseudo, step, drt, xp, l1, pg_limit, n, ls_iters
        )
        host_update_pseudo(x, grad, l1, pg_limit, pseudo, n)
        gnorm = f.grad_norm(pseudo)
        var stop = host_update_and_check(
            param, k, lsret, fx, fxp, gnorm, x, xp, grad, gradp, fx_hist, retcode, n
        )
        comptime if HIST:
            history_at(history)[].add(Float64(fx), Float64(gnorm), Float64(step), Float64(ls_iters))
        if stop:
            return HostQNResult(fx, k, retcode)
        host_axpy(S[end], Float32(-1.0), xp, x, n)
        host_axpy(Y[end], Float32(-1.0), gradp, grad, n)
        end = host_lbfgs_search_dir(param, n_vec, end, S, Y, pseudo, drt, ys, alpha, n)
        host_project_direction(drt, pseudo, n)
        step = Float32(1.0)
        k += 1
    return HostQNResult(fx, k, OPT_MAX_ITERS_REACHED)


# ---------------------------------------------------------------------------
# newton.mojo::min_newton (lane w1289)
# ---------------------------------------------------------------------------


def host_min_newton[SP: Bool, //](
    param: LBFGSParam, mut f: HostGLM[SP], mut x: List[Float32], n: Int, exact: Bool, history: Int,
) raises -> HostQNResult:
    """`min_newton`, in its order."""
    if param.check_param() != 0:
        raise Error("Newton: invalid parameter (check_param code " + String(param.check_param()) + ")")
    var xp = List[Float32](length=n, fill=Float32(0.0))
    var grad = List[Float32](length=n, fill=Float32(0.0))
    var gradp = List[Float32](length=n, fill=Float32(0.0))
    var drt = List[Float32](length=n, fill=Float32(0.0))
    var curv = List[Float32](length=f.n_rows * f.c, fill=Float32(0.0))
    var fx_hist = List[Float32](length=max(param.past, 0), fill=Float32(0.0))
    var fx = f.evaluate(x, grad)
    var gnorm = f.grad_norm(grad)
    if param.past > 0:
        fx_hist[0] = fx
    if lbfgs_converged(param, 0, fx, gnorm, fx_hist):
        return HostQNResult(fx, 0, OPT_SUCCESS)
    var retcode = OPT_MAX_ITERS_REACHED
    var k = 0
    while k < param.max_iterations:
        k += 1
        for i in range(n):
            xp[i] = x[i]
            gradp[i] = grad[i]
        var fxp = fx
        f.hessian_rows(x, curv)
        if not (exact and f.hessian_solve(curv, grad, drt)):
            f.hessian_cg(curv, grad, drt)
        var step = Float32(1.0)
        var ls_iters = 0
        var lsret = host_ls_backtrack(param, f, fx, x, grad, step, drt, xp, n, ls_iters)
        gnorm = f.grad_norm(grad)
        var stop = host_update_and_check(
            param, k, lsret, fx, fxp, gnorm, x, xp, grad, gradp, fx_hist, retcode, n
        )
        if history != 0:
            history_at(history)[].add(Float64(fx), Float64(gnorm), Float64(step), Float64(ls_iters))
        if stop:
            break
    return HostQNResult(fx, k, retcode)


# ---------------------------------------------------------------------------
# sag.mojo::min_sag (lane w1289d)
# ---------------------------------------------------------------------------


def host_min_sag[SP: Bool, //](
    mut f: HostGLM[SP], word: Int, tol: Float32, max_iter: Int, l1: Float32, mut x: List[Float32], n: Int, history: Int,
) raises -> HostQNResult:
    """`min_sag`: the steps of 'sag' and 'saga' (glm/impl/qn/sag_steps.mojo, the device kernel's own body) from `x`,
    which takes the answer, by one thread: a step reads what the one before it wrote."""
    var rows = f.n_rows
    var d = f.d
    var C = f.c
    var saga = qn_solver_method(word) == QN_SOLVER_SAGA
    var weighted = len(f.sw) > 0
    var words = List[Float32](length=sag_words(rows, d, C, f.fit_intercept, SP), fill=Float32(0.0))
    var state = List[Int32](length=STEP_HEAD + rows, fill=Int32(0))
    for i in range(n):
        words[i] = x[i]
        words[n + i] = x[i]
    var fw = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    var si = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(state.unsafe_ptr()))
    var yp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(f.y.unsafe_ptr()))
    var sp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(f.sw.unsafe_ptr()))
    # (one operand is there: the other's words are an empty list's, which nothing reads)
    var xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(f.x[].dense.unsafe_ptr()))
    var ptr = si
    var idx = si
    comptime if SP:
        ref held = f.x[].sparse.value()
        xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(held.val.unsafe_ptr()))
        ptr = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(held.ptr.unsafe_ptr()))
        idx = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(held.idx.unsafe_ptr()))
    var largest = Float32(0.0)
    for i in range(rows):  # native data loop (the rows' norms)
        var square = Float32(0.0)
        comptime if SP:
            var begin = Int(ptr.unsafe_load(i))
            square = row_square(xp, begin, Int(ptr.unsafe_load(i + 1)) - begin)
        else:
            square = row_square(xp, i * d, d)
        var bound = sag_row_bound(square, f.fit_intercept, f.sw[i] if weighted else Float32(1.0), C > 1)
        if bound > largest:
            largest = bound
    var step = ridge_step_size(largest, f.l2, rows, saga)
    var slots = List[Float32](length=TEAM_SLOTS, fill=Float32(0.0))
    var team = solo(MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(slots.unsafe_ptr())), 0, 0, 0)
    var grad = List[Float32](length=n, fill=Float32(0.0))
    var fx = Float32(0.0)
    var first = 0
    var last_step = rows * max_iter
    while first < last_step and si.unsafe_load(STEP_DONE) == Int32(0):  # driver-loop: over the epochs a history is kept of, or one
        var last = first + rows if history != 0 else last_step
        sag_team_host(team, SP, xp, ptr, idx, yp, sp, fw, si, rows, d, C, f.fit_intercept, weighted, saga, step, f.l2, l1,
                      tol, max_iter, qn_solver_seed(word), first, last)
        first = last
        if history != 0:
            fx = host_sag_value(f, words, x, grad, l1, n)
            var size = grad.copy()
            if l1 != Float32(0.0):
                host_update_pseudo(x, grad, l1, f.n_weights, size, n)
            history_at(history)[].add(Float64(fx), Float64(f.grad_norm(size)), Float64(step), 1.0)
    if history == 0:
        fx = host_sag_value(f, words, x, grad, l1, n)
    var epochs = Int(si.unsafe_load(STEP_EPOCHS))
    var converged = si.unsafe_load(STEP_DONE) == Int32(SAG_CONVERGED)
    _ = len(slots)  # the lists read by address above
    _ = len(words)
    _ = len(state)
    return HostQNResult(fx, epochs, OPT_SUCCESS if converged else OPT_MAX_ITERS_REACHED)


def host_sag_value[SP: Bool, //](
    mut f: HostGLM[SP], words: List[Float32], mut x: List[Float32], mut grad: List[Float32], l1: Float32, n: Int,
) -> Float32:
    """The steps' coefficients into `x` and the objective there, the l1 part with it; `grad` the smooth part's gradient."""
    for i in range(n):
        x[i] = words[i]
    return f.evaluate(x, grad) if l1 == Float32(0.0) else host_owlqn_objective(f, x, grad, l1, f.n_weights)


# ---------------------------------------------------------------------------
# qn.mojo and glm/estimator.mojo
# ---------------------------------------------------------------------------


@fieldwise_init
struct HostQNFit(Copyable, Movable):
    """What `qn_fit_host` returns and writes: `coef` (n_param floats),
    `info[0]` the objective, `info[1]` the retcode, the iteration count."""

    var fx: Float32
    var retcode: Int
    var n_iter: Int


def host_qn_fit(
    x: ArcPointer[HostQnX],
    var y: List[Float32],
    n_rows: Int,
    n_features: Int,
    n_classes: Int,
    penalty_l1: Float64,
    penalty_l2: Float64,
    grad_tol: Float64,
    change_tol: Float64,
    max_iter: Int,
    linesearch_max_iter: Int,
    lbfgs_memory: Int,
    fit_intercept: Bool,
    penalty_normalized: Bool,
    has_sample_weight: Bool,
    loss: Int,
    var sw: List[Float32],
    mut coef: List[Float32],
    svr_eps: Float64 = 0.0,
    warm: Bool = False,
    history: Int = 0,
    intercept_scaling: Float64 = 0.0,
    solver: Int = QN_SOLVER_QUASI,
) raises -> HostQNFit:
    """`qn_fit_host` then `qn_fit_x` and `qn_fit` (module docstring).
    `x`: the fit's X, dense or sparse, read only: several fits may run over
    one at once. `y` and `sw` are taken, not copied: the objective holds them.
    `intercept_scaling`: QNParams.intercept_scaling (0: no penalty on the
    intercept).
    `coef` is resized to `n_param` and zero-initialized here as
    `solvers/qn.pyx:552-554` does; `warm` (lane w520-s1, LogisticRegression's
    warm_start) keeps the `n_param` words `coef` holds as the start.
    `history` (lane w530-t11, store_history): the core FitHistory the HIST
    variant of the loop appends to (the device loop's row, the same values);
    0 runs the variant without it (one choice per fit, here)."""
    qn_check_solver(solver, loss, penalty_l1, intercept_scaling)  # `solver`: QNParams.solver
    # `glm/qn_resident.mojo::qn_check_loss_args`, the same refusals.
    var is_svr = loss == QN_LOSS_SVR_L1 or loss == QN_LOSS_SVR_L2
    var is_regression = is_svr or loss == QN_LOSS_SQUARED or loss == QN_LOSS_ABS
    var is_binary = (
        loss == QN_LOSS_LOGISTIC or loss == QN_LOSS_SVC_L1 or loss == QN_LOSS_SVC_L2
    )
    var is_joint = loss == QN_LOSS_SOFTMAX or loss == QN_LOSS_CRAMMER_SINGER  # one weight vector a class, one solve
    if not (is_regression or is_binary or is_joint):
        raise Error(
            "QN solver: unknown loss function type (id = " + String(loss) + "); the ids are 0 to 8"
        )
    if is_regression and n_classes != 1:
        raise Error(
            "qn_fit: loss " + String(loss) + " is a regression loss and needs"
            " n_classes == 1, got " + String(n_classes)
        )
    if is_binary and n_classes != 2:
        raise Error(
            "qn_fit: loss " + String(loss) + " needs n_classes == 2, got "
            + String(n_classes)
        )
    if not (svr_eps >= 0.0) or svr_eps > 3.0e38:
        raise Error("qn_fit: svr_eps must be finite and non-negative, got " + String(svr_eps))
    if svr_eps != 0.0 and not is_svr:
        raise Error(
            "qn_fit: svr_eps is read by the two SVR losses only; loss "
            + String(loss) + " must be given 0"
        )
    # lane sk-kernels: `sw` holds n_rows per-row weights when weighted
    if has_sample_weight and len(sw) < n_rows:
        raise Error(
            "qn: has_sample_weight needs n_rows = " + String(n_rows)
            + " weights, got " + String(len(sw))
        )
    if loss == QN_LOSS_SOFTMAX and not (n_classes > 2):
        raise Error("QN solver: softmax invalid C: the class count C must be above 2")
    if loss == QN_LOSS_CRAMMER_SINGER and not (n_classes > 2):
        raise Error("QN solver: Crammer-Singer invalid C: the class count C must be above 2")
    if n_rows <= 0 or n_features <= 0:
        raise Error(
            "qn_fit: n_rows and n_features must be positive, got "
            + String(n_rows) + " x " + String(n_features)
        )
    # `qn.cuh:54-59`: the two penalties divided by N when normalized.
    var l2 = Float32(penalty_l2)
    if penalty_normalized:
        l2 = l2 / Float32(n_rows)
    var l1 = Float32(penalty_l1)
    if penalty_normalized:
        l1 = l1 / Float32(n_rows)
    var n_targets = n_classes if is_joint else 1
    var n_param = (n_features + (1 if fit_intercept else 0)) * n_targets
    if not warm or len(coef) != n_param:
        coef = List[Float32](length=n_param, fill=Float32(0.0))
    var param = LBFGSParam.from_params(
        grad_tol, change_tol, max_iter, linesearch_max_iter, lbfgs_memory
    )
    if x[].sparse:
        var s = HostGLM[True](
            x, y^, n_rows, n_features, fit_intercept, l2, n_targets,
            loss, Float32(svr_eps), Float32(intercept_scaling),
        )
        if has_sample_weight:
            s.sw = sw^
        return _host_qn_solve(param, s, l1, coef, n_param, history, solver)
    var f = HostGLM[False](
        x, y^, n_rows, n_features, fit_intercept, l2, n_targets,
        loss, Float32(svr_eps), Float32(intercept_scaling),
    )
    if has_sample_weight:
        f.sw = sw^
    return _host_qn_solve(param, f, l1, coef, n_param, history, solver)


def _host_qn_solve[SP: Bool, //](
    param: LBFGSParam, mut f: HostGLM[SP], l1: Float32, mut coef: List[Float32], n_param: Int, history: Int,
    solver: Int,
) raises -> HostQNFit:
    """`qn_fit`: the steps of 'sag' and 'saga', Newton's method, the smoothed losses' stages or the one solve."""
    if qn_solver_steps(solver):
        var walked = host_min_sag(f, solver, param.epsilon, param.max_iterations, l1, coef, n_param, history)
        return HostQNFit(walked.fx, walked.retcode, walked.n_iter)
    if solver != QN_SOLVER_QUASI:
        var found = host_min_newton(param, f, coef, n_param, solver == QN_SOLVER_NEWTON_CHOLESKY, history)
        return HostQNFit(found.fx, found.retcode, found.n_iter)
    var pg_limit = f.n_weights
    if qn_loss_kinked(f.loss):
        return _host_qn_fit_kinked(param, f, l1, pg_limit, coef, n_param, history)
    return _host_qn_minimize(param, f, l1, pg_limit, coef, n_param, history)


def _host_qn_minimize[SP: Bool, //](
    param: LBFGSParam, mut f: HostGLM[SP], l1: Float32, pg_limit: Int, mut coef: List[Float32], n_param: Int,
    history: Int,
) raises -> HostQNFit:
    # `qn_minimize`: L-BFGS when `l1 == 0` (exact), OWL-QN otherwise, with
    # `pg_limit = D * C` (C == 1 on the binary logistic loss), or every word with a penalized bias.
    if history != 0:
        if l1 != Float32(0.0):
            var ho = host_min_owlqn[True](param, f, l1, pg_limit, coef, n_param, history)
            return HostQNFit(ho.fx, ho.retcode, ho.n_iter)
        var hr = host_min_lbfgs[True](param, f, coef, n_param, history)
        return HostQNFit(hr.fx, hr.retcode, hr.n_iter)
    if l1 != Float32(0.0):
        var ro = host_min_owlqn(param, f, l1, pg_limit, coef, n_param)
        return HostQNFit(ro.fx, ro.retcode, ro.n_iter)
    var r = host_min_lbfgs(param, f, coef, n_param)
    return HostQNFit(r.fx, r.retcode, r.n_iter)


def _host_qn_fit_kinked[SP: Bool, //](
    param: LBFGSParam, mut f: HostGLM[SP], l1: Float32, pg_limit: Int, mut coef: List[Float32], n_param: Int,
    history: Int,
) raises -> HostQNFit:
    """glm/impl/qn/qn.mojo `_qn_fit_kinked`, in its order: one solve a smoothing width, then the loss's own objective."""
    var eps = f.loss_words[0]
    var stage_param = param.copy()
    var done = 0
    var fx = Float32(0.0)
    var ret = OPT_MAX_ITERS_REACHED
    for stage in range(QN_SMOOTH_STAGES):  # driver-loop: over the smoothing widths
        f.loss_words = qn_loss_words(eps, stage)
        stage_param.max_iterations = param.max_iterations - done
        var solved = _host_qn_minimize(stage_param, f, l1, pg_limit, coef, n_param, history)
        fx = solved.fx
        ret = solved.retcode
        done += solved.n_iter
        if done >= param.max_iterations:
            if stage + 1 < QN_SMOOTH_STAGES:
                ret = OPT_MAX_ITERS_REACHED
            break
    f.loss_words = qn_loss_words(eps)
    if l1 == Float32(0.0):
        var grad = List[Float32](length=n_param, fill=Float32(0.0))
        fx = f.evaluate(coef, grad)
    return HostQNFit(fx, ret, done)
