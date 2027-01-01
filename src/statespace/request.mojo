# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One request of the state-space family as typed words (lane nf-kalman, 2026-12-01).

ONE REQUEST, TWO COLUMNS. The door (bindings/statespace_door.mojo) admits the inputs and writes one request: Int64
words holding the sizes, the options, the addresses of the admitted input words and of the output buffers the door
owns for the call. The host column (statespace/host.mojo `ss_run_host`) and the device column
(statespace/device.mojo `ss_run_device`) read the same words with `ss_request_read` and write the same outputs, word
for word. Floats travel as their float32 bits. No Python object, no module state.

THE BATCH. B independent filters, each over T steps: observations x (B, T, m). Every model array is either shared
by the B filters (its `_per` word 0) or given per filter (its `_per` word 1: a leading B axis). The dimension bucket
`nb` (4, 8 or 16: the least power of two >= max(n, m, 4)) sizes the workspace slots and the reduction trees
(statespace/arith.mojo `tdot`); it is decided once, in the door, from n and m only.
"""
from std.memory import bitcast
from core.accelerator_target import TARGET_HAS_APPLE_GPU

# ---------------------------------------------------------------- operations

comptime SS_OP_FILTER = 1
comptime SS_OP_SMOOTH = 2
comptime SS_OP_LOGLIK = 3
comptime SS_OP_INFO = 4
comptime SS_OP_UC_FIT = 5
#: the structural model's out-of-sample forecasts (statespace/structural.mojo `uc_forecast_one`): `x` the last filtered
#: state of each series (nf x n), `iv0` the fitted parameters, `nt` the steps ahead, `uc_x` the regressors there in the
#: caller's units, `out_mean` the forecasts (nf x steps)
comptime SS_OP_UC_FORECAST = 6
#: the structural model's predictions from the filtered or the smoothed state, or dynamic ones (statespace/structural.mojo
#: `uc_predict_one`): `x` the series (nf x nt), `iv0` the fitted parameters (nf x k), `uc_method` which (SS_UCP_*), `uc_from`
#: the first dynamic step, `uc_span` the steps answered, `out_mean` the predictions (nf x uc_span)
comptime SS_OP_UC_PREDICT = 7
#: the covariance of the structural model's fitted parameters (statespace/structural_cov.mojo `uc_cov_one`): `x`, `uc_x` and
#: `iv0` as the predictions', `uc_method` its kind (SS_UCC_*), `out_mean` nf x (k + 1) x k: the matrix, then the standard errors
comptime SS_OP_UC_COV = 8

# the structural fit's optimizer (statsmodels' `method`; core/schema/statespace.json's spellings)
comptime SS_UCM_NM = 0
comptime SS_UCM_BFGS = 1
comptime SS_UCM_LBFGS = 2
comptime SS_UCM_CG = 3
comptime SS_UCM_NEWTON = 4
comptime SS_UCM_NCG = 5
comptime SS_UCM_POWELL = 6

# what SS_OP_UC_PREDICT predicts from
comptime SS_UCP_FILTERED = 1
comptime SS_UCP_SMOOTHED = 2
comptime SS_UCP_DYNAMIC = 3
comptime SS_UCP_DYNAMIC_FILTERED = 4
comptime SS_UCP_PREDICTED = 5
#: added to the word: the observation without the regressors' part (statsmodels' signal_only)
comptime SS_UCP_SIGNAL = 16

# kinds of model
comptime SS_KIND_LINEAR = 0
comptime SS_KIND_EKF = 1
comptime SS_KIND_UKF = 2
comptime SS_KIND_UC = 3

#: the largest state or observation dimension
comptime SS_MAX_DIM = 16

# ---------------------------------------------------------------- status words (per filter, int32)
# status = (step << 4) | code; 0 is success. The run raises the first nonzero filter's words (lowest filter index).

comptime SS_ST_S_NOT_PD = 1
comptime SS_ST_PRED_NOT_PD = 2
comptime SS_ST_F_SINGULAR = 3
comptime SS_ST_R_SINGULAR = 4
comptime SS_ST_P0_SINGULAR = 5
comptime SS_ST_G_SINGULAR = 6
comptime SS_ST_P_NOT_PD = 7
comptime SS_ST_DOWNDATE = 8
comptime SS_ST_Q_NOT_PD = 9
comptime SS_ST_R_NOT_PD = 10
comptime SS_ST_RANGE_ZERO = 11
comptime SS_ST_UC_FAILED = 12
comptime SS_ST_COV_NEGATIVE = 13

# the structural model's words (float32, `KalmanRequest.uc_spec`; statespace/uc_spec.mojo writes them, statespace/components.mojo
# reads them): the header, then h [n], the diffuse states [n] (1 or 0), each state's variance [n] (its place among the
# parameters, -1 none), the transition matrix [n, n], the regressors' centres [kx] and scales [kx]
comptime UCS_N = 0  # the states
comptime UCS_KV = 1  # the variances, the irregular's first
comptime UCS_K = 2  # the parameters the optimizer searches: the variances, the cycle's frequency and damping, the ar's
comptime UCS_KX = 3  # the regressors
comptime UCS_IRR = 4  # 1 with an irregular component
comptime UCS_CYC = 5  # the cycle's first state, -1 none
comptime UCS_DAMP = 6  # 1 for a damped cycle
comptime UCS_AR = 7  # the autoregression's first state, -1 none
comptime UCS_P = 8  # its order
comptime UCS_XS = 9  # the regressors' first state, -1 when their coefficients are parameters
comptime UCS_LO = 10  # the cycle's frequency's bounds
comptime UCS_HI = 11
comptime UCS_EXACT = 12  # 1: the exact diffuse log-likelihood (statsmodels' use_exact_diffuse)
comptime UCS_ND = 13  # the diffuse states (statsmodels' loglikelihood_burn)
comptime UCS_RANK = 14  # how many of their directions the observations resolve
comptime UCS_IDLE = 15  # 1: the irregular component alone
comptime UCS_NQ = 16  # the states with noise (statsmodels' k_posdef)
comptime UCS_LOGS = 17  # the sum of the logs of the regressors' scales, for the exact log-likelihood with regressor states
comptime UCS_HEAD = 18

# the built-in nonlinear models (statespace/nonlinear.mojo)
comptime SS_TM_CV = 1  # constant velocity, state (px, py, vx, vy)
comptime SS_TM_CT = 2  # constant turn, state (px, py, vx, vy, omega)
comptime SS_OM_POS = 1  # position, observation (px, py)
comptime SS_OM_RB = 2  # range and bearing from a sensor at (sx, sy), observation (r, theta)
# the caller's own (`KalmanRequest.um_t`, `um_o`): the two together (lane S3)
comptime SS_TM_USER = 3
comptime SS_OM_USER = 3


@always_inline
def ss_status(code: Int, step: Int) -> Int32:
    return Int32((step << 4) | code)


def ss_status_text(word: Int32, filt: Int) -> String:
    """The refusal of a nonzero status word, naming the filter and the step."""
    var code = Int(word) & 15
    var step = Int(word) >> 4
    var at = String(" (filter ") + String(filt) + ", step " + String(step) + ")"
    if code == SS_ST_S_NOT_PD:
        return "ValueError: the innovation covariance H P H' + R is not positive definite" + at
    if code == SS_ST_PRED_NOT_PD:
        return (String("ValueError: the predicted state covariance is not positive definite, so the smoother gain")
                + " is undefined" + at + "; give a positive definite transition_covariance")
    if code == SS_ST_F_SINGULAR:
        return "ValueError: the information filter needs an invertible transition_matrices" + at
    if code == SS_ST_R_SINGULAR:
        return "ValueError: the information filter needs an invertible observation_covariance" + at
    if code == SS_ST_P0_SINGULAR:
        return "ValueError: initial_state_covariance is singular; pass the initial information instead" + at
    if code == SS_ST_G_SINGULAR:
        return "ValueError: the information prediction I + M Q is singular" + at
    if code == SS_ST_P_NOT_PD:
        return "ValueError: the state covariance is not positive definite at the sigma-point step" + at
    if code == SS_ST_DOWNDATE:
        return "ValueError: the square-root update lost positive definiteness (Cholesky downdate failed)" + at
    if code == SS_ST_Q_NOT_PD:
        return "ValueError: transition_covariance is not positive definite (the square-root form factors it)" + at
    if code == SS_ST_R_NOT_PD:
        return "ValueError: observation_covariance is not positive definite (the square-root form factors it)" + at
    if code == SS_ST_UC_FAILED:
        return (String("ValueError: the structural model has no likelihood at any variances (too few observed")
                + " steps for its states, or a singular step)" + at)
    if code == SS_ST_COV_NEGATIVE:
        return (String("ValueError: transition_covariance, observation_covariance or initial_state_covariance has a")
                + " negative variance on its diagonal" + at)
    if code == SS_ST_RANGE_ZERO:
        return "ValueError: a state sits on the sensor (range 0), where the bearing is undefined" + at
    return "RuntimeError: unknown state-space status " + String(Int(word)) + at


# ---------------------------------------------------------------- workspace (per filter)

#: matrix slots: 0 .. 13 the filters' matrices, 14 .. 17 the square-root forms' compound matrix and reflector,
#: 18 .. 19 the Joseph update's I - K H and (I - K H) P_p (statespace/kalman.mojo kf_update_v)
comptime SS_NMAT = 20
comptime SS_NVEC = 12
comptime SS_NSIG = 3


def ss_bucket(n: Int, m: Int) -> Int:
    """The dimension bucket: 4, 8 or 16 (the least power of two >= max(n, m, 4)); 0 past SS_MAX_DIM."""
    var d = max(n, max(m, 4))
    if d <= 4:
        return 4
    if d <= 8:
        return 8
    if d <= 16:
        return 16
    return 0


def ss_ws_words(nb: Int) -> Int:
    """Words of one filter's workspace: SS_NMAT matrix slots of nb x nb, SS_NVEC vector slots of nb, and the sigma
    points of the unscented filter (2 nb + 1 points of nb words, SS_NSIG sets)."""
    return SS_NMAT * nb * nb + SS_NVEC * nb + SS_NSIG * (2 * nb + 1) * nb + 4 * (2 * nb + 1)


def ss_local_words(nb: Int) -> Int:
    """Words of a kernel's own frame workspace: the whole layout on Apple (Metal returns zeros over a device
    workspace, AGENTS.md part 6), one word elsewhere (CUDA reserves a kernel's frame for every resident thread)."""
    comptime if TARGET_HAS_APPLE_GPU:
        return ss_ws_words(nb)
    else:
        return 1


def ss_arena_words(nb: Int, filters: Int) -> Int:
    """Words of the device workspace for `filters` threads: one on Apple (unused), the layout's elsewhere."""
    comptime if TARGET_HAS_APPLE_GPU:
        return 1
    else:
        return max(1, filters) * ss_ws_words(nb)


# ---------------------------------------------------------------- the request


struct KalmanRequest(Copyable, Movable):
    """One call: sizes, options and addresses (module docstring). Floats are float32 bits in an Int."""
    var op: Int
    var kind: Int
    var nb: Int
    var nf: Int  # B, the filters
    var nt: Int  # T, the steps
    var n: Int
    var m: Int
    var x: Int
    var f: Int
    var f_per: Int
    var h: Int
    var h_per: Int
    var q: Int
    var q_per: Int
    var r: Int
    var r_per: Int
    var bo: Int
    var bo_per: Int
    var dof: Int
    var dof_per: Int
    var x0: Int
    var x0_per: Int
    var p0: Int
    var p0_per: Int
    var info0: Int  # 1: the information prior below replaces x0 / P0
    var iv0: Int
    var iv0_per: Int
    var im0: Int
    var im0_per: Int
    var out_mean: Int
    var out_cov: Int
    var out_ll: Int
    var out_status: Int
    var tmodel: Int
    var omodel: Int
    var sqrt_form: Int
    var p_dt: Int
    var p_sx: Int
    var p_sy: Int
    var p_alpha: Int
    var p_beta: Int
    var p_kappa: Int
    var uc_spec: Int  # structural model: its words (UCS_*)
    var uc_spec_count: Int  # how many
    var uc_maxiter: Int  # the optimizer's iterations at most
    var out_extra: Int  # structural model: (B, n_params + 6) words: the parameters, llf, aic, bic, nobs used, iterations, converged
    # structural fit: (B, T) one-step-ahead predictions of the observations (0: not asked; the fit writes none)
    var out_pred: Int
    # THE INTERMEDIATE RESULTS (statsmodels' filter results names; task T10, 2026-12-22), each asked by giving its
    # address (0: not asked, nothing stored, copied or downloaded; the bodies run their unchanged variant). The
    # filters write them time first, one block per (filter, step): (B, T, m) innovations, (B, T, m, m) their
    # covariances, (B, T, n, m) gains, (B, T + 1, n) predicted means and (B, T + 1, n, n) predicted covariances; the
    # structural fit writes them in statsmodels' layout, time last ((B, m, T), (B, m, m, T), (B, n, m, T),
    # (B, n, T + 1), (B, n, n, T + 1)). out_llt is the (B, T) log-likelihood terms (the filters' summed terms; the
    # structural fit's exact diffuse ones), out_sdist the structural fit's smoothed state disturbances
    # (B, k_posdef, T), k_posdef its stochastic state components (statespace/structural.mojo `uc_posdef`).
    var out_llt: Int
    var out_innov: Int
    var out_scov: Int
    var out_gain: Int
    var out_pmean: Int
    var out_pcov: Int
    var out_sdist: Int
    var uc_method: Int  # structural fit: its optimizer (SS_UCM_*); SS_OP_UC_PREDICT: SS_UCP_*
    var uc_from: Int  # SS_OP_UC_PREDICT: the first dynamic step
    var uc_span: Int  # SS_OP_UC_PREDICT: the steps answered, 0 .. uc_span - 1
    var uc_x: Int  # structural model: its regressors, (B, uc_rows, kx) (0: none)
    var uc_rows: Int  # their rows a series: the steps the operation reads
    # a nonlinear filter's own programs (SS_TM_USER): the plans of the transition and of the observation (usermodel/words.mojo),
    # their float32 words, and the words one filter's evaluations of them need (`ss_user_words`). 0: the built-in models
    var um_t: Int
    var um_t_count: Int
    var um_o: Int
    var um_o_count: Int
    var um_words: Int

    def __init__(out self):
        self.op = 0
        self.kind = SS_KIND_LINEAR
        self.nb = 4
        self.nf = 0
        self.nt = 0
        self.n = 0
        self.m = 0
        self.x = 0
        self.f = 0
        self.f_per = 0
        self.h = 0
        self.h_per = 0
        self.q = 0
        self.q_per = 0
        self.r = 0
        self.r_per = 0
        self.bo = 0
        self.bo_per = 0
        self.dof = 0
        self.dof_per = 0
        self.x0 = 0
        self.x0_per = 0
        self.p0 = 0
        self.p0_per = 0
        self.info0 = 0
        self.iv0 = 0
        self.iv0_per = 0
        self.im0 = 0
        self.im0_per = 0
        self.out_mean = 0
        self.out_cov = 0
        self.out_ll = 0
        self.out_status = 0
        self.tmodel = 0
        self.omodel = 0
        self.sqrt_form = 0
        self.p_dt = 0
        self.p_sx = 0
        self.p_sy = 0
        self.p_alpha = 0
        self.p_beta = 0
        self.p_kappa = 0
        self.uc_spec = 0
        self.uc_spec_count = 0
        self.uc_maxiter = 0
        self.out_extra = 0
        self.out_pred = 0
        self.out_llt = 0
        self.out_innov = 0
        self.out_scov = 0
        self.out_gain = 0
        self.out_pmean = 0
        self.out_pcov = 0
        self.out_sdist = 0
        self.uc_method = 0
        self.uc_from = 0
        self.uc_span = 0
        self.uc_x = 0
        self.uc_rows = 0
        self.um_t = 0
        self.um_t_count = 0
        self.um_o = 0
        self.um_o_count = 0
        self.um_words = 0

    def uc_word(self, word: Int) -> Int:
        """Word `word` (UCS_*) of the structural model, 0 for a request without one. Read by the launch and the host
        run, a few times a call."""
        if self.uc_spec == 0:
            return 0
        return Int(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.uc_spec)[unsafe_offset=word])

    def uc_params(self) -> Int:
        """The structural model's parameters: the searched ones and the regressors' coefficients."""
        return self.uc_word(UCS_K) + (self.uc_word(UCS_KX) if self.uc_word(UCS_XS) < 0 else 0)

    def extras_mask(self) -> Int:
        """The intermediate results asked (SS_X_* bits) from their addresses: 0 when none is (the bodies' unchanged
        variant). Read once per call, outside every loop."""
        var mask = 0
        if self.out_innov != 0:
            mask |= SS_X_INNOV
        if self.out_scov != 0:
            mask |= SS_X_SCOV
        if self.out_gain != 0:
            mask |= SS_X_GAIN
        if self.out_pmean != 0 or self.out_pcov != 0:
            mask |= SS_X_PRED
        return mask


#: the intermediate results a filter body writes per step when asked (`KalmanRequest.extras_mask`); the predicted
#: mean and covariance are asked together (one keyword, return_predicted), the log-likelihood terms and the smoothed
#: disturbances need no body variant (statespace/kalman.mojo `_kf_filter_body`)
comptime SS_X_INNOV = 1
comptime SS_X_SCOV = 2
comptime SS_X_GAIN = 4
comptime SS_X_PRED = 8

comptime SS_REQUEST_WORDS = 64


def ss_user_words(slots: Int) -> Int:
    """The float32 words one filter's evaluations of its programs need, `slots` the most scratch words of the two: the values,
    a direction's tangents, and a column of a Jacobian."""
    return 2 * slots + SS_MAX_DIM


def f32_bits(v: Float32) -> Int:
    return Int(bitcast[DType.uint32](v))


def bits_f32(v: Int) -> Float32:
    return bitcast[DType.float32](UInt32(v))


def ss_request_words(r: KalmanRequest) -> List[Int64]:
    """The request as words, in the field order of `KalmanRequest` (SS_REQUEST_WORDS of them)."""
    var w = List[Int64]()
    var vals: List[Int] = [
        r.op, r.kind, r.nb, r.nf, r.nt, r.n, r.m, r.x, r.f, r.f_per, r.h, r.h_per, r.q, r.q_per, r.r, r.r_per,
        r.bo, r.bo_per, r.dof, r.dof_per, r.x0, r.x0_per, r.p0, r.p0_per, r.info0, r.iv0, r.iv0_per, r.im0,
        r.im0_per, r.out_mean, r.out_cov, r.out_ll, r.out_status, r.tmodel, r.omodel, r.sqrt_form, r.p_dt,
        r.p_sx, r.p_sy, r.p_alpha, r.p_beta, r.p_kappa, r.uc_spec, r.uc_spec_count, r.uc_maxiter, r.out_extra,
        r.out_pred, r.out_llt, r.out_innov, r.out_scov, r.out_gain, r.out_pmean, r.out_pcov, r.out_sdist,
        r.uc_method, r.uc_from, r.uc_span, r.uc_x, r.uc_rows, r.um_t, r.um_t_count, r.um_o, r.um_o_count, r.um_words,
    ]
    for i in range(len(vals)):  # driver-loop: over the request's fields
        w.append(Int64(vals[i]))
    return w^


def ss_request_read(address: Int, count: Int) raises -> KalmanRequest:
    """The request at `address` (`count` Int64 words, alive for the call)."""
    if count != SS_REQUEST_WORDS:
        raise Error("RuntimeError: state-space request: " + String(count) + " words, expected "
                    + String(SS_REQUEST_WORDS))
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
    var r = KalmanRequest()
    r.op = Int(p[unsafe_offset=0])
    r.kind = Int(p[unsafe_offset=1])
    r.nb = Int(p[unsafe_offset=2])
    r.nf = Int(p[unsafe_offset=3])
    r.nt = Int(p[unsafe_offset=4])
    r.n = Int(p[unsafe_offset=5])
    r.m = Int(p[unsafe_offset=6])
    r.x = Int(p[unsafe_offset=7])
    r.f = Int(p[unsafe_offset=8])
    r.f_per = Int(p[unsafe_offset=9])
    r.h = Int(p[unsafe_offset=10])
    r.h_per = Int(p[unsafe_offset=11])
    r.q = Int(p[unsafe_offset=12])
    r.q_per = Int(p[unsafe_offset=13])
    r.r = Int(p[unsafe_offset=14])
    r.r_per = Int(p[unsafe_offset=15])
    r.bo = Int(p[unsafe_offset=16])
    r.bo_per = Int(p[unsafe_offset=17])
    r.dof = Int(p[unsafe_offset=18])
    r.dof_per = Int(p[unsafe_offset=19])
    r.x0 = Int(p[unsafe_offset=20])
    r.x0_per = Int(p[unsafe_offset=21])
    r.p0 = Int(p[unsafe_offset=22])
    r.p0_per = Int(p[unsafe_offset=23])
    r.info0 = Int(p[unsafe_offset=24])
    r.iv0 = Int(p[unsafe_offset=25])
    r.iv0_per = Int(p[unsafe_offset=26])
    r.im0 = Int(p[unsafe_offset=27])
    r.im0_per = Int(p[unsafe_offset=28])
    r.out_mean = Int(p[unsafe_offset=29])
    r.out_cov = Int(p[unsafe_offset=30])
    r.out_ll = Int(p[unsafe_offset=31])
    r.out_status = Int(p[unsafe_offset=32])
    r.tmodel = Int(p[unsafe_offset=33])
    r.omodel = Int(p[unsafe_offset=34])
    r.sqrt_form = Int(p[unsafe_offset=35])
    r.p_dt = Int(p[unsafe_offset=36])
    r.p_sx = Int(p[unsafe_offset=37])
    r.p_sy = Int(p[unsafe_offset=38])
    r.p_alpha = Int(p[unsafe_offset=39])
    r.p_beta = Int(p[unsafe_offset=40])
    r.p_kappa = Int(p[unsafe_offset=41])
    r.uc_spec = Int(p[unsafe_offset=42])
    r.uc_spec_count = Int(p[unsafe_offset=43])
    r.uc_maxiter = Int(p[unsafe_offset=44])
    r.out_extra = Int(p[unsafe_offset=45])
    r.out_pred = Int(p[unsafe_offset=46])
    r.out_llt = Int(p[unsafe_offset=47])
    r.out_innov = Int(p[unsafe_offset=48])
    r.out_scov = Int(p[unsafe_offset=49])
    r.out_gain = Int(p[unsafe_offset=50])
    r.out_pmean = Int(p[unsafe_offset=51])
    r.out_pcov = Int(p[unsafe_offset=52])
    r.out_sdist = Int(p[unsafe_offset=53])
    r.uc_method = Int(p[unsafe_offset=54])
    r.uc_from = Int(p[unsafe_offset=55])
    r.uc_span = Int(p[unsafe_offset=56])
    r.uc_x = Int(p[unsafe_offset=57])
    r.uc_rows = Int(p[unsafe_offset=58])
    r.um_t = Int(p[unsafe_offset=59])
    r.um_t_count = Int(p[unsafe_offset=60])
    r.um_o = Int(p[unsafe_offset=61])
    r.um_o_count = Int(p[unsafe_offset=62])
    r.um_words = Int(p[unsafe_offset=63])
    if r.nb != 4 and r.nb != 8 and r.nb != 16:
        raise Error("RuntimeError: state-space request: dimension bucket " + String(r.nb))
    return r^


# ---------------------------------------------------------------- what each operation writes


def ss_status_raise(st: MutPointer[Int32, MutUntrackedOrigin], filters: Int) raises:
    """Raise the lowest filter's nonzero status (PINNED: the refusal names the lowest filter index)."""
    for b in range(filters):  # driver-loop: over the per-filter status words, after the run
        if st[unsafe_offset=b] != Int32(0):
            raise Error(ss_status_text(st[unsafe_offset=b], b))
