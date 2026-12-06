# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED FIT ENTRY OF `NonlinearMixedEffects` (lane N-NLME, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
5.1 row NLME "a typed fit entry to write", 7.1 row N-NLME): the RUN the Python door sequences between its UNPACK and
its PACK (bindings/nlme_native_door.mojo `_nlme_fit`, `_nlme_fit_saem`, `_nlme_predict`, `_nlme_simulate`,
`_nlme_pack_fit`; bindings/nlme_saem_unpack.mojo `saem_pack`), as typed Mojo with no Python, over one column
(`NlmeColumn`: the C library's host column nlme/host_column.mojo `NlmeHostColumn` or device column
nlme/device_column.mojo `NlmeDeviceColumn`, the same bodies the door's routes and units run):

  nlme_settings_of_words(words)        the NEW words (nlme/settings_words.mojo) as `NlmeSettings`; a packed refusal of
                                       the constructor values raised in the door's words (its `_parse`)
  nlme_saem_of_words(words)            `SaemSettings` (method='saem'); SAEM's packed refusal raised
  nlme_record_table(x, dv, ...)        the records as the door's admitted columns (`_admit_records`): the C form's
                                       record table X (ID, TIME[, AMT .. ADDL, COV ...]) split into the float32
                                       columns `NlmeRecordInput` names, ONE pass over the rows across the host's cores
  nlme_fit_run[C](...)                 records -> the column's fit (or SAEM fit) -> `NlmeFitted` (the door's PACK, as
                                       typed blocks: every fitted attribute, in input order where per record)
  nlme_predict_run[C](...)             the fitted subjects' etas by id, the column's predict, PRED or IPRED in input
                                       order
  nlme_simulate_run[C](...)            the column's simulate, r x n in input order (replicate-major)

ONE BODY. Every step calls the bodies the door calls: nlme/records.mojo `nlme_records`, nlme/settings.mojo
`nlme_request`, the column's fit / predict / simulate, nlme/pack_run.mojo (`nlme_scatter_word`, `nlme_rows_words`,
`nlme_scatter_replicates`, `nlme_fitted_etas`, `nlme_omega_se_words`, `nlme_fit_criteria`, `saem_rows_words`) and
nlme/driver.mojo `nlme_omega`. Nothing is copied from the door: the door's own sequence stays in bindings/ until the
Python pass, which switches its RUN to these functions (`_nlme_fit` -> `nlme_fit_run`, ...) and deletes its copy.

BITS: the same as the Python door on the same column (the same bodies, the same float32 columns: the C form's X
columns are the door's admitted columns, an absent item's default column being exactly what `_normalise` reads for
an absent column). Subjects are the independent units: the column runs them across the host's cores or on the device;
the record table's split and every per-record output are parallel over row chunks.

Typed Mojo only; no Python, no allocation per record beyond the door's own arrays.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from nlme.layout import MKMAX, MQ, MC, METHOD_SAEM, DG_STRIDE, DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES
from nlme.records import NlmeRecordInput, NlmeRecords, nlme_records
from nlme.driver import NlmeShape, NlmeFitResult, nlme_omega
from nlme.fit import NlmeColumn, NlmeRequest
from nlme.settings import NlmeSettings, nlme_request
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.pack_run import (
    nlme_scatter_word, nlme_rows_words, nlme_scatter_replicates, nlme_fitted_etas, nlme_omega_se_words,
    nlme_fit_criteria, saem_rows_words,
)
from nlme.settings_words import (
    nlme_words_text, NW_STATUS, NW_MODEL, NW_METHOD, NW_ERROR, NW_Q, NW_OMEGA_FULL, NW_N_THETA, NW_N_OMEGA,
    NW_N_SIGMA, NW_C, NW_MAX_ITER, NW_TOL, NW_MAX_INNER, NW_COVARIANCE, NW_MATRIX, NW_DOSE_ALAG, NW_DOSE_F,
    NW_OMEGA_BLOCK_FIXED, NW_NCOV_NEEDED, NW_SAEM_STATUS, NW_SAEM, NW_ETA_OF, NW_ETA_KIND, NW_THETA, NW_OMEGA,
    NW_SIGMA, NW_COV, NW_THETA_BOUNDS, NW_THETA_FIXED, NW_COV_BOUNDS, NW_COV_FIXED, NW_OMEGA_FIXED, NW_SIGMA_FIXED,
    NW_WORDS,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: the record table's columns before COV's (the C form, core/schema/nlme.json "source")
comptime NLME_TABLE_ITEMS = 10

#: covariance_message_'s codes (core/schema/nlme.json text_codes): the texts nlme/driver.mojo `_cov_fail` and
#: nlme/saem_driver.mojo write, in that order
comptime NLME_MESSAGE_TEXTS = 5


def nlme_message_code(message: String) -> Int:
    """The code of a covariance step's message (core/schema/nlme.json covariance_message_ text_codes); -1: a text the
    schema does not list (the member refuses to export it in words, never another text)."""
    if message.byte_length() == 0:
        return 0
    if message == "S MATRIX ALGORITHMICALLY SINGULAR. COVARIANCE STEP ABORTED":
        return 1
    if message == "R MATRIX NOT FINITE AT A PERTURBED ESTIMATE. COVARIANCE STEP ABORTED":
        return 2
    if message == "R MATRIX ALGORITHMICALLY NON-POSITIVE-SEMIDEFINITE. COVARIANCE STEP ABORTED":
        return 3
    if message == "FISHER INFORMATION MATRIX (STOCHASTIC APPROXIMATION) NOT POSITIVE DEFINITE. COVARIANCE STEP ABORTED":
        return 4
    return -1


# ---------------------------------------------------------------- the settings from the NEW words


def nlme_words_check(words: List[Float64]) raises:
    """The constructor values' verdict: a packed refusal raised in the door's words (its `_parse`, before anything of
    the call). Words that were never packed by the schema (a state made from raw NEW words) are refused."""
    if len(words) < NW_WORDS:
        raise Error("ValueError: mojolearn core: a NonlinearMixedEffects member takes " + String(NW_WORDS)
                    + " NEW words or more (nlme/settings_words.mojo), got " + String(len(words)))
    if words[NW_STATUS] < 0.0:
        raise Error(nlme_words_text(words, 0))
    if words[NW_STATUS] != 1.0:
        raise Error("ValueError: mojolearn core: NonlinearMixedEffects' NEW words carry no admitted constructor values "
                    "(make it by name: mojolearn_estimator_new_named)")


def _list(words: List[Float64], at: Int, count: Int, kept: Int) -> List[Float64]:
    """`count` values from word `at`, the ones past `kept` (never stored: refused by their count first) 0."""
    var out = List[Float64](length=count, fill=0.0)
    for i in range(min(count, kept)):  # small-loop(a model-size vector)
        out[i] = words[at + i]
    return out^


def nlme_settings_of_words(words: List[Float64]) raises -> NlmeSettings:
    """`NlmeSettings` from the NEW words (`nlme_words_check` first). Once per public call (the door builds them per
    call in `_parse`)."""
    nlme_words_check(words)
    var st = NlmeSettings(Int(words[NW_MODEL]), Int(words[NW_METHOD]), Int(words[NW_ERROR]))
    st.theta = _list(words, NW_THETA, Int(words[NW_N_THETA]), 8)
    for i in range(MKMAX):  # small-loop(the parameter slots)
        st.eta_of[i] = Int(words[NW_ETA_OF + i])
        st.eta_kind[i] = Int(words[NW_ETA_KIND + i])
        st.theta_has_lo[i] = words[NW_THETA_BOUNDS + 4 * i] != 0.0
        st.theta_lo[i] = words[NW_THETA_BOUNDS + 4 * i + 1]
        st.theta_has_hi[i] = words[NW_THETA_BOUNDS + 4 * i + 2] != 0.0
        st.theta_hi[i] = words[NW_THETA_BOUNDS + 4 * i + 3]
        st.theta_fixed[i] = words[NW_THETA_FIXED + i] != 0.0
    st.q = Int(words[NW_Q])
    st.omega = _list(words, NW_OMEGA, Int(words[NW_N_OMEGA]), 25)
    st.omega_full = words[NW_OMEGA_FULL] != 0.0
    st.sigma = _list(words, NW_SIGMA, Int(words[NW_N_SIGMA]), 2)
    st.c = Int(words[NW_C])
    for e in range(MC):  # small-loop(the covariate effect slots)
        st.cov_param[e] = Int(words[NW_COV + 5 * e])
        st.cov_col[e] = Int(words[NW_COV + 5 * e + 1])
        st.cov_kind[e] = Int(words[NW_COV + 5 * e + 2])
        st.cov_ref[e] = words[NW_COV + 5 * e + 3]
        st.cov_init[e] = words[NW_COV + 5 * e + 4]
        st.cov_has_lo[e] = words[NW_COV_BOUNDS + 4 * e] != 0.0
        st.cov_lo[e] = words[NW_COV_BOUNDS + 4 * e + 1]
        st.cov_has_hi[e] = words[NW_COV_BOUNDS + 4 * e + 2] != 0.0
        st.cov_hi[e] = words[NW_COV_BOUNDS + 4 * e + 3]
        st.cov_fixed[e] = words[NW_COV_FIXED + e] != 0.0
    st.max_iter = Int(words[NW_MAX_ITER])
    st.tol = words[NW_TOL]
    st.max_inner = Int(words[NW_MAX_INNER])
    st.covariance = words[NW_COVARIANCE] != 0.0
    st.matrix = Int(words[NW_MATRIX])
    for a in range(MQ):  # small-loop(the eta slots)
        st.omega_fixed[a] = words[NW_OMEGA_FIXED + a] != 0.0
    st.omega_block_fixed = words[NW_OMEGA_BLOCK_FIXED] != 0.0
    st.sigma_fixed[0] = words[NW_SIGMA_FIXED] != 0.0
    st.sigma_fixed[1] = words[NW_SIGMA_FIXED + 1] != 0.0
    st.dose_alag = words[NW_DOSE_ALAG] != 0.0
    st.dose_f = words[NW_DOSE_F] != 0.0
    return st^


def nlme_is_saem(words: List[Float64]) -> Bool:
    return len(words) > NW_METHOD and Int(words[NW_METHOD]) == METHOD_SAEM


def nlme_saem_of_words(words: List[Float64]) raises -> SaemSettings:
    """`SaemSettings` (bindings/nlme_saem_unpack.mojo `saem_settings`, read after `nlme_request` as the door reads
    it); SAEM's packed refusal raised in its words."""
    if words[NW_SAEM_STATUS] < 0.0:
        raise Error(nlme_words_text(words, 1))
    var at = NW_SAEM
    var st = SaemSettings()
    st.n_burn = Int(words[at])
    st.n_exploratory = Int(words[at + 1])
    st.n_smoothing = Int(words[at + 2])
    st.exploratory_alpha = words[at + 3]
    st.smoothing_alpha = words[at + 4]
    st.n_annealing = Int(words[at + 5])
    st.annealing_factor = words[at + 6]
    st.n_chains = Int(words[at + 7])
    st.n1 = Int(words[at + 8])
    st.n2 = Int(words[at + 9])
    st.n3 = Int(words[at + 10])
    st.target_acceptance = words[at + 11]
    st.rw_step = words[at + 12]
    st.rw_init = words[at + 13]
    st.optimization_iter = Int(words[at + 14])
    st.optimization_tol = words[at + 15]
    st.n_fim_iter = Int(words[at + 16])
    st.n_is_samples = Int(words[at + 17])
    st.is_df = Int(words[at + 18])
    st.seed = UInt64(Int(words[at + 19])) | (UInt64(Int(words[at + 20])) << 32)
    return st^


# ---------------------------------------------------------------- the records


struct NlmeRecordTable(Movable):
    """The admitted float32 columns of the C form's record table (the door's `_Columns`): the ten items
    column-major (an absent one 0: the records read its default), COV row-major, kept alive while `input` is read."""
    var items: List[Float32]
    var cov: List[Float32]
    var input: NlmeRecordInput

    def __init__(out self, var items: List[Float32], var cov: List[Float32], var input: NlmeRecordInput):
        self.items = items^
        self.cov = cov^
        self.input = input^


def nlme_record_table(x_data: Int, rows: Int, cols: Int, x_stride: Int, x_offset: Int, dv_data: Int, dv_rows: Int,
                      with_dv: Bool, model: Int, ncov_needed: Int) raises -> NlmeRecordTable:
    """The door's `_admit_records` (bindings/nlme_native_door.mojo:506-547) over the C form: X `rows` x `cols`
    float32 (row i at (x_offset + i) * x_stride), 2 columns (ID, TIME) or NLME_TABLE_ITEMS + c (ID, TIME, AMT, EVID,
    MDV, RATE, CMT, SS, II, ADDL, then COV's c columns); DV `dv_rows` float32 at `dv_data` (fit). The refusals are the
    door's (DV's length, COV's width); X's width is the C form's own rule. One pass over the rows across the host's
    cores (the split is the one copy the C form costs: the door admitted each column where the caller held it)."""
    if cols != 2 and cols < NLME_TABLE_ITEMS:
        raise Error("ValueError: mojolearn core C API: NonlinearMixedEffects takes X as the records: 2 columns (ID, "
                    "TIME) or " + String(NLME_TABLE_ITEMS) + " and more (ID, TIME, AMT, EVID, MDV, RATE, CMT, SS, II, "
                    "ADDL, then COV's columns), got " + String(cols))
    var n = rows
    if with_dv:
        if dv_data == 0 or dv_rows == 0:
            raise Error("ValueError: DV is required to fit")
        if dv_rows != n:
            raise Error("ValueError: DV has " + String(dv_rows) + " values; ID has " + String(n))
    var ncov = cols - NLME_TABLE_ITEMS if cols >= NLME_TABLE_ITEMS else 0
    if ncov < ncov_needed:
        raise Error("ValueError: the covariate effects read COV column " + String(ncov_needed - 1) + " but COV has "
                    + String(ncov) + " column(s)")
    var width = min(cols, NLME_TABLE_ITEMS)
    var items = List[Float32](length=max(1, n * width), fill=Float32(0.0))
    var cov = List[Float32](length=max(1, n * ncov), fill=Float32(0.0))
    var ip = _F32P(unsafe_from_address=Int(items.unsafe_ptr()))
    var cp = _F32P(unsafe_from_address=Int(cov.unsafe_ptr()))
    var xp = _F32P(unsafe_from_address=x_data)
    var stride = x_stride if x_stride > 0 else cols
    var tasks = max(1, host_predict_task_count_work(n, n * cols))
    var chunk = (n + tasks - 1) // tasks

    def split(t: Int) {imm ip, imm cp, imm xp, imm chunk, imm n, imm width, imm ncov, imm stride, imm x_offset}:
        for i in range(t * chunk, min(n, t * chunk + chunk)):  # driver-loop: over one chunk's records (parallel chunks)
            var row = (x_offset + i) * stride
            for j in range(width):  # driver-loop: over the record's items (at most ten)
                ip[j * n + i] = xp[row + j]
            for c in range(ncov):  # driver-loop: over the record's covariates
                cp[i * ncov + c] = xp[row + NLME_TABLE_ITEMS + c]

    host_parallelize(split, tasks)
    var base = Int(items.unsafe_ptr())
    var col = List[Int](length=NLME_TABLE_ITEMS, fill=0)
    for j in range(width):  # small-loop(the items the table carries)
        col[j] = base + 4 * j * n
    var input = NlmeRecordInput(n, ncov, model, with_dv, col[0], col[1], dv_data if with_dv else 0, col[2], col[3],
                                col[4], col[5], col[6], col[7], col[8], col[9],
                                Int(cov.unsafe_ptr()) if ncov > 0 else 0)
    return NlmeRecordTable(items^, cov^, input^)


# ---------------------------------------------------------------- the fitted state (the door's PACK as typed blocks)


struct NlmeFitted(Movable):
    """Every fitted attribute of the door's PACK (`_nlme_pack_fit`, `saem_pack`) as typed host blocks, in the
    attributes' order of core/schema/nlme.json; `phi` the fitted outer parameters (the door's `_nlme_phi`)."""
    var f64: List[List[Float64]]   # theta_ .. ebv_shrinkage_vr_ (16), then covariance_lin_, se_lin_, history_ (3)
    var f32: List[List[Float32]]   # eta_, subject_ids_, pred_, ipred_, iwres_, cwres_, cond_mean_eta_, cond_var_eta_
    var rows64: List[Int]          # each f64 block's rows (its columns: len / rows)
    var rows32: List[Int]
    var scalars: List[Float64]     # the SCALARS block (core/schema/nlme.json "at" 0 .. 16)
    var message: List[Float64]     # covariance_message_'s code (one word)
    var phi: List[Float64]
    var saem: Bool

    def __init__(out self):
        self.f64 = List[List[Float64]]()
        self.f32 = List[List[Float32]]()
        self.rows64 = List[Int]()
        self.rows32 = List[Int]()
        self.scalars = List[Float64](length=17, fill=0.0)
        self.message = List[Float64](length=1, fill=0.0)
        self.phi = List[Float64]()
        self.saem = False


#: NlmeFitted.f64 indexes (the export blocks MEMBER_BLOCK_FAMILY + k of nlme/nlme_member.mojo)
comptime NLME_F64_BLOCKS = 16
comptime NLME_F64_SAEM_BLOCKS = 3
comptime NLME_F32_BLOCKS = 6
comptime NLME_F32_SAEM_BLOCKS = 2


def _slice(values: List[Float64], lo: Int, n: Int) -> List[Float64]:
    """The door's `_vec64`: values[lo .. lo + n)."""
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(an estimate vector, model size)
        out[i] = values[lo + i]
    return out^


def _scatter(dg: List[Float32], stride: Int, order: List[Int], word: Int) -> List[Float32]:
    """The door's `_scatter`: word `word` of every sorted record back in input order (nlme/pack_run.mojo, parallel)."""
    var n = len(order)
    var out = List[Float32](length=max(1, n), fill=Float32(0.0))
    nlme_scatter_word(Int(out.unsafe_ptr()), Int(dg.unsafe_ptr()), stride, Int(order.unsafe_ptr()), n, word)
    _ = len(dg)
    _ = len(order)
    if n == 0:
        out.resize(0, Float32(0.0))
    return out^


def _rows32(src: List[Float32], src_stride: Int, rows: Int, width: Int) -> List[Float32]:
    """The door's `_rows32`: the first `width` words (one when width is 0) of each `src_stride`-word row."""
    var w = max(width, 1)
    var out = List[Float32](length=max(1, rows * w), fill=Float32(0.0))
    nlme_rows_words(Int(out.unsafe_ptr()), Int(src.unsafe_ptr()), src_stride, rows, width)
    _ = len(src)
    if rows == 0:
        out.resize(0, Float32(0.0))
    return out^


def _saem_rows(src: List[Float32], rows: Int, width: Int) -> List[Float32]:
    """saem `_r32`: the first `width` words of each MQ-word row (nlme/pack_run.mojo `saem_rows_words`)."""
    var out = List[Float32](length=max(1, rows * width), fill=Float32(0.0))
    saem_rows_words(Int(out.unsafe_ptr()), Int(src.unsafe_ptr()), rows, width)
    _ = len(src)
    if rows * width == 0:
        out.resize(0, Float32(0.0))
    return out^


def _pack(res: NlmeFitResult, sh: NlmeShape, order: List[Int], sub_id: List[Float32], n_sub: Int,
          n_obs: Int) raises -> NlmeFitted:
    """The door's `_nlme_pack_fit` (bindings/nlme_native_door.mojo:679-738) into typed blocks, the same expressions."""
    var q = sh.q
    var out = NlmeFitted()
    var om = nlme_omega(sh, res.phi)
    var om_se = List[Float64](length=q * q, fill=0.0)
    if q > 0:
        nlme_omega_se_words(Int(om_se.unsafe_ptr()), sh, res.se)
    var off_sigma = sh.k + sh.c + sh.nom
    out.f64.append(_slice(res.rep, 0, sh.k))                   # theta_
    out.f64.append(_slice(res.se, 0, sh.k))                    # theta_se_
    out.f64.append(_slice(res.rep, sh.k, sh.c))                # covariate_theta_
    out.f64.append(_slice(res.se, sh.k, sh.c))                 # covariate_theta_se_
    out.f64.append(om^)                                        # omega_ (q x q)
    out.f64.append(om_se^)                                     # omega_se_ (q x q)
    out.f64.append(_slice(res.rep, off_sigma, sh.nsig))        # sigma_
    out.f64.append(_slice(res.se, off_sigma, sh.nsig))         # sigma_se_
    out.f64.append(_slice(res.cov_rep, 0, sh.p * sh.p))        # covariance_ (p x p)
    out.f64.append(_slice(res.corr, 0, sh.p * sh.p))           # correlation_ (p x p)
    out.f64.append(_slice(res.eig, 0, len(res.eig)))           # covariance_eigenvalues_
    out.f64.append(_slice(res.grad, 0, sh.p))                  # gradient_
    out.f64.append(_slice(res.eta_shrinkage, 0, q))            # eta_shrinkage_
    out.f64.append(_slice(res.eta_shrinkage_vr, 0, q))         # eta_shrinkage_vr_
    out.f64.append(_slice(res.ebv_shrinkage, 0, q))            # ebv_shrinkage_
    out.f64.append(_slice(res.ebv_shrinkage_vr, 0, q))         # ebv_shrinkage_vr_
    var r64: List[Int] = [1, 1, 1, 1, q, q, 1, 1, sh.p, sh.p, 1, 1, 1, 1, 1, 1]
    out.rows64 = r64^
    out.f32.append(_rows32(res.eta, MQ, n_sub, q))             # eta_ (n_sub x q)
    out.f32.append(_rows32(sub_id, 1, n_sub, 0))               # subject_ids_
    out.f32.append(_scatter(res.dg, DG_STRIDE, order, DG_PRED))
    out.f32.append(_scatter(res.dg, DG_STRIDE, order, DG_IPRED))
    out.f32.append(_scatter(res.dg, DG_STRIDE, order, DG_IWRES))
    out.f32.append(_scatter(res.dg, DG_STRIDE, order, DG_CWRES))
    var r32: List[Int] = [n_sub, 1, 1, 1, 1, 1]
    out.rows32 = r32^
    var p_est = sh.p if res.n_est < 0 else res.n_est
    var crit = nlme_fit_criteria(res.ofv, n_obs, p_est)
    out.scalars[0] = 1.0 if res.cov_ok else 0.0
    out.scalars[1] = res.cond
    out.scalars[2] = res.ofv
    out.scalars[3] = crit.loglik
    out.scalars[4] = crit.aic
    out.scalars[5] = crit.bic
    out.scalars[6] = Float64(res.n_iter)
    out.scalars[7] = Float64(res.n_eval)
    out.scalars[8] = 1.0 if res.status <= 1 else 0.0
    out.scalars[9] = Float64(n_sub)
    out.scalars[10] = Float64(n_obs)
    out.scalars[11] = res.eps_shrinkage
    out.scalars[12] = res.eps_shrinkage_vr
    out.message[0] = Float64(nlme_message_code(res.cov_message))
    out.phi = _slice(res.phi, 0, sh.p)
    return out^


def _pack_saem(mut out: NlmeFitted, res: SaemFitResult, sh: NlmeShape, n_sub: Int):
    """`saem_pack` (bindings/nlme_saem_unpack.mojo:134-144): SAEM's own blocks and scalars."""
    out.saem = True
    out.scalars[13] = res.loglik_is
    out.scalars[14] = res.loglik_lin
    out.scalars[15] = res.ofv_lin
    out.scalars[16] = 1.0 if res.cov_lin_ok else 0.0
    out.f64.append(_slice(res.cov_lin, 0, sh.p * sh.p))        # covariance_lin_ (p x p)
    out.f64.append(_slice(res.se_lin, 0, sh.p))                # se_lin_
    out.f64.append(_slice(res.history, 0, res.base.n_iter * sh.p))  # history_ (n_iter x p)
    out.rows64.append(sh.p)
    out.rows64.append(1)
    out.rows64.append(res.base.n_iter)
    out.f32.append(_saem_rows(res.cond_mean, n_sub, sh.q))     # cond_mean_eta_
    out.f32.append(_saem_rows(res.cond_var, n_sub, sh.q))      # cond_var_eta_
    out.rows32.append(n_sub)
    out.rows32.append(n_sub)


# ---------------------------------------------------------------- the runs


def nlme_request_of_words(words: List[Float64]) raises -> NlmeRequest:
    """The door's `_parse` tail: the constructor values' verdict (`nlme_words_check`), `NlmeSettings`, then
    nlme/settings.mojo `nlme_request` (its validation and layout). Once per public call, as the door's."""
    var st = nlme_settings_of_words(words)
    return nlme_request(st)


def nlme_fit_run[C: NlmeColumn](req: NlmeRequest, saem: Bool, sst: SaemSettings,
                                table: NlmeRecordTable) raises -> NlmeFitted:
    """FIT (the door's `_nlme_fit` / `_nlme_fit_saem` RUN and PACK) over the request the caller built once
    (`nlme_request_of_words`, then `nlme_saem_of_words` for SAEM: the door's order, before the records)."""
    var rec = nlme_records(table.input)
    var order = rec.order.copy()
    var sub_id = rec.sub_id.copy()
    var n_sub = rec.n_sub
    var n_obs = rec.n_obs
    if saem:
        var sres = C.fit_saem(rec^, req, sst)
        var out = _pack(sres.base, req.sh, order, sub_id, n_sub, n_obs)
        _pack_saem(out, sres, req.sh, n_sub)
        return out^
    var res = C.fit(rec^, req)
    return _pack(res, req.sh, order, sub_id, n_sub, n_obs)


def nlme_predict_run[C: NlmeColumn](var req: NlmeRequest, table: NlmeRecordTable, fitted: NlmeFitted,
                                    pred: Bool) raises -> List[Float32]:
    """PREDICT (the door's `_nlme_predict` RUN, :771-811) over the caller's request: the fitted phi, each subject's
    fitted etas by id (eta 0 for an id the fit did not see), the column's predict, PRED or IPRED in input order."""
    req.phi = fitted.phi.copy()
    var rec = nlme_records(table.input)
    ref fids = fitted.f32[1]
    ref feta = fitted.f32[0]
    req.eta = nlme_fitted_etas(Int(rec.sub_id.unsafe_ptr()), rec.n_sub, Int(fids.unsafe_ptr()), len(fids),
                               Int(feta.unsafe_ptr()), req.sh.q)
    req.pred_only = True
    var order = rec.order.copy()
    var dg = C.predict(rec^, req)
    return _scatter(dg, DG_STRIDE, order, DG_PRED if pred else DG_IPRED)


def nlme_simulate_run[C: NlmeColumn](var req: NlmeRequest, table: NlmeRecordTable, phi: List[Float64], seed: Int,
                                     n_rep: Int) raises -> List[Float32]:
    """SIMULATE (the door's `_nlme_simulate` RUN, :814-856) over the caller's request: the fitted phi when given
    (empty: the initial estimates), `seed`, `n_rep` replicates in one launch; replicate-major r x n in input order
    (one row per record when n_rep is 1, the door's single simulation)."""
    if len(phi) > 0:
        req.phi = phi.copy()
    req.seed = UInt64(seed)
    req.n_rep = n_rep
    if req.n_rep * table.input.n >= 2147483647:
        raise Error("ValueError: n_replicates times the records exceeds 2^31")
    var rec = nlme_records(table.input)
    var order = rec.order.copy()
    var sim = C.simulate(rec^, req)
    var n = len(order)
    var out = List[Float32](length=max(1, n_rep * n), fill=Float32(0.0))
    if n_rep == 1:
        nlme_scatter_word(Int(out.unsafe_ptr()), Int(sim.unsafe_ptr()), 1, Int(order.unsafe_ptr()), n, 0)
    else:
        nlme_scatter_replicates(Int(out.unsafe_ptr()), Int(sim.unsafe_ptr()), n_rep, Int(order.unsafe_ptr()), n)
    _ = len(sim)
    _ = len(order)
    return out^
