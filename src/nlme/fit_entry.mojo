# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  nlme_record_table(x, dv, ...)        the records as the door's admitted columns (`_admit_records`): X (ID, TIME)
                                       split into two float32 columns (ONE pass over the rows across the host's cores),
                                       DV (y), and the keyword arrays AMT .. ADDL, COV read in place in the method's
                                       option words (Python's keyword arrays; audit p3-n-nlme: was a wide X with
                                       default columns, a form Python does not have)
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

BITS: the same as the Python door on the same column (the same bodies, the same float32 columns: the door admits
every record column with admit_f32, so ID, TIME, DV, the doses and the covariates are float32 there too; the C path
rounds each value to float32 once, X by the core's cast and a keyword array by its matrix_words pack, the same
rounding; an absent keyword array is an absent column, address 0, exactly as the door passes None). Times are NOT read
in float64 "as given": the door and the kernels read float32 times, so a float64 reading would differ from Python's
bits (records whose float64 times differ but round to one float32 time are equal-time records on both paths). Subjects
are the independent units: the column runs them across the host's cores or on the device; the split of X and every
per-record output are parallel over row chunks.

Typed Mojo only; no Python, no allocation per record beyond the door's own arrays.
"""
from core.host_parallel import host_parallelize
from core.member_notices import member_notice_add
from core.member_notice_code_nlme_queue import MEMBER_NOTICE_NLME_QUEUE  # lane w802: a leaf
from core.host_predict_threads import host_predict_task_count_work
from core.admitted_f32_plan import admitted_empty_refuse
from core.cluster_member_words import member_words_f32_slots
from core.member_lent import member_given_slot  # lane w1198: a keyword array in a slot
from nlme.layout import MKMAX, MQ, MC, METHOD_SAEM, DG_STRIDE, DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES
# lane w1120c: the data run (`nlme_data_run`)
from core.nan_canon import nan_f32
from nlme.layout import COVMAT_DATA, DG_DATA_BASE, DG_DATA_DIFF
from nlme.records import NlmeRecordInput, NlmeRecords, nlme_records
from nlme.driver import NlmeShape, NlmeFitResult, nlme_decrement_bound, nlme_omega
from nlme.fit import NlmeColumn, NlmeRequest
from nlme.bounds import FREE_FIXED
from nlme.settings import NlmeSettings, nlme_request
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.pack_run import (
    nlme_scatter_word, nlme_rows_words, nlme_scatter_replicates, nlme_fitted_etas, nlme_omega_se_words,
    nlme_fit_criteria, saem_rows_words,
)
from nlme.settings_words import (
    nlme_words_text, NW_STATUS, NW_MODEL, NW_METHOD, NW_ERROR, NW_Q, NW_OMEGA_FULL, NW_N_THETA, NW_N_OMEGA,
    NW_N_SIGMA, NW_C, NW_MAX_ITER, NW_TOL, NW_MAX_INNER, NW_COVARIANCE, NW_MATRIX, NW_DOSE_ALAG, NW_DOSE_FRD,
    NW_DOSE_BIT_F, NW_DOSE_BIT_R, NW_DOSE_BIT_D, NW_OMEGA_BLOCK_FIXED, NW_NCOV_NEEDED, NW_SAEM_STATUS, NW_SAEM,
    NW_ETA_OF, NW_ETA_KIND, NW_THETA, NW_OMEGA,
    NW_SIGMA, NW_COV, NW_THETA_BOUNDS, NW_THETA_FIXED, NW_COV_BOUNDS, NW_COV_FIXED, NW_OMEGA_FIXED, NW_SIGMA_FIXED,
    NW_WORDS,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: X's columns on the C path: ID and TIME (Python's first two positional arrays; core/schema/nlme.json "source")
comptime NLME_TABLE_ITEMS = 2
#: the record items Python's fit / predict / simulate take as keyword arrays, in its signature's order: AMT, EVID, MDV,
#: RATE, CMT, SS, II, ADDL, then COV. On the C path each is the method keyword of that name, packed by the schema as
#: `matrix_words` (core/member_schema.mojo `_array_pack`): a header of three option words (given, rows, cols) at
#: first + 3 j, and the given arrays' float32 values two per word after the nine headers, in this order (an absent
#: array packs its header with given 0 and no values; one that lies in a slot of the device its slot's word, below 0, as
#: given, and no values: core/member_lent.mojo THE SLOT FORM). The method's first header word: fit 0, predict 1 (after kind),
#: simulate 2 (after seed, n_replicates).
comptime NLME_KEYWORD_ITEMS = 9
comptime NLME_FIT_FIRST = 0
comptime NLME_PREDICT_FIRST = 1
comptime NLME_SIMULATE_FIRST = 2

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
                    + " construction words or more, got " + String(len(words)))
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
    # lane w802: one word, the sum of 1 (F1), 2 (R1), 4 (D1)
    var frd = Int(words[NW_DOSE_FRD])
    st.dose_f = (frd & NW_DOSE_BIT_F) != 0
    st.dose_r = (frd & NW_DOSE_BIT_R) != 0
    st.dose_d = (frd & NW_DOSE_BIT_D) != 0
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
    """The admitted float32 columns of the C call (the door's `_Columns`): ID and TIME split out of X column-major
    (`items`, kept alive while `input` is read); AMT .. ADDL and COV are read IN PLACE in the method's option words
    (the call's own storage, alive for the call), as the door reads each admitted column where it is."""
    var items: List[Float32]
    var input: NlmeRecordInput
    var x_word: Int   # THE FOLD X WORD of a slot of the device that holds ID and TIME (negative; `items` is empty then)

    def __init__(out self, var items: List[Float32], var input: NlmeRecordInput, x_word: Int = 0):
        self.items = items^
        self.input = input^
        self.x_word = x_word


def _keyword_name(j: Int) -> String:
    if j == 0:
        return String("AMT")
    if j == 1:
        return String("EVID")
    if j == 2:
        return String("MDV")
    if j == 3:
        return String("RATE")
    if j == 4:
        return String("CMT")
    if j == 5:
        return String("SS")
    if j == 6:
        return String("II")
    if j == 7:
        return String("ADDL")
    return String("COV")


def _empty_refusal(name: String, shape: String) raises:
    """The product's one empty-input refusal (core/admitted_f32_plan.mojo `admitted_empty_refuse`, which the door's
    admit_f32 raises), as the ValueError the door raises it as."""
    try:
        admitted_empty_refuse(name, shape, False)
    except error:
        raise Error("ValueError: " + String(error))


def nlme_record_table(x_data: Int, rows: Int, cols: Int, x_stride: Int, x_offset: Int, dv_data: Int, dv_rows: Int,
                      with_dv: Bool, model: Int, ncov_needed: Int, params: Int, param_count: Int,
                      first: Int) raises -> NlmeRecordTable:
    """The door's `_admit_records` (bindings/nlme_native_door.mojo:506-547) over the C call, in its order: ID and TIME
    from X (`rows` x 2 float32, row i at (x_offset + i) * x_stride), DV `dv_rows` float32 at `dv_data` (fit), then
    the keyword arrays AMT .. ADDL and COV from the method's option words at `params` (`param_count` words; headers
    from word `first`, module note on NLME_KEYWORD_ITEMS). The refusals are the door's, in its order: a 1-D item's
    rank (admit_x's words), emptiness, its length against ID's; COV's rows; COV's width against the covariate effects.
    The split of ID and TIME is one parallel pass over the rows; nothing else is copied. A negative `x_data` is THE
    FOLD X WORD of a slot of the device: the same admission, and no split."""
    if cols != NLME_TABLE_ITEMS:
        raise Error("ValueError: mojolearn core C API: NonlinearMixedEffects takes X as the records' ID and TIME "
                    "columns (rows x 2; AMT, EVID, MDV, RATE, CMT, SS, II, ADDL and COV are keyword arrays, as "
                    "Python's fit, predict and simulate take them), got " + String(cols) + " columns")
    var n = rows
    if with_dv:
        if dv_data == 0 or dv_rows == 0:
            raise Error("ValueError: DV is required to fit")
        if dv_rows != n:
            raise Error("ValueError: DV has " + String(dv_rows) + " values; ID has " + String(n))
    # the keyword arrays, in the door's order, read in place
    var addr = List[Int](length=NLME_KEYWORD_ITEMS - 1, fill=0)
    var cov = 0
    var ncov = 0
    var o = _F64P(unsafe_from_address=params)
    var at = first + 3 * NLME_KEYWORD_ITEMS
    for j in range(NLME_KEYWORD_ITEMS):  # small-loop(the nine keyword arrays' headers, once per call)
        var h = first + 3 * j
        if params == 0 or param_count < h + 3 or o[unsafe_offset=h] == 0.0:
            continue
        var r = Int(o[unsafe_offset=h + 1])
        var c = Int(o[unsafe_offset=h + 2])
        var count = r * c
        # (lane w1198) an array a session lent beside an X in a slot: its header's given word names the slot of its float32
        # words (core/member_lent.mojo THE SLOT FORM), below 0, and no values follow the headers for it
        var there = member_given_slot(o[unsafe_offset=h])
        var slots = member_words_f32_slots(count) if there == 0 else 0
        if there != 0 and x_data >= 0:
            raise Error("mojolearn: internal error (please report it): NonlinearMixedEffects' keyword array "
                        + _keyword_name(j) + " lies on the device beside records in host memory")
        if at + slots > param_count:
            raise Error("mojolearn: internal error (please report it): NonlinearMixedEffects' option words end inside the keyword array "
                        + _keyword_name(j))
        var address = params + 8 * at if there == 0 else there
        at += slots
        var name = _keyword_name(j)
        if j < NLME_KEYWORD_ITEMS - 1:
            # the door's `_column`: admit_f32(value, 1, name) (rank 1: a matrix of more than one row is refused in
            # admit_x's words; a 1 x m matrix is the C form of a vector), then its length against ID's
            if r > 1:
                raise Error("ValueError: mojolearn: " + name + " must be 1-D, got 2-D shape (" + String(r) + ", "
                            + String(c) + ")")
            if count == 0:
                _empty_refusal(name, String("(0,)"))
            if count != n:
                raise Error("ValueError: " + name + " has " + String(count) + " values; ID has " + String(n))
            addr[j] = address
        else:
            # COV: admit_f32(value, -1) row-major; a vector is one covariate (`ncov = cols if ndim == 2 else 1`)
            if count == 0:
                _empty_refusal(name, String("(0,)") if r <= 1 else "(" + String(r) + ", " + String(c) + ")")
            ncov = 1 if (r == 1 and n != 1) else c
            if count != n * ncov:
                raise Error("ValueError: COV must have one row per record")
            cov = address
    if ncov < ncov_needed:
        raise Error("ValueError: the covariate effects read COV column " + String(ncov_needed - 1) + " but COV has "
                    + String(ncov) + " column(s)")
    if x_data < 0:
        # a call's X handed as a slot of the device (core/member_device_io.mojo `MemberHanded`): nothing of it is read here
        # (nlme/records_device.mojo reads it there), nor of a fit's DV, the word of its slot or its host address
        return NlmeRecordTable(List[Float32](), NlmeRecordInput(n, ncov, model, with_dv, 0, 0, dv_data if with_dv else 0,
                                                                addr[0], addr[1],
                                                                addr[2], addr[3], addr[4], addr[5], addr[6], addr[7],
                                                                cov), x_data)
    var items = List[Float32](length=max(1, n * NLME_TABLE_ITEMS), fill=Float32(0.0))
    var ip = _F32P(unsafe_from_address=Int(items.unsafe_ptr()))
    var xp = _F32P(unsafe_from_address=x_data)
    var stride = x_stride if x_stride > 0 else cols
    var tasks = max(1, host_predict_task_count_work(n, n * cols))
    var chunk = (n + tasks - 1) // tasks

    def split(t: Int) {imm ip, imm xp, imm chunk, imm n, imm stride, imm x_offset}:
        for i in range(t * chunk, min(n, t * chunk + chunk)):  # driver-loop: over one chunk's records (parallel chunks)
            var row = (x_offset + i) * stride
            ip[unsafe_offset=i] = xp[unsafe_offset=row]
            ip[unsafe_offset=n + i] = xp[unsafe_offset=row + 1]

    host_parallelize(split, tasks)
    var base = Int(items.unsafe_ptr())
    var input = NlmeRecordInput(n, ncov, model, with_dv, base, base + 4 * n, dv_data if with_dv else 0, addr[0],
                                addr[1], addr[2], addr[3], addr[4], addr[5], addr[6], addr[7], cov)
    return NlmeRecordTable(items^, input^)


# ---------------------------------------------------------------- the fitted state (the door's PACK as typed blocks)


struct NlmeFitted(Movable):
    """Every fitted attribute of the door's PACK (`_nlme_pack_fit`, `saem_pack`) as typed host blocks, in the
    attributes' order of core/schema/nlme.json; `phi` the fitted outer parameters (the door's `_nlme_phi`)."""
    var f64: List[List[Float64]]   # theta_ .. ebv_shrinkage_vr_ (16), then covariance_lin_, se_lin_, history_ (3)
    var f32: List[List[Float32]]   # eta_, subject_ids_, pred_, ipred_, iwres_, cwres_, cond_mean_eta_, cond_var_eta_
    var rows64: List[Int]          # each f64 block's rows (its columns: len / rows)
    var rows32: List[Int]
    var scalars: List[Float64]     # the SCALARS block (core/schema/nlme.json "at" 0 .. 16)
    var message: List[Float64]     # covariance_message_'s code (one word), then the fit's notice words (lane w802)
    var phi: List[Float64]
    var saem: Bool
    # lane lack-b3: the reported vector and its standard errors whole (THETA, covariate THETAs, OMEGA's parameters,
    # SIGMA), which a state made by from_nmtran turns into its NONMEM-order outputs (nlme/nmtran_fit_report.mojo);
    # p words each, once per fit (the door's PACK read the same `res.rep` / `res.se`)
    var rep: List[Float64]
    var se: List[Float64]
    # lane w1116c: NlmeFitResult's r_inv and r_jac (nlme/driver.mojo), copied once per fit
    var r_inv: List[Float64]
    var r_jac: List[Float64]
    # audit w1120d: the records the fit read, moved here from NlmeFitResult (empty after a SAEM fit, whose estimates the
    # data run does not serve)
    var records: NlmeRecords

    def __init__(out self):
        self.records = NlmeRecords()
        self.r_inv = List[Float64]()
        self.r_jac = List[Float64]()
        self.f64 = List[List[Float64]]()
        self.f32 = List[List[Float32]]()
        self.rows64 = List[Int]()
        self.rows32 = List[Int]()
        self.scalars = List[Float64](length=17, fill=0.0)
        self.message = List[Float64](length=1, fill=0.0)
        self.phi = List[Float64]()
        self.saem = False
        self.rep = List[Float64]()
        self.se = List[Float64]()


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
    """The door's `_scatter`: word `word` of every sorted record back in input order (nlme/pack_run.mojo, parallel). An
    empty `order`: the records of `dg` are in input order already (a fit over records built on the device)."""
    var n = len(order) if len(order) > 0 else len(dg) // stride
    var out = List[Float32](length=max(1, n), fill=Float32(0.0))
    nlme_scatter_word(Int(out.unsafe_ptr()), Int(dg.unsafe_ptr()), stride, Int(order.unsafe_ptr()) if len(order) > 0 else 0,
                      n, word)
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
    # lane w802: the fit's notice words after the message's code (core/member_notices.mojo: [code, a, b] each; the
    # member exports them by name, nlme/nlme_member.mojo). One at most: a point of the search at which a subject's
    # dosing queue overflowed, with the subject's ID (nlme/fit.mojo `nlme_fit_on`)
    if res.queue_id == res.queue_id:
        member_notice_add(out.message, MEMBER_NOTICE_NLME_QUEUE, res.queue_id)
    out.phi = _slice(res.phi, 0, sh.p)
    out.rep = res.rep.copy()
    out.se = res.se.copy()
    # lane w1116c: the covariance step's R^-1 and d reported / d phi as it left them (empty when it computed no R),
    # for the member's ofv_hessian_inverse_, made at its first read
    out.r_inv = res.r_inv.copy()
    out.r_jac = res.r_jac.copy()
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
    (`nlme_request_of_words`, then `nlme_saem_of_words` for SAEM: the door's order, before the records). ID and TIME in a
    slot of the device (`table.x_word`; lane w1180c): the column builds the records there."""
    if table.x_word < 0:
        if saem:
            var there = C.fit_saem_handed(table.input, table.x_word, req, sst)
            ref words = there.base.records  # (its counts and the subjects' IDs: no row)
            var made = _pack(there.base, req.sh, words.order, words.sub_id, words.n_sub, words.n_obs)
            _pack_saem(made, there, req.sh, words.n_sub)
            return made^
        return _fitted_of(C.fit_handed(table.input, table.x_word, req), req)
    var rec = nlme_records(table.input)
    if saem:
        var n_sub = rec.n_sub
        var n_obs = rec.n_obs
        var order = rec.order.copy()
        var sub_id = rec.sub_id.copy()
        var sres = C.fit_saem(rec^, req, sst)
        var out = _pack(sres.base, req.sh, order, sub_id, n_sub, n_obs)
        _pack_saem(out, sres, req.sh, n_sub)
        return out^
    return _fitted_of(C.fit(rec^, req), req)


def _fitted_of(var res: NlmeFitResult, req: NlmeRequest) raises -> NlmeFitted:
    """The PACK of a fit that is not SAEM's, whichever memory its records were built in."""
    if req.free.mapped:
        # a FIXED structural THETA reports its initial value exactly (theta_fixed: "keeps its initial value"); the
        # optimiser held log(v), whose exp rounds (lane SFIX-BIO: 20.0 came back 19.999999999999996,
        # smoke_p3nlme.h:283). Its standard error stays NaN (the covariance step left it out)
        for i in range(min(req.sh.k, len(req.free.given))):  # driver-loop: over the structural parameters
            if req.free.code[i] == FREE_FIXED and i < len(res.rep):
                res.rep[i] = req.free.given[i]
    # audit w1120d: the records come back from the column with the result, so the order and the IDs are read there (two
    # copies fewer than before) and the state keeps them for the data run by a move
    var out = _pack(res, req.sh, res.records.order, res.records.sub_id, res.records.n_sub, res.records.n_obs)
    swap(out.records, res.records)
    return out^


def nlme_predict_run[C: NlmeColumn](var req: NlmeRequest, table: NlmeRecordTable, fitted: NlmeFitted,
                                    pred: Bool, into: Int) raises -> List[Float32]:
    """PREDICT (the door's `_nlme_predict` RUN, :771-811) over the caller's request: the fitted phi, each subject's
    fitted etas by id (eta 0 for an id the fit did not see), the column's predict, PRED or IPRED in input order. For
    records in a slot, `into` negative leaves it in the slot it names (0: the list, always for host records)."""
    req.phi = fitted.phi.copy()
    req.pred_only = True
    var word = DG_PRED if pred else DG_IPRED
    if table.x_word < 0:
        # ID and TIME are a slot of the device (lane w839): the column builds the records there
        return C.predict_handed(table.input, table.x_word, req, fitted.f32[1], fitted.f32[0], word, into)
    var rec = nlme_records(table.input)
    req.eta = nlme_fitted_etas(rec.sub_id, rec.n_sub, fitted.f32[1], fitted.f32[0], req.sh.q)
    var order = rec.order.copy()
    var dg = C.predict(rec^, req)
    return _scatter(dg, DG_STRIDE, order, word)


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


# ---------------------------------------------------------------- the data run over the records the fit kept (lane w1120c)


struct NlmeDataMade(Movable):
    """The data run's answer in the fit's INPUT order of records: `gradient` (n) d OFV / d DV at the estimates;
    `mixed` (p x n) its derivative along each reported estimate, NaN in the row of an estimate the fit held; `grad` (p)
    d OFV / d phi at the estimates; `free` the estimates that have a row; `bound` the most the decrement of a fit that its
    stopping rule ended has (nlme/driver.mojo `nlme_decrement_bound`)."""
    var gradient: List[Float32]
    var mixed: List[Float32]
    var grad: List[Float64]
    var free: List[Int]
    var bound: Float64

    def __init__(out self):
        self.bound = Float64(0.0)
        self.gradient = List[Float32]()
        self.mixed = List[Float32]()
        self.grad = List[Float64]()
        self.free = List[Int]()


def nlme_data_run[C: NlmeColumn](var req: NlmeRequest, records: NlmeRecords, phi: List[Float64], ids: List[Float32],
                                 etas: List[Float32]) raises -> NlmeDataMade:
    """THE DATA RUN over the records a fit handed on (lane w1120c; nlme/driver.mojo `nlme_data_derivative`), on this
    library's column: the fit's own sorted records (one copy of them, so that a run that is refused leaves the state its
    records), the fitted estimates `phi`, each subject's fitted etas by id as the inner searches' start, and the column's
    fit operation asked for the data run by the request's matrix word (COVMAT_DATA; nlme/fit.mojo `nlme_fit_on`).
    The answers come back one word a SORTED record and are put in input order here, in parallel over chunks of records
    (nlme/pack_run.mojo `nlme_scatter_word`): the fit's own PACK. Once per fitted state, at the first read of an
    attribute it makes."""
    req.phi = phi.copy()
    req.eta = nlme_fitted_etas(records.sub_id, records.n_sub, ids, etas, req.sh.q)
    req.opts.matrix = COVMAT_DATA
    return _data_of(C.fit(records.copy(), req), req, records.order)


def nlme_data_run_handed[C: NlmeColumn](var req: NlmeRequest, table: NlmeRecordTable, phi: List[Float64],
                                        ids: List[Float32], etas: List[Float32]) raises -> NlmeDataMade:
    """`nlme_data_run` of a fit whose records lay on the device (lane w1180c): the column builds them there again from the
    state's own slots (`table`), the same words in the same order, so the subjects are `ids` themselves."""
    req.phi = phi.copy()
    req.eta = nlme_fitted_etas(ids, len(ids), ids, etas, req.sh.q)
    req.opts.matrix = COVMAT_DATA
    return _data_of(C.fit_handed(table.input, table.x_word, req), req, List[Int]())


def _data_of(var res: NlmeFitResult, req: NlmeRequest, order: List[Int]) raises -> NlmeDataMade:
    """The data run's answer in input order; an empty `order`: its records are in that order already (`_scatter`)."""
    var n = res.records.n_rec
    var p = req.sh.p
    var made = NlmeDataMade()
    made.bound = nlme_decrement_bound(req.opts.tol, res.ofv)
    made.gradient = _scatter(res.data_base, DG_STRIDE, order, DG_DATA_BASE)
    made.mixed = List[Float32](length=max(1, p * n), fill=nan_f32())
    var base = Int(made.mixed.unsafe_ptr())
    var order_at = Int(order.unsafe_ptr()) if len(order) > 0 else 0
    for a in range(len(res.data_idx)):  # driver-loop: over the free estimates (each row a parallel pass over the records)
        nlme_scatter_word(base + 4 * res.data_idx[a] * n, Int(res.data_rows[a].unsafe_ptr()), DG_STRIDE,
                          order_at, n, DG_DATA_DIFF)
    _ = len(order)
    _ = len(res.data_rows)
    _ = len(made.mixed)
    made.grad = res.grad.copy()
    made.free = res.data_idx.copy()
    return made^
