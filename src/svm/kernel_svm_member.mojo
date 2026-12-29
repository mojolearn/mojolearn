# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SVC and SVR as MEMBERS (core/member_abi.mojo, family
`MEMBER_FAMILY_KERNEL_SVM`), after core/linear_member.mojo.

One entry, `kernel_svm_member_v2`, published by each SVM image
(`kernel_svm_member_publish`: bindings/_mojolearn_svm.mojo and
bindings/_mojolearn_svm_host.mojo). It runs the family's existing typed RUN
(svm/svc_kernel_fit_run.mojo `svc_fit_run` / `svc_fit_finish_run`,
svm/svc_kernel_native_run.mojo `svc_query_run`, core/svr_native_api.mojo
`SvrNativeDriver`) over the entries of the `DeviceRoute` it is handed:
`entry` the image's shared SVC table (short-form solve, host-words query,
epilogues, row glue, Platt, scale_gamma's limbs, the one-vs-one layout),
`second` the SVC device table (a GPU image only: the device-X binary solve
and the device-resident query), `third` the SVR table (SVR; and on a GPU
route for SVC too: its LEASE_OPEN / LEASE_CLOSE hold the state's device
copies). No kernel is touched. (The `route.flags` bit 1 of the
-D MOJOLEARN_CLASSICAL_NATIVE_DISPATCH B arm was removed 2026-11-23.)

PREDICT ON A GPU ROUTE is the estimator's own door's route: the resident
entry (SVC_DEVICE_RESIDENT, SVR_NATIVE_RESIDENT) reads each
machine from slot (its index) of the state's lease, opened on the first
query and closed before a refit, an import or a free; X crosses from the
caller's view once per call and its finite and range words come back with
the decisions. A host route keeps the host-words query. No copy of X: fit
and predict borrow the caller's view.

KINDS: 0 SVC (a classifier: MEMBER_CAN_CLASSIFIER), 1 SVR; 2 NuSVC and
3 NuSVR (lane w732): kinds 0 and 1 with libsvm's nu dual, the same entries,
state and queries. Their word [8] is nu in (0, 1]; NuSVC's word [6] is 1
(its bounds are the sample weights alone) and it takes no class_weight tail.

MEMBER_OP_NEW parameters (17 Float64 words): [0] kind; [1] kernel code
(svm/operation_metadata.mojo codes; 'precomputed', code 4, since lane
mf-adm3: X is then the kernel matrix, rows x training rows, square at fit,
and a query's columns at each machine's supports are gathered first, as the
estimator's own doors do; 5 'tanimoto' and 6 'minmax' since lane M-SVM,
pass 3: X is fingerprint rows, packed bytes MEMBER_U8 or float32 MinMax
counts, whose Gram matrix the fit makes and solves as the precomputed rows;
NEW stores code 4 in the word and the metric in the slot, and the state
OWNS its fitted rows, one copy per fit or import, KSVM_KERNEL_*);
[2] degree; [3] coef0; [4] gamma kind (0 a value, 1 'auto', 2 'scale');
[5] gamma (kind 0); [6] C; [7] tol; [8] epsilon (SVR) or nu (kinds 2, 3); [9] max_iter;
[10] nochange_steps; [11] cache_size (MiB); [12] probability (0 / 1, SVC);
[13] decision_function_shape (0 'ovr', 1 'ovo'); [14] break_ties (0 / 1);
[15] random_state's low 32 bits, [16] its high 32 bits (0, 0 for None).
SVC's class_weight (lane mf-adm3) is a tail from word 17
(core/member_class_weight.mojo): 'balanced' or a dict's table; FIT hands
the solver's per-row bounds C * class_weight[y_i] * sample_weight_i the
float64 class weights of bindings/svc_kernel_params_unpack.mojo
`svm_weights_unpack` (`member_cw_table_f64`).

VIEWS: X dense row-major host float32. SVC: y = int32 class codes
0 .. classes-1 (`call.classes` at fit); predict writes int32 codes;
decision_function writes float32 (binary: 1 column; 'ovo': one per pair) or
float64 ('ovr': one per class); predict_proba float64 (rows x classes).
SVR: y float32, predict float32 (one column). Sample weights: host float64
or float32, one per row. Anything else is refused in words (a device-home
view, a row or column index, a nonzero `fit_output`). With an X in a device
slot, a computed kernel's fit reads its y (class codes, or targets) and its
sample weights in slots too, as float32 or int32 words, the nu problems'
start included (lane w1090f; MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT:
svm/svm_there_api.mojo). Score: SVC accuracy
(weighted by the sample weights given). SVR publishes no
score: the caller predicts and runs its own metric.

FITTED-STATE BLOCKS, in index order (count 9 + 3 x machines):
 0 `MEMBER_BLOCK_SCALARS` float64 [kind, classes, gamma, machines, total
   supports, features, label0, label1, probability];
 1 `MEMBER_BLOCK_INTERCEPT` float32 1 x machines (the public intercept_);
 2 FAMILY+0 support_ int32 1 x total; 3 FAMILY+1 support_vectors_ float32
   total x features; 4 FAMILY+2 dual_coef_ float32 (1 or classes-1) x total;
 5 FAMILY+3 n_support int32 1 x (classes, or 1); 6 FAMILY+4 n_iter int32
   1 x machines; 7 FAMILY+5 the machine table float64 machines x 4 [i, j,
   bias, supports]; 8 FAMILY+6 the sigmoid parameters float64 1 x 2 x pairs
   (A, B per pair; zero rows without probability);
 then per machine q: FAMILY+16+3q its duals float32 1 x s, FAMILY+17+3q its
   support rows float32 s x features, FAMILY+18+3q its support int32 1 x s.
An import needs blocks 0, 7, 8 (with probability) and each machine's three;
the rest default to the machines' own (binary and SVR) or stay empty.

BY NAME only (lane mf-rfe7; not in the index walk, so a PACK or an import
never sees it): `MEMBER_BLOCK_COEF` float32 machines x features, the public
coef_ of kernel='linear' (MEMBER_CAN_COEF is set for that kernel only): one
dual GEMV per machine, its duals times its support rows, the same table op
and sign word the estimator's own coef_ operation runs
(bindings/svc_kernel_native_door.mojo `_linear_coef`, svm/svc_kernel_native_run.mojo
`svc_coef_run`: sign 1 for a multiclass SVC's pair machines, else 0), so the
words are the door's on every column. Any other kernel refuses it in that
operation's words. RFE reads it (bindings/prep_select_run.mojo
`rfe_member_source`).

THE PUBLIC ADAPTER'S WORDS (lane typed-core-L2, wave 5b; family-local, default
off: no earlier caller sets them). The estimator's own public door
(providers/python/kernel_svm_member_public_door.mojo) runs SVC and SVR on
this member with the routes its old door ran (bindings/svc_kernel_*_unpack.mojo,
recoverable at the conversion commit's parent):
  * `call.flags` MEMBER_ENTRY_TESTS (every adapter call): the status words of
    an entry that tested X are refused in the door's words
    (core/admitted_refusals.mojo `admitted_finite_refuse`, a fold's
    `door_rows_refuse`); and X may be a DeviceRows fold of model selection's
    store (`x` device-home: the base store id, its rows and the features;
    `row_index` device-home: the int64 index store id and the fold's rows),
    which the device-X fit (binary SVC without probability, SVR; a computed
    kernel) and the resident query gather on the device: the door's
    `DoorRowsStore` route (base_id / base_rows / index_id of the requests),
    X uploaded once per search by model selection, as before.
  * FIT, with MEMBER_ENTRY_TESTS only, `call.block` bits:
    KSVM_FIT_LABEL_PAIR (SVC, two classes): `call.dst` is host float64 1 x 2,
    the label pair (p0, p1) of numeric classes: the binary solver reads
    Float32(p0) / Float32(p1) by code (the door's float32 y) and its label
    pair is checked against them; on that refusal the solver's pair is
    written back into `dst` (for more classes, a dense host float64 1 x 2
    `dst`, when given, receives the two class codes of the refused pair), so
    the adapter words it as the door did (the values' / classes' reprs);
    KSVM_FIT_FP_TANIMOTO / KSVM_FIT_FP_MINMAX (kernel word 'precomputed'):
    `x` is the fingerprint rows (MEMBER_U8 packed bytes, or float32 MinMax
    counts; `cols` the width), the n x n Gram matrix is made here by the
    x_neighbors family's own compiled kernel (neighbors/fp_run.mojo
    `fp_pairs_run` through the x_neighbors table in `route.fourth`), tested
    finite in the door's words and solved as the precomputed rows. The
    state BORROWS the fingerprint rows for every query (the caller keeps
    them alive for the state's life; the public adapter's held owner pins
    them) and makes each query's cross-kernel K(Q, X_fit) the same way
    (`fp_pairs_fitted_run`). An import names them by KSVM_BLOCK_FP_ROWS
    (borrowed, not copied). KSVM_FIT_FP_ADMITTED (with one of them): the
    caller already admitted the rows (`fp_admit_run`: the MinMax counts, at
    its old door's place, before the labels and the weights), so the Gram
    request is made with no second check.
  * Any query with MEMBER_ENTRY_TESTS: the call that opens the state's
    device lease writes `call.value` 1.0 (once per state), so the adapter
    makes the public arrays the lease mirrors read-only then, as the old
    door's lease did at its first query.
  * PREDICT / DECISION / PREDICT_PROBA: `call.block` <= KSVM_QUERY_WORDS
    carries the caller's per-call words (the door read them from the
    estimator per call), w = KSVM_QUERY_WORDS - block: KSVM_Q_OVO
    (decision_function_shape 'ovo'), KSVM_Q_TIES (break_ties), KSVM_Q_LOG
    (predict_log_proba: the epilogue's log mode). A block >= 0 (every
    earlier caller) reads the NEW words 13 / 14 as before. PREDICT also
    writes int64 codes into an int64 `dst` (the door's result array; the
    break_ties argmax is then the door's `argmax_rows_f64`).
  * PREDICT with MEMBER_FAMILY_QUERY, `call.block` KSVM_QUERY_COEF: coef_
    (kernel='linear') into the caller's host float32 machines x features
    `dst`, the GEMVs MEMBER_BLOCK_COEF runs (`_coef_into`).
  * PREDICT_PROBA with MEMBER_FAMILY_QUERY, `call.block` KSVM_QUERY_LOG_PROBA
    (lane M-SVM, pass 3; any caller, the C library's schema query 4):
    predict_log_proba, the epilogue's log mode into a float64 rows x classes
    `dst` (the public adapter's KSVM_Q_LOG word runs the same epilogue).

The fitted state is OWNED here, in a process-wide store of fixed chunks
(the linear member's store): the lock covers only mint, free and lookup.
Serial by nature here: the store's bookkeeping; the SVM RUN's pair and fold
loops are serial by nature (svm/svc_kernel_fit_run.mojo), and its launches
are parallel inside. The member's own row work (dtype casts, the
break_ties argmax, the accuracy count) runs in row tasks across the cores.
"""
from std.memory import unsafe_memcpy
from std.atomic import Atomic, Ordering
from core.admitted_cast_elements import admitted_cast_elements
from core.hotpath_impl import HP_F32, HP_F64, HP_I32, HP_I64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.seam_metrics import seam_score_accuracy  # the library's one accuracy body
from core.member_abi import (
    MEMBER_GIL_FREE,
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_COEF,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_COEF, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_U8, MEMBER_ENTRY_TESTS, MEMBER_FAMILY_QUERY, MEMBER_HOME_HOST, MEMBER_HOME_DEVICE,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_X_FP_WORDS  # w2-core-b: a tanimoto state takes fingerprint words by pointer
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT  # THE DEVICE HAND-OFF (lane w29-device-io)
from core.member_abi import MEMBER_DEVICE_DST_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.member_device_io import member_is_handoff, member_handoff_enter, member_handoff_finite
from core.member_abi import MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT  # a fit's y and sample weights in slots (lane w1090f)
from core.member_device_io import (
    MemberHandoff, member_handoff_input, member_handoff_new, member_handoff_weight_marks, member_word_view, member_x_word,
    member_y_floats, HANDED_W_NONFINITE, HANDED_W_NEGATIVE,
)
from svm.svm_there_api import SvmThere
from core.member_predict_dst import MemberLeft
from core.member_class_weight_there import member_class_counts_there, member_cw_table_there
from core.member_admit_words import member_value_error_finite
from core.admitted_refusals import admitted_finite_refuse, door_rows_refuse
from core.host_finite_scan import host_all_finite_f32_strided
from core.host_helpers_impl import argmax_rows_f64
from neighbors.neighbors_native_driver import XnDriver
from neighbors.fp_run import FpRows, fp_pairs_run, fp_pairs_fitted_run, fp_fitted_width_check
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX
from core.device_route import DEVICE_GPU
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_close,
    member_fold_take_into, member_fold_store_ready, member_fold_store, member_fold_take_view,
)
from core.member_families import MEMBER_FAMILY_KERNEL_SVM
from kernel_methods.kernel_family_admit import KERNEL_SVM_FP_ADMITTED
from core.member_class_weight import (
    MEMBER_CW_HEAD, MEMBER_CW_NONE, member_cw_mode, member_cw_table_f64, member_cw_given_f64,
)
from core.entry_table import EntryRef, entry_ref_unresolved
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from svm.svc_native_api import SvcDrivers
from svm.svr_native_api import SvrFitPlan, SvrFitRequest, SvrQueryRequest, SvrNativeDriver
from svm.operation_metadata import SvcOperationSettings
from svm.svc_kernel_fit_run import (
    SvcFitPlan, SvcFitResult, SvcPairFit, svc_fit_run, svc_fit_finish_run, svc_gamma_run, svc_bounds_run,
    SVC_FIT_PAIR_LABELS,
)
from svm.svc_kernel_native_run import (
    SvcMachine, SvcQueryPlan, svc_query_run, svc_gather_columns_run, SVC_EPILOGUE_NONE, SVC_KERNEL_PRECOMPUTED,
    SvcCoefRow, svc_coef_run,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _PARAMS = 17
comptime _KIND_SVC = 0
comptime _KIND_SVR = 1
# The nu problems (lane w732; svm/impl/nu_rule.mojo): SVC's and SVR's operations over the same solver, NEW word 8 the nu.
comptime _KIND_NU_SVC = 2
comptime _KIND_NU_SVR = 3
# The kernel word [1]'s linear code (bindings/mojolearn/_svm_impl.py `_KERNEL_LINEAR`, the family's kernel table).
comptime _KERNEL_LINEAR = 0
# `svc_pair_epilogue`'s per-row modes (svm/impl/svc_rows.mojo; the same
# words as bindings/svc_kernel_rows_unpack.mojo _EPI_*: plain words here so
# this RUN file imports no binding).
comptime _EPI_OVO = 0
comptime _EPI_OVR = 1
comptime _EPI_VOTES = 2
comptime _EPI_PROBA = 3
comptime _EPI_BINARY = 5
# The fixed blocks before the machines' own (docstring order).
comptime _FIXED_BLOCKS = 9
comptime _B_SUPPORT = MEMBER_BLOCK_FAMILY
comptime _B_VECTORS = MEMBER_BLOCK_FAMILY + 1
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 2
comptime _B_N_SUPPORT = MEMBER_BLOCK_FAMILY + 3
comptime _B_N_ITER = MEMBER_BLOCK_FAMILY + 4
comptime _B_MACHINES = MEMBER_BLOCK_FAMILY + 5
comptime _B_PROB = MEMBER_BLOCK_FAMILY + 6
comptime _B_MACHINE0 = MEMBER_BLOCK_FAMILY + 16
comptime _SCALARS = 9
# `svc_pair_epilogue`'s log-probability mode (bindings/svc_kernel_rows_unpack.mojo _EPI_LOG_PROBA).
comptime _EPI_LOG_PROBA = 4
# THE PUBLIC ADAPTER'S WORDS (module docstring; family-local, lane typed-core-L2 wave 5b).
comptime KSVM_FIT_LABEL_PAIR = 1
comptime KSVM_FIT_FP_TANIMOTO = 2
comptime KSVM_FIT_FP_MINMAX = 4
comptime KSVM_FIT_FP_ADMITTED = 8
comptime KSVM_QUERY_WORDS = -1
comptime KSVM_Q_OVO = 1
comptime KSVM_Q_TIES = 2
comptime KSVM_Q_LOG = 4
comptime KSVM_QUERY_COEF = 1
comptime KSVM_BLOCK_FP_ROWS = MEMBER_BLOCK_FAMILY + 7
#: w520-s2 (scikit-learn's shape_fit_ and SVC's class_weight_; by name only, export and import, never in the index walk):
#: int64 1 x 2 [n_samples, n_features] of the fit's X, and float64 1 x classes, the weight of each class the solves
#: read (1.0 each without class_weight). Kept at every fit (`_keep_fit_words`); a model file carries them as optional
#: members (svm/archive_member_svm.mojo), so a loaded state answers them too. 8 and 9: below the machines' 16.
comptime KSVM_BLOCK_SHAPE_FIT = MEMBER_BLOCK_FAMILY + 8
comptime KSVM_BLOCK_CLASS_WEIGHT = MEMBER_BLOCK_FAMILY + 9
#: lane w530-t11 (task T11; scikit-learn's fit_status_; by name only, export only, never in the index walk): int64
#: 1 x 1, 1 when max_iter is a cap (> 0) and some machine's solve ran to it (its n_iter_ word reached max_iter: the
#: solver stopped at the cap, scikit-learn's "Solver terminated early"), else 0. Made at the export from the n_iter_
#: words and the max_iter parameter word, which a fit and a model file both hold: nothing is added to the fit.
comptime KSVM_BLOCK_FIT_STATUS = MEMBER_BLOCK_FAMILY + 10
# PREDICT_PROBA with MEMBER_FAMILY_QUERY, `call.block` KSVM_QUERY_LOG_PROBA (lane M-SVM, pass 3): predict_log_proba
# for a caller that names a method by its schema query (the C library, core/schema/kernel_svm.json query 4): the
# epilogue's log mode, decision_function_shape and break_ties from the NEW words (neither changes a probability).
# The same number as KSVM_Q_LOG, the bit the public adapter's per-call words carry for the same method.
comptime KSVM_QUERY_LOG_PROBA = 4
# NEW word 1's fingerprint kernel codes (lane M-SVM, pass 3: the C library's spelling of kernel='tanimoto' /
# 'minmax', core/schema/kernel_svm.json). NEW stores the precomputed code in word 1 (the solver reads the Gram
# matrix as a precomputed kernel, as the Python door's state does) and the metric word in the slot's `fp_kernel`.
comptime KSVM_KERNEL_TANIMOTO = 5
comptime KSVM_KERNEL_MINMAX = 6


def _f32(values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) else 0


def _i32(values: List[Int32]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) else 0


def _f64(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) else 0


def _round_f32(value: Float64) -> Float64:
    return Float64(Float32(value))


struct KernelSvmMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var classes: Int
    var features: Int
    var gamma: Float64
    var label0: Float64
    var label1: Float64
    var probability: Bool
    # One fitted machine per class pair (SVC one-vs-one), else one.
    var machines: List[SvcPairFit]
    # The public layout (support_, support_vectors_, dual_coef_, n_support_,
    # intercept_, n_iter_) and the sigmoid parameters, A and B per pair.
    var support: List[Int32]
    var vectors: List[Float32]
    var dual: List[Float32]
    var n_support: List[Int32]
    var intercept: List[Float32]
    var n_iter: List[Int32]
    var prob: List[Float64]
    var scalars: List[Float64]
    var table: List[Float64]
    # MEMBER_BLOCK_COEF's words (lane mf-rfe7): kernel='linear' coef_, machines x features, made per export.
    var coef: List[Float32]
    # The device-resident copies of the machines (the estimator's own lease,
    # svm/svm_resident_state.mojo): opened on the first GPU query, closed
    # through `lease_entry` (the SVR table's LEASE_CLOSE) before a refit, an
    # import or a free. 0: none held.
    var lease: Int
    var lease_entry: EntryRef
    # A fingerprint-kernel state (KSVM_FIT_FP_*): the BORROWED fitted rows
    # (address; the caller keeps them alive), their width, count and metric
    # word (-1: not a fingerprint state).
    var fp_rows: Int
    var fp_width: Int
    var fp_n: Int
    var fp_metric: Int
    # THE FINGERPRINT KERNEL WORD (lane M-SVM, pass 3): a state made with NEW word 1 = KSVM_KERNEL_TANIMOTO /
    # KSVM_KERNEL_MINMAX (the C library's spelling of kernel='tanimoto' / 'minmax', core/schema/kernel_svm.json)
    # holds its metric word here (-1: none; a parameter, so `clear` keeps it) and OWNS its fitted rows: `fp_owned`
    # is their copy, made once per fit or import, and `fp_rows` points at it. A state made with the precomputed
    # code and the caller's KSVM_FIT_FP_* bits (the Python door) borrows them, as before.
    var fp_kernel: Int
    var fp_owned: List[UInt8]
    # support_vectors_ of a fingerprint state (`_fp_support_rows`): the fitted rows at support_, float32, made per
    # export of that block (as MEMBER_BLOCK_COEF's words).
    var fp_sv: List[Float32]
    # w520-s2: shape_fit_ ([n_samples, n_features]; empty: not known) and SVC's class_weight_ (KSVM_BLOCK_SHAPE_FIT /
    # KSVM_BLOCK_CLASS_WEIGHT), kept at every fit and import
    var fit_shape: List[Int64]
    var class_weight: List[Float64]
    # lane w530-t11: fit_status_'s word (KSVM_BLOCK_FIT_STATUS), made per export of that block
    var status: List[Int64]

    def __init__(out self):
        self.params = List[Float64]()
        self.fitted = False
        self.classes = 0
        self.features = 0
        self.gamma = 1.0
        self.label0 = 0.0
        self.label1 = 1.0
        self.probability = False
        self.machines = List[SvcPairFit]()
        self.support = List[Int32]()
        self.vectors = List[Float32]()
        self.dual = List[Float32]()
        self.n_support = List[Int32]()
        self.intercept = List[Float32]()
        self.n_iter = List[Int32]()
        self.prob = List[Float64]()
        self.scalars = List[Float64]()
        self.table = List[Float64]()
        self.coef = List[Float32]()
        self.lease = 0
        self.lease_entry = entry_ref_unresolved()
        self.fp_rows = 0
        self.fp_width = 0
        self.fp_n = 0
        self.fp_metric = -1
        self.fp_kernel = -1
        self.fp_owned = List[UInt8]()
        self.fp_sv = List[Float32]()
        self.fit_shape = List[Int64]()
        self.class_weight = List[Float64]()
        self.status = List[Int64](length=1, fill=0)

    def clear(mut self):
        self.fitted = False
        self.classes = 0
        self.features = 0
        self.machines = List[SvcPairFit]()
        self.support = List[Int32]()
        self.vectors = List[Float32]()
        self.dual = List[Float32]()
        self.n_support = List[Int32]()
        self.intercept = List[Float32]()
        self.n_iter = List[Int32]()
        self.prob = List[Float64]()
        self.scalars = List[Float64]()
        self.table = List[Float64]()
        self.coef = List[Float32]()
        self.fp_rows = 0
        self.fp_width = 0
        self.fp_n = 0
        self.fp_metric = -1
        self.fp_owned = List[UInt8]()
        self.fp_sv = List[Float32]()
        self.fit_shape = List[Int64]()
        self.class_weight = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# KernelSvmMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state comes back from `release`, its lease closed and lists freed after the unlock,
# `_release_slot`). V5: the store became MemberStoreTable[KernelSvmMemberSlot] (generation / live moved from the slot
# to the store's cell); name and version moved together.
# V3 (lane typed-core-L2 wave 5b): KernelSvmMemberSlot gained the fp_* words. The slots live in a List, so
# size_of[Store] does not move: the name and version are bumped together (core/shared_slot.mojo THE RULE).
# V4 (lane M-SVM, pass 3): the slot gained fp_kernel, fp_owned and fp_sv; name and version bumped together again.
# V6 (w520-s2): the slot gained fit_shape and class_weight (shape_fit_, class_weight_).
# V7 (lane w530-t11): the slot gained status (fit_status_'s word).
comptime _STORE = MemberStore[KernelSvmMemberSlot, "MojolearnKernelSvmMemberStoreV7", 7, "kernel SVM", _CHUNK, _INDEX_SPAN]


def _mint(var params: List[Float64], fp_kernel: Int) raises -> Int:
    """A new state holding the parameter words and the fingerprint kernel word (built here, outside the store's lock;
    a default state is clear, with no lease)."""
    var state = KernelSvmMemberSlot()
    state.params = params^
    state.fp_kernel = fp_kernel
    return _STORE.mint(state^)


def _release_slot(handle: Int) raises:
    """FREE: the state comes back from the store (`release`) and its device lease is closed after the store's unlock,
    with its lists (as the old `_lookup(handle, True)` closed it after its unlock)."""
    var gone = _STORE.release(handle)
    if gone.lease != 0:
        _close_lease(gone.lease_entry, gone.lease)


def _close_lease(entry: EntryRef, lease: Int):
    """Free a lease's device copies. Never raises (FREE never raises)."""
    try:
        SvrNativeDriver(entry.call).lease_close(lease)
    except:
        pass


def _drop_lease(slot: MutPointer[KernelSvmMemberSlot, MutUntrackedOrigin]):
    """Before the fitted machines change (fit, import): their device copies go."""
    if slot[].lease != 0:
        var lease = slot[].lease
        slot[].lease = 0
        _close_lease(slot[].lease_entry, lease)


comptime _Slot = MutPointer[KernelSvmMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _svc(slot: _Slot) -> Bool:
    return _classifies(slot[].params[0])


def _nu(slot: _Slot) -> Bool:
    return slot[].params[0] >= Float64(_KIND_NU_SVC)


def _classifies(kind: Float64) -> Bool:
    """The classifier kinds: SVC and NuSVC (NEW word 0)."""
    return kind == Float64(_KIND_SVC) or kind == Float64(_KIND_NU_SVC)


def _kind_name(kind: Float64) -> String:
    if kind == Float64(_KIND_NU_SVC):
        return String("NuSVC")
    if kind == Float64(_KIND_NU_SVR):
        return String("NuSVR")
    return String("SVC") if kind == Float64(_KIND_SVC) else String("SVR")


def _name(slot: _Slot) -> String:
    return _kind_name(slot[].params[0])


def _settings(slot: _Slot, features: Int, gamma: Float64) -> SvcOperationSettings:
    # Read in place (w7 round 1 cost audit): every query builds its settings here, and a copy of the
    # 17 parameter words was one heap List per query that nothing writes.
    ref p = slot[].params
    return SvcOperationSettings(Int(p[1]), Int(p[2]), Int(p[9]), Int(p[10]), features, gamma, p[6], p[7], p[3], p[11],
                                p[8] if _nu(slot) else 0.0)


def _drivers(call: _Call) -> SvcDrivers:
    var route = call[].route
    return SvcDrivers(route.entry.call, route.second.call if route.has_second else route.entry.call, route.has_second)


def _lease(slot: _Slot, call: _Call) raises -> Int:
    """The state's device lease (a GPU route only), opened once per fitted
    state through the SVR table's LEASE_OPEN, as the estimator's own door
    opens one per fitted model. 0 (no SVR table on the route): the resident
    entry uploads the machines for this call only (same launches, same bits).
    THE LEASE ONCE (w7 round 3 safety, lane R3-SVM): a query runs with the
    GIL released, so two first GPU queries on one state may both find no
    lease. Each opens one; the compare-and-swap publishes the first, and the
    other closes its own and uses the published one (before: both wrote the
    word, the earlier lease was never closed). After the first query: one
    acquire load, no lock."""
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].lease)))
    var current = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if current != 0 or not call[].route.has_third:
        return current
    var opened = SvrNativeDriver(call[].route.third.call).lease_open()
    if opened == 0:
        return 0
    var expected = Int64(0)
    if not Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.ACQUIRE](
            word, expected, Int64(opened)):
        _close_lease(call[].route.third, opened)
        return Int(expected)
    # Read only by the drop and the release, which no query overlaps (the caller's keeper).
    slot[].lease_entry = call[].route.third
    if (call[].flags & MEMBER_ENTRY_TESTS) != 0:
        # THE PUBLIC ADAPTER'S WORDS: this call opened the state's lease (once per state), so the adapter
        # makes the mirrored public arrays read-only now, as the old door's lease did at its first query.
        call[].value = 1.0
    return opened


from core.member_refusals import member_whole_views as _whole, member_score_weights
from core.seam_metrics import seam_score_accuracy_weighted  # lane w1047: score(sample_weight=)
from core.member_abi import MEMBER_CAN_WEIGHTED_SCORE


def _dense(view: MemberMatrix, dtype: Int, what: String, estimator: String) raises:
    if not view.dense_host(dtype):
        var word = String("float32") if dtype == MEMBER_F32 else (String("float64") if dtype == MEMBER_F64 else String("int32"))
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host " + word + " view")


def _cast(source: Int, source_code: Int, dst: Int, dst_code: Int, count: Int) raises:
    """An exact element conversion in row tasks (core/admitted_cast_elements.mojo)."""
    if count > 0 and admitted_cast_elements(source, source_code, dst, dst_code, count) != 0:
        raise Error("ValueError: a member view holds a value its element type cannot convert")


def _weights(call: _Call, rows: Int, estimator: String, mut held: List[Float64]) raises -> Int:
    """The float64 sample weights the bounds read (0: none)."""
    if call[].weights.rows == 0:
        return 0
    if call[].weights.rows != rows or call[].weights.cols != 1:
        raise Error("ValueError: sample_weight and X have different numbers of rows")
    if call[].weights.dense_host(MEMBER_F64):
        return call[].weights.data
    _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
    held = List[Float64](length=rows, fill=0.0)
    _cast(call[].weights.data, HP_F32, Int(held.unsafe_ptr()), HP_F64, rows)
    return Int(held.unsafe_ptr())


@always_inline
def _there(call: _Call) -> Bool:
    """Whether this fit was handed its y or its sample weights in a device slot (lane w1090f; `member_handoff_enter` made
    such a view the slot's negative word; a host address is not negative, and no weights are 0): ONE compare a fit, all
    that a fit on host words pays. `_fit_svc` and `_fit_svr` are then the bodies with THERE, compiled apart."""
    return (call[].y.data | call[].weights.data) < 0


def _kept_there(var slot: MemberHandoff, mut slots: List[MemberLeft]) -> Int:
    """The word of `slot`, which `slots` owns until the fit returned."""
    var word = member_x_word(slot.view())
    slots.append(MemberLeft(slot^))
    return word


def _y_there(call: _Call, rows: Int, mut slots: List[MemberLeft]) raises -> Int:
    """The word of the slot of a fit's y (`_there`): its own, or of a host y beside weights in one, put there once."""
    if call[].y.data < 0:
        return call[].y.data
    return _kept_there(member_handoff_input(call[].route, call[].y.data, rows, 1), slots)


def _weights_there(call: _Call, rows: Int, estimator: String, mut held: List[Float64]) raises -> Int:
    """`_weights` of such a fit: a slot's word (its float32 words are widened by the bounds' launch), host float64 words,
    or 0."""
    if call[].weights.data >= 0:
        return _weights(call, rows, estimator, held)
    if call[].weights.rows != rows or call[].weights.cols != 1:
        raise Error("ValueError: sample_weight and X have different numbers of rows")
    return call[].weights.data


def _bounds_there(call: _Call, drivers: SvcDrivers, rows: Int, sample_weights: Int, codes: Int, class_weights: Int,
                  classes: Int, c: Float64, mut slots: List[MemberLeft]) raises -> Int:
    """The fit's per-row bounds C * class_weight[y_i] * sample_weight_i in a slot (lane w1090f; `svc_bounds_run`'s
    kernel), tested there as the solver tests host ones (svm/impl/svm_parameter.mojo `check_c_rows`): three flag words come
    home. Its word; 0 when no factor is given."""
    if sample_weights == 0 and class_weights == 0:
        return 0
    var word = _kept_there(member_handoff_new(call[].route, rows, 1), slots)
    SvmThere(drivers.device).bounds(sample_weights, codes, class_weights, rows, classes, c, word)
    var marks = member_handoff_weight_marks(call[].route, member_word_view(word, rows, 1))
    if (marks & (HANDED_W_NONFINITE | HANDED_W_NEGATIVE)) != 0:
        raise Error("svm: a per-row bound C * sample_weight is not finite or is below 0; it must be finite and >= 0")
    return word


def _codes_there(call: _Call, codes: MemberMatrix, classes: Int) raises:
    """Class codes in a slot (lane w1090f): every class has a row, counted there, before a solver takes the pair 0.0 / 1.0
    without reading it. The solver's own refusal, in its words (svm/impl/svc_impl.mojo `_svc_label_model`)."""
    var counts = member_class_counts_there(call[].route, codes, classes)
    for k in range(classes):  # small-loop(the classes: one count each, once a fit)
        if counts[k] == 0:
            raise Error("Only binary classification is implemented at the moment (got 1 classes)")


def _flagged(first: Float64, second: Float64, estimator: String) raises:
    # The device entry's finite and range words of X (admit_x's wording).
    if Int(first) != 0 or Int(second) != 0:
        raise Error("ValueError: Input X contains NaN or infinity (" + estimator + ").")


@fieldwise_init
struct _Rows(ImplicitlyCopyable, Movable):
    """Where an operation's X is: the host float32 words at `x` (`rows` x
    `cols`), or a DeviceRows fold (`index_id` >= 0; `x` 0): model
    selection's base store `base_id` (`base_rows` rows) and the fold's int64
    row-number store `index_id` (`rows` of them), gathered by the device
    entry. `door`: the caller set MEMBER_ENTRY_TESTS (its door's words)."""
    var x: Int
    var rows: Int
    var cols: Int
    var base_id: Int
    var base_rows: Int
    var index_id: Int
    var door: Bool

    def fold(self) -> Bool:
        return self.index_id >= 0


def _rows_of(call: _Call, estimator: String) raises -> _Rows:
    """The X of `call`: a given DeviceRows fold (MEMBER_ENTRY_TESTS with a
    device-home `x` and `row_index`), else the whole host view (no row or
    column index). Element types are the caller's to check."""
    var door = (call[].flags & MEMBER_ENTRY_TESTS) != 0
    if door and call[].x.home == MEMBER_HOME_DEVICE:
        var index = call[].row_index
        if index.home != MEMBER_HOME_DEVICE or index.rows <= 0 or call[].column_index.rows > 0:
            raise Error("TypeError: a " + estimator + " member reads a DeviceRows fold as a device-home base store "
                        + "and a device-home row index")
        return _Rows(0, index.rows, call[].x.cols, call[].x.data, call[].x.rows, index.data, True)
    _whole(call, estimator)
    return _Rows(call[].x.data, call[].x.rows, call[].x.cols, -1, 0, -1, door)


def _refuse_status(first: Int, second: Int, src: _Rows, estimator: String) raises:
    """The finite and range words of an entry that tested X. The public
    adapter (`src.door`): its door's words (bindings/svc_kernel_rows_unpack.mojo
    `_svm_fit_refuse` / `_svm_query_refuse`: a fold's `door_rows_refuse`,
    host words' `admitted_finite_refuse`, which reads the finite word only);
    every other caller: `_flagged`'s, as before."""
    if not src.door:
        _flagged(Float64(first), Float64(second), estimator)
        return
    if src.fold():
        door_rows_refuse(first, second, estimator, src.base_rows)
    else:
        admitted_finite_refuse(first, estimator)


def _finite_or_refuse(address: Int, rows: Int, cols: Int, estimator: String) raises:
    """The door's admission test of a computed fingerprint kernel matrix
    (the Gram matrix: bindings/svc_kernel_rows_unpack.mojo `_svm_x_scan`; a
    query's cross-kernel: `_svm_query`'s admission), one parallel host pass,
    in its words."""
    if rows > 0 and cols > 0 and not host_all_finite_f32_strided(address, 4 * cols, 4, rows, cols):
        admitted_finite_refuse(1, estimator)


def _fp_metric_of(words: Int) -> Int:
    """The fingerprint metric word of a FIT's KSVM_FIT_FP_* bits, -1 for none."""
    if (words & KSVM_FIT_FP_TANIMOTO) != 0:
        return FP_TANIMOTO
    if (words & KSVM_FIT_FP_MINMAX) != 0:
        return FP_MINMAX
    return -1


def _fp_view(view: MemberMatrix, metric: Int, estimator: String) raises:
    """Fingerprint rows: dense host bytes (Tanimoto) or float32 counts (MinMax)."""
    if not view.dense_host(MEMBER_F32 if metric == FP_MINMAX else MEMBER_U8):
        if metric == FP_MINMAX:
            raise Error("TypeError: a fingerprint-kernel " + estimator + " member reads its rows as a dense host "
                        + "float32 count view")
        # lane nf-pa: the Tanimoto rows' form in the words the function surface gives (x_neighbors/graph_fn_entry.mojo
        # :528): what to pass, not only what was refused (box run 0083, parity_a tail4 row 24)
        raise Error("TypeError: a fingerprint-kernel " + estimator + " member reads its rows as bit-packed "
                    + "fingerprints, a dense host byte view (numpy.packbits(bits, axis=1) gives uint8 rows)")


def _fp_row_bytes(slot: _Slot) -> Int:
    """The bytes of one fitted fingerprint row: packed bytes (Tanimoto) or float32 counts (MinMax)."""
    return slot[].fp_width * 4 if slot[].fp_metric == FP_MINMAX else slot[].fp_width


def _fp_own(slot: _Slot):
    """THE OWNED FINGERPRINT ROWS (lane M-SVM): a state made with a fingerprint kernel code copies the fitted rows
    `fp_rows` points at (the caller's, or an import's) into `fp_owned`, once per fit or import, and reads its own
    from then on (the C library's lifetime rule: no caller buffer is read after the call). One memcpy of n rows;
    nothing per query. A state whose rows already are its own is left as it is."""
    var count = slot[].fp_n * _fp_row_bytes(slot)
    if slot[].fp_rows == 0 or (slot[].fp_rows == Int(slot[].fp_owned.unsafe_ptr()) and len(slot[].fp_owned) == count):
        return
    var owned = List[UInt8](length=max(count, 1), fill=UInt8(0))
    if count > 0:
        unsafe_memcpy(dest=owned.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=slot[].fp_rows),
                      count=count)
    slot[].fp_owned = owned^
    slot[].fp_rows = Int(slot[].fp_owned.unsafe_ptr())


def _fp_support_rows(slot: _Slot, single: Bool, total: Int) raises -> MemberMatrix:
    """support_vectors_ of a fingerprint state (lane M-SVM; the Python door's `_svm_fp_support_vectors`): the fitted
    fingerprint rows at support_ (its int32 indices into the training rows), as scikit-learn's built-in kernels
    give X's rows. Float32 words: MinMax rows are the fitted float32 counts; a Tanimoto row's packed bytes are
    written as their values 0 .. 255 (the numbers of the Python door's '<u1' array; the C attribute is float32).
    Made per export of this block into the slot (as MEMBER_BLOCK_COEF's words), the rows in row tasks across the
    cores; valid until the next export, fit, import or free."""
    var width = slot[].fp_width
    var index = _i32(slot[].machines[0].support) if single else _i32(slot[].support)
    var held = len(slot[].machines[0].support) if single else len(slot[].support)
    if slot[].fp_rows == 0 or (total > 0 and held != total):
        raise Error("AttributeError: mojolearn " + _name(slot) + ": this fingerprint-kernel state does not hold the "
                    + "fitted rows and support indices that support_vectors_ is read from")
    slot[].fp_sv = List[Float32](length=max(total * width, 1), fill=Float32(0))
    var minmax = slot[].fp_metric == FP_MINMAX
    var n = slot[].fp_n
    var rows_at = slot[].fp_rows
    var dst = _f32(slot[].fp_sv)
    var tasks = max(host_predict_task_count_work(total, total * width), 1)
    var chunk = host_predict_chunk(total, tasks)
    # one word per row task (its own slot: no shared write), as `_score`'s counts
    var bad = List[Int](length=tasks, fill=0)
    var bad_at = Int(bad.unsafe_ptr())

    def _rows(t: Int) {imm index, imm rows_at, imm dst, imm width, imm minmax, imm n, imm total, imm chunk, imm bad_at}:
        var lo = t * chunk
        var hi = min(total, lo + chunk)
        var at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=index)
        var target = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for r in range(lo, hi):
            var row = Int(at[unsafe_offset=r])
            if row < 0 or row >= n:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at).unsafe_store(t, 1)
                continue
            if minmax:
                unsafe_memcpy(dest=target.unsafe_offset(r * width),
                              src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=rows_at + 4 * row * width),
                              count=width)
            else:
                var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=rows_at + row * width)
                for j in range(width):
                    target.unsafe_store(r * width + j, Float32(bytes[unsafe_offset=j]))

    if total > 0:
        host_parallelize(_rows, tasks)
    for t in range(tasks):  # driver-loop: over the row tasks' words (at most one per core)
        if bad[t] != 0:
            raise Error("RuntimeError: mojolearn " + _name(slot) + ": a support index is outside the fitted "
                        + "fingerprint rows")
    _ = bad^  # written through `bad_at` by the row tasks above
    return MemberMatrix(_f32(slot[].fp_sv), total, width)


def _xn(call: _Call, estimator: String) raises -> XnDriver:
    """The x_neighbors family's table (the fingerprint kernels' own entry), in the route's fourth slot."""
    if not call[].route.has_fourth:
        raise Error("ImportError: mojolearn: a fingerprint-kernel " + estimator + " member needs the x_neighbors "
                    + "table in its route's fourth slot")
    return XnDriver(call[].route.fourth.call)


def _argmax_rows_wide(scores: Int, rows: Int, cols: Int, dst: Int):
    """break_ties into an int64 `dst`: the door's own argmax (its PACK's base
    helper, core/host_helpers_impl.mojo `argmax_rows_f64`: the first maximum,
    a NaN never taken), called on row chunks across the cores (each row is
    independent: the same words as one serial call)."""
    var tasks = max(host_predict_task_count_work(rows, rows * cols), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {imm scores, imm dst, imm rows, imm cols, imm chunk}:
        var lo = t * chunk
        var hi = min(rows, lo + chunk)
        if hi > lo:
            argmax_rows_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scores + 8 * lo * cols),
                            hi - lo, cols, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst + 8 * lo))

    if rows > 0:
        host_parallelize(_rows, tasks)


def _label_pair_rows(codes: Int, rows: Int, p0: Float64, p1: Float64, dst: Int) raises:
    """KSVM_FIT_LABEL_PAIR: the binary solver's float32 label of every row,
    Float32(p0) for code 0 and Float32(p1) for code 1 (the door's float32 y
    of numeric classes: each row's value IS its class's value), in row tasks
    across the cores: one pass, as the codes' cast it replaces."""
    var tasks = max(host_predict_task_count_work(rows, rows), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var low = Float32(p0)
    var high = Float32(p1)
    var source = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
    var target = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)

    def _rows(t: Int) {imm source, imm target, imm rows, imm chunk, imm low, imm high}:
        var lo = t * chunk
        var hi = min(rows, lo + chunk)
        for r in range(lo, hi):
            target.unsafe_store(r, high if source[unsafe_offset=r] != 0 else low)

    if rows > 0:
        host_parallelize(_rows, tasks)


def _fit_svc[THERE: Bool](slot: _Slot, call: _Call, src: _Rows, words: Int, fp: Bool) raises:
    """`src` the X the solves read (the Gram matrix of a fingerprint fit,
    `fp`); `words` the caller's FIT bits (module docstring).
    `THERE` (`_there`; lane w1090f; MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT,
    with an X in a slot): the codes and the weights are read where they lie,
    and what is made from them (the solver's float32 labels, the per-row
    bounds, each pair's and each Platt fold's rows, a nu problem's start)
    stays there, in `slots` and the run's own, until the fit returned."""
    var rows = src.rows
    var cols = src.cols
    var classes = call[].classes
    var estimator = _name(slot)
    _dense(call[].y, MEMBER_I32, "y (the class codes)", estimator)
    if call[].y.rows != rows or call[].y.cols != 1:
        raise Error("ValueError: X and y have different numbers of rows")
    if classes < 2:
        raise Error("ValueError: mojolearn " + estimator + ": y has " + String(classes) + " class; at least two are needed")
    var drivers = _drivers(call)
    var p = slot[].params.copy()
    var probability = p[12] != 0.0
    var gamma_kind = Int(p[4])
    var precomputed = Int(p[1]) == SVC_KERNEL_PRECOMPUTED
    if precomputed and cols != rows:
        raise Error("mojolearn " + estimator + ": kernel='precomputed' needs the square n x n "
                    + "kernel matrix as X, got " + String(rows) + " x " + String(cols))
    var slots = List[MemberLeft]()
    var codes = call[].y.data
    var held = List[Float64]()
    var sample_weights = 0
    comptime if THERE:
        if precomputed or src.x >= 0:
            raise Error("TypeError: a " + estimator + " member reads y or sample_weight in a device slot beside an X in "
                        + "one, under a computed kernel")
        codes = _y_there(call, rows, slots)
        _codes_there(call, MemberMatrix(codes, rows, 1, MEMBER_I32), classes)
        sample_weights = _weights_there(call, rows, estimator, held)
    else:
        sample_weights = _weights(call, rows, estimator, held)
    # class_weight (lane mf-adm3): the door's float64 class weights, from
    # this fit's own codes ('balanced') or the table read at UNPACK.
    var class_table = List[Float64]()
    # MEMBER_CW_GIVEN (lane core-owed-c; reader shared by lane core-owed-d): a DICT class_weight on the C path. The
    # core matched the dict's keys to THIS fit's classes (core/member_host_door.mojo `_class_weight_given`) and lends
    # the k float64 weights in `call.y_given` (core/member_class_weight.mojo `member_cw_given_f64`: float64 in place,
    # float32 widened exactly); they reach the same per-row bounds C * class_weight[y_i] * w_i as 'balanced' and the
    # tail's dict. Once per fit, k words; one flag test otherwise.
    var class_weights = member_cw_given_f64(call[].flags, call[].y_given, classes, "SVC", class_table)
    if class_weights == 0 and member_cw_mode(p, _PARAMS) != MEMBER_CW_NONE:
        comptime if THERE:
            class_table = member_cw_table_there(call[].route, p, _PARAMS, MemberMatrix(codes, rows, 1, MEMBER_I32), rows,
                classes, "mojolearn SVC: class_weight names a label which is not in y's classes")
        else:
            class_table = member_cw_table_f64(p, _PARAMS, call[].y.data, MEMBER_I32, rows, classes,
                "mojolearn SVC: class_weight names a label which is not in y's classes")
        class_weights = Int(class_table.unsafe_ptr())
    # The solver's float32 labels of a binary machine: the codes 0.0 / 1.0
    # (the estimator's own non-numeric label route; codes keep the sorted
    # class order, so the solver's +1 is class 1 either way); with the
    # caller's KSVM_FIT_LABEL_PAIR, its numeric classes' values (p0, p1) by
    # code, the door's float32 y (bindings/svc_kernel_fit_unpack.mojo
    # `svc_labels_unpack`).
    var paired = classes == 2 and (words & KSVM_FIT_LABEL_PAIR) != 0
    var p0 = 0.0
    var p1 = 1.0
    var labels = List[Float32](length=rows if classes == 2 and not THERE else 0, fill=Float32(0))
    var labels_at = _f32(labels)
    comptime if THERE:
        if paired:
            raise Error("TypeError: a binary SVC member reads its label pair with host class codes")
        if classes == 2:
            labels_at = _kept_there(member_y_floats(call[].route, MemberMatrix(codes, rows, 1, MEMBER_I32)), slots)
    else:
        if paired:
            _dense(call[].dst, MEMBER_F64, "the label pair", "SVC")
            if call[].dst.rows * call[].dst.cols != 2:
                raise Error("ValueError: a binary SVC member's label pair is two float64 words")
            var pair = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)
            p0 = pair[unsafe_offset=0]
            p1 = pair[unsafe_offset=1]
            _label_pair_rows(call[].y.data, rows, p0, p1, _f32(labels))
        elif classes == 2:
            _cast(call[].y.data, HP_I32, _f32(labels), HP_F32, rows)
    # The device-X route: one binary machine on a computed kernel (a
    # precomputed X is gathered by rows and columns on the host: the door's rule).
    var device_x = drivers.has_device and classes == 2 and not probability and not precomputed
    if src.fold() and not device_x:
        raise Error("TypeError: an " + estimator + " member reads a DeviceRows fold only on its device-X fit (two classes, "
                    + "probability=False, a computed kernel, a GPU route); the caller gathers host rows for any other")
    var plan = SvcFitPlan(_settings(slot, cols, 1.0))
    if device_x:
        if gamma_kind == 1:
            plan.gamma = 1.0 / Float64(cols)
        elif gamma_kind == 2:
            plan.gamma = 1.0
            plan.scale_gamma = True
        else:
            plan.gamma = p[5]
    else:
        if gamma_kind == 2 and rows * cols == 0:
            raise Error("ValueError: gamma='scale' needs at least one cell of X")
        plan.gamma_kind = gamma_kind
        plan.gamma = p[5]
    plan.x = src.x
    if plan.x < 0:
        # THE FOLD X WORD (lane vdf-scope-linear3): the pairs, the Platt folds
        # and support_vectors_ take their rows of the fold slot on the device
        # (svm/svc_kernel_fit_run.mojo `_take_word`, `_support_from_pairs`).
        plan.fold_store = member_fold_store(call)
    if src.fold():
        # The caller's DeviceRows fold (MEMBER_ENTRY_TESTS): the device-X entry
        # gathers it out of model selection's store (the door's DoorRowsStore).
        plan.base_id = src.base_id
        plan.base_rows = src.base_rows
        plan.index_id = src.index_id
    plan.rows = rows
    plan.cols = cols
    plan.cells = rows * cols
    plan.device_form = device_x
    plan.classes = classes
    plan.labels = labels_at
    plan.codes = codes
    plan.weighted = sample_weights != 0 or class_weights != 0
    plan.sample_weights = sample_weights
    plan.class_weights = class_weights
    plan.probability = probability
    plan.seed = (UInt64(Int(p[16])) << UInt64(32)) | UInt64(Int(p[15]))
    comptime if THERE:
        plan.bounds = _bounds_there(call, drivers, rows, sample_weights, codes, class_weights, classes, p[6], slots)
    var result = SvcFitResult()
    svc_fit_run[THERE](drivers, plan, result)
    if classes > 2:
        if result.status == SVC_FIT_PAIR_LABELS:
            if src.door and call[].dst.rows * call[].dst.cols == 2 and call[].dst.dense_host(MEMBER_F64):
                # THE PUBLIC ADAPTER'S WORDS: the two class codes, which it words by the classes' reprs.
                var codes = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)
                codes[unsafe_offset=0] = Float64(result.bad_i)
                codes[unsafe_offset=1] = Float64(result.bad_j)
            raise Error("RuntimeError: mojolearn " + estimator + ": the solver's label pair for class codes (" + String(result.bad_i)
                + ", " + String(result.bad_j) + ") is not (0.0, 1.0); the class mapping cannot be trusted")
    else:
        if device_x:
            _refuse_status(Int(result.solved.info[5]), Int(result.solved.info[6]), src, estimator)
        var label0 = _round_f32(result.solved.info[3])
        var label1 = _round_f32(result.solved.info[4])
        if paired:
            # THE LABEL PAIR IS CHECKED, NOT ASSUMED: the door's words
            # (bindings/svc_kernel_fit_unpack.mojo `svc_fit_refused`).
            if label0 != _round_f32(p0) or label1 != _round_f32(p1):
                # The solver's pair into the caller's pair words: the public adapter words it by Python's reprs.
                var solved = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)
                solved[unsafe_offset=0] = label0
                solved[unsafe_offset=1] = label1
                raise Error("RuntimeError: mojolearn " + estimator + ": the solver's label pair (" + String(label0) + ", "
                    + String(label1) + ") does not match the host's sorted unique (" + String(p0) + ", " + String(p1)
                    + "); the class mapping cannot be trusted")
        elif label0 != 0.0 or label1 != 1.0:
            raise Error("RuntimeError: mojolearn " + estimator + ": the solver's label pair is not the codes (0, 1); "
                + "the class mapping cannot be trusted")
    slot[].clear()
    var total = result.total if classes > 2 else result.supports
    # A fingerprint fit keeps no Gram rows as support_vectors_ (its public
    # support_vectors_ are the fingerprint rows, the door's `svm_fp_publish`):
    # no gather and no copy, as the door's PACK (`svc_fit_vectors`).
    slot[].vectors = List[Float32](length=0 if fp else total * cols, fill=Float32(0))
    svc_fit_finish_run[THERE](drivers, plan, 0 if fp else _f32(slot[].vectors), result)
    slot[].classes = classes
    slot[].features = cols
    slot[].gamma = result.gamma
    slot[].probability = probability
    if probability:
        var pairs = classes * (classes - 1) // 2
        slot[].prob = List[Float64](length=2 * pairs, fill=0.0)
        for q in range(pairs):  # driver-loop: over the class pairs (their sigmoid parameters)
            slot[].prob[2 * q] = result.prob_a[q]
            slot[].prob[2 * q + 1] = result.prob_b[q]
    if classes > 2:
        # The pair machines move out of the result element by element (no
        # buffer copy and no partial move of the result).
        var popped = List[SvcPairFit](capacity=len(result.pairs))
        while len(result.pairs) > 0:  # driver-loop: over the class pairs (moved, not copied)
            popped.append(result.pairs.pop())
        while len(popped) > 0:  # driver-loop: over the class pairs (back in pair order)
            slot[].machines.append(popped.pop())
        slot[].support = List[Int32](length=total, fill=Int32(0))
        if total > 0:
            unsafe_memcpy(dest=slot[].support.unsafe_ptr(), src=result.support.unsafe_ptr(), count=total)
        slot[].dual = List[Float32](length=(classes - 1) * total, fill=Float32(0))
        if total > 0:
            unsafe_memcpy(dest=slot[].dual.unsafe_ptr(), src=result.dual_all.unsafe_ptr(), count=(classes - 1) * total)
        slot[].n_support = result.n_support.copy()
        var pairs = classes * (classes - 1) // 2
        slot[].intercept = List[Float32](length=pairs, fill=Float32(0))
        slot[].n_iter = List[Int32](length=pairs, fill=Int32(0))
        for q in range(pairs):  # driver-loop: over the class pairs (their public intercept and iterations)
            slot[].intercept[q] = result.intercept[q]
            slot[].n_iter[q] = result.n_iter[q]
        slot[].label0 = 0.0
        slot[].label1 = 1.0
    else:
        var n_sv = result.supports
        var dual = List[Float32](length=n_sv, fill=Float32(0))
        var support = List[Int32](length=n_sv, fill=Int32(0))
        if n_sv > 0:
            unsafe_memcpy(dest=dual.unsafe_ptr(), src=result.solved.dual.unsafe_ptr(), count=n_sv)
            unsafe_memcpy(dest=support.unsafe_ptr(), src=result.solved.support.unsafe_ptr(), count=n_sv)
            if not fp:
                unsafe_memcpy(dest=slot[].vectors.unsafe_ptr(), src=result.solved.vectors.unsafe_ptr(),
                              count=n_sv * cols)
        var bias = _round_f32(result.solved.info[0])
        # ONE copy of the support rows (lane fx-audit 31): the machine owns
        # them; the public blocks of a one-machine state are its views.
        var vectors = List[Float32]()
        swap(vectors, slot[].vectors)
        slot[].machines.append(SvcPairFit(0, 1, n_sv, cols, dual^, vectors^, support^, bias,
            Int(result.solved.info[2])))
        slot[].label0 = _round_f32(result.solved.info[3])
        slot[].label1 = _round_f32(result.solved.info[4])
        _binary_layout(slot)
    _keep_fit_words(slot, rows, class_weights, classes)
    slot[].fitted = True
    _ = slots^  # what the solves read on the device
    _ = labels^
    _ = held^
    _ = class_table^  # the class weights the solves read


def _keep_fit_words(slot: _Slot, rows: Int, weights: Int, classes: Int):
    """w520-s2: shape_fit_ [rows, features] of this fit's X and SVC's class_weight_ (each class's weight the solves
    read: the `classes` float64 words at `weights`, or 1.0 each when the fit had none; SVR keeps none). Once per fit,
    a few words."""
    slot[].fit_shape = List[Int64](length=2, fill=Int64(0))
    slot[].fit_shape[0] = Int64(rows)
    slot[].fit_shape[1] = Int64(slot[].features)
    slot[].class_weight = List[Float64](length=classes, fill=1.0)
    if weights != 0:
        var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=weights)
        for c in range(classes):  # small-loop(the fit's classes)
            slot[].class_weight[c] = given[unsafe_offset=c]


def _binary_layout(slot: _Slot):
    """The public layout of one machine (binary SVC, SVR). Its support,
    support rows and duals are NOT copied (lane fx-audit 31: they were kept
    twice): `_block_view` exports the machine's own arrays as support_,
    support_vectors_ and dual_coef_; only the small per-machine words are
    written here."""
    slot[].n_support = List[Int32](length=1, fill=Int32(slot[].machines[0].supports))
    slot[].intercept = List[Float32](length=1, fill=Float32(slot[].machines[0].bias))
    slot[].n_iter = List[Int32](length=1, fill=Int32(slot[].machines[0].n_iter))


def _fit_svr[THERE: Bool](slot: _Slot, call: _Call, src: _Rows, fp: Bool) raises:
    """`src` the X the solve reads (the Gram matrix of a fingerprint fit, `fp`). `THERE`: as `_fit_svc`'s."""
    var rows = src.rows
    var cols = src.cols
    var estimator = _name(slot)
    _dense(call[].y, MEMBER_F32, "y", estimator)
    if call[].y.rows != rows or call[].y.cols != 1:
        raise Error("ValueError: X and y have different numbers of rows")
    var drivers = _drivers(call)
    var route = call[].route
    if not route.has_third:
        raise Error("ImportError: mojolearn: the SVR member needs the SVR table on its route")
    var p = slot[].params.copy()
    var gamma_kind = Int(p[4])
    var precomputed = Int(p[1]) == SVC_KERNEL_PRECOMPUTED
    var slots = List[MemberLeft]()
    var targets = call[].y.data
    var held = List[Float64]()
    var sample_weights = 0
    comptime if THERE:
        if precomputed or src.x >= 0:
            raise Error("TypeError: a " + estimator + " member reads y or sample_weight in a device slot beside an X in "
                        + "one, under a computed kernel")
        targets = _y_there(call, rows, slots)
        if not member_handoff_finite(call[].route, member_word_view(targets, rows, 1)):
            raise Error(member_value_error_finite(estimator, "y"))  # (the entry tests host targets)
        sample_weights = _weights_there(call, rows, estimator, held)
    else:
        sample_weights = _weights(call, rows, estimator, held)
    if precomputed and cols != rows:
        raise Error("mojolearn " + estimator + ": kernel='precomputed' needs the square n x n "
                    + "kernel matrix as X, got " + String(rows) + " x " + String(cols))
    var device_x = drivers.has_device and not precomputed
    if src.fold() and not device_x:
        raise Error("TypeError: an " + estimator + " member reads a DeviceRows fold only on its device-X fit (a computed kernel, "
                    + "a GPU route); the caller gathers host rows for any other")
    var gamma = p[5]
    var scale_gamma = False
    if device_x:
        if gamma_kind == 1:
            gamma = 1.0 / Float64(cols)
        elif gamma_kind == 2:
            gamma = 1.0
            scale_gamma = True
    elif gamma_kind == 2 and rows * cols == 0:
        raise Error("ValueError: gamma='scale' needs at least one cell of X")
    var bounds = List[Float32](length=rows if not THERE and sample_weights != 0 else 0, fill=Float32(0))
    var plan = SvrFitPlan(rows, cols)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    var device_form = device_x
    # The caller's DeviceRows fold (MEMBER_ENTRY_TESTS): the device-X entry gathers it (the door's DoorRowsStore).
    var request = SvrFitRequest(src.x, targets, Int(plan.dual.unsafe_ptr()),
        Int(plan.support.unsafe_ptr()), Int(plan.vectors.unsafe_ptr()), Int(plan.info.unsafe_ptr()), _f32(bounds),
        rows, cols, Int(p[1]), Int(p[9]), Int(p[10]), Int(p[2]), src.base_id, src.base_rows, src.index_id,
        device_form, scale_gamma, gamma, p[6], 0.0 if _nu(slot) else p[8], p[7], p[3], p[8] if _nu(slot) else 0.0)
    if not device_x:
        request.gamma = svc_gamma_run(drivers, gamma_kind, p[5], src.x, rows * cols, cols)
    var count = 0
    comptime if THERE:
        request.bounds = _bounds_there(call, drivers, rows, sample_weights, 0, 0, 0, p[6], slots)
        count = SvmThere(drivers.device).fit_svr(request)
    else:
        if sample_weights != 0:
            svc_bounds_run(drivers, rows, sample_weights, 0, 0, 0, p[6], _f32(bounds))
        count = SvrNativeDriver(route.third.call).fit(request)
    gamma = request.gamma
    if device_form:
        _refuse_status(Int(plan.info[3]), Int(plan.info[4]), src, estimator)
        gamma = plan.info[5]
    slot[].clear()
    var dual = List[Float32](length=count, fill=Float32(0))
    var support = List[Int32](length=count, fill=Int32(0))
    # A fingerprint fit keeps no Gram rows (the door's PACK made no copy of them: `svr_fit_pack`).
    var vectors = List[Float32](length=0 if fp else count * cols, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=dual.unsafe_ptr(), src=plan.dual.unsafe_ptr(), count=count)
        unsafe_memcpy(dest=support.unsafe_ptr(), src=plan.support.unsafe_ptr(), count=count)
        if not fp:
            unsafe_memcpy(dest=vectors.unsafe_ptr(), src=plan.vectors.unsafe_ptr(), count=count * cols)
    slot[].machines.append(SvcPairFit(0, 0, count, cols, dual^, vectors^, support^, _round_f32(plan.info[0]),
        Int(plan.info[2])))
    slot[].features = cols
    slot[].gamma = gamma
    _binary_layout(slot)
    _keep_fit_words(slot, rows, 0, 0)
    slot[].fitted = True
    _ = slots^  # what the solve read on the device
    _ = bounds^
    _ = held^


def _fit(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    var src = _rows_of(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    # The caller's FIT bits (module docstring), read only from the public
    # adapter (MEMBER_ENTRY_TESTS): an earlier caller's call.block is never one.
    var words = call[].block if src.door else 0
    var metric = _fp_metric_of(words)
    if metric < 0:
        # A state made with a fingerprint kernel code (NEW word 1, KSVM_KERNEL_*; lane M-SVM): its rows' admission
        # (the MinMax counts) is `fp_pairs_run`'s below, as the Python door's `fp_admit_run` makes it. -1 for every
        # other state: one compare per fit.
        metric = slot[].fp_kernel
    var gram = List[Float32]()
    if metric >= 0:
        # A fingerprint kernel (the door's bindings/svm_fp_kernel_door.mojo
        # `svm_fp_fit_x`): the n x n Gram matrix of the fitted rows by the
        # x_neighbors family's kernel, tested finite as the door's admission
        # tested it (`_svm_x_scan`), then solved as the precomputed rows.
        if src.fold() or Int(slot[].params[1]) != SVC_KERNEL_PRECOMPUTED:
            raise Error("TypeError: a fingerprint-kernel " + estimator + " member fits host rows under the "
                        + "precomputed kernel word")
        _fp_view(call[].x, metric, estimator)
        var n = src.rows
        gram = List[Float32](length=max(n * n, 1), fill=Float32(0))
        var rows = FpRows(src.x, src.x, n, n, src.cols, metric)
        # The C library's admission (core/kernel_family_admit.mojo `kernel_svm_fp_admit_fit`) checks a C fit's MinMax
        # counts where the Python door does, before the labels, and says so with the family-local KERNEL_SVM_FP_ADMITTED
        # (lane audit-p3-m-svm: the counts were checked after y's rows and codes on the C path); read only from a
        # caller that is not the public adapter, whose own bits say it.
        var admitted = (words & KSVM_FIT_FP_ADMITTED) != 0 or (
            not src.door and (call[].flags & KERNEL_SVM_FP_ADMITTED) != 0)
        if admitted:
            # The caller admitted the rows where its old door did (`fp_admit_run`: the MinMax counts, before its
            # labels and weights): the same "fp_pairs" request with no second check (`fp_pairs_fitted_run`
            # admits only query rows that are not the index rows, and here they are the same rows).
            fp_pairs_fitted_run(_xn(call, estimator), rows, _f32(gram), False, estimator)
        else:
            fp_pairs_run(_xn(call, estimator), rows, _f32(gram), False, estimator)
        _finite_or_refuse(_f32(gram), n, n, estimator)
        src = _Rows(_f32(gram), n, n, -1, 0, -1, src.door)
    elif not src.fold():
        _dense(call[].x, MEMBER_F32, "X", estimator)
    _drop_lease(slot)
    if _there(call):
        if _svc(slot):
            _fit_svc[True](slot, call, src, words, False)
        else:
            _fit_svr[True](slot, call, src, False)
        return
    if _svc(slot):
        _fit_svc[False](slot, call, src, words, metric >= 0)
    else:
        _fit_svr[False](slot, call, src, metric >= 0)
    if metric >= 0:
        # The fitted fingerprint rows, BORROWED for every query (module docstring); a state made with a fingerprint
        # kernel code OWNS them (`_fp_own`: one copy per fit, so the caller may free its rows when fit returns).
        slot[].fp_rows = call[].x.data
        slot[].fp_width = call[].x.cols
        slot[].fp_n = call[].x.rows
        slot[].fp_metric = metric
        if slot[].fp_kernel >= 0:
            _fp_own(slot)
    _ = gram^  # the Gram matrix the solves read


def _fitted(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, fit saw " + String(slot[].features))


def _query_src(slot: _Slot, call: _Call, estimator: String) raises -> _Rows:
    """The fitted test and the query X of a PREDICT / DECISION /
    PREDICT_PROBA: `_fitted`'s checks for host words; a given DeviceRows fold
    (computed kernels only: the door's `svm_device_ok`); the fingerprint
    query rows of a fingerprint state (their width checked here, the
    cross-kernel made by the caller of this)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var src = _rows_of(call, estimator)
    if src.fold():
        # The door's `svm_device_ok`: the resident entry runs every machine (an
        # empty machine takes the host-list route, which reads host words).
        if Int(slot[].params[1]) == SVC_KERNEL_PRECOMPUTED or not call[].route.has_second:
            raise Error("TypeError: " + estimator + ": a DeviceRows fold is read only by the resident entry of a "
                        + "computed kernel")
        for m in range(len(slot[].machines)):  # driver-loop: over the fitted machines (one word each)
            if slot[].machines[m].supports <= 0:
                raise Error("TypeError: " + estimator + ": a machine with no support row reads no DeviceRows fold")
    elif slot[].fp_metric >= 0:
        _fp_view(call[].x, slot[].fp_metric, estimator)
        # the Python door's words for the width (bindings/svm_fp_kernel_door.mojo `svm_fp_query_rows`; lane M-SVM:
        # the C path reaches this check, the door made it before its call)
        fp_fitted_width_check(estimator, src.cols, slot[].fp_width, slot[].fp_metric)
        return src
    else:
        _dense(call[].x, MEMBER_F32, "X", estimator)
    if src.cols != slot[].features:
        raise Error("ValueError: X has " + String(src.cols) + " features, fit saw " + String(slot[].features))
    return src


def _fp_cross(slot: _Slot, call: _Call, src: _Rows, estimator: String, mut cross: List[Float32]) raises -> _Rows:
    """A fingerprint state's query (the door's `svm_fp_query_x`): the cross-
    kernel K(Q, X_fit) (rows x fitted rows) of the query rows `src` against
    the borrowed fitted rows, by the x_neighbors family's kernel (the query
    rows' own MinMax counts checked there; the fitted ones were at fit),
    tested finite as the door's admission of it, as the precomputed X."""
    var rows = src.rows
    var n_fit = slot[].fp_n
    cross = List[Float32](length=max(rows * n_fit, 1), fill=Float32(0))
    fp_pairs_fitted_run(_xn(call, estimator), FpRows(src.x, slot[].fp_rows, rows, n_fit, slot[].fp_width,
                        slot[].fp_metric), _f32(cross), False, estimator)
    call[].came_home()  # the kernel matrix, which the machines' columns are gathered from
    _finite_or_refuse(_f32(cross), rows, n_fit, estimator)
    return _Rows(_f32(cross), rows, n_fit, -1, 0, -1, src.door)


def _outputs(slot: _Slot, operation: Int) -> Int:
    """Columns of `dst` per row for `operation` (MEMBER_OP_OUTPUTS)."""
    return _outputs_of(_svc(slot), slot[].classes, slot[].params[13] != 0.0, operation)


def _outputs_of(svc: Bool, k: Int, ovo: Bool, operation: Int) -> Int:
    """The width from the kind, the class count and decision_function_shape:
    a state's answer and the stateless one (item 10) are the same rule."""
    if not svc or operation == MEMBER_OP_PREDICT:
        return 1
    if operation == MEMBER_OP_PREDICT_PROBA:
        return k
    if k <= 2:
        return 1
    return k * (k - 1) // 2 if ovo else k


def _dtype_of(svc: Bool, k: Int, ovo: Bool, operation: Int) -> Int:
    """The element type of `dst` (the VIEWS rule of the docstring)."""
    if not svc:
        return MEMBER_F32
    if operation == MEMBER_OP_PREDICT:
        return MEMBER_I32
    if operation == MEMBER_OP_PREDICT_PROBA or (k > 2 and not ovo):
        return MEMBER_F64
    return MEMBER_F32


def _served(svc: Bool, probability: Bool, operation: Int) -> Bool:
    """Whether the kind (and SVC's probability setting) has `operation`."""
    if operation == MEMBER_OP_PREDICT:
        return True
    if not svc:
        return False
    if operation == MEMBER_OP_DECISION:
        return True
    return operation == MEMBER_OP_PREDICT_PROBA and probability


def _svc_plan(slot: _Slot, src: _Rows, settings: SvcOperationSettings, mut status: List[Int32],
              mut codes: List[Int32], mut gathered: List[List[Float32]]) -> SvcQueryPlan:
    var plan = SvcQueryPlan(settings)
    plan.x = src.x
    plan.rows = src.rows
    plan.cols = src.cols
    if src.fold():
        # The caller's DeviceRows fold: the resident entry gathers it (the door's DoorRowsStore query).
        plan.base_id = src.base_id
        plan.base_rows = src.base_rows
        plan.index_id = src.index_id
    plan.status = Int(status.unsafe_ptr())
    plan.label0 = slot[].label0
    plan.label1 = slot[].label1
    # kernel='precomputed' (lane mf-adm3): each machine reads the query's
    # columns at its supports, gathered into a rows x supports buffer of its
    # own (bindings/svc_kernel_query_unpack.mojo's rule).
    var precomputed = settings.kernel == SVC_KERNEL_PRECOMPUTED
    for m in range(len(slot[].machines)):  # driver-loop: over the fitted machines (their descriptors)
        var n = slot[].machines[m].supports
        var columns = 0
        var into = 0
        if precomputed and n > 0:
            gathered.append(List[Float32](length=max(1, src.rows * n), fill=Float32(0)))
            columns = _i32(slot[].machines[m].support)
            into = _f32(gathered[len(gathered) - 1])
        plan.machines.append(SvcMachine(_f32(slot[].machines[m].dual) if n > 0 else 0,
            _f32(slot[].machines[m].vectors) if n > 0 else 0, n, slot[].machines[m].bias, columns, into))
    var pairs = len(slot[].machines)
    codes = List[Int32](length=max(1, 2 * pairs), fill=Int32(0))
    if slot[].classes > 2:
        for q in range(pairs):  # driver-loop: over the class pairs (their two class codes)
            codes[2 * q] = Int32(slot[].machines[q].i)
            codes[2 * q + 1] = Int32(slot[].machines[q].j)
    else:
        codes[1] = Int32(1)
    plan.pairs = pairs
    plan.pair_codes = Int(codes.unsafe_ptr())
    plan.classes = slot[].classes
    return plan^


def _argmax_rows(scores: Int, rows: Int, cols: Int, dst: Int) raises:
    """break_ties: the row argmax of the 'ovr' scores as int32 codes, by the
    estimator's own door's rule for every caller (lane w5-audit-A2: this
    took a NaN where it first appeared, which the door never did): ONE body,
    core/host_helpers_impl.mojo `argmax_rows_f64` (the first maximum by `>`,
    so a NaN after the first column is never taken), called once per row task
    into the task's int64 words, then stored narrowed (a code below the
    class count)."""
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, max(tasks, 1))
    var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scores)
    var dst_ptr = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)

    def _rows(t: Int) {imm source, imm dst_ptr, imm rows, imm cols, imm chunk}:
        var lo = t * chunk
        var hi = min(rows, lo + chunk)
        if hi <= lo:
            return
        var wide = List[Int64](length=hi - lo, fill=Int64(0))
        argmax_rows_f64(source.unsafe_offset(lo * cols), hi - lo, cols,
                        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(wide.unsafe_ptr())))
        for r in range(lo, hi):
            dst_ptr.unsafe_store(r, Int32(wide[r - lo]))
        _ = wide^  # written through the pointer above: named again past the reads

    if rows > 0:
        host_parallelize(_rows, max(tasks, 1))


def _query_svc(slot: _Slot, call: _Call, operation: Int, dst: Int, src: _Rows, ovo: Bool, ties: Bool, log: Bool,
               wide_dst: Bool) raises:
    """One SVC inference over `src` into `dst` (predict: int32 codes, or
    int64 with `wide_dst`; decision and proba: the documented float type).
    `ovo` / `ties` / `log`: decision_function_shape 'ovo', break_ties and
    predict_log_proba (the caller's per-call words, else the NEW words)."""
    var rows = src.rows
    var k = slot[].classes
    var binary = k <= 2
    if operation == MEMBER_OP_PREDICT_PROBA and not slot[].probability:
        raise Error("AttributeError: mojolearn " + _name(slot) + ": predict_proba is not available when probability=False "
            + "(scikit-learn's rule); fit with probability=True")
    var status = List[Int32](length=2, fill=Int32(0))
    var codes = List[Int32]()
    var gathered = List[List[Float32]]()
    var plan = _svc_plan(slot, src, _settings(slot, slot[].features, slot[].gamma), status, codes, gathered)
    if len(gathered) > 0:
        call[].came_home()  # a given kernel matrix's columns at the support rows, one gather a machine
    var pairs = len(slot[].machines)
    # The estimator's own route (bindings/svc_kernel_query_unpack.mojo): on a
    # GPU binding the device entry runs every machine from the state's lease
    # and tests X (its finite and range words come back in `status`); a
    # precomputed kernel takes no lease (its machines read gathered columns).
    plan.resident = call[].route.has_second and pairs > 0
    if plan.resident and Int(slot[].params[1]) != SVC_KERNEL_PRECOMPUTED:
        plan.lease = _lease(slot, call)
    var decisions = List[Float32]()
    var wide = List[Int64]()
    var scores = List[Float64]()
    var argmax = False
    if binary and operation == MEMBER_OP_DECISION:
        plan.decisions = dst
    else:
        call[].came_home()  # the machines' decisions, which the epilogue reads
        decisions = List[Float32](length=max(1, pairs * rows), fill=Float32(0))
        plan.decisions = _f32(decisions)
        if operation == MEMBER_OP_PREDICT:
            if binary:
                plan.predict_class = True
                plan.epilogue = _EPI_BINARY
                plan.epilogue_label1 = slot[].label1
            elif ties:
                plan.epilogue = _EPI_OVR
                argmax = True
            else:
                plan.epilogue = _EPI_VOTES
            if argmax:
                scores = List[Float64](length=max(1, rows * k), fill=0.0)
                plan.dst = _f64(scores)
            elif wide_dst:
                # The epilogue's int64 codes straight into the caller's array (the door's result array).
                plan.dst = dst
            else:
                wide = List[Int64](length=max(1, rows), fill=Int64(0))
                plan.dst = Int(wide.unsafe_ptr())
        elif operation == MEMBER_OP_PREDICT_PROBA:
            plan.epilogue = _EPI_LOG_PROBA if log else _EPI_PROBA
            # The sigmoid parameters (A, B per pair), read by the slot in place.
            if rows > 0 and len(slot[].prob) > 0:
                plan.ab = _f64(slot[].prob)
            plan.dst = dst
        else:
            plan.epilogue = _EPI_OVO if ovo else _EPI_OVR
            plan.dst = dst
    if not svc_query_run(_drivers(call), plan):
        if src.door:
            # The door's order: its refusal of the flagged words, else its RuntimeError
            # (bindings/svc_kernel_native_door.mojo `_svc_query`).
            _refuse_status(Int(status[0]), Int(status[1]), src, _name(slot))
            raise Error("RuntimeError: mojolearn " + _name(slot) + ": the device entry flagged the query")
        raise Error("ValueError: Input X contains NaN or infinity (" + _name(slot) + ").")
    if operation == MEMBER_OP_PREDICT:
        if argmax and wide_dst:
            _argmax_rows_wide(_f64(scores), rows, k, dst)
        elif argmax:
            _argmax_rows(_f64(scores), rows, k, dst)
        elif not wide_dst:
            _cast(Int(wide.unsafe_ptr()), HP_I64, dst, HP_I32, rows)
    _ = status^
    _ = codes^
    _ = decisions^
    _ = wide^
    _ = scores^
    _ = gathered^  # the precomputed columns the machines read


def _coef_into(slot: _Slot, call: _Call, dst: Int) raises:
    """coef_ of kernel='linear' (machines x features float32 at `dst`): one
    dual GEMV per machine on the route's SVC table, the same rows, sign word
    and op as the estimator's own coef_ operation (`svc_coef_run`: sign 1
    for a multiclass SVC's pair machines, else 0)."""
    if Int(slot[].params[1]) != _KERNEL_LINEAR:
        raise Error("AttributeError: mojolearn " + _name(slot) + ": coef_ is only available for kernel='linear'")
    var machines = len(slot[].machines)
    var sign = 1 if (_svc(slot) and slot[].classes > 2) else 0
    var rows = List[SvcCoefRow](capacity=machines)
    for q in range(machines):  # driver-loop: over the fitted machines (one GEMV row each)
        rows.append(SvcCoefRow(_f32(slot[].machines[q].dual), _f32(slot[].machines[q].vectors),
                               slot[].machines[q].supports))
    svc_coef_run(_drivers(call), rows, slot[].features, sign, dst)


def _family_query(slot: _Slot, call: _Call, operation: Int) raises:
    """PREDICT with MEMBER_FAMILY_QUERY (module docstring): KSVM_QUERY_COEF,
    coef_ into the caller's host float32 machines x features `dst`. (PREDICT_PROBA's
    KSVM_QUERY_LOG_PROBA is `_predict`'s.) A query of another operation is refused
    (lane M-SVM: DECISION / PREDICT_PROBA with block 1 answered coef_ before)."""
    if operation != MEMBER_OP_PREDICT or call[].block != KSVM_QUERY_COEF:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kernel SVM member has no family query " + String(call[].block)
                    + " of operation " + String(operation))
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _dense(call[].dst, MEMBER_F32, "the coef_ buffer", _name(slot))
    if call[].dst.rows != len(slot[].machines) or call[].dst.cols != slot[].features:
        raise Error("ValueError: the coef_ buffer holds one row per fitted machine and one column per feature")
    _coef_into(slot, call, call[].dst.data)


def _predict(slot: _Slot, call: _Call, operation: Int) raises:
    # predict_log_proba named by its schema query (KSVM_QUERY_LOG_PROBA; lane M-SVM): PREDICT_PROBA in the log mode
    var log_query = False
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        if operation == MEMBER_OP_PREDICT_PROBA and call[].block == KSVM_QUERY_LOG_PROBA:
            log_query = True
        else:
            _family_query(slot, call, operation)
            return
    var estimator = _name(slot)
    var src = _query_src(slot, call, estimator)
    var rows = src.rows
    if operation == MEMBER_OP_PREDICT_PROBA and not slot[].probability:
        # Python's words before its output is made (bindings/kernel_svm_member_public_door.mojo:995-998; lane M-SVM:
        # a C caller's float64 dst of a state without probability met the output view's dtype refusal first). The
        # same check `_query_svc` makes, one compare earlier.
        raise Error("AttributeError: mojolearn " + _name(slot) + ": predict_proba is not available when probability=False "
            + "(scikit-learn's rule); fit with probability=True")
    # The caller's per-call words (module docstring), else the NEW words (a family query's block is its query).
    var caller = not log_query and call[].block <= KSVM_QUERY_WORDS
    var w = KSVM_QUERY_WORDS - call[].block if caller else 0
    var ovo = ((w & KSVM_Q_OVO) != 0) if caller else (slot[].params[13] != 0.0)
    var ties = ((w & KSVM_Q_TIES) != 0) if caller else (slot[].params[14] != 0.0)
    var log = log_query or (caller and (w & KSVM_Q_LOG) != 0)
    var cols = _outputs_of(_svc(slot), slot[].classes, ovo, operation)
    var dtype = _dtype_of(_svc(slot), slot[].classes, ovo, operation)
    var wide_dst = _svc(slot) and operation == MEMBER_OP_PREDICT and call[].dst.dtype == MEMBER_I64
    if call[].dst.data >= 0:  # (a hand-off slot holds float32 words whatever `dtype` is: `_dst_open`)
        _dense(call[].dst, MEMBER_I64 if wide_dst else dtype, "the output buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != cols:
        raise Error("ValueError: the output buffer holds " + String(cols) + " value(s) per row of X")
    var cross = List[Float32]()
    if slot[].fp_metric >= 0:
        src = _fp_cross(slot, call, src, estimator, cross)
    if _svc(slot):
        _query_svc(slot, call, operation, call[].dst.data, src, ovo, ties, log, wide_dst)
        _ = cross^  # the cross-kernel the machines read
        return
    var route = call[].route
    if not route.has_third:
        raise Error("ImportError: mojolearn: the SVR member needs the SVR table on its route")
    # The parameter words read in place (w7 round 1 cost audit: a copy was one heap List per SVR query; the
    # query writes none of them).
    ref p = slot[].params
    var status = List[Int32](length=2, fill=Int32(0))
    var n = slot[].machines[0].supports
    # The estimator's own route (bindings/svc_kernel_svr_unpack.mojo): a GPU
    # binding's resident entry.
    # TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    var resident = route.has_second
    # kernel='precomputed' (lane mf-adm3): the query's columns at the
    # supports, gathered first; the machine then reads them against its
    # duals and takes no lease (bindings/svc_kernel_svr_unpack.mojo's rule).
    var precomputed = Int(p[1]) == SVC_KERNEL_PRECOMPUTED
    var lease = _lease(slot, call) if resident and not precomputed else 0
    var query = src.x
    var features = slot[].features
    var vectors = _f32(slot[].machines[0].vectors) if n > 0 else 0
    var gathered = List[Float32]()
    if precomputed and n > 0:
        gathered = List[Float32](length=max(1, rows * n), fill=Float32(0))
        svc_gather_columns_run(_drivers(call), src.x, rows, src.cols, _i32(slot[].machines[0].support), n,
            _f32(gathered))
        call[].came_home()  # the given kernel matrix's columns at the support rows
        query = _f32(gathered)
        features = n
        vectors = _f32(slot[].machines[0].dual)
    # The caller's DeviceRows fold (MEMBER_ENTRY_TESTS): the resident entry gathers it (the door's DoorRowsStore).
    var request = SvrQueryRequest(query, _f32(slot[].machines[0].dual) if n > 0 else 0,
        vectors, call[].dst.data, Int(status.unsafe_ptr()), rows,
        features, n, Int(p[1]), Int(p[2]), lease, 0, src.base_id, src.base_rows, src.index_id,
        slot[].machines[0].bias, slot[].gamma, p[11], p[3])
    _ = SvrNativeDriver(route.third.call).query(request, resident)
    _ = gathered^  # the gathered columns the query read
    _ = cross^  # the cross-kernel the query read
    if src.door:
        # The door refused only what its resident entry flagged (`svr_query_refused`).
        if resident:
            _refuse_status(Int(status[0]), Int(status[1]), src, estimator)
    else:
        _flagged(Float64(status[0]), Float64(status[1]), estimator)


def _score(slot: _Slot, call: _Call) raises:
    """SVC accuracy: the library's one accuracy body over the predicted codes."""
    if not _svc(slot):
        member_unsupported(_name(slot), MEMBER_OP_SCORE)
    # A fingerprint state (lane M-SVM): its query rows are fingerprints, read as its predict reads them (their
    # view and width, then the cross-kernel K(Q, X_fit)); Python's score is the accuracy of that predict. Every
    # other state: `_fitted`'s checks of the float32 X, as before (one compare more).
    var fp = slot[].fp_metric >= 0
    var src = _Rows(call[].x.data, call[].x.rows, call[].x.cols, -1, 0, -1, False)
    if fp:
        src = _query_src(slot, call, _name(slot))  # the fitted test, whole host rows, their view and width
        src.door = False
    else:
        _fitted(slot, call)
    var rows = call[].x.rows
    _dense(call[].y, MEMBER_I32, "y (the class codes)", "SVC")
    if call[].y.rows != rows or call[].y.cols != 1:
        raise Error("ValueError: mojolearn: y must be 1-D with one entry per row of X")
    var weights = member_score_weights(call, "SVC")
    var cross = List[Float32]()
    if fp:
        src = _fp_cross(slot, call, src, _name(slot), cross)
    var predicted = List[Int32](length=max(1, rows), fill=Int32(0))
    _query_svc(slot, call, MEMBER_OP_PREDICT, _i32(predicted), src,
               slot[].params[13] != 0.0, slot[].params[14] != 0.0, False, False)
    _ = cross^  # the cross-kernel the machines read
    if weights != 0:
        call[].value = seam_score_accuracy_weighted(call[].y.data, Int(predicted.unsafe_ptr()), rows, slot[].classes, weights)
    else:
        call[].value = seam_score_accuracy(call[].y.data, Int(predicted.unsafe_ptr()), rows)
    _ = len(predicted)  # read through its address above


def _block_view(slot: _Slot, block: Int) raises -> MemberMatrix:
    var k = slot[].classes
    var machines = len(slot[].machines)
    # A one-machine state (binary SVC, SVR) holds its public arrays only in
    # the machine (`_binary_layout`); a multiclass state in the slot.
    var single = machines == 1 and len(slot[].support) == 0
    var total = slot[].machines[0].supports if single else len(slot[].support)
    # Wave 6 lane ANC: a public query's import of a model whose kernel is not 'precomputed' holds no support
    # index it could not admit (no query of such a state reads it: the old door never read it there,
    # f2ed0dbf1e bindings/svc_kernel_query_unpack.mojo :165-170, svc_kernel_svr_unpack.mojo :234-238): its
    # support exports EMPTY (rows 0; the adapter re-points nothing for it) and its rows and duals as they are.
    var unindexed = single and len(slot[].machines[0].support) == 0 and total > 0
    if unindexed and block == _B_SUPPORT:
        return MemberMatrix(0, 0, 0, MEMBER_I32)
    if (single and not unindexed and len(slot[].machines[0].support) != total
            and (block == _B_SUPPORT or block == _B_VECTORS or block == _B_DUAL)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this kernel SVM state holds no support_ for its machine")
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        slot[].scalars[1] = Float64(k)
        slot[].scalars[2] = slot[].gamma
        slot[].scalars[3] = Float64(machines)
        slot[].scalars[4] = Float64(total)
        slot[].scalars[5] = Float64(slot[].features)
        slot[].scalars[6] = slot[].label0
        slot[].scalars[7] = slot[].label1
        slot[].scalars[8] = Float64(1.0) if slot[].probability else Float64(0.0)
        return MemberMatrix(_f64(slot[].scalars), 1, _SCALARS, MEMBER_F64)
    if block == MEMBER_BLOCK_INTERCEPT:
        return MemberMatrix(_f32(slot[].intercept), 1, len(slot[].intercept))
    if block == _B_SUPPORT:
        return MemberMatrix(_i32(slot[].machines[0].support) if single else _i32(slot[].support), 1, total, MEMBER_I32)
    if block == _B_VECTORS:
        if slot[].fp_metric >= 0:
            # a fingerprint state keeps no Gram support rows: its support_vectors_ are the fitted fingerprint rows at
            # support_ (lane M-SVM; the public door publishes its own and never exports this block of such a state)
            return _fp_support_rows(slot, single, total)
        return MemberMatrix(_f32(slot[].machines[0].vectors) if single else _f32(slot[].vectors), total,
                            slot[].features)
    if block == _B_DUAL:
        var dual_rows = k - 1 if k > 2 else 1
        return MemberMatrix(_f32(slot[].machines[0].dual) if single else _f32(slot[].dual), dual_rows, total)
    if block == _B_N_SUPPORT:
        return MemberMatrix(_i32(slot[].n_support), 1, len(slot[].n_support), MEMBER_I32)
    if block == _B_N_ITER:
        return MemberMatrix(_i32(slot[].n_iter), 1, len(slot[].n_iter), MEMBER_I32)
    if block == _B_MACHINES:
        slot[].table = List[Float64](length=4 * machines, fill=0.0)
        for m in range(machines):  # driver-loop: over the fitted machines (their table rows)
            slot[].table[4 * m] = Float64(slot[].machines[m].i)
            slot[].table[4 * m + 1] = Float64(slot[].machines[m].j)
            slot[].table[4 * m + 2] = slot[].machines[m].bias
            slot[].table[4 * m + 3] = Float64(slot[].machines[m].supports)
        return MemberMatrix(_f64(slot[].table), machines, 4, MEMBER_F64)
    if block == _B_PROB:
        return MemberMatrix(_f64(slot[].prob), 1 if len(slot[].prob) else 0, len(slot[].prob), MEMBER_F64)
    var q = (block - _B_MACHINE0) // 3
    if block >= _B_MACHINE0 and q < machines:
        var n = slot[].machines[q].supports
        var part = (block - _B_MACHINE0) % 3
        if part == 0:
            return MemberMatrix(_f32(slot[].machines[q].dual), 1, n)
        if part == 1:
            if len(slot[].machines[q].vectors) != n * slot[].machines[q].vector_cols:
                # a machine that keeps no support rows (the one machine of a binary SVC / an SVR fitted on a
                # fingerprint kernel: `_fit_svc` / `_fit_svr` keep no Gram rows; its public rows are `_fp_support_rows`)
                # exports EMPTY (rows 0), never n rows over no words: a C by-index export (mojolearn_member_export,
                # SAVE) copied n x n floats from address 0 (lane audit-p3-m-svm). The Python door reads this block
                # only for a multiclass state, whose pair machines hold the Gram rows at their supports.
                return MemberMatrix(0, 0, 0)
            return MemberMatrix(_f32(slot[].machines[q].vectors), n, slot[].machines[q].vector_cols)
        if len(slot[].machines[q].support) != n:
            # a pair whose support a query import could not hold (wave 6 lane ANC; never 'precomputed': `_import`)
            return MemberMatrix(0, 0, 0, MEMBER_I32)
        return MemberMatrix(_i32(slot[].machines[q].support), 1, n, MEMBER_I32)
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kernel SVM member has no fitted block " + String(block))


def _coef_view(slot: _Slot, call: _Call) raises -> MemberMatrix:
    """MEMBER_BLOCK_COEF, by name only (module docstring): kernel='linear' coef_ (machines x features), one
    dual GEMV per machine on the route's SVC table, as `svc_coef_run` runs it for the estimator's own coef_
    operation (the same rows, sign word and op, so the same words on every column). The words live in the
    slot until the next export, fit, import or free."""
    if Int(slot[].params[1]) != _KERNEL_LINEAR:
        raise Error("AttributeError: mojolearn " + _name(slot) + ": coef_ is only available for kernel='linear'")
    var machines = len(slot[].machines)
    var d = slot[].features
    slot[].coef = List[Float32](length=machines * d, fill=Float32(0))
    # The one body (`_coef_into`): sign 1 over a multiclass SVC's pair machines (its `_pairs` state), else 0.
    _coef_into(slot, call, _f32(slot[].coef))
    return MemberMatrix(_f32(slot[].coef), machines, d)


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    # (lane w1087) a state made with a fingerprint kernel code owns its fitted rows, which its queries read: the last block
    var rows_kept = slot[].fp_kernel >= 0 and slot[].fp_metric >= 0
    var count = _FIXED_BLOCKS + 3 * len(slot[].machines) + (1 if rows_kept else 0)
    var block = call[].block
    if block == MEMBER_BLOCK_COEF and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # By name only (lane mf-rfe7): not one of the `count` indexed blocks.
        call[].dst = _coef_view(slot, call)
        call[].out_cols = count
        return
    if (block == KSVM_BLOCK_SHAPE_FIT or block == KSVM_BLOCK_CLASS_WEIGHT) and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2: shape_fit_ / class_weight_ (by name only), kept at the fit or carried by the model file
        if block == KSVM_BLOCK_SHAPE_FIT:
            if len(slot[].fit_shape) != 2:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'shape_fit_'")
            call[].dst = MemberMatrix(Int(slot[].fit_shape.unsafe_ptr()), 1, 2, MEMBER_I64)
        else:
            if not _svc(slot) or len(slot[].class_weight) == 0:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'class_weight_'")
            call[].dst = MemberMatrix(Int(slot[].class_weight.unsafe_ptr()), 1, len(slot[].class_weight),
                                      MEMBER_F64)
        call[].block = block
        call[].out_cols = count
        return
    if block == KSVM_BLOCK_FIT_STATUS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane w530-t11: fit_status_ from the machines' n_iter_ words and max_iter (word 9; -1: no cap). One pass
        # over the machines per read
        # (lane w695) from the n_iter_ words themselves (`slot.n_iter`, every fit's and every import's: a model file's
        # tail imports n_iter_ after the completion, so the machine table of a loaded state keeps no iteration word and
        # a loaded SVR(max_iter=2) answered 0 where its fit answered 1: the first verify run, local-units-r9,
        # identity.api.SVR.linear "(differs: fit_status_)"); the machines' words only for a state without that block
        var cap = Int(slot[].params[9])
        var stopped = 0
        if cap > 0:
            if len(slot[].n_iter) > 0:
                for q in range(len(slot[].n_iter)):  # small-loop(the n_iter_ words, one a machine, once per read)
                    if Int(slot[].n_iter[q]) >= cap:
                        stopped = 1
            else:
                for q in range(len(slot[].machines)):  # small-loop(the fitted machines, once per read)
                    if slot[].machines[q].n_iter >= cap:
                        stopped = 1
        slot[].status[0] = Int64(stopped)
        call[].dst = MemberMatrix(Int(slot[].status.unsafe_ptr()), 1, 1, MEMBER_I64)
        call[].block = block
        call[].out_cols = count
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this kernel SVM member has " + String(count) + " fitted blocks")
        if block == 0:
            block = MEMBER_BLOCK_SCALARS
        elif block == 1:
            block = MEMBER_BLOCK_INTERCEPT
        elif block < _FIXED_BLOCKS:
            block = MEMBER_BLOCK_FAMILY + block - 2
        elif rows_kept and block == count - 1:
            block = KSVM_BLOCK_FP_ROWS
        else:
            block = _B_MACHINE0 + block - _FIXED_BLOCKS
    if rows_kept and block == KSVM_BLOCK_FP_ROWS:
        call[].dst = MemberMatrix(slot[].fp_rows, slot[].fp_n, slot[].fp_width,
                                  MEMBER_F32 if slot[].fp_metric == FP_MINMAX else MEMBER_U8)
        call[].block = block
        call[].out_cols = count
        return
    call[].dst = _block_view(slot, block)
    call[].block = block
    call[].out_cols = count


def _copy_f32(view: MemberMatrix, what: String) raises -> List[Float32]:
    if view.rows == 0:
        return List[Float32]()
    _dense(view, MEMBER_F32, what, "kernel SVM")
    var count = view.rows * view.cols
    var words = List[Float32](length=count, fill=Float32(0))
    unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data),
        count=count)
    return words^


def _copy_i32(view: MemberMatrix, what: String) raises -> List[Int32]:
    if view.rows == 0:
        return List[Int32]()
    _dense(view, MEMBER_I32, what, "kernel SVM")
    var count = view.rows * view.cols
    var words = List[Int32](length=count, fill=Int32(0))
    unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view.data),
        count=count)
    return words^


def _copy_f64(view: MemberMatrix, what: String) raises -> List[Float64]:
    if view.rows == 0:
        return List[Float64]()
    _dense(view, MEMBER_F64, what, "kernel SVM")
    var count = view.rows * view.cols
    var words = List[Float64](length=count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data),
        count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state.
    The machine table (block FAMILY+5) comes before the machines' own."""
    _drop_lease(slot)
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        var words = _copy_f64(call[].x, "the scalars block")
        if len(words) != _SCALARS or Int(words[0]) != Int(slot[].params[0]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the kernel SVM scalars block is nine float64 words of this member's kind")
        slot[].clear()
        slot[].classes = Int(words[1])
        slot[].gamma = words[2]
        slot[].features = Int(words[5])
        slot[].label0 = words[6]
        slot[].label1 = words[7]
        slot[].probability = words[8] != 0.0
        slot[].scalars = words^
    elif block == MEMBER_BLOCK_INTERCEPT:
        slot[].intercept = _copy_f32(call[].x, "intercept_")
    elif block == _B_SUPPORT:
        slot[].support = _copy_i32(call[].x, "support_")
    elif block == _B_VECTORS:
        slot[].vectors = _copy_f32(call[].x, "support_vectors_")
    elif block == _B_DUAL:
        slot[].dual = _copy_f32(call[].x, "dual_coef_")
    elif block == _B_N_SUPPORT:
        slot[].n_support = _copy_i32(call[].x, "n_support_")
    elif block == _B_N_ITER:
        slot[].n_iter = _copy_i32(call[].x, "n_iter_")
    elif block == _B_PROB:
        slot[].prob = _copy_f64(call[].x, "the sigmoid parameters")
    elif block == KSVM_BLOCK_SHAPE_FIT:
        # w520-s2: shape_fit_ as a model file carries it (imported after the completion: svm/archive_member_svm.mojo)
        if not call[].x.dense_host(MEMBER_I64) or call[].x.rows * call[].x.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the kernel SVM shape_fit_ block is two host int64 words")
        var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].fit_shape = List[Int64](length=2, fill=Int64(0))
        slot[].fit_shape[0] = shape[unsafe_offset=0]
        slot[].fit_shape[1] = shape[unsafe_offset=1]
    elif block == KSVM_BLOCK_CLASS_WEIGHT:
        slot[].class_weight = _copy_f64(call[].x, "class_weight_")  # w520-s2, as shape_fit_
    elif block == _B_MACHINES:
        var table = _copy_f64(call[].x, "the machine table")
        if call[].x.cols != 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the kernel SVM machine table has four words per machine")
        slot[].machines = List[SvcPairFit]()
        for m in range(call[].x.rows):  # driver-loop: over the fitted machines (empty until their blocks)
            slot[].machines.append(SvcPairFit(Int(table[4 * m]), Int(table[4 * m + 1]), Int(table[4 * m + 3]),
                slot[].features, List[Float32](), List[Float32](), List[Int32](), table[4 * m + 2], 0))
    elif block >= _B_MACHINE0 and (block - _B_MACHINE0) // 3 < len(slot[].machines):
        var q = (block - _B_MACHINE0) // 3
        var part = (block - _B_MACHINE0) % 3
        if part == 0:
            slot[].machines[q].dual = _copy_f32(call[].x, "a machine's duals")
        elif part == 1:
            slot[].machines[q].vectors = _copy_f32(call[].x, "a machine's support rows")
        else:
            slot[].machines[q].support = _copy_i32(call[].x, "a machine's support")
    elif block == KSVM_BLOCK_FP_ROWS:
        # A fingerprint state's fitted rows (module docstring): BORROWED, not
        # copied; the caller keeps them alive for the state's life. Float32
        # counts are MinMax rows, bytes Tanimoto rows.
        var rows = call[].x
        var metric = FP_MINMAX if rows.dtype == MEMBER_F32 else FP_TANIMOTO
        if slot[].fp_kernel >= 0 and metric != slot[].fp_kernel:
            # a state made with a fingerprint kernel code imports rows of that kernel only (lane M-SVM)
            metric = slot[].fp_kernel
        _fp_view(rows, metric, "kernel SVM")
        slot[].fp_rows = rows.data
        slot[].fp_width = rows.cols
        slot[].fp_n = rows.rows
        slot[].fp_metric = metric
        if slot[].fp_kernel >= 0:
            # a state made with a fingerprint kernel code owns its rows (lane M-SVM, `_fp_own`): copied once here
            _fp_own(slot)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kernel SVM member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _SCALARS or len(slot[].machines) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted kernel SVM state needs its scalars and machine table blocks")
    # A fingerprint state keeps no Gram support rows (its queries read the cross-kernel's columns at the
    # supports, as every precomputed state's); its fitted rows are the Gram matrix's width.
    var fp = slot[].fp_metric >= 0
    if slot[].fp_kernel >= 0 and not fp:
        # a state made with a fingerprint kernel code (KSVM_KERNEL_*; the C library's kernel='tanimoto' / 'minmax')
        # is complete only with its fitted rows: without them it would answer as a 'precomputed' state, whose queries
        # read a float32 cross-kernel, not fingerprint rows (lane audit-p3-m-svm; the walk by index holds them since lane
        # w1087, so only a damaged or an earlier version's file lacks them)
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _name(slot) + " state with kernel="
                    + "'tanimoto' or 'minmax' needs its fingerprint rows block")
    if fp and slot[].fp_n != slot[].features:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fingerprint kernel SVM state's fitted rows are as many as its kernel's columns")
    # A 'precomputed'-coded state (a fingerprint one too) reads each machine's support at every query (the
    # columns it gathers): it must hold them (wave 6 lane ANC: an import of another kernel may leave them out).
    var indexed = fp or Int(slot[].params[1]) == SVC_KERNEL_PRECOMPUTED
    var single_support = len(slot[].machines) == 1 and len(slot[].machines[0].support) == 0
    for m in range(len(slot[].machines)):  # driver-loop: over the fitted machines (completeness)
        var n = slot[].machines[m].supports
        if len(slot[].machines[m].dual) != n or (not fp and len(slot[].machines[m].vectors) != n * slot[].features):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: kernel SVM machine " + String(m) + " lacks its duals or support rows")
        var support_n = len(slot[].support) if single_support else len(slot[].machines[m].support)
        if indexed and n > 0 and support_n != n:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: kernel SVM machine " + String(m) + " lacks its support indices")
    var k = slot[].classes
    if _svc(slot) and slot[].probability and len(slot[].prob) != k * (k - 1):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a probability SVC state needs its sigmoid parameters block")
    if len(slot[].machines) == 1:
        # ONE copy: the machine's arrays are the public ones; public blocks
        # imported beside them are dropped (a machine without its support
        # takes the imported support_ instead).
        if len(slot[].machines[0].support) == 0:
            swap(slot[].machines[0].support, slot[].support)
        if len(slot[].n_iter) == 1:
            # the n_iter_ block a SAVE walk carried (block FAMILY+4, before the machines): the machine table has no
            # iteration word, so `_binary_layout` would publish 0 (lane SFIX-RESTORE; the model file's tail imports
            # it after the completion instead, ArchiveLoad.after)
            slot[].machines[0].n_iter = Int(slot[].n_iter[0])
        slot[].support = List[Int32]()
        slot[].vectors = List[Float32]()
        slot[].dual = List[Float32]()
        _binary_layout(slot)
    slot[].fitted = True


def _kernel_svm_member(operation: Int, address: Int) raises -> Int:
    """FOLDS (lane vdf-scope-linear2): MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
    on a GPU route with the device table (`second`) and the x_prep store;
    `_fold_op`. Everything else is `_kernel_svm_member_whole`."""
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var bits = _kernel_svm_member_whole(operation, address)
        # Lane vdf-scope-linear3: every operation of a computed kernel reads
        # the fold on the device (fits included); a 'precomputed' state
        # answers no fold (its X is the kernel matrix: rows AND columns).
        if _route_fold(call) and not (call[].state != 0 and _precomputed_state(call[].state)):
            bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            # THE DEVICE HAND-OFF (lane w29-device-io): a computed kernel's fits and queries read a hand-off X as they
            # read THE FOLD X WORD (below); a 'precomputed' state answers neither
            # (and leave a prediction in a hand-off dst, lane w1041: `_dst_open`)
            if call[].state != 0:
                bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
                # ... and with that X a y and sample weights in slots (lane w1090f: `_fit_svc`, `_fit_svr`)
                bits |= MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_W_FIT
        elif _route_fold(call):
            # (lane w833) a 'precomputed' or fingerprint state's queries: the support columns of X are gathered from
            # the slot (svm/impl/svc_epilogue.mojo `device_gather`), MinMax counts read there (x_neighbors/fp_dev.mojo)
            bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
        return bits
    if (member_is_handoff(call[].x) and call[].state != 0 and (operation == MEMBER_OP_FIT
            or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_SCORE)):
        # THE DEVICE HAND-OFF (lane w29-device-io): the slot's fold word, read by the entries `_fold_op` feeds
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        var given_kernel = Int(held[].params[1]) == SVC_KERNEL_PRECOMPUTED
        if not _route_fold(call) or (given_kernel and operation == MEMBER_OP_FIT):
            raise Error("TypeError: a " + _name(held) + " member reads a hand-off X only on a GPU route with the device "
                        + "table, and fits one only with a computed kernel")
        if given_kernel and not member_handoff_finite(call[].route, call[].x):
            # (lane w833) no entry tests a precomputed kernel's words: the host admission's test and words, here
            admitted_finite_refuse(1, _name(held))
        var saved = member_handoff_enter(call, _name(held))
        try:
            _ = _kernel_svm_member_whole(operation, address)
        finally:
            saved.restore(call)
        return 0
    # A device-home X is the caller's DeviceRows fold (MEMBER_ENTRY_TESTS, `_rows_of`), never this host-X route.
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and call[].x.home == MEMBER_HOME_HOST
            and call[].state != 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
            or operation == MEMBER_OP_DECISION or operation == MEMBER_OP_PREDICT_PROBA
            or operation == MEMBER_OP_SCORE)):
        _fold_op(_Slot(unsafe_from_address=_STORE.lookup(call[].state)), call, operation, address)
        return 0
    return _kernel_svm_member_whole(operation, address)


def _precomputed_state(state: Int) -> Bool:
    """Whether the live state's kernel is 'precomputed' (False on a bad word)."""
    try:
        var held = _Slot(unsafe_from_address=_STORE.lookup(state))
        return Int(held[].params[1]) == SVC_KERNEL_PRECOMPUTED
    except:
        return False


def _route_fold(call: _Call) -> Bool:
    """A GPU route with the SVC device table (the resident query entries)
    whose image ships the x_prep family store."""
    return call[].route.device == DEVICE_GPU and call[].route.has_second and member_fold_store_ready(call)


def _host_rows(view: MemberMatrix, index: Int, rows: Int, mut store: List[UInt64]) -> MemberMatrix:
    """Rows `index[0 .. rows)` (int64 words) of a dense host view taken bitwise into `store` (kept alive by the
    caller past the operation), as a view of the same dtype."""
    store = List[UInt64](length=max((rows * view.cols * view.element_bytes() + 7) // 8, 1), fill=UInt64(0))
    member_fold_take_view(view, index, rows, Int(store.unsafe_ptr()))
    var part = view
    part.data = Int(store.unsafe_ptr())
    part.rows = rows
    return part


def _precomputed_rows(call: _Call, operation: Int, address: Int, estimator: String) raises:
    """A 'precomputed' member handed a row index (`_fold_op`): the host gather the set makes for a member
    without the row-index bit, then `_kernel_svm_member_whole` with no index. The views are restored
    before this returns or raises; the gathered words live until then."""
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member with kernel='precomputed' takes no column index")
    if not x.dense_host(x.dtype):
        raise Error("TypeError: a " + estimator + " member with kernel='precomputed' reads its kernel matrix as "
                    + "a dense host view")
    var n = index.rows
    var wide = List[Int64](length=max(n, 1), fill=Int64(0))
    if index.dtype == MEMBER_I64 and index.dense_host(MEMBER_I64):
        unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(wide.unsafe_ptr())),
                      src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index.data), count=n)
    elif index.dtype == MEMBER_I32 and index.dense_host(MEMBER_I32):
        var narrow = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=index.data)
        for r in range(n):  # driver-loop: over the fold's row index words (one widening each, no data)
            wide[r] = Int64(narrow[unsafe_offset=r])
    else:
        raise Error("TypeError: a " + estimator + " member reads a row index as a dense host int32 or int64 view")
    for r in range(n):  # driver-loop: over the fold's row index words (bounds only)
        if wide[r] < 0 or Int(wide[r]) >= x.rows:
            raise Error("ValueError: a " + estimator + " member's row index is outside X")
    var at = Int(wide.unsafe_ptr())
    var xs = List[UInt64]()
    var ys = List[UInt64]()
    var ws = List[UInt64]()
    call[].x = _host_rows(x, at, n, xs)
    if y.rows > 0:
        if not y.dense_host(y.dtype) or y.rows != x.rows:
            call[].x = x
            raise Error("ValueError: X and y have different numbers of rows")
        call[].y = _host_rows(y, at, n, ys)
    if weights.rows > 0:
        if weights.rows != x.rows or weights.cols != 1 or not weights.dense_host(weights.dtype):
            call[].x = x
            call[].y = y
            raise Error("ValueError: sample_weight and X have different numbers of rows")
        call[].weights = _host_rows(weights, at, n, ws)
    call[].row_index = MemberMatrix()
    var failure = String("")
    try:
        _ = _kernel_svm_member_whole(operation, address)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].row_index = index
    # read by address inside the operation above: named again so they outlive it
    _ = xs^
    _ = ys^
    _ = ws^
    _ = wide^
    if failure.byte_length() > 0:
        raise Error(failure)


def _fold_op(slot: _Slot, call: _Call, operation: Int, address: Int) raises:
    """An operation over the rows `call.row_index` of the WHOLE host X
    (core/member_fold_x.mojo), every one reading THE FOLD X WORD (lane
    vdf-scope-linear3): the queries (predict, decision, proba, score) through
    the resident entries' DeviceQueryX (svm/svm_resident_state.mojo
    `resident_query_x`), the fits through the fit entries' DeviceQueryX, and
    the one-vs-one pairs, the Platt folds and support_vectors_ through
    device takes of the slot (svm/svc_kernel_fit_run.mojo). 'precomputed' is
    refused (a row-only fold of a kernel matrix; the member answers no fold
    for it). y and the weights are taken bitwise through the index. Views
    restored before this returns or raises."""
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[UInt64]()
    var host_w = List[UInt64]()
    var estimator = _name(slot)
    if Int(slot[].params[1]) == SVC_KERNEL_PRECOMPUTED:
        # DESIGN (lane gs-fix-2): a 'precomputed' member reads its row index as the set reads it for a member
        # without MEMBER_CAN_ROW_INDEX (the CPU route): the rows of the host kernel matrix, y and the weights
        # gathered on the host, then the whole operation, so its checks and words are the door's. The set
        # asks the family's union (state 0 answers no kernel), which carries the row-index bit; the member
        # used to refuse here in its own words (test_member_class_weight on the L40S).
        _precomputed_rows(call, operation, address, estimator)
        return
    if not _route_fold(call):
        raise Error("TypeError: a " + estimator + " member reads a row index only on a GPU route with the device "
                    + "table and the x_prep store")
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if y.rows > 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_SCORE):
            if not y.dense_host(y.dtype) or y.rows != x.rows:
                raise Error("ValueError: X and y have different numbers of rows")
            call[].y = member_fold_take_into(y, fold, host_y)
        if weights.rows > 0:
            if weights.rows != x.rows or weights.cols != 1 or not weights.dense_host(weights.dtype):
                raise Error("ValueError: sample_weight and X have different numbers of rows")
            call[].weights = member_fold_take_into(weights, fold, host_w)
        call[].row_index = MemberMatrix()
        _ = _kernel_svm_member_whole(operation, address)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].row_index = index
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + estimator + " member's fold slot was not freed: " + String(close_error)
    _ = host_y^
    _ = host_w^
    if failure.byte_length() > 0:
        raise Error(failure)


def _kernel_svm_member_whole(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device,
        # 2026-12-09; was MEMBER_GIL_DOOR, fx-gil round 4): the RUN functions
        # (`svc_fit_run`, `svc_fit_finish_run`, `svc_gamma_run`, `svc_bounds_run`,
        # `svc_query_run`) are the ones the old door ran with the GIL released;
        # the helpers around them read the call's own words; the store has its
        # own lock; the resident fitted store (svm/svm_resident_state.mojo,
        # core/fitted_resident_store.mojo) has its lock word and leases; the
        # images' contexts are used only under the device-work lock. So its C
        # calls take no process lock.
        var common = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT
            | MEMBER_GIL_FREE)
        var svc = (MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE
            | MEMBER_CAN_CLASSIFIER)
        if call[].state == 0:
            if call[].param_count >= _PARAMS and call[].params:
                # Kind-exact from the NEW words: SVR has no classifier bits,
                # SVC with probability=False no predict_proba; coef_ (lane
                # mf-rfe7) with kernel='linear' only.
                var named = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
                if Int(named[unsafe_offset=1]) == _KERNEL_LINEAR:
                    common |= MEMBER_CAN_COEF
                if Int(named[unsafe_offset=1]) == KSVM_KERNEL_TANIMOTO:
                    # w2-core-b (csmoke_c.p3svm_tanimoto_case_width, 5 languages): kernel='tanimoto' takes X as
                    # fingerprint WORDS (MEMBER_X_FP_WORDS), by pointer, as the k-NN and GP fingerprint states do; a
                    # described uint8 X was converted to float32 by the C entry's admission and refused by `_fp_view`
                    common |= MEMBER_X_FP_WORDS
                if not _classifies(named[unsafe_offset=0]):
                    return common
                return common | svc if named[unsafe_offset=12] != 0.0 else (common | svc) & ~MEMBER_CAN_PREDICT_PROBA
            return common | svc | MEMBER_CAN_COEF
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if Int(slot[].params[1]) == _KERNEL_LINEAR:
            common |= MEMBER_CAN_COEF
        if slot[].fp_kernel == FP_TANIMOTO:
            common |= MEMBER_X_FP_WORDS  # (w2-core-b: as the NEW words' answer above)
        if not _svc(slot):
            return common
        # A fitted state answers from what it holds (an imported one may
        # carry probability); an unfitted one from its parameter word.
        var probable = slot[].probability if slot[].fitted else slot[].params[12] != 0.0
        return common | svc if probable else (common | svc) & ~MEMBER_CAN_PREDICT_PROBA
    if operation == MEMBER_OP_NEW:
        # seventeen words; SVC: and a class-weight tail (lane mf-adm3)
        var count = call[].param_count
        if not call[].params or (count != _PARAMS and count < _PARAMS + MEMBER_CW_HEAD):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kernel SVM member takes " + String(_PARAMS) + " parameters")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        var words = List[Float64](length=count, fill=0.0)
        for i in range(count):  # small-loop(the member's parameter words)
            words[i] = source[unsafe_offset=i]
        var kind = words[0]
        if kind != Float64(_KIND_SVC) and kind != Float64(_KIND_SVR) and kind != Float64(_KIND_NU_SVC) and (
                kind != Float64(_KIND_NU_SVR)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown kernel SVM member kind")
        if count != _PARAMS and kind != Float64(_KIND_SVC):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member takes " + String(_PARAMS) + " parameters")
        if words[6] <= 0.0:
            raise Error("ValueError: C must be positive, got " + String(words[6]))
        if kind >= Float64(_KIND_NU_SVC) and not (words[8] > 0.0 and words[8] <= 1.0):
            # libsvm check_parameter's test; a NaN fails it too
            raise Error("ValueError: nu must be in the range (0.0, 1.0], got " + String(words[8]))
        if kind == Float64(_KIND_NU_SVC) and words[6] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NuSVC has no C; its word 6 is 1")
        # The fingerprint kernel codes (KSVM_KERNEL_*; lane M-SVM): the state owns its fitted rows and the solver
        # reads their Gram matrix as the precomputed kernel. Once per construction.
        var fp_kernel = -1
        var code = Int(words[1])
        if code == KSVM_KERNEL_TANIMOTO or code == KSVM_KERNEL_MINMAX:
            fp_kernel = FP_TANIMOTO if code == KSVM_KERNEL_TANIMOTO else FP_MINMAX
            words[1] = Float64(SVC_KERNEL_PRECOMPUTED)
        elif code < 0 or code > SVC_KERNEL_PRECOMPUTED:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown kernel SVM kernel code " + String(code))
        call[].state = _mint(words^, fp_kernel)
        return 0
    if operation == MEMBER_OP_FREE:
        _release_slot(call[].state)  # the device lease and the state's lists are freed after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # With a state the state answers; without one the NEW words (kind,
        # probability, decision_function_shape) and `call.classes` do.
        var kind: Float64
        var k: Int
        var ovo: Bool
        var probable: Bool
        if call[].state != 0:
            var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            kind = held[].params[0]
            k = held[].classes if held[].fitted else call[].classes
            ovo = held[].params[13] != 0.0
            probable = held[].probability if held[].fitted else held[].params[12] != 0.0
        elif call[].param_count >= _PARAMS and call[].params:
            var named = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
            kind = named[unsafe_offset=0]
            k = call[].classes
            ovo = named[unsafe_offset=13] != 0.0
            probable = named[unsafe_offset=12] != 0.0
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kernel SVM member's OUTPUTS without a state needs its NEW words")
        var svc_kind = _classifies(kind)
        if not _served(svc_kind, probable, call[].flags):
            member_unsupported(_kind_name(kind), call[].flags)
        call[].out_cols = _outputs_of(svc_kind, k, ovo, call[].flags)
        call[].out_dtype = _dtype_of(svc_kind, k, ovo, call[].flags)
        call[].classes = k if svc_kind else 0
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT or ((operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_PREDICT_PROBA) and _svc(slot)):
        _predict(slot, call, operation)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def _dst_open(call: _Call, operation: Int, left: MemberHandedDst) raises:
    """THE DEVICE HAND-OFF's dst (lane w1041; core/member_handed_dst.mojo) of a prediction, always left on the device:
    what the per-row epilogue writes (an SVC's probabilities, the scores of several classes: svm/impl/svc_epilogue.mojo),
    the decisions of one machine (a binary SVC's, an SVR's: svm/impl/svc_impl.mojo `_svc_preds_out`; a given kernel
    matrix's too), the bias of a machine with no support row (svm/svm_resident_state.mojo `_svm_bias_decide`). Refused:
    an SVC's codes and predict_log_proba."""
    var slot = _STORE.state(call[].state)
    # the KSVM_Q_* bits are the family's own word, carried in `call.block` (module docstring), never the call's flags
    var w = KSVM_QUERY_WORDS - call[].block if call[].block <= KSVM_QUERY_WORDS else 0
    var log = (w & KSVM_Q_LOG) != 0
    var query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
    left.refuse(_name(slot), _svc(slot) and operation == MEMBER_OP_PREDICT, query or log)
    left.open_slot(call)


def kernel_svm_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of SVC and SVR (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            if left.given:
                _dst_open(call, operation, left)
            word = _kernel_svm_member(operation, address)
        finally:
            left.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def kernel_svm_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's kernel SVM member entry. One line in the SVM
    image's module initialization."""
    member_publish[MEMBER_FAMILY_KERNEL_SVM](mode, vendor, publisher, kernel_svm_member_v2)
