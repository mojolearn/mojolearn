# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SpectralClustering as a MEMBER (core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `spectral_member_v2`, named by the family's route rows
(spectral/member_route_rows_spectral.mojo). It runs the family's
existing typed RUN over the entries of the `DeviceRoute` it is handed:
`route.entry` is the FIT image's `spectral_native_api_v1` entry
(core/spectral_native_api.mojo `SpectralDriver`, the class's fit binding:
`_mojolearn_metrics` in the process default mode), `route.second` the
PREDICT image's `spectral_native_api_v1` entry (the class's predict binding:
the host binding of the estimator's route, else `_mojolearn_metrics` in the
estimator's mode) and `route.flags` that entry's capability word
(`SPECTRAL_CAP_*`), `route.third` the x_cluster image's
`spectral_assign_native_api_v1` entry (core/spectral_assignment_api.mojo
`SpectralAssignmentDriver`, read only for assign_labels 'discretize' /
'cluster_qr'). No other route slot is read. No kernel is touched.

Kind 1 (lane mf-member8): SpectralEmbedding, fit and export only (the
class has no transform and no predict), the stages of its own fit
(bindings/cfb_spectral_door.mojo `_se_execute`) on the same entries: the
dataset route on X ('nearest_neighbors'), or the n x n affinity read
('precomputed', square), built ('rbf' on `route.fifth`,
'precomputed_nearest_neighbors' on `route.fourth`), to the fit entry's
EMBED operation dense or as COO triples, with its refusals in its words.
NEW words (15): [0] 1, [1] 0, [2] n_components, [3] eigen_solver (0 None or
'arpack', 1 'lobpcg', 2 'amg'), [4] n_neighbors
(as given; auto below), [5] eigen_tol, [6] seed bits, [7] -1, [8] affinity
code, [9] 0, [10] gamma (as given; auto below), [11] dense fit entry,
[12] drop_first, [13] norm_laplacian, [14] 1 automatic n_neighbors
(max(n // 10, 1)) + 2 automatic gamma (1 / n_features); optionally (lane
typed-core-L4 wave 5b: the class's public fit and the function form
`spectral_embedding` are adapters over this kind) [15] the metrics-store
slot of the whole X in the caller's `resident()` scope (-1 none) and [16]
bits _SE_KEEP_KNN / _SE_NO_AFFINITY; FIT then also reads MEMBER_X_COO /
float64 'precomputed' words (`_se_given_x`) and fit_output
MEMBER_OP_TRANSFORM (the embedding written into `call.dst`). Blocks: the
embedding (`MEMBER_BLOCK_FAMILY + 1`), the built 'rbf' affinity
(`+ 7`), SCALARS [n_components_, n_neighbors_ (-1: none published),
n_features_in_ (-1: none published), gamma_ (-1: none)].

Kind 2: DiffusionMap, its bodies in spectral/diffmap_member.mojo (lane
N-SIGSPEC, pass 3; the module note there). Two forms of FIT over one EMBED
body: the Python door's (MEMBER_X_COO, lane L4d: the caller's COO triples,
the embedding and eigenvalues into the caller's `call.dst` / `call.y`, nothing
kept) and the C form (a dense n x n X; the state keeps `embedding` and
`eigenvalues`, exported as blocks FAMILY + 1 / + 2, read by the pseudotime
QUERY of MEMBER_OP_PREDICT, `diffmap_member.DIFFMAP_PSEUDOTIME`; IMPORT of
the two blocks). NEW words: kind 0's twelve-word layout, [0] 2, [2] n_comps,
[6] the seed's int64 bits, the rest 0 (a route word [11] is ignored).

Kind (MEMBER_OP_NEW word [0]): 0 SpectralClustering, every affinity its
fit admits, with or without prediction data (lane mf-clu6; the class's own
checks decide the rest at the caller's UNPACK). 'nearest_neighbors' runs the
dataset route on X; 'precomputed' reads X as the n x n affinity;
'rbf' builds the affinity on the x_decomp image's RBF cells (`route.fifth`)
and 'precomputed_nearest_neighbors' reads X as the n x n distance matrix and
builds the k-NN connectivity affinity on the preparation entry of the base
image (`route.fourth`), as `_sc_fit` does. A graph affinity goes to the fit
entry dense when that entry serves dense matrices (NEW word [11]), else as
the COO triples the same preparation entry counts and fills. predict
serves 'nearest_neighbors' and 'precomputed' fits kept with prediction data
(the class's rule); otherwise it is the class's own refusal.

MEMBER_OP_NEW parameters (Float64 words, 12): [0] 0, [1] n_clusters,
[2] n_components (resolved: n_clusters for None), [3] n_init,
[4] n_neighbors, [5] eigen_tol (positive; 'auto' refused at UNPACK, DEVIATION 890), [6] the seed as the BITS of
an int64 (`bitcast[DType.float64](Int64(seed))`, the class's own seed
rule), [7] assign_labels code (-1 'kmeans', 0 'discretize', 1 'cluster_qr'),
[8] affinity (0 'nearest_neighbors', 1 'precomputed', 2 'rbf',
3 'precomputed_nearest_neighbors'), [9] prediction_data (keep_state),
[10] gamma (the resolved `_gamma`; 'rbf' only), [11] 1 when the fit entry
serves a dense affinity (`SPECTRAL_CAP_DENSE`), and optionally (lane
typed-core-L4 wave 5) [12], bits: 1 = a 'precomputed' fit keeps no training
rows (the class's public door publishes the caller's own X as
affinity_matrix_; predict never reads them), 2 = eigen_solver 'lobpcg', 4 =
'amg' (without either the Lanczos, None and 'arpack').
A clusterer, not a classifier: `y` is not read at fit, `classes` is 0.

THE PUBLIC DOOR'S INPUT FORMS (lane typed-core-L4 wave 5; SpectralClustering's
public fit is an adapter over this member: providers/python/member_spectral_boundary_door.mojo
`spectral_public_fit`). A whole X may also be (`_given_x`): MEMBER_X_COO, the
stored COO triples of an exact sparse container ('precomputed': the COO route
over them, whatever the fit entry serves; 'precomputed_nearest_neighbors':
the k-NN affinity's sparse form, fused or on the preparation entry), or a
dense 'precomputed' X in float64 words on a fit entry without the dense
capability (the preparation entry's float64 count and fill, `_coo_triples`'
words). The dense and fused fit entries' refusal codes are named as the
class's `_sc_refusal` names them. PREDICT with `call.block` =
MEMBER_BLOCK_FAMILY + 1 and a `call.y` (queries x components, dense host float32) also writes the extended
embedding there (`_predict_embedding`).

Views: X dense row-major host float32, BORROWED (never copied at fit): the
fit entry reads the caller's words, and predict's Nystrom extension reads the
training rows through the same view, so THE CALLER KEEPS X ALIVE UNTIL THIS
STATE IS FREED OR REFITTED (the member ABI's view lifetime). MEMBER_OP_EXPORT
of the training block copies the rows into the state once (the class's own
fit copies them into `_fit_X` on every fit); from then on the state reads its
own copy. A model-selection fold fit on the metrics store whose predict entry reads that store
(SPECTRAL_CAP_DEV_QUERY, lane vdf-scope-cluster8) keeps the fold's rows as THE FITTED-ROWS SLOT instead: no
host gather; predict's k-NN search reads that slot (and a fold of queries taken there) on the device; the
first export of the rows block reads it home once and frees it. A HAND-OFF X (lane w1025, `_fit_sc_handed`) on a
GPU route is read on the device from its slot to the eigen-solve, whatever the affinity; a 'precomputed' state keeps
the slot the same way for affinity_matrix_, a 'nearest_neighbors' one for predict, and an affinity the fit builds stays
in a slot of its own until it is asked for (THE BUILT-AFFINITY SLOT, `_affinity_out`); such a state never borrows: over
host words it keeps its own copy. X is tested finite by the fit entry (kind 1: `_se_x_finite`, when the caller left it
to the member). A REFUSED FIT LEAVES THE LAST GOOD ONE (`_fit_kept`). A precomputed affinity that is not symmetric is
solved as its average with its transpose, with scikit-learn's warning (MEMBER_NOTICE_NOT_SYMMETRIC;
spectral/symmetric_cells.mojo). No sample weights, no row or
column index, no device-home view: refused in words.

Outputs: predict writes int32 labels (rows x 1): the nearest fitted k-means
centroid of each query's Nystrom embedding (the class's `predict`).
`call.fit_output = MEMBER_OP_PREDICT` writes the training labels in the fit
call (fit_predict, the class's labels_).

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
0 `MEMBER_BLOCK_FAMILY` int32 1 x rows, the training labels;
1 `MEMBER_BLOCK_FAMILY + 1` float32 rows x components, the embedding;
2 `MEMBER_BLOCK_FAMILY + 2` float32 1 x components, the eigenvalues;
3 `MEMBER_BLOCK_FAMILY + 3` float32 rows x components, the eigenvectors;
4 `MEMBER_BLOCK_FAMILY + 4` float32 1 x rows, the degree diagonal;
5 `MEMBER_BLOCK_FAMILY + 5` float32 clusters x components, the centroids;
6 `MEMBER_BLOCK_FAMILY + 6` float32 rows x features, the training rows
(the affinity X for 'precomputed'; 0 x features when a 'nearest_neighbors' or
'rbf' fit keeps no prediction data, and for 'precomputed_nearest_neighbors');
7 `MEMBER_BLOCK_SCALARS` float64 [n_components_, n_iter_assign_ (-1: none)];
8 `MEMBER_BLOCK_FAMILY + 7` float32 rows x rows, the built affinity ('rbf',
'precomputed_nearest_neighbors'; 0 x 0 otherwise).
By name only (lane M-XCL, pass 3): `MEMBER_BLOCK_FAMILY + 8` the class's
`affinity_matrix_` (the training block for 'precomputed', else block 8).
An import (lane SFIX-RESTORE) takes every block 0 to 8 in any order and
needs the scalars and the training row count (the training block's rows, else
the labels' count); with prediction data also blocks 2 to 5, and for
'nearest_neighbors' and 'rbf' the training rows. A state fit without prediction data
exports blocks 2 to 5 empty and restores to the labels, embedding and
affinity it was fit to (its predict is refused, as the class's).

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so an operation runs on its slot without the
store's lock (the lock covers mint, free and the handle lookup). A state on
an image with SPECTRAL_CAP_RESIDENT keeps its prediction state resident after
its first query (one upload per fitted state, as the class's resident lease),
released at its next fit, import or free. Serial by nature here: the store's
bookkeeping.
"""
from core.abi.abi_reads import MEMBER_READS_SQUARE, MEMBER_READS_FIT_LABELS
from std.memory import ArcPointer, bitcast, unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_DEVICE, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_IGNORES_Y
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_sparse import MEMBER_X_COO
from core.abi.abi_core import MEMBER_OP_TRANSFORM
from core.abi.abi_core import MEMBER_X_UNTESTED
from core.reference_query_admit import (
    reference_query_finite, reference_affinity_finite, reference_query_refuse, reference_affinity_refuse,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from cluster.resident_handle import resident_handle_keep, resident_handle_seen
from core.member_store import MemberStore
from x_cluster.spectral_assignment_api import (
    SpectralAssignmentDriver, SpectralAssignmentOutput, SpectralAssignmentRequest,
)
from spectral.spectral_native_api import (
    SpectralDriver, SpectralInput, SpectralStateView, SpectralFitOptions, SpectralFitRequest,
    SpectralQueryShape, SpectralQueryRequest, SpectralPrepareRequest, SpectralResidentQueryRequest,
    SPECTRAL_DATASET, SPECTRAL_CAP_RESIDENT,
)
from spectral.cfb_spectral_run import _DENSE_EMPTY, _DENSE_NEGATIVE
from spectral.cfb_spectral_run import _DENSE_NONFINITE, _sc_check_shape, _se_check_shape, spectral_eigenpairs_fit, _sc_refusal
from spectral.spectral_native_api import SpectralEmbeddingRequest, SpectralEmbeddingOptions
from spectral.spectral_native_api import SPECTRAL_DENSE, SPECTRAL_GRAPH
from spectral.spectral_member_kinds import SPECTRAL_KIND_DIFFMAP
from spectral.impl.sparse.solver.lanczos_types import SPECTRAL_SOLVER_AMG, SPECTRAL_SOLVER_LANCZOS, SPECTRAL_SOLVER_LOBPCG
# Kind 2's bodies (lane N-SIGSPEC, pass 3): DiffusionMap's two fit forms, pseudotime, export / import, outputs
from spectral.diffmap_member import (
    diffmap_fit_door, diffmap_fit, diffmap_pseudotime, diffmap_export, diffmap_import, DIFFMAP_PSEUDOTIME,
    DIFFMAP_SPARSE_LAYOUT_BIT,
)
from core.abi.abi_core import MEMBER_FAMILY_QUERY
from spectral.spectral_native_api import (
    SPECTRAL_KERNEL, SPECTRAL_KNN, SPECTRAL_KNN_REFUSED, SPECTRAL_CAP_AFFINITY, SPECTRAL_CAPABILITIES,
)
from spectral.spectral_native_api import SPECTRAL_DATASET_STORE, SPECTRAL_CAP_DEV_STORE, SPECTRAL_CAP_DEV_QUERY
from core.entry_table import EntryRef, entry_ref_mode, entry_ref_vendor, entry_ref_unresolved
from core.fold_x_word import fold_x_slot, fold_x_word
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,
)
from core.io.io_enter import MemberHanded
from core.io.io_columns import member_handoff_columns, member_identity_columns
from core.io.io_core import (
    member_handoff_finite, member_handoff_home, member_handoff_new, member_handoff_read, member_handoff_route,
    member_handoff_write_list, member_handoff_write_view, member_is_handoff, member_word_view, member_x_word,
)
from core.member_handed_dst import MemberHandedDst  # lane w1144: fit_transform's embedding, predict's labels in a slot
from core.member_predict_dst import MemberLeft
from core.abi.abi_core import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_not_symmetric import MEMBER_NOTICE_NOT_SYMMETRIC
from spectral.symmetric_host import symmetric_dense_average, symmetric_dense_host, symmetric_triples
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_DEV_ADOPT, XP_DEV_CREATE
from core.arena_cache_run import arena_cache_free, arena_store_read
from metrics.metrics_store_ref import metrics_store_find, METRICS_STORE_PREFIX
from core.member_scope_rows import MemberScopeRows, member_scope_rows_in, member_scope_rows_done_in
from core.abi.abi_core import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE
from spectral.spectral_preparation_api import (
    SpectralPreparationDriver, SpectralCOOCountRequest, SpectralCOOFillRequest, SpectralKNNRequest,
    SpectralAffinityStatus, SpectralCOOStorage,
)
from spectral.spectral_affinity_plan import SpectralRBFRequest, spectral_kernel_rows_host, spectral_rbf_affinity
from spectral.impl.spectral_predict_common import (
    spectral_is_kernel, spectral_kernel_affinity, spectral_kernel_needs_counts, spectral_kernel_negative,
    spectral_kernel_negative_rows, spectral_kernel_numbers, spectral_kernel_of, spectral_negative_entry,
    spectral_reads_rows,
)
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.family_cast_impl import family_max_f32, family_min_f32
from core.host_finite_scan import host_all_finite_f32
from x_decomp.descriptor_schema import XD_CAPABILITIES, XD_CAP_RESIDENT

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _EST = "SpectralClustering"
#: an 'rbf' fit whose affinity is not finite: its X is not (audit w1025a: it was refused for a precomputed affinity)
comptime _SC_NONFINITE_TEXT = "ValueError: mojolearn SpectralClustering: X contains NaN or infinity"
comptime _KIND_SPECTRAL = 0
comptime _WORDS = 12
comptime _KIND_EMBEDDING = 1   # lane mf-member8: SpectralEmbedding
comptime _SE_WORDS = 15
comptime _SE_EST = "SpectralEmbedding"
# Kind 2 (lane L4d, wave 6): DiffusionMap, fit only (the door's RUN moved: bindings/cfb_spectral_door.mojo
# `cfb_diffmap_operation`, recoverable at 742af83e5c); its word SPECTRAL_KIND_DIFFMAP is in the leaf
# spectral/spectral_member_kinds.mojo. See "Kind 2" in the module docstring.
comptime _DM_EST = "DiffusionMap"
#: Kind 1's NEW word [16] bits (lane typed-core-L4 wave 5b; 0 for every caller giving 15 words): keep the built
#: 'precomputed_nearest_neighbors' affinity as block 8 (the class's public affinity_matrix_), and build no
#: affinity block at all (the function form `spectral_embedding`: the fused route downloads none, as the old
#: function passed no output address).
comptime _SE_KEEP_KNN = 1
comptime _SE_NO_AFFINITY = 2
comptime _BLOCKS = 9
comptime _AFF_NN = 0
comptime _AFF_PRECOMPUTED = 1
comptime _AFF_RBF = 2
comptime _AFF_PNN = 3
comptime _BLOCK_LABELS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_EMBEDDING = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_EIGENVALUES = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_EIGENVECTORS = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_DIAGONAL = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_CENTROIDS = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_TRAINING = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_AFFINITY = MEMBER_BLOCK_FAMILY + 7
# lane M-XCL (pass 3): SpectralClustering's public `affinity_matrix_` (`_export`; by name only, export only)
comptime _BLOCK_AFFINITY_PUBLIC = MEMBER_BLOCK_FAMILY + 8
comptime _SCALARS = 2
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct SpectralMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    # Lane mf-member8: 0 SpectralClustering, 1 SpectralEmbedding (its two
    # flags and its automatic-setting word).
    var kind: Int
    var drop_first: Bool
    var norm_laplacian: Bool
    var automatic: Int
    var clusters: Int
    var components: Int
    var initializations: Int
    var neighbors: Int
    var tolerance: Float64
    var seed: Int
    var assignment: Int
    # the affinity word (spectral/impl/spectral_predict_common.mojo SPECTRAL_AFFINITY_*): from 4 a kernel, with its degree
    var affinity: Int
    var keep_state: Bool
    var gamma: Float64
    var coef0: Float64  # (lane w1289) the polynomial and sigmoid kernels' (kind 0's NEW word [14])
    var fit_dense: Bool
    # Lane typed-core-L4 wave 5: NEW word [12] bit 1 (kind 0, optional): a 'precomputed' fit keeps no training
    # rows (the public door publishes the caller's own X as affinity_matrix_; predict never reads them).
    var no_affinity_rows: Bool
    # Lane typed-core-L4 wave 5b, kind 1 (optional NEW words [15], [16]): the metrics-store slot of the whole X
    # the caller put into its `resident()` scope (-1: none; the dataset route only), and the public callers' bits
    # (_SE_KEEP_KNN, _SE_NO_AFFINITY).
    var se_store_slot: Int
    var se_flags: Int
    # eigen_solver (lane w709): SPECTRAL_SOLVER_LANCZOS (None, 'arpack'), SPECTRAL_SOLVER_LOBPCG or SPECTRAL_SOLVER_AMG
    var solver: Int
    # The affinity an 'rbf' / 'precomputed_nearest_neighbors' fit built: host words, or THE BUILT-AFFINITY SLOT of
    # `rows_store` it was built in (audit w1025a; -1: none), read home at its first export (`_own_affinity`).
    var affinity_values: List[Float32]
    var affinity_slot: Int
    # the last fit's notices (core/member_notices.mojo triples; audit w1025a)
    var notices: List[Float64]
    var fitted: Bool
    var rows: Int
    var features: Int
    # The training rows: the caller's borrowed X after a fit (`borrowed`,
    # alive until free or refit), else the state's own copy in `refs`.
    var borrowed: Int
    var refs: List[Float32]
    # The resident prediction state of a SPECTRAL_CAP_RESIDENT image (-1: none).
    var handle: Int
    # THE FITTED-ROWS SLOT (lane vdf-scope-cluster8): a fold fit on the metrics store keeps its training rows
    # there (-1: none; `refs` / `borrowed` then hold none), in the store `rows_store`.
    var rows_slot: Int
    var rows_store: EntryRef
    var labels: List[Int32]
    var embedding: List[Float32]
    # lane w1144: a SpectralEmbedding's fit_transform, or a SpectralClustering's fit_predict, into a slot keeps its embedding in
    # one of the state's own (one, or none for every other fit); `embedding` is then empty until a host reader asks
    # (`_embedding_host`). `labels_there`: the clustering's labels the same way (`_labels_host`)
    var there: List[ArcPointer[MemberLeft]]
    var labels_there: List[ArcPointer[MemberLeft]]
    var eigenvalues: List[Float32]
    var eigenvectors: List[Float32]
    var diagonal: List[Float32]
    var centroids: List[Float32]
    var scalars: List[Float64]

    def __init__(out self):
        self.kind = _KIND_SPECTRAL
        self.drop_first = True
        self.norm_laplacian = True
        self.automatic = 0
        self.clusters = 0
        self.components = 0
        self.initializations = 0
        self.neighbors = 0
        self.tolerance = 0.0
        self.seed = 0
        self.assignment = -1
        self.affinity = _AFF_NN
        self.keep_state = True
        self.gamma = 0.0
        self.coef0 = 0.0
        self.fit_dense = False
        self.no_affinity_rows = False
        self.se_store_slot = -1
        self.se_flags = 0
        self.solver = SPECTRAL_SOLVER_LANCZOS
        self.affinity_values = List[Float32]()
        self.affinity_slot = -1
        self.notices = List[Float64]()
        self.fitted = False
        self.rows = 0
        self.features = 0
        self.borrowed = 0
        self.refs = List[Float32]()
        self.handle = -1
        self.rows_slot = -1
        self.rows_store = entry_ref_unresolved()
        self.labels = List[Int32]()
        self.embedding = List[Float32]()
        self.there = List[ArcPointer[MemberLeft]]()
        self.labels_there = List[ArcPointer[MemberLeft]]()
        self.eigenvalues = List[Float32]()
        self.eigenvectors = List[Float32]()
        self.diagonal = List[Float32]()
        self.centroids = List[Float32]()
        self.scalars = List[Float64]()

    def trade(mut self, mut other: Self):
        """What a fit made, exchanged with `other`'s (the settings stay): `_fit_kept` sets the last fit aside with it."""
        swap(self.fitted, other.fitted)
        swap(self.rows, other.rows)
        swap(self.features, other.features)
        swap(self.borrowed, other.borrowed)
        swap(self.refs, other.refs)
        swap(self.handle, other.handle)
        swap(self.rows_slot, other.rows_slot)
        swap(self.affinity_slot, other.affinity_slot)
        swap(self.rows_store, other.rows_store)
        swap(self.labels, other.labels)
        swap(self.embedding, other.embedding)
        swap(self.there, other.there)
        swap(self.labels_there, other.labels_there)
        swap(self.eigenvalues, other.eigenvalues)
        swap(self.eigenvectors, other.eigenvectors)
        swap(self.diagonal, other.diagonal)
        swap(self.centroids, other.centroids)
        swap(self.affinity_values, other.affinity_values)
        swap(self.scalars, other.scalars)
        swap(self.notices, other.notices)

    def training_address(self) -> Int:
        if self.borrowed != 0:
            return self.borrowed
        return Int(self.refs.unsafe_ptr()) if len(self.refs) > 0 else 0

    def state_view(self) -> SpectralStateView:
        return SpectralStateView(Int(self.eigenvalues.unsafe_ptr()), Int(self.eigenvectors.unsafe_ptr()),
            Int(self.diagonal.unsafe_ptr()), Int(self.centroids.unsafe_ptr()))


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# SpectralMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock; THE FIRST-PREDICT RACE takes the same word through
# `lock_word()`). V4: the store became MemberStoreTable[SpectralMemberSlot] (generation / live moved from the slot to
# the store's cell); name and version moved together.
# V5 (lane w709): the slot's `solver`.
# V6 (audit w1025a): the slot's `affinity_slot` and `notices`.
# V7 (lane w1144): the slot's `there` and `labels_there`.
# V8 (lane w1289): the slot's `coef0`.
# V3 (audit XC, wave 6): SpectralMemberSlot gained `no_affinity_rows`, `se_flags`, `se_store_slot` this wave (THE
# RULE, core/shared_slot.mojo).
comptime _STORE = MemberStore[SpectralMemberSlot, "MojolearnSpectralMemberStoreV8", 8, "SpectralClustering", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[SpectralMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]


def _mint(words: _Words, count: Int) raises -> Int:
    """A new state holding the kind's NEW words (built here, outside the store's lock; a default state is clear,
    with no resident handle and no fitted-rows slot)."""
    var state = SpectralMemberSlot()
    state.clusters = Int(words[unsafe_offset=1])
    state.components = Int(words[unsafe_offset=2])
    state.initializations = Int(words[unsafe_offset=3])
    state.neighbors = Int(words[unsafe_offset=4])
    state.tolerance = words[unsafe_offset=5]
    state.seed = Int(bitcast[DType.int64](words[unsafe_offset=6]))
    state.assignment = Int(words[unsafe_offset=7])
    state.affinity = Int(words[unsafe_offset=8])
    state.keep_state = words[unsafe_offset=9] != 0.0
    state.gamma = words[unsafe_offset=10]
    state.fit_dense = words[unsafe_offset=11] != 0.0
    state.kind = Int(words[unsafe_offset=0])
    if state.kind == _KIND_EMBEDDING:
        state.drop_first = words[unsafe_offset=12] != 0.0
        state.norm_laplacian = words[unsafe_offset=13] != 0.0
        state.automatic = Int(words[unsafe_offset=14])
        if words[unsafe_offset=3] != 0.0:  # (1 'lobpcg', 2 'amg')
            state.solver = SPECTRAL_SOLVER_AMG if words[unsafe_offset=3] == 2.0 else SPECTRAL_SOLVER_LOBPCG
        if count > _SE_WORDS:
            state.se_store_slot = Int(words[unsafe_offset=15])
            state.se_flags = Int(words[unsafe_offset=16])
    elif count > _WORDS:
        state.no_affinity_rows = (Int(words[unsafe_offset=12]) & 1) != 0
        if (Int(words[unsafe_offset=12]) & 2) != 0:
            state.solver = SPECTRAL_SOLVER_LOBPCG  # lane w709
        elif (Int(words[unsafe_offset=12]) & 4) != 0:
            state.solver = SPECTRAL_SOLVER_AMG
        if count > _WORDS + 1:  # (lane w1289) a kernel's degree and coef0
            state.affinity = spectral_kernel_affinity(state.affinity, words[unsafe_offset=13])
            state.coef0 = words[unsafe_offset=14]
    return _STORE.mint(state^)


def _query_driver(call: _Call) -> SpectralDriver:
    return SpectralDriver(call[].route.second.call)


def _release_resident(mut held: SpectralMemberSlot, call: _Call) raises:
    """Release the resident prediction state `held` names, when a new fit
    replaced it, before an import, and at free."""
    if held.handle < 0:
        return
    var handle = held.handle
    held.handle = -1
    _query_driver(call).release(handle)


def _resident_keep(slot: _Slot, call: _Call, handle: Int) raises:
    """THE FIRST-QUERY RACE (cluster/resident_handle.mojo): the slot keeps this handle, or another thread's; the prediction
    state it does not keep is released at once."""
    var spare = resident_handle_keep(_STORE.lock_word(), Int(Pointer(to=slot[].handle)), handle)
    if spare >= 0:
        _query_driver(call).release(spare)


@always_inline
def _handle_seen(slot: _Slot) -> Int:
    return resident_handle_seen(Int(Pointer(to=slot[].handle)))


def _drop_slots(mut held: SpectralMemberSlot) raises:
    """Free THE FITTED-ROWS SLOT and THE BUILT-AFFINITY SLOT `held` names (a new fit that replaced them, an import, a
    free), each once, the second also when the first's release raises. The resident prediction state holds its own
    device copy, so it may stay."""
    var rows = held.rows_slot
    var affinity = held.affinity_slot
    held.rows_slot = -1
    held.affinity_slot = -1
    held.there = List[ArcPointer[MemberLeft]]()  # (its owner frees it)
    held.labels_there = List[ArcPointer[MemberLeft]]()
    try:
        if rows >= 0:
            arena_cache_free(held.rows_store, rows)
    finally:
        if affinity >= 0:
            arena_cache_free(held.rows_store, affinity)


def _drop_device(mut held: SpectralMemberSlot, call: _Call) raises:
    """Everything a fit left on the device (`_release_resident`, `_drop_slots`), whichever release raises."""
    try:
        _release_resident(held, call)
    finally:
        _drop_slots(held)


def _fit_kept(slot: _Slot, call: _Call) raises:
    """THE FIT of a SpectralClustering or SpectralEmbedding state, which THE LAST GOOD FIT outlives (audit w1025a: every
    refit cleared the state before the affinity's refusals, so a refused one lost the labels, the embedding and the kept
    slot that scikit-learn's estimator still has): it is set aside, a refused fit drops what it made on the device and
    puts it back, and a fit that is whole then frees it. A first fit exchanges empty fields, once."""
    var last = SpectralMemberSlot()
    slot[].trade(last)
    try:
        if slot[].kind == _KIND_EMBEDDING:
            _fit_se(slot, call)
        else:
            _fit(slot, call)
    except error:
        try:
            _drop_device(slot[], call)
        except:
            pass  # (the fit's own refusal is the answer; the store keeps the slot)
        slot[].trade(last)
        raise error^
    _drop_device(last, call)


def _query_store_ok(call: _Call) -> Bool:
    """The predict entry (`route.second`, capability word `route.flags`) reads the metrics store's slots
    (SPECTRAL_CAP_DEV_QUERY with SPECTRAL_CAP_RESIDENT) on the fit entry's image (the same (mode, vendor), so the
    same store and context): a fold fit may then keep its training rows as THE FITTED-ROWS SLOT."""
    var flags = call[].route.flags
    if (flags & SPECTRAL_CAP_DEV_QUERY) == 0 or (flags & SPECTRAL_CAP_RESIDENT) == 0:
        return False
    return (entry_ref_mode(call[].route.second) == entry_ref_mode(call[].route.entry)
        and entry_ref_vendor(call[].route.second) == entry_ref_vendor(call[].route.entry))


def _whole_x(call: _Call) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a SpectralClustering member reads no row or column index"
            + " (a fold is handed over as gathered host words)")
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a SpectralClustering member reads X as a dense host float32 view")


def _labels_out(call: _Call, rows: Int) raises:
    if not call[].dst.dense_host(MEMBER_I32):
        raise Error("TypeError: a SpectralClustering member writes the label buffer as a dense host int32 view")
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the label buffer holds " + String(rows) + " x 1 values")


def _preparation(call: _Call) -> SpectralPreparationDriver:
    return SpectralPreparationDriver(call[].route.fourth.call)


@fieldwise_init
struct _GivenCoo(ImplicitlyCopyable, Movable):
    """THE COO TRIPLES A CALLER GIVES (MEMBER_X_COO, lane typed-core-L4 wave 5):
    the addresses of its int32 rows, int32 columns and float32 values and
    their count, read once from the four words at `call.x.data`. `given`
    False: X is a dense view (every other caller)."""
    var given: Bool
    var rows: Int
    var columns: Int
    var values: Int
    var count: Int


def _given_coo(call: _Call) -> _GivenCoo:
    if (call[].flags & MEMBER_X_COO) == 0 or call[].row_index.rows > 0:
        return _GivenCoo(False, 0, 0, 0, 0)
    var words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
    return _GivenCoo(True, words[unsafe_offset=0], words[unsafe_offset=1], words[unsafe_offset=2], words[unsafe_offset=3])


def _rbf_affinity(slot: _Slot, call: _Call, n: Int, d: Int, x_addr: Int) raises:
    """`_rbf_affinity`: the state's n x n affinity by `spectral_rbf_affinity`
    (on the host the one pairwise kernel body's rbf cell, kernel_cells.mojo
    `rbf_rows_cell`; with a resident x_decomp entry its device sqdist -> scale
    -> exp cells, the same words for the gamma >= 0 admission allows; the
    resident word read from the entry's capabilities)."""
    var entry = call[].route.fifth.call
    var a: Array[Int, 0] = []
    var p: Array[Int, 0] = []
    var f: Array[Float64, 0] = []
    var capabilities = native_descriptor_call_fixed(entry, XD_CAPABILITIES, a, p, f)
    slot[].affinity_values = List[Float32](length=n * n, fill=0.0)
    spectral_rbf_affinity(entry, SpectralRBFRequest(x_addr, Int(slot[].affinity_values.unsafe_ptr()), n, d,
        slot[].gamma, (capabilities & XD_CAP_RESIDENT) != 0))


def _kernel_affinity(slot: _Slot, n: Int, d: Int, x_addr: Int) raises:
    """The state's n x n affinity by another kernel than 'rbf' (lane w1289), of a CPU library's fit: the one pairwise
    kernel body's cells across the host's cores. A device's fit entry builds it there (SPECTRAL_KERNEL); the chi-squared
    kernels' refusal of a negative row value is made by both in one text."""
    if spectral_kernel_needs_counts(slot[].affinity) and family_min_f32(_F32P(unsafe_from_address=x_addr), n * d) < 0:
        raise Error(spectral_kernel_negative_rows())
    slot[].affinity_values = List[Float32](length=n * n, fill=0.0)
    spectral_kernel_rows_host(x_addr, n, x_addr, n, d, spectral_kernel_of(slot[].affinity, _kernel_numbers(slot)),
        Int(slot[].affinity_values.unsafe_ptr()))
    # (the device's scan refuses the same three in the same order and text: `_kernel_refusal`)
    var cells = _F32P(unsafe_from_address=Int(slot[].affinity_values.unsafe_ptr()))
    if not host_all_finite_f32(cells, n * n):
        _kernel_refusal(slot[].affinity, _DENSE_NONFINITE)
    var least = family_min_f32(cells, n * n)
    if least == 0 and family_max_f32(cells, n * n) == 0:
        _kernel_refusal(slot[].affinity, _DENSE_EMPTY)
    if least < 0:
        _kernel_refusal(slot[].affinity, _DENSE_NEGATIVE)


@always_inline
def _kernel_numbers(slot: _Slot) -> Int:
    return spectral_kernel_numbers(slot[].gamma, slot[].coef0)


def _kernel_refusal(affinity: Int, n_out: Int) raises:
    """The dense and fused entries' refusal codes of an affinity that a kernel made, in words of its rows."""
    if affinity == _AFF_RBF:
        if n_out == _DENSE_NONFINITE:
            raise Error(_SC_NONFINITE_TEXT)
        return
    if n_out == _DENSE_EMPTY:  # ('linear' of rows of 0, 'additive_chi2' of rows that are one)
        raise Error("mojolearn SpectralClustering: the kernel of every two of the rows is 0: the graph has no edge")
    if n_out == _DENSE_NONFINITE or n_out == _DENSE_NEGATIVE:
        raise Error("mojolearn SpectralClustering: " + spectral_kernel_negative())


def _knn_affinity(slot: _Slot, call: _Call, n: Int, d: Int, x_addr: Int, coo: _GivenCoo) raises:
    """`_knn_affinity` of a dense precomputed distance matrix: the base
    image's `knn_affinity_f32` (connectivity, symmetrized), its refusals.
    `coo.given` (MEMBER_X_COO, lane typed-core-L4 wave 5): the distances are
    the caller's COO triples instead, read by the same entry's sparse form,
    as the class's `_knn_affinity` reads an exact sparse container."""
    if not coo.given and d != n:
        raise Error("mojolearn SpectralEmbedding: the precomputed distance matrix must be square")
    slot[].affinity_values = List[Float32](length=n * n, fill=0.0)
    if n == 0:
        return
    var k = slot[].neighbors
    var status = SpectralAffinityStatus()
    if coo.given:
        _preparation(call).knn(SpectralKNNRequest(0, coo.rows, coo.columns, coo.values,
            Int(slot[].affinity_values.unsafe_ptr()), status.address(), n, k, coo.count, True))
    else:
        _preparation(call).knn(SpectralKNNRequest(x_addr, 0, 0, 0, Int(slot[].affinity_values.unsafe_ptr()),
            status.address(), n, k, 0, False))
    _knn_status_refuse(status, k)


def _knn_status_refuse(status: SpectralAffinityStatus, k: Int) raises:
    """The k-NN affinity's three status words as the class's refusals (the base image's builder and the fit
    entry's fused builder write the same words)."""
    var code = Int(status.words[0])
    var bad_row = Int(status.words[1])
    var stored = Int(status.words[2])
    if code == 1:
        raise Error("mojolearn SpectralEmbedding: a precomputed distance is negative or NaN")
    if code == 2:
        raise Error("mojolearn SpectralEmbedding: row " + String(bad_row) + " of the precomputed graph has "
                    + String(stored) + " stored distances, fewer than n_neighbors=" + String(k))


def _fused_affinity(call: _Call, fit_dense: Bool) raises -> Bool:
    """Whether the FIT entry builds an 'rbf' / 'precomputed_nearest_neighbors' affinity on its own device and
    fits (or embeds) from it there (`SPECTRAL_CAP_AFFINITY` on a dense fit entry; lane vdf-misc4's estimator
    route, applied to the member by lane vdf-scope-cluster4): the n x n crosses once, into the state's affinity
    block. Was: built by the x_decomp (rbf) or base (knn) image into the state's host words and uploaded again
    by the fit entry. One metadata call per fit."""
    if not fit_dense:
        return False
    return (SpectralDriver(call[].route.entry.call).metadata(SPECTRAL_CAPABILITIES) & SPECTRAL_CAP_AFFINITY) != 0


def _coo(call: _Call, address: Int, n: Int, built: Bool, wide: Bool = False) raises -> SpectralCOOStorage:
    """The COO triples of the dense n x n affinity at `address` (the
    preparation entry's float32 nonzero count and fill; exact zeros dropped),
    then the class's refusals of the COO route in its order. `wide` (lane
    typed-core-L4 wave 5): `address` holds float64 words, counted and filled by
    the entry's float64 forms, as the class's `_coo_triples` reads a dense
    precomputed X on a fit entry without the dense capability."""
    var nnz = 0
    if n * n > 0:
        nnz = _preparation(call).count(SpectralCOOCountRequest(address, n * n, wide))
    var room = SpectralCOOStorage(nnz)
    if nnz > 0:
        var wrote = _preparation(call).fill(SpectralCOOFillRequest(address, Int(room.rows.unsafe_ptr()),
            Int(room.columns.unsafe_ptr()), Int(room.values.unsafe_ptr()), n, n, nnz, wide))
        if wrote != nnz:
            if wide:
                raise Error("RuntimeError: mojolearn SpectralClustering: nonzero_f64_fill wrote " + String(wrote)
                            + " of " + String(nnz) + " entries")
            raise Error("RuntimeError: mojolearn: nonzero_f32_fill wrote " + String(wrote) + " of "
                        + String(nnz) + " entries")
    _coo_refuse(Int(room.values.unsafe_ptr()), nnz, built)
    return room^


def _coo_input(coo: SpectralCOOStorage, n: Int) -> SpectralInput:
    """The triples `coo` as the fit entry's source: read through their addresses, so the caller names `coo` past the
    entry's call."""
    return SpectralInput(0, Int(coo.rows.unsafe_ptr()), Int(coo.columns.unsafe_ptr()), Int(coo.values.unsafe_ptr()),
        SPECTRAL_GRAPH, n, 0, len(coo.values))


def _coo_refuse(values: Int, nnz: Int, built: Bool) raises:
    """The class's refusals of the COO route, in its order, over `nnz`
    float32 values at `values` (moved out of `_coo`, lane typed-core-L4 wave
    5, so the triples a caller gives (MEMBER_X_COO) meet the same ones)."""
    if nnz == 0:
        if built:
            # `_dense_coo_span`'s refusal of an affinity it built with no entry.
            raise Error("mojolearn: rows is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) while"
                        + " a minimum of 1 is required.")
        raise Error("mojolearn SpectralClustering: the precomputed affinity matrix has no nonzero entries")
    if not host_all_finite_f32(_F32P(unsafe_from_address=values), nnz):
        if built:
            raise Error(_SC_NONFINITE_TEXT)
        raise Error("mojolearn SpectralClustering: the precomputed affinity "
                    + "matrix has a non-finite entry (the implemented path refuses "
                    + "it by name, because sqrt of a non-finite degree is a "
                    + "NaN and no NaN may reach a recorded value)")
    if family_min_f32(_F32P(unsafe_from_address=values), nnz) < 0:
        raise Error("mojolearn SpectralClustering: the precomputed affinity "
                    + "matrix has a negative entry (refused by name: sqrt of a "
                    + "negative degree is a NaN in cuVS too)")


def _fit(slot: _Slot, call: _Call) raises:
    """`_sc_fit`: the affinity's route (the dataset route on X, or the n x n
    affinity read or built, to the fit entry dense or as COO), its shape
    checks in the class's order, one fit entry call on the borrowed X
    (keeping the prediction state when asked), then the assignment entry for
    'discretize' / 'cluster_qr' (the class's 30 restarts, 20 iterations)."""
    if member_is_handoff(call[].x):
        _fit_sc_handed(slot, call)
        return
    if call[].row_index.rows == 0:
        if not _given_x(slot, call):
            _whole_x(call)
        _fit_rows(slot, call, call[].x.data, call[].x.rows, call[].x.cols, -1, List[Float32](), False,
            Optional[EntryRef]())
        return
    if (call[].flags & MEMBER_X_COO) != 0:
        raise Error("TypeError: a SpectralClustering member reads COO triples (MEMBER_X_COO) whole, no row index")
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a SpectralClustering member reads X as a dense host float32 view, no column index")
    # MEMBER_CAN_ROW_INDEX (lane vdf-scope-cluster4): the fold's rows. THE RESIDENT-STORE ROUTE: the dataset
    # affinity on a GPU fit entry with the store (SPECTRAL_CAP_DEV_STORE, the metrics image's store resolved from
    # the fit route's (mode, vendor)), the caller's scope with X's pin: the fold is taken on the device out of the
    # scope's one copy of X and the fit reads that slot. Gathered on the host cores otherwise. A state that keeps
    # its training rows for predict keeps THAT SLOT (lane vdf-scope-cluster8) when the predict entry reads the
    # store's slots (`_query_store_ok`: the Nystrom extension's k-NN search then reads the rows on the device);
    # it gathers them on the host cores only when the predict entry reads host rows.
    var store = _spectral_store(slot, call)
    var resident = Bool(store)
    var keeps = _keeps_rows(slot)
    var keep_slot = resident and keeps and _query_store_ok(call)
    var gathered = MemberScopeRows(0, 0, 0, False, List[Float32]())
    if not resident or (keeps and not keep_slot):
        gathered = member_scope_rows_in(call[], call[].route.entry, METRICS_STORE_PREFIX, False, _EST)
    # The gathered words move to the fit (a swap: the aggregate stays whole); their address is unchanged.
    var owned = List[Float32]()
    swap(owned, gathered.gathered)
    if not resident:
        _fit_rows(slot, call, gathered.source, gathered.rows, gathered.cols, -1, owned^, False,
            Optional[EntryRef]())
        return
    var taken = member_scope_rows_in(call[], store.value(), METRICS_STORE_PREFIX, True, _EST)
    var kept = False
    try:
        _fit_rows(slot, call, gathered.source, taken.rows, taken.cols, taken.source, owned^, keep_slot, store)
        kept = keep_slot
    finally:
        if not kept:
            member_scope_rows_done_in(store.value(), taken)


@always_inline
def _keeps_rows(slot: _Slot) -> Bool:
    """The state keeps its training rows for predict: prediction data of an affinity made of the rows themselves,
    'nearest_neighbors' (its search reads them) or 'rbf' (lane w1087: a new row's affinity is a cell of each)."""
    return slot[].keep_state and spectral_reads_rows(slot[].affinity)


def _handed_affinity(slot: _Slot, caps: Int) -> Bool:
    """The affinities whose WHOLE X, handed over in a slot (lane w1025), is read on the device from the slot to the
    eigen-solve: 'nearest_neighbors' (the dataset route over the slot: the neighbours search and the graph it hands on
    stay on the device), 'precomputed' (SPECTRAL_DENSE over the slot: the scan that refuses an empty, non-finite or
    negative affinity, the graph and its Laplacian), 'rbf' and 'precomputed_nearest_neighbors' (the fused routes)."""
    if slot[].affinity == _AFF_NN:
        return True
    if not slot[].fit_dense:
        return False
    if slot[].affinity == _AFF_PRECOMPUTED:
        return True
    return ((spectral_is_kernel(slot[].affinity) or slot[].affinity == _AFF_PNN) and (caps & SPECTRAL_CAP_AFFINITY) != 0)


def _reads_handed(slot: _Slot, call: _Call, caps: Int) -> Bool:
    """Whether a fit of this state on this route reads a hand-off X of `_handed_affinity` where it lies (`caps`: the
    fit entry's capability word). MEMBER_OP_CAPABILITIES answers it, so a fit over host words of such a state keeps its
    own copy of the rows it needs later (`_fit_rows`) and borrows nothing."""
    return ((caps & SPECTRAL_CAP_DEV_STORE) != 0 and _handed_affinity(slot, caps)
            and member_handoff_route(call[].route)
            and Bool(metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))))


def _fused_serves(slot: _Slot, pairs: Int, rows: Int, cols: Int) -> Bool:
    """Whether the fit of a hand-off X can run on the device whole: a fused affinity's route declines more eigenpairs or
    clusters than rows and a distance matrix that is not square, which the host form then refuses in its own order, given
    X's words once. The refusals of the dataset route and of a dense affinity read no word of X on the host."""
    if slot[].affinity == _AFF_NN or slot[].affinity == _AFF_PRECOMPUTED:
        return True
    return (slot[].clusters <= rows and spectral_eigenpairs_fit(pairs, rows)
            and (spectral_is_kernel(slot[].affinity) or cols == rows))


def _fit_sc_handed(slot: _Slot, call: _Call) raises:
    """The fit of a HAND-OFF X (lane w1025; core/member_device_io.mojo) by an affinity of `_handed_affinity`: its words
    into a slot of the metrics store, device to device, which the fit entry reads in place and tests there (the dataset
    route its rows, the dense scan the affinity, which a NaN or an infinity among 'rbf' rows reaches). A 'precomputed'
    fit KEEPS that slot as THE FITTED-ROWS SLOT (its `affinity_matrix_`, read home when it is asked for), and a
    'nearest_neighbors' or 'rbf' fit that keeps its prediction data (`_keeps_rows`) where the predict entry reads the
    store's slots (`_query_store_ok`, as a fold's; host rows otherwise); any other frees it."""
    var x = call[].x
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a SpectralClustering member reads a hand-off X whole (no row or column index)")
    if not _fused_serves(slot, slot[].components, x.rows, x.cols) or not _reads_handed(slot, call, SpectralDriver(
            call[].route.entry.call).metadata(SPECTRAL_CAPABILITIES)):
        var home = member_handoff_home(call[].route, x)
        var address = Int(home.unsafe_ptr())
        _fit_rows(slot, call, address, x.rows, x.cols, -1, home^, False, Optional[EntryRef]())
        return
    var store = metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))
    var keeps = _keeps_rows(slot)
    var keep = _query_store_ok(call) if keeps else (
        slot[].affinity == _AFF_PRECOMPUTED and not slot[].no_affinity_rows)
    var owned = List[Float32]()
    if keeps and not keep:
        owned = member_handoff_home(call[].route, x)
    var taken = xp_transport_call(store.value(), XP_DEV_ADOPT, List[Int](), [x.data, x.rows * x.cols])
    var kept = False
    try:
        _fit_rows(slot, call, 0, x.rows, x.cols, taken, owned^, keep, store)
        kept = keep
    finally:
        if not kept:
            arena_cache_free(store.value(), taken)


def _given_x(slot: _Slot, call: _Call) raises -> Bool:
    """Lane typed-core-L4 wave 5: whether a whole X is one of the forms only the class's public door hands
    over, as that door read it: COO triples (MEMBER_X_COO) of a 'precomputed' affinity or a
    'precomputed_nearest_neighbors' distance graph (an exact sparse container's stored buffers), or the float64
    words of a dense 'precomputed' affinity on a fit entry without the dense capability (`_coo_triples`'
    float64 count and fill). False: X is the dense host float32 view every other caller gives."""
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
        return False
    if (call[].flags & MEMBER_X_COO) != 0:
        if slot[].affinity != _AFF_PRECOMPUTED and slot[].affinity != _AFF_PNN:
            raise Error("TypeError: a SpectralClustering member reads COO triples (MEMBER_X_COO) for affinity"
                + " 'precomputed' and 'precomputed_nearest_neighbors' only")
        if call[].x.rows != call[].x.cols or call[].x.data == 0:
            raise Error("TypeError: a SpectralClustering member reads COO triples of a square matrix")
        return True
    return slot[].affinity == _AFF_PRECOMPUTED and not slot[].fit_dense and call[].x.dense_host(MEMBER_F64)


def _se_given_x(slot: _Slot, call: _Call) raises -> Bool:
    """Lane typed-core-L4 wave 5b, kind 1 (`_given_x`'s forms for SpectralEmbedding): whether a whole X is one
    the class's public adapter and the function form hand over, as the old `_se_execute` read it: COO triples
    (MEMBER_X_COO) of a 'precomputed' affinity or a 'precomputed_nearest_neighbors' distance graph (an exact
    sparse container's stored buffers), or the float64 words of a dense 'precomputed' affinity on a fit entry
    without the dense capability (`_coo_triples`' float64 count and fill). False: X is the dense host float32
    view every other caller gives."""
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
        return False
    if (call[].flags & MEMBER_X_COO) != 0:
        if slot[].affinity != _AFF_PRECOMPUTED and slot[].affinity != _AFF_PNN:
            raise Error("TypeError: a SpectralEmbedding member reads COO triples (MEMBER_X_COO) for affinity"
                + " 'precomputed' and 'precomputed_nearest_neighbors' only")
        if call[].x.rows != call[].x.cols or call[].x.data == 0:
            raise Error("TypeError: a SpectralEmbedding member reads COO triples of a square matrix")
        return True
    return slot[].affinity == _AFF_PRECOMPUTED and not slot[].fit_dense and call[].x.dense_host(MEMBER_F64)


def _store_affinity(slot: _Slot, caps: Int) -> Bool:
    """The affinities whose fit reads X from a metrics-store slot: the dataset route ('nearest_neighbors',
    SPECTRAL_DATASET_STORE), and 'rbf' when the fit entry builds it on its own device (the fused route,
    SPECTRAL_CAP_AFFINITY on a dense fit entry: `kernel_affinity_device` reads the slot word in place, lane
    vdf-scope-cluster8). 'precomputed' / 'precomputed_nearest_neighbors' read X as an n x n matrix, whose fold is
    a row AND column selection: a row index alone cannot name it, so they keep the caller's words."""
    if slot[].affinity == _AFF_NN:
        return True
    return spectral_is_kernel(slot[].affinity) and slot[].fit_dense and (caps & SPECTRAL_CAP_AFFINITY) != 0


def _spectral_store(slot: _Slot, call: _Call) -> Optional[EntryRef]:
    """The metrics image's resident store when a SpectralClustering fit may read a fold from it: an affinity of
    `_store_affinity`, a fit entry answering SPECTRAL_CAP_DEV_STORE, the caller's scope with X's pin, and the store
    published for the fit route's (mode, vendor) (core/metrics_store_ref.mojo)."""
    if slot[].kind != _KIND_SPECTRAL:
        return Optional[EntryRef]()
    if call[].scope == MEMBER_SCOPE_NONE or call[].pin == 0:
        return Optional[EntryRef]()
    try:
        var caps = SpectralDriver(call[].route.entry.call).metadata(SPECTRAL_CAPABILITIES)
        if (caps & SPECTRAL_CAP_DEV_STORE) == 0 or not _store_affinity(slot, caps):
            return Optional[EntryRef]()
    except:
        return Optional[EntryRef]()
    return metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))


def _affinity_out(slot: _Slot, n: Int, store: Optional[EntryRef]) raises -> Int:
    """Where a fused fit's n x n affinity is built for `affinity_matrix_`: THE BUILT-AFFINITY SLOT, made here in the
    store the fit reads X's slot from (audit w1025a: it came home at every such fit; now at its first export), or, for a
    fit over host words, the state's own list, filled by one download. The state owns the slot from here
    (`_fit_kept` frees it when the fit is refused)."""
    if store:
        slot[].rows_store = store.value()
        slot[].affinity_slot = xp_transport_call(store.value(), XP_DEV_CREATE, List[Int](), [n * n])
        return fold_x_word(slot[].affinity_slot)
    slot[].affinity_values = List[Float32](length=n * n, fill=0.0)
    return Int(slot[].affinity_values.unsafe_ptr())


def _uneven_dense(address: Int, n: Int, wide: Bool, mut average: List[Float32]) -> Bool:
    """Whether the caller's dense n x n affinity at `address` (float64 words with `wide`) is not symmetric, for a fit
    entry that reads it as triples (a CPU library's); `average` then holds 0.5 (A + A.T) (spectral/symmetric_host.mojo)."""
    var even = symmetric_dense_host[DType.float64](address, n) if wide else symmetric_dense_host[DType.float32](address, n)
    if not even:
        if wide:
            average = symmetric_dense_average[DType.float64](address, n)
        else:
            average = symmetric_dense_average[DType.float32](address, n)
    return not even


def _fit_rows(slot: _Slot, call: _Call, x_addr: Int, rows: Int, d: Int, store_slot: Int,
              var owned: List[Float32], keep_slot: Bool, rows_store: Optional[EntryRef]) raises:
    """The SpectralClustering fit over host rows at `x_addr` (`rows` x `d`: the caller's X, or a gathered fold
    whose words `owned` holds; 0 when only a slot holds the fold) or, for the dataset route, over slot
    `store_slot` of the metrics store `rows_store` (`>= 0`; SPECTRAL_DATASET_STORE: the same kernels on the same words).
    `keep_slot`: on success the state keeps `store_slot` as THE FITTED-ROWS SLOT, its training rows for predict (the
    caller frees it otherwise). The state holds no earlier fit here (`_fit_kept`)."""
    if call[].weights.rows > 0:
        raise Error("TypeError: SpectralClustering takes no sample_weight")
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        _labels_out(call, rows)
    elif output != 0:
        member_unsupported(_EST, output)
    var clusters = slot[].clusters
    var k = slot[].components
    var affinity = slot[].affinity
    var n = rows
    var coo = SpectralCOOStorage(0)
    var uneven = False  # a precomputed affinity that is not symmetric (audit w1025a; spectral/symmetric_cells.mojo)
    var source_input: SpectralInput
    var status = SpectralAffinityStatus()
    # Lane typed-core-L4 wave 5 (`_given_x`): the caller's COO triples (MEMBER_X_COO), or a dense 'precomputed'
    # X in float64 words; every other caller: neither.
    var given = _given_coo(call)
    var wide = affinity == _AFF_PRECOMPUTED and not given.given and call[].row_index.rows == 0 and (
        call[].x.dense_host(MEMBER_F64))
    var kernel = spectral_is_kernel(affinity)
    var fused = ((kernel or affinity == _AFF_PNN) and clusters <= n and spectral_eigenpairs_fit(k, n)
        and (kernel or (d == n and n > 0)) and _fused_affinity(call, slot[].fit_dense))
    if store_slot >= 0 and not (affinity == _AFF_NN or fused or (affinity == _AFF_PRECOMPUTED and slot[].fit_dense)):
        # the only case the fused route declines (`_store_affinity`, `_fused_serves`): this always refuses
        _sc_check_shape(clusters, n, k)
    # X as the fit entry reads it: its host words, or the word of its slot of the metrics store (lane w1025: the
    # n x n matrix of a hand-off too), read in place
    var x_word = fold_x_word(store_slot) if store_slot >= 0 else x_addr
    if fused:
        # The fit entry builds the affinity on its device into the state's block and fits from it there; a fold
        # in the metrics store is named by its negative X word (`kernel_affinity_device` reads it in place).
        var built = _affinity_out(slot, n, rows_store)
        if kernel:
            source_input = SpectralInput(x_word, 0, 0, _kernel_numbers(slot), SPECTRAL_KERNEL, n, d, affinity, built, 0, 0.0)
        elif given.given:
            # The class's fused route over the stored triples of a sparse distance graph (`_knn_admit`'s sparse
            # arm: no dense words).
            source_input = SpectralInput(0, given.rows, given.columns, given.values, SPECTRAL_KNN, n,
                slot[].neighbors, given.count, built, status.address(), 0.0)
        else:
            source_input = SpectralInput(x_word, 0, 0, 0, SPECTRAL_KNN, n, slot[].neighbors, 0, built, status.address(),
                0.0)
    elif affinity == _AFF_NN:
        _sc_check_shape(clusters, rows, k)
        if slot[].neighbors > rows:
            raise Error("mojolearn SpectralClustering: n_neighbors=" + String(slot[].neighbors)
                        + " exceeds n_samples=" + String(rows))
        if store_slot >= 0:
            source_input = SpectralInput(store_slot, 0, 0, 0, SPECTRAL_DATASET_STORE, rows, d, 0)
        else:
            source_input = SpectralInput(x_addr, 0, 0, 0, SPECTRAL_DATASET, rows, d, 0)
    else:
        var dense_address = x_word
        if affinity == _AFF_PRECOMPUTED:
            if rows != d:
                raise Error("mojolearn SpectralClustering: with affinity='precomputed', X "
                            + "must be a square affinity matrix or a SciPy sparse matrix, "
                            + "got shape (" + String(rows) + ", " + String(d) + ")")
        elif affinity == _AFF_RBF:
            _rbf_affinity(slot, call, rows, d, x_addr)
            dense_address = Int(slot[].affinity_values.unsafe_ptr())
        elif kernel:
            _sc_check_shape(clusters, n, k)  # (a device's fit entry declines these shapes alone: it goes no further here)
            _kernel_affinity(slot, rows, d, x_addr)
            dense_address = Int(slot[].affinity_values.unsafe_ptr())
        else:
            _knn_affinity(slot, call, rows, d, x_addr, given)
            dense_address = Int(slot[].affinity_values.unsafe_ptr())
        if affinity == _AFF_PRECOMPUTED and given.given:
            # The class's COO route over a sparse precomputed affinity's stored triples, whatever the fit
            # entry serves (`_sc_fit`: a sparse X never takes the dense entry): its refusals in its order, then
            # the shape check; the fit reads the caller's triples in place.
            _coo_refuse(given.values, given.count, False)
            _sc_check_shape(clusters, n, k)
            uneven = not symmetric_triples(given.rows, given.columns, given.values, given.count, n, coo)
            if uneven:
                source_input = _coo_input(coo, n)
            else:
                source_input = SpectralInput(0, given.rows, given.columns, given.values, SPECTRAL_GRAPH, n, 0,
                    given.count)
        elif slot[].fit_dense:
            _sc_check_shape(clusters, n, k)
            # (a caller's own matrix is tested symmetric in the entry's one pass; the word comes back in `status`)
            source_input = SpectralInput(dense_address, 0, 0, 0, SPECTRAL_DENSE, n, 0, 0, 0,
                status.address() if affinity == _AFF_PRECOMPUTED else 0)
        else:
            coo = _coo(call, dense_address, n, affinity != _AFF_PRECOMPUTED, wide)
            _sc_check_shape(clusters, n, k)
            if affinity == _AFF_PRECOMPUTED:
                var average = List[Float32]()
                uneven = _uneven_dense(dense_address, n, wide, average)
                if uneven:
                    coo = _coo(call, Int(average.unsafe_ptr()), n, False)
                _ = len(average)  # read through its address above
            source_input = _coo_input(coo, n)
    var keep = slot[].keep_state
    # (lane w1144) a fit_predict into a slot: the labels and the embedding they are made from stay on the device, in slots of
    # the state's own, read home at labels_' and embedding_'s first host reader. The fit entry labels the rows by k-means, or
    # makes no labels (address 0) where the assignment entry below does. A fit into host words pays three compares
    var handed = output == MEMBER_OP_PREDICT and call[].dst.data < 0
    var assigns = slot[].assignment >= 0
    var labels_word = 0
    var embedding_word: Int
    if handed:
        slot[].labels_there.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, 1, MEMBER_I32))))
        labels_word = member_x_word(slot[].labels_there[0][].slot.view())
        slot[].there.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, k))))
        embedding_word = member_x_word(slot[].there[0][].slot.view())
    else:
        slot[].embedding = List[Float32](length=n * k, fill=0.0)
        embedding_word = Int(slot[].embedding.unsafe_ptr())
        if not assigns:
            slot[].labels = List[Int32](length=n, fill=0)
            labels_word = Int(slot[].labels.unsafe_ptr())
    if keep:
        slot[].eigenvalues = List[Float32](length=k, fill=0.0)
        slot[].eigenvectors = List[Float32](length=n * k, fill=0.0)
        slot[].diagonal = List[Float32](length=n, fill=0.0)
        slot[].centroids = List[Float32](length=clusters * k, fill=0.0)
    var view = slot[].state_view() if keep else SpectralStateView(0, 0, 0, 0)
    var options = SpectralFitOptions(clusters, k, slot[].initializations, slot[].neighbors, slot[].tolerance,
        slot[].seed, keep, slot[].solver)
    var request = SpectralFitRequest(source_input, 0 if assigns else labels_word, embedding_word, view, options)
    var n_out = SpectralDriver(call[].route.entry.call).fit(request)
    _ = len(coo.values)  # the COO triples the fit read stay alive through it
    if fused and n_out == SPECTRAL_KNN_REFUSED:
        _knn_status_refuse(status, slot[].neighbors)
    if affinity == _AFF_PRECOMPUTED and status.words[0] != 0:
        uneven = True
    _ = status^
    if fused or source_input.route == SPECTRAL_DENSE:
        # The dense and fused entries' refusal codes, named as the class's `_sc_fit` names them
        # (`_sc_refusal`, after the k-NN refusal; lane typed-core-L4 wave 5: was the RuntimeError below).
        if kernel:
            _kernel_refusal(affinity, n_out)
        _sc_refusal(n_out, _EST)
    if n_out != k:
        raise Error("RuntimeError: mojolearn SpectralClustering: the kernel returned " + String(n_out) + " "
                    + "embedding columns where " + String(k) + " were expected")
    var iterations = -1
    if assigns:
        var assign = SpectralAssignmentRequest(embedding_word, n * k, n, k,
            slot[].assignment, slot[].seed, 30, 20)
        var result = SpectralAssignmentOutput()
        SpectralAssignmentDriver(call[].route.third.call).assign(assign, result, labels_word)  # (0: host labels)
        if not handed and len(result.storage[0].labels) != n:
            raise Error("RuntimeError: mojolearn SpectralClustering: the assignment returned "
                        + String(len(result.storage[0].labels)) + " labels where " + String(n) + " were expected")
        if slot[].assignment == 0:
            iterations = result.storage[0].iterations
        swap(slot[].labels, result.storage[0].labels)
        _ = result^
    var scalars: List[Float64] = [Float64(k), Float64(iterations)]
    slot[].scalars = scalars^
    slot[].rows = n
    slot[].features = d
    # The training rows the state keeps: the X of an affinity made of its rows
    # with prediction data (`_keeps_rows`), a precomputed X (its `affinity_matrix_`) unless the caller
    # publishes its own (NEW word [12]) or gave it as COO triples or float64
    # words (lane typed-core-L4 wave 5: no address of those is kept).
    var keeps_rows = _keeps_rows(slot) or (
        affinity == _AFF_PRECOMPUTED and not slot[].no_affinity_rows and not given.given and not wide)
    if keeps_rows and keep_slot and store_slot >= 0:
        # THE FITTED-ROWS SLOT: the fold's rows stay on the device; nothing is borrowed or copied.
        slot[].rows_slot = store_slot
        slot[].rows_store = rows_store.value()
        slot[].borrowed = 0
    elif keeps_rows and len(owned) > 0:
        # A gathered fold: the state owns its training rows (nothing is borrowed past the call).
        slot[].refs = owned^
        slot[].borrowed = 0
    else:
        slot[].borrowed = x_addr if keeps_rows else 0
        if keeps_rows and _reads_handed(slot, call, SpectralDriver(
                call[].route.entry.call).metadata(SPECTRAL_CAPABILITIES)):
            # (lane w1025) a state whose fit may be handed a slot answers no MEMBER_BORROWS_FIT, so it owns its rows
            # when the fit returns: the one copy MEMBER_EXPORT_OWN was sent for after every such fit
            _own_refs(slot)
    if uneven:
        member_notice_add(slot[].notices, MEMBER_NOTICE_NOT_SYMMETRIC)
    slot[].fitted = True
    if handed:
        # the state's labels into the caller's slot: one device copy of 32-bit words
        member_handoff_columns(call[].route, slot[].labels_there[0][].slot.view(), member_identity_columns(1),
                               member_word_view(call[].dst.data, n, 1), 0, 1.0)
    elif output == MEMBER_OP_PREDICT:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=call[].dst.data), src=slot[].labels.unsafe_ptr(), count=n)


def _se_coo(call: _Call, address: Int, n: Int, precomputed: Bool, wide: Bool = False) raises -> SpectralCOOStorage:
    """Lane mf-member8: `_se_execute`'s COO route of a dense n x n affinity
    (the preparation entry's nonzero count and fill), its refusals in its
    words: an empty built affinity (`_dense_coo_span`), an empty given one,
    then (precomputed only: an 'rbf' affinity is finite and >= 0 by
    construction) a non-finite or negative entry. `wide` (lane typed-core-L4
    wave 5b): `address` holds the float64 words of a dense 'precomputed' X,
    counted and filled by the entry's float64 forms, as the class's
    `_coo_triples` read one on a fit entry without the dense capability."""
    var nnz = 0
    if n * n > 0:
        nnz = _preparation(call).count(SpectralCOOCountRequest(address, n * n, wide))
    var room = SpectralCOOStorage(nnz)
    if nnz > 0:
        var wrote = _preparation(call).fill(SpectralCOOFillRequest(address, Int(room.rows.unsafe_ptr()),
            Int(room.columns.unsafe_ptr()), Int(room.values.unsafe_ptr()), n, n, nnz, wide))
        if wrote != nnz:
            if wide:
                raise Error("RuntimeError: mojolearn SpectralEmbedding: nonzero_f64_fill wrote " + String(wrote)
                            + " of " + String(nnz) + " entries")
            raise Error("RuntimeError: mojolearn: nonzero_f32_fill wrote " + String(wrote) + " of "
                        + String(nnz) + " entries")
    if nnz == 0 and not precomputed:
        raise Error("mojolearn: rows is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) while"
                    + " a minimum of 1 is required.")
    if precomputed:
        _se_coo_refuse(Int(room.values.unsafe_ptr()), nnz)
    return room^


def _se_coo_refuse(values: Int, nnz: Int) raises:
    """`_se_execute`'s refusals of a 'precomputed' affinity's COO entries, in its order and words (moved out of
    `_se_coo`, lane typed-core-L4 wave 5b, so the triples a caller gives, MEMBER_X_COO, meet the same ones): no
    entry, a non-finite entry, a negative entry."""
    if nnz == 0:
        raise Error("mojolearn SpectralEmbedding: the precomputed affinity matrix has no nonzero entries")
    if not host_all_finite_f32(_F32P(unsafe_from_address=values), nnz):
        raise Error("mojolearn SpectralEmbedding: the precomputed affinity matrix has a non-finite entry")
    if family_min_f32(_F32P(unsafe_from_address=values), nnz) < 0:
        raise Error("mojolearn SpectralEmbedding: the precomputed affinity "
                    + "matrix has a negative entry (refused by name: sqrt of a "
                    + "negative degree is a NaN)")


def _se_store(slot: _Slot, call: _Call) -> Optional[EntryRef]:
    """`_spectral_store` for a SpectralEmbedding fit: the dataset affinity ('nearest_neighbors', lane
    vdf-scope-cluster6) and the device-built 'rbf' affinity (lane vdf-scope-cluster8) read from the metrics image's
    resident store (`_store_affinity`)."""
    if call[].scope == MEMBER_SCOPE_NONE or call[].pin == 0:
        return Optional[EntryRef]()
    return _se_store_read(slot, call)


def _se_store_read(slot: _Slot, call: _Call, whole: Bool = False) -> Optional[EntryRef]:
    """The metrics image's store when a SpectralEmbedding fit of this affinity reads X from a slot of it: a fold's
    (`_se_store`), or (`whole`) a hand-off X's (lane w925a, `_fit_se_handed`), an n x n matrix included
    (`_handed_affinity`, lane w1025)."""
    if slot[].kind != _KIND_EMBEDDING:
        return Optional[EntryRef]()
    try:
        var caps = SpectralDriver(call[].route.entry.call).metadata(SPECTRAL_CAPABILITIES)
        if (caps & SPECTRAL_CAP_DEV_STORE) == 0 or not (
                _handed_affinity(slot, caps) if whole else _store_affinity(slot, caps)):
            return Optional[EntryRef]()
    except:
        return Optional[EntryRef]()
    return metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))


def _se_tests_x(slot: _Slot, call: _Call) -> Bool:
    """Whether a SpectralEmbedding fit owes X its finite test (lane w925a): the caller left it to the member
    (MEMBER_X_UNTESTED, which the class's fit through the C library sends) and X is rows of data. A precomputed matrix is
    refused by the affinity's own tests."""
    return ((call[].flags & MEMBER_X_UNTESTED) != 0 and (call[].flags & MEMBER_X_COO) == 0
            and (slot[].affinity == _AFF_NN or slot[].affinity == _AFF_RBF))


def _se_x_finite(slot: _Slot, call: _Call) raises -> Bool:
    """`_se_tests_x`' test, made where X lies: a hand-off X on the device, host words by one parallel scan; the refusal in
    the words of the function form (spectral/fn_entry.mojo). (SpectralClustering's X is tested by its fit entry: the
    dataset route its rows, the dense scan the affinity a NaN or an infinity among 'rbf' rows reaches.) True: X was
    tested and is finite, which `_fit_se_rows` tells the dataset route, so that it makes no second test."""
    if not _se_tests_x(slot, call):
        return False
    if member_is_handoff(call[].x):
        if member_handoff_finite(call[].route, call[].x):
            return True
    elif not call[].x.dense_host(MEMBER_F32):
        return False
    elif host_all_finite_f32(_F32P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols):
        return True
    if slot[].affinity == _AFF_RBF:
        raise Error("ValueError: X: input must be finite; NaN/inf are unsupported")
    raise Error("ValueError: mojolearn SpectralEmbedding: X contains NaN or infinity")


def _fit_se_handed(slot: _Slot, call: _Call) raises:
    """The fit of a HAND-OFF X (lane w925a; core/member_device_io.mojo), answered by an affinity whose fit reads the
    metrics store: its finite test on the device before the state changes, its words into a slot of that store device to
    device (as `_predict` takes its queries), the fold's fit over it, the slot freed. A fused affinity's fit that its
    route declines (`_fused_serves`) is refused by the host form, which is given X's words once. An n x n matrix
    (lane w1025) is tested by the affinity's own refusals on the device."""
    var x = call[].x
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a SpectralEmbedding member reads a hand-off X whole (no row or column index)")
    var tested = _se_x_finite(slot, call)
    var store = _se_store_read(slot, call, True)
    var pairs = slot[].components + 1 if slot[].drop_first else slot[].components
    if not _fused_serves(slot, pairs, x.rows, x.cols):
        store = Optional[EntryRef]()
    var home = List[Float32]()
    var taken = -1
    try:
        if store:
            taken = xp_transport_call(store.value(), XP_DEV_ADOPT, List[Int](), [x.data, x.rows * x.cols])
            call[].x = MemberMatrix(0, x.rows, x.cols)
        else:
            home = member_handoff_home(call[].route, x)
            call[].x = MemberMatrix(Int(home.unsafe_ptr()), x.rows, x.cols)
        _fit_se_rows(slot, call, taken, store, tested)
    finally:
        call[].x = x
        if taken >= 0:
            arena_cache_free(store.value(), taken)
    _ = len(home)  # read by the fit through its address


def _fit_se(slot: _Slot, call: _Call) raises:
    """`SpectralEmbedding.fit(X)` over the whole X, or (MEMBER_CAN_ROW_INDEX, lane vdf-scope-cluster6) over a
    model-selection fold: taken on the device out of the scope's one copy of X when the affinity is the dataset
    route and the fit entry reads the metrics store (SPECTRAL_DATASET_STORE), else gathered on the host cores.
    The state owns its embedding: nothing points into the fold after the call."""
    if member_is_handoff(call[].x):
        _fit_se_handed(slot, call)
        return
    var tested = _se_x_finite(slot, call)
    if call[].row_index.rows == 0:
        # A whole X; inside the caller's `resident()` scope the dataset route reads its metrics-store slot (NEW
        # word [15], the class's `_se_scope_slot`; -1 for every other caller): a copy of this X.
        _fit_se_rows(slot, call, slot[].se_store_slot, Optional[EntryRef](), tested)
        return
    if (call[].flags & MEMBER_X_COO) != 0:
        raise Error("TypeError: a SpectralEmbedding member reads COO triples (MEMBER_X_COO) whole, no row index")
    if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a SpectralEmbedding member reads X as a dense host float32 view, no column index")
    var x = call[].x
    var index = call[].row_index
    var store = _se_store(slot, call)
    var failure = String("")
    if store:
        var taken = member_scope_rows_in(call[], store.value(), METRICS_STORE_PREFIX, True, _SE_EST)
        try:
            call[].x = MemberMatrix(0, taken.rows, taken.cols)
            call[].row_index = MemberMatrix()
            _fit_se_rows(slot, call, taken.source, store, tested)  # (rows of the scope's copy of this X)
        except error:
            failure = String(error)
        call[].x = x
        call[].row_index = index
        member_scope_rows_done_in(store.value(), taken)
    else:
        var gathered = member_scope_rows_in(call[], call[].route.entry, METRICS_STORE_PREFIX, False, _SE_EST)
        try:
            call[].x = MemberMatrix(gathered.source, gathered.rows, gathered.cols)
            call[].row_index = MemberMatrix()
            _fit_se_rows(slot, call, -1, Optional[EntryRef](), tested)
        except error:
            failure = String(error)
        call[].x = x
        call[].row_index = index
        _ = gathered.rows  # the gathered rows stay alive through the fit
    if failure.byte_length() > 0:
        raise Error(failure)


def _fit_se_rows(slot: _Slot, call: _Call, store_slot: Int, rows_store: Optional[EntryRef], tested: Bool) raises:
    """Lane mf-member8: `SpectralEmbedding.fit(X)` (bindings/cfb_spectral_door.mojo
    `_se_execute`): the affinity's route and shape checks in its order, one
    EMBED call of the fit entry (`route.entry`), the embedding and the
    attributes its fit publishes kept (SCALARS). `store_slot >= 0`: the rows are that slot of the metrics store
    (the same kernels on the same words; `call.x` then names only the rows' shape), and `rows_store` that store, where a
    published affinity is built and stays (`_affinity_out`; none for the class's own scope slot). The state holds no
    earlier fit here (`_fit_kept`). `tested`: `_se_x_finite` found these rows finite; the dataset route is told so.

    Lane typed-core-L4 wave 5b (the class's public fit and the function form `spectral_embedding` are adapters
    over this kind; defaults unchanged for every caller giving 15 NEW words): X may be one of the forms only
    they hand over (`_se_given_x`: COO triples, MEMBER_X_COO; float64 words of a dense 'precomputed' X); the
    fused route is taken only where the old door's `_se_device_affinity` took it (it declined, and the former
    route then refused, when the eigenpairs do not fit); the dense and fused embeddings' refusal codes are named
    (`_sc_refusal`, as `_se_execute`); `fit_output` MEMBER_OP_TRANSFORM writes the embedding straight into
    `call.dst` (rows x n_components float32; the state then keeps none: the function form's one output, as the
    old function wrote its fresh array); NEW word [16] keeps the k-NN affinity (_SE_KEEP_KNN) or builds no
    affinity block (_SE_NO_AFFINITY)."""
    var given = _GivenCoo(False, 0, 0, 0, 0)
    var wide = False
    if store_slot < 0:
        if _se_given_x(slot, call):
            given = _given_coo(call)
            wide = not given.given
        else:
            _whole_x(call)
    if call[].weights.rows > 0:
        raise Error("TypeError: SpectralEmbedding takes no sample_weight")
    var output = call[].fit_output
    if output != 0 and output != MEMBER_OP_TRANSFORM:
        member_unsupported(_SE_EST, output)
    var no_affinity = (slot[].se_flags & _SE_NO_AFFINITY) != 0
    var keep_knn = (slot[].se_flags & _SE_KEEP_KNN) != 0
    var rows = call[].x.rows
    var d = call[].x.cols
    var k = slot[].components
    var n_lanczos = k + 1 if slot[].drop_first else k
    var affinity = slot[].affinity
    var auto_neighbors = (slot[].automatic & 1) != 0
    var auto_gamma = (slot[].automatic & 2) != 0
    # The class publishes the 'rbf' affinity (affinity_matrix_), and the k-NN one when asked (_SE_KEEP_KNN); the function
    # form keeps none (_SE_NO_AFFINITY).
    var publishes = not no_affinity and (affinity == _AFF_RBF or (affinity == _AFF_PNN and keep_knn))
    var uneven = False  # a precomputed affinity that is not symmetric (`_fit_rows`)
    var n = rows
    var neighbors_out = -1
    var features_out = -1
    var gamma_out = -1.0
    var coo = SpectralCOOStorage(0)
    var source_input: SpectralInput
    var neighbors_word = 0
    var status = SpectralAffinityStatus()
    # The fused route where `_se_device_affinity` took it: n > 0 and the eigenpairs fit (else it declined and the
    # former route refused in its own order: the affinity's refusals, then `_se_check_shape`).
    var fused = ((affinity == _AFF_RBF or affinity == _AFF_PNN) and n > 0 and spectral_eigenpairs_fit(n_lanczos, n)
        and (affinity == _AFF_RBF or d == n) and _fused_affinity(call, slot[].fit_dense))
    if store_slot >= 0 and not (affinity == _AFF_NN or fused or (affinity == _AFF_PRECOMPUTED and slot[].fit_dense)):
        raise Error("mojolearn: internal error (please report it): a SpectralEmbedding X on the metrics store serves the dataset route and the"
            + " affinities the fit entry reads or builds on its device only")
    # X as the fit entry reads it (`_fit_rows`): its host words, or the word of its slot, read in place
    var x_word = fold_x_word(store_slot) if store_slot >= 0 else call[].x.data
    if fused:
        # The fit entry builds the affinity on its device and embeds from it there (lane vdf-misc4's
        # `_se_execute` route); a published one goes where `_affinity_out` says, any other nowhere (address 0; audit
        # w1025a: a k-NN affinity no one asked for came home and was dropped).
        _se_check_shape(k, n, n_lanczos)
        neighbors_out = max(n // 10, 1) if auto_neighbors else slot[].neighbors
        var affinity_out = _affinity_out(slot, n, rows_store) if publishes else 0
        if affinity == _AFF_RBF:
            var gamma = 1.0 / Float64(d) if auto_gamma else slot[].gamma
            gamma_out = gamma
            features_out = d
            source_input = SpectralInput(x_word, 0, 0, spectral_kernel_numbers(gamma, 0.0), SPECTRAL_KERNEL, n, d, affinity,
                affinity_out, 0, 0.0)
        elif given.given:
            # A sparse distance graph's stored triples (`_knn_admit`'s sparse arm: no dense words).
            source_input = SpectralInput(0, given.rows, given.columns, given.values, SPECTRAL_KNN, n, neighbors_out,
                given.count, affinity_out, status.address(), 0.0)
        else:
            source_input = SpectralInput(x_word, 0, 0, 0, SPECTRAL_KNN, n, neighbors_out, 0,
                affinity_out, status.address(), 0.0)
    elif affinity == _AFF_NN:
        _se_check_shape(k, n, n_lanczos)
        var neighbors = max(n // 10, 1) if auto_neighbors else slot[].neighbors
        if neighbors > n:
            raise Error("mojolearn SpectralEmbedding: n_neighbors=" + String(neighbors) + " "
                        + "exceeds n_samples=" + String(n))
        neighbors_out = neighbors
        neighbors_word = neighbors
        features_out = d
        var said = 1 if tested else 0
        if store_slot >= 0:
            source_input = SpectralInput(store_slot, 0, 0, 0, SPECTRAL_DATASET_STORE, rows, d, 0, 0, said)
        else:
            source_input = SpectralInput(call[].x.data, 0, 0, 0, SPECTRAL_DATASET, rows, d, 0, 0, said)
    else:
        var dense_address = x_word
        if affinity == _AFF_PNN:
            var saved = slot[].neighbors
            slot[].neighbors = max(n // 10, 1) if auto_neighbors else saved
            _knn_affinity(slot, call, rows, d, call[].x.data, given)
            slot[].neighbors = saved
            dense_address = Int(slot[].affinity_values.unsafe_ptr())
        elif affinity == _AFF_PRECOMPUTED:
            # The class's square check (`_se_execute`), for the dense and the COO route alike (given triples are
            # square by `_se_given_x`).
            if rows != d:
                raise Error("mojolearn SpectralEmbedding: with affinity='precomputed', X "
                            + "must be a square affinity matrix or a SciPy sparse matrix, "
                            + "got shape (" + String(rows) + ", " + String(d) + ")")
        else:
            var gamma = 1.0 / Float64(d) if auto_gamma else slot[].gamma
            gamma_out = gamma
            features_out = d
            var kept = slot[].gamma
            slot[].gamma = gamma
            _rbf_affinity(slot, call, rows, d, call[].x.data)
            slot[].gamma = kept
            dense_address = Int(slot[].affinity_values.unsafe_ptr())
        neighbors_out = max(n // 10, 1) if auto_neighbors else slot[].neighbors
        if affinity == _AFF_PRECOMPUTED and given.given:
            # A sparse 'precomputed' affinity's stored triples (`_coo_triples`' sparse arm): the COO route
            # whatever the fit entry serves, `_se_execute`'s refusals in its order, the fit reading them in place.
            _se_coo_refuse(given.values, given.count)
            _se_check_shape(k, n, n_lanczos)
            uneven = not symmetric_triples(given.rows, given.columns, given.values, given.count, n, coo)
            if uneven:
                source_input = _coo_input(coo, n)
            else:
                source_input = SpectralInput(0, given.rows, given.columns, given.values, SPECTRAL_GRAPH, n, 0,
                    given.count)
        elif slot[].fit_dense:
            _se_check_shape(k, n, n_lanczos)
            # (the symmetry of a caller's own matrix, as `_fit_rows` asks it)
            source_input = SpectralInput(dense_address, 0, 0, 0, SPECTRAL_DENSE, n, 0, 0, 0,
                status.address() if affinity == _AFF_PRECOMPUTED else 0)
        else:
            coo = _se_coo(call, dense_address, n, affinity == _AFF_PRECOMPUTED, wide)
            _se_check_shape(k, n, n_lanczos)
            if affinity == _AFF_PRECOMPUTED:
                var average = List[Float32]()
                uneven = _uneven_dense(dense_address, n, wide, average)
                if uneven:
                    coo = _se_coo(call, Int(average.unsafe_ptr()), n, True)
                _ = len(average)  # read through its address above
            source_input = _coo_input(coo, n)
    # The embedding: the state's block, or (fit_output MEMBER_OP_TRANSFORM) the caller's buffer, written in place.
    # (lane w1144) a hand-off dst's word: every route over a slot of rows leaves the embedding in a slot of the state's own
    # (embedding_ is read there later) and from there in the dst, device to device, the function form in the dst itself; a
    # fit over host rows fills the state's block, which goes up once, counted
    var there = List[ArcPointer[MemberLeft]]()
    var embedding_address: Int
    var handed = output == MEMBER_OP_TRANSFORM and call[].dst.data < 0
    var left = handed and store_slot >= 0
    if output == MEMBER_OP_TRANSFORM and (
            not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != n or call[].dst.cols != k):
        raise Error("ValueError: the embedding buffer holds " + String(n) + " x " + String(k) + " float32 values")
    if left and not no_affinity:
        there.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, k))))
        embedding_address = member_x_word(there[0][].slot.view())
    elif output == MEMBER_OP_TRANSFORM and handed == left:
        embedding_address = call[].dst.data
    else:
        slot[].embedding = List[Float32](length=n * k, fill=0.0)
        embedding_address = Int(slot[].embedding.unsafe_ptr())
    var request = SpectralEmbeddingRequest(source_input, embedding_address,
        SpectralEmbeddingOptions(n_lanczos, k, neighbors_word, slot[].norm_laplacian, slot[].drop_first,
            slot[].seed, slot[].tolerance, slot[].solver))
    var n_out = SpectralDriver(call[].route.entry.call).embed(request)
    _ = len(coo.values)  # the COO triples the embedding read stay alive through it
    if fused and n_out == SPECTRAL_KNN_REFUSED:
        _knn_status_refuse(status, neighbors_out)
    if affinity == _AFF_PRECOMPUTED and status.words[0] != 0:
        uneven = True
    _ = status^
    if fused or source_input.route == SPECTRAL_DENSE:
        # The dense and fused entries' refusal codes, named as `_se_execute` names them (`_sc_refusal`, after the
        # k-NN refusal; lane typed-core-L4 wave 5b: was the RuntimeError below).
        _sc_refusal(n_out, _SE_EST)
    if n_out != k:
        raise Error("RuntimeError: mojolearn SpectralEmbedding: the kernel returned " + String(n_out) + " "
                    + "embedding columns where " + String(k) + " were expected")
    if left:
        if len(there) > 0:
            member_handoff_columns(call[].route, there[0][].slot.view(), member_identity_columns(k),
                                   member_word_view(call[].dst.data, n, k), 0, 1.0)
            slot[].there = there^
    elif handed:
        member_handoff_write_list(call[].route, member_word_view(call[].dst.data, n, k), slot[].embedding)
        if no_affinity:
            slot[].embedding = List[Float32]()  # (the function form keeps none)
    elif output == MEMBER_OP_TRANSFORM and not no_affinity:
        # the class's fit_transform also keeps embedding_ (scikit-learn: fit_transform returns self.embedding_): one
        # copy of the n x k answer into the state's block; the function form (_SE_NO_AFFINITY) keeps nothing. It
        # answered the embedding of an earlier fit (or none) after a fit_transform
        slot[].embedding = List[Float32](length=n * k, fill=0.0)
        unsafe_memcpy(dest=slot[].embedding.unsafe_ptr(), src=_F32P(unsafe_from_address=embedding_address),
                      count=n * k)
    if not publishes:  # (one built on the host for the solve alone)
        slot[].affinity_values = List[Float32]()
    if uneven:
        member_notice_add(slot[].notices, MEMBER_NOTICE_NOT_SYMMETRIC)
    var scalars: List[Float64] = [Float64(k), Float64(neighbors_out), Float64(features_out), gamma_out]
    slot[].scalars = scalars^
    slot[].rows = n
    slot[].features = d
    slot[].borrowed = 0
    slot[].fitted = True


def _import_se(slot: _Slot, call: _Call) raises:
    """Round b (lane mf-member8): a fitted SpectralEmbedding held by a
    meta-estimator's state: the embedding (rows x n_components), the built
    'rbf' affinity (optional) and SCALARS [n_components_, n_neighbors_,
    n_features_in_, gamma_]; MEMBER_IMPORT_DONE needs the embedding and the
    scalars, of n_components_ columns."""
    var block = call[].block
    slot[].fitted = False
    _drop_slots(slot[])  # an earlier fit's affinity on the device (two compares without one)
    slot[].notices = List[Float64]()
    if block == _BLOCK_EMBEDDING:
        slot[].embedding = _take_f32(call, "embedding", -1, 0)
        slot[].rows = call[].x.rows
    elif block == _BLOCK_AFFINITY:
        slot[].affinity_values = _take_f32(call, "affinity", -1, 0)
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SpectralEmbedding scalars block is four host float64 words")
        var source = _Words(unsafe_from_address=call[].x.data)
        var scalars: List[Float64] = [source[unsafe_offset=0], source[unsafe_offset=1], source[unsafe_offset=2], source[unsafe_offset=3]]
        slot[].scalars = scalars^
    elif (block == _BLOCK_LABELS or block == _BLOCK_EIGENVALUES or block == _BLOCK_EIGENVECTORS
            or block == _BLOCK_DIAGONAL or block == _BLOCK_CENTROIDS or block == _BLOCK_TRAINING):
        # The SAVE walk (`_export` by index, shared with kind 0) exports these empty for this kind: it keeps no
        # labels, prediction state or training rows (lane SFIX-RESTORE: the walk's restore refused the labels)
        if call[].x.rows * call[].x.cols != 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SpectralEmbedding state keeps no block " + String(block)
                + "; its SAVE walk exports it empty")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SpectralEmbedding member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var k = slot[].components
    if (len(slot[].scalars) != 4 or Int(slot[].scalars[0]) != k or slot[].rows <= 0
            or len(slot[].embedding) != slot[].rows * k or len(slot[].embedding) // slot[].rows != k):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted SpectralEmbedding state needs its embedding and scalars blocks")
    slot[].features = max(Int(slot[].scalars[2]), 0)
    slot[].fitted = True


def _predict(slot: _Slot, call: _Call) raises:
    """`_sc_predict`: the Nystrom extension of the fitted eigenvectors by each
    query's affinity to the training rows, of the fit's own kind
    (spectral/host/spectral_predict_host.mojo THE RULE; 'rbf' and
    'precomputed_nearest_neighbors' since lane w1087: they were refused),
    then the nearest fitted centroid; on the
    resident state of a SPECTRAL_CAP_RESIDENT image (prepared once per
    fitted state), else the plain query. The embedding is per-call scratch,
    as the class's own predict allocates it."""
    if not slot[].fitted:
        # scikit-learn's check_is_fitted first (a prediction_data=True state before its fit: NotFittedError, not the
        # prediction-data words, which name a FITTED state that kept none; parity_b_single_check predict before fit)
        raise Error("NotFittedError: This " + String(_EST) + " instance is not fitted yet. Call 'fit' with "
            + "appropriate arguments before using this estimator.")
    if not slot[].keep_state:
        raise Error("mojolearn SpectralClustering.predict: prediction data was not stored. Fit with"
            + " SpectralClustering(prediction_data=True), which keeps the eigenpairs, degrees and"
            + " centroids that predict on new rows needs")
    # Under a row index (lane vdf-scope-cluster4) the queries are the index's rows, gathered on the host cores;
    # a state holding THE FITTED-ROWS SLOT under the caller's scope with X's pin takes them ON THE DEVICE out of
    # the scope's one copy of X instead (lane vdf-scope-cluster8): the predict entry's k-NN search reads both
    # slots there (SPECTRAL_CAP_DEV_QUERY).
    var qx = MemberScopeRows(call[].x.data, call[].x.rows, call[].x.cols, False, List[Float32]())
    var store = slot[].rows_store
    if call[].row_index.rows == 0:
        _whole_x(call)
        if call[].x.data < 0:
            # a hand-off slot (lane w833): its words into a slot of the metrics store, which the predict entry reads
            var held = metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))
            if not held:
                raise Error("TypeError: a SpectralClustering member reads a hand-off X on a GPU route with its store")
            store = held.value()
            qx.source = xp_transport_call(store, XP_DEV_ADOPT, List[Int](),
                                          [fold_x_slot(call[].x.data), qx.rows * qx.cols])
            qx.resident = True
    else:
        if call[].column_index.rows > 0 or call[].x.home == MEMBER_HOME_DEVICE:
            raise Error("TypeError: a SpectralClustering member reads X as a dense host float32 view, no column"
                + " index")
        var on_store = (slot[].rows_slot >= 0 and _keeps_rows(slot) and call[].scope != MEMBER_SCOPE_NONE
            and call[].pin != 0)
        qx = member_scope_rows_in(call[], slot[].rows_store if on_store else call[].route.entry,
            METRICS_STORE_PREFIX, on_store, _EST)
    try:
        _predict_rows(slot, call, qx)
    finally:
        member_scope_rows_done_in(store, qx)
    _ = qx.rows  # the gathered queries stay alive through the query calls above


def _handed_nonfinite(call: _Call) raises -> Bool:
    """Whether an untested hand-off X of a predict (its slot's word in `call.x`, `MemberHanded`) holds a NaN or an
    infinity, tested on the device: where the host words are tested, after the width and the row count, so both are
    refused in one order and in one text (lane w1025)."""
    return ((call[].flags & MEMBER_X_UNTESTED) != 0 and call[].row_index.rows == 0 and call[].x.data < 0
            and not member_handoff_finite(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols)))


def _predict_rows(slot: _Slot, call: _Call, qx: MemberScopeRows) raises:
    """`_predict` over the queries `qx`: host rows, or (`qx.resident`) a slot of the metrics store, named to the
    predict entry by its negative word (core/fold_x_word.mojo). The training rows are the state's host words,
    or THE FITTED-ROWS SLOT, named the same way to `prepare`."""
    var queries = qx.rows
    var d = slot[].features
    var code = slot[].affinity  # (the predict entry's affinity words are this member's)
    var reads = spectral_reads_rows(code)
    if not reads:
        # `_sc_predict`'s precomputed arm: X is the affinity (or, of a graph of nearest neighbors, the distances)
        # between the new rows and the training rows (finite: admitted by the caller).
        var given = String("affinity") if code == _AFF_PRECOMPUTED else String("distances")
        if qx.cols != slot[].rows:
            raise Error("mojolearn SpectralClustering.predict: with affinity="
                        + ("'precomputed'" if code == _AFF_PRECOMPUTED else "'precomputed_nearest_neighbors'")
                        + ", X must be the " + given + " between the new rows "
                        + "and the " + String(slot[].rows) + " training rows, shape (n_new, "
                        + String(slot[].rows) + "); got shape (" + String(queries) + ", " + String(qx.cols)
                        + ")")
        if queries < 1:
            raise Error("mojolearn SpectralClustering.predict: X has no rows; refused by name")
        if (call[].flags & MEMBER_X_UNTESTED) != 0 and not qx.resident:
            # the old door's finite admission of the affinity after its shape (origin/main bindings/
            # member_spectral_boundary_door.mojo:1177-1179; lane old-python-core r2 F11): the C entry hands X untested
            if code == _AFF_PRECOMPUTED:
                reference_affinity_finite(qx.source, queries * qx.cols, "SpectralClustering.predict")
            else:
                reference_query_finite(qx.source, queries * qx.cols, "SpectralClustering.predict")
        elif _handed_nonfinite(call):
            if code == _AFF_PRECOMPUTED:
                reference_affinity_refuse("SpectralClustering.predict")
            reference_query_refuse("SpectralClustering.predict")
        # (the sign of a slot's affinity, lane w833, is tested on the device by the predict entry, in these words)
        if not qx.resident and family_min_f32(_F32P(unsafe_from_address=qx.source), queries * qx.cols) < 0:
            raise Error("mojolearn SpectralClustering.predict: " + spectral_negative_entry(code))
        d = 0
    else:
        if qx.cols != d:
            raise Error("ValueError: X has " + String(qx.cols) + " features, but"
                + " SpectralClustering.predict is expecting " + String(d) + " features as input")
        if queries < 1:
            raise Error("mojolearn SpectralClustering.predict: X has no rows; refused by name")
        if (call[].flags & MEMBER_X_UNTESTED) != 0 and not qx.resident:
            # the old query admission's finite test after its width and row checks (origin/main bindings/
            # cluster_native_door.mojo `_reference_queries`; lane old-python-core r2 F11); once per predict
            reference_query_finite(qx.source, queries * qx.cols, "SpectralClustering.predict")
        elif _handed_nonfinite(call):
            reference_query_refuse("SpectralClustering.predict")
    _labels_out(call, queries)
    var k = slot[].components
    var word = _kernel_numbers(slot) if spectral_is_kernel(code) else slot[].neighbors
    var shape = SpectralQueryShape(slot[].rows, queries, d, k, slot[].clusters, word, code)
    var driver = _query_driver(call)
    var training = slot[].training_address() if reads else 0
    if reads and slot[].rows_slot >= 0:
        training = fold_x_word(slot[].rows_slot)
    var source = fold_x_word(qx.source) if qx.resident else qx.source
    # The extended embedding: per-call scratch, or (lane typed-core-L4 wave 5: `call.block` =
    # MEMBER_BLOCK_FAMILY + 1 with a `call.y`, the class's `_predict_embedding`) the caller's queries x
    # components float32 buffer, which the query writes in place of the scratch.
    var embedding = List[Float32]()
    var embedding_address: Int
    if call[].block == _BLOCK_EMBEDDING and call[].y.rows > 0:
        if not call[].y.dense_host(MEMBER_F32) or call[].y.rows != queries or call[].y.cols != k:
            raise Error("ValueError: the embedding buffer holds " + String(queries) + " x " + String(k)
                + " float32 values")
        embedding_address = call[].y.data
    elif call[].dst.data < 0 and qx.resident:
        embedding_address = 0  # (lane w1144: the labels stay in the dst's slot, and the embedding nobody asked for is not read)
    else:
        embedding = List[Float32](length=queries * k, fill=0.0)
        embedding_address = Int(embedding.unsafe_ptr())
    # (host queries' labels into a slot: host words of this call's own, which go up once, counted)
    var labels_up = call[].dst.data < 0 and not qx.resident
    var labels = List[Int32](length=queries if labels_up else 0, fill=0)
    var labels_address = Int(labels.unsafe_ptr()) if labels_up else call[].dst.data
    var seen = _handle_seen(slot)
    if seen < 0 and (call[].route.flags & SPECTRAL_CAP_RESIDENT) != 0:
        _resident_keep(slot, call, driver.prepare(SpectralPrepareRequest(training, slot[].state_view(), shape)))
        seen = _handle_seen(slot)
    if seen >= 0:
        _ = driver.query_resident(SpectralResidentQueryRequest(seen, source, labels_address,
            embedding_address, shape))
    else:
        # the CPU column alone (the GPU entry always says SPECTRAL_CAP_RESIDENT): host words, never a slot's
        _ = driver.query(SpectralQueryRequest(source, training, slot[].state_view(), labels_address,
            embedding_address, shape))
    if labels_up:
        member_handoff_write_view(call[].route, member_word_view(call[].dst.data, queries, 1), labels_address)
    _ = len(labels)  # written and read through `labels_address`
    _ = embedding^


def _f32_view(values: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    if len(values) == 0:
        return MemberMatrix(0, 0, cols)
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols)


def _own_refs(slot: _Slot) raises:
    """Copy the borrowed training rows into the state, once (the class's
    `_fit_X` copy); the state reads its own copy from then on. The resident
    state (if any) holds the same words and stays. THE FITTED-ROWS SLOT is
    read home once (`arena_store_read`) and freed."""
    if slot[].rows_slot >= 0:
        var words = slot[].rows * slot[].features
        slot[].refs = List[Float32](length=words, fill=0.0)
        if words > 0:
            arena_store_read(slot[].rows_store, slot[].rows_slot, Int(slot[].refs.unsafe_ptr()), words)
        var held = slot[].rows_slot
        slot[].rows_slot = -1
        slot[].borrowed = 0
        arena_cache_free(slot[].rows_store, held)
        return
    if slot[].borrowed == 0:
        return
    var count = slot[].rows * slot[].features
    slot[].refs = List[Float32](length=count, fill=0.0)
    if count > 0:
        unsafe_memcpy(dest=slot[].refs.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].borrowed), count=count)
    slot[].borrowed = 0


def _own_affinity(slot: _Slot) raises:
    """THE BUILT-AFFINITY SLOT read home into the state's list and freed: the affinity's first export. A state without
    one has its words (or none) in the list."""
    if slot[].affinity_slot < 0:
        return
    var words = slot[].rows * slot[].rows
    slot[].affinity_values = List[Float32](length=words, fill=0.0)
    if words > 0:
        arena_store_read(slot[].rows_store, slot[].affinity_slot, Int(slot[].affinity_values.unsafe_ptr()), words)
    var held = slot[].affinity_slot
    slot[].affinity_slot = -1
    arena_cache_free(slot[].rows_store, held)


def _embedding_host(slot: _Slot) raises:
    """THE KEPT EMBEDDING (`there`) read home into the state's list and freed, once a fit, counted: the block's first
    export. One compare for a state whose fit left it on the host."""
    if len(slot[].there) == 0:
        return
    var words = List[Float32](length=slot[].rows * slot[].components, fill=0.0)
    member_handoff_read(slot[].there[0][].slot, Int(words.unsafe_ptr()))
    slot[].embedding = words^
    slot[].there = List[ArcPointer[MemberLeft]]()


def _labels_host(slot: _Slot) raises:
    """THE KEPT LABELS (`labels_there`) read home and freed, as `_embedding_host`."""
    if len(slot[].labels_there) == 0:
        return
    var words = List[Int32](length=slot[].rows, fill=0)
    member_handoff_read(slot[].labels_there[0][].slot, Int(words.unsafe_ptr()))
    slot[].labels = words^
    slot[].labels_there = List[ArcPointer[MemberLeft]]()


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        # the state's own class (a SpectralEmbedding state said "SpectralClustering": lane cfix-d)
        raise Error("NotFittedError: This " + (String(_SE_EST) if slot[].kind == _KIND_EMBEDDING else String(_EST))
            + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the training rows, once; no view is answered.
        _own_refs(slot)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SpectralClustering member has nine fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 7 else (_BLOCK_AFFINITY if block == 8 else MEMBER_BLOCK_FAMILY + block)
    var n = slot[].rows
    var k = slot[].components
    if block == _BLOCK_LABELS:
        _labels_host(slot)
        if len(slot[].labels) == 0:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_I32)
        else:
            call[].dst = MemberMatrix(Int(slot[].labels.unsafe_ptr()), 1, len(slot[].labels), MEMBER_I32)
    elif block == _BLOCK_EMBEDDING:
        _embedding_host(slot)
        call[].dst = _f32_view(slot[].embedding, len(slot[].embedding) // k if k > 0 else 0, k)
    elif block == _BLOCK_EIGENVALUES:
        call[].dst = _f32_view(slot[].eigenvalues, 1, k)
    elif block == _BLOCK_EIGENVECTORS:
        call[].dst = _f32_view(slot[].eigenvectors, n, k)
    elif block == _BLOCK_DIAGONAL:
        call[].dst = _f32_view(slot[].diagonal, 1, n)
    elif block == _BLOCK_CENTROIDS:
        call[].dst = _f32_view(slot[].centroids, slot[].clusters, k)
    elif block == _BLOCK_TRAINING:
        _own_refs(slot)
        call[].dst = _f32_view(slot[].refs, n, slot[].features)
    elif block == _BLOCK_AFFINITY:
        _own_affinity(slot)
        call[].dst = _f32_view(slot[].affinity_values, n, n)
    elif block == _BLOCK_AFFINITY_PUBLIC:
        # `affinity_matrix_` as the class publishes it (lane M-XCL, pass 3; bindings/member_spectral_boundary_door.mojo
        # :508-515): the X it was given for 'precomputed' (the training block, copied into the state once, as that
        # block's export), the built matrix for 'rbf' / 'precomputed_nearest_neighbors'. By name only (not counted,
        # not by index, not imported); the schema states it only for those affinities (when_word).
        if slot[].affinity == _AFF_PRECOMPUTED:
            _own_refs(slot)
            call[].dst = _f32_view(slot[].refs, n, slot[].features)
        else:
            _own_affinity(slot)
            call[].dst = _f32_view(slot[].affinity_values, n, n)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SpectralClustering member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _take_f32(call: _Call, what: String, rows: Int, cols: Int) raises -> List[Float32]:
    var count = call[].x.rows * call[].x.cols
    if count > 0 and not call[].x.dense_host(MEMBER_F32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SpectralClustering " + what + " block is dense host float32")
    # A block the NEW words size (`rows` >= 0) holds that many words, or none: a state fit without prediction data
    # exports its prediction blocks empty (lane SFIX-RESTORE: the C SAVE walk's restore refused them)
    if rows >= 0 and count != 0 and count != rows * cols:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SpectralClustering " + what + " block holds " + String(rows * cols)
            + " float32 words (or none)")
    var values = List[Float32](length=count, fill=0.0)
    if count > 0:
        unsafe_memcpy(dest=values.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    return values^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state. ANY ORDER (lane SFIX-RESTORE): the SAVE
    walk gives the labels first and the training block seventh, a model file the training block first; a block
    is checked here only against the sizes the NEW words fix (n_components, n_clusters), and every size that
    depends on the training row count at completion, when every block is in. Every exported block is importable,
    the built affinity (block 8, the class's `affinity_matrix_` for 'rbf' / 'precomputed_nearest_neighbors')
    included; a state fit without prediction data exports, and so imports, its prediction blocks empty."""
    var block = call[].block
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        _drop_device(slot[], call)
        slot[].notices = List[Float64]()
        slot[].fitted = False
    var k = slot[].components
    if block == _BLOCK_LABELS:
        var count = call[].x.rows * call[].x.cols
        if count > 0 and not call[].x.dense_host(MEMBER_I32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SpectralClustering labels block is dense host int32")
        slot[].labels = List[Int32](length=count, fill=0)
        if count > 0:
            unsafe_memcpy(dest=slot[].labels.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
    elif block == _BLOCK_EMBEDDING:
        slot[].embedding = _take_f32(call, "embedding", -1, 0)
    elif block == _BLOCK_EIGENVALUES:
        slot[].eigenvalues = _take_f32(call, "eigenvalues", 1, k)
    elif block == _BLOCK_EIGENVECTORS:
        slot[].eigenvectors = _take_f32(call, "eigenvectors", -1, 0)  # n x k: checked at completion
    elif block == _BLOCK_DIAGONAL:
        slot[].diagonal = _take_f32(call, "degree diagonal", -1, 0)  # 1 x n: checked at completion
    elif block == _BLOCK_AFFINITY:
        slot[].affinity_values = _take_f32(call, "affinity", -1, 0)  # n x n or none: checked at completion
    elif block == _BLOCK_CENTROIDS:
        slot[].centroids = _take_f32(call, "centroids", slot[].clusters, k)
    elif block == _BLOCK_TRAINING:
        slot[].borrowed = 0
        slot[].refs = _take_f32(call, "training rows", -1, 0)
        slot[].rows = call[].x.rows
        slot[].features = call[].x.cols
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != _SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SpectralClustering scalars block is two host float64 words"
                + " (n_components_, n_iter_assign_)")
        var source = _Words(unsafe_from_address=call[].x.data)
        var scalars: List[Float64] = [source[unsafe_offset=0], source[unsafe_offset=1]]
        slot[].scalars = scalars^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SpectralClustering member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    # The training row count: the training block's rows when it holds them (a 'precomputed' model file's n x 0
    # block carries n only), else the labels' count (the SAVE walk of a state that keeps no training rows exports
    # that block 0 x features: no prediction data, 'rbf', 'precomputed_nearest_neighbors', a published
    # 'precomputed' X). Once per RESTORE.
    var n = slot[].rows if slot[].rows > 0 else len(slot[].labels)
    var has_rows = slot[].borrowed != 0 or len(slot[].refs) > 0
    var rows_ok = not has_rows or (slot[].features > 0 and (slot[].borrowed != 0
        or len(slot[].refs) == n * slot[].features))
    var keep = slot[].keep_state
    if _keeps_rows(slot):
        rows_ok = rows_ok and has_rows  # the Nystrom extension's affinity is made of them
    var keep_ok = not keep or (n > 0
        and len(slot[].eigenvalues) == k and len(slot[].eigenvectors) == n * k and len(slot[].eigenvectors) // n == k
        and len(slot[].diagonal) == n and len(slot[].centroids) == slot[].clusters * k
        and (k == 0 or len(slot[].centroids) // k == slot[].clusters))
    var sized = ((len(slot[].labels) == 0 or len(slot[].labels) == n)
        and (len(slot[].embedding) == 0 or len(slot[].embedding) == n * k)
        and (len(slot[].affinity_values) == 0 or len(slot[].affinity_values) == n * n))
    if not rows_ok or n <= 0 or not keep_ok or not sized or len(slot[].scalars) != _SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted SpectralClustering state needs its scalars block, its training row count"
            + " (its training rows or its labels), each block of its fitted size, and with prediction data its"
            + " eigenvalues, eigenvectors, degree diagonal and centroids (and for 'nearest_neighbors' and 'rbf' its"
            + " training rows)")
    slot[].rows = n
    slot[].fitted = True


# Kind 2's fit (`_fit_dm`, lane L4d) moved UNCHANGED to spectral/diffmap_member.mojo `diffmap_fit_door` (its EMBED
# request is that file's `_diffmap_embed`, shared with the C form `diffmap_fit`; lane N-SIGSPEC, pass 3).


def _dm_operation(slot: _Slot, call: _Call, operation: Int) raises:
    """Kind 2 (DiffusionMap), every operation but NEW / FREE / OUTPUTS / CAPABILITIES: spectral/diffmap_member.mojo
    over the slot's own fields (module note "Kind 2"). One compare chain per call."""
    if operation == MEMBER_OP_FIT:
        # DIFFMAP_SPARSE_LAYOUT_BIT is a bit of X's dtype word, never of `call.flags`: the two tests are read on their
        # own lines (hand-numbers, 2026-12-08)
        var coo = (call[].flags & MEMBER_X_COO) != 0
        if coo and (call[].x.dtype & DIFFMAP_SPARSE_LAYOUT_BIT) == 0:
            # the Python door's form: nothing kept. (The C library's sparse X comes as the same triples with the sparse
            # layout bit kept in X's dtype word, core/member_host_sparse.mojo, lane sparse: the C form below.)
            diffmap_fit_door(call, slot[].components, slot[].seed)
            return
        slot[].fitted = False
        var n = diffmap_fit(call, slot[].components, slot[].seed, slot[].embedding, slot[].eigenvalues)
        slot[].rows = n
        slot[].features = n
        slot[].fitted = True
    elif (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == DIFFMAP_PSEUDOTIME):
        diffmap_pseudotime(call, slot[].embedding, slot[].eigenvalues, slot[].rows, slot[].fitted)
    elif operation == MEMBER_OP_PREDICT:
        # DiffusionMap has no predict (Python: AttributeError); its one query is pseudotime
        raise Error("AttributeError: 'DiffusionMap' object has no attribute 'predict'")
    elif operation == MEMBER_OP_EXPORT:
        diffmap_export(call, slot[].embedding, slot[].eigenvalues, slot[].rows, slot[].fitted)
    elif operation == MEMBER_OP_IMPORT:
        if call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
            slot[].fitted = False
        var rows = slot[].rows
        var done = diffmap_import(call, slot[].components, slot[].embedding, slot[].eigenvalues, rows)
        slot[].rows = rows
        slot[].features = rows
        if done:
            slot[].fitted = True
    else:
        member_unsupported(_DM_EST, operation)


def _spectral_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_SQUARE | MEMBER_READS_FIT_LABELS
        # No MEMBER_CAN_TEST_ROWS: X is admitted finite by the caller (the
        # spectral and assignment entries do not test it).
        # MEMBER_BORROWS_FIT: a fitted state reads the caller's X (its
        # training rows) until an export of the rows block, or
        # MEMBER_EXPORT_OWN, copied them.
        # Lane mf-member8: a SpectralEmbedding state fits and exports (it
        # owns its embedding; it reads no fit buffer after FIT).
        # MEMBER_CAN_NOTICES (audit w1025a): a precomputed affinity that is not symmetric.
        var live = Optional[_Slot]()  # the state asked about, looked up once
        if call[].state != 0:
            live = Optional[_Slot](_Slot(unsafe_from_address=_STORE.lookup(call[].state)))
            var held = live.value()
            if held[].kind == SPECTRAL_KIND_DIFFMAP:
                # Kind 2: fit (the door's form keeps nothing; the C form keeps the map), the pseudotime query
                # (PREDICT with MEMBER_FAMILY_QUERY), export and import of the map (lane N-SIGSPEC, pass 3). No
                # MEMBER_BORROWS_FIT: the C form copies what it keeps; the door's form keeps nothing.
                return MEMBER_CAN_FIT | MEMBER_IGNORES_Y | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
            if held[].kind == _KIND_EMBEDDING:
                # MEMBER_CAN_ROW_INDEX (lane vdf-scope-cluster6): a fold's rows (gathered, or taken on the device
                # from the metrics store: MEMBER_CAN_SCOPE, as SpectralClustering below).
                var se = (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y | MEMBER_CAN_ROW_INDEX
                    | MEMBER_CAN_NOTICES)
                try:
                    var se_caps = SpectralDriver(call[].route.entry.call).metadata(SPECTRAL_CAPABILITIES)
                    if (se_caps & SPECTRAL_CAP_DEV_STORE) != 0 and metrics_store_find(
                            entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry)):
                        se |= MEMBER_CAN_SCOPE
                        if _reads_handed(held, call, se_caps):
                            # (lane w925a) `_fit_se_handed`; it keeps no fit buffer. (lane w1144) and fit_transform's answer
                            se |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_DST_TRANSFORM
                except:
                    pass
                return se
        # MEMBER_CAN_ROW_INDEX (lane vdf-scope-cluster4): a SpectralClustering call reads a host row index (a
        # gathered fold owns its rows); MEMBER_CAN_SCOPE when the fit entry reads the metrics image's resident
        # store (SPECTRAL_CAP_DEV_STORE and the store published for its (mode, vendor)): a search's dataset-route
        # folds are then taken on the device out of one copy of X.
        var sc = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT
            | MEMBER_CAN_ROW_INDEX | MEMBER_CAN_NOTICES)
        try:
            var caps = SpectralDriver(call[].route.entry.call).metadata(SPECTRAL_CAPABILITIES)
            if (caps & SPECTRAL_CAP_DEV_STORE) != 0 and metrics_store_find(
                    entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry)):
                sc |= MEMBER_CAN_SCOPE
                if Bool(live) and _query_store_ok(call) and member_handoff_route(call[].route):
                    # predict (lane w833: the slot adopted by the metrics store), and (lane w1144) its labels in a slot
                    sc |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_CODES
                # (lane w1025) `_fit_sc_handed`: such a state owns every row it keeps, on the device or in `refs`
                if Bool(live) and live.value()[].borrowed == 0 and _reads_handed(live.value(), call, caps):
                    sc = (sc & ~MEMBER_BORROWS_FIT) | MEMBER_DEVICE_X_FIT
        except:
            pass  # a route without a fit entry answers no MEMBER_CAN_SCOPE
        return sc
    # (the kind word decides, not the count: a SpectralClustering has fifteen words too, those of a kernel)
    if (operation == MEMBER_OP_NEW and call[].params != 0
            and (call[].param_count == _SE_WORDS or call[].param_count == _SE_WORDS + 2)
            and Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0]) == _KIND_EMBEDDING):
        call[].state = _mint(_Words(unsafe_from_address=call[].params), call[].param_count)
        return 0
    if (operation == MEMBER_OP_NEW and call[].params != 0 and call[].param_count == _WORDS
            and Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0]) == SPECTRAL_KIND_DIFFMAP):
        # Kind 2 (DiffusionMap): the twelve words of kind 0's layout, [2] n_comps and [6] the seed bits read.
        call[].state = _mint(_Words(unsafe_from_address=call[].params), call[].param_count)
        return 0
    if operation == MEMBER_OP_NEW:
        if not call[].params or (call[].param_count != _WORDS and call[].param_count != _WORDS + 1
                and call[].param_count != _WORDS + 3):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SpectralClustering member takes twelve parameter words (kind, n_clusters,"
                + " n_components, n_init, n_neighbors, eigen_tol, seed bits, assign_labels code, affinity code,"
                + " prediction_data, gamma, dense fit entry), and an optional thirteenth (bits: 1 a 'precomputed' fit"
                + " keeps no training rows, 2 eigen_solver='lobpcg', 4 eigen_solver='amg'), then a kernel affinity's"
                + " degree and coef0")
        var words = _Words(unsafe_from_address=call[].params)
        if Int(words[unsafe_offset=0]) != _KIND_SPECTRAL:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: spectral member kind " + String(Int(words[unsafe_offset=0])) + " is not published")
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        try:
            _drop_device(held[], call)
        finally:
            _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state != 0 and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        # no query is sized before its call: the pseudotime appends its RESULT fields itself (`diffmap_pseudotime`)
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a spectral member sizes no family query " + String(call[].block))
    if operation == MEMBER_OP_OUTPUTS:
        call[].out_cols = 1
        call[].classes = 0
        if call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I32  # int32 labels, with or without a state
        elif call[].flags == MEMBER_OP_TRANSFORM:
            # SpectralEmbedding's fit_transform (`_fit_se` fit_output MEMBER_OP_TRANSFORM): n_components float32
            # columns, its NEW word [2], from the state or the NEW words (lane cfix-d: it answered 1 column and no
            # dtype, so a caller sized by this answer was refused "the embedding buffer holds n x k float32 values").
            # DiffusionMap's fit_transform likewise (kind 2, lane N-SIGSPEC: n_comps, its NEW word [2]), read in the
            # same one lookup (the pseudotime query is not sized by OUTPUTS: core/member_host_door.mojo `_apply`)
            var embedding = -1
            if call[].state != 0:
                var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
                if held[].kind == _KIND_EMBEDDING or held[].kind == SPECTRAL_KIND_DIFFMAP:
                    embedding = held[].components
            elif call[].params != 0 and call[].param_count >= 3:
                var words = _Words(unsafe_from_address=call[].params)
                if Int(words[unsafe_offset=0]) == _KIND_EMBEDDING or Int(words[unsafe_offset=0]) == SPECTRAL_KIND_DIFFMAP:
                    embedding = Int(words[unsafe_offset=2])
            if embedding >= 0:
                call[].out_cols = embedding
                call[].out_dtype = MEMBER_F32
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if (operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES
            and (call[].flags & (MEMBER_BLOCK_BY_INDEX | MEMBER_EXPORT_OWN)) == 0):
        # audit w1025a: the last fit's notices (core/member_notices.mojo), rows 0: none (DiffusionMap has none)
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
            MEMBER_NOTICE_WORDS, MEMBER_F64)
        return 0
    if slot[].kind == SPECTRAL_KIND_DIFFMAP:
        if call[].dst.data < 0:
            raise Error("TypeError: a " + String(_DM_EST) + " member writes its answers into host words")
        _dm_operation(slot, call, operation)
        return 0
    if operation == MEMBER_OP_FIT:
        _fit_kept(slot, call)
    elif slot[].kind == _KIND_EMBEDDING and operation == MEMBER_OP_IMPORT:
        _import_se(slot, call)
    elif slot[].kind == _KIND_EMBEDDING and operation == MEMBER_OP_PREDICT:
        # scikit-learn's own failure (round b): SpectralEmbedding has no predict.
        raise Error("AttributeError: 'SpectralEmbedding' object has no attribute 'predict'")
    elif slot[].kind == _KIND_EMBEDDING and operation != MEMBER_OP_EXPORT:
        member_unsupported(_SE_EST, operation)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_EST, operation)
    return 0


def spectral_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Spectral family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        # (`entry_tests`: `_predict_rows` makes the slot's finite test in the class's words)
        var handed = MemberHanded(_Call(unsafe_from_address=address), operation, "Spectral", True)
        # (lane w1144) SpectralEmbedding's fit_transform into a slot, SpectralClustering's int32 labels into one
        var left = MemberHandedDst(_Call(unsafe_from_address=address), operation, "Spectral", True)
        var word = 0
        try:
            if left.predicts and not left.open_codes(_Call(unsafe_from_address=address)):
                left.refuse(String(_EST), True)
            word = _spectral_member(operation, address)
        finally:
            left.close(_Call(unsafe_from_address=address))
            handed.close(_Call(unsafe_from_address=address))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # (lock word), the predict resident registry (spectral/impl/spectral_predict_resident.mojo: its lock
            # word), the embedding's route (spectral/fn_entry.mojo `_SE_ROUTES`: lock word, published), the metrics
            # store and arena cache (locked), the API tables and contexts (published once; used under the device-work
            # lock); a state's resident handle word is the state's own. So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
