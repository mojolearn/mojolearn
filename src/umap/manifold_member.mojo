# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP as a MEMBER of family 33 Manifold (core/member_abi.mojo).

One entry, `manifold_member_v2`, published by the two METRICS images (the
images that hold UMAP's typed RUN: `_mojolearn_metrics` beside its UMAP
operations table, `_mojolearn_metrics_host` vendor 0). It runs the same
typed calls the estimator's own door runs (bindings/mani_umap_native_door.mojo
`_umap_fit` / `_umap_transform`): the checks of x_ann/mani_umap_run.mojo in
the door's order, then `umap_fit_call` / `umap_fit_ex_call` /
`umap_transform_call` (core/neighbors_entry_table_umap.mojo) on the route's
`entry`, the UMAP operations entry of the image the estimator's binding
route resolved (its (mode, vendor) key). No other route slot is read. The
same entries on the same words: the bits are the door's.

Kinds: 0 UMAP (the only one; TSNE is family 42 and not a member).

MEMBER_OP_NEW parameters (76 Float64 words; words 33 on: MANIFOLD_PARAM_COUNT):
  [0] kind (0)
  [1] n_neighbors  [2] n_components  [3] n_epochs (0: None)  [4] min_dist
  [5] spread  [6] set_op_mix_ratio  [7] local_connectivity  [8] seed
  [9] learning_rate  [10] repulsion_strength  [11] negative_sample_rate
      (words 1 .. 11: the door's validated `config`, in its order)
  [12] metric code (-1 euclidean / l2, 0 sqeuclidean, 2 cosine,
      3 manhattan, 7 chebyshev, 9 minkowski)  [13] metric argument (p)
  [14] a  [15] b  (words 12 .. 15: the door's `extras`)
  [16] target metric (0 categorical, 1 l2 / euclidean, k + 2 the other
      metrics of the k-NN by their word-12 code k, 14 ordinal and 15 count
      (umap/target_places.mojo, k 12 and 13), 16 string
      (umap/text_target.mojo, k 14), -1 a target setting the door
      refuses or a target metric it does not implement)
  [17] target_n_neighbors as kept (`umap_target_neighbors`)
  [18] target_weight
  [19] the numeric-mode word of the settings (0 fast, 1 identical; the
      fitted mode the transform compares, written by the PACK)
  [20] init (lane mf-nbr6): 0 'spectral', 1 'random', 2 'pca', 3 an array,
      -1 'multi_component' (lane umap-optin-1: the spectral start by
      connected component; -1 so that 'random' / 'pca' stay one compare
      apart from the two spectral starts), -2 'tswspectral', -3 'recursive'
      (lane w1289d)
  [21] the array: the address of the admitted float32 matrix (pinned by the
      plan), [22] its rows, [23] its columns (checked against (n,
      n_components) at fit in the door's words, then its finite test)
      'multi_component' ONLY (the state's own copy of the words; the plan
      sends zeros): [21 .. 23] the state's FIT NOTICE, one triple of
      core/member_notices.mojo (`MEMBER_NOTICE_UMAP_INIT`, the components
      that kept their uniform draw, the graph's components), written by a
      fit whose start fell back and zero in [22] otherwise; [24] 1 while
      that fit's notice has not been read, 0 before the fit's call and after
      the first read (`_export_notices`: the notice is tied to the fit and
      answered once, so nothing an import does can bring it back, and no
      other state pays for a reset)
  [24 .. 26] 'random' / 'pca' / an array: the 'identical' x_decomp image's capability,
      ordered-LLE and key words (its entry is `route.second`); [27 .. 29]
      the default mode's x_decomp image (its entry is `route.third`), the
      two images the door's `_umap_initial` runs the start on
  [30] n_neighbors, [31] n_epochs, [32] the seed as their exact int64 bits
      (`bitcast`; words 1, 3 and 8 hold the same values rounded to Float64,
      so an integer at or above 2**53 is carried exactly)

Views (all host, dense row-major; a device-home view, a column index and a
sample weight are refused in words): X float32 rows x features, whole or
under a host int32 / int64 ROW INDEX (MEMBER_CAN_ROW_INDEX, lane
vdf-scope-cluster7: a fold's rows; y is read through the same index).
THE RESIDENT-STORE ROUTE (MEMBER_CAN_SCOPE on a GPU metrics image, which
publishes its store, core/metrics_store_ref.mojo): inside a `resident()`
scope with X's pin, a fold's rows are taken ON THE DEVICE out of the scope's
one copy of X in the metrics store (core/member_scope_rows.mojo) and the
entries read that slot (the slot form of core/neighbors_entry_table_umap.mojo:
the same bodies on the same words, so the same bits). A fold fit KEEPS its
slot as THE FITTED-ROWS SLOT, which a fold transform reads device to device;
it is freed at the next fit, an import of the rows, the free, or the first
export of the rows block (read home once, UMAP_OP_ROWS_READ). A fold with
init='pca', whose start reads the rows on another image, is taken in the
hand-off store and fitted as a composition's slot is (`_fit_fold_axis`).
Otherwise (no scope, no pin, a host image) the rows are gathered on the host
cores into rows the state owns. y
(optional): an l2 target, float32 rows x dims; a categorical target as the
Python door's float32 codes (MANIFOLD_Y_CODES) or the core's int32 codes
(PASS 3 below); any other categorical y is refused at FIT in "member ABI"
words.
`call.fit_output = MEMBER_OP_TRANSFORM` (fit_transform) writes the training
embedding (rows x n_components float32) to `dst` in the fit call.
TRANSFORM writes float32 rows x n_components. MEMBER_CAN_TEST_ROWS: every
operation that reads X or y refuses non-finite words itself, in the door's
words (x_ann/mani_umap_run.mojo:34 `umap_check_input` at fit, :101
`umap_continuous_target_dims` for y, :128 `umap_check_transform_input` at
transform), so a caller makes no finite scan of its own. On a slot the device
entry makes the same test on the device in the same words (after the
neighbor-count check rather than before it: a fold that fails both refuses
with the neighbor words).

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
`MEMBER_BLOCK_FAMILY` (64) float32 rows x features, the training rows;
`MEMBER_BLOCK_FAMILY + 1` (65) float32 rows x n_components, the fitted
embedding; `MEMBER_BLOCK_FAMILY + 8` (72, third in the walk) float64 1 x 19,
THE FITTED CONFIG (MF_FIT_CONFIG_WORD). An import needs the first two; without
the third it takes the state's own settings as the fitted ones. A state fitted
with output_dens adds `MEMBER_BLOCK_FAMILY + 13` and `+ 14` (77, 78, fourth and
fifth) float32 1 x rows each, the log local radii of the input space and of the
embedding.

LIFETIME: a fit BORROWS the caller's X as its training rows (the transform
reads them for its neighbor graph and for the door's same-input reuse);
the caller keeps the words of X alive and unchanged until this state's next
fit, import or free. No copy is made per fit (the door copied X at every
fit; a copy per fit is a copy per fold). The first MEMBER_OP_EXPORT of the
rows copies them once into the slot, and the state reads that copy from
then on. The embedding is owned by the slot (the entry writes it there).

PASS 3 (lane M-MANI, 2026-12-06): what the C library's fit needs that the Python door sends in its own form:
  - a categorical target ENCODED BY THE CORE (`_c_coded`): int32 class codes with `call.classes` (the schema's
    y_by_param / unlabeled, core/member_host_door.mojo's label encoding; -1 kept), turned into the float32 codes
    the entries read, kept by the state for `graph_` (`codes`); a fold's codes coded again over its rows;
  - `graph_` as three blocks by name (MF_BLOCK_GRAPH_INDPTR .. _DATA), built once after a fit from THE GRAPH
    RECORD (MANIFOLD_FIT_C_PATH = the public door's MANIFOLD_FIT_CURVE | MANIFOLD_FIT_GRAPH_KEEP);
  - metric='precomputed' with a CSR X (core/member_csr_input.mojo's member form, MEMBER_LAYOUT_SPARSE): the k-NN
    distance graph, fitted by the graph fit's ONE body (`_fit_supplied`, shared with MANIFOLD_FIT_GRAPH), the state
    then fitted WITHOUT training rows (`graph_only`: transform and a save refused in Python's words).
  None of it is reached by the Python door's calls (it sends float32 codes, never a sparse X, and asks its graph
  through MANIFOLD_GRAPH_OUT): its calls pay one dtype compare per fit and nothing per row.

The fitted state is OWNED here, in a process-wide store of fixed chunks
(the core/linear_member.mojo form): a slot never moves once minted; the
store's lock covers only mint, free and the handle lookup. SERIAL BY
NATURE here: the store's bookkeeping and the two block copies (memcpy); the
layout and the transform are the entry's own parallel work.
"""
from std.sys.info import size_of
from std.memory import ArcPointer, unsafe_memcpy, unsafe_memset_zero
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_TEST_ROWS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_GIL_FREE
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.abi.abi_residency import MEMBER_DEVICE_DST_TRANSFORM  # audit w1042a: `_embedding_out`, `_transform_rows`
from core.io.io_core import (
    member_handoff_finite, member_handoff_route, member_handoff_write_list, member_is_handoff, member_word_view,
)
from neighbors.handed_slot import handed_attribute_home  # lane w1149: embedding_ of a fit that left it in a slot
# lane w1144: `_target_there`, `_target_home`
from core.io.io_core import (
    MemberHandoff, member_handoff_free, member_handoff_new, member_handoff_read, member_handoff_home, member_words_view,
    member_x_word,
)
from core.io.io_columns import member_handoff_columns, member_identity_columns
from core.io.io_words import member_handoff_mapped, member_y_floats
from core.member_handed_y import handed_labels_unlabeled
from core.member_predict_dst import MemberLeft, member_handoff_zeros
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_Y_FIT
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_DEV_ADOPT
from core.member_handed_dst import MemberHandedDst
from core.member_notices import MEMBER_NOTICE_UMAP_INIT, MEMBER_NOTICE_WORDS, MEMBER_NOTICE_UMAP_NEIGHBORS
from core.spectral_init_notice import umap_neighbors_kept, UMAP_ONE_ROW_TRANSFORM
from umap.curve import fit_umap_curve
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from umap.neighbors_entry_table_umap import (
    UmapConfigWords, UmapTargetWords, umap_fit_call, umap_fit_ex_call, umap_transform_call,
    UMAP_TAIL_LEGACY, UMAP_TAIL_RATES, UMAP_TAIL_EXTRAS, UMAP_FIT_WORD_COMPONENTS,
    UMAP_FIT_WORD_IVF, UMAP_FIT_WORD_RECURSIVE, UMAP_FIT_WORD_SVD, umap_fit_supplied_call, umap_fit_graph_call, umap_neighbors_graph_call,
)
from x_ann.mani_umap_run import (
    umap_check_input, umap_check_neighbors, umap_check_spectral_samples, umap_continuous_target_dims,
    umap_legacy_abi, umap_check_embedding, umap_check_transform_state, umap_check_transform_input,
    umap_transform_reuses_fit, umap_check_transform_output,
    umap_init_shape_matches, umap_init_shape_refusal, umap_check_init_finite,
)
from std.memory import bitcast
from x_decomp.mani_kit_run import MRun, MImage
from umap.mani_umap_init_run import umap_array_start_run, umap_random_start_run, umap_pca_start_run
from core.abi.abi_core import (
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE, MEMBER_HOME_DEVICE, MEMBER_CAN_NOTICES,
    MEMBER_BLOCK_NOTICES, MEMBER_HOME_HOST,
)
from core.member_dtypes import MEMBER_I32, MEMBER_I64, MEMBER_F64
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_mode, entry_ref_vendor
from metrics.metrics_store_ref import metrics_store_find, METRICS_STORE_PREFIX
from core.member_scope_rows import MemberScopeRows, member_scope_rows_in, member_scope_rows_done_in
from core.admitted_rows_gather import admitted_gather_rows_f32, ARG_OUT_OF_RANGE
from core.fold_x_word import fold_x_word
from core.arena_cache_run import arena_cache_free, ARENA_PREFIX_X_PREP
from core.store_entry_table import xp_store_ref  # `_fit_fold_axis`
from umap.neighbors_entry_table_umap import umap_distinct_call, umap_rows_read_call
from umap.neighbors_entry_table_umap import UMAP_METRIC_PRECOMPUTED, UMAP_OP_FIT_KNN, UMAP_OP_FIT_CONN
from umap.neighbors_entry_table_umap import UmapDensityWords, umap_fit_dens_call  # lane w1008: the density fit
from umap.recursive_cells import rec_word
from umap.disconnection import UMAP_NO_CUT, umap_default_cut, umap_metric_code, umap_metric_cut, umap_metric_word
from umap.pair_metrics import UM_GIVEN, UM_MAHALANOBIS, um_keyword, um_values_count
from umap.graph_out import umap_graph_capacity
from umap.text_target import umap_text_dims  # target_metric='string'
from core.member_convert import member_convert
from core.label_values import label_values_texts, label_values_told  # what a fit's class codes stand for
from core.abi.abi_core import MEMBER_FIT_OPTIONS
from core.abi.abi_given import MEMBER_Y_OPTIONAL
from core.step_words import StepWords
from core.member_csr_input import member_csr_given, member_csr_admit, member_csr_offsets_check
from core.label_words_impl import label_dense_codes
from core.member_labels import member_labels_encode_unlabeled, MEMBER_LABELS_ANY_FINITE  # `_fit_numbers`
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime MANIFOLD_KIND_UMAP = 0
#: THE NEW WORDS (lane w1008: 33 until then). Words 0 .. 32 are the module docstring's; words 33 .. 61 are the STATE's
#: own (the curve, the neighbors used, the notices, THE FITTED CONFIG: written by fits and imports, never read from a
#: caller's NEW words, which hold 0 there); words 62 .. 69 are the settings added since:
#:   [62] densmap (0 / 1)  [63] dens_lambda  [64] dens_frac  [65] dens_var_shift  [66] output_dens (0 / 1)
#:   [67] output_metric code (0 'euclidean' / 'l2')  [68] the output metric's argument  [69] the target metric's
#:   argument (minkowski's p)
#: Every one of them is 0 in a state made from all-zero words, which is a fit without any of them.
#: THE OUTPUT METRIC'S VALUES, a tail only a metric with array keywords has (umap/manifold_schema.mojo
#: `umap_output_metric_kwds_hook`): [76] their count, [77 ..] seuclidean's sigma, wminkowski's w or mahalanobis' vinv
#: row by row. A state made without the tail holds 0 in word 76.
#: (lane w1289c) [70] transform_seed as its exact int64 bits, read by a transform alone; the values' tail moved up by one
#: (lane w1289d) [71] disconnection_distance, 0 for None (umap/disconnection.mojo); the tail moved up by one more. THE
#: METRIC'S OWN NUMBERS behind the output metric's values, for a metric that has any: their count, then seuclidean's sigma or
#: mahalanobis' vinv row by row (umap/pair_metrics.mojo); a state made without them holds 0 there. Behind them precomputed_knn,
#: when given: its rows, its columns, the row numbers row by row, the distances row by row (`_knn_word`)
#: [72] unique, 0 or 1 (`_fit_distinct`)
#: [73] recursive_coarsening_ratio  [74] coarse_layout_weights (0 'transition', 1 'fuzzy_union')
#: [75] coarsen_on_layout_weights (0 / 1), read by a fit with init='recursive' alone (`_solver_word`)
comptime MANIFOLD_PARAM_COUNT = 76
comptime MF_RECURSIVE_WORD = 73
comptime MF_UNIQUE_WORD = 72
comptime MF_CUT_WORD = 71
comptime MF_TRANSFORM_SEED_WORD = 70
comptime MF_DENS_WORD = 62
comptime MF_DENS_LAMBDA_WORD = 63
comptime MF_DENS_FRAC_WORD = 64
comptime MF_DENS_SHIFT_WORD = 65
comptime MF_OUTPUT_DENS_WORD = 66
comptime MF_OUTPUT_METRIC_WORD = 67
comptime MF_OUTPUT_ARG_WORD = 68
comptime MF_TARGET_ARG_WORD = 69
comptime MF_OUTPUT_COUNT_WORD = 76
comptime MF_OUTPUT_VALUES_WORD = 77
#: the target metric's word and the code of 'string' in it, 2 above umap/target_places.mojo UMAP_TARGET_STRING (restated
#: in core/member_label_texts.mojo, by which that fit is told the texts)
comptime MF_TARGET_WORD = 16
comptime MF_TARGET_STRING = 16.0
comptime MF_TEXTS_NOT_GIVEN = "TypeError: UMAP target_metric='string' reads the texts of y, and this fit was given numbers: pass one text per row, or target_metric='categorical'"
#: umap-learn's words for a transform of a densMAP model (umap_.py `transform`)
comptime MF_DENS_TRANSFORM = "NotImplementedError: Transforming data into an existing embedding not supported for densMAP."
#: a density fit from a graph of connectivities: the radii of the input space need the edges' distances. umap-learn's one
#: function that takes a graph (umap_.py `simplicial_set_embedding`) reads them from densmap_kwds["graph_dists"] and
#: raises when they are not there; so does this fit, in words
comptime MF_DENS_NO_DISTANCES = "ValueError: UMAP densmap=True and output_dens=True read the distances of the graph's edges, which a graph of connectivities does not hold: fit from X, or from the k-NN distances with metric='precomputed'"
comptime MANIFOLD_INIT_SPECTRAL = 0
comptime MANIFOLD_INIT_RANDOM = 1
comptime MANIFOLD_INIT_PCA = 2
comptime MANIFOLD_INIT_ARRAY = 3
#: 'multi_component' (module docstring, word 20). Its route carries `MEMBER_CAN_NOTICES` in `route.flags`
#: (bindings/member_manifold_boundary_door.mojo): the capability answer of such a plan alone.
comptime MANIFOLD_INIT_COMPONENTS = -1
#: 'tswspectral' (lane w1289d): 'spectral' by another eigensolver (umap/params.mojo UMAP_SPECTRAL_SVD). The fit is told by
#: the option word's UMAP_FIT_WORD_SVD (`_solver_word`); its start is no address, as 'spectral''s.
comptime MANIFOLD_INIT_SVD = -2
#: 'recursive' (lane w1289d; umap/recursive_cells.mojo): told by the option word too (UMAP_FIT_WORD_RECURSIVE).
comptime MANIFOLD_INIT_RECURSIVE = -3
#: `_start`'s answer for 'multi_component' (no start address is -1: 0 is 'spectral', the others are addresses).
comptime MF_START_COMPONENTS = -1
#: A 'multi_component' state's notice triple and its pending word (module docstring, words 21 .. 24).
comptime MF_NOTICE_WORD = 21
comptime MF_NOTICE_PENDING_WORD = 24
comptime MF_INIT_WORD = 20
comptime MF_EXACT_WORD = 30
comptime MF_BLOCK_ROWS = MEMBER_BLOCK_FAMILY
comptime MF_BLOCK_EMBEDDING = MEMBER_BLOCK_FAMILY + 1
#: THE PUBLIC DOOR's flags (lane typed-core-L5, wave 4i; family-local, noted in core/member_abi.mojo), all
#: default off: every existing caller makes the calls it made. They carry what UMAP's public door
#: (bindings/mani_umap_native_door.mojo `_umap_fit` / `_umap_fit_supplied` / `_umap_transform`, recoverable at
#: the parent of the switch commit) did that the member did not:
#: FIT: the neighbor search 'ivf' (the door's option bit `UMAP_FIT_WORD_IVF`; the extended layout, as the door).
#: In `call.flags` (the public door, per fit) or in the plan's `route.flags` (a meta plan, `manifold_member_admit`;
#: route.flags is this family's word: MEMBER_CAN_NOTICES, 2^27, is its only other bit).
comptime MANIFOLD_FIT_IVF = 2251799813685248        # 2^51
#: FIT: hand the entry the curve's words (the door's `out_ab` form, indptr 0) and keep a_, b_ in the state's
#: words 33, 34: `MF_BLOCK_CURVE`, float64 1 x 2. Without it the curve is not asked, as before.
comptime MANIFOLD_FIT_CURVE = 4503599627370496      # 2^52
#: FIT: `call.y` is the door's categorical CODES (float32, one per row, labels numbered 0.. and the unknown label
#: -1: `_umap_target`), for target word 16 = 0 ('categorical'); the whole X only (a fold's codes are not dense).
comptime MANIFOLD_Y_CODES = 9007199254740992        # 2^53
#: FIT from a SUPPLIED n x n CSR graph (`_umap_fit_supplied`): `call.params` = MANIFOLD_GRAPH_WORDS Int words
#: [operation (UMAP_OP_FIT_KNN / UMAP_OP_FIT_CONN), indptr, indices, data, nnz, n, the fitted graph's indptr,
#: indices and data stores (the caller packs them), X given (1 / 0)]; X (when given) the training rows.
#: A fit without X keeps no rows: the state is left unfitted (only its curve is read), as the door kept no
#: transform state.
comptime MANIFOLD_FIT_GRAPH = 18014398509481984     # 2^54
comptime MANIFOLD_GRAPH_WORDS = 10
#: TRANSFORM: the caller's `dst` is zero-filled already (a new public Array): the zero copy is not made again.
comptime MANIFOLD_DST_ZEROED = 36028797018963968    # 2^55
#: TRANSFORM of `UMAP.graph_` (audit lane A5, wave 5 second run; family-local, L5's range; default off): the old
#: attribute door's one typed call (bindings/mani_umap_native_door.mojo `umap_graph_attribute`, recoverable at the
#: parent of the switch commit: `umap_fit_graph_call` over the fit's words and its training rows), moved unchanged.
#: Needs no state (`call.state` 0 is accepted): X is the training rows the caller admitted (host float32 n x d);
#: `call.params` holds MANIFOLD_GRAPH_OUT_WORDS Int words [n_neighbors, n_components, n_epochs, min_dist,
#: spread, set_op_mix_ratio, local_connectivity, seed, learning_rate, repulsion_strength, negative_sample_rate,
#: metric code, metric argument, a, b, target kind, target dims, target_n_neighbors, target_weight, the target
#: values' address, the neighbor search code] (the float ones as their exact float64 bits); THE DESTINATION AS A
#: TABLE OF STORE ADDRESSES: `call.dst.data` is the address of four host Int words [the indptr int64 store, the
#: indices int32 store, the data float32 store, their capacity] (MEMBER_I64, 1 x 4), the caller's three final
#: stores, which the entry writes in place as it wrote the door's; the edge count comes back in `call.out_cols`.
comptime MANIFOLD_GRAPH_OUT = 72057594037927936     # 2^56
comptime MANIFOLD_GRAPH_OUT_WORDS = 21
#: The curve's two words in the state (past the first thirty-three NEW words) and its block.
comptime MF_CURVE_WORD = 33
comptime MF_BLOCK_CURVE = MEMBER_BLOCK_FAMILY + 2
#: THE NEIGHBORS USED (Andrew 2026-12-06: do what umap-learn does): an n_neighbors at or above the fit's rows is
#: truncated (umap/spectral_init_notice.mojo `umap_neighbors_kept`), not refused. Word 35, right after the curve,
#: is the value the fit used (umap-learn's `_n_neighbors`), written by every fit and by an import's DONE; the
#: curve block exports it as its third word (`_n_neighbors`, core/schema/manifold.json). Words 36 .. 38 are the
#: fit's truncation NOTICE (`MEMBER_NOTICE_UMAP_NEIGHBORS`, the given n_neighbors, the rows; code 0: none), set by
#: a fit that truncated and cleared by every fit and import; words 39 .. 41 hold a copy of the 'multi_component'
#: notice (21 .. 23) when both are answered, so the notices block stays one contiguous view.
comptime MF_NEIGHBORS_WORD = 35
comptime MF_TRUNC_NOTICE_WORD = 36
comptime MF_TRUNC_INIT_COPY_WORD = 39
#: THE FITTED CONFIG (old-python-core r2 F14; the old door's `_transform_config` / `_transform_mode` refit refusal,
#: bindings/member_manifold_boundary_door.mojo:341-348 and :1021): words 42 .. 60 hold the settings the last fit (or
#: the imported state) was made under: NEW words 1 .. 15 (the door's config and extras), the exact words 30 .. 32,
#: and the route's numeric mode (`entry_ref_mode`). Written once per fit; a transform compares them with the
#: state's current words and route (19 compares) and refuses in the door's words when they differ, so a fitted UMAP
#: whose set_params carried its fit into new settings (core/member_host_params.mojo `member_host_carry_fit`) is
#: refused at transform, as the Python model was. Exported as MF_BLOCK_CONFIG, float64 1 x 19, the THIRD block of
#: the block-by-index walk (the carry and a save take it along); an import that does not give it (a file saved
#: before it, core/archive_member_manifold.mojo's two blocks) takes the state's own words at DONE. Word 61 is 1
#: while the block was given since the rows block's import.
comptime MF_FIT_CONFIG_WORD = 42
comptime MF_FIT_CONFIG_COUNT = 19
comptime MF_FIT_CONFIG_GIVEN_WORD = 61
comptime MF_STATE_WORDS = 62
comptime MF_BLOCK_CONFIG = MEMBER_BLOCK_FAMILY + 8
comptime MF_REFIT_WORDS = "UMAP parameters or numeric mode changed after fit; refit before transform"
#: THE GRAPH RECORD (lane LEFT, wave 6; moved from the public door's `_umap_graph_record`,
#: bindings/mani_umap_native_door.mojo at 7b534421fe :336-352, a Python tuple the fit kept on the model for
#: `UMAP.graph_`). A FIT with MANIFOLD_FIT_GRAPH_KEEP (the public door's whole-X fit; family-local, default off:
#: every other caller asks nothing and pays nothing) keeps, beside the config words the state already holds
#: (`_config`, the record's `config` and `extras`), the five words `graph_` reads of the fit: [the neighbor
#: search (1 'ivf', 0 'exact'), the target's kind (0 none, 1 categorical codes, 2 l2 rows), its dims, its
#: n_neighbors as the fit used it (NEW word 17, itself a Float64), its weight] as Float64 words (`UmapTargetWords`
#: of `_target`, the record's target words); and for an l2 target its words: borrowed from the caller's y at FIT and copied ONCE
#: into the state by the first export of MF_BLOCK_GRAPH_TARGET (the one copy the door made of y; the caller
#: exports it with the GIL held, as the door copied it). A categorical target's codes are the door's own array
#: (it publishes it, as the record held it: no copy). Two blocks, MF_BLOCK_GRAPH float64 1 x 5 and
#: MF_BLOCK_GRAPH_TARGET float32 rows x dims, by name and, where the state holds them, in a block-by-index walk
#: (`_graph_walk`), so a fitted copy (a Pipeline's `named_steps`) reads `graph_` as the fitted state does. A fit without
#: the flag, a fold fit and a graph fit keep none, and the two exports are refused there.
comptime MANIFOLD_FIT_GRAPH_KEEP = 140737488355328  # 2^47
#: FIT (wave 7 round 2, lane R2-NEI; family-local, default off: every other caller makes the tests it made): the
#: caller (UMAP's public door, both fits) made the old door's checks that stood BEFORE its target, in the old
#: order (X's finite test, n_neighbors, the start array's shape refusal and finite test, init='pca''s
#: n_components, the spectral-sample test), so that a fit with two faults raises the old door's first. The member
#: skips the two SCANS made there (`umap_check_input` of X, `umap_check_init_finite` of the start array) and
#: repeats only the compares.
comptime MANIFOLD_FIT_CHECKED = 281474976710656     # 2^48
#: TRANSFORM, the old door's GIL window over the user's X (wave 7 leftovers; family-local, default off: every other
#: caller makes one call, as before). The old door (f2ed0dbf1e bindings/mani_umap_native_door.mojo `_umap_transform`
#: :818-828) made the state test, X's finite scan, the same-input compare and the reused embedding's copy with the
#: GIL HELD, and released it only around the transform entry. UMAP's public door makes the same two calls:
#: MANIFOLD_TRANSFORM_CHECK (GIL held) runs everything up to the entry and stops there, answering in
#: `call.out_cols` 1 when X was the training rows (the fitted embedding copied into `dst`: the call is complete)
#: and 0 when the entry is still owed; MANIFOLD_TRANSFORM_CHECKED (GIL released) then skips the two scans the
#: first call made (the finite scan and the same-input compare), repeats only the compares and runs the entry.
comptime MANIFOLD_TRANSFORM_CHECK = 562949953421312      # 2^49
comptime MANIFOLD_TRANSFORM_CHECKED = 1125899906842624   # 2^50
comptime MF_BLOCK_GRAPH = MEMBER_BLOCK_FAMILY + 3
comptime MF_BLOCK_GRAPH_TARGET = MEMBER_BLOCK_FAMILY + 4
comptime MF_GRAPH_WORDS = 5
#: THE C LIBRARY'S FIT (pass 3, lane M-MANI, 2026-12-06; family-local; core/schema/manifold.json "fit_flag"): the two
#: words UMAP's public door ORs into every whole-X fit, MANIFOLD_FIT_CURVE | MANIFOLD_FIT_GRAPH_KEEP (2^52 + 2^47),
#: given as one literal because the schema names ONE fit flag (C19). With it a C fit keeps THE GRAPH RECORD, so
#: `graph_` is served by the blocks below exactly as the Python door rebuilds it (the same entry on the same words).
#: Its cost is the door's: five Float64 words per fit, and an l2 target's one copy at the lifetime rule's export.
comptime MANIFOLD_FIT_C_PATH = 4644337115725824
#: `UMAP.graph_` AS THREE BLOCKS (pass 3, lane M-MANI; by name, and in a block-by-index walk only for a state fitted from
#: a supplied graph, `_graph_walk`; the schema's list attribute, C_LIBRARY_PASS3_SPEC.md 2.6 / 9.1 D12): the fitted fuzzy simplicial set in CSR form, indptr int64
#: 1 x (n + 1), indices int32 1 x nnz, data float32 1 x nnz. Built on the FIRST read after a fit from THE GRAPH RECORD
#: (`_graph_build`: the one `umap_fit_graph_call` the Python door's `umap_public_graph` makes through
#: MANIFOLD_GRAPH_OUT, on the same words, the same training rows and target), or written by a fit from a supplied
#: graph (`_fit_csr`), then kept until the next fit, import or free, as Python keeps its `_umap_graph_cache`.
comptime MF_BLOCK_GRAPH_INDPTR = MEMBER_BLOCK_FAMILY + 5
comptime MF_BLOCK_GRAPH_INDICES = MEMBER_BLOCK_FAMILY + 6
comptime MF_BLOCK_GRAPH_DATA = MEMBER_BLOCK_FAMILY + 7
#: THE GRAPH'S OWN INTERMEDIATES (lane w530-t16; by name only, never in a block-by-index walk): umap-learn's
#: `_knn_indices` int32 n x k and `_knn_dists` float32 n x k (the self-first k-NN the fuzzy set was built from, k the
#: n_neighbors the fit used), `_sigmas` and `_rhos` float32 1 x n (the smooth k-NN's bandwidths and local connectivity
#: distances of the data's graph, before any supervised intersection). Built with `graph_` by the first read of any of
#: the five (`_graph_build`: one build answers all five), from THE GRAPH RECORD; a fit computes and keeps nothing more
#: for them. int32 indices (audit w530-t16a): umap-learn's `_knn_indices` is what pynndescent's
#: NNDescent.neighbor_graph returns (umap/umap_.py `nearest_neighbors`), and pynndescent's index heap is int32
#: (`make_heap`); the library has no rule making indices int64 everywhere (kneighbors' int64 is scikit-learn's own).
comptime MF_BLOCK_KNN_INDICES = MEMBER_BLOCK_FAMILY + 9
comptime MF_BLOCK_KNN_DISTS = MEMBER_BLOCK_FAMILY + 10
comptime MF_BLOCK_SIGMAS = MEMBER_BLOCK_FAMILY + 11
comptime MF_BLOCK_RHOS = MEMBER_BLOCK_FAMILY + 12
#: THE LOCAL RADII (lane w1008; the fourth and fifth of the walk when held): umap-learn's `rad_orig_` and `rad_emb_`,
#: float32 1 x n each, written by a fit with output_dens (`_fit_dens`); NaN for a row without a neighbour.
comptime MF_BLOCK_RAD_ORIG = MEMBER_BLOCK_FAMILY + 13
comptime MF_BLOCK_RAD_EMB = MEMBER_BLOCK_FAMILY + 14
#: UMAP(unique=True) OVER ROWS WITH EQUALS (lane w1289d; `_fit_distinct`): such a state is a fit of the m distinct rows, in
#: the order of their first appearance, everything it holds m rows long, and MF_BLOCK_INVERSE, int32 1 x n, the distinct row
#: of each of the caller's n rows: the last block of the walk. By name MF_BLOCK_EMBEDDING and the two radii are the n rows'
#: (`_spread`), as umap-learn's embedding_ is; in the walk they are the m rows', which MF_BLOCK_EMBEDDING_DISTINCT gives by
#: name for the model file.
comptime MF_BLOCK_INVERSE = MEMBER_BLOCK_FAMILY + 15
comptime MF_BLOCK_EMBEDDING_DISTINCT = MEMBER_BLOCK_FAMILY + 16
#: Python's words for a model fitted from a graph without X (bindings/mani_umap_native_door.mojo
#: `umap_transform_refused_without_x`, bindings/mojolearn/_umap_impl.py :434-436 `register` "need" row).
comptime MF_NO_X_TRANSFORM = "ValueError: UMAP transform needs the training rows: this model was fitted from a graph without X; fit(X, graph=...) keeps X for transform"
comptime MF_NO_X_SAVE = "ValueError: UMAP save needs the training rows: this model was fitted from a graph without X; fit(X, graph=...) keeps X and can be saved"

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
# MEMBER_CAN_NOTICES on every plan (Andrew 2026-12-06): any fit over no more rows than n_neighbors truncates it
# and keeps umap-learn's warning as its notice (THE NEIGHBORS USED), so every caller takes the notices, one export
# call per fitted unit (core/member_notices.mojo `member_notices_take`: per fit, never per row). Before, only an
# init='multi_component' plan advertised it through its route (lane umap-optin-1, 2026-11-28); that route word is
# still what the public door reads to ask the init notice (bindings/member_manifold_boundary_door.mojo `_umap_notice`).
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    | MEMBER_CAN_TEST_ROWS | MEMBER_CAN_ROW_INDEX | MEMBER_CAN_NOTICES | MEMBER_Y_OPTIONAL)
comptime _EST = "UMAP"


struct ManifoldMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var params: List[Float64]
    var rows_addr: Int          # the training rows: borrowed X, or `rows` once owned
    var rows: List[Float32]
    var embedding: List[Float32]
    var n: Int
    var features: Int
    var embedding_rows: Int     # rows of the embedding block an import gave (checked at DONE)
    var rows_slot: Int          # THE FITTED-ROWS SLOT of a fold fit on the metrics store (-1: none)
    var rows_store: EntryRef    # the store that slot is in
    # THE GRAPH RECORD (lane LEFT, wave 6): its five words (empty: none kept), an l2 target's words once owned,
    # the borrowed l2 target until then (0: none), and its rows.
    var graph: List[Float64]
    var target: List[Float32]
    var target_addr: Int
    var target_rows: Int
    # Pass 3 (lane M-MANI): the C library's categorical CODES as float32 (`_c_codes`: the core's label encoding of
    # the caller's y, the -1 rows kept -1), owned by the state; `graph_`'s three CSR stores and their edge count (-1:
    # not built since the last fit); and a fit from a CSR graph without X (`_fit_csr`): no training rows.
    var codes: List[Float32]
    var codes_next: List[Float32]   # the coming fit's codes, swapped into `codes` once that fit is past its refusals
    var graph_indptr: List[Int64]
    var graph_indices: List[Int32]
    var graph_data: List[Float32]
    var graph_nnz: Int
    var graph_only: Bool
    # lane w530-t16: the graph's own intermediates, umap-learn's `_knn_indices` / `_knn_dists` (n x k) and `_sigmas` /
    # `_rhos` (n), built with `graph_` by the first read of any of the five after a fit or a load (`_graph_build`) and
    # kept until the next fit, import or free; empty when not read (nothing is kept for a caller who does not ask)
    var knn_indices: List[Int32]
    var knn_dists: List[Float32]
    var sigmas: List[Float32]
    var rhos: List[Float32]
    # lane w1008: umap-learn's `rad_orig_` and `rad_emb_` (n each), the log local radius of every training row in the
    # input space and in the embedding, written by a fit with output_dens and kept until the next fit, import or
    # free; empty otherwise (a fit that does not ask keeps and computes nothing for them)
    var rad_orig: List[Float32]
    var rad_emb: List[Float32]
    # lane w1144: a fit's y that came in a slot (none or one: `_target_there`), which `target_addr` names by its word until a
    # reader of host words brings it home (`_target_home`); `target_next` the coming fit's, as `codes_next`
    var target_there: List[ArcPointer[MemberLeft]]
    var target_next: List[ArcPointer[MemberLeft]]
    # lane w1289d: MF_BLOCK_INVERSE, and the embedding and the radii of the caller's n rows (`_spread`); empty for every
    # state but a unique=True one of rows with equals
    var inverse: List[Int32]
    var spread: List[Float32]
    var spread_orig: List[Float32]
    var spread_emb: List[Float32]

    def __init__(out self):
        self.fitted = False
        self.params = List[Float64]()
        self.rows_addr = 0
        self.rows = List[Float32]()
        self.embedding = List[Float32]()
        self.n = 0
        self.features = 0
        self.embedding_rows = 0
        self.rows_slot = -1
        self.rows_store = entry_ref_unresolved()
        self.graph = List[Float64]()
        self.target = List[Float32]()
        self.target_addr = 0
        self.target_rows = 0
        self.codes = List[Float32]()
        self.codes_next = List[Float32]()
        self.graph_indptr = List[Int64]()
        self.graph_indices = List[Int32]()
        self.graph_data = List[Float32]()
        self.graph_nnz = -1
        self.graph_only = False
        self.knn_indices = List[Int32]()
        self.knn_dists = List[Float32]()
        self.sigmas = List[Float32]()
        self.rhos = List[Float32]()
        self.rad_orig = List[Float32]()
        self.rad_emb = List[Float32]()
        self.target_there = List[ArcPointer[MemberLeft]]()
        self.target_next = List[ArcPointer[MemberLeft]]()
        self.inverse = List[Int32]()
        self.spread = List[Float32]()
        self.spread_orig = List[Float32]()
        self.spread_emb = List[Float32]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# ManifoldMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE drops the fitted-rows slot first, then the state's lists are freed after the unlock). V7 / 7: the
# store became MemberStoreTable[ManifoldMemberSlot] (generation / live moved from the slot to the store's cell); name
# and version moved together.
# V4 (lane umap-optin-1, 2026-11-28): the slot no longer holds a notices list (V3's layout, lane sc-hotpath-fix-1);
# a 'multi_component' state keeps its one notice in its own parameter words. The layout is V2's again, under a
# new name so that no image built from another layout shares the slot.
# V5 (lane LEFT, wave 6): the slot gained THE GRAPH RECORD (`graph`, `target`, `target_addr`, `target_rows`).
# V6 (pass 3, lane M-MANI): the slot gained `codes`, the three `graph_` stores, `graph_nnz` and `graph_only`.
# V6 / 6 (lane fix-slots, 2026-12-06): lane M-MANI moved the name from the recorded V5 and left the version at 3; both now 6
# V8 / 8 (lane w530-t16): the slot gained the graph's `knn_indices`, `knn_dists`, `sigmas` and `rhos`; name and version
# moved together.
# V9 / 9 (lane w1008): the slot gained `rad_orig` and `rad_emb`; name and version moved together.
# V10 / 10 (lane w1144): the slot gained `target_there` and `target_next`; name and version moved together.
# V11 / 11 (lane w1289d): the slot gained `inverse`, `spread`, `spread_orig` and `spread_emb`.
comptime _STORE = MemberStore[ManifoldMemberSlot, "MojolearnManifoldMemberStoreV11", 11, "UMAP", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[ManifoldMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(words: _F64P, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock; a default state has no rows, no
    fitted-rows slot, no codes and no graph record)."""
    var state = ManifoldMemberSlot()
    # the NEW words, then the curve's two (MF_CURVE_WORD: written by a MANIFOLD_FIT_CURVE fit), the neighbors
    # used and the truncation notice (MF_NEIGHBORS_WORD .. MF_STATE_WORDS - 1): one allocation per state, as before
    var params = List[Float64](length=max(count + 2, MF_STATE_WORDS), fill=0.0)
    for i in range(count):  # small-loop(params: the seventy NEW words)
        # (lane w1008) words 33 .. 61 are the state's own: a caller's NEW words are not read there
        if i < MF_CURVE_WORD or i >= MF_STATE_WORDS:
            params[i] = words[unsafe_offset=i]
    state.params = params^
    return _STORE.mint(state^)


def _drop_graph(slot: _SlotPtr):
    """THE GRAPH RECORD forgotten (a new or freed slot, a refit, a graph fit, an import of the rows), and with it
    `graph_`'s three stores (lane M-MANI: built from the record, so they go with it). The C codes (`codes`) are not
    dropped here: a fit reads them through its target words after this call; the next C fit replaces them."""
    slot[].graph = List[Float64]()
    slot[].target = List[Float32]()
    slot[].target_addr = 0
    slot[].target_rows = 0
    slot[].target_there = List[ArcPointer[MemberLeft]]()
    slot[].graph_indptr = List[Int64]()
    slot[].graph_indices = List[Int32]()
    slot[].graph_data = List[Float32]()
    slot[].graph_nnz = -1
    # lane w530-t16: the graph's k-NN, sigmas and rhos go with it (built from the same record)
    slot[].knn_indices = List[Int32]()
    slot[].knn_dists = List[Float32]()
    slot[].sigmas = List[Float32]()
    slot[].rhos = List[Float32]()
    # lane w1008: the radii of a fit with output_dens are that fit's
    slot[].rad_orig = List[Float32]()
    slot[].rad_emb = List[Float32]()
    # lane w1289d: and the rows a fit's equals were taken from
    slot[].inverse = List[Int32]()
    slot[].spread = List[Float32]()
    slot[].spread_orig = List[Float32]()
    slot[].spread_emb = List[Float32]()


def _spread_rows(inverse: List[Int32], words: List[Float32], cols: Int) -> List[Float32]:
    """The distinct rows' `words`, `cols` a row, as the caller's rows, over the host's cores."""
    var n = len(inverse)
    var dst = List[Float32](unsafe_uninit_length=max(n * cols, 1))
    var ip = inverse.unsafe_ptr()
    var src = Int(words.unsafe_ptr())
    var to = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * cols)
    var chunk = host_predict_chunk(n, tasks)

    def _task(t: Int) {imm ip, imm src, imm to, imm n, imm cols, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native output marshaling: this task's rows
            unsafe_memcpy(dest=_F32P(unsafe_from_address=to + 4 * i * cols),
                          src=_F32P(unsafe_from_address=src + 4 * Int(ip[unsafe_offset=i]) * cols), count=cols)

    host_parallelize(_task, tasks)
    _ = len(inverse) + len(words)  # read through their addresses above
    return dst^


def _spread(slot: _SlotPtr):
    """MF_BLOCK_INVERSE's rows of the embedding and of the two radii: once per fit of rows with equals, or its import."""
    slot[].spread = _spread_rows(slot[].inverse, slot[].embedding, Int(slot[].params[2]))
    if _radii_held(slot):
        slot[].spread_orig = _spread_rows(slot[].inverse, slot[].rad_orig, 1)
        slot[].spread_emb = _spread_rows(slot[].inverse, slot[].rad_emb, 1)


def _gathered(view: MemberMatrix, words: Int, index: MemberMatrix, picked: List[Int32], n: Int, mut dst: List[Float32]) raises:
    """The rows `picked` (each a row of the fit: of `view`, or of its rows under the call's row index) of `words` four-byte
    words each, into `dst`: over the host's cores, bits as they are."""
    var m = len(picked)
    dst = List[Float32](unsafe_uninit_length=max(m * words, 1))
    var wide = index.dtype == MEMBER_I64
    if index.rows > 0 and not wide and index.dtype != MEMBER_I32:
        raise Error("TypeError: a UMAP member reads a host int32 or int64 row index")
    var rows = List[Int](unsafe_uninit_length=m)
    for k in range(m):  # native input marshaling: the rows' numbers
        var r = Int(picked[k])
        if index.rows > 0:
            r = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index.data)[unsafe_offset=r]) if wide else Int(
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=index.data)[unsafe_offset=r])
        if r < 0 or r >= n:
            raise Error("IndexError: a UMAP fold's row " + String(r) + " is not a row of the data")
        rows[k] = r
    var rp = rows.unsafe_ptr()
    var src = view.data
    var to = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(m, m * words)
    var chunk = host_predict_chunk(m, tasks)

    def _task(t: Int) {imm rp, imm src, imm to, imm m, imm words, imm chunk}:
        for k in range(t * chunk, min((t + 1) * chunk, m)):  # native input marshaling: this task's rows
            unsafe_memcpy(dest=_F32P(unsafe_from_address=to + 4 * k * words),
                          src=_F32P(unsafe_from_address=src + 4 * rp[unsafe_offset=k] * words), count=words)

    host_parallelize(_task, tasks)
    _ = len(rows)  # read through its address above


def _no_columns(call: _CallPtr) raises:
    if call[].column_index.rows > 0 or (call[].row_index.rows > 0 and call[].x.home == MEMBER_HOME_DEVICE):
        raise Error("TypeError: a UMAP member reads host views under a host row index (no column index)")


def _store(slot: _SlotPtr, call: _CallPtr, fit: Bool) -> Optional[EntryRef]:
    """THE RESIDENT-STORE ROUTE (lane vdf-scope-cluster7): the metrics image's store published for the route's
    (mode, vendor) (core/metrics_store_ref.mojo; a host image publishes none), under the caller's scope with X's
    pin. A fit with init='pca' needs the hand-off store too (`_fit_fold_axis`)."""
    if call[].scope == MEMBER_SCOPE_NONE or call[].pin == 0:
        return Optional[EntryRef]()
    if fit and Int(slot[].params[MF_INIT_WORD]) == MANIFOLD_INIT_PCA and not member_handoff_route(call[].route):
        return Optional[EntryRef]()
    return metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))


def _fold_y(call: _CallPtr, mut words: List[Float32]) raises -> MemberMatrix:
    """The target's rows under the call's row index, gathered on the host cores (y is a parameter-sized block
    the entry uploads itself; X never crosses here)."""
    var y = call[].y
    var index = call[].row_index
    _dense(y, "y")
    var n = index.rows
    words = List[Float32](unsafe_uninit_length=max(n * y.cols, 1))
    var status: Int
    if index.dtype == MEMBER_I64:
        status = admitted_gather_rows_f32[DType.int64](y.data, y.rows, y.cols, index.data, n,
            Int(words.unsafe_ptr()))
    elif index.dtype == MEMBER_I32:
        status = admitted_gather_rows_f32[DType.int32](y.data, y.rows, y.cols, index.data, n,
            Int(words.unsafe_ptr()))
    else:
        raise Error("TypeError: a UMAP member reads a host int32 or int64 row index")
    if status == ARG_OUT_OF_RANGE:
        raise Error("UMAP continuous y must be finite with one row per sample")
    return MemberMatrix(Int(words.unsafe_ptr()), n, y.cols)


def _drop_rows_slot(slot: _SlotPtr) raises:
    """Free THE FITTED-ROWS SLOT (a new fit's rows, an import, a free or the first export replace it)."""
    if slot[].rows_slot >= 0:
        var held = slot[].rows_slot
        slot[].rows_slot = -1
        arena_cache_free(slot[].rows_store, held)


def _dense(view: MemberMatrix, what: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a UMAP member reads " + what + " as a dense host float32 view")


def _exact(slot: _SlotPtr, index: Int) -> Int:
    """An integer setting's exact int64 bits (words 30 .. 32)."""
    return Int(bitcast[DType.int64](slot[].params[MF_EXACT_WORD + index]))


@always_inline
def _setting_word(slot: _SlotPtr, i: Int) -> Float64:
    """The i-th word of THE FITTED CONFIG as the state's current settings hold it (NEW words 1 .. 15, then the
    exact words 30 .. 32)."""
    if i < 15:
        return slot[].params[1 + i]
    return slot[].params[MF_EXACT_WORD + i - 15]


def _keep_config(slot: _SlotPtr, mode: Int):
    """THE FITTED CONFIG written from the state's own words and the route's mode: once per fit (and at an import's
    DONE without the block). 19 word copies."""
    for i in range(MF_FIT_CONFIG_COUNT - 1):  # small-loop(the eighteen setting words, once per fit)
        slot[].params[MF_FIT_CONFIG_WORD + i] = _setting_word(slot, i)
    slot[].params[MF_FIT_CONFIG_WORD + MF_FIT_CONFIG_COUNT - 1] = _mode_word(slot, mode)


def _mode_word(slot: _SlotPtr, mode: Int) -> Float64:
    """THE FITTED CONFIG's last word: the route's numeric mode, and above its one bit a 40-bit hash (FNV-1a over the
    words' bits) of a non-euclidean output metric's code, argument and values, so that a transform after set_params
    changed the output metric is refused as every other changed setting is. The mode alone for a euclidean one.
    A disconnection distance and the numbers of a seuclidean or mahalanobis metric are in the hash too. Once per fit and per transform."""
    ref w = slot[].params
    var tail = MF_OUTPUT_VALUES_WORD + Int(w[MF_OUTPUT_COUNT_WORD])
    var numbers = Int(w[tail])  # the metric's own (`_metric_numbers`)
    if w[MF_OUTPUT_METRIC_WORD] == 0.0 and w[MF_CUT_WORD] == 0.0 and numbers == 0:
        return Float64(mode)
    var h = UInt64(0xCBF29CE484222325)
    if w[MF_CUT_WORD] != 0.0:
        h = (h ^ bitcast[DType.uint64](w[MF_CUT_WORD])) * UInt64(0x100000001B3)
    for k in range(numbers):  # small-loop(the metric's own values)
        var number = bitcast[DType.uint64](w[tail + 1 + k])
        h = (h ^ (number >> UInt64(29)) ^ number) * UInt64(0x100000001B3)
    h = (h ^ bitcast[DType.uint64](w[MF_OUTPUT_METRIC_WORD])) * UInt64(0x100000001B3)
    h = (h ^ bitcast[DType.uint64](w[MF_OUTPUT_ARG_WORD])) * UInt64(0x100000001B3)
    for k in range(Int(w[MF_OUTPUT_COUNT_WORD])):  # small-loop(the metric's own values)
        var held = bitcast[DType.uint64](w[MF_OUTPUT_VALUES_WORD + k])
        h = (h ^ (held >> UInt64(29)) ^ held) * UInt64(0x100000001B3)
    h = h ^ (h >> UInt64(32))
    return Float64(mode + 2 * (1 + Int(h & UInt64(0xFFFFFFFFFF))))


def _refuse_changed_config(slot: _SlotPtr, call: _CallPtr) raises:
    """The old door's refit refusal: the settings and mode of the state against those the fit recorded, compared
    by their bits (a NaN word equals itself). Once per transform call, 19 compares."""
    for i in range(MF_FIT_CONFIG_COUNT - 1):  # small-loop(the eighteen setting words, once per transform)
        if (bitcast[DType.int64](_setting_word(slot, i))
                != bitcast[DType.int64](slot[].params[MF_FIT_CONFIG_WORD + i])):
            raise Error(MF_REFIT_WORDS)
    if _mode_word(slot, entry_ref_mode(call[].route.entry)) != slot[].params[MF_FIT_CONFIG_WORD + MF_FIT_CONFIG_COUNT - 1]:
        raise Error(MF_REFIT_WORDS)


def _config(slot: _SlotPtr, n: Int) -> UmapConfigWords:
    """The door's `_umap_config_words`, from the NEW words 1 .. 15 (n_neighbors,
    n_epochs and the seed from their exact words 30 .. 32), with n_neighbors as
    a fit (or transform) over `n` training rows uses it (`umap_neighbors_kept`:
    umap-learn's truncation; one compare per call)."""
    ref w = slot[].params
    var cfg = UmapConfigWords(umap_neighbors_kept(_exact(slot, 0), n), Int(w[2]), _exact(slot, 1), w[4], w[5], w[6],
        w[7], _exact(slot, 2), w[9], w[10], Int(w[11]), Int(w[12]), w[13], w[14], w[15])
    if w[MF_OUTPUT_METRIC_WORD] != 0.0:
        cfg.output_metric = Int(w[MF_OUTPUT_METRIC_WORD])
        cfg.output_arg = w[MF_OUTPUT_ARG_WORD]
        for k in range(Int(w[MF_OUTPUT_COUNT_WORD])):  # small-loop(the metric's own values, once per fit)
            cfg.output_values.append(w[MF_OUTPUT_VALUES_WORD + k])
    cfg.metric = umap_metric_word(cfg.metric, _cut(slot, cfg.metric))
    return cfg^


def _metric_numbers(slot: _SlotPtr, d: Int, mut cfg: UmapConfigWords) raises:
    """The numbers seuclidean and mahalanobis read beside rows of d features (umap/pair_metrics.mojo), out of the NEW words'
    tail into `cfg`: `metric_kwds`' own, or, left out with two features, ones and the identity (umap-learn's placeholders); any
    other width must be given them. One compare for every other metric, once per fit, transform and `graph_`."""
    var code = umap_metric_code(cfg.metric)
    var count = um_values_count(code, d)
    if count == 0:
        return
    ref w = slot[].params
    var at = MF_OUTPUT_VALUES_WORD + Int(w[MF_OUTPUT_COUNT_WORD])
    var held = Int(w[at])
    if held != count and (held != 0 or d != 2):
        var shape = "(" + String(d) + (", " + String(d) + ")" if code == UM_MAHALANOBIS else String(",)"))
        raise Error("ValueError: metric '" + ("mahalanobis" if code == UM_MAHALANOBIS else "seuclidean")
            + "' needs metric_kwds={'" + um_keyword(code) + "': ...} with an array of shape " + shape + ", got "
            + String(held) + " values")
    for k in range(count):  # small-loop(the metric's own values)
        if held != 0:
            cfg.metric_values.append(Float32(w[at + 1 + k]))
        else:
            cfg.metric_values.append(Float32(1.0) if code != UM_MAHALANOBIS or k % (d + 1) == 0 else Float32(0.0))
    cfg.metric_arg = Float64(Int(cfg.metric_values.unsafe_ptr()))


def _knn_word(slot: _SlotPtr) -> Int:
    """The word of precomputed_knn's rows in the state's words, behind the metric's own numbers; -1 for a state without one."""
    ref w = slot[].params
    var at = MF_OUTPUT_VALUES_WORD + Int(w[MF_OUTPUT_COUNT_WORD])
    at += 1 + Int(w[at])
    if at + 1 >= len(w) or w[at] == 0.0:
        return -1
    return at


def _given_knn(slot: _SlotPtr, n: Int, mut cfg: UmapConfigWords) raises -> Bool:
    """precomputed_knn into `cfg` in the place of the search: its first n_neighbors columns, the row numbers and then the
    distances, under the word UM_GIVEN (umap/pair_metrics.mojo), the cut that of the metric's name. False, one load and two
    compares, for a state without one. Once per fit and per `graph_`."""
    var at = _knn_word(slot)
    if at < 0:
        return False
    ref w = slot[].params
    var rows = Int(w[at])
    var cols = Int(w[at + 1])
    var k = cfg.n_neighbors
    if rows != n or cols < k:
        raise Error("ValueError: UMAP precomputed_knn is " + String(rows) + " x " + String(cols) + "; this fit needs "
            + String(n) + " rows of at least n_neighbors=" + String(k))
    cfg.metric_values = List[Float32](unsafe_uninit_length=2 * n * k)
    for i in range(n):  # native data loop (n x k words, a fit that was given its k-NN)
        for j in range(k):
            cfg.metric_values[i * k + j] = bitcast[DType.float32](UInt32(Int(w[at + 2 + i * cols + j])))
            cfg.metric_values[(n + i) * k + j] = Float32(w[at + 2 + (n + i) * cols + j])
    cfg.metric = umap_metric_word(UM_GIVEN, umap_metric_cut(cfg.metric))
    cfg.metric_arg = Float64(Int(cfg.metric_values.unsafe_ptr()))
    return True


def _cut(slot: _SlotPtr, metric: Int) -> Float32:
    """The fit's disconnection distance: the given one, or the metric's own (`umap_default_cut`); infinity for none."""
    var given = slot[].params[MF_CUT_WORD]
    return umap_default_cut(metric) if given == 0.0 else Float32(given)


def _target_config(slot: _SlotPtr, target: UmapTargetWords, mut cfg: UmapConfigWords):
    """A continuous target's metric into the fit's words (word 16's code k + 2 as the k-NN's k; 1 is the euclidean
    -1 the config holds). Once per fit."""
    if target.kind == 2 and slot[].params[16] > 1.0:
        cfg.target_metric = Int(slot[].params[16]) - 2
        cfg.target_arg = slot[].params[MF_TARGET_ARG_WORD]


def _record_word(ivf: Bool, cfg: UmapConfigWords) -> Float64:
    """THE GRAPH RECORD's first word: bit 0 the neighbor search (1 'ivf'), bits 1 .. 4 the target's metric code plus 1
    (0: euclidean) and bits 5 .. 36 its argument's float32 bits, which float64 holds exactly. 0 or 1, the word of
    every record before, unless the target is continuous under another metric."""
    var word = Int64(1 if ivf else 0)
    if cfg.target_metric != -1:
        word |= Int64(cfg.target_metric + 1) << Int64(1)
        word |= Int64(bitcast[DType.uint32](Float32(cfg.target_arg))) << Int64(5)
    return Float64(word)


def _record_target(word: Float64, mut cfg: UmapConfigWords) -> Int:
    """`_record_word` read back: the target's metric into `cfg`; returns the neighbor search."""
    var bits = Int64(word)
    var code = Int((bits >> Int64(1)) & Int64(15))
    if code > 0:
        cfg.target_metric = code - 1
        cfg.target_arg = Float64(bitcast[DType.float32](UInt32((bits >> Int64(5)) & Int64(0xFFFFFFFF))))
    return Int(bits & Int64(1))


def _neighbors_notice(slot: _SlotPtr, n: Int, kept: Int):
    """A fit's THE NEIGHBORS USED words (MF_NEIGHBORS_WORD): the value used, and the truncation notice when it
    differs from the n_neighbors given (cleared otherwise). Once per fit."""
    var given = _exact(slot, 0)
    slot[].params[MF_NEIGHBORS_WORD] = Float64(kept)
    if kept != given:
        slot[].params[MF_TRUNC_NOTICE_WORD] = Float64(MEMBER_NOTICE_UMAP_NEIGHBORS)
        slot[].params[MF_TRUNC_NOTICE_WORD + 1] = Float64(given)
        slot[].params[MF_TRUNC_NOTICE_WORD + 2] = Float64(n)
    else:
        slot[].params[MF_TRUNC_NOTICE_WORD] = 0.0


def _start_nearest(call: _CallPtr, address: Int, n: Int, nc: Int) raises -> List[Float32]:
    """The distance of every row of a given start (n x nc float32 words at `address`) to its nearest other row, 0 for
    a row that has an equal: the neighbor graph's operation (umap/neighbors_entry_table_umap.mojo UMAP_OP_GRAPH) with
    one neighbor beside the row itself, on this fit's column and by this fit's own search, so that a fit with
    neighbors='ivf' makes no all-pairs pass here (equal rows share a list: it finds them too). Once per fit from an
    array; no other start calls it."""
    var indptr = List[Int64](length=n + 1, fill=Int64(0))
    var indices = List[Int32](length=n, fill=Int32(0))
    var nearest = List[Float32](length=n, fill=Float32(0.0))
    var search = 1 if ((call[].flags | call[].route.flags) & MANIFOLD_FIT_IVF) != 0 else 0
    _ = umap_neighbors_graph_call(call[].route.entry.call, address, Int(indptr.unsafe_ptr()),
        Int(indices.unsafe_ptr()), Int(nearest.unsafe_ptr()), 0, 0, 0, n, nc, 2, search, -1, -1, -1, 1.0, 1.0)
    _ = len(indptr)  # written through their addresses above
    _ = len(indices)
    return nearest^


def _start_rows(mut run: MRun, k: Int, call: _CallPtr, n: Int, d: Int) raises -> Int:
    """The rows of a caller's hand-off slot as a matrix of the 'pca' start's run, copied device to device into the x_decomp
    image's own pool (x_decomp/member_store.mojo XP_DEV_ADOPT), as the family's fits take one. Tested first, on the device,
    in the fit's words: the start would answer them otherwise. Once per such fit."""
    if not member_handoff_finite(call[].route, call[].x):
        raise Error("UMAP input coordinates must be finite")
    var taken = xp_transport_call(call[].route.fifth, XP_DEV_ADOPT, List[Int](), [call[].x.data, n * d])
    try:
        return run.adopt(k, taken, n, d, "X")  # (the run's from here)
    except problem:
        arena_cache_free(call[].route.fifth, taken)
        raise problem^


def _start(slot: _SlotPtr, call: _CallPtr, x_word: Int, d: Int, n: Int, nc: Int, mut words: List[Float32]) raises -> Int:
    """The door's `_umap_initial` (bindings/mani_umap_native_door.mojo): 0 for
    'spectral'; 'random' / 'pca' run the start on the two x_decomp images
    (`route.second` the 'identical' one, `route.third` the default mode's)
    into `words` (the door's `mk_out2` host copy) and answer its address; an
    array, after the door's shape refusal and finite test, runs there too.
    Every start ends laid into [0, 10] by component (umap/mani_umap_init_run.mojo
    THE ONE RULE OF EVERY START). `x_word`: the host rows of the fit, which pca reads,
    or the slot that holds them (`_start_rows`): one the caller handed, or a fold of a resident X (`_fit_fold_axis`).

    'multi_component' (lane umap-optin-1): `MF_START_COMPONENTS`, after the
    door's spectral-sample refusal (made here, where the door makes it: the
    caller's own test below is skipped for it, as for every start that is
    not 'spectral'). It is decided by its code before the images are read:
    the route carries the two x_decomp images for every init, on both columns
    (decomposition/member_route_rows_fam2e.mojo `manifold_route_row`: the
    route is resolved without the parameters), and this start's image words
    are zero."""
    var code = Int(slot[].params[MF_INIT_WORD])
    if code == MANIFOLD_INIT_SPECTRAL:
        return 0
    var given = 0  # the array's address, for the array start alone
    if code == MANIFOLD_INIT_ARRAY:
        var address = Int(slot[].params[MF_INIT_WORD + 1])
        var rows = Int(slot[].params[MF_INIT_WORD + 2])
        var cols = Int(slot[].params[MF_INIT_WORD + 3])
        if address == 0 and (call[].flags & MEMBER_SEEDS_LENT) != 0 and call[].eval_x.given():
            # (pass 3, lane M-MANI) the C library's init array: no address in the NEW words (the schema packs the
            # code alone); the state's own float32 copy, made at construction, LENT at this fit in `call.eval_x`
            # (core/member_host_door.mojo `_aux_lend`; eval_x, never y: y is this estimator's target). Then the
            # door's shape refusal and finite test below, unchanged
            _dense(call[].eval_x, "the init array")
            address = call[].eval_x.data
            rows = call[].eval_x.rows
            cols = call[].eval_x.cols
        if not umap_init_shape_matches(rows, cols, n, nc):
            var refusal = umap_init_shape_refusal("(" + String(rows) + ", " + String(cols) + ")", n, nc)
            raise refusal^
        if (call[].flags & MANIFOLD_FIT_CHECKED) == 0:  # else the caller tested it, at the old door's place
            umap_check_init_finite(address, rows * cols)
        given = address
    if code == MANIFOLD_INIT_COMPONENTS:
        umap_check_spectral_samples(False, n, nc)
        return MF_START_COMPONENTS
    if code == MANIFOLD_INIT_SVD or code == MANIFOLD_INIT_RECURSIVE:
        umap_check_spectral_samples(False, n, nc)
        return 0
    ref w = slot[].params
    var seed_word = _exact(slot, 2) & 0xFFFFFFFF
    var run = MRun()
    try:
        var k = run.image(MImage(call[].route.second, Int(w[MF_INIT_WORD + 6]), Int(w[MF_INIT_WORD + 4]),
            w[MF_INIT_WORD + 5] != 0.0, -1))
        var start = -1
        if code == MANIFOLD_INIT_RANDOM:
            start = umap_random_start_run(run, k, n, nc, seed_word)
        elif code == MANIFOLD_INIT_ARRAY:
            var nearest = _start_nearest(call, given, n, nc)
            start = umap_array_start_run(run, k, given, Int(nearest.unsafe_ptr()), n, nc, seed_word)
            _ = len(nearest)  # read through its address above
        else:
            var hk = run.image(MImage(call[].route.third, Int(w[MF_INIT_WORD + 9]), Int(w[MF_INIT_WORD + 7]),
                w[MF_INIT_WORD + 8] != 0.0, -1))
            var rows = (_start_rows(run, k, call, n, d) if member_is_handoff(call[].x)
                        else run.from_snapshot(k, x_word, n, d, 2, "X"))
            start = umap_pca_start_run(run, k, hk, rows, n, nc, seed_word)
        var count = n * nc
        words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=run.addr(start)), count=count)
    finally:
        run.close()
    return Int(words.unsafe_ptr())


def _solver_word(slot: _SlotPtr) -> Int:
    """The fit's option bits of init='tswspectral' or 'recursive', else 0. Once per fit."""
    ref w = slot[].params
    var code = Int(w[MF_INIT_WORD])
    if code == MANIFOLD_INIT_RECURSIVE:
        return UMAP_FIT_WORD_RECURSIVE * rec_word(Int(w[MF_RECURSIVE_WORD]), w[MF_RECURSIVE_WORD + 1] != 0.0,
                                                  w[MF_RECURSIVE_WORD + 2] != 0.0)
    return UMAP_FIT_WORD_SVD if code == MANIFOLD_INIT_SVD else 0


def _numbers_as_labels(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """A categorical target that comes as numbers: a meta-estimator whose own y is numbers (a regressor at a Pipeline's
    end) hands its steps y as given. The C door's own fit has encoded its labels, the Python door's codes say so."""
    var y = call[].y
    return (y.rows > 0 and slot[].params[MF_TARGET_WORD] == 0.0 and (call[].flags & MANIFOLD_Y_CODES) == 0
            and (y.dtype & 255) != MEMBER_I32 and y.home != MEMBER_HOME_DEVICE)


def _fit_numbers(slot: _SlotPtr, call: _CallPtr) raises:
    """The fit of a categorical target of numbers (`_numbers_as_labels`): every distinct number is a label and -1 an
    unlabeled row, as umap-learn reads y (its categorical distance asks only whether two are equal). They are encoded by
    the body the C door's own fit encodes them with, and the fit reads the codes. One encode per such fit."""
    var y = call[].y
    var classes = call[].classes
    if member_is_handoff(y):  # (lane w1144: coded where they lie)
        var held = List[MemberLeft]()
        var coded = y
        var found = handed_labels_unlabeled(call[].route, coded, _EST, held, True)
        call[].y = coded
        call[].classes = found.count()
        try:
            _fit(slot, call)
        finally:
            call[].y = y
            call[].classes = classes
        _ = len(held)  # the codes' slot, read through the call's view above
        return
    var codes = List[Int32]()
    var labels = member_labels_encode_unlabeled(y, _EST, codes, MEMBER_LABELS_ANY_FINITE)
    call[].y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
    call[].classes = labels.count()
    try:
        _fit(slot, call)
    finally:
        call[].y = y
        call[].classes = classes
    _ = len(codes)  # read through the call's view above


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`_umap_fit` over the whole X, or (MEMBER_CAN_ROW_INDEX, lane vdf-scope-cluster7) over a fold's rows: THE
    RESIDENT-STORE ROUTE takes them on the device out of the scope's one copy of X in the metrics store and the
    fit entry reads that slot (the slot form, core/neighbors_entry_table_umap.mojo), which the state then keeps
    as its fitted rows; otherwise they are gathered on the host cores into rows the state owns."""
    if (call[].flags & MANIFOLD_FIT_GRAPH) != 0:
        _fit_graph(slot, call)
        return
    # Pass 3 (lane M-MANI): the C library's two forms the Python door never sends. A CSR X (core/member_csr_input.mojo:
    # metric='precomputed', the k-NN distances) is one dtype compare for every other fit; a categorical target the
    # core encoded (`_c_coded`: int32 class codes, -1 kept for an unknown label) is three compares when y is given.
    if call[].array_count > 0 and _graph_keyword_given(call):
        # lane sparse2: fit(X, graph=G) / fit(None, graph=G) through C (the method's sparse keyword array, C54
        # "SPARSE"); one count compare for every other fit
        if member_is_handoff(call[].x):
            _fit_graph_handed(slot, call)
        else:
            _fit_graph_keyword(slot, call)
        return
    if member_csr_given(call[].x):
        _fit_csr(slot, call)
        return
    _no_columns(call)
    if slot[].params[MF_UNIQUE_WORD] != 0.0:
        _fit_distinct(slot, call)
        return
    _fit_x(slot, call)


def _fit_distinct(slot: _SlotPtr, call: _CallPtr) raises:
    """The fit of unique=True (umap-learn's): the distinct rows of X and their targets, each at its first appearance, fitted
    as they are alone, and every row given its own distinct row's coordinates (MF_BLOCK_INVERSE). Rows without equals are
    fitted as without the word. The equals are found on the route's column (umap/distinct_rows.mojo); rows or a target handed
    in a slot come home once for it, counted. The distinct rows and an l2 target become the state's own."""
    var x = call[].x
    var y = call[].y
    var index = call[].row_index
    var x_home = List[Float32]()
    var y_home = List[Float32]()
    if member_is_handoff(x):
        x_home = member_handoff_home(call[].route, x)
        x = member_words_view(x_home, x.rows, x.cols)
    _dense(x, "X")
    if x.stride != x.cols:
        raise Error("TypeError: a UMAP member reads X as contiguous rows")
    var n = index.rows if index.rows > 0 else x.rows
    var d = x.cols
    if n < 2 or d < 1:
        _fit_x(slot, call)
        _ = len(x_home)
        return
    var every = List[Int32](unsafe_uninit_length=n)
    for i in range(n):  # native input marshaling: the fit's rows
        every[i] = Int32(i)
    var folded = List[Float32]()
    var rows_at = x.data
    if index.rows > 0:
        _gathered(x, d, index, every, x.rows, folded)
        rows_at = Int(folded.unsafe_ptr())
    var first = List[Int32](length=n, fill=Int32(0))
    _ = umap_distinct_call(call[].route.entry.call, rows_at, n, d, Int(first.unsafe_ptr()))
    var picked = List[Int32](capacity=n)
    var inverse = List[Int32](unsafe_uninit_length=n)
    for i in range(n):  # native input marshaling: the first appearances numbered (an equal row's first is before it)
        if first[i] == Int32(i):
            inverse[i] = Int32(len(picked))
            picked.append(Int32(i))
        else:
            inverse[i] = inverse[Int(first[i])]
    if len(picked) == n:
        _fit_x(slot, call)
        _ = len(x_home) + len(folded)  # read through their addresses above
        return
    var m = len(picked)
    var rows = List[Float32]()
    _gathered(x, d, index, picked, x.rows, rows)
    var labels = List[Float32]()
    var whole_y = y
    if y.rows > 0:
        if member_is_handoff(y):
            y_home = member_handoff_home(call[].route, y)
            y = MemberMatrix(member_words_view(y_home, y.rows, y.cols).data, y.rows, y.cols, y.dtype & 255)
        var kind = y.dtype & 255
        var held = y.cols if y.rows == 1 and y.cols != 1 and x.rows != 1 else y.rows
        if held != x.rows or (kind != MEMBER_F32 and kind != MEMBER_I32):
            raise Error("ValueError: Length of x = " + String(x.rows) + ", length of y = " + String(held)
                + ", while it must be equal.")
        var width = y.rows * y.cols // held
        _gathered(y, width, index, picked, held, labels)
        whole_y = MemberMatrix(Int(labels.unsafe_ptr()), m, width, kind)
    var given = call[].x
    var target = call[].y
    var output = call[].fit_output
    try:
        call[].x = member_words_view(rows, m, d)
        call[].y = whole_y
        call[].row_index = MemberMatrix()
        call[].fit_output = 0
        _fit_x(slot, call)
    finally:
        call[].x = given
        call[].y = target
        call[].row_index = index
        call[].fit_output = output
    # the state borrows the rows, and an l2 target, from the lists above: they are its own from here (their words stay
    # where they are)
    if slot[].rows_addr == Int(rows.unsafe_ptr()):
        swap(slot[].rows, rows)
    if len(labels) > 0 and slot[].target_addr == Int(labels.unsafe_ptr()):
        swap(slot[].target, labels)
    slot[].inverse = inverse^
    _spread(slot)
    _ = len(x_home) + len(y_home) + len(folded)  # read through their views above
    if output == MEMBER_OP_TRANSFORM:
        var nc = Int(slot[].params[2])
        _dense(call[].dst, "the embedding buffer")
        if call[].dst.rows != n or call[].dst.cols != nc:
            raise Error("ValueError: the embedding buffer holds " + String(nc) + " components per row of X")
        _embedding_out(slot, call, n, nc)
    _ = len(labels)  # read through `whole_y` above


def _fit_x(slot: _SlotPtr, call: _CallPtr) raises:
    """`_fit` of rows, after its tests of what the call holds."""
    var coded = _c_coded(slot, call)
    if member_is_handoff(call[].x):
        _fit_handed(slot, call, coded)
        return
    if call[].row_index.rows == 0:
        _dense(call[].x, "X")
        var whole_y = call[].y
        if coded:
            whole_y = _labels_whole(slot, call, call[].x.rows)
        _fit_rows(slot, call, call[].x.data, call[].x.rows, call[].x.cols, -1, entry_ref_unresolved(),
            List[Float32](), whole_y, coded)
        return
    var y = call[].y
    var y_words = List[Float32]()
    if (call[].flags & MANIFOLD_Y_CODES) != 0:
        raise Error("mojolearn: internal error (please report it): a UMAP member reads categorical codes over the whole X only")
    if coded:
        # a fold's labels, coded again over the fold's rows (umap-learn's categorical intersection reads the labels
        # of the rows it is given: the codes of the fold's own labels, in the same order)
        y = _codes_fold(slot, call)
    elif y.rows > 0 and slot[].params[16] >= 1.0:
        y = _fold_y(call, y_words)
    var store = _store(slot, call, True)
    if store:
        if Int(slot[].params[MF_INIT_WORD]) == MANIFOLD_INIT_PCA:
            _fit_fold_axis(slot, call, store.value(), y, coded)
            _ = y_words^
            return
        var taken = member_scope_rows_in(call[], store.value(), METRICS_STORE_PREFIX, True, _EST)
        try:
            _fit_rows(slot, call, fold_x_word(taken.source), taken.rows, taken.cols, taken.source, store.value(),
                List[Float32](), y, coded)
        except problem:
            member_scope_rows_done_in(store.value(), taken)
            raise problem^
        _ = y_words^
        return
    var gathered = member_scope_rows_in(call[], call[].route.entry, METRICS_STORE_PREFIX, False, _EST)
    # The gathered words move to the state (a swap: the aggregate stays whole); their address is unchanged.
    var owned = List[Float32]()
    swap(owned, gathered.gathered)
    _fit_rows(slot, call, gathered.source, gathered.rows, gathered.cols, -1, entry_ref_unresolved(), owned^, y, coded)
    _ = y_words^


def _fit_handed(slot: _SlotPtr, call: _CallPtr, coded: Bool) raises:
    """The fit on rows in a caller's hand-off slot (a composition's step before this one made them): copied device to
    device into a slot of the metrics store, which the fit entry reads and the state keeps as THE FITTED-ROWS SLOT, as a
    fold's rows are, so nothing of the state reads the caller's slot after the fit. The entry makes the finite test there.
    Before: the rows came home and went up again at the fit and at every later transform. Once per such fit."""
    var x = call[].x
    if call[].row_index.rows > 0:
        raise Error("mojolearn: internal error (please report it): a UMAP member reads a hand-off X whole (no row index)")
    var store = metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))
    if not store:
        raise Error("mojolearn: internal error (please report it): a UMAP member was handed a slot without the metrics store")
    var y = call[].y
    if member_is_handoff(y) and coded and slot[].params[MF_TARGET_WORD] == MF_TARGET_STRING:
        # a target of texts: the texts are host words and their form is laid out there, so their numbers join them (once,
        # counted). A session's y is numbers, which `_labels_whole` refuses for this metric in umap-learn's sense
        var home = member_handoff_home(call[].route, y)
        call[].y = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, MEMBER_I32)
        try:
            _fit_adopted(slot, call, store.value(), _labels_whole(slot, call, x.rows), coded)
        finally:
            call[].y = y
        _ = len(home)  # read through the call's view above
        return
    if member_is_handoff(y):
        try:
            y = _target_there(slot, call, coded)
            _fit_adopted(slot, call, store.value(), y, coded)
        finally:
            slot[].target_next = List[ArcPointer[MemberLeft]]()  # (a refused fit's; a fit that ended has taken it)
        return
    if coded:
        y = _labels_whole(slot, call, x.rows)
    _fit_adopted(slot, call, store.value(), y, coded)


def _target_there(slot: _SlotPtr, call: _CallPtr, coded: Bool) raises -> MemberMatrix:
    """A y in a hand-off slot as the target the fit entry reads (lane w1144): a slot of the state's own (`target_next`, the
    state's `target_there` once the fit is past its refusals), as float32, and the view of its word. A categorical one is the
    core's codes, the row of a label -1 below a meta-estimator unlabeled as `_labels_whole` leaves it; a continuous one a
    copy, or an int32 one's numbers. Before: y came home, its codes were made on the host and went up. One launch a fit."""
    var y = call[].y
    var own: MemberHandoff
    if coded:
        var told = _labels_told(call)
        var unknown = _unknown_code(told)
        if unknown >= 0:
            var table = List[Int32](capacity=len(told) + 1)
            table.append(Int32(-1))
            for c in range(len(told)):  # small-loop(the fit's classes)
                table.append(Int32(-1) if c == unknown else Int32(c))
            var mapped = MemberLeft(member_handoff_mapped(call[].route, y, table))
            if not mapped.slot.given():
                raise Error("mojolearn: internal error (please report it): a UMAP member was handed codes outside their classes")
            own = member_y_floats(call[].route, mapped.slot.view())
            _ = mapped^  # (that launch has read it)
        else:
            own = member_y_floats(call[].route, y)
    elif (y.dtype & 255) == MEMBER_I32:
        own = member_y_floats(call[].route, y)
    else:
        own = member_handoff_new(call[].route, y.rows, y.cols)
        try:
            member_handoff_columns(call[].route, y, member_identity_columns(y.cols), own.view(), 0, 1.0)
        except error:
            member_handoff_free(own)
            raise error^
    var rows = y.rows
    var cols = y.cols
    if coded and rows == 1:
        rows = cols
        cols = 1
    var word = member_x_word(own.view())
    slot[].target_next = List[ArcPointer[MemberLeft]]()
    slot[].target_next.append(ArcPointer(MemberLeft(own^)))
    return MemberMatrix(word, rows, cols)


def _target_home(slot: _SlotPtr) raises:
    """A target the state keeps in a slot (`target_there`) brought to its host list, once, counted: the model file's block and
    a fitted copy's (`_export_graph_target`). `graph_` reads it in the slot. One compare for a target in host words."""
    if slot[].target_addr >= 0:
        return
    var words = List[Float32](unsafe_uninit_length=slot[].target_rows * Int(slot[].graph[2]))
    member_handoff_read(slot[].target_there[0][].slot, Int(words.unsafe_ptr()))
    if slot[].graph[1] == 1.0:
        slot[].codes = words^
        slot[].target_addr = Int(slot[].codes.unsafe_ptr())
    else:
        slot[].target = words^
        slot[].target_addr = Int(slot[].target.unsafe_ptr())
    slot[].target_there = List[ArcPointer[MemberLeft]]()


def _fit_adopted(slot: _SlotPtr, call: _CallPtr, store: EntryRef, y: MemberMatrix, coded: Bool) raises:
    """The fit on the hand-off slot `call.x`, of which the state keeps a copy in the metrics store `store`."""
    var x = call[].x
    var taken = xp_transport_call(store, XP_DEV_ADOPT, List[Int](), [x.data, x.rows * x.cols])
    try:
        _fit_rows(slot, call, fold_x_word(taken), x.rows, x.cols, taken, store, List[Float32](), y, coded)
    except problem:
        arena_cache_free(store, taken)
        raise problem^


def _fit_fold_axis(slot: _SlotPtr, call: _CallPtr, store: EntryRef, y: MemberMatrix, coded: Bool) raises:
    """A fold of a resident X with init='pca': its rows taken on the device out of the scope's copy of X in the hand-off
    store, the one store that both the x_decomp image, where the start runs, and the metrics store copy from, then the fit
    of a composition's slot. `y`: the fold's own. Before: the rows were gathered on the host and went up twice. Once per
    such fit."""
    var hand = xp_store_ref(call[].route.mode, call[].route.vendor)
    var x = call[].x
    var index = call[].row_index
    var taken = member_scope_rows_in(call[], hand, ARENA_PREFIX_X_PREP, True, _EST)
    try:
        call[].x = member_word_view(fold_x_word(taken.source), taken.rows, taken.cols)
        call[].row_index = MemberMatrix()
        _fit_adopted(slot, call, store, y, coded)
    finally:
        call[].x = x
        call[].row_index = index
        member_scope_rows_done_in(hand, taken)


def _c_coded(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """A categorical target ENCODED BY THE CORE (pass 3, lane M-MANI): the C library's fit takes y as labels when
    target_metric is 'categorical' (core/schema/manifold.json "y_by_param", spec C41) and hands the member int32
    class codes with their count (core/member_host_door.mojo `_fit_steps`, `member_labels_encode_unlabeled`: the
    label -1 is no class and its rows keep -1, "unlabeled", spec C43), the Python door's `_umap_target` coding
    (labels other than -1 numbered 0.. in ascending order, -1 kept). The Python door sends float32 codes under
    MANIFOLD_Y_CODES and never an int32 y. A class count of 0 is a y whose every label is -1 (no class: every row
    unknown), which Python fits (its codes all -1, `_umap_target`); audit-p3-m-mani: the lane asked classes > 0, so
    that y was refused in member words where Python fits it. A target of texts (target_metric='string') comes the same
    way, its texts beside it (`_labels_whole`)."""
    var y = call[].y
    return (y.rows > 0 and (y.dtype & 255) == MEMBER_I32 and call[].classes >= 0
            and (slot[].params[MF_TARGET_WORD] == 0.0 or slot[].params[MF_TARGET_WORD] == MF_TARGET_STRING))


def _labels_whole(slot: _SlotPtr, call: _CallPtr, n: Int) raises -> MemberMatrix:
    """The core's codes of the whole X as the target the fit entries read: a categorical one's (`_codes_whole`), or a
    target of texts in its form (`_texts_joined`). What the codes stand for is told with the fit (`_labels_told`): to a
    categorical one only by a meta-estimator, whose codes number the label -1 among the others. One flag test for a
    categorical fit of the caller's own; nothing per row beyond the codes."""
    var codes = _codes_whole(slot, call[].y, n)
    var told = _labels_told(call)
    if slot[].params[MF_TARGET_WORD] == MF_TARGET_STRING:
        if codes.rows != n:
            raise Error("ValueError: Length of x = " + String(n) + ", length of y = " + String(codes.rows)
                + ", while it must be equal.")
        return _texts_joined(slot, told, n)
    var unknown = _unknown_code(told)
    if unknown >= 0:
        # (umap-learn reads the label -1 as an unlabeled row, and only whether two other labels are equal)
        _unlabel(StepWords[DType.float32](slot[].codes_next.unsafe_ptr()), codes.rows, unknown)
    return codes


def _unlabel[D: DType](words: StepWords[D], n: Int, code: Int):
    """The code `code` of n codes, the label -1's, becomes -1, over the host's cores."""
    var u = Scalar[D](code)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def _task(t: Int) {imm words, imm u, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native input marshaling: this task's codes
            if words.load(i) == u:
                words.store(i, Scalar[D](-1))

    host_parallelize(_task, tasks)


def _labels_told(call: _CallPtr) raises -> List[Float32]:
    """What the class codes of this fit's y stand for (core/label_values.mojo), told first among the fit's option words (of
    which UMAP has none of its own): the texts the C door tells a fit of target_metric='string', or what the meta-estimator
    that makes this fit was given y as. Empty: the codes are the labels. One flag test for every other fit."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0:
        return List[Float32]()
    return label_values_told(call[].params, call[].param_count)


def _unknown_code(told: List[Float32]) -> Int:
    """The code of the label -1 among labels that are numbers, -1 for none."""
    if label_values_texts(told):
        return -1
    for c in range(len(told)):  # small-loop(the fit's classes)
        if told[c] == Float32(-1.0):
            return c
    return -1


def _texts_joined(slot: _SlotPtr, told: List[Float32], n: Int) raises -> MemberMatrix:
    """THE FORM of a target of texts (umap/text_target.mojo) in the state's `codes_next`, which holds each of the n rows'
    text number: the texts `told` after them. A y of numbers has none, and umap-learn's distance of two numbers under this
    metric fails too (a number has no length). Once per such fit."""
    if not label_values_texts(told):
        raise Error(MF_TEXTS_NOT_GIVEN)
    var words = len(told) - 1  # (its first word says that they are texts)
    var dims = umap_text_dims(n, words)
    slot[].codes_next.resize(n * dims, Float32(0.0))
    var form = Int(slot[].codes_next.unsafe_ptr())
    member_convert(Int(told.unsafe_ptr()) + size_of[Float32](), MEMBER_F32, 1, form + n * size_of[Float32](), MEMBER_F32,
                   words, 1, False)
    _ = len(told)  # read through its address above
    return MemberMatrix(form, n, dims)


def _codes_whole(slot: _SlotPtr, y: MemberMatrix, n: Int) raises -> MemberMatrix:
    """The core's int32 codes of the whole X as the float32 codes the fit entries read (the door's `_umap_codes`
    form), into the state's `codes_next` (swapped into `codes`, which THE GRAPH RECORD's `graph_` reads, once the fit
    is past its refusals: `_fit_rows`, `_fit_supplied`; a refused refit leaves the fitted state's codes whole). One
    pass over the rows, split over the host's cores. Once per fit. A label count other than `n` is refused by
    `_target` in the same words at the door's place, after the start's checks (audit-p3-m-mani: the lane refused it
    here, before them, so a fit with two faults raised the other one first)."""
    var count = y.rows * y.cols
    if (y.cols != 1 and y.rows != 1) or y.data == 0:
        raise Error("UMAP categorical y must be one label per row")
    _ = n
    slot[].codes_next = List[Float32](unsafe_uninit_length=max(count, 1))
    var src = y.data
    var dst = Int(slot[].codes_next.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def _task(c: Int) {imm src, imm dst, imm count, imm chunk}:
        var s = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)
        var d = _F32P(unsafe_from_address=dst)
        var lo = c * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # native input marshaling: this task's codes
            d[unsafe_offset=i] = Float32(Float64(Int(s[unsafe_offset=i])))

    host_parallelize(_task, tasks)
    return MemberMatrix(dst, count, 1)


def _codes_fold(slot: _SlotPtr, call: _CallPtr) raises -> MemberMatrix:
    """A fold's codes (MEMBER_CAN_ROW_INDEX): the core's whole-y int32 codes gathered under the call's host row
    index (split over the host's cores), then coded again over the fold's rows (core/label_words_impl.mojo
    `label_dense_codes`: the door's coding body, -1 kept), into the state's `codes_next` (as `_codes_whole`). Once
    per fold fit. A target of texts keeps the codes it is handed, which number the texts told with the fit
    (`_texts_joined`)."""
    var y = call[].y
    var index = call[].row_index
    var whole = y.rows * y.cols
    if y.cols != 1 and y.rows != 1:
        raise Error("UMAP categorical y must be one label per row")
    var n = index.rows
    var gathered = List[Int32](unsafe_uninit_length=max(n, 1))
    var src = y.data
    var at = Int(gathered.unsafe_ptr())
    var rows_at = index.data
    var wide = index.dtype == MEMBER_I64
    if not wide and index.dtype != MEMBER_I32:
        raise Error("TypeError: a UMAP member reads a host int32 or int64 row index")
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var flags = List[Int](length=max(tasks, 1), fill=0)
    var flag_at = Int(flags.unsafe_ptr())

    def _task(c: Int) {imm src, imm at, imm rows_at, imm wide, imm whole, imm n, imm chunk, imm flag_at}:
        var s = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)
        var f = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=flag_at)
        var lo = c * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native input marshaling: this task's rows of the fold
            var r = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=rows_at)[unsafe_offset=i]) if wide else Int(
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=rows_at)[unsafe_offset=i])
            if r < 0 or r >= whole:
                f[unsafe_offset=c] = 1
                d[unsafe_offset=i] = Int32(-1)
            else:
                d[unsafe_offset=i] = s[unsafe_offset=r]

    host_parallelize(_task, tasks)
    for c in range(tasks):  # small-loop(the tasks' flags)
        if flags[c] != 0:
            raise Error("UMAP categorical y must be one label per row")
    _ = len(flags)  # written through flag_at above
    # (n >= 1 here: this path runs only under a row index, so `gathered` is exactly the fold's n codes)
    slot[].codes_next = List[Float32](unsafe_uninit_length=max(n, 1))
    var told = _labels_told(call)
    if slot[].params[MF_TARGET_WORD] == MF_TARGET_STRING:
        member_convert(at, MEMBER_I32, 1, Int(slot[].codes_next.unsafe_ptr()), MEMBER_F32, n, 1, False)
        _ = len(gathered)  # read through its address above
        return _texts_joined(slot, told, n)
    var unknown = _unknown_code(told)
    if unknown >= 0:
        _unlabel(StepWords[DType.int32](gathered.unsafe_ptr()), n, unknown)
    label_dense_codes(gathered, _F32P(unsafe_from_address=Int(slot[].codes_next.unsafe_ptr())))
    _ = len(gathered)
    return MemberMatrix(Int(slot[].codes_next.unsafe_ptr()), n, 1)


def _fit_rows(slot: _SlotPtr, call: _CallPtr, x_word: Int, n: Int, d: Int, rows_slot: Int, rows_store: EntryRef,
              var owned: List[Float32], y: MemberMatrix, codes: Bool = False) raises:
    """The door's checks in its order, its start (`_start`), then the legacy or extended fit entry into the
    slot's embedding. `x_word`: host rows (the caller's whole X, or `owned`'s gathered words), or a negative slot
    word of the metrics store (`rows_slot`, kept by the state on success): the entry then makes the finite test
    on the device, in the same words. `codes`: y is the float32 categorical codes of a C fit (`_c_coded`), read as
    the door's MANIFOLD_Y_CODES codes."""
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported("UMAP", call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a UMAP member fits no sample_weight")
    if Int(slot[].params[12]) == UMAP_METRIC_PRECOMPUTED:
        # (lane M-MANI) metric='precomputed' reads k-NN distances, never dense rows: the Python door refuses X there
        # before the member (bindings/member_manifold_boundary_door.mojo `_umap_public_fit_graph`), so only a caller
        # with no Python reaches this compare, once per fit
        raise Error("ValueError: UMAP metric='precomputed' takes its k-NN distances as a sparse CSR X (n_samples x "
            + "n_samples), not dense rows")
    if Int(slot[].params[12]) == 13 and d != 2:  # (lane w1289c: haversine, before either column's search)
        raise Error("ValueError: haversine is only defined for 2 dimensional data")
    var cfg = _config(slot, n)
    var given = _given_knn(slot, n, cfg)
    if not given:
        _metric_numbers(slot, d, cfg)
    var nc = cfg.n_components
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _dense(call[].dst, "the embedding buffer")
        if call[].dst.rows != n or call[].dst.cols != nc:
            raise Error("ValueError: the embedding buffer holds " + String(nc) + " components per row of X")
    if x_word >= 0 and (call[].flags & MANIFOLD_FIT_CHECKED) == 0:  # else the caller tested it (old door's place)
        umap_check_input(x_word, n * d)
    umap_check_neighbors(cfg.n_neighbors, n)
    if n == 1:
        _fit_one_row(slot, call, x_word, d, rows_slot, rows_store, owned^, cfg)
        return
    # The start (lane mf-nbr6): `_umap_initial`, then the spectral-sample check with its answer.
    # ('multi_component' counts as `initial` here: `_start` made its sample check, and it never takes the legacy layout.)
    var start_words = List[Float32]()
    var start = _start(slot, call, x_word, d, n, nc, start_words)
    var initial = Int(slot[].params[MF_INIT_WORD]) != MANIFOLD_INIT_SPECTRAL
    umap_check_spectral_samples(initial, n, nc)
    var has_target = y.rows > 0
    var target = _target(slot, call, y, n, codes)
    _target_config(slot, target, cfg)
    slot[].fitted = False
    slot[].graph_only = False
    _drop_graph(slot)
    if y.data < 0:  # (lane w1144: a y in a slot, `_target_there`; no host word of it is kept)
        slot[].codes = List[Float32]()
        swap(slot[].target_there, slot[].target_next)
    elif codes:
        swap(slot[].codes, slot[].codes_next)  # the fit is committed: its codes (same address) become the state's
    # THE NEIGHBORS USED, after every refusal above (audit-decisions: the lane wrote them before the start's and the
    # target's refusals, so a refused refit rewrote word 35 and the notice of the state still fitted from before).
    _neighbors_notice(slot, n, cfg.n_neighbors)
    # Zero-filled, as the door's `family_array` output.
    var embedding = List[Float32](length=n * nc, fill=Float32(0.0))
    var embedding_address = Int(embedding.unsafe_ptr())
    # (lane w1144) a fit_transform's hand-off dst: the layout leaves the embedding there, device to device, and the state's
    # host words (embedding_, a later transform's start) are read out of it below
    var left = call[].fit_output == MEMBER_OP_TRANSFORM and call[].dst.data < 0
    var answer_address = call[].dst.data if left else embedding_address
    var entry = call[].route.entry.call
    var columns = 0
    # THE PUBLIC DOOR's words (default off): the 'ivf' option bit, and the curve's words asked. A meta plan carries
    # the 'ivf' bit in its route's family word instead (`manifold_member_admit`, lane typed-core-L5 wave 5): one OR.
    var options = UMAP_FIT_WORD_IVF if ((call[].flags | call[].route.flags) & MANIFOLD_FIT_IVF) != 0 and not given else 0
    var curve = (call[].flags & MANIFOLD_FIT_CURVE) != 0
    var curve_words = List[Int32](length=4 if curve else 0, fill=Int32(0))
    var curve_address = Int(curve_words.unsafe_ptr()) if curve else 0
    # The two released calls, as at 0f0842675b (lane umap-optin-1, 2026-11-28: lane sc-hotpath-fix-1 had every fit
    # hand over four output addresses and read two notice words). The legacy layout pays nothing for the option; the
    # extended layout pays the one integer compare that tells it from 'multi_component' (which is never legacy: its
    # `initial` is True).
    # (lane w1008) densmap or output_dens: the density fit's one operation, which keeps the curve, the notice and
    # the radii itself. Two word compares for every other fit.
    var dens_on = _dens_on(slot)
    if dens_on:
        columns = _fit_dens(slot, call, x_word, answer_address, start, n, d, cfg, target, options, 0, 0, 0, 0, 0,
                            0, 0)
    elif options == 0 and umap_legacy_abi(initial, has_target, cfg.default_extras(), nc):
        columns = umap_fit_call(entry, x_word, answer_address, n, d, cfg, not cfg.legacy_rates(),
                                out_ab=curve_address)
    elif start != MF_START_COMPONENTS:
        columns = umap_fit_ex_call(entry, x_word, answer_address, start, n, d, cfg, target, options | _solver_word(slot),
                                   out_ab=curve_address)
    else:
        # init='multi_component': the spectral start by connected component (the fit's option word), no start
        # address. The fit is handed the curve's two words and two notice words, which that start always writes
        # (umap/graph_out.mojo `umap_publish_init_notice`). The door raises a fallback as a UserWarning; a member
        # keeps it as its FIT NOTICE (module docstring, words 21 .. 24), raised by whoever takes the unit's notices.
        slot[].params[MF_NOTICE_WORD + 1] = 0.0   # no notice unless this fit sets one
        slot[].params[MF_NOTICE_PENDING_WORD] = 0.0
        var fit_words = List[Int32](length=4, fill=Int32(0))
        var ab_address = Int(fit_words.unsafe_ptr())
        columns = umap_fit_ex_call(entry, x_word, answer_address, 0, n, d, cfg, target,
                                   options | UMAP_FIT_WORD_COMPONENTS, out_ab=ab_address)
        _notice(slot, ab_address)
        if curve:
            _keep_curve(slot, ab_address)
        _ = len(fit_words)
    _ = len(start_words)   # the start's words stay alive through the fit call above
    if left and columns == nc:
        handed_attribute_home(call[].route, answer_address, n * nc, embedding_address)
    # (a cut fit's embedding has NaN rows, set by the entry after its own finite test)
    umap_check_embedding(columns == nc, embedding_address, n * nc if umap_metric_cut(cfg.metric) == UMAP_NO_CUT else 0)
    if curve and start != MF_START_COMPONENTS and not dens_on:
        _keep_curve(slot, curve_address)
    _ = len(curve_words)
    # The whole X is borrowed, never copied (LIFETIME in the module docstring); a fold's rows are the state's
    # own (gathered words, or THE FITTED-ROWS SLOT). A copy or slot a previous fit, import or export left is
    # dropped.
    _drop_rows_slot(slot)
    slot[].rows = owned^
    if len(slot[].rows) > 0:
        slot[].rows_addr = Int(slot[].rows.unsafe_ptr())
    else:
        slot[].rows_addr = x_word
    if rows_slot >= 0:
        slot[].rows_slot = rows_slot
        slot[].rows_store = rows_store
    slot[].embedding = embedding^
    slot[].n = n
    slot[].features = d
    slot[].fitted = True
    if (call[].flags & MANIFOLD_FIT_GRAPH_KEEP) != 0 and call[].row_index.rows == 0:
        # THE GRAPH RECORD (lane LEFT): the record's neighbor search and target words, as this fit used them;
        # an l2 target borrowed until its first export (the door's one copy of y).
        var graph: List[Float64] = [_record_word(options != 0, cfg), Float64(target.kind), Float64(target.dims),
                                    Float64(target.n_neighbors), target.weight]
        slot[].graph = graph^
        if target.kind == 2:
            slot[].target_addr = target.address
            slot[].target_rows = y.rows
        elif target.kind == 1 and codes:
            # (lane M-MANI) a C fit's categorical codes are the state's own (`codes`): `graph_` reads them in place;
            # the Python door's codes are its own array, which it publishes itself (target_addr stays 0)
            slot[].target_addr = target.address if target.address < 0 else Int(slot[].codes.unsafe_ptr())
            slot[].target_rows = n
    elif y.data < 0:
        slot[].target_there = List[ArcPointer[MemberLeft]]()  # (no record reads it again)
    if call[].fit_output == MEMBER_OP_TRANSFORM and not left:
        _embedding_out(slot, call, n, nc)


def _embedding_out(slot: _SlotPtr, call: _CallPtr, n: Int, nc: Int) raises:
    """The state's embedding (n x nc float32 words, which it keeps on the host: embedding_, and what a later transform
    reads) into the caller's dst: a host copy, or, for a hand-off slot's word, one upload, counted: a transform of the fit's
    own host rows. (A fit's output in a slot is left there by its layout, `_fit_rows` and `_fit_supplied`, or made there,
    `_one_row_out`.) Once per call."""
    if n * nc <= 0:
        return
    var spread = len(slot[].inverse) > 0  # (`_spread`: the caller's rows)
    if call[].dst.data < 0:
        if spread:
            member_handoff_write_list(call[].route, member_word_view(call[].dst.data, n, nc), slot[].spread)
        else:
            member_handoff_write_list(call[].route, member_word_view(call[].dst.data, n, nc), slot[].embedding)
        return
    var held = Int(slot[].spread.unsafe_ptr()) if spread else Int(slot[].embedding.unsafe_ptr())
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=_F32P(unsafe_from_address=held), count=n * nc)


def _one_row_out(slot: _SlotPtr, call: _CallPtr, nc: Int) raises:
    """A one-row fit's output, umap-learn's zeros: made where the caller's slot lies, or copied into host words."""
    if call[].dst.data < 0:
        member_handoff_zeros(call[].route, call[].dst.data, 1, nc)
        return
    _embedding_out(slot, call, 1, nc)


@always_inline
def _dens_on(slot: _SlotPtr) -> Bool:
    """Whether the state asks for densmap or output_dens (lane w1008): its fit is the density fit's operation."""
    return slot[].params[MF_DENS_WORD] != 0.0 or slot[].params[MF_OUTPUT_DENS_WORD] != 0.0


def _fit_dens(slot: _SlotPtr, call: _CallPtr, x_word: Int, embedding_address: Int, start: Int, n: Int, d: Int,
              cfg: UmapConfigWords, target: UmapTargetWords, options: Int, g_indptr: Int, g_indices: Int,
              g_data: Int, g_nnz: Int, out_indptr: Int, out_indices: Int, out_data: Int) raises -> Int:
    """THE DENSITY FIT (lane w1008; UMAP_OP_FIT_DENS, umap/neighbors_entry_table_umap.mojo): the fit of a state with
    densmap or output_dens, from X (`g_indptr` 0) or from a supplied k-NN distance graph. The curve's words are
    always asked and kept; a 'multi_component' start's notice is kept as the plain fit keeps it; with output_dens the
    two radii (umap-learn's rad_orig_ and rad_emb_, n float32 each) are written into stores the state owns from
    here. Once per fit; nothing per row here."""
    var components = start == MF_START_COMPONENTS
    if components:
        slot[].params[MF_NOTICE_WORD + 1] = 0.0   # no notice unless this fit sets one
        slot[].params[MF_NOTICE_PENDING_WORD] = 0.0
    var fit_words = List[Int32](length=4, fill=Int32(0))   # the curve's two words (and the notice's two)
    var ab_address = Int(fit_words.unsafe_ptr())
    var radii = n if slot[].params[MF_OUTPUT_DENS_WORD] != 0.0 else 0
    var rad_orig = List[Float32](length=max(radii, 1), fill=Float32(0.0))
    var rad_emb = List[Float32](length=max(radii, 1), fill=Float32(0.0))
    var dens = UmapDensityWords(
        slot[].params[MF_DENS_WORD] != 0.0, slot[].params[MF_DENS_LAMBDA_WORD], slot[].params[MF_DENS_FRAC_WORD],
        slot[].params[MF_DENS_SHIFT_WORD], Int(rad_orig.unsafe_ptr()) if radii > 0 else 0,
        Int(rad_emb.unsafe_ptr()) if radii > 0 else 0)
    var columns = umap_fit_dens_call(
        call[].route.entry.call, x_word, embedding_address, 0 if components else start, n, d, cfg, target,
        options | (UMAP_FIT_WORD_COMPONENTS if components else _solver_word(slot)), ab_address, dens, g_indptr, g_indices, g_data,
        g_nnz, out_indptr, out_indices, out_data)
    if components:
        _notice(slot, ab_address)
    _keep_curve(slot, ab_address)
    _ = len(fit_words)
    if radii > 0:
        slot[].rad_orig = rad_orig^
        slot[].rad_emb = rad_emb^
    else:
        _ = len(rad_orig)  # (not asked: written by nobody)
        _ = len(rad_emb)
    return columns


def _target(slot: _SlotPtr, call: _CallPtr, y: MemberMatrix, n: Int, codes: Bool = False) raises -> UmapTargetWords:
    """The fit's target words: none without y; a continuous y (every metric but 'categorical': word 16 at 1 or above)
    after the door's shape and finite test
    (`umap_continuous_target_dims`, at the door's place: after the start); the door's categorical CODES under
    MANIFOLD_Y_CODES (the public door coded them, `_umap_target`), or (`codes`, lane M-MANI) the float32 codes of
    the core's encoding of a C fit's labels. A categorical target without codes, or a refused target setting,
    stays refused in member words, as before."""
    if y.rows == 0:
        return UmapTargetWords.none()
    if slot[].params[16] < 1.0:
        if slot[].params[16] == 0.0 and (codes or (call[].flags & MANIFOLD_Y_CODES) != 0):
            _dense(y, "y")
            if y.rows * y.cols != n:
                raise Error("UMAP categorical y must be one label per row")
            return UmapTargetWords(1, 1, Int(slot[].params[17]), slot[].params[18], y.data)
        raise Error("TypeError: a UMAP member reads the labels of a categorical y from host memory")
    _dense(y, "y")
    if y.data < 0:
        # (lane w1144) in a slot: the shape alone here; its numbers were tested there by the door (core/member_handed_y.mojo
        # `handed_targets`), and the target's own graph or places refuse one that is not finite
        if y.rows != n:
            raise Error("UMAP continuous y must be finite with one row per sample")
        return UmapTargetWords(2, y.cols, Int(slot[].params[17]), slot[].params[18], y.data)
    var dims = umap_continuous_target_dims(2, y.rows, y.cols, n, y.data, y.rows * y.cols)
    return UmapTargetWords(2, dims, Int(slot[].params[17]), slot[].params[18], y.data)


def _notice(slot: _SlotPtr, ab_address: Int):
    """A 'multi_component' fit's FIT NOTICE from the two Int32 words after the curve's (module docstring)."""
    var notice = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ab_address)  # the words the fit wrote
    if notice[unsafe_offset=2] > Int32(0):
        slot[].params[MF_NOTICE_WORD] = Float64(MEMBER_NOTICE_UMAP_INIT)
        slot[].params[MF_NOTICE_WORD + 1] = Float64(Int(notice[unsafe_offset=2]))
        slot[].params[MF_NOTICE_WORD + 2] = Float64(Int(notice[unsafe_offset=3]))
        slot[].params[MF_NOTICE_PENDING_WORD] = 1.0   # this fit's notice, not yet read (`_export_notices`)


def _keep_curve(slot: _SlotPtr, ab_address: Int):
    """MANIFOLD_FIT_CURVE: the curve's two float32 words the fit wrote (the door's `a_`, `b_`), kept as Float64."""
    var ab = _F32P(unsafe_from_address=ab_address)
    slot[].params[MF_CURVE_WORD] = Float64(ab[unsafe_offset=0])
    slot[].params[MF_CURVE_WORD + 1] = Float64(ab[unsafe_offset=1])


def _one_row_curve(slot: _SlotPtr, cfg: UmapConfigWords) raises:
    """ONE ROW: the curve's (a, b) the fit entry would have handed back (no entry runs): the same routine and
    order as the kernels' (umap/params.mojo `UMAPParams.curve`: the given a and b as float32, else
    umap/curve.mojo `fit_umap_curve` of min_dist and spread), kept as `_keep_curve` keeps them. Once per fit."""
    if cfg.curve_a > 0.0:
        slot[].params[MF_CURVE_WORD] = Float64(Float32(cfg.curve_a))
        slot[].params[MF_CURVE_WORD + 1] = Float64(Float32(cfg.curve_b))
        return
    var c = fit_umap_curve(Float32(cfg.min_dist), Float32(cfg.spread))
    slot[].params[MF_CURVE_WORD] = Float64(c.a)
    slot[].params[MF_CURVE_WORD + 1] = Float64(c.b)


def _fit_one_row(slot: _SlotPtr, call: _CallPtr, x_word: Int, d: Int, rows_slot: Int, rows_store: EntryRef,
                 var owned: List[Float32], cfg: UmapConfigWords) raises:
    """ONE ROW (audit-decisions, Andrew 2026-12-06: do what umap-learn does). umap-learn's `UMAP.fit` answers
    one row with `embedding_ = zeros((1, n_components))` before it truncates, warns, builds a graph or starts a
    layout; so does this fit: no entry runs, no start, init array, y or spectral sample count is read, and no
    notice is kept. The state keeps the row as `_fit_rows` keeps rows; transform then refuses in umap-learn's
    words (`_transform_rows`), `graph_` is the empty 1 x 1 graph (`_graph_out`), and the curve is the one the
    kernels would have handed back (`_one_row_curve`). A row in the metrics store (x_word < 0, tested on the
    device by the entry it no longer calls) is tested in the caller's slot, or, a fold's, read home once and tested
    here. Once per fit; no loop."""
    var nc = cfg.n_components
    if x_word < 0 and member_is_handoff(call[].x):
        if not member_handoff_finite(call[].route, call[].x):
            raise Error("UMAP input coordinates must be finite")
    elif x_word < 0:
        var home = List[Float32](length=max(d, 1), fill=Float32(0.0))
        _ = umap_rows_read_call(call[].route.entry.call, x_word, Int(home.unsafe_ptr()), d)
        umap_check_input(Int(home.unsafe_ptr()), d)
        _ = len(home)   # the row read home stays alive through the test above
    slot[].fitted = False
    slot[].graph_only = False
    _drop_graph(slot)
    _neighbors_notice(slot, 1, cfg.n_neighbors)   # nothing truncated: word 35 is n_neighbors, no notice
    if (call[].flags & MANIFOLD_FIT_CURVE) != 0:
        _one_row_curve(slot, cfg)
    _drop_rows_slot(slot)
    slot[].rows = owned^
    if len(slot[].rows) > 0:
        slot[].rows_addr = Int(slot[].rows.unsafe_ptr())
    else:
        slot[].rows_addr = x_word
    if rows_slot >= 0:
        slot[].rows_slot = rows_slot
        slot[].rows_store = rows_store
    slot[].embedding = List[Float32](length=nc, fill=Float32(0.0))
    slot[].n = 1
    slot[].features = d
    slot[].fitted = True
    if slot[].params[MF_OUTPUT_DENS_WORD] != 0.0:
        # (lane w1008) umap-learn's one-row fit with output_dens: both radii NaN (one row has no neighbour)
        slot[].rad_orig = List[Float32](length=1, fill=bitcast[DType.float32](UInt32(0x7FC00000)))
        slot[].rad_emb = List[Float32](length=1, fill=bitcast[DType.float32](UInt32(0x7FC00000)))
    if (call[].flags & MANIFOLD_FIT_GRAPH_KEEP) != 0 and call[].row_index.rows == 0:
        # THE GRAPH RECORD as `_fit_rows` keeps it for a fit without y (`graph_` rebuilds the empty graph from it)
        var untargeted = UmapTargetWords.none()
        var graph: List[Float64] = [Float64(1 if ((call[].flags | call[].route.flags) & MANIFOLD_FIT_IVF) != 0 else 0),
                                    Float64(untargeted.kind), Float64(untargeted.dims),
                                    Float64(untargeted.n_neighbors), untargeted.weight]
        slot[].graph = graph^
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _one_row_out(slot, call, nc)


def _fit_graph(slot: _SlotPtr, call: _CallPtr) raises:
    """MANIFOLD_FIT_GRAPH: the door's `_umap_fit_supplied` RUN (bindings/mani_umap_native_door.mojo, recoverable
    at the parent of the switch commit): the fit from a supplied n x n CSR graph, entering at the fuzzy set
    (UMAP_OP_FIT_KNN, k-NN distances) or at the layout (UMAP_OP_FIT_CONN). The same checks after the door's
    admissions (neighbors for the graph's n, X's finite test and its rows, init='pca' without X), the same start,
    the same entry on the same words (the metric word the euclidean -1: nothing is searched), the fitted graph
    written to the caller's three stores and the curve to the state (MANIFOLD_FIT_CURVE or not: the door always
    asked it). With X the state keeps X as its training rows (borrowed, as `_fit_rows`); without X it stays
    unfitted. The caller has refused 'precomputed' with X and a target without 'precomputed'. The body is
    `_fit_supplied`, shared with the C library's CSR form (`_fit_csr`, lane M-MANI: one body)."""
    if call[].param_count != MANIFOLD_GRAPH_WORDS or not call[].params:
        raise Error("mojolearn: internal error (please report it): a UMAP graph fit takes ten words (operation, the graph's indptr, indices, data "
            + "and nnz, n, the fitted graph's three stores, X given)")
    var g = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].params)
    _fit_supplied(slot, call, g[unsafe_offset=0], g[unsafe_offset=1], g[unsafe_offset=2], g[unsafe_offset=3], g[unsafe_offset=4], g[unsafe_offset=5], g[unsafe_offset=6], g[unsafe_offset=7], g[unsafe_offset=8], g[unsafe_offset=9] != 0, call[].y, False)


def _fit_csr(slot: _SlotPtr, call: _CallPtr) raises:
    """THE C LIBRARY'S metric='precomputed' (pass 3, lane M-MANI; C_LIBRARY_PASS3_SPEC.md 2.4 "UMAP metric
    'precomputed'", 2.6 "sparse X"): X is the CSR k-NN DISTANCE graph (core/member_csr_input.mojo's member form),
    as umap-learn takes it for metric='precomputed' and as Python's `fit(None, graph=D)` takes it
    (bindings/member_manifold_boundary_door.mojo `_umap_public_fit_graph`). The Python unpack's square and row-count
    refusals in its words after the admission, as its order (bindings/umap_graph_input_unpack.mojo :70-82),
    then the SAME body as the door's graph fit (`_fit_supplied`, UMAP_OP_FIT_KNN, no X) into stores the STATE owns:
    the fitted graph is `graph_` at once (Python packs it at this fit, `_umap_fit_graph_pack`), sized as the door
    sizes them (`umap_graph_capacity` of the neighbors used and the target). The state is then FITTED WITHOUT
    TRAINING ROWS (`graph_only`): embedding_, a_, b_, graph_ and the notices are read; transform and a save are
    refused in Python's words (MF_NO_X_TRANSFORM, MF_NO_X_SAVE), as Python's model fitted from a graph alone. A CSR X
    with any other metric is refused in Python's words for a sparse X (bindings/admitted_input_unpack.mojo
    `classical_refuse_sparse`: UMAP takes dense X only). Once per fit; the stores are one allocation each."""
    if Int(slot[].params[12]) != UMAP_METRIC_PRECOMPUTED:
        raise Error("TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert "
            + "to a dense numpy array. (UMAP takes dense X only.)")
    # the Python unpack's order (bindings/umap_graph_input_unpack.mojo :70-82): a CSR graph only (lane sparse2: the
    # unpack refuses any other format by name), the three vectors admitted (core/member_csr_input.mojo, held through
    # FIT), then the square shape and the row count, then the offsets' first and last words (audit-p3-m-mani: the lane
    # tested the shape before the admission)
    _graph_csr_only(call[].x)
    var g = member_csr_admit(call[].x, _EST)
    var rows = g.rows
    var cols = g.cols
    if rows != cols:
        raise Error("ValueError: UMAP graph must be square, n_samples x n_samples, with n_samples + 1 offsets; got "
            + String(rows) + " x " + String(cols))
    var n = rows
    if n < 2:
        raise Error("ValueError: UMAP graph needs at least 2 rows")
    member_csr_offsets_check(g, _EST)
    var coded = _c_coded(slot, call)
    var y = call[].y
    if coded:
        y = _labels_whole(slot, call, n)
    # the stores as the door sizes them (a distance graph's fuzzy set is bounded as a fit's): the neighbors used and
    # the target's kind and neighbors (the door's `target[0]`, `target[3]`: NEW word 17 kept)
    var used = umap_neighbors_kept(_exact(slot, 0), n)
    var target_kind = 0
    if y.rows > 0:
        target_kind = 1 if slot[].params[16] == 0.0 else 2
    var target_k = Int(slot[].params[17])
    var cap = umap_graph_capacity(n, used, target_kind, target_k if target_k > 0 else used)
    var indptr = List[Int64](length=n + 1, fill=Int64(0))
    var indices = List[Int32](unsafe_uninit_length=max(cap, 1))   # the entry writes the first nnz; nnz are read
    var data = List[Float32](unsafe_uninit_length=max(cap, 1))
    _fit_supplied(slot, call, UMAP_OP_FIT_KNN, g.words[0], g.words[1], g.words[2], g.words[3], n,
                  Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()), Int(data.unsafe_ptr()), False, y, coded)
    # the admitted vectors (borrowed or converted) are held through the fit above: each named after it
    _ = len(g.indptr)
    _ = len(g.indices)
    _ = len(g.data)
    _ = len(g.words)
    var nnz = Int(indptr[n])
    if nnz < 0 or nnz > cap:
        raise Error("RuntimeError: UMAP fitted graph exceeds its output capacity")
    # the body left a fit without X unfitted (the door frees that state): the C state keeps it, without rows
    slot[].graph_indptr = indptr^
    slot[].graph_indices = indices^
    slot[].graph_data = data^
    slot[].graph_nnz = nnz
    slot[].graph_only = True
    slot[].fitted = True


#: Python's words for a graph that is not CSR (bindings/umap_graph_input_unpack.mojo `umap_graph_input`: scipy's
#: csr_matrix / csr_array or an (indptr, indices, data) tuple only; "convert another sparse format with .tocsr()").
comptime _GRAPH_NOT_CSR = "TypeError: UMAP graph must be a SciPy CSR matrix (csr_matrix or csr_array) or an (indptr, indices, data) tuple; got "


def _graph_csr_only(view: MemberMatrix) raises:
    """A UMAP graph is CSR only, as the Python unpack refuses any other format by name (lane sparse2; FOLLOWUPS
    "keep Python's refusal"): a CSC or COO descriptor (word 0, the layout) refused in its words before the core's
    admission would convert it. One read per graph fit; a bad descriptor is `member_csr_admit`'s refusal."""
    if view.data == 0 or view.home != MEMBER_HOME_HOST:
        return
    var layout = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=view.data)[unsafe_offset=0])
    if layout == 2:
        raise Error(String(_GRAPH_NOT_CSR) + "a CSC matrix (convert another sparse format with .tocsr() first)")
    if layout == 3:
        raise Error(String(_GRAPH_NOT_CSR) + "a COO matrix (convert another sparse format with .tocsr() first)")


def _graph_keyword_given(call: _CallPtr) -> Bool:
    """The fit's array block (C54, core/schema/manifold.json fit / fit_transform "arrays": graph) names a graph: its
    one entry's pointer is not NULL (an absent optional array is 0)."""
    if call[].arrays == 0:
        return False
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[unsafe_offset=0] != 0


def _graph_keyword_view(call: _CallPtr) -> MemberMatrix:
    """The graph keyword's descriptor as the CSR view `member_csr_admit` reads (WIRE_WAVE1_CONTRACT.md A3.1(c): the
    array's dtype word carries MEMBER_LAYOUT_SPARSE, its shape [rows, cols]; without a shape the descriptor's own)."""
    var address = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[unsafe_offset=0]
    var dtype = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_dtypes)[unsafe_offset=0]) if (
        call[].array_dtypes != 0) else 0
    var desc = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
    var rows = Int(desc[unsafe_offset=1])
    var cols = Int(desc[unsafe_offset=2])
    if call[].array_shapes != 0:
        var shape_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].array_shapes)[unsafe_offset=0]
        if shape_at != 0:
            var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
            rows = Int(shape[unsafe_offset=0])
            cols = Int(shape[unsafe_offset=1])
    return MemberMatrix(address, rows, cols, dtype)


def _fit_graph_keyword(slot: _SlotPtr, call: _CallPtr, x_word: Int = 0) raises:
    """`UMAP.fit(X, y, graph=G)` / `fit(None, graph=G)` through the C library (lane sparse2; WIRE_WAVE1_CONTRACT.md
    A3.1(c)): the Python door's `_umap_public_fit_graph` (bindings/member_manifold_boundary_door.mojo) in its order
    and words: metric='precomputed' with X refused, a target without 'precomputed' refused, the graph admitted as its
    unpack admits it (CSR only, `_graph_csr_only`; square; at least two rows; the offsets), then the ONE graph body
    (`_fit_supplied`: UMAP_OP_FIT_KNN for 'precomputed' distances, else UMAP_OP_FIT_CONN at the layout; X's finite
    test and rows, init='pca' without X, the start, the entry) into stores the STATE owns, sized as the door sizes
    them (a distance graph's fuzzy set bounded as a fit's, a supplied fuzzy graph its own nnz). The fitted graph is
    `graph_` at once (the door packs it at this fit). With X the state keeps its rows (transform served); without X it
    is fitted WITHOUT rows (`graph_only`, as `_fit_csr`: transform and save refused in Python's words). `x_word` below 0:
    X is on the device, its rows in that slot of the metrics store (`_fit_graph_handed`). Once per fit; nothing per row
    here."""
    var precomputed = Int(slot[].params[12]) == UMAP_METRIC_PRECOMPUTED
    var has_x = call[].x.given() or x_word < 0
    if precomputed and has_x:
        raise Error("ValueError: UMAP metric='precomputed' takes its distances from graph= and no X: "
                    + "call fit(None, graph=D)")
    if not precomputed and call[].y.rows > 0:
        raise Error("ValueError: UMAP fitted from a connectivities graph takes no target y "
                    + "(a supervised fit needs the k-NN distances: metric='precomputed')")
    var view = _graph_keyword_view(call)
    _graph_csr_only(view)
    var g = member_csr_admit(view, _EST)
    if g.rows != g.cols:
        raise Error("ValueError: UMAP graph must be square, n_samples x n_samples, with n_samples + 1 offsets; got "
            + String(g.rows) + " x " + String(g.cols))
    var n = g.rows
    if n < 2:
        raise Error("ValueError: UMAP graph needs at least 2 rows")
    member_csr_offsets_check(g, _EST)
    var coded = _c_coded(slot, call)
    var y = call[].y
    if coded:
        y = _labels_whole(slot, call, n)
    var cap = g.nnz if g.nnz > 0 else 1
    if precomputed:
        var used = umap_neighbors_kept(_exact(slot, 0), n)
        var target_kind = 0
        if y.rows > 0:
            target_kind = 1 if slot[].params[16] == 0.0 else 2
        var target_k = Int(slot[].params[17])
        cap = umap_graph_capacity(n, used, target_kind, target_k if target_k > 0 else used)
    var indptr = List[Int64](length=n + 1, fill=Int64(0))
    var indices = List[Int32](unsafe_uninit_length=max(cap, 1))   # the entry writes the first nnz; nnz are read
    var data = List[Float32](unsafe_uninit_length=max(cap, 1))
    _fit_supplied(slot, call, UMAP_OP_FIT_KNN if precomputed else UMAP_OP_FIT_CONN, g.words[0], g.words[1],
                  g.words[2], g.words[3], n, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()),
                  Int(data.unsafe_ptr()), has_x, y, coded, x_word)
    # the admitted vectors (borrowed or converted) are held through the fit above: each named after it
    _ = len(g.indptr)
    _ = len(g.indices)
    _ = len(g.data)
    _ = len(g.words)
    var nnz = Int(indptr[n])
    if nnz < 0 or nnz > cap:
        raise Error("RuntimeError: UMAP fitted graph exceeds its output capacity")
    slot[].graph_indptr = indptr^
    slot[].graph_indices = indices^
    slot[].graph_data = data^
    slot[].graph_nnz = nnz
    # with X the body kept the rows and fitted the state; without X it left it unfitted (the door frees that state):
    # the C state keeps it, without rows, as `_fit_csr`
    slot[].graph_only = not has_x
    slot[].fitted = True


def _fit_graph_handed(slot: _SlotPtr, call: _CallPtr) raises:
    """`_fit_graph_keyword` of rows in a caller's hand-off slot: the rows, which the layout's start reads and a later
    transform, are copied device to device into a slot of the metrics store, which the state keeps, as `_fit_handed`'s are.
    Before (lane w1144) they came home once, counted."""
    var x = call[].x
    var store = metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))
    if not store:
        raise Error("mojolearn: internal error (please report it): a UMAP member was handed a slot without the metrics store")
    var taken = xp_transport_call(store.value(), XP_DEV_ADOPT, List[Int](), [x.data, x.rows * x.cols])
    var word = fold_x_word(taken)
    try:
        _fit_graph_keyword(slot, call, word)
    except problem:
        if slot[].rows_addr == word:  # (refused after the state took the rows: it has none)
            slot[].rows_addr = 0
            slot[].fitted = False
        arena_cache_free(store.value(), taken)
        raise problem^
    slot[].rows_slot = taken
    slot[].rows_store = store.value()


def _fit_supplied(slot: _SlotPtr, call: _CallPtr, operation: Int, g_indptr: Int, g_indices: Int, g_data: Int,
                  g_nnz: Int, n: Int, out_indptr: Int, out_indices: Int, out_data: Int, has_x: Bool,
                  y: MemberMatrix, codes: Bool, handed: Int = 0) raises:
    """THE GRAPH FIT'S BODY (one body for the Python door's MANIFOLD_FIT_GRAPH and the C library's CSR X): the
    supplied n x n CSR graph (`g_*`), the fitted graph's three stores (`out_*`), X given or not, the target `y`
    (`codes`: a C fit's float32 codes, `_target`). `handed` below 0: X's rows are in that slot of the metrics store, and
    `call.x` is the caller's slot of them."""
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a UMAP graph fit reads whole host views")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported("UMAP", call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a UMAP member fits no sample_weight")
    if _knn_word(slot) >= 0:
        raise Error("ValueError: UMAP precomputed_knn is the k-NN of the rows of X; a fit of a graph takes none")
    var cfg = _config(slot, n)
    var nc = cfg.n_components
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _dense(call[].dst, "the embedding buffer")
        if call[].dst.rows != n or call[].dst.cols != nc:
            raise Error("ValueError: the embedding buffer holds " + String(nc) + " components per row of X")
    umap_check_neighbors(cfg.n_neighbors, n)
    # (lane w1008) densmap / output_dens over a graph of connectivities: refused in words before anything changes
    var dens_on = _dens_on(slot)
    if dens_on and operation != UMAP_OP_FIT_KNN:
        raise Error(MF_DENS_NO_DISTANCES)
    var x_word = 0
    var d = n
    if has_x:
        x_word = handed
        if handed == 0:
            _dense(call[].x, "X")
            x_word = call[].x.data
        if handed < 0:
            if not member_handoff_finite(call[].route, call[].x):
                raise Error("UMAP input coordinates must be finite")
        elif (call[].flags & MANIFOLD_FIT_CHECKED) == 0:  # else the caller tested it (the old door's place)
            umap_check_input(x_word, call[].x.rows * call[].x.cols)
        if call[].x.rows != n:
            raise Error("ValueError: UMAP X has " + String(call[].x.rows) + " rows but the graph has " + String(n))
        d = call[].x.cols
    elif Int(slot[].params[MF_INIT_WORD]) == MANIFOLD_INIT_PCA:
        raise Error("ValueError: UMAP init='pca' needs the rows X; pass fit(X, graph=...) or another init")
    if n == 1:
        # ONE ROW (as `_fit_one_row`; umap-learn's metric='precomputed' fit of a 1 x 1 D answers the zero
        # embedding too): no entry runs; the fitted graph written to the caller's stores is the empty 1 x 1 graph
        # (indptr [0, 0]), the curve the kernels would have handed back, the state as below.
        var indptr = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out_indptr)
        indptr[unsafe_offset=0] = 0
        indptr[unsafe_offset=1] = 0
        slot[].fitted = False
        slot[].graph_only = False
        _drop_graph(slot)
        _neighbors_notice(slot, 1, cfg.n_neighbors)
        _one_row_curve(slot, cfg)
        _drop_rows_slot(slot)
        slot[].rows = List[Float32]()
        slot[].rows_addr = x_word
        slot[].embedding = List[Float32](length=nc, fill=Float32(0.0))
        slot[].n = 1
        slot[].features = d
        slot[].fitted = has_x
        if slot[].params[MF_OUTPUT_DENS_WORD] != 0.0:
            # (lane w1008) as `_fit_one_row`: both radii NaN
            slot[].rad_orig = List[Float32](length=1, fill=bitcast[DType.float32](UInt32(0x7FC00000)))
            slot[].rad_emb = List[Float32](length=1, fill=bitcast[DType.float32](UInt32(0x7FC00000)))
        if call[].fit_output == MEMBER_OP_TRANSFORM:
            _one_row_out(slot, call, nc)
        return
    var start_words = List[Float32]()
    var start = _start(slot, call, x_word, d, n, nc, start_words)
    var initial = Int(slot[].params[MF_INIT_WORD]) != MANIFOLD_INIT_SPECTRAL
    umap_check_spectral_samples(initial, n, nc)
    var target = _target(slot, call, y, n, codes)
    var components = start == MF_START_COMPONENTS
    var options = UMAP_FIT_WORD_COMPONENTS if components else _solver_word(slot)
    var initial_address = 0 if components else start
    # nothing is searched: the kernels take the euclidean word (the decode refuses any other metric code)
    var send = cfg.copy()
    # (a distance graph's edges are cut at a given disconnection_distance; a graph of connectivities has no distance)
    send.metric = umap_metric_word(-1, _cut(slot, -1)) if operation == UMAP_OP_FIT_KNN else -1
    _target_config(slot, target, send)
    slot[].fitted = False
    slot[].graph_only = False
    _drop_graph(slot)  # THE GRAPH RECORD: a graph fit's `graph_` is its own output (the door packs it)
    if codes:
        swap(slot[].codes, slot[].codes_next)  # the fit is committed: its codes (same address) become the state's
    _neighbors_notice(slot, n, cfg.n_neighbors)   # after every refusal above (as `_fit_rows`)
    if components:
        slot[].params[MF_NOTICE_WORD + 1] = 0.0   # no notice unless this fit sets one
        slot[].params[MF_NOTICE_PENDING_WORD] = 0.0
    var embedding = List[Float32](length=n * nc, fill=Float32(0.0))   # zero-filled, as the door's output
    var embedding_address = Int(embedding.unsafe_ptr())
    # (lane w1179) a fit_transform's hand-off dst: the layout leaves the embedding there, as `_fit_rows`' does
    var left = call[].fit_output == MEMBER_OP_TRANSFORM and call[].dst.data < 0
    var answer_address = call[].dst.data if left else embedding_address
    var fit_words = List[Int32](length=4, fill=Int32(0))   # the curve's two words (and the notice's two)
    var ab_address = Int(fit_words.unsafe_ptr())
    var columns = 0
    if dens_on:
        # (lane w1008) the density fit over the supplied k-NN distances: it keeps the curve and the notice itself
        columns = _fit_dens(slot, call, 0, answer_address, start, n, n, send, target, 0, g_indptr, g_indices,
                            g_data, g_nnz, out_indptr, out_indices, out_data)
    else:
        columns = umap_fit_supplied_call(call[].route.entry.call, operation, answer_address, initial_address, n,
            send, target, options, g_indptr, g_indices, g_data, g_nnz, out_indptr, out_indices, out_data, ab_address)
        if components:
            _notice(slot, ab_address)
    _ = len(start_words)   # the start's words stay alive through the fit call above
    if left and columns == nc:
        handed_attribute_home(call[].route, answer_address, n * nc, embedding_address)
    umap_check_embedding(columns == nc, embedding_address, n * nc if send.metric == -1 else 0)  # (as `_fit_rows`)
    if not dens_on:
        _keep_curve(slot, ab_address)
    _ = len(fit_words)
    _drop_rows_slot(slot)
    slot[].rows = List[Float32]()
    slot[].rows_addr = x_word
    slot[].embedding = embedding^
    slot[].n = n
    slot[].features = d
    slot[].fitted = has_x
    if call[].fit_output == MEMBER_OP_TRANSFORM and not left:
        _embedding_out(slot, call, n, nc)


def _transform(slot: _SlotPtr, call: _CallPtr) raises:
    """`_umap_transform` after the door's refit refusal (THE FITTED CONFIG against the state's settings), over the
    whole X or (MEMBER_CAN_ROW_INDEX) a fold's rows: taken on the device from the metrics store when the state
    holds THE FITTED-ROWS SLOT and the call carries the scope with X's pin, else gathered on the host cores."""
    if not slot[].fitted:
        raise Error("UMAP transform requires a successful fit")
    _refuse_changed_config(slot, call)  # (old-python-core r2 F14) the door's refit refusal, after its fit test
    if slot[].params[MF_DENS_WORD] != 0.0:
        raise Error(MF_DENS_TRANSFORM)  # (lane w1008) umap-learn's words: a densMAP embedding takes no new rows
    if slot[].graph_only:
        raise Error(MF_NO_X_TRANSFORM)  # (lane M-MANI) a C fit from a CSR graph alone: Python's words for that model
    if member_csr_given(call[].x):
        # (lane M-MANI) a CSR X to transform: Python's words for a sparse X (bindings/admitted_input_unpack.mojo
        # `classical_refuse_sparse`); one compare per transform call
        raise Error("TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert "
            + "to a dense numpy array. (UMAP takes dense X only.)")
    _no_columns(call)
    if member_is_handoff(call[].x):
        _transform_handed(slot, call)
        return
    if call[].row_index.rows == 0:
        _dense(call[].x, "X")
        _transform_rows(slot, call, call[].x.data, call[].x.rows, call[].x.cols)
        return
    if slot[].rows_slot >= 0 and call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0:
        var store = slot[].rows_store
        var taken = member_scope_rows_in(call[], store, METRICS_STORE_PREFIX, True, _EST)
        try:
            _transform_rows(slot, call, fold_x_word(taken.source), taken.rows, taken.cols)
        finally:
            member_scope_rows_done_in(store, taken)
        return
    var gathered = member_scope_rows_in(call[], call[].route.entry, METRICS_STORE_PREFIX, False, _EST)
    _transform_rows(slot, call, gathered.source, gathered.rows, gathered.cols)
    _ = gathered.rows  # the gathered queries stay alive through the transform call above


def _transform_handed(slot: _SlotPtr, call: _CallPtr) raises:
    """The transform of rows in a caller's hand-off slot (lane w1132): copied device to device into a slot of the metrics
    store, where the entry reads its queries (a fold's come the same way), and freed when it answered. The entry tests them
    there. Before: the rows came home and went up again. Once per such call."""
    var x = call[].x
    if call[].row_index.rows > 0:
        raise Error("mojolearn: internal error (please report it): a UMAP member reads a hand-off X whole (no row index)")
    var store = metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry))
    if not store:
        raise Error("mojolearn: internal error (please report it): a UMAP member was handed a slot without the metrics store")
    var taken = xp_transport_call(store.value(), XP_DEV_ADOPT, List[Int](), [x.data, x.rows * x.cols])
    try:
        _transform_rows(slot, call, fold_x_word(taken), x.rows, x.cols)
    finally:
        arena_cache_free(store.value(), taken)


def _transform_rows(slot: _SlotPtr, call: _CallPtr, q_word: Int, nq: Int, d: Int) raises:
    """The door's checks, the same-input reuse of the fitted embedding, else the transform entry with the
    door's tail. With the training rows (or the queries) in the metrics store the entry takes the slot form and
    makes the finite and reuse tests on the device words itself."""
    if slot[].n == 1:
        # ONE ROW (audit-decisions): umap-learn's transform refuses a one-row fit first, in these words
        raise Error(UMAP_ONE_ROW_TRANSFORM)
    var cfg = _config(slot, slot[].n)   # the n_neighbors the fit used (umap-learn's transform reads `_n_neighbors`)
    # (lane w1289c) umap-learn's transform_seed: the draws of a transform are its own seed's, whatever the fit's
    cfg.seed = Int(bitcast[DType.int64](slot[].params[MF_TRANSFORM_SEED_WORD]))
    _metric_numbers(slot, slot[].features, cfg)
    var nc = cfg.n_components
    _dense(call[].dst, "the transform buffer")
    if call[].dst.rows != nq or call[].dst.cols != nc:
        raise Error("ValueError: the transform buffer holds " + String(nc) + " components per row of X")
    umap_check_transform_state(slot[].n, nc, slot[].n, nc, d, slot[].features)
    var count = nq * nc
    var host_rows = slot[].rows_addr >= 0 and q_word >= 0
    # MANIFOLD_TRANSFORM_CHECKED: the caller's GIL-held MANIFOLD_TRANSFORM_CHECK call made both scans below
    var scanned = (call[].flags & MANIFOLD_TRANSFORM_CHECKED) != 0
    if q_word >= 0 and not scanned:
        umap_check_transform_input(q_word, nq * d)
    var same = False
    if len(slot[].inverse) > 0:  # (lane w1289d: a fit of rows with equals; its own rows are the caller's, not the distinct)
        same = nq == len(slot[].inverse) and not scanned and _fitted_from(slot, call, q_word)
    elif host_rows and not scanned:
        same = umap_transform_reuses_fit(q_word, slot[].rows_addr, nq, slot[].n, d)
    if same:
        _embedding_out(slot, call, nq, nc)
        if (call[].flags & MANIFOLD_TRANSFORM_CHECK) != 0:
            call[].out_cols = 1  # complete: the fitted embedding, as the old door returned it
        return
    if (call[].flags & MANIFOLD_TRANSFORM_CHECK) != 0:
        call[].out_cols = 0  # the entry is owed: the caller's GIL-released MANIFOLD_TRANSFORM_CHECKED call
        return
    var tail = UMAP_TAIL_LEGACY if cfg.legacy_rates() else UMAP_TAIL_RATES
    if not cfg.default_extras():
        tail = UMAP_TAIL_EXTRAS
    # The door hands the entry a zero-filled output (`family_array`): the caller's buffer zeroed in place
    # (care-classical 2026-12-08: was a zero-filled count-word allocation copied over it, per transform call).
    # (audit w1042a: a hand-off slot's word is the entry's to write, on the device, where it tests what it wrote too)
    var there = call[].dst.data < 0
    if count > 0 and (call[].flags & MANIFOLD_DST_ZEROED) == 0 and not there:
        unsafe_memset_zero(_F32P(unsafe_from_address=call[].dst.data), count)
    var columns = umap_transform_call(call[].route.entry.call, slot[].rows_addr, Int(slot[].embedding.unsafe_ptr()),
        q_word, call[].dst.data, slot[].n, nq, d, cfg, tail)
    var tested = there or umap_metric_cut(cfg.metric) != UMAP_NO_CUT  # (by the entry, as `_fit_rows`)
    umap_check_transform_output(columns == nc, call[].dst.data, 0 if tested else count)


def _fitted_from(slot: _SlotPtr, call: _CallPtr, q_word: Int) raises -> Bool:
    """Whether the queries are the rows a unique=True fit was given, each word for word its distinct row: over the host's
    cores. Queries in a slot come home for it."""
    var n = len(slot[].inverse)
    var bytes = 4 * slot[].features
    var home = List[Float32]()
    var q = q_word
    if q_word < 0:
        home = List[Float32](unsafe_uninit_length=n * slot[].features)
        q = Int(home.unsafe_ptr())
        _ = umap_rows_read_call(call[].route.entry.call, q_word, q, n * slot[].features)
    _own_rows(slot, call)
    var rows = slot[].rows_addr
    var ip = slot[].inverse.unsafe_ptr()
    var tasks = host_predict_task_count_work(n, n * slot[].features)
    var chunk = host_predict_chunk(n, tasks)
    var differ = List[Int32](length=tasks, fill=Int32(0))
    var fp = differ.unsafe_ptr()

    def _task(t: Int) {imm q, imm rows, imm ip, imm fp, imm n, imm bytes, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native input marshaling: this task's rows
            var a = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=q + i * bytes)
            var b = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=rows + Int(ip[unsafe_offset=i]) * bytes)
            for f in range(bytes // 4):
                if a[unsafe_offset=f] != b[unsafe_offset=f]:
                    fp[unsafe_offset=t] = Int32(1)
                    return

    host_parallelize(_task, tasks)
    var found = False
    for t in range(tasks):  # small-loop(the tasks' flags)
        found = found or differ[t] != Int32(0)
    _ = len(home)  # read through its address above
    return not found


def _own_rows(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy the borrowed training rows into the slot once (first export); THE FITTED-ROWS SLOT is read home
    once through the device entry (UMAP_OP_ROWS_READ) and freed, and the state reads its host copy from then
    on."""
    var count = slot[].n * slot[].features
    if slot[].rows_addr == Int(slot[].rows.unsafe_ptr()) and len(slot[].rows) == count:
        return
    var owned = List[Float32](length=count, fill=Float32(0.0))
    if slot[].rows_slot >= 0:
        if count > 0:
            _ = umap_rows_read_call(call[].route.entry.call, slot[].rows_addr, Int(owned.unsafe_ptr()), count)
        _drop_rows_slot(slot)
    elif count > 0:
        unsafe_memcpy(dest=owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].rows_addr), count=count)
    slot[].rows = owned^
    slot[].rows_addr = Int(slot[].rows.unsafe_ptr())


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block (the borrowed rows are copied here once);
    the slot owns the words until this state's next fit, import or free."""
    if not slot[].fitted:
        if _notices_asked(call):
            _export_notices(slot, call, False)   # no fit, no notice (rows 0), as every family answers
            return
        if call[].block == MF_BLOCK_CURVE and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and slot[].n > 0:
            # a graph fit without X (MANIFOLD_FIT_GRAPH) stays unfitted: its curve is still read (refusal path only)
            _export_curve(slot, call)
            return
        raise Error("NotFittedError: This UMAP instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the training rows, once; no view is answered. (Lane LEFT: and THE GRAPH RECORD's
        # borrowed l2 target, when one is kept: one compare otherwise.) A state fitted from a CSR graph alone (lane
        # M-MANI) holds no rows and borrows nothing: one compare.
        if slot[].graph_only:
            return
        _own_rows(slot, call)
        _own_target(slot)
        return
    var block = call[].block
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    # the walk's blocks: the rows, the embedding, THE FITTED CONFIG, what `graph_` is read from (`_graph_walk`), and the
    # two radii of a fit with output_dens, which an import of the graph's blocks drops (so a fitted copy, a saved state
    # and a set_params carry keep graph_, rad_orig_ and rad_emb_, as umap-learn's object does)
    var graphs = _graph_walk(slot)
    var walk = 3 + graphs + (2 if _radii_held(slot) else 0) + (1 if len(slot[].inverse) > 0 else 0)
    if by_index:
        if block < 0 or block >= walk:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP member has " + String(walk) + " fitted blocks")
        if block == walk - 1 and len(slot[].inverse) > 0:
            block = MF_BLOCK_INVERSE
        elif block >= 3 + graphs:
            block = MF_BLOCK_RAD_ORIG + block - 3 - graphs
        elif block >= 3:
            block = (MF_BLOCK_GRAPH if len(slot[].graph) == MF_GRAPH_WORDS else MF_BLOCK_GRAPH_INDPTR) + block - 3
        else:
            block = MF_BLOCK_CONFIG if block == 2 else MF_BLOCK_ROWS + block
    if block == MF_BLOCK_ROWS and slot[].graph_only:
        # (lane M-MANI) no training rows: a save's walk is refused in Python's words for that model; read by name
        # (the core's fitted-shape reading, core/decomp_families_host_admit.mojo: n_features_in_ = the graph's n, as
        # Python sets it) the block is 0 rows x n columns
        if by_index:
            raise Error(MF_NO_X_SAVE)
        call[].dst = MemberMatrix(Int(slot[].embedding.unsafe_ptr()), 0, slot[].features)
    elif block == MF_BLOCK_ROWS:
        _own_rows(slot, call)
        call[].dst = MemberMatrix(Int(slot[].rows.unsafe_ptr()), slot[].n, slot[].features)
    elif block == MF_BLOCK_EMBEDDING and len(slot[].inverse) > 0 and not by_index:
        call[].dst = MemberMatrix(Int(slot[].spread.unsafe_ptr()), len(slot[].inverse), Int(slot[].params[2]))
    elif block == MF_BLOCK_INVERSE and len(slot[].inverse) > 0:
        call[].dst = MemberMatrix(Int(slot[].inverse.unsafe_ptr()), 1, len(slot[].inverse), MEMBER_I32)
    elif block == MF_BLOCK_EMBEDDING or block == MF_BLOCK_EMBEDDING_DISTINCT:
        call[].dst = MemberMatrix(Int(slot[].embedding.unsafe_ptr()), slot[].n, Int(slot[].params[2]))
    elif block == MF_BLOCK_CONFIG:
        # (old-python-core r2 F14) THE FITTED CONFIG, a view of the state's words
        call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()) + MF_FIT_CONFIG_WORD * size_of[Float64](), 1,
                                  MF_FIT_CONFIG_COUNT, MEMBER_F64)
    elif block == MF_BLOCK_CURVE and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _export_curve(slot, call)
        return
    elif block == MF_BLOCK_GRAPH:
        _export_graph(slot, call)
        if not by_index:
            return
    elif block == MF_BLOCK_GRAPH_TARGET:
        _export_graph_target(slot, call)
        if not by_index:
            return
    elif block >= MF_BLOCK_GRAPH_INDPTR and block <= MF_BLOCK_GRAPH_DATA:
        _export_graph_csr(slot, call, block)
        if not by_index:
            return
    elif (block >= MF_BLOCK_KNN_INDICES and block <= MF_BLOCK_RHOS
            and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
        _export_graph_knn(slot, call, block)
        return
    elif block == MF_BLOCK_RAD_ORIG or block == MF_BLOCK_RAD_EMB:
        _export_radii(slot, call, block)
    elif _notices_asked(call):
        # behind the two fitted blocks: an export of the rows or the embedding makes no test for it
        _export_notices(slot, call, True)
        return
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = walk


def _graph_walk(slot: _SlotPtr) -> Int:
    """How many blocks of a block-by-index walk say what `graph_` is: THE GRAPH RECORD, and its target when it has one;
    of a state without a record, a supplied graph's own three CSR blocks; none for a state that has no `graph_` (a fold
    fit), or whose target is the caller's to publish. A few compares per export."""
    if len(slot[].graph) == MF_GRAPH_WORDS:
        if slot[].graph[1] == 0.0:
            return 1
        return 2 if slot[].target_addr != 0 else 0
    return 3 if slot[].graph_nnz > 0 else 0


@always_inline
def _radii_held(slot: _SlotPtr) -> Bool:
    """Whether the state holds the two radii of a fit with output_dens (n words each)."""
    return slot[].n > 0 and len(slot[].rad_orig) == slot[].n and len(slot[].rad_emb) == slot[].n


def _export_curve(slot: _SlotPtr, call: _CallPtr):
    """`MF_BLOCK_CURVE`: the curve's (a, b) a MANIFOLD_FIT_CURVE fit kept (zeros otherwise), then THE NEIGHBORS
    USED (word 35, `_n_neighbors`; 2026-12-06: the block was 1 x 2), float64 1 x 3. Never part of a
    block-by-index walk (an import needs the rows and the embedding only)."""
    call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()) + MF_CURVE_WORD * size_of[Float64](), 1, 3, MEMBER_F64)


def _export_graph(slot: _SlotPtr, call: _CallPtr) raises:
    """MF_BLOCK_GRAPH: THE GRAPH RECORD's five float64 words (see MANIFOLD_FIT_GRAPH_KEEP), a view the slot owns
    until its next fit, import or free."""
    if len(slot[].graph) != MF_GRAPH_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this UMAP state keeps no graph record (its fit did not ask it)")
    call[].dst = MemberMatrix(Int(slot[].graph.unsafe_ptr()), 1, MF_GRAPH_WORDS, MEMBER_F64)


def _export_graph_target(slot: _SlotPtr, call: _CallPtr) raises:
    """MF_BLOCK_GRAPH_TARGET: an l2 target's words, rows x dims float32; the borrowed y is copied into the slot
    ONCE here (the door's one copy of y for `graph_`), then the slot's words are answered. (audit w530-t16a) A C fit's
    categorical target is its float32 codes (the state's own `codes`, n x 1), answered in place for the model file
    (`mojolearn-umap-2` keeps the record and its target, so a loaded model builds `graph_` again)."""
    _target_home(slot)
    if (len(slot[].graph) == MF_GRAPH_WORDS and slot[].graph[1] == 1.0 and slot[].target_addr != 0
            and slot[].target_addr == Int(slot[].codes.unsafe_ptr())):
        call[].dst = MemberMatrix(slot[].target_addr, slot[].n, 1)
        return
    if len(slot[].graph) != MF_GRAPH_WORDS or slot[].graph[1] != 2.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this UMAP state keeps no l2 graph target")
    _own_target(slot)
    call[].dst = MemberMatrix(slot[].target_addr, slot[].target_rows, Int(slot[].graph[2]))


def _export_graph_csr(slot: _SlotPtr, call: _CallPtr, block: Int) raises:
    """`UMAP.graph_` (lane M-MANI): one of its three CSR blocks (MF_BLOCK_GRAPH_INDPTR / _INDICES / _DATA), the
    graph built on the first read after the fit (`_graph_build`, which builds the graph's k-NN, sigmas and rhos in the
    same call), a view the slot owns until its next fit, import or free."""
    _graph_build(slot, call, "graph_")
    var nnz = slot[].graph_nnz
    if block == MF_BLOCK_GRAPH_INDPTR:
        call[].dst = MemberMatrix(Int(slot[].graph_indptr.unsafe_ptr()), 1, slot[].n + 1, MEMBER_I64)
    elif block == MF_BLOCK_GRAPH_INDICES:
        call[].dst = MemberMatrix(Int(slot[].graph_indices.unsafe_ptr()), 1, nnz, MEMBER_I32)
    else:
        call[].dst = MemberMatrix(Int(slot[].graph_data.unsafe_ptr()), 1, nnz, MEMBER_F32)


def _export_graph_knn(slot: _SlotPtr, call: _CallPtr, block: Int) raises:
    """(lane w530-t16) `_knn_indices`, `_knn_dists` (n x k), `_sigmas` or `_rhos` (1 x n): the graph build's own
    intermediates, built with `graph_` by the first read of any of the five (`_graph_build`), a view the slot owns
    until its next fit, import or free. A state whose graph was supplied (`graph_only`, or a fit from a CSR graph:
    umap-learn sets them only after its own search) or of one row has none: AttributeError in umap-learn's words."""
    var name = StaticString("_rhos")
    if block == MF_BLOCK_KNN_INDICES:
        name = "_knn_indices"
    elif block == MF_BLOCK_KNN_DISTS:
        name = "_knn_dists"
    elif block == MF_BLOCK_SIGMAS:
        name = "_sigmas"
    _graph_build(slot, call, name)
    var n = slot[].n
    if n < 2 or len(slot[].rhos) != n:
        raise Error("AttributeError: 'UMAP' object has no attribute '" + String(name) + "'")
    var k = len(slot[].knn_indices) // n
    if block == MF_BLOCK_KNN_INDICES:
        call[].dst = MemberMatrix(Int(slot[].knn_indices.unsafe_ptr()), n, k, MEMBER_I32)
    elif block == MF_BLOCK_KNN_DISTS:
        call[].dst = MemberMatrix(Int(slot[].knn_dists.unsafe_ptr()), n, k, MEMBER_F32)
    elif block == MF_BLOCK_SIGMAS:
        call[].dst = MemberMatrix(Int(slot[].sigmas.unsafe_ptr()), 1, n, MEMBER_F32)
    else:
        call[].dst = MemberMatrix(Int(slot[].rhos.unsafe_ptr()), 1, n, MEMBER_F32)


def _export_radii(slot: _SlotPtr, call: _CallPtr, block: Int) raises:
    """(lane w1008) `rad_orig_` or `rad_emb_` (1 x n float32): the log local radius of every training row in the
    input space or in the embedding, which a fit with output_dens wrote (`_fit_dens`); a view the slot owns until its
    next fit, import or free. A state fitted without output_dens has neither: AttributeError, as umap-learn's object
    has no such attribute then."""
    var n = slot[].n
    if not _radii_held(slot):
        var name = StaticString("rad_emb_")
        if block == MF_BLOCK_RAD_ORIG:
            name = "rad_orig_"
        raise Error("AttributeError: 'UMAP' object has no attribute '" + String(name) + "'")
    if len(slot[].inverse) > 0 and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:  # (lane w1289d: the caller's rows)
        call[].dst = MemberMatrix(Int(slot[].spread_orig.unsafe_ptr()) if block == MF_BLOCK_RAD_ORIG else Int(
            slot[].spread_emb.unsafe_ptr()), 1, len(slot[].inverse), MEMBER_F32)
    elif block == MF_BLOCK_RAD_ORIG:
        call[].dst = MemberMatrix(Int(slot[].rad_orig.unsafe_ptr()), 1, n, MEMBER_F32)
    else:
        call[].dst = MemberMatrix(Int(slot[].rad_emb.unsafe_ptr()), 1, n, MEMBER_F32)


def _graph_build(slot: _SlotPtr, call: _CallPtr, name: StaticString) raises:
    """`graph_` from THE GRAPH RECORD, ONCE per fit (lane M-MANI; the Python door's `umap_public_graph` RUN, which it
    makes through MANIFOLD_GRAPH_OUT (`_graph_out`): the same `umap_fit_graph_call` on the same words, the fit's
    training rows, its target and its neighbor search, into stores sized by `umap_graph_capacity`), kept until the
    next fit, import or free as Python keeps `_umap_graph_cache`. A state without a record (a fold fit, a fit through
    a door that keeps none) has no `graph_`: Python's AttributeError words, with
    `name`, the attribute read. A state loaded from a `mojolearn-umap-2` file has the record and its target back
    (`_import`), so its first read builds the same graph from the same saved rows. One row: the empty 1 x 1 graph
    (indptr [0, 0]), as `_graph_out`. Nothing per row here: the entry's own parallel work.

    ONE BUILD ANSWERS ALL FIVE (lane w530-t16; audit w530-t16a: a `graph_` read used the five-address form, so a read
    of the k-NN after it built everything a second time): the call is always the nine-address form, which also
    publishes the graph's self-first k-NN (n x k) and its sigmas and rhos (umap-learn's `_knn_indices`, `_knn_dists`,
    `_sigmas`, `_rhos`), so whichever of the five is read first builds them all, once, and all are kept together.
    Its cost over the graph alone, paid only by a reader, once per fit: the k-NN is already in the build's buffers;
    the host column copies it out (four memcpys), the device column downloads it once (n x k x 8 bytes); the slot
    then holds n x k x 8 + 8 n bytes more until the next fit, import or free. A fit computes and keeps nothing for
    them (the fit's graph buffers are freed at its end: keeping them for a later read would charge every fit).
    A state fitted from a supplied graph never builds here (its `graph_` is its own output: graph_nnz >= 0)."""
    if slot[].graph_nnz >= 0:
        return
    if len(slot[].graph) != MF_GRAPH_WORDS:
        raise Error("AttributeError: 'UMAP' object has no attribute '" + String(name) + "'")
    var n = slot[].n
    if n == 1:
        slot[].graph_indptr = List[Int64](length=2, fill=Int64(0))
        slot[].graph_indices = List[Int32](length=1, fill=Int32(0))
        slot[].graph_data = List[Float32](length=1, fill=Float32(0.0))
        slot[].graph_nnz = 0
        return
    var gw = slot[].graph.copy()   # five words, read before the two calls below change the slot
    var kind = Int(gw[1])
    if kind == 2:
        _own_target(slot)  # an l2 target still borrowed is copied once (the lifetime rule already did on C)
    if kind != 0 and slot[].target_addr == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this UMAP state does not hold the class labels that graph_ is built from")
    _own_rows(slot, call)  # the rows the graph reads (owned already on the C path: one compare)
    var cfg = _config(slot, n)   # n_neighbors as the fit used it (`umap_neighbors_kept`)
    cfg.output_metric = 0   # (the graph reads none)
    if not _given_knn(slot, n, cfg):
        _metric_numbers(slot, slot[].features, cfg)
    var search = _record_target(gw[0], cfg)
    var target = UmapTargetWords(kind, Int(gw[2]), Int(gw[3]), gw[4], slot[].target_addr)
    var target_k = Int(gw[3])
    var cap = umap_graph_capacity(n, cfg.n_neighbors, kind, target_k if target_k > 0 else cfg.n_neighbors)
    var indptr = List[Int64](length=n + 1, fill=Int64(0))
    var indices = List[Int32](unsafe_uninit_length=max(cap, 1))   # the entry writes the first nnz; nnz are read
    var data = List[Float32](unsafe_uninit_length=max(cap, 1))
    # lane w530-t16: the four stores the nine-address form writes whole (n x k, n x k, n, n)
    var nk = n * cfg.n_neighbors
    var knn_indices = List[Int32](unsafe_uninit_length=max(nk, 1))
    var knn_dists = List[Float32](unsafe_uninit_length=max(nk, 1))
    var sigmas = List[Float32](unsafe_uninit_length=n)
    var rhos = List[Float32](unsafe_uninit_length=n)
    _ = umap_fit_graph_call(call[].route.entry.call, slot[].rows_addr, n, slot[].features, cfg, target,
                            search, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()),
                            Int(data.unsafe_ptr()), Int(knn_indices.unsafe_ptr()), Int(knn_dists.unsafe_ptr()),
                            Int(sigmas.unsafe_ptr()), Int(rhos.unsafe_ptr()))
    var nnz = Int(indptr[n])
    if nnz < 0 or nnz > cap:
        raise Error("RuntimeError: UMAP fitted graph exceeds its output capacity")
    slot[].knn_indices = knn_indices^
    slot[].knn_dists = knn_dists^
    slot[].sigmas = sigmas^
    slot[].rhos = rhos^
    slot[].graph_indptr = indptr^
    slot[].graph_indices = indices^
    slot[].graph_data = data^
    slot[].graph_nnz = nnz


def _own_target(slot: _SlotPtr):
    """THE GRAPH RECORD's borrowed l2 target copied into the slot once (its first export, or MEMBER_EXPORT_OWN);
    nothing for a state without one or once owned (lane M-MANI: a C fit's categorical codes are the state's own
    `codes` already: one compare more). Nor for one in a slot (lane w1144), the state's own."""
    if (slot[].target_addr <= 0 or slot[].target_addr == Int(slot[].target.unsafe_ptr())
            or slot[].target_addr == Int(slot[].codes.unsafe_ptr())):
        return
    var count = slot[].target_rows * Int(slot[].graph[2])
    var owned = List[Float32](length=max(count, 1), fill=Float32(0.0))
    if count > 0:
        unsafe_memcpy(dest=owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].target_addr), count=count)
    slot[].target = owned^
    slot[].target_addr = Int(slot[].target.unsafe_ptr())


def _notices_asked(call: _CallPtr) -> Bool:
    """The FIT NOTICES by name (core/member_notices.mojo): never part of a block-by-index walk."""
    return call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0


def _export_notices(slot: _SlotPtr, call: _CallPtr, fitted: Bool):
    """`MEMBER_BLOCK_NOTICES` of a UMAP state: float64, `MEMBER_NOTICE_WORDS` columns, one row when the state is
    'multi_component' and its last fit's spectral start fell back (module docstring, words 21 .. 24); otherwise
    no row. ANSWERED ONCE, TIED TO THE FIT: the fit that falls back sets the pending word (24) to 1 and every
    'multi_component' fit clears it at its start; the first read after that fit clears it here, so a later
    read (after an import, or a second take) answers no row whatever address the allocator reuses. The triple's
    own words (21 .. 23) stay as written until the state's next fit or free, so the view handed out stays valid
    while the caller copies it. Reached only through `_export`'s refusal paths, after the fitted blocks'
    compares. Since 2026-12-06 every plan advertises `MEMBER_CAN_NOTICES` (THE NEIGHBORS USED), so every caller
    makes this one call per fitted unit: two compares when nothing was noticed."""
    var rows = 0
    if (fitted and Int(slot[].params[MF_INIT_WORD]) == MANIFOLD_INIT_COMPONENTS
            and slot[].params[MF_NOTICE_PENDING_WORD] == 1.0
            and slot[].params[MF_NOTICE_WORD + 1] > 0.0):
        rows = 1
        slot[].params[MF_NOTICE_PENDING_WORD] = 0.0
    if fitted and slot[].params[MF_TRUNC_NOTICE_WORD] != 0.0:
        # THE NEIGHBORS USED (2026-12-06): the truncation notice first (umap-learn warns it before the fit), then
        # the 'multi_component' notice copied behind it, so the block is one contiguous view (module words 36 .. 41).
        # The truncation notice is the fit's until its next fit or import (every take answers it, as the other
        # families' notices); the 'multi_component' one keeps its answered-once rule above.
        if rows == 1:
            for i in range(MEMBER_NOTICE_WORDS):  # small-loop(notice: the three words of one notice)
                slot[].params[MF_TRUNC_INIT_COPY_WORD + i] = slot[].params[MF_NOTICE_WORD + i]
        call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()) + MF_TRUNC_NOTICE_WORD * size_of[Float64](),
                                  rows + 1, MEMBER_NOTICE_WORDS, MEMBER_F64)
        return
    call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()) + MF_NOTICE_WORD * size_of[Float64](), rows,
                              MEMBER_NOTICE_WORDS, MEMBER_F64)


def _import_graph(slot: _SlotPtr, call: _CallPtr) raises:
    """(audit w530-t16a) What `graph_` and the graph's k-NN, sigmas and rhos are built from, out of a
    `mojolearn-umap-2` model file (umap/archive_member_manifold.mojo), imported after the training rows (whose import
    drops every graph word): MF_BLOCK_GRAPH, THE GRAPH RECORD's five float64 words, then MF_BLOCK_GRAPH_TARGET, its
    target as float32 (a categorical target's codes n x 1, an l2 target n x dims) when the record has one; the first
    read after the load then builds all five from the saved rows exactly as after the fit (`_graph_build`). A state
    fitted from a supplied graph keeps no record: its `graph_` itself comes back as its three CSR blocks
    (MF_BLOCK_GRAPH_INDPTR int64 n + 1, _INDICES int32 nnz, _DATA float32 nnz, in that order). Once per load: one copy
    of each block, nothing more."""
    var x = call[].x
    var n = slot[].n
    var block = call[].block
    if n == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP state imports its graph after its training rows")
    var count = x.rows * x.cols if x.given() else 0
    slot[].fitted = False
    if block == MF_BLOCK_GRAPH:
        if not x.dense_host(MEMBER_F64) or count != MF_GRAPH_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph record is float64 1 x " + String(MF_GRAPH_WORDS))
        var src = _F64P(unsafe_from_address=x.data)
        var record = List[Float64](length=MF_GRAPH_WORDS, fill=0.0)
        for i in range(MF_GRAPH_WORDS):  # small-loop(the record's five words, once per load)
            record[i] = src[unsafe_offset=i]
        if record[1] != 0.0 and record[1] != 1.0 and record[1] != 2.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph record's target kind is 0, 1 or 2, not " + String(record[1]))
        _drop_graph(slot)
        slot[].graph = record^
    elif block == MF_BLOCK_GRAPH_TARGET:
        if len(slot[].graph) != MF_GRAPH_WORDS or slot[].graph[1] == 0.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph target follows a graph record with a target")
        _dense(x, "a graph target")
        var categorical = slot[].graph[1] == 1.0
        var dims = 1 if categorical else Int(slot[].graph[2])
        if x.rows != n or count != n * dims:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph target is " + String(n) + " x " + String(dims) + " float32, not "
                + String(x.rows) + " x " + String(x.cols))
        var words = List[Float32](unsafe_uninit_length=max(count, 1))
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=x.data), count=count)
        if categorical:
            slot[].codes = words^
            slot[].target_addr = Int(slot[].codes.unsafe_ptr())
        else:
            slot[].target = words^
            slot[].target_addr = Int(slot[].target.unsafe_ptr())
            slot[].target_rows = n
    elif block == MF_BLOCK_GRAPH_INDPTR:
        if len(slot[].graph) != 0 or not x.dense_host(MEMBER_I64) or count != n + 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph_ indptr is int64 1 x " + String(n + 1)
                + ", imported by a state without a graph record")
        var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x.data)
        if src[unsafe_offset=0] != 0 or src[unsafe_offset=n] < 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph_ indptr starts at 0 and ends at its edge count")
        var words = List[Int64](unsafe_uninit_length=n + 1)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=src, count=n + 1)
        slot[].graph_indptr = words^
        slot[].graph_nnz = -1
    else:
        var nnz = Int(slot[].graph_indptr[n]) if len(slot[].graph_indptr) == n + 1 else -1
        if nnz < 0 or count != nnz or (count > 0 and x.cols != count and x.rows != count):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph_ block follows its indptr and holds its edge count")
        if block == MF_BLOCK_GRAPH_INDICES:
            if count > 0 and not x.dense_host(MEMBER_I32):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph_ indices block is int32")
            var words = List[Int32](unsafe_uninit_length=max(nnz, 1))
            if nnz > 0:
                unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](
                    unsafe_from_address=x.data), count=nnz)
            slot[].graph_indices = words^
        else:
            if count > 0 and not x.dense_host(MEMBER_F32):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph_ data block is float32")
            if len(slot[].graph_indices) < max(nnz, 1):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP graph_ data block follows its indices")
            var words = List[Float32](unsafe_uninit_length=max(nnz, 1))
            if nnz > 0:
                unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=x.data), count=nnz)
            slot[].graph_data = words^
            slot[].graph_nnz = nnz


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    if call[].block == MF_BLOCK_ROWS or call[].block == MF_BLOCK_EMBEDDING:
        _dense(call[].x, "a fitted block")
        var count = call[].x.rows * call[].x.cols
        # every word is written by the copy below: no zero fill first (lane SAVE-F, finding F1: one pass, not two)
        var words = List[Float32](unsafe_uninit_length=count)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        if call[].block == MF_BLOCK_ROWS:
            _drop_rows_slot(slot)
            _drop_graph(slot)  # an imported state keeps no graph record
            slot[].graph_only = False  # (lane M-MANI) an imported state has its training rows
            slot[].params[MF_TRUNC_NOTICE_WORD] = 0.0  # nor a fit's truncation notice
            slot[].params[MF_FIT_CONFIG_GIVEN_WORD] = 0.0  # THE FITTED CONFIG not given yet (F14)
            slot[].rows = words^
            slot[].rows_addr = Int(slot[].rows.unsafe_ptr())
            slot[].n = call[].x.rows
            slot[].features = call[].x.cols
        else:
            # Kept with its row count until DONE checks it against the rows.
            slot[].embedding = words^
            slot[].embedding_rows = call[].x.rows
    elif call[].block == MF_BLOCK_CONFIG:
        # (old-python-core r2 F14) THE FITTED CONFIG of the exported state (a set_params carry, a save): 19 words
        if (call[].x.dtype != MEMBER_F64 or call[].x.rows * call[].x.cols != MF_FIT_CONFIG_COUNT
                or (call[].x.rows > 0 and call[].x.stride != call[].x.cols)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP fitted config block is float64 1 x " + String(MF_FIT_CONFIG_COUNT))
        var given = _F64P(unsafe_from_address=call[].x.data)
        for i in range(MF_FIT_CONFIG_COUNT):  # small-loop(the nineteen config words, once per import)
            slot[].params[MF_FIT_CONFIG_WORD + i] = given[unsafe_offset=i]
        slot[].params[MF_FIT_CONFIG_GIVEN_WORD] = 1.0
        slot[].fitted = False
    elif call[].block == MF_BLOCK_GRAPH or call[].block == MF_BLOCK_GRAPH_TARGET or (
            call[].block >= MF_BLOCK_GRAPH_INDPTR and call[].block <= MF_BLOCK_GRAPH_DATA):
        _import_graph(slot, call)
    elif call[].block == MF_BLOCK_RAD_ORIG or call[].block == MF_BLOCK_RAD_EMB:
        # the radii of a fit with output_dens (a model file, a saved state, a set_params carry), after the rows, whose
        # import drops them: one copy of n words each
        var count = call[].x.rows * call[].x.cols if call[].x.given() else 0
        var inverse = len(slot[].inverse)  # (lane w1289d: a model file's radii are the caller's rows', after the inverse)
        if not call[].x.dense_host(MEMBER_F32) or slot[].n == 0 or (count != slot[].n and (inverse == 0 or count != inverse)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP radius block is float32 1 x n, imported after the training rows")
        var words = List[Float32](unsafe_uninit_length=count)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if count != slot[].n:
            var own = List[Float32](length=slot[].n, fill=Float32(0.0))
            for i in range(count):  # native input marshaling: each distinct row's radius
                own[Int(slot[].inverse[i])] = words[i]
            words = own^
        slot[].fitted = False
        if call[].block == MF_BLOCK_RAD_ORIG:
            slot[].rad_orig = words^
        else:
            slot[].rad_emb = words^
    elif call[].block == MF_BLOCK_INVERSE:
        # (lane w1289d) the distinct row of each row a unique=True fit was given, after the training rows
        var count = call[].x.rows * call[].x.cols if call[].x.given() else 0
        if not call[].x.dense_host(MEMBER_I32) or slot[].n == 0 or count < slot[].n:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP inverse block is int32 1 x n, imported after the training rows")
        var words = List[Int32](unsafe_uninit_length=count)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].x.data),
                      count=count)
        for i in range(count):  # native input marshaling: a loaded index is tested before it is read through
            if words[i] < Int32(0) or Int(words[i]) >= slot[].n:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP inverse block names a row that is not there")
        slot[].fitted = False
        slot[].inverse = words^
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var nc = Int(slot[].params[2])
    var embedding_rows = slot[].embedding_rows
    if slot[].n == 0 or embedding_rows == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted UMAP state needs its training rows and its embedding")
    var embedding_cols = len(slot[].embedding) // embedding_rows if embedding_rows > 0 else 0
    if embedding_rows * embedding_cols != len(slot[].embedding):
        raise Error("UMAP fitted embedding shape differs from fitted configuration")
    umap_check_transform_state(embedding_rows, embedding_cols, slot[].n, nc, slot[].features, slot[].features)
    slot[].params[MF_NEIGHBORS_WORD] = Float64(umap_neighbors_kept(_exact(slot, 0), slot[].n))  # THE NEIGHBORS USED
    if slot[].params[MF_FIT_CONFIG_GIVEN_WORD] == 0.0:
        _keep_config(slot, entry_ref_mode(call[].route.entry))  # (F14) no config block: the state's own settings
    if len(slot[].inverse) > 0:
        _spread(slot)
    slot[].fitted = True


@always_inline
def _word_f64(word: Int) -> Float64:
    """A float setting carried as its exact float64 bits in an Int word (MANIFOLD_GRAPH_OUT)."""
    return bitcast[DType.float64](Int64(word))


def _graph_out(call: _CallPtr) raises:
    """MANIFOLD_GRAPH_OUT (`UMAP.graph_`): the old attribute door's `umap_fit_graph_call`, the same words, the
    caller's training rows and its three final stores (THE DESTINATION AS A TABLE OF STORE ADDRESSES). No state,
    no copy: the entry writes the stores in place; the caller trims and wraps them as the door did."""
    if call[].param_count != MANIFOLD_GRAPH_OUT_WORDS or not call[].params:
        raise Error("mojolearn: internal error (please report it): a UMAP graph_ call takes twenty-one words (the fit's config, extras and target "
            + "words, the neighbor search code)")
    _dense(call[].x, "the training rows")
    if call[].dst.data == 0 or call[].dst.dtype != MEMBER_I64 or call[].dst.rows * call[].dst.cols != 4:
        raise Error("mojolearn: internal error (please report it): a UMAP graph_ call's dst is the table of its three store addresses and capacity")
    var w = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var table = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)
    if call[].x.rows == 1:
        # ONE ROW (audit-decisions, `_fit_one_row`): no graph was built; `graph_` is the empty 1 x 1 graph
        var indptr = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table[unsafe_offset=0])
        indptr[unsafe_offset=0] = 0
        indptr[unsafe_offset=1] = 0
        call[].out_cols = 0
        return
    # n_neighbors as the fit used it over these training rows (`umap_neighbors_kept`, as `_config`)
    var cfg = UmapConfigWords(umap_neighbors_kept(w[unsafe_offset=0], call[].x.rows), w[unsafe_offset=1], w[unsafe_offset=2], _word_f64(w[unsafe_offset=3]), _word_f64(w[unsafe_offset=4]),
        _word_f64(w[unsafe_offset=5]), _word_f64(w[unsafe_offset=6]),
        w[unsafe_offset=7], _word_f64(w[unsafe_offset=8]), _word_f64(w[unsafe_offset=9]), w[unsafe_offset=10], w[unsafe_offset=11], _word_f64(w[unsafe_offset=12]), _word_f64(w[unsafe_offset=13]), _word_f64(w[unsafe_offset=14]))
    var target = UmapTargetWords(w[unsafe_offset=15], w[unsafe_offset=16], w[unsafe_offset=17], _word_f64(w[unsafe_offset=18]), w[unsafe_offset=19])
    call[].out_cols = umap_fit_graph_call(call[].route.entry.call, call[].x.data, call[].x.rows, call[].x.cols, cfg,
                                          target, w[unsafe_offset=20], table[unsafe_offset=0], table[unsafe_offset=1], table[unsafe_offset=2], 0, 0, 0, 0)


def _words_whole(call: _CallPtr) -> Bool:
    """Whether the call holds the NEW words: the seventy, alone or with the output metric's values after their count
    (at most the 32 x 32 matrix of the widest embedding)."""
    var count = call[].param_count
    if not call[].params or count < MANIFOLD_PARAM_COUNT:
        return False
    if count == MANIFOLD_PARAM_COUNT:
        return True
    var words = _F64P(unsafe_from_address=call[].params)
    var held = words[unsafe_offset=MF_OUTPUT_COUNT_WORD]
    if not (held >= 0.0 and held <= 1024.0):
        return False
    var tail = MF_OUTPUT_VALUES_WORD + Int(held)
    if count <= tail:
        return count == tail
    var numbers = words[unsafe_offset=tail]  # (lane w1289d) the metric's own, behind the output metric's
    if not (numbers >= 0.0 and numbers <= Float64(count)):
        return False
    tail += 1 + Int(numbers)
    if count <= tail + 1:
        return count == tail
    var rows = words[unsafe_offset=tail]  # then precomputed_knn: its rows, its columns, the row numbers, the distances
    var cols = words[unsafe_offset=tail + 1]
    return rows >= 1.0 and cols >= 1.0 and 2.0 * rows * cols == Float64(count - tail - 2)


def _manifold_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var borrows = MEMBER_BORROWS_FIT
        if call[].state != 0:
            var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            if (held[].fitted and (held[].rows_slot >= 0 or len(held[].rows) > 0)
                    # (lane w1144: below 0, in a slot of the state's own)
                    and (held[].target_addr <= 0 or held[].target_addr == Int(held[].target.unsafe_ptr())
                         or held[].target_addr == Int(held[].codes.unsafe_ptr()))):
                # (lane LEFT: an l2 target THE GRAPH RECORD has not copied yet is still borrowed; lane M-MANI: a C
                # fit's categorical codes are the state's own)
                borrows = 0
            elif held[].fitted and held[].graph_only:
                borrows = 0  # (lane M-MANI) fitted from a CSR graph alone: no rows, nothing borrowed
        # MEMBER_BORROWS_FIT: a fitted UMAP state reads the caller's X (its
        # training rows) until an export of the rows block, or
        # MEMBER_EXPORT_OWN, copied them (LIFETIME in the module docstring).
        # A fold-fitted state owns its rows (gathered, or THE FITTED-ROWS
        # SLOT) and borrows nothing.
        # MEMBER_CAN_ROW_INDEX / MEMBER_CAN_SCOPE (lane vdf-scope-cluster7):
        # a fold's rows under a host row index; SCOPE when the route's image
        # published the metrics store (a GPU metrics image), so a search's
        # folds are taken on the device out of one copy of X.
        # MEMBER_GIL_FREE (THE GIL RULE; lane lock-device, 2026-12-09; was
        # MEMBER_GIL_DOOR, fx-gil round 4): `umap_fit_call`,
        # `umap_fit_ex_call`, `umap_transform_call` are the calls the old UMAP
        # door ran with the GIL released; the `umap_check_*` helpers read the
        # call's own words; the store, the arena cache and the metrics store
        # have their own locks; the image's contexts are used only under the
        # device-work lock. So its C calls take no process lock.
        # MEMBER_CAN_NOTICES is in _CAPABILITIES for every plan (2026-12-06); the route's 'multi_component' word
        # no longer adds it here (the AND and OR it cost are removed).
        var caps = _CAPABILITIES | borrows | MEMBER_GIL_FREE
        if metrics_store_find(entry_ref_mode(call[].route.entry), entry_ref_vendor(call[].route.entry)):
            caps |= MEMBER_CAN_SCOPE
        if member_handoff_route(call[].route):
            # (audit w1042a) a transform's embedding goes from the refinement to a hand-off dst on the device
            # (umap/transform.mojo); a transform of the fit's own rows is the embedding the state keeps on the host, which
            # goes up once, counted (`_embedding_out`)
            caps |= MEMBER_DEVICE_DST_TRANSFORM
            if (caps & MEMBER_CAN_SCOPE) != 0:
                caps |= MEMBER_DEVICE_X_FIT  # (`_fit_handed`: a fit keeps its rows in the metrics store)
                caps |= MEMBER_DEVICE_X_TRANSFORM  # (lane w1132: `_transform_handed`)
                caps |= MEMBER_DEVICE_Y_FIT  # (lane w1144: `_target_there`, beside X)
        return caps
    if operation == MEMBER_OP_NEW:
        if not _words_whole(call):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP member takes seventy parameters (kind, the eleven config words, "
                + "the four extras words, target metric, target_n_neighbors, target_weight, mode, the init words, "
                + "the exact integer words, twenty-nine state words left 0, the density, output metric and target "
                + "metric words) and the output metric's values, their count first, when it has any")
        var words = _F64P(unsafe_from_address=call[].params)
        if words[unsafe_offset=0] != Float64(MANIFOLD_KIND_UMAP):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown Manifold member kind")
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        _drop_rows_slot(_SlotPtr(unsafe_from_address=_STORE.lookup(call[].state)))
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # TRANSFORM (and fit_transform's dst): n_components float32 columns,
        # with or without a state (the NEW words or the state's words).
        var components = 0
        if call[].state != 0:
            components = Int(_SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].params[2])
        else:
            if not _words_whole(call):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a UMAP member takes seventy parameters")
            components = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=2])
        if call[].flags != 0 and call[].flags != MEMBER_OP_TRANSFORM:
            member_unsupported("UMAP", call[].flags)
        call[].classes = 0
        call[].out_cols = components
        call[].out_dtype = MEMBER_F32
        return 0
    if operation == MEMBER_OP_TRANSFORM and (call[].flags & MANIFOLD_GRAPH_OUT) != 0:
        # `UMAP.graph_` (stateless; every other TRANSFORM pays this one test)
        _graph_out(call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        if _numbers_as_labels(slot, call):
            _fit_numbers(slot, call)
        else:
            _fit(slot, call)
        _keep_config(slot, entry_ref_mode(call[].route.entry))  # (F14) THE FITTED CONFIG, once per fit
    elif operation == MEMBER_OP_TRANSFORM:
        _transform(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        # (the fit notices by name are answered inside `_export`, behind its two refusals: no test before a block export)
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported("UMAP", operation)
    return 0


def manifold_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of UMAP (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallPtr(unsafe_from_address=address)
        var dst = MemberHandedDst(call, operation, "UMAP")  # (audit w1042a; one compare for a host dst)
        var word = 0
        try:
            word = _manifold_member(operation, address)
        finally:
            dst.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
