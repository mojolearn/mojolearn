# SPDX-License-Identifier: Apache-2.0
"""THE GEOSTAT FAMILY AS A MEMBER (lane N-GEO, pass 3 wave 1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1 and
7.1 row N-GEO; family 51 GEOSTAT, core/member_abi.mojo): VariogramModel, SimpleKriging, OrdinaryKriging,
UniversalKriging and OrdinaryKriging3D through the member ABI, so that a C caller (and every language adapter
generated over the C library) makes, fits, evaluates and krige-executes them as the Python package does
(bindings/mojolearn/geostat.py, its door bindings/geostat_door.mojo), with the door's defaults, refusal words and
bits.

ONE BODY. Every computation is the family's existing typed RUN: the requests of geostat/run.mojo (FitRequest,
EvalRequest, ExpFitRequest, PrepRequest, FactorRequest, PredictRequest, LocalRequest) run on the host column by
`run_host` and on a GPU column by the GPU image's typed entry `geostat_native_v1` (geostat/native_entry.mojo,
operation GEOSTAT_OP_DEVICE_RUN), the entry the route hands this member in `route.entry`; every decision, check and
copy is the door's RUN function of geostat/door_run.mojo, called in the door's order. What the door did inline
around them (the sequence of a construction: `geo_krige_init`; of an execute: `geo_krige_exec`; of a model fit and
evaluation: `geo_model_fit`, `geo_model_eval`; its `_prep` and `_variogram_parameters`) is written here once, as
typed functions (`_model_fit`, `_model_eval`, `_krige_build`, `_krige_vparams`, `_krige_execute`, `_prep`): THE
PYTHON PASS SWITCHES THE DOOR TO THEM (C_LIBRARY_PASS3_SPEC.md 7.4) and deletes its own sequence; until then the
door is unchanged and both reach the same requests with the same words, so a C call and a Python call of the same
estimator on the same column give the same bits. No kernel is touched.

THE ESTIMATOR KIND is NEW word 0 (core/schema/geostat.json "fixed"): 0 VariogramModel, 1 SimpleKriging,
2 OrdinaryKriging, 3 UniversalKriging, 4 OrdinaryKriging3D.

VariogramModel (kind 0). NEW words (8): [0] 0, [1] model (geostat/items.mojo MODEL_*), [2] nu (NU_*), [3] psill,
[4] range, [5] nugget (each the float64 of Python's float(); the float32 word is `geo_f32` of it, as the door's
`_f32`), [6] weight (0 / 1), [7] loss (geostat/fit.mojo GEO_LOSS_*). FIT: X the lags (n x 1), y the semivariances
(n), the sample weights the fit's `weights` (Python's `fit(lags, semivariance, weights=None)`): the door's
`geo_model_fit`. PREDICT is `variogram(h)`, TRANSFORM is `covariance(h)` (X = h, any rows x cols; the output its
shape): the door's `geo_model_eval`, the fitted parameters when fitted, else the constructor's (checked then, as the
door's `_model_params`). Blocks: MEMBER_BLOCK_FAMILY float32 1 x 3 `variogram_model_parameters_`;
MEMBER_BLOCK_SCALARS float64 [psill_, range_, nugget_, sill_, n_iter_, converged_].

The kriging classes (kinds 1-4). NEW words (50, then the arrays; [32] and [33] 1 when drift_terms names 'point_log' and
'external_Z', [34] enable_statistics, [35] pseudo_inv, [36] pseudo_inv_type, [37] coordinates_type 'geographic', and the
headers of point_drift [38], external_drift [41], external_drift_x [44], external_drift_y [47], whose data come after
the five arrays below; execute's option words end with the mask's three: given, cells, rank, its cells and extents last
in the call; SCALARS words 5 .. 7 are Q1, Q2 and cR, 8 ZCENTER; blocks + 7, + 8, + 9 the statistics' delta, sigma and epsilon, + 10
UniversalKriging's coordinates as given, a saved block): [0] kind, [1] variogram_model (MODEL_*),
[2] nlags, [3] weight, [4] anisotropy_scaling, [5] anisotropy_angle, [6] exact_values, [7] mean (SimpleKriging),
[8] 1 when drift_terms names 'regional_linear', [9] how often it names 'specified' (UniversalKriging); in OrdinaryKriging3D
[4] anisotropy_scaling_y, [5] anisotropy_angle_z, [7] anisotropy_scaling_z, [8] anisotropy_angle_x, [9] anisotropy_angle_y;
[10 .. 16] variogram_parameters (geostat/geostat_schema.mojo `geo_vparams_hook`), then the array headers (given,
rows, cols) of x [17], y [20], z [23], val [26] (OrdinaryKriging3D) and specified_drift [29] (UniversalKriging),
then each given array's float32 words packed two per word (core/cluster_member_words.mojo), in that order (the
schema's matrix_words packs, appended in parameter order). PyKrige fits in the CONSTRUCTOR: NEW runs the door's
`geo_krige_init` (the coordinates and values admitted, the anisotropy, the experimental variogram and the model
fit or the given parameters, the drift rows and simple kriging's z - mean) and the state is fitted when NEW
returns. FIT is the C form of the same construction on new data (X n x d: the coordinate columns x, y[, z]; y the
values), with the constructor's settings and specified drifts: the same body. PREDICT is `execute`, with no X: its
keywords (the method's option words: headers of xpoints [0], ypoints [3], zpoints [6], specified_drift_arrays [9];
[12] style 0 'points' / 1 'grid'; [13] backend; [14] 1 when n_closest_points is given, [15] its value
(UniversalKriging, which has no n_closest_points: words 0 .. 13); then the given arrays' float32 words, in that order) run the door's `geo_krige_exec`; its two outputs are kept in the state
and read back as the RESULT's arrays (blocks MEMBER_BLOCK_FAMILY + 5 estimates, + 6 variances; core/member_host_door
.mojo `member_host_call`) IN PYTHON'S SHAPE (bindings/geostat_door.mojo:697-706): rank 1 (nt) for points, rank 2
(ny, nx) for a 2-D grid, rank 3 (nz, ny, nx) for a 3-D grid. The export says the rank in `call.out_cols` and, for
rank 3, the middle extent in `dst.steps` (core/member_abi.mojo MemberMatrix: rows x steps x features row-major; the
RESULT reads them: audit-p3-n-geo SHARED NEED S-B). The data covariance's factor is computed at the first global
execute and kept, as the door keeps `_geo_factor`. Blocks: MEMBER_BLOCK_FAMILY float32 `variogram_model_parameters`,
+ 1 `lags`, + 2 `semivariance`, + 3 the anisotropy-adjusted data coordinates n x d (PyKrige's X_ADJUSTED,
Y_ADJUSTED[, Z_ADJUSTED] columns), + 4 the data values as given 1 x n (PyKrige's Z, or VALUES in three dimensions);
MEMBER_BLOCK_SCALARS float64 [XCENTER, YCENTER, n_iter_, converged_, 1 when variogram_parameters was given (the door
sets no n_iter_ / converged_ then)]. Blocks + 3 and + 4 are what every execute reads besides the settings (audit-p3-n-geo:
the core's one digest rule, core/member_digest.mojo, hashes the served attributes and the packed settings, so a C
refit on new data, whose data no setting holds, changes the digest through them). IMPORT (lane sfix-geo: the C
library's RESTORE walk, NEW then every exported block) takes the same blocks back (`_import`); a kriging state's
execute words are rebuilt at the last block by the construction's own body (`_krige_store`).

A refusal is the door's text from the door's function, in the door's order, except where the schema reads a value
before the member (core/schema/geostat.json "stages"). Views: X, y and the weights dense host float32 (the core
casts them once, core/member_host_door.mojo); the member tests them finite itself (MEMBER_CAN_TEST_ROWS), in the
door's words (bindings/admitted_family_door.mojo:259 "Input <name> contains NaN or infinity").

A SESSION'S DATA (lane w1178). On a GPU both kinds take X and y, and a variogram its weights, from hand-off slots. A
kriging fitted so keeps its points, values, drift rows, factor and statistics in slots of its own (`GeoArray`), which the
requests read and write by their words, and execute leaves its two answers in slots (a masked grid's cells laid out there,
`_masked_there`). A block read as numbers comes home once. A constructor's arrays and a RESTORE's are host words,
and so is the state they make.

The fitted state is OWNED here, in a process-wide store of fixed chunks (core/kmeans_member.mojo's store): a slot
never moves once minted, so an operation runs on its slot without the store's lock (the lock covers mint, free and
the handle lookup); one state is used by one thread at a time (the C library's THREADS rule). Serial by nature
here: the store's bookkeeping; the requests split their work across the host cores or the device as they do for the
door.
"""
from core.abi.abi_reads import MEMBER_READS_RESULT_THERE
from std.math import nan
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_HOST, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT,
    MEMBER_CAN_TEST_ROWS, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FIT_OPTIONS,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import entry_ref_call
from core.host_finite_scan import host_all_finite_f32
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots
from core.member_lent import member_matrix_slots, member_matrix_take_f32  # lane LENT: a lent model array
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_W_FIT, MEMBER_DEVICE_X_FIT,
    MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_Y_FIT,
)
from core.member_dtypes import MEMBER_I32
from core.io.io_tests import HANDED_NEGATIVE, HANDED_NONFINITE, member_handoff_marks
from core.io.io_words import HANDED_W_NEGATIVE, member_handoff_weight_marks
from core.io.io_enter import MemberHanded
from core.io.io_core import (
    MemberHandoff, member_handoff_finite, member_handoff_home, member_handoff_input, member_handoff_new,
    member_handoff_route, member_slot_of, member_word_view, member_x_word,
)
from core.io.io_columns import member_handoff_columns, member_handoff_rows, member_identity_columns
from core.io.io_block import member_handoff_copy
from core.member_handed_dst import MemberHandedDst
from core.member_kept import MemberKept, member_kept, member_kept_address, member_kept_part, member_kept_shown, member_kept_word
from core.member_predict_dst import MemberLeft, member_handoff_floats, member_left_keep
from geostat.native_abi import GEOSTAT_OP_DEVICE_RUN
from geostat.run import (
    Words, ModelWords, FitRequest, EvalRequest, ExpFitRequest, PrepRequest, FactorRequest, PredictRequest,
    LocalRequest, SystemRequest, PinvRequest, StatsRequest, DriftRequest, routed, run_host,
)
from geostat.fit import GEO_LOSS_SOFT_L1
from geostat.items import (
    MODEL_NUGGET, MODEL_LINEAR, MODEL_POWER, MODEL_HOLE_EFFECT, NU_THREE_HALVES, GEO_GENERAL, GEO_SPHERE, GEO_PSEUDO,
    aniso3_matrix,
)
from geostat.door_run import (
    GEO_SIMPLE, GEO_ORDINARY, GEO_UNIVERSAL, geo_f32, geo_words, geo_list_head, geo_check_params,
    geo_fit_status_check, geo_sill, geo_fit_check_lengths, geo_fit_weight_mode, geo_fit_check_weight_count,
    geo_fit_check_weights, geo_eval_check_distances, geo_coords_length, geo_interleave_axis, geo_krige_check_points,
    geo_krige_check_values, geo_aniso, geo_krige_check_aniso, geo_krige_check_aniso3, geo_krige_check_nlags, geo_krige_weight_mode,
    geo_krige_fits, geo_vparams_check_keys, geo_vparams_check_count, geo_psill_from_sill, geo_nu_code,
    geo_check_drift_values, geo_drift_m, geo_drift_width, geo_krige_uses_mean, geo_krige_needs_prep, geo_spec_copy,
    geo_exec_targets, geo_exec_rank, geo_exec_dim, geo_target_rows, geo_exec_check_spec_count,
    geo_exec_check_spec_size, geo_exec_needs_prep, geo_exec_check_closest, geo_exec_check_local_status,
    geo_factor_rhs, geo_exec_check_factor, geo_refuse_if, geo_check_simple, geo_eval_check_covariance,
    geo_intrinsic_code, geo_vparams_check_unbounded_keys, geo_exec_check_system,
    geo_mask_cells, geo_check_wells, geo_check_axis, geo_check_outside, geo_check_geographic, geo_check_stat_status,
)
# the linalg family's operations table (its LU solve inverts an indefinite model's system): asked for once per fitted
# state, by such a model only
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_decomp.descriptor_mani_schema import XD_CAP_DEV_EIGH
from x_decomp.descriptor_schema import (
    XD_CAPABILITIES, XD_DEV_ALLOC, XD_DEV_EIGH_TO, XD_DEV_FREE, XD_DEV_FROM_LENT, XD_DEV_LU_GESV, XD_DEV_TO_LENT, XD_EIGH,
    XD_LU_GESV, XD_OPERATION_COUNT,
)
from x_decomp.seam_linalg import seam_xd_table
from core.member_schema_text import schema_repr_text
from geostat.geostat_schema import (
    GEO_VPARAMS_WORDS, GEO_VPARAMS_NONE, GEO_VPARAMS_DICT, GEO_VKEY_NUGGET, GEO_VKEY_RANGE, GEO_VKEY_PSILL,
    GEO_VKEY_SILL, GEO_VKEY_NU, GEO_VKEY_SCALE, GEO_VKEY_EXPONENT, GEO_WORD_POINT_LOG, GEO_WORD_EXTERNAL,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216

#: the estimator kinds (NEW word 0; core/schema/geostat.json "kind")
comptime GEO_EST_VARIOGRAM = 0
comptime GEO_EST_SIMPLE = 1
comptime GEO_EST_ORDINARY = 2
comptime GEO_EST_UNIVERSAL = 3
comptime GEO_EST_ORDINARY3D = 4

#: VariogramModel's NEW words
comptime _VM_WORDS = 8
#: the kriging classes' NEW words (module note)
comptime _K_MODEL = 1
comptime _K_NLAGS = 2
comptime _K_WEIGHT = 3
comptime _K_SCALING = 4
comptime _K_ANGLE = 5
comptime _K_EXACT = 6
comptime _K_MEAN = 7
comptime _K_LINEAR = 8
comptime _K_SPECIFIED = 9
#: OrdinaryKriging3D's anisotropy: scaling_y and angle_z lie at _K_SCALING and _K_ANGLE, the other three in words it has no
#: other use for (the mean and the drift terms are the two-dimensional classes')
comptime _K3_SCALING_Z = 7
comptime _K3_ANGLE_X = 8
comptime _K3_ANGLE_Y = 9
comptime _K_VPARAMS = 10
comptime _K_ARRAY = 17      # the first array header; header a at _K_ARRAY + 3 a (x, y, z, val, specified_drift)
comptime _K_ARRAYS = 5
comptime _K_SPEC = 4        # the header index of specified_drift
comptime _K_POINT_LOG = GEO_WORD_POINT_LOG
comptime _K_EXTERNAL = GEO_WORD_EXTERNAL
comptime _K_STATISTICS = 34
comptime _K_PSEUDO = 35
comptime _K_GEOGRAPHIC = 37  # (36: pseudo_inv_type, the same matrix either way)
#: the headers of point_drift, external_drift, external_drift_x and external_drift_y (arrays 5 .. 8), whose data follow
#: the first five arrays'
comptime _K_DRIFT_ARRAY = 38
comptime _K_ALL_ARRAYS = 9
comptime _K_WELLS = 5
comptime _K_GRID = 6
comptime _K_GRID_X = 7
comptime _K_GRID_Y = 8
comptime _K_WORDS = 50
#: execute's option words (module note)
comptime _E_ARRAYS = 4      # headers of xpoints, ypoints, zpoints, specified_drift_arrays at 3 a
comptime _E_SPEC = 3
comptime _E_STYLE = 12
comptime _E_CLOSEST_GIVEN = 14
comptime _E_CLOSEST = 15
#: the option words before the arrays: the last three are the mask's (given, its cell count, its rank), after
#: n_closest_points' (14, 15), which UniversalKriging's execute does not have
comptime _E_WORDS = 19
comptime _E_WORDS_UNIVERSAL = 17
comptime _E_MASK_WORDS = 3
comptime _E_STYLE_MASKED = 2

#: the blocks (module note)
comptime GEO_BLOCK_PARAMS = MEMBER_BLOCK_FAMILY
comptime GEO_BLOCK_LAGS = MEMBER_BLOCK_FAMILY + 1
comptime GEO_BLOCK_SEMIVARIANCE = MEMBER_BLOCK_FAMILY + 2
comptime GEO_BLOCK_POS = MEMBER_BLOCK_FAMILY + 3
comptime GEO_BLOCK_DATA = MEMBER_BLOCK_FAMILY + 4
comptime GEO_BLOCK_VALUES = MEMBER_BLOCK_FAMILY + 5
comptime GEO_BLOCK_VARIANCE = MEMBER_BLOCK_FAMILY + 6
#: the cross-validation statistics' kept points: delta, sigma, epsilon
comptime GEO_BLOCK_DELTA = MEMBER_BLOCK_FAMILY + 7
comptime GEO_BLOCK_SIGMA = MEMBER_BLOCK_FAMILY + 8
comptime GEO_BLOCK_EPSILON = MEMBER_BLOCK_FAMILY + 9
#: UniversalKriging's data coordinates before the anisotropy transform (the external drift is read at them)
comptime GEO_BLOCK_RAW = MEMBER_BLOCK_FAMILY + 10
comptime _VM_SCALARS = 6
#: XCENTER, YCENTER, n_iter_, converged_, parameters given, Q1, Q2, cR (these three 0 without the statistics), ZCENTER
comptime _K_SCALARS = 9

comptime _WP = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct GeoArray(Copyable, Movable, Defaultable):
    """One float32 array of a kriging object's state: host words, or (a fit whose X lay in a hand-off slot) a slot of the
    state's own, which the requests read and write by its word (geostat/device.mojo `_in`, `_down`) and which comes home once,
    into `home`, for a caller who reads the block as numbers. A copy of the value holds the same slot."""
    var home: List[Float32]
    var there: MemberKept

    def __init__(out self):
        self.home = List[Float32]()
        self.there = MemberKept()

    def __init__(out self, var values: List[Float32]):
        self.home = values^
        self.there = MemberKept()

    def __init__(out self, var slot: MemberHandoff):
        self.home = List[Float32]()
        self.there = member_kept(slot^)

    def lies_there(self) -> Bool:
        return len(self.there) > 0

    def at(self) -> Int:
        """What a request reads or writes it by. Good while this value is held."""
        return member_kept_word(self.there) if len(self.there) > 0 else Int(self.home.unsafe_ptr())

    def count(self) -> Int:
        if len(self.there) == 0:
            return len(self.home)
        return self.there[0][].slot.rows * self.there[0][].slot.cols


def _array(route: DeviceRoute, there: Bool, rows: Int, cols: Int) raises -> GeoArray:
    """rows x cols words for a request to write: zeros on the host, or a slot (nothing set)."""
    if there:
        return GeoArray(member_handoff_new(route, rows, cols))
    return GeoArray(List[Float32](length=rows * cols, fill=Float32(0.0)))


def _array_apart(route: DeviceRoute, a: GeoArray) raises -> GeoArray:
    """The words of `a` again, in an array of their own."""
    if a.lies_there():
        return GeoArray(member_handoff_copy(route, a.there[0][].slot.view()))
    return GeoArray(a.home.copy())


def _array_head(route: DeviceRoute, mut a: GeoArray, count: Int) raises:
    """`a` cut to its first `count` words."""
    if not a.lies_there():
        a.home.resize(count, Float32(0.0))
    elif count == 0:
        a = GeoArray()
    else:
        a = GeoArray(member_kept_part(route, a.there, 0, 1, count))


struct GeoMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var est: Int
    var fitted: Bool
    # VariogramModel's constructor words
    var vm_model: Int
    var vm_nu: Int
    var vm_psill: Float64
    var vm_range: Float64
    var vm_nugget: Float64
    var vm_weight: Bool
    var vm_loss: Int
    # the fitted (or given) model parameters [psill, range, nugget] and the SCALARS block
    var theta: List[Float32]
    var scalars: List[Float64]
    # the kriging classes' constructor words
    var kk: Int
    var d: Int
    var vkind: Int
    var nlags: Int
    var kweight: Bool
    var scaling: Float32
    var angle: Float32
    # a three-dimensional anisotropy's words (geostat/items.mojo `aniso3_matrix`, the centre still 0), empty without one
    var turn: List[Float32]
    var exact: Int
    var mean: Float32
    var linear: Bool
    var specified: Int
    var vparams: List[Float64]
    # the constructor's specified drifts (rows x cols float32), kept for a C refit
    var spec_given: Bool
    var spec_rows: Int
    var spec_cols: Int
    var spec: List[Float32]
    # the drift terms 'point_log' (wells: rows of x, y, strength) and 'external_Z' (the grid, gy rows by gx), and the
    # data coordinates before the anisotropy transform (UniversalKriging)
    var point_log: Bool
    var external: Bool
    var wells: List[Float32]
    var gx: List[Float32]
    var gy: List[Float32]
    var gz: List[Float32]
    var raw: GeoArray
    # the general route's flags (geostat/items.mojo GEO_*), 0 the model's own route; the statistics asked for
    var geo_route: Int
    var statistics: Bool
    var stat_delta: GeoArray
    var stat_sigma: GeoArray
    var stat_epsilon: GeoArray
    # the kriging state every execute reads (the door's `_geo_*` fields)
    var n: Int
    var nu: Int
    var m: Int
    var n_spec: Int
    var aniso: Bool
    var offset: Float32
    var pos: GeoArray
    var z: GeoArray
    # the data values as given (block + 4): kept apart only for SimpleKriging, whose `z` holds z - mean
    var zin: GeoArray
    var fm: GeoArray
    var cxy: List[Float32]
    var lags: List[Float32]
    var sv: List[Float32]
    # the data covariance's factor, kept from the first global execute (the door's `_geo_factor`)
    var has_factor: Bool
    var lmat: GeoArray
    var gr: GeoArray
    var beta: GeoArray
    var la: GeoArray
    # the last execute's outputs (read back as the RESULT's arrays right after the call)
    var out_rows: Int
    var out_cols: Int
    var out_rank: Int       # Python's rank of the outputs: 1 points, 2 a 2-D grid, 3 a 3-D grid
    var out_steps: Int      # rank 3: ny (the middle extent); else 0
    var zout: GeoArray
    var sout: GeoArray

    def __init__(out self):
        self.est = -1
        self.fitted = False
        self.vm_model = 0
        self.vm_nu = 0
        self.vm_psill = 1.0
        self.vm_range = 1.0
        self.vm_nugget = 0.0
        self.vm_weight = False
        self.vm_loss = GEO_LOSS_SOFT_L1
        self.theta = List[Float32]()
        self.scalars = List[Float64]()
        self.kk = GEO_ORDINARY
        self.d = 2
        self.vkind = 0
        self.nlags = 6
        self.kweight = False
        self.scaling = Float32(1.0)
        self.angle = Float32(0.0)
        self.turn = List[Float32]()
        self.exact = 1
        self.mean = Float32(0.0)
        self.linear = False
        self.specified = 0
        self.vparams = List[Float64]()
        self.spec_given = False
        self.spec_rows = 0
        self.spec_cols = 0
        self.spec = List[Float32]()
        self.point_log = False
        self.external = False
        self.wells = List[Float32]()
        self.gx = List[Float32]()
        self.gy = List[Float32]()
        self.gz = List[Float32]()
        self.raw = GeoArray()
        self.geo_route = 0
        self.statistics = False
        self.stat_delta = GeoArray()
        self.stat_sigma = GeoArray()
        self.stat_epsilon = GeoArray()
        self.n = 0
        self.nu = NU_THREE_HALVES
        self.m = 0
        self.n_spec = 0
        self.aniso = False
        self.offset = Float32(0.0)
        self.pos = GeoArray()
        self.z = GeoArray()
        self.zin = GeoArray()
        self.fm = GeoArray()
        self.cxy = List[Float32]()
        self.lags = List[Float32]()
        self.sv = List[Float32]()
        self.has_factor = False
        self.lmat = GeoArray()
        self.gr = GeoArray()
        self.beta = GeoArray()
        self.la = GeoArray()
        self.out_rows = 0
        self.out_cols = 0
        self.out_rank = 1
        self.out_steps = 0
        self.zout = GeoArray()
        self.sout = GeoArray()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as GeoMemberStore
# / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state is
# freed after the unlock). V3: the store became MemberStoreTable[GeoMemberSlot] (generation / live moved from the slot
# to the store's cell); name and version moved together.
# V2 (THE RULE, core/shared_slot.mojo: bump on a change of GeoMemberSlot): audit-p3-n-geo added zin, out_rank,
# out_steps (V1: the lane's first layout).
# V4: the drift terms' data, the route flags and the statistics. V5: the arrays that may lie in slots (GeoArray).
# V6: the three-dimensional anisotropy's words.
comptime _STORE = MemberStore[GeoMemberSlot, "MojolearnGeostatMemberStoreV6", 6, "geostat", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[GeoMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint() raises -> Int:
    """A fresh live state (its words are written by the caller, which owns it from here)."""
    var state = GeoMemberSlot()
    return _STORE.mint(state^)


def _est_name(est: Int) -> String:
    if est == GEO_EST_VARIOGRAM:
        return String("VariogramModel")
    if est == GEO_EST_SIMPLE:
        return String("SimpleKriging")
    if est == GEO_EST_ORDINARY:
        return String("OrdinaryKriging")
    if est == GEO_EST_UNIVERSAL:
        return String("UniversalKriging")
    return String("OrdinaryKriging3D")


# ================================================================ RUN of one request


def _run(route: DeviceRoute, var request: Words, flags: Int = 0) raises:
    """RUN of one request, with the general route's `flags` when there are any, on the route's column, as the door's `_run` (bindings/geostat_door.mojo:96): the host
    column's `run_host`, or the GPU image's typed entry (`route.entry`: geostat/native_entry.mojo
    `geostat_native_v1`, operation GEOSTAT_OP_DEVICE_RUN, a = [words address], p = [word count]); its refusal
    propagates in its own words. The words and every buffer they name stay alive in the caller through the call."""
    var w = routed(request^, flags)
    if route.device == DEVICE_CPU:
        run_host(w.address(), w.count())
    else:
        # the List form over one address and one count word, the door's two words (audit-p3-n-geo: was an
        # `Array[Float64, 0] = []`, a zero-length inline array with no precedent in the tree; one small list per
        # request, never per row)
        var a: List[Int] = [w.address()]
        var p: List[Int] = [w.count()]
        _ = entry_ref_call(route.entry, GEOSTAT_OP_DEVICE_RUN, a, p, List[Float64]())
    _ = w^  # read in place by the run above


# ================================================================ admission of the door's 1-D inputs


def _vec_empty(name: String) raises:
    """admit_family's refusal of an input with no words (bindings/admitted_family_door.mojo:134-142), for a 1-D
    input of shape (0,)."""
    raise Error("mojolearn: " + name + " is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) while a "
                + "minimum of 1 is required.")


def _vec_finite(values: List[Float32], first: Int, count: Int, name: String) raises:
    """admit_family's finite test (bindings/admitted_family_door.mojo:256-259) of values[first ..], one parallel scan of
    the host cores (core/host_finite_scan.mojo)."""
    if not host_all_finite_f32(_F32P(unsafe_from_address=Int(values.unsafe_ptr()) + 4 * first), count):
        raise Error("Input " + name + " contains NaN or infinity")


def _not_1d(name: String, rows: Int, cols: Int) raises:
    """admit_family's rank refusal of a 2-D input (bindings/admitted_family_door.mojo:171-172: "must be 1-D, got 2-D
    shape (r, c)", the shape as Python prints a tuple; audit-p3-n-geo: the shape was missing)."""
    raise Error("mojolearn: " + name + " must be 1-D, got 2-D shape (" + String(rows) + ", " + String(cols) + ")")


def _vec_check(rows: Int, cols: Int, values: List[Float32], first: Int, name: String) raises:
    """A one-dimensional input as the door admits it (bindings/geostat_door.mojo:141 `_vec`: admit_family(source, 1,
    name, finite=True)) from a matrix-words header (a vector is ONE row of `cols` values, from values[first]; more rows
    is a 2-D array):
    not 1-D, empty or not finite refused in admit_family's words and order (bindings/admitted_family_door.mojo:167-174
    rank before emptiness, :259 finiteness)."""
    if rows > 1:
        _not_1d(name, rows, cols)
    if rows * cols <= 0:
        _vec_empty(name)
    _vec_finite(values, first, cols, name)


def _column_check(x: MemberMatrix, name: String) raises:
    """A host view of one vector (n x 1, as the C library hands a y or a weight vector, or 1 x n) as `_vec_check`
    (an X column or the y of the C fit)."""
    if x.rows != 1 and x.cols != 1 and x.rows * x.cols > 0:
        _not_1d(name, x.rows, x.cols)
    if x.rows * x.cols <= 0:
        _vec_empty(name)
    if not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):  # the caller's memory: no list
        raise Error("Input " + name + " contains NaN or infinity")


def _column_at(route: DeviceRoute, view: MemberMatrix, name: String, who: String, mut made: List[MemberLeft]) raises -> Int:
    """A fit's vector as the requests read it, admitted as `_column_check` says: the caller's host words where they lie, or
    the word of its slot (`member_handoff_enter`), tested on the device; int32 and float64 words of a slot as float32 ones in
    a slot `made` holds."""
    if view.data >= 0:
        if not view.dense_host(MEMBER_F32):
            raise Error("TypeError: mojolearn core: " + who + " reads its " + name + " as a dense host float32 view")
        _column_check(view, name)
        return view.data
    if view.rows != 1 and view.cols != 1 and view.rows * view.cols > 0:
        _not_1d(name, view.rows, view.cols)
    if view.rows * view.cols <= 0:
        _vec_empty(name)
    var word = view.data
    if view.dtype == MEMBER_I32 or view.dtype == MEMBER_F64:
        var given = MemberHandoff()  # (the caller's slot, named and not owned)
        given.slot = member_slot_of(view)
        given.rows = view.rows
        given.cols = view.cols
        given.dtype = view.dtype
        word = member_left_keep(made, member_handoff_floats(route, given))
    if not member_handoff_finite(route, member_word_view(word, view.rows, view.cols)):
        raise Error("Input " + name + " contains NaN or infinity")
    return word


# ================================================================ VariogramModel


def _vm_new(slot: _Slot, words: _WP, count: Int) raises:
    if count < _VM_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a VariogramModel member takes " + String(_VM_WORDS) + " parameter words (kind, model, "
                    + "nu, psill, range, nugget, weight, loss)")
    slot[].vm_model = Int(words[unsafe_offset=1])
    slot[].vm_nu = Int(words[unsafe_offset=2])
    slot[].vm_psill = words[unsafe_offset=3]
    slot[].vm_range = words[unsafe_offset=4]
    slot[].vm_nugget = words[unsafe_offset=5]
    slot[].vm_weight = words[unsafe_offset=6] != 0.0
    slot[].vm_loss = Int(words[unsafe_offset=7])


def _model_fit(slot: _Slot, call: _Call) raises:
    """`VariogramModel.fit(lags, semivariance, weights=None)`: the door's `geo_model_fit`
    (bindings/geostat_door.mojo:379-421) from the admitted lags on: X the lags (n x 1), y the semivariances, the
    sample weights the `weights`."""
    var who = String("VariogramModel.fit")
    ref x = call[].x
    ref y = call[].y
    if x.data != 0 and x.rows > 0 and x.cols != 1:
        _not_1d("lags", x.rows, x.cols)
    # the caller's arrays where they lie, on the host or in slots: the request reads them once
    var made = List[MemberLeft]()
    var lags = _column_at(call[].route, x, "lags", who, made)
    var sv = _column_at(call[].route, y, "semivariance", who, made)
    var nl = x.rows
    geo_fit_check_lengths(nl, y.rows * y.cols, who)
    var weights = lags  # (without weights of the caller's the request reads none)
    var given = call[].weights.given()
    var wmode = geo_fit_weight_mode(given, slot[].vm_weight, who)
    if given:
        ref w = call[].weights
        weights = _column_at(call[].route, w, "weights", who, made)
        geo_fit_check_weight_count(w.rows * w.cols, nl, who)
        if weights >= 0:
            geo_fit_check_weights(weights, nl, who)
        else:
            var marks = member_handoff_weight_marks(call[].route, member_word_view(weights, nl, 1))
            geo_refuse_if((marks & HANDED_W_NEGATIVE) != 0, who, "weights must be non-negative")
    var theta = List[Float32](length=3, fill=Float32(0.0))
    var stat = List[Int64](length=3, fill=Int64(0))
    _run(call[].route, FitRequest(slot[].vm_model, slot[].vm_nu, nl, lags, sv, weights, wmode, slot[].vm_loss,
                                  Int(theta.unsafe_ptr()), Int(stat.unsafe_ptr())).write())
    _ = len(made)  # read by the request above
    geo_fit_status_check(stat[0], who)
    var scalars: List[Float64] = [theta[0].cast[DType.float64](), theta[1].cast[DType.float64](),
                                  theta[2].cast[DType.float64](), geo_sill(slot[].vm_model, theta),
                                  Float64(Int(stat[1])), 1.0 if stat[2] != Int64(0) else 0.0]
    slot[].theta = theta^
    slot[].scalars = scalars^
    slot[].fitted = True


def _model_eval(slot: _Slot, call: _Call, which: Int) raises:
    """`variogram(h)` (which 0) and `covariance(h)` (which 1): the door's `geo_model_eval`
    (bindings/geostat_door.mojo:424-443): the parameters (the fitted ones, else the constructor's, checked as the
    door's `_model_params`), h admitted finite, the refusal of a negative distance, one EvalRequest."""
    var who = String("VariogramModel")
    if which == 1:
        geo_eval_check_covariance(slot[].vm_model, String("VariogramModel.covariance"))
    var psill: Float32
    var rng: Float32
    var nugget: Float32
    if slot[].fitted:
        psill = slot[].theta[0]
        rng = slot[].theta[1]
        nugget = slot[].theta[2]
    else:
        psill = geo_f32(slot[].vm_psill)
        rng = geo_f32(slot[].vm_range)
        nugget = geo_f32(slot[].vm_nugget)
    geo_check_params(slot[].vm_model, psill, rng, nugget, who)
    ref x = call[].x
    if x.data >= 0 and not x.dense_host(MEMBER_F32):
        raise Error("TypeError: mojolearn core: VariogramModel reads h as a dense host float32 view")
    var count = x.rows * x.cols
    if x.data < 0:  # h in a slot: both tests in one pass on the device
        var marks = member_handoff_marks(call[].route, member_word_view(x.data, x.rows, x.cols))
        if (marks & HANDED_NONFINITE) != 0:
            raise Error("Input h contains NaN or infinity")
        geo_refuse_if((marks & HANDED_NEGATIVE) != 0, who, "distances must be non-negative")
    else:
        if not host_all_finite_f32(_F32P(unsafe_from_address=x.data), count):
            raise Error("Input h contains NaN or infinity")
        geo_eval_check_distances(x.data, count)
    ref dst = call[].dst
    if (dst.data >= 0 and not dst.dense_host(MEMBER_F32)) or dst.rows * dst.cols != count:
        raise Error("TypeError: mojolearn core: VariogramModel writes " + String(count) + " float32 values (the shape "
                    + "of h) into a dense host dst")
    _run(call[].route, EvalRequest(ModelWords(slot[].vm_model, slot[].vm_nu, psill, rng, nugget), which, count,
                                   x.data, dst.data).write())


# ================================================================ the kriging classes


def _prep(route: DeviceRoute, pos: GeoArray, n: Int, d: Int, aniso: Bool, centre_given: Bool,
          mut cxy: List[Float32], scaling: Float32, angle: Float32, m: Int, linear: Bool, spec: List[Float32],
          n_spec: Int, fm: GeoArray, z: GeoArray, offset: Bool, off: Float32) raises:
    """RUN_PREP on the route's column: the door's `_prep` (bindings/geostat_door.mojo:500-517), the specified drifts
    already stacked (`spec`: n_spec rows of n, the door's `_spec_words`): PyKrige's anisotropy transform of pos
    (about cxy, computed first unless `centre_given`), the drift rows into fm and, with `offset`, z - off."""
    var none = List[Float32](length=1, fill=Float32(0.0))
    var sw = Int(spec.unsafe_ptr()) if m > 0 and len(spec) > 0 else Int(none.unsafe_ptr())
    _run(route, PrepRequest(n, d, pos.at(), Int(aniso), Int(centre_given), Int(cxy.unsafe_ptr()), scaling, angle, m,
                            Int(linear), n_spec, sw, fm.at(), z.at() if offset else 0, off).write())
    _ = len(none)  # read, or written, by the request above
    _ = len(spec)
    _ = pos.count()
    _ = len(cxy)
    _ = fm.count()
    _ = z.count()


def _extra_drifts(slot: _Slot) -> Int:
    """The drift columns of 'point_log' (one a well) and 'external_Z' (one)."""
    return (len(slot[].wells) // 3 if slot[].point_log else 0) + (1 if slot[].external else 0)


def _drift_extra(slot: _Slot, route: DeviceRoute, pos: GeoArray, raw: GeoArray, n: Int, m: Int, fm: GeoArray,
                 aniso: Bool, centre: List[Float32], who: String) raises:
    """RUN_DRIFT on the route's column: the 'point_log' and 'external_Z' columns, the last ones of the drift rows fm, at n
    points (`pos` adjusted, `raw` as given); the wells are adjusted as the data are. A point outside the external
    drift's grid is refused in PyKrige's words. Nothing without such a term."""
    var extra = _extra_drifts(slot)
    if extra == 0:
        return
    var n_wells = len(slot[].wells) // 3 if slot[].point_log else 0
    var wells = slot[].wells.copy()
    if aniso and n_wells > 0:
        var at = GeoArray(List[Float32](length=n_wells * 2, fill=Float32(0.0)))
        for q in range(n_wells):  # driver-loop: over the wells
            at.home[q * 2] = wells[q * 3]
            at.home[q * 2 + 1] = wells[q * 3 + 1]
        var none = GeoArray(List[Float32](length=1, fill=Float32(0.0)))
        var none_z = GeoArray(List[Float32](length=1, fill=Float32(0.0)))
        var cxy = centre.copy()
        _prep(route, at, n_wells, 2, True, True, cxy, slot[].scaling, slot[].angle, 0, False, List[Float32](), 0, none,
              none_z, False, Float32(0.0))
        for q in range(n_wells):  # driver-loop: over the wells
            wells[q * 3] = at.home[q * 2]
            wells[q * 3 + 1] = at.home[q * 2 + 1]
    var outside = List[Int32](length=n, fill=Int32(0))
    var nx = len(slot[].gx) if slot[].external else 0
    var ny = len(slot[].gy) if slot[].external else 0
    _run(route, DriftRequest(n, pos.at(), raw.at(), m, m - extra, n_wells,
                             Int(wells.unsafe_ptr()), nx, ny, Int(slot[].gx.unsafe_ptr()), Int(slot[].gy.unsafe_ptr()),
                             Int(slot[].gz.unsafe_ptr()), fm.at(), Int(outside.unsafe_ptr())).write())
    _ = len(wells)  # read by the request above
    _ = pos.count()
    _ = raw.count()
    _ = fm.count()
    geo_check_outside(outside, who)


struct _KrigeStats(Movable):
    """The cross-validation statistics of one fit, made before the state takes the fit: the kept points' three lists,
    Q1, Q2, cR and the kept points' number, and the factor they were read from (`m` its drift columns, -1 without one)."""
    var delta: GeoArray
    var sigma: GeoArray
    var epsilon: GeoArray
    var q: List[Float32]
    var m: Int
    var factor: _KrigeFactor

    def __init__(out self):
        self.delta = GeoArray()
        self.sigma = GeoArray()
        self.epsilon = GeoArray()
        self.q = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
        self.m = -1
        self.factor = _KrigeFactor()


struct _KrigeFactor(Movable):
    """The factor of a data covariance and the solved drift rows and values (geostat/run.mojo FactorRequest's
    outputs)."""
    var gr: GeoArray
    var la: GeoArray
    var beta: GeoArray
    var lmat: GeoArray

    def __init__(out self):
        self.gr = GeoArray()
        self.la = GeoArray()
        self.beta = GeoArray()
        self.lmat = GeoArray()


def _krige_statistics(slot: _Slot, route: DeviceRoute, model: ModelWords, pos: GeoArray, z: GeoArray, n: Int,
                      who: String) raises -> _KrigeStats:
    """PyKrige's enable_statistics (`_find_statistics`): every data point after the first kriged from those before it,
    by ordinary kriging whatever the drift (simple kriging for SimpleKriging), its delta, sigma and epsilon kept where
    sigma is not 0, and Q1, Q2 and cR. From the data covariance's one factor; for a great-circle distance, 'hole-effect'
    and the pseudo-inverse from one elimination that holds every point's system. `pos` and `z` the new fit's; of the
    state only its settings are read, so a refusal here leaves the fit it holds. Once per fit or restore, only when
    asked."""
    var made = _KrigeStats()
    var m = 0 if slot[].kk == GEO_SIMPLE else 1
    var flags = slot[].geo_route
    if slot[].vkind == MODEL_HOLE_EFFECT:
        flags |= GEO_GENERAL
    var there = pos.lies_there()
    if flags == 0:
        var ones: GeoArray
        if not there:
            ones = GeoArray(List[Float32](length=n, fill=Float32(1.0)))
        else:  # the unknown mean's column, made where the points lie: drift rows of the constant alone
            ones = _array(route, True, n, 1)
            var cxy = List[Float32](length=2, fill=Float32(0.0))
            if m > 0:
                _prep(route, pos, n, slot[].d, False, False, cxy, Float32(1.0), Float32(0.0), 1, False, List[Float32](), 0,
                      ones, z, False, Float32(0.0))
        _krige_factor(made.factor, route, model, slot[].d, m, pos, z, ones, n, who)
        made.m = m
    made.delta = _array(route, there, 1, n)
    made.sigma = _array(route, there, 1, n)
    made.epsilon = _array(route, there, 1, n)
    var status = List[Int32](length=n, fill=Int32(0))
    _run(route, StatsRequest(n, slot[].d, pos.at(), z.at(), m, model.copy(), flags, made.factor.lmat.at(),
                             made.factor.gr.at(), made.factor.beta.at(), made.delta.at(), made.sigma.at(),
                             made.epsilon.at(), Int(made.q.unsafe_ptr()), Int(status.unsafe_ptr())).write())
    geo_check_stat_status(status, who)
    # the kept points come back first and in order; the lists end with the last of them
    var kept = Int(made.q[3])
    _array_head(route, made.delta, kept)
    _array_head(route, made.sigma, kept)
    _array_head(route, made.epsilon, kept)
    return made^


def _krige_factor(mut factor: _KrigeFactor, route: DeviceRoute, model: ModelWords, d: Int, m: Int, pos: GeoArray,
                  z: GeoArray, fm: GeoArray, n: Int, who: String) raises:
    """The factor of the data covariance of the n points `pos` and the solved drift rows `fm` (n x m) and values `z`."""
    var there = pos.lies_there()
    factor.gr = _array(route, there, n, m + 1)
    if there:  # [F | z], side by side on the device
        var rhs = factor.gr.there[0][].slot.view()
        if m > 0:
            member_handoff_columns(route, fm.there[0][].slot.view(), member_identity_columns(m), rhs, 0, 1.0)
        member_handoff_columns(route, z.there[0][].slot.view(), member_identity_columns(1), rhs, m, 1.0)
    else:
        geo_factor_rhs(factor.gr.home, fm.home, z.home, n, m)
    factor.la = _array(route, there, 1, max(m * m, 1))
    factor.beta = _array(route, there, 1, geo_drift_width(m))
    factor.lmat = _array(route, there, n, n)
    var info = List[Int64](length=1, fill=Int64(0))
    _run(route, FactorRequest(n, d, pos.at(), m, factor.gr.at(), model.copy(), factor.lmat.at(), factor.beta.at(),
                              factor.la.at(), Int(info.unsafe_ptr())).write())
    _ = pos.count()  # read through its address above
    geo_exec_check_factor(info[0], who)


def _take_factor(slot: _Slot, mut factor: _KrigeFactor):
    """The factor into the state (moved)."""
    swap(slot[].gr, factor.gr)
    swap(slot[].la, factor.la)
    swap(slot[].beta, factor.beta)
    swap(slot[].lmat, factor.lmat)
    slot[].has_factor = True


def _krige_vparams(slot: _Slot, who: String, mut nu: Int) raises -> List[Float32]:
    """PyKrige's `variogram_parameters` as the door's `_variogram_parameters` reads it
    (bindings/geostat_door.mojo:449-489), from the hook's words (geostat/geostat_schema.mojo `geo_vparams_hook`):
    a list [sill, range, nugget] (the FULL sill, psill = sill - nugget: PyKrige core.py `_make_variogram_parameter_list`;
    lane w699b; [nugget] for the pure nugget; a fourth entry nu for Matern), or a dict with
    'psill' or 'sill', 'range', 'nugget' (and 'nu'), its keys judged lazily in the door's order. 'linear' is
    [slope, nugget] or its keys (the range word stays 1, not read), 'power' [scale, exponent, nugget] or its keys."""
    ref w = slot[].vparams
    var vkind = slot[].vkind
    var out_p: List[Float32] = [Float32(0.0), Float32(1.0), Float32(0.0)]
    if Int(w[0]) == GEO_VPARAMS_DICT:
        var flags = Int(w[1])
        if vkind == MODEL_NUGGET:
            geo_vparams_check_keys(vkind, (flags & GEO_VKEY_NUGGET) != 0, False, False, False, who)
            out_p[2] = geo_f32(w[4])
            return out_p^
        if vkind >= MODEL_LINEAR:
            geo_vparams_check_unbounded_keys(vkind, (flags & GEO_VKEY_SCALE) != 0, (flags & GEO_VKEY_EXPONENT) != 0,
                                             (flags & GEO_VKEY_NUGGET) != 0, who)
            out_p[0] = geo_f32(w[2])
            if vkind == MODEL_POWER:
                out_p[1] = geo_f32(w[3])
            out_p[2] = geo_f32(w[4])
            return out_p^
        var has_range = (flags & GEO_VKEY_RANGE) != 0
        var has_nugget = has_range and (flags & GEO_VKEY_NUGGET) != 0
        var has_psill = False
        var has_sill = False
        if has_nugget:
            has_psill = (flags & GEO_VKEY_PSILL) != 0
            has_sill = (flags & GEO_VKEY_SILL) != 0
        geo_vparams_check_keys(vkind, has_nugget, has_range, has_psill, has_sill, who)
        out_p[1] = geo_f32(w[3])
        out_p[2] = geo_f32(w[4])
        if has_psill:
            out_p[0] = geo_f32(w[2])
        else:
            out_p[0] = geo_psill_from_sill(geo_f32(w[5]), out_p[2])
        if (flags & GEO_VKEY_NU) != 0:
            nu = geo_nu_code(w[6], who)
        return out_p^
    var count = Int(w[1])
    geo_vparams_check_count(count, vkind, who)
    var bad = Int(w[6])  # a str's characters float() refuses (geostat/geostat_schema.mojo `geo_vparams_hook`)
    if vkind == MODEL_NUGGET:
        _vparams_entry_check(bad, 0, w[2])
        out_p[2] = geo_f32(w[2])
        return out_p^
    if vkind == MODEL_LINEAR:
        _vparams_entry_check(bad, 0, w[2])
        _vparams_entry_check(bad, 1, w[3])
        out_p[0] = geo_f32(w[2])
        out_p[2] = geo_f32(w[3])
        return out_p^
    for i in range(3):  # small-loop(sill, range, nugget: the door's float() of each, in order)
        _vparams_entry_check(bad, i, w[2 + i])
        out_p[i] = geo_f32(w[2 + i])
    if vkind == MODEL_POWER:
        return out_p^  # [scale, exponent, nugget] as given
    out_p[0] = geo_psill_from_sill(out_p[0], out_p[2])  # the list's first entry is the full sill
    if count == 4:
        _vparams_entry_check(bad, 3, w[5])
        nu = geo_nu_code(w[5], who)
    return out_p^


def _vparams_entry_check(bad: Int, i: Int, word: Float64) raises:
    """Entry i of a str `variogram_parameters`: float() of a character it refuses, in Python's words
    (bindings/geostat_door.mojo:482-488 `_f32(value[i])`; the word holds the character's code point)."""
    if ((bad >> i) & 1) != 0:
        raise Error("ValueError: could not convert string to float: " + schema_repr_text(String(chr(Int(word)))))


def _krige_build(slot: _Slot, route: DeviceRoute, var pos: GeoArray, var z: GeoArray, n: Int) raises:
    """The rest of the door's `geo_krige_init` (bindings/geostat_door.mojo:563-653) after the coordinates (`pos`,
    n x d row-major) and the values (`z`) were admitted: the anisotropy, the experimental variogram and the model fit
    (one ExpFitRequest), the given variogram parameters, the drift (UniversalKriging's terms and specified drifts),
    the preparation of the drift rows and of simple kriging's z - mean; the state the executes read."""
    var est = slot[].est
    var who = _est_name(est)
    var d = slot[].d
    var vkind = slot[].vkind
    if slot[].kk == GEO_SIMPLE:
        geo_check_simple(vkind, who)
    var scaling = slot[].scaling
    var angle = slot[].angle
    var turned = len(slot[].turn) > 0  # (OrdinaryKriging3D's anisotropy, whose matrix lies behind the centre)
    var cxy = slot[].turn.copy() if turned else List[Float32](length=2, fill=Float32(0.0))
    var aniso = turned or geo_aniso(scaling, angle)
    if (slot[].geo_route & GEO_SPHERE) != 0:
        geo_check_geographic(scaling, angle, who)
    # the coordinates as given: the external drift is read at them (kept by UniversalKriging alone)
    var raw = GeoArray()
    if slot[].kk == GEO_UNIVERSAL:
        raw = _array_apart(route, pos)
    var none_fm = GeoArray(List[Float32](length=1, fill=Float32(0.0)))
    var no_spec = List[Float32]()
    if aniso:
        geo_krige_check_aniso(scaling, who)  # (1 where a matrix holds the scalings, checked when it was made)
        # the centre and the transform: a request on the route, before the variogram reads pos
        _prep(route, pos, n, d, True, False, cxy, scaling, angle, 0, False, no_spec, 0, none_fm, z, False,
              Float32(0.0))
    var nlags = slot[].nlags
    geo_krige_check_nlags(nlags, who)
    var nu = NU_THREE_HALVES
    var given = Int(slot[].vparams[0]) != GEO_VPARAMS_NONE
    var wmode = geo_krige_weight_mode(slot[].kweight)
    var lagbuf = List[Float32](length=nlags, fill=Float32(0.0))
    var svbuf = List[Float32](length=nlags, fill=Float32(0.0))
    var fitted = List[Float32](length=3, fill=Float32(0.0))
    var stat = List[Int64](length=4, fill=Int64(0))
    _run(route, ExpFitRequest(n, d, pos.at(), z.at(), nlags, vkind, nu, geo_krige_fits(given),
                              wmode, GEO_LOSS_SOFT_L1, Int(lagbuf.unsafe_ptr()), Int(svbuf.unsafe_ptr()),
                              Int(fitted.unsafe_ptr()), Int(stat.unsafe_ptr())).write(),
         slot[].geo_route & GEO_SPHERE)
    _ = len(lagbuf)  # written by the request above
    _ = len(svbuf)
    _ = len(fitted)
    var nl = Int(stat[3])
    var lags = geo_list_head(lagbuf, nl)
    var sv = geo_list_head(svbuf, nl)
    var theta: List[Float32]
    var n_iter = 0.0
    var converged = 0.0
    if given:
        theta = _krige_vparams(slot, who, nu)
    else:
        geo_fit_status_check(stat[0], who)
        n_iter = Float64(Int(stat[1]))
        converged = 1.0 if stat[2] != Int64(0) else 0.0
        theta = fitted.copy()
    geo_check_params(vkind, theta[0], theta[1], theta[2], who)
    var scalars: List[Float64] = [cxy[0].cast[DType.float64](), cxy[1].cast[DType.float64](), n_iter, converged,
                                  1.0 if given else 0.0, 0.0, 0.0, 0.0,
                                  cxy[2].cast[DType.float64]() if turned else 0.0]
    _krige_store(slot, route, pos^, z^, n, cxy^, aniso, nu, lags^, sv^, theta^, scalars^, raw^)
    _ = none_fm.count()  # read by the preparation above
    _ = len(no_spec)


def _krige_store(slot: _Slot, route: DeviceRoute, var pos: GeoArray, var z: GeoArray, n: Int,
                 var cxy: List[Float32], aniso: Bool, nu: Int, var lags: List[Float32], var sv: List[Float32],
                 var theta: List[Float32], var scalars: List[Float64], var raw: GeoArray) raises:
    """The end of the door's `geo_krige_init` (bindings/geostat_door.mojo:618-653), ONE body for a construction or a
    C fit (`_krige_build`) and for a RESTORE (`_import`, lane sfix-geo): `pos` the anisotropy-adjusted coordinates
    (n x d), `z` the data values as given; the drift (UniversalKriging's terms and specified drifts), the preparation
    of the drift rows and of simple kriging's z - mean, then the state every execute reads (the factor and the last
    outputs forgotten). Once per fit or restore; the specified-drift loop is over the drifts, never over rows."""
    var who = _est_name(slot[].est)
    var d = slot[].d
    var kind = slot[].kk
    var scaling = slot[].scaling
    var angle = slot[].angle
    # drift (universal kriging): the specified drifts once per 'specified' term, each checked as the door checks it
    var linear = slot[].linear
    var spec = List[Float32]()
    var n_spec = 0
    if kind == GEO_UNIVERSAL and slot[].specified > 0:
        # care-series (2026-12-06): every 'specified' term stacks the same drift rows, so the rows are admitted ONCE
        # (the same verdict and words as each term's admission, which re-scanned them per term) and the stacked words
        # are sized once (was a resize, so a reallocation, per drift row per term)
        geo_refuse_if(not slot[].spec_given, who, "drift term 'specified' needs specified_drift")
        var rows = slot[].spec_rows
        var cols = slot[].spec_cols
        for s in range(rows):  # driver-loop: over the specified drifts (their admission)
            _vec_check(1, cols, slot[].spec, s * cols, "specified_drift")
            geo_check_drift_values(cols, n, who)
        spec = List[Float32](length=slot[].specified * rows * n, fill=Float32(0.0))
        for _ in range(slot[].specified):  # driver-loop: over the 'specified' terms named
            for s in range(rows):  # driver-loop: over the specified drifts
                geo_spec_copy(spec, n_spec, slot[].spec, s * cols, n)
                n_spec += 1
    var m = geo_drift_m(kind, linear, n_spec, d) + _extra_drifts(slot)
    var fm = _array(route, pos.lies_there(), n, geo_drift_width(m))
    var offset = Float32(0.0)
    var uses_mean = geo_krige_uses_mean(kind)
    var zin = GeoArray()
    if uses_mean:
        offset = slot[].mean
        zin = _array_apart(route, z)  # the values as given (block + 4): the preparation below writes z - mean (once per fit)
    if geo_krige_needs_prep(m, kind):
        # the drift rows and simple kriging's z - mean: a request on the route (RUN_PREP)
        _prep(route, pos, n, d, False, False, cxy, scaling, angle, m, linear, spec, n_spec, fm, z, uses_mean, offset)
    _drift_extra(slot, route, pos, raw, n, m, fm, aniso, cxy, who)
    # 'linear' and 'power' have no Matern code: the word holds their constant c (geostat/items.mojo), once per state
    var code = nu if slot[].vkind < MODEL_LINEAR else geo_intrinsic_code(slot[].vkind, theta, lags)
    var stats: _KrigeStats
    if slot[].statistics:
        stats = _krige_statistics(slot, route, ModelWords(slot[].vkind, code, theta[0], theta[1], theta[2]), pos, z, n,
                                  who)
        for i in range(3):  # small-loop(Q1, Q2, cR)
            scalars[5 + i] = stats.q[i].cast[DType.float64]()
    else:
        stats = _KrigeStats()
    # every refusal, a singular system of the statistics included, is above: a refused fit keeps the previous one
    slot[].aniso = aniso
    slot[].cxy = cxy^
    slot[].raw = raw^
    slot[].n = n
    slot[].nu = code
    slot[].m = m
    slot[].n_spec = n_spec
    slot[].offset = offset
    slot[].pos = pos^
    slot[].z = z^
    slot[].zin = zin^
    slot[].fm = fm^
    slot[].lags = lags^
    slot[].sv = sv^
    slot[].theta = theta^
    slot[].scalars = scalars^
    slot[].has_factor = False
    slot[].lmat = GeoArray()
    slot[].gr = GeoArray()
    slot[].beta = GeoArray()
    slot[].la = GeoArray()
    slot[].zout = GeoArray()
    slot[].sout = GeoArray()
    slot[].out_rows = 0
    slot[].out_cols = 0
    slot[].out_rank = 1
    slot[].out_steps = 0
    if stats.m == m:
        _take_factor(slot, stats.factor)  # (a universal kriging with drift terms has a factor of its own)
    swap(slot[].stat_delta, stats.delta)
    swap(slot[].stat_sigma, stats.sigma)
    swap(slot[].stat_epsilon, stats.epsilon)
    slot[].fitted = True
    _ = len(spec)  # read by the preparation above


def _drift_arrays(slot: _Slot, words: _WP, arrays: List[List[Float32]], rows: List[Int], cols: List[Int],
                  given: List[Bool], who: String) raises:
    """UniversalKriging's point_drift and external_drift (with its axes), each read with its drift term, refused in
    PyKrige's words when the term's data are not given, and refused when they are given without the term (they would
    change nothing). A grid given with its axes exchanged is read transposed, as PyKrige reads it."""
    slot[].point_log = words[unsafe_offset=_K_POINT_LOG] != 0.0
    slot[].external = words[unsafe_offset=_K_EXTERNAL] != 0.0
    if slot[].point_log:
        geo_refuse_if(not given[_K_WELLS], who, "Must specify location(s) and strength(s) of point drift terms.")
        geo_check_wells(rows[_K_WELLS], cols[_K_WELLS], who)
        for i in range(len(arrays[_K_WELLS])):  # small-loop(three words a well)
            if arrays[_K_WELLS][i] - arrays[_K_WELLS][i] != Float32(0.0):
                raise Error("Input point_drift contains NaN or infinity")
        slot[].wells = arrays[_K_WELLS].copy()
    else:
        geo_refuse_if(given[_K_WELLS], who, "point_drift is read by the drift term 'point_log': name it in drift_terms")
    if not slot[].external:
        geo_refuse_if(given[_K_GRID] or given[_K_GRID_X] or given[_K_GRID_Y], who, "external_drift, external_drift_x and "
                      + "external_drift_y are read by the drift term 'external_Z': name it in drift_terms")
        return
    geo_refuse_if(not given[_K_GRID], who, "Must specify external Z drift terms.")
    geo_refuse_if(not given[_K_GRID_X] or not given[_K_GRID_Y], who, "Must specify coordinates of external Z drift terms.")
    for a in range(_K_GRID_X, _K_GRID_Y + 1):  # small-loop(the two axes: one-dimensional, not empty, finite, increasing)
        var axis = String("external_drift_x") if a == _K_GRID_X else String("external_drift_y")
        if rows[a] > 1:
            _not_1d(axis, rows[a], cols[a])
        if rows[a] * cols[a] <= 0:
            _vec_empty(axis)
        geo_check_axis(arrays[a], axis, who)
    var nx = cols[_K_GRID_X]
    var ny = cols[_K_GRID_Y]
    var direct = rows[_K_GRID] == ny and cols[_K_GRID] == nx
    geo_refuse_if(not direct and not (rows[_K_GRID] == nx and cols[_K_GRID] == ny), who,
                  "External drift dimensions do not match provided x- and y-coordinate dimensions.")
    _vec_finite(arrays[_K_GRID], 0, nx * ny, "external_drift")
    slot[].gx = arrays[_K_GRID_X].copy()
    slot[].gy = arrays[_K_GRID_Y].copy()
    var grid = arrays[_K_GRID].copy()
    if not direct:
        for iy in range(ny):  # native input marshaling: the grid's transpose, once per construction
            for ix in range(nx):
                grid[iy * nx + ix] = arrays[_K_GRID][ix * ny + iy]
    slot[].gz = grid^


def _krige_turn(words: _WP, who: String) raises -> List[Float32]:
    """OrdinaryKriging3D's anisotropy as the preparation reads it (geostat/items.mojo `aniso3_matrix`), once per construction;
    empty at the defaults, where the points stay as they are."""
    var scaling_y = geo_f32(words[unsafe_offset=_K_SCALING])
    var scaling_z = geo_f32(words[unsafe_offset=_K3_SCALING_Z])
    var angle_x = geo_f32(words[unsafe_offset=_K3_ANGLE_X])
    var angle_y = geo_f32(words[unsafe_offset=_K3_ANGLE_Y])
    var angle_z = geo_f32(words[unsafe_offset=_K_ANGLE])
    if (not geo_aniso(scaling_y, angle_z) and scaling_z == Float32(1.0) and angle_x == Float32(0.0)
            and angle_y == Float32(0.0)):
        return List[Float32]()
    geo_krige_check_aniso3(scaling_y, scaling_z, who)
    return aniso3_matrix(scaling_y, scaling_z, angle_x, angle_y, angle_z)


def _krige_new(slot: _Slot, route: DeviceRoute, words: _WP, count: Int) raises:
    """A kriging object's construction (PyKrige fits in the constructor): its settings, its arrays (the coordinates
    and values admitted in the door's `_coords` / `_vec` order, bindings/geostat_door.mojo:188-203, :558-562), then
    `_krige_build`."""
    if count < _K_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kriging member takes at least " + String(_K_WORDS) + " parameter words")
    var est = slot[].est
    var who = _est_name(est)
    slot[].kk = GEO_SIMPLE if est == GEO_EST_SIMPLE else (GEO_UNIVERSAL if est == GEO_EST_UNIVERSAL else GEO_ORDINARY)
    slot[].d = 3 if est == GEO_EST_ORDINARY3D else 2
    slot[].vkind = Int(words[unsafe_offset=_K_MODEL])
    slot[].nlags = Int(words[unsafe_offset=_K_NLAGS])
    slot[].kweight = words[unsafe_offset=_K_WEIGHT] != 0.0
    # OrdinaryKriging3D's anisotropy is a matrix of its own (`turn`); it has no mean and no drift terms
    slot[].scaling = geo_f32(words[unsafe_offset=_K_SCALING]) if est != GEO_EST_ORDINARY3D else Float32(1.0)
    slot[].angle = geo_f32(words[unsafe_offset=_K_ANGLE]) if est != GEO_EST_ORDINARY3D else Float32(0.0)
    slot[].turn = _krige_turn(words, who) if est == GEO_EST_ORDINARY3D else List[Float32]()
    slot[].exact = 1 if words[unsafe_offset=_K_EXACT] != 0.0 else 0
    if est != GEO_EST_ORDINARY3D:
        slot[].mean = geo_f32(words[unsafe_offset=_K_MEAN])
        slot[].linear = words[unsafe_offset=_K_LINEAR] != 0.0
        slot[].specified = Int(words[unsafe_offset=_K_SPECIFIED])
    var vp = List[Float64](length=GEO_VPARAMS_WORDS, fill=0.0)
    for i in range(GEO_VPARAMS_WORDS):  # small-loop(seven words)
        vp[i] = words[unsafe_offset=_K_VPARAMS + i]
    slot[].vparams = vp^
    # the arrays, in the schema's parameter order (module note)
    var tail = _K_WORDS
    var arrays = List[List[Float32]]()
    var rows = List[Int]()
    var cols = List[Int]()
    var given = List[Bool]()
    for a in range(_K_ALL_ARRAYS):  # driver-loop: over the nine array headers
        var h = _K_ARRAY + 3 * a if a < _K_ARRAYS else _K_DRIFT_ARRAY + 3 * (a - _K_ARRAYS)
        var g = words[unsafe_offset=h] != 0.0
        var r = Int(words[unsafe_offset=h + 1]) if g else 0
        var c = Int(words[unsafe_offset=h + 2]) if g else 0
        var take = List[Float32]()
        if g and r * c > 0:
            # lane LENT (core/member_lent.mojo): a LENT array (given word 2.0) is one address word, converted to this
            # member's float32 form ONCE here from the caller's memory; a packed one as before
            var slots = member_matrix_slots(words[unsafe_offset=h], r * c)
            if tail + slots > count:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kriging member's array words end before its headers say")
            take = member_matrix_take_f32(Int(words), words[unsafe_offset=h], tail, r * c)
            tail += slots
        arrays.append(take^)
        rows.append(r)
        cols.append(c)
        given.append(g)
    if tail != count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a kriging member takes " + String(tail) + " parameter words, got " + String(count))
    if given[_K_SPEC]:
        slot[].spec_given = True
        slot[].spec_rows = rows[_K_SPEC]
        slot[].spec_cols = cols[_K_SPEC]
        slot[].spec = arrays[_K_SPEC].copy()
    slot[].statistics = words[unsafe_offset=_K_STATISTICS] != 0.0
    slot[].geo_route = ((GEO_PSEUDO if words[unsafe_offset=_K_PSEUDO] != 0.0 else 0)
                        | (GEO_SPHERE if words[unsafe_offset=_K_GEOGRAPHIC] != 0.0 else 0))
    if slot[].geo_route != 0:
        slot[].geo_route |= GEO_GENERAL
    if est == GEO_EST_UNIVERSAL:
        _drift_arrays(slot, words, arrays, rows, cols, given, who)
    # the coordinates (x, y[, z]) and the values (z, or val for OrdinaryKriging3D), as the door's `_coords` and `_vec`
    var d = slot[].d
    var n = -1
    for f in range(d):  # driver-loop: over the coordinate axes
        var name = String("x") if f == 0 else (String("y") if f == 1 else String("z"))
        _vec_check(rows[f], cols[f], arrays[f], 0, name)
        n = geo_coords_length(n, rows[f] * cols[f], who)
    var pos = List[Float32](length=n * d, fill=Float32(0.0))  # (a constructor's arrays are host words: a host state)
    for f in range(d):  # driver-loop: over the coordinate axes (each array read once)
        geo_interleave_axis(pos, f, arrays[f], n, d)
    geo_krige_check_points(n, who)
    var vi = d  # the values: array 2 (z) in two dimensions, array 3 (val) in three
    var vname = String("z") if d == 2 else String("val")
    _vec_check(rows[vi], cols[vi], arrays[vi], 0, vname)
    geo_krige_check_values(rows[vi] * cols[vi], n, who)
    var z = arrays[vi].copy()  # its n words
    _krige_build(slot, route, GeoArray(pos^), GeoArray(z^), n)


def _krige_fit(slot: _Slot, call: _Call) raises:
    """THE C FORM of the construction on new data (module note): X n x d, its columns the coordinates (x, y[, z]),
    y the values; the constructor's settings and specified drifts; the same checks in the same order, then
    `_krige_build`."""
    var est = slot[].est
    var who = _est_name(est)
    var d = slot[].d
    ref x = call[].x
    ref y = call[].y
    if call[].fit_output != 0:
        raise Error("TypeError: " + who + " has no fit output (fit returns the estimator)")
    if call[].weights.given():
        raise Error("TypeError: " + who + ".fit takes no sample weights")
    if x.data >= 0 and not x.dense_host(MEMBER_F32):
        raise Error("TypeError: mojolearn core: " + who + ".fit reads X as a dense host float32 view")
    if x.cols != d:
        raise Error("ValueError: " + who + ": X holds the data coordinates, one column per axis (" + String(d)
                    + "), got " + String(x.cols) + " columns")
    var n = x.rows
    var route = call[].route
    var finite: Bool
    if x.data < 0:
        finite = member_handoff_finite(route, member_word_view(x.data, n, d))
    else:
        finite = host_all_finite_f32(_F32P(unsafe_from_address=x.data), n * d)
    if not finite:
        # the failure path only: the first axis with a non-finite word, as the door admits x, then y, then z
        var home = List[Float32]()
        var words = x.data
        if words < 0:
            home = member_handoff_home(route, member_word_view(x.data, n, d))
            words = Int(home.unsafe_ptr())
        var p = _F32P(unsafe_from_address=words)
        for f in range(d):  # driver-loop: over the coordinate axes (a refusal's words)
            for i in range(n):
                var v = p[unsafe_offset=i * d + f]
                if v != v or v - v != v - v:
                    var name = String("x") if f == 0 else (String("y") if f == 1 else String("z"))
                    raise Error("Input " + name + " contains NaN or infinity")
        _ = len(home)  # read through its address above
    geo_krige_check_points(n, who)
    var vname = String("z") if d == 2 else String("val")
    var made = List[MemberLeft]()
    var values = _column_at(route, y, vname, who + ".fit", made)
    geo_krige_check_values(y.rows * y.cols, n, who)
    if x.data >= 0 and values >= 0:
        _krige_build(slot, route, GeoArray(geo_words(x.data, n * d)), GeoArray(geo_words(values, n)), n)
        return
    # a fit from slots: the state keeps copies of its own there (one of the two given on the host is put beside the other)
    var pos: GeoArray
    var z: GeoArray
    if x.data < 0:
        pos = GeoArray(member_handoff_copy(route, member_word_view(x.data, n, d)))
    else:
        pos = GeoArray(member_handoff_input(route, x.data, n, d))
    if values < 0:
        z = GeoArray(member_handoff_copy(route, member_word_view(values, n, 1)))
    else:
        z = GeoArray(member_handoff_input(route, values, n, 1))
    _ = len(made)  # read by the copy above
    _krige_build(slot, route, pos^, z^, n)


def _system_inverse_there(slot: _Slot, route: DeviceRoute, table: EntryRef, model: ModelWords, who: String) raises -> GeoArray:
    """`_system_inverse` of a state in slots: the system and the identity made in slots, handed to the linalg family's pool
    by one copy each, solved or decomposed there, and the answer copied into a slot of the state's own."""
    var w = slot[].n + slot[].m
    var cells = w * w
    var a = _array(route, True, w, w)
    var x = _array(route, True, w, w)
    _run(route, SystemRequest(slot[].n, slot[].d, slot[].pos.at(), slot[].m, slot[].fm.at(), model.copy(), a.at(),
                              x.at()).write(), slot[].geo_route)
    var none = List[Int]()
    var floats = List[Float64]()
    var pseudo = (slot[].geo_route & GEO_PSEUDO) != 0
    var info = List[Float32](length=1, fill=Float32(0.0))
    var ids = List[Int]()
    try:
        ids.append(entry_ref_call(table, XD_DEV_ALLOC, none, [cells], floats))
        _ = entry_ref_call(table, XD_DEV_FROM_LENT, none, [member_kept_address(a.there), ids[0], cells], floats)
        ids.append(entry_ref_call(table, XD_DEV_ALLOC, none, [w if pseudo else cells], floats))
        ids.append(entry_ref_call(table, XD_DEV_ALLOC, none, [cells], floats))
        if pseudo:  # the eigenvalues, then the eigenvectors
            _ = entry_ref_call(table, XD_DEV_EIGH_TO, none, [ids[0], ids[1], ids[2], w, 0], floats)
            var vals = _array(route, True, 1, w)
            _ = entry_ref_call(table, XD_DEV_TO_LENT, none, [ids[1], member_kept_address(vals.there), w], floats)
            _ = entry_ref_call(table, XD_DEV_TO_LENT, none, [ids[2], member_kept_address(a.there), cells], floats)
            _run(route, PinvRequest(w, vals.at(), a.at(), x.at()).write())
            _ = vals.count()  # read by the request above
        else:
            var said: List[Int] = [Int(info.unsafe_ptr())]
            _ = entry_ref_call(table, XD_DEV_FROM_LENT, none, [member_kept_address(x.there), ids[1], cells], floats)
            _ = entry_ref_call(table, XD_DEV_LU_GESV, said, [ids[0], ids[1], ids[2], w, w], floats)
            _ = entry_ref_call(table, XD_DEV_TO_LENT, none, [ids[2], member_kept_address(x.there), cells], floats)
    finally:
        for i in range(len(ids)):  # small-loop(three pool arrays)
            _ = entry_ref_call(table, XD_DEV_FREE, none, [ids[i]], floats)
    _ = a.count()  # read through its address above
    geo_exec_check_system(info[0], who)
    return x^


def _system_inverse(slot: _Slot, route: DeviceRoute, model: ModelWords, who: String) raises -> GeoArray:
    """The inverse ((n + m) x (n + m)) of the bordered kriging matrix of an indefinite model or of the general route: the
    matrix and the identity (RUN_SYSTEM on the route), then the linalg family's LU solve of the one for the other on
    the same column; with pseudo_inv the pseudo-inverse, from the linalg family's eigendecomposition of the symmetric
    matrix (SciPy's pinvh; its pinv gives the same matrix). Once per fitted state, at its first global execute."""
    var w = slot[].n + slot[].m
    var pseudo = (slot[].geo_route & GEO_PSEUDO) != 0
    var table = EntryRef(seam_xd_table(), entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, XD_OPERATION_COUNT))
    if slot[].pos.lies_there():
        # (an image without the pool's eigendecomposition, XD_CAP_DEV_EIGH, takes the pseudo-inverse's host words below)
        if not pseudo or (entry_ref_call(table, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
                          & XD_CAP_DEV_EIGH) != 0:
            return _system_inverse_there(slot, route, table, model, who)
    var a = List[Float32](length=w * w, fill=Float32(0.0))
    var x = List[Float32](length=w * w, fill=Float32(0.0))
    var system = Int(a.unsafe_ptr())
    var inverse = Int(x.unsafe_ptr())
    _run(route, SystemRequest(slot[].n, slot[].d, slot[].pos.at(), slot[].m, slot[].fm.at(), model.copy(), system,
                              inverse).write(), slot[].geo_route)
    if pseudo:
        var held = List[Float32](length=w + w * w, fill=Float32(0.0))  # the eigenvalues, then the eigenvectors
        var vals = Int(held.unsafe_ptr())
        var vecs = vals + 4 * w
        var eig: List[Int] = [system, vals, vecs]
        var shape: List[Int] = [w, 0]
        _ = entry_ref_call(table, XD_EIGH, eig, shape, List[Float64]())
        _ = len(a)  # read through its address by the decomposition above
        _run(route, PinvRequest(w, vals, vecs, inverse).write())
        _ = len(held)
        return GeoArray(x^)
    var info = List[Float32](length=1, fill=Float32(0.0))
    var addresses: List[Int] = [system, inverse, Int(info.unsafe_ptr())]
    var sizes: List[Int] = [w, w]
    _ = entry_ref_call(table, XD_LU_GESV, addresses, sizes, List[Float64]())
    _ = len(a)  # read through its address by the solve above
    geo_exec_check_system(info[0], who)
    return GeoArray(x^)


def _masked_there(route: DeviceRoute, mut a: GeoArray, nt: Int, places: List[Int64]) raises:
    """`a`, the answers of a masked grid's nt kept cells in a slot of nt + 1 words, as the whole grid's: NaN put in the last
    word, then one gather by `places`, a cell's number among the kept ones, or nt where the mask leaves it out. Once an
    execute and answer; one word and the cells' numbers go up, no answer comes home."""
    var one: List[Float32] = [nan[DType.float32]()]
    var left_out = MemberLeft(member_handoff_input(route, Int(one.unsafe_ptr()), 1, 1))
    member_handoff_columns(route, left_out.slot.view(), member_identity_columns(1), a.there[0][].slot.view(), nt, 1.0)
    _ = left_out.slot.given()  # read by the copy above
    _ = len(one)  # read through its address by the upload
    var column = MemberHandoff()  # (the slot as nt + 1 rows of one word, named and not owned)
    column.store = a.there[0][].slot.store
    column.slot = a.there[0][].slot.slot
    column.rows = nt + 1
    column.cols = 1
    var grid = member_handoff_rows(column, places)
    grid.rows = 1
    grid.cols = len(places)
    a = GeoArray(grid^)  # (the kept cells' slot is freed here, after the gather that read it)


def _krige_execute(slot: _Slot, call: _Call) raises:
    """`execute(style, xpoints, ypoints[, zpoints], mask=None, backend='vectorized', n_closest_points=None |
    specified_drift_arrays=None)`: the door's `geo_krige_exec` (bindings/geostat_door.mojo:659-787) from the
    admitted axes on; the outputs kept in the state for the RESULT (module note)."""
    var est = slot[].est
    var name = _est_name(est)
    var who = name + ".execute"
    if not slot[].fitted:
        # care-series (Part 2 of sfix-geo's restore): a kriging state is fitted from its construction on, and unfitted
        # only between the first block of a RESTORE and its DONE; there `n` and `pos` may already be the restored
        # ones while the kept factor (n_old x n_old) is the replaced fit's, so an execute would read past it
        raise Error("NotFittedError: this " + name + " state is being restored: finish the import (MEMBER_IMPORT_DONE) "
                    + "before execute")
    var option_words = _E_WORDS_UNIVERSAL if est == GEO_EST_UNIVERSAL else _E_WORDS
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or not call[].params or call[].param_count < option_words:
        raise Error("TypeError: mojolearn core C API: " + name + ".execute takes its style and points as keywords "
                    + "(mojolearn_member_call_named)")
    var words = _WP(unsafe_from_address=call[].params)
    var count = call[].param_count
    var d = slot[].d
    var masked = Int(words[unsafe_offset=_E_STYLE]) == _E_STYLE_MASKED
    var grid = words[unsafe_offset=_E_STYLE] != 0.0
    # the mask: its three words end the option words, its cells (float64) and then its extents end the call's
    var mw = option_words - _E_MASK_WORDS
    var mask_given = words[unsafe_offset=mw] != 0.0
    var mask_count = Int(words[unsafe_offset=mw + 1]) if mask_given else 0
    var mask_rank = Int(words[unsafe_offset=mw + 2]) if mask_given else 0
    if masked and not mask_given:
        raise Error("OSError: " + who + ": Must specify boolean masking array when style is 'masked'.")
    geo_refuse_if(mask_given and not masked, who, "mask is read with style 'masked' only")
    # the arrays at the end of the words, in the method's parameter order (module note)
    var total = 0
    for a in range(_E_ARRAYS):  # small-loop(four array headers)
        var h = 3 * a
        if words[unsafe_offset=h] != 0.0:
            total += member_words_f32_slots(Int(words[unsafe_offset=h + 1]) * Int(words[unsafe_offset=h + 2]))
    var tail = count - total - mask_count - mask_rank
    if tail != option_words or mask_count < 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + who + " takes " + String(option_words) + " option words before its arrays, got "
                    + String(tail))
    var arrays = List[List[Float32]]()
    var rows = List[Int]()
    var cols = List[Int]()
    var given = List[Bool]()
    for a in range(_E_ARRAYS):  # driver-loop: over the four array headers
        var h = 3 * a
        var g = words[unsafe_offset=h] != 0.0
        var r = Int(words[unsafe_offset=h + 1]) if g else 0
        var c = Int(words[unsafe_offset=h + 2]) if g else 0
        var take = List[Float32]()
        if g and r * c > 0:
            take = member_words_take_f32(call[].params, tail, r * c)
            tail += member_words_f32_slots(r * c)
        arrays.append(take^)
        rows.append(r)
        cols.append(c)
        given.append(g)
    # the targets: each axis admitted as the door's `_vec` (finite, one-dimensional), then their count
    var lens = List[Int]()
    for f in range(d):  # driver-loop: over the coordinate axes
        var axis = String("xpoints") if f == 0 else (String("ypoints") if f == 1 else String("zpoints"))
        _vec_check(rows[f], cols[f], arrays[f], 0, axis)
        lens.append(rows[f] * cols[f])
    var nt = geo_exec_targets(lens, d, grid, who)
    var rank = geo_exec_rank(d, grid)
    var tg = geo_target_rows(arrays, lens, d, nt, grid)  # the target rows (grid: x fastest)
    # style 'masked': only the cells the mask keeps are kriged; `cells` lists them in order
    var grid_cells = nt
    var cells = List[Int]()
    if masked:
        var shape = List[Int]()
        for a in range(mask_rank):  # small-loop(the mask's axes)
            shape.append(Int(words[unsafe_offset=count - mask_rank + a]))
        var left_out = geo_mask_cells(Span(unsafe_ptr=words.unsafe_offset(tail), length=mask_count), shape, lens, who)
        for t in range(nt):  # native input marshaling: the kept cells' rows closed up, in place
            if not left_out[t]:
                var row = len(cells)
                for f in range(d):
                    tg[row * d + f] = tg[t * d + f]
                cells.append(t)
        nt = max(len(cells), 1)  # (a mask that keeps nothing: the first cell is kriged and written nowhere)
    var cxy = slot[].cxy.copy() if slot[].aniso else List[Float32](length=2, fill=Float32(0.0))
    # the targets' specified drifts (UniversalKriging): one row of nt values per specified drift
    var m = slot[].m
    var n_spec = slot[].n_spec
    var spec = List[Float32]()
    if n_spec > 0:
        geo_exec_check_spec_count(rows[_E_SPEC] if given[_E_SPEC] else -1, n_spec, who)
        spec = List[Float32](length=n_spec * nt, fill=Float32(0.0))
        for s in range(n_spec):  # driver-loop: over the specified drifts
            _vec_finite(arrays[_E_SPEC], s * cols[_E_SPEC], cols[_E_SPEC], "specified_drift_arrays")
            geo_exec_check_spec_size(cols[_E_SPEC], grid_cells, who)
            if masked:
                for r in range(len(cells)):  # native input marshaling: the kept cells' drift values
                    spec[s * nt + r] = arrays[_E_SPEC][s * grid_cells + cells[r]]
            else:
                geo_spec_copy(spec, s, arrays[_E_SPEC], s * cols[_E_SPEC], nt)
    var route = call[].route
    var f0 = GeoArray(List[Float32](length=nt * geo_drift_width(m), fill=Float32(0.0)))
    # the targets before the anisotropy transform, which the external drift is read at
    var raw = GeoArray()
    if slot[].external:
        raw = GeoArray(tg.copy())
    var targets = GeoArray(tg^)  # (keywords of the call: host words)
    if geo_exec_needs_prep(slot[].aniso, m):
        var none_z = GeoArray(List[Float32](length=1, fill=Float32(0.0)))
        _prep(route, targets, nt, d, slot[].aniso, True, cxy, slot[].scaling, slot[].angle, m, slot[].linear, spec, n_spec,
              f0, none_z, False, Float32(0.0))
        _ = none_z.count()
    _drift_extra(slot, route, targets, raw, nt, m, f0, slot[].aniso, slot[].cxy, who)
    # the answers of a state in slots are slots (a masked grid's with room for `_masked_there`'s one word more)
    var there = slot[].pos.lies_there()
    var zvals = _array(route, there, 1, nt + (1 if masked and there else 0))
    var sig = _array(route, there, 1, nt + (1 if masked and there else 0))
    var model = ModelWords(slot[].vkind, slot[].nu, slot[].theta[0], slot[].theta[1], slot[].theta[2])
    var n = slot[].n
    if est != GEO_EST_UNIVERSAL and words[unsafe_offset=_E_CLOSEST_GIVEN] != 0.0:
        var k = Int(words[unsafe_offset=_E_CLOSEST])
        geo_exec_check_closest(k, m, n, who)
        var status = List[Int32](length=nt, fill=Int32(0))
        # PyKrige's moving window solves each target's own system and never takes the pseudo-inverse
        var window = slot[].geo_route & (GEO_GENERAL | GEO_SPHERE) if (slot[].geo_route & GEO_SPHERE) != 0 else 0
        _run(route, LocalRequest(n, d, slot[].pos.at(), m, slot[].fm.at(), slot[].z.at(), model.copy(), slot[].exact,
                                 slot[].offset, k, nt, targets.at(), f0.at(), zvals.at(), sig.at(),
                                 Int(status.unsafe_ptr())).write(), window)
        geo_exec_check_local_status(status, nt, who, window != 0 or slot[].vkind == MODEL_HOLE_EFFECT)
    else:
        # global kriging, from what is computed once per fitted state and kept: the inverse of the bordered system, or the
        # factor of the data covariance with the drift's
        var general = slot[].vkind == MODEL_HOLE_EFFECT or slot[].geo_route != 0
        if not slot[].has_factor:
            if general:
                slot[].lmat = _system_inverse(slot, route, model, who)
                slot[].has_factor = True
            else:
                var factor = _KrigeFactor()
                _krige_factor(factor, route, model, d, m, slot[].pos, slot[].z, slot[].fm, n, who)
                _take_factor(slot, factor)
        var beta = 0  # (the bordered system reads no drift coefficients)
        var la = 0
        var values = slot[].z.at()
        if not general:
            beta = slot[].beta.at()
            la = slot[].la.at()
            values = slot[].gr.at()
        _run(route, PredictRequest(n, d, slot[].pos.at(), m, slot[].lmat.at(), values, beta, la, model.copy(),
                                   slot[].exact, slot[].offset, nt, targets.at(), f0.at(), zvals.at(), sig.at()).write(),
             slot[].geo_route)
    _ = targets.count()  # read by the requests above
    _ = f0.count()
    _ = len(spec)
    _ = len(cxy)
    # the result's shape, the door's (bindings/geostat_door.mojo:697-706: geo_exec_rank, geo_exec_dim): one row of
    # points (rank 1), PyKrige's (ny, nx) grid (rank 2), (nz, ny, nx) for a three-dimensional grid (rank 3: rows nz,
    # each row ny steps of nx, the export's `steps`)
    if masked and there:
        # the whole grid again, laid out on the device: which kept cell each cell of the grid is, by its number
        var places = List[Int64](length=grid_cells, fill=Int64(nt))
        for r in range(len(cells)):  # native input marshaling: one row number a kept cell
            places[cells[r]] = Int64(r)
        _masked_there(route, zvals, nt, places)
        _masked_there(route, sig, nt, places)
        nt = grid_cells
    elif masked:
        # the whole grid again: NaN in the cells left out (PyKrige's masked cells)
        var z_all = List[Float32](length=grid_cells, fill=nan[DType.float32]())
        var s_all = List[Float32](length=grid_cells, fill=nan[DType.float32]())
        for r in range(len(cells)):  # native result publication: one word a kept cell
            z_all[cells[r]] = zvals.home[r]
            s_all[cells[r]] = sig.home[r]
        zvals = GeoArray(z_all^)
        sig = GeoArray(s_all^)
        nt = grid_cells
    var out_rows = 1
    var out_cols = nt
    var out_steps = 0
    if rank == 2:
        out_rows = geo_exec_dim(lens, rank, grid, nt, 0)
        out_cols = geo_exec_dim(lens, rank, grid, nt, 1)
    elif rank == 3:
        out_rows = geo_exec_dim(lens, rank, grid, nt, 0)
        out_steps = geo_exec_dim(lens, rank, grid, nt, 1)
        out_cols = nt // out_rows
    slot[].zout = zvals^
    slot[].sout = sig^
    slot[].out_rows = out_rows
    slot[].out_cols = out_cols
    slot[].out_rank = rank
    slot[].out_steps = out_steps


# ================================================================ blocks, sizes, capabilities


def _block_of_index(est: Int, index: Int) raises -> Int:
    """The saved blocks in index order (MEMBER_BLOCK_BY_INDEX): VariogramModel the parameters and the scalars; a
    kriging object the parameters, the lags, the semivariances, the scalars, the adjusted data coordinates and the
    data values (an execute's outputs are not saved)."""
    if est == GEO_EST_VARIOGRAM:
        if index == 0:
            return GEO_BLOCK_PARAMS
        if index == 1:
            return MEMBER_BLOCK_SCALARS
    else:
        if index == 0:
            return GEO_BLOCK_PARAMS
        if index == 1:
            return GEO_BLOCK_LAGS
        if index == 2:
            return GEO_BLOCK_SEMIVARIANCE
        if index == 3:
            return MEMBER_BLOCK_SCALARS
        if index == 4:
            return GEO_BLOCK_POS
        if index == 5:
            return GEO_BLOCK_DATA
        if index == 6 and est == GEO_EST_UNIVERSAL:
            return GEO_BLOCK_RAW
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _est_name(est) + " member has no block of index " + String(index))


def _f32_view(values: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols, MEMBER_F32)


def _show(call: _Call, mut a: GeoArray, rows: Int, cols: Int) raises:
    """An array of the state as the export asks it (core/member_kept.mojo `member_kept_shown`), or its host words."""
    if a.lies_there():
        var kept = a.there.copy()
        member_kept_shown(call, kept, rows, cols, a.home)
    else:
        call[].dst = _f32_view(a.home, rows, cols)


def _export(slot: _Slot, call: _Call) raises:
    """A VIEW of a block the state owns (valid until its next fit, execute or free). An unfitted VariogramModel is
    refused in Python's words for its first fitted attribute of the block."""
    var est = slot[].est
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        call[].block = _block_of_index(est, call[].block)
        call[].out_cols = 2 if est == GEO_EST_VARIOGRAM else (7 if est == GEO_EST_UNIVERSAL else 6)
    var block = call[].block
    if not slot[].fitted:
        var attr = String("variogram_model_parameters_") if block == GEO_BLOCK_PARAMS else String("psill_")
        raise Error("AttributeError: '" + _est_name(est) + "' object has no attribute '" + attr + "'")
    if block == GEO_BLOCK_PARAMS:
        call[].dst = _f32_view(slot[].theta, 1, 3)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_LAGS:
        call[].dst = _f32_view(slot[].lags, 1, len(slot[].lags))
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_SEMIVARIANCE:
        call[].dst = _f32_view(slot[].sv, 1, len(slot[].sv))
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_POS:
        # the anisotropy-adjusted data coordinates, n x d (the schema's X_ADJUSTED / Y_ADJUSTED / Z_ADJUSTED columns)
        _show(call, slot[].pos, slot[].n, slot[].d)
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_DATA:
        # the data values as given (SimpleKriging keeps them apart from its z - mean)
        if slot[].kk == GEO_SIMPLE:
            _show(call, slot[].zin, 1, slot[].n)
        else:
            _show(call, slot[].z, 1, slot[].n)
    elif est == GEO_EST_UNIVERSAL and block == GEO_BLOCK_RAW:
        _show(call, slot[].raw, slot[].n, slot[].d)
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_DELTA:
        _show(call, slot[].stat_delta, 1, slot[].stat_delta.count())
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_SIGMA:
        _show(call, slot[].stat_sigma, 1, slot[].stat_sigma.count())
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_EPSILON:
        _show(call, slot[].stat_epsilon, 1, slot[].stat_epsilon.count())
    elif est != GEO_EST_VARIOGRAM and (block == GEO_BLOCK_VALUES or block == GEO_BLOCK_VARIANCE):
        if slot[].out_rows * slot[].out_cols <= 0:
            raise Error("ValueError: mojolearn core: " + _est_name(est) + " has no execute output yet: call execute "
                        + "first")
        if block == GEO_BLOCK_VALUES:
            _show(call, slot[].zout, slot[].out_rows, slot[].out_cols)
        else:
            _show(call, slot[].sout, slot[].out_rows, slot[].out_cols)
        # Python's rank of the outputs (module note), said in the view's STEPS word, the ONE form of a member-chosen
        # RESULT rank (lane W2-CORE: core/member_result.mojo `member_result_array` rank -2, audit-p3-n-mixbayes R1-I;
        # audit-p3-n-geo S-B's out_cols form is not used): a rank-3 grid's middle extent (rows nz x steps ny x nx),
        # 0 a matrix, -1 a vector, -2 a scalar
        var rank = slot[].out_rank
        call[].dst.steps = slot[].out_steps if rank == 3 else (0 if rank == 2 else (-1 if rank == 1 else -2))
        call[].out_cols = slot[].out_rank
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _est_name(est) + " member has no block " + String(block))


def _import_f32(x: MemberMatrix, who: String, what: String) raises -> List[Float32]:
    """A float32 block's words, copied in (an empty block is an empty list)."""
    var count = x.rows * x.cols
    if count <= 0:
        return List[Float32]()
    if not x.dense_host(MEMBER_F32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + who + " " + what + " block is a dense host float32 matrix")
    return geo_words(x.data, count)


def _import(slot: _Slot, call: _Call) raises:
    """RESTORE (lane sfix-geo): copy one saved block in (the blocks `_export` hands out, `_block_of_index`);
    MEMBER_IMPORT_DONE completes the state. VariogramModel: the parameters and the scalars, nothing derived. A kriging
    object: the parameters, lags, semivariances, scalars, adjusted coordinates and data values; at DONE the state every
    execute reads is rebuilt from them by `_krige_store`, the construction's own body (the drift rows and simple
    kriging's z - mean on the route; the anisotropy and nu are the constructor's settings, the centre the scalars'
    XCENTER / YCENTER). A state made by NEW is already fitted (PyKrige fits in the constructor): the first block
    replaces that fit, so the state is unfitted until DONE. Once per block; no loop over rows here."""
    var est = slot[].est
    var who = _est_name(est)
    var block = call[].block
    var done = (call[].flags & MEMBER_IMPORT_DONE) != 0
    ref x = call[].x
    var count = x.rows * x.cols
    if block == GEO_BLOCK_PARAMS:
        if count != 3 or not x.dense_host(MEMBER_F32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + who + " parameters block is three host float32 words (psill, range, "
                        + "nugget)")
        slot[].fitted = False
        slot[].theta = geo_words(x.data, 3)
    elif block == MEMBER_BLOCK_SCALARS:
        var want = _VM_SCALARS if est == GEO_EST_VARIOGRAM else _K_SCALARS
        if count != want or not x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + who + " scalars block is " + String(want) + " host float64 words")
        slot[].fitted = False
        var source = _WP(unsafe_from_address=x.data)
        var scalars = List[Float64](length=want, fill=0.0)
        for i in range(want):  # small-loop(six or eight scalar words)
            scalars[i] = source[unsafe_offset=i]
        slot[].scalars = scalars^
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_LAGS:
        slot[].fitted = False
        slot[].lags = _import_f32(x, who, "lags")
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_SEMIVARIANCE:
        slot[].fitted = False
        slot[].sv = _import_f32(x, who, "semivariance")
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_POS:
        if x.cols != slot[].d:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + who + " coordinates block has " + String(slot[].d) + " columns, got "
                        + String(x.cols))
        slot[].fitted = False
        slot[].pos = GeoArray(_import_f32(x, who, "coordinates"))
        slot[].n = x.rows
    elif est == GEO_EST_UNIVERSAL and block == GEO_BLOCK_RAW:
        slot[].fitted = False
        slot[].raw = GeoArray(_import_f32(x, who, "coordinates as given"))
    elif est != GEO_EST_VARIOGRAM and block == GEO_BLOCK_DATA:
        slot[].fitted = False
        # held in `zin` until DONE (the values as given; `_krige_store` makes z, minus the mean for SimpleKriging)
        slot[].zin = GeoArray(_import_f32(x, who, "data values"))
    elif block != 0 or not done:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + who + " member has no fitted block " + String(block))
    if not done:
        return
    if est == GEO_EST_VARIOGRAM:
        if len(slot[].theta) != 3 or len(slot[].scalars) != _VM_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted VariogramModel state needs its parameters and scalars blocks")
        slot[].fitted = True
        return
    var n = slot[].n
    var d = slot[].d
    if (n <= 0 or slot[].pos.count() != n * d or slot[].zin.count() != n or len(slot[].theta) != 3
            or len(slot[].scalars) != _K_SCALARS or (est == GEO_EST_UNIVERSAL and slot[].raw.count() != n * d)
            or slot[].pos.lies_there() != slot[].zin.lies_there()):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + who + " state needs its parameters, lags, semivariance, scalars, "
                    + "coordinates and data blocks (" + String(n) + " points)")
    geo_check_params(slot[].vkind, slot[].theta[0], slot[].theta[1], slot[].theta[2], who)
    var turned = len(slot[].turn) > 0
    var cxy = slot[].turn.copy() if turned else List[Float32](length=2, fill=Float32(0.0))
    cxy[0] = slot[].scalars[0].cast[DType.float32]()  # exported as the float64 of the float32 centre: exact
    cxy[1] = slot[].scalars[1].cast[DType.float32]()
    if turned:
        cxy[2] = slot[].scalars[_K_SCALARS - 1].cast[DType.float32]()
    var pos = GeoArray()
    var z = GeoArray()
    var lags = List[Float32]()
    var sv = List[Float32]()
    var theta = List[Float32]()
    var scalars = List[Float64]()
    swap(pos, slot[].pos)  # owned fields leave the slot by swap (AGENTS.md part 6)
    swap(z, slot[].zin)
    swap(lags, slot[].lags)
    swap(sv, slot[].sv)
    swap(theta, slot[].theta)
    swap(scalars, slot[].scalars)
    var raw = GeoArray()
    swap(raw, slot[].raw)
    _krige_store(slot, call[].route, pos^, z^, n, cxy^, turned or geo_aniso(slot[].scaling, slot[].angle), slot[].nu, lags^,
                 sv^, theta^, scalars^, raw^)


def _capabilities(call: _Call) raises -> Int:
    var variogram = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                     | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_TEST_ROWS)
    var kriging = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_TEST_ROWS
    if member_handoff_route(call[].route):
        # both read X and y where they lie, a variogram its weights too; variogram(h) and covariance(h) leave their values
        # there; a kriging keeps its points, values and factor in slots of its own, which execute reads there
        kriging |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT
        variogram |= (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_W_FIT | MEMBER_DEVICE_X_PREDICT
                      | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_DST_TRANSFORM)
    if call[].state == 0:
        return variogram | kriging
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    return variogram if slot[].est == GEO_EST_VARIOGRAM else kriging


def _geostat_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_RESULT_THERE
        return _capabilities(call)
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a geostat member takes its parameter words (word 0: the estimator kind)")
        var words = _WP(unsafe_from_address=call[].params)
        var est = Int(words[unsafe_offset=0])
        if est < GEO_EST_VARIOGRAM or est > GEO_EST_ORDINARY3D:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a geostat member's kind is 0 .. 4, got " + String(est))
        var handle = _mint()
        var slot = _Slot(unsafe_from_address=_STORE.lookup(handle))
        slot[].est = est
        try:
            if est == GEO_EST_VARIOGRAM:
                _vm_new(slot, words, call[].param_count)
            else:
                _krige_new(slot, call[].route, words, call[].param_count)
        except error:
            _ = _STORE.release(handle)  # a refused construction leaves no state
            raise error^
        call[].state = handle
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # variogram / covariance: the shape of h; execute's outputs are a RESULT (sized by the call)
        call[].out_cols = call[].x.cols if call[].x.cols > 0 else 1
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var est = slot[].est
    if operation == MEMBER_OP_FIT:
        if est == GEO_EST_VARIOGRAM:
            _model_fit(slot, call)
        else:
            _krige_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        if est == GEO_EST_VARIOGRAM:
            _model_eval(slot, call, 0)
        else:
            _krige_execute(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and est == GEO_EST_VARIOGRAM:
        _model_eval(slot, call, 1)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_est_name(est), operation)
    return 0


def geostat_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the GEOSTAT family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        # (the member tests an X in a slot itself, in its own words: MEMBER_CAN_TEST_ROWS)
        var handed = MemberHanded(call, operation, "geostat", True, True, True)
        var word = 0
        try:
            # (a slot dst is a variogram's values; an export's home word asks for a kept slot and names none)
            if operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_TRANSFORM:
                var left = MemberHandedDst(call, operation, "geostat", True)
                try:
                    left.open_slot(call)  # (nothing for a transform's, which is open)
                    word = _geostat_member(operation, address)
                finally:
                    left.close(call)
            else:
                word = _geostat_member(operation, address)
        finally:
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock, the geostat entries are API tables published once, no other state is reached. So its C
            # calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
