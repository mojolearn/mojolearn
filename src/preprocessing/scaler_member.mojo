# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""StandardScaler and MinMaxScaler as MEMBERS (core/member_abi.mojo).

One entry, `scaler_member_v2`, named by the route rows of
glm/member_route_rows_own.mojo. It runs the
family's existing typed RUN, preprocessing/scaler_core.mojo (`scaler_standard_fit_core`,
`scaler_minmax_fit_core`, `scaler_transform_rows`, `scaler_transform_core`),
through `ScalerTableCalls` built from the `DeviceRoute` it is handed: `entry`
the scaler kernel entry, `second` the x_prep
transport entry (the programs), `flags` bit SCALER_ROUTE_DIRECT: the direct
kernels are used. No score (neither class has one). MEMBER_OP_PARTIAL_FIT
(lane pyout-w4-L6): MinMaxScaler and (wave 4c) StandardScaler, the public
doors' partial_fit moved here (`_partial_fit`); the stats block is updated in
place. StandardScaler's merge reads the caller's n_samples_seen_ when it
sets MEMBER_SEEN_GIVEN (its door read the field per partial_fit).

MEMBER_OP_NEW parameters (Float64 words, 6):
  [0] kind: 0 StandardScaler, 1 MinMaxScaler
  [1] StandardScaler with_mean / MinMaxScaler clip (0 / 1)
  [2] StandardScaler with_std (0 / 1)
  [3] MinMaxScaler feature_range lower, [4] upper (Float32 values, lower < upper)
  [5] numeric mode: 1 identical, 0 fast (what PACK writes as numeric_mode_)

Views: X dense row-major host float32 (NaN allowed, as the estimators allow
it: the core fills and restores it); StandardScaler fit reads
`call.weights` (dense host float32, one per row; MEMBER_CAN_SAMPLE_WEIGHT for
kind 0 only: a MinMaxScaler member refuses a given weight). No y, no column
index, no device-home view. THE DEVICE HAND-OFF (lane w29-device-io; core/member_abi.mojo, answered with
MEMBER_DEVICE_X_FIT | _X_TRANSFORM | _DST_TRANSFORM on the direct slot route below): X may be a hand-off slot (read where it
lies, `_rows_for`; a partial_fit's too, under the fit's bit), a StandardScaler's sample weights another
(MEMBER_DEVICE_W_FIT) and transform's dst a hand-off slot (written by the direct
slot kernels, preprocessing/estimator.mojo `fold_x_emit`, and after a NaN X by the per-column restore,
`scaler_transform_slot_restore_there`): neither crosses to the host. ROW INDEX and SCOPE (lane vdf-scope-neural2;
answered only on a route holding the GPU image's preprocessing member store,
`SCALER_ROUTE_STORE`, x_prep/prep_member_store.mojo): `call.row_index`
names rows of the WHOLE X (and of the whole sample weights); with the
caller's scope and pin the whole X stays resident in the scope's
"preprocessing" cache, the fold is taken on the device and the direct fit
and transform read it in place (core/scaler_native_api.mojo
SCALER_OP_FIT_SLOT / SCALER_OP_TRANSFORM_SLOT); a NaN X, sample weights or a
fitted state with an all-NaN column run the cores' x_prep programs over an
x_prep copy of the slot (lane vdf-scope-neural6, core/scaler_slot_runs.mojo:
one device-to-device copy, the runner's slot range), and a NaN-filled block
goes back to the member store for the direct slot kernels the same way (lane
vdf-tail-a: the runner's slot outputs, never the host); a route without a pin
reads the fold's rows on the host (gathered in host row tasks), as the
host-input route. `call.fit_output = MEMBER_OP_TRANSFORM`
writes the training rows' transform to `dst` (rows x features) in the same
call: on a direct route with no weights, the door's ONE combined kernel call
(SCALER_OP_STANDARD_FIT_TRANSFORM / SCALER_OP_MINMAX_FIT_TRANSFORM: one upload
of X); otherwise (NaN in X, weights, the host column) fit then transform, as
the doors do.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
  StandardScaler: 0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, seen kind
  (core/scaler_core.mojo SCALER_SEEN_*), seen scalar, the fit's with_mean,
  the fit's with_std] (five words exported; an import takes five, or the
  first three of a state saved before the flags, which then takes the
  state's own); 1 `SCALER_BLOCK_STATS`
  (MEMBER_BLOCK_FAMILY) float32 3 x features (mean_, var_, scale_); 2
  `SCALER_BLOCK_SEEN` float32 1 x features (the per-feature seen counts or
  weights; 1 x 0 for a scalar seen kind); 3 `SCALER_BLOCK_COUNTS` int64 1 x
  features, the exact per-feature counts of seen kind SCALER_SEEN_INT_ROW
  (1 x 0 for any other kind; lane pyout-w4c-L6: the door kept them as an int64
  row, which a merge adds exactly; an import of that kind needs it, or the
  float32 SEEN row it is narrowed from).
  MinMaxScaler: 0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_,
  n_samples_seen_]; 1 `SCALER_BLOCK_STATS` float32 5 x features (data_min_,
  data_max_, data_range_, scale_, min_).
An import needs every block of its kind.

The derived transform rows (7 * features + 5 words, `scaler_transform_rows`)
are built once per fitted state, at its first transform, and kept in the
slot. THE FIRST-TRANSFORM RACE (wave 7 round 3, lane R3-PREP; obligation 3 of
bindings/member_held_view_door.mojo THE SAFETY RULES): two first transforms
on one held state (two threads, the GIL released) both build the rows; the
store's lock decides which List the slot keeps (`_rows_keep`), the loser's
is freed outside the lock, and `rows_ready` is published with release order
after the rows, so a transform that finds the rows reads them with one
acquire load and takes no lock. The fitted state is OWNED here, in a process-wide store of fixed chunks
(the linear member's store): a slot never moves once minted, the lock covers
only mint, free and the handle lookup. Serial by nature here: the store's
bookkeeping; the kernels are the family's.
"""
from core.abi.abi_reads import MEMBER_READS_INVERSE
from std.sys.info import size_of
from std.memory import unsafe_memcpy, bitcast
from preprocessing.scaler_core import (
    ScalerTableCalls, ScalerStandardFit, ScalerTransformSpec, scaler_standard_fit_core, scaler_minmax_fit_core,
    scaler_minmax_keep_extrema, scaler_transform_rows, scaler_transform_core, SCALER_SEEN_INT,
    SCALER_SEEN_FLOAT, SCALER_SEEN_INT_ROW, SCALER_SEEN_FLOAT_ROW,
    scaler_transform_slot_restore, scaler_transform_slot_restore_there, scaler_minmax_fill_slot, scaler_minmax_fill_colnan, scaler_nan_fill_slot,
    scaler_minmax_partial_fit_run,
)
from preprocessing.scaler_slot_runs import (
    scaler_one_queue, scaler_slot_to_xprep, scaler_xprep_drop, scaler_xprep_free, scaler_xprep_create, scaler_xprep_to_prep,
    scaler_prep_drop,
)
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_OUTPUTS,
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_PARTIAL_FIT,
    MEMBER_CAN_PARTIAL_FIT, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_IGNORES_Y, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.abi.abi_partial import MEMBER_SEEN_GIVEN
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from std.atomic import Atomic, Ordering
from core.entry_table import entry_ref_call
from preprocessing.scaler_core import scaler_transform_rows_valid
from preprocessing.scaler_fit_impl import scaler_check_stats, scaler_counts
from preprocessing.scaler_lifecycle_run import (
    ScalerSeenView, ScalerStandardMerged, scaler_standard_merge_run, scaler_standard_partial_fit_run,
    SCALER_SEEN_SOURCE_SCALAR, SCALER_SEEN_SOURCE_I64, SCALER_SEEN_SOURCE_F32,
)
from core.scaler_native_api import SCALER_FIT_COLUMN_BLOCK, SCALER_OP_FIT_SLOT, SCALER_OP_TRANSFORM_SLOT
from core.seq_member_rows import (
    SeqRows, SEQ_ROUTE_STORE, seq_rows_route, member_rows_open, seq_rows_close, seq_rows_count, seq_rows_host,
    seq_rows_target,
)
from core.abi.abi_core import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_STEP
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT
from core.io.io_core import (
    member_is_handoff, member_x_word, member_handoff_route,
)
from core.arena_cache_run import arena_cache_put
# SCALER_ROUTE_DIRECT and SCALER_ROUTE_STORE (the route's two flag bits) moved unchanged to core/scaler_route_words.mojo
# (lane untangle-front, 2026-12-09: core/member_route_rows.mojo writes them, and shared code never imports family code)
from core.scaler_route_words import SCALER_ROUTE_DIRECT, SCALER_ROUTE_STORE
from preprocessing.scaler_seen import SCALER_COUNTS_BLOCK, SCALER_SEEN_BLOCK

comptime SCALER_KIND_STANDARD = 0
comptime SCALER_KIND_MINMAX = 1
comptime SCALER_PARAM_COUNT = 6
comptime SCALER_BLOCK_STATS = MEMBER_BLOCK_FAMILY
comptime SCALER_BLOCK_SEEN = MEMBER_BLOCK_FAMILY + SCALER_SEEN_BLOCK
#: StandardScaler's exact int64 per-feature counts (seen kind SCALER_SEEN_INT_ROW).
comptime SCALER_BLOCK_COUNTS = MEMBER_BLOCK_FAMILY + SCALER_COUNTS_BLOCK
# EXPORT-ONLY views of the state's own NEW words (lane M-NB, the Python attributes the C path lacked; never saved,
# imported or in the block index, so a save / load is unchanged): the words the Python PACK publishes as fitted
# attributes (bindings/scaler_minmax_public_door.mojo `_pack_views`, bindings/scaler_standard_public_door.mojo):
#: the whole NEW words, float64 1 x SCALER_PARAM_COUNT (MinMaxScaler clip_ = word 1, as a bool)
comptime SCALER_BLOCK_WORDS = MEMBER_BLOCK_FAMILY + 3
#: word 5, float64 1 x 1: numeric_mode_ (1 identical, 0 fast: the schema's mode_word)
comptime SCALER_BLOCK_MODE = MEMBER_BLOCK_FAMILY + 4
#: words 3 .. 4, float64 1 x 2: MinMaxScaler feature_range_ (as rounded to float32 at admission)
comptime SCALER_BLOCK_RANGE = MEMBER_BLOCK_FAMILY + 5
# lane wiring-rows (parity-main G11 W3; EXPORT-ONLY, as the three above): StandardScaler's n_samples_seen_ in the form
# the fit left it (SCALARS[1], the seen kind): an int64 1 x 1 (SCALER_SEEN_INT), a float64 1 x 1 (SCALER_SEEN_FLOAT:
# a weighted fit), the int64 COUNTS row (SCALER_SEEN_INT_ROW: NaN in X) or the float32 SEEN row (SCALER_SEEN_FLOAT_ROW);
# and its shape block (core/member_schema_run.mojo `_shape_of_block`): float64 [-1] for a scalar, [d] for a row.
# Made at the read (two words), never at fit: a fit pays nothing
comptime SCALER_BLOCK_SEEN_ANSWER = MEMBER_BLOCK_FAMILY + 6
comptime SCALER_BLOCK_SEEN_SHAPE = MEMBER_BLOCK_FAMILY + 7
#: The scope cache's family prefix of the preprocessing members.
comptime SCALER_STORE_PREFIX = "preprocessing"

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct ScalerMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane dedup-core 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    var stats: List[Float32]
    var seen: List[Float32]
    var counts: List[Int64]
    var scalars: List[Float64]
    var rows: List[Float32]
    # 1 once `rows` holds the derived rows of this fitted state (release store under the store's lock,
    # `_rows_keep`; acquire load in `_transform_held`); 0 whenever `rows` is emptied.
    var rows_ready: Int64
    # lane wiring-rows (G11 W3): the n_samples_seen_ int word and its shape word (SCALER_BLOCK_SEEN_ANSWER / _SHAPE),
    # written at the read that exports them
    var seen_int: List[Int64]
    var seen_shape: List[Float64]

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.stats = List[Float32]()
        self.seen = List[Float32]()
        self.counts = List[Int64]()
        self.scalars = List[Float64]()
        self.rows = List[Float32]()
        self.rows_ready = 0
        self.seen_int = List[Int64](length=1, fill=Int64(0))
        self.seen_shape = List[Float64](length=1, fill=-1.0)

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.stats = List[Float32]()
        self.seen = List[Float32]()
        self.counts = List[Int64]()
        self.scalars = List[Float64]()
        self.rows = List[Float32]()
        self.rows_ready = 0


# THE STORE (lane dedup-core, 2026-12-10, the pilot of the one member state store): core/member_store.mojo, the
# process this file carried as ScalerMemberStore / _slot_address / _mint / _lookup (same lock, same handle words,
# same refusals; the release now hands the state back so its lists are freed after the unlock).
# V3 (audit XC, wave 6): ScalerMemberSlot gained `counts` this wave (THE RULE, core/shared_slot.mojo).
# V4 (wave 7 round 3, lane R3-PREP): ScalerMemberSlot gained `rows_ready` (THE FIRST-TRANSFORM RACE).
# V6 (lane dedup-core): the store became MemberStoreTable[ScalerMemberSlot] (the generation and live words moved from
# the slot to the store's cell).
comptime _STORE = MemberStore[ScalerMemberSlot, "MojolearnScalerMemberStoreV6", 6, "scaler", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[ScalerMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock)."""
    var state = ScalerMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


def _name(slot: _Slot) -> String:
    return String("StandardScaler") if slot[].kind() == SCALER_KIND_STANDARD else String("MinMaxScaler")


def _calls(call: _Call) -> ScalerTableCalls:
    var route = call[].route
    return ScalerTableCalls(route.entry, route.second, (route.flags & SCALER_ROUTE_DIRECT) != 0)


from core.member_refusals import member_dense_f32 as _dense


def _dense_or_handoff(view: MemberMatrix, what: String, estimator: String) raises:
    """X or dst of FIT / TRANSFORM: a dense host float32 view, or THE DEVICE HAND-OFF's slot (lane w29-device-io; the
    kind answers MEMBER_DEVICE_* only on a route with the direct slot kernels, `_handoff_route`)."""
    if member_is_handoff(view):
        if view.dtype != MEMBER_F32 or view.stride != view.cols or view.offset != 0 or view.rows <= 0:
            raise Error("TypeError: a " + estimator + " member reads " + what + " as a float32 hand-off slot")
        return
    _dense(view, what, estimator)


def _handoff_route(call: _Call) -> Bool:
    """THE DEVICE HAND-OFF on this route (lane w29-device-io): the image's preprocessing member store and direct slot
    kernels (THE RESIDENT ROUTE) and the x_prep store of the hand-off. Asked with the capabilities only."""
    return (seq_rows_route(call[].route) and (call[].route.flags & SCALER_ROUTE_DIRECT) != 0
            and member_handoff_route(call[].route))


def _rows_for(call: _Call, estimator: String, dst_out: Bool) raises -> SeqRows:
    """THE RESIDENT ROUTE's rows of one operation (core/seq_member_rows.mojo `member_rows_open`), and THE DEVICE
    HAND-OFF (lane w29-device-io): a hand-off X is read in place by the direct slot kernels, as a member store slot over
    the hand-off's own words (`scaler_xprep_to_prep`; ended by `_rows_end`); a host X whose output is a hand-off slot (`dst_out`: the first step of a chain) is put
    ONCE into the member store (the upload the direct host kernel makes anyway), so the slot kernels write the slot.
    Every other call: `member_rows_open`, unchanged."""
    if member_is_handoff(call[].x):
        if call[].row_index.rows > 0 or call[].column_index.rows > 0:
            raise Error("TypeError: a " + estimator + " member reads a hand-off X whole (no row or column index)")
        var n = call[].x.rows
        var d = call[].x.cols
        if (call[].flags & SCALER_FIT_COLUMN_BLOCK) != 0:
            return SeqRows(n, d, -(call[].x.data + 1), 0)  # a block of a fit over several devices: the driver's own slot
        var prep = scaler_xprep_to_prep(call[].x.data, n * d)
        return SeqRows(n, d, -(prep + 1), 0)
    var held = member_rows_open(call, 0, estimator, String(SCALER_STORE_PREFIX))
    if dst_out and held.x >= 0:
        var taken = -1
        try:
            taken = arena_cache_put(call[].route.fifth, held.x, held.n * held.d)
        except error:
            seq_rows_close(call, held)
            raise error^
        held.x = -(taken + 1)
        held.taken = taken
    return held^


def _rows_end(call: _Call, mut held: SeqRows) raises:
    """The end of `_rows_for`'s rows: a hand-off X's slot dropped (the words are the caller's), else `seq_rows_close`."""
    if member_is_handoff(call[].x):
        if (call[].flags & SCALER_FIT_COLUMN_BLOCK) == 0:
            scaler_prep_drop(-held.x - 1)
        return
    seq_rows_close(call, held)


def _fit(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    _dense_or_handoff(call[].x, "X", estimator)
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = seq_rows_count(call)
    var d = call[].x.cols
    var weight = 0
    var w_fold = List[Int32]()
    if call[].weights.rows > 0:
        if slot[].kind() != SCALER_KIND_STANDARD:
            raise Error("TypeError: MinMaxScaler.fit takes no sample_weight")
        _dense_or_handoff(call[].weights, "sample_weight", estimator)
        # The public door's words and order (bindings/scaler_door_unpack.mojo `scaler_fit_input`: the rank, then the
        # length), so a C / R / Mojo caller is refused as a Python caller (lane fam1-f). The `ValueError: ` class word
        # is kept (lane afam1-f): the door raises these words as ValueError (bindings/py_error_raise.mojo fallthrough,
        # prefix stripped), and a Python caller that reaches the member itself (a meta / model-selection unit) is
        # mapped by its own ladder, which keys on the prefix; the old member text carried it, so the class is unchanged.
        if call[].weights.cols != 1:
            raise Error("ValueError: sample_weight must be one-dimensional")
        if call[].weights.rows != call[].x.rows:
            raise Error("ValueError: sample_weight length differs from X")
        if member_is_handoff(call[].weights):
            # (lane w1132c, MEMBER_DEVICE_W_FIT) the slot's word: the weighted program reads the weights where they lie
            if not member_is_handoff(call[].x):
                raise Error("TypeError: a StandardScaler member reads sample_weight as a hand-off slot only beside X in one")
            weight = member_x_word(call[].weights)
        else:
            # Under a row index the fold's weights (host row tasks), else as given.
            w_fold = seq_rows_target(call, call[].weights, 1)
            weight = Int(w_fold.unsafe_ptr()) if call[].row_index.rows > 0 else call[].weights.data
    var calls = _calls(call)
    slot[].clear()
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _dense_or_handoff(call[].dst, "the output buffer", estimator)
        if call[].dst.rows != n or call[].dst.cols != d:
            raise Error("ValueError: the output buffer holds one value per element of X")
    # THE RESIDENT ROUTE (core/seq_member_rows.mojo): X in the scope's
    # preprocessing store and the fold taken on the device, or the rows on the
    # host (X as given, or the fold gathered there); THE DEVICE HAND-OFF: a
    # hand-off X, or a hand-off dst, keeps the rows in the member store (`_rows_for`).
    var held = _rows_for(call, estimator, call[].fit_output == MEMBER_OP_TRANSFORM and member_is_handoff(call[].dst))
    var transformed = False
    try:
        transformed = _fit_rows(slot, call, calls, held, n, d, weight)
        if call[].fit_output == MEMBER_OP_TRANSFORM and not transformed:
            # The training rows' transform reads the same rows (no second take).
            try:
                _transform_held(slot, call, held, False)
            finally:
                # Result word (MinMaxScaler's public adapter reads it, success or failure): 1.0 when the derived
                # rows of the fitted pair were built here and passed both statistic checks. The public door ran
                # its transform in exactly this case and froze min_ / scale_ there; the combined call
                # (`transformed`) built no rows and froze nothing. Once per fit_transform, outside every loop.
                if len(slot[].rows) != 0 and scaler_transform_rows_valid(
                        _F32P(unsafe_from_address=Int(slot[].rows.unsafe_ptr())), slot[].features):
                    call[].value = 1.0
    finally:
        _rows_end(call, held)
    _ = held^  # the gathered words live past the run
    _ = len(w_fold)  # the fold's weights live past the fit


def _fit_slot(slot: _Slot, call: _Call, calls: ScalerTableCalls, store_id: Int, n: Int, d: Int) raises -> Bool:
    """The direct fit of the fold held in the preprocessing member store
    (SCALER_OP_FIT_SLOT, read in place). False (nothing written) when X
    holds a NaN or an infinity: the caller takes the host NaN route."""
    var standard = slot[].kind() == SCALER_KIND_STANDARD
    var stats = List[Float32](length=(3 if standard else 5) * d, fill=0)
    var a: Array[Int, 1] = [Int(stats.unsafe_ptr())]
    var p: Array[Int, 6] = [store_id, n, d, 0 if standard else 1, Int(slot[].words[1]) if standard else 1,
                            Int(slot[].words[2]) if standard else 1]
    var f: Array[Float64, 2] = [Float64(Float32(slot[].words[3])) if not standard else 0.0,
                                Float64(Float32(slot[].words[4])) if not standard else 1.0]
    if entry_ref_call(calls.scaler, SCALER_OP_FIT_SLOT, a, p, f) == 0:
        return False
    if standard:
        # The core's host checks of the three fitted rows (3 d words), as
        # `scaler_standard_fit_core` runs them after the direct kernel.
        var sp = _F32P(unsafe_from_address=Int(stats.unsafe_ptr()))
        scaler_check_stats(sp, sp.unsafe_offset(d), sp.unsafe_offset(2 * d), d)
        slot[].stats = stats^
        slot[].seen = List[Float32]()
        slot[].scalars = [Float64(d), Float64(SCALER_SEEN_INT), Float64(n), slot[].words[1], slot[].words[2]]
    else:
        # The door's `_keep_extrema` on a finite X: the c2_mm_keep program.
        slot[].stats = scaler_minmax_keep_extrema(calls, _F32P(unsafe_from_address=Int(stats.unsafe_ptr())), 0, d)
        _ = stats^
        slot[].scalars = [Float64(d), Float64(n)]
    slot[].features = d
    slot[].fitted = True
    return True


def _fit_rows(slot: _Slot, call: _Call, calls: ScalerTableCalls, mut held: SeqRows, n: Int, d: Int,
              weight: Int) raises -> Bool:
    """The fit over the operation's rows `held` (a store slot or host
    words). True when the training rows' transform was written too (the
    door's ONE combined call); otherwise the caller runs the transform."""
    var x_slot = -1
    if held.x < 0:
        if weight == 0 and calls.direct() and _fit_slot(slot, call, calls, -held.x - 1, n, d):
            return False
        # Lane vdf-scope-neural6: the program route (sample weights, or the
        # direct slot fit found a NaN or an infinity) reads the fold from an
        # x_prep copy of the slot (core/scaler_slot_runs.mojo), never from a
        # host gather. Without the direct entries an unweighted fit keeps the
        # host rows (its finite X takes the host kernel, not the program).
        if weight != 0 or calls.direct():
            x_slot = scaler_slot_to_xprep(-held.x - 1, n * d)
    try:
        var x = _F32P(unsafe_from_address=0 if x_slot >= 0 else seq_rows_host(call, held))
        if x_slot < 0 and call[].fit_output == MEMBER_OP_TRANSFORM:
            if calls.direct() and weight == 0 and _fit_transform_once(slot, call, calls, Int(x), n, d):
                return True
        if slot[].kind() == SCALER_KIND_STANDARD:
            var fit = scaler_standard_fit_core(calls, x, n, d, slot[].words[1] != 0.0, slot[].words[2] != 0.0,
                                               weight, x_slot)
            # Copies of the fit's two short rows (3d and d words): no field is
            # moved out of the result (AGENTS.md part 6).
            slot[].stats = fit.stats.copy()
            slot[].seen = fit.seen.copy()
            # lane doors-data P9 (b): words [3] / [4] the fit's with_mean / with_std, carried with the stats (what a later
            # partial_fit goes on from, whatever a set_params changed since, `_standard_partial_fit`)
            slot[].scalars = [Float64(d), Float64(fit.seen_kind), fit.seen_scalar, slot[].words[1], slot[].words[2]]
            if fit.seen_kind == SCALER_SEEN_INT_ROW:
                # The int64 row the door published (`scaler_standard_publish`: the Float32 words narrowed).
                _standard_counts(slot, d)
            _ = fit^
        elif x_slot >= 0:
            slot[].stats = _minmax_fill_fit_slot(slot, calls, x_slot, n, d)
            slot[].scalars = [Float64(d), Float64(n)]
        else:
            slot[].stats = scaler_minmax_fit_core(calls, x, n, d, Float32(slot[].words[3]), Float32(slot[].words[4]))
            slot[].scalars = [Float64(d), Float64(n)]
    finally:
        if x_slot >= 0:
            scaler_xprep_drop(x_slot)
    slot[].features = d
    slot[].fitted = True
    return False


def _minmax_fill_fit_slot(slot: _Slot, calls: ScalerTableCalls, x_slot: Int, n: Int, d: Int) raises -> List[Float32]:
    """Lane vdf-tail-a: MinMaxScaler.fit of a NaN X held in x_prep slot `x_slot` (a fold whose direct slot fit
    found a NaN or an infinity). The core's fill program writes the filled block into an x_prep slot
    (`scaler_minmax_fill_slot`), one device-to-device copy puts it in the member store, and the direct slot fit
    (SCALER_OP_FIT_SLOT: `minmax_fit_on`, the refusing kernel's body) reads it in place; the five rows are
    published with the column-NaN flags as `scaler_minmax_fit_core` does. The filled block never visits the
    host. The same stages and kernels on the same words."""
    var fill_xp = scaler_xprep_create(n * d)
    try:
        var arena = scaler_minmax_fill_slot(calls, n, d, x_slot, fill_xp)
        var prep_id = scaler_xprep_to_prep(fill_xp, n * d, True)
        try:
            var stats = List[Float32](length=5 * d, fill=0)
            var a: Array[Int, 1] = [Int(stats.unsafe_ptr())]
            var p: Array[Int, 6] = [prep_id, n, d, 1, 1, 1]
            var f: Array[Float64, 2] = [Float64(Float32(slot[].words[3])), Float64(Float32(slot[].words[4]))]
            if entry_ref_call(calls.scaler, SCALER_OP_FIT_SLOT, a, p, f) == 0:
                # `minmax_fit_refusing`'s error: a filled block still holds a NaN (an all-NaN column).
                raise Error("MinMaxScaler: nonfinite input or Float32 arithmetic overflow")
            var colnan = Int(arena.unsafe_ptr()) + 4 * scaler_minmax_fill_colnan(n, d)
            var rows = scaler_minmax_keep_extrema(calls, _F32P(unsafe_from_address=Int(stats.unsafe_ptr())), colnan, d)
            _ = stats^
            _ = arena^  # the column-NaN flags live past the publication
            return rows^
        finally:
            scaler_prep_drop(prep_id, True)
    finally:
        scaler_xprep_free(fill_xp)


def _fit_transform_once(slot: _Slot, call: _Call, calls: ScalerTableCalls, x: Int, n: Int, d: Int) raises -> Bool:
    """The door's fit_transform: ONE combined kernel call on one upload of
    X (`SCALER_OP_STANDARD_FIT_TRANSFORM` / `SCALER_OP_MINMAX_FIT_TRANSFORM`,
    the exports bindings/scaler_lifecycle_native_door.mojo and
    bindings/minmax_native_door.mojo call), the fitted rows kept as those
    doors keep them. False (nothing written) when X holds a NaN or an
    infinity: the caller runs the two-step fit then transform, as the doors do."""
    var dst = call[].dst.data
    if slot[].kind() == SCALER_KIND_STANDARD:
        var stats = List[Float32](length=3 * d, fill=0)
        var got = calls.standard_fit_transform(x, Int(stats.unsafe_ptr()), dst, n, d,
            slot[].words[1] != 0.0, slot[].words[2] != 0.0)
        if got == 0:
            return False
        slot[].stats = stats^
        slot[].seen = List[Float32]()
        slot[].scalars = [Float64(d), Float64(SCALER_SEEN_INT), Float64(n), slot[].words[1], slot[].words[2]]
        slot[].features = d
        slot[].fitted = True
        if got < 0:
            raise Error("StandardScaler transform overflowed in Float32")
        return True
    var raw = List[Float32](length=5 * d, fill=0)
    var got = calls.minmax_fit_transform(x, Int(raw.unsafe_ptr()), dst, n, d,
        Float32(slot[].words[3]), Float32(slot[].words[4]), slot[].words[1] != 0.0)
    if got == 0:
        return False
    # The door's `_keep_extrema` on a finite X: the c2_mm_keep program.
    slot[].stats = scaler_minmax_keep_extrema(calls, _F32P(unsafe_from_address=Int(raw.unsafe_ptr())), 0, d)
    _ = raw^
    slot[].scalars = [Float64(d), Float64(n)]
    slot[].features = d
    slot[].fitted = True
    if got < 0:
        raise Error("MinMaxScaler transform overflowed in Float32")
    return True


def _partial_fit(slot: _Slot, call: _Call) raises:
    """MEMBER_OP_PARTIAL_FIT (lane pyout-w4-L6, wave 4b): the public door's partial_fit moved here, the same core
    composition on the same words. An unfitted state is FIT (the door: "On an unfitted scaler this is fit").
    MinMaxScaler (kind 1): `scaler_minmax_partial_fit_run` (the batch fit, the width refusal, the stage 268
    merge, the extrema publication; bindings/minmax_native_door.mojo `minmax_partial_fit` called it) over the
    state's data_min_ / data_max_ rows; the five new rows are copied IN PLACE into the stats block (5 d words: the
    door copied them into five new arrays), so a public view of the block stays valid; n_samples_seen_ += rows.
    The range words: the caller's current `feature_range` (`call.params` [3], [4] when it passes the six words, as
    the door passed its configuration), else the state's. No row index, no fit output. A HAND-OFF X (lane w925a) is
    fitted where it lies, by the fit's own slot kernels (`_batch_fit`), and its statistics are merged: MinMaxScaler's
    by the same run over the batch's two extrema rows, which have the batch's extrema and its all-NaN columns."""
    if not slot[].fitted:
        _fit(slot, call)
        return
    var estimator = _name(slot)
    _dense_or_handoff(call[].x, "X", estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member's partial_fit reads the batch's host rows, not a row index")
    var calls = _calls(call)
    var d = slot[].features
    var n = call[].x.rows
    if slot[].kind() == SCALER_KIND_MINMAX:
        if call[].weights.rows > 0:
            raise Error("TypeError: MinMaxScaler.partial_fit takes no sample_weight")
        var lower = Float32(slot[].words[3])
        var upper = Float32(slot[].words[4])
        if call[].param_count == SCALER_PARAM_COUNT and call[].params != 0:
            var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
            lower = Float32(given[unsafe_offset=3])
            upper = Float32(given[unsafe_offset=4])
        var old = _F32P(unsafe_from_address=Int(slot[].stats.unsafe_ptr()))
        var batch = _batch_fit(slot, call, slot[].words[1], slot[].words[2], lower, upper) if member_is_handoff(call[].x) else 0
        try:
            var at = call[].x.data
            var count = n
            if batch != 0:
                at = Int(_Slot(unsafe_from_address=_STORE.lookup(batch))[].stats.unsafe_ptr())  # data_min_, data_max_
                count = 2
            var rows = scaler_minmax_partial_fit_run(calls, old, old.unsafe_offset(d), d, _F32P(unsafe_from_address=at), count,
                                                     call[].x.cols, lower, upper)
            unsafe_memcpy(dest=slot[].stats.unsafe_ptr(), src=rows.unsafe_ptr(), count=5 * d)
            _ = rows^
        finally:
            if batch != 0:
                _ = _STORE.release(batch)
        slot[].scalars[1] = slot[].scalars[1] + Float64(n)
        slot[].rows = List[Float32]()  # the derived transform rows of the old extrema
        slot[].rows_ready = 0
        return
    _standard_partial_fit(slot, call, calls, d, n)


def _batch_fit(slot: _Slot, call: _Call, first: Float64, second: Float64, lower: Float32, upper: Float32) raises -> Int:
    """The fit of a hand-off batch as a state of its own (lane w925a), with the state's settings (words 1 and 2 as the
    merge reads them) and the call's range and weights: its handle, which the caller releases after the merge read its
    statistics. A refused batch leaves the fitted state as it was."""
    var words = slot[].words.copy()
    words[1] = first
    words[2] = second
    words[3] = Float64(lower)
    words[4] = Float64(upper)
    var handle = _mint(words^)
    try:
        _fit(_Slot(unsafe_from_address=_STORE.lookup(handle)), call)
    except error:
        _ = _STORE.release(handle)
        raise error^
    return handle


def _standard_counts(slot: _Slot, d: Int):
    """The int64 counts row of a fit's Float32 count words (`scaler_counts`, the door's narrowing at PACK)."""
    slot[].counts = List[Int64](length=d, fill=0)
    scaler_counts(_F32P(unsafe_from_address=Int(slot[].seen.unsafe_ptr())),
                  MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].counts.unsafe_ptr())), d)


def _seen_given(view: MemberMatrix, d: Int) raises -> ScalerSeenView:
    """MEMBER_SEEN_GIVEN: the caller's n_samples_seen_ (already admitted by its UNPACK, the door's `_seen_view`)."""
    if view.dense_host(MEMBER_F64) and view.rows == 1 and view.cols == 2:
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)
        if words[unsafe_offset=1] != 0.0:
            return ScalerSeenView(SCALER_SEEN_SOURCE_SCALAR, words[unsafe_offset=0], Int64(Int(words[unsafe_offset=0])), True, 0)
        return ScalerSeenView(SCALER_SEEN_SOURCE_SCALAR, words[unsafe_offset=0], Int64(0), False, 0)
    if view.rows == 1 and view.cols == d and view.dense_host(MEMBER_I64):
        return ScalerSeenView(SCALER_SEEN_SOURCE_I64, 0, Int64(0), False, view.data)
    if view.rows == 1 and view.cols == d and view.dense_host(MEMBER_F32):
        return ScalerSeenView(SCALER_SEEN_SOURCE_F32, 0, Int64(0), False, view.data)
    raise Error("StandardScaler n_samples_seen_ must remain a scalar or per-feature count vector")


def _seen_held(slot: _Slot) -> ScalerSeenView:
    """The state's own n_samples_seen_, as the door's `_seen_view` read the published field."""
    var kind = Int(slot[].scalars[1])
    if kind == SCALER_SEEN_INT:
        return ScalerSeenView(SCALER_SEEN_SOURCE_SCALAR, slot[].scalars[2], Int64(Int(slot[].scalars[2])), True, 0)
    if kind == SCALER_SEEN_FLOAT:
        return ScalerSeenView(SCALER_SEEN_SOURCE_SCALAR, slot[].scalars[2], Int64(0), False, 0)
    if kind == SCALER_SEEN_FLOAT_ROW:
        return ScalerSeenView(SCALER_SEEN_SOURCE_F32, 0, Int64(0), False, Int(slot[].seen.unsafe_ptr()))
    return ScalerSeenView(SCALER_SEEN_SOURCE_I64, 0, Int64(0), False, Int(slot[].counts.unsafe_ptr()))


def _standard_merged(slot: _Slot, call: _Call, calls: ScalerTableCalls, d: Int, n: Int, with_mean: Bool, with_std: Bool,
                     weight: Int, old: ScalerSeenView, old_mean: Int, old_var: Int) raises -> ScalerStandardMerged:
    """`scaler_standard_partial_fit_run` of the call's batch, or, of a hand-off batch (lane w925a), its steps with the
    batch fitted where it lies: that fit, the width refusal, then the one merge
    (preprocessing/scaler_lifecycle_run.mojo `scaler_standard_merge_run`)."""
    if not member_is_handoff(call[].x):
        return scaler_standard_partial_fit_run(calls, call[].x.data, n, call[].x.cols, d, with_mean, with_std, weight, old,
                                               old_mean, old_var)
    var handle = _batch_fit(slot, call, Float64(1.0 if with_mean else 0.0), Float64(1.0 if with_std else 0.0),
                            Float32(slot[].words[3]), Float32(slot[].words[4]))
    try:
        if call[].x.cols != d:
            raise Error("StandardScaler input feature count differs from fit")
        var batch = _Slot(unsafe_from_address=_STORE.lookup(handle))
        var fresh = Int(batch[].stats.unsafe_ptr())
        return scaler_standard_merge_run(calls, d, weight != 0, old, _seen_held(batch), old_mean != 0, old_mean, fresh,
                                         old_var, fresh + 4 * d if with_std else 0)
    finally:
        _ = _STORE.release(handle)


def _standard_partial_fit(slot: _Slot, call: _Call, calls: ScalerTableCalls, d: Int, n: Int) raises:
    """StandardScaler's partial_fit of a fitted state (lane pyout-w4c-L6): the door's
    (bindings/scaler_lifecycle_native_door.mojo `scaler_partial_fit`) RUN, moved here unchanged:
    `scaler_standard_partial_fit_run` (the batch fit by the typed core with NaN and weights, the width refusal, the
    stage 91 + 102 merge, the exact stage 269 int64 count addition, or the Float64 count-only merge) over the
    state's fitted rows (mean_ None when neither flag is set, var_ None without with_std: the door's published
    form). The merged mean / var / scale rows are copied IN PLACE into the stats block (a public view stays
    valid; var / scale only with with_std, as the door published them); the merged counts replace the seen words."""
    var with_mean = slot[].words[1] != 0.0
    var with_std = slot[].words[2] != 0.0
    # A SET_PARAMS OF with_mean / with_std SINCE (audit w1073a; it was refused): scikit-learn's partial_fit goes on from the
    # mean_ and var_ the state holds, which words 3 and 4 say. With neither flag only the rows are counted and both are
    # dropped; a var_ held goes on whatever with_std says; one the state never kept is scikit-learn's arithmetic on None.
    # Two compares per partial_fit
    if len(slot[].scalars) >= 5 and (slot[].scalars[3] != slot[].words[1] or slot[].scalars[4] != slot[].words[2]):
        if with_mean or with_std:
            if slot[].scalars[3] == 0.0 and slot[].scalars[4] == 0.0:
                raise Error("TypeError: unsupported operand type(s) for *: 'NoneType' and 'int' (this StandardScaler was "
                            + "fitted with with_mean=False and with_std=False and kept no mean_ to go on from; fit it again)")
            if with_std and slot[].scalars[4] == 0.0:
                raise Error("TypeError: unsupported operand type(s) for *: 'float' and 'NoneType' (this StandardScaler was "
                            + "fitted with with_std=False and kept no var_ to go on from; fit it again)")
            with_std = slot[].scalars[4] != 0.0
    var weight = 0
    if call[].weights.rows > 0:
        _dense_or_handoff(call[].weights, "sample_weight", "StandardScaler")
        # The public door's words and order (`scaler_fit_input`, as the fit above; lane fam1-f), with the
        # `ValueError: ` class word kept as the fit's (lane afam1-f).
        if call[].weights.cols != 1:
            raise Error("ValueError: sample_weight must be one-dimensional")
        if call[].weights.rows != n:
            raise Error("ValueError: sample_weight length differs from X")
        if member_is_handoff(call[].weights) and not member_is_handoff(call[].x):
            raise Error("TypeError: a StandardScaler member reads sample_weight as a hand-off slot only beside X in one")
        weight = member_x_word(call[].weights)  # (a slot's word is not zero either; the batch's fit reads the call's view)
    var old = _seen_given(call[].y, d) if (call[].flags & MEMBER_SEEN_GIVEN) != 0 else _seen_held(slot)
    var stats = Int(slot[].stats.unsafe_ptr())
    var kept = with_mean or with_std
    var merged = _standard_merged(slot, call, calls, d, n, with_mean, with_std, weight, old, stats if kept else 0,
                                  stats + 4 * d if with_std else 0)
    if merged.kept:
        unsafe_memcpy(dest=slot[].stats.unsafe_ptr(), src=merged.stats.unsafe_ptr(), count=(3 if with_std else 1) * d)
    if len(slot[].scalars) >= 5:  # what the state holds now: a mean_ (either word), a var_ (word 4)
        slot[].scalars[3] = Float64(1.0 if with_mean else 0.0)
        slot[].scalars[4] = Float64(1.0 if with_std else 0.0)
    slot[].scalars[1] = Float64(merged.seen_kind)
    slot[].scalars[2] = (Float64(Int(merged.seen_integer)) if merged.seen_kind == SCALER_SEEN_INT
                         else (merged.seen_scalar if merged.seen_kind == SCALER_SEEN_FLOAT else 0.0))
    # the merged seen row moves into the state by swap (care-classical: was a .copy() of d words per partial_fit
    # call, and `merged` is dropped just below)
    slot[].seen = List[Float32]()
    slot[].counts = List[Int64]()
    if merged.seen_kind == SCALER_SEEN_FLOAT_ROW:
        swap(slot[].seen, merged.seen_f32)
    elif merged.seen_kind == SCALER_SEEN_INT_ROW:
        swap(slot[].counts, merged.seen_i64)
    slot[].rows = List[Float32]()  # the derived transform rows of the old statistics
    slot[].rows_ready = 0
    _ = merged^


def _transform(slot: _Slot, call: _Call, inverse: Bool) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    # THE DEVICE HAND-OFF (lane w29-device-io): `_rows_for` keeps a hand-off X, or a host X written to a hand-off dst,
    # in the member store; every other call opens its rows as before
    var held = _rows_for(call, estimator, member_is_handoff(call[].dst))
    try:
        _transform_held(slot, call, held, inverse)
    finally:
        _rows_end(call, held)
    _ = held^  # the gathered words live past the run


def _rows_keep(slot: _Slot, ready: MutPointer[Int64, MutUntrackedOrigin], var built: List[Float32]) raises:
    """THE FIRST-TRANSFORM RACE (module header): the slot keeps the first built rows; a later builder's rows are
    freed after the unlock. Only the build path takes the lock (once per fitted state per racing thread)."""
    var lock = _STORE.lock_word()  # the store's lock word, as before (core/member_store.mojo)
    shared_slot_lock(lock)
    if slot[].rows_ready == 0:
        swap(slot[].rows, built)
        Atomic.store[ordering=Ordering.RELEASE](ready, Int64(1))
    shared_slot_unlock(lock)
    _ = built^  # the loser's rows (or the empty List swapped out), freed outside the lock


def _transform_held(slot: _Slot, call: _Call, mut held: SeqRows, inverse: Bool) raises:
    """transform / inverse_transform of the operation's rows `held`: a
    store slot read in place by SCALER_OP_TRANSFORM_SLOT, or host words."""
    var estimator = _name(slot)
    _dense_or_handoff(call[].x, "X", estimator)
    _dense_or_handoff(call[].dst, "the output buffer", estimator)
    var n = held.n
    var d = slot[].features
    if call[].x.cols != d:
        raise Error(estimator + " input feature count differs from fit")
    if call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds one value per element of X")
    var calls = _calls(call)
    var standard = slot[].kind() == SCALER_KIND_STANDARD
    var with_mean = slot[].words[1] != 0.0 if standard else True
    var with_std = slot[].words[2] != 0.0 if standard else True
    var ready = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].rows_ready)))
    if Atomic.load[ordering=Ordering.ACQUIRE](ready) == 0:
        # The derived rows of the fitted pair, once per fitted state (built outside the lock, kept by the first).
        var stats = Int(slot[].stats.unsafe_ptr())
        var center = 0
        var spread = 0
        if standard:
            center = stats if (with_mean or with_std) else 0
            spread = stats + 8 * d if with_std else 0
        else:
            center = stats + 16 * d
            spread = stats + 12 * d
        _rows_keep(slot, ready, scaler_transform_rows(calls, center, spread, d, with_mean, with_std))
    var spec = ScalerTransformSpec(False, inverse, with_mean, with_std, False, 0, 0)
    if not standard:
        # MinMaxScaler's clip and range words: the caller's fitted `clip_` / `feature_range_` when it passes the
        # six words (the public door read those two fields per transform; partial_fit may change `clip_`), else
        # the state's.
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
        if call[].param_count == SCALER_PARAM_COUNT and call[].params != 0:
            words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        spec = ScalerTransformSpec(True, inverse, True, True, words[unsafe_offset=1] != 0.0, Float32(words[unsafe_offset=3]), Float32(words[unsafe_offset=4]))
    var rows = _F32P(unsafe_from_address=Int(slot[].rows.unsafe_ptr()))
    # THE RESIDENT ROUTE: valid rows read the slot in place (the direct
    # transform); lane vdf-scope-neural6: a NaN X's fill and the per-column
    # NaN restore run their programs over an x_prep copy of the slot
    # (`scaler_transform_slot_finish`), and invalid rows take the core's
    # refusals, which read no X.
    # THE DEVICE HAND-OFF (lane w29-device-io): a hand-off dst is written by the direct slot kernels through its word
    # (core/fold_x_device.mojo `fold_x_emit`); `_rows_for` made `held.x` a member store slot for every such call
    var handoff_dst = member_is_handoff(call[].dst)
    if handoff_dst and not (held.x < 0 and calls.direct()):
        raise Error("TypeError: a " + estimator + " member writes a hand-off dst only on its direct slot route")
    var dst_word = member_x_word(call[].dst)
    if held.x < 0 and calls.direct() and not scaler_transform_rows_valid(rows, d):
        # the core's refusals read neither X nor dst (they raise first)
        scaler_transform_core(calls, spec, rows, _F32P(unsafe_from_address=Int(0)), n, d,
            _F32P(unsafe_from_address=Int(0) if handoff_dst else call[].dst.data))
        raise Error(estimator + ": the fitted statistics were refused")  # not reached: the core raised
    if held.x < 0 and calls.direct():
        var a: Array[Int, 3] = [Int(rows.unsafe_offset(3 * d)) if not standard else Int(rows.unsafe_offset(2 * d)),
                                Int(rows.unsafe_offset(2 * d)) if not standard else Int(rows.unsafe_offset(3 * d)), dst_word]
        var p: Array[Int, 8] = [-held.x - 1, n, d, 0 if standard else 1, 1 if inverse else 0,
                                1 if spec.with_mean else 0, 1 if spec.with_std else 0, 1 if spec.clip else 0]
        var f: Array[Float64, 2] = [Float64(spec.lower) if not standard else 0.0,
                                    Float64(spec.upper) if not standard else 1.0]
        var got = entry_ref_call(calls.scaler, SCALER_OP_TRANSFORM_SLOT, a, p, f)
        if got == 0:
            raise Error(estimator + " transform overflowed in Float32")
        var colnan = bitcast[DType.int32](rows[unsafe_offset=7 * d]) != 0
        if got == 1 and not colnan:
            return
        # -1: X holds a NaN or an infinity (or a column was all NaN at the
        # fit): the core's NaN fill and restore over an x_prep copy of the slot.
        # Lane vdf-tail-a: the filled block goes into an x_prep slot, then the
        # member store, and the direct slot transform reads it there (the
        # core's direct host-entry call on the same words): it never visits the host.
        var x_slot = scaler_slot_to_xprep(-held.x - 1, n * d)
        try:
            if got != 1:
                var fill_xp = scaler_xprep_create(n * d)
                try:
                    scaler_nan_fill_slot(calls, n, d, x_slot, fill_xp)
                    var prep_id = scaler_xprep_to_prep(fill_xp, n * d, True)
                    try:
                        p[0] = prep_id
                        if entry_ref_call(calls.scaler, SCALER_OP_TRANSFORM_SLOT, a, p, f) != 1:
                            raise Error(estimator + " transform overflowed in Float32")
                    finally:
                        scaler_prep_drop(prep_id, True)
                finally:
                    scaler_xprep_free(fill_xp)
            if handoff_dst:
                # the restore reads and writes the slot itself (lane w999): no word of the output crosses. The slot lies on
                # device 0: on another device's plan the rows are moved there for it
                var at_zero = x_slot if scaler_one_queue() else scaler_slot_to_xprep(-held.x - 1, n * d, True)
                try:
                    scaler_transform_slot_restore_there(calls, rows, at_zero, n, d, call[].dst.data)
                finally:
                    if at_zero != x_slot:
                        scaler_xprep_drop(at_zero, True)
            else:
                scaler_transform_slot_restore(calls, rows, x_slot, n, d, _F32P(unsafe_from_address=call[].dst.data))
        finally:
            scaler_xprep_drop(x_slot)
        return
    scaler_transform_core(calls, spec, rows, _F32P(unsafe_from_address=seq_rows_host(call, held)), n, d,
        _F32P(unsafe_from_address=call[].dst.data))


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var standard = slot[].kind() == SCALER_KIND_STANDARD
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > (3 if standard else 1):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else (SCALER_BLOCK_STATS if block == 1 else (
            SCALER_BLOCK_SEEN if block == 2 else SCALER_BLOCK_COUNTS))
    var d = slot[].features
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == SCALER_BLOCK_STATS:
        call[].dst = MemberMatrix(Int(slot[].stats.unsafe_ptr()), 3 if standard else 5, d)
    elif block == SCALER_BLOCK_SEEN and standard:
        call[].dst = MemberMatrix(Int(slot[].seen.unsafe_ptr()), 1, len(slot[].seen))
    elif block == SCALER_BLOCK_COUNTS and standard:
        call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, len(slot[].counts), MEMBER_I64)
    elif (block == SCALER_BLOCK_SEEN_ANSWER or block == SCALER_BLOCK_SEEN_SHAPE) and standard and len(slot[].scalars) >= 3:
        # lane wiring-rows (parity-main G11 W3): n_samples_seen_ in its seen kind's form, as origin/main's door
        # published it (an int, a float, the int64 counts row or the float32 seen row), and its shape
        var seen_kind = Int(slot[].scalars[1])
        var row = seen_kind == SCALER_SEEN_INT_ROW or seen_kind == SCALER_SEEN_FLOAT_ROW
        if block == SCALER_BLOCK_SEEN_SHAPE:
            slot[].seen_shape[0] = Float64(len(slot[].counts) if seen_kind == SCALER_SEEN_INT_ROW
                                           else len(slot[].seen)) if row else -1.0
            call[].dst = MemberMatrix(Int(slot[].seen_shape.unsafe_ptr()), 1, 1, MEMBER_F64)
        elif seen_kind == SCALER_SEEN_INT_ROW:
            call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, len(slot[].counts), MEMBER_I64)
        elif seen_kind == SCALER_SEEN_FLOAT_ROW:
            call[].dst = MemberMatrix(Int(slot[].seen.unsafe_ptr()), 1, len(slot[].seen))
        elif seen_kind == SCALER_SEEN_FLOAT:
            call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 2 * size_of[Float64](), 1, 1, MEMBER_F64)
        else:
            slot[].seen_int[0] = Int64(Int(slot[].scalars[2]))
            call[].dst = MemberMatrix(Int(slot[].seen_int.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif (block == SCALER_BLOCK_WORDS or block == SCALER_BLOCK_MODE or (block == SCALER_BLOCK_RANGE and not standard)) and (
            len(slot[].words) == SCALER_PARAM_COUNT):
        # the NEW words' views (lane M-NB; note at SCALER_BLOCK_WORDS): no copy, valid while the state lives
        var base = Int(slot[].words.unsafe_ptr())
        if block == SCALER_BLOCK_WORDS:
            call[].dst = MemberMatrix(base, 1, SCALER_PARAM_COUNT, MEMBER_F64)
        elif block == SCALER_BLOCK_MODE:
            call[].dst = MemberMatrix(base + 5 * size_of[Float64](), 1, 1, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(base + 3 * size_of[Float64](), 1, 2, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 4 if standard else 2


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var standard = slot[].kind() == SCALER_KIND_STANDARD
    var block = call[].block
    slot[].fitted = False
    slot[].rows = List[Float32]()
    slot[].rows_ready = 0
    if block == MEMBER_BLOCK_SCALARS:
        # lane fix-hand: a fitted StandardScaler EXPORTS five words (lane doors-data P9 (b): the fit's with_mean /
        # with_std as words 3 and 4, set at every fit above), so its import takes the five it exports, or the three
        # of a state saved before them (the IMPORT_DONE check below appends the state's own flags). Taking three only
        # refused every save / load round trip and parallel_preprocessing's fit_scaler / transform_scaler.
        var given = call[].x.rows * call[].x.cols
        var size = 3 if standard else 2
        if standard and given == 5:
            size = 5
        if not call[].x.dense_host(MEMBER_F64) or given != size:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is "
                        + (String("3 or 5") if standard else String(size)) + " host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=size, fill=0.0)
        for index in range(size):  # driver-loop: two, three or five fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block == SCALER_BLOCK_STATS or (block == SCALER_BLOCK_SEEN and standard):
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count, fill=0.0)
        if count > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == SCALER_BLOCK_STATS:
            slot[].stats = words^
        else:
            slot[].seen = words^
    elif block == SCALER_BLOCK_COUNTS and standard:
        var count = call[].x.rows * call[].x.cols
        slot[].counts = List[Int64](length=count, fill=0)
        if count > 0:
            if not call[].x.dense_host(MEMBER_I64):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " counts block is host int64 words")
            unsafe_memcpy(dest=slot[].counts.unsafe_ptr(),
                          src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=count)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if not (len(slot[].scalars) == (3 if standard else 2) or (standard and len(slot[].scalars) == 5)):
        # (lane doors-data P9 (b): a StandardScaler's scalars carry its fit's with_mean / with_std as words 3 and 4;
        # three words, a state saved before them: the flags are the state's own)
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    if standard and len(slot[].scalars) == 3:
        slot[].scalars.append(slot[].words[1])
        slot[].scalars.append(slot[].words[2])
    var d = Int(slot[].scalars[0])
    if d < 1 or len(slot[].stats) != (3 if standard else 5) * d or (standard and len(slot[].seen) != 0
            and len(slot[].seen) != d) or (standard and len(slot[].counts) != 0 and len(slot[].counts) != d):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    if standard:
        var kind = Int(slot[].scalars[1])
        if kind == SCALER_SEEN_INT_ROW and len(slot[].counts) == 0:
            if len(slot[].seen) != d:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted StandardScaler state with per-feature counts needs its counts block")
            _standard_counts(slot, d)  # a walker that sent the float32 SEEN row of a fit
        elif kind == SCALER_SEEN_FLOAT_ROW and len(slot[].seen) != d:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted StandardScaler state with per-feature weights needs its seen block")
    slot[].features = d
    slot[].fitted = True


def _scaler_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_INVERSE
        var mask = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        # THE RESIDENT ROUTE: a route holding the image's preprocessing member
        # store reads a fold's rows of the whole X.
        if seq_rows_route(call[].route):
            mask |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            # THE DEVICE HAND-OFF (lane w29-device-io; core/member_abi.mojo): both kinds fit and transform a hand-off X
            # and write transform's (and fit_transform's) dst into a hand-off slot on the direct slot route
            # (`_rows_for`, `_transform_held`; preprocessing/estimator.mojo `fold_x_emit`)
            if _handoff_route(call):
                mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_STEP | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none; round 4's "0
        # released sites" was the door's Python boundary): the store has its lock, the preprocessing member store
        # (preprocessing/scaler_slot_runs.mojo: core DeviceStore) and the arena cache theirs, the scaler cores read the
        # call's and the state's words (preprocessing/scaler_core.mojo: no process state), the contexts are used under
        # the device-work lock. So its C calls take no process lock.
        mask |= MEMBER_GIL_FREE
        # MEMBER_IGNORES_Y (lane w35-core; wave33 / wave34 core causes): StandardScaler.fit(X, y=None) and MinMaxScaler's
        # read no target, so a classifier Pipeline neither marks a label-values renew nor copies the labels into this
        # step on every fit (ensemble/meta_admit_pipeline.mojo marks, ensemble/meta_pipeline_run.mojo `_step_y`)
        mask |= MEMBER_IGNORES_Y
        if call[].state == 0:
            return mask | MEMBER_CAN_SAMPLE_WEIGHT
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        # PARTIAL_FIT (lane pyout-w4-L6): kind 1 (MinMaxScaler); wave 4c: kind 0 (StandardScaler).
        if slot[].kind() == SCALER_KIND_STANDARD:
            # (lane w1132c) and its sample weights where they lie, wherever it reads X so
            mask |= MEMBER_CAN_SAMPLE_WEIGHT | (MEMBER_DEVICE_W_FIT if (mask & MEMBER_DEVICE_X_FIT) != 0 else 0)
        return mask | MEMBER_CAN_PARTIAL_FIT
    if operation == MEMBER_OP_NEW:
        if call[].param_count != SCALER_PARAM_COUNT or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a scaler member takes six parameters")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if source[unsafe_offset=0] != 0.0 and source[unsafe_offset=0] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown scaler member kind")
        if source[unsafe_offset=0] == 1.0 and not Float32(source[unsafe_offset=3]) < Float32(source[unsafe_offset=4]):
            raise Error("feature_range must have lower < upper after Float32 conversion")
        var words = List[Float64](length=SCALER_PARAM_COUNT, fill=0.0)
        for index in range(SCALER_PARAM_COUNT):  # driver-loop: six parameter words
            words[index] = source[unsafe_offset=index]
        call[].state = _mint(words^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # transform and inverse_transform keep the width of X, float32.
        call[].classes = 0
        call[].out_dtype = MEMBER_F32
        if call[].flags != MEMBER_OP_TRANSFORM and call[].flags != MEMBER_OP_INVERSE_TRANSFORM:
            member_unsupported("scaler", call[].flags)
        if call[].state == 0:
            # Asked before any state (`member_outputs`): the width of the X it
            # will be fitted on (`x.cols`), as a fitted state answers.
            call[].out_cols = call[].x.cols
            return 0
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if not held[].fitted:
            # (wave 64, box job cpc1-0006 test-standard_scaler.R:58: transform(standard_scaler(), x) is SIZED before it
            # is called, so this ask is the refusal a transform before any fit meets first; it says what `_transform`
            # says, scikit-learn's check_is_fitted (was "... output width is known after its fit": a scaler's width is
            # X's, never a fit's). A fit ask still re-asks before any state on the NotFittedError prefix
            # (core/member_host_door.mojo `_fit_outputs_before_state`). Once per sizing ask)
            raise Error("NotFittedError: This " + _name(held) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
        call[].out_cols = held[].features
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PARTIAL_FIT:
        _partial_fit(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        _transform(slot, call, False)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM:
        _transform(slot, call, True)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def scaler_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of StandardScaler and MinMaxScaler (schema `MEMBER_ABI`)."""
    try:
        var word = _scaler_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
