# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER ABI: the one native interface through which a meta-estimator
runs a member estimator (model selection, the parallel drivers, bagging,
AdaBoost, stacking and voting, the multi-output and calibration wrappers).

There is exactly one, defined here. A family PUBLISHES one entry per image
(tier, vendor) in its member table; a caller RESOLVES that entry once, when it
unpacks the member, and afterwards calls it with typed values only. No call
of this interface holds, reads or returns a Python object, and none calls the
member's Python door (docs/plans/PYTHON_AT_THE_BOUNDARY.md sections 2.5, 3).

WHAT CROSSES (all plain words; the caller owns every addressed buffer until
the call returns):
  * `MemberMatrix`: a typed matrix view (address, rows, cols, row stride,
    element type, home). X, y, the sample weights and the output are views.
  * the STATE HANDLE: an integer the family's own state store minted
    (`MEMBER_OP_NEW`) and releases (`MEMBER_OP_FREE`). A handle that was
    released, or that another family minted, is refused in words by the
    store's generation check; it is never a dangling pointer.
  * the member's `DeviceRoute` (core/device_route.mojo), resolved ONCE by
    the caller's UNPACK from the member's `device` and numeric mode with the
    family's own resolver. The member entry reads its kernels' entries from
    the route it is handed: it asks no process-wide device question and
    reads no table per call.
  * `MEMBER_X_UNTESTED` in `call.flags` of a FIT / PREDICT / SCORE /
    TRANSFORM: the caller's admission deferred X's finite test (0, every
    caller that scans X itself: no test in the member).
  * `MEMBER_X_F_ORDER` in `call.flags` of a FIT / PREDICT / SCORE: X's
    words are column-major (a kind that documents it; 0: row-major).
  * `MEMBER_W_TESTED` (FIT: the weights are admitted final row weights, no
    scan) and `MEMBER_PROBA_LOG` (PREDICT_PROBA: log(p)), lane typed-core-L1.
  * `MEMBER_EXPORT_BYTES` (EXPORT: a byte-flag block as its bytes,
    `MEMBER_U8`), lane typed-core-L1.
  * `MEMBER_X_TESTED` in the same calls to a TEST_ROWS kind: the caller's
    admission already tested X (a cast); the kind skips its own test.

THE CALL. The entry has the descriptor signature every native table of ours
uses (`NativeDescriptorCall`, core/entry_table.mojo): operation = one of the
`MEMBER_OP_*` codes, ONE address = the caller's `MemberCall`, no integer or
float spans. Results come back in the `MemberCall` (`state`, `value`,
`out_cols`) and in the buffer `dst` views; the result word is 0, or the
capability mask for `MEMBER_OP_CAPABILITIES`. A refusal is the entry's error
text, raised by `member_call` in the caller.

VERSION 2 (2026-11-21; MEMBER-ABI-V2.md is the recipe). One ABI for every
family: the family numbers and their table slots are in
core/member_families.mojo (generated; no family edits this file).
  * CLASSIFIERS: the caller encodes the labels once; `y` holds the codes
    0 .. classes-1 (any element type the family documents) and
    `call.classes` the class count at `MEMBER_OP_FIT`. The state keeps the
    count; `MEMBER_OP_OUTPUTS` answers the width of every output. The labels
    themselves never cross: they stay with the caller's PACK.
  * FITTED STATE AS BLOCKS (`MEMBER_OP_EXPORT` / `MEMBER_OP_IMPORT`): a
    fitted state is a short list of typed host blocks with integer names
    (`MEMBER_BLOCK_*`, family blocks from `MEMBER_BLOCK_FAMILY`). Export
    hands out a VIEW of a block the state owns (no copy, valid until the
    state's next fit, import or free); import copies a block in. The
    family's PACK builds the Python estimator from the views, its UNPACK
    feeds a fitted estimator in; `coef_` and `feature_importances_` for
    recursive elimination and the explainers are the same export.
  * TRANSFORMERS: `MEMBER_OP_TRANSFORM` / `MEMBER_OP_INVERSE_TRANSFORM`;
    `call.fit_output` on a fit writes that operation's output for the training
    rows in the same call (fit_transform, fit_predict).
  * WEIGHTS: `call.weights` on a fit needs `MEMBER_CAN_SAMPLE_WEIGHT`, on a
    score `MEMBER_CAN_WEIGHTED_SCORE`. Without the second the caller predicts
    and runs its own weighted metric; a member never ignores a weight.
  * WHERE THE WORDS LIVE: a view is host words, or (`MEMBER_HOME_DEVICE`) a
    resident store of the route's device; `call.row_index` /
    `call.column_index` select rows and columns of X (and the rows of y and
    the weights) without a copy. Each needs its capability bit; without it
    the caller hands over a gathered host view.
  * `MEMBER_OP_CAPABILITIES` with a live `call.state` answers for that
    state's kind (a regressor of a family with classifiers has no
    predict_proba); with `state == 0` it answers the family's union.
  * THE 2-D y (layout 4, lane mf-search4): `y` is rows x outputs (`y.cols`;
    1 for every single-output caller, unchanged). A classifier's y holds each
    output's codes 0 .. count-1 in its column and `call.class_counts` the
    address of `y.cols` Int words, each output's class count (0 with one
    output: `call.classes` is its count). Only a kind with
    `MEMBER_CAN_MULTI_OUTPUT` is handed `y.cols > 1`; a caller's plan carries
    the counts (`MemberPlan.class_counts`) and `member_call_of` hands them on.
  * SEQUENCES (layout 3): `MemberMatrix.steps` makes a row of X `steps` x
    features (`MEMBER_CAN_STEPS`).
  * FORECASTERS (`MEMBER_CAN_FORECAST`): fit reads the series in `y`
    (observations x series) and optional regressors in `x`; predict with
    `x` not given writes `dst.rows` steps ahead (with regressors, `x.rows`
    is the horizon). No operation of its own.
  * `MEMBER_OP_OUTPUTS` WITHOUT A STATE (`member_outputs`): with
    `state == 0` the call carries what a `MEMBER_OP_NEW` would (`params`,
    `param_count`, `classes`) plus two shape words of the fit to come,
    `x.cols` (features) and `y.cols` (targets; both views have `rows == 0`
    and no address: they are shapes, not data). The family answers the width
    from those words, exactly as a state made from them and fitted on such
    data would. A family whose width is only known after a fit (a count the
    fit chooses) refuses in words, and the caller asks a fitted state
    (`member_outputs_of`). With a live state the state answers and the
    shape words are ignored.

THE LIFETIME RULE (2026-11-21, lane fx-borrow; MEMBER-ABI-V2.md item 34). The
first paragraph above ("the caller owns every addressed buffer until the call
returns") holds for every operation but FIT. Every buffer a caller hands to
`MEMBER_OP_FIT` / `MEMBER_OP_PARTIAL_FIT` (x, y, weights, row_index,
column_index) stays valid and unchanged until that state is FREEd or has
been told to own its rows, whichever the caller does last on it:
  * a kind WITHOUT `MEMBER_BORROWS_FIT` keeps no pointer into a fit buffer
    after FIT returns: the caller may free the buffers at once.
  * a kind WITH `MEMBER_BORROWS_FIT` (kind-exact: ask with a live state, or
    `member_kind_capabilities`) may read them again in PREDICT / SCORE /
    TRANSFORM of that state and in EXPORT; never after a FREE, a new FIT or
    an IMPORT of that state, and never after `MEMBER_EXPORT_OWN`.
  * `MEMBER_OP_EXPORT` with `call.flags = MEMBER_EXPORT_OWN` (`member_own`):
    the state copies every fit buffer it still reads into words it owns,
    ONCE (a second call copies nothing), and from its return reads no caller
    buffer. An exported block VIEW alone does not promise that (a family may
    hand back the borrowed words themselves): a caller that lets a state
    outlive its fit buffers (a state an estimator holds:
    bindings/member_held_door.mojo `member_held_adopt` does it for every
    caller) sends OWN first. No copy is made per fit, per fold or per call.
  * a caller that GATHERS a fit buffer (a scattered fold, a bootstrap draw)
    for a borrowing kind keeps it as long as the unit's state: freed after
    FREE for a state it does not keep, after PACK (the export, and the
    adoption's OWN) for one it keeps. For a kind that owns its state it
    frees the buffer when the fit returns.

THE DEVICE HAND-OFF (lane w29-device-io, 2026-12-12; the GPU path rule: no host step between two device steps of one
fit, transform or predict). ONE device form for a member's X and dst, the one THE FOLD X WORD already gave X
(core/fold_x_device.mojo): a MEMBER_HOME_HANDOFF view, `data` the id of a slot of the x_prep store of the route's
image (the store every GPU image ships), float32 rows x cols row-major. The helper of every carrier and member is
core/member_device_io.mojo (`member_handoff_new` / `_free`, `member_x_word`, `member_device_x` / `_dst`).
  * WHO MAY BE HANDED ONE: only a kind whose live state answers the bit of that operation group on that route
    (MEMBER_DEVICE_X_FIT, _X_PREDICT, _X_TRANSFORM for X; MEMBER_DEVICE_DST_TRANSFORM, _DST_PREDICT for dst). A kind
    without the bit is handed host views as before; the carrier keeps that step on the host and NAMES it (a Pipeline
    fit notice MEMBER_NOTICE_HOST_STEP, core/member_notices.mojo), so the remaining host steps are visible.
  * READING X: the member passes `member_x_word(call.x)` (= fold_x_word(slot)) where it passes a fold word today; its
    entry's own upload enqueues ONE device-to-device copy (`fold_x_fill`), or reads the slot in place. The slot's
    words are complete when the member gets the id (whoever wrote it synchronized its context before returning).
  * WRITING dst: the CALLER makes the slot (`member_handoff_new`, rows x cols, sized by MEMBER_OP_OUTPUTS) and hands
    it as `call.dst`; the member's entry writes it where it downloaded a host dst (`fold_x_emit`: one device copy
    into the slot, then the entry synchronizes, as every entry already does before it returns). No member allocates
    or frees a hand-off slot.
  * LIFETIME: the caller owns every hand-off slot it made, from `member_handoff_new` until its `member_handoff_free`,
    across any number of calls (a view outlives the call that wrote it). It frees a slot only after every call that
    reads it returned (the store's free synchronizes its context; AGENTS.md part 6: a buffer a view still reads is
    kept alive). A FIT never keeps the slot id of a hand-off X: a kind that keeps its fit's rows (MEMBER_BORROWS_FIT
    over host rows) answers MEMBER_DEVICE_X_FIT only where a fit given a slot copies the rows into a slot of the state's
    own (one device copy; audit w1042a), and a kind without the bit is handed a host block (THE LIFETIME RULE above). So
    a carrier frees its fit blocks when the fit returns. The id carries a generation (core/device_store.mojo), so a slot
    read after its free is refused.
  * BITS: a slot holds the bytes a host block would hold (a byte copy each way), so a chain run on hand-off views
    gives the bits of the same steps run by hand on host blocks.

SERIAL BY NATURE: publication and resolution are metadata operations with no
independent units. The member operations themselves are the family's RUN and
parallel inside as that family is; a caller runs independent members (folds,
candidates, bagged members) on its own workers, one `MemberCall` per worker.
"""
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import EntryRef, entry_ref_call, entry_ref_unresolved
from core.device_work_lock import DeviceWorkHold
from core.member_families import (
    MEMBER_OPERATION_COUNT, MEMBER_FAMILIES_LIMIT, member_table, member_table_resolve, member_family_name,
    MEMBER_FAMILY_ENSEMBLE,
)
from core.native_descriptor_abi import NativeDescriptorCall
# THE DTYPE WORDS (moved unchanged to the leaf core/member_dtypes.mojo, 2026-12-14), imported back so every importer of
# this module finds them here as before
from core.member_dtypes import (
    MEMBER_COLS_ZERO_WIDTH, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BF16, MEMBER_U32,
    MEMBER_I8, MEMBER_C64, MEMBER_C128, MEMBER_ESTIMATOR, MEMBER_NONE, MEMBER_DATETIME_NS, MEMBER_DTYPE_MASK,
    MEMBER_F16, MEMBER_BOOL, MEMBER_I16, MEMBER_U16, MEMBER_U64, MEMBER_BOOL32, MEMBER_DATETIME, MEMBER_TIMEDELTA,
    member_dtype_bytes,
)

#: The layout of `MemberCall` / `MemberMatrix`. Bump it, and the schema
#: `MEMBER_ABI` (core/member_families.mojo), on any change of `MemberCall`,
#: `MemberMatrix`, `DeviceRoute` or the operation codes.
#: 3 (2026-11-21): `MemberMatrix.steps`.
#: 4 (2026-11-23, lane mf-search4): THE 2-D y, `MemberCall.class_counts` after `classes` (and
#: `MemberPlan.class_counts`): one y layout for every caller, `y.cols` outputs.
#: Words APPENDED to the end of `MemberCall` (round 5: out_dtype, scope, pin, devices, device_count; round 6:
#: pin_kept; lane mf-img3: groups; lane mf-left4: eval_x, eval_y, pairs, pairs_weight, cat_keys,
#: eval_cat_keys; lane mf-hostent5: permutation; lane mf-tail5: y_given; lane vdf-scope-pins: y_pin, y_pin_kept,
#: weights_pin, weights_pin_kept; lane nn1b / integ2: out_states, out_state_count) do not
#: bump it: every image of one build compiles this file, and a member that does not read them is unchanged.
comptime MEMBER_CALL_LAYOUT = 4

comptime MEMBER_OP_CAPABILITIES = 0       # result word: the mask of MEMBER_CAN_* (of call.state's kind, or the family's union)
comptime MEMBER_OP_NEW = 1                # params -> call.state (an unfitted member state)
comptime MEMBER_OP_FREE = 2               # call.state is released; a later use is refused
comptime MEMBER_OP_FIT = 3                # x, y, weights (rows 0: none), classes -> the state is fitted; call.fit_output: also dst
comptime MEMBER_OP_PREDICT = 4            # x -> dst
comptime MEMBER_OP_PREDICT_PROBA = 5      # x -> dst (rows x classes)
comptime MEMBER_OP_DECISION = 6           # x -> dst
comptime MEMBER_OP_SCORE = 7              # x, y, weights -> call.value (the family's default score)
comptime MEMBER_OP_OUTPUTS = 8            # call.flags = MEMBER_OP_* asked -> call.out_cols (columns of dst per row), call.classes
comptime MEMBER_OP_TRANSFORM = 9          # x -> dst
comptime MEMBER_OP_INVERSE_TRANSFORM = 10 # x -> dst
comptime MEMBER_OP_PARTIAL_FIT = 11       # x, y, weights, classes -> the state has seen one more batch
comptime MEMBER_OP_PREDICT_STD = 12       # x -> dst (the predictive standard deviation, one column)
comptime MEMBER_OP_SCORE_SAMPLES = 13     # x -> dst (one value per row)
comptime MEMBER_OP_EXPORT = 14            # call.block -> call.dst = a view the state owns; call.out_cols = its block count
comptime MEMBER_OP_IMPORT = 15            # call.block, call.x = its words -> copied in; MEMBER_IMPORT_DONE: the state is fitted
#: get_feature_names_out (decision (a); audit-a3-rust SN3): answered by the core (core/member_names.mojo), NEVER
#: dispatched to a member; the same word as core/member_schema_types.mojo SCHEMA_OP_NAMES (capi MOJOLEARN_OP_NAMES)
comptime MEMBER_OP_NAMES = 64
#: MEMBER_COLS_ZERO_WIDTH (an OUTPUTS answer of zero columns) is in core/member_dtypes.mojo, imported back below.

comptime MEMBER_CAN_FIT = 1
comptime MEMBER_CAN_PREDICT = 2
comptime MEMBER_CAN_PREDICT_PROBA = 4
comptime MEMBER_CAN_DECISION = 8
comptime MEMBER_CAN_SCORE = 16
comptime MEMBER_CAN_TRANSFORM = 32
comptime MEMBER_CAN_INVERSE_TRANSFORM = 64
comptime MEMBER_CAN_PARTIAL_FIT = 128
comptime MEMBER_CAN_PREDICT_STD = 256
comptime MEMBER_CAN_SCORE_SAMPLES = 512
comptime MEMBER_CAN_EXPORT = 1024
comptime MEMBER_CAN_IMPORT = 2048
comptime MEMBER_CAN_SAMPLE_WEIGHT = 4096     # fit reads call.weights
comptime MEMBER_CAN_WEIGHTED_SCORE = 8192    # score reads call.weights
comptime MEMBER_CAN_DEVICE_VIEWS = 16384     # reads and writes MEMBER_HOME_DEVICE views of its route's device
comptime MEMBER_CAN_ROW_INDEX = 32768        # reads call.row_index
comptime MEMBER_CAN_COLUMN_INDEX = 65536     # reads call.column_index
comptime MEMBER_CAN_COEF = 131072            # exports MEMBER_BLOCK_COEF
comptime MEMBER_CAN_IMPORTANCES = 262144     # exports MEMBER_BLOCK_FEATURE_IMPORTANCES
comptime MEMBER_CAN_CLASSIFIER = 524288      # y is class codes; fit reads call.classes
comptime MEMBER_CAN_MULTI_OUTPUT = 1048576   # y may have more than one column
comptime MEMBER_CAN_STEPS = 2097152          # reads x.steps: each row of X is steps x features (a sequence member)
comptime MEMBER_CAN_FORECAST = 4194304       # fits a series in y; predict without x writes dst.rows steps ahead
comptime MEMBER_CAN_TEST_ROWS = 8388608      # its entry refuses non-finite X / y / weights itself: the caller makes no finite scan
comptime MEMBER_CAN_SCOPE = 16777216         # reads call.scope / call.pin: keeps a pinned host X resident in the caller's scope
#: KIND-EXACT and route-exact (answered with `call.state != 0`). Every FIT /
#: PREDICT / TRANSFORM this kind publishes on this route splits its work over
#: `call.devices[0 .. device_count)` exactly as the family's plain owner does
#: under the same bound device plan (core/device_plan.mojo): same split, same
#: order, same bits. With `device_count == 0` it runs on the one device of
#: `route`, as every member does. A kind that ignores `call.devices` never
#: sets it. A caller holding a device tuple of more than one device hands a
#: member only a kind with this bit (else its plain owner call, as before);
#: with one device the bit is not asked at all.
comptime MEMBER_CAN_DEVICE_PLAN = 33554432   # splits over call.devices as its plain owner does under the bound plan
#: A fitted state carries FIT NOTICES: the warnings its family's own fit door
#: raises at fit, kept as words by FIT and exported BY NAME as
#: `MEMBER_BLOCK_NOTICES` (never in a `MEMBER_BLOCK_BY_INDEX` walk, never
#: imported). Every caller takes them once per fitted unit and raises them on
#: the public thread, in the door's words and category, whether or not it packs
#: the unit (core/member_notices.mojo, bindings/member_fit_notices_pack.mojo).
#: A family without the bit is never asked: one mask test per unit.
comptime MEMBER_CAN_NOTICES = 134217728      # 2^27 (2^26 is MEMBER_BORROWS_FIT)

#: KIND-EXACT (answered with `call.state != 0`; the family's union with 0).
#: A fitted state of this kind keeps a pointer into a buffer its FIT was
#: handed (x, y, weights or an index) after FIT returns: THE LIFETIME RULE in
#: the module note. Not a "can": a property the caller must honor. A kind
#: with the bit answers `MEMBER_OP_EXPORT` + `MEMBER_EXPORT_OWN`.
comptime MEMBER_BORROWS_FIT = 67108864       # the fitted state reads its FIT buffers after FIT returned

#: KIND-EXACT (answered with `call.state != 0`; the family's union with 0).
#: THE GIL RULE (MEMBER-ABI-V2.md). Not a "can": the caller's MODE.
#:   * WITH the bit: every member operation of this kind has been traced to
#:     its kernel entries and may be called from several threads at once on
#:     threads that hold NO GIL: it never releases or takes the GIL, touches
#:     no CPython, and every registry, session table and shared workspace it
#:     reaches has its own lock. The caller runs it on its parallel workers
#:     with the GIL released by the coordinator. Called with the GIL held
#:     (PACK, admit) it runs through and releases nothing.
#:   * WITHOUT it (every kind until its trace is recorded): the caller makes
#:     each member call ONE AT A TIME ON THE PUBLIC THREAD WITH THE GIL HELD.
#:     The member's route entries may release the GIL inside around their
#:     heavy work, as they do for the family's own door, and may rely on the
#:     GIL to serialize their registries. Never on a worker, never under a
#:     release of the caller.
#: A caller reads it where it already asks the kind's mask (one question per
#: member class at UNPACK, or of the held state); a family whose union lacks
#: it is not asked. A caller that does not read it must take the second mode.
comptime MEMBER_GIL_FREE = 268435456         # 2^28: safe on parallel workers with no GIL (traced; own locks)
#: THE SERIAL MODE THAT RELEASES AS THE DOOR DOES (lane fx-gil round 3;
#: kind-exact, appended, layout unchanged). A kind WITHOUT `MEMBER_GIL_FREE`
#: is called one member operation at a time on the public thread, never on a
#: worker. With `MEMBER_GIL_DOOR` the caller RELEASES the GIL around each of
#: those calls (other Python threads run during the fit), which is what the
#: family's own door does around the same work; without it the caller holds
#: the GIL through the call. A publisher sets it only when (1) no member
#: operation of the kind touches CPython, (2) every RUN function a member
#: operation calls is one the family's door calls inside its own GIL
#: release (so two Python threads already run it at once, and against the
#: door's GIL-held steps), and (3) what the member adds around those calls
#: (its state store) has its own lock. It claims nothing about workers: the
#: kind stays serial until its trace earns `MEMBER_GIL_FREE`. A caller that
#: does not read it holds the GIL (the safe reading). Per family:
#: fx-gil-RESULT.md, "serial mode".
comptime MEMBER_GIL_DOOR = 536870912         # 2^29: serial on the public thread, GIL released by the caller as by the door
#: KIND-EXACT (answered with `call.state != 0`, or the NEW words; the
#: family's union with 0). Appended 2026-11-23 (lane mf-tail5), layout
#: unchanged. This kind's FIT reads `call.y_given` (THE GIVEN y, at the
#: field): a REGRESSOR whose own splitter is stratified (it stratifies on
#: the targets' values, as the splitter door does with the y it was given),
#: or a META regressor holding a member that reads it. Not a "can": a
#: caller that HAS the given y hands it to a member with the bit (gathering
#: it with a drawn member's rows); to a member without it, never (no
#: gather is made for a member that does not read it).
comptime MEMBER_READS_Y_GIVEN = 1073741824   # 2^30: fit reads call.y_given (the targets as the caller was given them)
# lane mf-member8 (round b): the kind's fit reads no target (scikit-learn's `fit(X, y=None)` ignores y): a
# caller admits y only as its own fit validates it (RFE: check_X_y(multi_output=True)) and hands no y view.
comptime MEMBER_IGNORES_Y = 2147483648       # 2^31
#: KIND-EXACT (audit w1055a; a CAPABILITY bit, never a call flag: the call word's 2^49 is each family's own). The kind's
#: fit reads a target when it is given one and is a whole fit without (UMAP, supervised or not): a composition fitted with
#: no y (Pipeline.fit(X)) refuses only for a step with neither this bit nor MEMBER_IGNORES_Y.
comptime MEMBER_Y_OPTIONAL = 562949953421312  # 2^49 (capability)
#: STATE-EXACT, asked of a fitted classifier of one output (audit w1069a; CAPABILITY bits, never call flags: the call
#: word's 2^50 and 2^51 are each family's own). PREDICT's class codes are what x_metrics/split.mojo `largest_code_unit`
#: reads off the float32 rows of another operation: 1 for a number above zero where they are one column, else the first of
#: the largest. The rows are DECISION's or PREDICT_PROBA's, as a hand-off dst holds them. A hand-off slot holds no class
#: codes (MEMBER_DEVICE_DST_PREDICT), so a caller that reads the codes on the device alone (a search's scorers) asks those
#: rows into a slot and reads the codes off them there. Answered only where the codes are decided on those very words.
comptime MEMBER_CODES_OF_DECISION = 1125899906842624  # 2^50 (capability)
comptime MEMBER_CODES_OF_PROBA = 2251799813685248     # 2^51 (capability)
# ---- capability-mask bits above 2^31 (audit-p3-m-prep SN1, wired by lane W1C-CORE). These are bits of the
# CAPABILITIES answer (the state's mask), never of `call.flags` (where 2^32 / 2^33 / 2^34 are family-local or
# MEMBER_PAIRED: another word). core/prep_member.mojo PREP_LABELS_ANY / PREP_Y_AS_GIVEN / PREP_LABEL_TRANSFORMER
# mirror them.
comptime MEMBER_LABELS_ANY = 4294967296          # 2^32: fit takes any number as a class (no "continuous" refusal; inf a class, NaN refused): kind 18's C-form LabelEncoder / MultiLabelBinarizer
comptime MEMBER_Y_AS_GIVEN = 8589934592          # 2^33: fit reads y as the caller gave it, no float32 cast: TargetEncoder
comptime MEMBER_LABEL_TRANSFORMER = 17179869184  # 2^34: TRANSFORM's y labels looked up, INVERSE_TRANSFORM's codes decoded: kind 18's C form
#: THE ONE GENERAL "READ AS GIVEN" PAIR (audit-p3-n-prophet X1 = audit-p3-n-surv SN-ASGIVEN = audit-p3-n-sigspec X1;
#: lane W2-CORE): a kind that answers MEMBER_X_AS_GIVEN (with MEMBER_Y_AS_GIVEN for y) gets X at every core cast site
#: (core/member_host_door.mojo `_fit_steps`, `_apply`, `_score_composed`) exactly as the caller gave it (dtype word,
#: layout, stride) and admits or converts it itself with a core body (core/admitted_input.mojo admitted_cast_f32 /
#: admitted_cast_f64). No family list: ProphetForecaster's time column, Pelt's float64 signal, the survival kinds, the
#: splitters, the biomedical time-varying fit opt in through their kind-exact CAPABILITIES answer.
comptime MEMBER_X_AS_GIVEN = 34359738368         # 2^35 (capability): X reaches the member as the caller gave it (no float32 cast; the member admits its dtype)
#: lane doors-data D5 (capability, never a call flag; the same number as the call flag MEMBER_Y_UNTESTED, another
#: word): X may be FINGERPRINT WORDS (the k-NN member form on the 'tanimoto' / 'jaccard' / 'minmax' metrics): the C
#: entry takes an X described as uint8 / int8 / bool / int16 / uint16 / uint32 / uint64 by pointer (capi
#: `_strided_in`; the deleted door fingerprint_input_unpack.mojo `fp_input` read the words as their bytes), never
#: converted to float32; the core's cast passes those dtypes through to the member
comptime MEMBER_X_FP_WORDS = 68719476736  # 2^36
#: lane core10 (wave 6 item 5, TWO-STATE CALLS; capability, with MEMBER_GIL_FREE): the kind's calls run off the process
#: lock under the state's OWN core lock; a call that names other states (ESTIMATOR / ESTIMATOR_LIST / TENSORS / TREE
#: values) takes the process lock, then every named state's lock in ascending handle order (core/process_lock.mojo
#: "TWO-STATE CALLS", mirrored there as PROCESS_LOCK_STATE_LOCKED). Carried by a kind no other state keeps a handle
#: of and that keeps none of another's (Generator, Sequential: the design in core10-RESULT.md "Item 5")
comptime MEMBER_STATE_LOCKED = 137438953472  # 2^37
#: fix-csmoke audit (a CAPABILITY bit, never a call flag; the call word's 2^38 is MEMBER_SEEDS_LENT, another word): THE FIT
#: HOLDS ITS OWN OUTPUT. A kind whose fit output is not its fitted state's operation over the training rows
#: (TargetEncoder's cross-fitted encoding, IterativeImputer's last imputation round) and whose width only its fit
#: decides: given a FIT with `fit_output` and NO dst (`dst` not given) and `result_sink` set, it appends that output as
#: ONE rank-2 field (core/sparse_result.mojo `dense_f32_result`) to the caller's result list instead of writing a dst.
#: The C root's fit output asked with no dst (capi/mojolearn_core_capi.mojo `_fit_output_result`) then fits ONCE. A
#: kind without it whose width its fit decides is fitted once and its operation run on the fitted state
comptime MEMBER_FIT_OUTPUT_HELD = 274877906944  # 2^38 (capability)
#: lane w1027 (a CAPABILITY bit, never a call flag: the call word's 2^48 is each family's own; KIND-EXACT and
#: ROUTE-EXACT, as the device hand-off bits below): THE FIT MAKES ITS OUTPUT'S SLOT. A kind with
#: MEMBER_FIT_OUTPUT_HELD whose fit computes that output on the device: given a FIT with `fit_output` TRANSFORM and a
#: dst that is a hand-off view of NO slot (`home` MEMBER_HOME_HANDOFF, `data` MEMBER_SLOT_UNMADE, `rows` the fit's
#: rows, `cols` 0: core/member_device_io.mojo `member_slot_unmade`), it makes a slot of the hand-off store once it
#: knows the width, leaves its own training output there (float32 rows x cols; none of those words comes to the host)
#: and answers the slot in `call.dst` (`data` the slot, `cols` the width) with `call.out_cols`. The CALLER owns the
#: slot from the member's return (core/member_device_io.mojo `member_handoff_adopt`, freed as any hand-off slot); a
#: fit that raises after making it frees it itself. A fit whose output has no word (rows x cols 0) answers `data`
#: MEMBER_SLOT_UNMADE with its `cols`. Asked only by a carrier whose next step reads that block on the device
#: (core/member_chain.mojo `member_fit_slotted`); every other caller keeps the host result of MEMBER_FIT_OUTPUT_HELD.
comptime MEMBER_FIT_OUTPUT_SLOT = 281474976710656  # 2^48 (capability)
#: the `data` word of a hand-off dst whose slot the fit makes (MEMBER_FIT_OUTPUT_SLOT; a slot id is never negative)
comptime MEMBER_SLOT_UNMADE = -1
#: THE DEVICE HAND-OFF (lane w29-device-io, 2026-12-12; module note "THE DEVICE HAND-OFF"). Capability bits, never call
#: flags (the call word's 2^39 .. 2^43 are MEMBER_PREF_LENT, RFE / GBDT family flags, MEMBER_CW_GIVEN_BALANCED,
#: MEMBER_X_FOLD_GIVEN and MEMBER_VALUES_GIVEN: another word). KIND-EXACT and ROUTE-EXACT: asked of a live state on
#: the route its calls use (a family answers them only where its entries read and write THE FOLD X WORD, the x_prep
#: store of its route's image). Each bit names an operation group whose view may be MEMBER_HOME_HANDOFF; a member
#: without a bit is never handed one there (the carrier keeps that step on host views and reports it).
comptime MEMBER_DEVICE_X_FIT = 549755813888            # 2^39: FIT reads a hand-off X
comptime MEMBER_DEVICE_X_PREDICT = 1099511627776       # 2^40: PREDICT / PREDICT_PROBA / DECISION / SCORE / SCORE_SAMPLES read a hand-off X
comptime MEMBER_DEVICE_X_TRANSFORM = 2199023255552     # 2^41: TRANSFORM reads a hand-off X
comptime MEMBER_DEVICE_DST_TRANSFORM = 4398046511104   # 2^42: TRANSFORM (and a FIT's fit_output TRANSFORM) writes a hand-off dst
comptime MEMBER_DEVICE_DST_PREDICT = 8796093022208     # 2^43: PREDICT / PREDICT_PROBA / DECISION write a hand-off dst
# (audit w1027a, of MEMBER_DEVICE_DST_PREDICT above) A hand-off dst is FLOAT32 ROWS, whatever the operation: a member
# writes there only an answer that is float32 rows (values, a float32 vote, scores), device to device where its route
# computes it on the device, else by ONE counted upload (core/member_device_io.mojo `member_handoff_write_view`). An
# answer of another kind (a classifier's class codes, int64 values) is REFUSED in words, never written as other words
# into the slot, which every reader would take for numbers; a caller hands a slot only for an operation whose OUTPUTS
# it reads as float32 or float64 (the forests: ensemble/forest_member_run.mojo `_predict_handed`; the explainers ask
# so, xtrees/agnostic_values_run.mojo `AgnMember.out_handed`).
#: THE MEMBER'S OWN PROBABILITY TYPE (2026-12-15; a capability bit of the CAPABILITIES answer, never a call flag: the
#: call word's 2^44 is family-local, GBDT's text-fit request). A kind whose PREDICT_PROBA answers float64 in OUTPUTS
#: (scikit-learn's public dtype) while it COMPUTES the probabilities in float32 (the forests and trees: a float32 vote,
#: then one widening pass) writes a float32 dst as exactly those float32 words, with no widening and no narrowing. A
#: composition (Voting, Stacking, Bagging, Calibrated, MultiOutput: ensemble/ensemble_member.mojo `_nested_outputs`)
#: then sizes the member's probability buffer float32, read once per fit where it records the member's OUTPUTS dtype,
#: so a nested member's call skips the member's widening pass and the vote's narrowing pass (same values: widening a
#: float32 and narrowing it back is exact). A kind without the bit is asked in its OUTPUTS dtype, as before.
comptime MEMBER_PROBA_F32_EXACT = 17592186044416       # 2^44
#: THE DEVICE HAND-OFF of a predicting method served as a FAMILY QUERY (lane w833; with MEMBER_DEVICE_X_PREDICT): the
#: schema's `predict` of the causal learners, the conformal wrappers and the mixed models is a PREDICT query, whose X may
#: be a hand-off view too. A kind without the bit is handed one at its plain operations only.
comptime MEMBER_DEVICE_X_QUERY = 35184372088832        # 2^45
#: KIND-EXACT, on every column. Not a "can": a property the caller must honor (lane w839). A prediction reads its rows
#: TOGETHER (a hidden Markov model: one sequence; a mixed-effects model: records grouped by subject), so a row's answer
#: changes with the rows beside it and copies of X stacked in one call are not the copies' answers: a caller with
#: several copies makes one call each. A meta-estimator or a conformal wrapper answers it for the models it holds.
#: A transform or a draw that is joint over the call says it too (audit w994a): NMF and MiniBatchNMF (one start and one stop
#: for all rows), an IterativeImputer that samples its posterior and a DummyClassifier that draws (by the row's number).
comptime MEMBER_ROWS_TOGETHER = 70368744177664         # 2^46 (the call word's 2^46 is another word)
#: KIND-EXACT, on every column (lane w938a): FIT and TRANSFORM take a table X whose columns may hold texts, read from its
#: category keys (`MemberCall.x_text`): OneHotEncoder, OrdinalEncoder, TargetEncoder, and a Pipeline whose first step has
#: the bit, a FeatureUnion and a ColumnTransformer, which hand each step the keys of its columns. Any other member's table
#: is numbers (GradientBoosting and an imported CatBoost model read the keys by their own rule).
comptime MEMBER_X_TEXTS = 140737488355328              # 2^47 (the call word's 2^47 is each family's own)
#: STATE-EXACT, on every column (lane w1085; a CAPABILITY bit, never a call flag: the call word's 2^52 is each family's
#: own). The state reads each column's KIND off a table X (a HistGradientBoosting made with
#: categorical_features='from_dtype'), so the admission keys an Arrow dictionary of numbers and marks it categorical
#: (core/admission_table.mojo TABLE_INFO_CATEGORICAL). For a state without the bit such a column is its numbers, and no
#: key is made for it.
comptime MEMBER_X_KINDS = 4503599627370496             # 2^52 (capability)
#: THE DEVICE HAND-OFF of a supervised fit's y (lane w1090; a CAPABILITY bit, never a call flag: the call word's 2^56 is
#: each family's own; KIND-EXACT and ROUTE-EXACT as the MEMBER_DEVICE_* bits above, and only beside MEMBER_DEVICE_X_FIT).
#: FIT takes `call.y` as a hand-off view too, beside a hand-off X: n x 1 words, float32 targets (`dtype` MEMBER_F32), or a
#: classifier's int32 class codes 0 .. classes-1 (MEMBER_I32), each class of which its rows hold: the C door codes the
#: caller's labels on the device (core/member_handed_y.mojo). The member reads THE FOLD X WORD of the slot where it reads
#: y's address (core/member_device_io.mojo `member_handoff_enter`); a fit that reads y on the host in some setting (a class
#: weight, a row weight, several targets) brings it home itself, once and counted (`member_y_home`). It keeps nothing of
#: the slot, as of X's. A kind without the bit is never handed one: its caller gives it a host y.
comptime MEMBER_DEVICE_Y_FIT = 72057594037927936       # 2^56 (capability)
#: THE DEVICE HAND-OFF of a fit's sample weights (lane w1090c; a CAPABILITY bit, never a call flag: the call word's 2^57 is
#: each family's own; KIND-EXACT and ROUTE-EXACT, and only beside MEMBER_DEVICE_X_FIT). FIT takes `call.weights` as a
#: hand-off view too: n x 1 float32 words, admitted on the device by the C door in the words of the host admission (a NaN
#: or an infinity, a negative weight, all zero: core/member_handed_y.mojo `handed_weights`). The member reads THE FOLD X
#: WORD of the slot where it reads the weights' address (`member_handoff_enter`), and keeps nothing of the slot. A setting
#: whose fit reads the weights on the host brings them home itself, once and counted (core/member_device_io.mojo
#: `member_w_home`). A kind without the bit is never handed one: the session gives it host weights.
comptime MEMBER_DEVICE_W_FIT = 144115188075855872      # 2^57 (capability)
#: KIND-EXACT, on every column (lane w1095; a CAPABILITY bit, never a call flag: the call word's 2^53 is each family's
#: own). FIT and every operation that reads X take the core's CSR block (MEMBER_X_CSR below) in the place of dense rows, and
#: test its stored values themselves; FIT keeps nothing of it once it returned, whatever MEMBER_BORROWS_FIT says of dense
#: rows: LogisticRegression, LinearSVC, LinearSVR, TfidfTransformer, a search whose every candidate has the bit
#: and a Pipeline whose first fitted step has it. A Pipeline hands a step with the bit the CSR that the step before it
#: answers (core/member_chain.mojo), and a search draws its folds' rows as CSR blocks (core/member_csr_x.mojo). A kind that
#: reads an operation's X on the device too (MEMBER_DEVICE_X_FIT, _PREDICT) reads a block whose arrays are in slots there.
#: Every block of this form has its rows' columns ascending and no place twice: made so once, where X is admitted.
comptime MEMBER_CAN_X_CSR = 9007199254740992           # 2^53 (capability)
#: KIND-EXACT, on every column (audit w1095a; a CAPABILITY bit, never a call flag, as those above). FIT and every operation
#: that reads X take a list of documents (core/member_csr_x.mojo FORM_DOCUMENTS) and no matrix: CountVectorizer,
#: TfidfVectorizer, HashingVectorizer as steps, a Pipeline whose first fitted step has the bit and a search whose every
#: candidate has it. FIT keeps no address of a text once it returned.
comptime MEMBER_X_DOCUMENTS = 18014398509481984        # 2^54 (capability)
#: KIND-EXACT and ROUTE-EXACT (audit w1095a; a CAPABILITY bit, never a call flag). A TRANSFORM (and a FIT asked for that
#: output) that answers a CSR leaves its three arrays in hand-off slots when its dst is core/member_csr_x.mojo
#: `CsrSlots.dst`'s: the next step reads them on the device and only the number of entries comes home.
comptime MEMBER_DEVICE_DST_CSR = 36028797018963968     # 2^55 (capability)

#: `call.out_dtype` after MEMBER_OP_OUTPUTS: the member did not say.
comptime MEMBER_DTYPE_UNSAID = -1
#: `call.scope` when the caller runs in no resident scope (the value of
#: core/arena_state.mojo `ARENA_HANDLE_NONE`).
comptime MEMBER_SCOPE_NONE = -1

#: What a caller needs of a member, as masks for `MemberRef.has`,
#: `member_require` and `member_admit_serving`: a predictor (classifier,
#: regressor, clusterer with predict) or a transformer (a Pipeline step, a
#: decomposition or scaler under a search). A caller adds the bits of what
#: else it will ask (score, predict_proba, sample weights, index views).
comptime MEMBER_NEEDS_PREDICTOR = 3      # MEMBER_CAN_FIT | MEMBER_CAN_PREDICT
comptime MEMBER_NEEDS_TRANSFORMER = 33   # MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM

#: Fitted-state blocks (`MEMBER_OP_EXPORT` / `MEMBER_OP_IMPORT`). The shared
#: names mean the same in every family; a family's own blocks start at
#: `MEMBER_BLOCK_FAMILY` and are listed in its member file's docstring.
comptime MEMBER_BLOCK_COEF = 1                 # float32, outputs (or classes, or 1) x features
comptime MEMBER_BLOCK_INTERCEPT = 2            # float32, 1 x outputs (or classes, or 1)
comptime MEMBER_BLOCK_FEATURE_IMPORTANCES = 3  # float32, 1 x features
comptime MEMBER_BLOCK_SCALARS = 4              # float64 words in the family's documented order
comptime MEMBER_BLOCK_NOTICES = 5              # float64 notices x MEMBER_NOTICE_WORDS (core/member_notices.mojo); rows 0: none
#: THE FIT HISTORY (lane w530-t11, 2026-12-20; core/member_history.mojo): float64 iterations x columns, row i the
#: values the fit's loop had on the host at the end of iteration i + 1 (column 0 the objective its stopping test
#: reads), kept only when the estimator was made with store_history=True; rows 0 otherwise. In the save walk of
#: every family that keeps one, so a loaded model has it. Read by name as `history_` (and the always-on names a
#: reference documents: GaussianMixture's lower_bounds_, FactorAnalysis's loglike_).
comptime MEMBER_BLOCK_HISTORY = 6
comptime MEMBER_BLOCK_FAMILY = 64
#: THE FITTED SHAPE as a block (lane SFIX-CORE, 2026-12-06): int64 1 x 3 [features, outputs, classes] of a state made by
#: name whose family has no fitted-shape reading of its own (core/member_host_surface.mojo `member_host_shape_from_fit`:
#: the shape its last fit saw, kept in its record). Served by the C library's export / import entries
#: (capi/mojolearn_core_capi.mojo `_shape_carried`), NEVER sent to a member: index 0 of such a state's walk by index, so
#: a SAVE carries the shape and a RESTORE gives it back (an imported state of those families had no shape:
#: n_features_in_, the labels' restore and every shape read were refused in words). No member uses this name.
comptime MEMBER_BLOCK_FITTED_SHAPE = 63

#: `call.flags` of MEMBER_OP_NEW (lane w714): the state is made by a model file's load, whose blocks replace what the
#: construction makes. A layer made with random_state=None then takes no draw from the process's default sequence
#: (core/default_stream.mojo), so a load moves no later draw and runs on any thread. Set by core/member_host_door.mojo
#: `_new_made` for family NN_LAYER only; 0 for every other construction.
comptime MEMBER_NEW_LOADED = 1
#: `call.flags` of MEMBER_OP_EXPORT: `call.block` is an index 0 .. count-1
#: (the block's name comes back in `call.block`), for a PACK that walks them.
comptime MEMBER_BLOCK_BY_INDEX = 1
#: `call.flags` of MEMBER_OP_EXPORT, alone (no block is read or answered):
#: the state copies every FIT buffer it still borrows into words it owns,
#: once, and reads no caller buffer afterwards (THE LIFETIME RULE). Sent only
#: to a kind with `MEMBER_BORROWS_FIT` (`member_own` asks first).
comptime MEMBER_EXPORT_OWN = 4
#: `call.flags` of MEMBER_OP_IMPORT: this was the last block; check the
#: state is complete and mark it fitted (`call.classes` = its class count).
comptime MEMBER_IMPORT_DONE = 2
#: `call.flags` of MEMBER_OP_IMPORT (lane w4-core-owed, THE SETTABLE ATTRIBUTE): `call.block` is a block a schema
#: attribute marked settable reads (its param "settable"), `call.x` its words with the new values written at the
#: attributes' places (a None value: no words); the LIVE state takes them, checked in its own words, or refuses with
#: nothing changed. Sent by core/member_host_params.mojo `_set_live`, only to a kind whose schema marks the param
#: (a member that takes it: transformer/causal_member.mojo, mamba/nn_block_member.mojo), and (lane w14-core item 2) by
#: core/member_schema_run.mojo `schema_attribute_assign` for a fitted attribute the schema marks "assignable": `call.x`
#: the whole block at its fitted shape, into a FITTED state, which replaces that block and stays fitted (scikit-learn's
#: `est.components_ = a`; a member that tells an assignment by "fitted and not MEMBER_IMPORT_DONE" reads it the same).
comptime MEMBER_IMPORT_SET = 8
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT / MEMBER_OP_SCORE /
#: MEMBER_OP_TRANSFORM: the caller has NOT tested X for non-finite values
#: (its admission deferred the test, as the estimator's public door does).
#: The member tests X exactly where that door's entries do: in the entry
#: that uploads X on a route whose entry tests (its status word), else once
#: on the host where the door scanned, and refuses with the entry wording
#: "X contains NaN or infinity" (the caller's UNPACK maps it to the public
#: words, bindings/admitted_input_run.mojo `admitted_finite_entry_refuse`).
#: 0 (the default; every caller that admitted X finite): no test, no scan.
comptime MEMBER_X_UNTESTED = 4
#: `call.flags` of MEMBER_OP_FIT / PREDICT / PREDICT_PROBA (lane w1101): the caller TESTED the whole X these rows are taken
#: from and found a value that is not finite (a meta-estimator's proof, an explainer's admission). Read by the trees and
#: forests alone: a fit keeps its nodes' missing sides though its own rows hold no NaN, and a prediction looks its rows
#: over for one. 0 (every call over an X without such a value, and every caller that tested nothing).
comptime MEMBER_X_NONFINITE = 576460752303423488  # 2^59
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT / MEMBER_OP_SCORE
#: (appended, lane typed-core-L1 wave 4): X's float32 words are COLUMN-major
#: (F order: element (r, c) at `data + 4 * (c * rows + r)`), as the
#: estimator's public door admitted them for an entry that reads F order
#: (the coordinate-descent pair). Only a kind that documents it reads it; 0
#: (the default, every existing caller): row-major as `dense_host` says.
comptime MEMBER_X_F_ORDER = 8
#: `call.flags` of MEMBER_OP_FIT (appended, lane typed-core-L1 wave 4b; values
#: 64 and 128 are this lane's): the caller already admitted `weights` as the
#: estimator's public door does (finite, one per row, any class weight already
#: multiplied in); the member neither scans them nor applies a class-weight
#: tail again. 0 (the default, every existing caller): the member tests them.
comptime MEMBER_W_TESTED = 64
#: `call.flags` of MEMBER_OP_PREDICT_PROBA (appended, lane typed-core-L1 wave
#: 4b): `dst` receives log(p) (predict_log_proba) from the same fused entry
#: the probabilities come from. Only a kind that documents it reads it; 0 (the
#: default): the probabilities.
comptime MEMBER_PROBA_LOG = 128
#: `call.flags` of MEMBER_OP_EXPORT (appended, lane typed-core-L1 wave 4c; the
#: value 16777216 is this lane's): a block the state keeps as one byte a
#: element (0 / 1 flags, e.g. an outlier mask) is handed as THOSE bytes
#: (`dst.dtype` MEMBER_U8) instead of the int32 words made from them, so a
#: PACK that reads each flag once makes no widened copy. Only a kind that
#: documents it reads it; 0 (the default, every existing caller): int32 words.
comptime MEMBER_EXPORT_BYTES = 16777216
#: `call.flags` of MEMBER_OP_FIT (appended, lane typed-core-L1 wave 4e; the
#: value 33554432 is this lane's): THE CALLER'S SPLITS. `call.column_index` is
#: then NOT a column selection: it holds the cv splits the estimator's public
#: door admitted (its own index lists, in split order) as MEMBER_I64 rows of
#: four words (train address, train count, test address, test count; address
#: 0 for an empty side), which the caller keeps alive through the call;
#: `call.route.fourth` is the base helper table their rows gather through and
#: `call.route.fifth` the R^2 entry the door scored with. A kind that
#: documents it runs the door's split route over exactly those splits in
#: place of its own split plan, writes one notice per split event (split
#: index + code) before any stop's refusal, and raises the stop after them.
#: Only a kind that documents it reads it; 0 (the default): no change.
comptime MEMBER_SPLITS_GIVEN = 33554432
#: `call.flags` of MEMBER_OP_FIT (appended, lane typed-core-L1 wave 4f; the
#: values 1073741824, 2199023255552 and 4398046511104 are this lane's; the
#: flag word is 64-bit): THE CALLER'S CLASS WEIGHTS. `call.y_given` then holds
#: the k float32 class weights the estimator's public door admitted (host,
#: k x 1, one per class code; for 'balanced' k words the fit's class step
#: writes, with MEMBER_CW_GIVEN_BALANCED also set), which the caller keeps
#: alive through the call. A kind that documents it reads them in place of its
#: NEW words' class-weight tail. Only a kind that documents it reads it; 0
#: (the default): no change.
comptime MEMBER_CW_GIVEN = 1073741824
comptime MEMBER_CW_GIVEN_BALANCED = 2199023255552   # only with MEMBER_CW_GIVEN
#: `call.flags` of MEMBER_OP_FIT: THE CALLER'S DEVICE FOLD (a DeviceRows fold
#: the public door kept resident). `call.x` is MEMBER_HOME_DEVICE: `data` the
#: id of the resident base store, `rows` the base's rows, `cols` the
#: features; `call.row_index` is MEMBER_HOME_DEVICE: `data` the id of the
#: fold's int64 row-number store, `rows` the fold's rows. A kind that
#: documents it runs its door's device-fold fit (the rows gathered on the
#: device, no host words) and refuses the fold's status words in the
#: admission's wording; the member's own row-index route is not taken. Only a
#: kind that documents it reads it; 0 (the default): no change.
comptime MEMBER_X_FOLD_GIVEN = 4398046511104
#: `call.flags` of MEMBER_OP_FIT (appended, lane typed-core-L1 wave 4g; the
#: value 35184372088832 is this lane's): THE CALLER ADMITTED THE CLASS CODES.
#: `call.y` is the int32 codes the estimator's public door encoded (dense
#: host, one per row of the fit) and `call.classes` their count, which the
#: door already refused below two; a classifier kind that documents it skips
#: its own two repeats of those checks. Only a kind that documents it reads
#: it; 0 (the default, every existing caller): the member checks them.
comptime MEMBER_CODES_ADMITTED = 35184372088832
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT / MEMBER_OP_TRANSFORM
#: (lane typed-core-L2, wave 4b; PREDICT and y / weights wave 4c): the caller
#: already ran the estimator's own admission tests of X, and of y and the
#: sample weights where the same UNPACK admitted them (its public door's
#: finite tests where that door scans, a kernel's value rule such as chi2's
#: non-negative input, gamma='scale''s cell count). A member that tests its
#: inputs itself (MEMBER_CAN_TEST_ROWS) runs the view checks only and scans
#: nothing again. 0 (the default): the member tests as before.
comptime MEMBER_X_TESTED = 16384
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT (lane typed-core-L2,
#: wave 4c): the caller's public door hands X to its route's entries in the
#: form that tests X ON THE DEVICE and answers status words (KernelRidge: a
#: `fast` image's pointer entries in their list form); the member calls that
#: form, refuses from the words in the door's wording, and makes no host
#: scan. Only with it may X be a DeviceRows fold of model selection
#: (`x` device-home: the base store id, its rows and the features;
#: `row_index` device-home: the int64 index store id and the fold's rows),
#: gathered on the device. 0 (the default): the member's own form, as before.
comptime MEMBER_ENTRY_TESTS = 32768
#: `call.flags` of MEMBER_OP_PREDICT (lane typed-core-L2, wave 4c): keep no
#: device copy of the fitted state for later calls (the caller binds a device
#: plan for this call only, whose root must not outlive it): the fitted words
#: are uploaded for this call alone. 0 (the default): as before.
comptime MEMBER_NO_RESIDENT = 268435456
#: `call.flags` of MEMBER_OP_TRANSFORM / MEMBER_OP_INVERSE_TRANSFORM, and of
#: MEMBER_OP_FIT with `fit_output` (lane typed-core-L2, wave 4d; PLS): the
#: call has a second operand in `y` (TRANSFORM: Y; INVERSE_TRANSFORM: the Y
#: scores; FIT: the target it fits) and the member writes that operand's
#: result to `weights`, a host output view of the result's rows x cols (no
#: weights are read). 0 (the default): X only, as before.
comptime MEMBER_PAIRED = 17179869184
#: `call.flags` of MEMBER_OP_PREDICT (lane typed-core-L2, wave 4f; the Gp
#: regressor's predict(return_cov=True), sample_y and
#: log_marginal_likelihood(theta)): the call is the family's own named query
#: `call.block`, with the operands and results the family documents beside
#: its entry (gaussian_process/gp_member.mojo). 0 (the default): a plain
#: predict, as before.
comptime MEMBER_FAMILY_QUERY = 34359738368
#: `call.flags` of an ADMIT method's call (C59; lane wire-core, interface version 13, docs/plans/WIRE_WAVE1_CONTRACT.md
#: A2): with MEMBER_FAMILY_QUERY, the call carries the reader's finals in `values` / `value_count` (and the array and
#: dst blocks of the appended words). Read only by the families whose methods are admit methods (62, 65, 71, 72, ...);
#: 2^43, a bit no core flag holds. A family's own local flag does NOT reuse it (hand-numbers 2026-12-08: a meta caller
#: forwards `call.flags`, so GBDT's host-admitted flag on 2^43 could have skipped its refusals; it moved to 2^54).
comptime MEMBER_VALUES_GIVEN = 8796093022208
#: (Lane typed-core-L4's flags take 65536, 131072, 262144, 524288, 536870912, 274877906944, 549755813888: other
#: lanes took 8 and 16. `MemberCall.flags` is an Int, 64 bits.)
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT / MEMBER_OP_SCORE /
#: MEMBER_OP_TRANSFORM to a `MEMBER_CAN_TEST_ROWS` kind: the caller already
#: tested X's words finite (its admission cast X and tested the cast, as the
#: estimator's public door does), so the kind skips its own test of X, as
#: that door's entry did. 0 (the default, every other caller): the kind
#: tests X as before. A DBSCAN fit (density member kind 1): the caller made
#: the whole X check (finite scan, precomputed square and sign) in its door's
#: place and order, so the member skips its own.
comptime MEMBER_X_ROWS_TESTED = 65536
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_SCORE to a `MEMBER_CAN_TEST_ROWS`
#: kind: the caller's admission already tested the host sample weights'
#: words (the estimator's public door's weight admission), so the kind
#: skips its own host scan of them. 0 (the default): the kind scans as before.
comptime MEMBER_WEIGHTS_TESTED = 131072
#: `call.flags` of MEMBER_OP_TRANSFORM (or MEMBER_OP_FIT with `fit_output` =
#: MEMBER_OP_TRANSFORM) to a kind whose transform has a sparse public form
#: (AdditiveChi2Sampler of a sparse X): after the dense `dst` is written, its
#: stored (nonzero) entry count goes to `call.value`; the caller builds the
#: sparse result from `dst`. 0 (the default): no count.
comptime MEMBER_DST_NONZEROS = 262144
#: `call.flags` of MEMBER_OP_FIT to an AgglomerativeClustering member
#: (hierarchy kind 0) whose NEW words carry a connectivity matrix's side,
#: edge count, edge mode and refusal but no data words (count 0): the
#: caller's UNPACK read the matrix for this X (`hierarchy_connectivity`, as
#: the estimator's public door does) and lends its float32 words in `call.y`
#: (1 x count, dense host F32), borrowed for the fit only, so the matrix is
#: passed by pointer as that door passed it (no copy into the words). 0 (the
#: default): the fit reads the words NEW carried.
comptime MEMBER_CONN_BORROWED = 524288
#: `call.flags` of MEMBER_OP_EXPORT of an AgglomerativeClustering member's
#: reference-rows block (hierarchy kind 0, `MEMBER_BLOCK_FAMILY + 2`): the
#: X the fit borrowed is the CALLER's own buffer (its admission cast X, as
#: the estimator's public door's `_fit_copy` reused the cast buffer as
#: `_fit_X`) and the caller keeps it alive for the state's whole life (its
#: held owner pins it). The export answers the borrowed rows as the view;
#: the state copies nothing. 0 (the default): the state copies the borrowed
#: rows once into words it owns (`_fit_copy` of a caller-owned X).
#: The same meaning on MEMBER_OP_EXPORT of the Spectral member's training-
#: rows block (kind 0, `MEMBER_BLOCK_FAMILY + 6`; lane typed-core-L4 wave 5):
#: the caller's admission cast X (`cfb_borrow_copy` kept the cast buffer as
#: `_fit_X`) is answered as the view, pinned by the caller's held owner.
#: Also on MEMBER_OP_IMPORT (lane SAVE-F, w7b F4): the imported block's words
#: are LENT, not copied: the state borrows them by address as a fit borrows
#: its X, the caller's held owner pins them for the state's whole life, and
#: MEMBER_EXPORT_OWN copies them. Read on IMPORT by three members: the
#: hierarchy member's reference rows (kind 0, `MEMBER_BLOCK_FAMILY + 2`), the
#: Spectral member's training rows (kind 0, `MEMBER_BLOCK_FAMILY + 6`) and
#: the Gp member's X_train_ (both kinds) and the regressor's y_train_
#: (gaussian_process/gp_member.mojo `_lent`). 0 (the default): IMPORT copies.
comptime MEMBER_REFS_LENT = 536870912
#: `call.flags` of MEMBER_OP_FIT to a MeanShift member (x_cluster kind 2)
#: whose NEW words carry no seeds block: the caller's UNPACK admitted the
#: explicit seeds as the estimator's public door does (float32 C order,
#: refused by name when not finite, X's feature count) and lends them in
#: `call.y` (n_seeds x features, dense host F32), borrowed for the fit only,
#: passed by pointer as that door passed them: the member neither copies nor
#: rescans them. 0 (the default): the seeds are the NEW data words.
#: (Bits 2^30 .. 2^37 are left to other lanes; this lane's next is 2^38.)
comptime MEMBER_SEEDS_LENT = 274877906944
#: `call.flags` of MEMBER_OP_FIT to an AffinityPropagation member (x_cluster
#: kind 4) whose NEW words carry the per-sample preference mode (word [5] 2)
#: with no preference data words (count [8] 0): the caller's UNPACK read the
#: preference once as the estimator's public door does
#: (`affinity_preference_prepare`, its one-per-sample refusal in that door's
#: order) and lends its float32 words in `call.y` (1 x count, dense host
#: F32), borrowed for the fit only: no copy into the words. 0 (the default):
#: the preference is the NEW data words.
comptime MEMBER_PREF_LENT = 549755813888
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_TRANSFORM (with any bit above):
#: X is the dense copy of a SPARSE input (the caller densified it, as the
#: estimator's public door does). A member whose door routes a sparse input
#: differently takes that route (the random projections: no fused fit, the
#: plain product). 0 (the default): X was given dense; nothing changes.
comptime MEMBER_X_FROM_SPARSE = 16  # 8 is MEMBER_X_F_ORDER (lane L1)
#: `call.flags` of MEMBER_OP_TRANSFORM (lane typed-core-L5, wave 4b; L5 owns
#: 256 and 512): X is NOT read; `dst` receives the fitted state's DERIVED
#: matrix numbered `call.block`, as the kind documents it (FactorAnalysis: 1
#: get_covariance, 2 get_precision, each n_features_in_ x n_features_in_).
#: 0 (the default, every existing caller): an ordinary transform of X.
comptime MEMBER_DERIVED = 256
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_TRANSFORM (lane typed-core-L5,
#: wave 4c): the caller's admission already found X finite, so the member's
#: entry does not test it again (NMF: the public door's `not admitted.finite`
#: test word). 0 (the default, every existing caller): the member tests X as
#: it does today.
comptime MEMBER_X_FINITE = 512
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_TRANSFORM (lane typed-core-L5,
#: wave 4d; L5 owns 4194304 and 8388608): X is a SciPy-layout CSR, never
#: densified: `call.x.data` is the address of the caller's CSR request block
#: (core/tsvd_csr_api.mojo, TSVD_CSR_WORDS Int words: ptr, idx, val, nnz; the
#: member writes the route words 4..7 of that block), `call.x.rows` x
#: `call.x.cols` the CSR's shape, `dtype` MEMBER_F32. The caller has decided
#: the sparse route applies (a kind documents its rule, PCA:
#: core/decomposition_member.mojo `pca_csr_plan`). 0 (the default, every
#: existing caller): X is a dense view.
comptime MEMBER_X_CSR = 4194304
#: `call.flags` of MEMBER_OP_TRANSFORM / MEMBER_OP_INVERSE_TRANSFORM (lane
#: typed-core-L5, wave 4d): the state's blocks are PUBLIC VIEWS a user may
#: have written in place since the last call, so the kind re-tests them
#: where its public door tested the public arrays on every call (PCA
#: whitening: components_ and mean_ finite, singular_values_ and
#: explained_variance_ finite and nonnegative). 0 (the default, every
#: existing caller): the state is trusted as fitted or imported.
comptime MEMBER_STATE_UNTESTED = 8388608
#: Flag bit 2^32 (4294967296) is taken, family-local: core/xdecomp_member.mojo `XDECOMP_CODER_LENT` (SparseCoder's
#: lent dictionary, lane typed-core-L5 wave 4h). Do not reuse it. Bit 2^33 (8589934592) likewise:
#: core/xdecomp_member.mojo `XDECOMP_MDS_INIT_LENT` (MDS's lent init array, wave 4h).
#: Bits 2^51 .. 2^55 likewise, family-local (lane typed-core-L5, wave 4i): core/manifold_member.mojo
#: `MANIFOLD_FIT_IVF`, `MANIFOLD_FIT_CURVE`, `MANIFOLD_Y_CODES`, `MANIFOLD_FIT_GRAPH`, `MANIFOLD_DST_ZEROED` (UMAP's
#: public door). (The free bits: THE FIT FLAG TABLE below MEMBER_X_COO.)
#: `call.flags` of MEMBER_OP_PARTIAL_FIT (lane pyout-w4c-L6): `call.y` holds
#: the caller's fitted sample count(s), read in place of the state's (the
#: estimator's door read its `n_samples_seen_` on every partial_fit): a
#: MEMBER_I64 or MEMBER_F32 row of 1 x features (per-feature counts or weight
#: sums), or MEMBER_F64 1 x 2 [value, 1 if a native int else 0]. 0 (the
#: default): the state's own counts.
comptime MEMBER_SEEN_GIVEN = 1024
#: `call.flags` of MEMBER_OP_TRANSFORM (and MEMBER_OP_FIT with fit_output
#: TRANSFORM) to a member whose public door ran its program in a zeroed host
#: arena of its own and returned the output from it (lane pyout-w4e-L6):
#: `call.dst` is that arena, MEMBER_F32 1 x H words, allocated by the caller
#: exactly as the door allocated it (H and the output's first word come from
#: the family's own layout function, e.g. core/prep_member.mojo
#: `prep_dst_arena`), and the member runs the program in it and copies
#: nothing; the caller takes the output from it as the door did (a view or one
#: copy, by the door's own thresholds). A layout whose output goes to the
#: image's output region (H = 0) keeps the n x d `dst`. 0 (the default): `dst`
#: is the n x d output and the member runs in an arena of its own.
comptime MEMBER_DST_ARENA = 2048
#: `call.flags` of MEMBER_OP_TRANSFORM (and MEMBER_OP_FIT with fit_output
#: TRANSFORM) to a member whose public door returned the output in
#: column-major (F) order by a transpose stage of its own program (lane
#: pyout-w4f-L6; PolynomialFeatures order='F'): the member runs the same
#: transpose and writes `dst` (or the output's words of a MEMBER_DST_ARENA
#: arena) column-major, n x out_cols. 0 (the default): row-major.
comptime MEMBER_DST_F_ORDER = 2147483648
#: `call.flags` of MEMBER_OP_FIT of a kind that proves its caller's y (a
#: META kind's nested finite proof; lane typed-core-L7, wave 4i): the
#: caller has NOT tested a float `y` for non-finite values. Separate from
#: MEMBER_X_UNTESTED so that each of X and y is scanned at most once per
#: fit, exactly where the caller's old door scanned it (an X the caller
#: holds proved is not scanned again for a regressor's y). 0 (the
#: default): y is not scanned.
comptime MEMBER_Y_UNTESTED = 68719476736
#: `call.flags` of MEMBER_OP_FIT of a multi-output META kind (lane
#: typed-core-L7, wave 4j): y is a COLUMN TABLE: `y.data` is `y.cols`
#: int64 addresses, each of one dense host column of `y.rows` words of the
#: kind's y dtype (int32 codes, float32 targets), so per-output columns the
#: caller already holds are handed over without interleaving them. 0 (the
#: default): y is one dense rows x outputs block, as before. With it, a
#: given `y_given` (a regressor's, lane 7 wave 5) is a column table too:
#: `y_given.cols` int64 addresses of float64 columns of `y_given.rows` words
#: (MEMBER_F64), output j's at entry j. And a nonzero `y_pin` is a table
#: too (audit A7b, wave 5): the address of `y.cols` int64 pin tokens, one
#: reference on each column's owner (0: none for that column); the FIT offers
#: token j to output j's nested members as THE PIN RULE offers `y_pin`, and
#: zeroes entry j when a nested cache took it; the caller returns the rest.
comptime MEMBER_Y_COLUMNS = 137438953472
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT of a MEMBER_CAN_FORECAST
#: kind (lane typed-core-L7, wave 4): SERIES-MAJOR views. FIT: `y` is
#: series x observations, kept BORROWED (the caller pins it for the state's
#: life, as its public `_y`); PREDICT: `dst` is series x horizon. 0 (the
#: default): observations x series, copied at FIT, as before.
#: IMPORT (wave 4b): the series-major data blocks (a forecaster's series,
#: regressors, parameters) are BORROWED, not copied (the caller pins them
#: for the state's life); with MEMBER_IMPORT_DONE, `call.classes` 1 says the
#: caller froze them read-only (a device-resident copy may be made once),
#: 0 that they may change (every PREDICT reads them in place).
comptime MEMBER_SERIES_MAJOR = 32
#: `call.flags` of MEMBER_OP_FIT (lane typed-core-L7, wave 4b): the caller's
#: own public fit already ran the kind's fit-time data checks on `y` (a
#: forecaster: length, positivity scan, tiny data, parameter count) and
#: kept their result, so the member runs none of them again; a forecaster
#: takes the season letter that fit kept in `call.classes` (0 N, 1 A, 2 M).
#: 0 (the default): the member runs its checks, as before.
comptime MEMBER_FIT_CHECKED = 4096
#: `call.flags` of MEMBER_OP_PREDICT of a MEMBER_CAN_FORECAST kind, with
#: MEMBER_SERIES_MAJOR (lane typed-core-L7, wave 4b): a SPAN predict, the
#: estimator's `predict(start, end)` (in-sample and beyond) through its
#: predict kernels: `call.classes` is start, `dst` is series x (end - start);
#: future regressors, when end passes the fitted length, in `x` as
#: (series * (end - observations)) x n_exog. 0 (the default): PREDICT is
#: the forecast form, as before.
comptime MEMBER_PREDICT_SPAN = 8192
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PARTIAL_FIT of a trainer with
#: an optimizer (lane typed-core-L7, wave 4c): KEEP THE CHECKPOINT, as the
#: estimator's public fit does: the optimizer moments, the progress words,
#: the saved shuffle order and the fit loop's record stay in the state as
#: EXPORT blocks (the kind documents their ids), and PARTIAL_FIT continues
#: from them (one epoch), a first PARTIAL_FIT starting fresh. 0 (the
#: default): no checkpoint is kept and PARTIAL_FIT is refused, as before.
comptime MEMBER_FIT_CHECKPOINT = 67108864
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PARTIAL_FIT / MEMBER_OP_PREDICT /
#: MEMBER_OP_PREDICT_PROBA / MEMBER_OP_IMPORT of a kind whose estimator has
#: fit and predict options beyond the NEW words (lane typed-core-L7, wave
#: 4e): THE ESTIMATOR'S OPTIONS. `call.params` (`param_count` words) holds
#: the kind's option words for this one call (the kind documents them:
#: directions, per-step output, lent addresses of lengths, weights, initial
#: states, validation data), read during the call only; FIT keeps the
#: option-dependent blocks (validation curve, loop record) as EXPORT blocks.
#: 0 (the default): `call.params` keeps its meaning (words to renew).
comptime MEMBER_FIT_OPTIONS = 134217728
#: public door). Bit 2^56 likewise: core/xdecomp_member.mojo `XDECOMP_ISO_RECON` (Isomap
#: reconstruction_error, wave 4i). (The free bits: THE FIT FLAG TABLE below MEMBER_X_COO.)
#: `call.flags` of MEMBER_OP_FIT (lane typed-core-L4, wave 5; bit 2^58, the value reserved to that lane):
#: X GIVEN AS COO TRIPLES. `call.x.data` is the address of four host Int words [rows, columns, values,
#: count]: the addresses of the caller's int32 row indices, int32 column indices and float32 values
#: (`count` entries each), as the estimator's public door read them from an exact sparse container's
#: stored buffers; `call.x.rows` x `call.x.cols` is the matrix's shape. Borrowed for the fit only: the
#: state keeps no address of them. A kind documents which of its fits read it (the Spectral member,
#: kind 0: an affinity read as an n x n matrix, 'precomputed' and 'precomputed_nearest_neighbors').
#: 0 (the default, every existing caller): X is a dense view.
comptime MEMBER_X_COO = 288230376151711744
#: Bit 2^51 is also family-local in core/xdecomp_member.mojo (lane typed-core-L5, wave 5; L5's own range 2^51 ..
#: 2^56, read only by that member): `XDECOMP_LDA_PERPLEXITY` (a LatentDirichletAllocation MEMBER_OP_SCORE is the
#: perplexity). Bits 2^52 and 2^53 likewise (wave 5): `XDECOMP_MCD_SUPPORT_GIVEN` (MinCovDet / EllipticEnvelope FIT
#: with the caller's support size) and `XDECOMP_MCD_MAHALANOBIS` (SCORE_SAMPLES as mahalanobis). No shared value is
#: added. Bit 2^56 is also family-local in core/manifold_member.mojo (audit lane A5, wave 5; L5's range, read only
#: by that member): `MANIFOLD_GRAPH_OUT` (`UMAP.graph_`: a TRANSFORM whose `call.dst.data` is a table of the
#: caller's final store addresses, written in place). No shared value is added.
#: THE FIT FLAG TABLE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C19), call.flags of
#: MEMBER_OP_FIT, one note: 4 MEMBER_X_UNTESTED (core), 64 MEMBER_W_TESTED (core admission only), 16384
#: MEMBER_X_TESTED (core admission only), 2^27 MEMBER_FIT_OPTIONS (core; also on a non-fit call: the call-stage
#: option words, spec C22), 2^32 XDECOMP_CODER_LENT, 2^33 XDECOMP_MDS_INIT_LENT, 2^35 MEMBER_FAMILY_QUERY (core: a
#: method's query, spec C24), 2^46 GP_FIT_CLASS_RANGE (gaussian_process/gp_member.mojo; hand-numbers 2026-12-08, was
#: 2^48), 2^47 XDECOMP_DEVICE_RELEASE, 2^48 XDECOMP_MANI_EXPORT_DEVICE / FM_FLAG_TREE_START, 2^51 MANIFOLD_FIT_IVF /
#: XDECOMP_LDA_PERPLEXITY, 2^52 XDECOMP_MCD_SUPPORT_GIVEN, 2^53 XDECOMP_MCD_MAHALANOBIS, 2^56 TSNE_FIT_RESOLVE
#: (umap/tsne_member.mojo) / XDECOMP_ISO_RECON / MANIFOLD_GRAPH_OUT / KERNEL_RIDGE_Y_TESTED
#: (core/kernel_family_admit.mojo: set by the core admission), 2^58 MEMBER_X_COO; the bits named for one member
#: family are read by that member only. A C caller sets none of them: capi/mojolearn_core_capi.mojo refuses a
#: nonzero fit `flags` in words, and a call's flags are its query field only (ABI 8). 2^59 MEMBER_X_NONFINITE. Next free: 2^60.

#: Element types of a `MemberMatrix`: THE ONE DTYPE TABLE (MEMBER_F32 .. MEMBER_TIMEDELTA, MEMBER_DTYPE_MASK and
#: `member_dtype_bytes`) is in core/member_dtypes.mojo, imported back at the top of this module.
#: lane doors-data D2: an export view's `steps` word below this, for a RESULT output whose rank the member decides
#: ("rank": "call", out_ranks -2; core/member_result.mojo `member_result_array`), is a RANK-4 field with square trailing
#: axes: (rows, T, s, s) with T = MEMBER_STEPS_RANK4_BASE - steps and s * s = cols / T (a filter's covariances per
#: (filter, step): KalmanFilter's (n_filters, T, n, n)). Above it the rule is unchanged (> 0 rank 3, 0 rank 2, -1 rank
#: 1, -2 rank 0)
comptime MEMBER_STEPS_RANK4_BASE = -3
#: task T10 (2026-12-22): a rank-4 field whose trailing axes are NOT square (a filter's gains per (filter, step):
#: KalmanFilter's (n_filters, T, n, m)) says its third axis a too: steps = MEMBER_STEPS_RANK4_BASE - (T + a *
#: MEMBER_STEPS_RANK4_SPAN), the field (rows, T, a, cols / (T a)); a = 0 is the square form above, unchanged. The span
#: is 2^32 (audit w530-t10a; was 2^24, which read a square field of 2^24 steps or more as a non-square one): T stays
#: below it for any series a host holds, and a (a state width) times it stays far inside the Int word
comptime MEMBER_STEPS_RANK4_SPAN = 4294967296


@always_inline
def member_keeps_label_dtype(d: Int) -> Bool:
    """A label dtype beyond the four core reals that a classifier's classes_ and predict answer in (lane doors-data
    D1): bool, int8, int16, uint8, uint16, uint32, uint64, float16. A compare chain, once per fit or sizing call."""
    return (d == MEMBER_BOOL or d == MEMBER_I8 or d == MEMBER_I16 or d == MEMBER_U8 or d == MEMBER_U16
            or d == MEMBER_U32 or d == MEMBER_U64 or d == MEMBER_F16 or d == MEMBER_BOOL32)


#: Where a view's words live. HOST: `data` is an address. DEVICE: `data` is
#: the id of a resident store of the route's device holding `rows` x `cols`
#: elements row-major (the base an arena or a DeviceRows fold already holds,
#: bindings/device_rows_door.mojo); `offset` is its first row. A device-home
#: index view (`row_index`) is the store of the fold's int64 row numbers: the
#: member gathers on the device.
comptime MEMBER_HOME_HOST = 0
comptime MEMBER_HOME_DEVICE = 1
#: THE DEVICE HAND-OFF (lane w29-device-io; module note): `data` is the id of a slot of THE HAND-OFF STORE (the x_prep
#: store of the route's image, core/fold_x_device.mojo FOLD_X_STORE: the store THE FOLD X WORD names), holding `rows` x
#: `cols` float32 words row-major (`stride == cols`, `offset == 0`, `dtype` MEMBER_F32). The word a kernel entry reads
#: is `fold_x_word(data)` (core/member_device_io.mojo `member_x_word`).
comptime MEMBER_HOME_HANDOFF = 2


struct MemberMatrix(ImplicitlyCopyable, Movable):
    """A typed matrix view: `rows` x `cols` elements of `dtype`, row `i`
    starting `(offset + i) * stride` elements after `data` (`stride == cols`
    for a dense row-major matrix; a vector is `cols == 1`). `rows == 0` is
    "not given".

    `steps` is the inner shape of a row: 0 (or 1), a plain matrix; `s > 1`,
    each row is `s` steps of `cols / s` features, row-major (a rows x steps
    x features tensor of a sequence member). `cols` is always the full width
    of a row, so the addressing above does not change. Only a family with
    `MEMBER_CAN_STEPS` is handed `steps > 1`."""
    var data: Int
    var rows: Int
    var cols: Int
    var stride: Int
    var offset: Int
    var dtype: Int
    var home: Int
    var steps: Int

    def __init__(out self):
        self.data = 0
        self.rows = 0
        self.cols = 0
        self.stride = 0
        self.offset = 0
        self.steps = 0
        self.dtype = MEMBER_F32
        self.home = MEMBER_HOME_HOST

    def __init__(out self, data: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32):
        self.data = data
        self.rows = rows
        self.cols = cols
        self.stride = cols
        self.offset = 0
        self.dtype = dtype
        self.home = MEMBER_HOME_HOST
        self.steps = 0

    def given(self) -> Bool:
        return self.rows > 0 and self.data != 0

    def supplied(self) -> Bool:
        """The caller passed this array, of ANY length (decision (o), audit-a3-r SN1: a given-but-EMPTY y is Python's
        y=[], GIVEN, never a missing y; every other test keeps `given()`, so the empty y then reaches the admission's
        "Found array with 0 sample(s)" in Python's order)."""
        return self.data != 0

    def dense_host(self, dtype: Int) -> Bool:
        """A dense row-major host view of `dtype` starting at `data` (what a
        host kernel reads by address without a gather)."""
        return (self.given() and self.home == MEMBER_HOME_HOST and self.dtype == dtype
            and self.stride == self.cols and self.offset == 0)

    def element_bytes(self) -> Int:
        # the dtype PART of the word (audit-p3-e0b: a column-major F32 / I32 view, dtype | 256, was walked as 8-byte
        # elements); a code with no element bytes of its own (ESTIMATOR, NONE) keeps the old 8. One compare chain
        var bytes = member_dtype_bytes(self.dtype)
        return bytes if bytes > 0 else 8

    def rows_from(self, first: Int, count: Int) -> Self:
        """Rows `first .. first + count` of a HOST view as a view (a
        contiguous fold: no copy). A device view moves `offset` instead."""
        var part = self
        part.rows = count
        if self.home == MEMBER_HOME_HOST:
            part.data = self.data + (self.offset + first) * self.stride * self.element_bytes()
            part.offset = 0
        else:
            part.offset = self.offset + first
        return part


struct MemberCall(Movable):
    """One member operation. The caller builds it on its own frame (no heap),
    fills the views the operation reads and calls `member_call`."""
    var layout: Int
    var state: Int
    var route: DeviceRoute
    var x: MemberMatrix
    var y: MemberMatrix
    var weights: MemberMatrix
    var dst: MemberMatrix
    # Optional selections of X (and of the rows of y and the weights): int32
    # or int64 numbers, in the order the member must see them, repeats
    # allowed (a bootstrap). Not given: every row / column.
    var row_index: MemberMatrix
    var column_index: MemberMatrix
    # MEMBER_OP_NEW: the member's hyperparameters as Float64 words, in the
    # order the family documents beside its entry (address, count).
    # MEMBER_OP_TRANSFORM (wave 4c): param_count 0 (the default) runs with the
    # state's NEW words; a kind that documents it (NMF) runs this one call
    # with the words given here (the caller's current settings).
    var params: Int
    var param_count: Int
    var flags: Int
    # MEMBER_OP_FIT: 0, or the MEMBER_OP_* (predict, transform, ...) whose
    # output for the training rows the fit also writes to `dst`.
    var fit_output: Int
    # MEMBER_OP_EXPORT / MEMBER_OP_IMPORT: the block's name (or index).
    var block: Int
    # Classifier: the class count (given at fit / import; answered by outputs).
    var classes: Int
    # Layout 4 (THE 2-D y, module note): with `y.cols > 1` on a classifier,
    # the address of `y.cols` Int words (each output's class count); 0: one
    # output, whose count is `classes`.
    var class_counts: Int
    # Results.
    var value: Float64
    var out_cols: Int
    # APPENDED 2026-11-21 (round 5). A member that does not know these words
    # ignores them; their initial values mean "not given" / "not said", so a
    # caller must treat them as hints it can do without.
    # MEMBER_OP_OUTPUTS answer: the element type (MEMBER_F32 ...) of the
    # asked operation's `dst`; MEMBER_DTYPE_UNSAID from a member that does not
    # say (the caller then keeps its documented default for that operation).
    var out_dtype: Int
    # The caller's resident scope (the handle word of
    # bindings/arena_scope_door.mojo `arena_scope_active`, read once per
    # public operation at UNPACK), MEMBER_SCOPE_NONE without one; and the pin
    # word of the object that owns the host words of `x` (what
    # core/arena_cache_run.mojo `arena_cache_find_or_put` takes), 0 when
    # the caller pins nothing. Only a member with MEMBER_CAN_SCOPE reads
    # them, and only with `pin != 0` may it keep `x` resident past the call.
    # THE PIN RULE (round 6; MEMBER-ABI-V2.md item 27). A nonzero `pin` is ONE
    # reference the caller took on that object for this call (with the
    # interpreter held, at UNPACK) and offers to the member's cache; `x.data`
    # is then inside that object's words, which cannot move or be freed while
    # the reference lives. With `pin == 0` a member neither looks `x` up in a
    # resident cache nor keeps it (the address of an unpinned buffer can be
    # reused by a later one). A member whose cache PUBLISHED an entry holding
    # the token writes `call.pin_kept` nonzero at that moment, before anything
    # after it can raise: the reference is the cache's, dropped by whoever
    # closes or drops the entry (the scope's own boundary, interpreter held).
    # `pin` itself is never written by a member (the same call may look X up
    # again), and a call publishes at most one entry holding the token. On
    # every other outcome (a hit, a lost publication race, no scope, under
    # the scope's floor, a refusal) `pin_kept` stays 0 and the reference
    # stays the caller's. The caller reads `pin_kept` after every call that
    # offered a pin, raised or not (`member_pin_settle`), and at PACK returns
    # each reference no cache took. A member never drops or takes a reference
    # itself: it holds no interpreter lock. `call.value` says nothing about
    # the pin.
    var scope: Int
    var pin: Int
    # The member's device plan, resolved on the PUBLIC thread by the family's
    # admit (`MemberPlan.devices`): the address and count of the device ids in
    # rank order; count 0 = the one device of `route`. A member never reads
    # the thread's plan or the environment inside a call (a worker thread has
    # no bound plan).
    var devices: Int
    var device_count: Int
    # APPENDED 2026-11-25 (round 6; THE PIN RULE above). Written nonzero by a
    # member whose cache took this call's `pin` reference; 0 from the caller.
    var pin_kept: Int
    # APPENDED 2026-11-23 (lane mf-img3). MEMBER_OP_FIT: the caller's group id
    # of each training row (int32 or int64, rows x 1, in the row order the
    # member sees), for a member whose loss reads query groups (the Gbdt
    # member's query-wise losses: group_id). Not given (rows 0): no groups.
    # A member that reads no groups ignores it.
    var groups: MemberMatrix
    # APPENDED 2026-11-23 (lane mf-left4; a member that does not read them
    # ignores them; rows 0 = not given). MEMBER_OP_FIT: a held-out set the
    # fit evaluates (the Gbdt member's `eval_set`): `eval_x` dense host rows x
    # the fit's features in the fit X's dtype, `eval_y` its targets in the fit
    # y's dtype (rows x 1).
    var eval_x: MemberMatrix
    var eval_y: MemberMatrix
    # MEMBER_OP_FIT: ranking pairs over the fit's rows (the Gbdt member's
    # PairLogit `pairs`): int32 or int64, pairs x 2 (winner row, loser row,
    # numbered in the row order the member sees); `pairs_weight` float32
    # pairs x 1 (not given: one each).
    var pairs: MemberMatrix
    var pairs_weight: MemberMatrix
    # MEMBER_OP_FIT / PREDICT*: the keys of the categorical cells of a text
    # (or mixed) X, read by the caller's UNPACK with the estimator's own
    # encoding (the Gbdt fit door's `gbdt_category_admit`): int64 bit
    # patterns of gbdt/data/category_map.mojo keys, ONE ROW PER CATEGORICAL
    # COLUMN (ascending column order) and one column per row of `x` (the
    # door's buffer as it is); `x` holds any float words in those columns,
    # unread. `eval_cat_keys` the same for `eval_x`. Not given: the columns'
    # Float32 words are the keys.
    var cat_keys: MemberMatrix
    var eval_cat_keys: MemberMatrix
    # APPENDED 2026-11-23 (lane mf-hostent5; a member that does not read it
    # ignores it; rows 0 = not given). MEMBER_OP_FIT: the row order a fit
    # with an explicit permutation reads (the Gbdt member's OrderedRMSE kind:
    # its required `permutation`), int64 rows x 1, one row id per fit row,
    # numbered in the row order the member sees; the member checks it is a
    # bijection in its estimator's words.
    var permutation: MemberMatrix
    # APPENDED 2026-11-23 (lane mf-tail5). THE GIVEN y: MEMBER_OP_FIT of a
    # regressor (`y` float32 targets), the same targets as the caller's
    # UNPACK was GIVEN them: host MEMBER_F64, MEMBER_I64 or MEMBER_I32 words,
    # rows x y.cols, row i the same target as row i of `y` (a `row_index`
    # selects its rows as it selects y's). Read only by a kind with
    # `MEMBER_READS_Y_GIVEN` (a stratified splitter codes the targets' values:
    # two float64 targets equal in float32 stay two classes, as the splitter
    # door's np.unique over the given y), and only DURING the fit: no state
    # keeps it (THE LIFETIME RULE does not extend to it; the caller may free
    # it when FIT returns). Not given (rows 0): the float32 `y` widened is
    # the given y (a float32 y was given, or the caller has no other).
    var y_given: MemberMatrix
    # APPENDED 2026-11-24 (lane vdf-scope-pins). THE PER-INPUT PINS: THE PIN
    # RULE above (at `pin`), word for word, for the host words of `y` and of
    # `weights` (the KMeans weight vector is `weights`). `y_pin`: one
    # reference the caller took on the object that owns the words of `y`
    # (the WHOLE base view when `row_index` selects its rows), 0: none;
    # `weights_pin` the same for `weights`. A member with MEMBER_CAN_SCOPE
    # may then keep that column resident in `scope` (core/arena_cache_run.mojo
    # `arena_scope_store_put(scope, store, prefix, view.data, words, y_pin)`)
    # and take a fold's rows of it on the device with `arena_store_take_rows`
    # exactly as X; it writes `y_pin_kept` / `weights_pin_kept` nonzero the
    # moment its cache PUBLISHED an entry holding that token, never the
    # token itself, and publishes at most one entry per token. Every other
    # outcome leaves the kept word 0 and the reference the caller's
    # (`member_y_pin_settle` / `member_weights_pin_settle` after every call
    # that offered one, returned or raised). The pin keeps the owner alive
    # while the entry lives, so its address cannot be reused by another
    # buffer inside the scope (a cache is keyed by address and words): a
    # caller offers a pin only for words it never rewrites in place, and
    # never for a buffer it rebuilt for one call (a fold's re-coded codes, a
    # permutation's shuffled y written into a reused buffer): such a call
    # offers 0. A member that reads only X's pin is unchanged (additive; the
    # layout word does not move, as for every appended word).
    var y_pin: Int
    var y_pin_kept: Int
    var weights_pin: Int
    var weights_pin_kept: Int
    # APPENDED 2026-12-04 (lane typed-core-L8 wave 4h; additive, the layout word does not move). MEMBER_OP_FIT of
    # the SEARCH kind only (core/ensemble_member.mojo `_fit_search`): the address of a caller-owned targets
    # descriptor (core/msel_search_run.mojo `MSEL_TARGETS_*`: permutation_test_score's permuted targets, each
    # searched over the same candidates after the call's own target, one mean test score each). 0: none. Every
    # other member ignores it.
    var targets: Int
    # APPENDED 2026-12-07 (lane lack-a2; additive, the layout word does not move). MEMBER_OP_FIT: the query id of each
    # HELD-OUT row (`eval_x`'s rows; the Gbdt member's grouped eval_set, `(X_eval, y_eval, eval_group_id)`), int32 or
    # int64 rows x 1 (a TEXT id coded once by the core: equal spellings, equal ids). Not given (rows 0): no eval
    # groups. A member that reads no held-out set ignores it.
    var eval_groups: MemberMatrix
    # APPENDED 2026-12-07 (lane wire-core, interface version 13; docs/plans/WIRE_WAVE1_CONTRACT.md A2: ONE set of names,
    # lane NN1's; additive, the layout word does not move). The neural / language-model surface's words and every
    # method that reads them (an "admit" method, C59; a method with an array block, C54; a "state" output, C55). A
    # member that reads none of them ignores them; 0 (`out_state_kind` -1) means "not given".
    #   values / value_count     the reader's FINALS of the method (the address of a `List[SchemaValue]`'s elements, the
    #                            method's params in schema order, given or defaulted), alive in the caller's frame
    #   arrays .. array_dtypes   the method's ARRAY BLOCK in its declared order: the C caller's `const void *const *`
    #                            pointers, `int64_t` ranks, `const int64_t *const *` row-major shapes and `int64_t`
    #                            dtype words (MEMBER dtype | MEMBER_LAYOUT_COLUMN_MAJOR 256 | ARRAY_INOUT 512, or
    #                            LAYOUT_SPARSE 1024 for a mojolearn_sparse descriptor); borrowed for the call
    #   array_keys               the caller's array names (`const char *const *`) for a method whose arrays are named
    #                            by the caller with no declared names (a state_dict); 0 otherwise
    #   dsts .. dst_dtypes       the caller's DST BLOCK: `void *const *` outputs, their ranks, shapes and dtypes
    #   result_sink              the address of the caller's `List[ResultArray]` (core/result_store.mojo): a member
    #                            appends its data-sized outputs there (core/member_result.mojo)
    #   out_state / _kind        written by a member that made a NEW state (a "state" output): its member handle and
    #                            kind; the core mints it (core/member_state_ops.mojo `member_state_output_mint`)
    var values: Int
    var value_count: Int
    var arrays: Int
    var array_count: Int
    var array_ranks: Int
    var array_shapes: Int
    var array_dtypes: Int
    var array_keys: Int
    var dsts: Int
    var dst_count: Int
    var dst_ranks: Int
    var dst_shapes: Int
    var dst_dtypes: Int
    var result_sink: Int
    var out_state: Int
    var out_state_kind: Int
    #   out_states / _count      (lane nn1b W1, appended; integ2) the 2nd, 3rd ... NEW states of one call
    #                            (Session.load_control's condition and otherwise): the address of int64 pairs
    #                            [kind, member handle], kept alive by the member past the call, and their count;
    #                            0 / 0 for every member that makes at most one (core/member_state_ops.mojo
    #                            `member_state_outputs` reads them only after the first state output)
    var out_states: Int
    var out_state_count: Int
    # APPENDED 2026-12-08 (lane old-python-core r2 F8; additive, the layout word does not move). THE TABLE X
    # (core/admission_table.mojo; capi/mojolearn_core.h MOJOLEARN_X_TABLE): a caller's X given as columns, some of them
    # text, cells or categories, admitted once at the C boundary into the dense float32 `x` (rows x features) and,
    # for each such KEYED column, its category keys: `x_text` MEMBER_I64 keyed x rows (gbdt/data/category_map.mojo
    # keys, one row per keyed column in ascending feature order) and `x_text_info` MEMBER_I64 keyed x
    # TABLE_INFO_WORDS (the column's feature, then what refuses it as a number and as a category:
    # core/admission_table.mojo `table_refusal`). Read by the Gbdt member, which knows which columns are categorical (its
    # cat_features at FIT, its fitted map at a predict), and by the members of MEMBER_X_TEXTS (the encoders:
    # x_prep/encode_texts.mojo); rows 0 = not given (every other caller).
    var x_text: MemberMatrix
    var x_text_info: MemberMatrix
    # The same for a fit's held-out X given as a table (GradientBoosting's eval_set; core/member_fit_arrays.mojo):
    # `eval_x` its dense float32 X, these its keyed columns' keys and info rows; rows 0 = not given.
    var eval_x_text: MemberMatrix
    var eval_x_text_info: MemberMatrix
    # APPENDED 2026-12-12 (lane w10-python; additive, the layout word does not move). The fit output whose method's
    # KEYWORDS a fit reads when `fit_output` is 0 because the output is made after the fit (capi
    # `_fit_output_after_fit`: KernelPCA.fit_transform(X, **params) fitted with no output, then transformed): the
    # keyword view stays fit_transform's (core/member_host_door.mojo `_fit_keyword_method`), not fit's. 0 otherwise.
    var keyword_output: Int
    # APPENDED 2026-12-12 (lane w27-core, THE LIFETIME RULE; additive, the layout word does not move). Bit i set: entry
    # i of the ARRAY BLOCK is a copy the CORE made for this call (a cast, a column-major or strided admission:
    # core/member_array_block.mojo `member_array_block_into`), freed when the C call returns; a member that reads such
    # an array after the call (a layer keeping its forward x for the next backward) owns a copy of it. 0: every entry
    # is the caller's own buffer (the pass-through path), borrowed as the C contract says. Bit 63 stands for every entry from 63 on
    # (`array_is_copy`).
    var array_copied: Int
    # The same for `x`: True when the core admitted X into a copy of its own for this call (a strided or table X
    # converted at the C boundary, a cast or reorder of core/member_host_door.mojo `member_host_x_admit`)
    var x_copied: Bool
    # APPENDED 2026-12-17 (lane w451a-audit; additive, the layout word does not move): True when `dst` (and a second
    # output) is a buffer the CORE allocated for this call and keeps as RESULT fields (core/member_host_door.mojo
    # `member_host_call_result`, `_scalar_then_rows`; capi `_fit_output_result`): the publishing pass
    # (core/nan_canon.mojo) runs once over those fields at the result's mint, so the door does not read them first.
    # Never read by a member. False: the caller's own dst, published by the door
    var dst_minted: Bool
    # APPENDED 2026-12-23 (lane w680, T11; additive, the layout word does not move): written True by a member whose
    # call answered its outputs the schema marks "positions" as VALUES this time (RandomStream.permutation of an array:
    # the array's own entries, where the integer form answers positions), so the C library adds no index base to them
    # (capi `_outputs_add_base`, a 1-based state's call only). False: the schema's mark holds. Read once per call
    var positions_off: Bool
    # APPENDED 2026-12-23 (lane w726; additive, the layout word does not move). MEMBER_OP_FIT: the weights of the
    # HELD-OUT rows (`eval_x`'s rows; HistGradientBoosting's `sample_weight_val`), float32 rows x 1: the held-out loss is
    # then their weighted average. Not given (rows 0): every held-out row counts alike. A member that reads no held-out
    # set ignores it.
    var eval_weights: MemberMatrix
    # APPENDED 2026-12-28 (lane w999; additive, the layout word does not move): LABELS AS NUMBERS, for a member that is
    # handed class codes and whose scorer reads what they stand for; host MEMBER_F64 words x 1, read during the call only.
    # MEMBER_OP_FIT of a classifier meta-estimator, made by the C door for its caller: the fit's label words
    # (core/member_label_one.mojo), which its nested estimators' scorers read. MEMBER_OP_SCORE of a
    # LogisticRegressionCV with a `scoring`, where y holds a label the fit did not see: the number of each row's label,
    # then of each class (core/member_score_labels.mojo). Not given (rows 0) to every other call; no other member
    # reads it.
    var labels_told: MemberMatrix
    # APPENDED 2026-12-28 (audit w1041a; additive, the layout word does not move): THE CALL'S OWN COUNT of what a member on
    # a GPU route brought to host memory during its predictions: one for each step whose words came home for the member's
    # next step, one for an answer made in host words and uploaded into a hand-off dst (core/member_handed_dst.mojo
    # `keep`). A member adds to it, once a step and call, where the words cross; the caller reads it after the call (a call
    # used again keeps its sum), and a meta-estimator adds its members' to its own. No other thread writes it, unlike the
    # process's counts (core/resident_upload_count.mojo). An answer a caller asks into host words is not counted here: the
    # caller knows it asked. Read by the explainers' `execution_` (xtrees/agnostic_values_run.mojo).
    var crossed: Int
    # APPENDED 2026-12-28 (lane w1068; additive, the layout word does not move). MEMBER_OP_FIT: the subgroup of each
    # HELD-OUT row (the Gbdt member's grouped eval_set, `(X_eval, y_eval, eval_group_id, eval_subgroup_id)`), numbered
    # from 0 within its query in order of first appearance by the core (core/member_fit_arrays.mojo `_subgroup_codes`):
    # float32 whole numbers, rows x 1. Not given (rows 0): no subgroups. Every other member ignores it.
    var eval_subgroups: MemberMatrix
    # APPENDED 2026-12-28 (audit w1069a; additive, the layout word does not move). MEMBER_OP_FIT of a Pipeline or a search:
    # the `group_id` it was given for a fit below it (core/member_fit_handed.mojo), whose `groups` are its own splitter's.
    # `groups` at the same address is that one and no splitter's. Every other member ignores it.
    var group_ids: MemberMatrix

    def __init__(out self, route: DeviceRoute, state: Int = 0):
        self.layout = MEMBER_CALL_LAYOUT
        self.state = state
        self.route = route
        self.x = MemberMatrix()
        self.y = MemberMatrix()
        self.weights = MemberMatrix()
        self.dst = MemberMatrix()
        self.row_index = MemberMatrix()
        self.column_index = MemberMatrix()
        self.params = 0
        self.param_count = 0
        self.flags = 0
        self.fit_output = 0
        self.block = 0
        self.classes = 0
        self.class_counts = 0
        self.value = 0.0
        self.out_cols = 0
        self.out_dtype = MEMBER_DTYPE_UNSAID
        self.scope = MEMBER_SCOPE_NONE
        self.pin = 0
        self.devices = 0
        self.device_count = 0
        self.pin_kept = 0
        self.groups = MemberMatrix()
        self.eval_x = MemberMatrix()
        self.eval_y = MemberMatrix()
        self.pairs = MemberMatrix()
        self.pairs_weight = MemberMatrix()
        self.cat_keys = MemberMatrix()
        self.eval_cat_keys = MemberMatrix()
        self.permutation = MemberMatrix()
        self.y_given = MemberMatrix()
        self.y_pin = 0
        self.y_pin_kept = 0
        self.weights_pin = 0
        self.weights_pin_kept = 0
        self.targets = 0
        self.eval_groups = MemberMatrix()
        self.values = 0
        self.value_count = 0
        self.arrays = 0
        self.array_count = 0
        self.array_ranks = 0
        self.array_shapes = 0
        self.array_dtypes = 0
        self.array_keys = 0
        self.dsts = 0
        self.dst_count = 0
        self.dst_ranks = 0
        self.dst_shapes = 0
        self.dst_dtypes = 0
        self.result_sink = 0
        self.out_state = 0
        self.out_state_kind = -1
        self.out_states = 0
        self.out_state_count = 0
        self.x_text = MemberMatrix()
        self.x_text_info = MemberMatrix()
        self.eval_x_text = MemberMatrix()
        self.eval_x_text_info = MemberMatrix()
        self.keyword_output = 0
        self.array_copied = 0
        self.x_copied = False
        self.dst_minted = False
        self.positions_off = False
        self.eval_weights = MemberMatrix()
        self.labels_told = MemberMatrix()
        self.crossed = 0
        self.eval_subgroups = MemberMatrix()
        self.group_ids = MemberMatrix()

    def array_is_copy(self, i: Int) -> Bool:
        """Entry i of the array block is the core's copy for this call (`array_copied`; one bit test)."""
        return ((self.array_copied >> min(i, 63)) & 1) != 0

    @always_inline
    def came_home(mut self):
        """One step of this operation brought its words from the device to host memory (`crossed`); nothing on a CPU
        route. Called by the member beside the step, once a step and call."""
        if self.route.device != DEVICE_CPU:
            self.crossed += 1

    def on_cpu(self) -> Bool:
        """The member's RESOLVED device is the CPU (its route says so; no
        `device` field is read)."""
        return self.route.device == DEVICE_CPU


struct MemberRef(ImplicitlyCopyable, Movable):
    """A family's member entry of one image, resolved once (two words) plus
    its capability mask. The caller's member owner holds it beside the
    member's `DeviceRoute` and state handle.

    `work` (lane device-lock, 2026-12-06): the device-work table address
    (core/device_work_lock.mojo) `member_call` holds the lock with, resolved
    ONCE where the route is built (core/member_route_resolve.mojo
    `member_route`, the C library's and the Mojo API's states); 0 takes
    nothing (a CPU route, and every ref built with two words: the Python
    doors' members, whose doors hold the lock themselves after their GIL
    release, because a kind's union mask cannot promise that its entries never
    release the GIL inside)."""
    var entry: EntryRef
    var capabilities: Int
    var work: Int

    def __init__(out self, entry: EntryRef, capabilities: Int):
        self.entry = entry
        self.capabilities = capabilities
        self.work = 0

    def __init__(out self, entry: EntryRef, capabilities: Int, work: Int):
        self.entry = entry
        self.capabilities = capabilities
        self.work = work

    def can(self, capability: Int) -> Bool:
        """ONE capability bit is set (with a mask of several: any of them)."""
        return (self.capabilities & capability) != 0

    def has(self, needs: Int) -> Bool:
        """EVERY bit of the mask `needs` is set."""
        return (self.capabilities & needs) == needs


struct MemberPlan(Copyable, Movable):
    """Everything typed a caller's RUN needs to make members of one
    estimator: the family and its kind word, the resolved entry, the
    member's route and its hyperparameter words. Built once per member by
    the caller's UNPACK (bindings/member_boundary_door.mojo `member_admit`);
    workers read it and build their own `MemberCall` (`member_new`)."""
    var family: Int
    var kind: Int
    var member: MemberRef
    var route: DeviceRoute
    var params: List[Float64]
    var classes: Int
    # Layout 4 (THE 2-D y): a multi-output classifier's class count per
    # output, empty for one output (`classes` is its count).
    var class_counts: List[Int]
    # APPENDED 2026-11-21 (round 5). The member's device ids in rank order,
    # written by the family's admit from the public thread's device plan
    # (core/device_plan.mojo `device_plan_current(<the family's setting>)`),
    # empty = the one device of `route`. `member_call_of` hands them to every
    # call; the plan must outlive those calls (it already does: the owner).
    var devices: List[Int]
    # The caller's resident scope and X pin for this public operation (see
    # `MemberCall.scope`); the caller's UNPACK writes them after admit.
    var scope: Int
    var pin: Int
    # APPENDED 2026-11-24 (lane vdf-scope-pins): the y and weights pins of
    # this public operation (`MemberCall.y_pin`), 0: none offered.
    var y_pin: Int
    var weights_pin: Int
    # APPENDED 2026-12-09 (audit doors-meta G, P3 a): a NESTED estimator's own fit option words (MEMBER_FIT_OPTIONS)
    # and fit flags (C19), as its construction packed them for its standalone fit (core/member_host_door.mojo
    # `_fit_steps`), carried into a META's member set (ensemble/meta_admit.mojo `meta_nested_carry`) and handed to
    # its FIT by core/member_set_run.mojo's worker and RFE's fit (x_prep/prep_select_run.mojo `rfe_member_fit`).
    # Empty / 0 for every other plan (no allocation: an empty list); nothing else reads them.
    var fit_options: List[Float64]
    var fit_flags: Int
    # APPENDED 2026-12-09 (lane nested-meta, P3 a2 / a3 / b): a NESTED estimator's other construction words, carried
    # from its construction (ensemble/meta_admit.mojo `meta_nested_carry`) so its META hands them as its standalone
    # calls do (core/member_host_door.mojo `_apply`, `_aux_lend`, `_class_weight_given`):
    #   call_options  its call-stage option words (spec C22: MEMBER_FIT_OPTIONS on a non-fit call), handed to every
    #                 nested predict / transform / score / decision call (`member_call_options`)
    #   cw_given      the class-weight table of a class_weight dict whose member reads it as MEMBER_CW_GIVEN
    #                 (core/member_class_weight.mojo `member_cw_given_family`) in the member's reading dtype
    #                 (`MemberCwGiven`: float64 for SVC / LogisticRegression / LinearSVC, as their standalone fit),
    #                 built over the labels the META's fit hands the nested estimator
    #                 (core/member_plan_cw.mojo `member_plan_cw_values`), lent at every nested fit
    #   lent / lent_rows / lent_cols / lent_slot
    #                 its LENT ARRAY words (the record's aux: MEMBER_SEEDS_LENT), one dense float32 host view: the
    #                 ADDRESS of words the META's plan store entry owns (ensemble/ensemble_member.mojo
    #                 `MetaPlanSlot.lent`, freed with the META), so a plan copy (per unit, per fold) copies two words,
    #                 never the array; `lent_slot` MEMBER_LENT_NONE / _EVAL_X / _Y (the schema role's rule of
    #                 `_aux_view`); `lent_index` the entry's buffer (1-based; 0 none), re-pointed by a deep copy
    # Empty / 0 for every other plan: no allocation (empty lists), nothing else reads them.
    var call_options: List[Float64]
    var cw_given: MemberCwGiven
    var lent: Int
    var lent_rows: Int
    var lent_cols: Int
    var lent_slot: Int
    var lent_index: Int
    #   cw_keys / cw_word / cw_form
    #                 a class_weight DICT of a nested estimator its META fits on CODES (core/member_plan_cw.mojo
    #                 `member_plan_cw_spec`: [str keys, n, (key, weight) x n]), read over each fit's codes at the META's
    #                 fit; `cw_form` MEMBER_CW_FORM_OPTION (the tree families: the table after fit option word
    #                 `cw_word`), _GIVEN (x_linear: `cw_given`), _TAIL (Bagging / AdaBoost: their own words' tail)
    var cw_keys: List[Float64]
    var cw_word: Int
    var cw_form: Int
    #   cw_names      nested-meta AUDIT H: the fit's classes as scikit-learn prints them (code order), when `cw_keys`, whose
    #                 keys were labels, was keyed by the fit's codes (core/member_plan_cw.mojo `member_plan_cw_rekey`), so
    #                 an absent-key refusal of a fold names the labels, not their codes; empty otherwise (no allocation)
    var cw_names: List[String]
    #   log_proba_op / log_proba_query / log_proba_dtype
    #                 lane w695b: a NESTED estimator's OWN predict_log_proba, as its schema method states it (the
    #                 member operation, its family query (-1: none) and its output dtype), set once per nested
    #                 estimator at its META's construction (ensemble/meta_admit.mojo `meta_nested_of_state`). A META
    #                 whose predict_log_proba is its final estimator's (scikit-learn's RFE, Pipeline and searches call
    #                 `estimator_.predict_log_proba`) asks that method (ensemble/meta_pipeline_run.mojo
    #                 `meta_log_proba_own`) and takes the log of predict_proba only for a class without one. -1 for
    #                 every other plan: three words a plan copy carries, read once per predict_log_proba call
    var log_proba_op: Int
    var log_proba_query: Int
    var log_proba_dtype: Int
    #   answers_sparse
    #                 scikit-learn's transform of this plan is a SPARSE matrix: a nested encoder made with
    #                 sparse_output=True (ensemble/meta_admit.mojo `meta_nested_carry`), or a composition whose answer may
    #                 be one (a Pipeline's last step, any entry of a FeatureUnion or a ColumnTransformer). Every member
    #                 still writes dense rows; the host door makes the CSR answer (`member_answers_sparse`)
    var answers_sparse: Bool

    def __init__(out self):
        self.family = -1
        self.kind = 0
        self.member = MemberRef(entry_ref_unresolved(), 0)
        self.route = DeviceRoute(0)
        self.params = List[Float64]()
        self.classes = 0
        self.class_counts = List[Int]()
        self.devices = List[Int]()
        self.scope = MEMBER_SCOPE_NONE
        self.pin = 0
        self.y_pin = 0
        self.weights_pin = 0
        self.fit_options = List[Float64]()
        self.fit_flags = 0
        self.call_options = List[Float64]()
        self.cw_given = MemberCwGiven()
        self.lent = 0
        self.lent_rows = 0
        self.lent_cols = 0
        self.lent_slot = 0
        self.lent_index = 0
        self.cw_keys = List[Float64]()
        self.cw_word = -1
        self.cw_form = 0
        self.cw_names = List[String]()
        self.log_proba_op = -1
        self.log_proba_query = -1
        self.log_proba_dtype = -1
        self.answers_sparse = False


struct MemberCwGiven(Copyable, Movable):
    """A class_weight dict's k weights lent at a FIT as MEMBER_CW_GIVEN (`call.y_given`), in the member's reading
    dtype: float64 (`wide`: SVC, LogisticRegression and LinearSVC read the dict's own floats) or float32 (`narrow`:
    x_linear and SGD read float32 words in place; one rounding a weight). The one holder of a standalone fit's table
    (core/member_host_door.mojo `_fit_steps`, a local alive past the FIT) and of a nested estimator's
    (`MemberPlan.cw_given`, lent by `member_fit_lent`), so a nested estimator takes the same words as its standalone
    fit (lane core-owed-f: the plan held float32 only, so a nested SVC's bounds took each weight rounded once to
    float32 while a standalone SVC took float64). Empty: no table, no allocation."""
    var wide: List[Float64]
    var narrow: List[Float32]

    def __init__(out self):
        self.wide = List[Float64]()
        self.narrow = List[Float32]()

    def set(mut self, var weights: List[Float64], wide: Bool):
        """`weights` in the reading dtype: kept as they are (`wide`), else rounded once each to float32. Once per
        fit, k words."""
        self.narrow = List[Float32]()
        if wide:
            self.wide = weights^
            return
        self.wide = List[Float64]()
        self.narrow = List[Float32](capacity=len(weights))
        for c in range(len(weights)):  # small-loop(the fit's classes)
            self.narrow.append(Float32(weights[c]))

    def count(self) -> Int:
        """The table's class count (0: none)."""
        return len(self.wide) + len(self.narrow)

    def weight(self, c: Int) -> Float64:
        """Class `c`'s weight as the member reads it (a float32 word widened exactly)."""
        return self.wide[c] if len(self.wide) > 0 else Float64(self.narrow[c])

    def lend(self, mut call: MemberCall):
        """The table as `call.y_given` with MEMBER_CW_GIVEN, by address (the holder outlives the FIT: THE LIFETIME
        RULE). Nothing when empty. Two length tests."""
        if len(self.wide) > 0:
            call.y_given = MemberMatrix(Int(self.wide.unsafe_ptr()), len(self.wide), 1, MEMBER_F64)
            call.flags |= MEMBER_CW_GIVEN
        elif len(self.narrow) > 0:
            call.y_given = MemberMatrix(Int(self.narrow.unsafe_ptr()), len(self.narrow), 1, MEMBER_F32)
            call.flags |= MEMBER_CW_GIVEN


#: `MemberPlan.cw_form` (lane nested-meta P3 b): how a nested estimator's class_weight dict table reaches its fit.
comptime MEMBER_CW_FORM_NONE = 0
comptime MEMBER_CW_FORM_OPTION = 1
comptime MEMBER_CW_FORM_GIVEN = 2
comptime MEMBER_CW_FORM_TAIL = 3


#: `MemberPlan.lent_slot` (lane nested-meta): where a nested fit's lent array words go (core/member_host_door.mojo
#: `_aux_view`'s rule): none; `call.eval_x` (a regressor or classifier, or an estimator whose aux slot is eval_x);
#: `call.y` (an unsupervised member: its y gives way to the aux words, as scikit-learn ignores it).
comptime MEMBER_LENT_NONE = 0
comptime MEMBER_LENT_EVAL_X = 1
comptime MEMBER_LENT_Y = 2


def member_call_options(plan: MemberPlan, mut call: MemberCall):
    """A NESTED estimator's call-stage option words (spec C22; `MemberPlan.call_options`) on a non-fit `call` of it,
    as its standalone call hands them (core/member_host_door.mojo `_apply`: MEMBER_FIT_OPTIONS on a non-fit call,
    the words by address, no copy: the plan outlives the call). Call it AFTER the caller set `call.flags` (a meta
    forwarding its caller's flags overwrites them). One length test for every plan without (lane nested-meta, P3 a2)."""
    if len(plan.call_options) > 0:
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(plan.call_options.unsafe_ptr())
        call.param_count = len(plan.call_options)


def member_call_staged(plan: MemberPlan, state: Int) raises -> MemberCall:
    """`member_call_of` for a NON-FIT call of a nested member (predict, predict_proba, decision_function, transform,
    score): the plan's call-stage option words on it (`member_call_options`). Never for FIT, OUTPUTS, EXPORT or FREE
    (their `params` keep their meaning)."""
    var call = member_call_of(plan, state)
    member_call_options(plan, call)
    return call^


def member_fit_lent(plan: MemberPlan, mut call: MemberCall):
    """A NESTED estimator's lent words at its FIT, as its standalone fit lends them (lane nested-meta, P3 a3 / b):
    its lent array words (`MemberPlan.lent`, MEMBER_SEEDS_LENT, in `call.eval_x` or `call.y` by `lent_slot`:
    core/member_host_door.mojo `_aux_view`) and its class-weight table (`MemberPlan.cw_given`, MEMBER_CW_GIVEN in
    `call.y_given`: `_class_weight_given`). Views by address: the words live in the META's plan store entry (lent)
    and in the plan (cw_given), both alive past the fit (THE LIFETIME RULE). Two compares for every plan without."""
    # a plan whose words no entry holds (address 0 for a nonempty view) lends nothing rather than a null view
    if plan.lent_slot != MEMBER_LENT_NONE and (plan.lent != 0 or plan.lent_rows * plan.lent_cols == 0):
        var view = MemberMatrix(plan.lent, plan.lent_rows, plan.lent_cols, MEMBER_F32)
        call.flags |= MEMBER_SEEDS_LENT
        if plan.lent_slot == MEMBER_LENT_EVAL_X:
            call.eval_x = view
        else:
            call.y = view
    plan.cw_given.lend(call)


@always_inline
def member_fit_own(plan: MemberPlan, mut call: MemberCall):
    """A NESTED estimator's own construction words on a FIT `call` of it (lane nested-meta P3 a, a4): its fit option
    words (MEMBER_FIT_OPTIONS, by address: the plan outlives the fit), its fit flags (C19) and its lent words
    (`member_fit_lent`), as its standalone fit hands them. For a caller with no option words of its own (a chain's
    steps, AdaBoost's rounds, an IterativeImputer's steps); the member set's worker and RFE's rounds keep their own
    order (their callers' option words first). One length test and two compares for every plan without. Inlined: the
    call sits in the rounds of a fit."""
    if len(plan.fit_options) > 0:
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(plan.fit_options.unsafe_ptr())
        call.param_count = len(plan.fit_options)
    call.flags |= plan.fit_flags
    member_fit_lent(plan, call)


def member_publish[family: Int](mode: Int, vendor: Int, publisher: Int, entry: NativeDescriptorCall) raises:
    """Publish a family's member entry for the image (`mode` 1 identical /
    0 fast, `vendor` 0 CPU, 1 Metal, 2 CUDA, 3 HIP). Called once from the
    image's module initialization, after its kernel tables are published;
    `publisher` is any stable nonzero address of the image."""
    comptime assert family >= 0 and family < MEMBER_FAMILIES_LIMIT, "unknown member family"
    _ = member_table[family, 1](mode, vendor, publisher, entry)


def member_call(member: MemberRef, operation: Int, mut call: MemberCall) raises -> Int:
    """One member operation: one indirect call, the `MemberCall` passed by
    address from the caller's frame. No heap allocation, no table read. A
    refusal of the family is raised here with the family's words.

    THE DEVICE-WORK LOCK (lane device-lock; core/device_work_lock.mojo): a ref
    that carries a work address (a GPU route built by `member_route`) holds the
    device's lock for the operation, re-entrant for a META's nested member
    calls; a CPU route pays the one compare inside `device_work_take`."""
    var address: Array[Int, 1] = [Int(MutPointer(to=call))]
    var hold = DeviceWorkHold(member.work)
    var result = entry_ref_call(member.entry, operation, Int(address.unsafe_ptr()), 1, 0, 0, 0, 0)
    hold.give()
    # Integer addresses carry no lifetime: keep the envelope past the call.
    _ = address
    return result


def member_resolve[family: Int](route: DeviceRoute) raises -> MemberRef:
    """The member entry of the image `route` resolved to (its `mode` and
    `vendor` words), read ONCE per member by the caller's UNPACK, with its
    capability mask. Every refusal of the table (the family's image is not
    loaded, the ABI differs) happens here, never at call time."""
    var entry = member_table[family, 0](route.mode, route.vendor, 0, entry_ref_unresolved().call)
    var probe = MemberCall(route)
    var member = MemberRef(entry, 0)
    member.capabilities = member_call(member, MEMBER_OP_CAPABILITIES, probe)
    return member


def member_resolve_family(family: Int, route: DeviceRoute) raises -> MemberRef:
    """`member_resolve` for a family number read at run time from the
    member's class (bindings/member_boundary_door.mojo)."""
    var entry = member_table_resolve(family, route.mode, route.vendor, entry_ref_unresolved().call)
    var probe = MemberCall(route)
    var member = MemberRef(entry, 0)
    member.capabilities = member_call(member, MEMBER_OP_CAPABILITIES, probe)
    return member


def member_call_of(plan: MemberPlan, state: Int = 0) raises -> MemberCall:
    """A call of the planned member over `state` (0: none yet) carrying the
    plan's words: its hyperparameters, class count, device ids, and the
    caller's scope and pin. Every caller builds its calls here (or with
    `member_new`), never with a bare `MemberCall(route, state)`, so a word
    appended to the plan reaches the member without an edit at the caller."""
    var call = MemberCall(plan.route, state)
    call.params = Int(plan.params.unsafe_ptr())
    call.param_count = len(plan.params)
    call.classes = plan.classes
    call.class_counts = Int(plan.class_counts.unsafe_ptr()) if len(plan.class_counts) > 0 else 0
    call.devices = Int(plan.devices.unsafe_ptr()) if len(plan.devices) > 0 else 0
    call.device_count = len(plan.devices)
    call.scope = plan.scope
    call.pin = plan.pin
    call.y_pin = plan.y_pin
    call.weights_pin = plan.weights_pin
    return call^


def member_new(plan: MemberPlan) raises -> MemberCall:
    """A worker's own call holding a new unfitted state of the planned
    member. The worker frees it with `member_free` on every path."""
    var call = member_call_of(plan)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    return call^


def member_pin_settle(mut call: MemberCall) -> Int:
    """After a call that offered a pin token in `call.pin` (THE PIN RULE at
    `MemberCall.pin`): 1 when the member's cache took that call's reference
    (`call.pin_kept` nonzero), else 0. Read it after the call whether it
    returned or raised. The call then offers nothing; a caller that makes
    another call over the same pinned X writes the token again, backed by
    another reference it took at UNPACK (one reference per offering call: a
    member may take each one)."""
    var taken = 1 if call.pin != 0 and call.pin_kept != 0 else 0
    call.pin = 0
    call.pin_kept = 0
    return taken


def member_y_pin_settle(mut call: MemberCall) -> Int:
    """`member_pin_settle` for `call.y_pin` (THE PER-INPUT PINS at
    `MemberCall.y_pin`): 1 when the member's cache took that reference."""
    var taken = 1 if call.y_pin != 0 and call.y_pin_kept != 0 else 0
    call.y_pin = 0
    call.y_pin_kept = 0
    return taken


def member_weights_pin_settle(mut call: MemberCall) -> Int:
    """`member_pin_settle` for `call.weights_pin`: 1 when the member's cache
    took that reference."""
    var taken = 1 if call.weights_pin != 0 and call.weights_pin_kept != 0 else 0
    call.weights_pin = 0
    call.weights_pin_kept = 0
    return taken


def member_pins_offered(call: MemberCall) -> Bool:
    """Any of the three tokens (X, y, weights) is offered on `call`."""
    return call.pin != 0 or call.y_pin != 0 or call.weights_pin != 0


def member_kind_capabilities(plan: MemberPlan) raises -> Int:
    """The capability mask of THIS member's kind (a regressor of a family
    that also has classifiers is no classifier), where `plan.member.capabilities`
    is the family's union. One state is minted, asked and released: call it
    once per member class at UNPACK, never per unit."""
    var call = member_new(plan)
    var mask = 0
    try:
        mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, call)
    finally:
        member_free(plan, call)
    return mask


@always_inline
def member_block_view(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    """Block `block` (its name, not its index) of the fitted `state` on `plan`: a view of the member's own words, no copy,
    valid until the state's next fit, query, import or free. ONE BODY (lane w904): the shape and name readers, the
    several-device drivers and the graph functions each had this export. One member call."""
    var call = MemberCall(plan.route, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def member_own(plan: MemberPlan, state: Int) raises:
    """THE LIFETIME RULE: make the fitted `state` own every FIT buffer it
    still borrows, so it may outlive them. One capability question of the
    state's own kind; a kind without `MEMBER_BORROWS_FIT` is sent nothing
    and copies nothing, and a state that already owns its rows copies
    nothing. Call it ONCE per state that is kept past its fit buffers (at
    adoption), never per call. Raises the member's words when it cannot."""
    var call = MemberCall(plan.route, state)
    if (member_call(plan.member, MEMBER_OP_CAPABILITIES, call) & MEMBER_BORROWS_FIT) == 0:
        return
    call.flags = MEMBER_EXPORT_OWN
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)


def member_outputs(plan: MemberPlan, operation: Int, features: Int, targets: Int) raises -> Int:
    """The columns per row of `operation`'s output (`MEMBER_OP_PREDICT`,
    `_PREDICT_PROBA`, `_DECISION`, `_TRANSFORM`, ...) for a member of this
    plan fitted on `features` columns and `targets` target columns, asked
    BEFORE any state exists: a caller sizes its placed output buffers once,
    at UNPACK, and its workers write into them. No state is minted. A family
    that cannot know the width before a fit refuses in words; ask a fitted
    state with `member_outputs_of` then."""
    var call = member_call_of(plan)
    call.flags = operation
    call.x.cols = features
    call.y.cols = targets
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    return call.out_cols


def member_output_dtype(plan: MemberPlan, operation: Int, features: Int, targets: Int, unsaid: Int) raises -> Int:
    """The element type (`MEMBER_F32`, `_F64`, `_I32`, `_I64`) of
    `operation`'s `dst` for a member of this plan, asked before any state
    exists, as `member_outputs` asks the width; `unsaid` when the member does
    not answer it (a member published before the word existed). Once per
    member class at UNPACK: a caller places its buffer in that type and never
    learns it from a refused call."""
    var call = member_call_of(plan)
    call.flags = operation
    call.x.cols = features
    call.y.cols = targets
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    if call.out_dtype == MEMBER_DTYPE_UNSAID:
        return unsaid
    return call.out_dtype


def member_outputs_of(plan: MemberPlan, mut call: MemberCall, operation: Int) raises -> Int:
    """The columns per row of `operation`'s output for the call's live
    state (exact after its fit). `call.classes` comes back as the state's
    class count; `call.flags` is left as the caller had it."""
    var held = call.flags
    call.flags = operation
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    call.flags = held
    return call.out_cols


#: A composition's OUTPUTS answer of TRANSFORM, in `call.dst.dtype`: scikit-learn's answer is a sparse matrix (the
#: layout bit a sparse X's dtype word carries). Said by a Pipeline, a FeatureUnion and a ColumnTransformer only
comptime MEMBER_OUTPUTS_SPARSE = 1024
#: ... beside it (audit w1095a): a TRANSFORM given no dst and a result list appends that matrix's four CSR fields itself,
#: float32 values (a Pipeline whose last step does: core/member_chain.mojo `member_writes_csr`), so no caller holds rows x
#: columns words for it
comptime MEMBER_OUTPUTS_ENTRIES = 2048


def member_said_sparse(plan: MemberPlan, asked: MemberCall) -> Bool:
    """After an OUTPUTS ask of TRANSFORM (`asked`): the plan's transform is a sparse matrix. An encoder's plan says it
    itself, a composition's fitted state in the ask. One test for every plan that never answers one."""
    if not plan.answers_sparse:
        return False
    return plan.family != MEMBER_FAMILY_ENSEMBLE or (asked.dst.dtype & MEMBER_OUTPUTS_SPARSE) != 0


def member_answers_sparse(plan: MemberPlan, state: Int) raises -> Bool:
    """The fitted `state`'s transform is a sparse matrix: one OUTPUTS ask (`member_said_sparse`)."""
    var asked = member_call_of(plan, state)
    _ = member_outputs_of(plan, asked, MEMBER_OP_TRANSFORM)
    return member_said_sparse(plan, asked)


def member_free(plan: MemberPlan, mut call: MemberCall):
    """Release the call's state. Never raises: a worker calls it on its
    error path too, and a state that was never minted is nothing to free."""
    if call.state == 0:
        return
    try:
        _ = member_call(plan.member, MEMBER_OP_FREE, call)
    except:
        call.state = 0


def member_require(plan: MemberPlan, capability: Int, what: String) raises:
    """UNPACK: refuse in words, before any work, a member that lacks an
    operation the caller will ask for (every bit of `capability`). ONLY for a
    request that had no path before the member mark existed. A caller that
    served this class before the mark never calls this: it falls back to
    that path silently (`member_admit_serving`; MEMBER-ABI-V2.md, the
    fallback rule)."""
    if not plan.member.has(capability):
        raise Error("AttributeError: a " + member_family_name(plan.family) + " member has no " + what)


def member_call_from_spans(operation: Int, aa: Int, na: Int, np: Int, nf: Int) raises -> Int:
    """PROVIDER side: admit a member entry's spans and return the address of
    the caller's `MemberCall` (read it through
    `MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=...)`)."""
    if operation < 0 or operation >= MEMBER_OPERATION_COUNT or na != 1 or np != 0 or nf != 0 or not aa:
        raise Error("mojolearn: internal error (please report it): invalid request spans")
    var address = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[unsafe_offset=0]
    if not address:
        raise Error("mojolearn: internal error (please report it): null call address")
    if MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=address)[].layout != MEMBER_CALL_LAYOUT:
        raise Error("mojolearn: internal error (please report it): the caller's call layout differs (mixed binary versions)")
    return address


def member_score_lengths_refusal(rows: Int, got: Int) -> Error:
    """The one refusal of a score whose y length is not X's rows (w51-native, job 0105 parity_a members row 21: the
    generic score door and the forest classifier's own score each wrote it): scikit-learn's words, then the old
    package's score words (216b2387dc bindings/classical_labels_door.mojo:1767), both texts callers match on."""
    return Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(rows) + ", "
                 + String(got) + "] (y_true and y_pred lengths differ)")


def member_unsupported(family: String, operation: Int) raises:
    """The words of an operation a family's member does not answer."""
    var name = String("fit") if operation == MEMBER_OP_FIT else (
        String("predict") if operation == MEMBER_OP_PREDICT else (
        String("predict_proba") if operation == MEMBER_OP_PREDICT_PROBA else (
        String("decision_function") if operation == MEMBER_OP_DECISION else (
        String("score") if operation == MEMBER_OP_SCORE else (
        String("transform") if operation == MEMBER_OP_TRANSFORM else (
        String("inverse_transform") if operation == MEMBER_OP_INVERSE_TRANSFORM else (
        String("partial_fit") if operation == MEMBER_OP_PARTIAL_FIT else (
        String("predict_std") if operation == MEMBER_OP_PREDICT_STD else (
        String("score_samples") if operation == MEMBER_OP_SCORE_SAMPLES else (
        String("fitted-state export") if operation == MEMBER_OP_EXPORT else (
        String("fitted-state import") if operation == MEMBER_OP_IMPORT else String("operation ") + String(operation))))))))))))
    # lane w694: a caller that names its member with its own article ("an SGD member of kind 2", "an MCMC member")
    # is quoted as it is (the text read "a an SGD member of kind 2 member"); a bare name takes "an" before a vowel
    # ("an EllipticEnvelope member", was "a EllipticEnvelope"), "a" otherwise. The refusal path only
    if family.startswith("a ") or family.startswith("an "):
        raise Error("AttributeError: " + family + " has no " + name)
    var article = String("a ")
    if family.byte_length() > 0:
        var first = Int(family.as_bytes()[0])
        if (first == 65 or first == 69 or first == 73 or first == 79 or first == 85 or first == 97 or first == 101
                or first == 105 or first == 111 or first == 117):  # A E I O U a e i o u
            article = String("an ")
    raise Error("AttributeError: " + article + family + " member has no " + name)


#: The words of a sizing refusal of an output its CALL sizes (core/member_host_door.mojo `member_host_outputs_sized`;
#: core/member_present_entry.mojo `member_present_output_into` presents such an output as a RESULT of unknown width on
#: these words). Kept here so a member can say it too (`member_outputs_in_result`)
comptime MEMBER_NOT_SIZED_BEFORE_CALL = "is not sized before the call"


def member_outputs_in_result(family: String) raises:
    """MEMBER_OP_OUTPUTS of a member whose every method keeps its arrays in the call's RESULT (causal, survx): nothing
    is sized before the call, said in MEMBER_NOT_SIZED_BEFORE_CALL's words, so mojolearn_member_output_form /
    _call_form present the call's RESULT form (lane w17-core: the member answered member_unsupported's "has no
    operation 8", which the presented form passed on as a refusal: c.log 'restore SLearner: ... no operation 8',
    'restore RandomSurvivalForest: a survx member has no operation 8'). Once per sizing call."""
    raise Error("NotImplementedError: mojolearn core C API: the output of a " + family + " member "
        + MEMBER_NOT_SIZED_BEFORE_CALL + " (its methods keep their arrays in the call's RESULT): read a RESULT")
