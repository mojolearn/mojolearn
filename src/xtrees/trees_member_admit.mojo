# SPDX-License-Identifier: Apache-2.0
"""THE TREE FAMILIES' INPUT ADMISSION IN CORE (lane fam1-c, 2026-12-06): the input checks the Python doors of the
Tree (13), Forest (14), ExtraTrees (15), Dart (17) and IsolationForest (18) families make before the member call and
the members do not repeat, with the doors' words, for a caller with no Python (the C library, the Mojo API). Python-
free. The doors keep their own copies until the generated Python adapter replaces them (AGENTS.md "The order").

Called by core/member_host_surface.mojo `member_host_admit` / `member_host_admit_weights` (the shared admission;
wiring them in is the shared-file lane's, pass 2), at the points the doors raise these:

  trees_member_admit(...)           after the empty-X refusal (`admitted_rows_shape`), before the fit_xy stage:
      X non-finite     TREE, EXTRA_TREES: `admitted_finite_wording(est, "X")` (the forest door's one wording:
                       bindings/trees_public_lifecycle_native_door.mojo:149 defers the scan, bindings/
                       member_tree_boundary_door.mojo:456 raises TREES_NONFINITE, :225 rewords it as
                       `admitted_finite_entry_refuse`), as member_host_admit does for FOREST.
                       ISOLATION_FOREST (since lane w1101b for an INFINITY alone: a NaN is a missing value the
                       image takes): "mojolearn IsolationForest: X contains NaN or infinity"
                       (bindings/trees_public_iforest_door.mojo:67 `_NONFINITE`; the fit door :484 and the scoring
                       door), on fit and on every scoring call. The host image scans again in its own words
                       (isolation_forest/impl/isolation_forest.mojo:309, serially): the same double pass as the
                       Python door's path, no more.
      y codes          TREE, EXTRA_TREES, DART classifier fit: every code in 0 .. classes-1 (`admitted_codes_in_
                       range`); the Python doors encode the labels themselves, so this refusal exists on the C path
                       only (as member_host_admit's FOREST classifier).
      y non-finite     TREE, EXTRA_TREES regressor fit: `admitted_finite_wording(est, "y")` (the lifecycle door's
                       `classical_check_y`, bindings/trees_public_lifecycle_native_door.mojo:181).
  trees_member_admit_targets(...)   after the fit_xy stage, before the sample weights (the door's order:
                       bindings/member_tree_boundary_door.mojo:419-420 `_target_check` after `forest_refresh`):
      the deviance criteria's targets: TREE, FOREST, EXTRA_TREES regressor fit with criterion 'poisson' (y >= 0
                       with a positive sum), 'gamma' or 'inverse_gaussian' (y > 0), in the RF or ET words
                       (core/forest_config_run.mojo `forest_target_check`, the door's one body). The member does
                       not test them (core/forest_member_run.mojo); before this, the C path fitted a silent stump.
  trees_member_admit_weights(...)   the sample weights, after the targets: TREE, EXTRA_TREES: finite ("Input
                       sample_weight contains NaN or infinity.") and non-negative ("Negative values in data passed to
                       `sample_weight`"), the words of bindings/admitted_family_door.mojo FAMILY_NONFINITE_WEIGHTS /
                       FAMILY_NEGATIVE_WEIGHTS, as member_host_admit_weights does for FOREST
                       (`admit_weight_words`, member door :434; `trees_weighted_rows` :400).

GBDT (16) needs none here: its member repeats every data check of its doors in their words (gbdt/gbdt_member.mojo:
the targets, the class codes, the weights, nan_mode='Forbidden'). DART's targets and weights: its member's
(`dart_starts`, "a DART member reads no sample weights").

Cost: each scan is one pass split over the host's cores (core/host_finite_scan.mojo, core/admitted_ids.mojo, and
`_target_scan` here: y's finiteness, minimum and maximum, or the weights' finiteness and minimum, in ONE pass where
the door makes two or three), once per public call; the criterion is two word reads. Nothing here runs inside a
member's loop.
"""
from std.memory import bitcast
from core.admitted_refusals import admitted_finite_wording
from core.admitted_ids import admitted_codes_in_range
from core.host_finite_scan import host_all_finite_f32
from core.host_finite_scan import host_any_inf_f32  # lane w1101b
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from ensemble.forest_config_run import ForestConfig, forest_target_check
from ensemble.forest_member_run import FM_HEAD
from core.member_abi import (
    MemberMatrix, MEMBER_OP_FIT, MEMBER_F32, MEMBER_I32, MEMBER_CAN_CLASSIFIER,
)
from core.member_families import (
    MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_DART,
    MEMBER_FAMILY_ISOLATION_FOREST,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: bindings/trees_public_iforest_door.mojo `_NONFINITE` (the IsolationForest doors' words): core/member_admit_words.mojo
#: (lane split-seams-b, moved unchanged: the shared host surface names it), imported back
from core.member_admit_words import TREES_IFOREST_NONFINITE
#: bindings/admitted_family_door.mojo FAMILY_NONFINITE_WEIGHTS / FAMILY_NEGATIVE_WEIGHTS
comptime TREES_NONFINITE_WEIGHTS: StaticString = "Input sample_weight contains NaN or infinity."
comptime TREES_NEGATIVE_WEIGHTS: StaticString = "Negative values in data passed to `sample_weight`"
#: the forest criterion codes the deviance check compares (bindings/mojolearn/randomforest.py _REG_CRITERIA,
#: bindings/mojolearn/extratrees.py _CRITERION_*: the same codes in both layouts)
comptime _POISSON = 4
comptime _GAMMA = 5
comptime _INVERSE_GAUSSIAN = 6
#: the ET layout's criterion slot (bindings/trees_public_forest_door.mojo `_et_config`: slot 21)
comptime _ET_SLOT_CRITERION = 21


def _forest_like(family: Int) -> Bool:
    """The families whose doors are the forest door (one admission, one wording)."""
    return family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES


def trees_member_admit(family: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                       classes: Int, est: String) raises:
    """The tree families' part of `member_host_admit` (module note): X's finiteness, the class codes and a
    regressor's finite y, in the doors' order and words. `x`, `y` are the call's host views (rows 0: not given);
    a view of a dtype the member does not take is left to the member's own refusal."""
    if family == MEMBER_FAMILY_ISOLATION_FOREST:
        # (lane w1101b) IsolationForest takes a NaN in X as a missing value (isolation_forest/impl/missing_word.mojo)
        # and refuses an infinity: the one scan this branch made; the second runs for an X that is not finite alone
        if x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
            if host_any_inf_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
                raise Error(String(TREES_IFOREST_NONFINITE))
        return
    # TOMBSTONE-NOTE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C30): the Tree / ExtraTrees
    # branch (X's finite test, the class codes, a regressor's finite y) is gone: core/member_host_surface.mojo
    # `member_host_admit` runs the Forest body for families 13 and 15 (one body); recoverable at the parent of the
    # commit that removed it. What stays here: IsolationForest (above) and DART's class codes.
    if operation != MEMBER_OP_FIT or family != MEMBER_FAMILY_DART:
        return
    if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0:
        if y.dense_host(MEMBER_I32) and classes > 0 and not admitted_codes_in_range(y.data, y.rows * y.cols, 0, classes):
            raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1)
                + " (the C API takes the labels encoded as codes; " + est + ")")


def _criterion(params: List[Float64]) -> Int:
    """The forest member's criterion code from its NEW words: word 2 on the RF layout (word 1 == 0), the int
    reading of slot 21 on the ET layout (core/forest_member_run.mojo module note); -1 when the words hold none."""
    if len(params) < FM_HEAD:
        return -1
    if params[1] == 0.0:
        return Int(params[2])
    var at = FM_HEAD + 3 * _ET_SLOT_CRITERION
    if at >= len(params):
        return -1
    return Int(bitcast[DType.int64](params[at]))


@always_inline
def _finite_bits(v: Float32) -> Bool:
    """Not a NaN and not an infinity: the exponent bits are not all ones (core/host_finite_scan.mojo's test)."""
    return (bitcast[DType.uint32](v) & UInt32(0x7F800000)) != UInt32(0x7F800000)


def _target_scan(words: _F32P, n: Int) -> Tuple[Bool, Float32, Float32]:
    """(every value finite, the smallest, the largest) of the `n` (>= 1) float32 words of y in ONE pass split into
    contiguous row tasks across the host's cores (core/family_cast_impl.mojo `_family_extreme`'s split). The door
    makes the same three readings as three passes (bindings/trees_public_forest_door.mojo `_target_check`: the finite
    scan, then the minimum, then for Poisson the maximum); min and max are exact, so the answers are the three passes'
    for any split. The extremes are meaningful only when every value is finite (the caller reads them only then)."""
    # parallel: finiteness, minimum and maximum of y in one pass over row tasks across host cores
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var lows = List[Float32](length=tasks, fill=Float32(0))
    var highs = List[Float32](length=tasks, fill=Float32(0))
    # per task: 0 owns no row, 1 every value finite, 2 a NaN or an infinity seen
    var flags = List[UInt8](length=tasks, fill=UInt8(0))
    var low_ptr = rebind[_F32P](lows.unsafe_ptr())
    var high_ptr = rebind[_F32P](highs.unsafe_ptr())
    var flag_ptr = rebind[MutPointer[UInt8, MutUntrackedOrigin]](flags.unsafe_ptr())

    def _task(t: Int) {imm words, imm n, imm chunk, imm low_ptr, imm high_ptr, imm flag_ptr}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        if lo >= hi:
            return
        var low = words[unsafe_offset=lo]
        var high = low
        var verdict = UInt8(1)
        for i in range(lo, hi):  # native input marshaling: this task's words
            var v = words[unsafe_offset=i]
            if not _finite_bits(v):
                verdict = UInt8(2)
                break
            if v < low:
                low = v
            if v > high:
                high = v
        low_ptr.unsafe_store(t, low)
        high_ptr.unsafe_store(t, high)
        flag_ptr.unsafe_store(t, verdict)

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)
    var finite = True
    var seen = False
    var lowest = Float32(0)
    var highest = Float32(0)
    for t in range(tasks):  # driver-loop: over the row tasks' partials (at most one per core)
        if flags[t] == UInt8(2):
            finite = False
        elif flags[t] == UInt8(1):
            if not seen:
                lowest = lows[t]
                highest = highs[t]
                seen = True
            else:
                if lows[t] < lowest:
                    lowest = lows[t]
                if highs[t] > highest:
                    highest = highs[t]
    # the partials are read above: keep their storage alive past the tasks' last write
    _ = lows^
    _ = highs^
    _ = flags^
    return (finite, lowest, highest)


def trees_member_admit_targets(family: Int, kind_mask: Int, y: MemberMatrix, params: List[Float64]) raises:
    """The deviance criteria's target refusals of a forest-family regressor fit (module note), after the fit_xy
    stage: what the door's `_target_check` reads of y (every value finite; the smallest, and for Poisson the
    largest), in ONE parallel pass (`_target_scan`), then `forest_target_check` in the RF or ET words. Nothing for
    any other criterion, family or a classifier (one compare)."""
    if not (_forest_like(family) or family == MEMBER_FAMILY_FOREST) or (kind_mask & MEMBER_CAN_CLASSIFIER) != 0:
        return
    var code = _criterion(params)
    if code != _POISSON and code != _GAMMA and code != _INVERSE_GAUSSIAN:
        return
    if not y.dense_host(MEMBER_F32) or y.rows * y.cols <= 0:
        return
    var config = ForestConfig(params[1] != 0.0, List[Int](), List[Float64](), List[UInt8]())
    config.target_code = code
    config.poisson = _POISSON
    config.gamma = _GAMMA
    config.inverse_gaussian = _INVERSE_GAUSSIAN
    var scan = _target_scan(_F32P(unsafe_from_address=y.data), y.rows * y.cols)
    var finite = scan[0]
    var lowest = 0.0
    var highest = 1.0
    if finite:
        lowest = Float64(scan[1])
        if code == _POISSON and not lowest < 0.0:
            highest = Float64(scan[2])
    forest_target_check(config, finite, lowest, highest)


def trees_member_admit_weights(family: Int, weights: MemberMatrix) raises:
    """The sample weights of a Tree or ExtraTrees fit (module note): finite, then non-negative, in the doors'
    words, read in ONE parallel pass (`_target_scan`: the finiteness verdict, then the smallest value: the readings
    the two passes made). FOREST's are member_host_admit_weights' own."""
    if not _forest_like(family) or not weights.dense_host(MEMBER_F32):
        return
    var scan = _target_scan(_F32P(unsafe_from_address=weights.data), weights.rows)
    if not scan[0]:
        raise Error(String(TREES_NONFINITE_WEIGHTS))
    if scan[1] < 0:
        raise Error(String(TREES_NEGATIVE_WEIGHTS))
