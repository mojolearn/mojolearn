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
                       ISOLATION_FOREST: "mojolearn IsolationForest: X contains NaN or infinity"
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

Cost: each scan is one pass split over the host's cores (core/host_finite_scan.mojo, core/admitted_ids.mojo,
core/family_cast_impl.mojo), once per public call, where the Python door makes the same pass; the criterion is
two word reads. Nothing here runs inside a member's loop.
"""
from std.memory import bitcast
from core.admitted_refusals import admitted_finite_wording
from core.admitted_ids import admitted_codes_in_range
from core.host_finite_scan import host_all_finite_f32
from core.family_cast_impl import family_min_f32, family_max_f32
from core.forest_config_run import ForestConfig, forest_target_check
from core.forest_member_run import FM_HEAD
from core.member_abi import (
    MemberMatrix, MEMBER_OP_FIT, MEMBER_F32, MEMBER_I32, MEMBER_CAN_CLASSIFIER,
)
from core.member_families import (
    MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_DART,
    MEMBER_FAMILY_ISOLATION_FOREST,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: bindings/trees_public_iforest_door.mojo `_NONFINITE` (the IsolationForest doors' words)
comptime TREES_IFOREST_NONFINITE: StaticString = "mojolearn IsolationForest: X contains NaN or infinity"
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
        if x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
            raise Error(String(TREES_IFOREST_NONFINITE))
        return
    var forest_like = _forest_like(family)
    if forest_like and x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data),
                                                                            x.rows * x.cols):
        raise Error(admitted_finite_wording(est, "X"))
    if operation != MEMBER_OP_FIT or not (forest_like or family == MEMBER_FAMILY_DART):
        return
    if (kind_mask & MEMBER_CAN_CLASSIFIER) != 0:
        if y.dense_host(MEMBER_I32) and classes > 0 and not admitted_codes_in_range(y.data, y.rows * y.cols, 0, classes):
            raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1)
                + " (the C API takes the labels encoded as codes; " + est + ")")
    elif forest_like and y.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=y.data),
                                                                              y.rows * y.cols):
        raise Error(admitted_finite_wording(est, "y"))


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


def trees_member_admit_targets(family: Int, kind_mask: Int, y: MemberMatrix, params: List[Float64]) raises:
    """The deviance criteria's target refusals of a forest-family regressor fit (module note), after the fit_xy
    stage: what the door's `_target_check` reads of y (every value finite; the smallest, and for Poisson the
    largest, each only when the one before passed), then `forest_target_check` in the RF or ET words. Nothing for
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
    var words = _F32P(unsafe_from_address=y.data)
    var n = y.rows * y.cols
    var finite = host_all_finite_f32(words, n)
    var lowest = 0.0
    var highest = 1.0
    if finite:
        lowest = Float64(family_min_f32(words, n))
        if code == _POISSON and not lowest < 0.0:
            highest = Float64(family_max_f32(words, n))
    forest_target_check(config, finite, lowest, highest)


def trees_member_admit_weights(family: Int, weights: MemberMatrix) raises:
    """The sample weights of a Tree or ExtraTrees fit (module note): finite, then non-negative, in the doors'
    words. FOREST's are member_host_admit_weights' own."""
    if not _forest_like(family) or not weights.dense_host(MEMBER_F32):
        return
    var words = _F32P(unsafe_from_address=weights.data)
    if not host_all_finite_f32(words, weights.rows):
        raise Error(String(TREES_NONFINITE_WEIGHTS))
    if family_min_f32(words, weights.rows) < 0:
        raise Error(String(TREES_NEGATIVE_WEIGHTS))
