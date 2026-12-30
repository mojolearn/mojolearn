# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""autograd/rule_rows.mojo IN A SPLIT BUILD (lane w1110, 2026-12-30; staged over it by tools/ops/capi_split.py; the rule
interface is autograd/rule_door.mojo): the same two names, `rule_rows_door` and `rule_rows_address`, and the same answers,
each question asked of THE UNIT THAT HOLDS THE RULE (core/split_unit.mojo SPLIT_OP_RULE) where the single library calls
the rows it compiles in. This module imports no rule and no rows, so a unit that holds a session (or a deriver) compiles
none: a family's rule changes its own unit's key and no other.

WHICH UNIT.
  a function ("stats.ttest_1samp")   the unit whose rows hold its entry table, which the FRONT answers as every caller's
                                     question about a function is answered (core/verify_c.mojo `verify_c_function_reads`
                                     under the name autograd/rule_door.mojo RULE_UNIT_OF; capi/mojolearn_core_capi.mojo
                                     `_function_reads_inside`), when that unit holds rules (`_holds_rules`); then the
                                     `rules` unit, which holds every family that has not moved to its own
  a function of a family whose tables lie in several units, or whose rule is a body of another unit's functions
                                     ONE unit of them, in place of the table's (`_beside`, a line a case), so that a rule is
                                     compiled once: an edit of a law's rule rebuilds statfit and not the seven units that hold
                                     the laws' tables
  an estimator's path ("PCA.transform": it starts with a capital letter), a state, a name of no function
                                     the `rules` unit
  a rule's handle                    the unit that answered it (autograd/rule_door.mojo RULE_UNIT_STRIDE)
The unit was loaded when the function ran (a rule is asked for a function the session has just called), or is loaded now,
once per process (core/split_unit.mojo `split_unit_entry`).

A WIRING LANE THAT MOVES A FAMILY TO ITS UNIT names the unit in `_holds_rules` and has the unit's root answer
SPLIT_OP_RULE with its rows; a family whose tables lie in several units is answered by ONE of them, and `_beside` says which.

CARE: what autograd/rule_door.mojo says of each operation, with one or two indirect calls through a unit's entry where the
single library makes a direct call, and, for the three questions asked by NAME (FIND, INLINE, WORDS), two questions of the
front (the function's id and its unit), once per function node per session, per call of a statement per binding, and on
a refusal's path. Nothing per element. State: none (the units' entries are core/split_unit.mojo's). Unsafe memory
operations: as autograd/rule_rows.mojo's."""
from core.entry_table import entry_ref_call
from core.split_unit import split_unit_entry, SPLIT_OP_RULE
from core.split_unit_names import SPLIT_UNIT_RULES, SPLIT_UNIT_DECOMPOSITION, SPLIT_UNIT_LINALGFN, SPLIT_UNIT_ROTATIONS
from core.split_unit_names import SPLIT_UNIT_SIGNAL, SPLIT_UNIT_FILTERS, SPLIT_UNIT_IMAGE, SPLIT_UNIT_STATS  # lane w1110b
from core.split_unit_names import SPLIT_UNIT_TAILS, SPLIT_UNIT_TAILSMORE, SPLIT_UNIT_TAILSLAST, SPLIT_UNIT_DISTS
from core.split_unit_names import SPLIT_UNIT_DISTSMORE, SPLIT_UNIT_DISTSLAST, SPLIT_UNIT_STATFIT, SPLIT_UNIT_STATFN
from core.split_unit_names import SPLIT_UNIT_PREPFN, SPLIT_UNIT_SPECTRAL, SPLIT_UNIT_SPARSEMAKE, SPLIT_UNIT_GRAPHFN
from core.split_unit_names import SPLIT_UNIT_META, SPLIT_UNIT_SPECIAL, SPLIT_UNIT_METRICSFN
from core.split_unit_names import SPLIT_UNIT_NNSESSION, SPLIT_UNIT_INTERPOLATE, SPLIT_UNIT_RANDOM
from core.split_unit_names import SPLIT_UNIT_OPTIMIZE, SPLIT_UNIT_OPTSEARCH, SPLIT_UNIT_INTEGRATE, SPLIT_UNIT_LINEAR
from core.split_unit_names import SPLIT_UNIT_DENSITY, SPLIT_UNIT_SURVIVAL, SPLIT_UNIT_PHARMA, SPLIT_UNIT_SERIES  # lane w1110d
from core.verify_c import VerifyC3, verify_c_function_find, verify_c_function_reads
from autograd.rule_door import (
    RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_INLINE, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_OP_FAILED, RULE_OP_WORDS,
    RULE_OP_MEMBER, RULE_UNIT_STRIDE, RULE_UNIT_OF, rule_ask_at, rule_made_at, rule_number, rule_unit,
)


def _holds_rules(unit: Int) -> Bool:
    """Whether unit `unit` answers SPLIT_OP_RULE with rows of its own families (module note, A WIRING LANE). The `rules`
    unit is asked last whatever this says.
      linalgfn                  the linalg functions' rules (decomposition/rule_rows_linalg.mojo)
      decomposition             utils.extmath.fast_logdet's, sparse_encode's (decomposition/rule_rows_logdet.mojo)
      rotations                 spatial.transform's (astro/rule_rows_rotations.mojo)
      signal                    fft's and signal's (signal/rule_rows_signal.mojo), the integrals of samples'
                                (signal/rule_rows_integrals.mojo)
      image                     image's, medimg's, ndimage's and neuralops' (image/rule_rows_image.mojo)
      stats                     pde's (pde/rule_rows_pde.mojo), spatial's points', the distances' and the pairwise kernels'
                                (spatial/rule_rows_spatial.mojo), astro's (astro/rule_rows_astro.mojo), the covariances'
                                (covariance/rule_rows_covariance.mojo), the chains' diagnostics' and the empirical
                                variogram's (bayes/rule_rows_bayes.mojo)
      metricsfn                 the metrics' (metricsfn/rule_rows_metrics.mojo)
      density                   cluster.hierarchy's (hierarchy/rule_rows_hierarchy.mojo)
      survival                  survival's, the beats' and the scorecard's (survival/rule_rows_survival.mojo)
      pharma                    the drug studies' (pharmadev/rule_rows_pharma.mojo)
      series                    the stationarity test's (tsa/rule_rows_tsa.mojo)
      special                   special's, and utils.extmath.softmax's (signal/rule_rows_special.mojo)
      optimize                  optimize's (optimize/rule_rows_optimize.mojo), the initial value problems', whose table it
                                holds (optimize/rule_rows_ivp.mojo), and the portfolios' (portfolio/rule_rows_portfolio.mojo)
      integrate                 no rule: why, in words (optimize/rule_rows_integrate.mojo)
      linear                    the isotonic fit's (x_linear/rule_rows_linear.mojo)
      interpolate               interpolate's, interpolate.ppoly's among them (interpolate/rule_rows_interpolate.mojo)
      random                    simulated paths' and prices' (mcrisk/rule_rows_mcrisk.mojo)
      nnsession                 training's losses and backwards' (training/rule_rows_training.mojo)
      statfit                   the distributions' (metricsfn/rule_rows_laws.mojo)
      statfn                    the statistics' (metricsfn/rule_rows_samples.mojo)
      prepfn                    utils' and the preprocessing functions' (x_prep/rule_rows_utils.mojo)
      spectral                  sparse.linalg's (spectral/rule_rows_sparse.mojo)
      sparsemake                sparse's constructions (formats/rule_rows_sparse_make.mojo)
      graphfn                   sparse.csgraph's and a graph of neighbours' (decomposition/rule_rows_graphs.mojo)
      meta                      the sums of shards (training/rule_rows_shards.mojo), the conformal intervals'
                                (conformal/rule_rows_conformal.mojo) and drawn rows' (resample/rules_drawn.mojo)"""
    return (unit == SPLIT_UNIT_DECOMPOSITION or unit == SPLIT_UNIT_LINALGFN or unit == SPLIT_UNIT_ROTATIONS
            or unit == SPLIT_UNIT_SIGNAL or unit == SPLIT_UNIT_IMAGE or unit == SPLIT_UNIT_STATS
            or unit == SPLIT_UNIT_STATFIT or unit == SPLIT_UNIT_STATFN or unit == SPLIT_UNIT_PREPFN
            or unit == SPLIT_UNIT_SPECTRAL or unit == SPLIT_UNIT_SPARSEMAKE or unit == SPLIT_UNIT_GRAPHFN
            or unit == SPLIT_UNIT_META or unit == SPLIT_UNIT_SPECIAL
            or unit == SPLIT_UNIT_OPTIMIZE or unit == SPLIT_UNIT_INTEGRATE
            or unit == SPLIT_UNIT_LINEAR or unit == SPLIT_UNIT_NNSESSION
            or unit == SPLIT_UNIT_INTERPOLATE or unit == SPLIT_UNIT_RANDOM or unit == SPLIT_UNIT_METRICSFN
            or unit == SPLIT_UNIT_DENSITY or unit == SPLIT_UNIT_SURVIVAL or unit == SPLIT_UNIT_PHARMA
            or unit == SPLIT_UNIT_SERIES)


def _unit_of(name: String) -> Int:
    """The unit whose rows hold function `name`, -1 for a name that is no function's (an estimator's path, a word of the
    door) and where the front has no such function. Two questions of the front, each one call."""
    var view = name.as_bytes()
    if len(view) == 0 or Int(view[0]) == ord("@") or (Int(view[0]) >= ord("A") and Int(view[0]) <= ord("Z")):
        return -1
    try:
        return verify_c_function_reads(verify_c_function_find(name), String(RULE_UNIT_OF)) - 1
    except:
        return -1


def _beside(table: Int, name: String) -> Int:
    """The unit whose rows hold the rule of function `name`, whose entry table is the unit `table`'s: another one where the
    family's tables lie in several units, of which one compiles the rules, or where the rule is a body of the other unit's
    functions (module note, WHICH UNIT); else `table` itself. A few compares, as often as `_unit_of` is asked."""
    if (table == SPLIT_UNIT_TAILS or table == SPLIT_UNIT_TAILSMORE or table == SPLIT_UNIT_TAILSLAST
            or table == SPLIT_UNIT_DISTS or table == SPLIT_UNIT_DISTSMORE or table == SPLIT_UNIT_DISTSLAST):
        # the laws (metricsfn/rule_rows_laws.mojo), but the special functions of the first unit's table (betainc .. gdtrc)
        return SPLIT_UNIT_SPECIAL if name.startswith("special.") else SPLIT_UNIT_STATFIT
    if table == SPLIT_UNIT_OPTSEARCH:
        return SPLIT_UNIT_OPTIMIZE  # (optimize/rule_rows_optimize.mojo)
    if table == SPLIT_UNIT_FILTERS:
        return SPLIT_UNIT_SIGNAL  # (signal/rule_rows_signal.mojo)
    if table == SPLIT_UNIT_DECOMPOSITION and name.startswith("linalg."):
        return SPLIT_UNIT_LINALGFN  # (decomposition/rule_rows_linalg.mojo)
    if table == SPLIT_UNIT_DECOMPOSITION and name == "covariance.graphical_lasso":
        return SPLIT_UNIT_STATS  # (covariance/rules_graphical_lasso.mojo, beside covariance's others)
    if table == SPLIT_UNIT_LINALGFN and name.startswith("sparse."):
        return SPLIT_UNIT_SPECTRAL  # (spectral/rule_rows_sparse.mojo)
    if table == SPLIT_UNIT_LINALGFN and name == "spatial.procrustes":
        return SPLIT_UNIT_STATS  # (spatial/rules_points.mojo, beside spatial's others)
    if table == SPLIT_UNIT_METRICSFN and name == "model_selection.train_test_split":
        return SPLIT_UNIT_META  # (resample/rules_drawn.mojo, whose rule is resample's and shuffle's)
    if table == SPLIT_UNIT_PREPFN:
        if name.find(".") < 0:
            return SPLIT_UNIT_STATFN  # (quantile, median and their NaN forms: metricsfn/rule_rows_samples.mojo)
        if name.startswith("metrics."):
            return SPLIT_UNIT_STATS  # (dist_to_rdist, rdist_to_dist: spatial/rules_distances.mojo's names and orders)
    if table == SPLIT_UNIT_INTEGRATE and name == "interpolate.ppoly":
        return SPLIT_UNIT_INTERPOLATE  # (interpolate/rules_maps.mojo `_evaluate`, which is bpoly's and bspline's)
    return table


def _ask_unit(unit: Int, operation: Int, ask: Int, made: Int) raises:
    """Question `operation` of unit `unit` (SPLIT_OP_RULE: ints [operation], addresses [the ask, the answer])."""
    var addresses: List[Int] = [ask, made]
    var ints: List[Int] = [operation]
    var floats = List[Float64]()
    _ = entry_ref_call(split_unit_entry(unit), SPLIT_OP_RULE, addresses, ints, floats)


def _asked(operation: Int, ask_at: Int, made_at: Int) raises:
    """One question, of the unit it belongs to (module note, WHICH UNIT)."""
    var ask = rule_ask_at(ask_at)
    var made = rule_made_at(made_at)
    if (operation == RULE_OP_BUILD or operation == RULE_OP_EXTENT or operation == RULE_OP_UNMET
            or operation == RULE_OP_FAILED or operation == RULE_OP_MEMBER):
        # by the rule's handle: the unit that answered it reads the rule's own number (an estimator's path, RULE_OP_MEMBER:
        # the `rules` unit, whatever the handle says; its rule, if it has one, was answered there)
        var handle = ask[].rule
        var unit = rule_unit(handle)
        if unit < 0 or operation == RULE_OP_MEMBER:
            unit = SPLIT_UNIT_RULES
        ask[].rule = rule_number(handle)
        try:
            _ask_unit(unit, operation, ask_at, made_at)
        finally:
            ask[].rule = handle
        return
    var own = -1
    if operation == RULE_OP_FIND or operation == RULE_OP_INLINE or operation == RULE_OP_WORDS:
        own = _beside(_unit_of(ask[].name), ask[].name)
    if own >= 0 and own != SPLIT_UNIT_RULES and _holds_rules(own):
        _ask_unit(own, operation, ask_at, made_at)
        if operation == RULE_OP_FIND and made[].rule >= 0:
            made[].rule += (own + 1) * RULE_UNIT_STRIDE
            return
        if operation == RULE_OP_INLINE and (made[].ruled or made[].text.byte_length() > 0):
            return
    _ask_unit(SPLIT_UNIT_RULES, operation, ask_at, made_at)
    if operation == RULE_OP_FIND and made[].rule >= 0:
        made[].rule += (SPLIT_UNIT_RULES + 1) * RULE_UNIT_STRIDE


def rule_rows_door(operation: Int, ask: Int, made: Int) abi("C") -> Int:
    """The rule door (autograd/rule_rows.mojo's, in a split library): 0; or 1 with what was raised in `made.error`."""
    try:
        _asked(operation, ask, made)
        return 0
    except problem:
        rule_made_at(made)[].error = String(problem)
        return 1


def rule_rows_address() -> Int:
    """The address of `rule_rows_door` in this image. No state: the address of a function."""
    var door: VerifyC3 = rule_rows_door
    var address = Pointer(to=door).unsafe_bitcast[Int]()[]
    _ = door  # (the address was read from this value: alive past the read, AGENTS.md part 6)
    return address
