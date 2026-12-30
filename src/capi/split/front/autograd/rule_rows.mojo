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
                                     `_function_reads_inside`), when that unit holds rules (`_holds_rules`)
  a function of a family whose tables lie in several units, or whose rule is a body of another unit's functions
                                     ONE unit of them, in place of the table's (`_beside`, a line a case), so that a rule is
                                     compiled once: an edit of a law's rule rebuilds statfit and not the seven units that hold
                                     the laws' tables
  an estimator's path ("PCA.transform": it starts with a capital letter; lane w1110e)
                                     the unit whose rows hold the class's member family, which the front answers to the same
                                     question under the name "@unit:PCA" (capi/mojolearn_core_capi.mojo `_function_reads_inside`),
                                     or the one `_beside` names in its place where classes of several units share the body of
                                     their rules (the kernels', the Gaussian densities', the forecasters', the layers'). WORDS
                                     that unit has none of are the unit meta's: why a class has no rule, for every family
                                     (ensemble/rule_rows_reasons.mojo)
  a kernel object's state            the unit of the kernels' rules
  a rule's handle                    the unit that answered it (autograd/rule_door.mojo RULE_UNIT_STRIDE)
The unit was loaded when the function ran (a rule is asked for a function the session has just called), or is loaded now,
once per process (core/split_unit.mojo `split_unit_entry`).

A WIRING LANE THAT MOVES A FAMILY TO ITS UNIT names the unit in `_holds_rules` and has the unit's root answer
SPLIT_OP_RULE with its rows; a family whose tables lie in several units is answered by ONE of them, and `_beside` says which.

CARE: what autograd/rule_door.mojo says of each operation, with one or two indirect calls through a unit's entry where the
single library makes a direct call, and, for the questions asked by NAME (FIND, INLINE, WORDS, FIT_KEYS, and MEMBER of a
node without a rule), two questions of the front (the function's id and its unit; of a class, one), once per function node
per session, per call of a statement per binding, and on a refusal's path. Nothing per element. State: none (the units' entries are core/split_unit.mojo's). Unsafe memory
operations: as autograd/rule_rows.mojo's."""
from core.entry_table import entry_ref_call
from core.split_unit import split_unit_entry, SPLIT_OP_RULE
from core.split_unit_names import SPLIT_UNIT_DECOMPOSITION, SPLIT_UNIT_LINALGFN, SPLIT_UNIT_ROTATIONS
from core.split_unit_names import SPLIT_UNIT_SIGNAL, SPLIT_UNIT_FILTERS, SPLIT_UNIT_IMAGE, SPLIT_UNIT_STATS  # lane w1110b
from core.split_unit_names import SPLIT_UNIT_TAILS, SPLIT_UNIT_TAILSMORE, SPLIT_UNIT_TAILSLAST, SPLIT_UNIT_DISTS
from core.split_unit_names import SPLIT_UNIT_DISTSMORE, SPLIT_UNIT_DISTSLAST, SPLIT_UNIT_STATFIT, SPLIT_UNIT_STATFN
from core.split_unit_names import SPLIT_UNIT_PREPFN, SPLIT_UNIT_SPECTRAL, SPLIT_UNIT_SPARSEMAKE, SPLIT_UNIT_GRAPHFN
from core.split_unit_names import SPLIT_UNIT_META, SPLIT_UNIT_SPECIAL, SPLIT_UNIT_METRICSFN
from core.split_unit_names import SPLIT_UNIT_NNSESSION, SPLIT_UNIT_INTERPOLATE, SPLIT_UNIT_RANDOM
from core.split_unit_names import SPLIT_UNIT_OPTIMIZE, SPLIT_UNIT_OPTSEARCH, SPLIT_UNIT_INTEGRATE, SPLIT_UNIT_LINEAR
from core.split_unit_names import SPLIT_UNIT_DENSITY, SPLIT_UNIT_SURVIVAL, SPLIT_UNIT_PHARMA, SPLIT_UNIT_SERIES  # lane w1110d
from core.split_unit_names import SPLIT_UNIT_CLUSTER, SPLIT_UNIT_MSELCV  # lane w1110e, and the classes' units
from core.split_unit_names import SPLIT_UNIT_PREPSEL, SPLIT_UNIT_KERNEL, SPLIT_UNIT_PROB, SPLIT_UNIT_NEIGHBORS
from core.split_unit_names import SPLIT_UNIT_NNMODELS, SPLIT_UNIT_NNLAYER
from core.verify_c import VerifyC3, verify_c_function_find, verify_c_function_reads
from autograd.rule_door import (
    RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_INLINE, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_OP_FAILED, RULE_OP_WORDS,
    RULE_OP_MEMBER, RULE_OP_STATE, RULE_OP_COMPOSED, RULE_UNIT_STRIDE, RULE_UNIT_OF, RULE_WORDS_NET_MOVED,
    rule_ask_at, rule_made_at, rule_number, rule_unit,
)


def _holds_rules(unit: Int) -> Bool:
    """Whether unit `unit` answers SPLIT_OP_RULE with rows of its own families (module note, A WIRING LANE). THE FUNCTIONS'
    RULES:
      linalgfn                  the linalg functions' rules (decomposition/rule_rows_linalg.mojo)
      decomposition             utils.extmath.fast_logdet's, sparse_encode's (decomposition/rule_rows_logdet.mojo)
      rotations                 spatial.transform's (astro/rule_rows_rotations.mojo)
      signal                    fft's and signal's (signal/rule_rows_signal.mojo), the integrals of samples'
                                (signal/rule_rows_integrals.mojo)
      image                     image's, medimg's, ndimage's and neuralops' (image/rule_rows_image.mojo)
      stats                     pde's (pde/rule_rows_pde.mojo), spatial's points', the distances' and the pairwise kernels'
                                (spatial/rule_rows_spatial.mojo), astro's (astro/rule_rows_astro.mojo), the covariances'
                                (covariance/rule_rows_covariance.mojo), the chains' diagnostics' and the empirical
                                variogram's (bayes/rule_rows_bayes.mojo), causal's (causal/rule_rows_causal.mojo)
      cluster                   cluster's functions' (cluster/rule_rows_cluster.mojo)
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
                                (conformal/rule_rows_conformal.mojo) and drawn rows' (resample/rules_drawn.mojo)
    AND THE CLASSES' (lane w1110e), beside a unit's functions' or alone:
      linear                    the linear models' and the scalers' (x_linear/rule_rows_models.mojo)
      prepsel                   the preprocessing and selection classes' (x_prep/rule_rows_transformers.mojo)
      kernel                    the kernel methods', the processes' and their kernel objects', and what a kernel's state shows
                                (kernel_methods/rule_rows_kernels.mojo)
      prob                      naive Bayes', the discriminants' and the mixtures' (naive_bayes/rule_rows_densities.mojo)
      cluster                   the centroid fits' (cluster/rule_rows_clusterers.mojo)
      density                   Birch's and FeatureAgglomeration's (hierarchy/rule_rows_merges.mojo)
      decomposition             the decompositions' (decomposition/rule_rows_components.mojo)
      nnmodels                  the perceptrons' (sequence/rule_rows_perceptron.mojo)
      nnlayer                   the layers', the blocks' and Sequential's (sequence/rule_rows_layers.mojo)
      series                    the forecasters' (tsa/rule_rows_forecasters.mojo)
      signal                    the spherical transforms' and the spatial filters' (signal/rule_rows_transforms.mojo)
      stats                     the covariances', the variogram's, the causal learners', MixedLM's (covariance/rule_rows_estimators.mojo)
      random                    the copulas' (mcrisk/rule_rows_copulas.mojo)
      survival                  the survival fitters' and ComBat's (survival/rule_rows_hazards.mojo)
      meta                      the selectors over an estimator (ensemble/rule_rows_selectors.mojo)
      image                     PatchExtractor's (image/rule_rows_extractors.mojo)"""
    return (unit == SPLIT_UNIT_DECOMPOSITION or unit == SPLIT_UNIT_LINALGFN or unit == SPLIT_UNIT_ROTATIONS
            or unit == SPLIT_UNIT_SIGNAL or unit == SPLIT_UNIT_IMAGE or unit == SPLIT_UNIT_STATS
            or unit == SPLIT_UNIT_STATFIT or unit == SPLIT_UNIT_STATFN or unit == SPLIT_UNIT_PREPFN
            or unit == SPLIT_UNIT_SPECTRAL or unit == SPLIT_UNIT_SPARSEMAKE or unit == SPLIT_UNIT_GRAPHFN
            or unit == SPLIT_UNIT_META or unit == SPLIT_UNIT_SPECIAL
            or unit == SPLIT_UNIT_OPTIMIZE or unit == SPLIT_UNIT_INTEGRATE
            or unit == SPLIT_UNIT_LINEAR or unit == SPLIT_UNIT_NNSESSION
            or unit == SPLIT_UNIT_INTERPOLATE or unit == SPLIT_UNIT_RANDOM or unit == SPLIT_UNIT_METRICSFN
            or unit == SPLIT_UNIT_DENSITY or unit == SPLIT_UNIT_SURVIVAL or unit == SPLIT_UNIT_PHARMA
            or unit == SPLIT_UNIT_SERIES or unit == SPLIT_UNIT_CLUSTER or unit == SPLIT_UNIT_PREPSEL
            or unit == SPLIT_UNIT_KERNEL or unit == SPLIT_UNIT_PROB or unit == SPLIT_UNIT_NNMODELS
            or unit == SPLIT_UNIT_NNLAYER)


def _names_a_class(name: String) -> Bool:
    """Whether `name` is an estimator's path ("PCA.transform"): it starts with a capital letter, a function's does not."""
    var view = name.as_bytes()
    return len(view) > 0 and Int(view[0]) >= ord("A") and Int(view[0]) <= ord("Z")


def _unit_of(name: String) -> Int:
    """The unit whose rows hold function `name`, or the member family of the class whose method `name` is ("PCA.transform");
    -1 for a word of the door and where the front has no such function or class. Two questions of the front, of a class one."""
    var view = name.as_bytes()
    if len(view) == 0 or Int(view[0]) == ord("@"):
        return -1
    try:
        if _names_a_class(name):
            var dot = name.find(".")
            var owner = String(name[byte=:dot]) if dot > 0 else name.copy()
            return verify_c_function_reads(-1, String(RULE_UNIT_OF) + ":" + owner) - 1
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
    if table == SPLIT_UNIT_MSELCV:
        return SPLIT_UNIT_METRICSFN  # (no rule: why, in words, as of model_selection's other functions)
    if table == SPLIT_UNIT_PREPFN:
        if name.find(".") < 0:
            return SPLIT_UNIT_STATFN  # (quantile, median and their NaN forms: metricsfn/rule_rows_samples.mojo)
        if name == "preprocessing.power_transform":
            return SPLIT_UNIT_STATFN  # (metricsfn/rules_powers.mojo: stats.boxcox's transform and best lambda, a column at a time)
        if name.startswith("metrics."):
            return SPLIT_UNIT_STATS  # (dist_to_rdist, rdist_to_dist: spatial/rules_distances.mojo's names and orders)
    if table == SPLIT_UNIT_INTEGRATE and name == "interpolate.ppoly":
        return SPLIT_UNIT_INTERPOLATE  # (interpolate/rules_maps.mojo `_evaluate`, which is bpoly's and bspline's)
    # classes (lane w1110e): `table` is the unit of the class's member family
    if table == SPLIT_UNIT_NEIGHBORS:
        return SPLIT_UNIT_KERNEL  # (KernelPCA, OneClassSVM, SVGP, the label propagations, the kernel samplers: the kernels' body)
    if table == SPLIT_UNIT_PROB:
        # (the processes and their kernel objects: the kernels' body; naive Bayes and the discriminants keep their unit)
        if name.find("NB.") > 0 or name.find("DiscriminantAnalysis.") > 0:
            return SPLIT_UNIT_PROB
        return SPLIT_UNIT_KERNEL
    if table == SPLIT_UNIT_PREPSEL and name == "RobustScaler.fit_transform":
        return SPLIT_UNIT_PREPFN  # (x_prep/rule_rows_robust.mojo: preprocessing.robust_scale's formula)
    if table == SPLIT_UNIT_DENSITY and name.startswith("KernelDensity."):
        return SPLIT_UNIT_KERNEL
    if table == SPLIT_UNIT_CLUSTER and name.find("GaussianMixture.") >= 0:
        return SPLIT_UNIT_PROB  # (the Gaussian densities' body: naive_bayes/rules_densities.mojo)
    if table == SPLIT_UNIT_NNMODELS and not name.startswith("MLP"):
        return SPLIT_UNIT_SERIES  # (ARIMA, the theta models, ETS: the forecasters' frame, tsa/rules_series.mojo)
    if table == SPLIT_UNIT_NNSESSION and (name.startswith("Mamba") or name.startswith("TransformerBlock.")
                                          or name.startswith("MoEBlock.")):
        return SPLIT_UNIT_NNLAYER  # (the blocks: the layers' one rule, a layer's own backward)
    return table


def _ask_unit(unit: Int, operation: Int, ask: Int, made: Int) raises -> Bool:
    """Question `operation` of unit `unit` (SPLIT_OP_RULE: ints [operation], addresses [the ask, the answer]). True: the
    question was one of the unit's families' (what its rows answered)."""
    var addresses: List[Int] = [ask, made]
    var ints: List[Int] = [operation]
    var floats = List[Float64]()
    return entry_ref_call(split_unit_entry(unit), SPLIT_OP_RULE, addresses, ints, floats) != 0


def _asked(operation: Int, ask_at: Int, made_at: Int) raises:
    """One question, of the unit it belongs to (module note, WHICH UNIT)."""
    var ask = rule_ask_at(ask_at)
    var made = rule_made_at(made_at)
    var handle = ask[].rule
    if (operation == RULE_OP_BUILD or operation == RULE_OP_EXTENT or operation == RULE_OP_UNMET
            or operation == RULE_OP_FAILED or (operation == RULE_OP_MEMBER and handle >= 0)):
        # by the rule's handle: the unit that answered it reads the rule's own number
        var unit = rule_unit(handle)
        if unit < 0:
            return  # (no unit answered this handle: nobody to ask, and the answer says "no rule")
        ask[].rule = rule_number(handle)
        try:
            _ = _ask_unit(unit, operation, ask_at, made_at)
        finally:
            ask[].rule = handle
        return
    if operation == RULE_OP_STATE:  # (a kernel object's text, its held numbers: the kernels' family)
        _ = _ask_unit(SPLIT_UNIT_KERNEL, operation, ask_at, made_at)
        return
    var own: Int
    if ask[].name == RULE_WORDS_NET_MOVED:
        own = SPLIT_UNIT_NNLAYER
    elif operation == RULE_OP_COMPOSED:
        # (what a class is made of: its own family's unit, which the call runs in, never the one `_beside` names for its rule:
        # a session that records no gradient asks this too, and loads no library for it)
        own = _unit_of(ask[].name)
    else:
        own = _beside(_unit_of(ask[].name), ask[].name)
    if own >= 0 and _holds_rules(own):
        _ = _ask_unit(own, operation, ask_at, made_at)
        if operation == RULE_OP_FIND and made[].rule >= 0:
            made[].rule += (own + 1) * RULE_UNIT_STRIDE
    if operation == RULE_OP_WORDS and own != SPLIT_UNIT_META and made[].text.byte_length() == 0 and _names_a_class(ask[].name):
        _ = _ask_unit(SPLIT_UNIT_META, operation, ask_at, made_at)  # (why the class has no rule: ensemble/rule_rows_reasons.mojo)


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
