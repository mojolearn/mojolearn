# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""autograd/rule_rows.mojo IN A SPLIT BUILD (lane w1110, 2026-12-30; staged over it by tools/ops/capi_split.py; the rule
interface is autograd/rule_door.mojo): the same two names, `rule_rows_door` and `rule_rows_address`, and the same answers,
each question asked of THE UNIT THAT HOLDS THE RULE (core/split_unit.mojo SPLIT_OP_RULE) where the single library calls
the rows it compiles in. This module imports no rule and no rows, so a unit that holds a session (or a deriver) compiles
none: a family's rule changes its own unit's key and no other. It reads of a question its route alone (core/rule_route.mojo) and
imports nothing of autograd/: the ask and the answer pass through it as two addresses.

WHICH UNIT.
  a function ("stats.ttest_1samp")   the unit whose rows hold its entry table, which the FRONT answers as every caller's
                                     question about a function is answered (core/verify_c.mojo `verify_c_function_reads`
                                     under the name core/rule_route.mojo RULE_UNIT_OF; capi/mojolearn_core_capi.mojo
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
  a rule's handle                    the unit that answered it (core/rule_route.mojo RULE_UNIT_STRIDE)
  a method, before its rule is asked for (MEMBER without a handle)
                                     nnlayer for a class of nnlayer or nnsession; no unit for any other class
The unit was loaded when the function ran (a rule is asked for a function the session has just called), or is loaded now,
once per process (core/split_unit.mojo `split_unit_entry`).

A WIRING LANE THAT MOVES A FAMILY TO ITS UNIT names the unit in `_holds_rules` and has the unit's root answer
SPLIT_OP_RULE with its rows; a family whose tables lie in several units is answered by ONE of them, and `_beside` says which.

CARE: what autograd/rule_door.mojo says of each operation, with one or two indirect calls through a unit's entry where the
single library makes a direct call, and, for the questions asked by NAME (FIND, INLINE, WORDS, FIT_KEYS, and MEMBER of a
node without a rule), two questions of the front (the function's id and its unit; of a class, one), once per function path and
once per method node per session, per call of a statement per binding, and on a refusal's path. Nothing per element. State: none
(the units' entries are core/split_unit.mojo's). Unsafe memory operations: the door's own address, and the route it is handed."""
from core.entry_table import entry_ref_call
from core.split_unit import split_unit_entry, SPLIT_OP_RULE
from core.split_unit_names import SPLIT_UNIT_DECOMPOSITION, SPLIT_UNIT_LINALGFN, SPLIT_UNIT_OPERATORS, SPLIT_UNIT_ROTATIONS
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
from core.split_unit_names import SPLIT_UNIT_TREES, SPLIT_UNIT_GBDT  # lane w1249
from core.split_unit_names import SPLIT_UNIT_SDE  # lane w1189
from core.split_unit_names import SPLIT_UNIT_DAE  # lane w1202
from core.split_unit_names import SPLIT_UNIT_DDE  # lane w1203
from core.split_unit_names import SPLIT_UNIT_CDE  # lane w1299
from core.split_unit_names import SPLIT_UNIT_MECHANICS  # lane S6
from core.split_unit_names import SPLIT_UNIT_MULTIGRID  # lane w1204
from core.split_unit_names import SPLIT_UNIT_FEM  # lane w1234
from core.split_unit_names import SPLIT_UNIT_ODR  # lane w1239
from core.split_unit_names import SPLIT_UNIT_CONTROL  # lane w1296
from core.split_unit_names import SPLIT_UNIT_LMTOK  # lane w1250
from core.split_unit_names import SPLIT_UNIT_INTERPOLATIVE  # lane w1236
from core.split_unit_names import SPLIT_UNIT_SPARSEARRAYS  # lane w1238
from core.split_unit_names import SPLIT_UNIT_DIFFERENTIATE  # lane w1240
from core.split_unit_names import SPLIT_UNIT_ELEMENTWISE  # lane w1235
from core.split_unit_names import SPLIT_UNIT_ORTHOPOLY  # lane w1242
from core.split_unit_names import SPLIT_UNIT_CONSTANTS, SPLIT_UNIT_PLOTS  # lane w1243
from core.split_unit_names import SPLIT_UNIT_SAMPLING  # lane w1237
from core.split_unit_names import SPLIT_UNIT_LAWS  # lane w1247
from core.split_unit_names import SPLIT_UNIT_EQUATIONS  # lane w1468
from core.split_unit_names import SPLIT_UNIT_SINDY  # lane w1292
from core.split_unit_names import SPLIT_UNIT_SENSITIVITY  # lane w1294
from core.split_unit_names import SPLIT_UNIT_BAYESOPT  # lane w1290
from core.split_unit_names import SPLIT_UNIT_VI  # lane w1298
from core.split_unit_names import SPLIT_UNIT_MANIFOLDOPT  # lane w1300
from core.split_unit_names import SPLIT_UNIT_OT  # lane w1291
from core.split_unit_names import SPLIT_UNIT_OPERANDS, SPLIT_UNIT_DOUBLES
from core.split_unit_names import SPLIT_UNIT_CVXLAYERS  # lane w1295
from core.split_unit_names import SPLIT_UNIT_DMD  # lane w1293
from core.split_unit_names import SPLIT_UNIT_PCE  # lane w1297
from core.split_unit_names import SPLIT_UNIT_RL  # lane w1365
from core.split_unit_names import SPLIT_UNIT_BANDITS  # lane w1364
from core.split_unit_names import SPLIT_UNIT_MOO  # lane w1360
from core.split_unit_names import SPLIT_UNIT_TENSORDEC  # lane w1362
from core.split_unit_names import SPLIT_UNIT_RECSYS  # lane w1366
from core.split_unit_names import SPLIT_UNIT_TSML  # lane w1361
from core.split_unit_names import SPLIT_UNIT_CAUSALX  # lane w1363
from core.split_unit_names import SPLIT_UNIT_STREAMING  # lane w1368
from core.split_unit_names import SPLIT_UNIT_ASSIMILATION  # lane S3
from core.split_unit_names import SPLIT_UNIT_COUPLING  # lane S16
from core.split_unit_names import SPLIT_UNIT_FLOW  # lane S15
from core.split_unit_names import SPLIT_UNIT_CONTINUATION  # lane S18 (the unit holds the rule of integrate.bifurcation_point: found by lane w1476)
from core.rule_route import (
    RULE_OP_BUILD, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_OP_FAILED, RULE_OP_WORDS, RULE_OP_MEMBER, RULE_OP_STATE, RULE_OP_COMPOSED,
    RULE_UNIT_OF, RULE_WORDS_NET_MOVED, RuleRoute, rule_route_at,
)
from core.verify_c import VerifyC3, verify_c_function_find, verify_c_function_reads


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
      integrate                 the quadratures', solve_bvp's, ndimage's functions' of a user's program (optimize/rule_rows_integrate.mojo)
      linear                    the isotonic fit's (x_linear/rule_rows_linear.mojo)
      interpolate               interpolate's, interpolate.ppoly's among them (interpolate/rule_rows_interpolate.mojo)
      random                    simulated paths' and prices' (mcrisk/rule_rows_mcrisk.mojo)
      sde                       the stochastic solvers' (sde/rule_rows_sde.mojo)
      dae                       the differential-algebraic solver's (dae/rule_rows_dae.mojo)
      dde                       the delay equations' (dde/rule_rows_dde.mojo)
      cde                       the controlled equations' (cde/rule_rows_cde.mojo)
      mechanics                 the Hamiltonian solve's and the networks' (mechanics/rules_mechanics.mojo)
      odr                       the orthogonal distance regression's (odr/rule_rows_odr.mojo)
      control                   the regulators', the systems' and the plans' (control/rules_control.mojo)
      differentiate             the numerical derivatives' (differentiate/rule_rows_differentiate.mojo)
      elementwise               optimize.elementwise's roots and minima (optimize/rule_rows_elementwise.mojo)
      sampling                  the samplers' (sampling/rule_rows_sampling.mojo)
      nnsession                 training's losses and backwards' (training/rule_rows_training.mojo)
      statfit                   the distributions' (metricsfn/rule_rows_laws.mojo)
      statfn                    the statistics' (metricsfn/rule_rows_samples.mojo)
      prepfn                    utils' and the preprocessing functions' (x_prep/rule_rows_utils.mojo)
      spectral                  sparse.linalg's (spectral/rule_rows_sparse.mojo)
      multigrid                 the multigrid solve's (multigrid/rules_multigrid.mojo)
      fem                       the finite element forms' (fem/rules_fem.mojo)
      interpolative             linalg.interpolative's (interpolative/rules_interpolative.mojo)
      orthopoly                 the polynomials' values and arithmetic (orthopoly/rules_orthopoly.mojo)
      constants                 scipy.constants' conversions (constants/rules_constants.mojo)
      plots                     the pictures' coordinates (plots/rules_plots.mojo)
      sindy                     the identification of dynamics' (sindy/rules_sindy.mojo)
      equations                 the fit of a system by its names (equations/rules_estimate.mojo)
      sensitivity               the sensitivity indices' and samples' (sensitivity/rules_sensitivity.mojo)
      cvxlayers                 the convex programs' and the projections' (cvxlayers/rules_cvxlayers.mojo)
      vi                        variational inference's (vi/rules_vi.mojo)
      manifoldopt               optimization over manifolds' (manifoldopt/rules_manifoldopt.mojo)
      ot                        optimal transport's (ot/rules_ot.mojo)
      sparsemake                sparse's constructions (formats/rule_rows_sparse_make.mojo)
      sparsearrays              sparse's matrix types' (sparse/rules_sparse_arrays.mojo)
      graphfn                   sparse.csgraph's and a graph of neighbours' (decomposition/rule_rows_graphs.mojo)
      meta                      the sums of shards (training/rule_rows_shards.mojo), the conformal intervals'
                                (conformal/rule_rows_conformal.mojo) and drawn rows' (resample/rules_drawn.mojo)
      bayesopt                  the posterior's and the acquisition functions' (bayesopt/rules_bayesopt.mojo)
      dmd                       the dynamic mode decompositions' (dmd/rules_dmd.mojo)
      tensordec                 the tensor decompositions' (tensordec/rules_tensordec.mojo)
      causalx                   the instruments', the panels' and the synthetic controls' (causalx/rules_causalx.mojo)
      recsys                    the recommenders' (recsys/rule_rows_recsys.mojo)
      streaming                 the stream's models', windows' and bound's (streaming/rules_streaming.mojo)
      assimilation              the ensemble Kalman methods' and their taper's (assimilation/rules_ensemble.mojo)
      continuation              a fold's and a Hopf point's (continuation/rules_continuation.mojo)
      coupling                  the coupled solves' and the transfers' between meshes (coupling/rules_coupling.mojo)
      flow                      the Navier-Stokes equations' and the reaction-diffusion systems' of pde (flow/rules_flow.mojo)
      pce                       the polynomial chaos expansions' (pce/rules_pce.mojo)
      rl                        reinforcement learning's returns, targets, losses, values and environments (rl/rules_rl.mojo)
      tsml                      the time series functions' (tsml/rules_tsml.mojo)
      bandits                   off-policy values', regret's and the bandit policies' (bandits/rules_bandits.mojo)
      moo                       the hypervolume's, the indicators', the scalarizations' and the crowding's (moo/rules_moo.mojo)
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
      pharma                    the nonlinear mixed-effects fits' (nlme/rule_rows_nlme.mojo)
      meta                      the selectors over an estimator (ensemble/rule_rows_selectors.mojo)
      image                     PatchExtractor's (image/rule_rows_extractors.mojo)
      trees                     the trees' and forests' through their fit (ensemble/rule_rows_trees.mojo), DART's
                                (gbdt/rule_rows_dart.mojo)
      gbdt                      the boosters' through their fit (gbdt/rule_rows_boosters.mojo)
      neighbors                 the nearest rows', KDTree's and BallTree's (neighbors/rule_rows_neighbors.mojo), the indexes', the
                                imputer's by nearest rows and a graph's groups' (neighbors/rule_rows_searches.mojo)
      decomposition             the embeddings of a fit's own rows too (decomposition/rule_rows_maps.mojo)
      tsml                      the time series estimators' (tsml/rule_rows_series.mojo)"""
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
            or unit == SPLIT_UNIT_NNLAYER or unit == SPLIT_UNIT_SDE or unit == SPLIT_UNIT_DAE
            or unit == SPLIT_UNIT_DDE or unit == SPLIT_UNIT_MULTIGRID or unit == SPLIT_UNIT_INTERPOLATIVE
            or unit == SPLIT_UNIT_DIFFERENTIATE or unit == SPLIT_UNIT_ELEMENTWISE or unit == SPLIT_UNIT_ORTHOPOLY
            or unit == SPLIT_UNIT_SAMPLING or unit == SPLIT_UNIT_ODR or unit == SPLIT_UNIT_CONTROL
            or unit == SPLIT_UNIT_SPARSEARRAYS or unit == SPLIT_UNIT_FEM or unit == SPLIT_UNIT_CONSTANTS
            or unit == SPLIT_UNIT_PLOTS or unit == SPLIT_UNIT_TREES or unit == SPLIT_UNIT_GBDT
            or unit == SPLIT_UNIT_SENSITIVITY
            or unit == SPLIT_UNIT_CVXLAYERS
            or unit == SPLIT_UNIT_BAYESOPT
            or unit == SPLIT_UNIT_RL
            or unit == SPLIT_UNIT_BANDITS
            or unit == SPLIT_UNIT_NEIGHBORS
            or unit == SPLIT_UNIT_DMD
            or unit == SPLIT_UNIT_CDE
            or unit == SPLIT_UNIT_MECHANICS
            or unit == SPLIT_UNIT_SINDY
            or unit == SPLIT_UNIT_EQUATIONS
            or unit == SPLIT_UNIT_PCE
            or unit == SPLIT_UNIT_MOO
            or unit == SPLIT_UNIT_TSML
            or unit == SPLIT_UNIT_VI
            or unit == SPLIT_UNIT_MANIFOLDOPT
            or unit == SPLIT_UNIT_OT
            or unit == SPLIT_UNIT_TENSORDEC
            or unit == SPLIT_UNIT_CAUSALX
            or unit == SPLIT_UNIT_RECSYS
            or unit == SPLIT_UNIT_ASSIMILATION
            or unit == SPLIT_UNIT_COUPLING
            or unit == SPLIT_UNIT_FLOW
            or unit == SPLIT_UNIT_CONTINUATION
            or unit == SPLIT_UNIT_STREAMING)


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
    if table == SPLIT_UNIT_LAWS:
        return SPLIT_UNIT_STATFIT  # (the distribution objects: metricsfn/rules_objects.mojo, beside the laws')
    if table == SPLIT_UNIT_OPTSEARCH:
        return SPLIT_UNIT_OPTIMIZE  # (optimize/rule_rows_optimize.mojo)
    if table == SPLIT_UNIT_FILTERS:
        return SPLIT_UNIT_SIGNAL  # (signal/rule_rows_signal.mojo)
    if table == SPLIT_UNIT_DECOMPOSITION and name.startswith("linalg."):
        return SPLIT_UNIT_LINALGFN  # (decomposition/rule_rows_linalg.mojo)
    if table == SPLIT_UNIT_OPERANDS or table == SPLIT_UNIT_DOUBLES:
        return SPLIT_UNIT_LINALGFN  # (the products of rounded and of binary64 operands: decomposition/rules_forms.mojo, linalg.matmul's)
    if table == SPLIT_UNIT_DECOMPOSITION and name.startswith("cluster."):
        if name == "cluster.ward_tree" or name == "cluster.linkage_tree":
            return SPLIT_UNIT_DENSITY  # (the heights of a tree's merges: hierarchy/rules_merges_of_rows.mojo)
        return SPLIT_UNIT_CLUSTER  # (k_means, mean_shift, the OPTICS graph: cluster/rules_groups.mojo, beside cluster's others)
    if table == SPLIT_UNIT_DECOMPOSITION and name.startswith("covariance."):
        return SPLIT_UNIT_STATS  # (graphical_lasso, fast_mcd: covariance/rule_rows_covariance.mojo, beside covariance's others)
    if table == SPLIT_UNIT_LINALGFN and name.startswith("sparse."):
        return SPLIT_UNIT_SPECTRAL  # (spectral/rule_rows_sparse.mojo)
    if table == SPLIT_UNIT_OPERATORS:
        return SPLIT_UNIT_SPECTRAL  # (spectral/rules_operator.mojo: the operators' products, beside the solvers' over one)
    if table == SPLIT_UNIT_LINALGFN and name == "spatial.procrustes":
        return SPLIT_UNIT_STATS  # (spatial/rules_points.mojo, beside spatial's others)
    if table == SPLIT_UNIT_GRAPHFN and name.startswith("spatial."):
        return SPLIT_UNIT_STATS  # (the hulls, the diagrams and the k-d tree: spatial/rules_hulls.mojo)
    if table == SPLIT_UNIT_IMAGE and (name == "ndimage.generic_filter" or name == "ndimage.generic_filter1d" or name == "ndimage.vectorized_filter"
                                      or name == "ndimage.generic_laplace" or name == "ndimage.geometric_transform"
                                      or name == "ndimage.labeled_comprehension"):
        return SPLIT_UNIT_INTEGRATE  # (optimize/rules_program_windows.mojo: the unit that evaluates a user's program for them)
    if ((table == SPLIT_UNIT_META and (name == "stats.bootstrap" or name == "stats.permutation_test"))
            or (table == SPLIT_UNIT_STATFN and name == "stats.monte_carlo_test")):
        return SPLIT_UNIT_INTEGRATE  # (optimize/rules_resampled_program.mojo: their statistic may be a user's program)
    if table == SPLIT_UNIT_METRICSFN and name == "model_selection.train_test_split":
        return SPLIT_UNIT_META  # (resample/rules_drawn.mojo, whose rule is resample's and shuffle's)
    if table == SPLIT_UNIT_MSELCV:
        return SPLIT_UNIT_METRICSFN  # (no rule: why, in words, as of model_selection's other functions)
    if table == SPLIT_UNIT_PREPFN:
        if name == "rank_genes_groups":
            return table  # (x_prep/rules_marker_genes.mojo; the one name of the unit without a path that is no order statistic)
        if name.find(".") < 0:
            return SPLIT_UNIT_STATFN  # (quantile, median and their NaN forms: metricsfn/rule_rows_samples.mojo)
        if name == "preprocessing.power_transform":
            return SPLIT_UNIT_STATFN  # (metricsfn/rules_powers.mojo: stats.boxcox's transform and best lambda, a column at a time)
        if name.startswith("metrics."):
            return SPLIT_UNIT_STATS  # (dist_to_rdist, rdist_to_dist: spatial/rules_distances.mojo's names and orders)
    if table == SPLIT_UNIT_INTEGRATE and name == "interpolate.ppoly":
        return SPLIT_UNIT_INTERPOLATE  # (interpolate/rules_maps.mojo `_evaluate`, which is bpoly's and bspline's)
    if table == SPLIT_UNIT_NEIGHBORS and (name.find("Index.") > 0 or name.startswith("KNNImputer.") or name.startswith("Louvain.")
                                          or name.startswith("Leiden.")):
        return table  # (neighbors/rule_rows_searches.mojo)
    if (table == SPLIT_UNIT_LMTOK and name.startswith("TfidfTransformer.")) or name.startswith("SCVI."):
        return SPLIT_UNIT_PREPSEL  # (x_prep/rule_rows_genes.mojo: the tables of counts)
    # classes (lane w1110e): `table` is the unit of the class's member family
    if name.startswith("TreeExplainer."):
        return SPLIT_UNIT_TREES  # (ensemble/rules_attributions.mojo, beside the trees' own)
    if name.startswith("PageRank."):
        return SPLIT_UNIT_NEIGHBORS  # (neighbors/rules_ranks_of_nodes.mojo, whichever unit holds the graphs' family)
    if table == SPLIT_UNIT_NEIGHBORS:
        if name.find("Neighbors") >= 0 or name.startswith("NearestCentroid.") or name.startswith("LocalOutlierFactor."):
            return table  # (neighbors/rule_rows_neighbors.mojo)
        return SPLIT_UNIT_KERNEL  # (KernelPCA, OneClassSVM, SVGP, the label propagations, the kernel samplers: the kernels' body)
    if table == SPLIT_UNIT_SPECTRAL and (name.startswith("Spectral") or name.startswith("DiffusionMap.")):
        return SPLIT_UNIT_DECOMPOSITION  # (the spectral embeddings: decomposition/rule_rows_maps.mojo, manifold's statements)
    if table == SPLIT_UNIT_CLUSTER and (name.startswith("KDTree.") or name.startswith("BallTree.")):
        return SPLIT_UNIT_NEIGHBORS  # (the distances to the rows found: neighbors/rule_rows_neighbors.mojo)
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


def _made_beside(name: String) -> Int:
    """The unit whose rows say what class `name` is made of (RULE_OP_COMPOSED) where that is not the unit of the class's own
    member family; else -1. Two compares, once per question."""
    if name.endswith("Explainer"):
        return SPLIT_UNIT_TREES  # (the explainers' unit holds no rows: ensemble/rule_rows_trees.mojo EXPLAINED_LINES; lane w1249)
    if name == "GaussianProcessClassifier":
        return SPLIT_UNIT_KERNEL  # (beside its rule of two classes: kernel_methods/rule_rows_kernels.mojo GP_OF_MEMBERS)
    return -1


def _ask_unit(unit: Int, operation: Int, ask: Int, made: Int) raises -> Bool:
    """Question `operation` of unit `unit` (SPLIT_OP_RULE: ints [operation], addresses [the ask, the answer]). True: the
    question was one of the unit's families' (what its rows answered)."""
    var addresses: List[Int] = [ask, made]
    var ints: List[Int] = [operation]
    var floats = List[Float64]()
    return entry_ref_call(split_unit_entry(unit), SPLIT_OP_RULE, addresses, ints, floats) != 0


def _asked(operation: Int, mut route: RuleRoute) raises:
    """One question, of the unit it belongs to (module note, WHICH UNIT)."""
    if (operation == RULE_OP_BUILD or operation == RULE_OP_EXTENT or operation == RULE_OP_UNMET
            or operation == RULE_OP_FAILED or (operation == RULE_OP_MEMBER and route.unit >= 0)):
        # by the rule's handle: the unit that answered it (none: nobody to ask, and the answer says "no rule")
        if route.unit >= 0:
            _ = _ask_unit(route.unit, operation, route.ask, route.made)
        return
    if operation == RULE_OP_STATE:  # (a kernel object's text, its held numbers: the kernels' family)
        _ = _ask_unit(SPLIT_UNIT_KERNEL, operation, route.ask, route.made)
        return
    var own: Int
    if route.name == RULE_WORDS_NET_MOVED:
        own = SPLIT_UNIT_NNLAYER
    elif operation == RULE_OP_COMPOSED:
        # (what a class is made of: its own family's unit, which the call runs in, never the one `_beside` names for its rule;
        # but the classes whose unit holds no such line)
        own = _made_beside(route.name)
        if own < 0:
            own = _unit_of(route.name)
    elif operation == RULE_OP_MEMBER:
        # (of a method, before anything is known of its rule: the layers' family alone has an answer, of the layers and of the
        # blocks; every inference session asks this, and opens no library for another class)
        own = _unit_of(route.name)
        own = SPLIT_UNIT_NNLAYER if own == SPLIT_UNIT_NNLAYER or own == SPLIT_UNIT_NNSESSION else -1
    else:
        own = _beside(_unit_of(route.name), route.name)
    if own >= 0 and _holds_rules(own):
        _ = _ask_unit(own, operation, route.ask, route.made)
        route.answered = own + 1
    if operation == RULE_OP_WORDS and own != SPLIT_UNIT_META and _names_a_class(route.name):
        # (why the class has no rule: ensemble/rule_rows_reasons.mojo, which adds nothing where its family said something)
        _ = _ask_unit(SPLIT_UNIT_META, operation, route.ask, route.made)


def rule_rows_door(operation: Int, route: Int, unused: Int) abi("C") -> Int:
    """The rule door (autograd/rule_rows.mojo's, in a split library): 0; or 1 with what was raised in the route's `error`."""
    var way = rule_route_at(route)
    try:
        _asked(operation, way[])
        return 0
    except problem:
        way[].error = String(problem)
        return 1


def rule_rows_address() -> Int:
    """The address of `rule_rows_door` in this image. No state: the address of a function."""
    var door: VerifyC3 = rule_rows_door
    var address = Pointer(to=door).unsafe_bitcast[Int]()[]
    _ = door  # (the address was read from this value: alive past the read, AGENTS.md part 6)
    return address
