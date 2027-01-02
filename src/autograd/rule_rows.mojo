# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE DOOR OF THE SINGLE LIBRARY (lane w1110, 2026-12-30; autograd/rule_door.mojo THE RULE INTERFACE; AGENTS.md
"Where a body lives"): `rule_rows_door`, the one function every question about a derivative rule goes through, and
`rule_rows_address`, its address. In the single library the rows of every unit are compiled in, and this module is THE ONE
PLACE that imports them, as core/function_route_rows.mojo is the one place that imports the function rows. A split build
(`tools/ops/capi_build.sh --split`) stages capi/split/front/autograd/rule_rows.mojo over this file: the same two names,
the question asked of the unit that holds the function, so that a unit which holds a session compiles NO RULE.

THE ROWS, in the order they are asked: the functions' families, the classes' (`_asked_of_classes`), and the words
of a method no family has a rule for (ensemble/rule_rows_reasons.mojo) last. A rows function answers True when the question was its own (a FIND that found,
a BUILD of a number of its ranges); RULE_OP_WORDS is answered by all of them, each appending.
A WIRING LANE THAT MOVES A FAMILY TO ITS UNIT adds that unit's rows HERE (one import, one line of `_asked`), names the
unit in the split form's `_holds_rules`, and has the unit's root answer SPLIT_OP_RULE. No other file of the engine changes.

CARE: one direct call per question (autograd/rule_door.mojo says how often each is asked); nothing per element. State:
none. Unsafe memory operations: the door's own address, taken as every published C entry's is
(capi/mojolearn_core_capi.mojo `verify_publish_c_entries`), and the route it is handed, with the question and the answer it
names, read as the structs they are (core/rule_route.mojo `rule_route_at`; autograd/rule_door.mojo `rule_ask_at`, `rule_made_at`)."""
from core.rule_route import rule_route_at
from core.verify_c import VerifyC3
from autograd.rule_door import RuleAsk, RuleMade, rule_ask_at, rule_made_at
from cluster.rule_rows_clusterers import rule_rows_clusterers
from covariance.rule_rows_estimators import rule_rows_estimators
from decomposition.rule_rows_components import rule_rows_components
from ensemble.rule_rows_reasons import rule_rows_reasons
from ensemble.rule_rows_selectors import rule_rows_selectors
from gbdt.rule_rows_dart import rule_rows_dart
from ensemble.rule_rows_trees import rule_rows_trees
from decomposition.rule_rows_maps import rule_rows_maps
from gbdt.rule_rows_boosters import rule_rows_boosters
from neighbors.rule_rows_neighbors import rule_rows_neighbors
from hierarchy.rule_rows_merges import rule_rows_merges
from image.rule_rows_extractors import rule_rows_extractors
from kernel_methods.rule_rows_kernels import rule_rows_kernels
from mamba.rule_rows_blocks import rule_rows_blocks
from mcrisk.rule_rows_copulas import rule_rows_copulas
from naive_bayes.rule_rows_densities import rule_rows_densities
from neighbors.rule_rows_searches import rule_rows_searches
from nlme.rule_rows_nlme import rule_rows_nlme
from sequence.rule_rows_layers import rule_rows_layers
from sequence.rule_rows_perceptron import rule_rows_perceptron
from signal.rule_rows_transforms import rule_rows_transforms
from survival.rule_rows_hazards import rule_rows_hazards
from tsa.rule_rows_forecasters import rule_rows_forecasters
from x_cluster.rule_rows_som import rule_rows_som
from x_linear.rule_rows_models import rule_rows_models
from x_prep.rule_rows_genes import rule_rows_genes
from x_prep.rule_rows_robust import rule_rows_robust
from x_prep.rule_rows_transformers import rule_rows_transformers
from decomposition.rule_rows_graphs import rule_rows_graphs
from decomposition.rule_rows_linalg import rule_rows_linalg
from interpolative.rules_interpolative import rule_rows_interpolative
from decomposition.rule_rows_logdet import rule_rows_logdet
from formats.rule_rows_sparse_make import rule_rows_sparse_make
from astro.rule_rows_astro import rule_rows_astro
from astro.rule_rows_rotations import rule_rows_rotations
from bayes.rule_rows_bayes import rule_rows_bayes
from causal.rule_rows_causal import rule_rows_causal
from cluster.rule_rows_cluster import rule_rows_cluster
from conformal.rule_rows_conformal import rule_rows_conformal
from covariance.rule_rows_covariance import rule_rows_covariance
from hierarchy.rule_rows_hierarchy import rule_rows_hierarchy
from image.rule_rows_image import rule_rows_image
from interpolate.rule_rows_interpolate import rule_rows_interpolate
from mcrisk.rule_rows_mcrisk import rule_rows_mcrisk
from sde.rule_rows_sde import rule_rows_sde
from dae.rule_rows_dae import rule_rows_dae
from dde.rule_rows_dde import rule_rows_dde
from cde.rule_rows_cde import rule_rows_cde
from mechanics.rules_mechanics import rule_rows_mechanics  # lane S6
from odr.rule_rows_odr import rule_rows_odr
from control.rules_control import rule_rows_control
from differentiate.rule_rows_differentiate import rule_rows_differentiate
from optimize.rule_rows_elementwise import rule_rows_elementwise
from orthopoly.rules_orthopoly import rule_rows_orthopoly
from sampling.rule_rows_sampling import rule_rows_sampling
from sensitivity.rules_sensitivity import rule_rows_sensitivity
from constants.rules_constants import rule_rows_constants
from plots.rules_plots import rule_rows_plots
from manifoldopt.rules_manifoldopt import rule_rows_manifoldopt
from ot.rules_ot import rule_rows_ot
from multigrid.rules_multigrid import rule_rows_multigrid
from fem.rules_fem import rule_rows_fem
from equations.rules_estimate import rule_rows_equations  # lane w1468 (applied by lane w1478: its for_the_merge.txt 1a)
from sindy.rules_sindy import rule_rows_sindy
from cvxlayers.rules_cvxlayers import rule_rows_cvxlayers
from metricsfn.rule_rows_laws import rule_rows_laws
from metricsfn.rule_rows_metrics import rule_rows_metrics
from metricsfn.rule_rows_samples import rule_rows_samples
from optimize.rule_rows_integrate import rule_rows_integrate
from optimize.rule_rows_ivp import rule_rows_ivp
from optimize.rule_rows_optimize import rule_rows_optimize
from pde.rule_rows_pde import rule_rows_pde
from pharmadev.rule_rows_pharma import rule_rows_pharma
from portfolio.rule_rows_portfolio import rule_rows_portfolio
from resample.rules_drawn import rule_rows_drawn
from signal.rule_rows_integrals import rule_rows_integrals
from signal.rule_rows_signal import rule_rows_signal
from signal.rule_rows_special import rule_rows_special
from spatial.rule_rows_spatial import rule_rows_spatial
from sparse.rules_sparse_arrays import rule_rows_sparse_arrays
from spectral.rule_rows_sparse import rule_rows_sparse
from survival.rule_rows_survival import rule_rows_survival
from training.rule_rows_optim import rule_rows_optim
from training.rule_rows_shards import rule_rows_shards
from training.rule_rows_training import rule_rows_training
from tsa.rule_rows_tsa import rule_rows_tsa
from vi.rules_vi import rule_rows_vi
from x_linear.rule_rows_linear import rule_rows_linear
from x_prep.rule_rows_utils import rule_rows_utils
from bayesopt.rules_bayesopt import rule_rows_bayesopt
from dmd.rules_dmd import rule_rows_dmd
from pce.rules_pce import rule_rows_pce
from rl.rules_rl import rule_rows_rl
from bandits.rules_bandits import rule_rows_bandits
from moo.rules_moo import rule_rows_moo
from tensordec.rules_tensordec import rule_rows_tensordec
from causalx.rules_causalx import rule_rows_causalx
from recsys.rule_rows_recsys import rule_rows_recsys  # lane w1366
from tsml.rules_tsml import rule_rows_tsml  # lane w1361
from tsml.rule_rows_series import rule_rows_series  # lane w1393
from streaming.rules_streaming import rule_rows_streaming
from assimilation.rules_ensemble import rule_rows_ensemble  # lane S3
from continuation.rules_continuation import rule_rows_continuation  # lane S18
from coupling.rules_coupling import rule_rows_coupling  # lane S16
from flow.rules_flow import rule_rows_flow  # lane S15


def _asked_of_classes(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """One question, of each family of CLASSES until one answers (lane w1110e; autograd/member_family.mojo): an estimator's
    method, a state. True: answered."""
    if rule_rows_layers(operation, ask, made):  # the layers', the blocks' and Sequential's (unit nnlayer)
        return True
    if rule_rows_blocks(operation, ask, made):  # what the blocks fed token by token are made of (unit nnsession)
        return True
    if rule_rows_models(operation, ask, made):  # the linear models' and the scalers' (unit linear)
        return True
    if rule_rows_transformers(operation, ask, made):  # the preprocessing and selection classes' (unit prepsel)
        return True
    if rule_rows_robust(operation, ask, made):  # RobustScaler.fit_transform's (unit prepfn)
        return True
    if rule_rows_kernels(operation, ask, made):  # the kernel methods', the processes', a kernel object's state (unit kernel)
        return True
    if rule_rows_densities(operation, ask, made):  # naive Bayes', the discriminants', the mixtures' (unit prob)
        return True
    if rule_rows_clusterers(operation, ask, made):  # the centroid fits' (unit cluster)
        return True
    if rule_rows_merges(operation, ask, made):  # Birch's and FeatureAgglomeration's (unit density)
        return True
    if rule_rows_components(operation, ask, made):  # the decompositions' (unit decomposition)
        return True
    if rule_rows_perceptron(operation, ask, made):  # the perceptrons' (unit nnmodels)
        return True
    if rule_rows_forecasters(operation, ask, made):  # the forecasters' (unit series)
        return True
    if rule_rows_transforms(operation, ask, made):  # the spherical transforms' and the spatial filters' (unit signal)
        return True
    if rule_rows_estimators(operation, ask, made):  # the covariances', the variogram's, the learners', MixedLM's (unit stats)
        return True
    if rule_rows_copulas(operation, ask, made):  # the copulas' (unit random)
        return True
    if rule_rows_searches(operation, ask, made):  # the indexes', the imputer's, a graph's groups' (unit neighbors)
        return True
    if rule_rows_som(operation, ask, made):  # the self-organizing maps' (unit cluster)
        return True
    if rule_rows_genes(operation, ask, made):  # the tables of counts' (unit prepsel)
        return True
    if rule_rows_optim(operation, ask, made):  # the optimizers' (unit nnsession)
        return True
    if rule_rows_dart(operation, ask, made):  # DART's (unit trees)
        return True
    if rule_rows_series(operation, ask, made):  # the time series estimators' (unit tsml)
        return True
    if rule_rows_hazards(operation, ask, made):  # the survival fitters' and ComBat's (unit survival)
        return True
    if rule_rows_selectors(operation, ask, made):  # the selectors over an estimator (unit meta)
        return True
    if rule_rows_nlme(operation, ask, made):  # the nonlinear mixed-effects fits' (unit pharma)
        return True
    if rule_rows_trees(operation, ask, made):  # the trees' and forests' (unit trees)
        return True
    if rule_rows_boosters(operation, ask, made):  # the gradient boosters' (unit gbdt)
        return True
    if rule_rows_neighbors(operation, ask, made):  # the nearest rows' (unit neighbors)
        return True
    if rule_rows_maps(operation, ask, made):  # the embeddings of a fit's own rows (unit decomposition)
        return True
    return rule_rows_extractors(operation, ask, made)  # PatchExtractor's (unit image)


def _asked(operation: Int, ask: RuleAsk, mut made: RuleMade) raises:
    """One question, of each unit's rows until one answers (module note, THE ROWS)."""
    if rule_rows_interpolative(operation, ask, made):  # linalg.interpolative's (unit interpolative), before linalg's others
        return
    if rule_rows_linalg(operation, ask, made):  # the linalg functions' (unit linalgfn)
        return
    if rule_rows_rotations(operation, ask, made):  # spatial.transform's (unit rotations)
        return
    if rule_rows_logdet(operation, ask, made):  # utils.extmath.fast_logdet's (unit decomposition)
        return
    if rule_rows_signal(operation, ask, made):  # fft's and signal's (unit signal)
        return
    if rule_rows_integrals(operation, ask, made):  # the integrals of samples' (unit signal)
        return
    if rule_rows_image(operation, ask, made):  # image's, medimg's, ndimage's and neuralops' (unit image)
        return
    if rule_rows_pde(operation, ask, made):  # pde's (unit stats)
        return
    if rule_rows_astro(operation, ask, made):  # astro's (unit stats)
        return
    if rule_rows_laws(operation, ask, made):  # the distributions' (unit statfit, for the seven that hold their tables)
        return
    if rule_rows_samples(operation, ask, made):  # the statistics' (unit statfn)
        return
    if rule_rows_multigrid(operation, ask, made):  # the multigrid solve's (unit multigrid), before sparse.linalg's others
        return
    if rule_rows_sparse(operation, ask, made):  # sparse.linalg's (unit spectral)
        return
    if rule_rows_sparse_make(operation, ask, made):  # sparse's constructions (unit sparsemake)
        return
    if rule_rows_sparse_arrays(operation, ask, made):  # sparse's matrix types' (unit sparsearrays)
        return
    if rule_rows_graphs(operation, ask, made):  # sparse.csgraph's and a graph of neighbours' (unit graphfn)
        return
    if rule_rows_utils(operation, ask, made):  # utils.extmath's and utils.sparsefuncs' (unit prepfn)
        return
    if rule_rows_shards(operation, ask, made):  # the sums of shards (unit meta)
        return
    if rule_rows_special(operation, ask, made):  # special's (unit special)
        return
    if rule_rows_spatial(operation, ask, made):  # spatial's points', the distances' and the pairwise kernels' (unit stats)
        return
    if rule_rows_metrics(operation, ask, made):  # the metrics' (unit metricsfn)
        return
    if rule_rows_optimize(operation, ask, made):  # optimize's (unit optimize)
        return
    if rule_rows_ivp(operation, ask, made):  # the initial value problems' (unit optimize, which holds their table)
        return
    if rule_rows_integrate(operation, ask, made):  # the quadratures, solve_bvp, ndimage's functions of a program (unit integrate)
        return
    if rule_rows_linear(operation, ask, made):  # the linear models' functions' (unit linear)
        return
    if rule_rows_training(operation, ask, made):  # training's losses and backwards (unit nnsession)
        return
    if rule_rows_interpolate(operation, ask, made):  # interpolate's (unit interpolate)
        return
    if rule_rows_mcrisk(operation, ask, made):  # simulated paths and prices, the worst scenarios (unit random)
        return
    if rule_rows_sde(operation, ask, made):  # the stochastic solvers' (unit sde)
        return
    if rule_rows_dae(operation, ask, made):  # the differential-algebraic solver's (unit dae)
        return
    if rule_rows_dde(operation, ask, made):  # the delay equations' (unit dde)
        return
    if rule_rows_cde(operation, ask, made):  # the controlled equations' (unit cde)
        return
    if rule_rows_mechanics(operation, ask, made):  # the Hamiltonian solve's and the networks' (unit mechanics)
        return
    if rule_rows_flow(operation, ask, made):  # pde's flows' (unit flow)
        return
    if rule_rows_fem(operation, ask, made):  # the finite element forms' (unit fem)
        return
    if rule_rows_odr(operation, ask, made):  # the orthogonal distance regression's (unit odr)
        return
    if rule_rows_control(operation, ask, made):  # control's (unit control)
        return
    if rule_rows_differentiate(operation, ask, made):  # the numerical derivatives' (unit differentiate)
        return
    if rule_rows_elementwise(operation, ask, made):  # optimize.elementwise's (unit elementwise)
        return
    if rule_rows_orthopoly(operation, ask, made):  # the polynomials' values and arithmetic (unit orthopoly)
        return
    if rule_rows_sampling(operation, ask, made):  # the samplers' (unit sampling)
        return
    if rule_rows_constants(operation, ask, made):  # the conversions of scipy.constants (unit constants)
        return
    if rule_rows_plots(operation, ask, made):  # the pictures' coordinates (unit plots)
        return
    if rule_rows_sindy(operation, ask, made):  # the identification of dynamics' (unit sindy)
        return
    if rule_rows_equations(operation, ask, made):  # the fit of a system by its names (unit equations)
        return
    if rule_rows_sensitivity(operation, ask, made):  # the sensitivity indices' and samples' (unit sensitivity)
        return
    if rule_rows_cvxlayers(operation, ask, made):  # the convex programs' and the projections' (unit cvxlayers)
        return
    if rule_rows_vi(operation, ask, made):  # variational inference's (unit vi)
        return
    if rule_rows_manifoldopt(operation, ask, made):  # optimization over manifolds' (unit manifoldopt)
        return
    if rule_rows_ot(operation, ask, made):  # optimal transport's (unit ot)
        return
    if rule_rows_covariance(operation, ask, made):  # the covariances' (unit stats)
        return
    if rule_rows_bayes(operation, ask, made):  # the chains' diagnostics' and the empirical variogram's (unit stats)
        return
    if rule_rows_hierarchy(operation, ask, made):  # cluster.hierarchy's (unit density)
        return
    if rule_rows_conformal(operation, ask, made):  # the conformal intervals' (unit meta)
        return
    if rule_rows_drawn(operation, ask, made):  # drawn rows' (unit meta)
        return
    if rule_rows_portfolio(operation, ask, made):  # the portfolios' (unit optimize)
        return
    if rule_rows_survival(operation, ask, made):  # survival's, the beats' and the scorecard's (unit survival)
        return
    if rule_rows_pharma(operation, ask, made):  # the drug studies' (unit pharma)
        return
    if rule_rows_tsa(operation, ask, made):  # the stationarity test's (unit series)
        return
    if rule_rows_causal(operation, ask, made):  # the overlap diagnostics' (unit stats)
        return
    if rule_rows_cluster(operation, ask, made):  # the bandwidth's and whiten's (unit cluster)
        return
    if rule_rows_bayesopt(operation, ask, made):  # the posterior's and the acquisition functions' (unit bayesopt)
        return
    if rule_rows_bandits(operation, ask, made):  # off-policy values', regret's and the policies' (unit bandits)
        return
    if rule_rows_dmd(operation, ask, made):  # the dynamic mode decompositions' (unit dmd)
        return
    if rule_rows_pce(operation, ask, made):  # the polynomial chaos expansions' (unit pce)
        return
    if rule_rows_rl(operation, ask, made):  # reinforcement learning's (unit rl)
        return
    if rule_rows_moo(operation, ask, made):  # the hypervolume's, the indicators', the scalarizations', the crowding's (unit moo)
        return
    if rule_rows_tensordec(operation, ask, made):  # the tensor decompositions' (unit tensordec)
        return
    if rule_rows_causalx(operation, ask, made):  # the instruments', the panels' and the synthetic controls' (unit causalx)
        return
    if rule_rows_recsys(operation, ask, made):  # the recommenders' (unit recsys)
        return
    if rule_rows_tsml(operation, ask, made):  # the time series functions' (unit tsml)
        return
    if rule_rows_streaming(operation, ask, made):  # the stream's models', windows' and bound's (unit streaming)
        return
    if rule_rows_ensemble(operation, ask, made):  # the ensemble Kalman methods' and their taper's (unit assimilation)
        return
    if rule_rows_continuation(operation, ask, made):  # a fold's and a Hopf point's (unit continuation)
        return
    if rule_rows_coupling(operation, ask, made):  # the coupled solves' and the transfers' between meshes (unit coupling)
        return
    if _asked_of_classes(operation, ask, made):
        return
    _ = rule_rows_reasons(operation, ask, made)


def rule_rows_door(operation: Int, route: Int, unused: Int) abi("C") -> Int:
    """The rule door (autograd/rule_door.mojo `rule_door_call` calls it by its address): question `operation` of the `RuleRoute`
    at `route` (core/rule_route.mojo): the asker's `RuleAsk`, answered into its `RuleMade`. 0; or 1 with what was raised in the
    route's `error`, which the asker raises again in the same words."""
    var way = rule_route_at(route)
    var answer = rule_made_at(way[].made)
    try:
        _asked(operation, rule_ask_at(way[].ask)[], answer[])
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
