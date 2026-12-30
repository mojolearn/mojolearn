# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE DOOR OF THE SINGLE LIBRARY (lane w1110, 2026-12-30; autograd/rule_door.mojo THE RULE INTERFACE; AGENTS.md
"Where a body lives"): `rule_rows_door`, the one function every question about a derivative rule goes through, and
`rule_rows_address`, its address. In the single library the rows of every unit are compiled in, and this module is THE ONE
PLACE that imports them, as core/function_route_rows.mojo is the one place that imports the function rows. A split build
(`tools/ops/capi_build.sh --split`) stages capi/split/front/autograd/rule_rows.mojo over this file: the same two names,
the question asked of the unit that holds the function, so that a unit which holds a session compiles NO RULE.

THE ROWS, in the order they are asked. A family's unit first, the `rules` unit (every family that has not moved to its
own: autograd/rule_rows_rules.mojo) last. A rows function answers True when the question was its own (a FIND that found,
a BUILD of a number of its ranges); RULE_OP_WORDS is answered by all of them, each appending.
A WIRING LANE THAT MOVES A FAMILY TO ITS UNIT adds that unit's rows HERE (one import, one line of `_asked`), names the
unit in the split form's `_holds_rules`, and has the unit's root answer SPLIT_OP_RULE. No other file of the engine changes.

CARE: one direct call per question (autograd/rule_door.mojo says how often each is asked); nothing per element. State:
none. Unsafe memory operations: the door's own address, taken as every published C entry's is
(capi/mojolearn_core_capi.mojo `verify_publish_c_entries`), and the two addresses it is handed read as the structs they
are (autograd/rule_door.mojo `rule_ask_at`, `rule_made_at`)."""
from core.verify_c import VerifyC3
from autograd.rule_door import RuleAsk, RuleMade, rule_ask_at, rule_made_at
from autograd.rule_rows_rules import rule_rows_rules
from decomposition.rule_rows_graphs import rule_rows_graphs
from decomposition.rule_rows_linalg import rule_rows_linalg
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
from spectral.rule_rows_sparse import rule_rows_sparse
from survival.rule_rows_survival import rule_rows_survival
from training.rule_rows_shards import rule_rows_shards
from training.rule_rows_training import rule_rows_training
from tsa.rule_rows_tsa import rule_rows_tsa
from x_linear.rule_rows_linear import rule_rows_linear
from x_prep.rule_rows_utils import rule_rows_utils


def _asked(operation: Int, ask: RuleAsk, mut made: RuleMade) raises:
    """One question, of each unit's rows until one answers (module note, THE ROWS)."""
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
    if rule_rows_sparse(operation, ask, made):  # sparse.linalg's (unit spectral)
        return
    if rule_rows_sparse_make(operation, ask, made):  # sparse's constructions (unit sparsemake)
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
    if rule_rows_integrate(operation, ask, made):  # the quadrature's words (unit integrate)
        return
    if rule_rows_linear(operation, ask, made):  # the linear models' functions' (unit linear)
        return
    if rule_rows_training(operation, ask, made):  # training's losses and backwards (unit nnsession)
        return
    if rule_rows_interpolate(operation, ask, made):  # interpolate's (unit interpolate)
        return
    if rule_rows_mcrisk(operation, ask, made):  # simulated paths and prices, the worst scenarios (unit random)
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
    _ = rule_rows_rules(operation, ask, made)


def rule_rows_door(operation: Int, ask: Int, made: Int) abi("C") -> Int:
    """The rule door (autograd/rule_door.mojo `rule_door_call` calls it by its address): question `operation` with the
    asker's `RuleAsk` at `ask`, answered into its `RuleMade` at `made`. 0; or 1 with what was raised in `made.error`,
    which the asker raises again in the same words."""
    var answer = rule_made_at(made)
    try:
        _asked(operation, rule_ask_at(ask)[], answer[])
        return 0
    except problem:
        answer[].error = String(problem)
        return 1


def rule_rows_address() -> Int:
    """The address of `rule_rows_door` in this image. No state: the address of a function."""
    var door: VerifyC3 = rule_rows_door
    var address = Pointer(to=door).unsafe_bitcast[Int]()[]
    _ = door  # (the address was read from this value: alive past the read, AGENTS.md part 6)
    return address
