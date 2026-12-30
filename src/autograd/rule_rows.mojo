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
from signal.rule_rows_integrals import rule_rows_integrals
from signal.rule_rows_signal import rule_rows_signal
from signal.rule_rows_special import rule_rows_special
from spatial.rule_rows_spatial import rule_rows_spatial
from spectral.rule_rows_sparse import rule_rows_sparse
from training.rule_rows_shards import rule_rows_shards
from training.rule_rows_training import rule_rows_training
from x_linear.rule_rows_linear import rule_rows_linear
from x_prep.rule_rows_utils import rule_rows_utils


def _asked(operation: Int, ask: RuleAsk, mut made: RuleMade) raises:
    """One question, of each unit's rows until one answers (module note, THE ROWS)."""
    if rule_rows_linalg(operation, ask, made):  # the linalg functions' (units decomposition and linalgfn)
        return
    if rule_rows_rotations(operation, ask, made):  # spatial.transform's (unit rotations)
        return
    if rule_rows_logdet(operation, ask, made):  # utils.extmath.fast_logdet's (unit decomposition)
        return
    if rule_rows_signal(operation, ask, made):  # fft's and signal's (units signal and filters)
        return
    if rule_rows_integrals(operation, ask, made):  # the integrals of samples' (unit signal)
        return
    if rule_rows_image(operation, ask, made):  # image's, medimg's, ndimage's and neuralops' (unit image)
        return
    if rule_rows_pde(operation, ask, made):  # pde's (unit stats)
        return
    if rule_rows_astro(operation, ask, made):  # astro's (unit stats)
        return
    if rule_rows_laws(operation, ask, made):  # the distributions' (units tails, dists and theirs, statfit)
        return
    if rule_rows_samples(operation, ask, made):  # the statistics' (units statfn and prepfn)
        return
    if rule_rows_sparse(operation, ask, made):  # sparse.linalg's (units spectral and linalgfn)
        return
    if rule_rows_sparse_make(operation, ask, made):  # sparse's constructions (unit sparsemake)
        return
    if rule_rows_graphs(operation, ask, made):  # sparse.csgraph's and a graph of neighbours' (unit graphfn)
        return
    if rule_rows_utils(operation, ask, made):  # utils.extmath's and utils.sparsefuncs' (unit prepfn)
        return
    if rule_rows_shards(operation, ask, made):  # the sums of shards (unit meta)
        return
    if rule_rows_special(operation, ask, made):  # special's (units special and tails)
        return
    if rule_rows_spatial(operation, ask, made):  # spatial's points', the distances' and the pairwise kernels' (unit stats)
        return
    if rule_rows_metrics(operation, ask, made):  # the metrics' (unit metricsfn)
        return
    if rule_rows_optimize(operation, ask, made):  # optimize's (units optimize and optsearch)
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
    if rule_rows_mcrisk(operation, ask, made):  # simulated paths and prices (unit random)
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
