# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LocalOutlierFactor RUN: typed requests in, typed results out.

The boundary (bindings/neighbors_local_native_door.mojo) admits the public
arguments into these requests, releases the GIL once for each function here
and publishes the results. Nothing in this module imports Python. The staged
plan and its kernels are core/lof_plan.mojo's, in the order the door ran them.
"""
from neighbors.neighbors_native_driver import XnDriver
from core.device_route import DeviceRoute
from neighbors.lof_plan import LofLabelsPlan, LofPlan, lof_offset, lof_offset_there, lof_sign_into
from neighbors.neighbors_local_run import (
    LOF_RESULT_SCORES, LOF_RESULT_DECISION, LOF_AUTO_OFFSET, lof_plan,
)


struct LofFitRequest(Copyable, Movable):
    # Addresses of admitted storage the boundary keeps alive: the float32
    # rows and the three published float32 arrays (`rows * neighbors` root
    # distances, `rows` densities, `rows` scores).
    var x: Int
    var distances: Int
    var densities: Int
    var scores: Int
    var rows: Int
    var features: Int
    var neighbors: Int
    var unfused: Bool
    var auto: Bool
    var contamination: Float64
    # (lane w1149) on a GPU library with the hand-off store: the three arrays are slots of the caller's (their negative
    # words above) and the plan's own steps stay on `route`'s device; the caller reads its attributes home from them
    var there: Bool
    var route: DeviceRoute

    def __init__(out self, x: Int, rows: Int, features: Int, neighbors: Int, unfused: Bool,
                 auto: Bool, contamination: Float64):
        self.there = False
        self.route = DeviceRoute(0)
        self.x = x
        self.distances = 0
        self.densities = 0
        self.scores = 0
        self.rows = rows
        self.features = features
        self.neighbors = neighbors
        self.unfused = unfused
        self.auto = auto
        self.contamination = contamination


struct LofFitOutcome(Copyable, Movable):
    # `status` is the deferred finite word of the neighbor selection (0 =
    # every word finite); `offset` is the fitted `offset_`.
    var status: Int
    var offset: Float64

    def __init__(out self):
        self.status = 0
        self.offset = LOF_AUTO_OFFSET


def lof_fit_run(driver: XnDriver, request: LofFitRequest) raises -> LofFitOutcome:
    """Neighbors, root distances, densities, scores and the offset. A
    non-zero finite word stops after the root distances, as the door did."""
    var outcome = LofFitOutcome()
    var n = request.rows
    var plan = lof_plan(n, n, request.features, request.neighbors, True, request.unfused)
    if request.there:
        plan.stay(request.route)
    outcome.status = plan.select(driver, request.x, request.x)
    plan.roots(driver, request.distances)
    if outcome.status != 0:
        return outcome^
    plan.density(driver, request.distances, request.distances, request.densities, n)
    plan.score(driver, request.densities, request.densities, request.scores, n)
    _lof_fit_offset(driver, request, outcome)
    _ = plan^
    return outcome^


def _lof_fit_offset(driver: XnDriver, request: LofFitRequest, mut outcome: LofFitOutcome) raises:
    if request.auto:
        return
    if request.scores < 0:
        outcome.offset = lof_offset_there(driver, request.route, request.scores, request.rows, request.contamination)
    else:
        outcome.offset = lof_offset(driver, request.scores, request.rows, request.contamination)


def lof_fit_given_run(driver: XnDriver, request: LofFitRequest, var indices: List[Int32], indices_word: Int = 0,
                      distances_word: Int = 0) raises -> LofFitOutcome:
    """`lof_fit_run` for neighbours another search found (audit w749a: a KD tree's or a ball tree's,
    cluster/neighbor_search.mojo `neighbor_tree_knn_others`): `request.distances` already holds each row's
    `request.neighbors` distances, nearest first, and `indices` their row numbers, each row left out of its own. The
    densities, the scores and the offset are `lof_fit_run`'s own stages on them; only the search differs. The
    caller tested the rows finite (the tree's admission), so the status is 0.

    `indices_word` / `distances_word` (lane w997; OPEN_WORK E2 (1); 0: the host words above): THE FOLD X WORDS of
    the slots a GPU library's tree left the row numbers and the distances in. The density stage then reads both on
    the device (three uploads of n x k words fewer) and the score stage the row numbers (one fewer);
    with a `distances_word` nothing reads `request.distances` (the state keeps the slot: lane w1011). The caller owns
    the slots past this call."""
    var outcome = LofFitOutcome()
    var n = request.rows
    var plan = lof_plan(n, n, request.features, request.neighbors, True, request.unfused)
    plan.indices = indices^
    plan.indices_word = indices_word
    var distances = distances_word if distances_word != 0 else request.distances
    plan.density(driver, distances, distances, request.densities, n)
    plan.score(driver, request.densities, request.densities, request.scores, n)
    _lof_fit_offset(driver, request, outcome)
    _ = plan^
    return outcome^


def lof_fit_labels_run(driver: XnDriver, scores: Int, rows: Int, offset: Float64, dst: Int) raises:
    """fit_predict's labels: `rows` int64 words at `dst` from the fitted
    scores against the fitted offset; int32 ones into the slot a negative `dst` names (lane w1149). `scores`: an address or
    a slot's word."""
    if dst < 0:
        lof_sign_into(driver, scores, dst, rows, 0, offset)
        return
    var labels = LofLabelsPlan(rows)
    if rows != 0:
        labels.classify(driver, scores, 0, offset)
    labels.write_i64(dst)
    _ = labels^


struct LofQueryRequest(Copyable, Movable):
    # Addresses of admitted storage the boundary keeps alive: the float32
    # query rows, the fitted rows, root distances and densities, and the
    # result (`rows` float32 words for scores and decisions, int64 for labels).
    var query: Int
    var fit_x: Int
    var fit_distances: Int
    var fit_densities: Int
    var dst: Int
    var rows: Int
    var reference_rows: Int
    var features: Int
    var neighbors: Int
    var fit_rows: Int
    var unfused: Bool
    var kind: Int
    var shift: Float64
    var there: Bool  # (lane w1149, LofFitRequest's: the plan's steps stay on `route`'s device)
    var route: DeviceRoute

    def __init__(out self, query: Int, fit_x: Int, fit_distances: Int, fit_densities: Int, rows: Int,
                 reference_rows: Int, features: Int, neighbors: Int, fit_rows: Int, unfused: Bool,
                 kind: Int, shift: Float64):
        self.there = False
        self.route = DeviceRoute(0)
        self.query = query
        self.fit_x = fit_x
        self.fit_distances = fit_distances
        self.fit_densities = fit_densities
        self.dst = 0
        self.rows = rows
        self.reference_rows = reference_rows
        self.features = features
        self.neighbors = neighbors
        self.fit_rows = fit_rows
        self.unfused = unfused
        self.kind = kind
        self.shift = shift


def lof_query_run(driver: XnDriver, request: LofQueryRequest) raises -> Int:
    """score_samples, decision_function or predict of new rows, by
    `request.kind`, into `request.dst`. Returns the deferred finite word of
    the neighbor query; on a non-zero word nothing is written."""
    var plan = lof_plan(request.rows, request.reference_rows, request.features, request.neighbors, False,
                        request.unfused)
    if request.there:
        plan.stay(request.route)
    var status = plan.query_neighbors(driver, request.query, request.fit_x)
    if status != 0:
        return status
    _lof_query_finish(driver, request, plan)
    _ = plan^  # the plan's decisions outlive the classification that reads them
    return 0


def lof_query_given_run(driver: XnDriver, request: LofQueryRequest, var distances: List[Float32],
                        var indices: List[Int32], distances_word: Int = 0, indices_word: Int = 0) raises:
    """`lof_query_run` for neighbours another search found (audit w749a: a tree's, cluster/neighbor_search.mojo
    `neighbor_tree_knn`): `distances` and `indices` are the query rows' `request.neighbors` nearest fitted rows,
    nearest first. The densities, scores, decisions and labels are `lof_query_run`'s own stages on them. The caller
    tested the query rows finite.

    `distances_word` / `indices_word` (lane w997; 0: the two lists): THE FOLD X WORDS of the slots a GPU library's
    tree left the answer in; the lists are then empty and the stages read the slots on the device. The caller owns
    the slots past this call."""
    var plan = lof_plan(request.rows, request.reference_rows, request.features, request.neighbors, False,
                        request.unfused)
    plan.distances = distances^
    plan.indices = indices^
    plan.distances_word = distances_word
    plan.indices_word = indices_word
    if request.there:
        plan.stay(request.route)
    _lof_query_finish(driver, request, plan)
    _ = plan^


def _lof_query_finish(driver: XnDriver, request: LofQueryRequest, mut plan: LofPlan) raises:
    """The stages of a query after its neighbours (`plan.distances`, `plan.indices`): one body for the plan's own
    search and a given one. The caller keeps the plan alive past the call."""
    plan.query_density(driver, request.fit_distances, request.fit_rows)
    if request.kind == LOF_RESULT_SCORES:
        plan.score(driver, request.fit_densities, plan.densities_at(), request.dst, request.fit_rows)
        return
    plan.query_score(driver, request.fit_densities, request.fit_rows)
    if request.kind == LOF_RESULT_DECISION:
        plan.decision(driver, request.dst, request.shift)
        return
    plan.query_decision(driver, request.shift)
    if request.dst < 0:
        lof_sign_into(driver, plan.decisions_at(), request.dst, request.rows, 1, 0.0)  # (lane w1132b)
        return
    var labels = LofLabelsPlan(request.rows)
    labels.classify(driver, plan.decisions_at(), 1, 0.0)
    labels.write_i64(request.dst)
    _ = labels^
