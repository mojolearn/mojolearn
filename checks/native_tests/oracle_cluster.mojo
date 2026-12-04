# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""KMeans and DBSCAN against their pinned scikit-learn fixtures (lane oracle-G4, 2026-12-04).

checks/oracle_fixtures/cluster/ holds one file per estimator (written once, offline, by tools/oracle/gen_cluster.py;
each file names its reference and version). This check runs each case through the estimator's native driver on the
host column, the RUN its member hands the admitted words to: KMeans through `KMeansNativeDriver(kmeans_host_native_v1)`
with the request core/kmeans_member.mojo `_fit` builds (init from the given array, one restart, no weights), DBSCAN
through `DBSCANNativeDriver(dbscan_native_v1[DBSCANHostKernels])` with cluster/dbscan_door_run.mojo's checks and
`dbscan_fit_request` (the brute neighbourhood). DBSCAN's labels are compared after the fixture's canonical
renumbering (each cluster by its first row in index order, noise -1). The files are independent units across the
host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_cluster.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from core.kmeans_native_api import KMeansNativeDriver, KMeansFoldStore, KMeansFitRequest
from core.kmeans_native_host import kmeans_host_native_v1
from core.dbscan_native_api import DBSCANNativeDriver, DBSCANFitWorkspace, dbscan_native_v1
from dbscan.dbscan_native_host import DBSCANHostKernels
from cluster.dbscan_door_run import (
    dbscan_fit_request, dbscan_check_x, dbscan_check_eps, dbscan_check_min_samples, DBSCAN_EPS_NN_BRUTE_FORCE,
)

#: KMeans and DBSCAN (the other estimators' fixtures wait in cluster_owed/ for their checks).
comptime CLUSTER_ORACLE_FILES = 2
#: core/kmeans_member.mojo `_INIT_START`: the starting centers are the given array
comptime _KMEANS_INIT_ARRAY = 2


def _kmeans(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var k = c.word("K", 1)
    if k > rows:
        raise Error("mojolearn: n_clusters=" + String(k) + " exceeds n_samples=" + String(rows))
    var x = c.ins[0].words.copy()
    var centers = c.ins[1].words.copy()  # refined in place, as the member's copy of its starting words
    var labels = List[Int32](length=rows, fill=Int32(-7))
    var result = KMeansNativeDriver(kmeans_host_native_v1).fit(KMeansFitRequest(Int(x.unsafe_ptr()),
        Int(centers.unsafe_ptr()), Int(labels.unsafe_ptr()), 0, 0, rows, cols, k, 0, c.word("MAX_ITER", 300), 0, 1,
        _KMEANS_INIT_ARRAY, c.word("METRIC", 0), True, c.real("TOL", 0.0), 0.0, KMeansFoldStore()))
    _ = x^
    require(result.finite == 0 and result.range_error == 0, c.label() + ": KMeans fit status")
    var out = List[List[Float64]]()
    var cv = List[Float64]()
    for i in range(k * cols):  # driver-loop: over the centers' words
        cv.append(Float64(centers[i]))
    var lv = List[Float64]()
    for i in range(rows):  # driver-loop: over the labels
        lv.append(Float64(Int(labels[i])))
    out.append(cv^)
    out.append(lv^)
    var inertia: List[Float64] = [result.inertia]
    out.append(inertia^)
    return out^


def _canonical(labels: List[Int32]) -> List[Float64]:
    """Each cluster renumbered by its first row in index order; noise (-1) kept (the fixture's numbering)."""
    var seen_from = List[Int]()
    var seen_to = List[Int]()
    var out = List[Float64](length=len(labels), fill=-1.0)
    for i in range(len(labels)):  # driver-loop: over the rows
        var v = Int(labels[i])
        if v < 0:
            continue
        var to = -1
        for j in range(len(seen_from)):  # small-loop(the clusters seen so far)
            if seen_from[j] == v:
                to = seen_to[j]
        if to < 0:
            to = len(seen_from)
            seen_from.append(v)
            seen_to.append(to)
        out[i] = Float64(to)
    return out^


def _dbscan(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 1)
    var cols = c.word("COLS", 1)
    var eps = c.real("EPS", 0.5)
    var min_samples = c.word("MIN_SAMPLES", 5)
    dbscan_check_eps(eps)
    dbscan_check_min_samples(min_samples)
    var x = c.ins[0].words.copy()
    dbscan_check_x(Int(x.unsafe_ptr()), rows, cols, False, c.word("METRIC", 0))
    var labels = List[Int32](length=rows, fill=Int32(-7))
    var workspace = DBSCANFitWorkspace(rows)
    var request = dbscan_fit_request(Int(x.unsafe_ptr()), Int(labels.unsafe_ptr()), 0, workspace.address(), rows,
        cols, min_samples, 0, 0, DBSCAN_EPS_NN_BRUTE_FORCE, c.word("METRIC", 0), eps)
    _ = DBSCANNativeDriver(dbscan_native_v1[DBSCANHostKernels]).fit(request)
    _ = x^
    var core = List[Float64]()
    for i in range(rows):  # driver-loop: over the core mask
        core.append(1.0 if workspace.core[i] != 0 else 0.0)
    var out = List[List[Float64]]()
    out.append(_canonical(labels))
    out.append(core^)
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "KMEANS_FIT":
        return _kmeans(c)
    if c.op == "DBSCAN_FIT":
        return _dbscan(c)
    raise Error("unknown clustering operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _cluster_file(unit: Int) raises:
    var paths = oracle_index("cluster")
    var fx = oracle_read(paths[unit], "cluster")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one estimator's cases (each one fit)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_cluster_oracle() raises:
    var n = len(oracle_index("cluster"))
    require(n == CLUSTER_ORACLE_FILES, "checks/oracle_fixtures/cluster/INDEX lists " + String(n) + " files, expected "
            + String(CLUSTER_ORACLE_FILES))
    check_cases("cluster oracle", n, _cluster_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
