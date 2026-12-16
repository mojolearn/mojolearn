# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.conformal.conformal_folds
"""The conformal functions against their pinned reference fixtures (lane oracle-G1, 2026-12-04).

`split_conformal_interval`, `split_conformal_set`, the four coverage / width metrics, `cross_conformal_interval`,
`conformalized_quantile_interval` and `adaptive_conformal_interval` each have one file under
checks/oracle_fixtures/conformal/ (written once, offline, by tools/oracle/gen_conformal.py: the float64 transcription
of each method's documented formula, and since lane oracle-G1b MAPIE 1.6.0's own answers where its API takes the
endpoint's inputs). The four estimator classes have one file each: their predict step's request (CR_SORTED_IV,
CR_CLASS_SETS, CR_CROSS_IV, CR_CQR_IV) over the scores their conformalize step sorted, against MAPIE's class. A case names the request's CR_* op,
its seven float64 input slots (in0 .. in5, levels; bit i of USE clear = address 0) and its words; this check builds
conformal/request.mojo's ConfReq from them, runs conformal/run.mojo `run_request_host` (the host column the doors
hand every admitted request to) and compares each output slot with the case's tolerance and reason. The files are
independent units across the host cores (`check_cases`).

`conformal_folds` has no reference with the same draws (scikit-learn's KFold shuffles with its own generator): its
invariant check here pins what the docstring promises: every row in one fold, the fold sizes of KFold (the first
n mod k folds one row longer), leave-one-out for n_splits = n, and the same folds for the same seed.

    pixi run mojo run -I . checks/native_tests/oracle_conformal.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from conformal.common import I32P, assign_folds
from conformal.request import (
    ConfReq, CR_SPLIT, CR_CLASS, CR_REG_COVERAGE, CR_REG_WIDTH, CR_CLASS_COVERAGE, CR_CLASS_WIDTH, CR_CROSS,
    CR_AGGREGATE, CR_CQR, CR_ACI, CR_SORTED_IV, CR_CLASS_SETS, CR_CROSS_IV, CR_CQR_IV,
)
from conformal.run import run_request_host

#: One file per public function with a reference, and one per estimator class (lane oracle-G1b).
comptime CONFORMAL_ORACLE_FILES = 13
#: The input slots of every case: in0 .. in5, levels.
comptime _SLOTS = 7


def _op(name: String) raises -> Int:
    if name == "CR_SPLIT":
        return CR_SPLIT
    if name == "CR_CLASS":
        return CR_CLASS
    if name == "CR_REG_COVERAGE":
        return CR_REG_COVERAGE
    if name == "CR_REG_WIDTH":
        return CR_REG_WIDTH
    if name == "CR_CLASS_COVERAGE":
        return CR_CLASS_COVERAGE
    if name == "CR_CLASS_WIDTH":
        return CR_CLASS_WIDTH
    if name == "CR_CROSS":
        return CR_CROSS
    if name == "CR_AGGREGATE":
        return CR_AGGREGATE
    if name == "CR_CQR":
        return CR_CQR
    if name == "CR_ACI":
        return CR_ACI
    if name == "CR_SORTED_IV":
        return CR_SORTED_IV
    if name == "CR_CLASS_SETS":
        return CR_CLASS_SETS
    if name == "CR_CROSS_IV":
        return CR_CROSS_IV
    if name == "CR_CQR_IV":
        return CR_CQR_IV
    raise Error("unknown conformal operation " + name)


def _sets_in(op: Int) -> Bool:
    """in2 holds uint8 sets (the metrics of classification)."""
    return op == CR_CLASS_COVERAGE or op == CR_CLASS_WIDTH


def _sets_out(op: Int) -> Bool:
    """out0 is the uint8 sets (split_conformal_set and the classifier's predict_set)."""
    return op == CR_CLASS or op == CR_CLASS_SETS


def _run_case(c: OracleCase) raises:
    var op = _op(c.op)
    if len(c.ins) != _SLOTS:
        raise Error(c.label() + ": " + String(len(c.ins)) + " input slots, expected " + String(_SLOTS))
    var use = c.word("USE", 0)
    # the input buffers, alive through the run (float64 words; in2 narrowed to uint8 for the sets)
    var ins = List[List[Float64]]()
    for s in range(_SLOTS):  # small-loop(the request's seven input slots)
        ins.append(c.ins[s].wide.copy())
    var sets = List[UInt8](length=max(len(ins[2]), 1), fill=0)
    if _sets_in(op):
        for i in range(len(ins[2])):  # driver-loop: over the set cells (a narrowing copy for the request)
            sets[i] = UInt8(Int(ins[2][i]))
    var addr = List[Int](length=_SLOTS, fill=0)
    for s in range(_SLOTS):  # small-loop(the request's seven input slots)
        if (use >> s) & 1 == 1:
            addr[s] = Int(ins[s].unsafe_ptr())
    if _sets_in(op) and (use >> 2) & 1 == 1:
        addr[2] = Int(sets.unsafe_ptr())
    # the output buffers the fixture names (out0 first); the rest stay 0 (not wanted)
    var outs = List[List[Float64]]()
    var sets_out = List[UInt8](length=1, fill=0)
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        outs.append(List[Float64](length=max(c.outs[o].count, 1), fill=0.0))
    if _sets_out(op) and len(c.outs) > 0:
        sets_out = List[UInt8](length=max(c.outs[0].count, 1), fill=0)
    var q = ConfReq(op)
    q.in0 = addr[0]
    q.in1 = addr[1]
    q.in2 = addr[2]
    q.in3 = addr[3]
    q.in4 = addr[4]
    q.in5 = addr[5]
    q.levels = addr[6]
    var oaddr = List[Int](length=5, fill=0)
    for o in range(min(len(outs), 5)):  # small-loop(at most five output slots)
        oaddr[o] = Int(outs[o].unsafe_ptr())
    if _sets_out(op) and len(outs) > 0:
        oaddr[0] = Int(sets_out.unsafe_ptr())
    q.out0 = oaddr[0]
    q.out1 = oaddr[1]
    q.out2 = oaddr[2]
    q.out3 = oaddr[3]
    q.out4 = oaddr[4]
    q.m = c.word("M", 0)
    q.n = c.word("N", 0)
    q.nl = c.word("NL", 0)
    q.k = c.word("K", 0)
    q.kind = c.word("KIND", 0)
    q.last = c.word("LAST", 0)
    q.kreg = c.word("KREG", 0)
    q.flag = c.word("FLAG", 0)
    q.clip = c.word("CLIP", 0)
    q.seed = UInt64(c.word("SEED", 0))
    q.w0 = bitcast[DType.uint64](c.real("W0", 0.0))
    q.w1 = bitcast[DType.uint64](c.real("W1", 0.0))
    try:
        run_request_host(q)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if _sets_out(op) and len(outs) > 0:
        for i in range(c.outs[0].count):  # driver-loop: over the set cells (a widening copy for the comparison)
            outs[0][i] = Float64(Int(sets_out[i]))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, outs[o])
    _ = len(ins)
    _ = len(sets)
    _ = len(sets_out)
    _ = len(outs)


def _conformal_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("conformal")
    var fx = oracle_read(paths[unit], "conformal")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one request)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_conformal_oracle() raises:
    var n = len(oracle_index("conformal"))
    require(n == CONFORMAL_ORACLE_FILES, "src/checks/oracle_fixtures/conformal/INDEX lists " + String(n)
            + " files, expected " + String(CONFORMAL_ORACLE_FILES) + " (one per public function with a reference)")
    check_cases("conformal oracle", n, _conformal_file)


def _folds(n: Int, k: Int, seed: UInt64) -> List[Int32]:
    var f = List[Int32](length=n, fill=Int32(-1))
    assign_folds(n, k, seed, I32P(unsafe_from_address=Int(f.unsafe_ptr())))
    return f^


def _folds_case(unit: Int) raises:
    """Invariant of conformal_folds (n, n_splits) for the unit-th shape: KFold's sizes, one fold per row, the same
    folds for the same seed, leave-one-out when n_splits = n."""
    var ns: List[Int] = [1, 7, 10, 101, 5000, 6]
    var ks: List[Int] = [1, 3, 5, 7, 10, 6]
    var n = ns[unit]
    var k = ks[unit]
    var a = _folds(n, k, UInt64(12345))
    var b = _folds(n, k, UInt64(12345))
    var counts = List[Int](length=k, fill=0)
    for i in range(n):  # driver-loop: over the rows (an invariant pass)
        require(a[i] == b[i], "conformal_folds n=" + String(n) + " k=" + String(k) + ": row " + String(i)
                + " differs between two calls with the same seed")
        var f = Int(a[i])
        require(f >= 0 and f < k, "conformal_folds n=" + String(n) + " k=" + String(k) + ": row " + String(i)
                + " has fold " + String(f))
        counts[f] += 1
        if k == n:
            require(f == i, "conformal_folds leave-one-out: row " + String(i) + " has fold " + String(f))
    for f in range(k):  # small-loop(folds)
        var want = n // k + (1 if f < n % k else 0)
        require(counts[f] == want, "conformal_folds n=" + String(n) + " k=" + String(k) + ": fold " + String(f)
                + " holds " + String(counts[f]) + " rows, KFold holds " + String(want))


def test_conformal_folds_invariant() raises:
    check_cases("conformal_folds invariant", 6, _folds_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
