# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The astro family against its pinned reference fixtures (lane oracle-framework, 2026-12-04).

Every public function of `mojolearn.astro` has one file under checks/oracle_fixtures/astro/ (written once, offline,
by tools/oracle/gen_astro.py from SciPy and float64 closed forms; the file names the reference and its version).
Each case names the native operation and the words the door (bindings/astro_door.mojo) forms for the public call;
this check fills the header words from the case's slots through the door's RUN (`astro_header_*`, astro/astro_run.mojo), admits a
propagation's output times as the door does (`astro_times_check`), and calls the host column's table entry
(astro/host/native.mojo `astro_native_operation`, the RUN of `device="cpu"`; the device table runs the same item
bodies, astro/items.mojo). Every output slot is compared with the case's float32 tolerance and reason; a refusal
case must raise the stated text. The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_astro.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from astro.plan import (
    ASTRO_OP_QUAT_MULTIPLY, ASTRO_OP_QUAT_ROTATE, ASTRO_OP_QUAT_SLERP, ASTRO_OP_QUAT_TO_MATRIX,
    ASTRO_OP_MATRIX_TO_QUAT, ASTRO_OP_QUAT_TO_EULER, ASTRO_OP_EULER_TO_QUAT, ASTRO_OP_GEODETIC_TO_ECEF,
    ASTRO_OP_ECEF_TO_GEODETIC, ASTRO_OP_TO_LOCAL, ASTRO_OP_FROM_LOCAL, ASTRO_OP_ECI_ROTATE, ASTRO_OP_EARTH_ROTATION,
    ASTRO_OP_HAVERSINE, ASTRO_OP_VINCENTY_INVERSE, ASTRO_OP_VINCENTY_DIRECT, ASTRO_OP_KEPLER_TO_STATE,
    ASTRO_OP_STATE_TO_KEPLER, ASTRO_OP_KEPLER_PROPAGATE, ASTRO_OP_PROPAGATE_RK4, ASTRO_OP_PROPAGATE_RK45,
    ASTRO_OP_PROPAGATE_LEAPFROG, ASTRO_OP_PROPAGATE_YOSHIDA4,
    W_N, W_NIN, W_NOUT, W_NSCR, W_CNT, W_STR, W_LEN, OW_SF, OW_INVERSE, OW_AXI, OW_AXJ, OW_AXK, OW_EXTRINSIC, OW_DEG,
    OW_NAXES, OW_IN_KIND, OW_OUT_KIND, OW_MAXIT, OW_T, OW_FORCE, F_LEN, F_PARAM, F_MU, F_J2, F_REQ, F_BC, F_RHO0,
    F_H0, F_HSCALE, F_OMEGA, F_G, F_DT, F_RTOL, F_ATOL, F_MAXSTEP, F_FIRST, F_T0, ASTRO_WS, astro_is_propagate,
)
from astro.host.native import astro_native_operation
from astro.orbit import astro_times_check
from astro.astro_run import astro_header_head, astro_header_slot, astro_header_scratch

#: Every public function of mojolearn.astro has a file (the four constants have no native entry).
comptime ASTRO_ORACLE_FILES = 28


def _op(name: String) raises -> Int:
    if name == "ASTRO_OP_QUAT_MULTIPLY":
        return ASTRO_OP_QUAT_MULTIPLY
    if name == "ASTRO_OP_QUAT_ROTATE":
        return ASTRO_OP_QUAT_ROTATE
    if name == "ASTRO_OP_QUAT_SLERP":
        return ASTRO_OP_QUAT_SLERP
    if name == "ASTRO_OP_QUAT_TO_MATRIX":
        return ASTRO_OP_QUAT_TO_MATRIX
    if name == "ASTRO_OP_MATRIX_TO_QUAT":
        return ASTRO_OP_MATRIX_TO_QUAT
    if name == "ASTRO_OP_QUAT_TO_EULER":
        return ASTRO_OP_QUAT_TO_EULER
    if name == "ASTRO_OP_EULER_TO_QUAT":
        return ASTRO_OP_EULER_TO_QUAT
    if name == "ASTRO_OP_GEODETIC_TO_ECEF":
        return ASTRO_OP_GEODETIC_TO_ECEF
    if name == "ASTRO_OP_ECEF_TO_GEODETIC":
        return ASTRO_OP_ECEF_TO_GEODETIC
    if name == "ASTRO_OP_TO_LOCAL":
        return ASTRO_OP_TO_LOCAL
    if name == "ASTRO_OP_FROM_LOCAL":
        return ASTRO_OP_FROM_LOCAL
    if name == "ASTRO_OP_ECI_ROTATE":
        return ASTRO_OP_ECI_ROTATE
    if name == "ASTRO_OP_EARTH_ROTATION":
        return ASTRO_OP_EARTH_ROTATION
    if name == "ASTRO_OP_HAVERSINE":
        return ASTRO_OP_HAVERSINE
    if name == "ASTRO_OP_VINCENTY_INVERSE":
        return ASTRO_OP_VINCENTY_INVERSE
    if name == "ASTRO_OP_VINCENTY_DIRECT":
        return ASTRO_OP_VINCENTY_DIRECT
    if name == "ASTRO_OP_KEPLER_TO_STATE":
        return ASTRO_OP_KEPLER_TO_STATE
    if name == "ASTRO_OP_STATE_TO_KEPLER":
        return ASTRO_OP_STATE_TO_KEPLER
    if name == "ASTRO_OP_KEPLER_PROPAGATE":
        return ASTRO_OP_KEPLER_PROPAGATE
    if name == "ASTRO_OP_PROPAGATE_RK4":
        return ASTRO_OP_PROPAGATE_RK4
    if name == "ASTRO_OP_PROPAGATE_RK45":
        return ASTRO_OP_PROPAGATE_RK45
    if name == "ASTRO_OP_PROPAGATE_LEAPFROG":
        return ASTRO_OP_PROPAGATE_LEAPFROG
    if name == "ASTRO_OP_PROPAGATE_YOSHIDA4":
        return ASTRO_OP_PROPAGATE_YOSHIDA4
    raise Error("unknown astro operation " + name)


def _word(name: String) raises -> Int:
    if name == "OW_SF":
        return OW_SF
    if name == "OW_INVERSE":
        return OW_INVERSE
    if name == "OW_AXI":
        return OW_AXI
    if name == "OW_AXJ":
        return OW_AXJ
    if name == "OW_AXK":
        return OW_AXK
    if name == "OW_EXTRINSIC":
        return OW_EXTRINSIC
    if name == "OW_DEG":
        return OW_DEG
    if name == "OW_NAXES":
        return OW_NAXES
    if name == "OW_IN_KIND":
        return OW_IN_KIND
    if name == "OW_OUT_KIND":
        return OW_OUT_KIND
    if name == "OW_MAXIT":
        return OW_MAXIT
    if name == "OW_T":
        return OW_T
    if name == "OW_FORCE":
        return OW_FORCE
    raise Error("unknown astro word " + name)


def _float(name: String) raises -> Int:
    if name == "F_PARAM":
        return F_PARAM
    if name == "F_MU":
        return F_MU
    if name == "F_J2":
        return F_J2
    if name == "F_REQ":
        return F_REQ
    if name == "F_BC":
        return F_BC
    if name == "F_RHO0":
        return F_RHO0
    if name == "F_H0":
        return F_H0
    if name == "F_HSCALE":
        return F_HSCALE
    if name == "F_OMEGA":
        return F_OMEGA
    if name == "F_G":
        return F_G
    if name == "F_DT":
        return F_DT
    if name == "F_RTOL":
        return F_RTOL
    if name == "F_ATOL":
        return F_ATOL
    if name == "F_MAXSTEP":
        return F_MAXSTEP
    if name == "F_FIRST":
        return F_FIRST
    if name == "F_T0":
        return F_T0
    raise Error("unknown astro float " + name)


def _run_case(c: OracleCase) raises:
    """One case through the table: the operation's words from the case, the header from its slots (the door's
    `astro_header_*` of astro/astro_run.mojo; a propagation's scratch slot as `astro_orbit_words` sets it), then the comparison."""
    var op = _op(c.op)
    var p = List[Int](length=W_LEN, fill=0)
    var f = List[Float64](length=F_LEN, fill=0.0)
    for k in range(len(c.word_names)):  # small-loop(a case's named words)
        p[_word(c.word_names[k])] = c.word_values[k]
    for k in range(len(c.float_names)):  # small-loop(a case's named floats)
        f[_float(c.float_names[k])] = c.float_values[k]
    var nin = len(c.ins)
    var nout = len(c.outs)
    astro_header_head(p, c.items, nin, nout)
    var bufs = List[List[Float32]]()
    for s in range(nin):  # small-loop(at most six input slots)
        bufs.append(c.ins[s].words.copy())
        astro_header_slot(p, s, c.ins[s].count, c.ins[s].stride)
    for o in range(nout):  # small-loop(at most six output slots)
        bufs.append(List[Float32](length=max(c.outs[o].count, 1), fill=Float32(0)))
        astro_header_slot(p, nin + o, c.outs[o].count, c.outs[o].stride)
    if astro_is_propagate(op):
        astro_header_scratch(p, c.items, nin + nout)
    var a = List[Int]()
    for s in range(len(bufs)):  # small-loop(the call's slots)
        a.append(Int(bufs[s].unsafe_ptr()))
    try:
        if astro_is_propagate(op):
            # the door's admission of the output times (bindings/astro_door.mojo `_propagate`)
            astro_times_check(a[2], p[OW_T], f[F_T0])
        _ = astro_native_operation(op, a, p, f)
    except e:
        oracle_refused(c, String(e))
        _ = len(bufs)
        return
    oracle_answered(c)
    for o in range(nout):  # small-loop(the call's output slots)
        oracle_check_out(c, o, widen(bufs[nin + o]))
    _ = len(bufs)


def _astro_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("astro")
    var fx = oracle_read(paths[unit], "astro")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a native call over its items)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_astro_oracle() raises:
    var n = len(oracle_index("astro"))
    require(n == ASTRO_ORACLE_FILES, "src/checks/oracle_fixtures/astro/INDEX lists " + String(n) + " files, expected "
            + String(ASTRO_ORACLE_FILES) + " (one per public function)")
    check_cases("astro oracle", n, _astro_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
