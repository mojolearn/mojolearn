# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.medimg.register_rigid
# oracle-invariant: mojolearn.medimg.register_affine
# oracle-invariant: mojolearn.medimg.demons_registration
"""The medical imaging functions against their pinned reference fixtures (lane oracle-G1, 2026-12-04).

Every public function of `mojolearn.medimg` with a reference has one file under checks/oracle_fixtures/medimg/
(written once, offline, by tools/oracle/gen_medimg.py from scipy.ndimage, and the float32 transcriptions of MONAI's
metrics where MONAI is not in the oracle environment). A case names the operation of the table "mojolearn.medimg.v1"
(medimg/plan.mojo), its float32 inputs in address order and its integer and float64 words; this check hands them to
the host table medimg/host/native.mojo `medimg_native_operation` (the table the door calls for a CPU call, with the
same word checks) and compares each output (Int64 counts and labels, uint8 masks, float32 values) as float64 with the
case's tolerance and reason. The files are independent units across the host cores (`check_cases`).

The registrations have no reference with the same optimiser (SimpleITK's and ANTs' are not in the environment);
their invariant here: registering an image onto itself from the identity leaves the identity (the metric's gradient
is zero there, for mean squares and correlation, rigid and affine), and demons between equal images leaves a zero
field.

    pixi run mojo run -I . checks/native_tests/oracle_medimg.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from medimg.host.native import medimg_native_operation
from medimg.plan import (
    MI_OP_OVERLAP, MI_OP_SURFACE, MI_OP_LABEL, MI_OP_BINCOUNT, MI_OP_LARGEST, MI_OP_FILL_HOLES, MI_OP_MORPH,
    MI_OP_REGISTER, MI_OP_DEMONS, MI_OP_AFFINE, MI_OP_WARP, MI_OP_COMPOSE, MI_OP_RATES, MI_MAX_LEVELS,
    RA_FIXED, RA_MOVING, RA_INIT, RA_RESULT, RA_VALUES, RA_HISTORY, RA_LEN,
)
from medimg.reg_finish import MI_TRANSFORM_RIGID, MI_TRANSFORM_AFFINE
from medimg.reg_body import MI_METRIC_MEAN_SQUARES, MI_METRIC_CORRELATION

#: One file per public function with a reference.
comptime MEDIMG_ORACLE_FILES = 18
comptime _F32 = 0
comptime _I64 = 1
comptime _U8 = 2
comptime _RETURN = 3


def _op(name: String) raises -> Int:
    if name == "MI_OP_OVERLAP":
        return MI_OP_OVERLAP
    if name == "MI_OP_SURFACE":
        return MI_OP_SURFACE
    if name == "MI_OP_LABEL":
        return MI_OP_LABEL
    if name == "MI_OP_BINCOUNT":
        return MI_OP_BINCOUNT
    if name == "MI_OP_LARGEST":
        return MI_OP_LARGEST
    if name == "MI_OP_FILL_HOLES":
        return MI_OP_FILL_HOLES
    if name == "MI_OP_MORPH":
        return MI_OP_MORPH
    if name == "MI_OP_AFFINE":
        return MI_OP_AFFINE
    if name == "MI_OP_WARP":
        return MI_OP_WARP
    if name == "MI_OP_COMPOSE":
        return MI_OP_COMPOSE
    if name == "MI_OP_RATES":
        return MI_OP_RATES
    raise Error("unknown medimg operation " + name)


def _out_kind(op: Int, slot: Int) -> Int:
    """The element type of output slot `slot` (medimg/plan.mojo's table)."""
    if op == MI_OP_OVERLAP:
        return _I64 if slot == 0 else _F32
    if op == MI_OP_LABEL:
        return _I64 if slot == 0 else _RETURN
    if op == MI_OP_BINCOUNT:
        return _I64
    if op == MI_OP_LARGEST or op == MI_OP_FILL_HOLES or op == MI_OP_MORPH:
        return _U8
    return _F32


def _run_case(c: OracleCase) raises:
    var op = _op(c.op)
    var ins = List[List[Float32]]()
    for s in range(len(c.ins)):  # small-loop(the operation's input slots)
        ins.append(c.ins[s].words.copy())
    var addrs = List[Int]()
    for s in range(len(ins)):  # small-loop(the operation's input slots)
        addrs.append(Int(ins[s].unsafe_ptr()))
    # the output buffers, in address order after the inputs; each slot's cells as three typed views
    var f32 = List[List[Float32]]()
    var i64 = List[List[Int64]]()
    var u8 = List[List[UInt8]]()
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        var n = max(c.outs[o].count, 1)
        f32.append(List[Float32](length=n, fill=Float32(0)))
        i64.append(List[Int64](length=n, fill=Int64(0)))
        u8.append(List[UInt8](length=n, fill=UInt8(0)))
        var kind = _out_kind(op, o)
        if kind == _F32:
            addrs.append(Int(f32[o].unsafe_ptr()))
        elif kind == _I64:
            addrs.append(Int(i64[o].unsafe_ptr()))
        elif kind == _U8:
            addrs.append(Int(u8[o].unsafe_ptr()))
    var p = List[Int]()
    for k in range(c.word("NP", 0)):  # small-loop(the operation's integer words)
        p.append(c.word("P" + String(k), 0))
    var fl = List[Float64]()
    for k in range(c.word("NF", 0)):  # small-loop(the operation's float words)
        fl.append(c.real("F" + String(k), 0.0))
    var returned = 0
    try:
        returned = medimg_native_operation(op, addrs, p, fl)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        var kind = _out_kind(op, o)
        var got = List[Float64](length=c.outs[o].count, fill=0.0)
        for i in range(c.outs[o].count):  # driver-loop: over one slot's cells (a widening copy for the comparison)
            if kind == _F32:
                got[i] = Float64(f32[o][i])
            elif kind == _I64:
                got[i] = Float64(i64[o][i])
            elif kind == _U8:
                got[i] = Float64(Int(u8[o][i]))
            else:
                got[i] = Float64(returned)
        oracle_check_out(c, o, got)
    _ = len(ins)
    _ = len(f32)
    _ = len(i64)
    _ = len(u8)


def _medimg_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("medimg")
    var fx = oracle_read(paths[unit], "medimg")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one table call)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_medimg_oracle() raises:
    var n = len(oracle_index("medimg"))
    require(n == MEDIMG_ORACLE_FILES, "src/checks/oracle_fixtures/medimg/INDEX lists " + String(n) + " files, expected "
            + String(MEDIMG_ORACLE_FILES) + " (one per public function with a reference)")
    check_cases("medimg oracle", n, _medimg_file)


# ---------------------------------------------------------------------------------------------------- invariants


def _smooth_image(d1: Int, d2: Int) -> List[Float32]:
    """A smooth 2-D image (a blob on a slope) of d1 x d2 words."""
    var img = List[Float32](length=d1 * d2, fill=Float32(0))
    for i in range(d1):  # driver-loop: over the rows of a small test image
        for j in range(d2):  # driver-loop: over the columns of a small test image
            var di = Float32(i) - Float32(d1) * 0.45
            var dj = Float32(j) - Float32(d2) * 0.55
            var blob = Float32(10.0) / (Float32(1.0) + (di * di + dj * dj) * Float32(0.05))
            img[i * d2 + j] = blob + Float32(0.1) * Float32(j)
    return img^


def _register_identity(unit: Int) raises:
    """Unit 0..3: (rigid, affine) x (mean squares, correlation): the image onto itself from the identity."""
    var transform = MI_TRANSFORM_RIGID if unit < 2 else MI_TRANSFORM_AFFINE
    var metric = MI_METRIC_MEAN_SQUARES if unit % 2 == 0 else MI_METRIC_CORRELATION
    var d1 = 20
    var d2 = 24
    var img = _smooth_image(d1, d2)
    var mov = img.copy()
    var init = List[Float32](length=12, fill=Float32(0))
    if transform == MI_TRANSFORM_AFFINE:
        init[0] = Float32(1)
        init[3] = Float32(1)
    var result = List[Float32](length=12, fill=Float32(-7))
    var values = List[Float32](length=MI_MAX_LEVELS, fill=Float32(0))
    var p: List[Int] = [2, 1, d1, d2, 1, d1, d2, transform, metric, 2, 20]
    var shrink: List[Int] = [2, 1]
    var fl: List[Float64] = [1.0]
    var sigma: List[Float64] = [1.0, 0.0]
    for l in range(MI_MAX_LEVELS):  # small-loop(MI_MAX_LEVELS words)
        p.append(shrink[l] if l < 2 else 1)
        fl.append(sigma[l] if l < 2 else 0.0)
    # task T17: return_history's metric per step (2 levels x 20 steps), the sixth address
    var history = List[Float32](length=2 * 20, fill=Float32(-7))
    var a = List[Int](length=RA_LEN, fill=0)  # medimg/plan.mojo RA_*: the count check's own slots
    a[RA_FIXED] = Int(img.unsafe_ptr())
    a[RA_MOVING] = Int(mov.unsafe_ptr())
    a[RA_INIT] = Int(init.unsafe_ptr())
    a[RA_RESULT] = Int(result.unsafe_ptr())
    a[RA_VALUES] = Int(values.unsafe_ptr())
    a[RA_HISTORY] = Int(history.unsafe_ptr())
    _ = medimg_native_operation(MI_OP_REGISTER, a, p, fl)
    # each level's last step's metric is that level's metric_values word (the same value), worked from the schedule
    for l in range(2):  # small-loop(two levels)
        require(history[l * 20 + 19] == values[l], "register of an image onto itself: the history's last step of "
                + "level " + String(l) + " is " + String(history[l * 20 + 19]) + ", metric_values says "
                + String(values[l]))
    # the result is the matrix (rank^2) then the offset (rank): the identity and zero
    var want: List[Float32] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    for k in range(6):  # small-loop(the 2-D result words)
        require(abs(Float64(result[k]) - Float64(want[k])) <= 1e-6, "register of an image onto itself (transform "
                + String(transform) + ", metric " + String(metric) + "): result word " + String(k) + " is "
                + String(result[k]) + ", expected " + String(want[k]) + " (zero gradient at the identity)")
    if metric == MI_METRIC_MEAN_SQUARES:
        for l in range(2):  # small-loop(two levels)
            require(abs(Float64(values[l])) <= 1e-6, "register of an image onto itself: mean squares at level "
                    + String(l) + " is " + String(values[l]) + ", expected 0")
            # task T17: at the identity every step's gradient is zero, so every step stays there and every step's
            # mean squares is 0 (worked by hand: the image against itself)
            for s in range(20):  # small-loop(one level's steps)
                require(abs(Float64(history[l * 20 + s])) <= 1e-6, "register of an image onto itself: the history's "
                        + "mean squares at level " + String(l) + " step " + String(s) + " is "
                        + String(history[l * 20 + s]) + ", expected 0")
    _ = len(history)
    _ = len(img)
    _ = len(mov)
    _ = len(init)


def test_register_identity_invariant() raises:
    check_cases("medimg register identity invariant", 4, _register_identity)


def test_demons_equal_images_invariant() raises:
    var d1 = 16
    var d2 = 18
    var img = _smooth_image(d1, d2)
    var mov = img.copy()
    var init = List[Float32](length=1, fill=Float32(0))
    var field = List[Float32](length=2 * d1 * d2, fill=Float32(-7))
    var p: List[Int] = [2, 1, d1, d2, 10, 0]
    var fl: List[Float64] = [1.0]
    var a: List[Int] = [Int(img.unsafe_ptr()), Int(mov.unsafe_ptr()), Int(init.unsafe_ptr()),
                        Int(field.unsafe_ptr())]
    _ = medimg_native_operation(MI_OP_DEMONS, a, p, fl)
    for i in range(len(field)):  # driver-loop: over the field words (an invariant pass)
        require(abs(Float64(field[i])) <= 1e-7, "demons between equal images: field word " + String(i) + " is "
                + String(field[i]) + ", expected 0")
    _ = len(img)
    _ = len(mov)
    _ = len(init)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
