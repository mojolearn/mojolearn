# SPDX-License-Identifier: Apache-2.0
"""The door of `rankdata(a, method, axis, nan_policy, device)` (lane flowsom-1, 2026-11-29), reached from
bindings/prep_owner_native_door.mojo for PREP_OPN_RANKDATA (tested after every older code of that door).

UNPACK: the method and nan_policy words (scipy.stats.rankdata's), `a` as C-order float32 words of rank 1 or 2
(`admit_typed`), the axis. RUN: ONE x_prep program (bindings/prep_rankdata_run.mojo `rankdata_stages`, the units of
x_prep/sc_prep.mojo THE RANKDATA on THE RANK's sorted chunks). PACK: the float32 ranks in scipy's layout (flat for
axis None, else the input's shape); nan_policy 'raise' reads one word, the count of ranked values."""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type
from bindings.admitted_input_unpack import admit_typed
from bindings.scaler_lifecycle_native_door import _entries
from bindings.prep_encode_native_door import EncProg, _take1, _take2, _default_mode
from bindings.prep_encode_prog_run import enc_input
from bindings.prep_rankdata_run import rankdata_stages, RD_PROPAGATE, RD_OMIT, RD_RAISE
from x_prep.sc_prep import SP_RD_AVERAGE, SP_RD_MIN, SP_RD_MAX, SP_RD_DENSE, SP_RD_ORDINAL


def _arena(ran: PythonObject) raises -> Int:
    """The address of a run's host arena (`_word`'s read, bindings/prep_encode_native_door.mojo)."""
    return Int(py=ran[0][1])


def prep_rankdata_call(args: PythonObject, context: PythonObject) raises -> PythonObject:
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var mv = args[1]
    var method = -1
    if py_type(mv) is b.str:
        var s = String(mv)
        if s == "average":
            method = SP_RD_AVERAGE
        elif s == "min":
            method = SP_RD_MIN
        elif s == "max":
            method = SP_RD_MAX
        elif s == "dense":
            method = SP_RD_DENSE
        elif s == "ordinal":
            method = SP_RD_ORDINAL
    if method < 0:
        raise Error("ValueError: rankdata: unknown method " + String(py_call(b.repr, mv))
                    + "; use 'average', 'min', 'max', 'dense' or 'ordinal'")
    var pv = args[3]
    var policy = -1
    if py_type(pv) is b.str:
        var s = String(pv)
        if s == "propagate":
            policy = RD_PROPAGATE
        elif s == "omit":
            policy = RD_OMIT
        elif s == "raise":
            policy = RD_RAISE
    if policy < 0:
        raise Error("ValueError: rankdata: nan_policy must be 'propagate', 'omit' or 'raise'")
    var a = admit_typed(args[0], "<f4", -1, "a", context)
    var nd = len(a.shape)
    if nd < 1 or nd > 2:
        raise Error("ValueError: rankdata: a must be 1-D or 2-D (reshape an array of more dimensions so the "
                    + "ranked axis is a row or a column)")
    var rows = a.shape[0] if nd == 2 else 1
    var cols = a.shape[1] if nd == 2 else a.shape[0]
    var total = rows * cols
    var flat = args[2] is None
    var by_column = False
    if not flat:
        var ax = args[2]
        if py_type(ax) is b.bool or py_type(ax) is not b.int:
            raise Error("TypeError: rankdata: axis must be None or an integer")
        var axis = Int(py=ax)
        if axis < -nd or axis >= nd:
            raise Error("ValueError: rankdata: axis " + String(axis) + " is out of bounds for an array of dimension "
                        + String(nd))
        if axis < 0:
            axis += nd
        by_column = nd == 2 and axis == 0
    var nb_rows = 1 if flat else rows
    var nb_cols = total if flat else cols
    var mode = _default_mode(context)
    var entries = _entries(mode, context)
    # RUN: one program; `a` goes to the device once
    var prog = EncProg()
    var owner = prog.own(a.keep, total)
    var xo = enc_input(prog.prog, total, owner)
    var plan = rankdata_stages(prog.prog, xo, nb_rows, nb_cols, by_column, method, policy)
    var ran = prog.run(entries, context)
    # PACK
    if plan.total >= 0:
        var ranked = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_arena(ran) + 4 * plan.total)[0])
        if ranked < total:
            raise Error("ValueError: The input contains nan values")
    var out: PythonObject
    if flat or nd == 1:
        out = _take1(ran, plan.out, total, context)
    else:
        out = _take2(ran, plan.out, rows, cols, context)
    _ = ran
    _ = prog^
    _ = a^
    return out
