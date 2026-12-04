# SPDX-License-Identifier: Apache-2.0
# UNPACK -> typed entry -> PACK for the tensor-op library (lane tensor-ops, 2026-12-04; frontend codes 1400..1439,
# autograd/autograd_ops_frontend_run.mojo _SOP_TNS_*). Each branch reads the caller's arguments once into typed
# Mojo values (handles, integers, floats, a string), calls ONE typed entry of autograd/tensor_ops.mojo and packs the
# handle (or a tuple of handles). Nothing else happens here: no shape logic, no arithmetic, no loop over data. The
# typed entries are the core; this file is one adapter over them (the Python one), so another adapter (DLPack,
# PyTorch, R) calls the same entries.
#
# Reached from providers/python/autograd_ops_frontend_pyapi_door.mojo after every older name has failed to match
# (the last branch of its chain), so no existing Session operation pays a compare for it.
from std.python import Python, PythonObject
from bindings.py_balanced import py_type
from providers.python.autograd_program_pyapi_door import _integer
from providers.python.autograd_program_arrays_pyapi_door import (
    is_integer_input, program_numeric_scalar, program_builtin_types,
)
from sequence.exec_trait import Exec
from autograd.ops_api import OpsSession
from autograd.autograd_ops_frontend_run import (
    _SOP_TNS_EINSUM, _SOP_TNS_STACK, _SOP_TNS_SLICE, _SOP_TNS_INDEX_SELECT, _SOP_TNS_ROLL, _SOP_TNS_TILE,
    _SOP_TNS_REPEAT_INTERLEAVE, _SOP_TNS_TRIL, _SOP_TNS_TRIU, _SOP_TNS_MASKED_FILL, _SOP_TNS_CLAMP,
    _SOP_TNS_LOGICAL_XOR, _SOP_TNS_ONE_HOT, _SOP_TNS_MIN, _SOP_TNS_ARGMIN, _SOP_TNS_VAR, _SOP_TNS_STD,
    _SOP_TNS_SORT, _SOP_TNS_ARGSORT, _SOP_TNS_CUMPROD, _SOP_TNS_CUMMAX, _SOP_TNS_CUMMIN, _SOP_TNS_SCATTER,
    _SOP_TNS_SCATTER_REDUCE, _SOP_TNS_NEG, _SOP_TNS_SQUARE, _SOP_TNS_RSQRT, _SOP_TNS_OUTER, _SOP_TNS_ARANGE,
    _SOP_TNS_EYE,
)
from autograd.tensor_ops import (
    tns_einsum, tns_stack, tns_slice, tns_index_select, tns_roll, tns_tile, tns_repeat_interleave, tns_tri,
    tns_masked_fill, tns_clamp, tns_logical_xor, tns_one_hot, tns_min, tns_argmin, tns_var, tns_sort,
    tns_cumulative, tns_scatter, tns_neg, tns_square, tns_rsqrt, tns_outer, tns_arange, tns_eye,
    TNS_CUMPROD, TNS_CUMMAX, TNS_CUMMIN, TNS_SCATTER_NONE, TNS_SCATTER_ADD, TNS_SCATTER_MUL, TNS_SCATTER_MAX,
    TNS_SCATTER_MIN, TNS_SCATTER_MEAN,
)

#: slice's stop when the caller gives None: past every axis (tns_slice clamps it).
comptime _PAST_END = 9223372036854775807


def _nil(x: PythonObject) -> Bool:
    return x is PythonObject(None)


def _h(x: PythonObject, name: String) raises -> Int:
    """A tensor handle."""
    return _integer(x, name, 1)


def _i(x: PythonObject, name: String) raises -> Int:
    return _integer(x, name, -9223372036854775807)


def _ints(x: PythonObject, name: String) raises -> List[Int]:
    """One integer or a sequence of integers."""
    var out = List[Int]()
    if is_integer_input(x):
        out.append(_i(x, name))
    else:
        for k in range(len(x)):  # driver-loop: over public shape metadata (axes, counts)
            out.append(_i(x[k], name))
    return out^


def _handles(x: PythonObject, name: String) raises -> List[Int]:
    var out = List[Int]()
    for k in range(len(x)):  # driver-loop: over the operand handles of one call
        out.append(_h(x[k], name))
    return out^


def _axes(x: PythonObject) raises -> List[Int]:
    if _nil(x):
        return List[Int]()
    var axes = _ints(x, "axis")
    if len(axes) > 8:
        raise Error("ValueError: axis lists more than eight axes")
    return axes^


def _keep(x: PythonObject) raises -> Int:
    """keepdims as Session.sum reads it: None -1, else 0 / 1."""
    return -1 if _nil(x) else _flag(x, "keepdims")


def _flag(x: PythonObject, name: String) raises -> Int:
    """True / False (the two singletons) or the integers 0 and 1, as 0 / 1."""
    if x is PythonObject(True):
        return 1
    if x is PythonObject(False):
        return 0
    if is_integer_input(x):
        var v = Int(py=x)
        if v == 0 or v == 1:
            return v
    raise Error("TypeError: " + name + " must be True or False")


def _real(x: PythonObject, name: String) raises -> Float64:
    if not program_numeric_scalar(x):
        raise Error("TypeError: " + name + " must be a real number")
    return Float64(py=x)


def _text(x: PythonObject, name: String) raises -> String:
    if not (py_type(x) is program_builtin_types()[].str_type):
        raise Error("TypeError: " + name + " must be a string")
    return String(py=x)


def _pair(a: Int, b: Int) raises -> PythonObject:
    return Python.tuple(PythonObject(a), PythonObject(b))


def _scatter_reduce(x: PythonObject, plain: Bool) raises -> Int:
    """scatter's `reduce` (None, 'add', 'multiply') or scatter_reduce's ('sum', 'prod', 'mean', 'amax', 'amin')."""
    if plain and _nil(x):
        return TNS_SCATTER_NONE
    var r = _text(x, "reduce")
    if plain:
        if r == "add":
            return TNS_SCATTER_ADD
        if r == "multiply":
            return TNS_SCATTER_MUL
        raise Error("ValueError: scatter: reduce must be None, 'add' or 'multiply', got '" + r + "'")
    if r == "sum":
        return TNS_SCATTER_ADD
    if r == "prod":
        return TNS_SCATTER_MUL
    if r == "mean":
        return TNS_SCATTER_MEAN
    if r == "amax":
        return TNS_SCATTER_MAX
    if r == "amin":
        return TNS_SCATTER_MIN
    raise Error("ValueError: scatter_reduce: reduce must be 'sum', 'prod', 'mean', 'amax' or 'amin', got '" + r + "'")


def tns_session_call_py[E: Exec & Movable & Deinitable](
    s: UnsafePointer[OpsSession[E], MutUntrackedOrigin], op: Int, args: PythonObject,
) raises -> PythonObject:
    """The tensor-op library's Session operations (codes _SOP_TNS_*): UNPACK, one typed entry, PACK."""
    if op == _SOP_TNS_EINSUM:
        # args (equation, operands)
        return PythonObject(tns_einsum(s[], _text(args[0], "equation"), _handles(args[1], "operand")))
    if op == _SOP_TNS_STACK:
        # args (tensors, axis)
        return PythonObject(tns_stack(s[], _handles(args[0], "tensor"), _i(args[1], "axis")))
    if op == _SOP_TNS_SLICE:
        # args (x, axis, start, stop, step)
        var start = 0 if _nil(args[2]) else _i(args[2], "start")
        var stop = _PAST_END if _nil(args[3]) else _i(args[3], "stop")
        return PythonObject(tns_slice(s[], _h(args[0], "x"), _i(args[1], "axis"), start, stop, _i(args[4], "step")))
    if op == _SOP_TNS_INDEX_SELECT:
        # args (x, dim, index)
        return PythonObject(tns_index_select(s[], _h(args[0], "x"), _i(args[1], "dim"), _h(args[2], "index")))
    if op == _SOP_TNS_ROLL:
        # args (x, shifts, dims)
        return PythonObject(tns_roll(s[], _h(args[0], "x"), _ints(args[1], "shifts"), _axes(args[2])))
    if op == _SOP_TNS_TILE:
        # args (x, reps)
        return PythonObject(tns_tile(s[], _h(args[0], "x"), _ints(args[1], "reps")))
    if op == _SOP_TNS_REPEAT_INTERLEAVE:
        # args (x, repeats, dim)
        return PythonObject(tns_repeat_interleave(s[], _h(args[0], "x"), _i(args[1], "repeats"), _i(args[2], "dim")))
    if op == _SOP_TNS_TRIL or op == _SOP_TNS_TRIU:
        # args (x, diagonal)
        return PythonObject(tns_tri(s[], _h(args[0], "x"), _i(args[1], "diagonal"), op == _SOP_TNS_TRIU))
    if op == _SOP_TNS_MASKED_FILL:
        # args (x, mask, value)
        return PythonObject(tns_masked_fill(s[], _h(args[0], "x"), _h(args[1], "mask"), _real(args[2], "value")))
    if op == _SOP_TNS_CLAMP:
        # args (x, min, max): tensor handles or None
        var lo = 0 if _nil(args[1]) else _h(args[1], "min")
        var hi = 0 if _nil(args[2]) else _h(args[2], "max")
        return PythonObject(tns_clamp(s[], _h(args[0], "x"), lo, hi))
    if op == _SOP_TNS_LOGICAL_XOR:
        return PythonObject(tns_logical_xor(s[], _h(args[0], "a"), _h(args[1], "b")))
    if op == _SOP_TNS_ONE_HOT:
        # args (codes, num_classes)
        return PythonObject(tns_one_hot(s[], _h(args[0], "codes"), _i(args[1], "num_classes")))
    if op == _SOP_TNS_MIN:
        # args (x, axis, keepdims): Session.max's
        return PythonObject(tns_min(s[], _h(args[0], "x"), _axes(args[1]), _keep(args[2])))
    if op == _SOP_TNS_ARGMIN:
        # args (x, axis, keepdims, int32): Session.argmax's
        return PythonObject(tns_argmin(s[], _h(args[0], "x"), _i(args[1], "axis"), _flag(args[2], "keepdims") == 1,
                                       _flag(args[3], "int32") == 1))
    if op == _SOP_TNS_VAR or op == _SOP_TNS_STD:
        # args (x, axis, correction, keepdims)
        return PythonObject(tns_var(s[], _h(args[0], "x"), _axes(args[1]), _i(args[2], "correction"), _keep(args[3]),
                                    op == _SOP_TNS_STD))
    if op == _SOP_TNS_SORT or op == _SOP_TNS_ARGSORT:
        # args (x, axis, descending)
        var r = tns_sort(s[], _h(args[0], "x"), _i(args[1], "axis"), _flag(args[2], "descending") == 1)
        if op == _SOP_TNS_ARGSORT:
            return PythonObject(r[1])
        return _pair(r[0], r[1])
    if op == _SOP_TNS_CUMPROD or op == _SOP_TNS_CUMMAX or op == _SOP_TNS_CUMMIN:
        # args (x, axis, reverse)
        var kind = TNS_CUMPROD if op == _SOP_TNS_CUMPROD else (TNS_CUMMAX if op == _SOP_TNS_CUMMAX else TNS_CUMMIN)
        return PythonObject(tns_cumulative(s[], _h(args[0], "x"), _i(args[1], "axis"), kind,
                                           _flag(args[2], "reverse") == 1))
    if op == _SOP_TNS_SCATTER or op == _SOP_TNS_SCATTER_REDUCE:
        # args (x, dim, index, src, reduce[, include_self])
        var plain = op == _SOP_TNS_SCATTER
        if not plain and _flag(args[5], "include_self") != 1:
            raise Error("ValueError: scatter_reduce: only include_self=True is supported")
        return PythonObject(tns_scatter(s[], _h(args[0], "x"), _i(args[1], "dim"), _h(args[2], "index"),
                                        _h(args[3], "src"), _scatter_reduce(args[4], plain)))
    if op == _SOP_TNS_NEG:
        return PythonObject(tns_neg(s[], _h(args[0], "x")))
    if op == _SOP_TNS_SQUARE:
        return PythonObject(tns_square(s[], _h(args[0], "x")))
    if op == _SOP_TNS_RSQRT:
        return PythonObject(tns_rsqrt(s[], _h(args[0], "x")))
    if op == _SOP_TNS_OUTER:
        return PythonObject(tns_outer(s[], _h(args[0], "a"), _h(args[1], "b")))
    if op == _SOP_TNS_ARANGE:
        # args (start, stop, step): stop None reads start as the stop, from 0
        if _nil(args[1]):
            return PythonObject(tns_arange(s[], 0.0, _real(args[0], "stop"), _real(args[2], "step")))
        return PythonObject(tns_arange(s[], _real(args[0], "start"), _real(args[1], "stop"), _real(args[2], "step")))
    if op == _SOP_TNS_EYE:
        # args (n, m): m None is n
        var n = _integer(args[0], "n", 1)
        return PythonObject(tns_eye(s[], n, n if _nil(args[1]) else _integer(args[1], "m", 1)))
    raise Error("unknown native session operation code " + String(op))
