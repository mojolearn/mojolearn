# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The rest of PyTorch's parameter-free activation layers as layers of a Sequential description (lane
post090-neural-1, 2026-12-01): layer codes 83 .. 94. docs/plans/NEURAL_BLOCKS_VS_PYTORCH_2026-12-01.md lists them
as absent before this lane.

Each layer is a declaration over EXISTING tape ops. The elementwise ones are the import family's unary op
(autograd/import_api.mojo imp_unary: one launch forward, one backward) with the kinds 23 .. 31 this lane added to
autograd/import_ops.mojo, whose element bodies are autograd/nn_extra_bodies.mojo's (one each, called by the host
column and every device kernel). autograd/model_blocks.mojo dispatches these codes here after every older code.

  code  layer                               tape op                                  launches forward / backward
  83    relu6                               imp_unary IMP_HARDTANH (0, 6)            1 / 1
  84    hardtanh (a0 1 = given; f min_val,  imp_unary IMP_HARDTANH                   1 / 1
        a1 max_val's float32 bits)
  85    selu                                imp_unary IMP_SELU                       1 / 1
  86    celu (a0 1 = given; f alpha)        imp_unary IMP_CELU                       1 / 1
  87    softsign                            imp_unary IMP_SOFTSIGN                   1 / 1
  88    tanhshrink                          imp_unary IMP_TANHSHRINK                 1 / 1
  89    logsigmoid                          imp_unary IMP_LOGSIGMOID                 1 / 1
  90    hardshrink (a0 1 = given; f lambd)  imp_unary IMP_HARDSHRINK                 1 / 1
  91    softshrink (a0 1 = given; f lambd)  imp_unary IMP_SOFTSHRINK                 1 / 1
  92    threshold (f threshold, a1 value's  imp_unary IMP_THRESHOLD                  1 / 1
        float32 bits)
  93    softmin (a0 dim, PyTorch's)         tape.scale by -1, then Tape.softmax      the two ops' own
                                            along the axis (rn_softmax_along)
  94    glu (a0 dim, PyTorch's)             two rankn_narrow views (the halves),     the ops' own
                                            tape.sigmoid, tape.multiply

A layer with defaults (hardtanh, celu, hardshrink, softshrink) carries a0 = 1 when its arguments were given; a
bare `add("celu")` leaves every word zero and takes PyTorch's defaults here (min_val -1, max_val 1; alpha 1;
lambd 0.5), so a default is never the zero word. softmin and glu default to the last axis the same way (a0 = 0
with a1 = 0: dim -1; a1 = 1 marks a given dim).

No layer of the family has parameters, so model_blocks' four parameter tables (sizes, names, init bounds, tensor
dims) return their empty lists for these codes without a call here. Nothing is looked up, allocated or launched per element; the options are read from the description
when the layer is recorded.
"""
from std.math import isfinite
from std.memory import bitcast
from sequence.exec_trait import Exec
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape, rn_softmax_along
from autograd.rankn_layout import rankn_narrow
from autograd.import_api import imp_unary
from autograd.import_ops import (
    IMP_HARDTANH, IMP_SELU, IMP_CELU, IMP_SOFTSIGN, IMP_TANHSHRINK, IMP_LOGSIGMOID, IMP_HARDSHRINK,
    IMP_SOFTSHRINK, IMP_THRESHOLD,
)
from autograd.nn_log_softmax import log_softmax_axis

comptime LAYER_RELU6 = 83
comptime LAYER_HARDTANH = 84
comptime LAYER_SELU = 85
comptime LAYER_CELU = 86
comptime LAYER_SOFTSIGN = 87
comptime LAYER_TANHSHRINK = 88
comptime LAYER_LOGSIGMOID = 89
comptime LAYER_HARDSHRINK = 90
comptime LAYER_SOFTSHRINK = 91
comptime LAYER_THRESHOLD = 92
comptime LAYER_SOFTMIN = 93
comptime LAYER_GLU = 94
comptime NN_EXTRA_FIRST = 83
comptime NN_EXTRA_LAST = 94


def is_nn_extra(code: Int) -> Bool:
    return code >= NN_EXTRA_FIRST and code <= NN_EXTRA_LAST


def nn_extra_word(a1: Int) -> Float32:
    """A float argument carried in an integer word of the description: the float32's bits."""
    return bitcast[DType.float32](Int32(a1))


def nn_extra_low(code: Int, a0: Int, f: Float32) -> Float32:
    """The first float of a layer: hardtanh's min_val, celu's alpha, the shrinks' lambd, threshold's threshold;
    PyTorch's default when the layer was added without arguments (a0 == 0)."""
    if code == LAYER_RELU6:
        return Float32(0)
    if a0 == 0:
        if code == LAYER_HARDTANH:
            return Float32(-1)
        if code == LAYER_CELU:
            return Float32(1)
        if code == LAYER_HARDSHRINK or code == LAYER_SOFTSHRINK:
            return Float32(0.5)
    return f


def nn_extra_high(code: Int, a0: Int, a1: Int) -> Float32:
    """The second float: hardtanh's max_val, threshold's value."""
    if code == LAYER_RELU6:
        return Float32(6)
    if code == LAYER_HARDTANH and a0 == 0:
        return Float32(1)
    return nn_extra_word(a1)


def nn_extra_dim(a0: Int, a1: Int) -> Int:
    """softmin's and glu's dim: -1 (the last axis) unless one was given (a1 == 1)."""
    if a1 == 1:
        return a0
    return -1


def _axis(code: Int, a0: Int, a1: Int, cur: ShapeN, name: String, what: String) raises -> Int:
    var dim = nn_extra_dim(a0, a1)
    var axis = log_softmax_axis(dim, cur)
    if axis < 0:
        if dim == 0:
            raise Error(name + " (" + what + "): dim 0 is the batch axis; give an axis of the sample (1 to "
                        + String(cur.ndim) + ", or -1 for the last)")
        raise Error(name + " (" + what + "): dim " + String(dim) + " is not an axis of the (batch,) + "
                    + String(cur.ndim) + "-axis input")
    return axis


def nn_extra_shape(code: Int, a0: Int, a1: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate a layer on its per-sample input shape and return its output shape (the input's, but for glu,
    which halves its axis)."""
    if code == LAYER_HARDTANH:
        var low = nn_extra_low(code, a0, f)
        var high = nn_extra_high(code, a0, a1)
        if not isfinite(low) or not isfinite(high) or not (high > low):
            raise Error(name + " (Hardtanh): max_val must be greater than min_val, both finite")
    elif code == LAYER_CELU:
        var alpha = nn_extra_low(code, a0, f)
        if not isfinite(alpha) or alpha == Float32(0):
            raise Error(name + " (CELU): alpha must be a finite number other than 0")
    elif code == LAYER_HARDSHRINK:
        if not isfinite(nn_extra_low(code, a0, f)):
            raise Error(name + " (Hardshrink): lambd must be a finite number")
    elif code == LAYER_SOFTSHRINK:
        var lambd = nn_extra_low(code, a0, f)
        if not isfinite(lambd) or lambd < Float32(0):
            raise Error(name + " (Softshrink): lambd must be a finite number, 0 or greater")
    elif code == LAYER_THRESHOLD:
        if a0 != 1:
            raise Error(name + " (Threshold): threshold and value are required")
        if not isfinite(f) or not isfinite(nn_extra_word(a1)):
            raise Error(name + " (Threshold): threshold and value must be finite numbers")
    elif code == LAYER_SOFTMIN:
        var axis = _axis(code, a0, a1, cur, name, "Softmin")
        if cur.d[axis] < 1:
            raise Error(name + " (Softmin): the axis is empty")
    elif code == LAYER_GLU:
        var axis = _axis(code, a0, a1, cur, name, "GLU")
        var size = cur.d[axis]
        if size < 2 or size % 2 != 0:
            raise Error(name + " (GLU): the axis must have an even length, got " + String(size))
        var dims = List[Int]()
        for k in range(cur.ndim):  # small-loop(ndim: the sample rank, at most 7): shape metadata, no data
            dims.append(size // 2 if k == axis else cur.d[k])
        return rn_shape(dims, name + " (GLU)")
    elif (code == LAYER_RELU6 or code == LAYER_SELU or code == LAYER_SOFTSIGN or code == LAYER_TANHSHRINK
          or code == LAYER_LOGSIGMOID):
        return cur
    else:
        raise Error(name + ": unknown layer code " + String(code))
    return cur


def nn_extra_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, a0: Int, a1: Int, f: Float32, cur: ShapeN, h: Tensor,
) raises -> Tensor:
    """Record layer `code` on h ((B,) + cur)."""
    if code == LAYER_RELU6 or code == LAYER_HARDTANH:
        return imp_unary(tape, ex, h, IMP_HARDTANH, nn_extra_low(code, a0, f), nn_extra_high(code, a0, a1))
    if code == LAYER_SELU:
        return imp_unary(tape, ex, h, IMP_SELU)
    if code == LAYER_CELU:
        return imp_unary(tape, ex, h, IMP_CELU, nn_extra_low(code, a0, f))
    if code == LAYER_SOFTSIGN:
        return imp_unary(tape, ex, h, IMP_SOFTSIGN)
    if code == LAYER_TANHSHRINK:
        return imp_unary(tape, ex, h, IMP_TANHSHRINK)
    if code == LAYER_LOGSIGMOID:
        return imp_unary(tape, ex, h, IMP_LOGSIGMOID)
    if code == LAYER_HARDSHRINK:
        return imp_unary(tape, ex, h, IMP_HARDSHRINK, nn_extra_low(code, a0, f))
    if code == LAYER_SOFTSHRINK:
        return imp_unary(tape, ex, h, IMP_SOFTSHRINK, nn_extra_low(code, a0, f))
    if code == LAYER_THRESHOLD:
        return imp_unary(tape, ex, h, IMP_THRESHOLD, f, nn_extra_word(a1))
    if code == LAYER_SOFTMIN:
        var axis = log_softmax_axis(nn_extra_dim(a0, a1), cur) + 1
        var negated = tape.scale(ex, h, Float32(-1))
        return rn_softmax_along(tape, ex, negated, axis, False)
    if code == LAYER_GLU:
        var sample_axis = log_softmax_axis(nn_extra_dim(a0, a1), cur)
        var half = cur.d[sample_axis] // 2
        var left = rankn_narrow(tape, ex, h, sample_axis + 1, 0, half)
        var right = rankn_narrow(tape, ex, h, sample_axis + 1, half, half)
        var gate = tape.sigmoid(ex, right)
        return tape.multiply(ex, left, gate)
    raise Error("model: unknown activation code " + String(code))
