# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FourCastNet's AFNO2D block as a Sequential layer (lane fft-3, 2026-11-29): layer code 82.

  code  layer   arguments (a0 .. a5; f the scalar)                                              tape op
  82    afno2d  hidden_size, num_blocks, hidden_size_factor, hard_thresholding_fraction's       afno2d_forward
                float32 bits, 0, 0; f = sparsity_threshold

The input is a (height, width, hidden_size) sample, FourCastNet's (B, H, W, C) layout (a (C, H, W) image reaches
it through `permute`). The block is autograd/spectral_afno.mojo `afno2d_forward`, the session op `afno2d` of lane
fft-2 (rfft2 ortho, the block-diagonal complex MLP at the kept modes, softshrink, irfft2, the residual): its
backward is the tape's (the transforms' adjoints and the MLP node's rule, tag 206, through ImportRules), so a model
with this layer trains with no rule of its own. Its transforms read the tables the executor keeps for its life
(autograd/spectral_api.mojo `_kept_table`), so a training step uploads none.

Parameters, FourCastNet's names and shapes (block_size = hidden_size // num_blocks, hidden = block_size x
hidden_size_factor; plane 0 the real parts, plane 1 the imaginary): w1 (2, num_blocks, block_size, hidden), b1
(2, num_blocks, hidden), w2 (2, num_blocks, hidden, block_size), b2 (2, num_blocks, block_size). FourCastNet draws
each as 0.02 x a standard normal; the seeded init here is uniform (every Sequential init is), in +-0.02 sqrt(3),
the same standard deviation 0.02. autograd/model_blocks.mojo answers code 82 through the functions here (its
`# fft-3` groups, tested after every older code). Host work here is shape metadata, once per recorded node.
"""
from std.math import isfinite
from std.memory import bitcast
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape
from autograd.spectral_afno import afno2d_forward
from sequence.exec_trait import Exec
from sequence.ops import FP

comptime LAYER_AFNO2D = 82
comptime _ARGS = 6
#: 0.02 sqrt(3): the bound of a uniform draw whose standard deviation is FourCastNet's 0.02
comptime AFNO_INIT_BOUND = Float32(0.034641016)


def is_nn_afno(code: Int) -> Bool:
    return code == LAYER_AFNO2D


def _x(xargs: List[Int], i: Int, k: Int) -> Int:
    return xargs[_ARGS * i + k]


def afno_fraction(xargs: List[Int], i: Int) -> Float32:
    """hard_thresholding_fraction: a3 holds the float32's bits."""
    return bitcast[DType.float32](Int32(_x(xargs, i, 3)))


def _block(xargs: List[Int], i: Int) -> Int:
    return _x(xargs, i, 0) // _x(xargs, i, 1)


def _hidden(xargs: List[Int], i: Int) -> Int:
    return _block(xargs, i) * _x(xargs, i, 2)


# ---------------------------------------------------------------- description
def nn_afno_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i on its per-sample input shape `cur` (H, W, C); the output has the same shape."""
    if code != LAYER_AFNO2D:
        raise Error(name + ": unknown AFNO layer code " + String(code))
    var what = name + " (AFNO2D)"
    if cur.ndim != 3:
        raise Error(what + ": the input must be (height, width, hidden_size), FourCastNet's layout; permute a "
                    + "(channels, height, width) image first")
    var hidden_size = _x(xargs, i, 0)
    var num_blocks = _x(xargs, i, 1)
    if hidden_size < 1 or num_blocks < 1 or _x(xargs, i, 2) < 1:
        raise Error(what + ": hidden_size, num_blocks and hidden_size_factor must be positive")
    if hidden_size % num_blocks != 0:
        raise Error(what + ": hidden_size " + String(hidden_size) + " should be divisible by num_blocks "
                    + String(num_blocks))
    if cur.d[2] != hidden_size:
        raise Error(what + ": hidden_size=" + String(hidden_size) + " but its input has " + String(cur.d[2])
                    + " channels (the last axis)")
    if not (f >= Float32(0)) or not isfinite(f):
        raise Error(what + ": sparsity_threshold must be non-negative")
    var frac = afno_fraction(xargs, i)
    if not (frac >= Float32(0) and frac <= Float32(1)):
        raise Error(what + ": hard_thresholding_fraction must be between 0 and 1")
    if _x(xargs, i, 4) != 0 or _x(xargs, i, 5) != 0:
        raise Error(what + ": malformed layer words")
    return cur


def nn_afno_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """The element counts of the layer's tensors: w1, b1, w2, b2."""
    var out = List[Int]()
    if code == LAYER_AFNO2D:
        var nb = _x(xargs, i, 1)
        var bs = _block(xargs, i)
        var hd = _hidden(xargs, i)
        out.append(2 * nb * bs * hd)
        out.append(2 * nb * hd)
        out.append(2 * nb * hd * bs)
        out.append(2 * nb * bs)
    return out^


def nn_afno_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """FourCastNet's names of nn_afno_sizes' tensors."""
    var out = List[String]()
    if code == LAYER_AFNO2D:
        out.append(".w1")
        out.append(".b1")
        out.append(".w2")
        out.append(".b2")
    return out^


def nn_afno_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """Every tensor uniform in +-AFNO_INIT_BOUND (FourCastNet's standard deviation 0.02; module note)."""
    var out = List[Float32]()
    if code == LAYER_AFNO2D:
        out.append(AFNO_INIT_BOUND)
        out.append(AFNO_INIT_BOUND)
        out.append(AFNO_INIT_BOUND)
        out.append(AFNO_INIT_BOUND)
    return out^


def nn_afno_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int) -> List[Int]:
    """The shape of tensor `slot`, the same in FourCastNet's (PyTorch's) layout and params_' own."""
    var out = List[Int]()
    if code == LAYER_AFNO2D:
        var nb = _x(xargs, i, 1)
        var bs = _block(xargs, i)
        var hd = _hidden(xargs, i)
        out.append(2)
        out.append(nb)
        if slot == 0:
            out.append(bs)
            out.append(hd)
        elif slot == 1:
            out.append(hd)
        elif slot == 2:
            out.append(hd)
            out.append(bs)
        else:
            out.append(bs)
    return out^


# ---------------------------------------------------------------- forward
def _param[E: Exec](mut tape: Tape, mut ex: E, P: FP, Gr: FP, off: Int, dims: List[Int], train: Bool) raises -> Tensor:
    """The parameter tensor of `dims` at offset `off` of the flat vector (a gradient slot when training)."""
    var count = 1
    for k in range(len(dims)):  # small-loop(the tensor's rank, at most 4)
        count *= dims[k]
    var flat: Tensor
    if train:
        flat = tape.variable_into(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), 1, count)
    else:
        flat = tape.variable(ex, P.unsafe_offset(off), 1, count, False)
    return tape.view_nd(ex, flat, rn_shape(dims, "model"))


def nn_afno_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN,
    P: FP, Gr: FP, off: Int, h: Tensor, train: Bool,
) raises -> Tensor:
    """Record AFNO2D layer i on the tape from h ((B,) + cur, cur = (H, W, C)); the output has h's sample shape."""
    if code != LAYER_AFNO2D:
        raise Error("model: unknown AFNO layer code " + String(code))
    var B = tape.rows(h) * tape.cols(h) // cur.count()
    var x = tape.view_nd(ex, h, rn_shape([B, cur.d[0], cur.d[1], cur.d[2]], "model"))
    var nb = _x(xargs, i, 1)
    var bs = _block(xargs, i)
    var hd = _hidden(xargs, i)
    var n1 = 2 * nb * bs * hd
    var n2 = 2 * nb * hd
    var n3 = 2 * nb * hd * bs
    var w1 = _param(tape, ex, P, Gr, off, [2, nb, bs, hd], train)
    var b1 = _param(tape, ex, P, Gr, off + n1, [2, nb, hd], train)
    var w2 = _param(tape, ex, P, Gr, off + n1 + n2, [2, nb, hd, bs], train)
    var b2 = _param(tape, ex, P, Gr, off + n1 + n2 + n3, [2, nb, bs], train)
    return afno2d_forward(tape, ex, x, w1, b1, w2, b2, nb, f, afno_fraction(xargs, i))
