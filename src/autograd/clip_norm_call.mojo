# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""clip_grad_norm_ BY A NORM OTHER THAN THE L2 (lane w1047, 2026-12-28), on the caller's executor: one body for both
columns. norm_type 2 keeps the optimizer table's clip (training/estimator.mojo), unchanged.

THE NORM is torch.nn.utils.clip_grad_norm_'s, the norm of the tensors' norms: p > 0 or p < 0 the p-th root of the sum of
|g|^p over every element, 1 the sum of |g|, infinity the largest |g|, minus infinity the smallest, 0 the count of tensors
that hold an element not zero (torch's 0-norm of their 0-norms). A tensor of no element adds nothing.

THE SCALE: min(1, max_norm / (norm + 1e-6)) times every gradient, in place, as the L2 clip's: a norm that is not finite is
refused before anything is written with error_if_nonfinite, else an infinite one scales by 0 and a NaN one by NaN.

COST: per tensor one or two elementwise launches and one fold, one wait for the tensors' words, the root on the host (one
number a tensor), then one launch a tensor in place where the coefficient is not 1, and one wait. No storage of a tensor's
size but the elementwise launches' own."""
from checks.numerics import ftz, identical_div, identical_pow
from sequence.exec_trait import Exec
from sequence.exec_device import DeviceExec, exec_free, exec_in, exec_land, exec_lent
from sequence.ops import FP, Args
from autograd.import_api import imp_unary
from autograd.import_ops import IMP_ABS, IMP_BOOL, IMP_POW_SCALAR
from autograd.ops import OP_AG_UNARY_FWD, SCALE
from autograd.rankn_fold import rankn_max
from autograd.tape import Tape, Tensor
from core.nan_canon import NAN_CANON_ON

comptime _ZERO = Float32(0)
comptime _ONE = Float32(1)


@always_inline
def _finite(v: Float32) -> Bool:
    return v - v == _ZERO


def _tensor_word[E: Exec](mut tape: Tape, mut ex: E, x: Tensor, p: Float32) raises -> Tensor:
    """One tensor's word: the sum of |x|^p, the largest |x| (p infinite), minus the smallest (p minus infinite) or the
    count of elements not zero (p 0)."""
    if p == _ZERO:
        return tape.sum(ex, imp_unary(tape, ex, x, IMP_BOOL))
    var size = imp_unary(tape, ex, x, IMP_ABS)
    if not _finite(p):
        var axes: List[Int] = [0, 1]
        return rankn_max(tape, ex, size if p > _ZERO else tape.scale(ex, size, Float32(-1)), axes)
    if p != _ONE:
        size = imp_unary(tape, ex, size, IMP_POW_SCALAR, p)
    return tape.sum(ex, size)


def clip_total_norm(parts: List[Float32], held: List[Bool], p: Float32) -> Float32:
    """The norm of every tensor from their words (`_tensor_word`), one number a tensor; a NaN word gives NaN."""
    var acc = _ZERO
    var any = False
    for j in range(len(parts)):  # small-loop(the gradient tensors: one number each)
        if not held[j]:
            continue
        var v = parts[j]
        if v != v:
            return v
        if p == _ZERO:
            acc += _ONE if v != _ZERO else _ZERO
        elif not _finite(p):
            if not any or v > acc:
                acc = v
        else:
            acc = ftz(acc + v)
        any = True
    if p == _ZERO or p == _ONE or not any:
        return acc
    if not _finite(p):
        return acc if p > _ZERO else _ZERO - acc
    return ftz(identical_pow(acc, identical_div(_ONE, p)))


def clip_norm_descriptor[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """The sequence table's SEQ_CLIP_NORM (sequence/sequence_ops_dispatch.mojo), the training functions' entry's call. addrs =
    the J gradients (f32: host addresses or hand-off words, scaled in place), then the answer (f32: norm, coefficient); ip =
    the J element counts; fp = [norm_type, max_norm, 1 to refuse a norm that is not finite]. Returns J."""
    var count = len(ip)
    if len(addrs) != count + 1 or len(fp) != 3:
        raise Error("clip_grad_norm_: requires an address a tensor and one, a count a tensor and 3 float parameters")
    var p = Float32(fp[0])
    var parts = List[Float32](length=count, fill=_ZERO)
    var held = List[Bool](length=count, fill=False)
    var words = List[FP](capacity=count)
    var tape = Tape()
    var at = Int(parts.unsafe_ptr())
    for j in range(count):  # driver-loop: over the gradient tensors
        held[j] = ip[j] > 0
        words.append(exec_in(ex, addrs[j], ip[j]) if held[j] else FP(unsafe_from_address=at))
        if held[j]:
            var word = _tensor_word(tape, ex, tape.variable(ex, words[j], 1, ip[j], False), p)
            ex.download_async(FP(unsafe_from_address=at + 4 * j), tape.value_of(ex, word), 1)
    ex.sync()
    var norm = clip_total_norm(parts, held, p)
    var coefficient = ftz(identical_div(Float32(fp[1]), ftz(norm + Float32(1e-6))))
    if coefficient > _ONE:
        coefficient = _ONE
    var refused = fp[2] != 0.0 and not _finite(norm)
    if not refused and coefficient != _ONE:
        for j in range(count):  # driver-loop: over the gradient tensors
            if held[j]:
                var a = Args()
                a.p0 = words[j]
                a.p1 = words[j]
                a.i0 = SCALE
                a.f0 = coefficient
                ex.launch[OP_AG_UNARY_FWD](a, ip[j])
                # (a host answer's NaN words are canonized by the caller, core/nan_canon.mojo; a lent one's here)
                comptime if E.IS_DEVICE and NAN_CANON_ON:
                    from core.device_nan_words import device_nan_words
                    if exec_lent[E](addrs[j]) and not _finite(norm):
                        device_nan_words(rebind[DeviceExec](ex).ctx, Int(words[j]), ip[j])
                exec_land(ex, addrs[j], words[j], ip[j])
        ex.sync()
    tape.release(ex)
    for j in range(count):  # driver-loop: over the gradient tensors
        if held[j]:
            exec_free(ex, addrs[j], words[j])
    _ = len(parts)  # read through `at`
    if refused:
        raise Error("RuntimeError: mojolearn.clip_grad_norm_: the total norm of the gradients is not finite, so they are not "
                    + "clipped; error_if_nonfinite=False scales them by it all the same")
    var answer = FP(unsafe_from_address=addrs[count])
    answer[unsafe_offset=0] = norm
    answer[unsafe_offset=1] = coefficient
    return count
