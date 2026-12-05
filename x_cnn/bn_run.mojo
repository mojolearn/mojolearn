# SPDX-License-Identifier: Apache-2.0
"""RUN half of BatchNorm2d / BatchNorm1d (`bindings/xcnn_bn_native.mojo` is
the UNPACK/PACK boundary; lane doorsplit-cnn-xseq, 2026-11-11).

Typed values only: the momentum factor and counter, the aux words, the shape
words of an activation, the channel checks in the layer's words, and the
host or `_m` batch-normalization entries with the residency flags the door
used. The boundary reads the layer's fields into `BnSettings`, owns every
buffer (addresses and handles arrive as words), releases the GIL around the
calls here, and writes the fields back.
"""
from core.entry_table import EntryRef
from core.xcnn_entry_table import (
    XC_BATCHNORM_FORWARD, XC_BATCHNORM_FORWARD_M, XC_BATCHNORM_BACKWARD, XC_BATCHNORM_BACKWARD_M, XC_RES_UPLOAD,
)
from x_cnn.door_run import xcnn_run_fixed2, XcnnF32P, xcnn_run_fill_f32, xcnn_run_copy_f32, xcnn_size


@fieldwise_init
struct BnSettings(Copyable, Movable):
    """The layer fields one forward reads (UNPACK)."""
    var features: Int
    var eps: Float64
    var training: Bool
    var track: Bool
    var tracked: Int            # num_batches_tracked_ before this forward
    var has_momentum: Bool
    var momentum: Float64


@fieldwise_init
struct BnPrep(Copyable, Movable):
    """`_prep`'s typed answer: batch statistics or running ones, the
    momentum factor, and the counter the boundary stores back."""
    var batch_stats: Bool
    var factor: Float64
    var tracked: Int
    var counted: Bool           # the counter moved (training with tracking)


def bn_run_prep(settings: BnSettings) -> BnPrep:
    """`_prep(n, c, hw, need_running)`'s scalar part: the batch counter moves
    here, the factor is momentum or 1 / tracked."""
    var batch_stats = settings.training or not settings.track
    var factor = 0.0
    var tracked = settings.tracked
    var counted = settings.training and settings.track
    if counted:
        tracked += 1
        factor = settings.momentum if settings.has_momentum else 1.0 / Float64(tracked)
    return BnPrep(batch_stats, factor, tracked, counted)


def bn_run_aux_head(aux: Int, eps: Float64, factor: Float64):
    """The first two aux words: eps and the momentum factor, as float32."""
    var words = XcnnF32P(unsafe_from_address=aux)
    words[0] = Float32(eps)
    words[1] = Float32(factor)


def bn_run_aux_count(c: Int) -> Int:
    """Words of the aux block: eps, factor, then seven per channel."""
    return 2 + 7 * c


def bn_run_untracked_running(running: Int, c: Int):
    """The running block of an untracked layer: zero means (the zeroed host
    block) and unit variances."""
    xcnn_run_fill_f32(running + 4 * c, c, 1.0)


def bn_run_check_channels(c: Int, features: Int) raises:
    if c != features:
        raise Error("mojolearn: input has " + String(c) + " channels, the layer " + String(features))


def bn_run_host_dims(shape: List[Int], features: Int) raises -> List[Int]:
    """`_nchw(x)`: (N, C, HW) of a host input, with the layer's refusals."""
    if len(shape) < 2:
        raise Error("IndexError: tuple index out of range")
    var n = shape[0]
    var c = shape[1]
    bn_run_check_channels(c, features)
    var hw = xcnn_size(shape) // max(n * c, 1) if n * c != 0 else 0
    if len(shape) == 2:
        hw = 1
    return [n, c, hw]


def bn_run_check_saved(shape: List[Int], c: Int) raises:
    """The backward's saved rank-three activation metadata."""
    if len(shape) != 3:
        raise Error("ValueError: batch normalization requires saved rank-three activation metadata")
    if shape[1] != c:
        raise Error("ValueError: batch normalization configuration changed since forward")


def bn_run_check_nonneg(dim: Int) raises:
    if dim < 0:
        raise Error("ValueError: batch normalization saved shape must be nonnegative")


def bn_run_forward(entry: EntryRef, x: Int, y: Int, running: Int, aux: Int, n: Int, c: Int, hw: Int,
                   batch_stats: Bool) raises:
    """The host batch-normalization forward entry."""
    var req_addrs: Array[Int, 4] = [x, y, running, aux]
    var req_words: Array[Int, 4] = [n, c, hw, 1 if batch_stats else 0]
    _ = xcnn_run_fixed2(entry, XC_BATCHNORM_FORWARD, req_addrs, req_words)


def bn_run_forward_m(entry: EntryRef, x: Int, y: Int, running: Int, aux: Int, dev: Int, n: Int, c: Int,
                     hw: Int, batch_stats: Bool, aux_src: Int) raises:
    """The mixed-residency forward entry; `dev` is the residency word (1 x
    resident, 2 y resident, 4 running resident, 8 aux resident). `aux_src`:
    a host aux block the entry copies into the resident aux before its
    launches (0: none; lane fb15-sync-counts)."""
    var req_addrs: Array[Int, 5] = [x, y, running, aux, aux_src]
    var req_words: Array[Int, 5] = [dev, n, c, hw, 1 if batch_stats else 0]
    _ = xcnn_run_fixed2(entry, XC_BATCHNORM_FORWARD_M, req_addrs, req_words)


# ---------------------------------------------------------------- one forward as one call (lane FW-CNN, wave 6)
# bindings/xcnn_bn_native_door.mojo built the aux block in the door (`_prep`: the eps / factor head, then gamma and
# beta copied in by `xcnn_put_f32`, then an untracked layer's unit variances), uploaded a host x and the running
# statistics through the layer's resident-array table (`xcnn_dev_upload`: each its own entry crossing and GIL
# window), then called the forward entry. The door now admits every operand and allocates every buffer (UNPACK),
# and these run the same writes, uploads and entry, in the same order, as one call.

@fieldwise_init
struct BnAuxFill(Copyable, Movable):
    """The aux block of one forward (UNPACK gives the admitted addresses): the zeroed host block at `aux`
    (`bn_run_aux_count(c)` words), eps and the momentum factor, the admitted gamma and beta words, and the zeroed
    running block of an untracked layer to fill with unit variances (`untracked`; 0: none)."""
    var aux: Int
    var eps: Float64
    var factor: Float64
    var weight: Int
    var bias: Int
    var untracked: Int
    var c: Int


def bn_run_aux_fill(fill: BnAuxFill):
    """`_prep`'s writes, in its order: the head, gamma at word 2 + 5c, beta at word 2 + 6c (the copies
    `xcnn_put_f32` made), then the untracked running block."""
    bn_run_aux_head(fill.aux, fill.eps, fill.factor)
    xcnn_run_copy_f32(fill.aux + 4 * (2 + 5 * fill.c), fill.weight, fill.c)
    xcnn_run_copy_f32(fill.aux + 4 * (2 + 6 * fill.c), fill.bias, fill.c)
    if fill.untracked != 0:
        bn_run_untracked_running(fill.untracked, fill.c)


def bn_run_upload(entry: EntryRef, h: Int, src: Int, count: Int) raises:
    """`_Dev.upload(name, a)`'s transfer (`xcnn_dev_upload`): `count` float32 words from host `src` into resident
    array `h` (the caller allocated `h` through the layer's table)."""
    var req_addrs: Array[Int, 2] = [h, src]
    var req_words: Array[Int, 1] = [count]
    _ = xcnn_run_fixed2(entry, XC_RES_UPLOAD, req_addrs, req_words)


def bn_run_forward_host_filled(entry: EntryRef, fill: BnAuxFill, x: Int, y: Int, running: Int, n: Int, c: Int,
                               hw: Int, batch_stats: Bool) raises:
    """The host forward: the aux block filled, then `bn_run_forward`."""
    bn_run_aux_fill(fill)
    bn_run_forward(entry, x, y, running, fill.aux, n, c, hw, batch_stats)


def bn_run_forward_m_filled(entry: EntryRef, fill: BnAuxFill, x_src: Int, x_count: Int, x: Int, y: Int,
                            running_src: Int, running_count: Int, running: Int, aux: Int, dev: Int, n: Int, c: Int,
                            hw: Int, batch_stats: Bool, aux_src: Int) raises:
    """The mixed-residency forward: the aux block filled, a host x uploaded into resident `x` (`x_src` 0: x is
    resident already), the running block uploaded into resident `running` (`running_src` 0: none), then
    `bn_run_forward_m` with the door's residency word `dev` and aux words (`aux`, `aux_src`)."""
    bn_run_aux_fill(fill)
    if x_src != 0:
        bn_run_upload(entry, x, x_src, x_count)
    if running_src != 0:
        bn_run_upload(entry, running, running_src, running_count)
    bn_run_forward_m(entry, x, y, running, aux, dev, n, c, hw, batch_stats, aux_src)


def bn_run_backward(entry: EntryRef, x: Int, g: Int, dx: Int, aux: Int, flags: Int, mixed_call: Bool,
                    shape: List[Int], c: Int, stats: Int) raises:
    """The backward entry: `_m` with residency `flags` when any operand is
    resident (`mixed_call`), the host entry otherwise."""
    if mixed_call:
        var req_addrs: Array[Int, 4] = [x, g, dx, aux]
        var req_words: Array[Int, 5] = [flags, shape[0], c, shape[2], stats]
        _ = xcnn_run_fixed2(entry, XC_BATCHNORM_BACKWARD_M, req_addrs, req_words)
    else:
        var req_addrs: Array[Int, 4] = [x, g, dx, aux]
        var req_words: Array[Int, 4] = [shape[0], c, shape[2], stats]
        _ = xcnn_run_fixed2(entry, XC_BATCHNORM_BACKWARD, req_addrs, req_words)


def bn_run_backward_routed(entry: EntryRef, x: Int, g: Int, dx: Int, aux: Int, resident_aux: Bool, dev_x: Bool,
                           dev_g: Bool, dev_dx: Bool, shape: List[Int], c: Int, stats: Int) raises:
    """The backward's residency words and entry, as the door chose them (lane FW-CNN, wave 6: the words were built
    in the door): `resident_aux` (the G3 resident aux, x resident) is residency 8 | x | g | dx on the `_m` entry;
    otherwise the operands' residency, the `_m` entry when any operand is resident."""
    if resident_aux:
        bn_run_backward(entry, x, g, dx, aux, 8 | bn_run_flags(True, dev_g, dev_dx), True, shape, c, stats)
    else:
        bn_run_backward(entry, x, g, dx, aux, bn_run_flags(dev_x, dev_g, dev_dx), dev_x or dev_g or dev_dx, shape, c,
                        stats)


def bn_run_flags(dev_x: Bool, dev_g: Bool, dev_dx: Bool) -> Int:
    return (1 if dev_x else 0) | (2 if dev_g else 0) | (4 if dev_dx else 0)


def bn_run_dx_shape_check(given: Int, saved: Int) raises:
    if given != saved:
        raise Error("ValueError: batch normalization gradient must match the saved activation size")
