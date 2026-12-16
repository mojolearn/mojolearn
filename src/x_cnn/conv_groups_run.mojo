# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a grouped Conv2d / Conv1d over whole buffers (lane typed-core-L9, wave 6): the per-group loops that
bindings/xcnn_conv_native_door.mojo ran between its typed entry calls, with a fresh Python Array per group for each
channel group, weight slice, bias slice and gradient piece. MOVED here with the same entry calls in the same order
(x_cnn/conv_run.mojo: the channel take / put copies, `conv_run_forward`, `conv_run_backward`, the `_m` channel
copies and convolutions). Typed values and addresses only: no Python object, no Python import.

What changed in the plumbing, never in a value:
  * a group's weight rows and bias words are read in place (an offset into the caller's contiguous float32 weight
    and bias), where the door copied them into a new Array first (`_host_rows`, `xcnn_slice_f32`);
  * a group's weight and bias gradients are written in place into their rows of the caller's fresh, zeroed dw / db,
    where the door wrote a fresh zeroed piece and copied it in (the regions are disjoint, so the words are equal);
  * the host group scratch (the input channels, the output or input-gradient channels) is one buffer reused per
    group and zeroed before each group, as the door's fresh zeroed Array was.
The caller releases the GIL around each call (one release for the whole grouped call, where the door released it
around each entry). Groups are model structure: the kernels own their parallel form."""
from std.memory import unsafe_memset_zero
from core.entry_table import EntryRef
from x_cnn.conv_run import (
    conv_run_take_channels, conv_run_put_channels, conv_run_forward, conv_run_backward, conv_run_forward_m,
    conv_run_backward_m, conv_run_chan_copy_m,
)

comptime _F32_BYTES = 4


def conv_groups_take_all(dst: Int, src: Int, shape: List[Int], groups: Int, count: Int):
    """Every channel group of the NCHW buffer at `src` (shape `shape`, `count` channels per group) into `dst`,
    group-major: group g's contiguous (N, count, H, W) block at word g * N * count * H * W. The copies the door made
    one group at a time at f2ed0dbf1e (`_channels`), now made once per call by the door with the GIL held
    (audit round 1 R1-NN: the held whole copy plus the run's own per-group take copied a grouped input twice)."""
    var block = shape[0] * count * shape[2] * shape[3]
    for g in range(groups):  # driver-loop: over convolution groups
        conv_run_take_channels(dst + _F32_BYTES * g * block, src, shape, g * count, count)


def conv_groups_forward_host(entry: EntryRef, xp: Int, w: Int, b: Int, y: Int, ps: List[Int], oshape: List[Int],
                             groups: Int, cg: Int, og: Int, wrow: Int, prm: List[Int], x_grouped: Bool) raises:
    """Host forward of every group: x (padded, shape `ps`) at `xp`, the (out, cg, kh, kw) weight at `w` (`wrow`
    words per output channel), the bias at `b`, the zeroed output (shape `oshape`) at `y`. `x_grouped`: `xp` is
    already group-major (`conv_groups_take_all`, made by the door with the GIL held): group g is read in place."""
    if groups == 1:
        conv_run_forward(entry, xp, w, b, y, prm)
        return
    var block = ps[0] * cg * ps[2] * ps[3]
    var xg = List[Float32](length=0 if x_grouped else block, fill=Float32(0.0))
    var yg = List[Float32](length=ps[0] * og * oshape[2] * oshape[3], fill=Float32(0.0))
    var xga = Int(xg.unsafe_ptr())
    var yga = Int(yg.unsafe_ptr())
    for g in range(groups):  # driver-loop: over convolution groups
        var xgroup = xga
        if x_grouped:
            xgroup = xp + _F32_BYTES * g * block
        else:
            conv_run_take_channels(xga, xp, ps, g * cg, cg)
        if g > 0:
            unsafe_memset_zero(yg.unsafe_ptr(), len(yg))
        conv_run_forward(entry, xgroup, w + _F32_BYTES * g * og * wrow, b + _F32_BYTES * g * og, yga, prm)
        conv_run_put_channels(y, yga, oshape, g * og, og)
    _ = len(xg)
    _ = len(yg)


def conv_groups_backward_host(entry: EntryRef, xp: Int, w: Int, grad: Int, dxp: Int, dw: Int, db: Int,
                              ps: List[Int], gs: List[Int], groups: Int, cg: Int, og: Int, per: Int,
                              prm: List[Int], x_grouped: Bool, g_grouped: Bool) raises:
    """Host backward of every group: x (padded, shape `ps`) at `xp`, the weight at `w` (`per` words per group), the
    output gradient (shape `gs`) at `grad`; into the zeroed padded input gradient at `dxp` and the zeroed weight and
    bias gradients at `dw` / `db`. `x_grouped` / `g_grouped`: `xp` / `grad` is already group-major
    (`conv_groups_take_all`, made by the door with the GIL held): group g is read in place."""
    if groups == 1:
        conv_run_backward(entry, xp, w, grad, dxp, dw, db, prm)
        return
    var xblock = ps[0] * cg * ps[2] * ps[3]
    var gblock = gs[0] * og * gs[2] * gs[3]
    var xg = List[Float32](length=0 if x_grouped else xblock, fill=Float32(0.0))
    var gg = List[Float32](length=0 if g_grouped else gblock, fill=Float32(0.0))
    var dxg = List[Float32](length=xblock, fill=Float32(0.0))
    var xga = Int(xg.unsafe_ptr())
    var gga = Int(gg.unsafe_ptr())
    var dxga = Int(dxg.unsafe_ptr())
    for g in range(groups):  # driver-loop: one numerical engine call per convolution group
        var xgroup = xga
        var ggroup = gga
        if x_grouped:
            xgroup = xp + _F32_BYTES * g * xblock
        else:
            conv_run_take_channels(xga, xp, ps, g * cg, cg)
        if g_grouped:
            ggroup = grad + _F32_BYTES * g * gblock
        else:
            conv_run_take_channels(gga, grad, gs, g * og, og)
        if g > 0:
            unsafe_memset_zero(dxg.unsafe_ptr(), len(dxg))
        conv_run_backward(entry, xgroup, w + _F32_BYTES * g * per, ggroup, dxga, dw + _F32_BYTES * g * per,
                          db + _F32_BYTES * g * og, prm)
        conv_run_put_channels(dxp, dxga, ps, g * cg, cg)
    _ = len(xg)
    _ = len(gg)
    _ = len(dxg)


def conv_groups_forward_dev(entry: EntryRef, xw: Int, xgw: Int, ygw: Int, ow: Int, w: Int, b: Int, ps: List[Int],
                            oshape: List[Int], inc: Int, outc: Int, groups: Int, og: Int, wrow: Int,
                            prm: List[Int]) raises:
    """Resident forward of a grouped conv: each group's channels copied on the device (handle words `xw` -> `xgw`),
    convolved with that group's host weight rows and bias (residency word 9) into `ygw`, placed into `ow`."""
    for g in range(groups):  # driver-loop: over convolution groups
        conv_run_chan_copy_m(entry, xw, xgw, ps, inc, groups, g, 0)
        conv_run_forward_m(entry, xgw, w + _F32_BYTES * g * og * wrow, b + _F32_BYTES * g * og, ygw, 9, prm)
        conv_run_chan_copy_m(entry, ygw, ow, oshape, outc, groups, g, 1)


def conv_groups_backward_dev(entry: EntryRef, xw: Int, xgw: Int, gw: Int, ggw: Int, dxgw: Int, dxw: Int, w: Int,
                             dw: Int, db: Int, ps: List[Int], gs: List[Int], inc: Int, outc: Int, groups: Int,
                             og: Int, per: Int, prm: List[Int]) raises:
    """Resident backward of a grouped conv: each group's input and gradient channels copied on the device, the
    group's backward with its host weight rows (residency word 13) writing its rows of the host dw / db, and its
    input gradient placed into `dxw`."""
    for g in range(groups):  # driver-loop: one launch sequence per convolution group
        conv_run_chan_copy_m(entry, xw, xgw, ps, inc, groups, g, 0)
        conv_run_chan_copy_m(entry, gw, ggw, gs, outc, groups, g, 0)
        conv_run_backward_m(entry, xgw, w + _F32_BYTES * g * per, ggw, dxgw, dw + _F32_BYTES * g * per,
                            db + _F32_BYTES * g * og, 13, prm)
        conv_run_chan_copy_m(entry, dxgw, dxw, ps, inc, groups, g, 1)
