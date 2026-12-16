# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of one Conv2d / Conv1d forward or backward as one call (lane FW-CNN, wave 6).

bindings/xcnn_conv_native_door.mojo ran the explicit padding (`conv_run_pad_forward` / `conv_run_pad_m`), the
convolution (`conv_run_forward_m`, `conv_run_backward_m`, or the grouped runs of x_cnn/conv_groups_run.mojo) and the
padding's backward (`conv_run_pad_backward` / `conv_run_pad_m`) as separate typed calls, each in its own GIL window,
with Python field reads and buffer allocations between them. They are MOVED here unchanged: the same entries, the
same argument words and residency words, in the same order. The door admits every operand and allocates every
buffer first (UNPACK: the padded copy and the input gradient are allocated before the call, where the door
allocated them between the entries), then makes ONE call with the GIL released once, then writes the layer's fields
(PACK). Typed values and addresses only: no Python object, no Python import.

`explicit`: the layer pads explicitly (a padding mode other than zeros, or asymmetric pads): `x` is padded into `xp`
first with the pad words `pad` (the door's `_pad_params`); otherwise `xp` is `x` and `pad` is empty."""
from core.entry_table import EntryRef
from x_cnn.conv_run import (
    conv_run_pad_forward, conv_run_pad_backward, conv_run_pad_m, conv_run_forward_m, conv_run_backward_m,
    conv_run_map2_m,
)
from x_cnn.door_run import xcnn_run_upload
from x_cnn.conv_groups_run import (
    conv_groups_forward_host, conv_groups_backward_host, conv_groups_forward_dev, conv_groups_backward_dev,
)


# ---------------------------------------------------------------- host arrays

def conv_layer_forward_host_run(entry: EntryRef, x: Int, xp: Int, explicit: Bool, pad: List[Int], w: Int, b: Int,
                                y: Int, ps: List[Int], oshape: List[Int], groups: Int, cg: Int, og: Int, wrow: Int,
                                prm: List[Int], x_grouped: Bool) raises:
    """The host forward (`xcnn_conv2d_forward_fields`): the explicit pad of `x` into `xp`, then every group
    (`conv_groups_forward_host`) into the zeroed output `y`. `x_grouped`: `xp` is the door's group-major copy."""
    if explicit:
        conv_run_pad_forward(entry, x, xp, pad)
    conv_groups_forward_host(entry, xp, w, b, y, ps, oshape, groups, cg, og, wrow, prm, x_grouped)


def conv_layer_backward_host_run(entry: EntryRef, x: Int, xp: Int, explicit: Bool, pad: List[Int], w: Int, g: Int,
                                 dxp: Int, dw: Int, db: Int, dx: Int, ps: List[Int], gs: List[Int], groups: Int,
                                 cg: Int, og: Int, per: Int, prm: List[Int], x_grouped: Bool,
                                 g_grouped: Bool) raises:
    """The host backward (`_conv_backward_host`): the explicit pad of `x` into `xp`, every group
    (`conv_groups_backward_host`) into the zeroed `dxp`, `dw`, `db`, then the pad's backward of `dxp` into `dx`
    (the same pad words: the door built them twice from the same shape). `x_grouped` / `g_grouped`: `xp` / `g` is
    the door's group-major copy."""
    if explicit:
        conv_run_pad_forward(entry, x, xp, pad)
    conv_groups_backward_host(entry, xp, w, g, dxp, dw, db, ps, gs, groups, cg, og, per, prm, x_grouped, g_grouped)
    if explicit:
        conv_run_pad_backward(entry, dxp, dx, pad)


# ---------------------------------------------------------------- resident arrays (handle words; weights host or pinned)

def conv_layer_forward_dev_run(entry: EntryRef, x: Int, xp: Int, explicit: Bool, pad: List[Int], w: Int, b: Int,
                               y: Int, dev: Int, prm: List[Int]) raises:
    """`_conv_forward_t`, groups == 1: the resident explicit pad (`_pad_t`, residency 3), then the convolution with
    the door's residency word `dev` (15 pinned weights, 9 host weights)."""
    if explicit:
        conv_run_pad_m(entry, x, xp, 3, pad)
    conv_run_forward_m(entry, xp, w, b, y, dev, prm)


def conv_layer_groups_forward_dev_run(entry: EntryRef, x: Int, xp: Int, explicit: Bool, pad: List[Int], xgw: Int,
                                      ygw: Int, ow: Int, w: Int, b: Int, ps: List[Int], oshape: List[Int], inc: Int,
                                      outc: Int, groups: Int, og: Int, wrow: Int, prm: List[Int]) raises:
    """`_conv_forward_t`, groups > 1: the resident explicit pad, then every group (`conv_groups_forward_dev`)."""
    if explicit:
        conv_run_pad_m(entry, x, xp, 3, pad)
    conv_groups_forward_dev(entry, xp, xgw, ygw, ow, w, b, ps, oshape, inc, outc, groups, og, wrow, prm)


def conv_layer_backward_dev_run(entry: EntryRef, x: Int, xp: Int, explicit: Bool, pad: List[Int], w: Int, g: Int,
                                dxp: Int, dw: Int, db: Int, dev: Int, prm: List[Int], dx: Int,
                                pad_back: List[Int]) raises:
    """`_conv_backward_tensor`, groups == 1: the resident explicit pad of `x` into `xp` (pad words `pad`), the
    backward with the door's residency word `dev` (63 / 61 resident gradients, 15 / 13 host gradients; pinned or
    host weights), then the pad's backward of `dxp` into `dx` (`pad_back`, residency 3)."""
    if explicit:
        conv_run_pad_m(entry, x, xp, 3, pad)
    conv_run_backward_m(entry, xp, w, g, dxp, dw, db, dev, prm)
    if explicit:
        conv_run_pad_m(entry, dxp, dx, 3, pad_back)


# ---------------------------------------------------------------- BasicBlock's resident chain (its own steps)
# BasicBlock composes its child layers (accepted as composition, pyout-w6-L9 "# L9m"); the steps the BLOCK itself ran
# between them were separate typed calls in bindings/xcnn_conv_native_door.mojo: the block input's upload
# (`xcnn_dev_upload`) before conv1, the residual sum and the final ReLU, the incoming gradient's upload before the
# ReLU gradient. They are MOVED here (same operations, words and order), each joined to the step it fed.

def conv_layer_block_conv_run(entry: EntryRef, x_src: Int, x_count: Int, x: Int, w: Int, b: Int, y: Int,
                              dev: Int, prm: List[Int]) raises:
    """`BasicBlock._conv_dev`: a host block input (`x_src`; 0: `x` is resident already) uploaded into resident `x`,
    then the convolution with residency word `dev` (15 pinned weights, 9 host weights)."""
    if x_src != 0:
        xcnn_run_upload(entry, x, x_src, x_count)
    conv_run_forward_m(entry, x, w, b, y, dev, prm)


def conv_layer_sum_relu_run(entry: EntryRef, a: Int, identity: Int, s: Int, y: Int, y_dev: Int, count: Int) raises:
    """`BasicBlock._forward_chain`'s tail: the residual sum into resident `s` (map2 op 2, residency 7), then its ReLU
    into `y` (map2 op 0; residency 7 for a resident y, 3 for a host y)."""
    conv_run_map2_m(entry, a, identity, s, 7, 2, count)
    conv_run_map2_m(entry, s, s, y, y_dev, 0, count)


def conv_layer_block_relu_grad_run(entry: EntryRef, g_src: Int, g_count: Int, saved: Int, g: Int, dst: Int,
                                   count: Int) raises:
    """`BasicBlock` resident backward's head: a host gradient (`g_src`; 0: `g` is resident already) uploaded into
    resident `g`, then the final ReLU's gradient against the saved sum `saved` (map2 op 1, residency 7)."""
    if g_src != 0:
        xcnn_run_upload(entry, g, g_src, g_count)
    conv_run_map2_m(entry, saved, g, dst, 7, 1, count)


def conv_layer_groups_backward_dev_run(entry: EntryRef, x: Int, xp: Int, explicit: Bool, pad: List[Int], xgw: Int,
                                       gw: Int, ggw: Int, dxgw: Int, dxp: Int, w: Int, dw: Int, db: Int,
                                       ps: List[Int], gs: List[Int], inc: Int, outc: Int, groups: Int, og: Int,
                                       per: Int, prm: List[Int], dx: Int, pad_back: List[Int]) raises:
    """`_conv_backward_tensor`, groups > 1: the resident explicit pad, every group (`conv_groups_backward_dev`),
    then the pad's backward of `dxp` into `dx`."""
    if explicit:
        conv_run_pad_m(entry, x, xp, 3, pad)
    conv_groups_backward_dev(entry, xp, xgw, gw, ggw, dxgw, dxp, w, dw, db, ps, gs, inc, outc, groups, og, per, prm)
    if explicit:
        conv_run_pad_m(entry, dxp, dx, 3, pad_back)
