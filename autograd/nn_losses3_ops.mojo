# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE ELEMENT BODY OF `Sequential.compile(ignore_index=...)`'S LABEL REMAP (lane p090n-loss2, 2026-12-01).
#
# A cross_entropy or nll fit sorts its labels into classes (core/label_encode.mojo, `np.unique`). When one of the
# labels equals ignore_index (PyTorch's default -100), that label is no class: its rows train nothing. The fit
# drops its class once (autograd/nn_losses3.mojo nn_ignore_class_drop): the class codes are remapped in ONE launch
# over the N codes, here, before any batch: the ignored class k becomes -1 (OP_ONE_HOT then writes a zero row for
# it), every class above k moves down one. One `@always_inline` body, shared by HostExec and DeviceExec through
# sequence/dispatch.mojo, so the host column and every GPU write the same words. Codes OP_NNL3_FIRST..OP_NNL3_LAST
# (7700..7709). Nothing here is reached by a fit whose labels hold no ignore_index.
#
# The codes are int32 bit patterns in float32 words (op_one_hot's form): read and written raw, never through
# sequence/ops.mojo ld / st, whose flush-to-zero would erase the small codes (they are subnormal as floats).
from std.memory import bitcast
from sequence.ops import Args

comptime OP_NNL3_IGNORE_REMAP = 7700
comptime OP_NNL3_FIRST = 7700
comptime OP_NNL3_LAST = 7709


@always_inline
def nnl3_remap_code(code: Int, ignored: Int) -> Int:
    """One class code after the ignored class `ignored` is dropped: -1 for that class, one less above it, the
    same below it."""
    if code == ignored:
        return -1
    if code > ignored:
        return code - 1
    return code


@always_inline
def op_nnl3_ignore_remap(t: Int, a: Args):
    """p0 the N class codes (int32 bits in float32 words), remapped in place; i0 the ignored class."""
    var code = Int(bitcast[DType.int32](a.p0.unsafe_load(t)))
    a.p0.unsafe_store(t, bitcast[DType.float32](Int32(nnl3_remap_code(code, a.i0))))


@always_inline
def apply_nn_losses3[OP: Int](t: Int, a: Args):
    comptime if OP == OP_NNL3_IGNORE_REMAP:
        op_nnl3_ignore_remap(t, a)
