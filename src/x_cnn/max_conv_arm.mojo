# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""EXPERIMENT MOJOLEARN_CNN_FAST_MAX_CONV (lane max-kernels-ab, 2026-12-08; Andrew: "in fast mode we just use MAX's
tuned matmul or convolution"): the Conv2d forward of a `fast` build on NVIDIA runs MAX's own convolution,
`nn.conv.conv.conv_gpu`, in place of our im2col + GEMM / direct / implicit kernels. DEFAULT ON in `fast` on NVIDIA
(Andrew, 2026-12-08; `-D MOJOLEARN_CNN_FAST_MAX_CONV_OFF` restores ours); end-to-end measurement owed after the fact
(docs/apple-fast/EXPERIMENTS.md row). Never compiled under the contract (the constant is False in an identical build).

THE CALL (MAX 26.7, the pinned `max`; its reference page api/mojo/nn/conv/conv/conv_gpu, docs label "MAX v26.7"):

    conv_gpu[input_type, filter_type, output_type, filter_is_fcrs=True](
        input  NHWC, filter FCRS, output NHWC, stride (SH, SW), dilation (DH, DW), padding (PH, PH, PW, PW),
        num_groups = 1, ctx)

conv_gpu picks its backend by device and shape (SM100 structured conv, im2col + matmul, cuDNN on NVIDIA, MIOpen on
AMD, a naive reference). Our layouts against MAX's:
  - the filter is OC x C x KH x KW row-major (`im2col_val`'s column order c, kh, kw): FCRS, passed by view;
  - the output: MAX writes NHWC, which is exactly our GEMM rows `y2[(n, oh, ow), oc]`; the caller's existing
    `_conv_out` (bias, NHWC -> NCHW, tiled) runs on it unchanged, as after our GEMM;
  - the input is NCHW and MAX takes NHWC: ONE layout copy, `nchw_to_nhwc_kernel` below (N C H W floats, data
    movement only, inside the clock). It replaces the im2col write (rows x C KH KW floats, KH KW times larger).
Groups: the caller's grouped conv slices channels and calls the dense forward per group, so num_groups is 1.

WHERE IT IS TAKEN (x_cnn/device.mojo `_max_conv_relu_on_device`): a forward that does not keep the im2col
columns for a backward (`need_cols` False: Conv2d forward, a conv block's forward outside training) or whose
layer runs the implicit conv (no columns exist). A training forward that saves the columns for its weight
gradient keeps our kernels: the backward reads those columns.
"""
from std.sys.compile import is_defined
from std.utils import IndexList
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from layout import TileTensor
from layout.tile_layout import row_major
# `nn.conv` is NOT imported at module scope: an identical, CPU, Apple or AMD build never names it. Its import is
# function-local, inside `comptime if CNN_FAST_MAX_CONV` in `max_conv_nhwc_into` below.
from checks.mode_policy import FAST_BUILD, POLICY_COLUMN, POLICY_COLUMN_NVIDIA
from x_cnn.ops import FP

#: The route: DEFAULT ON in every `fast` build (the shipped fast set or the fast-rows measurement set) on the NVIDIA
#: column, by ANDREW'S DECISION OF 2026-12-08 ("why wait for ab if we strongly suspect it is faster? just turn on
#: ... for fast mode bitwise identity is not needed"), without an end-to-end A/B; `-D MOJOLEARN_CNN_FAST_MAX_CONV_OFF`
#: restores our kernels. Evidence at the decision: the matmul kernel screening on the NVIDIA L40S
#: (~/mojolearn-evidence/abtest-max-matmul/RESULT.md: MAX 1.4x to 5.4x on six shapes, TF32, mean relative
#: difference about 5e-4; `use_tf32=False` refused on sm_89); the convolution itself was not screened.
#: END-TO-END MEASUREMENT OWED AFTER THE FACT (L40S, quality beside time): algos/conv2d fit and infer,
#: algos/resnet-block fit and infer, algos/cnn-clf infer and fit. NVIDIA only (AMD would take MIOpen through the
#: same call: not enabled, untimed).
comptime CNN_FAST_MAX_CONV = (
    not is_defined["MOJOLEARN_CNN_FAST_MAX_CONV_OFF"]() and FAST_BUILD and POLICY_COLUMN == POLICY_COLUMN_NVIDIA
)

comptime _MC_TPB = 256


def nchw_to_nhwc_kernel(dst: FP, src: FP, C: Int32, HW: Int32, total: Int64):
    """dst[n, s, c] = src[n, c, s] (s = h W + w): one thread per destination word, coalesced stores."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(total):
        var cc = Int(C)
        var hw = Int(HW)
        var c = i % cc
        var r = i // cc
        var s = r % hw
        var n = r // hw
        dst.unsafe_store(i, src.unsafe_load((n * cc + c) * hw + s))


def max_conv_nhwc_into(
    ctx: DeviceContext, x: FP, w: FP, xt: FP, y: FP,
    N: Int, C: Int, H: Int, W: Int, OC: Int, KH: Int, KW: Int,
    SH: Int, SW: Int, PH: Int, PW: Int, DH: Int, DW: Int, OH: Int, OW: Int,
) raises:
    """y (N OH OW x OC, NHWC) = conv(x (NCHW), w (FCRS)) on MAX's conv_gpu: one layout launch into `xt` (N C H W
    floats, the caller's workspace) and MAX's launches. Asynchronous on `ctx`; the caller keeps x, w, xt and y
    alive past its own synchronize. Nothing is compiled without the arm."""
    comptime if CNN_FAST_MAX_CONV:
        # function-local so that only a build with the route names the package (path read from the MAX 26.7
        # reference, api/mojo/nn/conv/conv/conv_gpu; the installed nn.mojoc is compiled and was not read)
        from nn.conv.conv import conv_gpu
        var total = N * C * H * W
        if total > 0:
            ctx.enqueue_function[nchw_to_nhwc_kernel](
                xt, x, Int32(C), Int32(H * W), Int64(total),
                grid_dim=((total + _MC_TPB - 1) // _MC_TPB, 1, 1), block_dim=(_MC_TPB, 1, 1),
            )
        var ti = TileTensor(ptr=xt, layout=row_major(N, H, W, C))
        var tf = TileTensor(ptr=w, layout=row_major(OC, C, KH, KW))
        var to = TileTensor(ptr=y, layout=row_major(N, OH, OW, OC))
        conv_gpu[DType.float32, DType.float32, DType.float32, filter_is_fcrs=True](
            ti, tf, to,
            IndexList[2](SH, SW), IndexList[2](DH, DW), IndexList[4](PH, PH, PW, PW),
            1, ctx,
        )
