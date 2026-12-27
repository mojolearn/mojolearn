# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A BLOCK-SCALED FP8 OR FP4 TENSOR UNPACKED, AS A MODEL'S LOAD ASKS FOR IT (audit w965a, 2026-12-27): the one conversion of
linalg.from_mxfp8 and linalg.from_mxfp4 (gemm/host/mx_host.mojo on the host, gemm/mx_device.mojo's launch on the caller's
own device context), which a byte language model runs over the packed tensors it is given (training/byte_lm_member.mojo,
training/byte_lm_inference.mojo).

In the single library each function is the direct call, inlined (@always_inline). A split build stages
capi/split/front/training/seam_mx_unpack.mojo over this file: the same names, each answered by the FP8 functions' unit
(capi/split/unit_fpeight.mojo, which holds those files), so the language model's unit compiles no conversion and an edit of
one does not rebuild it.

COST: once a packed tensor of a model load (or of a session opened again after a close), never by a call of the model. The
buffers cross by address; nothing is copied. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_fpeight import SEAM_MX_UNPACK_HOST, SEAM_MX_UNPACK_DEVICE  # staged with this form's closure
from gemm.host.mx_host import mx_unpack_native
from gemm.mx_device import mx_unpack_into


@always_inline
def seam_mx_unpack_host(values: Int, codes: Int, scales: Int, rows: Int, cols: Int, element: Int) raises:
    """The tensor's codes and scales at two host addresses into its rows x cols float32 words at `values`, over the host's
    cores."""
    var addresses: List[Int] = [values, codes, scales]
    var params: List[Int] = [rows, cols, element]
    _ = mx_unpack_native(addresses, params)


@always_inline
def seam_mx_unpack_device(
    ctx: DeviceContext, mut values: DeviceBuffer[DType.uint32], mut codes: DeviceBuffer[DType.uint8],
    mut scales: DeviceBuffer[DType.uint8], rows: Int, cols: Int, element: Int,
) raises:
    """The tensor's codes and scales on `ctx`'s device into its float32 words `values` there: one launch, enqueued. The
    caller holds the buffers until it has waited."""
    mx_unpack_into(ctx, values, codes, scales, rows, cols, element)
