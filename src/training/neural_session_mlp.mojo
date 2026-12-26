# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Stateless MLP inference sessions with shared immutable call weights.

A session is one independent set of input rows. All use the same two-layer
Linear/ReLU/Linear model, FP32 profile and weights passed to this call. There
is no cache or RNG state to merge. Each session runs its own forward (one
GEMM, bias + ReLU, GEMM, bias over its rows). Upload, admission and the
consumed logits are inside the call. Not stateful decode.

Restored 2026-11-09 (integration lane i2-integrate-seven) from 0ce88411d3 as
the DEFAULT route of `mlp_inference_sessions` and
`SmallMLPTrainer.predict_sessions`: lane m2-neural-leftovers had replaced it
with one packed forward of the small-MLP program without a measurement
against it. The packed program forward is the A/B arm
-D MOJOLEARN_MLP_SESSIONS_PACKED (bindings/training_extra_native_door.mojo,
bindings/small_mlp_native.mojo); RUN OWED: mlp-infer sessions, NVIDIA + AMD.
The pack arm that lived here (MOJOLEARN_NN64_SESSION_PACK, never measured,
default off) stays removed. The bias launches are `_mlp_kernel`'s body
(autograd/small_mlp_cells.mojo small_mlp_cell, restored by lane r1), so the
words are 0.8.66's.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from autograd.small_mlp_cells import small_mlp_cell, small_mlp_cell_count
from training.neural_session_shape import nn_mlp_session_shape
from gemm.neural_dispatch import identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import OP_NT
from core.device_scan import device_first_nonfinite
from core.fold_x_device import fold_x_fill
from core.device_lent import handed_answer, handed_land, handed_words

comptime _FP = MutPointer[Float32, MutUntrackedOrigin]
comptime _AP = MutPointer[Float32, MutAnyOrigin]


def _session_cells_kernel(source: _AP, other: _AP, dst: _AP, rows_in: Int32, cols_in: Int32, operation_in: Int32):
    """`_mlp_kernel` (0ce88411d3): one thread per item of small_mlp_cell."""
    var rows = Int(rows_in)
    var cols = Int(cols_in)
    var operation = Int(operation_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= small_mlp_cell_count(rows, cols, operation):
        return
    small_mlp_cell(source, other, dst, rows, cols, operation, i)


def _mlp_weights_refuse(ctx: DeviceContext, mut dw1: DeviceBuffer[DType.float32], mut db1: DeviceBuffer[DType.float32],
    mut dw2: DeviceBuffer[DType.float32], mut db2: DeviceBuffer[DType.float32], in_width: Int, hidden: Int,
    out_width: Int,
) raises:
    if (device_first_nonfinite(ctx, dw1, hidden * in_width) >= 0
        or device_first_nonfinite(ctx, db1, hidden) >= 0
        or device_first_nonfinite(ctx, dw2, out_width * hidden) >= 0
        or device_first_nonfinite(ctx, db2, out_width) >= 0):
        raise Error("neural MLP sessions: nonfinite weights")


def _mlp_sessions_forward_all(ctx: DeviceContext, mut xs: List[DeviceBuffer[DType.float32]], rows: List[Int],
    mut dw1: DeviceBuffer[DType.float32], mut db1: DeviceBuffer[DType.float32],
    mut dw2: DeviceBuffer[DType.float32], mut db2: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32], total: Int, in_width: Int, hidden: Int, out_width: Int,
) raises:
    """Every session's forward into its rows of `y` (`xs[s]`: session s's input, rows[s] x in_width, on the
    device), then the logits refusal. Shared by the host-address entry and the device-array entry (lane
    vdf-linalg3, 2026-11-24): the same kernels on the same words, the same bits."""
    var a = ctx.enqueue_create_buffer[DType.float32](max(1, total * hidden))
    var workspace_cells = max(identical_gemm_workspace_max_floats(total, hidden, in_width),
        identical_gemm_workspace_max_floats(total, out_width, hidden))
    # Dispatch can choose different scratch plans on a session and the packed
    # batch, so size against every actual shape, not a monotonicity assumption.
    for i in range(len(rows)):  # small-loop(rows: per-session row counts): sizes the scratch over sessions, not rows
        if rows[i] > 0:
            workspace_cells = max(workspace_cells, max(
                identical_gemm_workspace_max_floats(rows[i], hidden, in_width),
                identical_gemm_workspace_max_floats(rows[i], out_width, hidden)))
    var ws = ctx.enqueue_create_buffer[DType.float32](max(1, workspace_cells))
    # TOMBSTONE: MOJOLEARN_NN64_SESSION_PACK (the packed arm of this loop) stays removed (lane/m2-neural-leftovers, 2026-11-09); the packed forward is now the program arm MOJOLEARN_MLP_SESSIONS_PACKED in the bindings.
    var keep = List[DeviceBuffer[DType.float32]]()
    var base = 0
    for session in range(len(rows)):  # driver-loop: over the caller's sessions
        var count = rows[session]
        if count > 0:
            var av = a.create_sub_buffer[DType.float32](base * hidden, count * hidden)
            var yv = y.create_sub_buffer[DType.float32](base * out_width, count * out_width)
            nn_mlp_session_forward(ctx, xs[session], dw1, db1, dw2, db2, av, yv, ws,
                count, in_width, hidden, out_width)
            keep.append(av^)
            keep.append(yv^)
        base += count
    # No wait here: the scan below waits for its own word, which drains the queue (lane vdf-linalg4 removed the
    # extra wait vdf-linalg3 added; the host entry's copy-out waits once, as before the shared body).
    if device_first_nonfinite(ctx, y, total * out_width) >= 0:
        raise Error("neural MLP sessions: nonfinite logits")
    _ = keep^
    _ = a^
    _ = ws^


def nn_mlp_sessions_device(ctx: DeviceContext, inputs: List[Int], rows: List[Int],
    w1: _FP, b1: _FP, w2: _FP, b2: _FP, output: _FP,
    in_width: Int, hidden: Int, out_width: Int,
) raises -> Int:
    # TOMBSTONE: the `registry` argument (sessions reading an open Apple FAST resident training session's weights; its only caller, mlp_sessions_resident, went with the session, plan row X2) deleted 2026-11-09 by lane/x2-small-mlp-on-executor; code recoverable at f59d913b0b.
    var total = nn_mlp_session_shape(inputs, rows, in_width, hidden, out_width)
    var x = ctx.enqueue_create_buffer[DType.float32](max(1, total * in_width))
    # (lane w923) each array is a host address, uploaded, or a hand-off word, read or written where it lies
    # (core/device_lent.mojo)
    var y = handed_answer[DType.float32](ctx, Int(output), total * out_width)
    var dw1 = handed_words[DType.float32](ctx, Int(w1), hidden * in_width)
    var db1 = handed_words[DType.float32](ctx, Int(b1), hidden)
    var dw2 = handed_words[DType.float32](ctx, Int(w2), out_width * hidden)
    var db2 = handed_words[DType.float32](ctx, Int(b2), out_width)
    # one input buffer for every session (one upload each, by view; one
    # refusal scan over them all); each session reads its own rows of it
    var xs = List[DeviceBuffer[DType.float32]]()
    var base = 0
    for session in range(len(rows)):  # driver-loop: over the caller's sessions
        if rows[session] > 0:
            var part = x.create_sub_buffer[DType.float32](base * in_width, rows[session] * in_width)
            fold_x_fill(ctx, part, inputs[session], rows[session] * in_width)  # host words, or a hand-off slot
            xs.append(part^)
        else:
            xs.append(x.create_sub_buffer[DType.float32](0, 1))
        base += rows[session]
    ctx.synchronize()
    _mlp_weights_refuse(ctx, dw1, db1, dw2, db2, in_width, hidden, out_width)
    if total == 0:
        return 0
    if device_first_nonfinite(ctx, x, total * in_width) >= 0:
        raise Error("neural MLP sessions: nonfinite input")
    _mlp_sessions_forward_all(ctx, xs, rows, dw1, db1, dw2, db2, y, total, in_width, hidden, out_width)
    handed_land(ctx, y, Int(output), total * out_width)
    ctx.synchronize()
    _ = xs^
    _ = x^
    _ = y^
    _ = dw1^
    _ = db1^
    _ = dw2^
    _ = db2^
    return total * out_width


def nn_mlp_sessions_resident(ctx: DeviceContext, mut xs: List[DeviceBuffer[DType.float32]], rows: List[Int],
    mut dw1: DeviceBuffer[DType.float32], mut db1: DeviceBuffer[DType.float32],
    mut dw2: DeviceBuffer[DType.float32], mut db2: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32], in_width: Int, hidden: Int, out_width: Int,
) raises -> Int:
    """`mlp_inference_sessions` on device arrays (lane vdf-linalg3, 2026-11-24; training/dev_tensors_layers.mojo
    `train_mlp_sessions_dev`): every session input and the four weights read in place, the logits written into `y`
    (sum of rows x out_width) on the device. The host entry's refusals in its order and words (the input scan per
    session: the same refusal), the same forward: the same bits. Returns the logits' element count."""
    # An empty session (rows == 0) is accepted as the host entry accepts it (nn_mlp_session_shape): it reads nothing
    # and adds no logits rows; all sessions empty returns 0 after the weights refusal, as there (lane vdf-linalg4).
    var total = 0
    for session in range(len(rows)):  # driver-loop: over the caller's sessions (row counts, not data)
        if rows[session] < 0:
            raise Error("neural MLP sessions: invalid session rows/address")
        total += rows[session]
    if len(rows) == 0 or len(xs) != len(rows):
        raise Error("neural MLP sessions: invalid metadata")
    _mlp_weights_refuse(ctx, dw1, db1, dw2, db2, in_width, hidden, out_width)
    if total == 0:
        return 0
    for session in range(len(rows)):  # driver-loop: over the caller's sessions (one device scan each)
        if rows[session] > 0 and device_first_nonfinite(ctx, xs[session], rows[session] * in_width) >= 0:
            raise Error("neural MLP sessions: nonfinite input")
    _mlp_sessions_forward_all(ctx, xs, rows, dw1, db1, dw2, db2, y, total, in_width, hidden, out_width)
    return total * out_width


def nn_mlp_session_forward(ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32], mut w1: DeviceBuffer[DType.float32],
    mut b1: DeviceBuffer[DType.float32], mut w2: DeviceBuffer[DType.float32],
    mut b2: DeviceBuffer[DType.float32], mut hidden_values: DeviceBuffer[DType.float32],
    mut output: DeviceBuffer[DType.float32], mut ws: DeviceBuffer[DType.float32],
    rows: Int, in_width: Int, hidden: Int, out_width: Int,
) raises:
    identical_gemm_into(ctx, hidden_values, x, w1, ws, rows, hidden, in_width, OP_NT)
    # Bias and activation operate on independent cells; 128 is launch geometry,
    # never a fold or a model-dimension route. Original MLP seams are reused.
    # Each cell reads and writes itself; take one raw view for in-place use.
    var hidden_ptr = hidden_values.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_session_cells_kernel](hidden_ptr, b1.unsafe_ptr(), hidden_ptr, Int32(rows), Int32(hidden), Int32(1), grid_dim=((rows * hidden + 127) // 128, 1, 1), block_dim=(128, 1, 1))
    identical_gemm_into(ctx, output, hidden_values, w2, ws, rows, out_width, hidden, OP_NT)
    var output_ptr = output.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_session_cells_kernel](output_ptr, b2.unsafe_ptr(), output_ptr, Int32(rows), Int32(out_width), Int32(0), grid_dim=((rows * out_width + 127) // 128, 1, 1), block_dim=(128, 1, 1))
