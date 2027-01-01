# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE OPTIMIZER LAUNCH FOR TENSORS THAT LIE APART (lane w1437), the arm of an owed A/B and off: built by
-D MOJOLEARN_OPT_TABLE=1 alone, NVIDIA and AMD (docs/apple-fast/EXPERIMENTS.md; sequence/opt_resident.mojo OPT_TABLE).

`opt_resident_step_dev` launches `op_opt` once a RUN of tensors that lie one behind another. This is the step of several runs as
one launch over all their words: a table says of each run where its words begin among the step's (that is where its moments lie
too, the state being flat), and how far its parameters and its gradients lie from the first tensor's. A thread finds its run by
halving the table, and runs the same `op_opt` on the same three places. The same words: an element reads and writes its own.

THE DISTANCES: from the first tensor's address, in words. On CUDA and ROCm an address is an address, whichever allocation it lies
in, as OPT_DEV_RUNS relies on; a Metal launch reads through one buffer, so this is not compiled there until a model's tensors are
slices of one (the design: lane w1421's, corrected by w1437).

THE COST against a launch a run: an upload of 3 words a run a step, and log2(runs) loads a thread."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from sequence.dispatch import apply
from sequence.exec_device import TPB, _args_i32_out, _fhi, _flo, _hi, _lo, _pack_ff, _pack_ii
from sequence.ops import FP, OP_OPT, OP_OPT_NEG, Args

#: a run's row: its first word among the step's; its parameters' and its gradients' distance from the first tensor's, in words
comptime _ROW = 3


def opt_table_kernel[OP: Int](
    p0: FP, p1: FP, p2: FP, p3: FP, p4: FP, rows: MutPointer[Int64, MutUntrackedOrigin], runs: Int64, i01: Int64, i23: Int64,
    f01: Int64, f23: Int64, f45: Int64, f67: Int64, n: Int64,
):
    """One thread per word of the step: `OP` (op_opt, or its negated form) at word e of the state and the two places the word's run
    gives. The words travel packed as `seq_kernel`'s."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(n):
        return
    # the last run that begins at or before e
    var low = 0
    var high = Int(runs)
    while high - low > 1:
        var middle = (low + high) // 2
        if Int(rows.unsafe_load(_ROW * middle)) <= e:
            low = middle
        else:
            high = middle
    var first = Int(rows.unsafe_load(_ROW * low))
    var p = p0.unsafe_offset(Int(rows.unsafe_load(_ROW * low + 1)) - first)
    var g = p1.unsafe_offset(Int(rows.unsafe_load(_ROW * low + 2)) - first)
    apply[OP](e, Args(p, g, p2, p3, p4, p0, p0, p0, p0, p0, p0, p0,
                      _lo(i01), _hi(i01), _lo(i23), _hi(i23), 0, 0, 0, 0, 0, 0, 0, 0,
                      _flo(f01), _fhi(f01), _flo(f23), _fhi(f23), _flo(f45), _fhi(f45), _flo(f67), _fhi(f67)))


def opt_table_step[NEG: Bool](ctx: DeviceContext, a: Args, rows: List[Int64], total: Int) raises:
    """The step's `total` words in one launch: `a` names the first tensor's parameters and gradients and the state's first words
    (a slot the optimizer does not use names the parameters, unread), `rows` its runs in order, the first of distance 0. Waits: the
    table's host words and its buffer end here."""
    if _args_i32_out(a):
        raise Error("optimizer_resident_step_dev: an integer argument does not fit Int32")
    var table = ctx.enqueue_create_buffer[DType.int64](len(rows))
    ctx.enqueue_copy(dst_buf=table, src_ptr=rows.unsafe_ptr())
    comptime launch_op = OP_OPT_NEG if NEG else OP_OPT
    ctx.enqueue_function[opt_table_kernel[launch_op]](
        a.p0, a.p1, a.p2, a.p3, a.p4,
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(table.unsafe_ptr())), Int64(len(rows) // _ROW),
        _pack_ii(a.i0, a.i1), _pack_ii(a.i2, a.i3), _pack_ff(a.f0, a.f1), _pack_ff(a.f2, a.f3), _pack_ff(a.f4, a.f5),
        _pack_ff(a.f6, a.f7), Int64(total),
        grid_dim=((total + TPB - 1) // TPB, 1, 1), block_dim=(TPB, 1, 1),
    )
    ctx.synchronize()
    _ = table^  # read by the launch the wait ended
    _ = len(rows)  # read by the upload
