# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""umap/distinct_rows.mojo on the CPU column: the rows divided among the host's cores."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from umap.distinct_rows import DR_FP, DR_IP, DR_UP, dr_row_first, dr_row_key


def host_umap_distinct(x_at: Int, n: Int, d: Int, dst_at: Int):
    """`umap_distinct_device` on the host's cores."""
    var x = DR_FP(unsafe_from_address=x_at)
    var dst = DR_IP(unsafe_from_address=dst_at)
    var tasks = host_predict_task_count_work(n, n * d)
    var chunk = host_predict_chunk(n, tasks)
    var hashes = List[Float64](unsafe_uninit_length=n)  # (a 32-bit hash is exact in float64, which the sort reads)
    var hp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(hashes.unsafe_ptr()))

    def key(t: Int) {imm x, imm hp, imm n, imm d, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            hp[unsafe_offset=i] = Float64(dr_row_key(x, i, d))

    host_parallelize(key, tasks)
    var rows = host_sort_ids64(hp, n)
    var keys = List[UInt32](unsafe_uninit_length=n)
    var order = List[UInt32](unsafe_uninit_length=n)
    var kp = DR_UP(unsafe_from_address=Int(keys.unsafe_ptr()))
    var op = DR_UP(unsafe_from_address=Int(order.unsafe_ptr()))
    var rp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(rows.unsafe_ptr()))

    def place(t: Int) {imm hp, imm rp, imm kp, imm op, imm n, imm chunk}:
        for p in range(t * chunk, min((t + 1) * chunk, n)):
            kp.unsafe_store(p, UInt32(Int(hp[unsafe_offset=rp[unsafe_offset=p]])))
            op.unsafe_store(p, UInt32(rp[unsafe_offset=p]))

    host_parallelize(place, tasks)

    def first(t: Int) {imm x, imm kp, imm op, imm dst, imm n, imm d, imm chunk}:
        for p in range(t * chunk, min((t + 1) * chunk, n)):
            dr_row_first(x, d, kp, op, p, dst)

    host_parallelize(first, tasks)
    _ = len(hashes) + len(rows) + len(keys) + len(order)  # read through their addresses above
