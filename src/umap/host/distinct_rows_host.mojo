# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""umap/distinct_rows.mojo on the CPU column: the rows divided among the host's cores."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from umap.distinct_rows import DR_FP, DR_IP, dr_row_first


def host_umap_distinct(x_at: Int, n: Int, d: Int, dst_at: Int):
    """`umap_distinct_device` on the host's cores."""
    var x = DR_FP(unsafe_from_address=x_at)
    var dst = DR_IP(unsafe_from_address=dst_at)
    # (blocks of 64 rows: the later ones are held against more)
    var blocks = (n + 63) // 64
    var tasks = host_predict_task_count_work(blocks, n * n)

    def task(t: Int) {imm x, imm dst, imm n, imm d, imm blocks, imm tasks}:
        for b in range(t, blocks, tasks):
            for i in range(b * 64, min(b * 64 + 64, n)):
                dst.unsafe_store(i, Int32(i))
                dr_row_first(x, i, d, 0, n, dst)

    host_parallelize(task, tasks)
