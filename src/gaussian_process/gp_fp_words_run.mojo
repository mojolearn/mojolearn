# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the Gaussian process's packed fingerprint words (lane api-gaps-nn, 2026-11-29): the bit unpack that
bindings/gp_fp_words_unpack.mojo (UNPACK: the type and kernel-tree tests, the word admission, the output array)
calls once per public call. Moved here unchanged by lane typed-core-L1 (wave 6 FW-MISC): addresses and counts in,
no Python. Row-independent, split across the host's cores."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk


def gp_fp_unpack_bits(src: Int, n: Int, nbytes: Int, dst: Int):
    """Row r's `nbytes` bytes at `src` as 8 * nbytes float32 0 / 1 values at
    `dst` (most significant bit first), rows split across the host's cores."""
    var width = 8 * nbytes
    var tasks = host_predict_task_count_work(n, n * width)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm src, imm dst, imm n, imm nbytes, imm width, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        var out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for r in range(lo, hi):
            for b in range(nbytes):
                var v = Int(bytes[unsafe_offset=r * nbytes + b])
                var base = r * width + 8 * b
                for j in range(8):
                    out[unsafe_offset=base + j] = Float32((v >> (7 - j)) & 1)

    host_parallelize(_rows, tasks)
