# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two fast-only kernels of the IVF-Flat build, cut unchanged from
`ivf_flat_build.mojo`: the device word scan of the dataset
(`ivf_refused_words_kernel`, launched under `IVF_FAST_DEVICE_VALIDATE`) and
the device gather of the coarse quantizer's start rows
(`ivf_gather_rows_kernel`, launched under `IVF_FAST_RANDOM_INIT`).
`_ivf_flat_build_impl` imports each inside its gate's branch; the gates and
their notes stay in `ivf_flat_build.mojo`, which every build reads.
"""

from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from ivf.impl.neighbors.ivf_flat.ivf_flat_index import IVF_MAGNITUDE_BOUND

comptime IVF_VALIDATE_BLOCKS = 1024
comptime IVF_VALIDATE_TPB = 256


def ivf_refused_words_kernel(
    x: MutPointer[Float32, MutAnyOrigin], count: Int32, flag: MutPointer[Int32, MutAnyOrigin]
):
    """`ivf_validate_data`'s test per word (`IVF_FAST_DEVICE_VALIDATE`): a word
    whose low 31 bits are at or above 2^63's (NaN, an infinity, |v| >= 2^63)
    sets the flag. A grid-stride loop over IVF_VALIDATE_BLOCKS blocks; every
    writer stores the same 1."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var step = Int(block_dim.x) * IVF_VALIDATE_BLOCKS
    var bound = bitcast[DType.uint32](IVF_MAGNITUDE_BOUND)
    var bad = False
    while i < Int(count):
        if (bitcast[DType.uint32](x.unsafe_load(i)) & UInt32(0x7FFFFFFF)) >= bound:
            bad = True
        i += step
    if bad:
        flag.unsafe_store(0, Int32(1))


comptime IVF_GATHER_TPB = 256


def ivf_gather_rows_kernel(
    src: MutPointer[Float32, MutAnyOrigin], rows: MutPointer[Int32, MutAnyOrigin], dim: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """`IVF_FAST_RANDOM_INIT`'s start: row `rows[l]` of the row-major `src`
    copied to row `l` of `dst`, one block per destination row, the threads
    striding over the columns. A copy: the same words as the host gather."""
    var l = Int(block_idx.x)
    var d = Int(dim)
    var r = Int(rows.unsafe_load(l))
    var c = Int(thread_idx.x)
    while c < d:
        dst.unsafe_store(l * d + c, src.unsafe_load(r * d + c))
        c += Int(block_dim.x)
