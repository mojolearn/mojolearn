# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed Holt-Winters output stores moved word for word from bindings/holtwinters_host_predict.mojo."""


@always_inline
def _store(op: MutPointer[Float32, MutUntrackedOrigin], i: Int, v: Float32):
    op.unsafe_store(i, v)


def hw_store_values(op: MutPointer[Float32, MutUntrackedOrigin], values: List[Float32], count: Int):
    for i in range(count):
        _store(op, i, values[i])
