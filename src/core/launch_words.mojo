# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What every kernel reads of its launch first: the thread's number over the whole grid. A leaf, no state (about 120 files
held a private copy of this line; they import it under the name they had)."""
from max.gpu import block_dim, block_idx, thread_idx


@always_inline
def launch_tid() -> Int:
    """The thread's number over the launch: its block's first number plus its place in the block."""
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
