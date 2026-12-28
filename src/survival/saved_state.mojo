# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Whether a saved state is one this version wrote (lane w1005, 2026-12-28), for the survival, survx and biomed members: a
state is its scalars and its arrays, and a version that keeps other ones writes another count of either. No state."""


def saved_state_check(who: String, scalars: Int, kept_scalars: Int, blocks: Int, kept_blocks: Int) raises:
    """Refuse, in words, a state of `scalars` numbers and `blocks` arrays where this version of `who` keeps
    `kept_scalars` and `kept_blocks`. Once, when a loaded state is complete."""
    if scalars == kept_scalars and blocks == kept_blocks:
        return
    if scalars == 0 or blocks == 0:
        raise Error("ValueError: " + who + ": the saved state is incomplete: it holds " + String(scalars) + " numbers and "
            + String(blocks) + " arrays, and this version of Mojolearn reads " + String(kept_scalars) + " and "
            + String(kept_blocks))
    raise Error("ValueError: " + who + ": the saved state was written by another version of Mojolearn: it holds "
        + String(scalars) + " numbers and " + String(blocks) + " arrays, and this version reads " + String(kept_scalars)
        + " and " + String(kept_blocks) + ". Load it with the version that wrote it, or fit and save again with this one")
