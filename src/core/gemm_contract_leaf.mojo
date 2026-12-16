# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LOGICAL k LEAF OF THE IDENTICAL GEMM CONTRACT: the leaf switch's words, the two profile constants and
`contract_leaf_size`, a pure function of `k` and those constants (contract section 6). Moved unchanged out of
gemm/contract.mojo by lane untangle-front (2026-12-09): the blocked moments of core/ (core/blocked_moments_ops.mojo,
core/classical_centered.mojo) fold over these leaves, and shared code never imports a stack. gemm/contract.mojo imports
every name back, so its importers are unchanged; the leaf switch's history, its TOMBSTONE markers and the profile
names stay there beside GEMM_NUMERICAL_PROFILE. Words only: no import, no bit moves."""

# The leaf switch (gemm/contract.mojo "ONE leaf switch": 0 is the leaf-128 contract; the removed arms' codes).
comptime GEMM_LEAF_ARM_NEURAL128 = 1
comptime GEMM_LEAF_ARM_NEURAL256 = 2
comptime GEMM_LEAF_ARM_ALL256 = 3
comptime GEMM_LEAF_ARM = 0
comptime _NEURAL_GEMM_LEAF256 = GEMM_LEAF_ARM == GEMM_LEAF_ARM_ALL256
#: The shortest leaf the contract will produce, except for the ragged last one (gemm/contract.mojo "THE PROFILE
#: CONSTANTS").
comptime CONTRACT_K_LEAF_MIN = 256 if _NEURAL_GEMM_LEAF256 else 128

#: The cap on the number of leaves.
#:
#: ITS JUSTIFICATION CHANGED WITH THE v1 FOLD AND THE OLD ONE IS DELETED.
#: While the fold was serial, the cap was a CONDITIONING argument: an
#: unbounded `ceil(k/128)` at k = 4,000,000 is 31,250 partials, and a 31,250-
#: term serial fp32 chain is worse conditioned than the leaves the partition
#: was introduced to fix. **Under the balanced tree that argument is void** --
#: 31,250 partials fold in 15 levels, which is better conditioned than 1,024
#: leaves of 3,907, not worse. The cap survives on two DIFFERENT grounds:
#: it bounds the per-cell fold SCRATCH (`fold_node_total(P)` nodes) and the
#: number of ARITHMETIC tree levels a staged implementation may have to launch
#: (10 at P = 1024 against 15 at 31,250), and it keeps the leaf long enough
#: that the
#: leaf loop, not the fold, is where the work is.
#:
#: It is a PROFILE constant either way: changing it changes the answer's bits
#: and is a contract revision, not a tuning knob.
comptime CONTRACT_MAX_LEAVES = 1024


def contract_leaf_size(k: Int) -> Int:
    """The logical k leaf size, `L`. **A pure function of `k` and the two
    profile constants above.** Contract section 6.

    THE RULE:

        k <= 0                  -> 1        (no leaves; see leaf_count)
        k <= K_LEAF_MIN         -> k        (one leaf, the serial chain)
        ceil(k/K_LEAF_MIN) <= MAX_LEAVES
                                -> K_LEAF_MIN
        otherwise               -> ceil(k / MAX_LEAVES)

    `L` is the primitive and `P = ceil(k / L)` is DERIVED (`leaf_count`
    below), never the other way round. That ordering is what guarantees no
    empty leaf can exist: `P = ceil(k/L)` implies `(P-1)*L < k`, so every
    leaf index in `[0, P)` has at least one element. A kernel that instead
    fixed `P` and derived `L = ceil(k/P)` can produce trailing empty leaves
    at some `k`, and an empty leaf is a `+0.0` partial that a reader has to
    reason about; this way there is nothing to reason about.

    In the capped branch `P` may come out BELOW `MAX_LEAVES` (at k =
    4,000,000, `L = 3907` and `ceil(k/L) = 1024`; at other k it can be
    1023). That is fine and is why `MAX_LEAVES` is documented as a cap on
    the count rather than the count.
    """
    if k <= 0:
        return 1
    if k <= CONTRACT_K_LEAF_MIN:
        return k
    var p0 = (k + CONTRACT_K_LEAF_MIN - 1) // CONTRACT_K_LEAF_MIN
    if p0 <= CONTRACT_MAX_LEAVES:
        return CONTRACT_K_LEAF_MIN
    return (k + CONTRACT_MAX_LEAVES - 1) // CONTRACT_MAX_LEAVES
