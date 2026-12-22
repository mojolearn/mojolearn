# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SELECTION='RANDOM' OF THE COORDINATE DESCENT: THE ONE DRAW (lane w689, 2026-12-23; class A of
docs/plans/refused_params_2026-12-23.tsv).

scikit-learn 1.9.1 `_cd_fast.pyx` (enet_coordinate_descent, enet_coordinate_descent_gram,
enet_coordinate_descent_multi_task): with `random`, coordinate visit `f_iter` of every epoch updates
`j = rand_int(n_features, rand_r_state)`, a draw WITH replacement (n_features draws per epoch: a coordinate may be
updated twice in one epoch and another not at all), from a `rand_r` state seeded once per call of the descent by
`rng.randint(0, RAND_R_MAX)`; `selection='cyclic'` (the default) visits 0, 1, ..., n_features - 1.

THE DRAW HERE. The same law (uniform over [0, d), with replacement, d draws per epoch), from Mojolearn's OWN stream,
not scikit-learn's bits: visit `pos` of epoch `epoch` of descent `call` of a fit seeded `seed` updates

    j = (philox4x32_10((pos, epoch, call, CD_SELECTION_SALT), (seed low 32 bits, 0))[0] * d) >> 32

(core/philox.mojo's Philox-4x32-10; the multiply-shift maps the 32-bit word onto [0, d) without a division; like
scikit-learn's `our_rand_r % end` it is not exactly uniform: a coordinate's probability is off 1/d by at most
1/2^32, negligible for any coordinate count). The product u * d is a 64-bit integer multiply on every column (an
`Int` is 64 bits on the host and in every device kernel), no float enters the draw. It is a
PURE FUNCTION OF INTEGERS: no state, no allocation, no float, so the device kernels, the host driver loops and the
host column compute the same coordinate for the same (seed, call, epoch, pos) on every vendor and in every language.
That is why the order of a random fit is the same on every column: nothing is drawn in one place and copied to
another, and a resumed launch (the Gram sweeps' polled launches, a warm start) draws from its own epoch counter.
`call` is the descent's index within one fit: 0 for a single fit, the alpha's index along a path (scikit-learn draws a
new rand_r seed for each alpha from one generator, so each alpha's order differs).

`seed` is the estimator's random_state (an int, low 32 bits; None is the fixed seed 0 of core/seed_none.mojo
SEED_NONE_MODEL, which the schema's `"none": 0` packs before the member runs).

Leaf: imports only core/philox.mojo (the floor); every body that draws (solver/impl/cd.mojo, solver/host/cd_oracle.mojo,
solver/impl/cd_gram_rows.mojo) imports it. A cyclic fit never calls it: each body chooses its order source once per
fit (a compile-time variant of a kernel, or one Bool read before its sweeps)."""
from core.philox import philox4x32_10


#: the fourth counter word of every coordinate draw: keeps this stream apart from any other Philox stream keyed by
#: the same seed ("CDRS")
comptime CD_SELECTION_SALT: UInt32 = 0x43445253


@always_inline
def cd_random_coordinate(seed: Int, call: Int, epoch: Int, pos: Int, d: Int) -> Int:
    """The coordinate updated at visit `pos` of epoch `epoch` of descent `call` (see the module docstring): an index in
    [0, d). `d` >= 1 and below 2^31 (a coordinate count)."""
    var ctr = SIMD[DType.uint32, 4](
        UInt32(pos & 0xFFFFFFFF),
        UInt32(epoch & 0xFFFFFFFF),
        UInt32(call & 0xFFFFFFFF),
        CD_SELECTION_SALT,
    )
    # the key is the seed's low 32 bits (the schema packs random_state with low_bits 32, and a kernel argument
    # carries those bits as an Int32: `seed & 0xFFFFFFFF` restores them there), the second word 0
    var key = SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32(0))
    var u = Int(philox4x32_10(ctr, key)[0])
    # u < 2^32 and d < 2^31: the product fits a signed 64-bit Int
    return (u * d) >> 32


@always_inline
def cd_seed_word(seed: Int) -> Int32:
    """The seed's low 32 bits as the Int32 kernel argument the device draws read (`Int(word) & 0xFFFFFFFF` gives them
    back); once per fit on the host."""
    var low = seed & 0xFFFFFFFF
    if low >= 0x80000000:
        low -= 0x100000000
    return Int32(low)


def cd_fill_random_order(mut order: List[Int], seed: Int, call: Int, epoch: Int, d: Int):
    """`order[pos] = cd_random_coordinate(seed, call, epoch, pos, d)` for every pos < d: one epoch's visits, into the
    list the caller allocated once per fit (its length is d). The host driver loops of the row sweeps call it once per
    epoch of a random fit only; a cyclic fit keeps the identity order it was built with."""
    for pos in range(d):  # driver-loop: over one epoch's coordinate visits (features), integers only
        order[pos] = cd_random_coordinate(seed, call, epoch, pos, d)
