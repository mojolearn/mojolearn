# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`cuml/cpp/src/solver/shuffle.h` -- `initShuffle` and `shuffle`.

    initShuffle(rand_indices, g, random_state = 0):      shuffle.h:15-20
        g.seed((int)random_state)
        rand_indices[i] = i  for every i

    shuffle(rand_indices, g):                            shuffle.h:22-26
        std::shuffle(rand_indices.begin(), rand_indices.end(), g)

`cdFit` (`cd.cuh:164-166`) constructs `std::mt19937 g(rand())` and then
calls `initShuffle(ri, g)`, which RESEEDS `g` with the default
`random_state = 0`; the `rand()` seed is dead on arrival. So their
permutation sequence is a function of `std::mt19937(0)` and of
`std::shuffle`'s algorithm -- and THE STANDARD DOES NOT SPECIFY
`std::shuffle`'S ALGORITHM. libstdc++ and libc++ draw a different number
of variates per swap (libstdc++'s `__gen_two_uniform_ints` packs two draws
into one when the range allows), so the same seed gives a different
permutation on two conforming toolchains. A permutation that is not a
pure function of the seed cannot be gated bitwise and cannot be certified
across vendors.

THEREFORE cuML's permutation is not reproduced, and only `initShuffle`'s
identity permutation is here (the cyclic order every fit starts from).
DEVIATION 611 was reserved for an exact implementation (`mt19937` is fully
specified; libstdc++'s `std::shuffle` would have to be implemented exactly and
named as THE algorithm) and is NOT spent: `solver/NOT_IMPLEMENTED.tsv` carries
the entry. Since lane w689 `shuffle = true` is SERVED as scikit-learn's
`selection='random'` (uniform draws with replacement, Mojolearn's own
counter-based stream): `solver/impl/cd_selection.mojo` refills the order list
built here once per epoch of a random fit.
"""


def init_shuffle(n_cols: Int) -> List[Int]:
    """`initShuffle`: `ri[i] = i`. cuML's RNG reseed is not mirrored (its
    permutation is not reproduced; a random fit refills this list with
    solver/impl/cd_selection.mojo's draws)."""
    var ri = List[Int]()
    ri.reserve(n_cols)
    for i in range(n_cols):
        ri.append(i)
    return ri^
