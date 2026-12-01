# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE RANDOM-STREAMS FAMILY'S LANES (release family `randstreams`; lane nf-randstreams, 2026-12-01; RECORD OWED).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in id order),
# so the `_functions_*` helpers defined there exist. Every lane here loads the random-streams bindings
# (`_mojolearn_x_randstreams_host`, and `_mojolearn_x_randstreams` on a GPU) and nothing of another family. Both
# sides are recorded: the GPU column runs the same unit bodies as the host column (randstreams/fill.mojo,
# randstreams/qmc.mojo) and must equal it word for word. The calls take no array input (form "scalar").
# Fixtures are light: each code path once, at most a few thousand draws.


@lane("fn-randstreams-draws")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.RandomStream (lane nf-randstreams, 2026-12-01; RECORD OWED): one stream, every method once, each
    call its own sub-stream: uniform (an odd count: a partial last block), normal (a 2-D shape and an odd count),
    exponential, gamma above one and below one (the boost arm), integers over a small and the widest range,
    permutation at a length that is not a power of four (cycle walking), a scalar draw, and the state round trip
    (a stream restored from state_dict draws what the original draws next)."""
    def run(put):
        rs = ml.RandomStream(20261201, 7)
        parts = dict(
            uniform=_functions_d(rs.uniform(-2.0, 3.0, size=1001)),
            normal=_functions_d(rs.normal(1.0, 2.0, size=(333, 3))),
            exponential=_functions_d(rs.exponential(0.5, size=513)),
            gamma=_functions_d(rs.gamma(2.5, 1.5, size=257)),
            gamma_boost=_functions_d(rs.gamma(0.4, 1.0, size=129)),
            integers=_functions_d(rs.integers(-5, 1000, size=999)),
            integers_wide=_functions_d(rs.integers(0, 2 ** 32, size=64)),
            permutation=_functions_d(rs.permutation(1000)),
            scalar=_functions_d(rs.random()),
            # nf-integrate-1 (2026-12-01): the two aliases each draw once (every public method reached)
            standard=_functions_d(rs.standard_exponential(size=33), rs.standard_gamma(2.5, size=33)),
        )
        state = rs.state_dict()
        again = ml.RandomStream(0)
        again.load_state_dict(state)
        parts["state"] = _functions_d(again.standard_normal(size=17), rs.standard_normal(size=17))
        return parts

    return _functions_resident(ml, "RandomStream", run, form="scalar")


@lane("fn-randstreams-qmc")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.Sobol and mojolearn.Halton (lane nf-randstreams, 2026-12-01; RECORD OWED): unscrambled and
    scrambled Sobol (37 dimensions: every row of the direction table), random_base2 then random after
    fast_forward (an offset slice), unscrambled and scrambled Halton (20 dimensions)."""
    def run(put):
        plain = ml.Sobol(5, scramble=False)
        sob = ml.Sobol(37, seed=3)
        first = sob.random_base2(5)
        sob.fast_forward(3)
        later = sob.random(29)
        hal = ml.Halton(7, scramble=False)
        hs = ml.Halton(20, seed=9)
        # nf-integrate-1 (2026-12-01): reset() then the first points again (every public method reached)
        plain_again = ml.Sobol(5, scramble=False)
        plain_again.random(3)
        plain_again.reset()
        hal_again = ml.Halton(7, scramble=False)
        hal_again.random(3)
        hal_again.reset()
        # lane cov-nf-a (2026-12-01): Halton.fast_forward too (every public method reached)
        hal_forward = ml.Halton(7, scramble=False)
        hal_forward.fast_forward(5)
        return dict(
            halton_forward=_functions_d(hal_forward.random(6)),
            reset=_functions_d(plain_again.random(4), hal_again.random(4)),
            sobol_plain=_functions_d(plain.random(64)),
            sobol_scrambled=_functions_d(first, later),
            halton_plain=_functions_d(hal.random(50)),
            halton_scrambled=_functions_d(hs.random(33)),
        )

    return _functions_resident(ml, "Sobol", run, form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-randstreams-draws", "fn-randstreams-qmc")
