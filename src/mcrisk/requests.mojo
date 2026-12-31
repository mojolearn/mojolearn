# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The request words of the path operations read into their per-call parameters (lane nf-montecarlo, 2026-12-01),
ONCE per call on the host, by both columns (mcrisk/device_run.mojo hands the fields to the kernels as scalars,
mcrisk/host_run.mojo to the unit bodies): both read the same words. No GPU import."""
from mcrisk.dispatch import mc_word, mc_f32
from mcrisk.paths import SdeParams, sde_params
from mcrisk.pricing import PriceParams, price_params


#: lane w1278: OR-ed into MC_SDE's model word by an entry whose caller keeps the paths on the device (a session there:
#: the schema's device_answers); address 0 is then the paths' own device words. A device run answers there
#: (mcrisk/device_run.mojo `mcrisk_sde_device`); the model is the word's low byte on every column
comptime MC_SDE_THERE = 256


def sde_request(pp: Int, ff: Int) -> SdeParams:
    """MC_SDE: pp = [model (with MC_SDE_THERE), method, n_paths, n_steps, seed_lo, seed_hi]; ff = [x0, v0, mu, sigma,
    kappa, theta, xi, rho, dt]."""
    return sde_params(mc_word(pp, 0) & 255, mc_word(pp, 1), mc_word(pp, 3), mc_f32(ff, 0), mc_f32(ff, 1), mc_f32(ff, 2),
                      mc_f32(ff, 3), mc_f32(ff, 4), mc_f32(ff, 5), mc_f32(ff, 6), mc_f32(ff, 7), mc_f32(ff, 8))


def price_request(pp: Int, ff: Int) -> PriceParams:
    """MC_PRICE: pp = [kind, n_paths, n_steps, seed_lo, seed_hi, antithetic, barrier kind]; ff = [cp, S0, K, T, r,
    sigma, q, barrier, rebate]."""
    return price_params(mc_word(pp, 0), mc_word(pp, 2), mc_word(pp, 5) != 0, mc_word(pp, 6), mc_f32(ff, 0),
                        mc_f32(ff, 1), mc_f32(ff, 2), mc_f32(ff, 3), mc_f32(ff, 4), mc_f32(ff, 5), mc_f32(ff, 6),
                        mc_f32(ff, 7), mc_f32(ff, 8))


def american_request(pp: Int, ff: Int) -> PriceParams:
    """MC_AMERICAN: pp = [n_paths, n_steps, seed_lo, seed_hi, antithetic]; ff = [cp, S0, K, T, r, sigma, q]."""
    return price_params(0, mc_word(pp, 1), mc_word(pp, 4) != 0, 0, mc_f32(ff, 0), mc_f32(ff, 1), mc_f32(ff, 2),
                        mc_f32(ff, 3), mc_f32(ff, 4), mc_f32(ff, 5), mc_f32(ff, 6), Float32(0), Float32(0))
