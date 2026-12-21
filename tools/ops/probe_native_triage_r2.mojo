# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Probe (lane native-triage round 2): the words behind three native-check failures that reading the code and a float64
simulation of the same algorithms could not explain. Prints only; asserts nothing.

    tools/with_identical_mode.sh pixi run mojo run -I . -D MOJOLEARN_COLUMN_CPU=1 \
        tools/ops/probe_native_triage_r2.mojo > ~/mojolearn-evidence/briefs-20261203/nt/probe_r2.txt

Expected if the product is right (a Python float64 simulation of core/tails64.mojo and x_prep/scorecard.mojo):
chi2_sf(3, 2) = 0.22313016014843 (exp(-1.5) = 0.22313016014842982), log_gamma(1) = 0, sc_ndtri(0.975) = 1.959964.
"""
from core.tails64 import chi2_sf, log_gamma
from core.tails_d64 import d_upper_gamma_q
from core.d64_words import dw, dv
from checks.numerics import identical_log64, identical_exp64, portable_log64, portable_exp64
from x_prep.scorecard import sc_ndtri
from x_prep.prims import mul, div, add


def main() raises:
    print("chi2_sf(3, 2)", chi2_sf(3.0, 2), "want 0.22313016014842982")
    print("upper_gamma_q(1, 1.5)", dv(d_upper_gamma_q(dw(1.0), dw(1.5))))
    print("log_gamma(1)", log_gamma(1.0), "log_gamma(5)", log_gamma(5.0))
    print("identical_log64(1.5)", identical_log64(1.5), "portable_log64(1.5)", portable_log64(1.5))
    print("identical_exp64(-1.5)", identical_exp64(-1.5), "portable_exp64(-1.5)", portable_exp64(-1.5))
    print("sc_ndtri(0.975)", sc_ndtri(Float32(0.975)), "sc_ndtri(0.95)", sc_ndtri(Float32(0.95)))
    print("mul(3, 7)", mul(Float32(3), Float32(7)), "div(1, 3)", div(Float32(1), Float32(3)),
          "add(0.5, 0.25)", add(Float32(0.5), Float32(0.25)))
