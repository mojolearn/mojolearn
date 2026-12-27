# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE KS TESTS' TAIL RUNS ON THE HOST (lane w962, 2026-12-27): the stage of x_prep/ks_tail.mojo over the tests of one call,
asked by x_prep/host/scorecard_host.mojo `sc_ks_host` once a call that can hold an asymptotic two-sided test. The single library
runs it here. SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/x_prep/host/seam_ks_tail.mojo over this file: the
same name through the host stages' table of addresses, so that the unit that runs the scorecard compiles no law."""
from x_prep.common import FP, IP
from x_prep.host.stage_ks_tail import ks_tail_host_stage


def seam_ks_tail_host(tests: Int, f: FP, q: IP) raises:
    """The tails of `tests` tests, whose result words are at f and record words at q (x_prep/ks_record.mojo)."""
    ks_tail_host_stage(tests, Int(f), Int(q))
