# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE SCORECARD'S P-VALUES RUN ON THE HOST (lane w969, 2026-12-27; the form of x_prep/host/seam_ks_tail.mojo): the stage of
x_prep/score_tail.mojo over the statistics of one logistic fit, asked by x_prep/host/scorecard_host.mojo `sc_logit_host`. The
single library runs it here. SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/x_prep/host/seam_score_tail.mojo over
this file: the same name through the host stages' table of addresses, so that the unit that runs the scorecard compiles no
tail."""
from x_prep.common import FP, IP
from x_prep.host.stage_score_tail import gamma_tail_host_stage


def seam_gamma_tail_host(total: Int, f: FP, q: IP) raises:
    """The tails of the `total` halved statistics at f, of q[0] degrees of freedom."""
    gamma_tail_host_stage(total, Int(f), Int(q))
