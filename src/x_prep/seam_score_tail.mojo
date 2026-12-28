# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE SCORECARD'S AND THE `fast` SELECTORS' P-VALUES ARE LAUNCHED ON THE DEVICE (lane w969, 2026-12-27; the form of
x_prep/seam_ks_tail.mojo): the stages of x_prep/score_tail.mojo, asked by x_prep/scorecard_device.mojo `sc_logit_device` and by
x_prep/device.mojo behind the selectors' tiles. The single library launches their kernels here (x_prep/launch_score_tail.mojo).
SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/x_prep/seam_score_tail.mojo over this file: the same names through
the launches' table of addresses."""
from max.gpu.host import DeviceContext
from x_prep.common import FP, IP
from x_prep.launch_score_tail import score_tail_launch


def seam_score_tail_device[OP: Int](ctx: DeviceContext, total: Int, f: FP, q: IP) raises:
    """The stage OP (core/prep_stage_words.mojo GAMMA_TAIL_WORD, FREG_TAIL_WORD or FCLS_TAIL_WORD) over `total` statistics,
    enqueued on ctx: f and q on the device."""
    score_tail_launch[OP](ctx, f, q, total)
