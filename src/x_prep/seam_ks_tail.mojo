# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE KS TESTS' TAIL IS LAUNCHED ON THE DEVICE (lane w962, 2026-12-27), the device twin of x_prep/host/seam_ks_tail.mojo: the
stage of x_prep/ks_tail.mojo over the tests of one call, asked by x_prep/scorecard_device.mojo `sc_ks_device`. The single library
launches its kernel here (x_prep/launch_ks_tail.mojo). SPLIT BUILD: tools/ops/capi_units.json stages
capi/split/front/x_prep/seam_ks_tail.mojo over this file: the same name through the launches' table of addresses."""
from max.gpu.host import DeviceContext
from x_prep.common import FP, IP
from x_prep.launch_ks_tail import ks_tail_launch


def seam_ks_tail_device(ctx: DeviceContext, tests: Int, f: FP, q: IP) raises:
    """The tails of `tests` tests, enqueued on ctx: f their result words, q their record words, on the device
    (x_prep/ks_record.mojo)."""
    ks_tail_launch(ctx, f, q, tests)
