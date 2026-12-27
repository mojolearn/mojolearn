# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/host/seam_ks_tail.mojo IN A SPLIT BUILD (lane w962, 2026-12-27; staged over it by tools/ops/capi_split.py, overlay
"x_prep/host/seam_ks_tail.mojo", for the front and every unit): the same name over the host stages' table of addresses
(x_prep/host/seam_stages.mojo, whose split form is staged beside this one): one table lookup, one load and one call, once a call of
the test. The stage's op word is behind every program's (core/prep_stage_words.mojo KS_TAIL_WORD); unit stagetests compiles it,
with the rows of the laws it reads. Imports no stage and no law."""
from core.host_stage_ranges import HOST_STAGE_KS_TAIL
from x_prep.host.seam_stages import seam_host_stage_admit, seam_host_stage_run, seam_host_stages


def seam_ks_tail_host(tests: Int, f: MutPointer[Float32, MutAnyOrigin], q: MutPointer[Int32, MutAnyOrigin]) raises:
    var table = seam_host_stages()
    seam_host_stage_admit(table, HOST_STAGE_KS_TAIL)
    seam_host_stage_run(table, HOST_STAGE_KS_TAIL, tests, f, q)
