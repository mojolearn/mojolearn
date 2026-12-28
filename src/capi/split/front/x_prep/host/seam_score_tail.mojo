# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/host/seam_score_tail.mojo IN A SPLIT BUILD (lane w969, 2026-12-27; staged over it by tools/ops/capi_split.py, overlay
"x_prep/host/seam_score_tail.mojo", for the front and every unit): the same name over the host stages' table of addresses
(x_prep/host/seam_stages.mojo, whose split form is staged beside this one): one table lookup, one load and one call, twice a
logistic fit. The stage's op word is behind every program's (core/prep_stage_words.mojo GAMMA_TAIL_WORD); unit stagebase compiles
it. Imports no stage and no tail."""
from core.prep_stage_words import GAMMA_TAIL_WORD
from x_prep.host.seam_stages import seam_host_stage_admit, seam_host_stage_run, seam_host_stages


def seam_gamma_tail_host(total: Int, f: MutPointer[Float32, MutAnyOrigin], q: MutPointer[Int32, MutAnyOrigin]) raises:
    var table = seam_host_stages()
    seam_host_stage_admit(table, GAMMA_TAIL_WORD)
    seam_host_stage_run(table, GAMMA_TAIL_WORD, total, f, q)
