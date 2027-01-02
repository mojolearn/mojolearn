# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""spectral/seam_called_solve.mojo IN A SPLIT BUILD (lane S12; staged over it by tools/ops/capi_split.py, overlay "spectral/seam_called_solve.mojo",
for the front and every unit): the same name, one call of the spectral unit (capi/split/unit_spectral.mojo), which reads the caller's CalledAsk
where it stands and sets its `info`. Both libraries compile the one definition of that struct (spectral/called_words.mojo, a leaf of words).
Once per linear solve. Imports no solver."""
from core.seam_ids_u3 import SEAM_CALLED_SOLVE
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_SPECTRAL
from spectral.called_words import CalledAsk


def seam_called_solve(mut ask: CalledAsk) raises:
    var at: List[Int] = [Int(MutPointer(to=ask))]
    var words = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_SPECTRAL, SEAM_CALLED_SOLVE, at, words^)
    _ = ask.info  # (written through its address during the call)
