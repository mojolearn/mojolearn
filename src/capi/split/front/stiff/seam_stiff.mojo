# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""stiff/seam_stiff.mojo IN A SPLIT BUILD (lane S11; staged over it by tools/ops/capi_split.py, overlay "stiff/seam_stiff.mojo", for the front
and every unit): the same name, one call of the stiff unit (capi/split/unit_stiff.mojo), which reads the caller's StiffAsk where it
stands and sets its `fields`. Both libraries compile the one definition of that struct (core/stiff_ask.mojo, words alone). Once per call.
Imports no step."""
from core.seam_ids_u3 import SEAM_STIFF_SOLVE
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_STIFF
from core.stiff_ask import StiffAsk


def seam_stiff(mut ask: StiffAsk) raises:
    var at: List[Int] = [Int(MutPointer(to=ask))]
    var words = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_STIFF, SEAM_STIFF_SOLVE, at, words^)
    _ = len(ask.fun)  # (read through its address during the call)
