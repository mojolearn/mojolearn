# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""glm/seam_ridge_multi.mojo IN A SPLIT BUILD (lane w1090; staged over it by tools/ops/capi_split.py, overlay
"glm/seam_ridge_multi.mojo", for the front and every unit): the same name and signature, one call of the linear unit, which
publishes the table (capi/split/unit_linear.mojo). Once a process. Imports no linear module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_LINEAR
from core.seam_ids_meta import SEAM_RIDGE_MULTI_TABLE


def seam_ridge_multi_table() raises:
    """The one-program ridge's table is published after this returns."""
    _ = split_unit_seam(SPLIT_UNIT_LINEAR, SEAM_RIDGE_MULTI_TABLE, List[Int](), List[Int]())
