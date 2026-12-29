# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR FAMILY'S ONE-PROGRAM RIDGE, ASKED FOR (lane w1090; the form of glm/seam_qn_scores.mojo). The meta estimators'
fit of a MultiOutputRegressor over a Ridge (ensemble/multi_ridge_fast.mojo) asks for the table once a process, before it
reads its entry. In the single library this is that publication. A split build stages
capi/split/front/glm/seam_ridge_multi.mojo over this file: the linear unit publishes (core/seam_ids_meta.mojo
SEAM_RIDGE_MULTI_TABLE, 546), so its kernels stay compiled in it and launched by it."""
from glm.ridge_multi_fast import ridge_multi_published


def seam_ridge_multi_table() raises:
    """The one-program ridge's table is published after this returns."""
    ridge_multi_published()
