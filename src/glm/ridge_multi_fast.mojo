# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE-PROGRAM RIDGE'S TABLE, PUBLISHED BY THE UNIT THAT OWNS THE LINEAR FAMILY (lane w1090). The estimators binding
published it at its start (deleted at e8b04101e1), and since then a native check alone did, so MultiOutputRegressor's fit
of a Ridge in one program never ran. capi/split/unit_linear.mojo calls this when the fit asks for the table
(glm/seam_ridge_multi.mojo), once a process. The route's switch is glm/impl/ridge_multi_route.mojo `MULTIOUT_RIDGE`."""
from glm.linear_multi_device import publish_ridge_multi


def ridge_multi_published() raises:
    """The table of this image's one-program ridge in place (glm/linear_multi_device.mojo `publish_ridge_multi`)."""
    publish_ridge_multi()
