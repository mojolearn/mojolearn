# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRICS STORE TABLE'S PUBLICATION, ASKED BY THE ROUTE ROWS OF ITS READERS (lane w74-tables, 2026-12-14; the
form of core/seam_store.mojo). The SpectralClustering and UMAP members resolve the metrics image's resident store from
a process-wide table by their route's (mode, vendor) (metrics/metrics_store_ref.mojo `metrics_store_find`), which the
Python spectral and UMAP images published at module init and nothing in the C library published. Their GPU route rows
(cluster/member_route_rows_fam2d.mojo `_device_slots`, decomposition/member_route_rows_fam2e.mojo `manifold_route_row`)
call `seam_metrics_store_publish` when that table holds no entry for the column. In the single library it is this
direct call, inlined: metrics/metrics_store.mojo `metrics_store_publish_column` (idempotent). A split build stages
capi/split/front/core/seam_metrics_store.mojo over this file: the same name, the call made through the prep unit
(capi/split/unit_prep.mojo, SEAM_PREP_METRICS_STORE_PUBLISH), which holds the metrics stack's store.

WHEN: once per such route row while the table is unpublished, so at most a few times in a process's life. Serial by
nature: metadata.
"""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from metrics.metrics_store import metrics_store_publish_column


@always_inline
def seam_metrics_store_publish() raises:
    """Publish this GPU column's metrics store entry (module note). The host column publishes nothing."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        metrics_store_publish_column()
