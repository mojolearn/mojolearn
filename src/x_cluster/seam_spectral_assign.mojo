# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPECTRAL LABEL ASSIGNMENT ENTRY OF THIS COLUMN, HANDED OUT (lane w1083, 2026-12-28). SpectralClustering's
assign_labels 'discretize' and 'cluster_qr' are an operation of the x_cluster entry
(x_cluster/spectral_assignment_api.mojo `spectral_assign_native_v1` over `cluster_host_execute` /
`cluster_device_execute`), whose dispatcher holds every x_cluster fit. The Spectral route
(spectral/member_route_rows_spectral.mojo, its `third`) named it by import, so the spectral unit compiled MiniBatchKMeans,
BisectingKMeans, MeanShift, OPTICS, AffinityPropagation, BayesianGaussianMixture and the agglomerative trees for one
operation. In the single library this is the entry itself, inlined (@always_inline: the value the row took from its
import, no call added).

A split build stages capi/split/front/x_cluster/seam_spectral_assign.mojo over this file: the same name, asking the
cluster unit, which compiles that dispatcher for its own members, for the entry's address
(x_cluster/seam_spectral_assign_answer.mojo; id core/seam_ids_map.mojo SEAM_CLUSTER_SPECTRAL_ASSIGN).

COST (Care): once per Spectral route (a state's construction); a fit's assignment is the one indirect call through the
route's EntryRef it was."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from x_cluster.spectral_assignment_api import spectral_assign_native_v1
from x_cluster.spectral_assignment_host import SpectralAssignmentHost
from x_cluster.spectral_assignment_device import SpectralAssignmentDevice


@always_inline
def seam_spectral_assign_entry() raises -> NativeDescriptorCall:
    """The spectral label assignment entry of this column. Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = spectral_assign_native_v1[SpectralAssignmentHost]
        return call
    else:
        var call: NativeDescriptorCall = spectral_assign_native_v1[SpectralAssignmentDevice]
        return call
