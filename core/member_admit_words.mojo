# SPDX-License-Identifier: Apache-2.0
"""FAMILY WORDS THE SHARED HOST SURFACE READS (lane split-seams-b, 2026-12-08): constants of the trees and
clustering members that core/member_host_surface.mojo names (a refusal text, a capability bit, a NEW-word layout
size), moved here unchanged so that the shared surface compiles no family member. Their owners import them back
(core/trees_member_admit.mojo, core/kmeans_variants_api.mojo, core/forest_member_run.mojo). Also the surface's
non-finite refusal with its Python class (`member_value_error_finite`, moved unchanged from member_host_surface's
`_value_error_finite`), which the family admission modules give too. Words only."""
from core.admitted_refusals import admitted_finite_wording
from core.member_families import (
    MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ,
)


def fam2g_host_shape_serves(family: Int) -> Bool:
    """Whether `fam2g_host_shape` reads `family`'s fitted shape (core/member_host_shape_fam2g.mojo; moved unchanged)."""
    return (family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN
            or family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ)


@always_inline
def member_value_error_finite(est: String, name: String) -> String:
    """scikit-learn's non-finite refusal WITH its Python exception class (decision (n), audit-a3-cpp SN1: "ValueError:
    Input X contains NaN or infinity (<est>)."): the C path's words. The shared text (core/admitted_refusals.mojo
    `admitted_finite_wording`) stays as the Python doors compare it; their boundary adds the class. Refusal path only."""
    return "ValueError: " + admitted_finite_wording(est, name)

#: bindings/trees_public_iforest_door.mojo `_NONFINITE` (the IsolationForest doors' words)
comptime TREES_IFOREST_NONFINITE: StaticString = "mojolearn IsolationForest: X contains NaN or infinity"
#: the MiniBatchKMeans variants entry's capability bit: it scans X on the device (core/kmeans_variants_api.mojo)
comptime VARIANTS_CAP_DEVSCAN = 2
#: the forest member's NEW words: the fixed head before the parameter slots (core/forest_member_run.mojo)
comptime FM_HEAD = 13
#: core/schema/xneighbors.json OneClassSVM's kind (the precomputed kernel and the weights rows of spec C30) and
#: PolynomialCountSketch's (kind 4): core/member_host_surface.mojo's words, moved unchanged
comptime XNEIGHBORS_HOST_KIND_OCSVM = 2
comptime XNEIGHBORS_HOST_KIND_PCS = 4
