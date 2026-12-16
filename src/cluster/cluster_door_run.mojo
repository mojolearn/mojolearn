# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# RUN part of the x_cluster query door: typed Mojo only (no Python imports).
# The operation classification and the refusals that compare numbers; the
# queries (MiniBatchKMeans / BisectingKMeans predict, transform, score;
# MeanShift and AffinityPropagation predict; the bisection tree descent) run
# through the held x_cluster member state (bindings/member_xcluster_public_door.mojo).
# UNPACK helpers: bindings/cluster_public_native_unpack.mojo; PACK and the
# operator: bindings/cluster_public_native_pack.mojo.
from core.operation_names_xc import XC_OPN_FAMILY_XC_VARIANTS_PREDICT, XC_OPN_FAMILY_XC_VARIANTS_SCORE


# ----------------------------------------------------------- classification
def cluster_query_variants(operation: Int) -> Bool:
    """`operation` is one of the three centers queries of `_CentersMixin`."""
    return operation >= XC_OPN_FAMILY_XC_VARIANTS_PREDICT and operation <= XC_OPN_FAMILY_XC_VARIANTS_SCORE


# TOMBSTONE: XC_RES_PREDICT / XC_RES_SCORE / XC_RES_TRANSFORM (here), cluster_query_kind, cluster_query_request and
# cluster_resident_bytes (the `_CentersMixin` door's query kind, request and resident-table size) deleted by lane
# typed-core-L4 wave 4f: the x_cluster member builds VariantsQueryRequest itself and keeps its resident centers per
# state (x_cluster/resident.mojo keeps its own XC_RES_*); recoverable at its parent commit.


# ---------------------------------------------------------------- refusals
def cluster_features_text(d: Int, owner: String, fitted: Int) -> String:
    """`_XCluster._input_like_fit`: the feature-count refusal."""
    return "mojolearn: X has " + String(d) + " features, " + owner + " was fitted with " + String(fitted)


def cluster_node_words(byte_count: Int) raises -> Int:
    """The bisection tree's int32 word count from its C-order byte length."""
    if byte_count % 4 != 0:
        raise Error("ValueError: bytes length not a multiple of item size")
    return byte_count // 4


def cluster_unknown_operation(operation: String) raises:
    """A `family_xc_*` name the operation table does not hold (the shells
    pass table names only): the text the name chain raised."""
    raise Error("RuntimeError: unknown x_cluster operation " + operation)


def cluster_unknown_code(operation: Int) raises:
    raise Error("RuntimeError: unknown x_cluster operation code " + String(operation))


# TOMBSTONE: cluster_bisect_request (the BisectingKMeans door's tree-descent request) deleted by lane typed-core-L4
# wave 4e: the x_cluster member builds BisectPredictRequest itself; recoverable at its parent commit.
