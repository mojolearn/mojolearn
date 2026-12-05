# SPDX-License-Identifier: Apache-2.0
# The `family_cfa_*` operation names of the classical owner's code table
# (bindings/native_operation_codes.mojo reads this file once per process, at
# table fill; lane bw2-core, 2026-11-20). A leaf: no Python, no imports of an
# owner.
#
# CODED (lane bw2-cluster, the form of bindings/operation_names_gp.mojo): each
# name has a leaf code, numbered by sub-owner so each prefix test of the
# owner's chain is one range test: MiniBatchKMeans 0-1, BisectingKMeans 2, the centers fits 3-4, MeanShift 5-6,
# OPTICS 7-8, AffinityPropagation 9-10 (11, HDBSCAN's parallel-plan fit, retired by lane MG2: never reused).
# The family door resolves a caller's str to the code with ONE dictionary
# lookup and never builds the name; a name this file does not hold keeps
# its String, for its unchanged error text only. A constant is
# `CFA_OPN_<operation name, upper case>`, the form
# tools/boundary_keys_plain.py reads back as the name.

comptime CFA_OPN_FAMILY_CFA_MBK_FIT = 0
comptime CFA_OPN_FAMILY_CFA_MBK_PARTIAL_FIT = 1
comptime CFA_OPN_FAMILY_CFA_BISECT_FIT = 2
comptime CFA_OPN_FAMILY_CFA_FIT_PREDICT = 3
comptime CFA_OPN_FAMILY_CFA_FIT_TRANSFORM = 4
comptime CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT = 5
comptime CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT_PREDICT = 6
comptime CFA_OPN_FAMILY_CFA_OPTICS_FIT = 7
comptime CFA_OPN_FAMILY_CFA_OPTICS_FIT_PREDICT = 8
comptime CFA_OPN_FAMILY_CFA_AP_FIT = 9
comptime CFA_OPN_FAMILY_CFA_AP_FIT_PREDICT = 10
# TOMBSTONE (lane MG2, 2026-12-04): CFA_OPN_FAMILY_CFA_HDBSCAN_FIT = 11 ("family_cfa_hdbscan_fit") deleted with its
# branch in bindings/cluster_fit_public_native_pack.mojo; recoverable at 8833f01521.
# lane sc-stats-1 (2026-11-28): Harmony 12-13 (bindings/harmony_native_door.mojo)
comptime CFA_OPN_FAMILY_CFA_HARMONY_FIT = 12
comptime CFA_OPN_FAMILY_CFA_HARMONY_FIT_TRANSFORM = 13
# lane flowsom-1 (2026-11-29): SelfOrganizingMap 14-15, FlowSOM 16-17 (bindings/flowsom_native_door.mojo), tested
# after every older code
comptime CFA_OPN_FAMILY_CFA_SOM_FIT = 14
comptime CFA_OPN_FAMILY_CFA_SOM_FIT_PREDICT = 15
comptime CFA_OPN_FAMILY_CFA_FLOWSOM_FIT = 16
comptime CFA_OPN_FAMILY_CFA_FLOWSOM_FIT_PREDICT = 17

def operation_names_cfa(mut names: List[String], mut leaves: List[Int]):
    """Straight-line appends, once per process."""
    names.append("family_cfa_ap_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_AP_FIT)
    names.append("family_cfa_ap_fit_predict")
    leaves.append(CFA_OPN_FAMILY_CFA_AP_FIT_PREDICT)
    names.append("family_cfa_bisect_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_BISECT_FIT)
    names.append("family_cfa_fit_predict")
    leaves.append(CFA_OPN_FAMILY_CFA_FIT_PREDICT)
    names.append("family_cfa_fit_transform")
    leaves.append(CFA_OPN_FAMILY_CFA_FIT_TRANSFORM)
    names.append("family_cfa_harmony_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_HARMONY_FIT)
    names.append("family_cfa_harmony_fit_transform")
    leaves.append(CFA_OPN_FAMILY_CFA_HARMONY_FIT_TRANSFORM)
    names.append("family_cfa_mbk_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_MBK_FIT)
    names.append("family_cfa_mbk_partial_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_MBK_PARTIAL_FIT)
    names.append("family_cfa_meanshift_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT)
    names.append("family_cfa_meanshift_fit_predict")
    leaves.append(CFA_OPN_FAMILY_CFA_MEANSHIFT_FIT_PREDICT)
    names.append("family_cfa_optics_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_OPTICS_FIT)
    names.append("family_cfa_optics_fit_predict")
    leaves.append(CFA_OPN_FAMILY_CFA_OPTICS_FIT_PREDICT)
    # lane flowsom-1 (2026-11-29)
    names.append("family_cfa_som_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_SOM_FIT)
    names.append("family_cfa_som_fit_predict")
    leaves.append(CFA_OPN_FAMILY_CFA_SOM_FIT_PREDICT)
    names.append("family_cfa_flowsom_fit")
    leaves.append(CFA_OPN_FAMILY_CFA_FLOWSOM_FIT)
    names.append("family_cfa_flowsom_fit_predict")
    leaves.append(CFA_OPN_FAMILY_CFA_FLOWSOM_FIT_PREDICT)
