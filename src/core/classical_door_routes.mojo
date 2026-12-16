# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Which compiled door owns a `classical_native_call` operation (2026-11-07
# host split; docs/build/HOT_GROUPS.md section 6). A leaf: the classical owner
# (bindings/classical_native.mojo) reads it without importing the doors it
# forwards to (bindings/classical_trees_door.mojo,
# bindings/classical_family_door.mojo), which keeps their code out of its
# compile.

# bw2-classical (2026-11-20): the doors' keys are held keys of
# bindings/classical_keys_unpack.mojo (a str was built per forwarded call; lane
# family-door-1, 2026-11-28: they are the doors' export names in the shared
# host owner's namespace, no longer connection-context keys),
# and every exact name the tree door serves is a leaf of
# core/operation_names_classical.mojo, resolved by one table lookup. What
# is left here is the route of a name the table does not hold: the prefixes.
from core.operation_names_trees import (
    TREES_FIRST_PUBLIC_META, TREES_END_PUBLIC_META, TREES_FIRST_EXPLAINER, TREES_END_EXPLAINER,
    TREES_FIRST_AGNOSTIC, TREES_END_AGNOSTIC, TREES_FIRST_LATE, TREES_OPN_TREES_BAGGING_MEMBERS,
    TREES_OPN_TREES_BAGGING_MEMBERS_SET, TREES_FIRST_PUBLIC_BOOST, TREES_END_PUBLIC_BOOST,
    TREES_OPN_TREES_BOOST_SCORE, TREES_FIRST_BOOST, TREES_END_BOOST, TREES_FIRST_META, TREES_END_META,
)
from core.operation_names_classical import (
    CLASSICAL_TREES_FIRST, CLASSICAL_OPN_HOST_ARCHIVE_PREDICT, CLASSICAL_OPN_HOST_ARCHIVE_CLASSICAL_MODEL,
    CLASSICAL_OPN_HOST_INFER_SCORE_SAMPLES,
)



def classical_trees_operation(operation: String) -> Bool:
    """Whether a string operation the operation table does not hold belongs
    to the tree door: the prefixes it forwards by name (its exact names are
    all in the table)."""
    # `host_infer_*` left for the composition door (lane untangle-loads-2, 2026-12-02;
    # `classical_composition_operation`).
    return operation.startswith("trees_") or operation.startswith("host_tree_")


def classical_family_operation(operation: String) -> Bool:
    """Whether a string operation belongs to the family door."""
    return operation.startswith("family_")


# The composition door (lane host-split-1, 2026-11-28). The estimators that
# hold a member of ANY family (Voting*, Stacking*, MultiOutput*, OneVsRest,
# CalibratedClassifierCV, Bagging*, AdaBoost*, the KernelExplainer and
# PermutationExplainer) and the archive readers that restore any estimator
# were operations of the tree door, so the trees host's closure held every
# family. Their operations are served by bindings/classical_composition_door.mojo
# in `_mojolearn_runtime_composition_host` (door key
# "composition_native_call"): the same owners, moved whole. Which
# operation is one of them is decided here from its leaf code, by range tests
# on the constants of core/operation_names_trees.mojo and
# core/operation_names_classical.mojo (no name compare).
# WHEN THEY RUN (lanes family-host-split-1 and composition-state-1, 2026-11-28):
# `classical_composition_trees_leaf` runs once per process, when the operation
# table is built (core/native_operation_codes.mojo `OperationTable.doors`,
# OP_DOOR_COMPOSITION); the classical door and the composition door read that
# stored word on a call. `classical_composition_classical_leaf` (the host saved-model block, below;
# two compares) also runs once per process there, for the `sent` column (lane sc-hotpath-fix-1: the
# classical door tested it on every string call); the composition door still tests it for its own refusal. The
# boundary compile tests call both directly.
# DART* and RandomTreesEmbedding share the boost owner's file and operation
# names with Bagging* and AdaBoost* (the kind is read inside `boost_operation`),
# so their operations are composition operations too.


@always_inline
def classical_composition_trees_leaf(leaf: Int) -> Bool:
    """Whether a `trees_*` leaf (bindings/operation_names_trees.mojo) is the
    composition door's: the public meta lifecycle, the model-agnostic
    explainers, the bagging members, the public boost lifecycle, the boost
    score, the boost operations and the meta operations. At most six integer
    compares; OP_LEAF_NONE (-1) is not one."""
    # The ranges below are read as contiguous blocks of the leaf numbering.
    comptime assert TREES_END_PUBLIC_META == TREES_FIRST_EXPLAINER, "trees leaves: public meta ends where the explainers start"
    comptime assert TREES_END_EXPLAINER == TREES_FIRST_AGNOSTIC, "trees leaves: the explainers end where the agnostic explainers start"
    comptime assert TREES_END_AGNOSTIC == TREES_FIRST_LATE, "trees leaves: the agnostic explainers are the last early group"
    comptime assert TREES_OPN_TREES_BAGGING_MEMBERS_SET == TREES_OPN_TREES_BAGGING_MEMBERS + 1, "trees leaves: the bagging members are adjacent"
    comptime assert TREES_FIRST_PUBLIC_BOOST == TREES_OPN_TREES_BAGGING_MEMBERS + 2, "trees leaves: public boost follows the bagging members"
    comptime assert TREES_OPN_TREES_BOOST_SCORE == TREES_END_PUBLIC_BOOST, "trees leaves: the boost score follows public boost"
    comptime assert TREES_FIRST_BOOST == TREES_OPN_TREES_BOOST_SCORE + 1, "trees leaves: boost follows the boost score"
    comptime assert TREES_END_BOOST <= TREES_FIRST_META, "trees leaves: meta follows boost"
    if leaf < TREES_FIRST_PUBLIC_META:
        return False
    if leaf < TREES_END_PUBLIC_META:
        return True
    if leaf < TREES_FIRST_AGNOSTIC:
        # TreeExplainer: the tree door's.
        return False
    if leaf < TREES_END_AGNOSTIC:
        return True
    if leaf < TREES_OPN_TREES_BAGGING_MEMBERS:
        return False
    if leaf < TREES_END_BOOST:
        return True
    return leaf >= TREES_FIRST_META and leaf < TREES_END_META


# THE HOST SAVED-MODEL BLOCK IS THE COMPOSITION DOOR'S (lane untangle-loads-2, 2026-12-02). The classical leaves
# from CLASSICAL_TREES_FIRST on (core/operation_names_classical.mojo 26-48: KDE and IsolationForest host fits,
# the density constructor/save/digest, the generic host-model digest, the saved-model inference `archive_infer_*`
# and `archive_knn_*`, the `host_infer_*` names and the five archive readers) were the tree door's, so
# `_mojolearn_runtime_trees_host` compiled every family's host inference (kernel, projection, logistic, KDE,
# k-NN) and bindings/mojolearn/_host_common.py, imported by the explicit CPU model of EVERY family, connected the
# tree door: about 500 lanes of every family loaded the trees host (derive). They are served by
# bindings/classical_composition_door.mojo `_composition_leaf` in the shared composition host, which every
# such lane already loaded (the archive readers); the branches moved unchanged. The tree door keeps the
# `trees_*` and `host_tree_*` operations (tree code only).
@always_inline
def classical_composition_classical_leaf(leaf: Int) -> Bool:
    """Whether a leaf of bindings/operation_names_classical.mojo is the
    composition door's: the whole block from CLASSICAL_TREES_FIRST to the last
    classical leaf (the host saved-model operations, the `host_infer_*` names
    and the archive readers). Two integer compares, as before."""
    comptime assert CLASSICAL_OPN_HOST_ARCHIVE_PREDICT >= CLASSICAL_TREES_FIRST, "classical leaves: the archive readers are in the host block"
    comptime assert CLASSICAL_OPN_HOST_INFER_SCORE_SAMPLES >= CLASSICAL_OPN_HOST_ARCHIVE_CLASSICAL_MODEL, "classical leaves: host_infer_score_samples is the last host leaf"
    return leaf >= CLASSICAL_TREES_FIRST and leaf <= CLASSICAL_OPN_HOST_INFER_SCORE_SAMPLES


def classical_composition_operation(operation: String) -> Bool:
    """Whether a string operation the operation table does not hold belongs
    to the composition door: the prefixes its owners forward by name, for
    their own unknown-operation text (their exact names are all in the
    table). Tested before `classical_trees_operation`, whose `trees_` prefix
    covers these."""
    return (operation.startswith("trees_public_meta_") or operation.startswith("trees_agnostic_")
            or operation.startswith("trees_public_boost_") or operation.startswith("trees_boost_")
            or operation.startswith("trees_meta_") or operation.startswith("host_infer_"))
