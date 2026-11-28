# SPDX-License-Identifier: Apache-2.0
# Which compiled door owns a `classical_native_call` operation (2026-11-07
# host split; docs/build/HOT_GROUPS.md section 6). A leaf: the classical owner
# (bindings/classical_native.mojo) reads it without importing the doors it
# forwards to (bindings/classical_trees_door.mojo,
# bindings/classical_family_door.mojo), which keeps their code out of its
# compile.

# bw2-classical (2026-11-20): the doors' connection-context keys
# ("classical_trees_door", "classical_family_door") are held keys of
# bindings/classical_keys_unpack.mojo (a str was built per forwarded call),
# and every exact name the tree door serves is a leaf of
# bindings/operation_names_classical.mojo, resolved by one table lookup. What
# is left here is the route of a name the table does not hold: the prefixes.
from bindings.operation_names_trees import (
    TREES_FIRST_PUBLIC_META, TREES_END_PUBLIC_META, TREES_FIRST_EXPLAINER, TREES_END_EXPLAINER,
    TREES_FIRST_AGNOSTIC, TREES_END_AGNOSTIC, TREES_FIRST_LATE, TREES_OPN_TREES_BAGGING_MEMBERS,
    TREES_OPN_TREES_BAGGING_MEMBERS_SET, TREES_FIRST_PUBLIC_BOOST, TREES_END_PUBLIC_BOOST,
    TREES_OPN_TREES_BOOST_SCORE, TREES_FIRST_BOOST, TREES_END_BOOST, TREES_FIRST_META, TREES_END_META,
)
from bindings.operation_names_classical import (
    CLASSICAL_OPN_HOST_ARCHIVE_PREDICT, CLASSICAL_OPN_HOST_ARCHIVE_PREDICT_PROBA, CLASSICAL_OPN_HOST_ARCHIVE_MODEL,
    CLASSICAL_OPN_HOST_ARCHIVE_LOAD, CLASSICAL_OPN_HOST_ARCHIVE_CLASSICAL_MODEL, CLASSICAL_OPN_HOST_ARCHIVE_FORMAT,
)



def classical_trees_operation(operation: String) -> Bool:
    """Whether a string operation the operation table does not hold belongs
    to the tree door: the prefixes it forwards by name (its exact names are
    all in the table)."""
    return (operation.startswith("host_infer_") or operation.startswith("trees_")
            or operation.startswith("host_tree_"))


def classical_family_operation(operation: String) -> Bool:
    """Whether a string operation belongs to the family door."""
    return operation.startswith("family_")


# The composition door (lane host-split-1, 2026-11-28). The estimators that
# hold a member of ANY family (Voting*, Stacking*, MultiOutput*, OneVsRest,
# CalibratedClassifierCV, Bagging*, AdaBoost*, the KernelExplainer and
# PermutationExplainer) and the archive readers that restore any estimator
# were operations of the tree door, so the trees host's closure held every
# family. Their operations are served by bindings/classical_composition_door.mojo
# in `_mojolearn_runtime_composition_host` (context key
# "classical_composition_door"): the same owners, moved whole. Which
# operation is one of them is decided here from its leaf code, by range tests
# on the constants of bindings/operation_names_trees.mojo and
# bindings/operation_names_classical.mojo (no name compare).
# WHEN THEY RUN (lanes family-host-split-1 and composition-state-1, 2026-11-28):
# `classical_composition_trees_leaf` runs once per process, when the operation
# table is built (bindings/native_operation_codes.mojo `OperationTable.doors`,
# OP_DOOR_COMPOSITION); the classical door and the composition door read that
# stored word on a call. `classical_composition_classical_leaf` (the archive
# readers, two compares) also runs once per process there, for the `sent` column (lane sc-hotpath-fix-1: the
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


@always_inline
def classical_composition_classical_leaf(leaf: Int) -> Bool:
    """Whether a leaf of bindings/operation_names_classical.mojo is the
    composition door's: the host archive readers that restore any estimator
    (`host_archive_predict`, `host_archive_predict_proba`, `host_archive_model`,
    `host_archive_load`, `host_archive_classical_model`) and the one that reads
    a saved file's format tag (`host_archive_format`). Two integer compares."""
    comptime assert CLASSICAL_OPN_HOST_ARCHIVE_PREDICT_PROBA == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT + 1, "classical leaves: the archive readers are one block"
    comptime assert CLASSICAL_OPN_HOST_ARCHIVE_MODEL == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT + 2, "classical leaves: the archive readers are one block"
    comptime assert CLASSICAL_OPN_HOST_ARCHIVE_LOAD == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT + 3, "classical leaves: the archive readers are one block"
    comptime assert CLASSICAL_OPN_HOST_ARCHIVE_CLASSICAL_MODEL == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT + 4, "classical leaves: the archive readers are one block"
    comptime assert CLASSICAL_OPN_HOST_ARCHIVE_FORMAT == CLASSICAL_OPN_HOST_ARCHIVE_PREDICT + 5, "classical leaves: the archive readers are one block"
    return leaf >= CLASSICAL_OPN_HOST_ARCHIVE_PREDICT and leaf <= CLASSICAL_OPN_HOST_ARCHIVE_FORMAT


def classical_composition_operation(operation: String) -> Bool:
    """Whether a string operation the operation table does not hold belongs
    to the composition door: the prefixes its owners forward by name, for
    their own unknown-operation text (their exact names are all in the
    table). Tested before `classical_trees_operation`, whose `trees_` prefix
    covers these."""
    return (operation.startswith("trees_public_meta_") or operation.startswith("trees_agnostic_")
            or operation.startswith("trees_public_boost_") or operation.startswith("trees_boost_")
            or operation.startswith("trees_meta_"))
