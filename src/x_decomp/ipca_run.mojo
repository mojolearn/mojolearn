# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN pieces of bindings/ipca_native.mojo. Typed Mojo only, no Python
import (tools/python_free_dirs.sh); moved unchanged (lane rs-decomposition,
2026-11-12). Lane typed-core-L1 wave 2 (2026-12-04): the batch size, the prior-state read and the width refusals the
door (bindings/ipca_native_door.mojo) and the member (core/xdecomp_member.mojo) each wrote, once, on typed words."""


# `_state_name` (the resident state's field names, built as a String per read) is gone: the door reads its held keys
# (bindings/ipca_native_door.mojo `_state_key`, same order) (lane typed-core-L1 wave 2).


def ipca_batch_size(given: Bool, requested: Int, cols: Int) -> Int:
    """batch_size (`given` False: None) or five rows per feature, as scikit-learn's IncrementalPCA."""
    return requested if given else 5 * cols


def ipca_reads_previous(seen: Int) -> Bool:
    """partial_fit merges the stored state only after a batch was seen."""
    return seen > 0


def ipca_check_features(fitted: Int, cols: Int) raises:
    """transform: X's width against n_features_in_ (scikit-learn's words)."""
    if cols != fitted:
        raise Error("X has " + String(cols) + " features, but IncrementalPCA is expecting " + String(fitted))


def ipca_check_inverse(cols: Int, count: Int) raises:
    """inverse_transform: Z's width against the component count (the x_decomp gemm's words)."""
    if cols != count:
        raise Error("x_decomp: gemm inner dimensions " + String(cols) + " and " + String(count) + " differ")
