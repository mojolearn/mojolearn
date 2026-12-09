# SPDX-License-Identifier: Apache-2.0
"""The NMF native table's operation count, a LEAF of the linalg stack on its own: it counts the table's operations
(NMF_MODE .. in x_decomp/nmf_native_api.mojo), not the init codes of x_decomp/nmf_words.mojo, so it does not share
their module (tools/ops/check_hand_numbers.py reads the NMF_ words of one module as one table)."""
#: the NMF native table's operation count (moved unchanged out of x_decomp/nmf_native_api.mojo, which
#: imports it back): the decomposition rows read it, not the solver
comptime NMF_NATIVE_COUNT = 5
