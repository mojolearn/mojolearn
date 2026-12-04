# SPDX-License-Identifier: Apache-2.0
"""RUN pieces of bindings/tsvd_native.mojo: the minimum-shape refusal text. Typed Mojo only, no Python
import (tools/python_free_dirs.sh); moved unchanged (lane rs-decomposition,
2026-11-12)."""


def _too_small(rows: Int, cols: Int) -> String:
    # scikit-learn's check_array wording for a block below 2 x 2.
    if rows < 2:
        return ("Found array with " + String(rows) + " sample(s) (shape=(" + String(rows) + ", " + String(cols)
                + ")) while a minimum of 2 is required by TruncatedSVD.")
    return ("Found array with " + String(cols) + " feature(s) (shape=(" + String(rows) + ", " + String(cols)
            + ")) while a minimum of 2 is required by TruncatedSVD.")


def tsvd_component_count(given: Bool, requested: Int, rows: Int, cols: Int) raises -> Int:
    """`_component_count` (lane typed-core-L1, 2026-12-04, from the door's UNPACK): n_components (`given` False: None,
    the smaller dimension) in [1, cols]."""
    var value = requested if given else min(rows, cols)
    if value < 1 or value > cols:
        raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(value))
    return value


def tsvd_normalizer_check(name: String) raises:
    """power_iteration_normalizer's admitted words ('' for a non-str value, which no word matches); the randomized
    fit and the CSR fit each wrote this refusal (lane typed-core-L1)."""
    if name != "auto" and name != "QR" and name != "LU" and name != "none":
        raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
