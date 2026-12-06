# SPDX-License-Identifier: Apache-2.0
"""HDBSCAN's fit admission in the core (lane fam1-d, 2026-12-06): the two checks the public fit makes that lived only
in the Python adapter's RUN file (bindings/hdbscan_public_lifecycle_run.mojo `hdbscan_fit_rows`,
`hdbscan_epsilon_refused`), here byte for byte so the C, R and Mojo callers are refused in the same words, at the same
point, as the Python door. Typed Mojo only: no Python, no adapter import.

Where each runs (the Python door's order, bindings/hdbscan_fit_boundary_pack.mojo `hdbscan_fit`): X is admitted,
then `hdbscan_fit_rows` (at least two rows), then the parameters (core/schema/hdbscan.json, stage fit_xy;
cluster_selection_epsilon's range is `hdbscan_epsilon_refused`, which the schema's number range states with the same
text). Both run once per fit, outside every loop.

THE PYTHON ADAPTER KEEPS ITS COPY FOR NOW (fam1-common.md: nothing under bindings/ changes in this pass): the Python
pass makes bindings/hdbscan_public_lifecycle_run.mojo import these two and deletes its own (one body)."""
from std.math import isinf


def hdbscan_fit_rows(n: Int, d: Int) raises:
    """scikit-learn's check_array wording (ensure_min_samples=2): the mutual-reachability tree needs two points.
    Once per fit, after X's admission."""
    if n < 2:
        raise Error("Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", " + String(d)
                    + ")) while a minimum of 2 is required.")


def hdbscan_epsilon_refused(epsilon: Float64) -> Bool:
    """cluster_selection_epsilon outside scikit-learn's range (finite, >= 0; NaN is outside). The refusal text quotes
    the caller's value, so the caller raises it: "mojolearn HDBSCAN: cluster_selection_epsilon must be a finite
    number >= 0, got <repr> (scikit-learn's range)" (core/schema/hdbscan.json)."""
    return not (epsilon >= 0.0) or (isinf(epsilon) and epsilon > 0)
