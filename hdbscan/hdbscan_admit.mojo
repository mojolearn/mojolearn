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
pass makes bindings/hdbscan_public_lifecycle_run.mojo import these two and deletes its own (one body).

THE QUERIES (lane M-HDB, pass 3, 2026-12-06): `approximate_predict`, `membership_vector` and
`all_points_membership_vectors` are served by the C library as queries of a fitted HDBSCAN state
(hdbscan/hdbscan_member.mojo "THE C FORM"). Their refusals lived only in the Python adapter
(bindings/hdbscan_public_lifecycle_run.mojo `hdbscan_batch_size`, `hdbscan_query_width`, `hdbscan_query_neighbors`;
bindings/hdbscan_public_lifecycle_pyapi_unpack.mojo:280, :283 the not-fitted and no-prediction-data texts), here
byte for byte; the Python pass makes the door import them and deletes its copies (one body). The query warning
"no defined clusters" (the door's `metric_warn`, :307) is a member NOTICE on the C path (`HDBSCAN_NOTICE_NO_CLUSTERS`).
Every check runs once per public call, outside every loop."""
from std.math import isinf
from core.admitted_refusals import admitted_finite_wording
from core.host_finite_scan import host_all_finite_f32

#: The query notice code (core/member_notices.mojo's numbering, reserved there by the wiring of lane M-HDB): an
#: `approximate_predict` of a clusterer that found no cluster. Its words and class are the door's UserWarning
#: (bindings/hdbscan_public_lifecycle_pyapi_unpack.mojo:306-307), `HDBSCAN_NO_CLUSTERS_TEXT`.
comptime HDBSCAN_NOTICE_NO_CLUSTERS = 21
comptime HDBSCAN_NO_CLUSTERS_TEXT = (
    "Clusterer does not have any defined clusters, new data will be automatically predicted as outliers.")
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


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


def hdbscan_fit_finite(x: Int, n: Int, d: Int, est: String) raises:
    """The public fit's non-finite refusal of X (the Python door's `classical_check_x`, scikit-learn's wording,
    core/admitted_refusals.mojo `admitted_finite_wording`): one parallel scan of the n x d float32 words at `x`, once
    per fit. For the C door's admission (core/member_host_surface.mojo `member_host_admit`, family HDBSCAN, FIT:
    lane M-HDB's SHARED NEED), where the Python door makes it: first, before the rows and the parameters."""
    if n > 0 and d > 0 and not host_all_finite_f32(_F32P(unsafe_from_address=x), n * d):
        raise Error(admitted_finite_wording(est, "X"))


def hdbscan_query_not_fitted(method: String) -> String:
    """A query of a clusterer that was never fitted (bindings/hdbscan_public_lifecycle_pyapi_unpack.mojo:280)."""
    return "mojolearn " + method + ": this HDBSCAN instance is not fitted yet; call fit first"


def hdbscan_query_no_prediction_data(method: String) -> String:
    """A query of a clusterer fitted without prediction_data=True (bindings/hdbscan_public_lifecycle_pyapi_unpack.mojo
    :283, cuML's refusal)."""
    return ("mojolearn " + method + ": Prediction data not yet generated. Fit with HDBSCAN(prediction_data=True); "
        + "cuML refuses the same call the same way (hdbscan.pyx:1104-1108)")


def hdbscan_query_batch(method: String, batch: Int) raises:
    """`batch_size` of membership_vector / all_points_membership_vectors (bindings/hdbscan_public_lifecycle_run.mojo
    `hdbscan_batch_size`). Its int-type refusal is the schema's (core/schema/hdbscan.json, the method's params)."""
    if batch <= 0:
        raise Error("mojolearn " + method + ": batch_size must be > 0, got " + String(batch))


def hdbscan_query_finite(x: Int, rows: Int, d: Int) raises:
    """The points' non-finite refusal (the door admits points_to_predict with `finite=True`:
    bindings/admitted_family_door.mojo `admit_family_cast`, "Input <name> contains NaN or infinity"): one parallel
    scan, once per query."""
    if rows > 0 and d > 0 and not host_all_finite_f32(_F32P(unsafe_from_address=x), rows * d):
        raise Error("Input points_to_predict contains NaN or infinity")


def hdbscan_query_width(method: String, d: Int, columns: Int) raises:
    """The points' feature count against the fit's (bindings/hdbscan_public_lifecycle_run.mojo
    `hdbscan_query_width`)."""
    if d != columns:
        raise Error("mojolearn " + method + ": points_to_predict has " + String(d) + " features, the clusterer was fit on "
            + String(columns))


def hdbscan_query_neighbors(neighbors: Int, rows: Int) raises:
    """min_samples (or min_cluster_size) against the training rows (bindings/hdbscan_public_lifecycle_run.mojo
    `hdbscan_query_neighbors`)."""
    if neighbors < 1 or neighbors > rows:
        raise Error("ValueError: HDBSCAN min_samples must fit its training row count")
