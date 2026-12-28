# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The words of a warning that both an estimator's fit and a function raise: the determinant search of MinCovDet,
EllipticEnvelope, covariance.fast_mcd and Xdawn(estimator='mcd') (core/member_notice_text.mojo) and of
signal.covariances(estimator='mcd') (signal/cross_entry.mojo). A leaf: no import, no state; a String once per warning."""


def mcd_rose_text(count: Int) -> String:
    """scikit-learn's "Determinant has increased" (`_c_step`), for the `count` searches of one fit it happened in."""
    return ("Determinant has increased; this should not happen: log(det) > log(previous_det) in " + String(count)
            + " of the searches. You may want to try with a higher value of support_fraction.")
