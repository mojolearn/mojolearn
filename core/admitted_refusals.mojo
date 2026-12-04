# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one wording of a non-finite input refusal, in a module with no
imports, so a provider door can raise it without importing the whole
admission path (lane m3-linalg-and-housekeeping, 2026-11-09). The refusals
of a deferred finite status word and of a device fold's status words live
here too, so a Python-free RUN module raises them with the same text. Moved
from bindings/admitted_finite_wording.mojo to core/ (lane doorsplit-linear,
2026-11-11); that file, bindings/admitted_input_unpack.mojo and
bindings/device_rows_door.mojo re-export these names."""


def admitted_finite_wording(est: String, name: String = "X") -> String:
    """scikit-learn's wording of the non-finite refusal, the ONE text every
    door raises (admitted_finite_refuse, and a family door's cast verdict
    through `admit_family_meta(..., refusal=...)`)."""
    return "Input " + name + " contains NaN or infinity (" + est + ")."


def admitted_finite_refuse(status: Int, est: String, name: String = "X") raises:
    """The refusal of a deferred finite test: `status` is the word the
    kernel entry returned (core/admitted_finite_status.mojo; 0 = every word
    finite). Raises scikit-learn's wording, as admit_x would have."""
    if status != 0:
        raise Error(admitted_finite_wording(est, name))


def admitted_entry_nonfinite(text: String, name: String) -> Bool:
    """True when `text` is a kernel entry's own refusal of a non-finite
    `name` ("X" or "y"): the x_linear fit's "mojolearn: X contains NaN or
    infinity", the forest's "X contains NaN or infinity; the forest has no
    missing-value arm", IsolationForest's "mojolearn IsolationForest: X
    contains NaN or infinity" and the resident forest's "resident forest
    requires finite Float32 values" (X only). The admission's own wording
    ("Input X contains ...") is not an entry's: it is left as it is. Moved
    here from bindings/admitted_input_run.mojo `_entry_nonfinite` (lane
    typed-core-L7, wave 4j) so the META member maps a nested entry's refusal
    to its nested member's index (core/ensemble_member.mojo `_fit_set`)."""
    if text.startswith("Input ") or text.startswith("ValueError: Input "):
        return False
    if name == "X" and "resident forest requires finite Float32 values" in text:
        return True
    return (name + " contains NaN or infinity") in text and "metrics" not in text


def door_rows_refuse(finite_word: Int, range_word: Int, est: String, base_rows: Int) raises:
    """The refusal of a fold a device entry gathered (core/msel_device_x.mojo
    status words, 0 = clear): an index out of range (IndexError) or a NaN /
    infinity, in admit_x's wording."""
    if range_word != 0:
        raise Error("IndexError: DeviceRows row index out of range for a base of " + String(base_rows) + " rows")
    if finite_word != 0:
        raise Error(admitted_finite_wording(est))
