# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one wording of a non-finite input refusal, in a module with no
imports, so a provider door can raise it without importing the whole
admission path (lane m3-linalg-and-housekeeping, 2026-11-09). The refusals
of a deferred finite status word and of a device fold's status words live
here too, so a Python-free RUN module raises them with the same text. Moved
from bindings/admitted_finite_wording.mojo to core/ (lane doorsplit-linear,
2026-11-11); that file, bindings/admitted_input_unpack.mojo and
bindings/device_rows_door.mojo re-export these names."""


#: THE NESTED FINITE PROOF (lane typed-core-L7, wave 4h; moved here from ensemble/ensemble_member.mojo, lane
#: w4-core-owed, so the C door maps it without importing the META member): the error text of a META fit under
#: MEMBER_X_UNTESTED whose X (or float y) holds a NaN or an infinity: this prefix, the nested member's index, one space,
#: "X" or "y". The boundary maps it (`meta_nonfinite_member`) to scikit-learn's words in THAT nested estimator's name.
comptime META_NONFINITE = "mojolearn META nonfinite member "


def meta_nonfinite_member(text: String) -> Tuple[Int, String]:
    """The nested member index and the refused name ("X" / "y") of a `META_NONFINITE` error text;
    (-1, "") for any other text (the caller re-raises it)."""
    var at = text.find(META_NONFINITE)
    if at < 0:
        return (-1, String(""))
    var rest = String(text[byte=at + String(META_NONFINITE).byte_length():])
    var space = rest.find(" ")
    if space <= 0:
        return (-1, String(""))
    try:
        var index = Int(String(rest[byte=:space]))
        return (index, String(rest[byte=space + 1:]))
    except:
        return (-1, String(""))


def admitted_rows_range_refusal(base_rows: Int) -> String:
    """The ONE refusal text of a row index outside its base: a DeviceRows fold, a fold's row index or a resident
    scope's rows, at the admission's gather (core/admitted_rows_plan.mojo), a device fold's status word
    (`door_rows_refuse` below) and every member gather (x_prep/prep_member.mojo, x_prep/prep_x_record.mojo,
    core/seq_member_rows.mojo, x_prep/select_member.mojo, x_decomp/member_store.mojo). Those member gathers carried
    their own copies, "a row index is out of range for X's (y's) N rows", which dropped the words the public refusal
    kept since the admission's form (lane TFIX2-OWNERS: test_maxabs / test_robust_scaler_native_transport
    "index out of range"; audit lane AUDIT-T2OWNERS moved it here, the import-free refusals module, so the two
    copies of the admission's text became this one). Built on the refusal path only."""
    return "IndexError: DeviceRows row index out of range for a base of " + String(base_rows) + " rows"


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
        raise Error(admitted_rows_range_refusal(base_rows))
    if finite_word != 0:
        raise Error(admitted_finite_wording(est))
