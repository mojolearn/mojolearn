# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE USER'S WORDS FOR A FITTED STATE THAT CANNOT BE COPIED, a LEAF (audit w934a, 2026-12-26): a fitted estimator handed to
a meta-estimator, and a set_params of a fitted one, copy the fit block by block, and a member that cannot take its blocks
refuses in the words of the internal member interface ("member ABI: a fingerprint-kernel SVC state imports its fitted
fingerprint rows (block FAMILY+7, by name) before MEMBER_IMPORT_DONE ..."). Those words reached the user. Read on a refusal
only: a copy that works calls nothing here. No state; it imports nothing."""

comptime _INTERNAL: StaticString = "member ABI: "


def state_copy_reason(reason: String) -> String:
    """`reason`, a refused copy of a fitted state, as the user can read it: a refusal in the user's own words stands; an
    internal one loses its prefix, and that of a fingerprint kernel, whose rows no copy holds, says so."""
    var cut = reason.find(_INTERNAL)
    if cut < 0:
        return reason.copy()
    if reason.find("fingerprint") >= 0:
        return String("its fit reads the fingerprint rows it was given, which a copy does not hold")
    return String(reason[byte=cut + _INTERNAL.byte_length():])


def state_copy_refusal(holder: String, name: String, reason: String) -> String:
    """The refusal of `holder`, which copies the fitted `name` it is given, for the member's `reason`; a reason in the
    user's own words is raised as it is."""
    if reason.find(_INTERNAL) < 0:
        return reason.copy()
    return ("NotImplementedError: mojolearn: " + holder + " copies the fitted " + name + " it is given, and this " + name
            + " cannot be copied with its fit: " + state_copy_reason(reason) + "; use the fitted " + name
            + " itself, or give one fitted with other parameters")
