# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE USER'S WORDS FOR A FITTED STATE THAT CANNOT BE COPIED OR LOADED, a LEAF (audit w934a, 2026-12-26): a fitted
estimator handed to a meta-estimator, and a set_params of a fitted one, copy the fit block by block, and a member that
cannot take its blocks refuses as an error of the library ("mojolearn: internal error (please report it): a fitted KMeans
state needs its centers and scalars blocks"). In a copy, and in the load of a damaged model file, that is not what
happened, so the reason is given without those words. The same for a fitted attribute the member keeps no array for and
for a fit handed an argument its method does not take (`state_attribute_refusal`, `state_refused_argument`). Read on a
refusal only: a copy, a load, a read or a fit that works calls nothing here. No state; it imports nothing."""

#: how every refusal of the library's own invariants starts (the members' `raise` lines write it out)
comptime _INTERNAL: StaticString = "mojolearn: internal error (please report it): "
#: how a member refuses the words, blocks and queries that a direct caller of the C functions mojolearn_member_* gives it
#: (the members' `raise` lines write it out). In a load or a copy no caller gave them: the file or the fitted state did
comptime _RAW: StaticString = "ValueError: mojolearn core C API: mojolearn_member_*: "
#: a fingerprint-kernel SVC's import without its rows (svm/kernel_svm_member.mojo `_import`), which no copy holds
comptime _ROWS: StaticString = "needs the fingerprint rows it was fitted on"


def _of_member(reason: String) -> Bool:
    """`reason` starts as a member's refusal of the words or blocks it was handed, not as one in the user's own words."""
    return reason.find(_INTERNAL) >= 0 or reason.find(_RAW) >= 0


def state_copy_reason(reason: String) -> String:
    """`reason`, a refused copy of a fitted state, as the user can read it: a refusal in the user's own words stands; an
    internal one loses its prefix, and that of a fingerprint kernel, whose rows no copy holds, says so."""
    if reason.find(_ROWS) >= 0:
        return String("its fit reads the fingerprint rows it was given, which a copy does not hold")
    var cut = reason.find(_INTERNAL)
    var prefix = _INTERNAL.byte_length()
    if cut < 0:
        cut = reason.find(_RAW)
        prefix = _RAW.byte_length()
    if cut < 0:
        return reason.copy()
    return String(reason[byte=cut + prefix:]).replace(" member ", " ").replace(" member's ", "'s ")


def state_copy_refusal(holder: String, name: String, reason: String) -> String:
    """The refusal of `holder`, which copies the fitted `name` it is given, for the member's `reason`; a reason in the
    user's own words is raised as it is."""
    if not _of_member(reason) and reason.find(_ROWS) < 0:
        return reason.copy()
    return ("NotImplementedError: mojolearn: " + holder + " copies the fitted " + name + " it is given, and this " + name
            + " cannot be copied with its fit: " + state_copy_reason(reason) + "; use the fitted " + name
            + " itself, or give one fitted with other parameters")


def state_load_refusal(name: String, reason: String) -> String:
    """The refusal of a model file (or a state blob) of a fitted `name` whose arrays the member did not take, for the
    member's `reason`; a reason in the user's own words is raised as it is."""
    if not _of_member(reason):
        return reason.copy()
    return ("ValueError: mojolearn: the saved " + name + " cannot be loaded: the file is damaged, or was saved by another "
            + "version of Mojolearn (" + state_copy_reason(reason) + ")")


#: how the refusal of an attribute that the member keeps no array for ends: core/member_digest.mojo refuses the digest on
#: it, where an attribute the class does not have for a fit is left out
comptime ATTRIBUTE_NOT_KEPT: StaticString = ": this fit does not keep it"


def state_refused_argument(reason: String) -> Bool:
    """`reason` is a member's refusal of a word, a block, a query or an array it was handed: written for a caller of the C
    functions mojolearn_member_*, so a caller of a named method or attribute is told something else."""
    return reason.find(_RAW) >= 0


def state_attribute_refusal(name: String, attribute: String, reason: String) -> String:
    """The refusal of a read of the fitted attribute `attribute` of a `name` whose member answered `reason`: Python's
    AttributeError where the member has no such block (the number of a block means nothing to the user of an
    attribute); a reason in the user's own words (not fitted yet, an attribute another setting keeps) is raised as it
    is, and so is an error of the library."""
    if not state_refused_argument(reason):
        return reason.copy()
    return "AttributeError: '" + name + "' object has no attribute '" + attribute + "'" + String(ATTRIBUTE_NOT_KEPT)
