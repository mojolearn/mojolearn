# SPDX-License-Identifier: Apache-2.0
"""THE ROUTES OF THE PROBABILISTIC FAMILIES: NaiveBayes (9), Discriminant (10), Gp (23). Moved unchanged from
core/member_route_rows_fam2b.mojo (lane fam2-b's rows; its module note documents each row and the cost) by lane
split-build round 3, 2026-12-08, so the split C library can hold them in their own unit (the kernel unit measured 12.0
GiB with all six). core/member_route_resolve.mojo dispatches here exactly as to fam2b:

    if fam2bp_route_serves(family):
        return _with_kind(fam2bp_route(family, device, mode, vendor), kind)

`fam2bp_route` has `member_route`'s signature and meaning and runs the request rule itself (as fam2b does).
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_GP
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# NaiveBayes, Discriminant
from core.naive_bayes_member import naive_bayes_member_v2, naive_bayes_route_image_flags
from core.discriminant_member import discriminant_member_v2
# the prep stack's entries (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import (
    seam_xp_transport_host, seam_xp_transport_device, seam_scaler_native_host, seam_scaler_native_device,
    seam_prep_program_host, seam_prep_program_device,
)
from x_prep.transport_abi import XP_OP_COUNT
# Gp (GaussianProcessRegressor, GaussianProcessClassifier)
from gaussian_process.gp_member import gp_member_v2
from gaussian_process.gp_native_provider import gp_native_v1
from gaussian_process.gp_native_host import GPHostKernels
from gaussian_process.gp_native_device import GPDeviceKernels
<<<<<<< HEAD
from gaussian_process.gp_native_api import GPDriver, GP_CAPABILITIES, GP_NATIVE_COUNT
from preprocessing.scaler_native_api import scaler_native_v1, prep_program_v1
from preprocessing.scaler_native_host import ScalerHostKernels
from preprocessing.scaler_native_device import ScalerDeviceKernels
from x_prep.prep_program_native_host import PrepProgramHostKernels
from x_prep.prep_program_native_device import PrepProgramDeviceKernels
=======
from core.gp_native_api import GPDriver, GP_CAPABILITIES, GP_NATIVE_COUNT
>>>>>>> origin/lane/split-build

#: The families this file routes, for the refusal words.
comptime FAM2BP_ROUTE_FAMILIES = "NaiveBayes (9), Discriminant (10), Gp (23)"


def fam2bp_route_serves(family: Int) -> Bool:
    """Whether `fam2bp_route` routes `family` (on either column)."""
    return family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT or family == MEMBER_FAMILY_GP


def _fam2bp_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The request rule (core/member_route_rule.mojo), in `member_route_refusal`'s order: device, vendor, mode;
    then a family this file does not route. "" when routed (fam2b's `_fam2b_refusal`, unchanged)."""
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not fam2bp_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of " + FAM2BP_ROUTE_FAMILIES)
    return String("")


def fam2bp_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member (one of FAM2BP_ROUTE_FAMILIES) on this library's column (fam2b's statements for
    these three families, unchanged)."""
    var refusal = _fam2bp_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    route.flags = 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
            route.entry = EntryRef(seam_xp_transport_host(), entry_ref_word(m, v, XP_OP_COUNT))
            route.flags = naive_bayes_route_image_flags[False]()
        else:
            route.entry = EntryRef(gp_native_v1[GPHostKernels], entry_ref_word(m, v, GP_NATIVE_COUNT))
            route.flags = GPDriver(route.entry.call).metadata(GP_CAPABILITIES)
            route.second = EntryRef(seam_scaler_native_host(), 0)
            route.third = EntryRef(seam_prep_program_host(), 0)
            route.has_second = True
            route.has_third = True
    else:
        if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
            route.entry = EntryRef(seam_xp_transport_device(), entry_ref_word(m, v, XP_OP_COUNT))
            route.flags = naive_bayes_route_image_flags[True]()
        else:
            route.entry = EntryRef(gp_native_v1[GPDeviceKernels], entry_ref_word(m, v, GP_NATIVE_COUNT))
            route.flags = GPDriver(route.entry.call).metadata(GP_CAPABILITIES)
            route.second = EntryRef(seam_scaler_native_device(), 0)
            route.third = EntryRef(seam_prep_program_device(), 0)
            route.has_second = True
            route.has_third = True
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        plan.member = MemberRef(EntryRef(naive_bayes_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_DISCRIMINANT:
        plan.member = MemberRef(EntryRef(discriminant_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(gp_member_v2, 0), 0)
    plan.route = route
    return plan^
