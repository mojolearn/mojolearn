# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTES OF THE MIXEDMODELS (48) AND BAYES (49) FAMILIES IN CORE (lane N-MIXBAYES, pass 3, 2026-12-06;
C_LIBRARY_PASS3_SPEC.md 5.1): for (family, device, numeric mode, vendor), the filled `MemberPlan` a member call needs,
with NO Python and NO image loaded by Python, on this library's column, or a refusal in words.

The resolver core/member_route_resolve.mojo calls `p3mixbayes_route` for a family `p3mixbayes_route_serves` answers
(the wiring lane's lines: the lane's RESULT, WIRING LINES); the request rule (device, mode, vendor) is
core/member_route_rule.mojo's, the same three refusals in the same order as `member_route_refusal`. The entries are
named at compile time, exactly the functions the Python images connect (the host image on the CPU column, the GPU
image on a GPU column):

  family (kinds)        CPU column                                      GPU column (one vendor, one mode)
  MIXEDMODELS 48        entry mixedmodels_native_v1 of                  mixedmodels_native_v1 of mixedmodels/native.mojo
  (GEE, MixedLM,        mixedmodels/host/native.mojo, word              (the device image `_mojolearn_x_mixedmodels`:
  MixedGLM; the six     MM_NATIVE_OPERATIONS (the table                 GEE on the device column, MixedLM / MixedGLM
  specifications)       "mojolearn.mixedmodels.v1" the doors connect:   and the reads as its table runs them), word
                        bindings/mixedmodels_route_door.mojo:29-33)     MM_NATIVE_OPERATIONS
  BAYES 49              no entry: the member runs bayes/run.mojo        bayes_native_v1 of bayes/native_entry.mojo (the
  (MCMC; the eight      `run_host` itself (the door's host column,      GPU image `_mojolearn_x_bayes`'s typed table,
  specifications)       bindings/bayes_mcmc_door.mojo `bayes_run`,      `x_bayes_native_api_v1`), word BAYES_NATIVE_COUNT
                        image None)

The member entry of each family (mixedmodels/mixedmodels_member.mojo `mixedmodels_member_v2`, bayes/bayes_member.mojo
`bayes_member_v2`) reads `route.entry` and `route.vendor` only. No kind changes a slot: one row per family, every
kind. No route word (the members read no image word).

THE COLUMNS: both families have their GPU images in every GPU column's groups (bindings/merged_groups.json: the
device groups hold `_mojolearn_x_mixedmodels` and `_mojolearn_x_bayes`, darwin_metal1 like every family GPU
binding), so no column refuses them. `fast`: a fast library compiles these same entries in fast mode (their tables'
slot names follow GLOBAL_NUMERIC_MODE); an identical library answers `fast` with its identical kernels
(core/member_route_rule.mojo).

THE GPU PATH: the device entries upload the member's host buffers themselves, once per call, as under the Python
doors; no host step is added and a family is never routed to a CPU entry on a GPU column.

Cost: resolution is a metadata operation (a few word writes), serial by nature, once per state at its construction.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word, entry_ref_unresolved
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_MIXEDMODELS, MEMBER_FAMILY_BAYES, MEMBER_FAMILIES_LIMIT, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal, member_route_column_name,
)
from core.member_route_rows import member_route_row_device
from mixedmodels.mixedmodels_member import mixedmodels_member_v2
from mixedmodels.plan import MM_NATIVE_OPERATIONS
from mixedmodels.host.native import mixedmodels_native_v1 as mixedmodels_native_host_v1
from mixedmodels.native import mixedmodels_native_v1 as mixedmodels_native_device_v1
from bayes.bayes_member import bayes_member_v2
from bayes.native_abi import BAYES_NATIVE_COUNT
from bayes.native_entry import bayes_native_v1

#: The families this file routes, for the resolver's refusal words (core/member_route_resolve.mojo
#: MEMBER_ROUTE_FAMILIES: the wiring lane appends this text there).
comptime P3MIXBAYES_ROUTE_FAMILIES = "MixedModels (48), Bayes (49)"


def p3mixbayes_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` on this library's column (the two families of the module note)."""
    return family == MEMBER_FAMILY_MIXEDMODELS or family == MEMBER_FAMILY_BAYES


def p3mixbayes_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """`member_route_refusal` for these families: the request rule's texts in its order (device, vendor, mode), ""
    when routed. No state, no call; the success path builds nothing."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if not p3mixbayes_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in this file (" + member_route_column_name() + "); routed here: "
            + P3MIXBAYES_ROUTE_FAMILIES)
    return String("")


@always_inline
def _host_slots(mut route: DeviceRoute, family: Int) raises:
    """The CPU column's slots (module note). Called only under `comptime if MEMBER_ROUTE_COLUMN_HOST`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_MIXEDMODELS:
        route.entry = EntryRef(mixedmodels_native_host_v1, entry_ref_word(m, v, MM_NATIVE_OPERATIONS))
    else:
        route.entry = entry_ref_unresolved()  # the member runs bayes/run.mojo `run_host` (route.vendor 0)


@always_inline
def _device_slots(mut route: DeviceRoute, family: Int) raises:
    """The GPU column's slots (module note). Called only under the `else` of `comptime if MEMBER_ROUTE_COLUMN_HOST`,
    in a GPU build (a host build would elaborate the device kernels)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_MIXEDMODELS:
        route.entry = EntryRef(mixedmodels_native_device_v1, entry_ref_word(m, v, MM_NATIVE_OPERATIONS))
    else:
        route.entry = EntryRef(bayes_native_v1, entry_ref_word(m, v, BAYES_NATIVE_COUNT))


def p3mixbayes_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route` for MixedModels and Bayes: `plan.family`, `plan.member` (the family's member entry,
    capabilities 0) and `plan.route` (its entry, the library's mode and vendor words). Every kind of a family takes
    the same row. Raises the request rule's words otherwise. Once per state, at its construction."""
    var refusal = p3mixbayes_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_slots(route, family)
    else:
        _device_slots(route, family)
    if family == MEMBER_FAMILY_MIXEDMODELS:
        plan.member = MemberRef(EntryRef(mixedmodels_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(bayes_member_v2, 0), 0)
    plan.route = route
    return plan^
