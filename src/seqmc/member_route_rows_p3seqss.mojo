# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTES OF THE SEQUENTIAL-MODELS AND STATE-SPACE FAMILIES (lane N-SEQSS, pass 3 wave 1, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.0): SeqMC (46) and StateSpace (47) on this library's column (host or one
GPU vendor) and mode, for the C library and the Mojo API. The wiring lane adds the two entry points to
core/member_route_resolve.mojo `member_route` (and `member_route_serves`, MEMBER_ROUTE_FAMILIES):

    if p3seqss_route_serves(family):
        return _with_kind(p3seqss_route(family, device, mode, vendor), kind)

`p3seqss_route` has exactly `member_route`'s signature and meaning: the request rule of core/member_route_rule.mojo
(device, vendor, mode refusals in its words), then the filled `MemberPlan` (the family's member entry, capabilities
0, and its `DeviceRoute`). The entries are named DIRECTLY, compiled into the library (never through a table a Python
image publishes); they are the typed entries the Python doors reach for the same RUN:

  family      CPU column (-D MOJOLEARN_COLUMN_CPU)                  GPU column (one vendor, one mode)
  SEQMC       entry: seqmc_host_native_v1                           entry: seqmc_native_v1
              (seqmc/host_native_entry.mojo over seqmc/run.mojo      (seqmc/native_entry.mojo over seqmc/device.mojo
              `run_host`)                                            `run_device`)
  STATESPACE  entry: statespace_host_native_v1                      entry: statespace_native_v1
              (statespace/host_native_entry.mojo, `ss_run_host`)     (statespace/native_entry.mojo, `ss_run_device`)

THE WORDS: each member reads `route.entry` only (seqmc/seqmc_member.mojo, statespace/statespace_member.mojo: one
descriptor call per RUN, operation 0 over the request words); `word` 0 (the entries read no layout word). FAST: one
library per mode: a fast library compiles these same entries in fast mode (their SharedSlot names carry the mode:
seqmc/native_entry.mojo, statespace/native_entry.mojo, statespace/host_native_entry.mojo); whether either family has a
relaxation of its own in fast mode was not established (spec 5.1 "GPU and fast"); an identical library answers `fast`
with its identical kernels (core/member_route_rule.mojo). Nothing is refused per mode. A GPU column's names are
compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as core/member_route_resolve.mojo does. No
family here has a host step inside a GPU fit or call: the device entries upload the request's host buffers themselves,
once per call (one program over every filter, sequence or particle).

Cost: resolution is a metadata operation per construction (compile-time names, a few word writes). No state of its
own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_SEQMC, MEMBER_FAMILY_STATESPACE, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# the members
from seqmc.seqmc_member import seqmc_member_v2
from statespace.statespace_member import statespace_member_v2
# the families' typed entries: the host column's and the device column's (each named only inside its column's
# `comptime if` branch below, as core/member_route_rows_fam2g.mojo names its device entries)
from seqmc.host_native_entry import seqmc_host_native_v1
from statespace.host_native_entry import statespace_host_native_v1
from seqmc.native_entry import seqmc_native_v1
from statespace.native_entry import statespace_native_v1

#: The families this file routes (on either column), for the refusal's words.
comptime P3SEQSS_ROUTE_FAMILIES = "SeqMC (46), StateSpace (47)"


@always_inline
def p3seqss_route_row(mode: Int, vendor: Int, entry: EntryRef) -> DeviceRoute:
    """The member route of either family: the typed entry its member calls for RUN (`route.entry`)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = entry
    return route^


def p3seqss_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (the two families, on either column)."""
    return family == MEMBER_FAMILY_SEQMC or family == MEMBER_FAMILY_STATESPACE


def p3seqss_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member on this library's column (`member_route`'s meaning): `plan.family`,
    `plan.member` (capabilities 0) and `plan.route`; params, devices, scope and pins are the caller's. A request
    this library cannot serve raises core/member_route_rule.mojo's words (device, then vendor, then mode, as
    `member_route_refusal`)."""
    if not p3seqss_route_serves(family):
        raise Error("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of " + P3SEQSS_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_SEQMC:
            route = p3seqss_route_row(m, v, EntryRef(seqmc_host_native_v1, 0))
        else:
            route = p3seqss_route_row(m, v, EntryRef(statespace_host_native_v1, 0))
    else:
        if family == MEMBER_FAMILY_SEQMC:
            route = p3seqss_route_row(m, v, EntryRef(seqmc_native_v1, 0))
        else:
            route = p3seqss_route_row(m, v, EntryRef(statespace_native_v1, 0))
    if family == MEMBER_FAMILY_SEQMC:
        plan.member = MemberRef(EntryRef(seqmc_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(statespace_member_v2, 0), 0)
    plan.route = route
    return plan^
