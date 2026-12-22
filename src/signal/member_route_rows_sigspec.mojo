# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIGNAL AND FFT ROUTE ROWS (lane N-SIGSPEC, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.0): the
member families SIGNAL (60: signal.Pelt, signal.WaveletPacket) and FFT (61: the four spherical harmonic transform
plans) on this library's column (host or one GPU vendor) and numeric mode, with NO Python and NO table a Python image
publishes. The signature and meaning of core/member_route_resolve.mojo `member_route` (fam2-common.md, as
core/member_route_rows_split.mojo; the wiring lane adds the dispatch lines, RESULT "WIRING LINES"):

  sigspec_route_serves(family) -> Bool                       SIGNAL (60), FFT (61)
  sigspec_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  sigspec_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` the family's member entry, and
                                                             `route.entry` the family's typed table entry of this
                                                             column (the one entry its member runs programs on)

  family       member entry                                CPU column                          GPU column
  SIGNAL 60    signal/signal_member.mojo signal_member_v2  signal/host/native_entry.mojo       signal/native_entry.mojo
                                                           signal_host_native_v1                signal_native_v1
  FFT 61       x_fft/sht_member.mojo sht_member_v2         x_fft/host/native_entry.mojo         x_fft/native_entry.mojo
                                                           fft_host_native_v1                   fft_native_v1

The entries are the functions the Python images publish in their typed tables (`signal_native_api_v1`,
`fft_native_api_v1`: SIGNAL_HOST_NATIVE_API / SIGNAL_NATIVE_API, FFT_HOST_NATIVE_API / FFT_NATIVE_API), which the
Python doors reach for another image's column (bindings/signal_door.mojo `x_signal_run_elsewhere`,
bindings/x_fft_door.mojo `x_fft_run_elsewhere`): the same RUN on the same program words. THE GPU PATH: the device
entries run every program on the device (one upload, one download per program sequence, as under the Python doors);
no host step is added and a family is never routed to a CPU entry on a GPU column. Every GPU column's image carries
both families' device entries (the doors' GPU bindings, bindings/_mojolearn_x_signal.mojo and _mojolearn_x_fft.mojo,
build for every vendor); a column whose build lacks one fails at the library's link, not here.

`fast`: a fast library compiles these same entries in fast mode (the families read GLOBAL_NUMERIC_MODE inside their
kernels); an identical library answers `fast` with its identical entries (core/member_route_rule.mojo).

Cost: a metadata operation (two word writes), once per state at its construction; nothing per call. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_SIGNAL, MEMBER_FAMILY_FFT, MEMBER_FAMILIES_LIMIT, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from signal.signal_member import signal_member_v2
from signal.native_abi import SIGNAL_NATIVE_COUNT
from signal.host.native_entry import signal_host_native_v1
from signal.native_entry import signal_native_v1
from x_fft.sht_member import sht_member_v2
from x_fft.native_abi import FFT_NATIVE_COUNT
from x_fft.host.native_entry import fft_host_native_v1
from x_fft.native_entry import fft_native_v1

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words (the wiring lane appends it there so
#: tools/ops/gen_member_schema.py reads them routed).
comptime SIGSPEC_ROUTE_FAMILIES = "Signal (60), Fft (61)"


def sigspec_route_serves(family: Int) -> Bool:
    """Whether `sigspec_route` routes `family` (on either column): SIGNAL and FFT."""
    return family == MEMBER_FAMILY_SIGNAL or family == MEMBER_FAMILY_FFT


def sigspec_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not sigspec_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of the routes of core/member_route_rows_sigspec.mojo: "
            + SIGSPEC_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    return String("")


@always_inline
def _host_entry(mut route: DeviceRoute, family: Int):
    """The CPU column's entry (called only under `comptime if MEMBER_ROUTE_COLUMN_HOST`)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_SIGNAL:
        route.entry = EntryRef(signal_host_native_v1, entry_ref_word(m, v, SIGNAL_NATIVE_COUNT))
    else:
        route.entry = EntryRef(fft_host_native_v1, entry_ref_word(m, v, FFT_NATIVE_COUNT))


@always_inline
def _device_entry(mut route: DeviceRoute, family: Int):
    """The GPU column's entry (called only under the `else` of `comptime if MEMBER_ROUTE_COLUMN_HOST`, in a GPU build:
    a host build would elaborate the device kernels, as core/member_route_rows_fam2d.mojo `_device_slots` notes)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if family == MEMBER_FAMILY_SIGNAL:
        route.entry = EntryRef(signal_native_v1, entry_ref_word(m, v, SIGNAL_NATIVE_COUNT))
    else:
        route.entry = EntryRef(fft_native_v1, entry_ref_word(m, v, FFT_NATIVE_COUNT))


def sigspec_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a SIGNAL or FFT member on this library's column: `plan.family`, `plan.member` (capabilities 0: the
    caller asks), `plan.route` (the family's entry, the library's mode and vendor). Raises `sigspec_route_refusal`'s
    words otherwise. Once per state, at its construction."""
    var refusal = sigspec_route_refusal(family, device, mode, vendor)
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
        _host_entry(route, family)
    else:
        _device_entry(route, family)
    plan.route = route
    if family == MEMBER_FAMILY_SIGNAL:
        plan.member = MemberRef(EntryRef(signal_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(sht_member_v2, 0), 0)
    return plan^
