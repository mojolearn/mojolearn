# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NLME UNITS' NATIVE CALL (lane nlme-light-1): how the family's door binary runs an instantiation that is
compiled into another binary of the family.

WHY. One binary holding the family's every instantiation (three derivative widths x the FO/FOCE/FOCEI and the
Laplace objective x fit, predict, simulate, SAEM; and, in the GPU binary, the host column beside the kernels) did
not compile inside a 15 GiB runner (~/mojolearn-evidence/briefs-20261129/nlme-light-1-work/instantiations.md). The
heavy instantiations now live in units of their own, one binding each:

    unit   serves                                          GPU binding / host binding
    base   MK every method; MK3 FO/FOCE/FOCEI/SAEM fit,    _mojolearn_nlme / _mojolearn_nlme_host
           predict, simulate (with the door)
    K3L    MK3 Laplace fit                                 _mojolearn_nlme_three_laplace / _mojolearn_nlme_three_laplace_host
    KX     MKX FO/FOCE/FOCEI/SAEM fit, predict, simulate   _mojolearn_nlme_ext / _mojolearn_nlme_ext_host
    KXL    MKX Laplace fit                                 _mojolearn_nlme_ext_laplace / _mojolearn_nlme_ext_laplace_host

(binding names carry no digit: bindings/build_host_family.sh admits lowercase letters and underscores only)

LAPLACE IS DEFERRED (lane laplace-defer-1, 2026-11-30; nlme/layout.mojo NLME_LAPLACE_BUILT): K3L and KXL are built,
listed and loaded only with -D MOJOLEARN_NLME_LAPLACE, and the base unit's MK Laplace fit is compiled only then.

and the GPU binary compiles no host body: `device='cpu'` runs the host binaries' units, the base one included
(`_mojolearn_nlme_host` publishes it for that), as x_pmx picks the image of the device a call admitted.

THE FORM (core/entry_table.mojo; the hdbscan query / fit tables' form for a typed state crossing images by its
address, hdbscan/native_query_dispatch.mojo). Each unit binding publishes ONE one-entry table at module init
(`nlme_unit_publish`) under its own slot name and the key (identical, its vendor word); python/mojolearn/
_pmx_estimator.py loads every unit at import, before the door. The door's route (nlme/route_*.mojo) resolves the
entry once per public call that needs a unit (`entry_table_resolve`: one named-slot lookup and its word checks,
beside the call's O(records) admission and sort; nothing per subject, record, iteration or launch) and calls it
once with:

    addresses [records, request, SAEM settings (0 unless FIT_SAEM), result]   (typed Mojo values, never Python)
    ints      [width K, laplace 0 / 1]                                       (the variant; each unit checks it)

The callee takes the records by swapping an empty `NlmeRecords` into the caller's storage (AGENTS.md part 6: transfer
an owned value by swap, never by copy), reads the request in place, and swaps its result into the caller's empty
result. A struct whose Lists were allocated in one image is freed in another: established by checks/cross_image_heap
(CROSS_IMAGE_HEAP PASS under ASan, lane w3i11-source-keep, autograd/batch_source.mojo "THE KEPT SOURCE ACROSS
IMAGES"). Both images compile these types from the same source with the same flags (one release family, rebuilt
together: bindings/release_families.json). An error raised in the unit returns as the same text (the door's error
mapping reads its prefix). The call runs with the GIL released, as the column call it replaces did; no unit touches
Python.

MODULE STATE of every unit binary: its own one-entry table (a named SharedSlot, published once at init, never
replaced: core/entry_table.mojo refuses a different second publication) and its publisher word (`Nlme*OwnerV1`,
written identically by every creation). The device units launch on the family's DeviceContext slot
(nlme/device_backend.mojo `_NLME_CTX_SLOT`, one named SharedSlot for the process: every nlme GPU image finds the same
context, created once). Nothing else.

Typed Mojo only; no Python object, no allocation on the call path but the caller's two empty values.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_table_publish, entry_table_resolve, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult

comptime NLME_UNIT_ABI = "mojolearn.nlme.unit.v1"
comptime NLME_UNIT_FIT = 1
comptime NLME_UNIT_PREDICT = 2
comptime NLME_UNIT_SIMULATE = 3
comptime NLME_UNIT_FIT_SAEM = 4
#: the operation count each table admits (core/entry_table.mojo `operations`)
comptime NLME_UNIT_OPERATIONS = 4

# The units' table slots (one per unit and column; the key word carries the tier and the vendor).
comptime NLME_UNIT_BASE_HOST = "MojolearnEntriesNlmeBaseHostV1"
comptime NLME_UNIT_K3L_HOST = "MojolearnEntriesNlmeK3LHostV1"
comptime NLME_UNIT_KX_HOST = "MojolearnEntriesNlmeKXHostV1"
comptime NLME_UNIT_KXL_HOST = "MojolearnEntriesNlmeKXLHostV1"
comptime NLME_UNIT_K3L_DEVICE = "MojolearnEntriesNlmeK3LDeviceV1"
comptime NLME_UNIT_KX_DEVICE = "MojolearnEntriesNlmeKXDeviceV1"
comptime NLME_UNIT_KXL_DEVICE = "MojolearnEntriesNlmeKXLDeviceV1"

#: the host column's vendor word
comptime NLME_VENDOR_CPU = 0


def nlme_vendor_word(vendor: StaticString) -> Int:
    """The key's vendor word of a compiled vendor string (checks/vendor.mojo COMPILED_VENDOR, or "cpu"): 0 cpu,
    1 metal, 2 cuda, 3 hip, else -1 (core/gbdt_entry_table.mojo `gbdt_vendor_word`'s map)."""
    if vendor == "cpu":
        return 0
    if vendor == "metal":
        return 1
    if vendor == "cuda":
        return 2
    if vendor == "hip":
        return 3
    return -1


trait NlmeUnitBody:
    """What one unit binary runs. A unit serves some (width, variant) pairs and refuses the others by name."""

    @staticmethod
    def fit(k: Int, laplace: Bool, var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        ...

    @staticmethod
    def predict(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        ...

    @staticmethod
    def simulate(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        ...

    @staticmethod
    def fit_saem(k: Int, var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        ...


def nlme_unit_unserved(unit: String, what: String, k: Int) -> Error:
    """The refusal of a (width, variant) the route never sends to this unit (an internal fault, never a user's
    request): `raise nlme_unit_unserved(...)`. Built only on that path."""
    return Error("RuntimeError: nlme unit " + unit + " does not serve " + what + " at width " + String(k))


def nlme_unit_dispatch[U: NlmeUnitBody](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                        result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    """The one entry body of every unit (each unit binary wraps it in its `abi("C")` function)."""
    try:
        if result == 0 or na != 4 or aa == 0 or np != 2 or pp == 0 or nf != 0:
            raise Error("RuntimeError: nlme unit ABI: invalid request spans")
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        if a[0] == 0 or a[1] == 0 or a[3] == 0:
            raise Error("RuntimeError: nlme unit ABI: missing records, request or result")
        var k = p[0]
        var laplace = p[1] != 0
        # the records: the caller's storage keeps an empty value, this call owns the records (no copy)
        var recp = MutPointer[NlmeRecords, MutUntrackedOrigin](unsafe_from_address=a[0])
        var rec = NlmeRecords()
        swap(rec, recp[])
        var req = MutPointer[NlmeRequest, MutUntrackedOrigin](unsafe_from_address=a[1])
        if operation == NLME_UNIT_FIT:
            var res = U.fit(k, laplace, rec^, req[])
            var outp = MutPointer[NlmeFitResult, MutUntrackedOrigin](unsafe_from_address=a[3])
            swap(outp[], res)
        elif operation == NLME_UNIT_PREDICT:
            var dg = U.predict(k, rec^, req[])
            var outp = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=a[3])
            swap(outp[], dg)
        elif operation == NLME_UNIT_SIMULATE:
            var dv = U.simulate(k, rec^, req[])
            var outp = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=a[3])
            swap(outp[], dv)
        elif operation == NLME_UNIT_FIT_SAEM:
            if a[2] == 0:
                raise Error("RuntimeError: nlme unit ABI: missing SAEM settings")
            var st = MutPointer[SaemSettings, MutUntrackedOrigin](unsafe_from_address=a[2])
            var sres = U.fit_saem(k, rec^, req[], st[])
            var outp = MutPointer[SaemFitResult, MutUntrackedOrigin](unsafe_from_address=a[3])
            swap(outp[], sres)
        else:
            raise Error("RuntimeError: nlme unit ABI: unknown operation " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def nlme_unit_publish[NAME: StaticString](vendor: Int, publisher: Int, entry: NativeDescriptorCall) raises:
    """Publish a unit's one entry at module init (a build with no vendor word, -1, publishes nothing: its callers
    refuse with the table's "provider is not published")."""
    if vendor < 0:
        return
    entry_table_publish[NAME](Int(GLOBAL_NUMERIC_MODE), vendor, publisher, [String(NLME_UNIT_ABI)],
                              [NLME_UNIT_OPERATIONS], [entry])


def _entry[NAME: StaticString](vendor: Int) raises -> EntryRef:
    return entry_table_resolve[NAME](Int(GLOBAL_NUMERIC_MODE), vendor, 0, String(NLME_UNIT_ABI),
                                     NLME_UNIT_OPERATIONS)


def nlme_unit_fit[NAME: StaticString](vendor: Int, k: Int, laplace: Bool, var rec: NlmeRecords,
                                      req: NlmeRequest) raises -> NlmeFitResult:
    """A fit in unit NAME: one resolution, one call."""
    var entry = _entry[NAME](vendor)
    var res = NlmeFitResult()
    var a: Array[Int, 4] = [Int(UnsafePointer(to=rec)), Int(UnsafePointer(to=req)), 0, Int(UnsafePointer(to=res))]
    var p: Array[Int, 2] = [k, 1 if laplace else 0]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, NLME_UNIT_FIT, a, p, f)
    # the integer addresses carry no lifetime: the records (now the empty value the unit left) die here
    _ = rec^
    return res^


def nlme_unit_predict[NAME: StaticString](vendor: Int, k: Int, var rec: NlmeRecords,
                                          req: NlmeRequest) raises -> List[Float32]:
    var entry = _entry[NAME](vendor)
    var res = List[Float32]()
    var a: Array[Int, 4] = [Int(UnsafePointer(to=rec)), Int(UnsafePointer(to=req)), 0, Int(UnsafePointer(to=res))]
    var p: Array[Int, 2] = [k, 0]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, NLME_UNIT_PREDICT, a, p, f)
    _ = rec^
    return res^


def nlme_unit_simulate[NAME: StaticString](vendor: Int, k: Int, var rec: NlmeRecords,
                                           req: NlmeRequest) raises -> List[Float32]:
    var entry = _entry[NAME](vendor)
    var res = List[Float32]()
    var a: Array[Int, 4] = [Int(UnsafePointer(to=rec)), Int(UnsafePointer(to=req)), 0, Int(UnsafePointer(to=res))]
    var p: Array[Int, 2] = [k, 0]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, NLME_UNIT_SIMULATE, a, p, f)
    _ = rec^
    return res^


def nlme_unit_fit_saem[NAME: StaticString](vendor: Int, k: Int, var rec: NlmeRecords, req: NlmeRequest,
                                           st: SaemSettings) raises -> SaemFitResult:
    var entry = _entry[NAME](vendor)
    var res = SaemFitResult()
    var a: Array[Int, 4] = [Int(UnsafePointer(to=rec)), Int(UnsafePointer(to=req)), Int(UnsafePointer(to=st)),
                            Int(UnsafePointer(to=res))]
    var p: Array[Int, 2] = [k, 0]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, NLME_UNIT_FIT_SAEM, a, p, f)
    _ = rec^
    return res^
