# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GEOSTAT GPU IMAGE'S TYPED TABLE (lane typed-core-L8 wave 4g): one operation, RUN of one geostat device request
(geostat/run.mojo words, geostat/device.mojo `run_device`), the body of the former by-name `x_geostat_run` export.
Request: a [words address], p [word count]; the entry answers 0. A refusal propagates as the native error (the door
raised the export's returned text before: the same words). RUN only: no Python object, no Python import. Not split
across cores here: one request is one device run; the kernels own their parallel form."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from geostat.device import run_device
from geostat.native_abi import GEOSTAT_NATIVE_ABI, GEOSTAT_OP_DEVICE_RUN


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def geostat_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): `run_device` runs on
    geostat/device.mojo `geo_ctx`, fixed at device 0, so the entry holds the caller's record and device 0's around
    its body (it held none before: the GEOSTAT member's plain hold, the caller's plan root, was all)."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _geostat_native_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _geostat_native_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                            result: Int, context: Int, sink: NativeDescriptorError) -> Int:
    try:
        if operation != GEOSTAT_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("geostat native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        run_device(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct GeostatNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(GEOSTAT_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(geostat_native_v1)


comptime GEOSTAT_NATIVE_API = SharedSlot[GeostatNativeAPI, ("MojolearnGeostatDeviceNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnGeostatDeviceNativeAPIFastV1")]
