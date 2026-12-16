# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FFT GPU IMAGE'S TYPED TABLE (audit lane A1, wave 5): one operation, RUN of one program on the device column
(x_fft/fft_plan.mojo `fft_program_read` over the door's words, then x_fft/device/fft_device.mojo `fft_run_device`),
the body the by-name `x_fft_run` export runs. Another image's door reaches it here (an explicit device or a numeric
mode that is this image's), with the GIL released, instead of a by-name attribute read and a call with two boxed
integers. Request: a [words address], p [word count]; the entry answers 0. A refusal propagates as the native error,
the same words the export raised. RUN only: no Python object, no Python import. Not split across cores here: one
request is one device sequence; the kernels own their parallel form."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from x_fft.fft_plan import fft_program_read
from x_fft.device.fft_device import fft_run_device, x_fft_sht_lease_open, x_fft_sht_store
from core.fitted_resident_store import fitted_lease_close
from x_fft.native_abi import FFT_NATIVE_ABI, FFT_OP_RUN_WORDS, FFT_OP_SHT_LEASE_OPEN, FFT_OP_SHT_LEASE_CLOSE


def _sht_lease(operation: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int) raises:
    """FFT_OP_SHT_LEASE_OPEN (no spans; answers the lease) or FFT_OP_SHT_LEASE_CLOSE (p [the lease]; answers 0)."""
    if result == 0 or nf != 0 or na != 0:
        raise Error("fft native ABI: invalid request")
    if operation == FFT_OP_SHT_LEASE_OPEN:
        if np != 0:
            raise Error("fft native ABI: invalid request")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = x_fft_sht_lease_open()
        return
    if np != 1 or pp == 0:
        raise Error("fft native ABI: invalid request")
    var lease = native_descriptor_words(pp, np)
    fitted_lease_close(x_fft_sht_store(), lease[0])
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0


def fft_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != FFT_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            # (audit N-SIGSPEC: the lease operations are tested ONLY on this not-a-run branch, so a RUN, every Python
            # FFT call, pays the one test it paid before; lane N-SIGSPEC had put two compares ahead of it)
            if operation == FFT_OP_SHT_LEASE_OPEN or operation == FFT_OP_SHT_LEASE_CLOSE:
                # lane N-SIGSPEC (x_fft/native_abi.mojo): a C spherical transform state's lease of this image's
                # resident table store (x_fft/device/fft_device.mojo, the store the GPU binding's objects lease), once
                # per state
                _sht_lease(operation, na, pp, np, nf, result)
                return 0
            raise Error("fft native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var program = fft_program_read(a[0], p[0])
        fft_run_device(program)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct FftNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(FFT_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(fft_native_v1)


comptime FFT_NATIVE_API = SharedSlot[FftNativeAPI, ("MojolearnFftDeviceNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnFftDeviceNativeAPIFastV1")]
