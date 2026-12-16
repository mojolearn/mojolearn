# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FFT HOST IMAGE'S TYPED TABLE (audit lane A1, wave 5): one operation, RUN of one program on the host column
(x_fft/fft_plan.mojo `fft_program_read` over the door's words, then x_fft/host/fft_host.mojo `fft_run_host`, split
across the host's cores there), the body the by-name `x_fft_run` export runs. A GPU image's door reaches it for
device="cpu" beside a GPU set, with the GIL released, instead of a by-name attribute read and a call with two boxed
integers. Request: a [words address], p [word count]; the entry answers 0. A refusal propagates as the native error,
the same words the export raised. RUN only: no Python object, no Python import. The slot's name is this image's own
(the host image of either mode lives beside the GPU images in one process)."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from x_fft.fft_plan import fft_program_read
from x_fft.host.fft_host import fft_run_host
from x_fft.native_abi import FFT_NATIVE_ABI, FFT_OP_RUN_WORDS, FFT_OP_SHT_LEASE_OPEN, FFT_OP_SHT_LEASE_CLOSE


def fft_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != FFT_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            # (audit N-SIGSPEC: the lease operations are tested ONLY on this not-a-run branch: a RUN pays the one test
            # it paid before)
            if operation == FFT_OP_SHT_LEASE_OPEN or operation == FFT_OP_SHT_LEASE_CLOSE:
                # lane N-SIGSPEC (x_fft/native_abi.mojo): the host column keeps no device copy of a table: no lease
                # (0), nothing to release
                if result == 0 or nf != 0 or na != 0:
                    raise Error("fft native ABI: invalid request")
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
                return 0
            raise Error("fft native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var program = fft_program_read(a[0], p[0])
        fft_run_host(program)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct FftHostNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(FFT_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(fft_host_native_v1)


comptime FFT_HOST_NATIVE_API = SharedSlot[FftHostNativeAPI, ("MojolearnFftHostNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnFftHostNativeAPIFastV1")]
