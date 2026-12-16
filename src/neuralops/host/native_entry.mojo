# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURALOPS HOST IMAGE'S TYPED TABLE (audit lane A1, wave 5): one operation, RUN of one program on the host
column (neuralops/no_plan.mojo `no_program_read` over the door's words, then neuralops/host/no_host.mojo
`no_run_host`, split across the host's cores there), the body the by-name `x_neuralops_run` export runs. A GPU
image's door reaches it for device="cpu" beside a GPU set, with the GIL released, instead of a by-name attribute read
and a call with two boxed integers whose returned error text the door raised. Request: a [words address], p [word
count]; the entry answers 0. A refusal propagates as the native error: the same words. RUN only: no Python object,
no Python import. The slot's name is this image's own (the host image of either mode lives beside the GPU images in
one process)."""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from neuralops.no_plan import no_program_read
from neuralops.host.no_host import no_run_host
from neuralops.native_abi import NEURALOPS_NATIVE_ABI, NEURALOPS_OP_RUN_WORDS


def neuralops_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                             result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != NEURALOPS_OP_RUN_WORDS or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("neuralops native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        no_run_host(no_program_read(a[0], p[0]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct NeuralopsHostNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(NEURALOPS_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(neuralops_host_native_v1)


comptime NEURALOPS_HOST_NATIVE_API = SharedSlot[NeuralopsHostNativeAPI, ("MojolearnNeuralopsHostNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnNeuralopsHostNativeAPIFastV1")]
