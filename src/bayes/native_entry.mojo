# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BAYESIAN SAMPLING GPU IMAGE'S TYPED TABLE (lane typed-core-L8 wave 5): two operations, the bodies of the former
by-name `x_bayes_run` and `x_bayes_diag` exports (bayes/native_abi.mojo names the words). BAYES_OP_DEVICE_RUN is RUN
of one sampling request (bayes/run.mojo words, bayes/device.mojo `run_device`); BAYES_OP_DEVICE_DIAG is RUN of one
convergence-diagnostics request (10 Int64 words, bayes/diag_device.mojo `diag_run_device`). The entry answers 0. A
refusal propagates as the native error (the doors raised the exports' returned text before: the same words). RUN
only: no Python object, no Python import. Not split across cores here: one request is one device run; the kernels
own their parallel form."""
from std.memory import bitcast
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from bayes.device import run_device
from bayes.diag_device import diag_run_device
from bayes.native_abi import BAYES_NATIVE_ABI, BAYES_OP_DEVICE_RUN, BAYES_OP_DEVICE_DIAG


def _bayes_diag_words(address: Int, count: Int) raises:
    """The diagnostics request: the 10 Int64 words the door wrote: which, method, relative (bit 0; above it
    core/lent_operand.mojo's lent word of draws read where they lie on the device), the draws' address,
    chains, draws, parameters, the answers' address, then the ESS probability words q_low, q_high (binary64 bits;
    bayes/diagnostics.mojo `ess_prob_words`)."""
    if count != 10:
        raise Error("RuntimeError: x_bayes_diag takes 10 request words, got " + String(count))
    var r = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
    var which = Int(r[unsafe_offset=0])
    var method = Int(r[unsafe_offset=1])
    var relative = (r[unsafe_offset=2] & Int64(1)) != Int64(0)
    var lent = Int(r[unsafe_offset=2]) >> 1  # (lane w923) the draws' lent word: 0 for host draws
    var addr = Int(r[unsafe_offset=3])
    var m = Int(r[unsafe_offset=4])
    var draws = Int(r[unsafe_offset=5])
    var k = Int(r[unsafe_offset=6])
    var dst = Int(r[unsafe_offset=7])
    var q_low = bitcast[DType.uint64](r[unsafe_offset=8])
    var q_high = bitcast[DType.uint64](r[unsafe_offset=9])
    diag_run_device(which, method, relative, q_low, q_high, addr, m, draws, k, dst, lent)


def bayes_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if ((operation != BAYES_OP_DEVICE_RUN and operation != BAYES_OP_DEVICE_DIAG) or na != 1 or np != 1
                or nf != 0 or aa == 0 or pp == 0 or result == 0):
            raise Error("bayes native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        if operation == BAYES_OP_DEVICE_RUN:
            run_device(a[0], p[0])
        else:
            _bayes_diag_words(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct BayesNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(BAYES_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(bayes_native_v1)


comptime BAYES_NATIVE_API = SharedSlot[BayesNativeAPI, ("MojolearnBayesDeviceNativeAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnBayesDeviceNativeAPIFastV1")]
