# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One device request of the causal family (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap round).

The door (bindings/causal_*_door.mojo, in the host binding) admits the inputs, owns every input and output buffer
for the call, and writes one request of Int64 words: [0] the operation (DOP_*), then the fields in the order
causal/device.mojo reads them (addresses of host buffers, counts, flags, and float64 parameters as their words).
The GPU binding's typed table (`x_causal_native_api_v1` operation 0, causal/native_entry.mojo) runs it on the device; the host
column is the door's own call of the host bodies, which are the same bodies (causal/bodies.mojo).

No module state.
"""
from std.memory import bitcast
from causal.native_abi import CAUSAL_OP_DEVICE_RUN
from core.device_route import DeviceRoute
from core.entry_table import entry_ref_call

comptime DOP_PREDICT = 1
comptime DOP_TRIM = 2
comptime DOP_OVERLAP = 3
comptime DOP_IPW = 4
comptime DOP_CURVE = 5
comptime DOP_SCORE = 6
comptime DOP_MATCH = 7
comptime DOP_DR = 8
comptime DOP_X_IMPUTE = 9
comptime DOP_EFFECT = 10
comptime DOP_BOOT = 11
#: the learners over models of any class (causal/device_given.mojo)
comptime DOP_DR_GIVEN = 12
comptime DOP_X_IMPUTE_GIVEN = 13
comptime DOP_GIVEN_EFFECT = 14
comptime DOP_GIVEN_BOOT = 15
#: the mean effect of a learner and of each of its replicates (causal/device_dr.mojo `op_effect_means`)
comptime DOP_EFFECT_MEANS = 16
#: a fit's arrays in slots (causal/device_there.mojo)
comptime DOP_ARM_CODES = 17
comptime DOP_ARMS_DESIGN = 18
comptime DOP_WEIGHTS = 19

#: DOP_IPW's `given` word when its p names the n x 2 float32 probabilities of a classifier (causal/given_models.mojo), a host
#: address or a hand-off slot's word; 1: p is the n float64 scores
comptime IPW_GIVEN_ANSWERS = 2

#: What DOP_GIVEN_EFFECT makes of the models' answers: the first less the second; one treatment's X-learner over the control
#: (tau0, tau1, the propensity's two columns), or its opposite; two treatments' learners, the first's effect less the second's
comptime GIVEN_TWO = 0
comptime GIVEN_X = 1
comptime GIVEN_X_TURNED = 2
comptime GIVEN_X_TWO = 3


struct Words(Movable):
    """A request being written by the door."""
    var w: List[Int64]

    def __init__(out self, op: Int):
        self.w = List[Int64]()
        self.w.append(Int64(op))

    def put(mut self, v: Int):
        self.w.append(Int64(v))

    def put_word(mut self, v: Float64):
        """A float64 parameter as its word (host code: the door)."""
        self.w.append(bitcast[DType.int64](v))

    def address(self) -> Int:
        return Int(self.w.unsafe_ptr())

    def count(self) -> Int:
        return len(self.w)


def causal_run(route: DeviceRoute, w: Words) raises:
    """THE DEVICE REQUEST (a GPU library) on the route's entry (causal/native_entry.mojo `causal_native_v1`, operation
    CAUSAL_OP_DEVICE_RUN). Every buffer the words name is the caller's."""
    var addresses: List[Int] = [w.address()]
    var ints: List[Int] = [w.count()]
    _ = entry_ref_call(route.entry, CAUSAL_OP_DEVICE_RUN, addresses, ints, List[Float64]())
    _ = w.count()  # the words were read in place by the entry above


struct WordReader(Movable):
    """A request being read (at the address the door passed; it stays alive for the call)."""
    var p: MutPointer[Int64, MutUntrackedOrigin]
    var count: Int
    var at: Int

    def __init__(out self, address: Int, count: Int):
        self.p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        self.count = count
        self.at = 1

    def op(self) -> Int:
        return Int(self.p[unsafe_offset=0])

    def int(mut self) raises -> Int:
        if self.at >= self.count:
            raise Error("RuntimeError: causal device request: " + String(self.count) + " words are too few")
        var v = self.p[unsafe_offset=self.at]
        self.at += 1
        return Int(v)

    def word(mut self) raises -> UInt64:
        """A float64 parameter's word."""
        var v = Int64(self.int())
        return bitcast[DType.uint64](v)
