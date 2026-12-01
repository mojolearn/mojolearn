# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed drug-development requests and their native descriptor ABI (lane nf-pharmadev, 2026-12-01).

Both bindings export `pharmadev_native_api_v1` (pharmadev/pharmadev_device.mojo, pharmadev/pharmadev_host.mojo); the
door (bindings/pharmadev_native_door.mojo) connects the selected binding's table once per call and calls it with the
GIL released. Every buffer is the caller's (an address); the door keeps it alive through the call. No Python import.

Each operation answers the index of the first unit whose refusal word is not 0, or -1.

Operations (request words: addresses `aa`, integers `pp`, float64 words `ff`):
    PD_MODE  -> the compiled numeric mode.
    PD_NCA   aa = [time (R f32), conc (R f32), offsets (S + 1 i32), dose (S f32), duration (S f32),
                   out (PD_NCA_WORDS S f32, row-major by parameter), ints (PD_NCA_INTS S i32)];
             pp = [S, R, auc_method, route, min_points, allow_tmax, first_tmax]; ff = [adj_r_squared_factor].
"""
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.native_descriptor_abi import NativeDescriptorCall

comptime PD_ABI = "mojolearn.pharmadev.native.v1"
comptime PD_COUNT = 2
comptime PD_MODE = 0
comptime PD_NCA = 1


@fieldwise_init
struct PdNcaRequest(Copyable, Movable):
    var time: Int
    var conc: Int
    var offsets: Int
    var dose: Int
    var duration: Int
    var dst: Int     # not `out`: a reserved argument word
    var ints: Int
    var subjects: Int
    var rows: Int
    var auc_method: Int
    var route: Int
    var min_points: Int
    var allow_tmax: Int
    var first_tmax: Int
    var adj_factor: Float64


@fieldwise_init
struct PdDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def mode(self) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, PD_MODE, a, p, f)

    def nca(self, r: PdNcaRequest) raises -> Int:
        var a: Array[Int, 7] = [r.time, r.conc, r.offsets, r.dose, r.duration, r.dst, r.ints]
        var p: Array[Int, 7] = [r.subjects, r.rows, r.auc_method, r.route, r.min_points, r.allow_tmax, r.first_tmax]
        var f: Array[Float64, 1] = [r.adj_factor]
        return native_descriptor_call_fixed(self.entry, PD_NCA, a, p, f)
