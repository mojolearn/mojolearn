# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed pharmacometrics requests and their native descriptor ABI (lane pk-ode-1, 2026-11-29).

Both pkpd bindings export `pkpd_native_api_v1` (pkpd/pkpd_device.mojo, pkpd/pkpd_host.mojo); the door
(bindings/pkpd_native_door.mojo) connects the selected binding's table once per call and calls it with the GIL
released. Every buffer is the caller's (an address); the door keeps it alive through the call. No Python import.

Each operation answers the index of the first unit whose status word is not 0, or -1.

Operations (request words: addresses `aa`, integers `pp`, float64 words `ff`):
    PKPD_MODE         -> the compiled numeric mode.
    PKPD_EXPM         aa = [A (b n n f32), dst (b n n f32), status (b i32)]; pp = [b, n, there]: bit 0 A, bit 1 dst is
                      device memory on the session's queue (lane w910a: A is read where it lies, dst published where it
                      stays); 0 for every call of the CPU binding.
    PKPD_EXPM_AFFINE  aa = [A (b n n), x0 (b n), u (b n), times (m), dst (b m n), status (b m)]; pp = [b, n, m,
                      there]: bits 0 A, 1 x0, 2 u, 3 dst, as PKPD_EXPM's (lane w928).
    PKPD_SIM          aa = [columns_f, columns_i (four column addresses each: pkpd/records.mojo), offsets (S + 1 i32), params (S P f32),
                            dose modifiers (S 4 n f32), x0 (S n f32), terms (1 + 5 PK_TERMS_MAX i32),
                            out (R n f32), stats (S 6 i32)];
                      pp = [method, route, n, S, R, P, dense, max_steps, max_ss_iter];
                      ff = [rtol, atol, max_step, first_step, ss_rtol, ss_atol].
                      On the GPU binding every address but terms' may be a hand-off word (core/device_lent.mojo): words of
                      the session's device, read and left there; with stats' one the answer is -1 and the caller looks
                      at the status words itself (pkpd/door_device.mojo `PkLent.failure`).
"""
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.native_descriptor_abi import NativeDescriptorCall

comptime PKPD_COUNT = 4
comptime PKPD_MODE = 0
comptime PKPD_EXPM = 1
comptime PKPD_EXPM_AFFINE = 2
comptime PKPD_SIM = 3


@fieldwise_init
struct PkpdSimRequest(Copyable, Movable):
    var columns_f: Int
    var columns_i: Int
    var offsets: Int
    var params: Int
    var dmod: Int
    var x0: Int
    var terms: Int
    var dst: Int     # lane final-pmx: was `out`, a reserved argument word the synthesized fieldwise __init__ would take
    var stats: Int
    var method: Int
    var route: Int
    var n: Int
    var subjects: Int
    var rows: Int
    var nparams: Int
    var dense: Int
    var max_steps: Int
    var max_ss_iter: Int
    var rtol: Float64
    var atol: Float64
    var max_step: Float64
    var first_step: Float64
    var ss_rtol: Float64
    var ss_atol: Float64


@fieldwise_init
struct PkpdDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def mode(self) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, PKPD_MODE, a, p, f)

    def expm(self, a_addr: Int, dst: Int, status: Int, b: Int, n: Int, there: Int = 0) raises -> Int:
        var a: Array[Int, 3] = [a_addr, dst, status]
        var p: Array[Int, 3] = [b, n, there]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, PKPD_EXPM, a, p, f)

    def expm_affine(self, a_addr: Int, x0: Int, u: Int, times: Int, dst: Int, status: Int, b: Int, n: Int,
                    m: Int, there: Int = 0) raises -> Int:
        var a: Array[Int, 6] = [a_addr, x0, u, times, dst, status]
        var p: Array[Int, 4] = [b, n, m, there]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, PKPD_EXPM_AFFINE, a, p, f)

    def sim(self, r: PkpdSimRequest) raises -> Int:
        var a: Array[Int, 9] = [r.columns_f, r.columns_i, r.offsets, r.params, r.dmod, r.x0, r.terms, r.dst, r.stats]
        var p: Array[Int, 9] = [r.method, r.route, r.n, r.subjects, r.rows, r.nparams, r.dense, r.max_steps,
                                r.max_ss_iter]
        var f: Array[Float64, 6] = [r.rtol, r.atol, r.max_step, r.first_step, r.ss_rtol, r.ss_atol]
        return native_descriptor_call_fixed(self.entry, PKPD_SIM, a, p, f)
