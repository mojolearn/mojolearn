# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    PD_DRC   aa = [dose (R f32), response (R f32), weights (R f32, or 0), offsets (C + 1 i32), start (C P f32, or 0),
                   params (C P f32), se (C P f32), stats (PD_DRC_STATS C f32), ints (PD_DRC_INTS C i32)];
             pp = [model, C, R, P, max_iter, has_weights, has_start]; ff = [rel_tol].
    PD_PBPK  aa = [columns_f, columns_i (four column addresses each: pkpd/records.mojo), offsets (S + 1 i32), physiology (S PB_PHYS f32),
                   dose modifiers (S 4 PB_N f32), x0 (S PB_N f32), terms (1 + 5 PK_TERMS_MAX i32),
                   amounts (R PB_N f32), concentrations (R PB_CONC f32), stats (S PK_STAT_WORDS i32)];
             pp = [method, S, R, saturable, dense, max_steps, max_ss_iter];
             ff = [rtol, atol, max_step, first_step, ss_rtol, ss_atol] (the pkpd engine's options).
    PD_BE    aa = [test (n_t M f64), reference (n_r M f64), sequence (n_t i32, or 0), table (PD_BE_WORDS M f64),
                   refusals (2 M i32)]; pp = [design, n_t, n_r, M]; ff = [alpha, theta1, theta2] (lane
             cov-nf-c-gpu-bayesbe, 2026-12-01: bioequivalence on both columns, pharmadev/be_bodies.mojo).
"""
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.native_descriptor_abi import NativeDescriptorCall

comptime PD_ABI = "mojolearn.pharmadev.native.v1"
comptime PD_COUNT = 7
comptime PD_MODE = 0
comptime PD_NCA = 1
comptime PD_DRC = 2
comptime PD_PBPK = 3
comptime PD_BE = 4
# lane w1116: THE TANGENT UNITS of pbpk_simulate(sensitivity=...), one unit per (direction, subject): unit d S + i is
# subject i along word first_word + d of its physiology row (first_word -1: along initial amount d; -2: along
# compartment d's bioavailability; -3: along compartment d's lag time, the engine's dose directions), 2 PB_N states, the
# amounts and their derivative (pkpd/codes.mojo THE TANGENT RUNS; pharmadev/tangent_run.mojo lays the units out and
# hands them to the pharmacometrics engine's own simulation units on this binding's column).
#     PD_TANGENT  aa = [columns_f, columns_i (the records once per direction: dirs R rows), offsets (dirs S + 1 i32),
#                       physiology (S PB_PHYS f32), dose modifiers (S 4 PB_N f32), x0 (S PB_N f32),
#                       terms (1 + 5 PK_TERMS_MAX i32), out (dirs R x 2 PB_N f32), stats (dirs S PK_STAT_WORDS i32)];
#                 pp = [tangent method, S, dirs R, saturable, dense, max_steps, max_ss_iter, dirs, first_word];
#                 ff = [rtol, atol, max_step, first_step, ss_rtol, ss_atol].
# Nothing of PD_PBPK reads this operation, and a call that asks no sensitivity sends none.
comptime PD_TANGENT = 5
# lane w1121: THE CONCENTRATION SENSITIVITIES of the same call, one unit per (subject, direction) as above: the
# derivative of every concentration column from the derivative of the amounts (pharmadev/pbpk_bodies.mojo
# `pb_conc_tangent_unit`, one body of both columns). Lane w1116 made these words on the host for a GPU request too;
# they are now made on the column the caller asked for (audit w1116a open item 1).
#     PD_CONC  aa = [sensitivities (R PB_N dirs f32), amounts (R PB_N f32), physiology (S PB_PHYS f32),
#                    offsets (S + 1 i32), out (R PB_CONC dirs f32)];
#              pp = [S, R, dirs, first_word]; ff = [].
comptime PD_CONC = 6


@fieldwise_init
struct PdConcRequest(Copyable, Movable):
    var sens: Int
    var amounts: Int
    var phys: Int
    var offsets: Int
    var dst: Int     # not `out`: a reserved argument word
    var subjects: Int
    var rows: Int
    var dirs: Int
    var first_word: Int


@fieldwise_init
struct PdTangentRequest(Copyable, Movable):
    var columns_f: Int
    var columns_i: Int
    var offsets: Int
    var phys: Int
    var dmod: Int
    var x0: Int
    var terms: Int
    var dst: Int
    var stats: Int
    var method: Int
    var subjects: Int
    var rows: Int
    var saturable: Int
    var dense: Int
    var max_steps: Int
    var max_ss_iter: Int
    var dirs: Int
    var first_word: Int
    var rtol: Float64
    var atol: Float64
    var max_step: Float64
    var first_step: Float64
    var ss_rtol: Float64
    var ss_atol: Float64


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
struct PdDrcRequest(Copyable, Movable):
    var dose: Int
    var response: Int
    var weights: Int
    var offsets: Int
    var start: Int
    var params: Int
    var se: Int
    var stats: Int
    var ints: Int
    var model: Int
    var curves: Int
    var rows: Int
    var nparams: Int
    var max_iter: Int
    var has_weights: Int
    var has_start: Int
    var rel_tol: Float64


@fieldwise_init
struct PdPbpkRequest(Copyable, Movable):
    var columns_f: Int
    var columns_i: Int
    var offsets: Int
    var phys: Int
    var dmod: Int
    var x0: Int
    var terms: Int
    var amounts: Int
    var conc: Int
    var stats: Int
    var method: Int
    var subjects: Int
    var rows: Int
    var saturable: Int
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
struct PdBeRequest(Copyable, Movable):
    var test: Int
    var reference: Int
    var sequence: Int
    var table: Int
    var err: Int
    var design: Int
    var n_t: Int
    var n_r: Int
    var metrics: Int
    var alpha: Float64
    var theta1: Float64
    var theta2: Float64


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

    def drc(self, r: PdDrcRequest) raises -> Int:
        var a: Array[Int, 9] = [r.dose, r.response, r.weights, r.offsets, r.start, r.params, r.se, r.stats, r.ints]
        var p: Array[Int, 7] = [r.model, r.curves, r.rows, r.nparams, r.max_iter, r.has_weights, r.has_start]
        var f: Array[Float64, 1] = [r.rel_tol]
        return native_descriptor_call_fixed(self.entry, PD_DRC, a, p, f)

    def pbpk(self, r: PdPbpkRequest) raises -> Int:
        var a: Array[Int, 10] = [r.columns_f, r.columns_i, r.offsets, r.phys, r.dmod, r.x0, r.terms, r.amounts, r.conc,
                                 r.stats]
        var p: Array[Int, 7] = [r.method, r.subjects, r.rows, r.saturable, r.dense, r.max_steps, r.max_ss_iter]
        var f: Array[Float64, 6] = [r.rtol, r.atol, r.max_step, r.first_step, r.ss_rtol, r.ss_atol]
        return native_descriptor_call_fixed(self.entry, PD_PBPK, a, p, f)

    def tangent(self, r: PdTangentRequest) raises -> Int:
        """PD_TANGENT (lane w1116): the tangent units of pbpk_simulate(sensitivity=...)."""
        var a: Array[Int, 9] = [r.columns_f, r.columns_i, r.offsets, r.phys, r.dmod, r.x0, r.terms, r.dst, r.stats]
        var p: Array[Int, 9] = [r.method, r.subjects, r.rows, r.saturable, r.dense, r.max_steps, r.max_ss_iter,
                                r.dirs, r.first_word]
        var f: Array[Float64, 6] = [r.rtol, r.atol, r.max_step, r.first_step, r.ss_rtol, r.ss_atol]
        return native_descriptor_call_fixed(self.entry, PD_TANGENT, a, p, f)

    def conc(self, r: PdConcRequest) raises -> Int:
        """PD_CONC (lane w1121): the concentration sensitivities of pbpk_simulate(sensitivity=...)."""
        var a: Array[Int, 5] = [r.sens, r.amounts, r.phys, r.offsets, r.dst]
        var p: Array[Int, 4] = [r.subjects, r.rows, r.dirs, r.first_word]
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, PD_CONC, a, p, f)

    def be(self, r: PdBeRequest) raises -> Int:
        var a: Array[Int, 5] = [r.test, r.reference, r.sequence, r.table, r.err]
        var p: Array[Int, 4] = [r.design, r.n_t, r.n_r, r.metrics]
        var f: Array[Float64, 3] = [r.alpha, r.theta1, r.theta2]
        return native_descriptor_call_fixed(self.entry, PD_BE, a, p, f)
