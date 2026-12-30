# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TANGENT UNITS of pbpk_simulate(sensitivity=...) (lane w1116; pharmadev/pharmadev_api.mojo PD_TANGENT): the
forward sensitivity equations of the PBPK model in one word of a subject's physiology row (or one initial amount),
integrated by the pharmacometrics engine's tangent methods (pkpd/codes.mojo THE TANGENT RUNS; pkpd/tangent_bodies.mojo).

A PBPK subject is the engine's linear model with one saturable term: its parameter row is `pb_rate_matrix`'s (the
rate matrix K, then the term's Vmax, Km and volume). So the derivative of the amounts along a physiology word is the
engine's tangent unit whose direction row is that row's derivative in the word (`pb_rate_matrix_tangent`): 2 PB_N
states, the amounts and their derivative. This file lays the units out on the host, for both columns, and hands the
engine its own simulation request (pkpd/pkpd_api.mojo PKPD_SIM), which each binding runs on its column
(pkpd/pkpd_host_run.mojo, pkpd/pkpd_device_run.mojo: one host task or one device thread a unit).

Laid out once per call, the subjects split over the host's cores: every subject's row once, every unit's direction
row once, then pkpd/door_run.mojo `pk_tangent_units` (the engine's own layout of a unit's parameter row, dose
modifiers and initial state). Reached only by a call that asks for sensitivities."""
from core.host_parallel import host_parallelize
from pkpd.bodies import FPtr
from pkpd.pkpd_dispatch import pk_word, pk_real, pk_fptr
from pkpd.codes import PK_METHOD_EXPM_TANGENT, PK_ROUTE_IV
from pkpd.door_run import pk_tangent_units, PK_DIR_INITIAL, PK_DIR_GIVEN, PK_DIR_BIO, PK_SUBJECTS_PER_TASK
from pharmadev.codes import PB_N, PB_PRM, PB_PHYS
from pharmadev.pbpk_bodies import pb_rate_matrix, pb_rate_matrix_tangent, pb_phys_ok


struct PdTangentUnits(Movable):
    """The engine's request of a PD_TANGENT call and the lists its addresses point into (kept until the engine
    returned). `bad`: the first subject whose physiology the model refuses (`pb_phys_ok`), or -1."""
    var rows: List[Float32]
    var dmod: List[Float32]
    var x0: List[Float32]
    var a: List[Int]
    var p: List[Int]
    var f: List[Float64]
    var bad: Int

    def __init__(out self):
        self.rows = List[Float32]()
        self.dmod = List[Float32]()
        self.x0 = List[Float32]()
        self.a = List[Int]()
        self.p = List[Int]()
        self.f = List[Float64]()
        self.bad = -1


def pd_tangent_units(aa: Int, pp: Int, ff: Int) -> PdTangentUnits:
    """The engine's simulation request of a PD_TANGENT request (its words: pharmadev/pharmadev_api.mojo)."""
    var units = PdTangentUnits()
    var method = pk_word(pp, 0)
    var s = pk_word(pp, 1)
    var unit_rows = pk_word(pp, 2)
    var mm = pk_word(pp, 3) != 0
    var dirs = pk_word(pp, 7)
    var first_word = pk_word(pp, 8)
    var phys = pk_fptr(pk_word(aa, 3))
    var linear = method == PK_METHOD_EXPM_TANGENT
    var nn = PB_N * PB_N
    # one half of a unit's row: K, and with the saturable term its three words (pkpd/tangent_bodies.mojo `pk_tangent_row`)
    var half = nn + 3 if mm else nn
    var n2 = 2 * PB_N
    var count = dirs * s
    # every subject's own row, then every unit's direction row, PB_PRM words each (the bodies write PB_PRM words)
    var base = List[Float32](length=s * PB_PRM, fill=Float32(0))
    var given = List[Float32](length=count * PB_PRM, fill=Float32(0))
    var bp = base.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var gp = given.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var per = PK_SUBJECTS_PER_TASK
    var tasks = (s + per - 1) // per
    var first = List[Int](length=max(tasks, 1), fill=-1)
    var fp = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(first.unsafe_ptr()))

    def rows_of(task: Int) {imm phys, imm bp, imm gp, imm fp, imm s, imm per, imm mm, imm dirs, imm first_word}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            if not pb_phys_ok(phys, i * PB_PHYS, mm):
                if fp[unsafe_offset=task] < 0:
                    fp[unsafe_offset=task] = i
                continue
            pb_rate_matrix(phys, i * PB_PHYS, mm, bp, i * PB_PRM)
            if first_word >= 0:
                for d in range(dirs):  # small-loop(directions: the group's physiology words)
                    pb_rate_matrix_tangent(phys, i * PB_PHYS, first_word + d, mm, gp, (d * s + i) * PB_PRM)

    host_parallelize(rows_of, tasks, s * (dirs + 1) * 8 * PB_PRM)
    for t in range(tasks):  # small-loop(tasks: the lowest refused subject)
        if first[t] >= 0 and units.bad < 0:
            units.bad = first[t]
    _ = len(first)
    var row_stride = n2 * n2 if linear else 2 * half
    units.rows = List[Float32](length=count * row_stride, fill=Float32(0))
    units.dmod = List[Float32](length=count * 4 * n2, fill=Float32(0))
    units.x0 = List[Float32](length=count * n2, fill=Float32(0))
    # the base and direction rows are read at their PB_PRM stride and `half` words of each are used: a unit's row holds
    # exactly what the engine's tangent field reads (K and the terms' words present, no more)
    # the engine's group: a physiology word moves the row (the caller's own direction rows above); -1 an initial amount;
    # -2 - b (audit w1116a) the dose modifier of block b of compartment d, the engine's dose directions (0 the
    # bioavailability, 1 the lag time: PK_DIR_BIO + b; the direction rows stay 0, the row does not move)
    var group = PK_DIR_GIVEN
    if first_word == -1:
        group = PK_DIR_INITIAL
    elif first_word < -1:
        group = PK_DIR_BIO + (-2 - first_word)
    pk_tangent_units(group, False, 0, False, linear, PB_N, s, dirs,
                     Int(base.unsafe_ptr()), PB_PRM, Int(given.unsafe_ptr()), PB_PRM, pk_word(aa, 4), pk_word(aa, 5),
                     Int(units.rows.unsafe_ptr()), row_stride, Int(units.dmod.unsafe_ptr()),
                     Int(units.x0.unsafe_ptr()), half)
    _ = len(base)
    _ = len(given)
    var addresses: List[Int] = [
        pk_word(aa, 0), pk_word(aa, 1), pk_word(aa, 2), Int(units.rows.unsafe_ptr()), Int(units.dmod.unsafe_ptr()),
        Int(units.x0.unsafe_ptr()), pk_word(aa, 6), pk_word(aa, 7), pk_word(aa, 8),
    ]
    var integers: List[Int] = [
        method, PK_ROUTE_IV, n2, count, unit_rows, row_stride, pk_word(pp, 4), pk_word(pp, 5), pk_word(pp, 6),
    ]
    var floats: List[Float64] = [
        pk_real(ff, 0), pk_real(ff, 1), pk_real(ff, 2), pk_real(ff, 3), pk_real(ff, 4), pk_real(ff, 5),
    ]
    units.a = addresses^
    units.p = integers^
    units.f = floats^
    return units^
