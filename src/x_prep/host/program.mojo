# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The prep lane's host runner: the same program as x_prep/device.mojo, on
the caller's arena, in place. No accelerator import, so the CPU-only host
binding compiles it.

THE THREAD SPLIT (lane prep-cpu, 2026-09-28). The device launches one thread
per unit of a stage, all at once, and joins before the next stage; a unit
therefore reads only what earlier stages wrote and writes only its own
outputs (x_prep/common.mojo: every loop INSIDE a unit is its reduction
order). The host runs the same contract: each stage's units are cut into
contiguous ranges of `t`, one task per range, run by `host_parallelize` in
the calling thread's floating-point environment (DEVIATION 5900), joined
before the next stage. Which thread runs a unit never changes what the unit
computes, so the bits are the serial walk's at every task count
(MOJOLEARN_CPU_THREADS = 1, 3 or the default; `core/host_predict_threads.mojo`
holds the one count policy). THIS IS NOT A NUMERIC ROW.

The stage of one op word is x_prep/host/stages.mojo `host_stage`; which stage a
word runs is x_prep/host/seam_stages.mojo's (lane w860, 2026-12-25)."""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from x_prep.common import FP, IP, STAGE_INTS
from x_prep.units import N_OPS
from x_prep.py2mojo import P2M_BASE, P2M_N
from x_prep.fam2 import F2_BASE, F2_N
from x_prep.host.seam_stages import seam_host_stage_admit, seam_host_stage_run, seam_host_stages
from x_prep.markers import SC_BASE, SC_N
from x_prep.sc_prep import SP_BASE, SP_N
from x_prep.stats_tests import ST_BASE
from x_prep.stage_split import check_stage_kinds


def run_program_host(arena_addr: Int, arena_len: Int, prog_addr: Int, stages: Int) raises:
    run_program_host_ptr(FP(unsafe_from_address=arena_addr), arena_len, IP(unsafe_from_address=prog_addr), stages)


def run_program_host_ptr(f: FP, arena_len: Int, qbase: IP, stages: Int) raises:
    comptime assert N_OPS <= P2M_BASE, "x_prep: the base kinds must end below P2M_BASE"
    comptime assert P2M_BASE + P2M_N <= F2_BASE, "x_prep: the P2M kinds must end below F2_BASE"
    comptime assert F2_BASE + F2_N <= SC_BASE, "x_prep: the F2 kinds must end below SC_BASE"
    comptime assert SC_BASE + SC_N <= SP_BASE, "x_prep: the SC kinds must end below SP_BASE"
    comptime assert SP_BASE + SP_N <= ST_BASE, "x_prep: the SP kinds must end below ST_BASE"
    check_stage_kinds()
    # THE STAGE DISPATCH (x_prep/host/seam_stages.mojo): nothing is built per run
    var table = seam_host_stages()
    for s in range(stages):
        seam_host_stage_admit(table, Int(qbase.unsafe_load(s * STAGE_INTS)))
    for s in range(stages):
        var op = Int(qbase.unsafe_load(s * STAGE_INTS))
        var total = Int(qbase.unsafe_load(s * STAGE_INTS + 1))
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C08_GROUPED_OUTPUT (no A/B recorded for the opt-in arm) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 5b9c50922b.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_GROUPED_OUTPUT.expdel2-22-linear.patch
        var q = qbase + (s * STAGE_INTS + 2)
        seam_host_stage_run(table, op, total, f, q)
