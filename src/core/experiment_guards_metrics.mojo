# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Opt-in strategy admission for the metrics.

Each unit of this family imports METRICS_GUARDS_OK and asserts it in its entry; the single library asserts every family's
(core/guards_gathered.mojo). A guard whose define is read in code of more than one family belongs in
core/six_lane_experiment_guards.mojo. The entries below moved verbatim, in their order, from
core/experiment_guards_base.mojo (lane w1185, 2026-12-30), each under the comments that headed it there.
"""
from std.sys.compile import is_defined, get_defined_int


def _check_configuration() -> Bool:
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C01_LEAF.patch
    comptime assert not is_defined["MOJOLEARN_CLASSICAL_C01_LEAF"](), "removed 2026-11-15 (lane/expdel2-07-base): CLASSICAL_C01_LEAF (Metrics (regression-metrics PairSum leaf length sweep 32/64/128, IDENTICAL)) was opt-in arm; EXP:1530 DROPPED-slower record, no winning arm; the opt-in arm is gone and the default path is unchanged; code recoverable at 561d08802a; see docs/TOMBSTONES.md"
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C05_PHASE_SCRATCH.patch
    comptime assert not is_defined["MOJOLEARN_CLASSICAL_C05_PHASE_SCRATCH"](), "removed 2026-11-15 (lane/expdel2-07-base): CLASSICAL_C05_PHASE_SCRATCH (Metrics (x_metrics plan phase scratch, IDENTICAL)) was unmeasured opt-in arm; the opt-in arm is gone and the default path is unchanged; code recoverable at 1ebc49831d; see docs/TOMBSTONES.md"
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C09_REG_BUNDLE.patch
    comptime assert not is_defined["MOJOLEARN_CLASSICAL_C09_REG_BUNDLE"](), "removed 2026-11-15 (lane/expdel2-07-base): CLASSICAL_C09_REG_BUNDLE (Metrics (regression metric bundle, IDENTICAL)) was unmeasured opt-in arm; the opt-in arm is gone and the default path is unchanged; code recoverable at eb41a7f7fc; see docs/TOMBSTONES.md"
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C10_RANK_REUSE.patch
    comptime assert not is_defined["MOJOLEARN_CLASSICAL_C10_RANK_REUSE"](), "removed 2026-11-15 (lane/expdel2-07-base): CLASSICAL_C10_RANK_REUSE (Metrics (rank reuse across metrics, IDENTICAL)) was unmeasured opt-in arm; the opt-in arm is gone and the default path is unchanged; code recoverable at cf7f3199b2; see docs/TOMBSTONES.md"
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C12_SPARSE_COUNTS.patch
    comptime assert not is_defined["MOJOLEARN_CLASSICAL_C12_SPARSE_COUNTS"](), "removed 2026-11-15 (lane/expdel2-07-base): CLASSICAL_C12_SPARSE_COUNTS (Metrics (sparse confusion counts, IDENTICAL)) was unmeasured opt-in arm; the opt-in arm is gone and the default path is unchanged; code recoverable at 9f2212b4b1; see docs/TOMBSTONES.md"
    # ---- end lane expdel2-36-neural-series-linear
    # ---- lane fx-verdicts (2026-11-18): A/B verdicts of ab2 (NVIDIA L40S, wheel d652a4b0a1)
    # TOMBSTONE: MOJOLEARN_METRICS_FAST_DENSE_LABELS_OFF (LOSER: radix route 3.62x slower geomean, 68 of 72 metric cells slower, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fx-verdicts; code recoverable at 0c65d61fed.
    # Restore: git apply experiments/removed/MOJOLEARN_METRICS_FAST_DENSE_LABELS_OFF.patch; record in docs/TOMBSTONES.md.
    comptime assert not is_defined["MOJOLEARN_METRICS_FAST_DENSE_LABELS_OFF"](), "removed 2026-11-18 (lane/fx-verdicts, A/B ab2 NVIDIA L40S, wheel d652a4b0a1, one run per arm): the LSD radix label encode was slower on 68 of 72 classification metric cells (arm/base geomean 3.62, median 4.16), digests and scores equal; the dense label table is the one route for in-range signed labels; recoverable at 0c65d61fed"
    # ---- end lane owed-deletions
    # lane w1140 (2026-12-30): a dead name of the metrics (docs/TOMBSTONES.md)
    comptime assert not is_defined["MOJOLEARN_PY2MOJO_core_OFF"](), "removed 2026-12-30 (lane/w1140): MOJOLEARN_PY2MOJO_core_OFF (nothing read it); restore: experiments/removed/MOJOLEARN_PY2MOJO_core_OFF.patch"
    return True


comptime METRICS_GUARDS_OK = _check_configuration()
