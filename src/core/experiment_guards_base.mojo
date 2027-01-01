# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Opt-in strategy admission for the base bindings (base, metrics, preprocessing, x_prep, x_metrics, the scoped GEMM probe).

Each binding of this family imports BASE_GUARDS_OK and asserts it in its build function, so every compile of one of
those bindings (per-binding or merged) evaluates these guards. A guard whose define is read in code by bindings
of more than one family belongs in core/six_lane_experiment_guards.mojo, which every binding reaches through
checks/numerics.mojo.
"""
from std.sys.compile import is_defined, get_defined_int
# The entries below moved verbatim, in their original order, from core/six_lane_experiment_guards.mojo on
# 2026-11-04 (lane split-hot-groups; the placement of each entry is docs/build/guard_split.json). A header comment
# that headed lines of several families is carried with each of them.


def _check_configuration() -> Bool:
    # Restore: git apply experiments/removed/MOJOLEARN_APPLE_FAST_GEMM_TN_V1_OFF.patch
    comptime assert not is_defined["MOJOLEARN_APPLE_FAST_GEMM_TN_V1_OFF"](), "removed 2026-11-15 (lane/expdel-06-base-cluster-kernel): APPLE_FAST_GEMM_TN_V1_OFF (FAST+Apple rollback of square gemm_tn past split-K to the vendor matmul) is gone; IDENTICAL's gemm_tn_identical_v1 arm is the FAST+Apple path (ols istella 2,219 -> 935 ms, tier-ols-tnv1b); restore: experiments/removed/MOJOLEARN_APPLE_FAST_GEMM_TN_V1_OFF.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_HPDEV_INIT_OFF.patch
    comptime assert not is_defined["MOJOLEARN_IDN_HPDEV_INIT_OFF"](), "removed 2026-11-15 (lane/expdel2-02-base): IDN_HPDEV_INIT_OFF (old path, never measured) is gone; the default is kept; code at 2136ab3bb0; restore: experiments/removed/MOJOLEARN_IDN_HPDEV_INIT_OFF.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_HPDEV_NORMAL_OFF.patch
    comptime assert not is_defined["MOJOLEARN_IDN_HPDEV_NORMAL_OFF"](), "removed 2026-11-15 (lane/expdel2-02-base): IDN_HPDEV_NORMAL_OFF (old path, never measured) is gone; the default is kept; code at 31aef6de0f; restore: experiments/removed/MOJOLEARN_IDN_HPDEV_NORMAL_OFF.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_FAST_BLOCK_SCAN_SHUFFLE.patch
    comptime assert not is_defined["MOJOLEARN_FAST_BLOCK_SCAN_SHUFFLE"](), "removed 2026-11-15 (lane/expdel2-03-base): FAST_BLOCK_SCAN_SHUFFLE (Block scan (FAST)) is gone: no record: no A/B recorded for the opt-in arm (V2 rule a); code at a9903cb728; restore: experiments/removed/MOJOLEARN_FAST_BLOCK_SCAN_SHUFFLE.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_MUTEX_SPIN_RELAXED.patch
    comptime assert not is_defined["MOJOLEARN_MUTEX_SPIN_RELAXED"](), "removed 2026-11-15 (lane/expdel2-03-base): MUTEX_SPIN_RELAXED (Device mutex) is gone: no record: no A/B recorded for the opt-in arm (V2 rule a); code at b616f3bc41; restore: experiments/removed/MOJOLEARN_MUTEX_SPIN_RELAXED.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CACHE_CTX_KEY_DEVICE_ID.patch
    comptime assert not is_defined["MOJOLEARN_IDN_CACHE_CTX_KEY_DEVICE_ID"](), "removed 2026-11-15 (lane/expdel2-03-base): IDN_CACHE_CTX_KEY_DEVICE_ID (Process caches (ctx key)) is gone: no record: no A/B recorded for the opt-in arm (V2 rule a); code at b789195239; restore: experiments/removed/MOJOLEARN_IDN_CACHE_CTX_KEY_DEVICE_ID.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CACHE_CTX_KEY_OFF.patch
    comptime assert not is_defined["MOJOLEARN_IDN_CACHE_CTX_KEY_OFF"](), "removed 2026-11-15 (lane/expdel2-03-base): IDN_CACHE_CTX_KEY_OFF (Process caches (ctx key)) is gone: no record: no A/B recorded for the old path (V2 rule b); code at afc5c11e5b; restore: experiments/removed/MOJOLEARN_IDN_CACHE_CTX_KEY_OFF.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_HPDEV_FOLDS_OFF.patch
    comptime assert not is_defined["MOJOLEARN_IDN_HPDEV_FOLDS_OFF"](), "removed 2026-11-15 (lane/expdel2-03-base): IDN_HPDEV_FOLDS_OFF (Hot-path device folds) is gone: no record: no A/B recorded for the old path (V2 rule b); code at b24fd9c2c3; restore: experiments/removed/MOJOLEARN_IDN_HPDEV_FOLDS_OFF.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_ENTRY_TABLE_HEAP_OUTPUT.patch
    comptime assert not is_defined["MOJOLEARN_ENTRY_TABLE_HEAP_OUTPUT"](), "removed 2026-11-15 (lane/expdel2-03-base): ENTRY_TABLE_HEAP_OUTPUT (Entry table calls) is gone: no record: no A/B recorded for the opt-in arm (V2 rule a); code at d5699d97e3; restore: experiments/removed/MOJOLEARN_ENTRY_TABLE_HEAP_OUTPUT.patch"
    # Lane expdel2-09-base (2026-11-15): unmeasured arms deleted, plan EXPERIMENT_DELETIONS_V2_2026-11-15 (git history) (docs/TOMBSTONES.md).
    # MOJOLEARN_AFCL_P04: refusal removed 2026-11-15 (restored by lane/restore-apple-fast-classical: Apple fast paused, not abandoned; opt-in, default off; see docs/TOMBSTONES.md Restored table)
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFCL_P04.purge-classical.patch
    comptime assert not is_defined["MOJOLEARN_AFCL_P04"](), "removed 2026-12-03 (lane/purge-classical): AFCL_P04 (never measured Apple fast opt-in arm, restored 2026-11-15) is gone; the default is kept; code at c5085ac112; see docs/TOMBSTONES.md"
    # MOJOLEARN_AFCL_P09: refusal removed 2026-11-15 (restored by lane/restore-apple-fast-classical: Apple fast paused, not abandoned; opt-in, default off; see docs/TOMBSTONES.md Restored table)
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFCL_P09.purge-classical.patch
    comptime assert not is_defined["MOJOLEARN_AFCL_P09"](), "removed 2026-12-03 (lane/purge-classical): AFCL_P09 (never measured Apple fast opt-in arm, restored 2026-11-15) is gone; the default is kept; code at c5085ac112; see docs/TOMBSTONES.md"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAM_BLOCKED_OFF.patch
    comptime assert not is_defined["MOJOLEARN_IDN_GRAM_BLOCKED_OFF"](), "removed 2026-11-15 (lane/expdel2-09-base): IDN_GRAM_BLOCKED_OFF (old path, never measured) is gone; the default is kept; code at 2b7e58bca5; restore: experiments/removed/MOJOLEARN_IDN_GRAM_BLOCKED_OFF.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAM_ROWTILE.patch
    comptime assert not is_defined["MOJOLEARN_IDN_GRAM_ROWTILE"](), "removed 2026-11-15 (lane/expdel2-09-base): IDN_GRAM_ROWTILE (opt-in arm, never measured) is gone; the default is kept; code at eb6ccbf3bc; restore: experiments/removed/MOJOLEARN_IDN_GRAM_ROWTILE.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAM_ROWS_512.patch
    comptime assert not is_defined["MOJOLEARN_IDN_GRAM_ROWS_512"](), "removed 2026-11-15 (lane/expdel2-09-base): IDN_GRAM_ROWS_512 (opt-in arm, never measured) is gone; the default is kept; code at 00a8ccee0a; restore: experiments/removed/MOJOLEARN_IDN_GRAM_ROWS_512.patch"
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAM_ROWS_8192.patch
    comptime assert not is_defined["MOJOLEARN_IDN_GRAM_ROWS_8192"](), "removed 2026-11-15 (lane/expdel2-09-base): IDN_GRAM_ROWS_8192 (opt-in arm, never measured) is gone; the default is kept; code at 46e0b201cf; restore: experiments/removed/MOJOLEARN_IDN_GRAM_ROWS_8192.patch"
    # Lane expdel2-16-decomposition (2026-11-15): unmeasured arms and superseded old paths deleted, plan EXPERIMENT_DELETIONS_V2_2026-11-15 (git history) (docs/TOMBSTONES.md).
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GATES_OFF.patch
    comptime assert not is_defined["MOJOLEARN_IDN_GATES_OFF"](), "removed 2026-11-15 (lane/expdel2-16-decomposition): IDN_GATES_OFF (old path) is gone; the default is kept; code at d224fbc6f5; restore: experiments/removed/MOJOLEARN_IDN_GATES_OFF.patch"
    # MOJOLEARN_AFCL_P07: refusal removed 2026-11-15 (restored by lane/restore-apple-fast-classical: Apple fast paused, not abandoned; opt-in, default off; see docs/TOMBSTONES.md Restored table)
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFCL_P07.purge-classical.patch
    comptime assert not is_defined["MOJOLEARN_AFCL_P07"](), "removed 2026-12-03 (lane/purge-classical): AFCL_P07 (never measured Apple fast opt-in arm, restored 2026-11-15) is gone; the default is kept; code at c5085ac112; see docs/TOMBSTONES.md"
    # MOJOLEARN_AFCL_P08: refusal removed 2026-11-15 (restored by lane/restore-apple-fast-classical: Apple fast paused, not abandoned; opt-in, default off; see docs/TOMBSTONES.md Restored table)
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFCL_P08.purge-classical.patch
    comptime assert not is_defined["MOJOLEARN_AFCL_P08"](), "removed 2026-12-03 (lane/purge-classical): AFCL_P08 (never measured Apple fast opt-in arm, restored 2026-11-15) is gone; the default is kept; code at c5085ac112; see docs/TOMBSTONES.md"
    # ---- end lane fx-old-arms-triage
    # ---- lane fx-verdicts5 (2026-11-20): verdicts of A/B round 3 (NVIDIA L40S, wheel 28a780604c, job nvc-ab-20261120T063324Z-c630ad)
    # MOJOLEARN_MSEL_FAST_LC_TEST_REUSE (bindings/msel_cv_door.mojo): promoted to the default; the old opt-in name is refused.
    comptime assert not is_defined["MOJOLEARN_MSEL_FAST_LC_TEST_REUSE"](), "promoted 2026-11-20 (lane/fx-verdicts5, A/B round 3 NVIDIA L40S, wheel 28a780604c, job nvc-ab-20261120T063324Z-c630ad, one run per arm, learning-curve istella 0.853, taxi 0.956, scores and digests equal): it is the default; drop the define (the -D MOJOLEARN_MSEL_FAST_LC_TEST_REUSE_OFF old form was deleted 2026-11-23)"
    # ---- end lane ab-prep-transformer
    # ---- lane ab-prep-classical (2026-11-23): owed arms closed without a run (plumbing, rule 2026-11-22) or from the record
    # TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MEMBER_SET_OFF.patch; record in docs/TOMBSTONES.md.
    comptime assert not is_defined["MOJOLEARN_MEMBER_SET_OFF"](), "removed 2026-11-23 (lane/ab-prep-classical, removed without measurement: plumbing, rule 2026-11-22: the member set calls the same family member entries the per-member fit doors reach; only the per-member door, its re-admission and Python publication went); code at 4d76a9e16e; restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MEMBER_SET_OFF.patch"
    # TOMBSTONE: MOJOLEARN_MSEL_MEMBER_UNITS_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MSEL_MEMBER_UNITS_OFF.patch; record in docs/TOMBSTONES.md.
    comptime assert not is_defined["MOJOLEARN_MSEL_MEMBER_UNITS_OFF"](), "removed 2026-11-23 (lane/ab-prep-classical, removed without measurement: plumbing, rule 2026-11-22: the member units and refit call the same family member entries the Python units reach through each clone's fit door; only the per-unit Python clone, fit door and publication went); code at 4d76a9e16e; restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MSEL_MEMBER_UNITS_OFF.patch"
    # TOMBSTONE: MOJOLEARN_MSEL_FAST_LC_TEST_REUSE_OFF (decided: winner promoted, A/B round 3) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MSEL_FAST_LC_TEST_REUSE_OFF.patch; record in docs/TOMBSTONES.md.
    comptime assert not is_defined["MOJOLEARN_MSEL_FAST_LC_TEST_REUSE_OFF"](), "removed 2026-11-23 (lane/ab-prep-classical, decided from A/B round 3 NVIDIA L40S host 2ef132a6de04, wheel 28a780604c, job nvc-ab-20261120T063324Z-c630ad, one run per arm, scores and digests equal: learning-curve istella 0.853, taxi 0.956 of the old form; EXP:4557): the once-per-unit test gather is gone; code at 4d76a9e16e; restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MSEL_FAST_LC_TEST_REUSE_OFF.patch"
    # MOJOLEARN_METRICS_JOINT_COUNTS: refusal removed 2026-12-30 (restored by lane w1186: opt-in, default off; see docs/TOMBSTONES.md Restored table)
    return True


comptime BASE_GUARDS_OK = _check_configuration()
