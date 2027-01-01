# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META DOOR'S ARITHMETIC, Python-free (lane FW-ENS, wave 6): the work the meta-estimators' public door
(bindings/trees_public_meta_door.mojo) did on data itself, moved here UNCHANGED so that the door keeps only
UNPACK (Python objects to typed values), one typed call and PACK. The door still drives nested estimators
through their own public methods (adapter work, it stays there); what is here is the arithmetic around them.

  * `meta_vote_dispatch`: which typed vote RUN (xtrees/trees_meta_vote_run.mojo) a Voting* predict /
    predict_proba / transform or a MultiOutputRegressor predict runs, by its kind and widths (the door's
    `_vote_dispatch`).
  * `meta_f64_zero`: one zero pass over a float64 accumulator (the door's `_vote_zero` on a refused vote round;
    core/ensemble_member.mojo `_zero_dst` before a META vote RUN: ONE body, two callers, the same stores).
  * `meta_given_rows`: THE GIVEN y of one unit, gathered into float64 words across the host cores (the body of
    the door's `_given_rows`, which keeps only the reads of its Python row-number Array). Not the same loop as
    core/ensemble_member.mojo `_fit_multi`'s `_given_column` (no row index there, and one task per output
    column instead of row chunks of one column), so the two stay two (same element expression).
  * `meta_cal_apply_one` and `meta_cal_finish`: a CalibratedClassifierCV predict_proba's calibrators applied
    to one pair's placed scores, on the door's route that does not take the fused program
    (`_calibrated_proba` with fewer than two classes: `_calibrated_probs`). The same glue ops in the same order
    with the same arguments. The placement itself (`_cal_scores`) is ONE body with the fit RUN's folds:
    xtrees/trees_calibrated_fit_run.mojo `meta_cal_place_scores` (lane ENS2).

No Python, no allocation that the door's code did not make, the same order of the same operations: no value
changes.
"""
from core.entry_table import EntryRef
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from xtrees.trees_meta_vote_run import (
    VoteMember, VoteRows, vote_soft_run, vote_codes_run, vote_regress_run, vote_transform_run, CalFit,
)
from xtrees.glue_calls import (
    xt_platt_apply_strided, xt_isotonic_predict_strided, xt_complement_pairs, xt_normalize_rows,
)

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

# The vote kinds of the door (bindings/trees_public_meta_door.mojo `_VOTE_*`): only the regressor kind
# changes which RUN is selected here.
comptime META_VOTE_REGRESS = 2


def meta_f64_zero(acc: Int, count: Int):
    """`count` float64 words at `acc` set to +0.0, in index order (the door's `_vote_zero`: a refused vote
    round may have written part of its scratch; core `_zero_dst`: the accumulator a META vote RUN sums into)."""
    var p = _F64P(unsafe_from_address=acc)
    for i in range(count):  # small-loop(one zero pass over one accumulator, once per call or per refused round)
        p[unsafe_offset=i] = 0.0


def meta_vote_dispatch(glue: EntryRef, rows: VoteRows, members: List[VoteMember], kind: Int, soft: Bool, k: Int,
                       acc: Int, codes: Int, width: Int) raises -> Int:
    """The door's `_vote_dispatch`, unchanged: a transform block (`width` > 0) `vote_transform_run`; the
    regressor's average `vote_regress_run`; a classifier's codes (`codes` nonzero) `vote_codes_run`; else the
    soft probabilities `vote_soft_run`. Answers the RUN's refused member index (VOTE_ALL_ANSWERED: none)."""
    if width > 0:
        return vote_transform_run(glue, rows, members, k, soft, width, acc)
    if kind == META_VOTE_REGRESS:
        return vote_regress_run(glue, rows, members, acc)
    if codes != 0:
        return vote_codes_run(glue, rows, members, k, soft, acc, codes)
    return vote_soft_run(glue, rows, members, k, acc)


# MOVED (lane ENS2, wave 6): `meta_cal_place_scores` to xtrees/trees_calibrated_fit_run.mojo, where the fit
# RUN's `_cal_fold_scores` calls the same body (it could not stay here: this file imports that one).


def meta_cal_apply_one(glue: EntryRef, s: Int, c: Int, acc: Int, n: Int, k: Int, j: Int, fit: CalFit) raises:
    """`CalibratedClassifierCV._calibrated`, one calibrator (the door's `_calibrated_probs` loop body,
    unchanged): calibrator j (Platt's a, b, else isotonic knots) applied to scores column j of `s` (n x `c`)
    into column j (k == 2: column 1) of the float64 `acc` (n x w, w = 2 if k == 2 else k). The door reads
    calibrator j's words and calls this before it reads calibrator j + 1 (its old order: a malformed
    calibrator raises after the earlier ones were applied, as before); `meta_cal_finish` then ends the pair."""
    var w = 2 if k == 2 else k
    var col = 1 if k == 2 else j
    if not fit.isotonic:
        _ = xt_platt_apply_strided(glue, s, acc, n, fit.a, fit.b, n * c, c, j, n * w, w, col)
    else:
        _ = xt_isotonic_predict_strided(glue, fit.knots_x, fit.knots_y, s, acc, fit.m, n, n * c, c, j, n * w, w,
                                        col)


def meta_cal_finish(glue: EntryRef, acc: Int, n: Int, k: Int) raises:
    """The end of the door's `_calibrated_probs` after every calibrator (unchanged): the complement pairs
    (k == 2) or the row normalization of the float64 `acc`."""
    if k == 2:
        _ = xt_complement_pairs(glue, acc, n)
        return
    _ = xt_normalize_rows(glue, acc, n, k)


def meta_given_rows(src: Int, dtype: Int, width: Int, col: Int, rows_at: Int, wide: Bool,
                    unit_n: Int) -> List[Float64]:
    """THE GIVEN y of one unit (lane mf-tail5; the door's `_given_rows` body, unchanged): the `unit_n` rows of
    column `col` of the given row-major view at `src` (`width` columns, element type `dtype`: MEMBER_I64,
    MEMBER_I32, else float64), as float64 words (exact for float64, int32 and |int64| <= 2^53). `rows_at`:
    0 for rows 0 .. unit_n-1, else the address of `unit_n` row numbers (int64 when `wide`, else int32). The
    rows are split across the host's workers. The caller checked `col` < `width` and the row counts."""
    var gathered = List[Float64](length=max(unit_n, 1), fill=0.0)
    var dst = Int(gathered.unsafe_ptr())
    var tasks = host_predict_task_count_work(unit_n, unit_n)
    var chunk = host_predict_chunk(unit_n, tasks)

    def task(t: Int) {imm src, imm dtype, imm width, imm col, imm rows_at, imm wide, imm dst, imm chunk, imm unit_n}:
        var target = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        var begin = t * chunk
        var end = min(begin + chunk, unit_n)
        for i in range(begin, end):
            var r = i
            if rows_at != 0:
                r = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=rows_at)[i]) if wide else Int(
                    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=rows_at)[i])
            var at = r * width + col
            if dtype == MEMBER_I64:
                target[i] = Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[at])
            elif dtype == MEMBER_I32:
                target[i] = Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[at])
            else:
                target[i] = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)[at]

    host_parallelize(task, max(tasks, 1))
    gathered.resize(unit_n, 0.0)
    return gathered^
