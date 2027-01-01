# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the feature-selection door (bindings/prep_select_native_door.mojo):
the typed builders and checks of mutual_info_classif / mutual_info_regression
and of RFE's elimination rounds (lane bm-rest-sel, 2026-11-23;
docs/plans/PYTHON_AT_THE_BOUNDARY.md). No Python import
(tools/python_free_dirs.sh): no Python object parameter, field, local or
import.

The door is UNPACK (the arguments' admission, X and the targets as owners of
its program, the selected image's words read once), one builder here per
program on the typed program (`EncProgram` for the mutual information,
`ClsProgram` for RFE), the door's typed run of that program, then PACK (the
returned Array, the fitted attributes). The builders make the allocations,
input records and stages the door's builders made, in the same order, so no
bit moves.

Mutual information, in the door's order:
  1. `mi_mask_of_bools` / `mi_mask_of_indices`: the `discrete_features` mask
     from its admitted values, `mi_columns` the continuous and discrete
     column ids.
  2. A discrete target: `mi_class_count_stage` (one program), then
     `mi_int_words` and `mi_class_check`.
  3. `mi_gather_stage` (one program each): the continuous block when a
     discrete column is present, the discrete block when one is present;
     the discrete block's categories are the encoders' category fit.
  4. `mi_stage`: the one scoring program; `mi_scatter` the scores to their
     columns. Every feature is an independent unit of each stage (the x_prep
     runner spreads a stage's `total` units over the device or the host
     cores); nothing here loops over rows.

RFE, per elimination round (serial by nature: a round's block is chosen from
the previous round's importances):
  1. Over the native member (core/member_abi.mojo): `rfe_member_importances`
     fits a new state on the round's block and exports its importance block
     as native words (the caller holds the state's call and frees it).
     (Lane mf-rfe7: every RFE fit runs over a member; the door's rounds over
     the estimator's own attribute reads are deleted.)
  2. `rfe_round_stage`: the importance keys (squared and summed over rows
     for a coefficient block), c2_rfe_step on the support, c2_rfe_rank, then
     the next block (`rfe_block_stage`: c2_rfe_keep and gather_cols).
`rfe_first_stage` stages the first block from the all-ones support,
`rfe_select_count` / `rfe_step_count` resolve n_features_to_select and step,
`rfe_member_fit` is the final fit over a native member. `rfe_member_source` / `rfe_member_source_named` pick a
member kind's importance block for the getter (`rfe_named_block`: a named feature-wide attribute), or the
refusal of a kind with none (lanes mf-shaprfe, mf-gbdt5, mf-rfe7). Since lane mf-gbdt5 every member fit also takes the fit's extra inputs
(core/member_set_run.mojo `MemberFitExtras`: RFE's fit parameters as the estimator's fit door admits them, a
held-out X restricted to the round's columns, the round's column ids at `columns`).
"""
from std.memory import unsafe_memcpy
from x_prep.preprocessing_program import prep_program_stage
from x_prep.prep_encode_prog_run import EncProgram, enc_col_stats, enc_floats_of
from x_prep.prep_encode_cats_run import CatBlock, cat_codes_stage, cat_i2f_stage
from x_prep.prep_classify_prog_run import (
    ClsProgram, CLS_IN_BUFFER, CLS_IN_CONST_F, ClsRunPlan, ClsBorrowed, ClsBorrowedDone,
)
# the program run, direct (lane untangle2-map: the run moved to x_prep/prep_classify_run.mojo; this module is the prep
# stack's own and runs one program per RFE elimination round, so it takes no seam: no call added to that loop)
from x_prep.prep_classify_run import cls_borrowed_run_body as cls_borrowed_run
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_own, MEMBER_OP_FIT,
    MEMBER_OP_EXPORT, MEMBER_CAN_COEF, MEMBER_CAN_IMPORTANCES, MEMBER_CAN_CLASSIFIER, MEMBER_BLOCK_COEF,
    MEMBER_BLOCK_FEATURE_IMPORTANCES,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MEMBER_FIT_OPTIONS  # audit doors-meta G: a nested estimator's own fit option words
from core.abi.abi_nested import member_fit_lent  # lane nested-meta: a nested estimator's lent words at its fit
from core.member_families import (
    MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE,
    MEMBER_FAMILY_KERNEL_APPROX, MEMBER_FAMILY_GP, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_MIXTURE,
    MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT,
    MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_PLS, MEMBER_FAMILY_XNEIGHBORS,
)
# audit w1042a: X in a hand-off slot (`_rfe_fit_body`)
from core.io.io_columns import member_handoff_columns, member_identity_columns
from core.io.io_core import member_word_view
from core.member_notices import member_notices_take
from neighbors.handed_slot import HandedSlot
from core.member_set_run import MemberFitExtras, member_fit_extras_apply, member_fit_extras_clear
from core.member_set_run import member_fit_extras_options_clear
from core.admission_table import table_select, TableColumns  # lane w1087: a held-out table's keys of a round's columns
# lane seams (2026-12-10): the RFE words, counts, source rule and final plan (core) and the fit's request / result
# types (a prep leaf), moved there unchanged so the meta admission and the META member name them without this RUN
# (only the names this module itself reads: every other importer names core/rfe_source.mojo directly)
from core.rfe_source import rfe_final_plan
from x_prep.rfe_fit_words import RfeFitPlan, RfeFitResult
# lane w550-a2: SelectFromModel on RFE's body (RFE_MODE_FROM_MODEL) and its one selection rule
from x_prep.rfe_fit_words import RFE_MODE_FROM_MODEL
from x_prep.rfe_fit_words import RfeStepScore  # lane w550-a2a: RFECV's step score, called by each round
# lane w931a: the read of a fitted importance block and SelectFromModel's rule, one body with a prefit selector's
from core.select_model_rule import (
    SELECT_THRESHOLD_FITTED_L1, fitted_importances, fitted_l1_ratio, select_support,
)

comptime SEL_F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime SEL_I32P = MutPointer[Int32, MutUntrackedOrigin]

# x_prep stage codes (_expansion_prep._OPS).
comptime SEL_OP_GATHER_COLS = 61
comptime SEL_OP_MI_COLSCALE = 66
comptime SEL_OP_MI_NOISE = 67
comptime SEL_OP_MI_CC = 68
comptime SEL_OP_MI_CD = 69
comptime SEL_OP_MI_REDUCE = 70
comptime SEL_OP_SQSUM_COLS = 71
comptime SEL_OP_CODE_COUNTS = 88
comptime SEL_OP_I2F = 10
comptime SEL_OP_MI_DC = 94
comptime SEL_OP_MI_DD = 95
comptime SEL_OP_P2M_CCOUNT = 200
comptime SEL_OP_P2M_CSCAN = 201
comptime SEL_OP_C2_KEY64 = 253
comptime SEL_OP_C2_RFE_STEP = 256
comptime SEL_OP_C2_RFE_RANK = 257
comptime SEL_OP_C2_RFE_KEEP = 271
# `_II_CH`: the p2m units' chunk rows.
comptime SEL_II_CH = 1024
comptime SEL_INT32_MAX = 2147483647


# ---------------------------------------------------------------- mutual information
def mi_check_neighbors(k: Int, classif: Bool, n: Int, continuous: Int) raises:
    """scikit-learn's two refusals of n_neighbors: below 1, and, for a continuous target and `continuous` columns that
    are too, not below the row count (the search of the joint sample; a discrete side's is cut to the class's rows)."""
    if k < 1:
        raise Error("ValueError: The 'n_neighbors' parameter of mutual_info_" + ("classif" if classif else "regression")
                    + " must be an int in the range [1, inf). Got " + String(k) + " instead.")
    if not classif and continuous > 0 and k >= n:
        raise Error("ValueError: Expected n_neighbors < n_samples_fit, but n_neighbors = " + String(k)
                    + ", n_samples_fit = " + String(n) + ", n_samples = " + String(n))


def mi_check_shape(n: Int, d: Int) raises:
    if n == 0 or d == 0:
        raise Error("ValueError: mojolearn: X must be a nonempty two-dimensional array")
    if n * d > SEL_INT32_MAX:
        raise Error("ValueError: mojolearn: X exceeds the native Int32 indexing bound")


def mi_mask_of_bools(values: List[Bool], d: Int) raises -> List[Bool]:
    """`discrete_features` as a bool mask: one entry per column of X."""
    if len(values) != d:
        raise Error("ValueError: mojolearn: discrete_features mask has " + String(len(values)) + " entries; X has " + String(d)
                    + " features")
    return values.copy()


def mi_mask_of_indices(indices: List[Int], d: Int) raises -> List[Bool]:
    """`discrete_features` as column indices (negative ones from the end);
    the first index out of bounds is refused."""
    var mask = List[Bool](length=d, fill=False)
    for i in range(len(indices)):  # driver-loop: over the discrete_features indices
        var j = indices[i]
        if not (-d <= j and j < d):
            raise Error("IndexError: mojolearn: discrete_features index " + String(j) + " is out of bounds for "
                        + String(d) + " features")
        mask[j + d if j < 0 else j] = True
    return mask^


def mi_columns(mask: List[Bool]) -> Tuple[List[Int], List[Int]]:
    """(continuous column ids, discrete column ids), each ascending."""
    var cont = List[Int]()
    var disc = List[Int]()
    for j in range(len(mask)):  # driver-loop: over the column kinds (feature count)
        if mask[j]:
            disc.append(j)
        else:
            cont.append(j)
    return (cont^, disc^)


def mi_gather_stage(mut prog: EncProgram, x: Int, n: Int, d: Int, cols: List[Int]) -> Int:
    """`_gather(arr, cols, mode)`: the columns `cols` of the (n, d) block of
    owner `x` as an (n, len(cols)) block. Returns its offset."""
    var k = len(cols)
    var xo = prog.input(n * d, x)
    var ko = prog.put_floats(enc_floats_of(cols))
    var dst = prog.alloc(n * k)
    prep_program_stage(prog.program, SEL_OP_GATHER_COLS, n * k, xo, n, d, ko, k, dst)
    return dst


def mi_class_count_stage(mut prog: EncProgram, codes: Int, words: Int, n: Int, K: Int) -> Int:
    """`_class_counts(codes, K)`: the int32 class codes of owner `codes`
    (`words` words) as floats (i2f), then p2m_ccount / p2m_cscan. Returns the
    offset of the K int32 totals."""
    var co = cat_i2f_stage(prog, words, codes)
    # `_p2m_chunks(n, K)`
    var ch = max(SEL_II_CH, (n + SEL_II_CH - 1) // SEL_II_CH, (n * K + 16777215) // 16777216, 1)
    var nch = max(1, (n + ch - 1) // ch)
    var cnt = prog.alloc(nch * K)
    var tot = prog.alloc(K)
    prep_program_stage(prog.program, SEL_OP_P2M_CCOUNT, nch, co, n, K, ch, cnt)
    prep_program_stage(prog.program, SEL_OP_P2M_CSCAN, K, cnt, nch, K, tot)
    return tot


def mi_int_words(arena: Int, offset: Int, count: Int) -> List[Int]:
    """`count` int32 words of a run's host arena at `offset`."""
    var src = SEL_I32P(unsafe_from_address=arena)
    var out = List[Int](capacity=max(count, 0))
    for i in range(count):  # driver-loop: over the class counts (class count)
        out.append(Int(src[unsafe_offset=offset + i]))
    return out^


def mi_class_check(counts: List[Int], continuous: Bool) raises:
    """The reference's neighbour search over the classes with more than one
    sample: a continuous column needs one class with two samples."""
    var most = 0
    for i in range(len(counts)):  # driver-loop: over the class counts (class count)
        most = max(most, counts[i])
    if continuous and most < 2:
        raise Error("ValueError: mojolearn: mutual_info: every class has one sample (the reference's "
                    + "neighbour search over the classes with more than one finds 0 samples)")


def mi_discrete_check(kx: List[Int], disc: List[Int], n: Int) raises:
    """A continuous target: a discrete column with one sample per value is
    refused (the reference's neighbour search finds 0 samples)."""
    for c in range(len(kx)):  # driver-loop: over the per-column category counts (discrete feature count)
        if kx[c] == n:
            raise Error("ValueError: mojolearn: mutual_info: discrete feature " + String(disc[c]) + " has one sample per "
                        + "value (the reference's neighbour search finds 0 samples)")


@fieldwise_init
struct MiProgram(Copyable, Movable):
    """One scoring program's request. `x`: the owner of the (n, len(cont))
    continuous block (X itself when no column is discrete); `y`: the owner
    of the int32 class codes (`y_words` words, a discrete target) or of the
    n float32 target words; `counts`: the class counts (a discrete target);
    `xd`: the owner of the (n, len(disc)) discrete block, `cats` its fitted
    category block and `kx` its per-column category counts. `seed`: the
    30-bit noise seed. `scratch`: the FAST tier's work words
    (MOJOLEARN_MI_WORK); `stats_blocked`: the image's IDN_STATS_BLOCKED word."""
    var n: Int
    var k: Int
    var seed: Int
    var discrete_target: Bool
    var scratch: Bool
    var stats_blocked: Bool
    var cont: List[Int]
    var disc: List[Int]
    var x: Int
    var y: Int
    var y_words: Int
    var counts: List[Int]
    var xd: Int
    var cats: CatBlock
    var kx: List[Int]


@fieldwise_init
struct MiStaged(ImplicitlyCopyable, Movable):
    """The offsets of the continuous columns' scores and of the discrete
    columns' scores (-1: none)."""
    var outc: Int
    var outd: Int


def _mi_work(mut prog: EncProgram, words: Int, scratch: Bool) -> Int:
    # `work`: pr.work under MOJOLEARN_MI_WORK on the FAST tier, else pr.alloc.
    return prog.work(words) if scratch else prog.alloc(words)


def mi_stage(mut prog: EncProgram, r: MiProgram) -> MiStaged:
    """`_mutual_info`'s program: continuous columns scaled and noised (the
    1e-10-scaled noise kept as a second word), then per column Kraskov, Ross
    or the contingency table."""
    var n = r.n
    var k = min(r.k, n)  # (a class has fewer rows: the same answer, and a word a stage holds for any int given)
    var dc = len(r.cont)
    var dd = len(r.disc)
    var yo = -1
    var lc = -1
    if r.discrete_target:
        yo = cat_i2f_stage(prog, r.y_words, r.y)
        lc = prog.put_floats(enc_floats_of(r.counts))
    var z = -1
    var zs = -1
    if dc > 0:
        var xo = prog.input(n * dc, r.x)
        var st = prog.alloc(6 * dc)
        var sc = prog.alloc(dc)
        var ma = prog.alloc(dc)
        z = _mi_work(prog, n * dc, r.scratch)
        zs = _mi_work(prog, n * dc, r.scratch)
        enc_col_stats(prog, r.stats_blocked, xo, n, dc, st)
        prep_program_stage(prog.program, SEL_OP_MI_COLSCALE, dc, xo, n, dc, st, sc, ma)
        prep_program_stage(prog.program, SEL_OP_MI_NOISE, n * dc, xo, n, dc, sc, ma, 2 * r.seed, z, zs + 1)
    var zy = -1
    var zys = -1
    if not r.discrete_target:
        yo = prog.input(n, r.y)
        var sty = prog.alloc(6)
        var scy = prog.alloc(1)
        var may = prog.alloc(1)
        zy = _mi_work(prog, n, r.scratch)
        zys = _mi_work(prog, n, r.scratch)
        enc_col_stats(prog, r.stats_blocked, yo, n, 1, sty)
        prep_program_stage(prog.program, SEL_OP_MI_COLSCALE, 1, yo, n, 1, sty, scy, may)
        prep_program_stage(prog.program, SEL_OP_MI_NOISE, n, yo, n, 1, scy, may, 2 * r.seed + 1, zy, zys + 1)
    var outc = -1
    if dc > 0:
        var term = _mi_work(prog, n * dc, r.scratch)
        outc = prog.alloc(dc)
        if r.discrete_target:
            prep_program_stage(prog.program, SEL_OP_MI_CD, n * dc, z, n, dc, yo, lc, k, term, zs + 1)
            prep_program_stage(prog.program, SEL_OP_MI_REDUCE, dc, term, n, dc, 3, k, 0, outc, lc, len(r.counts))
        else:
            prep_program_stage(prog.program, SEL_OP_MI_CC, n * dc, z, n, dc, zy, k, term, zs + 1, zys + 1)
            prep_program_stage(prog.program, SEL_OP_MI_REDUCE, dc, term, n, dc, 0, k, n, outc)
    var outd = -1
    if dd > 0:
        var kmax = 0
        for c in range(dd):  # driver-loop: over the per-column category counts (discrete feature count)
            kmax = max(kmax, r.kx[c])
        var coded = cat_codes_stage(prog, n, dd, r.xd, r.cats, False)
        var xc = coded.codes
        outd = prog.alloc(dd)
        if r.discrete_target:
            var ky = len(r.counts)
            var stride = kmax * ky + kmax + ky
            var tb = prog.alloc(dd * stride)
            var kxo = prog.put_floats(enc_floats_of(r.kx))
            prep_program_stage(prog.program, SEL_OP_MI_DD, dd, xc, n, dd, yo, ky, kxo, tb, stride, outd)
        else:
            var cnti = prog.alloc(dd * kmax)
            var cntf = prog.alloc(dd * kmax)
            var term = _mi_work(prog, n * dd, r.scratch)
            prep_program_stage(prog.program, SEL_OP_CODE_COUNTS, dd, xc, n, dd, kmax, cnti)
            prep_program_stage(prog.program, SEL_OP_I2F, dd * kmax, cnti, cntf)
            prep_program_stage(prog.program, SEL_OP_MI_DC, n * dd, zy, n, dd, xc, cntf, kmax, k, term, zys + 1)
            prep_program_stage(prog.program, SEL_OP_MI_REDUCE, dd, term, n, dd, 2, k, 0, outd, cntf, kmax)
    return MiStaged(outc, outd)


def mi_scatter(arena: Int, staged: MiStaged, cont: List[Int], disc: List[Int], dst: Int):
    """The run's scores scattered to their columns of the d float32 words at
    `dst` (the caller keeps both buffers alive)."""
    var src = SEL_F32P(unsafe_from_address=arena)
    var out = SEL_F32P(unsafe_from_address=dst)
    for i in range(len(cont)):  # driver-loop: scatters the scores to their columns (continuous feature count)
        out[unsafe_offset=cont[i]] = src[unsafe_offset=staged.outc + i]
    for i in range(len(disc)):  # driver-loop: scatters the scores to their columns (discrete feature count)
        out[unsafe_offset=disc[i]] = src[unsafe_offset=staged.outd + i]


# ---------------------------------------------------------------- RFE
# (lane seams, 2026-12-10: RFE_SELECT_*, rfe_select_count and rfe_step_count moved unchanged to core/rfe_source.mojo)


# the Int pack never crosses a call (core/preprocessing_program.mojo prep_program_stage, nfix 2026-12-06)
@always_inline
def _cls_stage(mut prog: ClsProgram, op: Int, total: Int, *params: Int):
    # `_Prog.stage`: op, total, the parameters, zero padding.
    var words = List[Int](capacity=len(params))
    for i in range(len(params)):  # driver-loop: over at most fourteen stage parameters
        words.append(params[i])
    prog.stage(op, total, words)


def _cls_buffer(mut prog: ClsProgram, words: Int, in_out: Bool = False) -> Int:
    # `_Prog.put` of a caller buffer of `words` words (its owner is the caller's, in record order).
    return prog.input(words, CLS_IN_BUFFER, -1, in_out)


@fieldwise_init
struct RfeBlock(ImplicitlyCopyable, Movable):
    """Where a staged block lands: the int32 ids of its columns (`ids`, d
    words, the first k used) and the (n, k) float32 block (`block`)."""
    var ids: Int
    var block: Int


def rfe_block_stage(mut prog: ClsProgram, x_words: Int, n: Int, d: Int, sup: Int, k: Int) -> RfeBlock:
    """The next round's block: the supported columns of the support mask at
    `sup` compacted on the device (c2_rfe_keep) and those k columns of X (a
    caller buffer of `x_words` words, the next record) gathered into an
    (n, k) block (gather_cols, bit for bit)."""
    var xo = _cls_buffer(prog, x_words)
    var kf = prog.alloc(d)
    var ki = prog.alloc(d)
    _cls_stage(prog, SEL_OP_C2_RFE_KEEP, d, sup, d, kf, ki)
    var dst = prog.alloc(n * k)
    _cls_stage(prog, SEL_OP_GATHER_COLS, n * k, xo, n, d, kf, k, dst)
    return RfeBlock(ki, dst)


def rfe_kept_stage(mut prog: ClsProgram, d: Int, sup: Int) -> RfeBlock:
    """`rfe_block_stage` without its gather (audit w1042a): the kept columns' ids alone, for an X in a hand-off slot, whose
    columns are gathered there (`_rfe_fit_body`)."""
    var kf = prog.alloc(d)
    var ki = prog.alloc(d)
    _cls_stage(prog, SEL_OP_C2_RFE_KEEP, d, sup, d, kf, ki)
    return RfeBlock(ki, -1)


def rfe_first_stage(mut prog: ClsProgram, x_words: Int, n: Int, d: Int) -> RfeBlock:
    """Program 0: the first block from the all-ones support. Caller buffers,
    in record order: the d support words, X."""
    var sup = _cls_buffer(prog, d)
    return rfe_block_stage(prog, x_words, n, d, sup, d)


@fieldwise_init
struct RfeKeys(ImplicitlyCopyable, Movable):
    """One round's importances, the float32 words a member's EXPORT gave (they travel beside it as the
    program's own words). `squared`: a coefficient block of `rows` rows of `m` words, squared and summed
    over its rows; else m float32 scores (c2_key64 kind 0).
    REMOVED (lane mf-rfe7, with the door's rounds): the `kind` word (int32 / int64 / float64 scores of the
    estimator's own attribute, `_score_words`) and the caller-buffer form of the words (`_keys_of`'s owned
    buffer); every round now reads a member's float32 block."""
    var m: Int
    var rows: Int
    var squared: Bool


def _rfe_key_words(mut prog: ClsProgram, var words: List[Float32], count: Int) -> Int:
    # The round's importance words as the program's own constant input (`count` of them).
    prog.consts_f.append(words^)
    return prog.input(count, CLS_IN_CONST_F, len(prog.consts_f) - 1, False)


def rfe_keys_stage(mut prog: ClsProgram, keys: RfeKeys, var words: List[Float32]) -> Int:
    """The ordered keys (c2_key64) of m column importances. Returns the keys' offset."""
    var m = keys.m
    var key = prog.work(2 * m)
    if not keys.squared:
        var wo = _rfe_key_words(prog, words^, m)
        _cls_stage(prog, SEL_OP_C2_KEY64, m, wo, 0, key)
        return key
    var summed = prog.work(m)
    var co = _rfe_key_words(prog, words^, keys.rows * m)
    _cls_stage(prog, SEL_OP_SQSUM_COLS, m, co, keys.rows, m, summed)
    _cls_stage(prog, SEL_OP_C2_KEY64, m, summed, 0, key)
    return key


@fieldwise_init
struct RfeRoundStaged(ImplicitlyCopyable, Movable):
    """A round program's in-out support and ranking (d words each) and the
    next block."""
    var support: Int
    var ranking: Int
    var next: RfeBlock


def rfe_round_stage(mut prog: ClsProgram, keys: RfeKeys, var words: List[Float32], x_words: Int, n: Int, d: Int, nsup: Int,
                    drop: Int, k: Int) -> RfeRoundStaged:
    """One elimination round: the importance keys (`words`, the program's own), c2_rfe_step dropping
    `drop` of the `nsup` supported columns from the support mask, c2_rfe_rank, then the next (n, k)
    block. Caller buffers, in record order: the d support words (in-out), the d ranking words (in-out),
    the nsup int32 column ids, X. `x_words` 0: X is in a slot, no buffer of this program and no block
    of it (`rfe_kept_stage`)."""
    var key = rfe_keys_stage(prog, keys, words^)
    var sup = _cls_buffer(prog, d, True)
    var rk = _cls_buffer(prog, d, True)
    var fo = _cls_buffer(prog, nsup)
    _cls_stage(prog, SEL_OP_C2_RFE_STEP, nsup, key, fo, nsup, drop, sup)
    _cls_stage(prog, SEL_OP_C2_RFE_RANK, d, sup, rk)
    var nxt = rfe_kept_stage(prog, d, sup) if x_words == 0 else rfe_block_stage(prog, x_words, n, d, sup, k)
    return RfeRoundStaged(sup, rk, nxt)


# (lane seams, 2026-12-10: RFE_NO_IMPORTANCES, RfeSource, rfe_member_source, the block codes (rfe_block_code / _of /
# _row_of), THE NAMED-ARRAY TABLE (rfe_named_block) and rfe_member_source_named moved unchanged to core/rfe_source.mojo.)


def rfe_eval_texts(extras: MemberFitExtras, mut call: MemberCall, columns: Int, k: Int) -> TableColumns:
    """The keys of a held-out table X (RFE.fit's eval_set) for a fit on the k columns `columns` (int32 ids into the caller's
    X), whose held-out rows `member_fit_extras_apply` has just gathered: column i of the fit is the table's column
    `columns[i]`, as scikit-learn's RFE hands its estimator `X[:, features]`. Lent to `call`; the caller keeps the answer
    past the fit. Nothing for a fit on every column (its whole table is lent) or a held-out X of numbers: two tests."""
    if extras.eval_text == 0 or call.eval_x.data == extras.eval_x:
        return TableColumns()
    var ids = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=columns)
    var picked = List[Int32](capacity=k)
    for i in range(k):  # small-loop(the round's columns, once per fit given a held-out table)
        picked.append(ids[unsafe_offset=i])
    var chosen = table_select(
        MemberMatrix(extras.eval_text, extras.eval_text_keyed, extras.eval_rows, MEMBER_I64),
        MemberMatrix(extras.eval_text_info, extras.eval_text_keyed, extras.eval_text_info_cols, MEMBER_I64), picked)
    if chosen.keyed > 0:
        call.eval_x_text = MemberMatrix(Int(chosen.keys.unsafe_ptr()), chosen.keyed, chosen.rows, MEMBER_I64)
        call.eval_x_text_info = MemberMatrix(Int(chosen.info.unsafe_ptr()), chosen.keyed, extras.eval_text_info_cols,
                                             MEMBER_I64)
    return chosen^


def rfe_member_fit(plan: MemberPlan, mut call: MemberCall, x: Int, n: Int, k: Int, y: Int, y_dtype: Int,
                   extras: MemberFitExtras, columns: Int) raises:
    """FIT of the caller's new member state (`call`, from `member_new(plan)`)
    on the (n, k) float32 host block at `x` and the n target words at `y`,
    with the fit's extra inputs (`extras`: RFE's fit parameters; the
    held-out X restricted to the block's k columns, whose int32 ids into the
    caller's X are at `columns`, as scikit-learn's RFE fits every round on
    `X[:, features]`). Needs no GIL: the caller releases it only for a kind
    with MEMBER_GIL_FREE or MEMBER_GIL_DOOR (THE GIL RULE) and frees the
    state."""
    call.x = member_word_view(x, n, k)  # (a host block, or the word of a hand-off slot the estimator's fit reads)
    call.y = member_word_view(y, n, 1)  # (lane w1143: or a slot's word, beside such an X)
    call.y.dtype = y_dtype
    var held = List[Float32]()
    member_fit_extras_apply(extras, call, columns, k, False, held)
    var texts = rfe_eval_texts(extras, call, columns, k)
    var own = extras.option_count == 0 and len(plan.fit_options) > 0
    var own_flags = plan.fit_flags
    if own:
        # audit doors-meta G (P3 a): the nested estimator's own fit option words, carried by its plan from its
        # construction (ensemble/meta_admit.mojo `meta_nested_carry`), when RFE.fit forwards none; one length test
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(plan.fit_options.unsafe_ptr())
        call.param_count = len(plan.fit_options)
    call.flags |= own_flags  # its fit flags (C19), 0 for every plan without
    # lane nested-meta (P3 a3 / b): its lent array words and class-weight table, as the member set's worker lends
    # them (views by address; two compares for every plan without)
    member_fit_lent(plan, call)
    try:
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    finally:
        member_fit_extras_clear(call)
        member_fit_extras_options_clear(extras, call)  # lane wiring-core (G01 W1): the forwarded option words
        if own:
            call.flags &= ~MEMBER_FIT_OPTIONS  # a later call on this state names none
            call.params = 0
            call.param_count = 0
        call.flags &= ~own_flags
        _ = len(held)  # the gathered held-out block lives until the fit returned
        _ = len(texts.keys)  # and the held-out table's keys and info rows of its columns
        _ = len(texts.info)


def rfe_member_importances(plan: MemberPlan, mut call: MemberCall, x: Int, n: Int, m: Int, y: Int, y_dtype: Int,
                           block: Int, squared: Bool, mut notices: List[Float64], mut rows: Int,
                           extras: MemberFitExtras, columns: Int) raises -> List[Float32]:
    """`rfe_member_importances` with no nested path (the importance block is the member's own)."""
    return rfe_member_importances(plan, call, x, n, m, y, y_dtype, block, squared, notices, rows, extras, columns,
                                  List[Float64]())


def rfe_member_importances(plan: MemberPlan, mut call: MemberCall, x: Int, n: Int, m: Int, y: Int, y_dtype: Int,
                           block: Int, squared: Bool, mut notices: List[Float64], mut rows: Int,
                           extras: MemberFitExtras, columns: Int, hops: List[Float64]) raises -> List[Float32]:
    """`hops` non-empty (lane mf-meta5b: a dotted importance_getter such as 'best_estimator_.coef_'):
    `block` is the META kind's forwarded-export block and `hops` its words (each nested member's index along
    the path, then the leaf's block), read by the EXPORT through `call.params` (core/ensemble_member.mojo
    `META_BLOCK_FORWARD`). A round over a native member: fit the caller's new state on the
    round's (n, m) block (with the fit's `extras` over the round's column ids
    at `columns`, `rfe_member_fit`), take its fit notices, read its
    importance block `block` by EXPORT and copy it out (the view dies with
    the state, which the caller frees). m words, or (rows, m) for a
    coefficient block with one row per class or output (`squared`); `rows`
    is set to its row count. Raises when the member refuses the round;
    nothing was staged."""
    rfe_member_fit(plan, call, x, n, m, y, y_dtype, extras, columns)
    member_notices_take(plan, call.state, notices)
    return fitted_importances(plan, call, m, block, squared, hops, rows)  # (core/select_model_rule.mojo, the one read)


# (lane seams, 2026-12-10: rfe_final_plan moved unchanged to core/rfe_source.mojo, imported back above.)


# ---------------------------------------------------------------- the RFE fit RUN (lane mf-meta5)
# THE ONE BODY of RFE.fit over a native member (lane mf-meta5, 2026-11-23): the elimination rounds and
# the final fit, typed. The door (bindings/prep_select_native_door.mojo `_rfe_rounds`, a member it admitted)
# and THE RFE KIND (core/ensemble_member.mojo `_fit_rfe`: RFE as a member of another meta-estimator, a
# search, a calibration or an imputer) both run it. Each round's program is the one the door built
# (`rfe_first_stage`, `rfe_round_stage`: the same stages, records and order), run by the typed caller's
# run (core/prep_classify_prog_run.mojo `cls_borrowed_run`: the door's route words and input choices),
# so no bit moves. The rounds are serial by nature (a round's block is chosen from the previous round's
# importances); each round's member fit splits over the host cores inside its own family.


# (lane seams, 2026-12-10: RfeFitPlan and RfeFitResult moved unchanged to the prep leaf x_prep/rfe_fit_words.mojo,
# imported back above: the META member's RFE kind builds and reads them and runs the fit through
# x_prep/seam_select_run.mojo.)


def rfe_rows_gather(run: ClsRunPlan) -> Bool:
    """Whether every RFE program on the image of `run` gathers a fold's rows on the device (THE DEVICE ROWS
    ROUTE, lane mf-rfe6): the take-rows entries, the ranges entry and switch, and a device scratch for any
    scratch the program has (`cls_run_route`'s `ranges`, true for every program size). False: the caller
    hands the fold's host rows (the door's programs then copied them, `_values(..., True)`)."""
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    return run.take_rows and run.has_ranges and (run.has_out or run.has_scratch)


def _rfe_take_f32(done: ClsBorrowedDone, offset: Int, count: Int) -> List[Float32]:
    # `count` float32 words of a finished program's arena (the door's `pr.get`).
    var out = List[Float32](unsafe_uninit_length=count)  # unfilled: every word is copied below
    if count > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=SEL_F32P(unsafe_from_address=done.arena.address + 4 * offset),
                      count=count)
    return out^


def _rfe_take_i32(done: ClsBorrowedDone, offset: Int, count: Int) -> List[Int32]:
    # `count` int32 words of a finished program's arena (the door's `pr.get_i32`: the words as they are).
    var out = List[Int32](unsafe_uninit_length=count)  # unfilled: every word is copied below
    if count > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=SEL_I32P(unsafe_from_address=done.arena.address + 4 * offset),
                      count=count)
    return out^


def _rfe_pin_settle(plan: RfeFitPlan, kept: Int):
    # THE PIN RULE: the caller learns the moment a scope's cache took X's pin reference.
    if plan.kept_at != 0 and kept != 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=plan.kept_at)[] = kept


def _rfe_run_settled(plan: RfeFitPlan, program: ClsProgram, sources: List[ClsBorrowed],
                     mut kept: Int) raises -> ClsBorrowedDone:
    # One program run with THE PIN RULE settled on BOTH paths (lane open-fixes, 2026-11-25).
    # `cls_borrowed_run` writes `kept` the moment the scope's cache takes X's pin and may raise after it
    # (a program refused after the put, e.g. "device store: id N is not live" in `upload_ranges`). The
    # settle used to run only after a return, so on that raise the door
    # (bindings/prep_select_native_door.mojo `_rfe_native`) read kept == 0 and unpinned the reference the
    # cache still held; the scope's exit unpinned it a second time: X lost one reference too many and
    # was freed while referenced (SIGSEGV in the garbage collector, importlib and str(exc) after the
    # store errors of x-prep-rfe, x-prep-score-edges-rfe-*, generic-*-prep and the RFE tests, L40S
    # smoke of main 3cd641b37e).
    try:
        var done = cls_borrowed_run(plan.run, program, sources, plan.scope, kept)
        _rfe_pin_settle(plan, kept)
        return done^
    except error:
        _rfe_pin_settle(plan, kept)
        raise error^


def _rfe_round_fit(plan: RfeFitPlan, member: MemberPlan, block: Int, nsup: Int, mut notices: List[Float64],
                   mut rows: Int, columns: Int, feat: List[Int32], mut result: RfeFitResult) raises -> List[Float32]:
    """One elimination round's fit of a new member state of `member` (the plan, or the round's own seeded copy,
    `RfeFitPlan.seeded`) on the (n, nsup) block: its importances; the state freed. With a step score (RFECV, lane
    w550-a2a: `RfeFitPlan.step_score_at`, scikit-learn's `step_score(estimator, features)` inside `RFE._fit`) the
    fitted state is scored first, while its block is alive, and the score and the round's column ids `feat` (nsup
    words) go to the result; the state is freed as before, so nothing is kept per round but its score and its ids.
    One compare per round otherwise."""
    var call = member_new(member)
    var words = List[Float32]()
    try:
        words = rfe_member_importances(member, call, block, plan.n, nsup, plan.y, plan.y_dtype, plan.block,
                                       plan.squared, notices, rows, plan.extras, columns, plan.hops)
        if plan.step_score_at != 0:
            var score = MutPointer[RfeStepScore, MutUntrackedOrigin](unsafe_from_address=plan.step_score_at)[]
            result.step_scores.append(score(plan.step_context, Int(Pointer(to=member)), call.state,
                                            Int(feat.unsafe_ptr()), nsup))
            result.step_columns.append(feat.copy())
    except error:
        _refused_fit_notices(member, call.state, notices, result)
        raise error^
    finally:
        member_free(member, call)
    return words^


def _refused_fit_notices(member: MemberPlan, state: Int, mut notices: List[Float64], mut result: RfeFitResult):
    """A refused fit's warnings into the result: those `notices` holds already, else those of `state`, whose fit raised
    before they were taken. The refusal path only, before the state goes. Never raises."""
    if len(notices) == 0:
        try:
            member_notices_take(member, state, notices)
        except:
            pass  # (the fit's refusal stands)
    if len(notices) > 0:
        result.notices.append(notices.copy())


def _from_model_run(plan: RfeFitPlan, mut result: RfeFitResult) raises:
    """SelectFromModel.fit on RFE's body (RFE_MODE_FROM_MODEL, lane w550-a2; scikit-learn's `fit` and
    `_get_support_mask`): no elimination round; ONE fit of a new member state of the estimator (its seeded copy when it
    draws from a stream) on every column, its importances read by the round's own export (`rfe_member_importances`:
    the same source, block and getter as RFE's rounds), then core/select_model_rule.mojo `select_support`: the
    importances' norm over the rows of a coefficient block (`norm_order`), the threshold (`threshold_*`) and the
    max_features cut. The fitted state is the final estimator (estimator_, fitted on every column, as scikit-learn's), made to own its rows. Once per fit;
    the rule's work is over the d features."""
    var n = plan.n
    var d = plan.d
    if plan.x_index != 0:
        raise Error("mojolearn: internal error (please report it): SelectFromModel reads X as one host block (no row index)")
    if plan.refusal.byte_length() > 0:
        raise Error(plan.refusal.copy())  # a kind with no importance block: refused before the fit
    if plan.max_features > d:
        # lane w931a: scikit-learn's `_check_max_features`, before the fit
        raise Error("ValueError: max_features == " + String(plan.max_features) + ", must be <= " + String(d) + ".")
    var member = plan.seeded[0].copy() if len(plan.seeded) > 0 else plan.member.copy()
    var ids = List[Int32]()
    if plan.extras.eval_rows > 0:
        # a held-out X's columns are every column (`member_fit_extras_apply` reads the ids when it is given)
        ids = List[Int32](length=d, fill=Int32(0))
        for j in range(d):  # driver-loop: over the columns (their ids, once per fit given a held-out set)
            ids[j] = Int32(j)
    var call = member_new(member)
    var notices = List[Float64]()
    try:
        var rows = 1
        var words = rfe_member_importances(member, call, plan.x, n, d, plan.y, plan.y_dtype, plan.block, plan.squared,
                                           notices, rows, plan.extras, Int(ids.unsafe_ptr()) if len(ids) > 0 else 0,
                                           plan.hops)
        _ = len(ids)  # read by the fit through its address
        var l1_ratio = 0.0
        if plan.threshold_kind == SELECT_THRESHOLD_FITTED_L1:
            l1_ratio = fitted_l1_ratio(member, call.state)
        var threshold = 0.0
        result.support = select_support(words, rows, d, l1_ratio, plan.threshold_kind, plan.threshold_scale,
                                        plan.threshold_number, plan.norm_order, plan.max_features, threshold)
        result.threshold = threshold
        member_own(member, call.state)
    except error:
        _refused_fit_notices(member, call.state, notices, result)
        member_free(member, call)
        raise error^
    if len(notices) > 0:
        result.notices.append(notices^)
    result.ranking = List[Float32](length=d, fill=1.0)
    result.columns = List[Int32](capacity=d)
    for j in range(d):  # driver-loop: over the fitted support (feature metadata, once per fit)
        if result.support[j] != 0.0:
            result.columns.append(Int32(j))
        else:
            result.ranking[j] = 2.0
    result.selected = len(result.columns)
    result.final_state = call.state
    result.final_plan = member^


def rfe_fit_run(plan: RfeFitPlan) raises -> RfeFitResult:
    """RFE.fit over a native member (`_rfe_fit_body`), or SelectFromModel's one fit on RFE's body (`_from_model_run`,
    RFE_MODE_FROM_MODEL; lane w550-a2). One compare per fit."""
    var result = RfeFitResult()
    rfe_fit_into(plan, result)
    return result^


def rfe_fit_into(plan: RfeFitPlan, mut result: RfeFitResult) raises:
    """`rfe_fit_run` into the caller's new `result`: when the fit refuses, `result.notices` holds the warnings of its
    member fits up to the one that refused, its own included."""
    if plan.mode == RFE_MODE_FROM_MODEL:
        _from_model_run(plan, result)
        return
    _rfe_fit_body(plan, result)


def _rfe_fit_body(plan: RfeFitPlan, mut result: RfeFitResult) raises:
    """RFE.fit over a native member (module note, THE ONE BODY): program 0 stages the first block from the
    all-ones support; each round fits a new member state on the block (`rfe_member_importances`, its
    notices kept), frees it and runs the round's program (`rfe_round_stage`: keys, c2_rfe_step, c2_rfe_rank,
    the next block); the final estimator is fitted on the selected block (`rfe_member_fit` over
    `rfe_final_plan`) and made to own its rows (`member_own`, THE LIFETIME RULE: the caller keeps the state
    past this frame). No Python: the caller holds the GIL only for a member kind with neither
    MEMBER_GIL_FREE nor MEMBER_GIL_DOOR (THE GIL RULE), and releases it otherwise. Raises the first
    failure (a member's or a program's words); no state is left behind.
    X IN A HAND-OFF SLOT (`plan.x` the slot's word, below 0; audit w1042a: another step's output, which came home for
    the fit and went up again in every round's program): the first round reads the slot itself, every column being kept,
    and each round's kept columns are gathered on the device into a slot of n x k float32 words that the next fit reads
    there (`kept_slot`; the one before is freed by then: one lives at a time). The rounds' programs then hold no word of X."""
    var n = plan.n
    var d = plan.d
    var there = plan.x < 0
    var x_words = 0 if there else n * d
    var kept = 0
    var kept_slot = HandedSlot()
    var support = List[Float32](length=d, fill=1.0)
    var ranking = List[Float32](length=d, fill=1.0)
    # THE DEVICE ROWS ROUTE: the base and the fold's row numbers, gathered by each program on the device.
    var x_source = ClsBorrowed(plan.x, x_words, plan.pin, 0, 0, 0)
    if plan.x_index != 0:
        x_source = ClsBorrowed(plan.x, plan.x_base_words, plan.pin, plan.x_index, n, d)
    var feat = List[Int32]()
    var block = List[Float32]()
    var slot_at = plan.x  # X in a slot: the word of the slot the round's rows are in (the caller's, then `kept_slot`'s)
    if there:
        feat = member_identity_columns(d)
    else:
        var first_program = ClsProgram(plan.work_on)
        var first = rfe_first_stage(first_program, x_words, n, d)
        var first_sources: List[ClsBorrowed] = [ClsBorrowed(Int(support.unsafe_ptr()), d, 0, 0, 0, 0), x_source]
        var first_done = _rfe_run_settled(plan, first_program, first_sources, kept)
        _ = len(support)  # read through the run above
        feat = _rfe_take_i32(first_done, first.ids, d)
        block = _rfe_take_f32(first_done, first.block, n * d)
        _ = first_done^
    var nsup = d
    var fit_round = 0
    while nsup > plan.nsel:  # driver-loop: over elimination rounds (serial by nature: module note)
        if plan.refusal.byte_length() > 0:
            # A kind with no importance block: refused before the round fits (`rfe_member_source`).
            raise Error(plan.refusal.copy())
        var drop = min(plan.step, nsup - plan.nsel)
        var k = nsup - drop
        var notices = List[Float64]()
        var rows = 1
        var words = List[Float32]()
        # where this round's rows are: taken anew each round, since the round before replaced `block`
        var at = slot_at if there else Int(block.unsafe_ptr())
        var columns = Int(feat.unsafe_ptr()) if plan.extras.eval_rows > 0 else 0
        # THE SEED OF EVERY NESTED FIT: this round's own plan when the estimator draws from a RandomStream (one length
        # test otherwise, no copy)
        if fit_round < len(plan.seeded):
            words = _rfe_round_fit(plan, plan.seeded[fit_round], at, nsup, notices, rows, columns, feat, result)
        else:
            words = _rfe_round_fit(plan, plan.member, at, nsup, notices, rows, columns, feat, result)
        fit_round += 1
        _ = len(block)  # read through the member's fit above
        if len(notices) > 0:
            result.notices.append(notices^)
        var keys = RfeKeys(nsup, rows, plan.squared)
        var program = ClsProgram(plan.work_on)
        var staged = rfe_round_stage(program, keys, words^, x_words, n, d, nsup, drop, k)
        # Caller buffers in record order (the door's `pr.own` order): support, ranking, the round's
        # column ids, X (the keys are the program's own words).
        var sources: List[ClsBorrowed] = [
            ClsBorrowed(Int(support.unsafe_ptr()), d, 0, 0, 0, 0),
            ClsBorrowed(Int(ranking.unsafe_ptr()), d, 0, 0, 0, 0),
            ClsBorrowed(Int(feat.unsafe_ptr()), nsup, 0, 0, 0, 0),
        ]
        if not there:
            sources.append(x_source)
        var done = _rfe_run_settled(plan, program, sources, kept)
        _ = len(support)  # read through the run above
        _ = len(ranking)
        _ = len(feat)
        support = _rfe_take_f32(done, staged.support, d)
        ranking = _rfe_take_f32(done, staged.ranking, d)
        feat = _rfe_take_i32(done, staged.next.ids, k)
        if there:
            # (the slot of the round before goes when this one is made: its fit has returned, and the gather reads X)
            slot_at = kept_slot.make(plan.member.route, n, k)
            member_handoff_columns(plan.member.route, member_word_view(plan.x, n, d), feat, kept_slot.slot.view(), 0, 1.0)
        else:
            block = _rfe_take_f32(done, staged.next.block, n * k)
        _ = done^
        nsup = k
    var final_plan = rfe_final_plan(plan.member, plan.importance_word)
    if fit_round < len(plan.seeded):
        final_plan = rfe_final_plan(plan.seeded[fit_round], plan.importance_word)  # (its own seed: one length test)
    var at = slot_at if there else Int(block.unsafe_ptr())  # (the last round's rows)
    var columns = Int(feat.unsafe_ptr()) if plan.extras.eval_rows > 0 else 0
    var call = member_new(final_plan)
    var last_notices = List[Float64]()
    try:
        rfe_member_fit(final_plan, call, at, n, nsup, plan.y, plan.y_dtype, plan.extras, columns)
        member_notices_take(final_plan, call.state, last_notices)
        member_own(final_plan, call.state)
    except error:
        _refused_fit_notices(final_plan, call.state, last_notices, result)
        member_free(final_plan, call)
        raise error^
    if len(last_notices) > 0:
        result.notices.append(last_notices^)
    _ = len(block)  # read through the final fit above (the state owns its rows since `member_own`)
    _ = kept_slot.given()  # (as is the last round's slot)
    result.final_state = call.state
    result.final_plan = final_plan^
    result.support = support^
    result.ranking = ranking^
    result.selected = nsup
    result.columns = feat^
