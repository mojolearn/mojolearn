# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS FUNCTIONS' TYPED ENTRY (lane P3-F2a FN-STATS, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences", row F2a of 7.1): the work bindings/stats_tests_native_door.mojo does between its UNPACK
and PACK, moved into core, Python-free. The generic C function call (core/function_call.mojo) reaches it through the
route row of core/function_rows_f2a.mojo. ONE BODY: every decision, builder, tail and correction below is the door's
own core function (x_prep/stats_tests_run.mojo, core/padjust64.mojo, x_prep/scorecard_table.mojo), called, never
copied; what the door held inline (its layouts, its refusal words, its PACK shapes) is moved here and the Python pass
switches the door to this entry (bindings/stats_family_door.mojo `stats_call` -> `stats_fn_entry_v1`).

  STATS_FN_MANNWHITNEYU (0)   `stats_rank_sum(True)`   the rank-sum program, its float64 tails
  STATS_FN_RANKSUMS (1)       `stats_rank_sum(False)`
  STATS_FN_WILCOXON (2)       `stats_wilcoxon`         the signed-rank program, its tails
  STATS_FN_TTEST_IND (3)      `stats_ttest_ind`        the two-sample t program (Yuen's trim), its tails
  STATS_FN_TTEST_REL (4)      `stats_ttest_one(True)`  the one-sample t program of the differences
  STATS_FN_TTEST_1SAMP (5)    `stats_ttest_one(False)`
  STATS_FN_FDR (6)            `stats_fdr`              SC_OP_PADJUST of the column's corrections entry
  STATS_FN_MULTIPLETESTS (7)  `stats_multipletests`    SC_OP_MULTITEST of the column's corrections entry

and a second table in this file, `mojolearn.stats.t_ci.v1` (`stats_t_ci_entry_v1`, operation 0):
  STATS_TCI_CONFIDENCE_INTERVAL (0) `stats_t_ci`       TtestResult.confidence_interval: `st_t_ci` over a t-test's
                                                       df / standard_error / estimate arrays and its alternative
(lane old-python-core r2 F4, 2026-12-08: it was operation 8 of the table above, reading a RESULT handle the adapters
free after reading a call's outputs, so no adapter could reach it; it now takes the three fields as arrays, which every
t-test caller already holds, so a caller who never asks for the interval pays nothing: no RESULT kept alive, and the
t-tests no longer mint the private `_alternative` field the old form read back. Its own table because the three
any-rank arrays need 27 int words (rank + 8 extents each), which the tests' 14-word request must not carry.)

The tests' programs run on this library's x_prep transport (x_prep/fn_prog_run.mojo: the Select member's route row,
the route the Python door's EncProg runs on for the same column: bits unchanged). A resampling `method` is a SPLIT
state handle (lane N-SPLIT: PermutationMethod / MonteCarloMethod made by name), read by core/split_member.mojo
`split_resample_of_handle`, the C form of the door's `_resampling` (its checks and words).

THE REQUEST (all words borrowed until return):
  addresses (STATS_FN_ADDRESSES):
    0 the first array: the tests' x / a (float32, row-major), the corrections' ps / pvals (float64)
    1 the second array: y / b / popmean (float32; 0: not given, wilcoxon's y=None)
    2 .. 5 none (0)
    6 the column's corrections entry: the address of a `NativeDescriptorCall` (the route row's companion:
      x_prep/host/scorecard_host.mojo `scorecard_ops_host_v1` / x_prep/scorecard_device.mojo `scorecard_ops_device_v1`,
      the table the door reads as `x_prep_scorecard_native_key`)
    7 reserved (0)
  ints (STATS_FN_INTS):
    0 1 the first array's rows and columns (a vector: n, 1), 2 3 the second's, 4 5 their ranks (1 or 2),
    6 alternative (STATS_FN_ALT_*), 7 nan_policy (STATS_FN_NP_*), 8 axis (STATS_FN_NONE: None),
    9 keepdims, 10 method (the tests: STATS_FN_METHOD_* or a SPLIT state handle > 0; ttest_ind 0 = None;
    false_discovery_control 0 'bh' / 1 'by'; multipletests its ADJ_* / MT_* word, core/padjust_words.mojo),
    11 use_continuity / correction / equal_var / is_sorted, 12 zero_method (STATS_FN_Z_*) / returnsorted / mannwhitneyu's form
    (STATS_FN_U_SMALLER: scipy.stats.mstats', x_prep/stats_tests.mojo ST_F_SMALLER),
    13 maxiter (STATS_FN_NONE: None), 14 and 15 the dtype words of the two arrays (x_prep/stats_lent.mojo: an array on the device is
    read there and the answers stay there)
  floats (STATS_FN_FLOATS): 0 trim (ttest_ind) / alpha (multipletests)
THE T_CI REQUEST (`mojolearn.stats.t_ci.v1`):
  addresses (STATS_TCI_ADDRESSES): 0 df, 1 standard_error, 2 estimate (float64, row-major, one shape: rank 0, 1 or 2)
  ints (STATS_TCI_INTS): 0 alternative (STATS_FN_ALT_*); 1 df's rank, 2 .. 9 its extents; 10 standard_error's rank,
    11 .. 18 its extents; 19 estimate's rank, 20 .. 27 its extents (the generic call's rank_pack / extents_pack); 28 .. 30 the
    three dtype words
  floats (STATS_TCI_FLOATS): 0 confidence_level
THE RESULT: the tests answer a RESULT handle the entry mints (core/result_store.mojo `result_mint`; the call body
returns it: "entry_result", SHARED NEED SN2 of ~/mojolearn-evidence/briefs-20261206/p3-f3b-RESULT.md, the canonical
form, ~/mojolearn-evidence/briefs-20261206/audit-p3-f2a-RESULT.md): the result object's fields `statistic`, `pvalue`
(and `zstatistic` for method='asymptotic'; `df`, `standard_error` and `estimate` for the t-tests), float64, in
the shape the Python door gives them (`_shape`: a scalar for one feature, (d,), keepdims' (1, d) / (d, 1) / (1,) /
(1, 1)); false_discovery_control's `ps_adjusted` in Python's shape ((m * d,) for axis=None or a vector, else ps's
(rows, cols)); the t_ci table's `low` and `high` in df's shape; multipletests' `reject` (uint8 0 / 1, Python's bool array),
`pvals_corrected`, `alphac_sidak` and `alphac_bonf`.

CARE: once per call: the door's UNPACK words (a few compares), ONE program and ONE run (the door's), the tails its last
stage, the RESULT's copy of d words per field (the door's PACK made one Array per field). No row loop here; multipletests'
reject mask is written by the corrections entry straight into the field's bytes (no conversion pass). State: none.
"""
from std.memory import bitcast
from core.fn_entry_kit import FN_U8, FnResult
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_F64
from core.prep_stage_words import FI_BASE
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_finish import FI_CHUNK, FI_SHARES, FI_T_INTERVAL
from x_prep.stats_lent import StatsLent
from x_prep.stats_measures_entry import _d64_words, _fsum_tree, _w32
from core.env_switches import xprep_r3  # audit layer-ens: moved from x_prep/x_prep_native_owner_run.mojo
from core.msel_split_words import StResample  # audit layer-ens: moved from x_prep/stats_tests_run.mojo
from core.padjust64 import harmonic
from core.padjust_words import ADJ_BH, ADJ_BY, MT_LFDR
# lane seams (2026-12-10): the SPLIT member through its seam (core/seam_split.mojo; SEAM_SPLIT_RESAMPLE in a split
# build), so this image no longer compiles the whole SPLIT member (layer-ens-audit.md, rule b)
from core.seam_split import seam_split_resample_of_handle
from x_prep.scorecard_table import SC_OP_PADJUST, SC_OP_MULTITEST, sc_call
from x_prep.fn_prog_run import FnProgRun
from x_prep.stats_tests_run import (
    StOperand, StPlan, ttest_one_stage, st_rank_tails, st_t_tails, st_mwu_words, st_signed_rank_hw,
    st_trim_sizes, st_check_sets, st_lfdr_check, st_multitest_levels, st_rank_sum_program, st_signed_rank_program,
    st_ttest_ind_program, ST_LFDR_ZERO,
)
from x_prep.stats_tests import (
    ST_ALT_TWO, ST_ALT_LESS, ST_ALT_GREATER, ST_F_CONT, ST_F_OMIT, ST_F_MWU, ST_F_SMALLER, ST_M_ASYMPTOTIC, ST_M_EXACT,
    ST_M_AUTO, ST_Z_SHIFT, ST_Z_WILCOX, ST_Z_PRATT, ST_Z_ZSPLIT, ST_T_WELCH, ST_T_STUDENT,
)

comptime STATS_FN_ABI = "mojolearn.stats.functions.v1"
comptime STATS_FN_MANNWHITNEYU = 0
comptime STATS_FN_RANKSUMS = 1
comptime STATS_FN_WILCOXON = 2
comptime STATS_FN_TTEST_IND = 3
comptime STATS_FN_TTEST_REL = 4
comptime STATS_FN_TTEST_1SAMP = 5
comptime STATS_FN_FDR = 6
comptime STATS_FN_MULTIPLETESTS = 7
comptime STATS_FN_OPERATION_COUNT = 8
comptime STATS_FN_ADDRESSES = 8
comptime STATS_FN_INTS = 16
comptime STATS_FN_FLOATS = 1
#: mannwhitneyu's int 12 as x_prep/stats_masked_entry.mojo asks it: the smaller U (0 for scipy.stats' own)
comptime STATS_FN_U_SMALLER = 1
#: the two arrays' dtype words (core/device_write.mojo DEVICE_ARRAY_BIT: lent on the device)
comptime STATS_FN_FIRST_DTYPE = 14
comptime STATS_FN_SECOND_DTYPE = 15
#: The t_ci table (lane old-python-core r2 F4): TtestResult.confidence_interval over the t-test's fields as arrays.
comptime STATS_TCI_ABI = "mojolearn.stats.t_ci.v1"
comptime STATS_TCI_CONFIDENCE_INTERVAL = 0
comptime STATS_TCI_OPERATIONS = "0 ttest_confidence_interval confidence_level"
comptime STATS_TCI_OPERATION_COUNT = 1
comptime STATS_TCI_ADDRESSES = 3
comptime STATS_TCI_INTS = 31
comptime STATS_TCI_FLOATS = 1
#: the t_ci request's int words: the alternative, then each array's rank followed by its 8 extents
comptime STATS_TCI_ALT = 0
comptime STATS_TCI_DF_RANK = 1
comptime STATS_TCI_SE_RANK = 10
comptime STATS_TCI_EST_RANK = 19
#: then the three arrays' dtype words
comptime STATS_TCI_DTYPES = 28
#: The operation list a later tool reads (code, public name, the float word's parameter).
comptime STATS_FN_OPERATIONS = "0 mannwhitneyu -;1 ranksums -;2 wilcoxon -;3 ttest_ind trim;4 ttest_rel -;5 ttest_1samp -;6 false_discovery_control -;7 multipletests alpha"
#: None of an int word (axis, maxiter): the schema's union / number packs None as this Int64
comptime STATS_FN_NONE = -9223372036854775808
#: alternative (the schema's spellings; the door's `_alternative`)
comptime STATS_FN_ALT_TWO = 0
comptime STATS_FN_ALT_LESS = 1
comptime STATS_FN_ALT_GREATER = 2
#: nan_policy (the door's `_nan_policy`)
comptime STATS_FN_NP_PROPAGATE = 0
comptime STATS_FN_NP_OMIT = 1
comptime STATS_FN_NP_RAISE = 2
#: a test's str method (the door's `_method`); a positive word is a SPLIT state handle; 0 is ttest_ind's None
comptime STATS_FN_METHOD_AUTO = -1
comptime STATS_FN_METHOD_ASYMPTOTIC = -2
comptime STATS_FN_METHOD_EXACT = -3
#: wilcoxon's zero_method
comptime STATS_FN_Z_WILCOX = 0
comptime STATS_FN_Z_PRATT = 1
comptime STATS_FN_Z_ZSPLIT = 2

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


# ---------------------------------------------------------------- the words (the door's UNPACK, after the schema)


def _alternative(word: Int) raises -> Int:
    """The schema's alternative code as the program's ST_ALT_* word."""
    if word == STATS_FN_ALT_TWO:
        return ST_ALT_TWO
    if word == STATS_FN_ALT_LESS:
        return ST_ALT_LESS
    if word == STATS_FN_ALT_GREATER:
        return ST_ALT_GREATER
    raise Error("RuntimeError: stats function entry: alternative word " + String(word))


@fieldwise_init
struct _Axis(Copyable, Movable):
    """`axis`: None (`flat`: every value one sample of one feature) or an integer (the door's `_Axis`)."""
    var flat: Bool
    var which: Int


def _axis(word: Int, given: Int) -> _Axis:
    # lane AUDIT-W2-CORE: axis None is its none_flag_word int 13 (stats.json, W2-GEN: None packs 0 into int 8; the
    # STATS_FN_NONE sentinel is no longer written, so None was read as axis 0)
    if given == 0:
        return _Axis(True, 0)
    return _Axis(False, word)


@fieldwise_init
struct _Layout(Copyable, Movable):
    """An operand along its axis (the door's `_Layout`): `n` samples of `d` features, sample i of feature c at word
    i*si + c*sc; `nd` the input's rank and `axis` the 2-D input's axis (0 or 1), -1 for a vector or `axis=None`."""
    var n: Int
    var d: Int
    var si: Int
    var sc: Int
    var nd: Int
    var axis: Int


def _layout_of(rows: Int, cols: Int, nd: Int, ax: _Axis, who: String, name: String) raises -> _Layout:
    """The door's `_layout_of`, in its words."""
    if ax.flat or nd < 2:
        if not ax.flat and nd == 1 and ax.which != 0 and ax.which != -1:
            raise Error("ValueError: " + who + ": axis " + String(ax.which) + " is out of bounds for the 1-D `"
                        + name + "`")
        return _Layout(rows * cols, 1, 1, 0, nd, -1)
    var a = ax.which
    if a == -2:
        a = 0
    elif a == -1:
        a = 1
    if a == 0:
        return _Layout(rows, cols, cols, 1, nd, 0)
    if a == 1:
        return _Layout(cols, rows, 1, cols, nd, 1)
    raise Error("ValueError: " + who + ": axis " + String(ax.which) + " is out of bounds for the 2-D `" + name + "`")


def _same_features(a: _Layout, b2: _Layout, who: String, an: String, bn: String) raises:
    """The door's `_same_features`: the same rank and the same features (no broadcasting)."""
    if a.d != b2.d or (a.axis >= 0) != (b2.axis >= 0):
        raise Error("ValueError: " + who + ": `" + an + "` and `" + bn + "` must have the same shape except along"
                    " `axis` (" + String(a.d) + " and " + String(b2.d) + " features)")


@fieldwise_init
struct _Shape(Copyable, Movable):
    """A result field's shape as the door's `_shape` gives it: rank 0 (one Python float), (rows,) with cols 0, or
    (rows, cols)."""
    var rank: Int
    var rows: Int
    var cols: Int


def _shape(lay: _Layout, keepdims: Bool) -> _Shape:
    """The door's `_shape(lay, keepdims)`."""
    if lay.axis < 0:
        if not keepdims or lay.nd == 0:
            return _Shape(0, 1, 0)
        if lay.nd == 2:
            return _Shape(2, 1, 1)
        return _Shape(1, 1, 0)
    if not keepdims:
        return _Shape(1, lay.d, 0)
    if lay.axis == 0:
        return _Shape(2, 1, lay.d)
    return _Shape(2, lay.d, 1)


@always_inline
def _rank_of(word: Int) -> Int:
    """An array's rank word (1 or 2: the generic call's "[n] or [n,k]" arrays; SHARED NEED S6)."""
    return 2 if word >= 2 else 1


def _resampling(word: Int, allow_mc: Bool, who: String) raises -> StResample:
    """A `method=` SPLIT state handle as the program's words (core/split_member.mojo, lane N-SPLIT: the door's
    `_resampling` checks and words). Once per stats call with `method=` (lane seams: through core/seam_split.mojo)."""
    return seam_split_resample_of_handle(word, allow_mc, who)


def _method_word(word: Int) raises -> Int:
    """A test's str method as the program's ST_M_* word (the door's `_method`)."""
    if word == STATS_FN_METHOD_AUTO:
        return ST_M_AUTO
    if word == STATS_FN_METHOD_ASYMPTOTIC:
        return ST_M_ASYMPTOTIC
    if word == STATS_FN_METHOD_EXACT:
        return ST_M_EXACT
    raise Error("RuntimeError: stats function entry: method word " + String(word))


# ---------------------------------------------------------------- PACK: the result object's fields


def _extents(rank: Int, rows: Int, cols: Int) -> List[Int]:
    """A shape of rank 0, 1 or 2 as its extents."""
    var dims = List[Int]()
    if rank > 0:
        dims.append(rows)
    if rank > 1:
        dims.append(cols)
    return dims^


def _answered(mut lent: StatsLent, mut prog: EncProgram, owners: List[Int], var names: List[String], at: Int, d: Int, shape: _Shape,
              plan: StPlan, policy: Int) raises -> Int:
    """The one run of a test's program, whose answers are the blocks of d float64 words from arena `at` on, one a name, each of
    `shape`: the RESULT's handle."""
    var count = len(names)
    var fields = FnResult(names^, List[Int](length=count, fill=MEMBER_F64))
    var dims = _extents(shape.rank, shape.rows, shape.cols)
    for k in range(count):  # small-loop(the test's answers)
        lent.put(fields, k, dims, at + 2 * d * k)
    var ran = lent.run(prog, owners, fields)
    _raise_nan(ran, plan, policy)
    lent.land(ran)
    _ = ran^  # read above
    return fields.mint()


def _raise_nan(ran: FnProgRun, plan: StPlan, policy: Int) raises:
    """nan_policy='raise' from the program's NaN flag (the door's `_raise_nan`)."""
    if policy == STATS_FN_NP_RAISE and Int(_I32P(unsafe_from_address=ran.address())[unsafe_offset=plan.flag]) != 0:
        raise Error("ValueError: The input contains nan values")


def _rank_fields(mut lent: StatsLent, mut prog: EncProgram, owners: List[Int], plan: StPlan, d: Int, alt: Int, shape: _Shape,
                 zstat: Bool, policy: Int) raises -> Int:
    """The door's `_publish_rank`: statistic, pvalue (and zstatistic) from THE TAIL WORDS; the RESULT's handle."""
    var at = st_rank_tails(prog, plan, d, alt)
    var names: List[String] = [String("statistic"), String("pvalue")]
    if zstat:
        names.append(String("zstatistic"))
    return _answered(lent, prog, owners, names^, at, d, shape, plan, policy)


def _t_fields(mut lent: StatsLent, mut prog: EncProgram, owners: List[Int], plan: StPlan, d: Int, alt: Int, shape: _Shape, policy: Int,
              pw: Int = -1) raises -> Int:
    """The door's `_publish_t`: statistic, pvalue, df, standard_error, estimate; the RESULT's handle."""
    var at = st_t_tails(prog, plan, d, alt, pw)
    var names: List[String] = [String("statistic"), String("pvalue"), String("df"), String("standard_error"), String("estimate")]
    # TOMBSTONE (lane old-python-core r2 F4, 2026-12-08): the private `_alternative` field (the door's
    # `py_setattr(result, "_alternative", alt)`) is no longer minted: only the old RESULT-handle form of the
    # confidence interval read it back; the t_ci table takes the alternative as a word.
    return _answered(lent, prog, owners, names^, at, d, shape, plan, policy)


# ---------------------------------------------------------------- the rank tests


def _rank_sum(mut lent: StatsLent, mwu: Bool, a: _IntP, q: _IntP) raises -> Int:
    """`stats_rank_sum(mwu)`: mannwhitneyu / ranksums."""
    var who = String("mannwhitneyu") if mwu else String("ranksums")
    var alt = _alternative(q[unsafe_offset=6])
    var ax = _axis(q[unsafe_offset=8], q[unsafe_offset=13])
    var cont = mwu and q[unsafe_offset=11] != 0
    var method = ST_M_ASYMPTOTIC
    var resampled = False
    var rs = StResample(False, 0, 0)
    if mwu:
        if q[unsafe_offset=10] > 0:
            rs = _resampling(q[unsafe_offset=10], False, who)
            resampled = True
        else:
            method = _method_word(q[unsafe_offset=10])
    var policy = q[unsafe_offset=7]
    var keepdims = q[unsafe_offset=9] != 0
    var nx = _rank_of(q[unsafe_offset=4])
    var ny = _rank_of(q[unsafe_offset=5])
    var lx = _layout_of(q[unsafe_offset=0], q[unsafe_offset=1], nx, ax, who, "x")
    var ly = _layout_of(q[unsafe_offset=2], q[unsafe_offset=3], ny, ax, who, "y")
    _same_features(lx, ly, who, "x", "y")
    var omit = policy == STATS_FN_NP_OMIT
    var flags = alt + (ST_F_CONT if cont else 0) + (ST_F_OMIT if omit else 0) + (ST_F_MWU if mwu else 0) + method
    var kmax = -1
    if mwu and q[unsafe_offset=12] == STATS_FN_U_SMALLER:
        flags += ST_F_SMALLER
    if mwu:
        var words = st_mwu_words(lx.n, ly.n, method, omit)
        flags += words.fits
        kmax = words.kmax
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xop = StOperand(0, q[unsafe_offset=0] * q[unsafe_offset=1], lx.n, lx.si, lx.sc)
    var yop = StOperand(1, q[unsafe_offset=2] * q[unsafe_offset=3], ly.n, ly.si, ly.sc)
    var plan = st_rank_sum_program(prog, xop, yop, lx.d, flags, mwu, kmax, resampled, rs)
    # SciPy's MannwhitneyuResult carries `zstatistic` for method='asymptotic' only (RanksumsResult never)
    return _rank_fields(lent, prog, owners, plan, lx.d, alt, _shape(lx, keepdims),
                        mwu and method == ST_M_ASYMPTOTIC and not resampled, policy)


def _wilcoxon(mut lent: StatsLent, a: _IntP, q: _IntP) raises -> Int:
    """`stats_wilcoxon`; y not given (address 1 is 0): the one-sample test of x."""
    var who = String("wilcoxon")
    var zmode: Int
    if q[unsafe_offset=12] == STATS_FN_Z_WILCOX:
        zmode = ST_Z_WILCOX
    elif q[unsafe_offset=12] == STATS_FN_Z_PRATT:
        zmode = ST_Z_PRATT
    elif q[unsafe_offset=12] == STATS_FN_Z_ZSPLIT:
        zmode = ST_Z_ZSPLIT
    else:
        raise Error("RuntimeError: stats function entry: zero_method word " + String(q[unsafe_offset=12]))
    var cont = q[unsafe_offset=11] != 0
    var alt = _alternative(q[unsafe_offset=6])
    var method = ST_M_ASYMPTOTIC
    var resampled = False
    var rs = StResample(False, 0, 0)
    if q[unsafe_offset=10] > 0:
        rs = _resampling(q[unsafe_offset=10], False, who)
        resampled = True
    else:
        method = _method_word(q[unsafe_offset=10])
    var ax = _axis(q[unsafe_offset=8], q[unsafe_offset=13])
    var policy = q[unsafe_offset=7]
    var keepdims = q[unsafe_offset=9] != 0
    var paired = a[unsafe_offset=1] != 0
    var lx = _layout_of(q[unsafe_offset=0], q[unsafe_offset=1], _rank_of(q[unsafe_offset=4]), ax, who, "x")
    var ly = lx.copy()
    if paired:
        ly = _layout_of(q[unsafe_offset=2], q[unsafe_offset=3], _rank_of(q[unsafe_offset=5]), ax, who, "y")
        _same_features(lx, ly, who, "x", "y")
        if lx.n != ly.n:
            raise Error("ValueError: wilcoxon: `x` and `y` must have the same length along `axis`.")
    var omit = policy == STATS_FN_NP_OMIT
    var hw = st_signed_rank_hw(lx.n, method, omit)
    var flags = alt + (ST_F_CONT if cont else 0) + (ST_F_OMIT if omit else 0) + method + (zmode << ST_Z_SHIFT)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var yo = 0
    var y_words = q[unsafe_offset=0] * q[unsafe_offset=1]
    if paired:
        owners.append(a[unsafe_offset=1])
        yo = 1
        y_words = q[unsafe_offset=2] * q[unsafe_offset=3]
    var xop = StOperand(0, q[unsafe_offset=0] * q[unsafe_offset=1], lx.n, lx.si, lx.sc)
    var yop = StOperand(yo, y_words, ly.n, ly.si, ly.sc)
    var plan = st_signed_rank_program(prog, xop, yop, paired, lx.d, flags, zmode, hw, resampled, rs)
    return _rank_fields(lent, prog, owners, plan, lx.d, alt, _shape(lx, keepdims), method == ST_M_ASYMPTOTIC and not resampled, policy)


# ---------------------------------------------------------------- the t-tests


def _ttest_ind(mut lent: StatsLent, a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`stats_ttest_ind`: Student / Welch / Yuen; a resampling method's null for the p-value."""
    var who = String("ttest_ind")
    var ax = _axis(q[unsafe_offset=8], q[unsafe_offset=13])
    var equal_var = q[unsafe_offset=11] != 0
    var policy = q[unsafe_offset=7]
    var alt = _alternative(q[unsafe_offset=6])
    var trim = f[unsafe_offset=0]
    if not (trim >= 0.0 and trim < 0.5):
        raise Error("ValueError: ttest_ind: Trimming percentage should be 0 <= `trim` < .5.")
    var resampled = q[unsafe_offset=10] != 0
    var rs = StResample(False, 0, 0)
    if resampled:
        rs = _resampling(q[unsafe_offset=10], True, who)
    var keepdims = q[unsafe_offset=9] != 0
    var lx = _layout_of(q[unsafe_offset=0], q[unsafe_offset=1], _rank_of(q[unsafe_offset=4]), ax, who, "a")
    var ly = _layout_of(q[unsafe_offset=2], q[unsafe_offset=3], _rank_of(q[unsafe_offset=5]), ax, who, "b")
    _same_features(lx, ly, who, "a", "b")
    var flags = alt + (ST_F_OMIT if policy == STATS_FN_NP_OMIT else 0)
    var trim_g = st_trim_sizes(lx.n, ly.n, trim)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xop = StOperand(0, q[unsafe_offset=0] * q[unsafe_offset=1], lx.n, lx.si, lx.sc)
    var yop = StOperand(1, q[unsafe_offset=2] * q[unsafe_offset=3], ly.n, ly.si, ly.sc)
    var kind = ST_T_STUDENT if equal_var else ST_T_WELCH
    var pw = -1
    var plan = st_ttest_ind_program(prog, xop, yop, lx.d, flags, kind, trim_g, resampled, rs, pw)
    return _t_fields(lent, prog, owners, plan, lx.d, alt, _shape(lx, keepdims), policy, pw)


def _ttest_one(mut lent: StatsLent, paired: Bool, a: _IntP, q: _IntP) raises -> Int:
    """`stats_ttest_one(paired)`: ttest_rel (a - b against 0) / ttest_1samp (a against popmean: one value, or one
    per feature)."""
    var who = String("ttest_rel") if paired else String("ttest_1samp")
    var ax = _axis(q[unsafe_offset=8], q[unsafe_offset=13])
    var policy = q[unsafe_offset=7]
    var alt = _alternative(q[unsafe_offset=6])
    var keepdims = q[unsafe_offset=9] != 0
    var lx = _layout_of(q[unsafe_offset=0], q[unsafe_offset=1], _rank_of(q[unsafe_offset=4]), ax, who, "a")
    var x_words = q[unsafe_offset=0] * q[unsafe_offset=1]
    var owners: List[Int] = [a[unsafe_offset=0]]
    var yop = StOperand(0, x_words, lx.n, lx.si, lx.sc)
    var pop = StOperand(0, x_words, lx.d, 1, 0)
    if paired:
        var ly = _layout_of(q[unsafe_offset=2], q[unsafe_offset=3], _rank_of(q[unsafe_offset=5]), ax, who, "b")
        _same_features(lx, ly, who, "a", "b")
        if lx.n != ly.n:
            raise Error("ValueError: ttest_rel: unequal length arrays")
        owners.append(a[unsafe_offset=1])
        yop = StOperand(1, q[unsafe_offset=2] * q[unsafe_offset=3], ly.n, ly.si, ly.sc)
    else:
        # popmean, an input of the program: one value for every feature (rounded to float32 with the data, as the door's
        # Python float), or one per feature
        var count = q[unsafe_offset=2] * q[unsafe_offset=3]
        if count == 1 or count == lx.d:
            owners.append(a[unsafe_offset=1])
            pop = StOperand(1, count, lx.d, 0 if count == 1 else 1, 0)
        else:
            raise Error("ValueError: ttest_1samp: `popmean` must be one value or one per feature ("
                        + String(lx.d) + "), got " + String(count))
    var flags = alt + (ST_F_OMIT if policy == STATS_FN_NP_OMIT else 0)
    var prog = EncProgram(xprep_r3("work"))
    var plan = ttest_one_stage(prog, StOperand(0, x_words, lx.n, lx.si, lx.sc), yop, paired, lx.d, flags, pop, not paired, 0.0)
    return _t_fields(lent, prog, owners, plan, lx.d, alt, _shape(lx, keepdims), policy)


# ---------------------------------------------------------------- the corrections (float64, no program)


def _corrections(a: _IntP) raises -> NativeDescriptorCall:
    if not a[unsafe_offset=6]:
        raise Error("RuntimeError: stats function entry: the request layout differs (no corrections entry)")
    return MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=6])[unsafe_offset=0]


def _shares_checked(lent: StatsLent, word: Int, m: Int, sets: Int, si: Int, sc: Int, who: String, positive: Bool) raises:
    """The admission of p-values: numbers in [0, 1], and for multipletests' 'lfdr' (`positive`) none of them 0. Host values are read by
    the host's pass; the `sets` m values lent on the device by x_prep/stats_finish.mojo's stage there, two flags coming back."""
    var refused = "ValueError: " + who + " must include only numbers between 0 and 1."
    if not lent.lends():
        var src = _F64P(unsafe_from_address=word)
        if not st_check_sets(src, m, sets, si, sc):
            raise Error(refused)
        if positive:
            st_lfdr_check(src, m)
        return
    var total = m * sets
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [word]
    var at = enc_input(prog, 2 * total, 0)
    var nb = (total + FI_CHUNK - 1) // FI_CHUNK
    var flags = prog.work(2 * nb)
    prep_program_stage(prog.program, FI_BASE + FI_SHARES, nb, at, total, flags, nb)
    var outside = _fsum_tree(prog, flags, nb)
    var zero = _fsum_tree(prog, flags + nb, nb)
    var ran = lent.run_for_words(prog, owners)
    if _w32(ran.address(), outside) > Float32(0):
        raise Error(refused)
    if positive and _w32(ran.address(), zero) > Float32(0):
        raise Error(String(ST_LFDR_ZERO))
    _ = ran^  # read above


def _fdr(mut lent: StatsLent, a: _IntP, q: _IntP) raises -> Int:
    """`stats_fdr`: each set of p-values along `axis` adjusted (fdr_bh / fdr_by) by SC_OP_PADJUST, written once into
    the RESULT field `ps_adjusted` in the shape the door returns (audit-p3-f2a: the lane wrote a rows x cols dst, a
    vector as n x 1, where Python returns (n,) and axis=None's flat (m * d,)): (m * d,) for axis=None or a vector,
    ps's (rows, cols) otherwise; no p-values come back in ps's own shape."""
    var who = String("false_discovery_control")
    var ax = _axis(q[unsafe_offset=8], q[unsafe_offset=13])
    var nd = _rank_of(q[unsafe_offset=4])
    var rows = q[unsafe_offset=0]
    var cols = q[unsafe_offset=1] if nd == 2 else 1
    var lay = _layout_of(rows, cols, nd, ax, who, "ps")
    var m = lay.n
    var total = m * lay.d
    # the door's PACK shape: flat for axis=None or a vector, else (rows, cols); an empty ps keeps its own shape
    var rank = 1
    var out_rows = total
    var out_cols = 0
    if m < 1:
        if nd == 2:
            rank = 2
            out_rows = rows
            out_cols = cols
    elif not ax.flat and lay.nd == 2:
        rank = 2
        out_rows = rows
        out_cols = cols
    var names: List[String] = [String("ps_adjusted")]
    var fields = FnResult(names^, [MEMBER_F64])
    var data = lent.answer_word(fields, 0, _extents(rank, out_rows, out_cols))
    if m >= 1 and lay.d >= 1:
        _shares_checked(lent, a[unsafe_offset=0], m, lay.d, lay.si, lay.sc, "false_discovery_control: `ps`", False)
        var by = q[unsafe_offset=10] == 1
        var method = ADJ_BY if by else ADJ_BH
        var cm = harmonic(m) if by else 1.0
        # the image writes the adjusted values in ps's C order straight into the field's words (the door's `vals`)
        var addresses: List[Int] = [a[unsafe_offset=0], data]
        var ints: List[Int] = [m, lay.d, lay.si, lay.sc, method, Int(bitcast[DType.int64](cm))]
        var floats = List[Float64]()
        _ = sc_call(_corrections(a), SC_OP_PADJUST, addresses, ints, floats)
    lent.close(fields)
    return fields.mint()


# TOMBSTONE (audit-p3-f2a, 2026-12-06): `_widen_mask` (reject's byte mask widened to int32 words in a second pass
# over the host's workers) deleted: reject is a uint8 output (statsmodels' bool array, one byte per test) and the
# corrections entry writes its mask straight into it. Not an experiment (no define); code recoverable at 767c0b724d.


def _multipletests(mut lent: StatsLent, a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`stats_multipletests`: statsmodels' (reject, pvals_corrected, alphacSidak, alphacBonf) of one set, RUN by
    SC_OP_MULTITEST (core/padjust_words.mojo's multipletests stages)."""
    var alpha = f[unsafe_offset=0]
    var method = q[unsafe_offset=10]
    var is_sorted = q[unsafe_offset=11] != 0
    var returnsorted = q[unsafe_offset=12] != 0
    var m = q[unsafe_offset=0]
    # maxiter (statsmodels :128-134, fdrcorrection_twostage :689-691): None or -1 is m stages
    var maxiter = m
    if q[unsafe_offset=8] != 0:  # lane AUDIT-W2-CORE: maxiter's none_flag_word int 8 (stats.json), not the STATS_FN_NONE sentinel
        maxiter = q[unsafe_offset=13]
        if maxiter == -1:
            maxiter = m
    if m > 0:
        _shares_checked(lent, a[unsafe_offset=0], m, 1, 1, 0, "multipletests: `pvals`", method == MT_LFDR)
    var levels = st_multitest_levels(alpha, m)
    var names: List[String] = [String("reject"), String("pvals_corrected"), String("alphac_sidak"), String("alphac_bonf")]
    var fields = FnResult(names^, [FN_U8, MEMBER_F64, MEMBER_F64, MEMBER_F64])
    var each: List[Int] = [m]
    var one = List[Int]()
    var reject = lent.answer_word(fields, 0, each)
    var corrected = lent.answer_word(fields, 1, each)
    # (two numbers of alpha and of how many tests there are)
    _F64P(unsafe_from_address=fields.alloc(2, one))[] = levels[0]
    _F64P(unsafe_from_address=fields.alloc(3, one))[] = levels[1]
    if m < 1:
        return fields.mint()
    var cm = harmonic(m) if method == ADJ_BY else 1.0
    var status = List[Int64](length=1, fill=0)
    var flags = (1 if is_sorted else 0) | (2 if returnsorted else 0)
    # reject is the uint8 mask itself: the image writes it there (the door's `mask` bytes)
    var addresses: List[Int] = [a[unsafe_offset=0], corrected, reject, Int(status.unsafe_ptr())]
    var ints: List[Int] = [m, method, maxiter, flags, Int(bitcast[DType.int64](alpha)), Int(bitcast[DType.int64](cm)),
                           Int(bitcast[DType.int64](levels[0])), Int(bitcast[DType.int64](levels[1]))]
    var floats = List[Float64]()
    _ = sc_call(_corrections(a), SC_OP_MULTITEST, addresses, ints, floats)
    if status[0] != 0:
        # statsmodels fdrcorrection_twostage's assertion (a later stage rejected fewer)
        raise Error("RuntimeError:  oops - should not be here")
    _ = len(status)
    lent.close(fields)
    return fields.mint()


# ---------------------------------------------------------------- TtestResult.confidence_interval


def _tci_same_shape(q: _IntP, at: Int) -> Bool:
    """The array whose rank word is q[at] (its extents follow) has df's rank and extents."""
    var rank = q[unsafe_offset=at]
    if rank != q[unsafe_offset=STATS_TCI_DF_RANK]:
        return False
    for k in range(rank):  # small-loop(the axes, at most 2 once df's rank is checked; once per call)
        if q[unsafe_offset=at + 1 + k] != q[unsafe_offset=STATS_TCI_DF_RANK + 1 + k]:
            return False
    return True


def _t_ci(mut lent: StatsLent, a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`stats_t_ci` (bindings/stats_tests_native_door.mojo:667-703): a t-test's `df`, `standard_error` and
    `estimate` (lent as arrays: the fields the door read from the result's instance dictionary) and its alternative
    (the door's `_alternative`, a word here), the bounds by `st_t_ci` (its host tasks), minted as a RESULT with fields
    `low` and `high` in df's shape. Refusals in the door's words and order (the level first)."""
    var level = f[unsafe_offset=0]
    if not (level >= 0.0 and level <= 1.0):
        raise Error("ValueError: `confidence_level` must be a number between 0 and 1.")
    var alt = _alternative(q[unsafe_offset=STATS_TCI_ALT])
    var rank = q[unsafe_offset=STATS_TCI_DF_RANK]
    if rank < 0 or rank > 2:
        # a t-test's fields are a scalar, (d,) or keepdims' two axes; any other rank is no t-test's
        raise Error("TypeError: confidence_interval: not a result of a t-test")
    if not _tci_same_shape(q, STATS_TCI_SE_RANK) or not _tci_same_shape(q, STATS_TCI_EST_RANK):
        raise Error("ValueError: confidence_interval: df, standard_error and estimate must have one shape")
    var rows = 1
    var cols = 0
    if rank >= 1:
        rows = q[unsafe_offset=STATS_TCI_DF_RANK + 1]
    if rank == 2:
        cols = q[unsafe_offset=STATS_TCI_DF_RANK + 2]
    var n = rows * cols if rank == 2 else rows
    if n > 0 and (not a[unsafe_offset=0] or not a[unsafe_offset=1] or not a[unsafe_offset=2]):
        raise Error("RuntimeError: stats t_ci entry: the request layout differs (an array not lent)")
    var names: List[String] = [String("low"), String("high")]
    var fields = FnResult(names^, [MEMBER_F64, MEMBER_F64])
    var dims = _extents(rank, rows, cols)
    if n == 0:
        _ = fields.alloc(0, dims)
        _ = fields.alloc(1, dims)
        return fields.mint()
    # (lane w1280: a stage of x_prep/stats_finish.mojo; it was a pass of the host's cores, `st_t_ci`)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2]]
    var df = enc_input(prog, 2 * n, 0)
    var error = enc_input(prog, 2 * n, 1)
    var estimate = enc_input(prog, 2 * n, 2)
    var ends = prog.alloc(4 * n)
    var at = _d64_words(prog, level)
    prep_program_stage(prog.program, FI_BASE + FI_T_INTERVAL, n, df, error, estimate, at, alt, ends, n)
    lent.put(fields, 0, dims, ends)
    lent.put(fields, 1, dims, ends + 2 * n)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return fields.mint()


# ---------------------------------------------------------------- the entry


def stats_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != STATS_FN_ADDRESSES or np != STATS_FN_INTS or nf != STATS_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: stats function entry: the request layout differs")
        if operation < 0 or operation >= STATS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown stats function " + String(operation))
        var given = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not given[unsafe_offset=0] and q[unsafe_offset=0] * q[unsafe_offset=1] > 0:
            raise Error("RuntimeError: stats function entry: the request layout differs (no first array)")
        # (lane w1280) an array on the device is read there and the answers stay there: x_prep/stats_lent.mojo
        var lent = StatsLent()
        var wide = operation == STATS_FN_FDR or operation == STATS_FN_MULTIPLETESTS
        var first = q[unsafe_offset=0] * (q[unsafe_offset=1] if not wide or _rank_of(q[unsafe_offset=4]) == 2 else 1)
        lent.given(given, STATS_FN_ADDRESSES, 0, first, q[unsafe_offset=STATS_FN_FIRST_DTYPE], wide)
        lent.given(given, STATS_FN_ADDRESSES, 1, q[unsafe_offset=2] * q[unsafe_offset=3], q[unsafe_offset=STATS_FN_SECOND_DTYPE], False)
        var a = lent.words(given)
        var word = 0
        if operation == STATS_FN_MANNWHITNEYU or operation == STATS_FN_RANKSUMS:
            word = _rank_sum(lent, operation == STATS_FN_MANNWHITNEYU, a, q)
        elif operation == STATS_FN_WILCOXON:
            word = _wilcoxon(lent, a, q)
        elif operation == STATS_FN_TTEST_IND:
            word = _ttest_ind(lent, a, q, f)
        elif operation == STATS_FN_TTEST_REL or operation == STATS_FN_TTEST_1SAMP:
            word = _ttest_one(lent, operation == STATS_FN_TTEST_REL, a, q)
        elif operation == STATS_FN_FDR:
            word = _fdr(lent, a, q)
        else:
            word = _multipletests(lent, a, q, f)
        lent.keep()
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def stats_t_ci_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The t_ci table's entry (`mojolearn.stats.t_ci.v1`, THE T_CI REQUEST above): one operation,
    TtestResult.confidence_interval over the t-test's fields. No state."""
    try:
        if (na != STATS_TCI_ADDRESSES or np != STATS_TCI_INTS or nf != STATS_TCI_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: stats t_ci entry: the request layout differs")
        if operation != STATS_TCI_CONFIDENCE_INTERVAL:
            raise Error("RuntimeError: unknown stats t_ci function " + String(operation))
        var given = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var lent = StatsLent()
        for k in range(STATS_TCI_ADDRESSES):  # small-loop(the three arrays)
            lent.array(given, q, STATS_TCI_ADDRESSES, k, STATS_TCI_DF_RANK + 9 * k, STATS_TCI_DTYPES + k, True)
        var word = _t_ci(lent, lent.words(given), q, _F64P(unsafe_from_address=ff))
        lent.keep()
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
