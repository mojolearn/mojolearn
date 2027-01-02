# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONFORMAL FUNCTIONS' TYPED ENTRY (lane P3-F6a FN-CONFCAUSAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work bindings/conformal_array_door.mojo does between its UNPACK and the conformal
request, moved into core, Python-free, for the ten array-level functions of `mojolearn.conformal`. The generic C
function call (core/function_call.mojo) reaches it through the route row of core/function_rows_f6a.mojo; the Python
door keeps its own sequence until the Python pass, which switches it to this entry (one body: the request, the scans
and the refusal words below are the door's; the scans are conformal/common.mojo's and conformal/door_run.mojo's, called,
never copied).

  op  function                          door (bindings/conformal_array_door.mojo)
  0   split_conformal_interval          conformal_split_interval  :58-113
  1   split_conformal_set               conformal_split_set       :154-203 (class_args :135-151)
  2   regression_coverage_score         conformal_regression_coverage :209-227
  3   regression_mean_width_score       conformal_regression_width :230-244
  4   classification_coverage_score     conformal_class_coverage  :247-268
  5   classification_mean_width_score   conformal_class_width     :271-286
  6   conformal_folds                   conformal_folds           :297-318
  7   cross_conformal_interval          conformal_cross_interval  :321-376
  8   conformalized_quantile_interval   conformal_cqr_interval    :383-424
  9   adaptive_conformal_interval       conformal_aci_interval    :430-467

WHAT THE GENERIC CALL ALREADY DID (the schema, core/schema/functions/conformal.json): the arrays' ranks (each array's
`shape_text`, the door's "must be one-dimensional" / "must be two-dimensional" words) and their cast to float64 once (the
door's `admit_family_f64`); the option values' kinds, spellings and ranges (the reader, in the door's words); `device`. What is left is
here, in the door's order: the finiteness of the required arrays (lane w911: from the schema's finite_text), the row bounds, the lengths that must agree, the levels' finiteness and range, the class
codes, the fold codes, the positive scales, the optional arrays (their finiteness too: the door admits them only when
it reads them), the seed (None: its caller's group of core/seed_none.mojo), then ONE request on the column's run
entry (the route row's companion at address 8: conformal/host_entry.mojo on the CPU column, conformal/native_entry.mojo
on a GPU column; the same request words as the door's `conf_run`, so the same bits on the same column).

THE REQUEST (all words borrowed until return; the generic call keeps the buffers):
  addresses (CONF_FN_ADDRESSES):
    0 .. 4  the op's arrays in the door's argument order (float64; the sets uint8): 0 when an optional one is absent
    5       confidence_level: its float64 values (the reader's number list lent by address), count in ints 11
    6 7     out 0 (the intervals / sets / scores / folds), out 1 (ACI's alpha)
    8       the column's conformal run entry (a `NativeDescriptorCall` address: the route row's companion)
  ints (CONF_FN_INTS):
    0 .. 4  rows of arrays 0 .. 4; 5 .. 9 their second extent (a vector given as (n,) reads 1); 10 the third extent of
    the block of ops 2-5; 11 the level count; 12 13 out 0 / out 1 capacities; 14 the option code (conformity_score,
    method); 15 the second option (include_last_label: 0 False, 1 True, 2 'randomized'; symmetric_correction);
    16 k_reg (None: 0, its absent-value flag int 9; the request's -1 estimates it); 17 allow_infinite_bounds;
    18 random_state (None: 0, its absent-value flag int 10); 19 n_samples; 20 n_splits; 21 window (0: None);
    24 .. 28 the dtype words of arrays 0 .. 4 (0: not given)
    (ints 9 / 10 are the flags only in ops 1 and 6, which have no fifth array and no third extent)
  floats (CONF_FN_FLOATS): 0 lambda_reg / gamma, 1 the one confidence level of ops 8 and 9
THE RESULT: 0, or the handle of the RESULT this entry minted: an array lent on the device (lane w911; the schema's
"device_read", its dtype word's device bit) is read there by the GPU column's run (request.mojo `lent`), its checks run
there (CR_CHECK), and an output the caller gave no dst for is a device field of that RESULT. A refusal is the native
error sink's text, the door's words.

CARE: once per call: the door's scans (each split across the host cores by its conformal/common.mojo body), one request,
one entry call. Nothing per row here beyond the door's own work; the NaN scan of a block runs across the cores (the
door's was a serial slow path). State: none (two libraries in one process share nothing of this file).
"""
from std.memory import bitcast
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.lent_wide import LentWide
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.result_array import result_shaped
from core.result_store import ResultArray, result_mint
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER, SEED_NONE_SPLITTER
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.host_finite_scan import host_all_finite_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw
from conformal.common import F64P, CONFORMAL_MAX_ROWS, tasks_for, first_bad_code, first_not_positive
from conformal.door_run import conf_level_outside, conf_same as _same
from conformal.cross import METHOD_BASE
from conformal.classify import CLASS_LAC, LAST_RANDOMIZED
from conformal.request import (
    ConfReq, CR_SPLIT, CR_CLASS, CR_REG_COVERAGE, CR_REG_WIDTH, CR_CLASS_COVERAGE, CR_CLASS_WIDTH, CR_FOLDS,
    CR_CROSS, CR_CQR, CR_ACI, CR_CHECK, CHECK_FINITE, CHECK_NOT_NAN, CHECK_CODES, CHECK_POSITIVE, LENT_IN0, LENT_OUT0,
    LENT_OUT1,
)

comptime CONF_FN_ABI = "mojolearn.conformal.functions.v1"
comptime CONF_FN_SPLIT_INTERVAL = 0
comptime CONF_FN_SPLIT_SET = 1
comptime CONF_FN_REG_COVERAGE = 2
comptime CONF_FN_REG_WIDTH = 3
comptime CONF_FN_CLASS_COVERAGE = 4
comptime CONF_FN_CLASS_WIDTH = 5
comptime CONF_FN_FOLDS = 6
comptime CONF_FN_CROSS = 7
comptime CONF_FN_CQR = 8
comptime CONF_FN_ACI = 9
comptime CONF_FN_OPERATION_COUNT = 10
comptime CONF_FN_ADDRESSES = 9
comptime CONF_FN_INTS = 29
comptime CONF_FN_FLOATS = 2
# lane AUDIT-W2-CORE: CONF_FN_NONE (random_state None as -2**63, an in-band sentinel) deleted: conformal.json packs
# None as 0 with the absent-value flag int 10 (none_flag_word), and k_reg's flag int 9; read through `_given`.

#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime CONF_FN_OPERATIONS = "0 split_conformal_interval -;1 split_conformal_set lambda_reg;2 regression_coverage_score -;3 regression_mean_width_score -;4 classification_coverage_score -;5 classification_mean_width_score -;6 conformal_folds -;7 cross_conformal_interval -;8 conformalized_quantile_interval confidence_level;9 adaptive_conformal_interval gamma,confidence_level"

# the request's words (module note)
comptime _A_LEVELS = 5
comptime _A_OUT0 = 6
comptime _A_OUT1 = 7
comptime _A_RUN = 8
comptime _I_ROWS = 0
comptime _I_COLS = 5
comptime _I_KEEP = 0  # of conformal_folds, which has no array 0 (the schema's "device_answers")
comptime _I_THIRD = 10
comptime _I_NL = 11
comptime _I_CAP0 = 12
comptime _I_CAP1 = 13
comptime _I_OPT0 = 14
comptime _I_OPT1 = 15
comptime _I_KREG = 16
comptime _I_INFINITE = 17
comptime _I_SEED = 18
comptime _I_N = 19
comptime _I_SPLITS = 20
comptime _I_WINDOW = 21
#: lane w911: the arrays' dtype words (read for their device bit alone)
comptime _I_DTYPE = 24
#: the function id of a RESULT an entry mints (metrics/metrics_fn_out.mojo FN_ENTRY_MINTED: nothing reads it)
comptime _ENTRY_MINTED = -1
# lane AUDIT-W2-CORE: the absent-value flags conformal.json names (none_flag_word): k_reg 9, random_state 10
comptime _I_KREG_GIVEN = 9
comptime _I_SEED_GIVEN = 10
comptime _F_PARAM = 0
comptime _F_LEVEL = 1

comptime WP = MutPointer[Int, MutUntrackedOrigin]
comptime FP = MutPointer[Float64, MutUntrackedOrigin]


# ---- the door's admission helpers (bindings/conformal_unpack.mojo), on the request's words


def _vec(a: WP, q: WP, k: Int, who: String, name: String) raises -> Int:
    """`conf_vec`'s checks the generic call left: a (n, c) input must have c == 1, then the row bound. The rows."""
    if q[unsafe_offset=_I_COLS + k] != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    var rows = q[unsafe_offset=_I_ROWS + k]
    if rows >= CONFORMAL_MAX_ROWS:
        raise Error("ValueError: " + who + ": " + name + " has more than 2**31 - 1 rows")
    return rows


@always_inline
def _there(q: WP, k: Int) -> Bool:
    """Whether array k was lent where it lies on the device (its dtype word: lane w911)."""
    return on_device(q[unsafe_offset=_I_DTYPE + k])


def _lent(q: WP, k: Int, slot: Int) -> Int:
    """`ConfReq.lent`'s bit of array k read as the request's in<slot>: 0 for a host array."""
    return LENT_IN0 << slot if _there(q, k) else 0


def _first_bad(a: WP, k: Int, count: Int, what: Int, k_classes: Int, mut word: Float64) raises -> Int:
    """The first of the `count` words of array k, lent on the device, that CR_CHECK's test `what` refuses (its word in
    `word`), or -1: the host scans' question asked where the words lie (conformal/device.mojo `_dev_check`)."""
    if count < 1:
        return -1
    var home: Array[Int64, 2] = [Int64(-1), Int64(0)]
    var req = ConfReq(CR_CHECK)
    req.in0 = a[unsafe_offset=k]
    req.n = count
    req.k = k_classes
    req.kind = what
    req.lent = LENT_IN0
    req.out0 = Int(home.unsafe_ptr())
    _run(a, req)
    word = bitcast[DType.float64](home[1])
    return Int(home[0])


def _finite(a: WP, q: WP, k: Int, count: Int, who: String, name: String) raises:
    """`conf_vec`'s / `conf_mat`'s finiteness of array k's `count` words: one scan across the cores
    (core/host_finite_scan.mojo, the door's body), or for an array lent on the device its check there. (lane w911: the
    required arrays' scan too, moved here unchanged from the schema's finite_text: the generic call scanned the float64
    words in a pass of its own, and reads no float64 array on a device.)"""
    var fine: Bool
    if _there(q, k):
        var word = Float64(0.0)
        fine = _first_bad(a, k, count, CHECK_FINITE, 0, word) < 0
    else:
        fine = host_all_finite_f64(F64P(unsafe_from_address=a[unsafe_offset=k]), count)
    if not fine:
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


def _finite_all(a: WP, q: WP, who: String, names: List[String]) raises:
    """`_finite` of the op's required arrays 0 .. len(names) - 1, in the schema's order, before any other rule, as the
    generic call ran it."""
    for k in range(len(names)):  # small-loop(the op's required arrays: at most five)
        _finite(a, q, k, q[unsafe_offset=_I_ROWS + k] * q[unsafe_offset=_I_COLS + k], who, names[k])


def _answer(a: WP, slot: Int, bytes: Int, bit: Int, mut answers: LentAnswers, mut lent: Int) raises -> Int:
    """The address of the op's output `slot`: the caller's or the call's buffer, or (address 0: a call lent an array and
    given no dst, core/function_call.mojo `_answered_there`) device words this call answers, `bit` set in the request's
    `lent`."""
    if a[unsafe_offset=slot] != 0:
        return a[unsafe_offset=slot]
    lent |= bit
    return answers.alloc(max(bytes, 1))


def _field(k: Int, name: String, dtype: Int, shape: List[Int], mut answers: LentAnswers,
           mut fields: List[ResultArray]):
    """Answer k of the call (`_answer`), its words published by the run, as the RESULT field `name`; nothing for a call
    whose outputs are the caller's or the call's buffers."""
    if k >= len(answers.made):
        return
    for axis in range(len(shape)):  # small-loop(the answer's axes: at most three)
        if shape[axis] == 0:
            # (an answer of no element is a host field: it has no word to keep)
            fields.append(result_shaped(name.copy(), dtype, shape, List[UInt8](length=8, fill=UInt8(0))))
            return
    fields.append(answers.field(k, name.copy(), dtype, shape))


def _mat(q: WP, k: Int, who: String, name: String) raises:
    """`conf_mat`'s row bound and column floor (its rank and finiteness: the generic call)."""
    if q[unsafe_offset=_I_ROWS + k] >= CONFORMAL_MAX_ROWS or q[unsafe_offset=_I_COLS + k] < 1:
        raise Error("ValueError: " + who + ": " + name + " must have between 1 and 2**31 - 1 rows and at least one"
                    + " column")


def _levels(a: WP, q: WP, who: String) raises -> Int:
    """`conf_levels` on the lent values: finite, at least one, each strictly inside (0, 1) (conformal/door_run.mojo
    `conf_level_outside`, the door's own check). The count."""
    var n = q[unsafe_offset=_I_NL]
    var p = F64P(unsafe_from_address=a[unsafe_offset=_A_LEVELS])
    if n > 0 and not host_all_finite_f64(p, n):
        raise Error("ValueError: " + who + ": confidence_level must be finite (NaN or infinity found)")
    if n < 1:
        raise Error("ValueError: " + who + ": confidence_level must hold at least one level")
    var bad = conf_level_outside(p, n)
    if bad >= 0:
        raise Error("ValueError: " + who + ": confidence_level must be strictly between 0 and 1, got "
                    + String(p[unsafe_offset=bad]))
    return n


def _level_one(f: FP, who: String) raises -> Float64:
    """`conf_level_one` on the float word (the reader refused a list in the door's words): finite, inside (0, 1)."""
    var c = f[unsafe_offset=_F_LEVEL]
    if not (c - c == 0.0):
        raise Error("ValueError: " + who + ": confidence_level must be finite (NaN or infinity found)")
    if not (c > 0.0 and c < 1.0):
        raise Error("ValueError: " + who + ": confidence_level must be strictly between 0 and 1, got " + String(c))
    return c


def _bad_code(a: WP, q: WP, k: Int, n: Int, k_classes: Int, mut word: Float64) raises -> Int:
    """The first row of array k that is not an index 0 .. k_classes - 1, its value in `word`; -1 for none (conformal/
    common.mojo `first_bad_code`, across the cores; on the device for an array lent there)."""
    if _there(q, k):
        return _first_bad(a, k, n, CHECK_CODES, k_classes, word)
    var p = F64P(unsafe_from_address=a[unsafe_offset=k])
    var bad = first_bad_code(p, n, k_classes)
    if bad >= 0:
        word = p[unsafe_offset=bad]
    return bad


def _codes(a: WP, q: WP, k: Int, n: Int, k_classes: Int, who: String, name: String) raises:
    """`conf_codes`."""
    var word = Float64(0.0)
    var bad = _bad_code(a, q, k, n, k_classes, word)
    if bad >= 0:
        raise Error("ValueError: " + who + ": " + name + " must hold class indices 0 .. " + String(k_classes - 1)
                    + " (the columns of the probabilities); row " + String(bad) + " holds " + String(word))


def _positive(a: WP, q: WP, k: Int, n: Int, who: String, name: String) raises:
    """`conf_positive` (conformal/common.mojo `first_not_positive`, across the cores; on the device for an array lent
    there)."""
    var word = Float64(0.0)
    var bad: Int
    if _there(q, k):
        bad = _first_bad(a, k, n, CHECK_POSITIVE, 0, word)
    else:
        var p = F64P(unsafe_from_address=a[unsafe_offset=k])
        bad = first_not_positive(p, n)
        if bad >= 0:
            word = p[unsafe_offset=bad]
    if bad >= 0:
        raise Error("ValueError: " + who + ": " + name + " must be positive (row " + String(bad) + " holds "
                    + String(word) + ")")


def _has_nan(p: F64P, count: Int) -> Bool:
    """Any NaN among `count` words, across the cores (the door's `conf_block` slow path, which ran serially)."""
    if count < 1:
        return False
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)
    var found = List[Int](length=units, fill=0)
    var fp = WP(unsafe_from_address=Int(found.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm count, imm p, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            if not (p[unsafe_offset=i] == p[unsafe_offset=i]):
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var seen = False
    for u in range(units):  # small-loop(tasks: their verdict words)
        if found[u] != 0:
            seen = True
    _ = len(found)  # written through `fp` above
    return seen


def _block(a: WP, q: WP, k: Int, intervals: Bool, who: String, name: String) raises:
    """`conf_block`'s checks the generic call left (its rank and its dtype, never cast: the schema): not empty, an
    interval block's middle extent 2, no NaN in an interval block (an infinite end is a valid interval)."""
    var n = q[unsafe_offset=_I_ROWS + k]
    var mid = q[unsafe_offset=_I_COLS + k]
    var levels = q[unsafe_offset=_I_THIRD]
    if n < 1 or mid < 1 or levels < 1:
        raise Error("ValueError: " + who + ": " + name + " is empty")
    if intervals:
        if mid != 2:
            raise Error("ValueError: " + who + ": " + name + " must have shape (n_samples, 2) or (n_samples, 2,"
                        + " n_confidence_levels)")
        var held: Bool
        if _there(q, k):
            var word = Float64(0.0)
            held = _first_bad(a, k, n * 2 * levels, CHECK_NOT_NAN, 0, word) >= 0
        else:
            var p = F64P(unsafe_from_address=a[unsafe_offset=k])
            held = not host_all_finite_f64(p, n * 2 * levels) and _has_nan(p, n * 2 * levels)
        if held:
            raise Error("ValueError: " + who + ": " + name + " must not hold NaN")


def _seed(q: WP, who: String, group: Int) raises -> UInt64:
    """`conf_seed`: the reader admitted a non-negative int or None; None is what the caller's `group` of
    core/seed_none.mojo says (a new seed for conformal_folds, the fixed one for split_conformal_set), masked to its low
    63 bits as the door masks it."""
    # lane AUDIT-W2-CORE: None is the flag (int 10 zero), never a value: the reader writes None's word 18 as 0, which
    # the old sentinel test read as the seed 0
    if q[unsafe_offset=_I_SEED_GIVEN] != 0:
        return UInt64(q[unsafe_offset=_I_SEED])
    # lane seeds: None is core/seed_none.mojo `seed_of_none` (the one meaning of a None seed); the 63-bit mask is the
    # door's packing and stays here
    return seed_of_none(group, who) & UInt64(0x7FFFFFFFFFFFFFFF)


def _capacity(q: WP, slot: Int, need: Int) raises:
    if q[unsafe_offset=slot] < need:
        raise Error("RuntimeError: conformal function entry: an output buffer holds " + String(q[unsafe_offset=slot]) + " words, "
                    + String(need) + " are needed")


def _run(a: WP, req: ConfReq) raises:
    """THE RUN: the request on the column's run entry (address 8, the route row's companion), as the door's
    `conf_run`. Every buffer the request names is the caller's or this frame's, alive through the call."""
    var words = req.words()
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_RUN])[unsafe_offset=0]
    var aa: List[Int] = [Int(words.unsafe_ptr())]
    var pp: List[Int] = [len(words)]
    _ = entry_ref_call(EntryRef(call, 0), 0, aa, pp, List[Float64]())
    _ = len(words)  # read in place by the entry above


# ---- the ten functions (module note), each in its door's order


def _split_interval(a: WP, q: WP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("split_conformal_interval")
    _finite_all(a, q, who, ["y_pred", "y_conformalize", "y_pred_conformalize"])
    var n = _vec(a, q, 0, who, "y_pred")
    var m = _vec(a, q, 1, who, "y_conformalize")
    var m2 = _vec(a, q, 2, who, "y_pred_conformalize")
    _same(m2, m, who, "y_pred_conformalize", "y_conformalize")
    if m < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var nl = _levels(a, q, who)
    var normalized = q[unsafe_offset=_I_OPT0] == 1
    if normalized:
        if a[unsafe_offset=3] == 0 or a[unsafe_offset=4] == 0:
            raise Error("ValueError: " + who + ": conformity_score='residual_normalized' needs sigma and"
                        + " sigma_conformalize (a positive scale per row)")
        var s = _vec(a, q, 3, who, "sigma")
        _finite(a, q, 3, s, who, "sigma")
        var s2 = _vec(a, q, 4, who, "sigma_conformalize")
        _finite(a, q, 4, s2, who, "sigma_conformalize")
        _same(s, n, who, "sigma", "y_pred")
        _same(s2, m, who, "sigma_conformalize", "y_conformalize")
        _positive(a, q, 3, s, who, "sigma")
        _positive(a, q, 4, s2, who, "sigma_conformalize")
    elif a[unsafe_offset=3] != 0 or a[unsafe_offset=4] != 0:
        raise Error("ValueError: " + who + ": sigma is read only with conformity_score='residual_normalized'")
    _capacity(q, _I_CAP0, n * 2 * nl)
    var req = ConfReq(CR_SPLIT)
    req.in0 = a[unsafe_offset=1]
    req.in1 = a[unsafe_offset=2]
    req.in2 = a[unsafe_offset=4]
    req.in3 = a[unsafe_offset=0]
    req.in4 = a[unsafe_offset=3]
    req.levels = a[unsafe_offset=_A_LEVELS]
    req.m = m
    req.n = n
    req.nl = nl
    req.flag = 1 if normalized else 0
    req.clip = 0 if q[unsafe_offset=_I_INFINITE] != 0 else 1
    req.lent = _lent(q, 1, 0) | _lent(q, 2, 1) | _lent(q, 4, 2) | _lent(q, 0, 3) | _lent(q, 3, 4)
    req.out0 = _answer(a, _A_OUT0, 8 * n * 2 * nl, LENT_OUT0, answers, req.lent)
    _run(a, req)
    _field(0, "intervals", MEMBER_F64, [n, 2, nl], answers, fields)


def _split_set(a: WP, q: WP, f: FP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("split_conformal_set")
    _finite_all(a, q, who, ["y_pred_proba", "y_conformalize", "y_pred_proba_conformalize"])
    _mat(q, 0, who, "y_pred_proba")
    var m = _vec(a, q, 1, who, "y_conformalize")
    _mat(q, 2, who, "y_pred_proba_conformalize")
    var n = q[unsafe_offset=_I_ROWS + 0]
    var k_classes = q[unsafe_offset=_I_COLS + 0]
    if q[unsafe_offset=_I_COLS + 2] != k_classes:
        raise Error("ValueError: " + who + ": y_pred_proba_conformalize has " + String(q[unsafe_offset=_I_COLS + 2])
                    + " columns for " + String(k_classes) + " in y_pred_proba")
    _same(q[unsafe_offset=_I_ROWS + 2], m, who, "y_pred_proba_conformalize", "y_conformalize")
    _codes(a, q, 1, m, k_classes, who, "y_conformalize")
    var nl = _levels(a, q, who)
    var kind = q[unsafe_offset=_I_OPT0]
    var last = q[unsafe_offset=_I_OPT1]
    var seed = UInt64(0)
    if kind != CLASS_LAC and last == LAST_RANDOMIZED:
        seed = _seed(q, who, SEED_NONE_SAMPLER)  # (lane w1460: None was a new seed a call)
    _capacity(q, _I_CAP0, n * k_classes * nl)
    var q_words = List[Float64](length=max(nl, 1), fill=0.0)
    var k_words = List[Float64](length=max(nl, 1), fill=0.0)
    var req = ConfReq(CR_CLASS)
    req.in0 = a[unsafe_offset=2]
    req.in1 = a[unsafe_offset=1]
    req.in3 = a[unsafe_offset=0]
    req.levels = a[unsafe_offset=_A_LEVELS]
    req.m = m
    req.n = n
    req.nl = nl
    req.k = k_classes
    req.kind = kind
    req.last = last
    # lane AUDIT-W2-CORE: k_reg None is its flag (int 9 zero) and the request's -1 (estimate); its word 16 reads 0 then
    req.kreg = q[unsafe_offset=_I_KREG] if q[unsafe_offset=_I_KREG_GIVEN] != 0 else -1
    req.w0 = dw(f[unsafe_offset=_F_PARAM])
    req.seed = seed
    req.lent = _lent(q, 2, 0) | _lent(q, 1, 1) | _lent(q, 0, 3)
    req.out0 = _answer(a, _A_OUT0, n * k_classes * nl, LENT_OUT0, answers, req.lent)
    req.out1 = Int(q_words.unsafe_ptr())
    req.out2 = Int(k_words.unsafe_ptr())
    _run(a, req)
    _ = len(q_words)  # written through the request above
    _ = len(k_words)
    _field(0, "sets", MEMBER_U8, [n, k_classes, nl], answers, fields)


def _reg_coverage(a: WP, q: WP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("regression_coverage_score")
    _finite_all(a, q, who, ["y_true"])
    var n = _vec(a, q, 0, who, "y_true")
    _block(a, q, 1, True, who, "y_intervals")
    _same(n, q[unsafe_offset=_I_ROWS + 1], who, "y_true", "y_intervals")
    var nl = q[unsafe_offset=_I_THIRD]
    _capacity(q, _I_CAP0, nl)
    var req = ConfReq(CR_REG_COVERAGE)
    req.in0 = a[unsafe_offset=0]
    req.in1 = a[unsafe_offset=1]
    req.n = q[unsafe_offset=_I_ROWS + 1]
    req.nl = nl
    req.lent = _lent(q, 0, 0) | _lent(q, 1, 1)
    req.out0 = _answer(a, _A_OUT0, 8 * nl, LENT_OUT0, answers, req.lent)
    _run(a, req)
    _field(0, "coverage", MEMBER_F64, [nl], answers, fields)


def _reg_width(a: WP, q: WP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("regression_mean_width_score")
    _block(a, q, 0, True, who, "y_intervals")
    var nl = q[unsafe_offset=_I_THIRD]
    _capacity(q, _I_CAP0, nl)
    var req = ConfReq(CR_REG_WIDTH)
    req.in1 = a[unsafe_offset=0]
    req.n = q[unsafe_offset=_I_ROWS + 0]
    req.nl = nl
    req.lent = _lent(q, 0, 1)
    req.out0 = _answer(a, _A_OUT0, 8 * nl, LENT_OUT0, answers, req.lent)
    _run(a, req)
    _field(0, "width", MEMBER_F64, [nl], answers, fields)


def _class_coverage(a: WP, q: WP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("classification_coverage_score")
    _finite_all(a, q, who, ["y_true"])
    var n = _vec(a, q, 0, who, "y_true")
    _block(a, q, 1, False, who, "y_pred_set")
    _same(n, q[unsafe_offset=_I_ROWS + 1], who, "y_true", "y_pred_set")
    var k_classes = q[unsafe_offset=_I_COLS + 1]
    _codes(a, q, 0, n, k_classes, who, "y_true")
    var nl = q[unsafe_offset=_I_THIRD]
    _capacity(q, _I_CAP0, nl)
    var req = ConfReq(CR_CLASS_COVERAGE)
    req.in0 = a[unsafe_offset=0]
    req.in2 = a[unsafe_offset=1]
    req.n = q[unsafe_offset=_I_ROWS + 1]
    req.k = k_classes
    req.nl = nl
    req.lent = _lent(q, 0, 0) | _lent(q, 1, 2)
    req.out0 = _answer(a, _A_OUT0, 8 * nl, LENT_OUT0, answers, req.lent)
    _run(a, req)
    _field(0, "coverage", MEMBER_F64, [nl], answers, fields)


def _class_width(a: WP, q: WP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("classification_mean_width_score")
    _block(a, q, 0, False, who, "y_pred_set")
    var nl = q[unsafe_offset=_I_THIRD]
    _capacity(q, _I_CAP0, nl)
    var req = ConfReq(CR_CLASS_WIDTH)
    req.in2 = a[unsafe_offset=0]
    req.n = q[unsafe_offset=_I_ROWS + 0]
    req.k = q[unsafe_offset=_I_COLS + 0]
    req.nl = nl
    req.lent = _lent(q, 0, 2)
    req.out0 = _answer(a, _A_OUT0, 8 * nl, LENT_OUT0, answers, req.lent)
    _run(a, req)
    _field(0, "width", MEMBER_F64, [nl], answers, fields)


def _folds(a: WP, q: WP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    """conformal_folds: numbers in, the folds out, in the RESULT's own words, device words for a session on a device that keeps
    them (int _I_KEEP)."""
    var who = String("conformal_folds")
    # n_samples' range (1 .. 2**31 - 1) and both kinds: the reader, in the door's words
    var n = q[unsafe_offset=_I_N]
    var k = q[unsafe_offset=_I_SPLITS]
    if k == -1:
        k = n
    if k < 2 or k > n:
        raise Error("ValueError: " + who + ": n_splits must be -1 (leave-one-out) or between 2 and n_samples="
                    + String(n) + ", got " + String(k))
    var seed = _seed(q, who, SEED_NONE_SPLITTER) if k != n else UInt64(0)
    var req = ConfReq(CR_FOLDS)
    req.n = n
    req.k = k
    req.seed = seed
    if q[unsafe_offset=_I_KEEP] != 0:
        req.lent = LENT_OUT0
        req.out0 = answers.alloc(4 * n)
        _run(a, req)
        fields.append(answers.field(0, "folds", MEMBER_I32, [n]))
        return
    var words = List[UInt8](unsafe_uninit_length=max(4 * n, 8))
    req.out0 = Int(words.unsafe_ptr())
    _run(a, req)
    fields.append(result_shaped("folds", MEMBER_I32, [n], words^))


def _cross(a: WP, q: WP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("cross_conformal_interval")
    _finite_all(a, q, who, ["y_true", "y_pred_oof", "folds", "y_pred_folds"])
    var n = _vec(a, q, 0, who, "y_true")
    var n_oof = _vec(a, q, 1, who, "y_pred_oof")
    var n_folds_rows = _vec(a, q, 2, who, "folds")
    _mat(q, 3, who, "y_pred_folds")
    if n < 1:
        raise Error("ValueError: " + who + ": y_true must hold at least one row")
    _same(n_oof, n, who, "y_pred_oof", "y_true")
    _same(n_folds_rows, n, who, "folds", "y_true")
    var n_folds = q[unsafe_offset=_I_ROWS + 3]
    var held = Float64(0.0)
    var bad = _bad_code(a, q, 2, n, n_folds, held)
    if bad >= 0:
        raise Error("ValueError: " + who + ": folds must hold fold indices 0 .. " + String(n_folds - 1)
                    + " (the rows of y_pred_folds); row " + String(bad) + " holds " + String(held))
    var nl = _levels(a, q, who)
    var method = q[unsafe_offset=_I_OPT0]
    var n_test = q[unsafe_offset=_I_COLS + 3]
    var yhat = 0
    if method == METHOD_BASE:
        if a[unsafe_offset=4] == 0:
            raise Error("ValueError: " + who + ": method='base' needs y_pred (the prediction of a model fitted on"
                        + " every row)")
        var p = _vec(a, q, 4, who, "y_pred")
        _finite(a, q, 4, p, who, "y_pred")
        _same(p, n_test, who, "y_pred", "the columns of y_pred_folds")
        yhat = a[unsafe_offset=4]
    _capacity(q, _I_CAP0, n_test * 2 * nl)
    var req = ConfReq(CR_CROSS)
    req.in0 = a[unsafe_offset=0]
    req.in1 = a[unsafe_offset=1]
    req.in2 = a[unsafe_offset=2]
    req.in3 = a[unsafe_offset=3]
    req.in4 = yhat
    req.levels = a[unsafe_offset=_A_LEVELS]
    req.n = n
    req.k = n_folds
    req.m = n_test
    req.nl = nl
    req.kind = method
    req.clip = 0 if q[unsafe_offset=_I_INFINITE] != 0 else 1
    req.lent = _lent(q, 0, 0) | _lent(q, 1, 1) | _lent(q, 2, 2) | _lent(q, 3, 3) | (_lent(q, 4, 4) if yhat != 0 else 0)
    req.out0 = _answer(a, _A_OUT0, 8 * n_test * 2 * nl, LENT_OUT0, answers, req.lent)
    _run(a, req)
    _field(0, "intervals", MEMBER_F64, [n_test, 2, nl], answers, fields)


def _cqr(a: WP, q: WP, f: FP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("conformalized_quantile_interval")
    _finite_all(a, q, who, ["y_pred_low", "y_pred_high", "y_conformalize", "y_pred_low_conformalize",
                            "y_pred_high_conformalize"])
    var n = _vec(a, q, 0, who, "y_pred_low")
    var n_hi = _vec(a, q, 1, who, "y_pred_high")
    var m = _vec(a, q, 2, who, "y_conformalize")
    var m_lo = _vec(a, q, 3, who, "y_pred_low_conformalize")
    var m_hi = _vec(a, q, 4, who, "y_pred_high_conformalize")
    _same(n_hi, n, who, "y_pred_high", "y_pred_low")
    if m < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    _same(m_lo, m, who, "y_pred_low_conformalize", "y_conformalize")
    _same(m_hi, m, who, "y_pred_high_conformalize", "y_conformalize")
    var c = _level_one(f, who)
    _capacity(q, _I_CAP0, 2 * n)
    var req = ConfReq(CR_CQR)
    req.in0 = a[unsafe_offset=2]
    req.in1 = a[unsafe_offset=3]
    req.in2 = a[unsafe_offset=4]
    req.in3 = a[unsafe_offset=0]
    req.in4 = a[unsafe_offset=1]
    req.m = m
    req.n = n
    req.w0 = dw(c)
    req.flag = 1 if q[unsafe_offset=_I_OPT1] != 0 else 0
    req.clip = 0 if q[unsafe_offset=_I_INFINITE] != 0 else 1
    req.lent = _lent(q, 2, 0) | _lent(q, 3, 1) | _lent(q, 4, 2) | _lent(q, 0, 3) | _lent(q, 1, 4)
    req.out0 = _answer(a, _A_OUT0, 8 * 2 * n, LENT_OUT0, answers, req.lent)
    _run(a, req)
    _field(0, "intervals", MEMBER_F64, [n, 2, 1], answers, fields)


def _aci(a: WP, q: WP, f: FP, mut answers: LentAnswers, mut fields: List[ResultArray]) raises:
    var who = String("adaptive_conformal_interval")
    _finite_all(a, q, who, ["y_true", "y_pred"])
    var n = _vec(a, q, 0, who, "y_true")
    var n_hat = _vec(a, q, 1, who, "y_pred")
    _same(n_hat, n, who, "y_pred", "y_true")
    if n < 1:
        raise Error("ValueError: " + who + ": y_true must hold at least one step")
    var c = _level_one(f, who)
    # gamma (a finite number >= 0) and window (None or an int >= 1): the reader, in the door's words
    _capacity(q, _I_CAP0, 2 * n)
    _capacity(q, _I_CAP1, n)
    var req = ConfReq(CR_ACI)
    req.in0 = a[unsafe_offset=0]
    req.in1 = a[unsafe_offset=1]
    req.n = n
    req.w0 = dw(c)
    req.w1 = dw(f[unsafe_offset=_F_PARAM])
    req.kreg = q[unsafe_offset=_I_WINDOW]
    req.lent = _lent(q, 0, 0) | _lent(q, 1, 1)
    # (each output is the caller's dst, the call's buffer or this call's device words, by itself)
    var first = len(answers.made)
    req.out0 = _answer(a, _A_OUT0, 8 * 2 * n, LENT_OUT0, answers, req.lent)
    var second = len(answers.made)
    req.out1 = _answer(a, _A_OUT1, 8 * n, LENT_OUT1, answers, req.lent)
    # RUN (sequential in time by definition: one thread on either column, as the door's)
    _run(a, req)
    if second > first:
        _field(first, "y_pred_intervals", MEMBER_F64, [n, 2, 1], answers, fields)
    _field(second, "alpha", MEMBER_F64, [n], answers, fields)


def conformal_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                          ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != CONF_FN_ADDRESSES or np != CONF_FN_INTS or nf != CONF_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: conformal function entry: the request layout differs")
        if operation < 0 or operation >= CONF_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown conformal function " + String(operation))
        var a = WP(unsafe_from_address=aa)
        var q = WP(unsafe_from_address=pp)
        var f = FP(unsafe_from_address=ff)
        # lane w911: an array lent on the device: one test of the five dtype words together; an output of address 0 is then
        # this call's to answer there (`_answer`)
        var lent = on_device(q[unsafe_offset=_I_DTYPE] | q[unsafe_offset=_I_DTYPE + 1] | q[unsafe_offset=_I_DTYPE + 2] | q[unsafe_offset=_I_DTYPE + 3] | q[unsafe_offset=_I_DTYPE + 4])
        if not a[unsafe_offset=_A_RUN] or (not a[unsafe_offset=_A_OUT0] and not lent and operation != CONF_FN_FOLDS):
            raise Error("RuntimeError: conformal function entry: the request layout differs")
        var answers = LentAnswers(lent)
        var fields = List[ResultArray]()
        var wide = LentWide(aa, na, pp, np)
        if lent:  # (float32 and int32 arrays widened where they lie: core/lent_wide.mojo)
            for k in range(5):  # small-loop(the request's five arrays)
                wide.array(k, _I_DTYPE + k, q[unsafe_offset=_I_ROWS + k] * q[unsafe_offset=_I_COLS + k])
            a = WP(unsafe_from_address=wide.aa)
            q = WP(unsafe_from_address=wide.pp)
        if operation == CONF_FN_SPLIT_INTERVAL:
            _split_interval(a, q, answers, fields)
        elif operation == CONF_FN_SPLIT_SET:
            _split_set(a, q, f, answers, fields)
        elif operation == CONF_FN_REG_COVERAGE:
            _reg_coverage(a, q, answers, fields)
        elif operation == CONF_FN_REG_WIDTH:
            _reg_width(a, q, answers, fields)
        elif operation == CONF_FN_CLASS_COVERAGE:
            _class_coverage(a, q, answers, fields)
        elif operation == CONF_FN_CLASS_WIDTH:
            _class_width(a, q, answers, fields)
        elif operation == CONF_FN_FOLDS:
            _folds(a, q, answers, fields)
        elif operation == CONF_FN_CROSS:
            _cross(a, q, answers, fields)
        elif operation == CONF_FN_CQR:
            _cqr(a, q, f, answers, fields)
        else:
            _aci(a, q, f, answers, fields)
        wide.keep()  # its words are read by the run above
        var word = result_mint(_ENTRY_MINTED, fields^) if len(fields) > 0 else 0
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
