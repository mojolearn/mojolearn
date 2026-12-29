# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILES OF THE LINEAR AND SCALER MEMBERS (lane P3-S1 SAVE-LOAD; docs/plans/C_LIBRARY_PASS3_SPEC.md section
6): per format, SAVE (a fitted C state -> the ONE writer Python's save calls) and LOAD (the ONE reader Python's load
calls -> core/archive_member_common.mojo `ArchiveLoad`). Formats here:

  mojolearn-scaler-1     StandardScaler (core/native_archive_standard.mojo), MinMaxScaler (core/native_archive_minmax.mojo)
  mojolearn-linear-2     LinearRegression, Ridge (core/native_archive_write.mojo `archive_linear_members`; the reader
                         glm/native_archive_linear.mojo `native_linear_archive_plan`)
  mojolearn-cd-1         ElasticNet, Lasso
  mojolearn-logistic-1   LogisticRegression
  mojolearn-cholesky-1   Cholesky (core/native_archive_cholesky.mojo)

Each save reads the state's exported blocks in place and its NEW words; each load the reader's plan. Once per save or
load; nothing per row.
"""
from std.memory import bitcast
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_cd_plan, native_archive_logistic_plan, archive_f32, ARCHIVE_CD_COEF,
    ARCHIVE_CD_FEATURES,
    ARCHIVE_CD_FIT_INTERCEPT, ARCHIVE_CD_MAX_ITER, ARCHIVE_CD_N_ITER, ARCHIVE_CD_ALPHA, ARCHIVE_CD_RATIO, ARCHIVE_CD_TOL,
    ARCHIVE_CD_INTERCEPT, archive_exact, archive_has, archive_held, archive_i64, archive_f64, archive_where,
)
from core.native_archive_writer import (
    native_archive_cd_members, native_archive_logistic_members, archive_add_named, archive_i64_words,
    archive_f64_words,
)
from core.native_archive_fields import native_archive_field_index
from core.native_archive_write import NativeArchiveMember, archive_string, archive_linear_members, archive_owned
from preprocessing.native_archive_standard import (
    NativeStandardArchiveSaved, native_standard_archive_plan, native_standard_scalar_count,
    native_standard_archive_members,
)
from preprocessing.native_archive_minmax import (
    NativeMinMaxArchiveClass, native_minmax_archive_plan, native_minmax_archive_members,
)
from glm.linear_fit_types import linear_factor_rows  # audit w1107a
from glm.native_archive_linear import native_linear_archive_plan
from cholesky.native_archive_cholesky import (
    NativeCholeskyArchiveSaved, native_cholesky_archive_plan, native_cholesky_archive_error,
    native_cholesky_archive_members,
)
from core.member_abi import (
    MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_COEF, MEMBER_F32, MEMBER_F64,
    MEMBER_I64,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue
from core.member_schema_types import SCHEMA_VALUE_ARRAY  # lane w732: a Gram matrix given as precompute
from core.member_lent import lent_len, lent_f64_ptr  # its words read where they are
from core.member_schema_text import schema_repr_text
from preprocessing.scaler_core import SCALER_SEEN_INT, SCALER_SEEN_FLOAT, SCALER_SEEN_INT_ROW, SCALER_SEEN_FLOAT_ROW
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_word,
    archive_word_int, archive_is_fast, archive_f64_at, archive_fitted, archive_c_refusal, archive_c_ancestry,
    archive_saved_text, archive_block_of, archive_block_f64, archive_block_f32, archive_mode_of_plan,
    archive_value_int, archive_value_float, archive_value_bool, archive_value_none, archive_value_text,
    archive_classes_member,
    archive_load_classes, archive_schema_has, archive_saved_mode,
)


def _mode_text(plan: MemberPlan) -> String:
    return String("fast") if archive_is_fast(plan) else String("identical")


def _no_tables() -> List[List[String]]:
    return List[List[String]]()


def _mode_word(text: String) -> Int:
    return 0 if text == "fast" else 1


# ---- StandardScaler (`mojolearn-scaler-1`; bindings/scaler_lifecycle_native_door.mojo `scaler_archive_save`) ----
#
# The member (core/scaler_member.mojo, kind 0): NEW words [1] with_mean, [2] with_std, [5] the numeric mode; blocks
# SCALARS float64 [n_features_in_, seen kind (SCALER_SEEN_*), seen scalar], FAMILY float32 3 x d (mean_, var_,
# scale_), FAMILY + 1 float32 1 x d (per-feature seen weights / narrowed counts; 1 x 0 for a scalar kind),
# FAMILY + 2 int64 1 x d (exact per-feature counts of kind INT_ROW; 1 x 0 otherwise).

comptime _SCALER_STATS = MEMBER_BLOCK_FAMILY
comptime _SCALER_SEEN = MEMBER_BLOCK_FAMILY + 1
comptime _SCALER_COUNTS = MEMBER_BLOCK_FAMILY + 2


def _row(view: MemberMatrix, row: Int) -> MemberMatrix:
    """Row `row` of a host matrix view as a 1 x cols view (no copy)."""
    return view.rows_from(row, 1)


def archive_save_standard(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """StandardScaler.save's members from a fitted C state: mean (when with_mean or with_std, as Python publishes
    mean_), the seen count (an int in meta; a float as a one-value float32 member; a per-feature row as its int64
    counts or float32 weights), the mode text, scale and var (with_std)."""
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var stats = archive_block(plan, state, _SCALER_STATS, est)
    var d = Int(archive_f64_at(scalars, 0, est))
    var kind = Int(archive_f64_at(scalars, 1, est))
    var seen = archive_f64_at(scalars, 2, est)
    var with_mean = archive_word(record, 1) != 0.0
    var with_std = archive_word(record, 2) != 0.0
    var integer_count = Int64(Int(seen)) if kind == SCALER_SEEN_INT else Int64(-1)
    var admitted = List[NativeArchiveMember]()
    if with_mean or with_std:
        admitted.append(archive_view_member(String("mean"), _row(stats, 0), [d]))
    if kind == SCALER_SEEN_FLOAT:
        admitted.append(native_standard_scalar_count(seen))
    elif kind == SCALER_SEEN_INT_ROW:
        var counts = archive_block(plan, state, _SCALER_COUNTS, est)
        admitted.append(archive_view_member(String("n_samples_seen"), counts, [d]))
    elif kind == SCALER_SEEN_FLOAT_ROW:
        var weights = archive_block(plan, state, _SCALER_SEEN, est)
        admitted.append(archive_view_member(String("n_samples_seen"), weights, [d]))
    admitted.append(archive_string(String("numeric_mode"), _mode_text(plan)))
    if with_std:
        admitted.append(archive_view_member(String("scale"), _row(stats, 2), [d]))
        admitted.append(archive_view_member(String("var"), _row(stats, 1), [d]))
    var saved = NativeStandardArchiveSaved(d, integer_count, with_mean, with_std)
    var file = native_standard_archive_members(admitted^, est, saved)
    if not (with_mean or with_std) and (kind == SCALER_SEEN_INT or kind == SCALER_SEEN_FLOAT):
        # nothing in the file has a value a feature: `columns` |u1 (d,), one byte each, holds their count, so the load
        # never sizes its blocks from a number alone
        archive_add_named(file, archive_owned(String("columns"), String("|u1"), [d], 1,
                                              List[UInt8](length=d, fill=UInt8(0))))
    return file^


def archive_load_standard(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    """StandardScaler.load through C: the reader's checks, then with_mean / with_std and the blocks (a statistic
    the file does not hold is a zero row: mean_ without centering or scaling, var_ 0 and scale_ 1 without scaling,
    rows the transform of those settings does not read)."""
    var ancestry = List[String]()
    ancestry.append(archive_saved_text(members, String("estimator")))
    var plan = native_standard_archive_plan(members, ancestry, False, 0)
    var load = ArchiveLoad(ancestry[0].copy())
    load.mode = _mode_word(plan.mode)
    var d = plan.features
    # UNTRUSTED (lane AUDIT-P3-S1): n_features_in_ is a meta word, and the stats block below is 3 x d words allocated
    # here. The reader checks it against every per-feature member the file holds; a file with neither mean nor scale nor
    # per-feature counts holds `columns` (`archive_save_standard`), checked here: an untrusted number never sizes an
    # allocation the file does not back with bytes
    var backed = False
    for r in range(len(plan.statistics)):  # small-loop(the three statistic rows)
        backed = backed or plan.statistics[r] >= 0
    backed = backed or (plan.integer_count < 0 and not plan.scalar_count)
    if not backed:
        var columns = native_archive_field_index(members, "columns")
        if columns < 0 or members[columns].layout.kind != 0 or members[columns].layout.count != d:
            raise Error("ValueError: mojolearn: the model bytes say n_features_in_=" + String(d) + " and hold no "
                + "member of a value a feature that says so")
    load.put(String("with_mean"), archive_value_bool(plan.with_mean))
    load.put(String("with_std"), archive_value_bool(plan.with_std))
    var kind = SCALER_SEEN_INT
    var scalar = Float64(Int(plan.integer_count))
    if plan.integer_count < 0:
        ref counts = members[plan.counts]
        if plan.scalar_count:
            kind = SCALER_SEEN_FLOAT
            scalar = plan.weight_sum
        elif counts.layout.dtype == "<i8":
            kind = SCALER_SEEN_INT_ROW
            scalar = 0.0
        else:
            kind = SCALER_SEEN_FLOAT_ROW
            scalar = 0.0
    var scalars: List[Float64] = [Float64(d), Float64(kind), scalar]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    # the stats block: mean_, var_, scale_ rows as saved (an absent row: 0 for mean / var, 1 for scale)
    var words = List[Float64](length=3 * d, fill=0.0)
    for r in range(3):  # small-loop(the three statistic rows)
        var index = plan.statistics[r] if r < len(plan.statistics) else -1
        # the reader's statistic order is mean, var, scale (core/native_archive_standard.mojo)
        for j in range(d):  # small-loop(one saved statistic, once per load)
            if index >= 0:
                words[r * d + j] = _f32_at(members[index], j)
            elif r == 2:
                words[r * d + j] = 1.0
    load.block(archive_block_f32(_SCALER_STATS, words, 3, d))
    if kind == SCALER_SEEN_INT_ROW:
        load.block(archive_block_of(_SCALER_COUNTS, members[plan.counts], 1, d))
    elif kind == SCALER_SEEN_FLOAT_ROW:
        load.block(archive_block_of(_SCALER_SEEN, members[plan.counts], 1, d))
    load.fitted_shape(d, d, 0)
    return load^


def _f32_at(member: NativeArchiveDecoded, index: Int) raises -> Float64:
    """Element `index` of a `<f4` member, widened exactly."""
    return archive_f32(member, index)


# ---- MinMaxScaler (`mojolearn-scaler-1`; bindings/minmax_archive_native_unpack.mojo) ----
#
# The member (kind 1): NEW words [1] clip, [3] / [4] feature_range (their float32 values, as feature_range_ holds
# them), [5] mode; blocks SCALARS float64 [n_features_in_, n_samples_seen_], FAMILY float32 5 x d (data_min_,
# data_max_, data_range_, scale_, min_).

def archive_save_minmax(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var stats = archive_block(plan, state, _SCALER_STATS, est)
    var d = Int(archive_f64_at(scalars, 0, est))
    var samples = Int64(Int(archive_f64_at(scalars, 1, est)))
    var statistics = List[NativeArchiveMember]()
    var names: List[String] = ["data_min", "data_max", "data_range", "scale", "min"]
    for r in range(5):  # small-loop(the five statistic rows)
        statistics.append(archive_view_member(names[r], _row(stats, r), [d]))
    var mode = archive_string(String("numeric_mode"), _mode_text(plan))
    return native_minmax_archive_members(statistics^, mode^, est, d, samples, archive_word(record, 1) != 0.0,
                                         archive_word(record, 3), archive_word(record, 4))


def archive_load_minmax(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var cls = NativeMinMaxArchiveClass()
    cls.names.append(archive_saved_text(members, String("estimator")))
    var plan = native_minmax_archive_plan(members, cls, False, 0)
    var load = ArchiveLoad(cls.names[0].copy())
    load.mode = _mode_word(plan.mode)
    var d = plan.features
    var bounds: List[Float64] = [plan.lower, plan.upper]
    load.put(String("feature_range"), SchemaValue(bounds^))
    load.put(String("clip"), archive_value_bool(plan.clip))
    var scalars: List[Float64] = [Float64(d), Float64(Int(plan.samples))]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    var words = List[Float64](length=5 * d, fill=0.0)
    for r in range(5):  # small-loop(the five statistic rows)
        for j in range(d):  # small-loop(one saved statistic, once per load)
            words[r * d + j] = _f32_at(members[plan.statistics[r]], j)
    load.block(archive_block_f32(_SCALER_STATS, words, 5, d))
    load.fitted_shape(d, d, 0)
    return load^


# ---- LinearRegression / Ridge (`mojolearn-linear-2`; bindings/classical_archive_door.mojo, the linear save) ----
#
# The member (glm/linear_member.mojo): NEW words [0] kind, [1] fit_intercept, [2] alpha; blocks COEF float32
# targets x features, SCALARS float64 [each target's intercept, y mean], FAMILY float32 1 x features (column means),
# FAMILY + 1 float64 [1], a Ridge's solver_ code, and FAMILY + 4 float64 1 x targets, an 'lsqr' fit's n_iter_.
#
# A Ridge whose solver settings are not the class's defaults, or that was fitted by another solver than the eigen solve
# (lanes w708a, w768a), carries two members more, so a loaded model answers the saved one's and fits again with them:
# `options` <i8 (5,) [positive, solver's code (`_ridge_solver_names`), max_iter given (0 None), max_iter, solver_'s code
# (0 'eig')] and `tol` <f8 (1,); an 'lsqr' fit a third, `n_iter` <f8 (targets,). A file without them loads with the
# class's defaults. A LinearRegression(positive=True) carries `positive` <i8 (1,) (lane w849). Every other
# LinearRegression (audit w1107a) carries what rank_ and singular_ are read from, as the state holds it: `spectrum` <f8
# (k,) [form, side, tol, then singular_ and rank_ once they were read], and until they were, `factor` <f4 (rows, side)
# (glm/linear_fit_types.mojo `LinearFactor`, `linear_factor_rows`); nothing is computed for a save. One whose tol is not the default carries `tol` <f8 (1,). A
# file without them loads as before; its rank_ and singular_ are an AttributeError.
comptime _LINEAR_SPECTRUM = MEMBER_BLOCK_FAMILY + 5  # glm/linear_member.mojo LINEAR_MEMBER_BLOCK_SPECTRUM
comptime _LINEAR_FACTOR = MEMBER_BLOCK_FAMILY + 8  # glm/linear_member.mojo LINEAR_MEMBER_BLOCK_FACTOR
comptime _LINEAR_TOL = 1e-6  # the class's default (core/schema/linear.json)
comptime _RIDGE_SOLVER = MEMBER_BLOCK_FAMILY + 1  # glm/linear_member.mojo LINEAR_MEMBER_BLOCK_SOLVER
comptime _RIDGE_N_ITER = MEMBER_BLOCK_FAMILY + 4  # glm/linear_member.mojo LINEAR_MEMBER_BLOCK_N_ITER
comptime _RIDGE_OPTIONS = 5
comptime _RIDGE_TOL = 1e-4  # the class's default (core/schema/linear.json)


def _ridge_solver_names() -> List[String]:
    """Ridge's solver words by their code (glm/ridge_named_run.mojo RIDGE_SOLVER_*). Once per save or load."""
    var names: List[String] = ["auto", "lbfgs", "svd", "cholesky", "lsqr", "sparse_cg"]
    return names^


def _ridge_put_options(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], targets: Int) raises:
    """The `options` and `tol` members put back as the named settings and the solver_ block, and `n_iter` as n_iter_;
    nothing for a file without them. Once per load."""
    if not archive_has(members, "options"):
        return
    var at = archive_held(members, "options", "<i8", _RIDGE_OPTIONS)
    var names = _ridge_solver_names()
    for k in range(_RIDGE_OPTIONS):  # small-loop(the five words)
        var word = archive_i64(members[at], k)
        var most = len(names) - 1 if k == 1 or k == 4 else 1
        if word < 0 or (word > most and k != 3) or (k == 3 and word < 1 and archive_i64(members[at], 2) == 1):
            raise Error("ValueError: mojolearn: the model file's options word " + String(k) + " is " + String(word)
                        + ", which no saved Ridge writes")
    load.put(String("positive"), archive_value_bool(archive_i64(members[at], 0) == 1))
    load.put(String("solver"), archive_value_text(names[archive_i64(members[at], 1)].copy()))
    if archive_i64(members[at], 2) == 1:
        load.put(String("max_iter"), archive_value_int(archive_i64(members[at], 3)))
    else:
        load.put(String("max_iter"), archive_value_none())
    load.put(String("tol"), archive_value_float(archive_f64(members[archive_held(members, "tol", "<f8", 1)], 0)))
    var fitted = archive_i64(members[at], 4)
    if fitted != 0:
        var code: List[Float64] = [Float64(fitted)]
        load.block(archive_block_f64(_RIDGE_SOLVER, code))
    if archive_has(members, "n_iter"):
        var steps = List[Float64]()
        var n_iter = archive_held(members, "n_iter", "<f8", targets)
        for t in range(targets):  # small-loop(the targets' iterations)
            steps.append(archive_f64(members[n_iter], t))
        load.block(archive_block_f64(_RIDGE_N_ITER, steps))


def archive_save_linear(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var ridge = est == "Ridge"
    var coef = archive_block(plan, state, MEMBER_BLOCK_COEF, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var targets = coef.rows if coef.rows > 0 else 1
    var features = coef.cols
    var intercepts = List[Float64]()
    for t in range(targets):  # small-loop(the targets' intercepts)
        intercepts.append(archive_f64_at(scalars, t, est))
    var shape: List[Int] = [features]
    if targets > 1:
        shape = [targets, features]
    var member = archive_view_member(String("coef"), coef, shape^)
    var file = archive_linear_members(member^, est, _mode_text(plan), features, intercepts,
                                      archive_word(record, 1) != 0.0, ridge, archive_word(record, 2) if ridge else 0.0)
    if ridge:
        var positive = _cd_flag(record, String("positive"))
        var word = archive_named_value(record, String("solver")).text.copy()
        var names = _ridge_solver_names()
        var solver = 0
        for k in range(len(names)):  # small-loop(the solver words: 6)
            if names[k] == word:
                solver = k
        var max_iter = archive_named_value(record, String("max_iter"))
        var given = 1 if max_iter.kind != SCHEMA_VALUE_NONE else 0
        var tol = archive_named_value(record, String("tol")).number
        var fitted = Int(archive_f64_at(archive_block(plan, state, _RIDGE_SOLVER, est), 0, est))
        if positive + solver + given + fitted > 0 or tol != _RIDGE_TOL:
            var steps = 0
            if given == 1:
                steps = Int(max_iter.integer) if max_iter.kind == SCHEMA_VALUE_INT else Int(max_iter.number)
            var words: List[Int] = [positive, solver, given, steps, fitted]
            var tolerance: List[Float64] = [tol]
            archive_add_named(file, archive_i64_words("options", words))
            archive_add_named(file, archive_f64_words("tol", tolerance))
            var iterations = archive_block(plan, state, _RIDGE_N_ITER, est)
            if iterations.rows * iterations.cols > 0:
                var n_iter = List[Float64]()
                for t in range(iterations.cols):  # small-loop(the targets' iterations)
                    n_iter.append(archive_f64_at(iterations, t, est))
                archive_add_named(file, archive_f64_words("n_iter", n_iter))
    elif _cd_flag(record, String("positive")) == 1:
        archive_add_named(file, archive_i64_words("positive", List[Int](length=1, fill=1)))
    if not ridge:
        var tol = archive_named_value(record, String("tol"))
        if (tol.kind == SCHEMA_VALUE_INT and Float64(tol.integer) != _LINEAR_TOL) or (
                tol.kind != SCHEMA_VALUE_INT and tol.kind != SCHEMA_VALUE_NONE and tol.number != _LINEAR_TOL):
            var cut: List[Float64] = [Float64(tol.integer) if tol.kind == SCHEMA_VALUE_INT else tol.number]
            archive_add_named(file, archive_f64_words("tol", cut))
        var held = archive_block(plan, state, _LINEAR_SPECTRUM, est)
        if held.rows * held.cols > 0:
            var spectrum = List[Float64]()
            for k in range(held.rows * held.cols):  # small-loop(at most min(n, d) singular values, once per save)
                spectrum.append(archive_f64_at(held, k, est))
            archive_add_named(file, archive_f64_words("spectrum", spectrum))
            var factor = archive_block(plan, state, _LINEAR_FACTOR, est)
            if factor.rows > 0:
                var extents: List[Int] = [factor.rows, factor.cols]
                archive_add_named(file, archive_view_member(String("factor"), factor, extents^))
    return file^


def archive_load_linear(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var saved = archive_saved_text(members, String("estimator"))
    var ancestry = List[String]()
    ancestry.append(saved.copy())
    var ridge = saved == "Ridge"
    var plan = native_linear_archive_plan(members, ancestry, ridge, False, 0)
    var load = ArchiveLoad(saved^)
    load.mode = _mode_word(plan.mode)
    load.put(String("fit_intercept"), archive_value_bool(plan.fit_intercept))
    if ridge:
        load.put(String("alpha"), archive_value_float(plan.alpha))
    load.block(archive_block_of(MEMBER_BLOCK_COEF, members[plan.coefficients], plan.targets, plan.features))
    var scalars = plan.intercepts.copy()
    scalars.append(0.0)  # the y mean: not in the file (prediction reads the intercepts)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    if ridge:
        _ridge_put_options(load, members, plan.targets)
    elif archive_has(members, "positive"):
        load.put(String("positive"), archive_value_bool(
            archive_i64(members[archive_held(members, "positive", "<i8", 1)], 0) == 1))
    if not ridge and archive_has(members, "tol"):
        load.put(String("tol"), archive_value_float(archive_f64(members[archive_held(members, "tol", "<f8", 1)], 0)))
    if not ridge and archive_has(members, "spectrum"):
        # (the member's import refuses words that do not agree with one another: glm/linear_member.mojo `_spectrum_admit`)
        var at = archive_exact(members, "spectrum", "<f8")
        var count = members[at].layout.count
        if count < 3 or count > plan.features + 4:
            raise Error(archive_where() + " spectrum holds " + String(count) + " fields, three words and then a rank "
                        + "after at most " + String(plan.features) + " singular values are needed")
        var spectrum = List[Float64]()
        for k in range(count):  # small-loop(the saved words)
            spectrum.append(archive_f64(members[at], k))
        load.block(archive_block_f64(_LINEAR_SPECTRUM, spectrum))
        if archive_has(members, "factor"):
            var side = Int(spectrum[1]) if spectrum[1] >= 1.0 and spectrum[1] <= Float64(plan.features + 1) else 0
            var form = Int(spectrum[0]) if spectrum[0] >= 0.0 and spectrum[0] <= 3.0 else 0
            var rows = linear_factor_rows(form, side)
            load.block(archive_block_of(_LINEAR_FACTOR, members[archive_held(members, "factor", "<f4", rows * side)],
                                        rows, side))
    load.fitted_shape(plan.features, plan.targets, 0)
    return load^


# ---- ElasticNet / Lasso (`mojolearn-cd-1`; bindings/archive_schema_native_door.mojo `_typed_save_cd`) ----
#
# The member (core/cd_member.mojo): NEW words [1] fit_intercept, [2] max_iter, [3] alpha, [4] l1_ratio, [5] tol;
# blocks COEF float32 1 x features, SCALARS float64 [intercept, n_iter].
#
# `options` <i8 (6,) (lane w705), the settings the format's own members do not hold, so a loaded model's get_params()
# and its next fit are the saved one's: [selection (0 'cyclic', 1 'random'), positive, precompute (0 False, 1 True, 2
# 'auto', 3 the matrix of `precompute_gram`), warm_start, random_state given (0 None), random_state]. Optional on read: a
# file without it loads with the class's defaults, as before.
#
# `precompute_gram` <f8 (features * features,) (lane w732), the Gram matrix a fit was given as precompute, as given; only
# in the file of such a fit.
comptime _CD_OPTIONS = 6
comptime _CD_GRAM_NAME: StaticString = "precompute_gram"


def _cd_gram_member(record: MemberSchemaRecord) raises -> NativeArchiveMember:
    """The `precompute_gram` member: the given matrix's float64 words, copied once per save."""
    var value = archive_named_value(record, String("precompute"))
    var count = lent_len(value)
    var src = lent_f64_ptr(value)
    var words = List[Float64](capacity=count)
    for k in range(count):  # small-loop(at most 256 x 256 words, once per save)
        words.append(src[unsafe_offset=k])
    _ = value.kind  # its words were read through `src` above: alive past the copy (AGENTS.md part 6)
    return archive_f64_words(String(_CD_GRAM_NAME), words)


def _cd_gram_value(members: List[NativeArchiveDecoded], features: Int) raises -> SchemaValue:
    """The saved matrix as the precompute value: features x features float64 words. Once per load."""
    var at = archive_held(members, String(_CD_GRAM_NAME), "<f8", features * features)
    var words = List[Float64](capacity=features * features)
    for k in range(features * features):  # small-loop(at most 256 x 256 words, once per load)
        words.append(archive_f64(members[at], k))
    return SchemaValue(SCHEMA_VALUE_ARRAY, words^, features, List[String]())


def _cd_flag(record: MemberSchemaRecord, name: String) raises -> Int:
    """Truthy setting `name` as 0 / 1."""
    var value = archive_named_value(record, name)
    return 1 if (value.integer != 0 or value.number != 0.0) else 0


def _cd_options(record: MemberSchemaRecord) raises -> List[Int]:
    """The `options` member's words of a state (above); once per save."""
    var seed = archive_named_value(record, String("random_state"))
    var precompute = archive_named_value(record, String("precompute"))
    var random = archive_named_value(record, String("selection")).text == "random"
    var gram = 2
    if precompute.kind == SCHEMA_VALUE_ARRAY:
        gram = 3
    elif precompute.kind != SCHEMA_VALUE_TEXT:
        gram = _cd_flag(record, String("precompute"))
    var given = seed.kind != SCHEMA_VALUE_NONE
    var word = 0
    if given:
        word = Int(seed.integer) if seed.kind == SCHEMA_VALUE_INT else Int(seed.number)
    var words: List[Int] = [1 if random else 0, _cd_flag(record, String("positive")), gram,
                            _cd_flag(record, String("warm_start")), 1 if given else 0, word]
    return words^


def _cd_put_options(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], features: Int) raises:
    """The `options` member put back as the named settings; nothing for a file without it. Once per load."""
    if not archive_has(members, "options"):
        return
    var at = archive_held(members, "options", "<i8", _CD_OPTIONS)
    var chosen = archive_i64(members[at], 0)
    var precompute = archive_i64(members[at], 2)
    if chosen < 0 or chosen > 1 or precompute < 0 or precompute > 3:
        raise Error(archive_where() + " options holds a selection or precompute word outside its range")
    var selection = String("random") if chosen == 1 else String("cyclic")
    load.put(String("selection"), archive_value_text(selection))
    load.put(String("positive"), archive_value_bool(archive_i64(members[at], 1) != 0))
    if precompute == 2:
        load.put(String("precompute"), archive_value_text(String("auto")))
    elif precompute == 3:
        load.put(String("precompute"), _cd_gram_value(members, features))
    else:
        load.put(String("precompute"), archive_value_bool(precompute == 1))
    load.put(String("warm_start"), archive_value_bool(archive_i64(members[at], 3) != 0))
    if archive_i64(members[at], 4) != 0:
        load.put(String("random_state"), archive_value_int(archive_i64(members[at], 5)))
    else:
        load.put(String("random_state"), archive_value_none())


def archive_save_cd(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    var est = record.name.copy()
    archive_fitted(plan, state, String("RuntimeError: " + est + " is not fitted yet"))
    var coef = archive_block(plan, state, MEMBER_BLOCK_COEF, est)
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_view_member(String("coef"), coef, [coef.cols]))
    var file = native_archive_cd_members(admitted^, est, archive_is_fast(plan), archive_f64_at(scalars, 0, est),
                                         archive_word(record, 3), archive_word(record, 4), archive_word(record, 5),
                                         coef.cols, archive_word(record, 1) != 0.0, archive_word_int(record, 2),
                                         Int(archive_f64_at(scalars, 1, est)))
    var options = _cd_options(record)
    var given = options[2] == 3
    archive_add_named(file, archive_i64_words("options", options))
    if given:
        archive_add_named(file, _cd_gram_member(record))
    return file^


def archive_load_cd(members: List[NativeArchiveDecoded], index: Int) raises -> ArchiveLoad:
    var saved = archive_saved_text(members, String("estimator"))
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_cd_plan(members, False, 0, saved == "Lasso", archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(saved^)
    load.mode = archive_mode_of_plan(plan.flags)
    var nf = plan.ints[ARCHIVE_CD_FEATURES]
    load.put(String("alpha"), archive_value_float(plan.reals[ARCHIVE_CD_ALPHA]))
    if archive_schema_has(index, String("l1_ratio")):
        load.put(String("l1_ratio"), archive_value_float(plan.reals[ARCHIVE_CD_RATIO]))
    load.put(String("fit_intercept"), archive_value_bool(plan.ints[ARCHIVE_CD_FIT_INTERCEPT] != 0))
    load.put(String("max_iter"), archive_value_int(plan.ints[ARCHIVE_CD_MAX_ITER]))
    load.put(String("tol"), archive_value_float(plan.reals[ARCHIVE_CD_TOL]))
    _cd_put_options(load, members, nf)
    load.block(archive_block_of(MEMBER_BLOCK_COEF, members[plan.blocks[ARCHIVE_CD_COEF]], 1, nf))
    var scalars: List[Float64] = [plan.reals[ARCHIVE_CD_INTERCEPT], Float64(plan.ints[ARCHIVE_CD_N_ITER])]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.fitted_shape(nf, 1, 0)
    return load^


# ---- LogisticRegression (`mojolearn-logistic-1`; bindings/mojolearn/linear_model.py) ----
#
# The member (glm/logistic_member.mojo): NEW word [1] fit_intercept; blocks SCALARS float64 [n_iter, objective,
# retcode, features, classes], FAMILY float32 1 x ((features + intercept) * targets) (`_w`).

def archive_save_logistic(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: this estimator is not fitted yet"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var w = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_classes_member(plan, record, state, String("classes")))
    admitted.append(archive_view_member(String("w"), w, [w.rows * w.cols]))
    var meta: List[Int] = [Int(archive_f64_at(scalars, 3, est)), 1 if archive_word(record, 1) != 0.0 else 0]
    return native_archive_logistic_members(admitted^, est, archive_is_fast(plan), meta)


def archive_load_logistic(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_logistic_plan(members, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, _no_tables()))
    var load = ArchiveLoad(archive_saved_text(members, String("estimator")))
    load.mode = archive_mode_of_plan(plan.flags)
    var nf = plan.ints[0]
    var count = plan.ints[2]
    load.put(String("fit_intercept"), archive_value_bool(plan.ints[1] != 0))
    # n_iter, objective and retcode are not in the file (LogisticRegression.load sets none of them: "It has no
    # ``n_iter_``, ``objective_`` or ``retcode_``", bindings/mojolearn/linear_model.py:976-978,
    # bindings/host_archive_native_door.mojo:616-656): the import's words are placeholders, the attributes refused
    var scalars: List[Float64] = [0.0, 0.0, 0.0, Float64(nf), Float64(count)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.not_held(String("n_iter_"))
    load.not_held(String("objective_"))
    load.not_held(String("retcode_"))
    ref w = members[plan.blocks[1]]
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, w, 1, w.layout.count))
    load.classes = count
    archive_load_classes(load, members[plan.blocks[0]])
    load.fitted_shape(nf, 1, count)
    return load^


# ---- Cholesky (`mojolearn-cholesky-1`; bindings/archive_schema_native_door.mojo `_cholesky_archive_save`) ----
#
# The member (cholesky/cholesky_member.mojo): NEW words [1] 1 when jitter is given (0: None), [3] the jitter; blocks
# SCALARS float64 [n, info_, nb_, logdet, jitter_], FAMILY float32 n x n (L_).

def archive_save_cholesky(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: mojolearn Cholesky: call fit before save"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var factor = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var saved = NativeCholeskyArchiveSaved()
    saved.mode = _mode_text(plan)
    saved.n = Int(archive_f64_at(scalars, 0, est))
    saved.info = Int(archive_f64_at(scalars, 1, est))
    saved.nb = Int(archive_f64_at(scalars, 2, est))
    saved.logdet = archive_f64_at(scalars, 3, est)
    saved.jitter = archive_f64_at(scalars, 4, est)
    var jitter = archive_named_value(record, String("jitter"))
    saved.jitter_parameter = -1.0 if jitter.kind == SCHEMA_VALUE_NONE else jitter.number
    var member = archive_view_member(String("L"), factor, [factor.rows, factor.cols])
    return native_cholesky_archive_members(member^, saved)


def archive_load_cholesky(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var saved = archive_saved_text(members, String("estimator"))
    if saved != "Cholesky":
        raise Error("mojolearn: the model bytes were saved by " + saved + ", which mojolearn-cholesky-1 does not hold")
    var plan = native_cholesky_archive_plan(members, False, 0)
    if plan.failure != 0:
        var quoted = String("")
        if plan.failure == 1:
            quoted = schema_repr_text(archive_saved_text(members, String("numeric_mode")))
        raise Error(native_cholesky_archive_error(plan, String("mojolearn: the model bytes"), quoted))
    var load = ArchiveLoad(saved^)
    load.mode = _mode_word(plan.mode)
    load.put(String("jitter"), archive_value_none() if plan.default_jitter else archive_value_float(plan.jitter_parameter))
    var scalars: List[Float64] = [Float64(plan.n), Float64(plan.info), Float64(plan.nb), plan.logdet, plan.jitter]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.factor], plan.n, plan.n))
    return load^
