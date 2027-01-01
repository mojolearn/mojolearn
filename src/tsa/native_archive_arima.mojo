# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARIMA MODEL FILE READER (lane w1075, 2026-12-28): core/native_archive_reader.mojo `native_archive_arima_plan`,
moved here unchanged so that the shared archive reader, a closed service, imports no estimator's words (what a trend
is: core/arima_trend_word.mojo), as neighbors/native_archive_knn.mojo is for the k-neighbors. Its caller is
tsa/archive_member_forecast.mojo. Family code. Once per load."""
from core.arima_trend_word import (
    ARIMA_KEEPS_DIFFERENCES, ARIMA_SEARCH_BITS, ARIMA_TREND_BITS, ARIMA_WORD_END, arima_keeps_differences,
    arima_trend_check, arima_trend_count, arima_trend_intercept, arima_trend_refuse_eliminated, arima_trend_shift, arima_trend_shifted,
)
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    ArchiveClass, NativeArchivePlan, archive_add, archive_ancestry, archive_dims, archive_has, archive_held,
    archive_lower, archive_mode, archive_repr_text, archive_shape_text, archive_text_points, archive_where,
    _archive_series, _archive_words_i64,
)
from core.native_archive_unicode import archive_text_equal


# ---- ARIMA load (`mojolearn-arima-1` / `-2`) ----
# blocks: y, params, x, x0, fx, n_iter, retcode, llf, aic, bic, exog (-1 for format 1);
# ints: meta as saved, then expected k, complexity; flags: mode | ARCHIVE_ARIMA_TREND_NONE | method code << 4.
comptime ARCHIVE_ARIMA_TREND_NONE = 8


def _arima_order(values: List[Int], label: String) raises:
    """ARIMA `_as_order`'s refusal of a negative saved order entry."""
    for value in values:  # small-loop(order): one order tuple's fixed entries
        if value < 0:
            raise Error("ValueError: mojolearn ARIMA: " + label + " entries must be non-negative integers, got "
                        + archive_shape_text(values))


def native_archive_arima_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int, exog: Bool,
                              ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """ARIMA.load (the old `host_archive_arima`, in its order): the meta size and
    format checks, the constructor's validation, the trend's intercept, the
    saving class, the saved mode, then each array's shape."""
    var plan = NativeArchivePlan()
    var meta = archive_held(members, "meta", "<i8", 13 if exog else 12)
    var words = _archive_words_i64(members[meta])
    var p = words[0]
    var d = words[1]
    var q = words[2]
    var sp = words[3]
    var sd = words[4]
    var sq = words[5]
    var k = words[7]
    var batch = words[8]
    var n = words[9]
    var nx = words[12] if exog else 0
    if exog and nx < 1:
        raise Error(archive_where() + " is 'mojolearn-arima-2' with n_exog=" + String(nx))
    if batch < 1 or n < 1:
        # (an array of no series has no bytes, whatever its width says: the orders below would be the file's word alone)
        raise Error(archive_where() + " records " + String(batch) + " series of " + String(n) + " observations")
    if not exog and archive_has(members, "exog"):
        raise Error(archive_where() + " is 'mojolearn-arima-1' and holds an exog member")
    var trend = archive_text_points(members, "trend", numpy, print_mode)
    var method = archive_text_points(members, "method", numpy, print_mode)
    var none = archive_text_equal(trend, "none")
    var order = List[Int](capacity=3)
    order.append(p)
    order.append(d)
    order.append(q)
    var seasonal = List[Int](capacity=4)
    seasonal.append(sp)
    seasonal.append(sd)
    seasonal.append(sq)
    seasonal.append(words[6])
    _arima_order(order, "order")
    _arima_order(seasonal, "seasonal_order")
    # the trend's word (core/arima_trend_word.mojo): a list was saved as "polynomial", its entries the word's bits
    var expected_k = 0 if d + sd else 1
    if not none:
        var lower = archive_lower(trend)
        if lower == "n" or lower == "c":
            expected_k = 1 if lower == "c" else 0
        elif lower == "t":
            expected_k = 2
        elif lower == "ct":
            expected_k = 3
        elif lower == "ctt":
            expected_k = 7
        elif lower == "polynomial":
            expected_k = k & ARIMA_TREND_BITS
        else:
            raise Error("ValueError: mojolearn ARIMA: the saved trend " + archive_repr_text("trend")
                        + " is not one of None, 'n', 'c', 't', 'ct', 'ctt' or a polynomial")
    arima_trend_check(expected_k, d, sd)
    arima_trend_refuse_eliminated(expected_k, d, sd)
    if arima_keeps_differences(k):
        expected_k |= ARIMA_KEEPS_DIFFERENCES  # simple_differencing=False, a bit of the same word
    if k > 0:
        expected_k |= k & ARIMA_SEARCH_BITS  # enforce_stationarity, enforce_invertibility, concentrate_scale, as saved
    if k > 0 and k < ARIMA_WORD_END and arima_trend_count(expected_k) > 0:
        expected_k |= arima_trend_shifted(arima_trend_shift(k) + 1)  # trend_offset (lane w1289c), of a power of time alone
    var method_lower = archive_lower(method)
    var method_code = 1 if method_lower == "ml" else (2 if method_lower == "css" else (3 if method_lower == "css-ml" else 0))
    if method_code == 0:
        raise Error("ValueError: mojolearn ARIMA: unknown method " + archive_repr_text("method")
                    + "; it is one of ['css', 'css-ml', 'ml']")
    if k != expected_k:
        raise Error(archive_where() + " records k=" + String(k) + ", its trend " + archive_repr_text("trend")
                    + " resolves to " + String(expected_k))
    archive_ancestry(members, ancestry, numpy, print_mode)
    var mode = archive_mode(members, numpy, print_mode)
    # Every term is nonnegative here (the order checks above, nx >= 1): an overflowing sum is -1, which no
    # saved dimension equals (it wrapped before, and could match a small file's params with huge orders).
    var complexity = archive_add(archive_add(archive_add(archive_add(archive_add(archive_add(p, q), sp), sq),
                                                         arima_trend_intercept(expected_k)
                                                         + arima_trend_count(expected_k)), 1), nx)
    var y = _archive_series(members, "y", "<f4", archive_dims(batch, n))
    var params = _archive_series(members, "params", "<f4", archive_dims(batch, complexity))
    var x = _archive_series(members, "x", "<f4", archive_dims(batch, complexity))
    var x0 = _archive_series(members, "x0", "<f4", archive_dims(batch, complexity))
    var fx = _archive_series(members, "fx", "<f4", archive_dims(batch))
    var n_iter = _archive_series(members, "n_iter", "<i4", archive_dims(batch))
    var retcode = _archive_series(members, "retcode", "<i4", archive_dims(batch))
    var llf = _archive_series(members, "llf", "<f8", archive_dims(batch))
    var aic = _archive_series(members, "aic", "<f8", archive_dims(batch))
    var bic = _archive_series(members, "bic", "<f8", archive_dims(batch))
    var exog_block = -1
    if exog:
        exog_block = _archive_series(members, "exog", "<f4", archive_dims(batch, n, nx))
    plan.blocks = [y, params, x, x0, fx, n_iter, retcode, llf, aic, bic, exog_block]
    words.append(expected_k)
    words.append(complexity)
    plan.ints = words^
    plan.flags = mode | (ARCHIVE_ARIMA_TREND_NONE if none else 0) | (method_code << 4)
    return plan^
