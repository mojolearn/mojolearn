# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILE OF THE ARIMA MEMBER (lane lack-a2, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md section 6; the owed
work core/archive_member_entry.mojo named for lane M-FCST): `mojolearn-arima-1` (no regressors) and `mojolearn-arima-2`
(with them), the file ARIMA.save writes (bindings/archive_schema_native_door.mojo `_typed_save_arima`, the writer
core/native_archive_writer.mojo `native_archive_arima_members`) and ARIMA.load reads (the reader
tsa/native_archive_arima.mojo `native_archive_arima_plan`). One format, one reader, one writer.

The member (tsa/forecast_member.mojo): NEW words [1 .. 7] order and seasonal order, [8] k, [9] method code, [10]
maxiter; blocks SCALARS float64 [kind, series, observations, n_exog, N], FAMILY `_y` float32 series x observations,
+1 `_exog` float32 (series * observations) x n_exog, +2 params_ float32 series x N, +3 x_, +4 x0_, +5 float32 1 x 2
series [llf_..., fx_...], +6 int32 1 x 2 series [n_iter_..., retcode_...], +7 float64 1 x 2 series [aic_..., bic_...].
The file: aic, bic <f8 (batch,), exog <f4 (batch, n_obs, n_exog) (arima-2), fx <f4 (batch,), llf <f8 (batch,), method
(text), n_iter, retcode <i4 (batch,), params, x, x0 <f4 (batch, N), trend (lower-cased text, 'none' for None), y <f4
(batch, n_obs), meta <i8 [order (3), seasonal_order (4), k_, batch_size_, n_obs_, maxiter, input_copied_] (+ n_exog_).

THE LOADED STATE PREDICTS IN THE C FORM: its last block (the scalars) is imported with MEMBER_SERIES_MAJOR
(`ArchiveLoad.done_flags`), which marks an ARIMA state public-form (tsa/forecast_member.mojo THE C FORM); the scalars
are copied whatever the flag, so nothing is borrowed (every block is the state's own copy).

Cost: once per save or load; the save reads the blocks in place (the three split vectors are copied once into their
file members), the load reads the members in place (the three joined blocks built once). Nothing per call or row.
"""
from std.memory import bitcast
from core.arima_trend_word import (
    ARIMA_TREND_BITS, arima_concentrates, arima_frees_ar, arima_frees_ma, arima_keeps_differences, arima_trend_shift,
)
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, native_archive_holtwinters_plan, archive_f64, archive_i32,
)
from tsa.native_archive_arima import native_archive_arima_plan
from core.native_archive_writer import (
    native_archive_arima_members, native_archive_holtwinters_members, archive_f64_words, archive_f32_words,
    archive_i32_words,
)
from core.native_archive_write import NativeArchiveMember, archive_string, archive_uint, archive_owned
from core.native_archive_writer import archive_add_named  # lane fix-trees-meta (the holtwinters file's endog)
from core.member_lent import lent_len, lent_f64_ptr, lent_is_f32  # the holtwinters file's endog, read in place
from core.abi.abi_core import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_series import MEMBER_SERIES_MAJOR
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS
from core.member_schema_types import SCHEMA_VALUE_ARRAY  # lane lack-a3 (ExponentialSmoothing's endog, not saved)
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block, archive_view_member, archive_named_value, archive_is_fast,
    archive_f64_at, archive_fitted, archive_enum_table, archive_c_refusal, archive_c_ancestry, archive_saved_text,
    archive_block_of, archive_block_f64, archive_mode_of_plan, archive_value_text, archive_value_int,
    archive_value_bool, archive_value_none, archive_word_int,
)
from core.archive_member_common import archive_param_text, archive_word, archive_value_float  # lane lack-a3

comptime _SERIES = MEMBER_BLOCK_FAMILY
comptime _EXOG = MEMBER_BLOCK_FAMILY + 1
comptime _PARAMS = MEMBER_BLOCK_FAMILY + 2
comptime _X = MEMBER_BLOCK_FAMILY + 3
comptime _X0 = MEMBER_BLOCK_FAMILY + 4
comptime _STATS = MEMBER_BLOCK_FAMILY + 5
comptime _FLAGS = MEMBER_BLOCK_FAMILY + 6
comptime _ICS = MEMBER_BLOCK_FAMILY + 7


def _text_of(record: MemberSchemaRecord, name: String, lower: Bool) raises -> String:
    """A text parameter as ARIMA holds it (`_schema_text_member`: a str as given, None as 'None'; `lower` folds it);
    an int code (a C caller's enum) by its schema spelling."""
    var value = archive_named_value(record, name)
    var text = String("None")
    if value.kind == SCHEMA_VALUE_TEXT:
        text = value.text.copy()
    elif value.kind == SCHEMA_VALUE_INT:
        var names = List[String]()
        var codes = List[Int]()
        archive_enum_table(record.index, name, names, codes)
        var found = False
        for k in range(len(names)):  # small-loop(a fixed name table, once per save)
            if codes[k] == Int(value.integer):
                text = names[k].copy()
                found = True
        if not found:
            raise Error("ValueError: mojolearn ARIMA.save: " + name + " holds a code the format has no name for")
    elif value.kind != SCHEMA_VALUE_NONE:
        raise Error("TypeError: a saved name field must be a str")
    if lower:
        return text.lower()
    return text^


def _f32_at(view: MemberMatrix, index: Int) -> Float64:
    return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data)[unsafe_offset=index])


def archive_save_arima(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """ARIMA.save's members (the writer's order and words) from a fitted C state."""
    archive_fitted(plan, state, String("ValueError: mojolearn ARIMA: call fit() before save"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var batch = Int(archive_f64_at(scalars, 1, est))
    var n_obs = Int(archive_f64_at(scalars, 2, est))
    var n_exog = Int(archive_f64_at(scalars, 3, est))
    var big_n = Int(archive_f64_at(scalars, 4, est))
    var y = archive_block(plan, state, _SERIES, est)
    var params = archive_block(plan, state, _PARAMS, est)
    var x = archive_block(plan, state, _X, est)
    var x0 = archive_block(plan, state, _X0, est)
    var stats = archive_block(plan, state, _STATS, est)
    var flags = archive_block(plan, state, _FLAGS, est)
    var ics = archive_block(plan, state, _ICS, est)
    if stats.rows * stats.cols != 2 * batch or flags.rows * flags.cols != 2 * batch or ics.rows * ics.cols != 2 * batch:
        raise Error("RuntimeError: mojolearn core: the ARIMA state's statistics blocks do not hold two words a series")
    var llf = List[Float64](capacity=batch)
    var fx = List[Float64](capacity=batch)
    var n_iter = List[Int](capacity=batch)
    var retcode = List[Int](capacity=batch)
    var aic = List[Float64](capacity=batch)
    var bic = List[Float64](capacity=batch)
    var fp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=flags.data)
    for s in range(batch):  # small-loop(the fitted series' statistics, once per save)
        llf.append(_f32_at(stats, s))
        fx.append(_f32_at(stats, batch + s))
        n_iter.append(Int(fp[unsafe_offset=s]))
        retcode.append(Int(fp[unsafe_offset=batch + s]))
        aic.append(archive_f64_at(ics, s, est))
        bic.append(archive_f64_at(ics, batch + s, est))
    var exog = n_exog > 0
    var admitted = List[NativeArchiveMember]()  # name order
    admitted.append(archive_f64_words(String("aic"), aic))
    admitted.append(archive_f64_words(String("bic"), bic))
    if exog:
        var ex = archive_block(plan, state, _EXOG, est)
        admitted.append(archive_view_member(String("exog"), ex, [batch, n_obs, n_exog]))
    admitted.append(archive_f32_words(String("fx"), fx))
    admitted.append(archive_f64_words(String("llf"), llf))
    admitted.append(archive_string(String("method"), _text_of(record, String("method"), False)))
    admitted.append(archive_i32_words(String("n_iter"), n_iter))
    admitted.append(archive_view_member(String("params"), params, [batch, big_n]))
    admitted.append(archive_i32_words(String("retcode"), retcode))
    var trend = archive_named_value(record, String("trend"))
    var polynomial = trend.kind == SCHEMA_VALUE_NUMBERS or trend.kind == SCHEMA_VALUE_ARRAY
    admitted.append(archive_string(String("trend"), String("polynomial") if polynomial
                                   else _text_of(record, String("trend"), True)))
    admitted.append(archive_view_member(String("x"), x, [batch, big_n]))
    admitted.append(archive_view_member(String("x0"), x0, [batch, big_n]))
    admitted.append(archive_view_member(String("y"), y, [batch, n_obs]))
    var meta = List[Int](capacity=13)
    for w in range(1, 8):  # small-loop(order and seasonal order, NEW words 1 .. 7)
        meta.append(archive_word_int(record, w))
    meta.append(archive_word_int(record, 8))
    meta.append(batch)
    meta.append(n_obs)
    meta.append(archive_word_int(record, 10))
    meta.append(1 if record.copied else 0)
    if exog:
        meta.append(n_exog)
    return native_archive_arima_members(admitted^, est, archive_is_fast(plan), exog, meta)


def _numbers(values: List[Int]) -> SchemaValue:
    """An int tuple value (order, seasonal_order)."""
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    for k in range(len(values)):  # small-loop(a fixed order tuple)
        v.numbers.append(Float64(values[k]))
    return v^


def _joined_f32(a: NativeArchiveDecoded, a_f64: Bool, b: NativeArchiveDecoded, count: Int) raises -> List[Float64]:
    """[a..., b...] as float64 words (a float64 member narrowed once to binary32 by the block builder)."""
    var words = List[Float64](capacity=2 * count)
    for s in range(count):  # small-loop(one word a series, once per load)
        words.append(archive_f64(a, s) if a_f64 else Float64(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a.layout.payload.address)[unsafe_offset=s]))
    for s in range(count):  # small-loop(one word a series, once per load)
        words.append(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=b.layout.payload.address)[unsafe_offset=s]))
    return words^


def archive_load_arima(members: List[NativeArchiveDecoded], exog: Bool, saved: String) raises -> ArchiveLoad:
    """ARIMA.load through C: the reader's checks in their order (its refusals' marks filled for a C caller), then the
    state's named values (order, seasonal_order, trend, method, maxiter) and blocks."""
    var tables = List[List[String]]()
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_arima_plan(members, False, 0, exog, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    var load = ArchiveLoad(saved.copy())
    var mode = archive_mode_of_plan(plan.flags & 3)
    load.mode = mode if mode >= 0 else 1
    ref w = plan.ints
    var batch = w[8]
    var n_obs = w[9]
    var nx = w[12] if exog else 0
    var big_n = w[len(w) - 1]
    var order: List[Int] = [w[0], w[1], w[2]]
    var seasonal: List[Int] = [w[3], w[4], w[5], w[6]]
    load.put(String("order"), _numbers(order))
    load.put(String("seasonal_order"), _numbers(seasonal))
    var trend = archive_saved_text(members, String("trend"))
    if trend == "polynomial":
        # a list: entry j is bit j of the trend's word (core/arima_trend_word.mojo), the meta word `k`
        var entries = List[Int]()
        var left = w[7] & ARIMA_TREND_BITS
        while left > 0:  # small-loop(the polynomial's entries)
            entries.append(left & 1)
            left >>= 1
        load.put(String("trend"), _numbers(entries))
    else:
        load.put(String("trend"), archive_value_none() if trend == "none" else archive_value_text(trend))
    if arima_keeps_differences(w[7]):
        load.put(String("simple_differencing"), archive_value_bool(False))
    if arima_frees_ar(w[7]):
        load.put(String("enforce_stationarity"), archive_value_bool(False))
    if arima_frees_ma(w[7]):
        load.put(String("enforce_invertibility"), archive_value_bool(False))
    if arima_concentrates(w[7]):
        load.put(String("concentrate_scale"), archive_value_bool(True))
    if arima_trend_shift(w[7]) != 0:
        load.put(String("trend_offset"), archive_value_int(arima_trend_shift(w[7]) + 1))
    load.put(String("method"), archive_value_text(archive_saved_text(members, String("method"))))
    load.put(String("maxiter"), archive_value_int(w[10]))
    ref b = plan.blocks
    var scalars: List[Float64] = [0.0, Float64(batch), Float64(n_obs), Float64(nx), Float64(big_n)]
    load.block(archive_block_of(_SERIES, members[b[0]], batch, n_obs))
    if exog:
        load.block(archive_block_of(_EXOG, members[b[10]], batch * n_obs, nx))
    load.block(archive_block_of(_PARAMS, members[b[1]], batch, big_n))
    load.block(archive_block_of(_X, members[b[2]], batch, big_n))
    load.block(archive_block_of(_X0, members[b[3]], batch, big_n))
    var stats = _joined_f32(members[b[7]], True, members[b[4]], batch)  # llf (f8) then fx (f4)
    var stat_bytes = List[UInt8](capacity=8 * batch)
    for s in range(len(stats)):  # small-loop(two words a series, once per load)
        archive_uint(stat_bytes, UInt64(bitcast[DType.uint32](Float32(stats[s]))), 4)
    load.block(ArchiveBlock(_STATS, 1, 2 * batch, MEMBER_F32, stat_bytes^))
    var flag_bytes = List[UInt8](capacity=8 * batch)
    for s in range(batch):  # small-loop(one word a series, once per load)
        archive_uint(flag_bytes, UInt64(bitcast[DType.uint32](Int32(archive_i32(members[b[5]], s)))), 4)
    for s in range(batch):  # small-loop(one word a series, once per load)
        archive_uint(flag_bytes, UInt64(bitcast[DType.uint32](Int32(archive_i32(members[b[6]], s)))), 4)
    load.block(ArchiveBlock(_FLAGS, 1, 2 * batch, MEMBER_I32, flag_bytes^))
    var ics = List[Float64](capacity=2 * batch)
    for s in range(batch):  # small-loop(one word a series, once per load)
        ics.append(archive_f64(members[b[8]], s))
    for s in range(batch):  # small-loop(one word a series, once per load)
        ics.append(archive_f64(members[b[9]], s))
    var ic_block = archive_block_f64(_ICS, ics)
    load.block(ic_block^)
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))  # last: MEMBER_IMPORT_DONE
    load.done_flags = MEMBER_SERIES_MAJOR  # the C form (module note): nothing is borrowed by the scalars' import
    # input_copied_ as saved (meta word 11, the Python loader's `plan.ints[11]`; lane audit-lack, lane lack-a2's doubt:
    # the loaded record answered False whatever the file said)
    if len(w) > 11:
        load.copied = 1 if w[11] != 0 else 0
    return load^


# ---------------------------------------------------------------- ExponentialSmoothing (lane lack-a3)
# `mojolearn-holtwinters-1`, the file ExponentialSmoothing.save writes (bindings/tsa_hw_native_door.mojo `hw_save`, the
# writer core/native_archive_writer.mojo `native_archive_holtwinters_members`) and ExponentialSmoothing.load reads
# (bindings/host_archive_native_door.mojo `host_archive_holtwinters`, the reader core/native_archive_reader.mojo
# `native_archive_holtwinters_plan`). The member (sequence/forecast_x_member.mojo, FORECAST_X kind 6): NEW words [1]
# seasonal, [2] seasonal_periods, [3] start_periods, [4] ts_num, [5] eps, [6] initialization_method; blocks SCALARS
# float64 [6, ts_num, n, seasonal_periods, 0, 0, 0], FAMILY+4 .. +7 sse_ / alpha_ / beta_ / gamma_ (float32 ts_num x 1),
# +8 / +9 n_iter_ / criterion_ (int32 ts_num x 1), +10 the packed time-major components and the in-sample head (float32
# 1 x (3 * cl + 2 * seasonal_periods * ts_num), cl = (n - seasonal_periods) * ts_num; holtwinters_params.mojo
# `hw_packed_len`). The file: alpha, beta, gamma, sse <f4 (ts_num,), components <f4 (that length,), criterion,
# n_iter <i4 (ts_num,), seasonal and initialization_method (text, as given), eps <f8 (1,), meta <i8 [n, ts_num,
# seasonal_periods, start_periods]. endog is not saved (Python's `save`): the loaded state holds none and answers from
# its components, as Python's loaded model (no refit). Cost: once per save or load; the save reads the blocks in place.
comptime _HW_SSE = MEMBER_BLOCK_FAMILY + 4
comptime _HW_ALPHA = MEMBER_BLOCK_FAMILY + 5
comptime _HW_BETA = MEMBER_BLOCK_FAMILY + 6
comptime _HW_GAMMA = MEMBER_BLOCK_FAMILY + 7
comptime _HW_N_ITER = MEMBER_BLOCK_FAMILY + 8
comptime _HW_CRITERION = MEMBER_BLOCK_FAMILY + 9
# sequence/forecast_x_member.mojo FX_BLOCK_HW_COMPONENTS (named here, as the other bodies name their member's blocks)
comptime _HW_COMPONENTS = MEMBER_BLOCK_FAMILY + 10
# FORECAST_X kind 6 (sequence/forecast_x_member.mojo FX_KIND_HW): the scalars block's first word
comptime _HW_KIND = 6


def archive_save_holtwinters(plan: MemberPlan, record: MemberSchemaRecord,
                             state: Int) raises -> List[NativeArchiveMember]:
    """ExponentialSmoothing.save's members (the writer's order and words) from a fitted C state."""
    archive_fitted(plan, state, String("ValueError: mojolearn ExponentialSmoothing: fit() the model before save()"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var batch = Int(archive_f64_at(scalars, 1, est))
    var n = Int(archive_f64_at(scalars, 2, est))
    var period = Int(archive_f64_at(scalars, 3, est))
    var cl = (n - period) * batch
    # the schema's codes (core/schema/forecast_x.json): seasonal 0 additive / 1 multiplicative; initialization_method
    # 1 estimated / 0 cuml (a C caller's int code saved by this name; a str is saved as given, as Python saves it)
    var seasonal_codes: List[String] = ["additive", "multiplicative"]
    var init_codes: List[String] = ["cuml", "estimated"]
    var admitted = List[NativeArchiveMember]()  # name order
    admitted.append(archive_view_member(String("alpha"), archive_block(plan, state, _HW_ALPHA, est), [batch]))
    admitted.append(archive_view_member(String("beta"), archive_block(plan, state, _HW_BETA, est), [batch]))
    # the three blocks and the in-sample head (2 * period rows of batch: holtwinters_params.mojo `hw_packed_len`)
    admitted.append(archive_view_member(String("components"), archive_block(plan, state, _HW_COMPONENTS, est),
                                        [3 * cl + 2 * period * batch]))
    admitted.append(archive_view_member(String("criterion"), archive_block(plan, state, _HW_CRITERION, est), [batch]))
    admitted.append(archive_view_member(String("gamma"), archive_block(plan, state, _HW_GAMMA, est), [batch]))
    admitted.append(archive_string(String("initialization_method"),
                                   archive_param_text(record, String("initialization_method"), init_codes)))
    admitted.append(archive_view_member(String("n_iter"), archive_block(plan, state, _HW_N_ITER, est), [batch]))
    admitted.append(archive_string(String("seasonal"), archive_param_text(record, String("seasonal"), seasonal_codes)))
    admitted.append(archive_view_member(String("sse"), archive_block(plan, state, _HW_SSE, est), [batch]))
    var meta: List[Int] = [n, batch, period, archive_word_int(record, 3)]
    var file = native_archive_holtwinters_members(admitted^, est, archive_is_fast(plan), archive_word(record, 5), meta)
    # lane fix-trees-meta (smoke 2afcec3334: ExponentialSmoothing and the holtwinters / generic-params-series lanes
    # refused "the model file's save and load answer digest X, the fitted state Y"): the file held no endog, so the
    # loaded state was made with an empty one and its settings (endog packs the aux words the digest hashes) differed.
    # The required endog is saved as `endog` <f8 (its shape: (n,) or (rows, cols)) and the load makes the state with
    # it (a refit of the loaded state then works, as the fitted one's). Once per save. (audit fix-trees-meta) the endog
    # words are read IN PLACE from the record's value (a lent view or its owned words) and copied ONCE, into the
    # file's bytes (was: two owned copies of the value before the bytes); a float32 view is widened once
    var at = -1
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per save)
        if record.keys[k] == "endog":
            at = k
            break
    if at < 0 or record.values[at].kind != SCHEMA_VALUE_ARRAY or lent_len(record.values[at]) == 0:
        raise Error("ValueError: mojolearn ExponentialSmoothing.save: the fitted state holds no endog to save")
    ref endog = record.values[at]
    var count = lent_len(endog)
    var shape = List[Int](length=1, fill=count)
    if endog.cols > 0 and count % endog.cols == 0:
        shape = [count // endog.cols, endog.cols]
    var bytes = List[UInt8](capacity=8 * count)
    if lent_is_f32(endog):
        var src32 = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=endog.lent_data)
        for i in range(count):  # data movement: the endog words into the file, once per save
            archive_uint(bytes, bitcast[DType.uint64](Float64(src32[unsafe_offset=i])), 8)
    else:
        var src = lent_f64_ptr(endog)
        for i in range(count):  # data movement: the endog words into the file, once per save
            archive_uint(bytes, bitcast[DType.uint64](src[unsafe_offset=i]), 8)
    archive_add_named(file, archive_owned(String("endog"), String("<f8"), shape^, 8, bytes^))
    return file^


def archive_load_holtwinters(members: List[NativeArchiveDecoded], saved: String) raises -> ArchiveLoad:
    """ExponentialSmoothing.load through C: the reader's checks in their order (its refusals' marks filled for a C
    caller), then the state made by name with the saved settings (seasonal and initialization_method as saved;
    endog the file's `endog` member, lane fix-trees-meta: a file without it is refused in words), then its blocks: the
    components, the six statistics and, last, the scalars (the member's completing import rebuilds the fitted state from them, no
    refit)."""
    var tables = List[List[String]]()
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_holtwinters_plan(members, False, 0, archive_c_ancestry(members))
    except error:
        raise Error(archive_c_refusal(String(error), members, tables))
    var load = ArchiveLoad(saved.copy())
    var mode = archive_mode_of_plan(plan.flags & 3)
    load.mode = mode if mode >= 0 else 1
    ref w = plan.ints
    var n = w[0]
    var batch = w[1]
    var period = w[2]
    var cl = w[5]
    var at_endog = -1
    for m in range(len(members)):  # small-loop(the file's members, once per load)
        if members[m].name == "endog":
            at_endog = m
    if at_endog < 0:
        # (audit fix-trees-meta) a file of the older layout (no endog: every save of this layout writes it) is refused
        # in words, never made with an empty endog whose settings answer another model (no users to migrate)
        raise Error("ValueError: mojolearn: the model bytes hold a " + saved + " saved in the older "
            + "mojolearn-holtwinters-1 layout without its endog; this version reads only files that hold it: fit and "
            + "save the model again")
    # lane fix-trees-meta: the saved endog (`archive_save_holtwinters`), its words and shape as the fit had them
    ref saved_endog = members[at_endog]
    var count = saved_endog.layout.count
    var words = List[Float64](capacity=count)
    for i in range(count):  # data movement: the endog words out of the file, once per load
        words.append(archive_f64(saved_endog, i))
    var cols = saved_endog.layout.shape[1] if len(saved_endog.layout.shape) == 2 else 0
    load.put(String("endog"), SchemaValue(SCHEMA_VALUE_ARRAY, words^, cols, List[String]()))
    load.put(String("seasonal"), archive_value_text(archive_saved_text(members, String("seasonal"))))
    load.put(String("seasonal_periods"), archive_value_int(period))
    load.put(String("start_periods"), archive_value_int(w[3]))
    load.put(String("ts_num"), archive_value_int(batch))
    load.put(String("eps"), archive_value_float(plan.reals[0]))
    load.put(String("initialization_method"),
             archive_value_text(archive_saved_text(members, String("initialization_method"))))
    ref b = plan.blocks
    load.block(archive_block_of(_HW_COMPONENTS, members[b[0]], 1, 3 * cl + 2 * period * batch))  # with the head
    load.block(archive_block_of(_HW_SSE, members[b[1]], batch, 1))
    load.block(archive_block_of(_HW_ALPHA, members[b[2]], batch, 1))
    load.block(archive_block_of(_HW_BETA, members[b[3]], batch, 1))
    load.block(archive_block_of(_HW_GAMMA, members[b[4]], batch, 1))
    load.block(archive_block_of(_HW_N_ITER, members[b[5]], batch, 1))
    load.block(archive_block_of(_HW_CRITERION, members[b[6]], batch, 1))
    var scalars: List[Float64] = [Float64(_HW_KIND), Float64(batch), Float64(n), Float64(period), 0.0, 0.0, 0.0]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))  # last: MEMBER_IMPORT_DONE
    return load^
