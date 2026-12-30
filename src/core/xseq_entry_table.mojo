# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Tier/vendor-qualified native table of the sequence-expansion family
(lane calltable-xseq, 2026-11-11).

Modeled on `core/trees_entry_table.mojo`: the same `core/entry_table.mojo`
publication and lookup under separate slot names. The publisher is
`sequence/xseq_glue_host.mojo` `publish_x_sequence_host` (CPU; today only the
native check xseq_entry_glue publishes and reads the table; the device
image's publication is removed, see below). The old caller was the sequence
owner (`bindings/xseq_*_native.mojo`, gone with bindings/), which read the
slot of the image its estimator's mode connected and called the pointer with
plain spans; no Python object crosses.

One entry per table: `XSEQ_GLUE_ABI`, `XS_OP_COUNT` operations, the
forecaster bodies below. (The recurrent/MLP doors still reach the image's
whole-model entry through `model_native_api_v1`'s capsule, shared with the
xcnn label encoder in `bindings/neural_labels_native.mojo`.)

Glue request layouts (a: addresses, p: Int words, f: Float64 words). The
words are exactly the former Python entry's `addrs`, `ip`, `fp` lists, in
the same order (`sequence/ops_impl.mojo` documents each `*_impl`):
  XS_THETA                  a [y, forecast, info]         p [B, n, h, m, code, additive, mask] f [3]
  XS_THETA_FORECAST         a [y, info, forecast]         p [B, n, h, m]
  XS_CROSTON                a [y, mean]                   p [B, n, variant]
  XS_CROSTON_FORECAST       a [mean, forecast]            p [B, h]
  XS_ETS                    a [y, forecast, info, states, final] p [9 or 10]  f [4 or 5]
  XS_ETS_FORECAST           a [final, info, forecast]     p [B, h, trend, season, m]
                            (lane w705b: the forecast at another horizon from the fit's kept final states)
                            (trend 3: each series has a model of its own, in its info row)
  XS_ETS_FORMS              a [y, forecast, info, states, final] p [B, n, h, mask, m, stop, C, C forms]  f [4 or 5]
                            (each series' best of C models: sequence/ets_forms_impl.mojo)
  XS_GARCH                  a [y, params, info, sigma, forecast] p [7 or 9]
  XS_PROPHET_DAYS           a [src, days, info]           p [N, kind]
  XS_PROPHET_FEATURES       a [days, periods, t, frac]    p [N, ns]    f [start, t_scale]
  XS_PROPHET_CHANGEPOINTS   a [days, user, out]           p [N, n_user, hist, n_cp] f [start, t_scale]
  XS_PROPHET_FIT            prophet_fit_impl's lists
  XS_PROPHET_PREDICT        prophet_predict_impl's lists
  XS_PROPHET_PREDICT_DAYS   prophet_predict_days_impl's lists
  XS_VAR_FIT                a [y, params, sigma, resid]   p [n, k, p, trend]
                            with exogenous regressors a [.., exog (n, kx)] p [.., kx]
                            the order search a [y, log-determinant (1), 0, 0, exog or 0] p [n, k, p, trend, kx, 1]
  XS_VAR_FORECAST          a [history, params, out]      p [k, p, trend, steps]
                            with exogenous regressors a [.., future exog (steps, kx)] p [.., kx]
  XS_THETA_INTERVAL .. XS_ARIMA_INTERVAL (17 .. 22: prediction intervals and fitted values)
                            the lists of sequence/forecast_interval_impl.mojo
  XS_STL                    a [y, season, trend, weights, resid] p [the STL plan words]
  XS_STL_STRENGTH           a [y, strength (B)]         p [the STL plan words]  (AutoARIMA's choice of D)
  XS_GARCH_SIMULATE         a [params, y, sigma, values, volatility|variance, mean variance] p [11]
                            (audit-new-finance: sequence/garch_sim_impl.mojo; simulate, and the simulation forecast)
                            XS_GARCH and XS_GARCH_SIMULATE take a sixth / seventh address and more words for a power
                            or a regression mean (sequence/garch_spec.mojo, sequence/garch_sim_impl.mojo)
  XS_GARCH_MEAN             a [y, params, residual variances, future x or 0, mean, variance] p [6 + 2 nl]
  XS_GARCH_SCALE            a [y, x or 0, scales, scaled y] p [6 + 2 nl]
The result word is the body's Int result. (XS_GARCH_SIMULATE was appended as operation 15: every earlier operation
keeps its number and layout, so the V1 name stands; XS_OP_COUNT grew with it. The schema word is glue.v2 since
XS_ETS writes its final states too, lane w705b: XS_ETS_FORECAST is operation 16.)

Extending a table's layout requires a new V suffix, never a new loader.
Publication and lookup are small metadata operations with no independent
numerical work to split.
"""
from core.entry_table import EntryRef, entry_ref_word, entry_table_publish, entry_table_read
from core.native_descriptor_abi import NativeDescriptorCall

comptime XSEQ_GLUE_ABI = "mojolearn.sequence.x_sequence.glue.v2"
comptime XS_THETA = 0
comptime XS_THETA_FORECAST = 1
comptime XS_CROSTON = 2
comptime XS_CROSTON_FORECAST = 3
comptime XS_ETS = 4
comptime XS_GARCH = 5
comptime XS_PROPHET_DAYS = 6
comptime XS_PROPHET_FEATURES = 7
comptime XS_PROPHET_CHANGEPOINTS = 8
comptime XS_PROPHET_FIT = 9
comptime XS_PROPHET_PREDICT = 10
comptime XS_PROPHET_PREDICT_DAYS = 11
comptime XS_VAR_FIT = 12
comptime XS_VAR_FORECAST = 13
comptime XS_STL = 14
comptime XS_GARCH_SIMULATE = 15
comptime XS_ETS_FORECAST = 16
comptime XS_THETA_INTERVAL = 17
comptime XS_ETS_INTERVAL = 18
comptime XS_CROSTON_SCORES = 19
comptime XS_CROSTON_CONFORMAL = 20
comptime XS_CROSTON_FITTED = 21
comptime XS_ARIMA_INTERVAL = 22
comptime XS_GARCH_MEAN = 23
comptime XS_GARCH_SCALE = 24
comptime XS_STL_STRENGTH = 25
comptime XS_ETS_FORMS = 26
#: lane w1116 (appended: every earlier operation keeps its number and layout): the feature columns of a Prophet model at
#: given times, a [days, periods, orders, holidays, t out, X out] p [M, ns, nh, K] f [start, t_scale]
#: (sequence/ops_impl.mojo `prophet_design_impl`), and the gradient of its fit's objective at given parameters,
#: `prophet_slope_impl`'s lists (the fit's, with params and info read and the gradient written)
comptime XS_PROPHET_DESIGN = 27
comptime XS_PROPHET_SLOPE = 28
comptime XS_OP_COUNT = 29

comptime XSEQ_ENTRY_GLUE = 0
# REMOVED (lane w80-dead-optstep, 2026-12-14): entry 1 of a GPU image's table, the member device store
# (`XSEQ_ENTRY_STORE`, `XSEQ_STORE_ABI`, the two-entry `xseq_table_publish` overload) and `xseq_vendor_word`: their
# one caller, sequence/xseq_glue_device.mojo `publish_x_sequence_device`, had no caller, and the store's reader
# `xseq_store_ref` went with lane w76-route-sweep. Recoverable at a115eb634e.


@fieldwise_init
struct XseqEntryKey(Copyable, Movable):
    var mode: Int
    var vendor: Int


def _xseq_key_check(key: XseqEntryKey) raises:
    if key.mode < 0 or key.mode > 1 or key.vendor < 0 or key.vendor > 3:
        raise Error("native x_sequence entries: invalid tier/vendor key")


def xseq_table_publish(key: XseqEntryKey, publisher: Int, glue: NativeDescriptorCall) raises:
    var schemas: List[String] = [String(XSEQ_GLUE_ABI)]
    var operations: List[Int] = [XS_OP_COUNT]
    var entries: List[NativeDescriptorCall] = [glue]
    _xseq_table_publish(key, publisher, schemas, operations, entries)


def _xseq_table_publish(key: XseqEntryKey, publisher: Int, schemas: List[String], operations: List[Int],
                        entries: List[NativeDescriptorCall]) raises:
    _xseq_key_check(key)
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesXSequenceIdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesXSequenceFastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesXSequenceIdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesXSequenceFastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesXSequenceIdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesXSequenceFastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesXSequenceIdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesXSequenceFastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("native x_sequence entries: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def xseq_table_entry(key: XseqEntryKey, index: Int, schema: String, operations: Int) raises -> NativeDescriptorCall:
    _xseq_key_check(key)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesXSequenceIdenticalCPUV1"](key.mode, key.vendor, index, schema, operations)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesXSequenceFastCPUV1"](key.mode, key.vendor, index, schema, operations)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesXSequenceIdenticalMetalV1"](key.mode, key.vendor, index, schema, operations)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesXSequenceFastMetalV1"](key.mode, key.vendor, index, schema, operations)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesXSequenceIdenticalCUDAV1"](key.mode, key.vendor, index, schema, operations)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesXSequenceFastCUDAV1"](key.mode, key.vendor, index, schema, operations)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesXSequenceIdenticalHIPV1"](key.mode, key.vendor, index, schema, operations)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesXSequenceFastHIPV1"](key.mode, key.vendor, index, schema, operations)
    raise Error("native x_sequence entries: unsupported execution key")


def xseq_glue_entry(key: XseqEntryKey) raises -> NativeDescriptorCall:
    return xseq_table_entry(key, XSEQ_ENTRY_GLUE, String(XSEQ_GLUE_ABI), XS_OP_COUNT)


# REMOVED (lane w76-route-sweep, 2026-12-14): `xseq_store_ref`, the store's resolve out of this table for the Python
# doors' `seq_rows_admit` (removed by lane w75-seq-rows, 5af098d472^). The GPU column's MLP / Sequence / CNN route rows
# name the store directly (sequence/member_route_rows_fam2g.mojo `seq_route_store_row`), so nothing resolves it here.
# Recoverable at 3735378b21.


def xseq_glue_ref(key: XseqEntryKey) raises -> EntryRef:
    """The glue entry resolved once (lane entry-table-zero-alloc): the
    caller holds it for the operation; every glue call is one indirect call."""
    return EntryRef(xseq_glue_entry(key), entry_ref_word(key.mode, key.vendor, XS_OP_COUNT))


def xseq_glue_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    """Refuse a malformed request before any word is read; the per-operation
    word counts are each body's own checks (the former Python entries')."""
    if operation < 0 or operation >= XS_OP_COUNT:
        raise Error("x_sequence glue: unknown operation " + String(operation))
    if not result or na < 0 or np < 0 or nf < 0:
        raise Error("x_sequence glue: invalid request spans")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff):
        raise Error("x_sequence glue: null request span")


def xseq_glue_ints(address: Int, count: Int) -> List[Int]:
    """A request span as the typed list the bodies take (the former
    `py_ints` conversion); argument words, not data."""
    var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=address)
    var out = List[Int](capacity=max(count, 1))
    for i in range(count):  # small-loop(entry argument words, not data)
        out.append(p[unsafe_offset=i])
    return out^


def xseq_glue_floats(address: Int, count: Int) -> List[Float64]:
    """A request span as the typed Float64 list (the former `py_f64s`)."""
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
    var out = List[Float64](capacity=max(count, 1))
    for i in range(count):  # small-loop(entry argument words, not data)
        out.append(p[unsafe_offset=i])
    return out^
