# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTES OF THE NEURAL AND SEQUENCE FAMILIES (lane fam2-g, 2026-12-06): Mlp (19), Sequence (20), Cnn (21)
and ForecastSeq (43) on this library's column (host or one GPU vendor) and mode, for the C library and the Mojo API.
Forecast (37, ARIMA) moved unchanged to tsa/member_route_rows_forecast.mojo (lane layer-seq, 2026-12-10: its row
names series code only, the ARIMA entries and the Forecast member). The orchestrator wires the two entry points into
core/member_route_resolve.mojo `member_route`:

    if fam2g_route_serves(family):
        return fam2g_route(family, device, mode, vendor)

`fam2g_route` has exactly `member_route`'s signature and meaning: the request rule of core/member_route_rule.mojo
(device, vendor, mode refusals in its words), then the filled `MemberPlan` (the family's member entry, capabilities
0, and its `DeviceRoute`). The entries are named DIRECTLY, compiled into the library (never through a table a
Python image publishes); they are the functions the Python images publish for the same members:

  family        CPU column (-D MOJOLEARN_COLUMN_CPU)          GPU column (one vendor, one mode)
  MLP, SEQUENCE entry, second: model_native_v1               entry, second: model_native_v1
                (sequence/model_host_dispatch.mojo)           (sequence/model_device_dispatch.mojo)
                third: metrics_r2_host_v1                     third: metrics_r2_device_v1
                (metrics/host/r2_entry_host.mojo)             (metrics/r2_entry_device.mojo)
  CNN           entry: model_native_v1 (host)                 entry: model_native_v1 (device)
  FORECAST_SEQ  entry: x_sequence_glue_host_v1                entry: x_sequence_glue_device_v1
                (sequence/xseq_glue_host.mojo)                (sequence/xseq_glue_device.mojo)

THE WORDS (what each member reads, its file's ROUTE SLOTS note):
  * the model and output-helper entries of MLP / SEQUENCE / CNN carry, in `word`, the address of a retained call
    workspace (sequence/xseq_neural_run.mojo `XseqNeuralEntry`), NOT a layout word: here 0, a private workspace per
    descriptor call (core/native_call_output.mojo `NativeCallWorkspaceLease`), which needs no owner and is safe for
    concurrent calls. The Python door's providers keep a retained one; the cost here is one small allocation per
    descriptor call (a handful per fit or predict, never per row).
  * the output helpers (Glorot / uniform draws, argmax, thresholds, curve minimum) run on the same image as the
    model: one library holds one mode, which is the process default mode's image the Python door uses.
  * the R^2 entry (`third`) serves a regressor kind's member SCORE (word 0, as the Python MLP door's
    `EntryRef(metrics_r2_entry(key), 0)`); the classifier kinds never read it.
  * `flags`: the C library is the column's own image, never a CPU table beside a GPU set (the Python route's 1).
    THE RESIDENT ROUTE (lane w75-seq-rows, 2026-12-14): a GPU column's MLP / SEQUENCE / CNN row puts the column's
    x_sequence member device store (sequence/seq_member_store.mojo `seq_member_store_v1`, through the nn stack's
    seam: autograd/seam_nnrt_entries.mojo `nnrt_entry_seq_member_store`, NNRT_ENTRY_SEQ_MEMBER_STORE in a split
    build) in `fifth` with SEQ_ROUTE_STORE, word entry_ref_word(mode, vendor, XP_OP_COUNT): what the Python doors'
    `seq_rows_admit` put there from the x_sequence image's table (bindings/member_mlp / cnn / sequence_boundary_door
    .mojo at e8b04101e1^, entry 1 of bindings/_mojolearn_x_sequence.mojo's publication). So the members answer
    MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE on a GPU column, and a model-selection fold inside a resident scope
    with X pinned is taken ON THE DEVICE out of the scope's "x_sequence" cache (core/seq_member_rows.mojo
    `member_rows_open`); without the store (deleted with bindings/, e8b04101e1) every fold was gathered on the host
    by the caller (core/member_set_run.mojo: a kind without the bit gets a gathered block) and nothing stayed
    resident. The CPU column's rows carry no store (flags 0, no fifth): its members answer no row index or scope,
    as before. ForecastSeq reads no X rows: no store.
  * the ForecastSeq glue entry carries `entry_ref_word(mode, vendor, count)`, the word the published tables give.

FAST: one library per mode. A fast library compiles these same entries in fast mode (bindings/merged_groups.json
"fast": _mojolearn_x_sequence, _mojolearn_arima; docs/plans/FAST_PASS_NEURAL / _CLASSICAL rows MLP, LSTM/GRU/RNN,
CNN layers, ARIMA / ETS are compile-time relaxations inside these kernels); an identical library answers `fast`
with its identical kernels (core/member_route_rule.mojo). Nothing is refused per mode.

A GPU column's names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as
core/member_route_resolve.mojo does. No family here has a host step inside a GPU fit or predict: the device entries
upload the caller's host buffers themselves, once per call, on their process-lifetime contexts.

Cost: resolution is a metadata operation per public C call (compile-time names, a few word writes). No state of its
own. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN, MEMBER_FAMILY_FORECAST_SEQ, member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# the members
from training.mlp_member import mlp_member_v2
from sequence.sequence_member import sequence_member_v2
from x_cnn.cnn_member import cnn_member_v2
from sequence.forecast_seq_member import forecast_seq_member_v2
# the x_sequence model entries (MLP_FIT / MLP_PREDICT, RNN_FIT / RNN_PREDICT, CNN_FIT / CNN_PREDICT / CNN_OPEN and
# the output helpers): one name in each dispatch module, so imported under two names
# (the column's model table through the nn stack's seam, sub-lane split-stack-nn: once per route; the same pointer in
# the single library)
# lane w981 (2026-12-28): the model table's FITS group (`nnrt_entry_seq_fits`: the MLP, RNN and CNN fits and predicts
# and their consumed outputs, every operation these three members call through `entry` / `second`:
# sequence/neural_model_ops.mojo THE TABLE'S THREE GROUPS), where the rows named the one table. Once per route.
from autograd.seam_nnrt_entries import nnrt_entry_seq_fits, nnrt_entry_xseq_glue
# the GPU column's x_sequence member device store (lane w75-seq-rows; the route's `fifth`, module note)
from autograd.seam_nnrt_entries import nnrt_entry_seq_member_store
from core.seq_route_words import SEQ_ROUTE_STORE
from core.transport_abi import XP_OP_COUNT
# the R^2 entries of the metrics images
# the R^2 entries (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import seam_metrics_r2_host, seam_metrics_r2_device
# the x_sequence glue entries (the theta models and ETS)
from core.xseq_entry_table import XS_OP_COUNT

#: The families this file routes (on either column), for the refusal's words.
comptime FAM2G_ROUTE_FAMILIES = "Mlp (19), Sequence (20), Cnn (21), ForecastSeq (43)"


@always_inline
def xseq_neural_route_row(mode: Int, vendor: Int, model: EntryRef, output: EntryRef, metrics: EntryRef) -> DeviceRoute:
    """The MLPRegressor / MLPClassifier and LSTM / GRU / RNN member route (training/mlp_member.mojo and
    sequence/sequence_member.mojo read `entry`, `second`, `third` and `mode`): the model entry, the output-helper
    entry (each `word` a workspace address, 0: private per call) and the R^2 entry of a regressor's SCORE."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = model
    route.second = output
    route.has_second = True
    route.third = metrics
    route.has_third = True
    return route^


@always_inline
def cnn_route_row(mode: Int, vendor: Int, model: EntryRef) -> DeviceRoute:
    """The CNNClassifier member route (x_cnn/cnn_member.mojo reads `entry`: the model entry, `word` a workspace
    address, 0: private per call)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = model
    return route^


@always_inline
def seq_route_store_row(mut route: DeviceRoute, store: EntryRef):
    """THE RESIDENT ROUTE (module note): the column's x_sequence member device store in `fifth` with SEQ_ROUTE_STORE
    (core/seq_member_rows.mojo `seq_rows_route` reads the two), on a GPU column's MLP / SEQUENCE / CNN route."""
    route.fifth = store
    route.has_fifth = True
    route.flags |= SEQ_ROUTE_STORE


@always_inline
def forecast_seq_route_row(mode: Int, vendor: Int, glue: EntryRef) -> DeviceRoute:
    """The theta / ETS member route (sequence/forecast_seq_member.mojo reads `entry`: the x_sequence glue entry)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = glue
    return route^


def fam2g_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (the four families, on either column)."""
    return (family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN
            or family == MEMBER_FAMILY_FORECAST_SEQ)


def fam2g_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member on this library's column (`member_route`'s meaning): `plan.family`,
    `plan.member` (capabilities 0) and `plan.route`; params, devices, scope and pins are the caller's. A request
    this library cannot serve raises core/member_route_rule.mojo's words (device, then vendor, then mode, as
    `member_route_refusal`)."""
    if not fam2g_route_serves(family):
        raise Error("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of " + FAM2G_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE:
            var model = nnrt_entry_seq_fits()
            route = xseq_neural_route_row(m, v, EntryRef(model, 0), EntryRef(model, 0),
                EntryRef(seam_metrics_r2_host(), 0))
        elif family == MEMBER_FAMILY_CNN:
            route = cnn_route_row(m, v, EntryRef(nnrt_entry_seq_fits(), 0))
        else:
            route = forecast_seq_route_row(m, v, EntryRef(nnrt_entry_xseq_glue(), entry_ref_word(m, v, XS_OP_COUNT)))
    else:
        if family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE:
            var model = nnrt_entry_seq_fits()
            route = xseq_neural_route_row(m, v, EntryRef(model, 0), EntryRef(model, 0),
                EntryRef(seam_metrics_r2_device(), 0))
            seq_route_store_row(route, EntryRef(nnrt_entry_seq_member_store(), entry_ref_word(m, v, XP_OP_COUNT)))
        elif family == MEMBER_FAMILY_CNN:
            route = cnn_route_row(m, v, EntryRef(nnrt_entry_seq_fits(), 0))
            seq_route_store_row(route, EntryRef(nnrt_entry_seq_member_store(), entry_ref_word(m, v, XP_OP_COUNT)))
        else:
            route = forecast_seq_route_row(m, v,
                EntryRef(nnrt_entry_xseq_glue(), entry_ref_word(m, v, XS_OP_COUNT)))
    if family == MEMBER_FAMILY_MLP:
        plan.member = MemberRef(EntryRef(mlp_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_SEQUENCE:
        plan.member = MemberRef(EntryRef(sequence_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_CNN:
        plan.member = MemberRef(EntryRef(cnn_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(forecast_seq_member_v2, 0), 0)
    plan.route = route
    return plan^
