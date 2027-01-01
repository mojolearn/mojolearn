# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PIPELINE KIND (lane w25-pipeline, 2026-12-12): scikit-learn's Pipeline made by name and driven through the
core's C steps (core/member_state_ops.mojo `member_state_new_named` / `member_state_fit`, core/member_host_door.mojo
`member_host_call_result`), its body ensemble/meta_pipeline_run.mojo. The cases run in parallel (one per host task),
each on its own states.

EXPECTED VALUES ARE THE MEMBERS' OWN ANSWERS, COMPOSED BY HAND (never read from the Pipeline): each step made alone by
name with the same settings, fitted on the previous step's output as a C caller would hand it (the transform's values
widened to float64 by the call's RESULT, then rounded to float32, the rounding the C admission of the next estimator's X
makes), and asked the same call. The Pipeline must answer the same values BIT FOR BIT ("a Pipeline's answer equals
running its steps by hand").

    test_pipeline_cases
      case 0  Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())]) on labels 0.0 / 1.0: predict_proba
              equals LogisticRegression fitted on StandardScaler's float32-rounded transform, asked on it; predict
              answers the labels.
      case 1  Pipeline([("skip", "passthrough"), ("scaler", StandardScaler()), ("lr", LinearRegression())]) on a plane:
              predict equals the steps by hand (the passthrough step skipped).
      case 2  Pipeline([("scaler", StandardScaler()), ("end", "passthrough")]).transform equals StandardScaler's own
              transform (the last fitted step writes its own output).
      case 3  GridSearchCV(Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]), {"ridge__alpha": [0.5]}, cv=2):
              the search's predict equals the steps by hand with Ridge(alpha=0.5) (the `step__param` grid key set on the
              step: model_selection/meta_admit_search.mojo `_nested_set`).
      case 4  Pipeline([("memory", StandardScaler()), ("lr", LinearRegression())]).fit is refused in scikit-learn's words
              "ValueError: Estimator names conflict with constructor arguments: ['memory']".
      case 5  FeatureUnion([("std", StandardScaler()), ("mm", MinMaxScaler())]).transform equals each scaler fitted
              alone, its transform side by side (ensemble/meta_union_run.mojo).
      case 6  TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler()).predict equals the scaler
              fitted on y, LinearRegression fitted on its float32-rounded transform, the predict rounded to float32 and
              inverse-transformed by the scaler (ensemble/meta_ttr_run.mojo).
      case 7  THE DEVICE HAND-OFF (lane w29-device-io; core/member_abi.mojo, core/member_device_io.mojo):
              Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]) and the classifier pipeline of case 0, fitted
              and asked predict / predict_proba / score. On the column the library runs (every case above runs there
              too: on a GPU build the Pipeline's blocks between the steps are hand-off slots, so cases 0 to 3 already
              assert "the Pipeline on the device equals the steps run by hand on the device", bit for bit): the
              answers equal the steps by hand; no step is named a host step (no MEMBER_NOTICE_HOST_STEP text); where
              the binary also makes a state on device='cpu' (the host column), the same Pipeline there answers the
              same bits.
      case 8  THE HOST STEPS ARE NAMED: Pipeline([("scaler", StandardScaler()), ("nb",
              RadiusNeighborsClassifier(algorithm="kd_tree"))])
              (a tree is built of host rows, so its fit has no device form; its predictions read a slot; it was GaussianNB,
              whose fit reads one since lane w1090, then the brute-force search, whose fit does since lane w1090d): on a
              GPU column its fit names step 1 (fit) as a host step in a UserWarning text, on the host column nothing; its predict_proba equals the steps
              by hand either way.
    THE NO-DOWNLOAD ASSERTION (test_pipeline_cases, around the parallel run): the carrier's crossings counter
    (core/resident_upload_count.mojo `handoff_crossings`, RUC_HANDOFF: every host <-> device move the hand-off helper
    makes, `member_handoff_read` / `_put` / `_write_view`) does not move; on a GPU column the hand-off slots counter
    (`handoff_slots`, RUC_HANDOFF_SLOTS) does, so the device route was taken; on the host column neither moves (no
    slot is made there). ASSERTED IN EVERY BUILD AND FORM (lane w80-handoff-count, 2026-12-14; it was NOT ASSERTED in
    the unit front from lane w72-w25): the two counts are kept in every build, the shipped units included, in the
    process-wide slot the front, the units and this program share, so the notes the built meta and family units make
    are this program's counts. (This check reads no define-only counter, so it is planned in the unit front like
    every other check: tools/ops/native_testsuite_groups.py whole_core_reason.)
    Fail-proof: drop the float32 rounding of a float64 step output in core/member_chain.mojo `member_step_block` (hand
    the next step the float64 block as float32 words): cases 0, 1 and 3 differ. Drop `fold_x_emit`'s slot branch
    (core/fold_x_device.mojo: download into the negative word): case 7 fails on a GPU column. Make `member_step_through` read
    every slot home (`member_handoff_read_view`): the crossings counter moves.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_grid, pb_fit, pb_fit_labels, pb_call, f64s, pb_fit_refusal, pb_score,
)
from core.host_parallel import host_parallelize
from core.member_host_make import member_host_nested
from core.member_state_table import member_state_find
from core.member_schema_types import (
    SchemaValue, SchemaNested, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_PASSTHROUGH,
)
from core.device_route import DEVICE_CPU
from core.member_notice_text import member_notices_render_named
from core.abi.abi_core import MEMBER_CAN_NOTICES
from core.resident_upload_count import handoff_crossings, handoff_slots

comptime _ROWS = 12
comptime _COLS = 3


def _x() -> List[Float32]:
    """Two groups of six rows (around 0 and around 10), columns spread by quarters: exact float32 values."""
    var x = List[Float32](capacity=_ROWS * _COLS)
    for g in range(2):  # small-loop(the two groups)
        for i in range(6):  # small-loop(six rows a group)
            for j in range(_COLS):  # small-loop(three columns)
                x.append(Float32(Float64(g * 10) + Float64(((i * (j + 1) + j) % 5) - 2) * 0.25))
    return x^


def _groups() -> List[Float32]:
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' groups)
        y.append(Float32(r // 6))
    return y^


def _plane(x: List[Float32]) -> List[Float32]:
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows: one exact plane)
        y.append(Float32(1.0 + 2.0 * Float64(x[3 * r]) - Float64(x[3 * r + 1]) + 0.5 * Float64(x[3 * r + 2])))
    return y^


def _steps(mut kw: Kw, names: List[String], handles: List[Int]) raises:
    """The steps as the C library takes them: an ESTIMATOR_LIST named steps, 'passthrough' as its handle word."""
    var words = List[Int64](capacity=len(handles))
    for i in range(len(handles)):  # small-loop(a few steps)
        words.append(Int64(handles[i]))
    var v = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, names.copy())
    for i in range(len(handles)):  # small-loop(a few steps)
        if handles[i] == SCHEMA_HANDLE_PASSTHROUGH:
            v.nested.append(SchemaNested())
            continue
        var entry = member_state_find(handles[i])
        v.nested.append(member_host_nested(entry[].plan, entry[].state, entry[].record, handles[i]))
    kw.keys.append(String("steps"))
    kw.values.append(v^)


def _rounded(values: List[Float64]) -> List[Float32]:
    """A RESULT's float64 values rounded to float32 (the next estimator's C admission of X)."""
    var out = List[Float32](capacity=len(values))
    for i in range(len(values)):  # small-loop(a check's values)
        out.append(Float32(values[i]))
    return out^


def _same(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b) or len(a) == 0:
        return False
    for i in range(len(a)):  # small-loop(a check's values)
        if a[i] != b[i]:
            return False
    return True


def _scaled(x: List[Float32]) raises -> List[Float32]:
    """StandardScaler fitted alone on X, its transform of X rounded to float32 (by hand)."""
    var scaler = pb_new0(String("StandardScaler"))
    var out = List[Float32]()
    try:
        pb_fit(scaler, x, _ROWS, _COLS, List[Float32]())
        out = _rounded(f64s(pb_call(scaler, String("transform"), x, _ROWS, _COLS)[0]))
    finally:
        pb_free(scaler)
    return out^


def _case_classifier() raises -> Bool:
    var x = _x()
    var xt = _scaled(x)
    var lr = pb_new0(String("LogisticRegression"))
    var expected = List[Float64]()
    try:
        pb_fit_labels(lr, xt, _ROWS, _COLS, _groups(), 1)
        expected = f64s(pb_call(lr, String("predict_proba"), xt, _ROWS, _COLS)[0])
    finally:
        pb_free(lr)
    var scaler = pb_new0(String("StandardScaler"))
    var clf = pb_new0(String("LogisticRegression"))
    var pipe = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("scaler"), String("clf")]
        var handles: List[Int] = [scaler, clf]
        _steps(kw, names, handles)
        pipe = pb_new(String("Pipeline"), kw)
        pb_fit_labels(pipe, x, _ROWS, _COLS, _groups(), 1)
        var got = f64s(pb_call(pipe, String("predict_proba"), x, _ROWS, _COLS)[0])
        var pred = f64s(pb_call(pipe, String("predict"), x, _ROWS, _COLS)[0])
        ok = _same(got, expected) and len(pred) == _ROWS
        for r in range(min(len(pred), _ROWS)):  # small-loop(the rows' labels)
            ok = ok and pred[r] == Float64(r // 6)
    finally:
        if pipe != 0:
            pb_free(pipe)
        pb_free(clf)
        pb_free(scaler)
    return ok


def _by_hand_linear(x: List[Float32], y: List[Float32], name: String, alpha: Float64) raises -> List[Float64]:
    """StandardScaler then `name` (LinearRegression, or Ridge with `alpha`) fitted by hand; its predict."""
    var xt = _scaled(x)
    var kw = Kw()
    if alpha > 0.0:
        kw.put_float(String("alpha"), alpha)
    var est = pb_new(name, kw)
    var out = List[Float64]()
    try:
        pb_fit(est, xt, _ROWS, _COLS, y)
        out = f64s(pb_call(est, String("predict"), xt, _ROWS, _COLS)[0])
    finally:
        pb_free(est)
    return out^


def _case_passthrough_step() raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var expected = _by_hand_linear(x, y, String("LinearRegression"), 0.0)
    var scaler = pb_new0(String("StandardScaler"))
    var lin = pb_new0(String("LinearRegression"))
    var pipe = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("skip"), String("scaler"), String("lr")]
        var handles: List[Int] = [SCHEMA_HANDLE_PASSTHROUGH, scaler, lin]
        _steps(kw, names, handles)
        pipe = pb_new(String("Pipeline"), kw)
        pb_fit(pipe, x, _ROWS, _COLS, y)
        ok = _same(f64s(pb_call(pipe, String("predict"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if pipe != 0:
            pb_free(pipe)
        pb_free(lin)
        pb_free(scaler)
    return ok


def _case_passthrough_final() raises -> Bool:
    var x = _x()
    var alone = pb_new0(String("StandardScaler"))
    var expected = List[Float64]()
    try:
        pb_fit(alone, x, _ROWS, _COLS, List[Float32]())
        expected = f64s(pb_call(alone, String("transform"), x, _ROWS, _COLS)[0])
    finally:
        pb_free(alone)
    var scaler = pb_new0(String("StandardScaler"))
    var pipe = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("scaler"), String("end")]
        var handles: List[Int] = [scaler, SCHEMA_HANDLE_PASSTHROUGH]
        _steps(kw, names, handles)
        pipe = pb_new(String("Pipeline"), kw)
        pb_fit(pipe, x, _ROWS, _COLS, List[Float32]())
        ok = _same(f64s(pb_call(pipe, String("transform"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if pipe != 0:
            pb_free(pipe)
        pb_free(scaler)
    return ok


def _case_search() raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var expected = _by_hand_linear(x, y, String("Ridge"), 0.5)
    var scaler = pb_new0(String("StandardScaler"))
    var ridge = pb_new0(String("Ridge"))
    var pipe = 0
    var gs = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("scaler"), String("ridge")]
        var handles: List[Int] = [scaler, ridge]
        _steps(kw, names, handles)
        pipe = pb_new(String("Pipeline"), kw)
        var gs_kw = Kw()
        gs_kw.put_estimator(String("estimator"), pipe)
        gs_kw.put_int(String("cv"), 2)
        gs = pb_new(String("GridSearchCV"), gs_kw)
        var alphas = List[SchemaValue]()
        alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, String("")))
        pb_grid(gs, 0, String("ridge__alpha"), alphas)
        pb_fit(gs, x, _ROWS, _COLS, y)
        ok = _same(f64s(pb_call(gs, String("predict"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if gs != 0:
            pb_free(gs)
        if pipe != 0:
            pb_free(pipe)
        pb_free(ridge)
        pb_free(scaler)
    return ok


def _case_name_refusal() raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var scaler = pb_new0(String("StandardScaler"))
    var lin = pb_new0(String("LinearRegression"))
    var pipe = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("memory"), String("lr")]
        var handles: List[Int] = [scaler, lin]
        _steps(kw, names, handles)
        pipe = pb_new(String("Pipeline"), kw)
        var words = pb_fit_refusal(pipe, x, _ROWS, _COLS, y)
        ok = words.find("ValueError: Estimator names conflict with constructor arguments: ['memory']") >= 0
    finally:
        if pipe != 0:
            pb_free(pipe)
        pb_free(lin)
        pb_free(scaler)
    return ok


def _alone_transform(name: String, x: List[Float32]) raises -> List[Float64]:
    var est = pb_new0(name)
    var out = List[Float64]()
    try:
        pb_fit(est, x, _ROWS, _COLS, List[Float32]())
        out = f64s(pb_call(est, String("transform"), x, _ROWS, _COLS)[0])
    finally:
        pb_free(est)
    return out^


def _case_union() raises -> Bool:
    """FeatureUnion([("std", StandardScaler()), ("mm", MinMaxScaler())]).fit(X).transform(X): each row the
    StandardScaler's own transform of it, then the MinMaxScaler's (each fitted alone)."""
    var x = _x()
    var a = _alone_transform(String("StandardScaler"), x)
    var b = _alone_transform(String("MinMaxScaler"), x)
    var expected = List[Float64](capacity=2 * _ROWS * _COLS)
    for r in range(_ROWS):  # small-loop(the rows: the two blocks side by side)
        for j in range(_COLS):  # small-loop(the first block's columns)
            expected.append(a[r * _COLS + j])
        for j in range(_COLS):  # small-loop(the second block's columns)
            expected.append(b[r * _COLS + j])
    var std = pb_new0(String("StandardScaler"))
    var mm = pb_new0(String("MinMaxScaler"))
    var union = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("std"), String("mm")]
        var handles: List[Int] = [std, mm]
        kw.put_estimators(String("transformer_list"), names, handles)
        union = pb_new(String("FeatureUnion"), kw)
        pb_fit(union, x, _ROWS, _COLS, List[Float32]())
        ok = _same(f64s(pb_call(union, String("transform"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if union != 0:
            pb_free(union)
        pb_free(mm)
        pb_free(std)
    return ok


def _case_ttr() raises -> Bool:
    """TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler()): by hand, the scaler fitted on y
    (one column), its transform of y rounded to float32, LinearRegression fitted on X and that y, its predict rounded
    to float32, the scaler's inverse_transform of it."""
    var x = _x()
    var y = _plane(x)
    var ys = pb_new0(String("StandardScaler"))
    var lr = pb_new0(String("LinearRegression"))
    var expected = List[Float64]()
    try:
        pb_fit(ys, y, _ROWS, 1, List[Float32]())
        var yt = _rounded(f64s(pb_call(ys, String("transform"), y, _ROWS, 1)[0]))
        pb_fit(lr, x, _ROWS, _COLS, yt)
        var p = _rounded(f64s(pb_call(lr, String("predict"), x, _ROWS, _COLS)[0]))
        expected = f64s(pb_call(ys, String("inverse_transform"), p, _ROWS, 1)[0])
    finally:
        pb_free(lr)
        pb_free(ys)
    var reg = pb_new0(String("LinearRegression"))
    var tr = pb_new0(String("StandardScaler"))
    var ttr = 0
    var ok = False
    try:
        var kw = Kw()
        kw.put_estimator(String("regressor"), reg)
        kw.put_estimator(String("transformer"), tr)
        ttr = pb_new(String("TransformedTargetRegressor"), kw)
        pb_fit(ttr, x, _ROWS, _COLS, y)
        ok = _same(f64s(pb_call(ttr, String("predict"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if ttr != 0:
            pb_free(ttr)
        pb_free(tr)
        pb_free(reg)
    return ok


def _state_notices(handle: Int) raises -> List[String]:
    """The state's warnings as a C caller reads them (capi/mojolearn_core_capi.mojo `_estimator_notice_locked`, the
    public reader, in its order): the last call's notice channel when it holds any, else nothing for a kind without
    MEMBER_CAN_NOTICES in its record's kind-exact mask, else the fit notices rendered with that mask on a copy of the
    plan. WAS (lane w90-w25-case8): `member_notices_render(entry.plan, ...)` on the kept plan, whose member carries
    capabilities 0 (core/member_route_resolve.mojo: resolved with no probe), so `member_notices_take` asked nothing
    and every state read no notice: case 8 failed on every GPU column and case 7's "no host step" read nothing."""
    var entry = member_state_find(handle)
    var out = List[String]()
    if len(entry[].record.call_notice_texts) > 0:
        for i in range(len(entry[].record.call_notice_texts)):  # small-loop(a call's notices)
            out.append(entry[].record.call_notice_texts[i].copy())
        return out^
    if (entry[].record.mask & MEMBER_CAN_NOTICES) == 0:
        return out^
    var plan = entry[].plan.copy()
    plan.member.capabilities = entry[].record.mask
    var texts = member_notices_render_named(plan, entry[].state, entry[].record)
    for i in range(texts.count()):  # small-loop(a fit's notices)
        out.append(texts.texts[i].copy())
    return out^


def _host_step_count(texts: List[String]) -> Int:
    """How many of `texts` name a host step (MEMBER_NOTICE_HOST_STEP's words, core/member_notice_text.mojo)."""
    var count = 0
    for i in range(len(texts)):  # small-loop(a fit's notices)
        if texts[i].find("on host views") >= 0:
            count += 1
    return count


def _host_step_texts(handle: Int) raises -> Int:
    """How many of the state's warnings, read as the C library's reader reads them (`_state_notices`), name a host
    step."""
    return _host_step_count(_state_notices(handle))


def _joined(texts: List[String]) -> String:
    """`texts` as one line for a failure's words."""
    var line = String("[")
    for i in range(len(texts)):  # small-loop(a fit's notices)
        line += (" | " if i > 0 else "") + texts[i]
    return line + "]"


def _on_device(handle: Int) raises -> Bool:
    """The state runs on a GPU route (the library's column)."""
    return member_state_find(handle)[].plan.route.device != DEVICE_CPU


def _ridge_pipe(x: List[Float32], y: List[Float32], device: String, mut host_steps: Int,
                mut gpu: Bool) raises -> List[Float64]:
    """Pipeline(StandardScaler, Ridge(alpha=0.5)) made on `device` ("": the library's column), fitted on (x, y): its
    predict, then score appended; `host_steps` its host-step notices, `gpu` whether it ran on a GPU route."""
    var skw = Kw()
    var rkw = Kw()
    rkw.put_float(String("alpha"), 0.5)
    if device.byte_length() > 0:
        skw.put_text(String("device"), device)
        rkw.put_text(String("device"), device)
    var scaler = pb_new(String("StandardScaler"), skw)
    var ridge = 0
    var pipe = 0
    var out = List[Float64]()
    try:
        ridge = pb_new(String("Ridge"), rkw)
        var kw = Kw()
        var names: List[String] = [String("scaler"), String("ridge")]
        var handles: List[Int] = [scaler, ridge]
        _steps(kw, names, handles)  # the Pipeline runs its steps where they were made (their routes)
        pipe = pb_new(String("Pipeline"), kw)
        pb_fit(pipe, x, _ROWS, _COLS, y)
        gpu = _on_device(scaler)  # the steps' route (the hand-off follows the steps, not the Pipeline's own)
        host_steps = _host_step_texts(pipe)
        out = f64s(pb_call(pipe, String("predict"), x, _ROWS, _COLS)[0])
        out.append(pb_score(pipe, x, _ROWS, _COLS, y))
    finally:
        if pipe != 0:
            pb_free(pipe)
        if ridge != 0:
            pb_free(ridge)
        pb_free(scaler)
    return out^


def _case_device() raises -> Bool:
    """Case 7 (module note): the hand-off chain equals the steps by hand on the column it runs, names no host step,
    and (where the binary makes a host-column state) equals the host column bit for bit."""
    var x = _x()
    var y = _plane(x)
    var expected = _by_hand_linear(x, y, String("Ridge"), 0.5)
    var host_steps = 0
    var gpu = False
    var got = _ridge_pipe(x, y, String(""), host_steps, gpu)
    if host_steps != 0:
        raise Error("the device chain names " + String(host_steps) + " host-step notices (expected none)")
    if len(got) != _ROWS + 1:
        return False
    var predicted = List[Float64](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' predictions)
        predicted.append(got[r])
    if not _same(predicted, expected):
        return False
    if not _case_classifier():  # the classifier chain of case 0, run again inside this case's counters' window
        return False
    if not gpu:
        return True
    # THE HOST COLUMN: the same Pipeline made on device='cpu', when this binary can make one there
    var cpu_steps = 0
    var cpu_gpu = True
    var on_host = List[Float64]()
    try:
        on_host = _ridge_pipe(x, y, String("cpu"), cpu_steps, cpu_gpu)
    except error:
        if String(error).find("device") >= 0:
            return True  # no host column in this binary (its library serves the GPU column only)
        raise error^
    return not cpu_gpu and cpu_steps == 0 and _same(on_host, got)


def _case_host_step() raises -> Bool:
    """Case 8 (module note): a step with no device form is NAMED on a GPU column, never on the host column; the
    answer equals the steps by hand either way."""
    var x = _x()
    var xt = _scaled(x)
    var tree = Kw()
    tree.put_text(String("algorithm"), String("kd_tree"))
    var nb = pb_new(String("RadiusNeighborsClassifier"), tree)
    var expected = List[Float64]()
    try:
        pb_fit_labels(nb, xt, _ROWS, _COLS, _groups(), 1)
        expected = f64s(pb_call(nb, String("predict_proba"), xt, _ROWS, _COLS)[0])
    finally:
        pb_free(nb)
    var scaler = pb_new0(String("StandardScaler"))
    var clf = pb_new(String("RadiusNeighborsClassifier"), tree)
    var pipe = 0
    var ok = False
    try:
        var kw = Kw()
        var names: List[String] = [String("scaler"), String("nb")]
        var handles: List[Int] = [scaler, clf]
        _steps(kw, names, handles)
        pipe = pb_new(String("Pipeline"), kw)
        pb_fit_labels(pipe, x, _ROWS, _COLS, _groups(), 1)
        var texts = _state_notices(pipe)
        var named = _host_step_count(texts)
        var gpu = _on_device(scaler)
        var nb_gpu = _on_device(clf)
        if (named < 1) if gpu else (named != 0):
            # the failure names what was expected and what the public reader gave (lane w90-w25-case8)
            raise Error("expected " + (String(">= 1 host-step notice (a GPU column)") if gpu
                        else String("no host-step notice (the host column)")) + ", read " + String(named)
                        + " of " + String(len(texts)) + " warnings " + _joined(texts) + "; steps on a GPU route: "
                        + "scaler " + String(gpu) + ", nb " + String(nb_gpu) + "; Pipeline mask has MEMBER_CAN_NOTICES "
                        + String((member_state_find(pipe)[].record.mask & MEMBER_CAN_NOTICES) != 0))
        var got = f64s(pb_call(pipe, String("predict_proba"), x, _ROWS, _COLS)[0])
        if not _same(got, expected):
            raise Error("predict_proba differs from the steps by hand (" + String(len(got)) + " values, "
                        + String(len(expected)) + " expected)")
        ok = True
    finally:
        if pipe != 0:
            pb_free(pipe)
        pb_free(clf)
        pb_free(scaler)
    return ok


def test_pipeline_cases() raises:
    comptime cases = 9
    # THE NO-DOWNLOAD ASSERTION (module note): the carrier's crossings and slots, around every case
    var crossings = handoff_crossings()
    var slots = handoff_slots()
    var probe = pb_new0(String("StandardScaler"))
    var gpu = False
    try:
        gpu = _on_device(probe)
    finally:
        pb_free(probe)
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())
    # wave34 (job 0101 "verdict 2" with no words): each case's raised words, so a raise is reported, never hidden
    var raised = List[String](length=cases, fill=String(""))
    var raised_at = Int(raised.unsafe_ptr())

    def one_case(c: Int) {imm failed_at, imm raised_at}:
        var verdict = UInt8(0)
        try:
            var ok = False
            if c == 0:
                ok = _case_classifier()
            elif c == 1:
                ok = _case_passthrough_step()
            elif c == 2:
                ok = _case_passthrough_final()
            elif c == 3:
                ok = _case_search()
            elif c == 4:
                ok = _case_name_refusal()
            elif c == 5:
                ok = _case_union()
            elif c == 6:
                ok = _case_ttr()
            elif c == 7:
                ok = _case_device()
            else:
                ok = _case_host_step()
            if not ok:
                verdict = UInt8(1)
        except error:
            verdict = UInt8(2)
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=raised_at)[c] = String(error)
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict

    host_parallelize(one_case, cases)
    var what: List[String] = [
        "Pipeline(StandardScaler, LogisticRegression).predict_proba equals the steps by hand",
        "a passthrough step is skipped: predict equals the steps by hand",
        "a passthrough final: transform is the last fitted step's own",
        "GridSearchCV over a Pipeline with a step__param grid equals the steps by hand",
        "a step named after a constructor argument is refused in scikit-learn's words",
        "FeatureUnion(StandardScaler, MinMaxScaler).transform equals each one's own transform side by side",
        "TransformedTargetRegressor(LinearRegression, StandardScaler).predict equals the steps by hand",
        "the device hand-off chain equals the steps by hand, names no host step and equals the host column",
        "a step with no device form is named a host step on a GPU column only",
    ]
    var report = String("")
    for c in range(cases):  # small-loop(the cases' verdicts: every failing case named)
        if failed[c] != UInt8(0):
            report += "\n      case " + String(c) + ": " + what[c] + " (verdict " + String(Int(failed[c])) + ")"
            if raised[c].byte_length() > 0:
                report += ": raised " + raised[c]
    require(report.byte_length() == 0, "w25 pipeline cases failed:" + report)
    _ = len(raised)
    # THE COUNTERS ARE ASSERTED IN EVERY BUILD AND FORM (module note): the hand-off counts are kept in every build, in
    # the process-wide slot the built units note into, so the units' moves are this program's counts.
    var moved = handoff_crossings() - crossings
    require(moved == 0, "no block crossed the bus between two device steps (" + String(moved)
            + " host crossings of the hand-off helper)")
    var made = handoff_slots() - slots
    if gpu:
        require(made > 0, "the device route was taken on the GPU column (" + String(made) + " hand-off slots made)")
    else:
        require(made == 0, "no hand-off slot is made on the host column (" + String(made) + " made)")
    _ = len(failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
