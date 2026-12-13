# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Embedding layer rows and the device rows that need a nested estimator (lane checks-a run 3, 2026-12-09; suite
module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests
(archive/python-tests-disaster-20261209): test_parity_embedding_device.py, test_parity_ivf_embedding.py,
test_parity_cluster_input.py, test_parity_msel.py (device rows), test_parity_device_parameter.py,
test_parity_device_write_key_object.py. Embedding through its typed wrapper (mojo_api/estimators_generated.mojo
`Embedding`: forward / backward are typed core admissions, outputs y and the tensor word).

    0  oR340 Embedding(10, 6): device is a parameter with default None
    1  oR341 / oR206 / oR257 / oR260 forward of int64 ids (2, 4) is (2, 4, 6) and each row is weight[id] (the
       definition of a lookup); backward of dy = ones gives a (10, 6) gradient whose row k is the count of k in ids
       (the definition); save / load keeps weight bytes and padding_idx, and the loaded layer's forward is the same
       gathered rows
    2  oR342 (CPU library): forward(device=True) refused (no device I/O on the CPU column)
    3  oR81 float32 ids refused (ids are integers)
    4  oR523 / oR528 a search over a member made with this column's device: best_estimator_ keeps that device and its
       vendor_used is the search's (device='cpu' is served on every column: lane dev-cpu)
    5  oR383 / oR387 device='tpu' refused at construction in the shared words, no device given reads None, for Ridge,
       AutoARIMA and ImportedTreeModel; AutoARIMA made with this column's device keeps it
    6  oR388 KernelExplainer(model, data, device=<this column's device>) runs shap_values there
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, new_refusal, made, plain, fit_y, predict64, grid_reals, every_fold, meta_state,
    is_none, same_f32, same_f64, same_bytes, blobs_x, blobs_codes, linked_device_word, pseudo, head_f32, NdArg,
    nd_i64, nd_f32, nd_absent, admit_flags, ints2, ints3,
)
from mojo_api.member import Member, Value, named_text, named_int, named_float, named_bool, named_array, f32_matrix
from mojo_api.estimators_generated import Embedding, KernelExplainer
from mojo_api.values import MemberMatrix, SchemaValue, member_used_vendor_name
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I64, MEMBER_OP_PREDICT

comptime PARITY_NN_CASES = 7


def _column_device() raises -> String:
    """The linked library's column: 'cpu' for the CPU column, else 'gpu' (lane parity-link: was the compile-time
    -D MOJOLEARN_COLUMN_CPU of a program that compiled the core in)."""
    return linked_device_word()


def _embedding() raises -> Embedding:
    """Embedding(10, 6, weight=<a fixed (10, 6) table>): the table is required (no initializer is part of the
    numeric profile; the old Python class refused a missing weight in the same words), so the old test's layer is
    made with one (box run 0090, nn rows 0-3: "weight is required; pass a table or use from_pretrained")."""
    var table = pseudo(60, 340)
    var w = List[Float64](capacity=60)
    for i in range(60):  # small-loop(the table's values, exact in float32)
        w.append(Float64(table[i]))
    return Embedding(Optional[Value](Value.integer(10)), Optional[Value](Value.integer(6)),
                     weight=Optional[List[Float64]](w^), weight_cols=6)


def _device_default() raises:
    var e = _embedding()
    require(is_none(e.member.get_param(String("device"))), "Embedding's device default is not None")


def _forward_rows(mut e: Embedding, ids: List[Int64]) raises -> List[Float64]:
    var words = List[Int64](length=2, fill=0)
    var r = e.forward(words, MemberMatrix(Int(ids.unsafe_ptr()), 2, 4, MEMBER_I64))
    _ = len(ids)
    return r.f64(String("y"))


def _lookup() raises:
    var e = _embedding()
    var ids: List[Int64] = [0, 3, 3, 9, 1, 0, 7, 3]
    var y = _forward_rows(e, ids)
    var w = e.weight()
    require(len(y) == 2 * 4 * 6 and len(w) == 60, "forward is not (2, 4, 6)")
    for i in range(8):  # small-loop(the ids)
        for c in range(6):  # small-loop(embedding dim)
            require(y[i * 6 + c] == Float64(w[Int(ids[i]) * 6 + c]), "forward row " + String(i) + " is not weight[id]")
    # w31-pa (box run 0098, nn row 1: "dy has an unexpected shape"): dy is ids' shape plus the embedding dim, (2, 4, 6)
    # (sequence/nn_graph_layer_member.mojo `_embedding_backward`), so it goes through the any-rank admission; `grad` is
    # a carried accumulator the core copies and never writes (absent here), and the gradient is the RESULT's dW
    var dy = List[Float32](length=48, fill=1.0)
    var args = List[NdArg]()
    args.append(nd_i64(ids, ints2(2, 4)))
    args.append(nd_f32(dy, ints3(2, 4, 6)))
    args.append(nd_absent())
    var words = List[Int64](length=2, fill=0)
    var flags: List[Bool] = [False, True]
    var back_r = admit_flags(e.member, MEMBER_OP_PREDICT, 1, List[String](), List[SchemaValue](), args, flags, words)
    var grad = back_r.f64(String("dW"))
    _ = len(ids)
    _ = len(dy)
    require(len(grad) == 60, "backward's dW is not (10, 6)")
    for k in range(10):  # small-loop(the table rows)
        var count = 0
        for i in range(8):  # small-loop(the ids)
            if Int(ids[i]) == k:
                count += 1
        require(grad[k * 6] == Float64(count), "gradient row " + String(k) + " is not the count of its id")
    var back = Embedding.load(e.save())
    require(same_f32(back.weight(), e.weight()), "load changed the weight bytes")
    # w49-native (job 0104 nn row 1: "attribute padding_idx is not one int64"): this layer is made with no padding row,
    # so padding_idx is None (no bytes) and the typed int getter refuses it; None is compared as stored, both sides
    var pad = e.member.attribute(String("padding_idx"))
    require(len(pad) == 0, "an Embedding made with no padding row answers padding_idx " + String(len(pad)) + " bytes")
    require(same_bytes(back.member.attribute(String("padding_idx")), pad), "load changed padding_idx")
    require(same_f64(_forward_rows(back, ids), y), "a loaded Embedding forwards other rows")


def _device_io() raises:
    if _column_device() != "cpu":
        return  # the CPU library's refusal
    var e = _embedding()
    var ids: List[Int64] = [0, 1, 2, 3, 4, 5, 6, 7]
    var words = List[Int64](length=2, fill=0)
    var problem = String("")
    try:
        _ = e.forward(words, MemberMatrix(Int(ids.unsafe_ptr()), 2, 4, MEMBER_I64), device=Optional[Bool](True))
    except err:
        problem = String(err)
    _ = len(ids)
    require(problem.byte_length() > 0, "forward(device=True) was admitted on the CPU library")


def _float_ids() raises:
    var e = _embedding()
    var ids: List[Float32] = [0.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    var words = List[Int64](length=2, fill=0)
    var problem = String("")
    try:
        _ = e.forward(words, f32_matrix(ids, 2, 4, "ids"))
    except err:
        problem = String(err)
    require(problem.byte_length() > 0, "Embedding.forward admitted float ids")


def _search_device() raises:
    var device = _column_device()
    var ridge = made(String("Ridge"), one_key("device"), one_value(named_text(device)))
    var folds = every_fold(12)
    var keys: List[String] = ["estimator", "param_grid", "cv"]
    var values = List[SchemaValue]()
    values.append(ridge.estimator_value())
    var alphas: List[Float64] = [1.0]
    values.append(grid_reals(String("alpha"), alphas))
    values.append(folds.value())
    var search = Member(String("GridSearchCV"), keys^, values^)
    var y = List[Float64](length=12, fill=0.0)
    var x = blobs_x()
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(x[i * 2]) - Float64(x[i * 2 + 1])
    fit_y(search, x, 12, 2, y, 12, 1)
    var best = meta_state(search, String("best_estimator_"), 0)
    require(best.get_param(String("device")).text == device, "best_estimator_ lost its member's device")
    require(member_used_vendor_name(best.used()[1]) == member_used_vendor_name(search.used()[1]),
            "the search's vendor_used is not best_estimator_'s")
    _ = ridge.handle
    _ = folds.member.handle


def _endog() -> SchemaValue:
    """A (1, 30) series: AutoARIMA's required `endog` (core/schema/forecast_x.json, statsmodels' form: the series is
    given at construction, refused as a missing positional argument before any other keyword is read; box run 0090,
    nn row 5)."""
    var s = pseudo(30, 383)
    var v = List[Float64](capacity=30)
    for i in range(30):  # small-loop(the series)
        v.append(Float64(i) * 0.25 + Float64(s[i]))
    return named_array(v, 30)


def _required_keys(name: String) -> List[String]:
    """The keywords `name` requires before any other: AutoARIMA's `endog`; none for the other classes."""
    var keys = List[String]()
    if name == "AutoARIMA":
        keys.append(String("endog"))
    return keys^


def _required_values(name: String) -> List[SchemaValue]:
    var values = List[SchemaValue]()
    if name == "AutoARIMA":
        values.append(_endog())
    return values^


def _device_words() raises:
    var names: List[String] = ["Ridge", "AutoARIMA", "ImportedTreeModel"]
    for k in range(3):  # small-loop(the three classes)
        var keys = _required_keys(names[k])
        var values = _required_values(names[k])
        keys.append(String("device"))
        values.append(named_text("tpu"))
        expect_words(new_refusal(names[k], keys, values), "device", names[k] + "(device='tpu')")
    var plain_ridge = plain(String("Ridge"))
    require(is_none(plain_ridge.get_param(String("device"))), "Ridge() reads a device other than None")
    var auto = made(String("AutoARIMA"), _required_keys(String("AutoARIMA")), _required_values(String("AutoARIMA")))
    require(is_none(auto.get_param(String("device"))), "AutoARIMA(endog) reads a device other than None")
    var own_keys = _required_keys(String("AutoARIMA"))
    var own_values = _required_values(String("AutoARIMA"))
    own_keys.append(String("device"))
    own_values.append(named_text(_column_device()))
    var own = made(String("AutoARIMA"), own_keys, own_values)
    require(own.get_param(String("device")).text == _column_device(), "AutoARIMA lost its own column's device")


def _explainer_device() raises:
    var x = blobs_x()
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(x[i * 2]) * 2.0
    var model = plain(String("LinearRegression"))
    fit_y(model, x, 12, 2, y, 12, 1)
    var bg = List[Float64](capacity=8)
    for i in range(8):  # small-loop(four background rows)
        bg.append(Float64(x[i]))
    var keys: List[String] = ["model", "data", "device"]
    var values = List[SchemaValue]()
    values.append(model.estimator_value())
    values.append(named_array(bg, 2))
    values.append(named_text(_column_device()))
    var ke = KernelExplainer(wrapped=Member(String("KernelExplainer"), keys^, values^))
    var x3 = head_f32(x, 6)  # rows 0-2: f32_matrix views exactly rows x cols values (box run 0098, nn row 6)
    var phi = ke.shap_values(f32_matrix(x3, 3, 2, "X")).f64(String("shap_values"))
    require(len(phi) == 6, "KernelExplainer on its own column's device did not answer (3, 2) values")
    _ = len(x)
    _ = len(x3)
    # the model's state lives through the construction that names its handle: Mojo frees a local at its last named use
    # (AGENTS.md part 6), which was estimator_value() (box run 0090, nn row 6: "state ... is not a live member state")
    _ = model.handle


def nn_case(which: Int) raises:
    if which == 0:
        _device_default()
    elif which == 1:
        _lookup()
    elif which == 2:
        _device_io()
    elif which == 3:
        _float_ids()
    elif which == 4:
        _search_device()
    elif which == 5:
        _device_words()
    else:
        _explainer_device()


def run_checks() raises:
    check_cases_serial("parity_a nn", PARITY_NN_CASES, nn_case)


def test_embedding_and_nested_devices() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
