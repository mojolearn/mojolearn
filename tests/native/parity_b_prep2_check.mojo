# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_prep2_suite.mojo and its wrapper
# parity_b_prep2_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""PREPROCESSING, ENCODERS, DISCRIMINANT AND NAIVE BAYES REFUSALS AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09):
the old test_prep_endpoints_p2.py (ids 369-372, 374-377, 379, 383, 384, 388, 392), test_prep_public_coverage_p1.py
(398, 402, 404, 407, 413-415) and test_prep_support_provider_boundary.py (418) rows with no successor check, driven by
name. Each refusal check names the call the old test refused; the core's words are compared where the old test matched
words, else any refusal ("ValueError" / "NotImplementedError" / "fit" words of the class the old test named).

Fixtures (the old tests' shapes, fixed spread values): X 30 x 3 and Y = (x0 > 0); X_CAT 30 x 3 of 0..2; X_GAPS = X
with column 1 NaN in every fourth row; _xy 40 x 4 with y = i % 3 shifted by 1.5 y; _cats 24 x 2 of 0..2 and 0..3.

  check_label_binarizer       [369] neg_label == pos_label refused; sparse_output=True a CSR matrix, refused with
                              neg_label=-1; [370] neg_label 3 >=
                              pos_label 0 refused (the fit form of fit_transform's refusal); [371] inverse of width 2
                              for three classes refused, unfitted inverse refused; [372] unfitted transform refused
  check_label_encoder         [374] fit [3, 5, 7]: inverse_transform [2, 0] -> [7, 3], code 9 refused; [375] an unseen
                              3, 4 refused, unfitted transform refused
  check_lda_refusals          [376] unfitted decision_function; width 3 of 4 for decision_function and transform;
                              lsqr's transform; [377] solver 'nope', svd + shrinkage 'auto', one class
  check_multilabel_binarizer  [379] sparse_output=True a CSR matrix; unfitted transform refused
  check_one_hot_refusals      [383] handle_unknown 'drop' refused; width; inverse width; unfitted transform
  check_ordinal_refusals      [384] handle_unknown 'drop'; width; an unseen category 9; inverse width; unfitted
  check_rfe_fit_transform     [388] RFE(LDA, n_features_to_select 3, step 1): fit_transform 40 x 3 == the columns
                              get_support(indices=True) names; importance_getter=5 refused at fit
  check_target_encoder_refusals [392] target_type 'ordinal'; cv=1; a y two rows short; width
  check_nb_partial_fit_refusals [398] [402] CategoricalNB and GaussianNB: no classes ("classes"), CategoricalNB's
                              negative values ("Negative"), new classes ("initial classes"), width ("features")
  check_iterative_imputer_refusals [404] unfitted transform; width ("features"); a 1-column-less X; initial_strategy
                              'nope' ("strategy")
  check_kbins_refusals        [407] NaN fit ("NaN"); unfitted transform and inverse; width ("features") of transform
                              and inverse; inverse of bin 7 ("no bin")
  check_scaler_save_load      [414] MinMaxScaler and StandardScaler: save then load transforms the same bytes;
                              [413] junk bytes refused; the other scaler's file refused by a class-checked load (the
                              missing path's FileNotFoundError is an adapter's file open: no core form)
  check_infinity_and_parameters [415] MaxAbsScaler +inf and -inf ("infinity"), IterativeImputer inf ("infinity") and
                              max_iter -1 ("max_iter"), GaussianNB var_smoothing -1 ("var_smoothing")
  check_support_unfitted      [418] VarianceThreshold and SelectKBest get_support before fit refused ("not fitted")

Not written: [373] LabelEncoder.fit of a str (a Python scalar where an array belongs: no Mojo form); [381] [393] the
univariate score functions are functions (item 2 of the RESULT).

Light: at most 40 rows; serial.
"""
from std.math import nan, inf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_new_refusal, pb_free, pb_fit, pb_fit_codes, pb_fit_codes_refusal,
    pb_fit_labels_kw, pb_partial_fit_labels, pb_fit_transform, pb_made_fit_refusal, pb_made_fit_codes_refusal,
    pb_call, pb_call_kw, pb_call_y, pb_call_y_codes, pb_call_refusal, pb_field, pb_save, pb_load, pb_load_refusal,
    pb_load_as_refusal, pb_fit_refusal, pb_fit_y_rows_refusal, pb_fit_transform_codes, f64s, det, det_x, fl, same_values, has_words, shown,
)
from native.parity_b_common import ResultArray


def _x() -> List[Float32]:
    return det_x(30, 3, 0)


def _y() -> List[Float32]:
    var x = _x()
    var y = List[Float32](capacity=30)
    for i in range(30):  # small-loop(30 rows)
        y.append(Float32(1.0) if x[i * 3] > 0.0 else Float32(0.0))
    return y^


def _x_cat() -> List[Float32]:
    var x = List[Float32](capacity=90)
    for i in range(90):  # small-loop(90 cells)
        x.append(Float32((i * 7 + i // 3) % 3))
    return x^


def _x_gaps() -> List[Float32]:
    var x = _x()
    for i in range(0, 30, 4):  # small-loop(every fourth row)
        x[i * 3 + 1] = nan[DType.float32]()
    return x^


def _cols(x: List[Float32], rows: Int, cols: Int, keep: Int) -> List[Float32]:
    """The first `keep` columns of a rows x cols fixture (a width refusal's X)."""
    var out = List[Float32](capacity=rows * keep)
    for i in range(rows):  # small-loop(a fixture's rows)
        for j in range(keep):
            out.append(x[i * cols + j])
    return out^


def _xy() -> List[Float32]:
    var x = List[Float32](capacity=160)
    for i in range(40):  # small-loop(40 rows)
        for j in range(4):  # small-loop(four features)
            x.append(Float32(det(i * 4 + j, 0) + Float64(i % 3) * 1.5))
    return x^


def _xy_codes() -> List[Int32]:
    var y = List[Int32](capacity=40)
    for i in range(40):  # small-loop(40 rows)
        y.append(Int32(i % 3))
    return y^


def _cats() -> List[Float32]:
    var c = List[Float32](capacity=48)
    for i in range(24):  # small-loop(24 rows)
        c.append(Float32((i * 5 + 1) % 3))
        c.append(Float32((i * 7 + 2) % 4))
    return c^


def _refused(said: String) -> Bool:
    return said.byte_length() > 0


# ---- LabelBinarizer / LabelEncoder [369]-[372] [374] [375]

def _y_fit_refusal(name: String, kw: Kw, y: List[Float32]) raises -> String:
    var h = 0
    try:
        h = pb_new(name, kw)
    except error:
        return String(error)
    var said = String("")
    try:
        pb_fit_labels_kw(h, List[Float32](), 0, 0, y, Kw())
    except error:
        said = String(error)
    pb_free(h)
    return said^


def _csr_is(matrix: List[ResultArray], data: List[Float64], indices: List[Float64], indptr: List[Float64],
            shape: List[Float64]) raises:
    """A sparse_output=True transform's four fields, word for word."""
    var names: List[String] = ["data", "indices", "indptr", "shape"]
    var wants = List[List[Float64]]()
    wants.append(data.copy())
    wants.append(indices.copy())
    wants.append(indptr.copy())
    wants.append(shape.copy())
    for k in range(4):  # small-loop(the four fields)
        var got = pb_field(matrix, names[k])
        ref want = wants[k]
        require(len(got) == len(want), "sparse_output=True: " + names[k] + " has " + String(len(got)) + " values")
        for i in range(len(got)):  # small-loop(a few values)
            require(got[i] == want[i], "sparse_output=True: " + names[k] + "[" + String(i) + "] is " + String(got[i]))


def check_label_binarizer() raises:
    var y: List[Float32] = [0.0, 1.0, 2.0, 1.0]
    var failures = Failures()
    failures.ran = 6
    try:
        var kw = Kw()
        kw.put_int(String("neg_label"), 1)
        kw.put_int(String("pos_label"), 1)
        require(_refused(_y_fit_refusal(String("LabelBinarizer"), kw, y)), "neg_label == pos_label fitted")
    except error:
        failures.note(String("neg_label == pos_label"), error)
    try:
        var kw = Kw()
        kw.put_bool(String("sparse_output"), True)
        # the labels 0, 1, 2, 1: one 1 a row, in the label's column
        var h = pb_new(String("LabelBinarizer"), kw)
        try:
            pb_fit_labels_kw(h, List[Float32](), 0, 0, y, Kw())
            var matrix = pb_call_y(h, String("transform"), List[Float32](), 0, 0, y, Kw())
            _csr_is(matrix, [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 1.0], [0.0, 1.0, 2.0, 3.0, 4.0], [4.0, 3.0])
        finally:
            pb_free(h)
        kw.put_int(String("neg_label"), -1)
        require(has_words(_y_fit_refusal(String("LabelBinarizer"), kw, y), "Sparse binarization is only supported with"),
                "sparse_output=True fitted with neg_label=-1")
    except error:
        failures.note(String("sparse_output"), error)
    try:
        var kw = Kw()
        kw.put_int(String("neg_label"), 3)
        kw.put_int(String("pos_label"), 0)
        var y3: List[Float32] = [0.0, 1.0, 1.0]
        require(_refused(_y_fit_refusal(String("LabelBinarizer"), kw, y3)), "neg_label 3 >= pos_label 0 fitted")
    except error:
        failures.note(String("neg_label >= pos_label"), error)
    try:
        var h = pb_new0(String("LabelBinarizer"))
        try:
            var y4: List[Float32] = [0.0, 1.0, 2.0, 2.0]
            pb_fit_labels_kw(h, List[Float32](), 0, 0, y4, Kw())
            var narrow: List[Float32] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
            require(_refused(pb_call_refusal(h, String("inverse_transform"), narrow, 4, 2)),
                    "an inverse of width 2 for three classes answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("inverse width"), error)
    try:
        var h = pb_new0(String("LabelBinarizer"))
        try:
            var eye = List[Float32](length=9, fill=Float32(0.0))
            for i in range(3):  # small-loop(3 x 3)
                eye[i * 4] = 1.0
            require(_refused(pb_call_refusal(h, String("inverse_transform"), eye, 3, 3)), "an unfitted inverse answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("unfitted inverse"), error)
    try:
        var h = pb_new0(String("LabelBinarizer"))
        try:
            var said = String("")
            try:
                var y2: List[Float32] = [0.0, 1.0]
                _ = pb_call_y(h, String("transform"), List[Float32](), 0, 0, y2, Kw())
            except error:
                said = String(error)
            require(_refused(said), "an unfitted transform answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("unfitted transform"), error)
    failures.raise_if_any(String("LabelBinarizer"))


def check_label_encoder() raises:
    var h = pb_new0(String("LabelEncoder"))
    try:
        var y: List[Float32] = [3.0, 5.0, 7.0]
        pb_fit_labels_kw(h, List[Float32](), 0, 0, y, Kw())
        var codes: List[Int32] = [2, 0]
        var back = f64s(pb_call_y_codes(h, String("inverse_transform"), codes)[0])
        require(same_values(back, fl(7.0, 3.0)), "inverse_transform [2, 0] gave " + shown(back))
        var bad: List[Int32] = [0, 9]
        var said = String("")
        try:
            _ = pb_call_y_codes(h, String("inverse_transform"), bad)
        except error:
            said = String(error)
        require(_refused(said), "code 9 answered")
        var unseen: List[Float32] = [3.0, 4.0]
        var said2 = String("")
        try:
            _ = pb_call_y(h, String("transform"), List[Float32](), 0, 0, unseen, Kw())
        except error:
            said2 = String(error)
        require(_refused(said2), "an unseen label 4 answered")
    finally:
        pb_free(h)
    var u = pb_new0(String("LabelEncoder"))
    try:
        var three: List[Float32] = [3.0]
        var said = String("")
        try:
            _ = pb_call_y(u, String("transform"), List[Float32](), 0, 0, three, Kw())
        except error:
            said = String(error)
        require(_refused(said), "an unfitted transform answered")
    finally:
        pb_free(u)


# ---- LinearDiscriminantAnalysis [376] [377]

def check_lda_refusals() raises:
    var x = _xy()
    var y = _xy_codes()
    var failures = Failures()
    failures.ran = 6
    try:
        var h = pb_new0(String("LinearDiscriminantAnalysis"))
        try:
            require(_refused(pb_call_refusal(h, String("decision_function"), x, 40, 4)), "unfitted decision_function")
        finally:
            pb_free(h)
    except error:
        failures.note(String("unfitted"), error)
    try:
        var h = pb_new0(String("LinearDiscriminantAnalysis"))
        try:
            pb_fit_codes(h, x, 40, 4, y, 3)
            var narrow = _cols(x, 40, 4, 3)
            require(_refused(pb_call_refusal(h, String("decision_function"), narrow, 40, 3)), "decision_function width")
            require(_refused(pb_call_refusal(h, String("transform"), narrow, 40, 3)), "transform width")
        finally:
            pb_free(h)
    except error:
        failures.note(String("width"), error)
    try:
        var kw = Kw()
        kw.put_text(String("solver"), String("lsqr"))
        var h = pb_new(String("LinearDiscriminantAnalysis"), kw)
        try:
            pb_fit_codes(h, x, 40, 4, y, 3)
            require(_refused(pb_call_refusal(h, String("transform"), x, 40, 4)), "lsqr transform answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("lsqr transform"), error)
    try:
        var kw = Kw()
        kw.put_text(String("solver"), String("nope"))
        require(_refused(pb_made_fit_codes_refusal(String("LinearDiscriminantAnalysis"), kw, x, 40, 4, y, 3)),
                "solver 'nope' fitted")
    except error:
        failures.note(String("solver nope"), error)
    try:
        var kw = Kw()
        kw.put_text(String("solver"), String("svd"))
        kw.put_text(String("shrinkage"), String("auto"))
        require(_refused(pb_made_fit_codes_refusal(String("LinearDiscriminantAnalysis"), kw, x, 40, 4, y, 3)),
                "svd + shrinkage fitted")
    except error:
        failures.note(String("svd shrinkage"), error)
    try:
        var zeros = List[Int32](length=40, fill=Int32(0))
        require(_refused(pb_made_fit_codes_refusal(String("LinearDiscriminantAnalysis"), Kw(), x, 40, 4, zeros, 1)),
                "one class fitted")
    except error:
        failures.note(String("one class"), error)
    failures.raise_if_any(String("LDA refusals"))


# ---- MultiLabelBinarizer [379]

def check_multilabel_binarizer() raises:
    # rows [[1, 2], [3], [1]]: X the per-row counts, y the labels row after row (the schema's ragged form)
    var counts: List[Float32] = [2.0, 1.0, 1.0]
    var labels: List[Float32] = [1.0, 2.0, 3.0, 1.0]
    var kw = Kw()
    kw.put_bool(String("sparse_output"), True)
    # the classes are 1, 2, 3: the rows' ones in the columns 0 and 1, 2, 0
    var sparse = pb_new(String("MultiLabelBinarizer"), kw)
    try:
        pb_fit_labels_kw(sparse, counts, 3, 1, labels, Kw())
        var matrix = pb_call_y(sparse, String("transform"), counts, 3, 1, labels, Kw())
        _csr_is(matrix, [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 0.0], [0.0, 2.0, 3.0, 4.0], [3.0, 3.0])
    finally:
        pb_free(sparse)
    var h = pb_new0(String("MultiLabelBinarizer"))
    try:
        var said2 = String("")
        try:
            _ = pb_call_y(h, String("transform"), counts, 3, 1, labels, Kw())
        except error:
            said2 = String(error)
        require(_refused(said2), "an unfitted transform answered")
    finally:
        pb_free(h)


# ---- encoders [383] [384] [392]

def _encoder_refusals(name: String, unseen: Bool) raises:
    var c = _cats()
    var failures = Failures()
    failures.ran = 3
    try:
        var kw = Kw()
        kw.put_text(String("handle_unknown"), String("drop"))
        require(_refused(pb_made_fit_refusal(name, kw, c, 24, 2, List[Float32]())), "handle_unknown='drop' fitted")
    except error:
        failures.note(String("handle_unknown drop"), error)
    try:
        var h = pb_new0(name)
        try:
            pb_fit(h, c, 24, 2, List[Float32]())
            require(_refused(pb_call_refusal(h, String("transform"), _cols(c, 24, 2, 1), 24, 1)), "width 1 answered")
            if unseen:
                var nine: List[Float32] = [9.0, 0.0]
                require(_refused(pb_call_refusal(h, String("transform"), nine, 1, 2)), "category 9 answered")
            var wrong = List[Float32](length=6, fill=Float32(0.0))
            var width = 3 if unseen else 2
            require(_refused(pb_call_refusal(h, String("inverse_transform"), wrong, 6 // width, width)),
                    "an inverse of the wrong width answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("width / unseen / inverse"), error)
    try:
        var h = pb_new0(name)
        try:
            require(_refused(pb_call_refusal(h, String("transform"), c, 24, 2)), "an unfitted transform answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("unfitted"), error)
    failures.raise_if_any(name + " refusals")


def check_one_hot_refusals() raises:
    _encoder_refusals(String("OneHotEncoder"), False)


def check_ordinal_refusals() raises:
    _encoder_refusals(String("OrdinalEncoder"), True)


def check_target_encoder_refusals() raises:
    var c = _cats()
    var y = List[Float32](capacity=24)
    for i in range(24):  # small-loop(24 rows)
        y.append(Float32(i % 2))
    var failures = Failures()
    failures.ran = 4
    try:
        var kw = Kw()
        kw.put_text(String("target_type"), String("ordinal"))
        require(_refused(pb_made_fit_refusal(String("TargetEncoder"), kw, c, 24, 2, y)), "target_type 'ordinal'")
    except error:
        failures.note(String("target_type"), error)
    try:
        var kw = Kw()
        kw.put_int(String("cv"), 1)
        var said = String("")
        var h = pb_new(String("TargetEncoder"), kw)
        try:
            _ = pb_fit_transform(h, c, 24, 2, y, 2)
        except error:
            said = String(error)
        pb_free(h)
        require(_refused(said), "cv=1 fit_transform answered")
    except error:
        failures.note(String("cv=1"), error)
    try:
        var short = List[Float32](capacity=22)
        for i in range(22):  # small-loop(22 rows)
            short.append(y[i])
        var h = pb_new0(String("TargetEncoder"))
        var said = String("")
        try:
            said = pb_fit_y_rows_refusal(h, c, 24, 2, short)
        finally:
            pb_free(h)
        require(_refused(said), "a y two rows short fitted")
    except error:
        failures.note(String("short y"), error)
    try:
        var h = pb_new0(String("TargetEncoder"))
        try:
            pb_fit(h, c, 24, 2, y)
            require(_refused(pb_call_refusal(h, String("transform"), _cols(c, 24, 2, 1), 24, 1)), "width 1 answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("width"), error)
    failures.raise_if_any(String("TargetEncoder refusals"))


# ---- RFE [388]

def check_rfe_fit_transform() raises:
    var x = List[Float32](capacity=240)
    for i in range(40):  # small-loop(40 rows)
        for j in range(6):  # small-loop(six features)
            x.append(Float32(det(i * 6 + j, 0) + Float64(i % 3) * 1.5))
    var y = _xy_codes()
    var lda = pb_new0(String("LinearDiscriminantAnalysis"))
    var h = 0
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), lda)
        kw.put_int(String("n_features_to_select"), 3)
        kw.put_int(String("step"), 1)
        h = pb_new(String("RFE"), kw)
        var z = pb_fit_transform_codes(h, x, 40, 6, y, 3, 3)
        # RFE's get_support(indices=True) is the core method get_support_indices (core/schema/ensemble_select.json
        # python_flags: the flag picks the method, it is no keyword of get_support's)
        var keep = f64s(pb_call(h, String("get_support_indices"), List[Float32](), 0, 0)[0])
        require(len(keep) == 3, "get_support(indices=True) holds " + String(len(keep)))
        for i in range(40):  # small-loop(40 rows)
            for k in range(3):
                require(z[i * 3 + k] == Float64(x[i * 6 + Int(keep[k])]), "fit_transform is not X[:, support]")
    finally:
        if h != 0:
            pb_free(h)
        pb_free(lda)
    var lda2 = pb_new0(String("LinearDiscriminantAnalysis"))
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), lda2)
        kw.put_int(String("importance_getter"), 5)
        var said = pb_made_fit_codes_refusal(String("RFE"), kw, x, 40, 6, y, 3)
        require(_refused(said), "importance_getter=5 fitted")
    finally:
        pb_free(lda2)


# ---- naive Bayes partial_fit [398] [402]

def _classes() -> Kw:
    var kw = Kw()
    kw.put_numbers(String("classes"), fl(0.0, 1.0))
    return kw^


def _pf_refusal(h: Int, x: List[Float32], rows: Int, cols: Int, y: List[Float32], kw: Kw) raises -> String:
    try:
        pb_partial_fit_labels(h, x, rows, cols, y, kw)
    except error:
        return String(error)
    return String("")


def _nb_partial_fit(name: String, x: List[Float32]) raises:
    var y = _y()
    var y5 = List[Float32](capacity=30)
    for i in range(30):  # small-loop(30 rows)
        y5.append(y[i] + 5.0)
    var failures = Failures()
    failures.ran = 4
    try:
        var h = pb_new0(name)
        try:
            var said = _pf_refusal(h, x, 30, 3, y, Kw())
            require(has_words(said, "classes"), "no classes: '" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("no classes"), error)
    if name == "CategoricalNB":
        try:
            var neg = List[Float32](capacity=90)
            for i in range(90):  # small-loop(90 cells)
                neg.append(-x[i] - 1.0)
            var h = pb_new0(name)
            try:
                var said = _pf_refusal(h, neg, 30, 3, y, _classes())
                require(has_words(said, "Negative"), "negative values: '" + said + "'")
            finally:
                pb_free(h)
        except error:
            failures.note(String("negative"), error)
    try:
        var h = pb_new0(name)
        try:
            pb_partial_fit_labels(h, x, 30, 3, y, _classes())
            var said = _pf_refusal(h, x, 30, 3, y5, Kw())
            require(has_words(said, "initial classes"), "new classes: '" + said + "'")
            var said2 = _pf_refusal(h, _cols(x, 30, 3, 2), 30, 2, y, Kw())
            require(has_words(said2, "features"), "width: '" + said2 + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("started"), error)
    failures.raise_if_any(name + " partial_fit refusals")


def check_nb_partial_fit_refusals() raises:
    var failures = Failures()
    failures.ran = 2
    try:
        _nb_partial_fit(String("CategoricalNB"), _x_cat())
    except error:
        failures.note(String("CategoricalNB"), error)
    try:
        _nb_partial_fit(String("GaussianNB"), _x())
    except error:
        failures.note(String("GaussianNB"), error)
    failures.raise_if_any(String("naive Bayes partial_fit"))


# ---- IterativeImputer [404], KBinsDiscretizer [407]

def check_iterative_imputer_refusals() raises:
    var g = _x_gaps()
    var failures = Failures()
    failures.ran = 4
    try:
        var h = pb_new0(String("IterativeImputer"))
        try:
            require(_refused(pb_call_refusal(h, String("transform"), g, 30, 3)), "an unfitted transform answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("unfitted"), error)
    try:
        var kw = Kw()
        kw.put_int(String("random_state"), 0)
        var h = pb_new(String("IterativeImputer"), kw)
        try:
            pb_fit(h, g, 30, 3, List[Float32]())
            var said = pb_call_refusal(h, String("transform"), _cols(g, 30, 3, 2), 30, 2)
            require(has_words(said, "features"), "width: '" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("width"), error)
    try:
        var col = _cols(g, 30, 3, 1)
        var h = pb_new0(String("IterativeImputer"))
        try:
            # the old 1-D X: the core's one-column form fits a single feature, so the refusal of a 1-D array is the
            # adapter's rank admission; the core's own answer for a 0-column X is the refusal
            require(_refused(pb_fit_refusal(h, col, 30, 0, List[Float32]())), "a 0-column X fitted")
        finally:
            pb_free(h)
    except error:
        failures.note(String("no features"), error)
    try:
        var kw = Kw()
        kw.put_text(String("initial_strategy"), String("nope"))
        var said = pb_made_fit_refusal(String("IterativeImputer"), kw, g, 30, 3, List[Float32]())
        require(has_words(said, "strategy"), "initial_strategy 'nope': '" + said + "'")
    except error:
        failures.note(String("initial_strategy"), error)
    failures.raise_if_any(String("IterativeImputer refusals"))


def check_kbins_refusals() raises:
    var x = _x()
    var failures = Failures()
    failures.ran = 3
    try:
        var with_nan = _x()
        for i in range(90):  # small-loop(90 cells)
            if with_nan[i] > 0.5:
                with_nan[i] = nan[DType.float32]()
        var said = pb_made_fit_refusal(String("KBinsDiscretizer"), Kw(), with_nan, 30, 3, List[Float32]())
        require(has_words(said, "NaN"), "a NaN fit: '" + said + "'")
    except error:
        failures.note(String("NaN fit"), error)
    try:
        var h = pb_new0(String("KBinsDiscretizer"))
        try:
            require(_refused(pb_call_refusal(h, String("transform"), x, 30, 3)), "an unfitted transform answered")
            require(_refused(pb_call_refusal(h, String("inverse_transform"), x, 30, 3)), "an unfitted inverse answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("unfitted"), error)
    try:
        var kw = Kw()
        kw.put_int(String("n_bins"), 3)
        kw.put_text(String("encode"), String("ordinal"))
        var h = pb_new(String("KBinsDiscretizer"), kw)
        try:
            pb_fit(h, x, 30, 3, List[Float32]())
            var said = pb_call_refusal(h, String("transform"), _cols(x, 30, 3, 2), 30, 2)
            require(has_words(said, "features"), "transform width: '" + said + "'")
            var t = f64s(pb_call(h, String("transform"), x, 30, 3)[0])
            var t32 = List[Float32](capacity=90)
            for i in range(90):  # small-loop(90 cells)
                t32.append(Float32(t[i]))
            var said2 = pb_call_refusal(h, String("inverse_transform"), _cols(t32, 30, 3, 2), 30, 2)
            require(has_words(said2, "features"), "inverse width: '" + said2 + "'")
            var sevens = List[Float32](length=90, fill=Float32(7.0))
            var said3 = pb_call_refusal(h, String("inverse_transform"), sevens, 30, 3)
            require(has_words(said3, "no bin"), "bin 7: '" + said3 + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("fitted"), error)
    failures.raise_if_any(String("KBinsDiscretizer refusals"))


# ---- scaler save / load [413] [414]

def check_scaler_save_load() raises:
    var x = _x()
    var names: List[String] = ["MinMaxScaler", "StandardScaler"]
    for k in range(2):  # small-loop(two scalers)
        var h = pb_new0(names[k])
        var loaded = 0
        try:
            pb_fit(h, x, 30, 3, List[Float32]())
            var bytes = pb_save(h)
            loaded = pb_load(bytes)
            require(same_values(f64s(pb_call(loaded, String("transform"), x, 30, 3)[0]),
                                f64s(pb_call(h, String("transform"), x, 30, 3)[0])),
                    names[k] + ": the loaded scaler transforms other bytes")
            var other = names[1 - k]
            var said = pb_load_as_refusal(bytes, other)
            require(_refused(said), names[k] + "'s file loaded as " + other)
        finally:
            pb_free(h)
            if loaded != 0:
                pb_free(loaded)
    var junk: List[UInt8] = [110, 111, 116, 32, 97, 110, 32, 110, 112, 122]  # "not an npz"
    require(_refused(pb_load_refusal(junk)), "junk bytes loaded")


# ---- infinities and parameters [415]

def check_infinity_and_parameters() raises:
    var failures = Failures()
    failures.ran = 5
    var x_inf = _x()
    x_inf[3 * 3 + 2] = inf[DType.float32]()
    try:
        var said = String("")
        var h = pb_new0(String("MaxAbsScaler"))
        try:
            _ = pb_fit_transform(h, x_inf, 30, 3, List[Float32](), 3)
        except error:
            said = String(error)
        pb_free(h)
        require(has_words(said, "infinity"), "MaxAbsScaler +inf: '" + said + "'")
    except error:
        failures.note(String("MaxAbsScaler +inf"), error)
    try:
        var neg = List[Float32](capacity=90)
        for i in range(90):  # small-loop(90 cells)
            neg.append(-x_inf[i])
        var said = pb_made_fit_refusal(String("MaxAbsScaler"), Kw(), neg, 30, 3, List[Float32]())
        require(has_words(said, "infinity"), "MaxAbsScaler -inf: '" + said + "'")
    except error:
        failures.note(String("MaxAbsScaler -inf"), error)
    try:
        var g = _x_gaps()
        g[3 * 3 + 2] = inf[DType.float32]()
        var said = pb_made_fit_refusal(String("IterativeImputer"), Kw(), g, 30, 3, List[Float32]())
        require(has_words(said, "infinity"), "IterativeImputer inf: '" + said + "'")
    except error:
        failures.note(String("IterativeImputer inf"), error)
    try:
        var kw = Kw()
        kw.put_int(String("max_iter"), -1)
        var said = pb_made_fit_refusal(String("IterativeImputer"), kw, _x_gaps(), 30, 3, List[Float32]())
        require(has_words(said, "max_iter"), "max_iter -1: '" + said + "'")
    except error:
        failures.note(String("max_iter"), error)
    try:
        var kw = Kw()
        kw.put_float(String("var_smoothing"), -1.0)
        var codes = List[Int32](capacity=30)
        var y = _y()
        for i in range(30):  # small-loop(30 rows)
            codes.append(Int32(Int(y[i])))
        var said = pb_made_fit_codes_refusal(String("GaussianNB"), kw, _x(), 30, 3, codes, 2)
        require(has_words(said, "var_smoothing"), "var_smoothing -1: '" + said + "'")
    except error:
        failures.note(String("var_smoothing"), error)
    failures.raise_if_any(String("infinity and parameter refusals"))


# ---- get_support before fit [418]

def check_support_unfitted() raises:
    var names: List[String] = ["VarianceThreshold", "SelectKBest"]
    for k in range(2):  # small-loop(two selectors)
        var h = pb_new0(names[k])
        try:
            var said = String("")
            try:
                _ = pb_call(h, String("get_support"), List[Float32](), 0, 0)
            except error:
                said = String(error)
            require(has_words(said, "not fitted"), names[k] + " get_support before fit: '" + said + "'")
        finally:
            pb_free(h)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 14
    try:
        check_label_binarizer()
    except error:
        failures.note(String("label_binarizer"), error)
    try:
        check_label_encoder()
    except error:
        failures.note(String("label_encoder"), error)
    try:
        check_lda_refusals()
    except error:
        failures.note(String("lda_refusals"), error)
    try:
        check_multilabel_binarizer()
    except error:
        failures.note(String("multilabel_binarizer"), error)
    try:
        check_one_hot_refusals()
    except error:
        failures.note(String("one_hot_refusals"), error)
    try:
        check_ordinal_refusals()
    except error:
        failures.note(String("ordinal_refusals"), error)
    try:
        check_target_encoder_refusals()
    except error:
        failures.note(String("target_encoder_refusals"), error)
    try:
        check_rfe_fit_transform()
    except error:
        failures.note(String("rfe_fit_transform"), error)
    try:
        check_nb_partial_fit_refusals()
    except error:
        failures.note(String("nb_partial_fit_refusals"), error)
    try:
        check_iterative_imputer_refusals()
    except error:
        failures.note(String("iterative_imputer_refusals"), error)
    try:
        check_kbins_refusals()
    except error:
        failures.note(String("kbins_refusals"), error)
    try:
        check_scaler_save_load()
    except error:
        failures.note(String("scaler_save_load"), error)
    try:
        check_infinity_and_parameters()
    except error:
        failures.note(String("infinity_and_parameters"), error)
    try:
        check_support_unfitted()
    except error:
        failures.note(String("support_unfitted"), error)
    failures.raise_if_any(String("parity_b prep2"))


def test_label_binarizer() raises:
    check_label_binarizer()


def test_label_encoder() raises:
    check_label_encoder()


def test_lda_refusals() raises:
    check_lda_refusals()


def test_multilabel_binarizer() raises:
    check_multilabel_binarizer()


def test_one_hot_refusals() raises:
    check_one_hot_refusals()


def test_ordinal_refusals() raises:
    check_ordinal_refusals()


def test_target_encoder_refusals() raises:
    check_target_encoder_refusals()


def test_rfe_fit_transform() raises:
    check_rfe_fit_transform()


def test_nb_partial_fit_refusals() raises:
    check_nb_partial_fit_refusals()


def test_iterative_imputer_refusals() raises:
    check_iterative_imputer_refusals()


def test_kbins_refusals() raises:
    check_kbins_refusals()


def test_scaler_save_load() raises:
    check_scaler_save_load()


def test_infinity_and_parameters() raises:
    check_infinity_and_parameters()


def test_support_unfitted() raises:
    check_support_unfitted()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
