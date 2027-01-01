# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The behaviours lane doors-meta (2026-12-09) put back into the core from the deleted doors (commit e8b04101e1), each
checked on the core function every public call reaches, in a process with no adapter; each names its fail-proof edit.

    test_codec_classed        a model file's codec refusal carries its class (D7; core/archive_member_common.mojo
                              `archive_codec_classed`): bare -> "ValueError: mojolearn: ...", "mojolearn: ..." gains
                              the class only, a classed text is kept. Fail-proof: return `text` unchanged.
    test_fit_refusal_words    a refused one-row / one-column fit's words (D8; core/fit_refusal_words.mojo): neighbors,
                              manifold (class stripped) and PLS forms; device faults, admission words and another
                              family unchanged. Fail-proof: return the error unchanged in `fit_refusal_reworded`.
    test_outlier_decode       an outlier_label that is no class decodes after the classes (D4;
                              core/outlier_label_decode.mojo): int64 classes [0, 1] with label 7 -> [0, 1, 7], TEXT
                              classes gain the label's bytes. Fail-proof: skip the append.
    test_outlier_warning_and_score  the outlier label's warning words and repr, and a composed accuracy's y holding
                              that label scored a hit (D4 audit, core/outlier_label_decode.mojo `outlier_score_codes`).
                              Fail-proof: skip the pass that sets the outlier code.
    test_kfold_sides          RidgeCV's integer cv split path (P4; x_linear/xlinear_member.mojo `_kfold_sides`): 7
                              rows, 3 folds -> test blocks [0,1,2], [3,4], [5,6], train the rest in order.
                              Fail-proof: give every fold n // k rows.
    test_lpo_unrank           LeavePOut.split_window's order (H; model_selection/split_member.mojo `_lpo_unrank`,
                              `_lpo_next`): n 4, p 2 in itertools.combinations' order, by rank and by succession.
                              Fail-proof: start `x` at 1 in `_lpo_unrank`.
    test_scorer_spec          make_scorer's resolution (P2, D9; model_selection/msel_scorer_spec.mojo): f1_score with
                              pos_label=0 is the binary F row with the given label; an unknown keyword, a bad k and
                              bad kappa weights are refusals per score (never raised); zero_division=0.5 is refused in
                              the door's words. Fail-proof: raise instead of `_refuse` for k.
Cases run in parallel by the suite's runner (independent functions, no shared state).
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from core.archive_member_common import archive_codec_classed
from core.fit_refusal_words import fit_refusal_reworded
from core.member_families import (
    MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_PLS, MEMBER_FAMILY_LINEAR,
)
from core.outlier_label_decode import (
    outlier_decode_labels, outlier_label_given, outlier_label_reprs, outlier_score_codes,
)
from core.member_notices import MEMBER_NOTICE_RADIUS_OUTLIER
from core.member_notice_text import member_notice_texts
from core.member_labels import MemberLabels
from core.member_dtypes import MEMBER_I64
from core.abi.abi_core import MemberMatrix
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT,
)
from x_linear.xlinear_member import _kfold_sides
from model_selection.split_member import _lpo_unrank, _lpo_next  # audit doors-meta H
from model_selection.msel_scorer_spec import MselScorerSpec, msel_scorer_spec_resolve


def test_codec_classed() raises:
    require(archive_codec_classed("file is not a ZIP archive") == "ValueError: mojolearn: file is not a ZIP archive",
            "a bare codec text gains the door's class and head")
    require(archive_codec_classed("mojolearn: the model bytes are short") == "ValueError: mojolearn: the model bytes "
            + "are short", "a 'mojolearn: ' text gains the class only")
    require(archive_codec_classed("NotImplementedError: unsupported ZIP extract version") == "NotImplementedError: "
            + "unsupported ZIP extract version", "a classed text is kept")


def test_fit_refusal_words() raises:
    var nb = String(fit_refusal_reworded(Error("ValueError: Expected n_neighbors <= n_samples"),
                                         MEMBER_FAMILY_NEIGHBORS, "KNeighborsClassifier", 1, 3))
    require(nb == "ValueError: KNeighborsClassifier cannot be fit on n_samples=1: ValueError: Expected n_neighbors "
            + "<= n_samples", "neighbors one-row words: got '" + nb + "'")
    var mf = String(fit_refusal_reworded(Error("ValueError: n_neighbors too large"), MEMBER_FAMILY_XDECOMP, "Isomap",
                                         4, 1))
    require(mf == "ValueError: Isomap cannot be fit on n_features=1: n_neighbors too large",
            "manifold one-column words (class stripped): got '" + mf + "'")
    var pl = String(fit_refusal_reworded(Error("n_components == 2, while 1 <= n_components <= 1 is required"),
                                         MEMBER_FAMILY_PLS, "PLSRegression", 5, 1))
    require(pl == "ValueError: PLSRegression cannot be fit on n_features=1: n_components == 2, while 1 <= "
            + "n_components <= 1 is required", "PLS words: got '" + pl + "'")
    var dev = String(fit_refusal_reworded(Error("CUDA error 700"), MEMBER_FAMILY_NEIGHBORS, "NearestNeighbors", 1, 1))
    require(dev == "CUDA error 700", "a device fault stays")
    var adm = String(fit_refusal_reworded(Error("ValueError: Input X contains NaN or infinity (NearestNeighbors)."),
                                          MEMBER_FAMILY_NEIGHBORS, "NearestNeighbors", 1, 1))
    require(adm == "ValueError: Input X contains NaN or infinity (NearestNeighbors).", "admission words stay")
    var other = String(fit_refusal_reworded(Error("ValueError: x"), MEMBER_FAMILY_LINEAR, "Ridge", 1, 1))
    require(other == "ValueError: x", "another family stays")


def test_outlier_decode() raises:
    var record = MemberSchemaRecord()
    record.keys.append(String("outlier_label"))
    record.values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, 7, String("")))
    var words: List[UInt64] = [UInt64(0), UInt64(1)]
    record.labels.append(MemberLabels(MEMBER_I64, words^))
    require(outlier_label_given(record), "a label given")
    var ext = outlier_decode_labels(record)
    require(len(ext) == 1 and ext[0].count() == 3 and Int(bitcast[DType.int64](ext[0].words[2])) == 7,
            "the label decodes after the classes")
    require(record.labels[0].count() == 2, "classes_ unchanged")
    var mf = MemberSchemaRecord()
    mf.keys.append(String("outlier_label"))
    mf.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("most_frequent")))
    require(not outlier_label_given(mf), "'most_frequent' is no given label")


def test_outlier_warning_and_score() raises:
    # audit doors-meta (doors-audit-ADDITIONS.md D4): the warning's words and label repr, and a composed accuracy's y
    # holding the label itself scored a hit (scikit-learn: y_true == predict(X))
    var record = MemberSchemaRecord()
    record.keys.append(String("outlier_label"))
    record.values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, 7, String("")))
    var words: List[UInt64] = [UInt64(0), UInt64(1)]
    record.labels.append(MemberLabels(MEMBER_I64, words^))
    var reprs = outlier_label_reprs(record, 1)
    require(len(reprs) == 1 and reprs[0] == "7", "the label's repr")
    var text = MemberSchemaRecord()
    text.keys.append(String("outlier_label"))
    text.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("zz")))
    var shown = outlier_label_reprs(text, 1)
    require(shown[0] == "'zz'", "a str label's repr: got " + shown[0])
    var notice: List[Float64] = [Float64(MEMBER_NOTICE_RADIUS_OUTLIER), 0.0, 0.0]
    var notes = member_notice_texts(notice)
    require(notes.count() == 1 and notes.texts[0].endswith(" is not in training classes. All class probabilities of "
            + "outliers will be assigned with 0.") and notes.texts[0].startswith("Outlier label "),
            "the warning's words: got " + notes.texts[0])
    var y: List[Int64] = [0, 7, 3]
    var codes: List[Int32] = [0, -1, -1]
    outlier_score_codes(record, MemberMatrix(Int(y.unsafe_ptr()), 3, 1, MEMBER_I64), "RadiusNeighborsClassifier",
                        codes)
    _ = len(y)
    require(codes[0] == 0 and codes[1] == 2 and codes[2] == -1,
            "y holding the outlier label is coded as the predict's outlier code, an unseen label stays a miss")


def test_kfold_sides() raises:
    var sides = _kfold_sides(7, 3)
    require(sides.splits() == 3, "three folds")
    require(len(sides.test[0]) == 3 and sides.test[0][0] == 0 and sides.test[0][2] == 2, "fold 0 tests rows 0..2")
    require(len(sides.test[1]) == 2 and sides.test[1][0] == 3, "fold 1 tests rows 3..4")
    require(len(sides.test[2]) == 2 and sides.test[2][1] == 6, "fold 2 tests rows 5..6")
    require(len(sides.train[1]) == 5 and sides.train[1][2] == 2 and sides.train[1][3] == 5, "fold 1 trains the rest")


def test_lpo_unrank() raises:
    # audit doors-meta H: LeavePOut's windowed splits in itertools.combinations' order (n 4, p 2: (0,1) (0,2) (0,3)
    # (1,2) (1,3) (2,3)), each rank unranked on its own and the successor walk agreeing with it
    var want: List[Int] = [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3]
    var held = List[Int](length=2, fill=0)
    var comb = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))
    for r in range(6):
        _lpo_unrank(4, 2, r, comb)
        require(comb[0] == want[2 * r] and comb[1] == want[2 * r + 1], "rank " + String(r) + " unranked")
    _lpo_unrank(4, 2, 0, comb)
    for r in range(1, 6):
        _lpo_next(4, 2, comb)
        require(comb[0] == want[2 * r] and comb[1] == want[2 * r + 1], "rank " + String(r) + " by succession")
    _ = len(held)


def _spec(metric: String) -> MselScorerSpec:
    var spec = MselScorerSpec()
    spec.metric = metric.copy()
    return spec^


def test_scorer_spec() raises:
    var pos = _spec("f1_score")
    pos.keys.append(String("pos_label"))
    pos.values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, 0, String("")))
    var r = msel_scorer_spec_resolve(pos)
    require(r.name == "f1" and r.pos_given and r.pos.integer == 0 and r.refusal.byte_length() == 0,
            "f1_score(pos_label=0): the binary F row with the given label")
    var unknown = _spec("accuracy_score")
    unknown.unknown = True
    var u = msel_scorer_spec_resolve(unknown)
    require(u.stand_in and u.refusal == "TypeError: native metric received an unexpected keyword argument",
            "an unknown keyword is a refusal per score through a stand-in row")
    var top = _spec("top_k_accuracy_score")
    top.response = String("decision_function\x1fpredict_proba")
    top.keys.append(String("k"))
    top.values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, 0, String("")))
    var t = msel_scorer_spec_resolve(top)
    require(t.refusal == "k must be a positive integer" and not t.stand_in, "k=0 refused per score")
    var kappa = _spec("cohen_kappa_score")
    kappa.keys.append(String("weights"))
    kappa.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("cubic")))
    var k = msel_scorer_spec_resolve(kappa)
    require(k.refusal == "ValueError: weights must be None, 'linear' or 'quadratic'", "kappa weights per score")
    var zd = _spec("precision_score")
    zd.keys.append(String("zero_division"))
    zd.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, String("")))
    var words = String("")
    try:
        _ = msel_scorer_spec_resolve(zd)
    except e:
        words = String(e)
    require(words.startswith("NotImplementedError: mojolearn: make_scorer(precision_score, zero_division=...) is not "
            + "served natively by a search"), "zero_division=0.5 in the door's words: got '" + words + "'")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
