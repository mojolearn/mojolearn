// SPDX-License-Identifier: Apache-2.0
//
// Hand tests of the C++ runtime (cpp/include/mojolearn/mojolearn.hpp) over the linked core library: handle release,
// moves and double frees, the error text and kind, a view versus a copy (the core casts once; the same bits from
// either form), outputs into the caller's own buffers (in place, wider, column-major), named values and nested
// estimators as the core takes them, numeric class labels, TEXT class labels (fit, predict_text, score, save /
// restore), output sizes from the core (a query method, a fit output), the length protocol, two threads, and the
// generated classes' calls.
//
// PARALLEL PLAN: one process of a few small fits (well under a second); ctest runs it beside the conformance shards.
// The threads case runs two fits at once to show the core's process-wide lock serializes them; it is not a parallel speed-up.
#include <cmath>
#include <cstdint>
#include <cstdio>  // std::remove(path) (audit-a3-cpp: libc++ does not promise it through another header)
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "check.hpp"
#include "mojolearn/estimators.hpp"
#include "mojolearn/functions.hpp"

// the one shared case file's C reader (lane thin2-g1, Layer 3: conformance_generated.hpp is gone)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "tests/conformance_reader.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#ifndef MOJOLEARN_CASES_FILE
#define MOJOLEARN_CASES_FILE "src/capi/tests/conformance.cases"
#endif

using mojolearn::Error;
using mojolearn::Input;
using mojolearn::Keywords;
using mojolearn::Layout;
using mojolearn::Matrix;
using mojolearn::MatrixView;
using mojolearn::Output;
using mojolearn::Value;

namespace {

// Two well separated groups of six rows, three features (the conformance "shared" fixture's shape).
constexpr std::int64_t kRows = 12;
constexpr std::int64_t kCols = 3;
const std::vector<float> kX = {-0.25f, 0.0f,  0.25f, 0.0f,  0.25f, -0.25f, 0.25f, -0.25f, 0.0f,
                               -0.25f, 0.25f, 0.0f,  0.0f,  -0.25f, 0.25f, 0.25f, 0.0f,  -0.25f,
                               9.75f,  10.0f, 10.25f, 10.0f, 10.25f, 9.75f, 10.25f, 9.75f, 10.0f,
                               9.75f,  10.25f, 10.0f, 10.0f, 9.75f, 10.25f, 10.25f, 10.0f, 9.75f};
const std::vector<double> kY = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

// A freed handle is refused by the state table (core/member_state_table.mojo: a stale generation, in words). The probe
// is the state's capability mask (capi/mojolearn_core.h mojolearn_member_capabilities), which a live state answers
// fitted or not; mojolearn_member_shape is refused for every UNFITTED state too, so it cannot tell live from freed.
bool freed(std::int64_t family, std::int64_t handle) {
    std::int64_t mask = 0;
    return mojolearn_member_capabilities(family, handle, &mask, nullptr, nullptr) != 0;
}

void ownership() {
    static_assert(!std::is_copy_constructible_v<mojolearn::KMeans>, "a model is never copied");
    static_assert(!std::is_copy_assignable_v<mojolearn::KMeans>, "a model is never copied");
    static_assert(std::is_nothrow_move_constructible_v<mojolearn::KMeans>, "a model moves");
    static_assert(std::is_nothrow_move_assignable_v<mojolearn::KMeans>, "a model moves");
    static_assert(!std::is_copy_constructible_v<mojolearn::Estimator>, "a model is never copied");

    // the destructor frees the state
    std::int64_t handle = 0, family = 0;
    {
        mojolearn::KMeans km;
        handle = km.handle();
        family = km.member_family();
        CHECK(km.valid() && handle != 0);
        CHECK(!freed(family, handle));
    }
    CHECK(freed(family, handle));

    // a moved-from model is empty; the moved-to one owns the state
    mojolearn::KMeans a;
    const std::int64_t ha = a.handle();
    mojolearn::KMeans b(std::move(a));
    CHECK(!a.valid() && a.handle() == 0);
    CHECK(b.handle() == ha);
    check::expect_error(__LINE__, [&] { (void)a.fitted_digest(); },
                        "RuntimeError: this KMeans has been closed",
                        "a moved-from model refuses calls");

    // move assignment frees the old state of its target
    mojolearn::KMeans c;
    const std::int64_t hc = c.handle();
    c = std::move(b);
    CHECK(c.handle() == ha && !b.valid());
    CHECK(freed(family, hc));

    // reset twice, then the destructor: one free only; freeing handle 0 is nothing
    c.release();
    c.release();
    CHECK(!c.valid());
    CHECK(freed(family, ha));
    CHECK(mojolearn_member_free(family, 0) == 0);

    // the generic estimator keeps its own name through moves
    mojolearn::Estimator e("StandardScaler");
    mojolearn::Estimator f(std::move(e));
    CHECK(std::string(f.estimator_name()) == "StandardScaler");
    CHECK(std::string(e.estimator_name()).empty() || std::string(e.estimator_name()) == "StandardScaler");
}

/// KMeans' refusal case from the one case file ($MOJOLEARN_CASES, else src/capi/tests/conformance.cases): its param,
/// value (a None, str, int, float or bool, read as its kind), stage and whole text; false when the file holds none.
bool kmeans_refusal(std::string &param, Value &value, std::string &stage, std::string &text) {
    cr_file f;
    if (!cr_open(&f, MOJOLEARN_CASES_FILE)) return false;
    cr_record r;
    bool found = false;
    while (!found && cr_next(&f, &r)) {
        const char *name = r.kind == 'E' ? cr_str(&r, cr_get(&r, r.root, "name")) : nullptr;
        const std::int64_t at = cr_get(&r, r.root, "refusal");
        if (name != nullptr && std::string(name) == "KMeans" && cr_kind(&r, at) == 'o') {
            const char *kind_text = cr_str(&r, cr_get(&r, at, "kind"));
            const std::string kind = kind_text != nullptr ? kind_text : "";
            const std::int64_t v = cr_get(&r, at, "value");
            const char vk = cr_kind(&r, v);
            found = true;
            if (kind == "None") {
                value = Value();
            } else if (kind == "str" && vk == 's') {
                value = Value(std::string(cr_str(&r, v)));
            } else if (kind == "int" && vk == 'i') {
                value = Value(cr_int(&r, v));
            } else if (kind == "float" && (vk == 'd' || vk == 'i')) {
                value = Value(cr_num(&r, v));
            } else if (kind == "bool" && (vk == 't' || vk == 'f')) {
                value = Value(vk == 't');
            } else {
                found = false;
            }
            const char *p = cr_str(&r, cr_get(&r, at, "param"));
            const char *s = cr_str(&r, cr_get(&r, at, "stage"));
            const char *t = cr_str(&r, cr_get(&r, at, "text"));
            param = p != nullptr ? p : "";
            stage = s != nullptr ? s : "";
            text = t != nullptr ? t : "";
        }
        cr_free(&r);
    }
    cr_close(&f);
    return found;
}

void errors() {
    CHECK(Error("ValueError: x must be positive").kind() == "ValueError");
    CHECK(Error("mojolearn core: no class word").kind().empty());
    CHECK(Error("no separator").kind().empty());
    // a refusal's FIELDS (core/refusal_fields.mojo; gaps-core FOR 3: UnsupportedModel's source): the trailing
    // "\n@name: value" lines leave what() and are fields; a message's own continuation lines stay
    {
        const Error e("UnsupportedModel: cannot import\n  op Foo\n@source: /tmp/m.onnx\n@kind: onnx");
        CHECK(std::string(e.what()) == "UnsupportedModel: cannot import\n  op Foo");
        CHECK(e.field("source") == "/tmp/m.onnx" && e.fields().size() == 2 && e.fields()[0].first == "source");
        CHECK(e.kind() == "UnsupportedModel" && Error("ValueError: bad").fields().empty());
    }
    // the core's text, whole, as Python raises it (r/mojolearn/tests/testthat/test-conformance.R asserts the same)
    const std::string text = "TypeError: StandardScaler.__init__() got an unexpected keyword argument 'with_maen'";
    try {
        mojolearn::Estimator m("StandardScaler", Keywords{{"with_maen", false}});
        check::fail(__LINE__, "an unknown constructor keyword was not refused");
    } catch (const Error &e) {
        CHECK(std::string(e.what()) == text);
        CHECK(e.kind() == "TypeError");
        CHECK(e.code() != 0);
    }
    // a value of the wrong kind travels as given and the core refuses it at its stage with the WHOLE text of the
    // conformance table (src/capi/tests/conformance.cases, KMeans' refusal case), never a substring
    std::string param, stage, refusal;
    Value value;
    const bool found = kmeans_refusal(param, value, stage, refusal);
    CHECK(found);
    if (!found) return;
    const Keywords bad{{param, value}};
    if (stage == "construct") {
        check::expect_error(__LINE__, [&] { mojolearn::Estimator m("KMeans", bad); }, refusal,
                            "KMeans' construct refusal, whole");
    } else {
        check::expect_error(
            __LINE__,
            [&] {
                mojolearn::Estimator m("KMeans", bad);
                m.fit(Input(kX.data(), kRows, kCols));
            },
            refusal, "KMeans' fit refusal, whole");
    }
}

void views_and_copies() {
    // an Input is the caller's pointer: nothing is copied
    const Input v(kX);
    CHECK(v.data() == static_cast<const void *>(kX.data()));
    CHECK(v.rank() == 1 && v.rows() == kRows * kCols && v.dtype() == MOJOLEARN_DTYPE_F32);
    const MatrixView<const float> view(kX, kRows, kCols);
    const Input x(view);
    CHECK(x.data() == static_cast<const void *>(kX.data()) && x.rows() == kRows && x.cols() == kCols);
    check::expect_error(__LINE__, [&] { (void)MatrixView<const float>(kX, 5, 5); },
                        "ValueError: mojolearn: a buffer of 36 elements viewed as 5 x 5", "a view larger than its buffer");

    // the same values as float32 row-major (read as they are) and as float64 column-major (cast once by the core):
    // the same bits out
    std::vector<double> col_major(static_cast<std::size_t>(kRows * kCols));
    for (std::int64_t i = 0; i < kRows; ++i) {
        for (std::int64_t j = 0; j < kCols; ++j) {
            col_major[static_cast<std::size_t>(i + j * kRows)] = kX[static_cast<std::size_t>(i * kCols + j)];
        }
    }
    const Input x64(col_major.data(), kRows, kCols, Layout::column_major);
    CHECK(x64.dtype() == (MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR));
    mojolearn::LinearRegression a, b;
    a.fit(x, kY);
    b.fit(x64, kY);
    const Matrix<float> pa = a.predict(x);
    const Matrix<float> pb = b.predict(x64);
    CHECK(pa.size() == kRows && pb.size() == kRows);
    CHECK(std::memcmp(pa.data(), pb.data(), static_cast<std::size_t>(pa.size()) * sizeof(float)) == 0);

    // outputs into the caller's own buffers: in place, wider, column-major
    mojolearn::StandardScaler s;
    s.fit(x);
    const Matrix<float> t = s.transform(x);
    CHECK(t.rows() == kRows && t.cols() == kCols);
    std::vector<float> buf = kX;
    s.transform(Input(buf.data(), kRows, kCols), Output(buf.data(), kRows, kCols));  // in place: X's own buffer
    CHECK(std::memcmp(buf.data(), t.data(), buf.size() * sizeof(float)) == 0);
    const Matrix<double> wide = s.transform<double>(x);
    bool same = true;
    for (std::int64_t k = 0; k < t.size(); ++k) same = same && wide[k] == static_cast<double>(t[k]);
    CHECK(same);
    std::vector<double> cm(static_cast<std::size_t>(kRows * kCols));
    s.transform(x, MatrixView<double>(cm.data(), kRows, kCols, Layout::column_major));
    same = true;
    for (std::int64_t i = 0; i < kRows; ++i) {
        for (std::int64_t j = 0; j < kCols; ++j) {
            same = same && cm[static_cast<std::size_t>(i + j * kRows)] == static_cast<double>(t(i, j));
        }
    }
    CHECK(same);
    std::vector<float> small(4);
    check::expect_error(__LINE__, [&] { s.transform(x, Output(small)); },
                        "ValueError: mojolearn core C API: mojolearn_member_call: dst is 4 x 1, the call answers 12 x 3",
                        "an output view of the wrong shape");

    // a Matrix is one allocation; a move leaves the source empty; a copy is deep
    Matrix<float> m1(2, 3);
    float *data = m1.data();
    Matrix<float> m2(std::move(m1));
    CHECK(m2.data() == data && m1.empty() && m1.data() == nullptr);
    m2[0] = 1.5f;
    const Matrix<float> m3(m2);
    CHECK(m3.data() != m2.data() && m3[0] == 1.5f);
}

void values() {
    CHECK(Value(3).kind() == MOJOLEARN_VALUE_INT && Value(3).integer() == 3);
    CHECK(Value(3.0).kind() == MOJOLEARN_VALUE_FLOAT);
    CHECK(Value(true).kind() == MOJOLEARN_VALUE_BOOL);
    CHECK(Value("auto").kind() == MOJOLEARN_VALUE_TEXT);
    CHECK(Value(mojolearn::none).kind() == MOJOLEARN_VALUE_NONE && Value().kind() == MOJOLEARN_VALUE_NONE);
    CHECK(Value(std::int64_t{9007199254740993}).integer() == 9007199254740993);  // above 2**53: exact
    const Value t = Value::numbers({0.0, 1.0});
    CHECK(t.kind() == MOJOLEARN_VALUE_NUMBERS && t.integer() == 2);
    const Value arr = Value::array({1, 2, 3, 4, 5, 6}, 3);
    CHECK(arr.kind() == MOJOLEARN_VALUE_ARRAY && arr.integer() == 6 && arr.number() == 3.0);
    const Value d = Value::dict(std::vector<std::pair<std::string, double>>{{"a", 1.0}, {"b", 2.0}});
    CHECK(d.kind() == MOJOLEARN_VALUE_DICT && d.text() == std::string("a\x1f" "b"));

    // the pack borrows every string and list: one entry per value
    const Keywords kw{{"a", 1}, {"b", 2.5}, {"c", "x"}, {"d", mojolearn::none}, {"e", true}, {"f", t}};
    const mojolearn::detail::Pack p = mojolearn::detail::pack(kw);
    CHECK(p.size() == 6);
    CHECK(p.kinds()[0] == MOJOLEARN_VALUE_INT && p.integers()[0] == 1);
    CHECK(p.kinds()[1] == MOJOLEARN_VALUE_FLOAT && p.numbers()[1] == 2.5);
    CHECK(p.kinds()[2] == MOJOLEARN_VALUE_TEXT && std::string(p.texts()[2]) == "x");
    CHECK(p.kinds()[3] == MOJOLEARN_VALUE_NONE && p.kinds()[4] == MOJOLEARN_VALUE_BOOL);
    CHECK(p.kinds()[5] == MOJOLEARN_VALUE_NUMBERS && p.tuples()[5] == kw.items()[5].second.elements().data());

    // a nested estimator is its state handle; a list of them its handles and names (the core clones each at once)
    mojolearn::KMeans km;
    const Value nested(km);
    CHECK(nested.kind() == MOJOLEARN_VALUE_ESTIMATOR && nested.integer() == km.handle());
    const Value list = Value::estimators({{"a", km}, {"b", mojolearn::drop_step}});
    CHECK(list.kind() == MOJOLEARN_VALUE_ESTIMATOR_LIST && list.integer() == 2);
    CHECK(list.handles().size() == 2 && list.handles()[0] == km.handle() &&
          list.handles()[1] == MOJOLEARN_HANDLE_DROP);
    CHECK(list.text() == std::string("a\x1f" "b"));
    // lane adapters-thin (row 36): a half-named list is sent as given ("" for the unnamed item); the core refuses it
    const Value half = Value::estimators({{"a", km}, {km}});
    CHECK(half.text() == std::string("a\x1f"));
}

void generated_calls() {
    const Input x(kX.data(), kRows, kCols);
    mojolearn::KMeans::Params p;
    p.n_clusters = 2;
    p.random_state = 0;
    mojolearn::KMeans km(p);
    km.fit(x);
    const Matrix<std::int32_t> labels = km.predict(x);
    CHECK(labels.rows() == kRows && labels.cols() == 1);
    CHECK(labels[0] != labels[kRows - 1]);
    CHECK(km.cluster_centers_().rows() == 2 && km.cluster_centers_().cols() == kCols);
    CHECK(km.n_features_in_() == kCols);
    CHECK(std::isfinite(km.inertia_()));
    const Matrix<std::int32_t> again = mojolearn::KMeans(p).fit_predict(x);
    CHECK(again.size() == kRows);
    CHECK(km.warnings().empty());

    // numeric labels (the only labels the C library takes): the core encodes them, keeps classes_ and predicts and
    // scores in them; int64 labels the same way
    std::vector<double> numeric;
    for (std::int64_t i = 0; i < kRows; ++i) numeric.push_back(i < kRows / 2 ? 3.0 : 7.0);
    mojolearn::LogisticRegression lr;
    lr.fit(x, numeric);
    const Matrix<double> classes = lr.classes_();
    CHECK(classes.size() == 2 && classes[0] == 3.0 && classes[1] == 7.0);
    const Matrix<double> back = lr.predict(x);
    bool numbers = true;
    for (std::int64_t k = 0; k < back.size(); ++k) numbers = numbers && (back[k] == 3.0 || back[k] == 7.0);
    CHECK(numbers);
    const double accuracy = lr.score(x, numeric);
    CHECK(accuracy >= 0.0 && accuracy <= 1.0);
    std::vector<std::int64_t> whole;
    for (std::int64_t i = 0; i < kRows; ++i) whole.push_back(i < kRows / 2 ? 30 : 70);
    lr.fit(x, whole);
    const Matrix<std::int64_t> back64 = lr.predict<std::int64_t>(x);
    numbers = true;
    for (std::int64_t k = 0; k < back64.size(); ++k) numbers = numbers && (back64[k] == 30 || back64[k] == 70);
    CHECK(numbers);

    // the column, and the warning handler
    const mojolearn::Column col = mojolearn::column();
    CHECK(col.device == "cpu" || col.device == "gpu");
    const mojolearn::WarningHandler old = mojolearn::set_warning_handler(nullptr);
    CHECK(mojolearn::set_warning_handler(old) == nullptr);
}

// The text of a fit on numeric labels has no text form: predict_text is the adapter's, refused in its own words.
const char *const kNotText =
    "TypeError: mojolearn: this LogisticRegression model was not fitted on text labels: its predict answers its labels "
    "themselves";

void text_labels() {
    const Input x(kX.data(), kRows, kCols);
    // rows 0 .. 5 are "b", rows 6 .. 11 "a": the core's classes_ is sorted as Python sorts str, ["a", "b"]; predict_text
    // answers the labels the core writes (ABI 14: mojolearn_member_output_form's RESULT form, nothing mapped here)
    std::vector<std::string> labels;
    for (std::int64_t i = 0; i < kRows; ++i) labels.push_back(i < kRows / 2 ? "b" : "a");
    mojolearn::LogisticRegression lr;
    lr.fit(x, labels);
    CHECK(lr.classes_text() == (std::vector<std::string>{"a", "b"}));
    // digest_ of a fit on text labels is SERVED (ABI 10, lane M-DIGEST: capi/mojolearn_core.h "THE LABELS RULE":
    // classes_ is hashed as its text): 64 hex digits, a function of the fit (the same fit twice, the same digest), and
    // not the digest of the same fit on numeric labels (the classes are hashed as what they are). On a fast library
    // there is no digest at all (the conformance runner checks that refusal). Lane A3-CPP: round two expected a refusal
    // here (cpp-ctest.log "FAIL line 304"), the words of the header before M-DIGEST.
    if (mojolearn::column().numeric_mode == "identical") {
        const std::string text_digest = lr.fitted_digest();
        bool hex = text_digest.size() == 64;
        for (char ch : text_digest) hex = hex && ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
        CHECK(hex);
        mojolearn::LogisticRegression twin;
        twin.fit(x, labels);
        CHECK(twin.fitted_digest() == text_digest);
        std::vector<double> coded;
        for (std::int64_t i = 0; i < kRows; ++i) coded.push_back(i < kRows / 2 ? 1.0 : 0.0);
        mojolearn::LogisticRegression numeric_twin;
        numeric_twin.fit(x, coded);
        CHECK(numeric_twin.fitted_digest() != text_digest);
    }
    const std::vector<std::string> p = lr.predict_text(x);
    CHECK(static_cast<std::int64_t>(p.size()) == kRows);
    std::int64_t hits = 0;
    for (std::size_t i = 0; i < p.size(); ++i) hits += p[i] == labels[i] ? 1 : 0;
    CHECK(hits == kRows);  // two groups ten apart: every row is classified
    // lane r8-cpp-rust (wave 6 DECIDED 2, the core's container): a text-label fit's predict is the core's text labels
    // (its RESULT form); a typed numeric read of it is refused in the runtime's words (the old package answered the
    // texts only; round 8 "FAIL line 1020" expected class indices from it)
    check::expect_error(
        __LINE__, [&] { (void)lr.predict<std::int32_t>(x); },
        "TypeError: mojolearn: this LogisticRegression output is text labels: read it with the method's text form "
        "(predict_text)",
        "a typed read of text-label predictions");
    // score takes the texts (packed once and reused); a label the fit did not see is a miss
    const mojolearn::TextLabels packed(labels);
    CHECK(lr.score(x, packed) == 1.0);
    std::vector<std::string> unseen = labels;
    unseen[0] = "zz";
    CHECK(std::fabs(lr.score(x, unseen) - static_cast<double>(kRows - 1) / static_cast<double>(kRows)) < 1e-12);
    // a NUL cannot travel inside a NUL-ended value: the adapter refuses that label (the core never sees it)
    check::expect_error(__LINE__,
                        [] { mojolearn::TextLabels bad(std::vector<std::string_view>{std::string_view("a\0b", 3)}); },
                        "ValueError: mojolearn: text label 0 holds a NUL byte, which a text label passed to the library "
                        "cannot hold",
                        "a label holding a NUL");
    // a refit on numeric labels forgets the texts; predict_text then refuses
    std::vector<double> numeric(static_cast<std::size_t>(kRows));
    for (std::int64_t i = 0; i < kRows; ++i) numeric[static_cast<std::size_t>(i)] = i < kRows / 2 ? 1.0 : 2.0;
    lr.fit(x, numeric);
    CHECK(lr.classes_text().empty());
    check::expect_error(__LINE__, [&] { (void)lr.predict_text(x); }, kNotText, "predict_text after a numeric fit");

    // code-point order, not a locale's: sorted(["b", "a", "B"]) == ["B", "a", "b"] (Python's str order)
    std::vector<std::string> three;
    for (std::int64_t i = 0; i < kRows; ++i) three.push_back(i < 4 ? "b" : (i < 8 ? "a" : "B"));
    const Keywords forest{{"n_estimators", 10}, {"random_state", 0}};
    mojolearn::Estimator rf("RandomForestClassifier", forest);
    rf.fit(x, three);
    CHECK(rf.classes_text() == (std::vector<std::string>{"B", "a", "b"}));
    const std::vector<std::string> before = rf.call_text("predict", x);
    const double score_before = rf.call_number("score", x, three);

    // SAVE / RESTORE (ABI 14, core-state row 15): the core's ONE state blob for every class; restore reads its TEXT
    // classes_ once (adopt), so the restored model predicts the same texts
    const mojolearn::SavedModel saved = rf.save_blob();
    CHECK(!saved.blob.empty() && saved.estimator == "RandomForestClassifier");
    mojolearn::Estimator back("RandomForestClassifier", forest);
    back.restore(saved);
    CHECK(back.classes_text() == rf.classes_text());
    CHECK(back.call_text("predict", x) == before);
    CHECK(back.call_number("score", x, three) == score_before);
    // a model file loaded directly reads its TEXT classes_ too (the model file stays the cross-language file)
    mojolearn::Estimator loaded = mojolearn::load_bytes(rf.save_bytes(), "RandomForestClassifier");
    CHECK(loaded.classes_text() == rf.classes_text());
    CHECK(loaded.call_text("predict", x) == before);
    mojolearn::Estimator other("KMeans");
    bool refused = false;
    try {
        other.restore(saved);  // the core refuses a blob of another class, in its words
    } catch (const mojolearn::Error &) {
        refused = true;
    }
    CHECK(refused);

    // a class with no model file (SGDClassifier) saves and restores the same way
    const Keywords sgd_params{{"random_state", 0}};
    mojolearn::Estimator sgd("SGDClassifier", sgd_params);
    sgd.fit(x, labels);
    const std::vector<std::string> sgd_before = sgd.call_text("predict", x);
    const mojolearn::SavedModel blocks = sgd.save_blob();
    CHECK(!blocks.blob.empty());
    mojolearn::Estimator sgd_back("SGDClassifier", sgd_params);
    sgd_back.restore(blocks);
    CHECK(sgd_back.classes_text() == (std::vector<std::string>{"a", "b"}));
    CHECK(sgd_back.call_text("predict", x) == sgd_before);

    // the same on numeric labels: the blob holds the labels, predicted back as the labels
    std::vector<double> tens;
    for (std::int64_t i = 0; i < kRows; ++i) tens.push_back(i < kRows / 2 ? 10.0 : 20.0);
    mojolearn::Estimator rn("RandomForestClassifier", forest);
    rn.fit(x, tens);
    const Matrix<double> numbers_before = rn.call<double>("predict", x);
    const mojolearn::SavedModel saved_numbers = rn.save_blob();
    CHECK(!saved_numbers.blob.empty());
    mojolearn::Estimator rn_back("RandomForestClassifier", forest);
    rn_back.restore(saved_numbers);
    const Matrix<double> numbers_after = rn_back.call<double>("predict", x);
    CHECK(numbers_after.size() == numbers_before.size() &&
          std::memcmp(numbers_after.data(), numbers_before.data(),
                      static_cast<std::size_t>(numbers_before.size()) * sizeof(double)) == 0);

    // a refused refit (a NaN in X: the forests' admission, capi/mojolearn_core.h "ADMISSION") changes nothing of the
    // model's view of its labels. Nothing is predicted after it: Python leaves a forest UNFITTED after a refused refit
    // (bindings/mojolearn/tests/test_forest_protocol.py:106-118), which the core's state need not match yet (SHARED
    // NEED of audit-a3-cpp), so no test here pins either answer.
    std::vector<float> holed(kX);
    holed[0] = std::numeric_limits<float>::quiet_NaN();
    // KNOWN FAILING UNTIL THE CORE IS FIXED (audit-a3-cpp SHARED NEED 1): every refusal of the core carries its Python
    // class word by rule, and Python raises this one as ValueError (bindings/mojolearn/tests/test_trees_nonfinite_
    // refusals.py:54-64); the core's text (core/admitted_rows_plan.mojo:36) has none, so an adapter cannot map it to
    // its exception type. Round two's lane dropped the class word from this expectation to match the defect; the test
    // keeps Python's form.
    check::expect_error(__LINE__, [&] { rf.fit(Input(holed.data(), kRows, kCols), three); },
                        "ValueError: Input X contains NaN or infinity (RandomForestClassifier).",
                        "a refused refit [KNOWN FAILING: core/admitted_rows_plan.mojo:36 has no class word]");
    CHECK(rf.classes_text() == (std::vector<std::string>{"B", "a", "b"}));
}

void output_sizes() {
    const Input x(kX.data(), kRows, kCols);
    // a QUERY method (predict_log_proba: PREDICT with query 1) is sized by the core for the call
    // (mojolearn_member_outputs with the query flags: as predict_proba, rows x classes), never as its base op's width
    std::vector<double> classes;
    for (std::int64_t i = 0; i < kRows; ++i) classes.push_back(i < kRows / 2 ? 0.0 : 1.0);
    mojolearn::Estimator lda("LinearDiscriminantAnalysis");
    lda.fit(x, classes);
    const Matrix<double> log_proba = lda.call<double>("predict_log_proba", x);
    CHECK(log_proba.rows() == kRows && log_proba.cols() == 2);
    const Matrix<double> proba = lda.call<double>("predict_proba", x);
    CHECK(proba.rows() == kRows && proba.cols() == 2);

    // a FIT OUTPUT asked of the state before the fit: KMeans.fit_transform is n x n_clusters (its constructor's word)
    mojolearn::KMeans::Params p;
    p.n_clusters = 3;
    p.random_state = 0;
    mojolearn::KMeans km(p);
    const Matrix<float> distances = km.fit_transform(x);
    CHECK(distances.rows() == kRows && distances.cols() == 3);
    // the rows of a call are the call's: two rows in, two rows out
    const Matrix<float> two = km.transform(Input(kX.data(), 2, kCols));
    CHECK(two.rows() == 2 && two.cols() == 3);
}

void length_protocol() {
    // THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h mojolearn_estimator_get_param): *text_length is always
    // written; a short buffer is refused with nothing written; then exactly length + 1 bytes ("k-means++": 9)
    mojolearn::Estimator km("KMeans");
    std::int64_t kind = -1, length = -1;
    CHECK(mojolearn_estimator_get_param(km.handle(), "init", &kind, nullptr, nullptr, nullptr, 0, &length, nullptr) ==
          0);
    CHECK(kind == MOJOLEARN_VALUE_TEXT && length == 9);
    char small[4] = {'x', 'x', 'x', 'x'};
    length = -1;
    CHECK(mojolearn_estimator_get_param(km.handle(), "init", &kind, nullptr, nullptr, small,
                                        static_cast<std::int64_t>(sizeof small), &length, nullptr) != 0);
    CHECK(length == 9 && small[0] == 'x');
    std::string whole(static_cast<std::size_t>(length) + 1, '\0');
    CHECK(mojolearn_estimator_get_param(km.handle(), "init", &kind, nullptr, nullptr, &whole[0], length + 1, &length,
                                        nullptr) == 0);
    whole.resize(static_cast<std::size_t>(length));
    CHECK(whole == "k-means++");
    // a number answers text_length 0
    CHECK(mojolearn_estimator_get_param(km.handle(), "n_clusters", &kind, nullptr, nullptr, nullptr, 0, &length,
                                        nullptr) == 0);
    CHECK(kind == MOJOLEARN_VALUE_INT && length == 0);
}

// ---- ABI 10 (lane A3-CPP): one test per capability; each fails if the capability is wrong ----

/// An Error of any text (the core's words where no table holds them).
template <class F>
void expect_any_error(int line, F &&call, const std::string &what) {
    try {
        call();
    } catch (const Error &) {
        check::pass();
        return;
    } catch (const std::exception &e) {
        check::fail(line, what + ": a non-mojolearn exception <" + e.what() + ">");
        return;
    }
    check::fail(line, what + ": no error; expected a refusal");
}

bool is_hex64(const std::string &s) {
    bool hex = s.size() == 64;
    for (char ch : s) hex = hex && ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
    return hex;
}

void digests_and_column() {
    const Input x(kX.data(), kRows, kCols);
    mojolearn::KMeans::Params p;
    p.n_clusters = 2;
    p.random_state = 0;
    mojolearn::KMeans a(p), b(p);
    a.fit(x);
    b.fit(x);
    const mojolearn::Column col = mojolearn::column();
    // the column a model runs on is the library's (mojolearn_member_used): Python's numeric_mode_used / vendor_used
    CHECK(a.runtime_numeric_mode() == col.numeric_mode);
    CHECK(a.runtime_vendor() == col.vendor);
    if (col.numeric_mode == "identical") {
        // the training digest: a function of the fit, and not the fitted digest (other records, another class tag)
        const std::string t = a.training_digest();
        CHECK(is_hex64(t));
        CHECK(t == b.training_digest());
        CHECK(t != a.fitted_digest());
    } else {
        expect_any_error(__LINE__, [&] { (void)a.training_digest(); }, "no training digest in fast mode");
    }
}

void params_and_clone() {
    const Input x(kX.data(), kRows, kCols);
    // get_param: a value given, a default, and a tuple's elements (MinMaxScaler's feature_range)
    mojolearn::Estimator km("KMeans", Keywords{{"n_clusters", 3}});
    const Value n = km.get_param("n_clusters");
    CHECK(n.kind() == MOJOLEARN_VALUE_INT && n.integer() == 3);
    const Value init = km.get_param("init");
    CHECK(init.kind() == MOJOLEARN_VALUE_TEXT && init.text() == "k-means++");
    mojolearn::Estimator mm("MinMaxScaler", Keywords{{"feature_range", Value::numbers({-1.0, 2.0})}});
    const Value range = mm.get_param("feature_range");
    CHECK(range.kind() == MOJOLEARN_VALUE_NUMBERS && range.integer() == 2);
    CHECK(range.elements() == (std::vector<double>{-1.0, 2.0}));

    // set_params on an unfitted model: the core makes it again (get_param reads the new value)
    km.set_params(Keywords{{"n_clusters", 2}, {"random_state", 0}});
    CHECK(km.get_param("n_clusters").integer() == 2);
    // ... and on a FITTED one: the fit is kept (ABI 10), so transform answers what it answered
    mojolearn::StandardScaler s;
    s.fit(x);
    const Matrix<float> before = s.transform(x);
    s.set_params(Keywords{{"copy", true}});
    const Matrix<float> after = s.transform(x);
    CHECK(before.size() == after.size() &&
          std::memcmp(before.data(), after.data(), static_cast<std::size_t>(before.size()) * sizeof(float)) == 0);
    // an unknown key in scikit-learn's words (a ValueError), the model left as it was
    expect_any_error(__LINE__, [&] { s.set_params(Keywords{{"with_maen", false}}); }, "an unknown set_params key");
    CHECK(s.transform(x).size() == before.size());

    // clone: a NEW UNFITTED model with the same parameters, owned by the caller; typed or generic
    km.fit(x);
    mojolearn::Estimator twin = km.clone();
    CHECK(twin.valid() && twin.handle() != km.handle());
    CHECK(std::string(twin.estimator_name()) == "KMeans");
    CHECK(twin.get_param("n_clusters").integer() == 2);
    expect_any_error(__LINE__, [&] { (void)twin.attribute<double>("cluster_centers_"); }, "a clone is unfitted");
    mojolearn::KMeans typed = km.clone<mojolearn::KMeans>();
    typed.fit(x);
    CHECK(typed.predict(x).size() == kRows);
    check::expect_error(__LINE__, [&] { (void)km.clone<mojolearn::LogisticRegression>(); },
                        "TypeError: mojolearn: a KMeans state is not a LogisticRegression model",
                        "a clone as another class");
    const std::int64_t family = twin.member_family(), handle = twin.handle();
    twin.release();
    CHECK(freed(family, handle));
}

void model_files() {
    const Input x(kX.data(), kRows, kCols);
    mojolearn::KMeans::Params p;
    p.n_clusters = 2;
    p.random_state = 0;
    mojolearn::KMeans km(p);
    // an unfitted model has no file (the Python save's words)
    expect_any_error(__LINE__, [&] { (void)km.save_bytes(); }, "an unfitted model's file");
    km.fit(x);
    const Matrix<std::int32_t> expected = km.predict(x);
    const std::vector<unsigned char> bytes = km.save_bytes();
    CHECK(!bytes.empty());
    const std::string tag = mojolearn::model_format(bytes);
    CHECK(tag.rfind("mojolearn-", 0) == 0);
    // the bytes load as a fitted model that predicts what the saved one predicts (typed, then by class name)
    mojolearn::KMeans back = mojolearn::load_bytes<mojolearn::KMeans>(bytes);
    const Matrix<std::int32_t> got = back.predict(x);
    CHECK(got.size() == expected.size() &&
          std::memcmp(got.data(), expected.data(), static_cast<std::size_t>(got.size()) * sizeof(std::int32_t)) == 0);
    const std::string path = "mojolearn_cpp_runtime_model.bin";
    km.save_model(path);
    mojolearn::Estimator named = mojolearn::load(path, "KMeans");
    CHECK(named.call<std::int32_t>("predict", x).size() == kRows);
    (void)std::remove(path.c_str());
    // the class is checked against the class the core keeps for the loaded state (ABI 11, mojolearn_estimator_class);
    // an Estimator load names no class: it takes the file's own class as the core answers it
    expect_any_error(__LINE__, [&] { (void)mojolearn::load_bytes<mojolearn::LogisticRegression>(bytes); },
                     "a KMeans file loaded as a LogisticRegression");
    expect_any_error(__LINE__, [&] { (void)mojolearn::load_bytes(bytes, "LogisticRegression"); },
                     "a KMeans file loaded as a named LogisticRegression");
    mojolearn::Estimator any = mojolearn::load_bytes(bytes);
    CHECK(std::string(any.estimator_name()) == "KMeans");
    CHECK(any.call<std::int32_t>("predict", x).size() == kRows);
    // bytes that are no model file: the core's reader refuses them
    const std::vector<unsigned char> junk = {1, 2, 3, 4};
    expect_any_error(__LINE__, [&] { (void)mojolearn::load_bytes<mojolearn::KMeans>(junk); }, "bytes of no model");
}

void shapes_and_handles() {
    const Input x(kX.data(), kRows, kCols);
    // an attribute whose rank a setting decides: GaussianMixture's covariances_ by covariance_type
    mojolearn::Estimator full("GaussianMixture", Keywords{{"n_components", 2}, {"covariance_type", "full"},
                                                          {"random_state", 0}});
    full.fit(x);
    CHECK(full.attribute_shape("covariances_") == (std::vector<std::int64_t>{2, kCols, kCols}));
    const mojolearn::AnyArray cov = full.shaped_attribute("covariances_");
    CHECK(cov.rank() == 3 && cov.extent(0) == 2 && cov.extent(1) == kCols && cov.extent(2) == kCols);
    CHECK(cov.dtype() == MOJOLEARN_DTYPE_F64 && cov.size() == 2 * kCols * kCols);
    mojolearn::Estimator diag("GaussianMixture", Keywords{{"n_components", 2}, {"covariance_type", "diag"},
                                                          {"random_state", 0}});
    diag.fit(x);
    CHECK(diag.attribute_shape("covariances_") == (std::vector<std::int64_t>{2, kCols}));
    CHECK(diag.shaped_attribute("covariances_").rank() == 2);
    // an attribute that is no handle is refused by the core in words (no schema attribute is handle-valued yet: the
    // handles path is exercised by the header check and waits for the first "state" attribute)
    mojolearn::LinearRegression lr;
    lr.fit(x, kY);
    expect_any_error(__LINE__, [&] { (void)lr.estimators_attribute("coef_"); },
                     "a non-handle attribute through estimators_attribute");
}

void result_outputs() {
    const Input x(kX.data(), kRows, kCols);
    // a splitter (no fit): split's data-sized outputs from a RESULT, read by name; get_n_splits the same way
    mojolearn::Estimator kfold("KFold", Keywords{{"n_splits", 3}});
    // thin4-g1: the core answers a splitter's split as its (train, test) pairs (detail::splits_of reads them)
    const std::vector<mojolearn::Split> split = mojolearn::detail::splits_of(kfold.call_outputs("split", x));
    CHECK(split.size() == 3);
    std::size_t rows_seen = 0;
    for (const mojolearn::Split &s : split) {
        CHECK(s.train().dtype() == MOJOLEARN_DTYPE_I64 && s.test().dtype() == MOJOLEARN_DTYPE_I64);
        rows_seen += static_cast<std::size_t>(s.train().size() + s.test().size());
    }
    CHECK(rows_seen == static_cast<std::size_t>(3 * kRows));  // every row is in one test fold and two train folds
    // (lane r8-cpp-rust: get_n_splits' one int64 RESULT field read as the core shapes it, its one element: round 8 read
    // `scalar`, a rank-0 field's number only, and saw NaN)
    const std::vector<double> n_splits = mojolearn::detail::reals_of(kfold.call_outputs("get_n_splits").array("n_splits"));
    CHECK(n_splits.size() == 1 && n_splits[0] == 3.0);
    // a TEXT y through call_named (ABI 10): StratifiedKFold splits on text labels
    std::vector<std::string> labels;
    for (std::int64_t i = 0; i < kRows; ++i) labels.push_back(i % 2 == 0 ? "a" : "b");
    mojolearn::Estimator strat("StratifiedKFold", Keywords{{"n_splits", 2}});
    const std::vector<mojolearn::Split> folds = mojolearn::detail::splits_of(strat.call_outputs("split", x, labels));
    CHECK(folds.size() == 2 && folds[0].test().size() + folds[1].test().size() == kRows);
    // a method without X answering one number (a tree's depth): mojolearn_member_call_named with x NULL
    mojolearn::Estimator tree("DecisionTreeClassifier", Keywords{{"random_state", 0}});
    std::vector<double> two;
    for (std::int64_t i = 0; i < kRows; ++i) two.push_back(i < kRows / 2 ? 0.0 : 1.0);
    tree.fit(x, two);
    CHECK(tree.call_number("get_depth", Input()) == 1.0);
    // two array outputs sized by the core: PLS transform's x_scores and y_scores, one component each
    mojolearn::PLSRegression::Params one;
    one.n_components = 1;
    mojolearn::PLSRegression pls(one);
    pls.fit(x, kY);
    const mojolearn::Outputs scores = pls.transform(x, kY);
    CHECK(scores.array("x_scores").extent(0) == kRows && scores.array("x_scores").size() == kRows);
    CHECK(scores.array("y_scores").size() == kRows);
}

void x_less_rows() {
    // audit-a3-cpp: a label transformer's methods take y alone and are sized by y's rows (core/member_host_door.mojo
    // member_host_outputs_sized `label_sized`); round two LEFT them ("sizing by y's rows" was asked as X's absent 0)
    std::vector<std::string> labels;
    for (std::int64_t i = 0; i < kRows; ++i) labels.push_back(i < kRows / 2 ? "b" : "a");
    mojolearn::LabelEncoder enc;
    enc.fit(labels);
    CHECK(enc.classes_text() == (std::vector<std::string>{"a", "b"}));
    const Matrix<std::int32_t> codes = enc.transform<std::int32_t>(labels);
    CHECK(codes.rows() == kRows && codes.cols() == 1 && codes[0] == 1 && codes[kRows - 1] == 0);
    mojolearn::LabelEncoder again;
    const Matrix<std::int32_t> fitted = again.fit_transform<std::int32_t>(labels);
    CHECK(fitted.rows() == kRows && fitted.size() == codes.size() &&
          std::memcmp(fitted.data(), codes.data(), static_cast<std::size_t>(codes.size()) * sizeof(std::int32_t)) == 0);
    // three rows in, three rows out: the call's y, never the fit's
    const std::vector<std::string> three = {"a", "b", "a"};
    const Matrix<std::int32_t> few = enc.transform<std::int32_t>(three);
    CHECK(few.rows() == 3 && few[0] == 0 && few[1] == 1 && few[2] == 0);
    // a pattern matrix (data nullptr: every stored value is 1) names no value type: its own overload takes it
    const std::vector<std::int32_t> indptr = {0, 1, 2}, indices = {1, 0};
    const mojolearn::SparseMatrix pattern = mojolearn::SparseMatrix::csr(2, 2, nullptr, indices.data(), indptr.data(), 2);
    CHECK(pattern.descriptor().data == nullptr && pattern.descriptor().index_dtype == MOJOLEARN_DTYPE_I32);
}

void partial_fit_labels() {
    // a partial fit on TEXT labels with its classes (ABI 10): the first call's classes hold for the next ones
    const Input x(kX.data(), kRows, kCols);
    std::vector<std::string> labels;
    for (std::int64_t i = 0; i < kRows; ++i) labels.push_back(i < kRows / 2 ? "b" : "a");
    mojolearn::GaussianNB nb;
    nb.partial_fit(x, labels, Value::texts({"a", "b"}));
    CHECK(nb.classes_text() == (std::vector<std::string>{"a", "b"}));
    nb.partial_fit(x, labels);
    CHECK(nb.predict_text(x) == labels);
}

void sparse_and_values() {
    // the sparse descriptor is the caller's arrays, viewed: nothing copied, the logical shape kept
    const std::vector<std::int64_t> indptr = {0, 1, 2}, indices = {1, 0};
    const std::vector<double> values = {0.5, 2.0};
    const mojolearn::SparseMatrix csr =
        mojolearn::SparseMatrix::csr(2, 3, values.data(), indices.data(), indptr.data(), 2);
    const Input in(csr);
    CHECK(in.dtype() == MOJOLEARN_LAYOUT_SPARSE && in.rows() == 2 && in.cols() == 3);
    CHECK(in.data() == static_cast<const void *>(&csr.descriptor()));
    CHECK(csr.descriptor().layout == MOJOLEARN_SPARSE_CSR && csr.descriptor().nnz == 2 &&
          csr.descriptor().data == values.data() && csr.descriptor().data_dtype == MOJOLEARN_DTYPE_F64 &&
          csr.descriptor().index_dtype == MOJOLEARN_DTYPE_I64 && csr.descriptor().pointers == indptr.data());
    // a method that takes no sparse X refuses it in the core's words
    mojolearn::StandardScaler s;
    expect_any_error(__LINE__, [&] { s.fit(in); }, "a sparse X where none is taken");

    // INTEGERS: every bit of an int64 (above 2^53), its elements pointed at by tuples[i]; TEXTS: NUL-ended values
    const Value ints = Value::integers({9007199254740993, -1, 7});
    CHECK(ints.kind() == MOJOLEARN_VALUE_INTEGERS && ints.integer() == 3 && ints.exact()[0] == 9007199254740993);
    const Value texts = Value::texts({"alpha", "", "b"});
    CHECK(texts.kind() == MOJOLEARN_VALUE_TEXTS && texts.integer() == 3);
    CHECK(texts.items() == (std::vector<std::string>{"alpha", "", "b"}));
    const Keywords kw{{"i", ints}, {"t", texts}};
    const mojolearn::detail::Pack p = mojolearn::detail::pack(kw);
    CHECK(p.kinds()[0] == MOJOLEARN_VALUE_INTEGERS && p.integers()[0] == 3);
    CHECK(reinterpret_cast<const std::int64_t *>(p.tuples()[0]) == kw.items()[0].second.exact().data());
    CHECK(p.kinds()[1] == MOJOLEARN_VALUE_TEXTS && std::memcmp(p.texts()[1], "alpha\0\0b\0", 9) == 0);
    check::expect_error(__LINE__, [] { (void)Value::texts({std::string("a\0b", 3)}); },
                        "ValueError: mojolearn: text 0 of a texts value holds a NUL byte, which a text passed to the "
                        "library cannot hold",
                        "a text holding a NUL");
}

// lane adapt2: one light case per second-wave form (tuple texts, a lent param at any size, the digest encoder, held
// arrays bound at construction and passed in place of a method's held arrays, a class's constant and a construction
// value as attributes)
void second_wave_forms() {
    // a list of tuples: ONE TEXTS value, each tuple's fields joined by "\x1f"
    const Value tt = Value::tuple_texts({{"w", "1"}, {"b", "2"}});
    CHECK(tt.kind() == MOJOLEARN_VALUE_TEXTS && tt.integer() == 2);
    CHECK(tt.items() == (std::vector<std::string>{std::string("w\x1f") + "1", std::string("b\x1f") + "2"}));

    // lane adapters-thin (row 9): a lending pack lends EVERY ARRAY, whatever its size (the core decides view or copy);
    // a pack that does not lend lends none
    const Value small = Value::array({1.0, 2.0}, 0);
    mojolearn::detail::Pack lend(true);
    lend.add("a", small);
    mojolearn::detail::Pack plain;
    plain.add("b", small);
    CHECK((lend.kinds()[0] & MOJOLEARN_VALUE_LENT) != 0 && (plain.kinds()[0] & MOJOLEARN_VALUE_LENT) == 0);
    CHECK(lend.lent().size() == 1 && plain.lent().empty());

    // digest(value) (lane adapters-thin, row 6): ONE TREE of the value (the leaf kinds BYTES, BIGINT, RECORD, OTHER),
    // an ARRAY node's word its index in the value's array list; the core writes the structure text from it
    const std::vector<std::uint8_t> raw = {1, 2};
    const Value v = Value::list({Value(), true, 3, "ab", Value::byte_string(std::string("\0\x01", 2)), 1.0,
                                 Value::map({{"k", Value::array_item(Input(raw.data(), {2}))}})});
    CHECK(v.kind() == MOJOLEARN_VALUE_TREE && v.integer() == 10);
    CHECK((v.handles()[0] & 255) == MOJOLEARN_TREE_LIST && (v.handles()[0] >> 8) == 7);
    // thin4-g1: the BYTES leaf goes raw, word 2 = its count + 1 (the core writes the hex)
    CHECK(v.handles()[10] == MOJOLEARN_TREE_BYTES && v.handles()[11] == 3);
    CHECK(v.handles()[18] == MOJOLEARN_TREE_ARRAY && v.handles()[19] == 0);
    CHECK(v.tree_items().size() == 1 && v.tree_items()[0].data() == static_cast<const void *>(raw.data()));
    // thin-g1 audit: the node texts PRE-ORDER, one per node (the header's TREE layout; Go's packer writes the same
    // texts for the same value since its order fix: go/mojolearn/runtime_test.go pins them too)
    CHECK(v.text() == std::string("\0\0\0\0ab\0", 7) + std::string("\0\x01\0", 3) + std::string("\0\0k\0\0", 5));
    // thin2-g1: a TEXT leaf ("ab", the key "k") carries its byte length + 1 in word 2 (capi/mojolearn_core.h "A TEXT LEAF
    // WITH ITS LENGTH"); a text and a key holding NUL travel whole; a TEXT parameter holding NUL is still refused
    CHECK(v.handles()[8] == MOJOLEARN_VALUE_TEXT && v.handles()[9] == 3 && v.handles()[17] == 2);
    const Value nul = Value::list({Value(std::string("a\0b", 3)), Value::map({{std::string("k\0", 2), Value()}})});
    CHECK(nul.handles()[3] == 4 && nul.handles()[7] == 3);
    CHECK(nul.text() == std::string("\0a\0b\0\0k\0\0\0", 10));
    check::expect_error(__LINE__, [] {
        mojolearn::detail::Pack bad;
        bad.add("s", Value(std::string("a\0b", 3)));
    }, "ValueError: mojolearn: a text value holds a NUL byte, which a text passed to the library cannot hold",
                        "a TEXT parameter holding a NUL");
    const Value two = Value::list({Value::array_item(Input(raw.data(), {2})), Value::array_item(Input(raw.data(), {1}))});
    CHECK(two.handles()[3] == 0 && two.handles()[5] == 1 && two.tree_items().size() == 2);
    CHECK(Value::tree_of(Value(3)).kind() == MOJOLEARN_VALUE_TREE && Value::tree_of(Value(3)).integer() == 1);
    CHECK(mojolearn::digest(Value::list({1, "a"})).size() > 0);

    // held arrays: the optimizer keeps the caller's float32 arrays and steps them in place
    std::vector<float> p = {0.5f, -1.0f, 0.25f};
    std::vector<float> g = {0.25f, 0.5f, -0.5f};
    mojolearn::SGD::Params sp;
    sp.params = {Input(p.data(), {3})};
    sp.lr = 0.5;
    mojolearn::SGD opt(sp);
    (void)opt.step(std::vector<Input>{Input(g.data(), {3})});
    CHECK(p[0] == 0.375f && p[1] == -1.25f && p[2] == 0.5f);
    CHECK(opt.momentum().kind() == MOJOLEARN_VALUE_FLOAT && opt.momentum().number() == 0.0);

    // a class's constant: no core read
    CHECK(std::string(mojolearn::ConstantLR::kind()) == "constant");
}

// lane forms-a: one light case per wave-4 form (the folds words, a lent float32 buffer, the containers, the record sent
// as its parts); none needs a fitted model
// THE TABLE X (lane forms-c, ABI 15): the descriptors read back word by word as capi/mojolearn_core.h lays them out (a
// numbers, a texts and a categorical column), codes counting from 1 flagged, a column of other rows refused; the
// notice categories of today named. None needs a fit.
void table_x_and_todays_words() {
    using mojolearn::Table;
    using mojolearn::TableColumn;
    const std::vector<double> nums = {1.5, 2.5, 3.5};
    const std::vector<std::int8_t> codes = {1, -1, 0};
    std::vector<TableColumn> columns;
    columns.push_back(TableColumn::numbers(nums));
    columns.push_back(TableColumn::texts(std::vector<std::string>{"red", "", "blue"}, {false, true, false}));
    columns.push_back(TableColumn::categorical(codes, TableColumn::texts(std::vector<std::string>{"x", "yy"})));
    const Table table(3, std::move(columns));
    const Input in(table);
    CHECK(in.dtype() == MOJOLEARN_X_TABLE && MOJOLEARN_X_TABLE == 8192 && in.rows() == 3 && in.cols() == 3);
    const mojolearn_table &t = table.descriptor();
    CHECK(in.data() == &t && t.rows == 3 && t.cols == 3 && t.n_pieces == 3 && t.flags == 0 && t.reserved == 0);

    const mojolearn_column &n = t.pieces[0];
    const auto *nd = static_cast<const mojolearn_strided *>(n.data);
    CHECK(n.kind == MOJOLEARN_COLUMN_NUMBERS && n.feature == 0 && n.rows == 3);
    CHECK(nd->data == nums.data() && nd->dtype == MOJOLEARN_DTYPE_F64 && nd->rank == 1 && nd->extent0 == 3 &&
          nd->stride0 == 8);

    const mojolearn_column &c = t.pieces[1];
    const auto *tags = static_cast<const std::uint8_t *>(c.data);
    const auto *words = static_cast<const std::int64_t *>(c.aux);
    CHECK(c.kind == MOJOLEARN_COLUMN_CELLS && c.feature == 1 && c.rows == 3 && c.flags == 0);
    CHECK(tags[0] == MOJOLEARN_CELL_TEXT && tags[1] == MOJOLEARN_CELL_NONE && tags[2] == MOJOLEARN_CELL_TEXT);
    CHECK(words[0] == 0 && words[1] == 0 && words[2] == 0);
    CHECK(c.offsets[0] == 0 && c.offsets[1] == 3 && c.offsets[2] == 3 && c.offsets[3] == 7);
    CHECK(std::memcmp(c.text, "redblue", 7) == 0);

    const mojolearn_column &k = t.pieces[2];
    const auto *kd = static_cast<const mojolearn_strided *>(k.data);
    const auto *cat = static_cast<const mojolearn_column *>(k.aux);
    CHECK(k.kind == MOJOLEARN_COLUMN_CODES && k.feature == 2 && k.rows == 3 && k.flags == 0 && k.count == 1);
    CHECK(kd->data == codes.data() && kd->dtype == MOJOLEARN_DTYPE_I8 && kd->extent0 == 3 && kd->stride0 == 1);
    CHECK(cat->kind == MOJOLEARN_COLUMN_CELLS && cat->rows == 2 && cat->offsets[1] == 1 && cat->offsets[2] == 3 &&
          std::memcmp(cat->text, "xyy", 3) == 0);

    // codes from 1 (MOJOLEARN_COLUMN_ONE_BASED), unsigned, numbers as categories
    const std::vector<std::uint16_t> ones = {1, 2, 0};
    const std::vector<std::int64_t> levels = {10, 20};
    std::vector<TableColumn> one_based;
    one_based.push_back(TableColumn::categorical(ones, TableColumn::numbers(levels), true));
    const Table second(3, std::move(one_based));
    const mojolearn_column &o = second.descriptor().pieces[0];
    CHECK(o.flags == MOJOLEARN_COLUMN_ONE_BASED &&
          static_cast<const mojolearn_strided *>(o.data)->dtype == MOJOLEARN_DTYPE_U16 &&
          static_cast<const mojolearn_column *>(o.aux)->kind == MOJOLEARN_COLUMN_NUMBERS);

    // a column of other rows is refused before the core
    bool refused = false;
    try {
        std::vector<TableColumn> short_column;
        short_column.push_back(TableColumn::numbers(nums));
        const Table bad(2, std::move(short_column));
    } catch (const Error &) {
        refused = true;
    }
    CHECK(refused);

    // today's notice categories (MOJOLEARN_NOTICE_CATEGORY_* 4 .. 8)
    mojolearn::Warning w;
    const char *names[] = {"DataConversionWarning", "DeprecationWarning", "ComplexWarning", "NumericProfileSpeedWarning",
                           "FitFailedWarning"};
    for (std::int64_t i = 0; i < 5; ++i) {  // driver-loop: over the five categories
        w.category = MOJOLEARN_NOTICE_CATEGORY_DATA_CONVERSION + i;
        CHECK(std::string(w.category_name()) == names[i]);
    }
}

void fourth_wave_forms() {
    // EXPLICIT FOLDS as ONE TREE (lane adapters-thin, rows 7, 8): a LIST of pairs, each a LIST of two LISTS of INT nodes
    const Value folds = Value::fold_pairs({{{0, 1}, {2}}, {{2}, {0, 1}}});
    const Keywords kw{{"cv", folds}};
    const mojolearn::detail::Pack p = mojolearn::detail::pack(kw);
    CHECK(p.kinds()[0] == MOJOLEARN_VALUE_TREE && p.integers()[0] == 13);
    CHECK(p.handles()[0][0] == (MOJOLEARN_TREE_LIST | (2 << 8)) && p.handles()[0][2] == (MOJOLEARN_TREE_LIST | (2 << 8)));
    CHECK(p.handles()[0][6] == MOJOLEARN_VALUE_INT && p.handles()[0][7] == 0);

    // a float32 buffer DESCRIBED (ARRAY | STRIDED) and, in a lending pack, LENT (every size) under its f32 key
    auto state = std::make_shared<std::vector<float>>(64, 0.5f);
    const Value lent = Value::float32(state, 8);
    const Value small = Value::float32(std::make_shared<std::vector<float>>(2, 1.0f));
    mojolearn::detail::Pack lend(true);
    lend.add("conv_state", lent);
    lend.add("x", small);
    const std::int64_t strided = MOJOLEARN_VALUE_ARRAY | MOJOLEARN_VALUE_STRIDED;
    CHECK(lend.kinds()[0] == (strided | MOJOLEARN_VALUE_LENT) && lend.kinds()[1] == (strided | MOJOLEARN_VALUE_LENT));
    const auto *d = reinterpret_cast<const mojolearn_strided *>(lend.tuples()[0]);
    CHECK(d->data == state->data() && d->dtype == MOJOLEARN_DTYPE_F32 && d->rank == 2 && d->extent0 == 8 &&
          d->extent1 == 8 && d->stride0 == 32 && d->stride1 == 4);
    CHECK(lend.lent().size() == 2 && lend.lent()[0].first == mojolearn::detail::f32_lent_key("conv_state"));
    check::expect_error(__LINE__, [] { (void)Value::float32(std::make_shared<std::vector<float>>(3), 2); },
                        "ValueError: mojolearn: a float32 value of 3 elements does not have 2 columns",
                        "a float32 value not of whole rows");

    // (lane adapters-thin: the containers' pieces are the core's: a container attribute is read nested, NestedValue;
    // an empty RESULT handle reads as None)
    CHECK(mojolearn::detail::read_nested(0).is_none());

    // THE RECORD SENT AS ITS PARTS: an absent part is an absent Input
    const mojolearn::Outputs empty_record;
    CHECK(!mojolearn::detail::record_part(empty_record, "atom_ptr").present());
    const std::int64_t shape[1] = {2};
    const std::int64_t ptr[2] = {0, 3};
    const Input raw = Input::raw(ptr, MOJOLEARN_DTYPE_I64, 1, shape);
    CHECK(raw.present() && raw.data() == static_cast<const void *>(ptr) && raw.rows() == 2 &&
          raw.dtype() == MOJOLEARN_DTYPE_I64);
}

void threads() {
    // two models of one family on two threads at once: the core's process-wide lock (a kind without
    // MOJOLEARN_GIL_FREE, core/process_lock.mojo) or the core's tracing (a kind with it) keeps them apart; each gives
    // the serial answer
    const Input x(kX.data(), kRows, kCols);
    mojolearn::KMeans::Params p;
    p.n_clusters = 2;
    p.random_state = 0;
    mojolearn::KMeans serial(p);
    serial.fit(x);
    const Matrix<std::int32_t> expected = serial.predict(x);
    Matrix<std::int32_t> got[2];
    std::string failed[2];
    auto work = [&](int t) {
        try {
            mojolearn::KMeans km(p);
            for (int round = 0; round < 8; ++round) km.fit(x);
            got[t] = km.predict(x);
        } catch (const std::exception &e) {
            failed[t] = e.what();
        }
    };
    std::thread a(work, 0), b(work, 1);
    a.join();
    b.join();
    for (int t = 0; t < 2; ++t) {
        CHECK(failed[t].empty());
        CHECK(got[t].size() == expected.size() &&
              std::memcmp(got[t].data(), expected.data(),
                          static_cast<std::size_t>(expected.size()) * sizeof(std::int32_t)) == 0);
    }
}

} // namespace

int main() {
    try {
        (void)mojolearn::column();  // the library's C API version and schema hash, first
    } catch (const std::exception &e) {
        check::fail(__LINE__, std::string("the library: ") + e.what());
        return check::summary("runtime");
    }
    check::expect_ok(__LINE__, ownership, "ownership");
    check::expect_ok(__LINE__, errors, "errors");
    check::expect_ok(__LINE__, views_and_copies, "views and copies");
    check::expect_ok(__LINE__, values, "values");
    check::expect_ok(__LINE__, generated_calls, "generated calls");
    check::expect_ok(__LINE__, text_labels, "text labels");
    check::expect_ok(__LINE__, output_sizes, "output sizes");
    check::expect_ok(__LINE__, length_protocol, "length protocol");
    check::expect_ok(__LINE__, threads, "threads");
    check::expect_ok(__LINE__, digests_and_column, "training digest and the column used");
    check::expect_ok(__LINE__, params_and_clone, "set_params, get_param and clone");
    check::expect_ok(__LINE__, model_files, "model files");
    check::expect_ok(__LINE__, shapes_and_handles, "run-time shapes and handle-valued attributes");
    check::expect_ok(__LINE__, result_outputs, "RESULT, X-less and two-output methods");
    check::expect_ok(__LINE__, partial_fit_labels, "a partial fit on text labels with its classes");
    check::expect_ok(__LINE__, x_less_rows, "X-less rows methods sized by y's rows; a sparse pattern matrix");
    check::expect_ok(__LINE__, sparse_and_values, "a sparse X, INTEGERS and TEXTS values");
    check::expect_ok(__LINE__, second_wave_forms, "the second wave's forms (tuple texts, lent, digest, held arrays)");
    check::expect_ok(__LINE__, fourth_wave_forms, "the fourth wave's forms (folds, lent float32, containers, records)");
    check::expect_ok(__LINE__, table_x_and_todays_words, "the table X's descriptor words and today's notice categories");
    return check::summary("runtime");
}
