// SPDX-License-Identifier: Apache-2.0
//
// Replays the language-neutral conformance cases (capi/tests/conformance.json, as C++ data in the generated
// conformance_generated.hpp), as r/mojolearn/tests/testthat/test-conformance.R replays them for R:
//   - every offered method's words in the generated classes are the core's (mojolearn_estimator_method);
//   - every served estimator constructs with its defaults (and its case's construct values), and one invalid value per
//     estimator is refused with the core's exact text at the stage Python refuses it (construct: the constructor;
//     else: the fit);
//   - an unknown fit keyword is refused in Python's words; numeric labels are encoded by the core and predicted back;
//     TEXT labels are encoded by the core in code-point order (classes_text()), predicted back as the texts and scored
//     as texts; a target axis; the column, the device and numeric_mode by the library's rule, the fitted digest;
//   - an estimator the C path does not serve yet is refused by name;
//   - every served function's inline cases (capi/tests/function_conformance.json): the outputs by name to their
//     tolerance (0: the same bits), the refusal texts, the unknown keyword, the same call twice.
//
//     mojolearn_cpp_conformance [shard count]      runs the cases whose index % count == shard (default: all)
//
// PARALLEL PLAN (AGENTS.md, hard rule of 2026-11-07): the cases are independent units; ctest runs one process per
// shard, as many shards as the host has cores (cpp/CMakeLists.txt MOJOLEARN_CPP_TEST_SHARDS). Processes, not threads:
// the C library lets a family without MOJOLEARN_GIL_FREE run one operation at a time per process.
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "check.hpp"
#include "conformance_generated.hpp"
#include "mojolearn/estimators.hpp"

using conformance::Case;
using conformance::FitY;
using conformance::Served;
using mojolearn::Estimator;
using mojolearn::Input;
using mojolearn::Keywords;
using mojolearn::Value;

namespace {

Input case_x(const Case &c) { return Input(c.fixture->x, c.fixture->rows, c.fixture->cols); }

/// The case's construct values with `param` set to `value` (the case's own value replaced, never repeated).
Keywords with(const Case &c, const char *param, const Value &value) {
    Keywords k;
    for (const auto &item : c.construct.items()) {
        if (item.first != param) k.set(item.first, item.second);
    }
    k.set(param, value);
    return k;
}

/// A column of ones, one per fixture row: X of a LABEL_COUNTS fit (MultiLabelBinarizer's ragged input: one label a
/// row, the fixture's codes; capi/tests/capi_smoke.c `case_fit_of`).
const std::vector<float> &ones_of(const Case &c) {
    static thread_local std::vector<float> ones;
    ones.assign(static_cast<std::size_t>(c.fixture->rows), 1.0f);
    return ones;
}

/// The fit of a case: a classifier's y is the fixture's class codes 0 .. classes-1 given as NUMERIC int32 labels (the
/// core encodes them: the same classes, in the same order), a regressor's y the fixture's targets, else no y. The fit's
/// form (lane A3-CPP, the case's fit_form): y only (no X: a label transformer's labels; a forecaster's series, one row
/// of targets as capi_smoke.c passes it), or the label counts of a column of ones.
void fit_case(Estimator &m, const Case &c, const Keywords &extra = Keywords()) {
    // the case's fit_keywords on EVERY fit (capi_smoke.c's FK values; lane AUDIT-W2-GEN), then the call's own
    Keywords keywords = c.fit_keywords;
    for (const auto &item : extra.items()) keywords.set(item.first, item.second);
    Input X = case_x(c);
    if (c.x3) {
        // X of rank 3 (n x t x f): the fixture's rows x cols as n x cols x 1 (MOJOLEARN_X_STEPS(cols), as capi_smoke.c)
        X = Input(c.fixture->x, {c.fixture->rows, c.fixture->cols, 1});
    }
    if (c.fit_form == conformance::FitForm::y_only) {
        X = Input();
    } else if (c.fit_form == conformance::FitForm::label_counts) {
        X = Input(ones_of(c).data(), c.fixture->rows, 1);
    }
    if (c.fit_y == FitY::labels) {
        m.fit(X, Input(c.fixture->y_codes, {c.fixture->n_codes}), Input(), keywords);
    } else if (c.fit_y == FitY::targets && c.fit_form == conformance::FitForm::y_only) {
        m.fit(X, Input(c.fixture->y, 1, c.fixture->n_y), Input(), keywords);
    } else if (c.fit_y == FitY::targets) {
        m.fit(X, Input(c.fixture->y, {c.fixture->n_y}), Input(), keywords);
    } else {
        m.fit(X, Input(), Input(), keywords);
    }
}

/// What the runner leaves out, with its reason (a skip is never silent): printed, never counted as a pass or a failure.
void note(const std::string &left) { std::printf("LEFT: %s\n", left.c_str()); }

void method_words(std::size_t shard, std::size_t count) {
    for (std::size_t k = shard; k < conformance::methods.size(); k += count) {
        const conformance::MethodRow &row = conformance::methods[k];
        const std::string what = std::string(row.estimator) + "." + row.method;
        std::int64_t op = 0, fit_output = 0, inputs = 0, output = 0, dtype = 0, role = 0, query = -1, rank = 0;
        const std::int64_t rc = mojolearn_estimator_method(row.estimator, row.method, 0, nullptr, 0, nullptr, &op,
                                                           &fit_output, &inputs, &output, &dtype, &role, &query);
        if (rc != 0) {
            check::fail(__LINE__, what + ": mojolearn_estimator_method refused it");
            continue;
        }
        const mojolearn::detail::Method &w = row.words;
        if (op != w.op || fit_output != w.fit_output || inputs != w.inputs || output != w.output || role != w.role ||
            query != w.query) {
            check::fail(__LINE__, what + ": the generated words (op " + std::to_string(w.op) + ", fit_output " +
                                      std::to_string(w.fit_output) + ", inputs " + std::to_string(w.inputs) +
                                      ", output " + std::to_string(w.output) + ", role " + std::to_string(w.role) +
                                      ", query " + std::to_string(w.query) + ") are not the core's (" +
                                      std::to_string(op) + ", " + std::to_string(fit_output) + ", " +
                                      std::to_string(inputs) + ", " + std::to_string(output) + ", " +
                                      std::to_string(role) + ", " + std::to_string(query) + ")");
        } else {
            check::pass();
        }
        if (mojolearn_estimator_method_output(row.estimator, row.method, 0, nullptr, 0, nullptr, nullptr, &rank) != 0) {
            check::fail(__LINE__, what + ": mojolearn_estimator_method_output refused it");
        } else if (w.output == MOJOLEARN_OUTPUT_ROWS && rank != w.rank) {
            check::fail(__LINE__, what + ": output rank " + std::to_string(w.rank) + ", the core's " +
                                      std::to_string(rank));
        } else {
            check::pass();
        }
    }
}

void one_case(const Case &c, const mojolearn::Column &col) {
    const std::string est = c.estimator;
    const Input X = case_x(c);

    // every estimator constructs with its defaults
    check::expect_ok(__LINE__, [&] { Estimator m(est, c.construct); }, est + ": construct with defaults");

    // a GPU-only estimator (IVFIndex) on a CPU library: constructed, its fit refused in words naming the GPU
    // (capi/tests/capi_smoke.c `case_gpu_only_here`); nothing after a fit can be replayed here
    if (c.gpu_only && col.device == "cpu") {
        try {
            Estimator m(est, c.construct);
            fit_case(m, c);
            check::fail(__LINE__, est + ": a GPU-only fit ran on a CPU library");
        } catch (const mojolearn::Error &e) {
            if (std::string(e.what()).find("needs a GPU") == std::string::npos) {
                check::fail(__LINE__, est + ": a GPU-only fit on a CPU library: <" + e.what() + ">");
            } else {
                check::pass();
            }
        }
        note(est + ": GPU-only; its fit cases need a GPU library");
        return;
    }
    const bool xy = c.fit_form == conformance::FitForm::xy && !c.x3;
    if (!xy && (c.labels || c.targets > 0)) {
        note(est + ": its labels / target-axis cases fit and predict a matrix X, which its fit form (y only, label "
                   "counts, or X of rank 3) does not take");
    }

    // one invalid value, refused at its stage with the core's text
    if (c.has_refusal) {
        const Keywords bad = with(c, c.param, c.value);
        if (std::string(c.stage) == "construct") {
            check::expect_error(__LINE__, [&] { Estimator m(est, bad); }, c.text, est + ": the construct refusal");
        } else {
            check::expect_error(
                __LINE__,
                [&] {
                    Estimator m(est, bad);
                    fit_case(m, c);
                },
                c.text, est + ": the " + c.stage + " refusal");
        }
    }

    // an unknown fit keyword, in Python's words
    check::expect_error(
        __LINE__,
        [&] {
            Estimator m(est, c.construct);
            fit_case(m, c, Keywords{{"bogus", true}});
        },
        c.unknown_keyword, est + ": an unknown fit keyword");

    // numeric labels: the core encodes them, predicts them back as numbers and keeps classes_
    if (c.labels && xy) {
        check::expect_ok(
            __LINE__,
            [&] {
                std::vector<double> labels;
                for (std::int64_t i = 0; i < c.fixture->n_codes; ++i) labels.push_back(10.0 * c.fixture->y_codes[i]);
                Estimator m(est, c.construct);
                m.fit(X, labels, Input(), c.fit_keywords);
                const mojolearn::Matrix<double> classes = m.attribute<double>("classes_");
                CHECK(classes.size() == 2 && classes[0] == 0.0 && classes[1] == 10.0);
                const mojolearn::Matrix<double> p = m.call<double>("predict", X);
                CHECK(p.size() == c.fixture->rows);
                std::int64_t hits = 0;
                bool only_labels = true;
                for (std::int64_t i = 0; i < p.size(); ++i) {
                    only_labels = only_labels && (p[i] == 0.0 || p[i] == 10.0);
                    hits += p[i] == labels[static_cast<std::size_t>(i)] ? 1 : 0;
                }
                CHECK(only_labels);
                if (c.score == Served::served) {
                    const double s = m.call_number("score", X, labels);
                    CHECK(std::fabs(s - static_cast<double>(hits) / static_cast<double>(p.size())) < 1e-9);
                } else if (c.score == Served::absent) {
                    check::expect_error(__LINE__, [&] { (void)m.call_number("score", X, labels); },
                                        "AttributeError: '" + est + "' object has no attribute 'score'",
                                        est + ": score absent");
                }
            },
            est + ": numeric labels");

        // TEXT labels (capi/mojolearn_core.h "THE LABELS RULE"): code 0 is "beta", code 1 "Alpha", so the core's order
        // (Python's sorted str, by code point: "Alpha" < "beta") is the reverse of the codes'; predict_text answers the
        // labels the core writes (ABI 14); score takes the texts
        check::expect_ok(
            __LINE__,
            [&] {
                std::vector<std::string> labels;
                for (std::int64_t i = 0; i < c.fixture->n_codes; ++i) {
                    labels.push_back(c.fixture->y_codes[i] == 0 ? "beta" : "Alpha");
                }
                const mojolearn::TextLabels packed(labels);
                Estimator m(est, c.construct);
                m.fit(X, packed, Input(), c.fit_keywords);
                CHECK(m.classes_text() == (std::vector<std::string>{"Alpha", "beta"}));
                const std::vector<std::string> p = m.call_text("predict", X);
                CHECK(static_cast<std::int64_t>(p.size()) == c.fixture->rows);
                std::int64_t hits = 0;
                bool only_labels = true;
                for (std::size_t i = 0; i < p.size(); ++i) {
                    only_labels = only_labels && (p[i] == "Alpha" || p[i] == "beta");
                    hits += (i < labels.size() && p[i] == labels[i]) ? 1 : 0;
                }
                CHECK(only_labels);
                const mojolearn::Matrix<std::int32_t> index = m.call<std::int32_t>("predict", X);
                bool mapped = index.size() == static_cast<std::int64_t>(p.size());
                for (std::int64_t i = 0; mapped && i < index.size(); ++i) {
                    mapped = (index[i] == 0 ? "Alpha" : "beta") == p[static_cast<std::size_t>(i)];
                }
                CHECK(mapped);
                if (c.score == Served::served) {
                    const double s = m.call_number("score", X, packed);
                    CHECK(std::fabs(s - static_cast<double>(hits) / static_cast<double>(p.size())) < 1e-9);
                }
            },
            est + ": text labels");
    }

    // a target axis: the fit takes two targets; one prediction column per target where the estimator has a predict
    // (`targets` is set from the fit's y alone, tools/ops/gen_member_schema.py admit_cases: UMAP's supervised fit takes
    // a target axis and UMAP has no predict, as in Python); one intercept per target where there is an intercept_
    if (c.targets > 0 && xy) {
        check::expect_ok(
            __LINE__,
            [&] {
                const std::int64_t n = c.fixture->n_y;
                std::vector<double> Y(static_cast<std::size_t>(2 * n));
                for (std::int64_t i = 0; i < n; ++i) {
                    Y[static_cast<std::size_t>(2 * i)] = c.fixture->y[i];
                    Y[static_cast<std::size_t>(2 * i + 1)] = 2.0 * c.fixture->y[i];
                }
                Estimator m(est, c.construct);
                m.fit(X, Input(Y.data(), n, 2), Input(), c.fit_keywords);
                const bool predicts = mojolearn_estimator_method(c.estimator, "predict", 0, nullptr, 0, nullptr, nullptr,
                                                                 nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                 nullptr) == 0;
                if (predicts) {
                    const mojolearn::Matrix<double> p = m.call<double>("predict", X);
                    CHECK(p.rows() == c.fixture->rows && p.cols() == 2);
                }
                if (c.intercept == Served::served) {
                    CHECK(m.attribute<double>("intercept_").size() == 2);
                } else if (c.intercept == Served::absent) {
                    check::expect_error(__LINE__, [&] { (void)m.attribute<double>("intercept_"); },
                                        "AttributeError: '" + est + "' object has no attribute 'intercept_'",
                                        est + ": intercept_ absent");
                }
            },
            est + ": a target axis");
    }

    // the fitted digest: a function of the fit (one column; the columns are compared by the release's verify)
    if (c.digest && col.numeric_mode == "fast") {
        check::expect_error(
            __LINE__,
            [&] {
                Estimator m(est, c.construct);
                fit_case(m, c);
                (void)m.fitted_digest();
            },
            // the core's whole words (core/member_digest.mojo `member_digest_hex`; capi/tests/capi_smoke.c asserts them)
            "AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, so a fast "
            "model has no digest",
            est + ": no digest in fast mode");
    } else if (c.digest) {
        check::expect_ok(
            __LINE__,
            [&] {
                Estimator a(est, c.construct), b(est, c.construct);
                fit_case(a, c);
                fit_case(b, c);
                const std::string da = a.fitted_digest(), db = b.fitted_digest();
                bool hex = da.size() == 64;
                for (char ch : da) hex = hex && ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
                CHECK(hex);
                CHECK(da == db);
            },
            est + ": the fitted digest");
    }

    // device by the library's rule: its own device runs; the other column's is refused in words
    if (c.has_device) {
        const conformance::ColumnCase &side = col.device == "cpu" ? c.device_on_cpu : c.device_on_gpu;
        check::expect_ok(__LINE__, [&] { Estimator m(est, with(c, side.param, Value(col.device))); },
                         est + ": device of the library's own column");
        const Keywords other = with(c, side.param, Value(side.value));
        if (std::string(side.stage) == "construct") {
            check::expect_error(__LINE__, [&] { Estimator m(est, other); }, side.text, est + ": the other device");
        } else {
            check::expect_error(
                __LINE__,
                [&] {
                    Estimator m(est, other);
                    fit_case(m, c);
                },
                side.text, est + ": the other device");
        }
    }

    // numeric_mode: a fast library refuses `identical`; an identical library answers `fast` with its identical kernels
    if (c.has_mode) {
        if (col.numeric_mode == "fast") {
            check::expect_error(
                __LINE__,
                [&] {
                    Estimator m(est, with(c, c.mode_on_fast.param, Value(c.mode_on_fast.value)));
                    fit_case(m, c);
                },
                c.mode_on_fast.text, est + ": identical asked of a fast library");
        } else {
            check::expect_ok(
                __LINE__,
                [&] {
                    Estimator m(est, with(c, c.mode_on_fast.param, Value("fast")));
                    fit_case(m, c);
                },
                est + ": fast asked of an identical library");
        }
    }
}

// ---- the function cases ----

/// A case array as the call takes it: its extents when the case gives a "shape" (rank 0 .. 8), else rows x cols (a
/// vector when cols is 0). The case's own pointer: nothing copied.
template <class T>
Input case_array(const T *data, const conformance::FunctionArray &a) {
    if (!a.shape.empty()) return Input::shaped(data, a.shape);
    if (a.cols > 0) return Input(data, {a.rows, a.cols});
    return Input(data, {a.rows});
}

Input function_input(const conformance::FunctionArray &a) {
    switch (a.dtype) {
    case MOJOLEARN_DTYPE_F32:
        return case_array(static_cast<const float *>(a.data), a);
    case MOJOLEARN_DTYPE_F64:
        return case_array(static_cast<const double *>(a.data), a);
    case MOJOLEARN_DTYPE_I32:
        return case_array(static_cast<const std::int32_t *>(a.data), a);
    case MOJOLEARN_DTYPE_U8:
        return case_array(static_cast<const std::uint8_t *>(a.data), a);
    case MOJOLEARN_DTYPE_U32:
        return case_array(static_cast<const std::uint32_t *>(a.data), a);
    case MOJOLEARN_DTYPE_I8:
        return case_array(static_cast<const std::int8_t *>(a.data), a);
    case MOJOLEARN_DTYPE_C64:  // (re, im) float parts: std::complex<float>'s layout
        return case_array(static_cast<const std::complex<float> *>(a.data), a);
    case MOJOLEARN_DTYPE_C128:
        return case_array(static_cast<const std::complex<double> *>(a.data), a);
    case MOJOLEARN_DTYPE_TEXT:  // rows NUL-ended values, viewed
        return Input::texts(static_cast<const char *>(a.data), a.rows);
    default:
        return case_array(static_cast<const std::int64_t *>(a.data), a);
    }
}

/// The number of doubles an output compares as: a complex field's (re, im) parts (capi/tests/function_smoke.c reads
/// it into a float64 dst as 2 x count parts), else its elements.
std::int64_t parts_of(const mojolearn::AnyArray &a) {
    const bool complex = a.dtype() == MOJOLEARN_DTYPE_C64 || a.dtype() == MOJOLEARN_DTYPE_C128;
    return complex ? 2 * a.size() : a.size();
}

/// Element (or complex part) k of an output array, as a double (its own dtype read as stored).
double element(const mojolearn::AnyArray &a, std::int64_t k) {
    switch (a.dtype()) {
    case MOJOLEARN_DTYPE_F32:
        return static_cast<double>(a.data<float>()[k]);
    case MOJOLEARN_DTYPE_F64:
        return a.data<double>()[k];
    case MOJOLEARN_DTYPE_I32:
        return static_cast<double>(a.data<std::int32_t>()[k]);
    case MOJOLEARN_DTYPE_I64:
        return static_cast<double>(a.data<std::int64_t>()[k]);
    case MOJOLEARN_DTYPE_U8:
        return static_cast<double>(a.data<std::uint8_t>()[k]);
    case MOJOLEARN_DTYPE_U32:
        return static_cast<double>(a.data<std::uint32_t>()[k]);
    case MOJOLEARN_DTYPE_I8:
        return static_cast<double>(a.data<std::int8_t>()[k]);
    case MOJOLEARN_DTYPE_C64: {
        const std::complex<float> z = a.data<std::complex<float>>()[k / 2];
        return static_cast<double>(k % 2 == 0 ? z.real() : z.imag());
    }
    case MOJOLEARN_DTYPE_C128: {
        const std::complex<double> z = a.data<std::complex<double>>()[k / 2];
        return k % 2 == 0 ? z.real() : z.imag();
    }
    default:
        return std::numeric_limits<double>::quiet_NaN();
    }
}

/// An expected value against the actual one: tolerance 0 is the same bits in the output's own precision (a float32
/// output against the expected value rounded to float32); NaN matches NaN.
bool matches(double expected, double actual, double tolerance, bool f32) {
    if (std::isnan(expected)) return std::isnan(actual);
    if (expected == actual) return true;
    if (tolerance == 0.0) return f32 && static_cast<float>(expected) == static_cast<float>(actual);
    return std::fabs(expected - actual) <= tolerance;
}

void expect_output(const mojolearn::Outputs &out, const conformance::FunctionExpect &x, const std::string &what) {
    const mojolearn::Outputs::Entry &e = out.at(x.name);
    if (!e.present) {
        check::fail(__LINE__, what + ": output " + x.name + " is absent");
        return;
    }
    // lane AUDIT-W2-GEN (ABI 11): the field's dtype, a TEXT field's exact text (up to its first NUL: its first value,
    // as capi/tests/function_smoke.c compares it) and the field's extents, when the case states them
    if (x.dtype >= 0 && e.kind != MOJOLEARN_OUTPUT_KIND_SCALAR) {
        // a present array output with no array of its own is a TEXT field (its values in texts)
        const std::int64_t got = e.array.dtype() < 0 ? MOJOLEARN_DTYPE_TEXT : e.array.dtype();
        if (got != x.dtype) {
            check::fail(__LINE__, what + ": output " + x.name + " has dtype " + std::to_string(got) + ", the case " +
                                      std::to_string(x.dtype));
            return;
        }
    }
    if (x.text != nullptr) {
        const std::string got = e.texts.empty() ? std::string() : e.texts[0];
        if (got == x.text) {
            check::pass();
        } else {
            check::fail(__LINE__, what + ": output " + x.name + " is the text <" + got + ">, the case <" + x.text + ">");
        }
        if (x.count == 0) return;
    }
    if (x.has_shape && e.kind != MOJOLEARN_OUTPUT_KIND_SCALAR) {
        bool same = e.array.rank() == static_cast<std::int64_t>(x.shape.size());
        for (std::size_t a = 0; same && a < x.shape.size(); ++a) same = e.array.extent(a) == x.shape[a];
        if (!same) {
            check::fail(__LINE__, what + ": output " + x.name + " has another shape than the case's");
            return;
        }
    }
    if (e.kind == MOJOLEARN_OUTPUT_KIND_SCALAR) {
        CHECK(x.count == 1 && matches(x.values[0], e.number, x.tolerance, false));
        return;
    }
    if (parts_of(e.array) != x.count) {
        check::fail(__LINE__, what + ": output " + x.name + " holds " + std::to_string(parts_of(e.array)) +
                                  " values, the case " + std::to_string(x.count));
        return;
    }
    const bool f32 = e.array.dtype() == MOJOLEARN_DTYPE_F32 || e.array.dtype() == MOJOLEARN_DTYPE_C64;
    bool same = true;
    for (std::int64_t k = 0; k < x.count; ++k) same = same && matches(x.values[k], element(e.array, k), x.tolerance, f32);
    if (same) {
        check::pass();
    } else {
        check::fail(__LINE__, what + ": output " + x.name + " differs from the case's values");
    }
}

/// Two calls' outputs: the same bits.
bool same_bits(const mojolearn::Outputs &a, const mojolearn::Outputs &b) {
    if (a.size() != b.size()) return false;
    for (std::size_t k = 0; k < a.size(); ++k) {
        const mojolearn::Outputs::Entry &x = a[k], &y = b[k];
        if (x.present != y.present) return false;
        if (x.kind == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            if (std::memcmp(&x.number, &y.number, sizeof x.number) != 0) return false;
            continue;
        }
        if (x.texts != y.texts) return false;  // a TEXT field (ABI 11)
        if (x.array.dtype() != y.array.dtype() || x.array.bytes() != y.array.bytes()) return false;
        if (x.array.bytes() > 0 &&
            std::memcmp(x.array.raw(), y.array.raw(), static_cast<std::size_t>(x.array.bytes())) != 0) {
            return false;
        }
    }
    return true;
}

void function_entry(const conformance::FunctionEntry &f) {
    const std::string path = f.function;
    if (f.skip != nullptr) {  // not called: c_pending, or not offered by the C++ adapter (its reason)
        note(path + ": " + f.skip);
        return;
    }
    std::unique_ptr<mojolearn::detail::FunctionTable> table;
    check::expect_ok(__LINE__, [&] { table.reset(new mojolearn::detail::FunctionTable(f.function)); },
                     path + ": found by its path");
    if (!table) return;
    // a case's arrays as the call takes them, by key (the case's own pointers: nothing copied)
    struct Call {
        std::vector<const char *> names;
        std::vector<Input> arrays;
    };
    auto call_of = [](const conformance::FunctionCase &c) {
        Call call;
        for (const conformance::FunctionArray &a : c.arrays) {
            call.names.push_back(a.key);
            call.arrays.push_back(function_input(a));
        }
        return call;
    };
    auto run = [&](const Call &call, const Keywords &keywords) {
        const mojolearn::detail::Pack values = mojolearn::detail::pack(keywords);
        return table->call(call.names.data(), call.arrays.data(), call.arrays.size(), values);
    };
    for (std::size_t j = 0; j < f.cases.size(); ++j) {
        const conformance::FunctionCase &c = f.cases[j];
        const std::string what = path + " case " + std::to_string(j) + " (" + c.source + ")";
        const Call call = call_of(c);
        if (c.refusal != nullptr) {
            check::expect_error(__LINE__, [&] { (void)run(call, c.values); }, c.refusal, what + ": its refusal");
            continue;
        }
        mojolearn::Outputs out;
        bool ran = false;
        check::expect_ok(__LINE__, [&] { out = run(call, c.values); ran = true; }, what);
        if (!ran) continue;
        for (const conformance::FunctionExpect &x : c.expect) expect_output(out, x, what);
        if (f.twice) {
            check::expect_ok(__LINE__, [&] { CHECK(same_bits(out, run(call, c.values))); }, what + ": the same call twice");
        }
    }
    // the unknown keyword and the schema's refusal, with the first case's arrays (the refusal is met after the arrays'
    // keys: tools/ops/gen_function_schema.py `conformance_entry`)
    // ... taken from the first case that SUCCEEDS (a refused case's own values would be refused first, in other words);
    // a function that takes arrays and has no such case cannot be given them: both are left out, with the reason
    // (lane AUDIT-A2-CPP; the R runner does the same)
    const conformance::FunctionCase *good = nullptr;
    for (const conformance::FunctionCase &c : f.cases) {
        if (c.refusal == nullptr) {
            good = &c;
            break;
        }
    }
    if (f.owes_case) note(path + " owes a case (no inline case in the schema)");
    if (good == nullptr && f.required_arrays > 0) {
        note(path + " takes " + std::to_string(f.required_arrays) +
             " arrays and has no succeeding case to take them from: the unknown keyword and the stated refusal are not "
             "replayed");
        return;
    }
    const Call first = good == nullptr ? Call() : call_of(*good);
    const Keywords base = good == nullptr ? Keywords() : good->values;
    if (f.unknown_keyword != nullptr) {
        Keywords bogus = base;
        bogus.set("bogus", true);
        check::expect_error(__LINE__, [&] { (void)run(first, bogus); }, f.unknown_keyword, path + ": an unknown keyword");
    }
    if (f.has_refusal) {
        Keywords bad;
        for (const auto &item : base.items()) {
            if (item.first != f.refusal_param) bad.set(item.first, item.second);
        }
        bad.set(f.refusal_param, f.refusal_value);
        check::expect_error(__LINE__, [&] { (void)run(first, bad); }, f.refusal_text, path + ": the schema's refusal");
    }
}

} // namespace

int main(int argc, char **argv) {
    std::size_t shard = 0, count = 1;
    if (argc == 3) {
        shard = static_cast<std::size_t>(std::strtoul(argv[1], nullptr, 10));
        count = static_cast<std::size_t>(std::strtoul(argv[2], nullptr, 10));
    }
    if (count == 0 || shard >= count) {
        std::fprintf(stderr, "usage: %s [shard count] (0 <= shard < count)\n", argv[0]);
        return 2;
    }

    mojolearn::Column col;
    try {
        col = mojolearn::column();  // checks the library's C API version and schema hash first
    } catch (const std::exception &e) {
        check::fail(__LINE__, std::string("the library: ") + e.what());
        return check::summary("conformance");
    }
    CHECK(col.device == "cpu" || col.device == "gpu");
    CHECK(col.numeric_mode == "identical" || col.numeric_mode == "fast");
    CHECK(conformance::schema_hash == mojolearn::generated::schema_hash);
    CHECK(mojolearn_core_schema_hash() == conformance::schema_hash);

    method_words(shard, count);

    const std::vector<Case> cases = conformance::cases();
    for (std::size_t k = shard; k < cases.size(); k += count) one_case(cases[k], col);

    // an estimator the C path does not serve yet is refused by name, before any parameter is read
    for (std::size_t k = shard; k < conformance::skipped.size(); k += count) {
        const conformance::Skipped &s = conformance::skipped[k];
        if (!s.refused_by_name) {
            // a spec value (no fit), a nested-only or own-smoke case, or one C++ does not offer: never silent
            note(std::string(s.estimator) + ": " + s.reason);
            continue;
        }
        if (s.text != nullptr) {
            check::expect_error(__LINE__, [&] { Estimator m(s.estimator); }, s.text,
                                std::string(s.estimator) + ": refused by name in its c_pending words");
        } else {
            check::expect_refused(__LINE__, [&] { Estimator m(s.estimator); },
                                  std::string(s.estimator) + ": refused by name (no route in this library)");
        }
    }

    // the functions' inline cases, sharded as the estimators' (each function an independent unit)
    const std::vector<conformance::FunctionEntry> functions = conformance::function_entries();
    for (std::size_t k = shard; k < functions.size(); k += count) function_entry(functions[k]);

    // lane adapter-split-key: a split method's per-output form (split_by_attribute), on the first shard only
    if (shard == 0) {
        try {
            conformance::split_cases([](const char *what, bool passed) {
                if (passed) {
                    check::pass();
                } else {
                    check::fail(__LINE__, std::string(what) + ": the per-output parts differ from the core's counts");
                }
            });
        } catch (const std::exception &e) {
            check::fail(__LINE__, std::string("split cases: ") + e.what());
        }
    }
    return check::summary("conformance");
}
