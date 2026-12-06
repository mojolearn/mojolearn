// SPDX-License-Identifier: Apache-2.0
//
// Replays the language-neutral conformance cases (capi/tests/conformance.json, as C++ data in the generated
// conformance_generated.hpp), as r/mojolearn/tests/testthat/test-conformance.R replays them for R:
//   - every offered method's words in the generated classes are the core's (mojolearn_estimator_method);
//   - every served estimator constructs with its defaults (and its case's construct values), and one invalid value per
//     estimator is refused with the core's exact text at the stage Python refuses it (construct: the constructor;
//     else: the fit);
//   - an unknown fit keyword is refused in Python's words; numeric labels are encoded by the core and predicted back;
//     a target axis; the column, the device and numeric_mode by the library's rule, the fitted digest;
//   - an estimator the C path does not serve yet is refused by name.
//
//     mojolearn_cpp_conformance [shard count]      runs the cases whose index % count == shard (default: all)
//
// PARALLEL PLAN (AGENTS.md, hard rule of 2026-11-07): the cases are independent units; ctest runs one process per
// shard, as many shards as the host has cores (cpp/CMakeLists.txt MOJOLEARN_CPP_TEST_SHARDS). Processes, not threads:
// the C library lets a family without MOJOLEARN_GIL_FREE run one operation at a time per process.
#include <cmath>
#include <cstdint>
#include <cstdlib>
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

/// The fit of a case: a classifier's y is the fixture's class codes 0 .. classes-1 given as NUMERIC int32 labels (the
/// core encodes them: the same classes, in the same order), a regressor's y the fixture's targets, else no y.
void fit_case(Estimator &m, const Case &c, const Keywords &keywords = Keywords()) {
    const Input X = case_x(c);
    if (c.fit_y == FitY::labels) {
        m.fit(X, Input(c.fixture->y_codes, {c.fixture->n_codes}), Input(), keywords);
    } else if (c.fit_y == FitY::targets) {
        m.fit(X, Input(c.fixture->y, {c.fixture->n_y}), Input(), keywords);
    } else {
        m.fit(X, Input(), Input(), keywords);
    }
}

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
    if (c.labels) {
        check::expect_ok(
            __LINE__,
            [&] {
                std::vector<double> labels;
                for (std::int64_t i = 0; i < c.fixture->n_codes; ++i) labels.push_back(10.0 * c.fixture->y_codes[i]);
                Estimator m(est, c.construct);
                m.fit(X, labels);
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
    }

    // a target axis: the fit takes two targets; one prediction column per target where the estimator has a predict
    // (`targets` is set from the fit's y alone, tools/ops/gen_member_schema.py admit_cases: UMAP's supervised fit takes
    // a target axis and UMAP has no predict, as in Python); one intercept per target where there is an intercept_
    if (c.targets > 0) {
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
                m.fit(X, Input(Y.data(), n, 2));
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
        if (!s.refused_by_name) continue;
        if (s.text != nullptr) {
            check::expect_error(__LINE__, [&] { Estimator m(s.estimator); }, s.text,
                                std::string(s.estimator) + ": refused by name in its c_pending words");
        } else {
            check::expect_refused(__LINE__, [&] { Estimator m(s.estimator); },
                                  std::string(s.estimator) + ": refused by name (no route in this library)");
        }
    }
    return check::summary("conformance");
}
