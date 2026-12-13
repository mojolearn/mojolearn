// SPDX-License-Identifier: Apache-2.0
//
// Replays the language-neutral conformance cases from THE ONE SHARED CASE FILE, src/capi/tests/conformance.cases
// (tools/ops/conformance_cases.py writes it; $MOJOLEARN_CASES names another copy, the sabotage arm's), read through
// src/capi/tests/conformance_reader.h (lane thin2-g1, adapters-dedup-PLAN.md Layer 3), as
// r/mojolearn/tests/testthat/test-conformance.R replays them for R:
//   - every offered method's words in the generated classes are the core's (mojolearn_estimator_method);
//   - every served estimator constructs with its defaults (and its case's construct values), and one invalid value per
//     estimator is refused with the core's exact text at the stage Python refuses it (construct: the constructor;
//     else: the fit);
//   - an unknown fit keyword is refused in Python's words; numeric labels are encoded by the core and predicted back;
//     TEXT labels are encoded by the core in code-point order (classes_text()), predicted back as the texts and scored
//     as texts; a target axis; the column, the device and numeric_mode by the library's rule, the fitted digest;
//   - an estimator the C path does not serve yet is refused by name;
//   - every served function's inline cases: the outputs by name to their tolerance (0: the same bits), the refusal
//     texts, the unknown keyword, the same call twice;
//   - a list-form method's per-output cut (the S records), through the generated `<method>_outputs`.
// What the case file does not hold and only the generated C++ knows (the classes offered with a fit, each offered
// method's words, the functions offered, the per-output calls) is the template's REGISTRY, tests/registry_generated.hpp
// (test-only). What the core answers (a fit's inputs: its y kind and rank-3 X; whether score / intercept_ exist; a
// function's required arrays) is read from the core here. (Deleted: conformance_generated.hpp, the cases as C++ data.)
//
//     mojolearn_cpp_conformance [shard count]      runs the records whose index % count == shard (default: all)
//
// PARALLEL PLAN (AGENTS.md, hard rule of 2026-11-07): the records are independent units; ctest runs one process per
// shard, as many shards as the host has cores (cpp/CMakeLists.txt MOJOLEARN_CPP_TEST_SHARDS). Processes, not threads:
// the C library lets a family without MOJOLEARN_GIL_FREE run one operation at a time per process. The case file is read
// once per process (one pass, seconds), then each shard replays its records.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "check.hpp"
#include "mojolearn/estimators.hpp"
#include "registry_generated.hpp"

// the shared C reader (header-only, static functions: those this runner does not call are not warned about)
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

using mojolearn::Estimator;
using mojolearn::Input;
using mojolearn::Keywords;
using mojolearn::Value;

namespace {

// ---- the case file ----------------------------------------------------------------------------------------------------

/// One JSON value of a record (a node of conformance_reader.h's arena).
struct Node {
    const cr_record *r = nullptr;
    std::int64_t i = -1;

    char kind() const { return i < 0 ? 'n' : r->nodes[i].kind; }
    bool null() const { return kind() == 'n'; }
    /// An object's entry by key, or null (Python's dict.get).
    Node get(const char *key) const { return Node{r, i < 0 ? -1 : cr_get(r, i, key)}; }
    bool has(const char *key) const { return i >= 0 && cr_get(r, i, key) >= 0; }
    /// An array's items, an object's values (each with its key), in the file's order.
    std::vector<Node> items() const {
        std::vector<Node> out;
        if (kind() != 'a' && kind() != 'o') return out;
        std::int64_t at = r->nodes[i].first;
        for (std::int64_t k = 0; k < r->nodes[i].count; ++k) {  // small-loop(one container's items)
            out.push_back(Node{r, at});
            at = r->nodes[at].next;
        }
        return out;
    }
    std::string key() const { return i >= 0 && r->nodes[i].key != nullptr ? r->nodes[i].key : ""; }
    std::string text() const {
        const char *s = cr_str(r, i);
        return s != nullptr ? s : "";
    }
    bool is_number() const { return kind() == 'i' || kind() == 'd'; }
    /// A number's value (an int's too; true 1), 0 otherwise.
    double number() const {
        switch (kind()) {
        case 'i': return r->nodes[i].number; /* read from the digits: an int beyond int64 stays its nearest double */
        case 'd': return r->nodes[i].number;
        case 't': return 1.0;
        default: return 0.0;
        }
    }
    std::int64_t integer() const { return cr_int(r, i); }
    /// Python's truth of the value.
    bool truthy() const {
        switch (kind()) {
        case 't': return true;
        case 'i': return r->nodes[i].integer != 0;
        case 'd': return r->nodes[i].number != 0.0;
        case 's': return r->nodes[i].count > 0;
        case 'a':
        case 'o': return r->nodes[i].count > 0;
        default: return false;
        }
    }
};

struct CaseFile {
    std::deque<cr_record> records;  // (a deque: a record's address never moves, its Nodes point at it)
    std::vector<Node> fixtures, members, splits, verify, functions, member_cases;
    std::int64_t schema_hash = 0;
    std::string error;

    CaseFile() = default;
    CaseFile(const CaseFile &) = delete;
    CaseFile &operator=(const CaseFile &) = delete;
    ~CaseFile() {
        for (cr_record &r : records) cr_free(&r);
    }
};

const char *case_file_path() {
    const char *given = std::getenv("MOJOLEARN_CASES");
    return given != nullptr && *given != '\0' ? given : MOJOLEARN_CASES_FILE;
}

// (Deleted, thin4-g1: `well_formed`, this runner's own check of each record's arena: the shared reader is
// bounds-checked now (thin3-core, src/capi/tests/conformance_reader.h: a malformed record prints its line, sets f.bad
// and ends the reading), so `load` reads f.bad.)

/// Reads the case file once: every record by its kind, the header's counts checked (a file replayed short fails).
bool load(CaseFile &cases) {
    cr_file f;
    // (cr_open reads $MOJOLEARN_CASES first, as case_file_path())
    if (!cr_open(&f, MOJOLEARN_CASES_FILE)) {
        cases.error = std::string("cannot open the case file ") + case_file_path();
        return false;
    }
    cr_record r;
    while (cr_next(&f, &r)) {
        cases.records.push_back(r);  // the deque owns the record now (freed once, by ~CaseFile)
        const cr_record *held = &cases.records.back();
        const Node root{held, held->root};
        switch (held->kind) {
        case 'F': cases.fixtures.push_back(root); break;
        case 'E': cases.members.push_back(root); break;
        case 'S': cases.splits.push_back(root); break;
        case 'V': cases.verify.push_back(root); break;
        case 'X': cases.functions.push_back(root); break;
        case 'M': cases.member_cases.push_back(root); break;
        default: cases.error = std::string("a record of kind ") + held->kind; break;
        }
    }
    // the shared reader's verdict: a malformed record (its line printed by cr_next) fails the run
    if (cases.error.empty() && f.bad) cases.error = "the case file holds a malformed record (its line printed above)";
    const std::pair<char, std::size_t> kinds[] = {{'F', cases.fixtures.size()}, {'E', cases.members.size()},
                                                  {'S', cases.splits.size()}, {'V', cases.verify.size()},
                                                  {'X', cases.functions.size()}, {'M', cases.member_cases.size()}};
    for (const auto &k : kinds) {
        if (cases.error.empty() && cr_count(&f, k.first) != static_cast<std::int64_t>(k.second)) {
            cases.error = std::string("the header counts ") + std::to_string(cr_count(&f, k.first)) + " " + k.first +
                          " records, the file holds " + std::to_string(k.second);
        }
    }
    // the header's "# schema_hash <n> function_schema_hash <n>", as the reader read it (no second pass over the file)
    cases.schema_hash = static_cast<std::int64_t>(f.schema_hash);
    cr_close(&f);
    if (cases.error.empty() && cases.fixtures.size() != 1) cases.error = "the case file holds no single fixture record";
    return cases.error.empty();
}

/// What the runner leaves out, with its reason (a skip is never silent): printed, never counted as a pass or a failure.
void note(const std::string &left) { std::printf("LEFT: %s\n", left.c_str()); }

/// audit r8-cpp-rust: the stated function refusals no replay can reach, counted and printed in the summary. Round 8 had
/// 17; a refused case in the same words or the verify lane's values reach 8 of them. A function this column does not
/// run is LEFT by its column refusal (parallel_classical's 3 on a CPU library); any other LEFT one must be of this list
/// (no succeeding case, no verify values without a made state, no refused case in the same words), else the run fails:
/// tokenizer_for and diffusion_pseudotime (their verify values make an estimator state), read_pairs, verify_compare and
/// verify_challenge (they read files), exporters.onnx.write (it writes a file; the record has no case and verify_none),
/// single_cell_plan (no case).
std::size_t g_refusals_left = 0;
/// audit r8-cpp-rust: function cases of another column (a "gpu" case on a CPU library), not replayed, as the C
/// runner's case_skip: counted and printed in the summary.
std::size_t g_cases_other_column = 0;
const char *const kRefusalsLeftOk[] = {"lm_corpus.tokenizer_for", "manifold.diffusion_pseudotime",
                                       "adapters.medimage.read_pairs", "verify_compare", "verify_challenge",
                                       "exporters.onnx.write", "adapters.single_cell.single_cell_plan"};

// ---- values (a value read AS ITS KIND first: plan.stated_value) -------------------------------------------------------

bool stated_int(const Node &v, std::int64_t &out) {
    if (v.kind() == 'i') {
        out = v.integer();
        return true;
    }
    if (v.kind() == 'd' && std::isfinite(v.number()) && v.number() == std::trunc(v.number())) {
        out = static_cast<std::int64_t>(v.number());
        return true;
    }
    if (v.kind() == 's') {
        const std::string t = v.text();
        char *end = nullptr;
        const long long n = std::strtoll(t.c_str(), &end, 10);
        if (!t.empty() && end != nullptr && *end == '\0') {
            out = static_cast<std::int64_t>(n);
            return true;
        }
    }
    return false;
}

/// A number, or the words inf / -inf / nan (the function cases' spelling).
bool stated_float(const Node &v, double &out) {
    if (v.is_number()) {
        out = v.number();
        return true;
    }
    if (v.kind() != 's') return false;
    std::string w = v.text();
    for (char &ch : w) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (w == "inf" || w == "+inf") {
        out = std::numeric_limits<double>::infinity();
    } else if (w == "-inf") {
        out = -std::numeric_limits<double>::infinity();
    } else if (w == "nan") {
        out = std::numeric_limits<double>::quiet_NaN();
    } else {
        char *end = nullptr;
        out = std::strtod(w.c_str(), &end);
        return !w.empty() && end != nullptr && *end == '\0';
    }
    return true;
}

bool stated_bool(const Node &v, bool &out) {
    if (v.kind() == 't' || v.kind() == 'f') {
        out = v.kind() == 't';
        return true;
    }
    if (v.is_number() && (v.number() == 0.0 || v.number() == 1.0)) {
        out = v.number() == 1.0;
        return true;
    }
    if (v.kind() == 's') {
        const std::string w = v.text();
        if (w == "true" || w == "True" || w == "1" || w == "yes") {
            out = true;
            return true;
        }
        if (w == "false" || w == "False" || w == "0" || w == "no") {
            out = false;
            return true;
        }
    }
    return false;
}

/// A construct / fit keyword / refusal value (kind, value, cols) as the Value the call passes; false (with `why`) for a
/// value of no C++ form (the caller makes it a LEFT reason).
bool case_value(const std::string &kind, const Node &v, std::int64_t cols, Value &out, std::string &why) {
    why = "the stated value of kind " + kind + " has no C++ form";
    if (kind == "None") {
        out = Value();
        return true;
    }
    if (kind == "int") {
        std::int64_t n = 0;
        if (!stated_int(v, n)) return false;
        out = Value(n);
        return true;
    }
    if (kind == "float") {
        double d = 0.0;
        if (!stated_float(v, d)) return false;
        out = Value(d);
        return true;
    }
    if (kind == "bool") {
        bool b = false;
        if (!stated_bool(v, b)) return false;
        out = Value(b);
        return true;
    }
    if (kind == "str") {
        if (v.kind() != 's') return false;
        out = Value(v.text());
        return true;
    }
    if (kind == "numbers") {
        std::vector<double> d;
        for (const Node &x : v.items()) {
            if (!x.is_number()) return false;
            d.push_back(x.number());
        }
        if (v.kind() != 'a') return false;
        out = Value::numbers(std::move(d));
        return true;
    }
    if (kind == "array") {
        if (v.kind() != 'a') return false;
        const std::vector<Node> rows = v.items();
        bool nested = !rows.empty();
        for (const Node &row : rows) nested = nested && row.kind() == 'a';
        std::vector<double> flat;
        // lane r8-cpp-rust: an element is a number or a number word ("inf" / "-inf" / "nan": the format's words, as
        // the C runner reads them; BayesianGaussianMixture's covariance_prior inf, MeanShift's nan seeds, GEE's nan
        // endog were LEFT), and a flat value with its columns stated is that many columns, row-major (an empty one
        // with 3 columns is 0 x 3: SVGP's empty inducing points; was LEFT)
        if (!nested) {
            for (const Node &x : rows) {
                double d = 0.0;
                if (!stated_float(x, d)) return false;
                flat.push_back(d);
            }
            if (cols != 0 && (cols < 0 || flat.size() % static_cast<std::size_t>(cols) != 0)) {
                why = "a flat array value of " + std::to_string(flat.size()) + " numbers with " +
                      std::to_string(cols) + " columns stated";
                return false;
            }
            out = Value::array(std::move(flat), cols);
            return true;
        }
        const std::size_t width = rows[0].items().size();
        for (const Node &row : rows) {
            const std::vector<Node> xs = row.items();
            if (xs.size() != width) {
                why = "an array value that is no matrix of numbers";
                return false;
            }
            for (const Node &x : xs) {
                double d = 0.0;
                if (!stated_float(x, d)) {
                    why = "an array value that is no matrix of numbers";
                    return false;
                }
                flat.push_back(d);
            }
        }
        out = Value::array(std::move(flat), cols != 0 ? cols : static_cast<std::int64_t>(width));
        return true;
    }
    return false;
}

/// A {param, kind, value, cols} list as Keywords; false (with `why`) when one has no C++ form.
bool keywords_of(const Node &list, Keywords &out, std::string &why) {
    static const char *const kinds[] = {"int", "float", "bool", "str", "None", "numbers", "array"};
    // the case file's other kind words: known, no C++ Value of the kind passes them (the case is LEFT with its reason)
    static const char *const unpassed[] = {"bytes", "dict", "texts", "integers", "numeric_dict", "tree", "none"};
    for (const Node &item : list.items()) {
        const std::string kind = item.get("kind").text(), param = item.get("param").text();
        bool known = false, left = false;
        for (const char *k : kinds) known = known || kind == k;
        for (const char *k : unpassed) left = left || kind == k;
        if (!known && !left && !kind.empty()) {
            // a word the case file's grammar does not have: the file is newer than this runner, never a silent skip
            check::fail(__LINE__, param + " has the unknown kind word <" + kind + ">");
        }
        if (!known) {
            why = param + " has kind " + kind + ", which the C++ replay does not pass";
            return false;
        }
        Value v;
        if (!case_value(kind, item.get("value"), item.get("cols").integer(), v, why)) {
            why = param + ": " + why;
            return false;
        }
        out.set(param, v);
    }
    return true;
}

// ---- the fixtures (the F record) --------------------------------------------------------------------------------------

struct Fixture {
    std::string name;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<std::int32_t> y_codes;
};

std::vector<Fixture> fixtures_of(const Node &record) {
    std::vector<Fixture> out;
    for (const Node &fx : record.items()) {
        // a fixture the C++ Fixture cannot hold (no rows / cols, a non-numeric x, y or y_codes) is LEFT with its reason;
        // the cases naming it are LEFT too
        Fixture f;
        f.name = fx.key();
        bool held = fx.get("rows").is_number() && fx.get("cols").is_number();
        f.rows = fx.get("rows").integer();
        f.cols = fx.get("cols").integer();
        for (const Node &v : fx.get("x").items()) {
            held = held && v.is_number();
            f.x.push_back(v.number());
        }
        for (const Node &v : fx.get("y").items()) {
            held = held && v.is_number();
            f.y.push_back(v.number());
        }
        for (const Node &v : fx.get("y_codes").items()) {
            held = held && v.is_number();
            f.y_codes.push_back(static_cast<std::int32_t>(v.integer()));
        }
        if (!held) {
            note("fixture " + f.name + ": the C++ Fixture cannot hold it (no rows / cols, or values that are no numbers)");
            continue;
        }
        out.push_back(std::move(f));
    }
    return out;
}

// ---- the member cases (the E records) ---------------------------------------------------------------------------------

enum class FitY { none, targets, labels };
enum class Served { served, absent, pending };
enum class FitForm { xy, y_only, label_counts };

/// A device or mode case: the parameter, its stage, the value given and the refusal text expected; `served`: the case
/// file's "served" (dev-cpu, wave 6 decision 8: device='cpu' on a GPU library is forwarded and SERVED, not refused).
struct ColumnCase {
    std::string param;
    std::string stage;
    std::string value;
    std::string text;
    bool served = false;
};

struct Case {
    std::string estimator;
    const Fixture *fixture = nullptr;
    Keywords construct;
    bool has_refusal = false;
    std::string param;
    Value value;
    std::string stage;
    std::string text;
    std::string unknown_keyword;
    bool labels = false;
    std::int64_t targets = 0;
    bool digest = false;
    FitY fit_y = FitY::none;
    Served score = Served::absent;
    Served intercept = Served::absent;
    bool has_device = false;
    ColumnCase device_on_cpu;
    ColumnCase device_on_gpu;
    bool has_mode = false;
    ColumnCase mode_on_fast;
    FitForm fit_form = FitForm::xy;
    bool gpu_only = false;  // its fit is refused on a CPU library (needs a GPU)
    bool x3 = false;        // its fit takes X of rank 3: the fixture as n x cols x 1
    Keywords fit_keywords;  // passed on every fit of the case
    std::string before_fit; // the X-less stage every fit runs first, by name (empty: none)
};

ColumnCase column_case(const Node &entry, const char *side) {
    const Node s = entry.get(side);
    const Node v = s.get("value");
    return ColumnCase{entry.get("param").text(), entry.get("stage").text(),
                      v.kind() == 's' ? v.text() : (v.kind() == 't' ? "True" : v.kind() == 'f' ? "False" : ""),
                      s.get("text").text(), s.get("served").kind() == 't'};
}

/// Is `name` offered by estimators.hpp with a fit (the registry)?
bool fits_in_cpp(const std::string &name) {
    for (const char *n : registry::fits) {  // small-loop(the registry's class names, once per case)
        if (name == n) return true;
    }
    return false;
}

/// The core's answer for a method / attribute of a class: present (served), absent (Python's AttributeError words) or
/// another refusal (pending: the core names why).
Served method_served(const std::string &est, const char *method) {
    try {
        (void)mojolearn::detail::method_of(est.c_str(), method);
        return Served::served;
    } catch (const mojolearn::Error &e) {
        return e.kind() == "AttributeError" ? Served::absent : Served::pending;
    }
}

Served attribute_served(const std::string &est, const char *attribute) {
    try {
        mojolearn::detail::check(mojolearn_estimator_attribute_info(est.c_str(), attribute, 0, nullptr, 0, nullptr,
                                                                    nullptr, nullptr),
                                 "estimator_attribute_info");
        return Served::served;
    } catch (const mojolearn::Error &e) {
        return e.kind() == "AttributeError" ? Served::absent : Served::pending;
    }
}

/// The case of E record `e`, or false with the reason it is left (noted by the caller). Only the facts the core
/// answers are read from it (the fit's inputs; score / intercept_), at the case's own turn.
bool member_case(const Node &e, const std::vector<Fixture> &fixtures, Case &c, std::string &left) {
    c.estimator = e.get("name").text();
    const std::string &name = c.estimator;
    if (!fits_in_cpp(name)) {
        left = name + ": not offered with a fit by the C++ adapter (estimators.hpp lists why)";
        return false;
    }
    const std::string fixture = e.has("fixture") ? e.get("fixture").text() : "shared";
    for (const Fixture &f : fixtures) {
        if (f.name == fixture) c.fixture = &f;
    }
    if (c.fixture == nullptr) {
        left = name + ": its fixture " + fixture + " is not one the C++ Fixture holds";
        return false;
    }
    std::string why;
    if (!keywords_of(e.get("construct"), c.construct, why)) {
        left = name + ": a construct value: " + why;
        return false;
    }
    if (!keywords_of(e.get("fit_keywords"), c.fit_keywords, why)) {
        left = name + ": a fit keyword: " + why;
        return false;
    }
    if (e.get("before_fit").truthy()) {
        // lane last-g1 (core11: the entry names the stage, "before_fit_method"): the X-less, keyword-free stage every
        // fit of the case runs first (AutoARIMA's search), called by its name through Estimator::call_member (a
        // PARTIAL_FIT answers no outputs). Was LEFT ("the C++ Estimator cannot call" it).
        c.before_fit = e.get("before_fit_method").text();
        if (c.before_fit.empty()) {
            left = name + ": its before_fit names no method (the case file predates before_fit_method)";
            return false;
        }
    }
    mojolearn::detail::Method fit{};
    try {
        fit = mojolearn::detail::method_of(name.c_str(), "fit");
    } catch (const mojolearn::Error &err) {
        left = name + ": the core describes no fit: " + err.what();
        return false;
    }
    // the fit's form: its number (0 xy, 1 y_only, 2 label_counts, 3 y_column, 4 y_pairs) or its word; a fit that takes
    // no X (a forecaster's fit(y)) is y_only whatever the record says (capi_smoke.c `case_fit_of` reads NO_X the same way)
    const Node form = e.get("fit_form");
    static const char *const numbered[] = {"xy", "y_only", "label_counts", "y_column", "y_pairs"};
    std::string word = form.kind() == 's' ? form.text() : "xy";
    if (form.kind() == 'i') {
        word = form.integer() >= 0 && form.integer() < 5 ? numbered[form.integer()] : std::to_string(form.integer());
    }
    if ((fit.inputs & MOJOLEARN_INPUT_X) == 0 && word != "y_column" && word != "y_pairs") word = "y_only";
    if (word == "xy") {
        c.fit_form = FitForm::xy;
    } else if (word == "y_only") {
        c.fit_form = FitForm::y_only;
    } else if (word == "label_counts") {
        c.fit_form = FitForm::label_counts;
    } else if (word == "y_column" || word == "y_pairs" || word == "epochs") {
        left = name + ": fit_form " + word + " has no replay in cpp/tests/conformance.cpp";
        return false;
    } else {
        check::fail(__LINE__, name + ": the unknown fit_form word <" + word + ">");
        left = name + ": fit_form " + word + " has no replay in cpp/tests/conformance.cpp";
        return false;
    }
    // the fit's y as the core describes it: class codes (a classifier), targets, or none
    c.fit_y = (fit.inputs & MOJOLEARN_INPUT_Y) == 0
                  ? FitY::none
                  : ((fit.inputs & MOJOLEARN_INPUT_Y_CODES) != 0 ? FitY::labels : FitY::targets);
    c.x3 = (fit.inputs & MOJOLEARN_INPUT_X3) != 0;
    const Node r = e.get("refusal");
    if (!r.null()) {
        if (case_value(r.get("kind").text(), r.get("value"), 0, c.value, why)) {
            c.has_refusal = true;
            c.param = r.get("param").text();
            c.stage = r.get("stage").text();
            c.text = r.get("text").text();
            if (c.stage != "construct" && c.stage != "fit" && c.stage != "fit_data" && c.stage != "fit_xy" &&
                c.stage != "call") {
                check::fail(__LINE__, name + ": the unknown refusal stage word <" + c.stage + ">");
            }
        } else {
            note(name + ": its refusal case: " + why);
        }
    }
    c.unknown_keyword = e.get("unknown_keyword").text();
    c.labels = e.get("labels").truthy();
    c.targets = e.get("targets").integer();
    c.digest = e.get("digest").truthy();
    c.gpu_only = e.get("gpu_only").truthy();
    const Node device = e.get("device");
    if (device.truthy()) {
        c.has_device = true;
        c.device_on_cpu = column_case(device, "on_cpu");
        c.device_on_gpu = column_case(device, "on_gpu");
    }
    const Node mode = e.get("mode");
    if (mode.truthy()) {
        c.has_mode = true;
        c.mode_on_fast = column_case(mode, "on_fast");
    }
    c.score = method_served(name, "score");
    c.intercept = attribute_served(name, "intercept_");
    return true;
}

Input case_x(const Case &c) { return Input(c.fixture->x.data(), c.fixture->rows, c.fixture->cols); }

/// The case's construct values with `param` set to `value` (the case's own value replaced, never repeated).
Keywords with(const Case &c, const std::string &param, const Value &value) {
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
/// form: y only (no X: a label transformer's labels; a forecaster's series, one row of targets as capi_smoke.c passes
/// it), or the label counts of a column of ones.
/// The case's before-fit stage, when it names one (capi_smoke.c `case_fit_call` runs it before every fit).
void before_fit(Estimator &m, const Case &c) {
    if (c.before_fit.empty()) return;
    double value = 0.0;
    (void)m.call_member(c.before_fit.c_str(), Input(), Input(), Input(), Keywords(), value);
}

void fit_case(Estimator &m, const Case &c, const Keywords &extra = Keywords()) {
    before_fit(m, c);
    // the case's fit_keywords on EVERY fit (capi_smoke.c's FK values), then the call's own
    Keywords keywords = c.fit_keywords;
    for (const auto &item : extra.items()) keywords.set(item.first, item.second);
    const Fixture &fx = *c.fixture;
    Input X = case_x(c);
    if (c.x3) {
        // X of rank 3 (n x t x f): the fixture's rows x cols as n x cols x 1 (MOJOLEARN_X_STEPS(cols), as capi_smoke.c)
        X = Input(fx.x.data(), {fx.rows, fx.cols, 1});
    }
    if (c.fit_form == FitForm::y_only) {
        X = Input();
    } else if (c.fit_form == FitForm::label_counts) {
        X = Input(ones_of(c).data(), fx.rows, 1);
    }
    const std::int64_t n_y = static_cast<std::int64_t>(fx.y.size());
    if (c.fit_y == FitY::labels) {
        m.fit(X, Input(fx.y_codes.data(), {static_cast<std::int64_t>(fx.y_codes.size())}), Input(), keywords);
    } else if (c.fit_y == FitY::targets && c.fit_form == FitForm::y_only) {
        m.fit(X, Input(fx.y.data(), 1, n_y), Input(), keywords);
    } else if (c.fit_y == FitY::targets) {
        m.fit(X, Input(fx.y.data(), {n_y}), Input(), keywords);
    } else {
        m.fit(X, Input(), Input(), keywords);
    }
}

void method_words(std::size_t shard, std::size_t count) {
    for (std::size_t k = shard; k < registry::methods.size(); k += count) {
        const registry::MethodRow &row = registry::methods[k];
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
    const Fixture &fx = *c.fixture;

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
    const bool xy = c.fit_form == FitForm::xy && !c.x3;
    if (!xy && (c.labels || c.targets > 0)) {
        note(est + ": its labels / target-axis cases fit and predict a matrix X, which its fit form (y only, label "
                   "counts, or X of rank 3) does not take");
    }

    // one invalid value, refused at its stage with the core's text
    if (c.has_refusal) {
        const Keywords bad = with(c, c.param, c.value);
        if (c.stage == "construct") {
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
                for (std::int32_t code : fx.y_codes) labels.push_back(10.0 * code);
                Estimator m(est, c.construct);
                before_fit(m, c);
                m.fit(X, labels, Input(), c.fit_keywords);
                const mojolearn::Matrix<double> classes = m.attribute<double>("classes_");
                CHECK(classes.size() == 2 && classes[0] == 0.0 && classes[1] == 10.0);
                const mojolearn::Matrix<double> p = m.call<double>("predict", X);
                CHECK(p.size() == fx.rows);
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
                for (std::int32_t code : fx.y_codes) labels.push_back(code == 0 ? "beta" : "Alpha");
                const mojolearn::TextLabels packed(labels);
                Estimator m(est, c.construct);
                before_fit(m, c);
                m.fit(X, packed, Input(), c.fit_keywords);
                CHECK(m.classes_text() == (std::vector<std::string>{"Alpha", "beta"}));
                const std::vector<std::string> p = m.call_text("predict", X);
                CHECK(static_cast<std::int64_t>(p.size()) == fx.rows);
                std::int64_t hits = 0;
                bool only_labels = true;
                for (std::size_t i = 0; i < p.size(); ++i) {
                    only_labels = only_labels && (p[i] == "Alpha" || p[i] == "beta");
                    hits += (i < labels.size() && p[i] == labels[i]) ? 1 : 0;
                }
                CHECK(only_labels);
                // lane r8-cpp-rust (wave 6 DECIDED 2): the text-label predict is the core's text labels; a typed
                // numeric read of it is refused in the runtime's words (it expected class indices: round 8, 28 lines)
                check::expect_error(
                    __LINE__, [&] { (void)m.call<std::int32_t>("predict", X); },
                    "TypeError: mojolearn: this " + est +
                        " output is text labels: read it with the method's text form (predict_text)",
                    est + ": a typed read of text-label predictions");
                if (c.score == Served::served) {
                    const double s = m.call_number("score", X, packed);
                    CHECK(std::fabs(s - static_cast<double>(hits) / static_cast<double>(p.size())) < 1e-9);
                }
            },
            est + ": text labels");
    }

    // a target axis: the fit takes two targets; one prediction column per target where the estimator has a predict
    // (`targets` is set from the fit's y alone: UMAP's supervised fit takes a target axis and UMAP has no predict, as
    // in Python); one intercept per target where there is an intercept_
    if (c.targets > 0 && xy) {
        check::expect_ok(
            __LINE__,
            [&] {
                const std::int64_t n = static_cast<std::int64_t>(fx.y.size());
                std::vector<double> Y(static_cast<std::size_t>(2 * n));
                for (std::int64_t i = 0; i < n; ++i) {
                    Y[static_cast<std::size_t>(2 * i)] = fx.y[static_cast<std::size_t>(i)];
                    Y[static_cast<std::size_t>(2 * i + 1)] = 2.0 * fx.y[static_cast<std::size_t>(i)];
                }
                Estimator m(est, c.construct);
                before_fit(m, c);
                m.fit(X, Input(Y.data(), n, 2), Input(), c.fit_keywords);
                if (method_served(est, "predict") == Served::served) {
                    const mojolearn::Matrix<double> p = m.call<double>("predict", X);
                    CHECK(p.rows() == fx.rows && p.cols() == 2);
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

    // device by the library's rule: its own device runs; the other column's is refused in words, or SERVED where the
    // case says so (wave 6 decision 8: device='cpu' on a GPU library is forwarded to the CPU library beside it)
    if (c.has_device) {
        const ColumnCase &side = col.device == "cpu" ? c.device_on_cpu : c.device_on_gpu;
        check::expect_ok(__LINE__, [&] { Estimator m(est, with(c, side.param, Value(col.device))); },
                         est + ": device of the library's own column");
        const Keywords other = with(c, side.param, Value(side.value));
        if (side.served) {
            check::expect_ok(
                __LINE__,
                [&] {
                    Estimator m(est, other);
                    fit_case(m, c);
                },
                est + ": the other device, served");
        } else if (side.stage == "construct") {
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

/// E record `e`: a whole skip (spec, nested, own_smoke: noted; c_pending, unrouted: refused by name), a case the C++
/// replay leaves (noted with its reason), or the case replayed.
void member_record(const Node &e, const std::vector<Fixture> &fixtures, const mojolearn::Column &col) {
    const std::string name = e.get("name").text();
    const Node skip = e.get("skip");
    std::string word = skip.text();
    if (skip.kind() == 'i') word = skip.integer() == 5 ? "nested" : skip.integer() == 6 ? "own_smoke" : "";
    if (word == "c_pending" || word == "unrouted") {
        // refused by name, before any parameter is read: in the record's words where it holds them
        const std::string text = e.get("text").text();
        if (!text.empty()) {
            check::expect_error(__LINE__, [&] { Estimator m(name); }, text, name + ": refused by name in its words");
        } else {
            check::expect_refused(__LINE__, [&] { Estimator m(name); },
                                  name + ": refused by name (no route in this library)");
        }
        return;
    }
    if (word == "spec" || word == "nested" || word == "own_smoke") {
        note(name + ": " + word);  // a spec value (no fit), a nested-only or own-smoke case: never silent
        return;
    }
    if (!word.empty() || (skip.kind() == 'i' && skip.integer() != 0)) {
        check::fail(__LINE__, name + ": the unknown skip word <" + (word.empty() ? std::to_string(skip.integer()) : word) +
                                  ">");
        return;
    }
    Case c;
    std::string left;
    if (!member_case(e, fixtures, c, left)) {
        note(left);
        return;
    }
    one_case(c, col);
}

// ---- the function cases (the X records) -------------------------------------------------------------------------------

/// The MOJOLEARN_DTYPE_* word of a case dtype name (-2: none).
std::int64_t dtype_word(const std::string &name) {
    static const std::pair<const char *, std::int64_t> words[] = {
        {"F32", MOJOLEARN_DTYPE_F32}, {"F64", MOJOLEARN_DTYPE_F64}, {"I32", MOJOLEARN_DTYPE_I32},
        {"I64", MOJOLEARN_DTYPE_I64}, {"U8", MOJOLEARN_DTYPE_U8},   {"U32", MOJOLEARN_DTYPE_U32},
        {"I8", MOJOLEARN_DTYPE_I8},   {"C64", MOJOLEARN_DTYPE_C64}, {"C128", MOJOLEARN_DTYPE_C128},
        {"TEXT", MOJOLEARN_DTYPE_TEXT}, {"text", MOJOLEARN_DTYPE_TEXT}, {"BF16", MOJOLEARN_DTYPE_BF16},
        {"BOOL", MOJOLEARN_DTYPE_BOOL}, {"DATETIME_NS", MOJOLEARN_DTYPE_DATETIME_NS},  // (lane arrow-y: resample's datetime array, 8 bytes)
        {"F16", MOJOLEARN_DTYPE_F16}};  // (lane w10-glcm: its values, encoded to half bits, f16_bits)
    for (const auto &w : words) {
        if (name == w.first) return w.second;
    }
    return -2;
}

/// The IEEE binary16 bits of `v`, rounded to nearest even from the double itself (no float step, so no double rounding);
/// inf / nan / overflow and subnormals as IEEE says. Test data only (lane w10-glcm: a F16 case array is its values).
std::uint16_t f16_bits(double v) {
    std::uint64_t b = 0;
    std::memcpy(&b, &v, sizeof b);
    const auto sign = static_cast<std::uint16_t>((b >> 48) & 0x8000u);
    const int exp = static_cast<int>((b >> 52) & 0x7ffu);
    const std::uint64_t man = b & 0x000fffffffffffffull;
    if (exp == 0x7ff) return static_cast<std::uint16_t>(sign | (man != 0 ? 0x7e00u : 0x7c00u));
    const int e = exp - 1023 + 15;
    if (e >= 0x1f) return static_cast<std::uint16_t>(sign | 0x7c00u);
    const auto round = [](std::uint64_t m, unsigned shift) -> std::uint16_t {
        std::uint64_t q = m >> shift;
        const std::uint64_t rem = m & ((std::uint64_t{1} << shift) - 1);
        const std::uint64_t half = std::uint64_t{1} << (shift - 1);
        if (rem > half || (rem == half && (q & 1) == 1)) ++q;
        return static_cast<std::uint16_t>(q);
    };
    if (e <= 0) {
        if (e < -10) return sign;
        // a subnormal half: the 53-bit significand in units of 2^-24 (a carry to 0x400 is the smallest normal)
        return static_cast<std::uint16_t>(sign | round(man | (std::uint64_t{1} << 52), static_cast<unsigned>(43 - e)));
    }
    // a normal half: exponent and the top 10 fraction bits (a carry into the exponent is right, up to inf)
    return static_cast<std::uint16_t>(sign | round((static_cast<std::uint64_t>(e) << 52) | man, 42));
}

/// One array of a function case, held for the calls (the Input views its elements: nothing copied per call).
struct CaseArray {
    std::string key;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    std::vector<std::int64_t> shape;  // its extents when has_shape (empty: a RANK-0 array, Python's float)
    // The case states a shape (its "shape" a list, [] included); else rows x cols (a vector when cols is 0). Was
    // `!shape.empty()`, so a rank-0 array (shape []) went as a (1,) vector: mcrisk / astro answered (1,)-shaped
    // outputs, pharmadev's dose and portfolio's weight_bounds were refused as arrays.
    bool has_shape = false;
    std::variant<std::vector<float>, std::vector<double>, std::vector<std::int32_t>, std::vector<std::int64_t>,
                 std::vector<std::uint8_t>, std::vector<std::uint32_t>, std::vector<std::int8_t>,
                 std::vector<std::complex<float>>, std::vector<std::complex<double>>, std::string,
                 // lane r8-cpp-rust: BF16, its raw 16 bits (the case's integers, as the C stores them)
                 std::vector<std::uint16_t>>
        data;
    bool datetime = false;  // lane arrow-y: a DATETIME_NS array, its int64 nanoseconds in `data`
    bool boolean = false;   // lane r8-cpp-rust: a BOOL array, its bytes 0 / 1 in `data` (std::uint8_t)
    bool half = false;      // lane w10-glcm: a F16 array, its IEEE half bits in `data` (std::uint16_t)

    /// The case's extents: its shape, else rows x cols (a vector when cols is 0).
    std::vector<std::int64_t> extents() const {
        if (has_shape) return shape;
        if (cols > 0) return {rows, cols};
        return {rows};
    }
    template <class T>
    Input view(const std::vector<T> &d) const {
        if (has_shape) return Input::shaped(d.data(), shape);
        if (cols > 0) return Input(d.data(), {rows, cols});
        return Input(d.data(), {rows});
    }
    Input input() const {
        return std::visit(
            [this](const auto &d) -> Input {
                using D = std::decay_t<decltype(d)>;
                if constexpr (std::is_same_v<D, std::string>) {
                    return Input::texts(d.data(), rows);
                } else if constexpr (std::is_same_v<D, std::vector<std::uint16_t>>) {
                    // BF16 as given: the raw words viewed with MOJOLEARN_DTYPE_BF16 (C++17 has no bfloat16 type); F16
                    // (lane w10-glcm) its half bits with MOJOLEARN_DTYPE_F16
                    const std::vector<std::int64_t> e = extents();
                    return Input::raw(d.data(), half ? MOJOLEARN_DTYPE_F16 : MOJOLEARN_DTYPE_BF16,
                                      static_cast<std::int64_t>(e.size()), e.data());
                } else {
                    if constexpr (std::is_same_v<D, std::vector<std::uint8_t>>) {
                        // BOOL: one byte 0 / 1 per element, DESCRIBED as MOJOLEARN_DTYPE_BOOL (Input::bools' form)
                        if (boolean) return Input::strided(d.data(), MOJOLEARN_DTYPE_BOOL, extents(), {});
                    }
                    if constexpr (std::is_same_v<D, std::vector<std::int64_t>>) {
                        if (datetime) {
                            // lane arrow-y: datetimes pass only as Input::datetimes (MOJOLEARN_DTYPE_DATETIME_NS); a
                            // vector (cols 0) or a row-major rows x cols matrix
                            std::vector<std::chrono::time_point<std::chrono::system_clock, std::chrono::nanoseconds>>
                                t;
                            t.reserve(d.size());
                            for (const std::int64_t ns : d) t.emplace_back(std::chrono::nanoseconds(ns));
                            return Input::datetimes(t, cols);
                        }
                    }
                    return view(d);
                }
            },
            data);
    }
};

/// The case's numbers as T (an integer type: each a whole number in its range; a float type: the words inf / nan too).
template <class T>
bool elements(const Node &data, std::vector<T> &out, std::string &why) {
    for (const Node &x : data.items()) {
        double v = 0.0;
        if (!stated_float(x, v)) {
            why = "an element that is no number";
            return false;
        }
        if constexpr (std::is_integral_v<T>) {
            if (x.kind() != 'i' && !(std::isfinite(v) && v == std::trunc(v))) {
                why = "an element that is no whole number";
                return false;
            }
            const std::int64_t n = x.kind() == 'i' ? x.integer() : static_cast<std::int64_t>(v);
            if (n < static_cast<std::int64_t>(std::numeric_limits<T>::min()) ||
                (sizeof(T) < sizeof(std::int64_t) && n > static_cast<std::int64_t>(std::numeric_limits<T>::max()))) {
                why = "an element outside its dtype";
                return false;
            }
            out.push_back(static_cast<T>(n));
        } else {
            out.push_back(static_cast<T>(v));
        }
    }
    return true;
}

template <class R>
bool complex_elements(const Node &data, std::vector<std::complex<R>> &out, std::string &why) {
    std::vector<double> parts;
    if (!elements(data, parts, why)) return false;
    if (parts.size() % 2 != 0) {
        why = "a complex array of an odd count of parts";
        return false;
    }
    for (std::size_t k = 0; k + 1 < parts.size(); k += 2) {
        out.emplace_back(static_cast<R>(parts[k]), static_cast<R>(parts[k + 1]));
    }
    return true;
}

bool case_array(const Node &a, CaseArray &out, std::string &why) {
    out.key = a.get("key").text();
    out.rows = a.get("rows").integer();
    out.cols = a.get("cols").integer();
    out.has_shape = a.get("shape").kind() == 'a';
    for (const Node &e : a.get("shape").items()) out.shape.push_back(e.integer());
    const std::string dtype = a.get("dtype").text();
    const Node data = a.get("data");
    why = "array " + out.key + " of dtype " + dtype + ": ";
    std::string inner;
    bool ok = true;
    if (dtype == "F32") {
        std::vector<float> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "F64") {
        std::vector<double> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "I32") {
        std::vector<std::int32_t> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "I64") {
        std::vector<std::int64_t> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "U8") {
        std::vector<std::uint8_t> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "U32") {
        std::vector<std::uint32_t> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "I8") {
        std::vector<std::int8_t> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "DATETIME_NS") {
        // lane arrow-y: int64 nanoseconds since the epoch, passed as datetimes (CaseArray::input)
        std::vector<std::int64_t> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
        out.datetime = true;
    } else if (dtype == "BF16") {
        std::vector<std::uint16_t> d;
        ok = elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "F16") {
        // lane w10-glcm: a F16 case array is given as its values (widen_f16's verify-lane case); encoded once to the
        // IEEE half bits, passed raw with MOJOLEARN_DTYPE_F16 (CaseArray::input)
        std::vector<double> v;
        ok = elements(data, v, inner);
        std::vector<std::uint16_t> d;
        d.reserve(v.size());
        for (const double x : v) d.push_back(f16_bits(x));
        out.data = std::move(d);
        out.half = true;
    } else if (dtype == "BOOL") {
        std::vector<std::uint8_t> d;
        ok = elements(data, d, inner);
        for (std::uint8_t &b : d) b = b != 0 ? 1 : 0;
        out.data = std::move(d);
        out.boolean = true;
    } else if (dtype == "C64") {
        std::vector<std::complex<float>> d;
        ok = complex_elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "C128") {
        std::vector<std::complex<double>> d;
        ok = complex_elements(data, d, inner);
        out.data = std::move(d);
    } else if (dtype == "TEXT" || dtype == "text") {
        // the values' UTF-8 bytes, each NUL-ended, back to back (rows values)
        std::string d;
        for (const Node &x : data.items()) {
            d += x.text();
            d += '\0';
        }
        out.data = std::move(d);
    } else {
        // every word of the case format's dtype table (tools/ops/conformance_cases.py DTYPES) is read above
        why += "a dtype word the case format does not name";
        return false;
    }
    why += inner;
    if (!ok) return false;
    // (lane thin3-g1 audit) the elements are as many as the extents say: the Input views them, so a short array would
    // read past its vector; a malformed case fails the run, never a LEFT
    std::int64_t want = 1;
    if (std::holds_alternative<std::string>(out.data)) {
        want = out.rows;  // a TEXT array: rows values (its cols is the byte width)
    } else if (out.has_shape) {
        for (std::int64_t e : out.shape) want *= e;
    } else {
        want = out.rows * (out.cols > 0 ? out.cols : 1);
    }
    const std::int64_t held = std::visit(
        [](const auto &d) -> std::int64_t {
            using D = std::decay_t<decltype(d)>;
            if constexpr (std::is_same_v<D, std::string>) {
                return static_cast<std::int64_t>(std::count(d.begin(), d.end(), '\0'));
            } else {
                return static_cast<std::int64_t>(d.size());
            }
        },
        out.data);
    if (held < want || want < 0) {  // (more elements than the extents: the view reads only its extents)
        check::fail(__LINE__, why + "holds " + std::to_string(held) + " elements, its extents " + std::to_string(want));
        why += "its element count is not its extents'";
        return false;
    }
    return true;
}

/// A case's named value {key, kind, integer | number | text | tuple | texts | integers}.
bool function_value(const Node &v, Value &out, std::string &why) {
    const std::string kind = v.get("kind").text();
    if (kind == "texts") {
        std::vector<std::string> items;
        for (const Node &s : v.get("texts").items()) {
            if (s.kind() != 's') {
                why = "a texts value gives its texts";
                return false;
            }
            items.push_back(s.text());
        }
        out = Value::texts(items);
        return true;
    }
    if (kind == "integers") {
        std::vector<std::int64_t> items;
        for (const Node &x : v.get("integers").items()) {
            if (x.kind() != 'i') {
                why = "an integers value gives its integers";
                return false;
            }
            items.push_back(x.integer());
        }
        out = Value::integers(std::move(items));
        return true;
    }
    if (kind == "numbers") {
        std::vector<double> items;
        if (!elements(v.get("tuple"), items, why)) return false;
        out = Value::numbers(std::move(items));
        return true;
    }
    if (kind == "None") {
        out = Value();
        return true;
    }
    // each kind's own field read AS that kind; absent: the kind's zero
    Node raw;
    if (kind == "int" || kind == "bool") {
        raw = v.has("integer") ? v.get("integer") : v.get("number");
    } else if (kind == "float") {
        raw = v.get("number");
    } else if (kind == "str") {
        raw = v.get("text");
    } else {
        why = "a case value of kind " + kind + " has no C++ form";
        return false;
    }
    if (raw.null()) {
        if (kind == "str") {
            out = Value(std::string());
        } else if (kind == "float") {
            out = Value(0.0);
        } else if (kind == "bool") {
            out = Value(false);
        } else {
            out = Value(std::int64_t{0});
        }
        return true;
    }
    return case_value(kind, raw, 0, out, why);
}

struct FunctionExpect {
    std::string name;
    std::vector<double> values;
    double tolerance = 0.0;
    bool has_text = false;
    std::string text;
    std::int64_t dtype = -1;  // -1: not checked
    bool has_shape = false;
    std::vector<std::int64_t> shape;
    // lane mrun2-g1 (cases2: function_smoke.c's econtains): a substring the TEXT field must hold (its values' NULs read
    // as newlines); the expectation is then that alone
    bool has_contains = false;
    std::string contains;
};

struct FunctionCase {
    std::string source;
    Keywords values;
    std::vector<CaseArray> arrays;
    std::vector<FunctionExpect> expect;
    bool refused = false;
    std::string refusal;  // the exact refusal text when `refused`
    // lane r8-cpp-rust: the column the case is for ("" / "any" every column; "gpu", "gpu_identical", ...), as the C
    // runner's case_skip (capi/tests/function_smoke.c) reads it: a case of another column is not replayed here
    std::string column;
};

// member_cases_run.hpp (included below): 1 this column, 0 another, -1 a word this runner does not know
int mc_column_matches(const std::string &word, const mojolearn::Column &col);

bool function_case(const Node &c, FunctionCase &out, std::string &why) {
    out.source = c.get("source").text();
    for (const Node &v : c.get("values").items()) {
        Value value;
        if (!function_value(v, value, why)) {
            why = "value " + v.get("key").text() + ": " + why;
            return false;
        }
        out.values.set(v.get("key").text(), value);
    }
    for (const Node &a : c.get("arrays").items()) {
        CaseArray array;
        if (!case_array(a, array, why)) return false;
        out.arrays.push_back(std::move(array));
    }
    for (const Node &x : c.get("expect").items()) {
        FunctionExpect e;
        e.name = x.get("name").text();
        if (!elements(x.get("values"), e.values, why)) {
            why = "expect " + e.name + ": " + why;
            return false;
        }
        const Node tolerance = x.get("tolerance");  // absent: 0, the same bits
        if (!tolerance.null() && !stated_float(tolerance, e.tolerance)) {
            why = "expect " + e.name + ": its tolerance is no number";
            return false;
        }
        e.has_text = x.get("text").kind() == 's';
        e.text = x.get("text").text();
        if (!x.get("dtype").null()) {
            e.dtype = dtype_word(x.get("dtype").text());
            if (e.dtype == -2) {
                why = "expects " + e.name + " of dtype " + x.get("dtype").text();
                return false;
            }
        }
        e.has_shape = x.get("shape").kind() == 'a';
        for (const Node &s : x.get("shape").items()) e.shape.push_back(s.integer());
        e.has_contains = x.get("contains").kind() == 's';
        e.contains = x.get("contains").text();
        out.expect.push_back(std::move(e));
    }
    out.refused = c.get("refusal").kind() == 's' && !c.get("refusal").text().empty();
    out.refusal = c.get("refusal").text();
    out.column = c.get("column").text();
    return true;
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
    case MOJOLEARN_DTYPE_DATETIME_NS:  // lane arrow-y: its int64 nanoseconds (AnyArray::data<std::int64_t>)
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
    case MOJOLEARN_DTYPE_BF16: {
        // lane r8-cpp-rust: a BF16 element as its raw 16 bits (the case states them so, as the C runner compares
        // them; linalg.to_bf16 read NaN here)
        std::uint16_t bits = 0;
        std::memcpy(&bits, static_cast<const unsigned char *>(a.raw()) + 2 * k, sizeof bits);
        return static_cast<double>(bits);
    }
    case MOJOLEARN_DTYPE_BOOL:
        // lane r8-cpp-rust: one byte, 0 / 1
        return static_cast<double>(static_cast<const unsigned char *>(a.raw())[k]);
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

/// A copy of an array (AnyArray owns its bytes and only moves): a sparse part read as its own output.
mojolearn::AnyArray copy_of(const mojolearn::AnyArray &a) {
    std::vector<std::int64_t> shape(static_cast<std::size_t>(a.rank() > 0 ? a.rank() : 0));
    for (std::size_t k = 0; k < shape.size(); ++k) shape[k] = a.extent(k);
    mojolearn::AnyArray out(a.dtype(), a.rank(), shape.data());
    if (a.bytes() > 0 && a.raw() != nullptr) std::memcpy(out.raw(), a.raw(), static_cast<std::size_t>(a.bytes()));
    return out;
}

bool flat_numbers_of(const mojolearn::NestedValue &t, const std::string &name, mojolearn::Outputs::Entry &part);

/// The output an expectation names, as the C runner reads the RESULT field of that name: the output itself, else
/// "<output>.<segment>..." walked through the output's nested value (a list's item "total.0", a mapping's key, a
/// sparse matrix's part "graph.indptr" / "indices" / "data"). nullptr when nothing answers it (the case fails and the
/// run goes on). Was: Outputs::at threw KeyError for every dotted name and the uncaught throw ended the whole run.
const mojolearn::Outputs::Entry *named_output(const mojolearn::Outputs &out, const std::string &name,
                                              mojolearn::Outputs::Entry &part) {
    if (const mojolearn::Outputs::Entry *e = out.find(name)) return e;
    const std::size_t dot = name.find('.');
    if (dot == std::string::npos) return nullptr;
    const mojolearn::Outputs::Entry *root = out.find(name.substr(0, dot));
    if (root == nullptr || !root->tree) return nullptr;
    const mojolearn::NestedValue *v = root->tree.get();
    std::size_t at = dot + 1;
    while (at <= name.size()) {  // driver-loop: over the name's few segments
        const std::size_t end = std::min(name.find('.', at), name.size());
        const std::string seg = name.substr(at, end - at);
        at = end + 1;
        using Form = mojolearn::NestedValue::Form;
        if (v->form() == Form::csr) {
            if (at <= name.size()) return nullptr;  // (a sparse part is a leaf)
            const mojolearn::SparseResult &s = v->sparse();
            part = mojolearn::Outputs::Entry{};
            part.name = name;
            part.kind = MOJOLEARN_OUTPUT_KIND_ARRAY;
            part.present = true;
            if (seg == "indptr") part.array = copy_of(s.indptr);
            else if (seg == "indices") part.array = copy_of(s.indices);
            else if (seg == "data") part.array = copy_of(s.data);
            else return nullptr;
            return &part;
        }
        if (v->form() == Form::list || v->form() == Form::tuple) {
            char *stop = nullptr;
            const unsigned long k = std::strtoul(seg.c_str(), &stop, 10);
            if (seg.empty() || stop == nullptr || *stop != '\0' || k >= v->size()) return nullptr;
            v = &(*v)[k];
        } else if (v->form() == Form::mapping) {
            const mojolearn::NestedValue *next = nullptr;
            for (std::size_t k = 0; k < v->size(); ++k) {  // small-loop(one mapping's keys)
                if (v->key(k) == seg) next = &(*v)[k];
            }
            if (next == nullptr) return nullptr;
            v = next;
        } else {
            return nullptr;
        }
    }
    if (v->form() != mojolearn::NestedValue::Form::value) {
        // an item that is itself a tuple / list of numbers (butina_clustering's cluster "members.0"): its numbers as one
        // flat field, as the C runner reads the RESULT's field of that name (was "no output members.0")
        return flat_numbers_of(*v, name, part) ? &part : nullptr;
    }
    return &v->entry();
}

/// A tuple / list output of numbers (trim_propensity's band (0.1, 0.9)) as the C runner reads its one flat RESULT
/// field: its items' numbers in order, a float64 vector, in `part`. false when an item is not one number.
bool flat_numbers(const mojolearn::Outputs::Entry &e, mojolearn::Outputs::Entry &part) {
    return e.tree && flat_numbers_of(*e.tree, e.name, part);
}

/// The same of a nested value (an output's item: butina_clustering's cluster "members.0", a tuple of row indices).
bool flat_numbers_of(const mojolearn::NestedValue &t, const std::string &name, mojolearn::Outputs::Entry &part) {
    using Form = mojolearn::NestedValue::Form;
    if (t.form() != Form::list && t.form() != Form::tuple) return false;
    std::vector<double> v;
    for (const mojolearn::NestedValue &item : t) {  // small-loop(the container's few items)
        if (item.form() != Form::value) return false;
        const mojolearn::Outputs::Entry &leaf = item.entry();
        if (leaf.kind == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            v.push_back(leaf.number);
        } else if (leaf.is_text || !leaf.texts.empty() || leaf.array.dtype() < 0 || leaf.array.size() != 1) {
            return false;
        } else {
            // a rank-0 (one-element) array leaf is one number, as the C runner reads it (trim_propensity's band items:
            // "output band holds 0 values", the leaves were taken for scalars only)
            v.push_back(element(leaf.array, 0));
        }
    }
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    part = mojolearn::Outputs::Entry{};
    part.name = name;
    part.kind = MOJOLEARN_OUTPUT_KIND_ARRAY;
    part.present = true;
    part.array = mojolearn::AnyArray(MOJOLEARN_DTYPE_F64, 1, &n);
    if (n > 0) std::memcpy(part.array.raw(), v.data(), v.size() * sizeof(double));
    return true;
}

void expect_output(const mojolearn::Outputs &out, const FunctionExpect &x, const std::string &what) {
    mojolearn::Outputs::Entry part;
    const mojolearn::Outputs::Entry *found = named_output(out, x.name, part);
    if (found == nullptr) {
        check::fail(__LINE__, what + ": no output " + x.name);
        return;
    }
    mojolearn::Outputs::Entry flat;
    const mojolearn::Outputs::Entry &e = flat_numbers(*found, flat) ? flat : *found;
    if (!e.present) {
        check::fail(__LINE__, what + ": output " + x.name + " is absent");
        return;
    }
    if (x.has_contains) {
        // lane mrun2-g1 (function_smoke.c, lane cases2): a TEXT field holding this substring, its values' NULs read as
        // newlines (every value, each followed by one)
        std::string joined;
        if (e.is_text) {
            joined = e.text + "\n";
        } else {
            for (const std::string &t : e.texts) joined += t + "\n";
        }
        if ((e.is_text || !e.texts.empty() || e.array.dtype() < 0) && joined.find(x.contains) != std::string::npos) {
            check::pass();
        } else {
            check::fail(__LINE__, what + ": output " + x.name + ": the text lacks \"" + x.contains + "\": " +
                                      joined.substr(0, 600));
        }
        return;
    }
    // the field's dtype, a TEXT field's exact text (up to its first NUL: its first value, as
    // capi/tests/function_smoke.c compares it) and the field's extents, when the case states them
    if (x.dtype >= 0 && e.kind != MOJOLEARN_OUTPUT_KIND_SCALAR) {
        // a present array output with no array of its own is a TEXT field (its values in texts)
        const std::int64_t got = e.array.dtype() < 0 ? MOJOLEARN_DTYPE_TEXT : e.array.dtype();
        if (got != x.dtype) {
            check::fail(__LINE__, what + ": output " + x.name + " has dtype " + std::to_string(got) + ", the case " +
                                      std::to_string(x.dtype));
            return;
        }
    }
    if (x.has_text) {
        const std::string got = e.texts.empty() ? std::string() : e.texts[0];
        if (got == x.text) {
            check::pass();
        } else {
            check::fail(__LINE__, what + ": output " + x.name + " is the text <" + got + ">, the case <" + x.text + ">");
        }
        if (x.values.empty()) return;
    }
    if (x.has_shape && e.kind != MOJOLEARN_OUTPUT_KIND_SCALAR) {
        bool same = e.array.rank() == static_cast<std::int64_t>(x.shape.size());
        for (std::size_t a = 0; same && a < x.shape.size(); ++a) same = e.array.extent(a) == x.shape[a];
        if (!same) {
            check::fail(__LINE__, what + ": output " + x.name + " has another shape than the case's");
            return;
        }
    }
    const std::int64_t count = static_cast<std::int64_t>(x.values.size());
    if (e.kind == MOJOLEARN_OUTPUT_KIND_SCALAR) {
        CHECK(count == 1 && matches(x.values[0], e.number, x.tolerance, false));
        return;
    }
    if (parts_of(e.array) != count) {
        check::fail(__LINE__, what + ": output " + x.name + " holds " + std::to_string(parts_of(e.array)) +
                                  " values, the case " + std::to_string(count));
        return;
    }
    const bool f32 = e.array.dtype() == MOJOLEARN_DTYPE_F32 || e.array.dtype() == MOJOLEARN_DTYPE_C64;
    bool same = true;
    for (std::int64_t k = 0; k < count; ++k) {
        same = same && matches(x.values[static_cast<std::size_t>(k)], element(e.array, k), x.tolerance, f32);
    }
    if (same) {
        check::pass();
    } else {
        check::fail(__LINE__, what + ": output " + x.name + " differs from the case's values");
    }
}

/// Two calls' outputs: the same bits.
bool same_bits(const mojolearn::Outputs &a, const mojolearn::Outputs &b, const std::string &path) {
    if (a.size() != b.size()) return false;
    for (std::size_t k = 0; k < a.size(); ++k) {
        const mojolearn::Outputs::Entry &x = a[k], &y = b[k];
        if (x.present != y.present) return false;
        // a state-handle output of the function (registry::state_handle_outputs, the manifest's handle_family): the
        // dynamic FunctionTable answers its handle as a plain word, a NEW state each call; present in both is the same
        // answer (was compared: compute_propensity_score's p_model, lm_corpus.prepare's corpus "gave other bits")
        bool handle = false;
        for (const auto &h : registry::state_handle_outputs) {  // small-loop(seven pairs)
            handle = handle || (path == h.first && x.name == h.second);
        }
        if (handle) continue;
        // NEW states (a state-handle output, the schema's handle_family: compute_propensity_score's p_model,
        // lm_corpus.prepare's corpus; or an ESTIMATOR field: audit r8-cpp-rust) are distinct objects each call by
        // design, as Python's two calls return two objects: present in both, the same count of them, is the same
        // answer (the Mojo runner's _state_output). Lane go-mixins: was the ESTIMATOR dtype only, so a handle
        // output's word was compared and two equal calls "gave other bits"
        if (x.states || y.states) {
            if (!x.states || !y.states || x.states->size() != y.states->size()) return false;
            continue;
        }
        if (x.kind == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            if (std::memcmp(&x.number, &y.number, sizeof x.number) != 0) return false;
            continue;
        }
        if (x.texts != y.texts) return false;  // a TEXT field (ABI 11)
        if (x.array.dtype() != y.array.dtype() || x.array.bytes() != y.array.bytes()) return false;
        if (x.array.dtype() == MOJOLEARN_DTYPE_ESTIMATOR) continue;  // handles: their count (above) is the answer
        if (x.array.bytes() > 0 &&
            std::memcmp(x.array.raw(), y.array.raw(), static_cast<std::size_t>(x.array.bytes())) != 0) {
            return false;
        }
    }
    return true;
}

/// Is `path` offered by functions.hpp (the registry)?
bool offered_function(const std::string &path) {
    for (const char *p : registry::functions) {  // small-loop(the registry's function paths, once per record)
        if (path == p) return true;
    }
    return false;
}

/// How many of the function's arrays the core describes as required (mojolearn_function_array's optional word 0).
std::int64_t required_arrays(const std::string &path) {
    std::int64_t id = 0, n_params = 0, n_arrays = 0, n_outputs = 0, devices = 0, modes = 0, flags = 0, n = 0;
    mojolearn::detail::check(mojolearn_function_find(path.c_str(), &id), "function_find");
    mojolearn::detail::check(mojolearn_function_describe(id, &n_params, &n_arrays, &n_outputs, &devices, &modes, &flags),
                             "function_describe");
    std::vector<char> name(1024);
    for (std::int64_t k = 0; k < n_arrays; ++k) {  // small-loop(the function's few arrays)
        std::int64_t dtypes = 0, rank = 0, optional = 0;
        mojolearn::detail::check(mojolearn_function_array(id, k, name.data(), static_cast<std::int64_t>(name.size()),
                                                          &dtypes, &rank, &optional),
                                 "function_array");
        if (optional == 0) ++n;
    }
    return n;
}

void function_record(const Node &f, const mojolearn::Column &col) {
    const std::string path = f.get("function").text();
    if (f.get("skip").truthy()) {
        note(path + ": " + (f.get("skip").kind() == 's' ? f.get("skip").text() : std::string("skip")));
        return;
    }
    if (!offered_function(path)) {
        note(path + ": not offered by the C++ adapter (functions.hpp lists why), or not in the manifest");
        return;
    }
    std::unique_ptr<mojolearn::detail::FunctionTable> table;
    check::expect_ok(__LINE__, [&] { table.reset(new mojolearn::detail::FunctionTable(path.c_str())); },
                     path + ": found by its path");
    if (!table) return;
    // each case LEFT on its own (its reason printed); the function's other cases still replay
    std::vector<FunctionCase> cases;
    const std::vector<Node> records = f.get("cases").items();
    for (std::size_t j = 0; j < records.size(); ++j) {
        FunctionCase c;
        std::string why;
        if (!function_case(records[j], c, why)) {
            note(path + ": case " + std::to_string(j) + " (" + records[j].get("source").text() + "): " + why);
            continue;
        }
        // lane r8-cpp-rust: a case of another column (the C runner's case_skip; round 8: bootstrap / permutation_test
        // case 2, column "gpu", replayed on the CPU column met the column refusal); an unknown word fails
        const int here = mc_column_matches(c.column, col);
        if (here < 0) {
            check::fail(__LINE__, path + ": case " + std::to_string(j) + ": a column word " + c.column +
                                      " this runner does not know");
            continue;
        }
        if (here == 0) {
            ++g_cases_other_column;  // (audit r8-cpp-rust: counted and printed in the summary, never silent)
            continue;
        }
        cases.push_back(std::move(c));
    }
    struct Call {
        std::vector<const char *> names;
        std::vector<Input> arrays;
    };
    auto call_of = [](const FunctionCase &c) {
        Call call;
        for (const CaseArray &a : c.arrays) {
            call.names.push_back(a.key.c_str());
            call.arrays.push_back(a.input());
        }
        return call;
    };
    auto run = [&](const Call &call, const Keywords &keywords) {
        const mojolearn::detail::Pack values = mojolearn::detail::pack(keywords);
        return table->call(call.names.data(), call.arrays.data(), call.arrays.size(), values);
    };
    const bool twice = !f.has("twice") || f.get("twice").truthy();
    for (std::size_t j = 0; j < cases.size(); ++j) {
        const FunctionCase &c = cases[j];
        const std::string what = path + " case " + std::to_string(j) + " (" + c.source + ")";
        const Call call = call_of(c);
        if (c.refused) {
            check::expect_error(__LINE__, [&] { (void)run(call, c.values); }, c.refusal, what + ": its refusal");
            continue;
        }
        mojolearn::Outputs out;
        bool ran = false;
        check::expect_ok(__LINE__, [&] { out = run(call, c.values); ran = true; }, what);
        if (!ran) continue;
        for (const FunctionExpect &x : c.expect) expect_output(out, x, what);
        if (twice) {
            // (lane r8-cpp-rust: a difference names its case; round 8's one "FAIL line 1517" printed only the expression)
            check::expect_ok(
                __LINE__,
                [&] {
                    if (same_bits(out, run(call, c.values), path)) {
                        check::pass();
                    } else {
                        check::fail(__LINE__, what + ": the same call twice gave other bits");
                    }
                },
                what + ": the same call twice");
        }
    }
    // the unknown keyword and the schema's refusal, with the arrays of the first case that SUCCEEDS (a refused case's
    // own values would be refused first, in other words); a function that requires arrays and has no such case cannot
    // be given them: both are left out, with the reason (the R runner does the same)
    const FunctionCase *good = nullptr;
    for (const FunctionCase &c : cases) {
        if (!c.refused) {
            good = &c;
            break;
        }
    }
    // audit r8-cpp-rust: with no succeeding case, the function's other values come from a refused case of this column
    // refused in the stated refusal's very words (its values reach that check: forecast_arima's estimator,
    // require_vocabulary's tokenizer, verify_install_reference's produced), else from the record's verify values (the
    // core verify lane's succeeding call, when it makes no state and takes no array: cheby1 / cheby2, mc_barrier /
    // mc_american), so the stated refusal is compared, not LEFT
    const Node stated = f.get("refusal");
    if (good == nullptr && !stated.null()) {
        for (const FunctionCase &c : cases) {
            if (c.refused && c.refusal == stated.get("text").text()) {
                good = &c;
                break;
            }
        }
    }
    FunctionCase verified;
    if (good == nullptr) {
        const Node v = f.get("verify");
        std::string unused;
        if (v.kind() == 'o' && v.get("makes").null() && v.get("arrays").items().empty() &&
            !v.get("values").items().empty() && function_case(v, verified, unused)) {
            good = &verified;
        }
    }
    if (f.get("owes_case").truthy()) note(path + " owes a case (no inline case in the schema)");
    std::int64_t required = 0;
    try {
        required = good == nullptr ? required_arrays(path) : 0;
    } catch (const mojolearn::Error &e) {
        check::fail(__LINE__, path + ": its arrays as the core describes them: " + e.what());
        return;
    }
    if (good == nullptr && required > 0) {
        note(path + " takes " + std::to_string(required) +
             " arrays and has no succeeding case to take them from: the unknown keyword and the stated refusal are not "
             "replayed");
        return;
    }
    const Call first = good == nullptr ? Call() : call_of(*good);
    const Keywords base = good == nullptr ? Keywords() : good->values;
    if (f.get("unknown_keyword").kind() == 's') {
        Keywords bogus = base;
        bogus.set("bogus", true);
        check::expect_error(__LINE__, [&] { (void)run(first, bogus); }, f.get("unknown_keyword").text(),
                            path + ": an unknown keyword");
    }
    const Node r = f.get("refusal");
    if (!r.null()) {
        Value value;
        std::string why;
        if (!case_value(r.get("kind").text(), r.get("value"), 0, value, why)) {
            note(path + ": its stated refusal: " + why);
            return;
        }
        const std::string param = r.get("param").text();
        Keywords bad;
        for (const auto &item : base.items()) {
            if (item.first != param) bad.set(item.first, item.second);
        }
        bad.set(param, value);
        if (good == nullptr) {
            // lane r8-cpp-rust: no succeeding case gives the function's other values, so a function that requires
            // some is refused for them first ("cheby1() missing 3 required positional arguments", the core's order:
            // keys, then missing, then each param): that stated refusal cannot be reached here and is LEFT with the
            // core's words; any other answer is compared (round 8: 12 such lines failed)
            std::string got;
            try {
                (void)run(first, bad);
            } catch (const std::exception &e) {
                got = e.what();
            }
            // (also a function this column does not run: its column refusal comes before any param, so a stated
            // refusal of another column's call, parallel_classical's devices words on a CPU library, is LEFT)
            const bool missing =
                got.find("() missing ") != std::string::npos && got.find(" required ") != std::string::npos;
            const bool other_column = got.find("has no kernel on this library's column") != std::string::npos;
            if ((missing || other_column) && got != r.get("text").text()) {
                note(path + ": its stated refusal needs values no succeeding case gives (" + got + ")");
                ++g_refusals_left;  // (audit r8-cpp-rust: counted, printed in the summary)
                bool listed = other_column;
                for (const char *ok : kRefusalsLeftOk) listed = listed || path == ok;  // small-loop(seven names)
                if (!listed) {
                    check::fail(__LINE__, path + ": its stated refusal was LEFT, and it is not one of the functions "
                                                 "stated to have no values that reach it (kRefusalsLeftOk)");
                }
                return;
            }
            if (got == r.get("text").text()) {
                check::pass();
            } else {
                check::fail(__LINE__, path + ": the schema's refusal: expected the text <" + r.get("text").text() +
                                          ">, got <" + (got.empty() ? std::string("no refusal") : got) + ">");
            }
            return;
        }
        check::expect_error(__LINE__, [&] { (void)run(first, bad); }, r.get("text").text(),
                            path + ": the schema's refusal");
    }
}

// ---- the list form (the S records) ------------------------------------------------------------------------------------

/// A fit on rows x outputs y answers a list-form method's per-output form as one (rows, counts[j]) part per output (the
/// core's cut); the one-array form refuses that fit; a one-output fit gives one part, the whole answer. Each through the
/// generated `<method>_outputs` (the registry's call).
void split_record(const Node &s) {
    const std::string est = s.get("estimator").text(), method = s.get("method").text();
    const std::string what = est + "." + method;
    const registry::SplitCall *call = nullptr;
    for (const registry::SplitCall &sc : registry::splits) {  // small-loop(the registry's few list-form methods)
        if (est == sc.estimator && method == sc.method) call = &sc;
    }
    if (call == nullptr) {
        note(what + ": no C++ per-output form");
        return;
    }
    const std::int64_t rows = s.get("rows").integer(), cols = s.get("cols").integer(), t = s.get("outputs").integer();
    std::vector<double> x, y, first;
    std::vector<std::int64_t> counts;
    for (const Node &v : s.get("x").items()) x.push_back(v.number());
    for (const Node &v : s.get("y").items()) y.push_back(v.number());
    for (const Node &v : s.get("counts").items()) counts.push_back(v.integer());
    for (std::int64_t i = 0; i < rows && t > 0 && static_cast<std::size_t>(i * t) < y.size(); ++i) {
        first.push_back(y[static_cast<std::size_t>(i * t)]);
    }
    if (t < 1 || static_cast<std::int64_t>(x.size()) != rows * cols || static_cast<std::int64_t>(y.size()) != rows * t ||
        static_cast<std::int64_t>(counts.size()) != t) {
        check::fail(__LINE__, what + ": the S record's x, y and counts do not match its rows, cols and outputs");
        return;
    }
    const Input X(x.data(), rows, cols);
    try {
        // a META's case is made from its nested base, handed over as an estimator value (the core clones it)
        const Node nested = s.get("nested");
        std::unique_ptr<Estimator> base;
        Keywords params;
        if (!nested.null()) {
            base.reset(new Estimator(nested.get("estimator").text()));
            params.set(nested.get("param").text(), Value(*base));
        }
        bool refused = false;
        const std::vector<registry::Shape> parts = call->call(params, X, Input(y.data(), rows, t), refused);
        // (the SPLIT rule: the one-array form refuses a fit of several outputs, naming this method)
        if (refused) {
            check::pass();
        } else {
            check::fail(__LINE__, what + ": the one-array form answered a fit of several outputs");
        }
        CHECK(static_cast<std::int64_t>(parts.size()) == t);
        for (std::size_t j = 0; j < parts.size() && j < counts.size(); ++j) {
            if (parts[j].first == rows && parts[j].second == counts[j]) {
                check::pass();
            } else {
                check::fail(__LINE__, what + ": part " + std::to_string(j) + " is " + std::to_string(parts[j].first) +
                                          " x " + std::to_string(parts[j].second));
            }
        }
        if (!s.has("whole") || s.get("whole").truthy()) {
            bool ignored = false;
            const std::vector<registry::Shape> whole = call->call(Keywords(), X, Input(first.data(), rows, 1), ignored);
            CHECK(whole.size() == 1 && whole[0].first == rows && whole[0].second == counts[0]);
        }
        // (else a META fits a 2-D label matrix only: no one-output answer)
    } catch (const std::exception &e) {
        check::fail(__LINE__, what + ": " + e.what());
    }
}

// the member cases (M records): the interpreter of src/capi/tests/member_cases_run.h through the public API
#include "member_cases_run.hpp"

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

    CaseFile cases;
    if (!load(cases)) {
        check::fail(__LINE__, "the case file " + std::string(case_file_path()) + ": " + cases.error);
        return check::summary("conformance");
    }
    CHECK(cases.schema_hash == mojolearn::generated::schema_hash);
    CHECK(mojolearn_core_schema_hash() == cases.schema_hash);
    if (shard == 0) {
        std::printf("cases F %zu\ncases E %zu\ncases S %zu\ncases V %zu (the core verify replays them)\ncases X %zu\n"
                    "cases M %zu\n",
                    cases.fixtures.size(), cases.members.size(), cases.splits.size(), cases.verify.size(),
                    cases.functions.size(), cases.member_cases.size());
    }

    method_words(shard, count);

    // lane w50-core (wave50-cross.md T1): the adapters' one comparable unit, "CONFORMANCE replayed R failed F" (the
    // records and cases this shard replayed, and how many of them added a failure)
    std::size_t conf_replayed = 0, conf_failed = 0;
    const std::vector<Fixture> fixtures = fixtures_of(cases.fixtures[0]);
    for (std::size_t k = shard; k < cases.members.size(); k += count) {
        const int before = check::failures();
        member_record(cases.members[k], fixtures, col);
        ++conf_replayed;
        if (check::failures() > before) ++conf_failed;
    }

    // the functions' inline cases, sharded as the estimators' (each function an independent unit)
    for (std::size_t k = shard; k < cases.functions.size(); k += count) {
        const int before = check::failures();
        function_record(cases.functions[k], col);
        ++conf_replayed;
        if (check::failures() > before) ++conf_failed;
    }

    // the member cases (M records), sharded as the estimators' (each case an independent unit)
    std::size_t replayed = 0, mine = 0;
    for (std::size_t k = shard; k < cases.member_cases.size(); k += count, ++mine) {
        const int before = check::failures();
        const int ran = member_case_record(cases.member_cases[k], col);
        replayed += static_cast<std::size_t>(ran);
        if (ran) {
            ++conf_replayed;
            if (check::failures() > before) ++conf_failed;
        }
    }
    std::printf("member cases: %zu replayed, %zu of another column or skipped\n", replayed, mine - replayed);
    std::printf("function stated refusals LEFT: %zu (each a listed function or another column's)\n", g_refusals_left);
    std::printf("function cases of another column, not replayed here: %zu\n", g_cases_other_column);

    // the list form of a method (S records), on the first shard only
    if (shard == 0) {
        for (const Node &s : cases.splits) {
            const int before = check::failures();
            split_record(s);
            ++conf_replayed;
            if (check::failures() > before) ++conf_failed;
        }
    }
    std::printf("CONFORMANCE replayed %zu failed %zu\n", conf_replayed, conf_failed);
    return check::summary("conformance");
}
