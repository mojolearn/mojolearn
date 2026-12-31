// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// THE LIGHT FORMS TEST of the C++ adapter (lane w18-stub, 2026-12-12): the header-only adapter linked against the STUB
// core library (src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own).
// No estimator math, no fixture: what the adapter SENDS is checked in the stub's record of the call (stub_last_call,
// declared below; it is the stub's symbol, not the header's), what it READS in the canned answers of the stub's
// functions. Built by tools/ops/adapter_forms.sh alone (not a CMake target: the adapter's own build is unchanged):
//
//     c++ -std=c++17 -I cpp/include -I src/capi cpp/tests/stub_forms.cpp -L<stub> -lmojolearn_core -Wl,-rpath,<stub>
//
// What it cannot catch: anything the core computes or decides (that stays with the conformance cases).
#include <mojolearn/mojolearn.hpp>
#include <mojolearn/estimators.hpp>  // lane w698c: a typed accessor that may be none (MLPRegressor::best_loss_)
#include <mojolearn/functions.hpp>  // audit w656a: the frozen distributions' case (stats::norm::frozen)

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

extern "C" std::int64_t stub_last_call(char *buf, std::int64_t cap, std::int64_t *length);
extern "C" std::int64_t stub_live_states(void);

namespace {

int failures = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            ++failures;                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                              \
    } while (0)

std::string last_call() {
    std::int64_t n = 0;
    stub_last_call(nullptr, 0, &n);
    std::string s(static_cast<std::size_t>(n) + 1, '\0');
    stub_last_call(&s[0], n + 1, &n);
    s.resize(static_cast<std::size_t>(n));
    return s;
}

std::string line(const std::string &record, const std::string &head) {
    std::size_t at = 0;
    while (at < record.size()) {
        std::size_t end = record.find('\n', at);
        if (end == std::string::npos) end = record.size();
        std::string l = record.substr(at, end - at);
        if (l.rfind(head + " ", 0) == 0) return l;
        at = end + 1;
    }
    std::fprintf(stderr, "no line '%s' in the record:\n%s\n", head.c_str(), record.c_str());
    ++failures;
    return std::string();
}

bool has(const std::string &l, const char *part) {
    if (l.find(part) != std::string::npos) return true;
    std::fprintf(stderr, "  '%s' lacks '%s'\n", l.c_str(), part);
    return false;
}

mojolearn::Outputs call(const char *path, const char *const *names = nullptr, const mojolearn::Input *arrays = nullptr,
                        std::size_t n = 0, const mojolearn::Keywords &kw = mojolearn::Keywords()) {
    const mojolearn::detail::FunctionTable table(path);
    mojolearn::detail::Pack values = mojolearn::detail::pack(kw);
    return table.call(names, arrays, n, values);
}

std::string echo(const mojolearn::Input &a, const mojolearn::Keywords &kw = mojolearn::Keywords()) {
    static const char *const names[] = {"a"};
    const mojolearn::Input arrays[] = {a};
    mojolearn::Outputs out = call("stub.echo", names, arrays, 1, kw);
    CHECK(out.text("call") == last_call());
    return out.text("call");
}

void arrays_sent() {
    const double m[] = {1, 2, 3, 4, 5, 6};
    const double cm[] = {1, 4, 2, 5, 3, 6};  // the same matrix, column-major
    for (const std::string &l : {line(echo(mojolearn::Input(m, 2, 3)), "array a"),
                                 line(echo(mojolearn::Input(cm, 2, 3, mojolearn::Layout::column_major)), "array a")}) {
        CHECK(has(l, "dtype=F64") && has(l, "rank=2 shape=2x3") && has(l, "sum=21") && has(l, "row0=1,2,3"));
    }
    // every other column of m: a strided view, described by its byte strides
    const std::string s = line(echo(mojolearn::Input::strided(m, MOJOLEARN_DTYPE_F64, {2, 2}, {24, 16})), "array a");
    CHECK(has(s, "layout=strided") && has(s, "row0=1,3") && has(s, "sum=14"));
    const double cube[] = {0, 1, 2, 3, 4, 5, 6, 7};
    CHECK(has(line(echo(mojolearn::Input(cube, {2, 2, 2})), "array a"), "rank=3 shape=2x2x2"));
    const double scalar = 2.5;
    CHECK(has(line(echo(mojolearn::Input::shaped(&scalar, std::vector<std::int64_t>{})), "array a"), "sum=2.5"));
    const std::vector<float> f32 = {1.5f, 2.0f};
    CHECK(has(line(echo(mojolearn::Input(f32)), "array a"), "dtype=F32 "));
    const std::vector<std::int32_t> i32 = {1, 0, 1};
    CHECK(has(line(echo(mojolearn::Input(i32)), "array a"), "dtype=I32 "));
    const std::vector<std::uint8_t> u8 = {1, 0, 1};
    CHECK(has(line(echo(mojolearn::Input(u8)), "array a"), "dtype=U8 "));
    const std::vector<std::complex<float>> c64 = {{1, 2}, {3, -4}};
    CHECK(has(line(echo(mojolearn::Input(c64)), "array a"), "dtype=C64 "));
    const std::uint8_t bools[] = {1, 0, 1};
    CHECK(has(line(echo(mojolearn::Input::strided(bools, MOJOLEARN_DTYPE_BOOL, {3}, {})), "array a"), "dtype=BOOL "));
    const std::vector<std::string> labels = {"x", "yy"};
    CHECK(has(line(echo(mojolearn::Input(labels)), "array a"), "bytes=5 texts=x|yy"));
    // a label holding a NUL is the core's to refuse (lane w712): sent with the byte count that shows it
    const mojolearn::TextLabels nul({std::string_view("a"), std::string_view("b\0c", 3)});
    CHECK(has(line(echo(mojolearn::Input(nul)), "array a"), "shape=2 bytes=6"));
    // the text labels of several outputs: one buffer, row by row, with its two extents
    const std::vector<std::string> six = {"a", "x", "b", "yy", "a", "x"};
    const mojolearn::TextLabels several = mojolearn::TextLabels::matrix(six, 3, 2);
    CHECK(has(line(echo(mojolearn::Input(several)), "array a"), "rank=2 shape=3x2 bytes=13 texts=a|x|b|yy|a|x"));
    // the labels predict_text answers hold their extents, and go back with them
    const mojolearn::LabelMatrix answered(six, 2);
    CHECK(answered.rows() == 3 && answered.cols() == 2 && answered(1, 1) == "yy");
    CHECK(has(line(echo(mojolearn::Input(answered)), "array a"), "rank=2 shape=3x2 bytes=13 texts=a|x|b|yy|a|x"));
    CHECK(has(line(echo(mojolearn::Input(mojolearn::LabelMatrix(labels))), "array a"), "shape=2 bytes=5 texts=x|yy"));
    bool refused = false;
    try {
        (void)mojolearn::TextLabels::matrix(six, 2, 2);
    } catch (const mojolearn::Error &) {
        refused = true;
    }
    CHECK(refused);
}

void values_sent() {
    const double one = 1;
    const std::string rec = echo(mojolearn::Input(&one, {1}),
                                 mojolearn::Keywords{{"alpha", 0.5}, {"n", 3}, {"name", "hi"}, {"flag", true},
                                                     {"nothing", mojolearn::Value()},
                                                     {"pair", mojolearn::Value::numbers({1.0, 2.0})}});
    CHECK(has(line(rec, "value alpha"), "kind=FLOAT") && has(line(rec, "value alpha"), "number=0.5"));
    CHECK(has(line(rec, "value n"), "kind=INT") && has(line(rec, "value n"), "integer=3"));
    CHECK(has(line(rec, "value name"), "text=hi"));
    CHECK(has(line(rec, "value flag"), "kind=BOOL"));
    CHECK(has(line(rec, "value nothing"), "kind=NONE"));
    CHECK(has(line(rec, "value pair"), "sum=3"));
}

void results_read() {
    mojolearn::Outputs d = call("stub.dtypes");
    CHECK(d.array("f32").data<float>()[1] == -2.0f);
    CHECK(d.array("f64").data<double>()[0] == 1.5);
    CHECK(d.array("i64").data<std::int64_t>()[0] == (std::int64_t(1) << 40));
    CHECK(d.array("u8").data<std::uint8_t>()[1] == 255);
    CHECK(d.array("c64").data<std::complex<float>>()[1] == std::complex<float>(3, -4));
    CHECK(d.array("u32").data<std::uint32_t>()[1] == 4294967295u);
    CHECK(d.array("i8").data<std::int8_t>()[0] == -128);
    for (const char *name : {"f16", "bf16", "i16", "u16", "u64", "bool", "datetime", "timedelta"}) {
        const mojolearn::Outputs::Entry *e = d.find(name);
        CHECK(e != nullptr && e->present);
    }
    CHECK((d.texts("text") == std::vector<std::string>{"a", "bc", ""}));

    mojolearn::Outputs r = call("stub.ranks");
    CHECK(r.scalar("r0") == 1.5);
    CHECK(r.array("r1").size() == 3 && r.array("r1").data<double>()[2] == 3.0);
    CHECK(r.array("r2").rank() == 2 && r.array("r2").extent(1) == 3 && r.array("r2").data<float>()[3] == 4.0f);
    CHECK(r.array("r3").rank() == 3 && r.array("r3").data<double>()[7] == 7.0);
    CHECK(r.find("absent") == nullptr || !r.at("absent").present);
    CHECK(r.array("zw").rank() == 2 && r.array("zw").extent(0) == 2 && r.array("zw").extent(1) == 0);

    mojolearn::Outputs n = call("stub.nested");
    CHECK(n.find("a") != nullptr && n.at("a").tree != nullptr);
    CHECK(n.find("b") != nullptr && n.at("b").tree != nullptr);
    mojolearn::Outputs sp = call("stub.sparse");
    CHECK(sp.find("m") != nullptr && sp.at("m").tree != nullptr);
    // lane w791: a sparse answer goes back in as it is (splu's L and U to splu_solve): one descriptor of its own parts
    const mojolearn::SparseMatrix back = sp.nested("m").sparse_view();
    CHECK(back.rows() == 2 && back.cols() == 3 && back.nnz() == 3);
    CHECK(has(line(echo(mojolearn::Input(back)), "array a"), "layout=sparse format=csr rows=2 cols=3 nnz=3"));
    mojolearn::Outputs b = call("stub.bytes");
    CHECK(b.find("items") != nullptr && b.at("items").tree != nullptr);
    mojolearn::Outputs l = call("stub.labels");
    CHECK((l.texts("fixed") == std::vector<std::string>{"cat", "dog"}));
    CHECK((l.texts("objects") == std::vector<std::string>{"cat", "dog"}));

    const std::int64_t before = stub_live_states();
    {
        // the core's form of a function's NEW state (lane w22-tools): a SCALAR int64 output, the handle word, which the
        // generated wrapper adopts by the output's handle_family (OutputForm::handle); the dynamic call answers the word
        mojolearn::Outputs s = call("stub.state");
        CHECK(stub_live_states() == before + 1);
        const auto handle = static_cast<std::int64_t>(s.scalar("model"));
        CHECK(handle > 0);
        mojolearn::detail::Adopted owned("StubEstimator", 0, handle);
    }
    CHECK(stub_live_states() == before);  // owned, then freed once

    mojolearn::Outputs w = call("stub.warn");
    CHECK(w.warnings().size() == 2);
    CHECK(w.warnings().size() == 2 && w.warnings()[0].text == "stub warning one" &&
          std::string(w.warnings()[0].category_name()) == "UserWarning" &&
          std::string(w.warnings()[1].category_name()) == "RuntimeWarning");
}

void errors_read() {
    for (const char *word : {"ValueError", "TypeError", "KeyError", "IndexError", "AttributeError", "NotImplementedError",
                             "RuntimeError", "NotFittedError", "MemoryError", "UnsupportedModel"}) {
        bool raised = false;
        try {
            call("stub.refuse", nullptr, nullptr, 0, mojolearn::Keywords{{"kind", word}});
        } catch (const mojolearn::Error &e) {
            raised = true;
            CHECK(e.kind() == word);
            CHECK(std::string(e.what()).find(std::string("stub refusal of kind ") + word) != std::string::npos);
            CHECK(e.identifier() == mojolearn::generated::error_word(word));
            CHECK(e.field("reason").rfind("stub refusal of kind ", 0) == 0);
        }
        CHECK(raised);
    }
    try {
        call("stub.refuse", nullptr, nullptr, 0, mojolearn::Keywords{{"kind", ""}, {"field", true}});
        CHECK(false);
    } catch (const mojolearn::Error &e) {
        CHECK(e.field("stub_field") == "forty-two");
    }
    // an error this adapter words itself has the identifier of its class word
    CHECK(mojolearn::Error("ValueError: own words").identifier() == "INVALID_ARGUMENT");
    CHECK(mojolearn::Error("NotFittedError: own words").identifier() == "NOT_FITTED");
}

void a_refused_set_params_leaves_the_state() {
    mojolearn::Estimator est("KMeans", mojolearn::Keywords{{"n_clusters", 3}});
    bool raised = false;
    try {
        est.set_params(mojolearn::Keywords{{"n_clusters", "refuse"}});
    } catch (const mojolearn::Error &) {
        raised = true;
    }
    CHECK(raised);
    CHECK(est.get_param("n_clusters").integer() == 3);
    est.set_params(mojolearn::Keywords{{"n_clusters", 5}});
    CHECK(est.get_param("n_clusters").integer() == 5);
}

// THE ONE-CALL CONSTRUCTION (wave 32, as python_capi/tests/test_stub_forms.py and go stub_forms_test.go): Model's block
// constructor (mojolearn_estimator_new_with_block) sends the named block arrays, x and the values in ONE call, owned by
// the model and freed once; an unnamed block is one call too; a refused construction makes no state. The constructor
// is protected (the generated Estimator classes use it): this test's subclass reaches it.
struct BlockModel : mojolearn::Model {
    BlockModel(const char *name, const mojolearn::Keywords &kw,
               const std::vector<std::pair<std::string, mojolearn::Input>> &block, const mojolearn::Input &x)
        : mojolearn::Model(name, mojolearn::detail::pack(kw), block, x) {}
};

void a_construction_with_an_array_block_and_x_is_one_call() {
    const float w[] = {1, 2, 3, 4};
    const std::int64_t bias[] = {5, 6, 7};
    const double x[] = {1, 2, 3};
    const std::int64_t before = stub_live_states();
    {
        BlockModel m("StubBlock", mojolearn::Keywords{{"alpha", 4}},
                     {{"weights", mojolearn::Input(w, 2, 2)}, {"bias", mojolearn::Input(bias, {3})}},
                     mojolearn::Input(x, 1, 3));
        const std::string rec = last_call();
        CHECK(rec.rfind("construct StubBlock", 0) == 0);
        CHECK(m.valid() && stub_live_states() == before + 1);
        const std::string lw = line(rec, "array weights");
        CHECK(has(lw, "dtype=F32") && has(lw, "rank=2") && has(lw, "shape=2x2") && has(lw, "sum=10"));
        CHECK(has(line(rec, "array bias"), "rank=1") && has(line(rec, "array bias"), "sum=18"));
        CHECK(has(line(rec, "array x"), "shape=1x3") && has(line(rec, "array x"), "sum=6"));
        CHECK(has(line(rec, "value alpha"), "integer=4"));
        CHECK(m.get_param("alpha").integer() == 4);
    }
    CHECK(stub_live_states() == before);  // owned, freed once
    {
        // an unnamed block (the delivering method's declared order) and no x: one call too
        BlockModel u("StubBlock", mojolearn::Keywords(), {{"", mojolearn::Input(w, 2, 2)}}, mojolearn::Input());
        CHECK(has(line(last_call(), "array"), "dtype=F32"));  // (no key: the line is "array  dtype=...")
    }
    CHECK(stub_live_states() == before);
    bool raised = false;
    try {
        BlockModel bad("StubBlock", mojolearn::Keywords{{"alpha", "refuse"}}, {{"weights", mojolearn::Input(w, 2, 2)}},
                       mojolearn::Input());
    } catch (const mojolearn::Error &) {
        raised = true;
    }
    CHECK(raised);
    CHECK(stub_live_states() == before);  // a refused construction made no state
}

// lane w687 (L4; ABI 17, the direct DLPack form): a CPU DLPack tensor (kDLCPU, the same entry the core serves for a
// CUDA / ROCm one) owned by a mojolearn::DLPackTensor goes into a method's array block AS ITSELF (its address,
// MOJOLEARN_LAYOUT_DLPACK; the stand-in describes it as the core does and records "layout=dlpack"), with the same
// values a host array would give; the owner calls the producer's deleter exactly once, after the call.
int dlpack_deleted = 0;
void dlpack_test_deleter(mojolearn::dl::DLManagedTensor *) { ++dlpack_deleted; }

void a_dlpack_tensor_goes_into_a_block_as_itself_and_is_freed_once() {
    float w[] = {1, 2, 3, 4};
    std::int64_t shape[] = {2, 2};
    auto *managed = new mojolearn::dl::DLManagedTensor{};
    managed->dl_tensor.data = w;
    managed->dl_tensor.device = {1, 0};  // kDLCPU
    managed->dl_tensor.ndim = 2;
    managed->dl_tensor.dtype = {2, 32, 1};  // kDLFloat, 32 bits, one lane
    managed->dl_tensor.shape = shape;
    managed->deleter = dlpack_test_deleter;
    dlpack_deleted = 0;
    {
        mojolearn::DLPackTensor owner(managed);
        BlockModel m("StubBlock", mojolearn::Keywords(), {{"weights", mojolearn::Input::dlpack(owner)}},
                     mojolearn::Input());
        const std::string lw = line(last_call(), "array weights");
        CHECK(has(lw, "layout=dlpack") && has(lw, "dtype=F32") && has(lw, "shape=2x2") && has(lw, "sum=10"));
        CHECK(dlpack_deleted == 0);  // borrowed for the call: the core never calls the deleter
        // lane w687a: the same owner lent to a SECOND call works (the core's description is per call, the tensor the
        // owner's until it dies)
        BlockModel m2("StubBlock", mojolearn::Keywords(), {{"weights", mojolearn::Input::dlpack(owner)}},
                      mojolearn::Input());
        CHECK(has(line(last_call(), "array weights"), "layout=dlpack") && has(line(last_call(), "array weights"),
                                                                              "sum=10"));
        CHECK(dlpack_deleted == 0);
        // lane w701: the same owner where a function WRITES (nn.init, clip_grad_norm_): the writable InOut carries the
        // tensor's address and the direct form's word, as Input::dlpack does
        const mojolearn::InOut written = mojolearn::InOut::dlpack(owner);
        CHECK(written.present() && written.input().data() == owner.get() &&
              written.input().dtype() == MOJOLEARN_LAYOUT_DLPACK);
        // lane w701a: dlpack_lend views an Input, which may be const, so the tensor is lent read-only: the core refuses
        // it where a call writes the array (a producer's own tensor, above, carries no such mark)
        CHECK(!has(lw, "read_only=1"));
        const mojolearn::DLPackTensor lent = mojolearn::dlpack_lend(mojolearn::Input(w, {2, 2}));
        BlockModel m3("StubBlock", mojolearn::Keywords(), {{"weights", mojolearn::Input::dlpack(lent)}},
                      mojolearn::Input());
        CHECK(has(line(last_call(), "array weights"), "layout=dlpack") && has(line(last_call(), "array weights"),
                                                                              "read_only=1"));
    }
    CHECK(dlpack_deleted == 1);  // the owner, once
    delete managed;
    mojolearn::DLPackTensor empty;
    CHECK(!empty && empty.release() == nullptr);  // an empty owner frees nothing
}

// lane w39-owners: a MATRIX sample_weight (a sequence estimator's one weight a step) goes DESCRIBED, a rank-2 strided
// array with its shape (detail::WView), so the core reads the shape and refuses it for a per-row estimator naming it;
// was rows * cols elements of a plain vector. A vector of weights stays a plain vector.
void a_matrix_sample_weight_keeps_its_shape() {
    mojolearn::Estimator est("StubWeights", mojolearn::Keywords());
    const float w[] = {1, 2, 3, 4, 5, 6};
    est.fit(mojolearn::Input(), mojolearn::Input(), mojolearn::Input(w, 2, 3));
    const std::string lw = line(last_call(), "array sample_weight");
    CHECK(has(lw, "dtype=F32 layout=strided") && has(lw, "rank=2 shape=2x3") && has(lw, "strides=12,4") &&
          has(lw, "sum=21"));
    const std::vector<double> v{0.5, 1.5};
    est.fit(mojolearn::Input(), mojolearn::Input(), mojolearn::Input(v));
    const std::string lv = line(last_call(), "array sample_weight");
    CHECK(has(lv, "dtype=F64 layout=C") && has(lv, "rank=1 shape=2") && has(lv, "sum=2"));
}

// THE SIZING CALL: mojolearn_function_call_form is given the block the call takes, its addresses included (lane w691,
// ABI 17), so each array's real rank, shape and ELEMENT dtype reach it: the stand-in reads a described array's element
// dtype from its descriptor as the core does (a described bool array's bare MOJOLEARN_LAYOUT_STRIDED word was read as
// float32; this adapter's copy of the words is deleted)
void the_sizing_call_carries_each_arrays_dtype() {
    const std::uint8_t bools[] = {1, 0, 1, 0, 1, 1};
    echo(mojolearn::Input::strided(bools, MOJOLEARN_DTYPE_BOOL, {2, 3}, {}));
    const std::string lb = line(call("stub.form").text("call"), "array a");
    CHECK(has(lb, "dtype=BOOL") && has(lb, "rank=2 shape=2x3"));
    const std::vector<double> f64 = {1, 2, 3, 4};
    echo(mojolearn::Input(f64));
    const std::string lf = line(call("stub.form").text("call"), "array a");
    CHECK(has(lf, "dtype=F64") && has(lf, "rank=1 shape=4"));
}

// KEYWORDS: absent against empty, 2 against 2.0, NaN and -0.0 bits, numeric-key and number-valued dictionaries
void keywords_sent() {
    const std::vector<double> empty;
    const std::string re = echo(mojolearn::Input(empty));
    CHECK(has(line(re, "array a"), "rank=1 shape=0"));
    CHECK(re.find("array b") == std::string::npos);
    const double one = 1;
    const std::string rv = echo(mojolearn::Input(&one, {1}),
                                mojolearn::Keywords{{"items", mojolearn::Value::numbers({})}, {"nothing", mojolearn::Value()},
                                                    {"i", mojolearn::Value(std::int64_t{2})}, {"f", mojolearn::Value(2.0)}});
    CHECK(line(rv, "value items").find("kind=NONE") == std::string::npos);
    CHECK(has(line(rv, "value nothing"), "kind=NONE"));
    CHECK(has(line(rv, "value i"), "kind=INT") && has(line(rv, "value i"), "integer=2"));
    CHECK(has(line(rv, "value f"), "kind=FLOAT") && has(line(rv, "value f"), "number=2 "));
    {
        // the header's one form of an integer outside int64: UNTYPED | INT with its decimal spelling, a BIGINT node
        // inside a nested value; the adapter computes, wraps or refuses nothing (was a TEXT value)
        const std::string rb = echo(mojolearn::Input(&one, {1}),
                                    mojolearn::Keywords{{"big", mojolearn::Value(std::uint64_t{18446744073709551615ull})},
                                                        {"nested", mojolearn::Value::list({mojolearn::Value(
                                                                       std::uint64_t{9223372036854775808ull})})}});
        CHECK(has(line(rb, "value big"), "kind=INT") && has(line(rb, "value big"), "flags=1024") &&
              has(line(rb, "value big"), "text=18446744073709551615"));
        CHECK(has(line(rb, "value nested"), "B9223372036854775808"));
    }
    const std::uint64_t payload_bits = 0x7ff8000000000001ull;
    double payload = 0;
    std::memcpy(&payload, &payload_bits, sizeof payload);
    const std::string rn = echo(mojolearn::Input(&one, {1}),
                                mojolearn::Keywords{{"nan", std::numeric_limits<double>::quiet_NaN()}, {"payload", payload},
                                                    {"zero", -0.0}});
    CHECK(has(line(rn, "value nan"), "bits=7ff8000000000000"));
    CHECK(has(line(rn, "value payload"), "bits=7ff8000000000001"));
    CHECK(has(line(rn, "value zero"), "bits=8000000000000000"));
    const std::string rd = echo(
        mojolearn::Input(&one, {1}),
        mojolearn::Keywords{{"numeric", mojolearn::Value::dict(std::vector<std::pair<double, double>>{{1, 0.5}, {2, 1.5}})},
                            {"numbers", mojolearn::Value::dict(std::vector<std::pair<std::string, double>>{{"a", 1}, {"b", 2}})}});
    CHECK(has(line(rd, "value numeric"), "map=n:1=n:0.5;n:2=n:1.5;"));
    const std::string ln = line(rd, "value numbers");
    CHECK(has(ln, "map=t:a=n:1;t:b=n:2;"));
    // search past "map=" itself: its "=" before the first key's "t:" is not a text value
    CHECK(ln.find("=t:", ln.find("map=") + 4) == std::string::npos);
    // lane w712: a mask described as its bools; a dict whose values are numbers or texts as ONE TREE, a separator in a
    // key an ordinary character
    const std::vector<bool> mask = {true, false, true};
    const std::vector<std::string> mixed_keys = {"type", "b\x1f"}, mixed_texts = {"linear", ""};
    const std::string rm = echo(
        mojolearn::Input(&one, {1}),
        mojolearn::Keywords{{"mask", mojolearn::Value::bools(mask)},
                            {"mixed", mojolearn::Value::dict(mixed_keys, std::vector<double>{0.0, 2.5}, mixed_texts)}});
    CHECK(has(line(rm, "value mask"), "dtype=BOOL"));
    CHECK(has(line(rm, "value mask"), "sum=2"));
    CHECK(has(line(rm, "value mixed"), "t:type=t:linear;"));
    CHECK(has(line(rm, "value mixed"), "=n:2.5;"));
}

// a fit's y [n] goes as a vector, [n, 1] as a matrix (MOJOLEARN_LAYOUT_Y_MATRIX)
void a_fits_y_vector_against_a_matrix() {
    mojolearn::Estimator est("LinearRegression", mojolearn::Keywords());
    const double x[] = {1, 1, 1, 1, 1, 1};
    const double y[] = {1, 2, 3};
    est.fit(mojolearn::Input(x, 3, 2), mojolearn::Input(y, {3}));
    CHECK(has(line(last_call(), "array y"), "rank=1 shape=3"));
    est.fit(mojolearn::Input(x, 3, 2), mojolearn::Input(y, 3, 1));
    CHECK(has(line(last_call(), "array y"), "rank=2 shape=3x1"));
}

// keyed states (lane w712a: the canned group "attribute:fitters_"): the keys are the int64 2 and 5 the core states in
// "@keys", each its own new model, freed with the map
void keyed_states_by_the_cores_numbers() {
    mojolearn::CauseSpecificCoxFitter est;
    const double x[] = {1, 1, 1}, y[] = {1, 2, 3};
    est.fit(mojolearn::Input(x, 3, 1), mojolearn::Input(y, {3}));
    const std::int64_t before = stub_live_states();
    {
        const std::map<std::int64_t, mojolearn::Estimator> fitters = est.fitters_();
        CHECK(fitters.size() == 2 && fitters.count(2) == 1 && fitters.count(5) == 1);
        CHECK(stub_live_states() == before + 2);
    }
    CHECK(stub_live_states() == before);
}

// a sparse matrix's shape and entry count go into the descriptor as given, a negative one too: the core refuses it in
// words (src/core/sparse_admit.mojo, src/core/member_csr_input.mojo); the adapter throws nothing of its own
void a_sparse_shape_goes_over_as_given() {
    const double values[] = {1.0};
    const std::int64_t indices[] = {0}, indptr[] = {0, 1};
    mojolearn::SparseMatrix s = mojolearn::SparseMatrix::csr(-1, 1, values, indices, indptr, -2);
    CHECK(s.descriptor().rows == -1 && s.descriptor().cols == 1 && s.descriptor().nnz == -2);
    mojolearn::SparseMatrix good = mojolearn::SparseMatrix::csr(1, 1, values, indices, indptr, 1);
    mojolearn::Estimator est("KMeans", mojolearn::Keywords());
    est.fit(mojolearn::Input(good), mojolearn::Input());
    CHECK(has(line(last_call(), "array X"), "layout=sparse format=csr rows=1 cols=1 nnz=1"));
}

// a method output the core marks absent ("@present" 0: the stub's kneighbors under return_distance=false) is not an
// entry of the answer; the indices are read as before
void a_method_output_marked_absent_is_left_out() {
    mojolearn::Estimator nn("NearestNeighbors", mojolearn::Keywords{{"n_neighbors", 2}});
    const double x[] = {1, 1, 1};
    nn.fit(mojolearn::Input(x, 3, 1), mojolearn::Input());
    const double q[] = {1, 1};
    mojolearn::Outputs both = nn.call_outputs("kneighbors", mojolearn::Input(q, 2, 1));
    const mojolearn::Outputs::Entry *d = both.find("distances");
    CHECK(d != nullptr && d->present && both.array("distances").data<float>()[3] == 3.5f);
    mojolearn::Outputs only = nn.call_outputs("kneighbors", mojolearn::Input(q, 2, 1), mojolearn::Input(),
                                              mojolearn::Keywords{{"return_distance", false}});
    CHECK(has(last_call(), "value return_distance"));
    const mojolearn::Outputs::Entry *gone = only.find("distances");
    CHECK(gone == nullptr || !gone->present);
    const mojolearn::Outputs::Entry *ids = only.find("indices");
    CHECK(ids != nullptr && ids->present && only.array("indices").data<std::int64_t>()[3] == 3);
}

// a scalar attribute that may be Python's None is a std::optional (lane w698c): none, and one with its number
void a_scalar_attribute_that_is_none() {
    mojolearn::MLPRegressor mlp;
    const double x[] = {1, 1}, y[] = {1, 2};
    mlp.fit(mojolearn::Input(x, 2, 1), mojolearn::Input(y, {2}));
    CHECK(!mlp.best_loss_().has_value());
    const std::optional<double> score = mlp.best_validation_score_();
    CHECK(score.has_value() && *score == 0.75);
}

// a model loaded from bytes and one loaded from a path reach the core as the same bytes
void a_model_from_bytes_and_from_a_path() {
    mojolearn::Estimator est("KMeans", mojolearn::Keywords{{"n_clusters", 2}});
    const std::vector<unsigned char> bytes = est.save_bytes();
    mojolearn::Estimator from_bytes = mojolearn::load_bytes<>(bytes);
    const std::string rb = last_call();
    const std::string path = (std::filesystem::temp_directory_path() / "mojolearn_stub_forms_model.bin").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    mojolearn::Estimator from_path = mojolearn::load<>(path);
    const std::string rp = last_call();
    std::remove(path.c_str());
    CHECK(rb.rfind("load ", 0) == 0 && has(rb, "class=KMeans"));
    CHECK(rb == rp);
}

extern "C" std::int64_t stub_double_frees(void);

// HANDLES: a function's new state above 2^53 is the exact word of its RESULT field (the generated wrappers' handle form,
// OutputForm::handle), every state is freed exactly once, and threads call at once
void handles_and_threads() {
    const std::int64_t live = stub_live_states(), doubles = stub_double_frees();
    {
        const mojolearn::detail::FunctionTable table("stub.big_state", {mojolearn::detail::OutputForm{"model", false, true}});
        mojolearn::detail::Pack values;
        mojolearn::Outputs out = table.call(nullptr, nullptr, 0, values);
        std::vector<mojolearn::Estimator> models = out.take_models("model");
        CHECK(models.size() == 1);
        CHECK(!models.empty() && models[0].handle() > (std::int64_t(1) << 53));
        CHECK(!models.empty() && std::string(models[0].estimator_name()) == "KMeans");
        CHECK(stub_live_states() == live + 1);
    }
    {
        mojolearn::Estimator est("KMeans", mojolearn::Keywords());
        CHECK(est.handle() > (std::int64_t(1) << 32));
    }
    CHECK(stub_live_states() == live && stub_double_frees() == doubles);  // each freed exactly once
    std::vector<std::string> got(8);
    std::vector<std::thread> threads;
    for (int k = 0; k < 8; ++k) {
        threads.emplace_back([k, &got]() {
            static const char *const names[] = {"a"};
            const double one = 1;
            const mojolearn::Input arrays[] = {mojolearn::Input(&one, {1})};
            got[static_cast<std::size_t>(k)] =
                call("stub.echo", names, arrays, 1, mojolearn::Keywords{{"n", std::int64_t{k}}}).text("call");
        });
    }
    for (std::thread &t : threads) t.join();
    for (int k = 0; k < 8; ++k) {
        CHECK(got[static_cast<std::size_t>(k)].find("value n kind=INT integer=" + std::to_string(k) + "\n") !=
              std::string::npos);
    }
}

// THE ADAPTER'S OWN FORMS (moved from tests/runtime.cpp, which ran over the real library only): a model is moved,
// never copied, and freed exactly once (its destructor, a move assignment, release twice); a moved-from model refuses
// in the core's closed words; the Value kinds and the pack as the header states them, a nested estimator its handle;
// an Input is the caller's pointer, a view larger than its buffer is refused, a Matrix moves its one allocation and
// copies deep.
void the_adapters_own_forms() {
    using mojolearn::Estimator;
    using mojolearn::Value;
    static_assert(!std::is_copy_constructible_v<Estimator>, "a model is never copied");
    static_assert(!std::is_copy_assignable_v<Estimator>, "a model is never copied");
    static_assert(std::is_nothrow_move_constructible_v<Estimator>, "a model moves");
    const std::int64_t live = stub_live_states(), doubles = stub_double_frees();
    {
        Estimator km("KMeans");
        CHECK(km.valid() && km.handle() != 0);
        CHECK(stub_live_states() == live + 1);
    }
    CHECK(stub_live_states() == live);  // the destructor freed it
    Estimator a("KMeans");
    const std::int64_t ha = a.handle();
    Estimator b(std::move(a));
    CHECK(!a.valid() && a.handle() == 0);  // NOLINT(bugprone-use-after-move): the moved-from state is the test
    CHECK(b.handle() == ha);
    bool refused = false;
    try {
        (void)a.fitted_digest();  // NOLINT(bugprone-use-after-move)
    } catch (const mojolearn::Error &e) {
        refused = std::string(e.what()).find("has been closed") != std::string::npos;
    }
    CHECK(refused);
    Estimator c("KMeans");
    c = std::move(b);  // frees c's old state
    CHECK(c.handle() == ha && !b.valid());  // NOLINT(bugprone-use-after-move)
    CHECK(stub_live_states() == live + 1);
    c.release();
    c.release();
    CHECK(!c.valid() && stub_live_states() == live && stub_double_frees() == doubles);
    CHECK(mojolearn_member_free(0, 0) == 0);  // freeing handle 0 is nothing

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
    const mojolearn::Keywords kw{{"a", 1}, {"b", 2.5}, {"c", "x"}, {"d", mojolearn::none}, {"e", true}, {"f", t}};
    const mojolearn::detail::Pack p = mojolearn::detail::pack(kw);
    CHECK(p.size() == 6);
    CHECK(p.kinds()[0] == MOJOLEARN_VALUE_INT && p.integers()[0] == 1);
    CHECK(p.kinds()[1] == MOJOLEARN_VALUE_FLOAT && p.numbers()[1] == 2.5);
    CHECK(p.kinds()[2] == MOJOLEARN_VALUE_TEXT && std::string(p.texts()[2]) == "x");
    CHECK(p.kinds()[3] == MOJOLEARN_VALUE_NONE && p.kinds()[4] == MOJOLEARN_VALUE_BOOL);
    CHECK(p.kinds()[5] == MOJOLEARN_VALUE_NUMBERS && p.tuples()[5] == kw.items()[5].second.elements().data());
    Estimator km("KMeans");
    const Value nested(km);
    CHECK(nested.kind() == MOJOLEARN_VALUE_ESTIMATOR && nested.integer() == km.handle());
    const Value list = Value::estimators({{"a", km}, {"b", mojolearn::drop_step}});
    CHECK(list.kind() == MOJOLEARN_VALUE_ESTIMATOR_LIST && list.integer() == 2);
    CHECK(list.handles().size() == 2 && list.handles()[0] == km.handle() && list.handles()[1] == MOJOLEARN_HANDLE_DROP);
    CHECK(list.items() == std::vector<std::string>({"a", "b"}));
    {
        // lane w712: a list's names travel described with their byte count, so one may hold the unit separator
        const Value odd = Value::estimators({{std::string("a\x1f") + "b", km}, {"c", mojolearn::drop_step}});
        CHECK(odd.items() == std::vector<std::string>({std::string("a\x1f") + "b", "c"}));
        mojolearn::detail::Pack described;
        described.add("steps", odd);
        CHECK(described.kinds()[0] == (MOJOLEARN_VALUE_ESTIMATOR_LIST | MOJOLEARN_VALUE_STRIDED));
        const auto *d = reinterpret_cast<const mojolearn_strided *>(described.tuples()[0]);
        CHECK(d->dtype == MOJOLEARN_DTYPE_TEXT && d->rank == 1 && d->extent0 == 2 && d->count == 6);
        // a list of tuples is ONE nested value: list, tuple, two texts, tuple, two texts
        const Value pairs = Value::tuple_texts({{"1", "w"}, {"2", "b"}});
        CHECK(pairs.kind() == MOJOLEARN_VALUE_TREE && pairs.integer() == 7);
    }

    const std::vector<float> x = {1, 2, 3, 4, 5, 6};
    const mojolearn::Input v(x);
    CHECK(v.data() == static_cast<const void *>(x.data()) && v.rank() == 1 && v.dtype() == MOJOLEARN_DTYPE_F32);
    const mojolearn::MatrixView<const float> view(x, 2, 3);
    const mojolearn::Input xv(view);
    CHECK(xv.data() == static_cast<const void *>(x.data()) && xv.rows() == 2 && xv.cols() == 3);
    refused = false;
    try {
        (void)mojolearn::MatrixView<const float>(x, 5, 5);
    } catch (const mojolearn::Error &e) {
        refused = std::string(e.what()).find("a buffer of 6 elements viewed as 5 x 5") != std::string::npos;
    }
    CHECK(refused);
    mojolearn::Matrix<float> m1(2, 3);
    float *data = m1.data();
    mojolearn::Matrix<float> m2(std::move(m1));
    CHECK(m2.data() == data && m1.empty() && m1.data() == nullptr);  // NOLINT(bugprone-use-after-move)
    m2[0] = 1.5f;
    const mojolearn::Matrix<float> m3(m2);
    CHECK(m3.data() != m2.data() && m3[0] == 1.5f);
}

// THE VERIFY'S FORMS: the verify entry sends every lane and the tamper flag as given and reads every row of the report
// and of the coverage (the stub's canned two-lane report, its second lane DIFFERS under the tamper flag).
void the_verify_call_and_its_rows() {
    for (const std::int64_t flags : {std::int64_t{0}, std::int64_t{1}}) {
        const std::vector<mojolearn::detail::VerifyColumn> c = mojolearn::detail::verify_columns(
            false, flags, MOJOLEARN_VERIFY_ALL, {"lane", "kind", "outcome", "digest", "expected", "text"});
        CHECK(last_call().rfind("verify_run lane=-1 flags=" + std::to_string(flags), 0) == 0);
        CHECK(c.size() == 6);
        CHECK(c.size() == 6 && c[0].texts == std::vector<std::string>({"StubEstimator", "stub.function"}));
        CHECK(c.size() == 6 && c[2].ints == std::vector<std::int64_t>({0, flags}));
    }
    // the optional verify test (the manifest's verify_test): its name to mojolearn_verify_find as given, its lane to
    // mojolearn_verify_run; an unknown name refused by the core
    const std::int64_t lane = mojolearn::detail::verify_lane("stub.function");
    CHECK(lane == 1 && last_call().rfind("verify_find stub.function", 0) == 0);
    (void)mojolearn::detail::verify_columns(false, 0, lane, {"lane"});
    CHECK(last_call().rfind("verify_run lane=1 flags=0", 0) == 0);
    bool refused = false;
    try {
        (void)mojolearn::detail::verify_lane("no_such_test");
    } catch (const mojolearn::Error &) {
        refused = true;
    }
    CHECK(refused && last_call().rfind("verify_find no_such_test", 0) == 0);
    const std::vector<mojolearn::detail::VerifyColumn> cov =
        mojolearn::detail::verify_columns(true, 0, MOJOLEARN_VERIFY_ALL, {"name", "lane"});
    CHECK(last_call().rfind("verify_coverage", 0) == 0);
    CHECK(cov.size() == 2 && cov[0].texts == std::vector<std::string>({"StubEstimator"}) &&
          cov[1].ints == std::vector<std::int64_t>({1}));
}

// audit w656a (SCIPY_NUMPY_ALIGNMENT T9): a frozen distribution's method makes exactly the C call of its function form
// with the held arrays and named values (the same record), so its answer is that call's, bit for bit; a held shape
// parameter (stats.t's df) and a held named value (device) too
void a_frozen_distribution_makes_its_function_forms_call() {
    const std::vector<double> x = {0.0, 1.0, 2.0};
    const std::vector<double> loc = {1.0};
    const std::vector<double> scale = {2.0};
    (void)mojolearn::stats::norm::cdf(x, loc, scale);
    const std::string want = last_call();
    const mojolearn::stats::norm::frozen d(loc, scale);
    (void)d.cdf(x);
    CHECK(last_call() == want && want.rfind("function stats.norm.cdf\n", 0) == 0);
    const std::vector<double> df = {3.0};
    mojolearn::stats::t::cdf_params params;
    params.device = mojolearn::Value("cpu");
    mojolearn::stats::t::logsf_params logsf_params;
    logsf_params.device = mojolearn::Value("cpu");
    (void)mojolearn::stats::t::logsf(x, df, loc, mojolearn::Input(), logsf_params);
    const std::string want_t = last_call();
    const mojolearn::stats::t::frozen dt(df, loc, mojolearn::Input(), params);
    (void)dt.logsf(x);
    CHECK(last_call() == want_t && want_t.rfind("function stats.t.logsf\n", 0) == 0);
    // lane w705b: a method of no own argument, of an array, of optional arrays and of values
    (void)mojolearn::stats::norm::mean(loc, scale);
    const std::string want_mean = last_call();
    (void)d.mean();
    CHECK(last_call() == want_mean && want_mean.rfind("function stats.norm.mean\n", 0) == 0);
    const std::vector<double> confidence = {0.9};
    (void)mojolearn::stats::norm::interval(confidence, loc, scale);
    const std::string want_interval = last_call();
    (void)d.interval(confidence);
    CHECK(last_call() == want_interval && want_interval.rfind("function stats.norm.interval\n", 0) == 0);
    const std::vector<double> lb = {0.0};
    (void)mojolearn::stats::norm::expect(loc, scale, lb);
    const std::string want_expect = last_call();
    (void)d.expect(lb);
    CHECK(last_call() == want_expect && want_expect.rfind("function stats.norm.expect\n", 0) == 0);
    mojolearn::stats::norm::rvs_params rvs;
    rvs.size = mojolearn::Value(std::int64_t{3});
    rvs.random_state = mojolearn::Value(std::int64_t{7});
    (void)mojolearn::stats::norm::rvs(loc, scale, rvs);
    const std::string want_rvs = last_call();
    (void)d.rvs(rvs);
    CHECK(last_call() == want_rvs && want_rvs.rfind("function stats.norm.rvs\n", 0) == 0);
}

// lane w779: an interpolator object makes its functions' calls with the data it holds; a value of the call that is also
// held stands for the held one when it is given, None leaves it
void an_interpolator_object_makes_its_functions_calls() {
    namespace ip = mojolearn::interpolate;
    const std::vector<double> x = {0.0, 1.0, 3.0}, y = {0.0, 10.0, 30.0}, at = {0.5, 2.0};
    // (the body of interp1d's one method, called by its path: the headers have no function for it)
    const char *const names[] = {"x", "y", "xnew"};
    const mojolearn::Input arrays[] = {x, y, at};
    (void)call("interpolate.interp1d_values", names, arrays, 3, {{"kind", "nearest"}});
    const std::string want = last_call();
    const ip::interp1d line(x, y, {{"kind", "nearest"}});
    (void)line(at);
    CHECK(last_call() == want && want.rfind("function interpolate.interp1d_values\n", 0) == 0);
    bool refused = false;
    try {
        const ip::interp1d wrong(x, y, {{"kinds", "nearest"}});
    } catch (const mojolearn::Error &) {
        refused = true;
    }
    CHECK(refused);
    const std::vector<double> ends = {0.0, 1.0}, v = {1.0, 2.0, 3.0, 4.0}, point = {0.5, 0.5};
    const std::vector<mojolearn::Input> axes = {ends, ends};
    const mojolearn::Input values(v.data(), 2, 2), xi(point.data(), 1, 2);
    const ip::RegularGridInterpolator grid(axes, values, {{"method", "nearest"}});
    for (const char *method : {"nearest", "linear"}) {
        ip::interpn_params params;
        params.method = mojolearn::Value(method);
        (void)ip::interpn(axes, values, xi, params);
        const std::string want_grid = last_call();
        if (std::strcmp(method, "linear") == 0) {
            (void)grid(xi, {{"method", method}});
        } else {
            (void)grid(xi);
            CHECK(last_call() == want_grid);
            (void)grid(xi, {{"method", mojolearn::Value()}});
        }
        CHECK(last_call() == want_grid && want_grid.rfind("function interpolate.interpn\n", 0) == 0);
    }
    // coordinate arrays, one per dimension: the key of the points once each, by the function and by the object
    ip::interpn_params nearest;
    nearest.method = mojolearn::Value("nearest");
    (void)ip::interpn(axes, values, {x, y}, nearest);
    const std::string both = last_call();
    const std::size_t first = both.find("\narray xi ");
    CHECK(first != std::string::npos && both.find("\narray xi ", first + 1) != std::string::npos);
    (void)grid({x, y});
    CHECK(last_call() == both);
}

// lane w785: a method that changes what the object holds (set_yi) answers the changed object, which then makes the calls
// of one made with the new values; the first one stays as it is
void an_interpolator_object_is_changed_into_another() {
    namespace ip = mojolearn::interpolate;
    const std::vector<double> x = {0.0, 1.0, 3.0}, y = {0.0, 10.0, 30.0}, z = {5.0, 6.0, 8.0}, at = {0.5, 2.0};
    const ip::BarycentricInterpolator first(x, y), fresh(x, z);
    (void)first(at);
    const std::string old = last_call();
    (void)fresh(at);
    const std::string want = last_call();
    CHECK(want != old && want.rfind("function interpolate.barycentric_interpolate\n", 0) == 0);
    const ip::BarycentricInterpolator changed = first.set_yi(z);
    CHECK(last_call().rfind("function interpolate.barycentric_weights\n", 0) == 0);
    CHECK(last_call().find("\narray yi ") != std::string::npos);
    (void)changed(at);
    CHECK(last_call() == want);
    (void)first(at);
    CHECK(last_call() == old);
}

// lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones too),
// keep_feasible as given
void a_nonlinear_constraint_is_sent_whole() {
    mojolearn::UserObjective::Params program;
    program.program = mojolearn::Value("g.prog");
    const mojolearn::UserObjective fun(program);
    mojolearn::NonlinearConstraint::Params p;
    p.fun = mojolearn::Value(fun);
    p.lb = mojolearn::Value(1.0);
    p.ub = mojolearn::Value::numbers({2.0, std::numeric_limits<double>::infinity()});
    p.keep_feasible = mojolearn::Value(true);
    const mojolearn::NonlinearConstraint rule(p);
    const std::string rec = last_call();
    CHECK(has(line(rec, "value fun"), "kind=ESTIMATOR") && has(line(rec, "value lb"), "kind=FLOAT"));
    CHECK(has(line(rec, "value ub"), " count=2") && has(line(rec, "value keep_feasible"), "kind=BOOL"));
}

// lane w813: a BFGS object is its strategy where a function takes an array; StateSpace's operators are its methods' calls,
// with another system, a number on either side, and alone
void an_object_is_its_array_and_has_its_operators() {
    const mojolearn::optimize::BFGS rule;
    (void)mojolearn::optimize::rosen(rule.lent("strategy"));
    std::string want = last_call();
    (void)mojolearn::optimize::rosen(rule);
    CHECK(last_call() == want && want.rfind("function optimize.rosen\n", 0) == 0);
    const std::vector<double> one = {1.0};
    // (lane w819: a k-d tree, which holds no fit, is the points it was made of)
    (void)mojolearn::optimize::rosen(one);
    want = last_call();
    const mojolearn::spatial::KDTree tree(one);
    (void)mojolearn::optimize::rosen(tree);
    CHECK(last_call() == want);
    const mojolearn::signal::StateSpace a(one, one, one, one), b(one, one, one, one);
    (void)(a * b);
    CHECK(last_call().rfind("function signal.system_series\n", 0) == 0);
    CHECK(last_call().find("\narray other_A ") != std::string::npos);
    (void)(a + b);
    CHECK(last_call().rfind("function signal.system_parallel\n", 0) == 0);
    (void)(a - b);
    CHECK(last_call().rfind("function signal.system_difference\n", 0) == 0);
    const double two = 2.0;
    const mojolearn::Input k(&two, std::initializer_list<std::int64_t>{});
    (void)a.scaled(k);
    want = last_call();
    (void)(a * two);
    CHECK(last_call() == want && want.rfind("function signal.system_scaled\n", 0) == 0);
    (void)a.offset_from(k);
    want = last_call();
    (void)(two - a);
    CHECK(last_call() == want && want.rfind("function signal.system_offset_from\n", 0) == 0);
    (void)a.negated();
    want = last_call();
    (void)(-a);
    CHECK(last_call() == want && want.rfind("function signal.system_negated\n", 0) == 0);
}

// lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with them;
// one of the two that the call gives itself stands
void a_path_object_brings_its_knots_and_its_interpolation() {
    namespace cde = mojolearn::cde;
    mojolearn::UserObjective::Params program;
    program.program = mojolearn::Value("g.prog");
    const mojolearn::UserObjective field(program);
    const std::vector<double> coeffs = {0.0, 1.0, 3.0}, z0 = {1.0}, t = {0.0, 2.0}, knots = {4.0, 5.0, 6.0, 7.0};
    const cde::LinearInterpolation path(coeffs);
    cde::cdeint_params p;
    p.func = mojolearn::Value(field);
    (void)cde::cdeint(path.lent("X"), z0, t, path.lent("grid_points"), mojolearn::Input(), p,
                      mojolearn::Keywords{{"interpolation", mojolearn::Value("linear")}});
    const std::string want = last_call();
    (void)cde::cdeint(path, z0, t, mojolearn::Input(), mojolearn::Input(), p);
    std::string rec = last_call();
    CHECK(rec.rfind("function cde.cdeint\n", 0) == 0 && has(line(rec, "value func"), "kind=ESTIMATOR"));
    CHECK(line(rec, "array X") == line(want, "array X") && line(rec, "array grid_points") == line(want, "array grid_points"));
    CHECK(has(line(rec, "value interpolation"), "text=linear"));
    (void)cde::cdeint(path, z0, t, knots, mojolearn::Input(), p,
                      mojolearn::Keywords{{"interpolation", mojolearn::Value("cubic")}});
    rec = last_call();
    CHECK(has(line(rec, "array grid_points"), "sum=22") && has(line(rec, "value interpolation"), "text=cubic"));
}

/// An orbit's mu: a number by the name callers write, in the params struct or among the keywords, is an array of rank 0
/// under that name; an array given there is itself; unset, it is not sent.
void a_number_is_the_array_it_stands_for() {
    const double r[] = {1.0, 2.0, 3.0}, v[] = {4.0, 5.0, 6.0};
    const mojolearn::Input at(r, {3}), speed(v, {3});
    mojolearn::astro::state_to_kepler_params p;
    p.deg = true;
    (void)mojolearn::astro::state_to_kepler(at, speed, p);
    std::string rec = last_call();
    CHECK(rec.rfind("function astro.state_to_kepler\n", 0) == 0 && rec.find("mu") == std::string::npos);
    CHECK(has(line(rec, "value deg"), "kind=BOOL"));
    p.mu = 2.5;
    (void)mojolearn::astro::state_to_kepler(at, speed, p);
    rec = last_call();
    CHECK(has(line(rec, "array mu"), "rank=0") && has(line(rec, "array mu"), "sum=2.5"));
    CHECK(rec.find("value mu") == std::string::npos && has(line(rec, "array v"), "sum=15"));
    (void)mojolearn::astro::state_to_kepler(at, speed, {}, mojolearn::Keywords{{"mu", 3}});
    CHECK(has(line(last_call(), "array mu"), "rank=0") && has(line(last_call(), "array mu"), "sum=3"));
    const std::vector<double> each{7.0, 8.0};
    p.mu = mojolearn::Value::array_item(each);
    (void)mojolearn::astro::state_to_kepler(at, speed, p);
    CHECK(has(line(last_call(), "array mu"), "rank=1 shape=2") && has(line(last_call(), "array mu"), "sum=15"));
}

}  // namespace

int main() {
    mojolearn::set_warning_handler([](const mojolearn::Warning &) {});  // the stub's warnings are read, not printed
    const std::pair<const char *, void (*)()> tests[] = {
        {"arrays_sent", arrays_sent}, {"values_sent", values_sent}, {"results_read", results_read},
        {"an_interpolator_object_makes_its_functions_calls", an_interpolator_object_makes_its_functions_calls},
        {"an_interpolator_object_is_changed_into_another", an_interpolator_object_is_changed_into_another},
        {"a_nonlinear_constraint_is_sent_whole", a_nonlinear_constraint_is_sent_whole},
        {"an_object_is_its_array_and_has_its_operators", an_object_is_its_array_and_has_its_operators},
        {"a_path_object_brings_its_knots_and_its_interpolation", a_path_object_brings_its_knots_and_its_interpolation},
        {"a_number_is_the_array_it_stands_for", a_number_is_the_array_it_stands_for},
        {"errors_read", errors_read}, {"a_refused_set_params_leaves_the_state", a_refused_set_params_leaves_the_state},
        {"a_construction_with_an_array_block_and_x_is_one_call", a_construction_with_an_array_block_and_x_is_one_call},
        {"a_dlpack_tensor_goes_into_a_block_as_itself_and_is_freed_once",
         a_dlpack_tensor_goes_into_a_block_as_itself_and_is_freed_once},
        {"a_matrix_sample_weight_keeps_its_shape", a_matrix_sample_weight_keeps_its_shape},
        {"the_sizing_call_carries_each_arrays_dtype", the_sizing_call_carries_each_arrays_dtype},
        {"keywords_sent", keywords_sent}, {"a_fits_y_vector_against_a_matrix", a_fits_y_vector_against_a_matrix},
        {"a_model_from_bytes_and_from_a_path", a_model_from_bytes_and_from_a_path},
        {"a_method_output_marked_absent_is_left_out", a_method_output_marked_absent_is_left_out},
        {"a_scalar_attribute_that_is_none", a_scalar_attribute_that_is_none},
        {"a_sparse_shape_goes_over_as_given", a_sparse_shape_goes_over_as_given},
        {"keyed_states_by_the_cores_numbers", keyed_states_by_the_cores_numbers},
        {"handles_and_threads", handles_and_threads}, {"the_adapters_own_forms", the_adapters_own_forms},
        {"the_verify_call_and_its_rows", the_verify_call_and_its_rows},
        {"a_frozen_distribution_makes_its_function_forms_call", a_frozen_distribution_makes_its_function_forms_call}};
    for (const auto &t : tests) {
        const int before = failures;
        try {
            t.second();
        } catch (const std::exception &e) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: %s\n", t.first, e.what());
        }
        std::printf("%s %s\n", failures == before ? "PASS" : "FAIL", t.first);
    }
    // THE FORMS THIS TEST CANNOT EXPRESS, counted and named on every run: the header has no public way to name a raw
    // handle (a model owns the state it made or adopted), so "an unknown or freed handle is refused" is not a C++ case
    const char *const omitted[] = {"an unknown or freed handle refused: no public entry names a raw handle"};
    for (const char *o : omitted) std::printf("OMITTED %s\n", o);
    std::printf("cpp stub forms: %d failure(s), %zu omitted\n", failures, sizeof omitted / sizeof omitted[0]);
    return failures == 0 ? 0 : 1;
}
