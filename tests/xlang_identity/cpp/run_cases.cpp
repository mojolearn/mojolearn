// SPDX-License-Identifier: Apache-2.0
// THE C++ RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane xlang-identity; contract:
// verification/records/cross_language_identity/README.md). Every case is made through the generated C++ classes
// (cpp/include/mojolearn/estimators.hpp: mojolearn::Ridge with its Params, fit, predict<T>, coef_<T>, ...); each output
// is the core's, asked in the case's dtype, written row-major to <out_dir>/<case>.<output>.bin; <out_dir>/<case>.status
// is "ok" or the exception's text.
//
//     xlang_cpp <cases_dir> <out_dir>
//
// The cases are tests/xlang_identity/cpp/cases_generated.hpp (tools/ops/gen_xlang_identity.py). Serial by nature:
// eight small fits sharing one library.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <mojolearn/estimators.hpp>

namespace xl {

struct Array {
    std::vector<float> f32;
    std::vector<std::int32_t> i32;
    std::int64_t rows = 0;
    std::int64_t cols = 0;  // 0: a vector
    std::int64_t classes = 0;
};

static std::vector<char> read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("xlang_cpp: cannot open " + path);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// One input of cases.json (the generated XL_ARRAYS): cols 0 for a vector, classes > 0 for class labels (int32).
struct ArraySpec {
    const char *name;
    const char *file;
    const char *dtype;
    std::int64_t rows;
    std::int64_t cols;
    std::int64_t classes;
};

class Inputs {
public:
    template <std::size_t N>
    Inputs(const std::string &dir, const ArraySpec (&specs)[N]) {
        for (const ArraySpec &s : specs) load(dir, s.name, s.file, s.rows, s.cols, s.classes,
                                              std::strcmp(s.dtype, "I32") == 0);
    }

    /// A matrix input as a row-major view (the arrays live as long as this object).
    mojolearn::Input x(const char *name) const {
        const Array &a = get(name);
        return mojolearn::Input(a.f32.data(), a.rows, a.cols);
    }

    /// A y: a regressor's float targets, or a classifier's integer labels (0 .. classes-1: the core encodes them).
    mojolearn::Input y(const char *name) const {
        const Array &a = get(name);
        if (a.classes > 0) return mojolearn::Input(a.i32.data(), {a.rows});
        return mojolearn::Input(a.f32.data(), {a.rows});
    }

private:
    void load(const std::string &dir, const char *name, const char *file, std::int64_t rows, std::int64_t cols,
              std::int64_t classes, bool ints) {
        std::vector<char> bytes = read_file(dir + "/" + file);
        const std::int64_t n = rows * (cols > 0 ? cols : 1);
        if (static_cast<std::int64_t>(bytes.size()) != n * 4)
            throw std::runtime_error(std::string("xlang_cpp: ") + file + " has the wrong size");
        Array a;
        a.rows = rows;
        a.cols = cols;
        a.classes = classes;
        if (ints) {
            a.i32.resize(static_cast<std::size_t>(n));
            std::memcpy(a.i32.data(), bytes.data(), bytes.size());
        } else {
            a.f32.resize(static_cast<std::size_t>(n));
            std::memcpy(a.f32.data(), bytes.data(), bytes.size());
        }
        arrays_[name] = std::move(a);
    }

    const Array &get(const char *name) const {
        auto it = arrays_.find(name);
        if (it == arrays_.end()) throw std::runtime_error(std::string("xlang_cpp: no input ") + name);
        return it->second;
    }

    std::map<std::string, Array> arrays_;
};

/// Writes a core output (a Matrix of the case's element type: the core converted it once) as its row-major bytes.
template <class T>
void put(const std::string &out, const char *id, const char *name, const mojolearn::Matrix<T> &m, const char *dtype) {
    const std::size_t want = (std::strcmp(dtype, "F64") == 0 || std::strcmp(dtype, "I64") == 0) ? 8 : 4;
    if (sizeof(T) != want) throw std::runtime_error(std::string("xlang_cpp: ") + name + " element size");
    const std::string path = out + "/" + id + "." + name + ".bin";
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("xlang_cpp: cannot write " + path);
    f.write(reinterpret_cast<const char *>(m.data()), static_cast<std::streamsize>(m.size() * sizeof(T)));
}

using CaseFn = void (*)(const Inputs &, const std::string &);
struct Case {
    const char *id;
    CaseFn run;
};

}  // namespace xl

#include "cases_generated.hpp"

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: xlang_cpp <cases_dir> <out_dir>\n");
        return 2;
    }
    const std::string out = argv[2];
    int failures = 0;
    try {
        const xl::Inputs inputs(argv[1], XL_ARRAYS);
        for (const xl::Case &c : XL_CASES) {
            std::string status = "ok";
            try {
                c.run(inputs, out);
            } catch (const std::exception &e) {
                status = e.what();
                ++failures;
            }
            std::ofstream(out + "/" + c.id + ".status", std::ios::binary) << status;
            std::printf("xlang_cpp: %s %s\n", c.id, status == "ok" ? "ok" : "FAILED");
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    return failures ? 1 : 0;
}
