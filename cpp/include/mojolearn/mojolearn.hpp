// SPDX-License-Identifier: Apache-2.0
//
// mojolearn/mojolearn.hpp: THE C++ ADAPTER'S RUNTIME (hand-written; lane A-CPP, 2026-12-06).
//
// Header-only, C++17 (it also compiles as C++20 and C++23), the standard library only, over the flat C API of the core
// (capi/mojolearn_core.h, ABI 9) and the library libmojolearn_core. Everything else of the C++ adapter is GENERATED from
// capi/mojolearn_api.json by `python3 tools/ops/gen_adapters.py --lang cpp` (tools/ops/adapter_templates/cpp_template.py):
// estimators.hpp (one class per estimator with its Params struct), functions.hpp and constants.hpp. This file names no
// estimator, parameter, default, choice or attribute storage: the core makes every model BY NAME from named values (its
// defaults, checks, refusal texts and stages), fits and calls it by operation, and reads its attributes by name.
//
// WHAT THIS RUNTIME DOES, AND NOTHING ELSE
//   - It checks the linked library ONCE (its C API version and estimator schema hash) before the first model, function
//     or column query of the process (detail::check_library: a function-local static).
//   - It turns C++ values into the core's named values (Value, Keywords; packed once per call into flat arrays whose
//     strings and number lists are borrowed, never copied).
//   - ARRAYS ARE NEVER COPIED HERE. An Input is the caller's pointer, extents, element type (float, double, int32 or
//     int64) and layout (row- or column-major). The core reads a float32 row-major X as it is and casts any other
//     (float64, int32, int64, or a column-major matrix) ONCE, inside the core, into its own row-major float32
//     (capi/mojolearn_core.h "FLOAT64, INTEGER AND COLUMN-MAJOR X"); y and sample weights the same way. An output is
//     written by the core straight into the Matrix a method returns (one allocation, no zero fill) or into the caller's
//     own Output view, in the element type and layout the caller names. The adapter copies only what the core cannot
//     take as it is: text class labels (std::vector<std::string>) become one int32 code array per call, and the
//     scalars of named values go into the pack's flat arrays.
//   - Each core state is owned by a move-only RAII handle (Model): the destructor calls mojolearn_member_free; a
//     moved-from or reset() model is empty and frees nothing; there are no copies.
//   - A refusal becomes mojolearn::Error (a std::runtime_error): what() is the core's full text, kind() its Python class
//     word ("ValueError", "TypeError", ...), code() the C return (1 the core refused, 2 the library refused the arguments).
//   - The warnings a fit leaves (mojolearn_estimator_notice) are kept on the model (warnings()) and passed to the warning
//     handler (set_warning_handler; by default printed to stderr as Python prints them).
//   - The identity digest (fitted_digest()) and the library's column (column()).
//
// THREADS: what the C library guarantees, and no more. A model may be used from ONE thread at a time (the core's rule
// for a state): every method that touches a model's state is therefore non-const, so a const Model& promises nothing it
// cannot keep; guard a model shared between threads yourself. Independent models may be used on different threads at
// once only for the families whose capability mask carries MOJOLEARN_GIL_FREE; the others are called one operation at a
// time per process (capi/mojolearn_core.h "THREADS"). A refusal's text is kept per calling thread by the library, so an
// Error is always the text of the call that threw it. The warning handler is read atomically.
//
// THE COLUMN (device and numeric mode, ABI 7): a program runs every model on the column of the ONE core library it links
// (libmojolearn_core: the CPU column, identical; libmojolearn_core_<target>_<identical|fast>: a GPU column; chosen when
// the program is built: cpp/CMakeLists.txt MOJOLEARN_LIB_NAME). column() answers which.
#ifndef MOJOLEARN_CPP_MOJOLEARN_HPP
#define MOJOLEARN_CPP_MOJOLEARN_HPP

#if defined(_MSVC_LANG)
#if _MSVC_LANG < 201703L
#error "mojolearn.hpp needs C++17 or later"
#endif
#elif __cplusplus < 201703L
#error "mojolearn.hpp needs C++17 or later"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<version>)
#include <version>
#endif
#endif
#if defined(__cpp_lib_span) && __cpp_lib_span >= 202002L
#include <span>
#define MOJOLEARN_CPP_HAS_SPAN 1
#else
#define MOJOLEARN_CPP_HAS_SPAN 0
#endif

#include "mojolearn_core.h"

static_assert(MOJOLEARN_CORE_ABI_VERSION == 9,
              "mojolearn.hpp was written for the C API version 9 (capi/mojolearn_core.h): update the C++ runtime "
              "(cpp/include/mojolearn/mojolearn.hpp) with the header");

namespace mojolearn {

/// The layout of a matrix's elements: row-major (C order) or column-major (Fortran, R, Julia order).
enum class Layout { row_major, column_major };

/// Python's None as a parameter value: `params.random_state = mojolearn::none;`.
struct none_t {
    explicit constexpr none_t(int) noexcept {}
};
inline constexpr none_t none{0};

/// 'drop' and 'passthrough' in a list of estimators (a pipeline's or a column transformer's steps).
struct Special {
    std::int64_t word;
};
inline constexpr Special drop{MOJOLEARN_HANDLE_DROP};
inline constexpr Special passthrough{MOJOLEARN_HANDLE_PASSTHROUGH};

/// A refusal: what() is the core's full text ("ValueError: n_clusters must be ..."), kind() its Python class word
/// ("ValueError"; empty when the text has none), code() the C return (1: the core refused; 2: the library refused the
/// arguments; 0: this adapter refused before any call).
class Error : public std::runtime_error {
public:
    explicit Error(const std::string &text, std::int64_t code = 0)
        : std::runtime_error(text), kind_(kind_of(text)), code_(code) {}

    const std::string &kind() const noexcept { return kind_; }
    std::int64_t code() const noexcept { return code_; }

private:
    // The text before the first ": " when it is one identifier (the Python class word), else "".
    static std::string kind_of(const std::string &text) {
        const std::size_t end = text.find(": ");
        if (end == std::string::npos || end == 0) return std::string();
        for (std::size_t i = 0; i < end; ++i) {
            const char c = text[i];
            const bool letter = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
            const bool digit = c >= '0' && c <= '9';
            if (!letter && !(digit && i > 0)) return std::string();
        }
        return text.substr(0, end);
    }

    std::string kind_;
    std::int64_t code_;
};

template <class T>
class Matrix;
class Model;
class Keywords;

namespace detail {

// ---- element types (capi/mojolearn_core.h MOJOLEARN_DTYPE_*) ----------------------------------------------------

template <class U>
inline constexpr bool is_char_v = std::is_same_v<U, char> || std::is_same_v<U, signed char> ||
                                  std::is_same_v<U, unsigned char> || std::is_same_v<U, wchar_t> ||
                                  std::is_same_v<U, char16_t> || std::is_same_v<U, char32_t>
#if defined(__cpp_char8_t)
                                  || std::is_same_v<U, char8_t>
#endif
    ;

/// The MOJOLEARN_DTYPE_* of an element type, -1 for one the core does not take as an array element: float, double and
/// the signed integers of 4 and 8 bytes (int32_t / int64_t whatever their spelling: int, long, long long).
template <class T>
constexpr std::int64_t dtype_word() noexcept {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<U, float>) {
        return MOJOLEARN_DTYPE_F32;
    } else if constexpr (std::is_same_v<U, double>) {
        return MOJOLEARN_DTYPE_F64;
    } else if constexpr (std::is_integral_v<U> && std::is_signed_v<U> && !std::is_same_v<U, bool> && !is_char_v<U> &&
                         sizeof(U) == 4) {
        return MOJOLEARN_DTYPE_I32;
    } else if constexpr (std::is_integral_v<U> && std::is_signed_v<U> && !std::is_same_v<U, bool> && !is_char_v<U> &&
                         sizeof(U) == 8) {
        return MOJOLEARN_DTYPE_I64;
    } else {
        return -1;
    }
}

template <class T>
inline constexpr bool is_element_v = dtype_word<T>() >= 0;

template <class T>
using if_element = std::enable_if_t<is_element_v<T>, int>;

/// Bytes per element of a MOJOLEARN_DTYPE_* word (its layout bit ignored); 0 for an unknown word.
inline std::int64_t element_size(std::int64_t dtype) noexcept {
    switch (dtype & (MOJOLEARN_LAYOUT_COLUMN_MAJOR - 1)) {
    case MOJOLEARN_DTYPE_F32:
    case MOJOLEARN_DTYPE_I32:
        return 4;
    case MOJOLEARN_DTYPE_F64:
    case MOJOLEARN_DTYPE_I64:
        return 8;
    case MOJOLEARN_DTYPE_U8:
    case MOJOLEARN_DTYPE_TEXT:
        return 1;
    case MOJOLEARN_DTYPE_F16:
    case MOJOLEARN_DTYPE_BF16:
        return 2;
    default:
        return 0;
    }
}

/// rows * cols, refused in words when an extent is negative or the product overflows (a caller's view, checked
/// before the core sees its pointer).
inline std::int64_t checked_count(std::int64_t rows, std::int64_t cols) {
    if (rows < 0 || cols < 0) {
        throw Error("ValueError: mojolearn: a matrix of " + std::to_string(rows) + " x " + std::to_string(cols) +
                    " elements: an extent is negative");
    }
    if (cols != 0 && rows > std::numeric_limits<std::int64_t>::max() / cols) {
        throw Error("ValueError: mojolearn: a matrix of " + std::to_string(rows) + " x " + std::to_string(cols) +
                    " elements is too large");
    }
    return rows * cols;
}

inline void check_view(const void *data, std::int64_t rows, std::int64_t cols) {
    if (checked_count(rows, cols) > 0 && data == nullptr) {
        throw Error("ValueError: mojolearn: a view of " + std::to_string(rows) + " x " + std::to_string(cols) +
                    " elements has no data");
    }
}

inline void check_size(std::size_t have, std::int64_t rows, std::int64_t cols) {
    if (static_cast<std::uint64_t>(checked_count(rows, cols)) != static_cast<std::uint64_t>(have)) {
        throw Error("ValueError: mojolearn: a buffer of " + std::to_string(have) + " elements viewed as " +
                    std::to_string(rows) + " x " + std::to_string(cols));
    }
}

// ---- refusals (capi/mojolearn_core.h "RETURN AND ERRORS") ---------------------------------------------------------

/// Throws the calling thread's last refusal text as an Error (the core keeps it per thread).
[[noreturn]] inline void raise_core(std::int64_t rc, const char *what) {
    const std::int64_t length = mojolearn_core_last_error(nullptr, 0);
    if (length <= 0) {
        throw Error("RuntimeError: mojolearn core: " + std::string(what) + " failed (code " + std::to_string(rc) +
                        ") with no error text",
                    rc);
    }
    std::string text(static_cast<std::size_t>(length) + 1, '\0');
    (void)mojolearn_core_last_error(&text[0], length + 1);
    text.resize(static_cast<std::size_t>(length));
    throw Error(text, rc);
}

inline void check(std::int64_t rc, const char *what) {
    if (rc != 0) raise_core(rc, what);
}

/// The library check, ONCE per process (a function-local static: thread-safe, and retried at the next call when it
/// threw): the C API version and the estimator schema the library was built from must be this header's.
inline void check_library() {
    static const bool checked = [] {
        const std::int64_t abi = mojolearn_core_abi_version();
        if (abi != MOJOLEARN_CORE_ABI_VERSION) {
            throw Error("ImportError: mojolearn: libmojolearn_core has C API version " + std::to_string(abi) +
                        " but this program was compiled against version " +
                        std::to_string(MOJOLEARN_CORE_ABI_VERSION) +
                        ": rebuild it against the header of the library it loads");
        }
        const std::int64_t hash = mojolearn_core_schema_hash();
        if (hash != static_cast<std::int64_t>(MOJOLEARN_SCHEMA_HASH)) {
            throw Error("ImportError: mojolearn: libmojolearn_core was built from estimator schema " +
                        std::to_string(hash) + " but this program's header from schema " +
                        std::to_string(static_cast<std::int64_t>(MOJOLEARN_SCHEMA_HASH)) +
                        ": rebuild the library and this program from one checkout");
        }
        return true;
    }();
    (void)checked;
}

/// A method's words (the manifest's, generated: capi/mojolearn_core.h mojolearn_estimator_method answers the same;
/// cpp/tests/conformance.cpp checks every one): the operation, the operation a fit also writes for the training rows,
/// the MOJOLEARN_INPUT_* mask, the MOJOLEARN_OUTPUT_* form, the query word (-1 none), the MOJOLEARN_ROLE_*, the output's
/// rank (-1 the estimator itself, 0 a number, 1 a vector, 2 a matrix) and, for a fit output, its width rule.
struct Method {
    std::int64_t op;
    std::int64_t fit_output;
    std::int64_t inputs;
    std::int64_t output;
    std::int64_t query;
    std::int64_t role;
    std::int64_t rank;
    std::int64_t width;
};

/// The width rule of a fit's training-rows output (the manifest's shape "[n]", "[n,d]", "[n,t]").
inline constexpr std::int64_t width_none = 0;
inline constexpr std::int64_t width_one = 1;
inline constexpr std::int64_t width_x = -1;
inline constexpr std::int64_t width_y = -2;

class Pack;

} // namespace detail

// ---- arrays: views in, matrices out ---------------------------------------------------------------------------------

/// A non-owning view of rows x cols elements (float, double, int32 or int64; `const T` for a read-only view) in either
/// layout. Made from a raw pointer and its shape, a std::vector, a std::array, a std::span (C++20) or a Matrix; a vector,
/// array or span alone is one column (n x 1); with (rows, cols) its size must be rows * cols.
template <class T>
class MatrixView {
    static_assert(detail::is_element_v<T>, "a MatrixView holds float, double, int32 or int64 elements");
    template <class U>
    using compatible = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>, int>;

public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;

    MatrixView() noexcept = default;

    MatrixView(T *data, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(data), rows_(rows), cols_(cols), layout_(layout) {
        detail::check_view(data, rows, cols);
    }

    template <class U, class A, compatible<U> = 0>
    MatrixView(std::vector<U, A> &v) noexcept : data_(v.data()), rows_(static_cast<std::int64_t>(v.size())), cols_(1) {}

    template <class U, class A, compatible<const U> = 0>
    MatrixView(const std::vector<U, A> &v) noexcept
        : data_(v.data()), rows_(static_cast<std::int64_t>(v.size())), cols_(1) {}

    template <class U, class A, compatible<U> = 0>
    MatrixView(std::vector<U, A> &v, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(v.data()), rows_(rows), cols_(cols), layout_(layout) {
        detail::check_size(v.size(), rows, cols);
    }

    template <class U, class A, compatible<const U> = 0>
    MatrixView(const std::vector<U, A> &v, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(v.data()), rows_(rows), cols_(cols), layout_(layout) {
        detail::check_size(v.size(), rows, cols);
    }

    template <class U, std::size_t N, compatible<U> = 0>
    MatrixView(std::array<U, N> &a) noexcept : data_(a.data()), rows_(static_cast<std::int64_t>(N)), cols_(1) {}

    template <class U, std::size_t N, compatible<const U> = 0>
    MatrixView(const std::array<U, N> &a) noexcept : data_(a.data()), rows_(static_cast<std::int64_t>(N)), cols_(1) {}

    template <class U, std::size_t N, compatible<U> = 0>
    MatrixView(std::array<U, N> &a, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(a.data()), rows_(rows), cols_(cols), layout_(layout) {
        detail::check_size(N, rows, cols);
    }

    template <class U, std::size_t N, compatible<const U> = 0>
    MatrixView(const std::array<U, N> &a, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(a.data()), rows_(rows), cols_(cols), layout_(layout) {
        detail::check_size(N, rows, cols);
    }

#if MOJOLEARN_CPP_HAS_SPAN
    template <class U, std::size_t E, compatible<U> = 0>
    MatrixView(std::span<U, E> s) noexcept : data_(s.data()), rows_(static_cast<std::int64_t>(s.size())), cols_(1) {}

    template <class U, std::size_t E, compatible<U> = 0>
    MatrixView(std::span<U, E> s, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(s.data()), rows_(rows), cols_(cols), layout_(layout) {
        detail::check_size(s.size(), rows, cols);
    }
#endif

    template <class U, compatible<U> = 0>
    MatrixView(Matrix<U> &m) noexcept : data_(m.data()), rows_(m.rows()), cols_(m.cols()) {}

    template <class U, compatible<const U> = 0>
    MatrixView(const Matrix<U> &m) noexcept : data_(m.data()), rows_(m.rows()), cols_(m.cols()) {}

    T *data() const noexcept { return data_; }
    std::int64_t rows() const noexcept { return rows_; }
    std::int64_t cols() const noexcept { return cols_; }
    std::int64_t size() const noexcept { return rows_ * cols_; }
    Layout layout() const noexcept { return layout_; }

    /// Element (i, j) in the view's layout (no bounds check).
    T &operator()(std::int64_t i, std::int64_t j) const noexcept {
        return data_[layout_ == Layout::row_major ? i * cols_ + j : i + j * rows_];
    }

private:
    T *data_ = nullptr;
    std::int64_t rows_ = 0;
    std::int64_t cols_ = 0;
    Layout layout_ = Layout::row_major;
};

/// An owning rows x cols row-major matrix: ONE allocation, not zero-filled (the core writes every element). What a
/// method returns; copying it copies the elements, moving it moves the allocation.
template <class T>
class Matrix {
    static_assert(detail::is_element_v<T> && !std::is_const_v<T>,
                  "a Matrix holds float, double, int32 or int64 elements");

public:
    using value_type = T;

    Matrix() noexcept = default;

    Matrix(std::int64_t rows, std::int64_t cols) : rows_(rows), cols_(cols), data_(allocate(rows, cols)) {}

    Matrix(const Matrix &other) : rows_(other.rows_), cols_(other.cols_), data_(allocate(other.rows_, other.cols_)) {
        if (other.size() > 0) std::copy(other.data_.get(), other.data_.get() + other.size(), data_.get());
    }

    Matrix &operator=(const Matrix &other) {
        if (this != &other) {
            Matrix copy(other);
            *this = std::move(copy);
        }
        return *this;
    }

    Matrix(Matrix &&other) noexcept
        : rows_(std::exchange(other.rows_, 0)), cols_(std::exchange(other.cols_, 0)), data_(std::move(other.data_)) {}

    Matrix &operator=(Matrix &&other) noexcept {
        rows_ = std::exchange(other.rows_, 0);
        cols_ = std::exchange(other.cols_, 0);
        data_ = std::move(other.data_);
        return *this;
    }

    ~Matrix() = default;

    std::int64_t rows() const noexcept { return rows_; }
    std::int64_t cols() const noexcept { return cols_; }
    std::int64_t size() const noexcept { return rows_ * cols_; }
    bool empty() const noexcept { return size() == 0; }
    T *data() noexcept { return data_.get(); }
    const T *data() const noexcept { return data_.get(); }
    T *begin() noexcept { return data_.get(); }
    T *end() noexcept { return data_.get() + size(); }
    const T *begin() const noexcept { return data_.get(); }
    const T *end() const noexcept { return data_.get() + size(); }

    /// Element (i, j) (no bounds check); [k] the k-th element in row-major order.
    T &operator()(std::int64_t i, std::int64_t j) noexcept { return data_[static_cast<std::size_t>(i * cols_ + j)]; }
    const T &operator()(std::int64_t i, std::int64_t j) const noexcept {
        return data_[static_cast<std::size_t>(i * cols_ + j)];
    }
    T &operator[](std::int64_t k) noexcept { return data_[static_cast<std::size_t>(k)]; }
    const T &operator[](std::int64_t k) const noexcept { return data_[static_cast<std::size_t>(k)]; }

    MatrixView<T> view() noexcept { return MatrixView<T>(*this); }
    MatrixView<const T> view() const noexcept { return MatrixView<const T>(*this); }

private:
    static std::unique_ptr<T[]> allocate(std::int64_t rows, std::int64_t cols) {
        const std::int64_t n = detail::checked_count(rows, cols);
        if (n == 0) return std::unique_ptr<T[]>();
        if (static_cast<std::uint64_t>(n) > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(T))) {
            throw Error("MemoryError: mojolearn: a matrix of " + std::to_string(rows) + " x " + std::to_string(cols) +
                        " elements does not fit in memory");
        }
        return std::unique_ptr<T[]>(new T[static_cast<std::size_t>(n)]);  // default-initialized: not zero-filled
    }

    std::int64_t rows_ = 0;
    std::int64_t cols_ = 0;
    std::unique_ptr<T[]> data_;
};

/// A read-only array handed to the core BY VIEW (never copied here): its pointer, its element type, its extents (rank 0
/// to 8; X, y and weights are rank 1 or 2) and its layout. Converts implicitly from a MatrixView, a Matrix, a std::vector
/// (rank 1), a std::array (rank 1) and a std::span (rank 1, C++20); a raw pointer takes its shape. A default Input is an
/// absent one (an optional y or sample_weight not given).
class Input {
public:
    Input() noexcept = default;

    template <class T, detail::if_element<T> = 0>
    Input(const T *data, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(data), dtype_(detail::dtype_word<T>()), rank_(2), layout_(layout) {
        detail::check_view(data, rows, cols);
        shape_[0] = rows;
        shape_[1] = cols;
    }

    /// An array of any rank (0 .. MOJOLEARN_FUNCTION_RANK_MAX), row-major (column-major is a rank-2 layout only).
    template <class T, detail::if_element<T> = 0>
    Input(const T *data, std::initializer_list<std::int64_t> shape, Layout layout = Layout::row_major)
        : data_(data), dtype_(detail::dtype_word<T>()), rank_(static_cast<std::int64_t>(shape.size())), layout_(layout) {
        if (shape.size() > static_cast<std::size_t>(MOJOLEARN_FUNCTION_RANK_MAX)) {
            throw Error("ValueError: mojolearn: an array has at most " + std::to_string(MOJOLEARN_FUNCTION_RANK_MAX) +
                        " axes, not " + std::to_string(shape.size()));
        }
        std::int64_t count = 1;
        std::size_t k = 0;
        for (std::int64_t extent : shape) {
            count = detail::checked_count(count, extent);
            shape_[k++] = extent;
        }
        if (count > 0 && data == nullptr) throw Error("ValueError: mojolearn: an array of " + std::to_string(count) +
                                                      " elements has no data");
    }

    template <class T>
    Input(MatrixView<T> v) noexcept
        : data_(v.data()), dtype_(detail::dtype_word<T>()), rank_(2), layout_(v.layout()) {
        shape_[0] = v.rows();
        shape_[1] = v.cols();
    }

    template <class T>
    Input(const Matrix<T> &m) noexcept : data_(m.data()), dtype_(detail::dtype_word<T>()), rank_(2) {
        shape_[0] = m.rows();
        shape_[1] = m.cols();
    }

    template <class T, class A, detail::if_element<T> = 0>
    Input(const std::vector<T, A> &v) noexcept : data_(v.data()), dtype_(detail::dtype_word<T>()), rank_(1) {
        shape_[0] = static_cast<std::int64_t>(v.size());
    }

    template <class T, std::size_t N, detail::if_element<T> = 0>
    Input(const std::array<T, N> &a) noexcept : data_(a.data()), dtype_(detail::dtype_word<T>()), rank_(1) {
        shape_[0] = static_cast<std::int64_t>(N);
    }

#if MOJOLEARN_CPP_HAS_SPAN
    template <class T, std::size_t E, detail::if_element<T> = 0>
    Input(std::span<T, E> s) noexcept : data_(s.data()), dtype_(detail::dtype_word<T>()), rank_(1) {
        shape_[0] = static_cast<std::int64_t>(s.size());
    }
#endif

    bool present() const noexcept { return rank_ >= 0; }
    const void *data() const noexcept { return data_; }
    std::int64_t rank() const noexcept { return rank_ < 0 ? 0 : rank_; }
    const std::int64_t *shape() const noexcept { return shape_.data(); }
    std::int64_t extent(std::size_t axis) const noexcept { return axis < shape_.size() ? shape_[axis] : 0; }

    /// The core's dtype word: the element type, or-ed with MOJOLEARN_LAYOUT_COLUMN_MAJOR for a column-major matrix.
    std::int64_t dtype() const noexcept {
        return dtype_ | (rank_ == 2 && layout_ == Layout::column_major ? MOJOLEARN_LAYOUT_COLUMN_MAJOR : 0);
    }

    /// As a matrix: a vector is n x 1, a number 1 x 1, an array of rank above 2 its first extent x the rest; absent 0 x 0.
    std::int64_t rows() const noexcept {
        if (rank_ < 0) return 0;
        return rank_ == 0 ? 1 : shape_[0];
    }
    std::int64_t cols() const noexcept {
        if (rank_ < 0) return 0;
        std::int64_t c = 1;
        for (std::int64_t k = 1; k < rank_; ++k) c *= shape_[static_cast<std::size_t>(k)];
        return c;
    }
    std::int64_t size() const noexcept { return rows() * cols(); }

private:
    const void *data_ = nullptr;
    std::int64_t dtype_ = MOJOLEARN_DTYPE_F32;
    std::int64_t rank_ = -1;
    Layout layout_ = Layout::row_major;
    std::array<std::int64_t, MOJOLEARN_FUNCTION_RANK_MAX> shape_{};
};

/// A caller's writable matrix for an output: the core writes it in place, in its element type and layout (float32 /
/// int32 row-major as the member writes it; float64 / int64 in either layout, converted once by the core).
class Output {
public:
    template <class T, detail::if_element<T> = 0>
    Output(T *data, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : Output(MatrixView<T>(data, rows, cols, layout)) {}

    template <class T, std::enable_if_t<!std::is_const_v<T>, int> = 0>
    Output(MatrixView<T> v) noexcept
        : data_(v.data()), rows_(v.rows()), cols_(v.cols()),
          dtype_(detail::dtype_word<T>() | (v.layout() == Layout::column_major ? MOJOLEARN_LAYOUT_COLUMN_MAJOR : 0)) {}

    template <class T>
    Output(Matrix<T> &m) noexcept : Output(MatrixView<T>(m)) {}

    template <class T, class A, detail::if_element<T> = 0>
    Output(std::vector<T, A> &v) noexcept : Output(MatrixView<T>(v)) {}

    template <class T, std::size_t N, detail::if_element<T> = 0>
    Output(std::array<T, N> &a) noexcept : Output(MatrixView<T>(a)) {}

#if MOJOLEARN_CPP_HAS_SPAN
    template <class T, std::size_t E, std::enable_if_t<detail::is_element_v<T> && !std::is_const_v<T>, int> = 0>
    Output(std::span<T, E> s) noexcept : Output(MatrixView<T>(s)) {}
#endif

    void *data() const noexcept { return data_; }
    std::int64_t rows() const noexcept { return rows_; }
    std::int64_t cols() const noexcept { return cols_; }
    std::int64_t dtype() const noexcept { return dtype_; }

private:
    void *data_ = nullptr;
    std::int64_t rows_ = 0;
    std::int64_t cols_ = 0;
    std::int64_t dtype_ = MOJOLEARN_DTYPE_F32;
};

// ---- values: C++ values as the core's named values (capi/mojolearn_core.h MOJOLEARN_VALUE_*) --------------------------

/// One estimator of a list of estimators: a model (its state handle), optionally named, or drop / passthrough.
struct Nested {
    Nested(const Model &model);
    Nested(std::string name, const Model &model);
    Nested(Special word) noexcept : handle(word.word) {}
    Nested(std::string name, Special word) : name(std::move(name)), handle(word.word) {}

    std::string name;
    std::int64_t handle = 0;
};

/// One parameter value, as Python has it: None, a bool, an int (exact int64), a float, a str, a tuple or list of numbers,
/// an array (a float64 matrix or vector), a dict of numbers, an estimator (a model's state handle) or a list of
/// estimators. The C++ type of the value decides its kind (3 is an int, 3.0 a float, as in Python); the core checks it
/// against the parameter and refuses with Python's words. Never a silent conversion here.
class Value {
public:
    /// None.
    Value() noexcept = default;
    Value(none_t) noexcept {}

    Value(bool b) noexcept : kind_(MOJOLEARN_VALUE_BOOL), number_(b ? 1.0 : 0.0), integer_(b ? 1 : 0) {}

    template <class I, std::enable_if_t<std::is_integral_v<I> && !std::is_same_v<I, bool> && !detail::is_char_v<I>,
                                        int> = 0>
    Value(I i) : kind_(MOJOLEARN_VALUE_INT) {
        if constexpr (std::is_unsigned_v<I> && sizeof(I) >= sizeof(std::int64_t)) {
            if (i > static_cast<I>(std::numeric_limits<std::int64_t>::max())) {
                throw Error("OverflowError: mojolearn: the integer " + std::to_string(i) +
                            " does not fit an int64 parameter value");
            }
        }
        integer_ = static_cast<std::int64_t>(i);
        number_ = static_cast<double>(i);
    }

    template <class F, std::enable_if_t<std::is_floating_point_v<F>, int> = 0>
    Value(F f) noexcept : kind_(MOJOLEARN_VALUE_FLOAT), number_(static_cast<double>(f)) {}

    /// A one-character value is a str in Python: give "a", not 'a'.
    Value(char) = delete;

    Value(const char *text) : kind_(MOJOLEARN_VALUE_TEXT), has_text_(true) {
        if (text == nullptr) throw Error("TypeError: mojolearn: a text parameter value is a null pointer");
        text_ = text;
    }
    Value(std::string text) noexcept : kind_(MOJOLEARN_VALUE_TEXT), text_(std::move(text)), has_text_(true) {}
    Value(std::string_view text) : kind_(MOJOLEARN_VALUE_TEXT), text_(text), has_text_(true) {}

    /// A nested estimator: the model's state handle. The core CLONES its settings when the outer model is made (as
    /// scikit-learn clones at fit), so the model may go away after; a model moved from or reset is refused by the core.
    Value(const Model &model);

    /// A tuple or list of numbers (Python's (0, 1), MinMaxScaler's feature_range).
    static Value numbers(std::vector<double> values) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_NUMBERS;
        v.integer_ = static_cast<std::int64_t>(values.size());
        v.numbers_ = std::move(values);
        return v;
    }

    /// An array: `row_major` holds its elements row by row; `cols` its columns (0: a vector).
    static Value array(std::vector<double> row_major, std::int64_t cols) {
        if (cols < 0 || (cols > 0 && static_cast<std::int64_t>(row_major.size()) % cols != 0)) {
            throw Error("ValueError: mojolearn: an array value of " + std::to_string(row_major.size()) +
                        " elements does not have " + std::to_string(cols) + " columns");
        }
        Value v;
        v.kind_ = MOJOLEARN_VALUE_ARRAY;
        v.integer_ = static_cast<std::int64_t>(row_major.size());
        v.number_ = static_cast<double>(cols);
        v.numbers_ = std::move(row_major);
        return v;
    }

    static Value array(const Matrix<double> &m) { return array(std::vector<double>(m.begin(), m.end()), m.cols()); }

    /// A dict of text keys and numbers ({"a": 1.0}).
    static Value dict(const std::vector<std::pair<std::string, double>> &entries) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_DICT;
        v.has_text_ = true;
        v.integer_ = static_cast<std::int64_t>(entries.size());
        v.numbers_.reserve(entries.size());
        for (std::size_t k = 0; k < entries.size(); ++k) {
            if (entries[k].first.find('\x1f') != std::string::npos) {
                throw Error("ValueError: mojolearn: a dict key holds the unit separator (\\x1f)");
            }
            if (k > 0) v.text_ += '\x1f';
            v.text_ += entries[k].first;
            v.numbers_.push_back(entries[k].second);
        }
        return v;
    }

    /// A dict of numeric keys and numbers ({0: 1.0, 1: 2.0}: a class_weight).
    static Value dict(const std::vector<std::pair<double, double>> &entries) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_DICT;
        v.integer_ = static_cast<std::int64_t>(entries.size());
        v.numbers_.resize(2 * entries.size());
        for (std::size_t k = 0; k < entries.size(); ++k) {
            v.numbers_[k] = entries[k].first;
            v.numbers_[entries.size() + k] = entries[k].second;
        }
        return v;
    }

    /// A list of estimators: every item named (a list of (name, estimator) pairs) or none.
    static Value estimators(const std::vector<Nested> &items) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_ESTIMATOR_LIST;
        v.integer_ = static_cast<std::int64_t>(items.size());
        std::size_t named = 0;
        for (const Nested &item : items) named += item.name.empty() ? 0 : 1;
        if (named != 0 && named != items.size()) {
            throw Error("ValueError: mojolearn: a list of estimators names every item or none");
        }
        v.has_text_ = named != 0;
        v.handles_.reserve(items.size());
        for (std::size_t k = 0; k < items.size(); ++k) {
            v.handles_.push_back(items[k].handle);
            if (v.has_text_) {
                if (k > 0) v.text_ += '\x1f';
                v.text_ += items[k].name;
            }
        }
        return v;
    }

    /// MOJOLEARN_VALUE_*.
    std::int64_t kind() const noexcept { return kind_; }
    /// An INT's value, a BOOL's 0 / 1, an ESTIMATOR's handle, the element / entry / item count of the others.
    std::int64_t integer() const noexcept { return integer_; }
    double number() const noexcept { return number_; }
    const std::string &text() const noexcept { return text_; }
    const std::vector<double> &elements() const noexcept { return numbers_; }
    const std::vector<std::int64_t> &handles() const noexcept { return handles_; }

private:
    friend class detail::Pack;

    std::int64_t kind_ = MOJOLEARN_VALUE_NONE;
    double number_ = 0.0;
    std::int64_t integer_ = 0;
    std::string text_;
    bool has_text_ = false;
    std::vector<double> numbers_;
    std::vector<std::int64_t> handles_;
};

/// Keyword arguments by name, for a method (a fit's feature_importances, a transform's copy) or for an estimator made
/// by name: `{{"copy", false}}`. An unknown name is refused by the core in Python's words.
class Keywords {
public:
    Keywords() = default;
    Keywords(std::initializer_list<std::pair<std::string, Value>> items) : items_(items) {}

    Keywords &set(std::string key, Value value) {
        items_.emplace_back(std::move(key), std::move(value));
        return *this;
    }

    bool empty() const noexcept { return items_.empty(); }
    std::size_t size() const noexcept { return items_.size(); }
    const std::vector<std::pair<std::string, Value>> &items() const noexcept { return items_; }

private:
    std::vector<std::pair<std::string, Value>> items_;
};

/// A search's param_grid (or param_distributions): a list of dicts, each a list of (parameter, candidate values).
using GridDict = std::vector<std::pair<std::string, std::vector<Value>>>;
using Grid = std::vector<GridDict>;

namespace detail {

/// The named values of one call as the C API takes them (keys, kinds, numbers, integers, texts, tuples, handles): one
/// entry per value, with every string and number list BORROWED from the Values (which outlive the call).
class Pack {
public:
    void reserve(std::size_t n) {
        keys_.reserve(n);
        kinds_.reserve(n);
        numbers_.reserve(n);
        integers_.reserve(n);
        texts_.reserve(n);
        tuples_.reserve(n);
        handles_.reserve(n);
    }

    void add(const char *key, const Value &v) {
        keys_.push_back(key);
        kinds_.push_back(v.kind_);
        numbers_.push_back(v.number_);
        integers_.push_back(v.integer_);
        texts_.push_back(v.has_text_ ? v.text_.c_str() : nullptr);
        tuples_.push_back(v.numbers_.empty() ? nullptr : v.numbers_.data());
        handles_.push_back(v.kind_ == MOJOLEARN_VALUE_ESTIMATOR_LIST && !v.handles_.empty() ? v.handles_.data()
                                                                                             : nullptr);
    }

    void add_all(const Keywords &keywords) {
        reserve(keys_.size() + keywords.size());
        for (const auto &item : keywords.items()) add(item.first.c_str(), item.second);
    }

    std::int64_t size() const noexcept { return static_cast<std::int64_t>(keys_.size()); }
    const char *const *keys() const noexcept { return keys_.empty() ? nullptr : keys_.data(); }
    const std::int64_t *kinds() const noexcept { return kinds_.empty() ? nullptr : kinds_.data(); }
    const double *numbers() const noexcept { return numbers_.empty() ? nullptr : numbers_.data(); }
    const std::int64_t *integers() const noexcept { return integers_.empty() ? nullptr : integers_.data(); }
    const char *const *texts() const noexcept { return texts_.empty() ? nullptr : texts_.data(); }
    const double *const *tuples() const noexcept { return tuples_.empty() ? nullptr : tuples_.data(); }
    const std::int64_t *const *handles() const noexcept { return handles_.empty() ? nullptr : handles_.data(); }

private:
    std::vector<const char *> keys_;
    std::vector<std::int64_t> kinds_;
    std::vector<double> numbers_;
    std::vector<std::int64_t> integers_;
    std::vector<const char *> texts_;
    std::vector<const double *> tuples_;
    std::vector<const std::int64_t *> handles_;
};

inline Pack pack(const Keywords &keywords) {
    Pack p;
    p.add_all(keywords);
    return p;
}

// ---- text class labels (a language's own labels: the core takes numeric labels or int32 codes) ---------------------

/// The sorted distinct labels of `y` (byte order, which is Unicode code point order for UTF-8: Python's sorted()) into
/// `classes`, and each row's int32 code. One sort per fit, one binary search per row: paid only by a caller fitting
/// text labels.
inline std::vector<std::int32_t> encode_text(const std::vector<std::string> &y, std::vector<std::string> &classes) {
    classes = y;
    std::sort(classes.begin(), classes.end());
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    if (classes.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw Error("ValueError: mojolearn: more classes than an int32 code holds");
    }
    std::vector<std::int32_t> codes(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
        codes[i] = static_cast<std::int32_t>(std::lower_bound(classes.begin(), classes.end(), y[i]) - classes.begin());
    }
    return codes;
}

/// The codes of `y` under the classes a fit saw; a label the fit did not see is refused.
inline std::vector<std::int32_t> codes_of(const std::vector<std::string> &y, const std::vector<std::string> &classes) {
    std::vector<std::int32_t> codes(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
        const auto at = std::lower_bound(classes.begin(), classes.end(), y[i]);
        if (at == classes.end() || *at != y[i]) {
            throw Error("ValueError: mojolearn: y holds the label '" + y[i] + "', which the fit did not see");
        }
        codes[i] = static_cast<std::int32_t>(at - classes.begin());
    }
    return codes;
}

/// The method `method` of `estimator` as the core describes it (the generic Estimator's path: one lookup per call).
inline Method method_of(const char *estimator, const char *method) {
    std::int64_t op = 0, fit_output = 0, inputs = 0, output = 0, dtype = 0, role = 0, query = -1, rank = 0;
    check(mojolearn_estimator_method(estimator, method, 0, nullptr, 0, nullptr, &op, &fit_output, &inputs, &output,
                                     &dtype, &role, &query),
          "estimator_method");
    check(mojolearn_estimator_method_output(estimator, method, 0, nullptr, 0, nullptr, nullptr, &rank),
          "estimator_method_output");
    return Method{op, fit_output, inputs, output, query, role, rank, width_none};
}

/// The query field of a call's flags (capi/mojolearn_core.h mojolearn_member_call: the query + 1, 0 none).
constexpr std::int64_t query_flags(const Method &m) noexcept { return m.query >= 0 ? m.query + 1 : 0; }

} // namespace detail

// ---- warnings -------------------------------------------------------------------------------------------------------

/// A warning a fit left, as Python raises it: its category (MOJOLEARN_NOTICE_CATEGORY_*) and its text.
struct Warning {
    std::int64_t category = 0;
    std::string text;

    /// "UserWarning", "RuntimeWarning" or "UndefinedMetricWarning" (Python's class), else "Warning".
    const char *category_name() const noexcept {
        switch (category) {
        case MOJOLEARN_NOTICE_CATEGORY_USER:
            return "UserWarning";
        case MOJOLEARN_NOTICE_CATEGORY_RUNTIME:
            return "RuntimeWarning";
        case MOJOLEARN_NOTICE_CATEGORY_UNDEFINED_METRIC:
            return "UndefinedMetricWarning";
        default:
            return "Warning";
        }
    }
};

/// Called once per warning, right after the fit that left it; nullptr: none is reported (warnings() still has them).
using WarningHandler = void (*)(const Warning &);

namespace detail {

inline void print_warning(const Warning &w) { std::fprintf(stderr, "%s: %s\n", w.category_name(), w.text.c_str()); }

inline std::atomic<WarningHandler> &warning_handler() {
    static std::atomic<WarningHandler> handler{&print_warning};
    return handler;
}

} // namespace detail

/// Sets the process's warning handler (by default each warning is printed to stderr as Python prints it); returns the
/// previous one.
inline WarningHandler set_warning_handler(WarningHandler handler) noexcept {
    return detail::warning_handler().exchange(handler);
}

// ---- the model: one core state, owned ---------------------------------------------------------------------------------

/// One estimator's core state, owned (move-only RAII): the destructor frees it (mojolearn_member_free); a moved-from or
/// reset() model is empty, frees nothing and refuses every call. The generated estimator classes (estimators.hpp)
/// derive from it; Estimator makes any estimator by its name.
class Model {
public:
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    Model(Model &&other) noexcept { steal(other); }

    Model &operator=(Model &&other) noexcept {
        if (this != &other) {
            reset();
            steal(other);
        }
        return *this;
    }

    virtual ~Model() { reset(); }

    /// True while the model owns a core state.
    bool valid() const noexcept { return state_ != 0; }
    explicit operator bool() const noexcept { return valid(); }

    /// The core's state handle (0: empty) and member family; the estimator's Python class name.
    std::int64_t handle() const noexcept { return state_; }
    std::int64_t family() const noexcept { return family_; }
    const char *estimator() const noexcept { return estimator_; }

    /// Frees the core state now (safe to call again: an empty model frees nothing).
    void reset() noexcept {
        if (state_ != 0) (void)mojolearn_member_free(family_, state_);
        state_ = 0;
        text_classes_.clear();
    }

    /// The identity digest of the fitted model: 64 lowercase hex digits, the same string as Python's `digest_` for the
    /// same fit. In `identical` mode the same fit gives the same digest on the CPU and on every GPU.
    std::string fitted_digest() {
        require();
        char text[80];
        std::int64_t length = 0;
        detail::check(mojolearn_member_digest(family_, state_, text, static_cast<std::int64_t>(sizeof text), &length),
                      "member_digest");
        return std::string(text, static_cast<std::size_t>(length));
    }

    /// The warnings the last fit left, in the order Python raises them.
    const std::vector<Warning> &warnings() const noexcept { return warnings_; }

    /// The classes of a fit on text labels, sorted (the class codes index them); empty after a fit on numbers.
    const std::vector<std::string> &classes_text() const noexcept { return text_classes_; }

    /// A fitted attribute by its Python name ("coef_", "cluster_centers_", ...) as a rows x cols Matrix of T (a number
    /// is 1 x 1, a vector 1 x n), converted once by the core; the core refuses an unknown name in Python's words.
    template <class T = double>
    Matrix<T> attribute(const char *name) {
        static_assert(detail::is_element_v<T> && !std::is_const_v<T>, "an attribute is read as float, double, int32 or int64");
        require();
        std::int64_t rows = 0, cols = 0, dtype = 0;
        detail::check(mojolearn_estimator_attribute(estimator_, state_, name, nullptr, 0, -1, &rows, &cols, &dtype),
                      "attribute");
        Matrix<T> result(rows, cols);
        if (result.size() > 0) {
            detail::check(mojolearn_estimator_attribute(estimator_, state_, name, result.data(),
                                                        result.size() * static_cast<std::int64_t>(sizeof(T)),
                                                        detail::dtype_word<T>(), &rows, &cols, &dtype),
                          "attribute");
        }
        return result;
    }

    /// A one-number attribute as a double.
    double scalar_attribute(const char *name) { return one(attribute<double>(name), name); }

    /// A one-number integer attribute (n_features_in_) as an int64.
    std::int64_t integer_attribute(const char *name) { return one(attribute<std::int64_t>(name), name); }

    /// A text attribute: its UTF-8 values (each NUL-ended in the core's answer).
    std::vector<std::string> texts_attribute(const char *name) {
        require();
        std::int64_t rows = 0, cols = 0, dtype = 0;
        detail::check(mojolearn_estimator_attribute(estimator_, state_, name, nullptr, 0, -1, &rows, &cols, &dtype),
                      "attribute");
        const std::int64_t bytes = detail::checked_count(rows, cols) * detail::element_size(dtype);
        std::string raw(static_cast<std::size_t>(bytes), '\0');
        if (bytes > 0) {
            detail::check(mojolearn_estimator_attribute(estimator_, state_, name, &raw[0], bytes, -1, &rows, &cols,
                                                        &dtype),
                          "attribute");
        }
        return split_texts(raw);
    }

    std::string text_attribute(const char *name) {
        std::vector<std::string> texts = texts_attribute(name);
        if (texts.size() != 1) {
            throw Error("ValueError: mojolearn: " + std::string(name) + " holds " + std::to_string(texts.size()) +
                        " texts, not one");
        }
        return std::move(texts[0]);
    }

    /// A list attribute (MLPClassifier's coefs_): one float64 Matrix per item.
    std::vector<Matrix<double>> list_attribute(const char *name) {
        require();
        std::int64_t items = 0;
        detail::check(mojolearn_estimator_attribute_items(estimator_, state_, name, &items), "attribute_items");
        if (items < 0) throw Error("TypeError: mojolearn: " + std::string(name) + " is not a list attribute");
        std::vector<Matrix<double>> result;
        result.reserve(static_cast<std::size_t>(items));
        for (std::int64_t k = 0; k < items; ++k) {
            std::int64_t rows = 0, cols = 0, dtype = 0;
            detail::check(mojolearn_estimator_attribute_item(estimator_, state_, name, k, nullptr, 0, -1, &rows, &cols,
                                                             &dtype),
                          "attribute_item");
            Matrix<double> item(rows, cols);
            if (item.size() > 0) {
                detail::check(mojolearn_estimator_attribute_item(estimator_, state_, name, k, item.data(),
                                                                 item.size() * 8, MOJOLEARN_DTYPE_F64, &rows, &cols,
                                                                 &dtype),
                              "attribute_item");
            }
            result.push_back(std::move(item));
        }
        return result;
    }

protected:
    Model() noexcept = default;

    /// A new state of `estimator` (its Python class name; a string that outlives the model) from named values.
    Model(const char *estimator, const detail::Pack &values) { create(estimator, values); }

    void create(const char *estimator, const detail::Pack &values) {
        detail::check_library();
        estimator_ = estimator;
        detail::check(mojolearn_estimator_new_with_handles(estimator, values.size(), values.keys(), values.kinds(),
                                                           values.numbers(), values.integers(), values.texts(),
                                                           values.tuples(), values.handles(), &family_, &state_),
                      "estimator_new");
    }

    /// Points the model at its estimator name again (a derived class that owns the name string, after a move).
    void rebind(const char *estimator) noexcept { estimator_ = estimator; }

    /// A search's param_grid, entry by entry (mojolearn_estimator_grid), on the new state before any fit.
    void apply_grid(const Grid &grid) {
        for (std::size_t d = 0; d < grid.size(); ++d) {
            for (const auto &entry : grid[d]) {
                detail::Pack candidates;
                candidates.reserve(entry.second.size());
                for (const Value &v : entry.second) candidates.add(entry.first.c_str(), v);
                detail::check(mojolearn_estimator_grid(state_, static_cast<std::int64_t>(d), entry.first.c_str(),
                                                       candidates.size(), candidates.kinds(), candidates.numbers(),
                                                       candidates.integers(), candidates.texts(), candidates.tuples(),
                                                       candidates.handles()),
                              "estimator_grid");
            }
        }
    }

    // ---- the calls the generated classes make (one C call each; nothing per row) ----

    /// FIT (flags 0) or PARTIAL_FIT (flags MOJOLEARN_OP_PARTIAL_FIT) on the state. A classifier's y (the method's
    /// MOJOLEARN_INPUT_Y_CODES) is the caller's numeric labels, encoded by the core (MOJOLEARN_CLASSES_LABELS).
    void fit_with(const detail::Method &m, const Input &X, const Input &y, const Input &w, const Keywords &keywords,
                  std::int64_t flags = 0) {
        fit_raw(m, X, y, w, labels_word(m, y, flags), keywords, flags, nullptr);
        text_classes_.clear();
    }

    /// FIT on text labels: their sorted classes are kept here, the core gets int32 codes and their count.
    void fit_text(const detail::Method &m, const Input &X, const std::vector<std::string> &y, const Input &w,
                  const Keywords &keywords) {
        if ((m.inputs & MOJOLEARN_INPUT_Y_CODES) == 0) {
            throw Error("TypeError: mojolearn: " + std::string(estimator_) + " takes no class labels");
        }
        std::vector<std::string> classes;
        const std::vector<std::int32_t> codes = detail::encode_text(y, classes);
        fit_raw(m, X, Input(codes), w, static_cast<std::int64_t>(classes.size()), keywords, 0, nullptr);
        text_classes_ = std::move(classes);
    }

    /// FIT that also writes the training rows' output (fit_predict, fit_transform) into a new Matrix of T.
    template <class T>
    Matrix<T> fit_output(const detail::Method &m, const Input &X, const Input &y, const Input &w,
                         const Keywords &keywords) {
        std::int64_t cols = -1;
        if (m.width == detail::width_one) cols = 1;
        if (m.width == detail::width_x) cols = X.cols();
        if (m.width == detail::width_y) cols = y.present() ? y.cols() : 1;
        if (cols < 0) {
            throw Error("NotImplementedError: mojolearn: " + std::string(estimator_) +
                        ": this fit's output cannot be sized before the fit");
        }
        Matrix<T> result(X.rows(), cols);
        const Output dst(result);
        fit_raw(m, X, y, w, labels_word(m, y, 0), keywords, 0, &dst);
        text_classes_.clear();
        return result;
    }

    /// One operation's rows output into a new Matrix of T (its width from the core: mojolearn_member_outputs).
    template <class T>
    Matrix<T> call_rows(const detail::Method &m, const Input &X, const Keywords &keywords) {
        require();
        Matrix<T> result(X.rows(), output_cols(m, X));
        invoke(m, X, Input(), Input(), result.data(), result.rows(), result.cols(), detail::dtype_word<T>(), keywords,
               nullptr);
        return result;
    }

    /// One operation's rows output into the caller's view (in place when it is X's own buffer).
    void call_into(const detail::Method &m, const Input &X, const Output &dst, const Keywords &keywords) {
        require();
        const std::int64_t cols = output_cols(m, X);
        if (dst.rows() != X.rows() || dst.cols() != cols) {
            throw Error("ValueError: mojolearn: the output view is " + std::to_string(dst.rows()) + " x " +
                        std::to_string(dst.cols()) + "; this output is " + std::to_string(X.rows()) + " x " +
                        std::to_string(cols));
        }
        invoke(m, X, Input(), Input(), dst.data(), dst.rows(), dst.cols(), dst.dtype(), keywords, nullptr);
    }

    /// A class-code output of a model fitted on text labels, as those labels.
    std::vector<std::string> call_text(const detail::Method &m, const Input &X, const Keywords &keywords) {
        require_text();
        const Matrix<std::int32_t> codes = call_rows<std::int32_t>(m, X, keywords);
        std::vector<std::string> labels;
        labels.reserve(static_cast<std::size_t>(codes.size()));
        for (std::int64_t i = 0; i < codes.size(); ++i) {
            const std::int32_t c = codes[i];
            if (c < 0 || static_cast<std::size_t>(c) >= text_classes_.size()) {
                throw Error("RuntimeError: mojolearn: the core answered class code " + std::to_string(c) + " of " +
                            std::to_string(text_classes_.size()) + " classes");
            }
            labels.push_back(text_classes_[static_cast<std::size_t>(c)]);
        }
        return labels;
    }

    /// One operation answering one number (score): y and sample_weight as the method takes them.
    double call_scalar(const detail::Method &m, const Input &X, const Input &y, const Input &w,
                       const Keywords &keywords) {
        require();
        double value = 0.0;
        invoke(m, X, y, w, nullptr, 0, 0, 0, keywords, &value);
        return value;
    }

    /// As call_scalar, y the text labels of a model fitted on text labels.
    double call_scalar_text(const detail::Method &m, const Input &X, const std::vector<std::string> &y, const Input &w,
                            const Keywords &keywords) {
        require_text();
        const std::vector<std::int32_t> codes = detail::codes_of(y, text_classes_);
        return call_scalar(m, X, Input(codes), w, keywords);
    }

private:
    void steal(Model &other) noexcept {
        family_ = other.family_;
        state_ = other.state_;
        estimator_ = other.estimator_;
        warnings_ = std::move(other.warnings_);
        text_classes_ = std::move(other.text_classes_);
        other.family_ = -1;
        other.state_ = 0;
        other.warnings_.clear();
        other.text_classes_.clear();
    }

    void require() const {
        if (state_ == 0) {
            throw Error("ValueError: mojolearn: this " + std::string(estimator_) +
                        " model is empty (moved from or reset): it has no core state");
        }
    }

    void require_text() const {
        require();
        if (text_classes_.empty()) {
            throw Error("ValueError: mojolearn: this " + std::string(estimator_) +
                        " was not fitted on text labels: read its labels as numbers");
        }
    }

    static std::int64_t labels_word(const detail::Method &m, const Input &y, std::int64_t flags) noexcept {
        return y.present() && flags == 0 && (m.inputs & MOJOLEARN_INPUT_Y_CODES) != 0 ? MOJOLEARN_CLASSES_LABELS : 0;
    }

    template <class T>
    static T one(const Matrix<T> &m, const char *name) {
        if (m.size() != 1) {
            throw Error("ValueError: mojolearn: " + std::string(name) + " holds " + std::to_string(m.size()) +
                        " values, not one");
        }
        return m[0];
    }

    static std::vector<std::string> split_texts(const std::string &raw) {
        std::vector<std::string> texts;
        std::size_t start = 0;
        while (start < raw.size()) {
            std::size_t end = raw.find('\0', start);
            if (end == std::string::npos) end = raw.size();
            texts.emplace_back(raw, start, end - start);
            start = end + 1;
        }
        return texts;
    }

    void fit_raw(const detail::Method &m, const Input &X, const Input &y, const Input &w, std::int64_t classes,
                 const Keywords &keywords, std::int64_t flags, const Output *dst) {
        require();
        const detail::Pack kw = detail::pack(keywords);
        const bool out = dst != nullptr;
        detail::check(mojolearn_member_fit(family_, state_, X.data(), X.rows(), X.cols(), X.dtype(), y.data(), y.rows(),
                                           y.cols(), y.dtype(), w.data(), w.size(), w.dtype(), classes, flags,
                                           out ? m.fit_output : 0, out ? dst->data() : nullptr, out ? dst->rows() : 0,
                                           out ? dst->cols() : 0, out ? dst->dtype() : 0, kw.size(), kw.keys(),
                                           kw.kinds(), kw.numbers(), kw.integers(), kw.texts(), kw.tuples()),
                      "fit");
        read_warnings();
    }

    std::int64_t output_cols(const detail::Method &m, const Input &X) {
        std::int64_t cols = 0, dtype = -1;
        detail::check(mojolearn_member_outputs(family_, state_, m.op, X.cols(), 0, &cols, &dtype), "outputs");
        return cols;
    }

    /// One mojolearn_member_call (no keywords) or mojolearn_member_call_named (keywords given).
    void invoke(const detail::Method &m, const Input &X, const Input &y, const Input &w, void *dst, std::int64_t rows,
                std::int64_t cols, std::int64_t dst_dtype, const Keywords &keywords, double *value) {
        const std::int64_t flags = detail::query_flags(m);
        if (keywords.empty()) {
            detail::check(mojolearn_member_call(family_, state_, m.op, X.data(), X.rows(), X.cols(), X.dtype(),
                                                y.data(), y.rows(), y.cols(), y.dtype(), w.data(), w.size(), w.dtype(),
                                                dst, rows, cols, dst_dtype, flags, value),
                          "call");
            return;
        }
        const detail::Pack kw = detail::pack(keywords);
        void *dsts[1] = {dst};
        const std::int64_t rank = m.rank == 1 ? 1 : 2;
        const std::int64_t shape[2] = {rows, cols};
        const std::int64_t *shapes[1] = {shape};
        const std::int64_t ranks[1] = {rank};
        const std::int64_t dtypes[1] = {dst_dtype};
        const std::int64_t n_dst = dst != nullptr ? 1 : 0;
        std::int64_t result = 0;
        const std::int64_t rc = mojolearn_member_call_named(
            family_, state_, m.op, X.data(), X.rows(), X.cols(), X.dtype(), y.data(), y.rows(), y.cols(), y.dtype(),
            w.data(), w.size(), w.dtype(), kw.size(), kw.keys(), kw.kinds(), kw.numbers(), kw.integers(), kw.texts(),
            kw.tuples(), kw.handles(), 0, nullptr, nullptr, nullptr, nullptr, nullptr, n_dst, n_dst ? dsts : nullptr,
            n_dst ? ranks : nullptr, n_dst ? shapes : nullptr, n_dst ? dtypes : nullptr, flags, value, &result);
        if (result != 0) (void)mojolearn_result_free(result);  // a method of this pass keeps no RESULT
        detail::check(rc, "call");
    }

    void read_warnings() {
        warnings_.clear();
        std::int64_t count = 0;
        detail::check(mojolearn_estimator_notice(family_, state_, -1, nullptr, 0, nullptr, nullptr, &count),
                      "estimator_notice");
        if (count <= 0) return;
        warnings_.reserve(static_cast<std::size_t>(count));
        for (std::int64_t i = 0; i < count; ++i) {
            std::int64_t length = 0, category = 0;
            detail::check(mojolearn_estimator_notice(family_, state_, i, nullptr, 0, &length, &category, nullptr),
                          "estimator_notice");
            Warning w;
            w.category = category;
            w.text.assign(static_cast<std::size_t>(length) + 1, '\0');
            detail::check(mojolearn_estimator_notice(family_, state_, i, &w.text[0], length + 1, &length, &category,
                                                     nullptr),
                          "estimator_notice");
            w.text.resize(static_cast<std::size_t>(length));
            warnings_.push_back(std::move(w));
        }
        const WarningHandler handler = detail::warning_handler().load();
        if (handler != nullptr) {
            for (const Warning &w : warnings_) handler(w);
        }
    }

    std::int64_t family_ = -1;
    std::int64_t state_ = 0;
    const char *estimator_ = "";
    std::vector<Warning> warnings_;
    std::vector<std::string> text_classes_;
};

inline Value::Value(const Model &model) : kind_(MOJOLEARN_VALUE_ESTIMATOR), integer_(model.handle()) {}

inline Nested::Nested(const Model &model) : handle(model.handle()) {}

inline Nested::Nested(std::string name, const Model &model) : name(std::move(name)), handle(model.handle()) {}

/// Any estimator by its Python class name, with its parameters by name: the dynamic form of the generated classes
/// (estimators.hpp). Its methods are found by name per call (mojolearn_estimator_method).
class Estimator : public Model {
public:
    explicit Estimator(std::string name, const Keywords &params = Keywords()) : name_(std::move(name)) {
        create(name_.c_str(), detail::pack(params));
    }

    // A move takes the name string too: both models point at their own one again (the moved-from one is empty).
    Estimator(Estimator &&other) noexcept : Model(std::move(other)), name_(std::move(other.name_)) {
        rebind(name_.c_str());
        other.rebind(other.name_.c_str());
    }

    Estimator &operator=(Estimator &&other) noexcept {
        if (this != &other) {
            Model::operator=(std::move(other));
            name_ = std::move(other.name_);
            rebind(name_.c_str());
            other.rebind(other.name_.c_str());
        }
        return *this;
    }

    /// fit(X, y, sample_weight, keywords): a y the estimator's fit does not take is not passed (scikit-learn's y=None).
    Estimator &fit(const Input &X, const Input &y = Input(), const Input &sample_weight = Input(),
                   const Keywords &keywords = Keywords()) {
        const detail::Method m = detail::method_of(name_.c_str(), "fit");
        fit_with(m, X, (m.inputs & MOJOLEARN_INPUT_Y) != 0 ? y : Input(), sample_weight, keywords);
        return *this;
    }

    Estimator &fit(const Input &X, const std::vector<std::string> &y, const Input &sample_weight = Input(),
                   const Keywords &keywords = Keywords()) {
        fit_text(detail::method_of(name_.c_str(), "fit"), X, y, sample_weight, keywords);
        return *this;
    }

    /// A method answering rows (predict, transform, predict_proba, ...) by its Python name, as a Matrix of T.
    template <class T = double>
    Matrix<T> call(const char *method, const Input &X, const Keywords &keywords = Keywords()) {
        return call_rows<T>(detail::method_of(name_.c_str(), method), X, keywords);
    }

    std::vector<std::string> call_labels(const char *method, const Input &X, const Keywords &keywords = Keywords()) {
        return call_text(detail::method_of(name_.c_str(), method), X, keywords);
    }

    /// A method answering one number (score) by its Python name.
    double call_number(const char *method, const Input &X, const Input &y = Input(),
                       const Input &sample_weight = Input(), const Keywords &keywords = Keywords()) {
        return call_scalar(detail::method_of(name_.c_str(), method), X, y, sample_weight, keywords);
    }

    double call_number(const char *method, const Input &X, const std::vector<std::string> &y,
                       const Input &sample_weight = Input(), const Keywords &keywords = Keywords()) {
        return call_scalar_text(detail::method_of(name_.c_str(), method), X, y, sample_weight, keywords);
    }

private:
    std::string name_;
};

// ---- the column -----------------------------------------------------------------------------------------------------

/// The column of the linked core library: device "cpu" or "gpu", vendor "cpu", "metal", "cuda" or "hip", numeric_mode
/// "identical" or "fast". Every model of the program runs there.
struct Column {
    std::string device;
    std::string vendor;
    std::string numeric_mode;
};

inline Column column() {
    detail::check_library();
    std::int64_t device = -1, vendor = -1, mode = -1;
    detail::check(mojolearn_core_column(&device, &vendor, &mode), "core_column");
    static const char *const vendors[] = {"cpu", "metal", "cuda", "hip"};
    Column c;
    c.device = device == MOJOLEARN_DEVICE_GPU ? "gpu" : "cpu";
    c.vendor = vendor >= 0 && vendor <= 3 ? vendors[vendor] : "unknown";
    c.numeric_mode = mode == MOJOLEARN_MODE_IDENTICAL ? "identical" : "fast";
    return c;
}

// ---- the functions: arrays of any rank out, by name -----------------------------------------------------------------

/// An owning array of any rank (0 .. 8) in the element type the core gave it (MOJOLEARN_DTYPE_*), row-major: a
/// function's array output. Read it as its own element type (data<T>() refuses another one).
class AnyArray {
public:
    AnyArray() noexcept = default;

    AnyArray(std::int64_t dtype, std::int64_t rank, const std::int64_t *shape) : dtype_(dtype), rank_(rank) {
        std::int64_t count = 1;
        for (std::int64_t k = 0; k < rank; ++k) {
            shape_[static_cast<std::size_t>(k)] = shape[k];
            count = detail::checked_count(count, shape[k]);
        }
        size_ = count;
        const std::int64_t bytes = detail::checked_count(count, detail::element_size(dtype));
        if (bytes > 0) bytes_.reset(new unsigned char[static_cast<std::size_t>(bytes)]);
    }

    std::int64_t dtype() const noexcept { return dtype_; }
    std::int64_t rank() const noexcept { return rank_; }
    std::int64_t extent(std::size_t axis) const noexcept { return axis < shape_.size() ? shape_[axis] : 0; }
    std::int64_t size() const noexcept { return size_; }
    std::int64_t bytes() const noexcept { return size_ * detail::element_size(dtype_); }
    void *raw() noexcept { return bytes_.get(); }

    template <class T>
    const T *data() const {
        if (detail::dtype_word<T>() != dtype_) {
            throw Error("TypeError: mojolearn: this array's elements are of dtype " + std::to_string(dtype_) +
                        ", not " + std::to_string(detail::dtype_word<T>()));
        }
        return reinterpret_cast<const T *>(bytes_.get());
    }

    /// As a matrix: its first extent x the product of the others (a vector n x 1, a number 1 x 1).
    template <class T>
    MatrixView<const T> view() const {
        const std::int64_t rows = rank_ == 0 ? 1 : shape_[0];
        return MatrixView<const T>(data<T>(), rows, rows == 0 ? 0 : size_ / rows);
    }

private:
    std::int64_t dtype_ = -1;
    std::int64_t rank_ = 0;
    std::int64_t size_ = 0;
    std::array<std::int64_t, MOJOLEARN_FUNCTION_RANK_MAX> shape_{};
    std::unique_ptr<unsigned char[]> bytes_;
};

namespace detail {
class FunctionTable;
} // namespace detail

/// The visible outputs of one function call, by name: numbers and arrays; an output absent for the call's values is
/// not present (present() false; a number reads NaN).
class Outputs {
public:
    struct Entry {
        std::string name;
        std::int64_t kind = MOJOLEARN_OUTPUT_KIND_SCALAR;
        bool present = false;
        double number = std::numeric_limits<double>::quiet_NaN();
        AnyArray array;
    };

    std::size_t size() const noexcept { return entries_.size(); }
    const Entry &operator[](std::size_t k) const { return entries_.at(k); }

    const Entry &at(std::string_view name) const {
        for (const Entry &e : entries_) {
            if (e.name == name) return e;
        }
        throw Error("KeyError: mojolearn: no output '" + std::string(name) + "'");
    }

    double scalar(std::string_view name) const { return at(name).number; }
    double scalar(std::size_t k) const { return entries_.at(k).number; }
    const AnyArray &array(std::string_view name) const { return at(name).array; }

    /// Moves output k's array out.
    AnyArray take(std::size_t k) { return std::move(entries_.at(k).array); }

private:
    friend class detail::FunctionTable;
    std::vector<Entry> entries_;
};

namespace detail {

/// Frees a RESULT handle when it goes (mojolearn_result_free: 0 is nothing to free).
struct ResultGuard {
    std::int64_t handle = 0;
    ResultGuard() noexcept = default;
    ResultGuard(const ResultGuard &) = delete;
    ResultGuard &operator=(const ResultGuard &) = delete;
    ~ResultGuard() {
        if (handle != 0) (void)mojolearn_result_free(handle);
    }
};

/// One public function, found ONCE by its path (a generated wrapper keeps it in a function-local static) with its
/// visible outputs' names and kinds; then called by id (no name lookup per call).
class FunctionTable {
public:
    explicit FunctionTable(const char *path) {
        check_library();
        check(mojolearn_function_find(path, &id_), "function_find");
        std::int64_t n_params = 0, n_arrays = 0, n_outputs = 0, devices = 0, modes = 0;
        check(mojolearn_function_describe(id_, &n_params, &n_arrays, &n_outputs, &devices, &modes),
              "function_describe");
        names_.resize(static_cast<std::size_t>(n_outputs));
        kinds_.resize(static_cast<std::size_t>(n_outputs));
        for (std::int64_t k = 0; k < n_outputs; ++k) {
            std::int64_t dtype = 0, rank = 0;
            char name[256];
            check(mojolearn_function_output(id_, k, name, static_cast<std::int64_t>(sizeof name),
                                            &kinds_[static_cast<std::size_t>(k)], &dtype, &rank),
                  "function_output");
            names_[static_cast<std::size_t>(k)] = name;
        }
    }

    /// ONE CALL: the present arrays by name (an absent optional one is left out), the named values; the outputs sized
    /// first (mojolearn_function_outputs), every array output of known size written by the core into its AnyArray, a
    /// data-sized one read from the RESULT by name and the RESULT freed.
    Outputs call(const char *const *names, const Input *arrays, std::size_t n_arrays, const Pack &values) const {
        std::vector<const char *> keys;
        std::vector<const void *> data;
        std::vector<std::int64_t> ranks, dtypes;
        std::vector<const std::int64_t *> shapes;
        keys.reserve(n_arrays);
        data.reserve(n_arrays);
        ranks.reserve(n_arrays);
        dtypes.reserve(n_arrays);
        shapes.reserve(n_arrays);
        for (std::size_t i = 0; i < n_arrays; ++i) {
            if (!arrays[i].present()) continue;
            keys.push_back(names[i]);
            data.push_back(arrays[i].data());
            ranks.push_back(arrays[i].rank());
            dtypes.push_back(arrays[i].dtype());
            shapes.push_back(arrays[i].shape());
        }
        const std::int64_t na = static_cast<std::int64_t>(keys.size());
        const std::size_t n = names_.size();
        const std::size_t slots = n > 0 ? n : 1;
        std::vector<std::int64_t> out_ranks(slots, 0), out_dtypes(slots, -1);
        std::vector<std::int64_t> out_shapes(slots * MOJOLEARN_FUNCTION_RANK_MAX, 0);
        check(mojolearn_function_outputs(id_, values.size(), values.keys(), values.kinds(), values.numbers(),
                                         values.integers(), values.texts(), values.tuples(), values.handles(), na,
                                         na ? keys.data() : nullptr, na ? ranks.data() : nullptr,
                                         na ? shapes.data() : nullptr, out_ranks.data(), out_shapes.data(),
                                         out_dtypes.data()),
              "function_outputs");
        Outputs result;
        result.entries_.resize(n);
        std::vector<void *> dsts(slots, nullptr);
        std::vector<const std::int64_t *> dst_shapes(slots, nullptr);
        for (std::size_t k = 0; k < n; ++k) {
            Outputs::Entry &e = result.entries_[k];
            e.name = names_[k];
            e.kind = kinds_[k];
            e.present = out_dtypes[k] >= 0;
            const std::int64_t *s = &out_shapes[k * MOJOLEARN_FUNCTION_RANK_MAX];
            dst_shapes[k] = s;
            if (e.kind != MOJOLEARN_OUTPUT_KIND_ARRAY || !e.present || (out_ranks[k] > 0 && s[0] < 0)) continue;
            e.array = AnyArray(out_dtypes[k], out_ranks[k], s);
            dsts[k] = e.array.raw();
        }
        std::vector<double> numbers(slots, std::numeric_limits<double>::quiet_NaN());
        ResultGuard kept;
        check(mojolearn_function_call(id_, values.size(), values.keys(), values.kinds(), values.numbers(),
                                      values.integers(), values.texts(), values.tuples(), values.handles(), na,
                                      na ? keys.data() : nullptr, na ? data.data() : nullptr,
                                      na ? ranks.data() : nullptr, na ? shapes.data() : nullptr,
                                      na ? dtypes.data() : nullptr, static_cast<std::int64_t>(n), dsts.data(),
                                      out_ranks.data(), dst_shapes.data(), out_dtypes.data(), numbers.data(),
                                      static_cast<std::int64_t>(n), &kept.handle),
              "function_call");
        std::size_t scalar = 0;
        for (std::size_t k = 0; k < n; ++k) {
            Outputs::Entry &e = result.entries_[k];
            if (e.kind == MOJOLEARN_OUTPUT_KIND_SCALAR) {
                e.number = numbers[scalar++];
                continue;
            }
            if (!e.present || dsts[k] != nullptr || kept.handle == 0) continue;
            // kept in the RESULT: its rank and extents, then one copy in its own dtype
            std::int64_t rank = 0, rows = 0, cols = 0, dtype = 0;
            std::int64_t shape[MOJOLEARN_FUNCTION_RANK_MAX] = {0, 0, 0, 0, 0, 0, 0, 0};
            check(mojolearn_result_shape(kept.handle, e.name.c_str(), &rank, shape), "result_shape");
            check(mojolearn_result_get(kept.handle, e.name.c_str(), nullptr, 0, -1, &rows, &cols, &dtype),
                  "result_get");
            e.array = AnyArray(dtype, rank, shape);
            if (e.array.bytes() > 0) {
                check(mojolearn_result_get(kept.handle, e.name.c_str(), e.array.raw(), e.array.bytes(), -1, &rows,
                                           &cols, &dtype),
                      "result_get");
            }
        }
        return result;
    }

private:
    std::int64_t id_ = -1;
    std::vector<std::string> names_;
    std::vector<std::int64_t> kinds_;
};

} // namespace detail

} // namespace mojolearn

#endif // MOJOLEARN_CPP_MOJOLEARN_HPP
