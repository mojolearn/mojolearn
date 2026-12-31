// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// mojolearn/mojolearn.hpp: THE C++ ADAPTER'S RUNTIME (hand-written; lane A-CPP, 2026-12-06).
//
// Header-only, C++17 (it also compiles as C++20 and C++23), the standard library only, over the flat C API of the core
// (capi/mojolearn_core.h, ABI 11) and the library libmojolearn_core. Everything else of the C++ adapter is GENERATED from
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
//     own Output view, in the element type and layout the caller names. The adapter copies only the scalars of named
//     values into the pack's flat arrays.
//   - Class labels are the core's to encode (MOJOLEARN_CLASSES_LABELS; capi/mojolearn_core.h "THE LABELS RULE"):
//     NUMERIC labels (float, double, int32, int64) go by view, and the core predicts and scores in them; TEXT labels
//     (std::vector<std::string>, TextLabels) are packed ONCE into one buffer of NUL-ended UTF-8 values (the one copy a
//     language holding its strings elsewhere makes) and passed as a TEXT y. The core sorts them as Python sorts str and
//     keeps classes_; this runtime reads classes_ ONCE after such a fit (classes_text()), and maps the class index
//     predict answers through it (predict_text: an index lookup per row, never an encoding).
//   - Output sizes are the core's (the two-call protocol of mojolearn_member_outputs: the call's flags and X's rows
//     asked, then exactly that allocated); a fit's training-rows output is asked of the state before the fit. No width
//     is guessed here.
//   - save_model(path) / save_blob() / restore(): the core's MODEL FILE where it has a format for the estimator (the one form every language
//     shares); else (the core answers the file with Python's AttributeError / NotImplementedError words) every fitted
//     block exported by the core with the classes_ the fit took (TEXT bytes or numbers), imported into a new model made
//     with the same parameters (audit-a3-cpp: one mechanism per estimator, chosen by the core's answer).
//   - Each core state is owned by a move-only RAII handle (Model): the destructor calls mojolearn_member_free; a
//     moved-from or release()d model is empty and frees nothing; there are no copies.
//   - A refusal becomes mojolearn::Error (a std::runtime_error): what() is the core's full text, kind() its Python class
//     word ("ValueError", "TypeError", ...), code() the C return (1 the core refused, 2 the library refused the arguments).
//   - The warnings a fit leaves (mojolearn_estimator_notice) are kept on the model (warnings()) and passed to the warning
//     handler (set_warning_handler; by default written to std::cerr as Python prints them, once, at the fit that left
//     them). A warning is never thrown, and a notice read never fails a fit that succeeded.
//   - The identity digest (fitted_digest()) and the library's column (column()).
//
//   - ABI 10: the training digest (training_digest()), the column a state runs on (runtime_numeric_mode(), runtime_vendor()),
//     the core's MODEL FILES (save_model(path) / save_bytes(), mojolearn::load / load_bytes, model_format: one format for every
//     language, the Python package's), clone() (scikit-learn's clone), set_params() (a fitted model keeps its fit) and
//     get_param() (with a list's, array's or dict's elements), a run-time attribute shape (shaped_attribute), handle-valued
//     attributes as new models the caller owns (estimators_attribute), the INTEGERS / TEXTS value kinds, a sparse X
//     (SparseMatrix: the core's mojolearn_sparse descriptor, borrowed), a method's RESULT outputs by name (Outputs:
//     several outputs, data-sized ones, text ones) for methods with or without X.
//
//   - ABI 11 (lane W2-GEN, template sub-lane T-CR): the class of a state the core minted (mojolearn_estimator_class:
//     a loaded model, a clone, every handle of a handle-valued attribute is made a model of ITS class; nothing is named
//     by the caller, nothing matched by family); get_feature_names_out (call_names: op MOJOLEARN_OP_NAMES, the RESULT's
//     TEXT field "names"); every output of a several-output, keyword-sized or X-less method kept in a RESULT; LENT
//     arrays (an ARRAY value of 64+ elements given to a constructor or set_params is passed with MOJOLEARN_VALUE_LENT and its
//     buffer is held by the model, shared with no copy, until the state is freed or the value replaced); array-valued
//     method keywords (exog, lengths, classes: detail::Named, borrowed for the call); the element types of the function
//     arrays (std::uint8_t, std::uint32_t, std::int8_t, std::complex<float>, std::complex<double>) and datetime X
//     (Input::datetimes: nanoseconds, converted once); a function output written into the caller's Output (out=); a
//     None attribute (MOJOLEARN_DTYPE_NONE) read as nothing.
//   - ABI 11 (lane AUDIT-W2-GEN): a RESULT's warnings (mojolearn_result_notice: a function's, a method's; Outputs::warnings
//     and the warning handler); a function output the entry shapes (sized rank -1) or counted on an axis past the first
//     kept in the RESULT, never given a dst; every RESULT field read once (an ARRAY LIST's per-item fields after the
//     visible outputs); an ESTIMATOR output's NEW states owned at once (Outputs::take_models); DATETIMES and CALLABLE
//     parameter values (Value::datetimes, Value::callable).
//
// THREADS: capi/mojolearn_core.h "THREADS", entry by entry, and no more.
//   - The ONE PROCESS-WIDE LOCK is the core's (wave 6 decision 5, core/process_lock.mojo): the core takes it itself
//     for every call that names the state of a kind without MOJOLEARN_GIL_FREE, every function call, every load and the
//     verify. This runtime takes none and decides nothing about it. (Deleted, lane g1-size2: detail::process_lock,
//     serial_lock, Model::serial / traced / gil_free_, FunctionTable::gil_free_ and every lock site.)
//   - Construction, free (the destructor, release()) and the schema reads take no lock (the core's state table locks).
//   - LEFT TO THE PROGRAM, as the header leaves it to the caller (its "a mutex per state handle in the adapter" is the
//     program's own guard, as std::vector leaves its own): ONE MODEL IS USED FROM ONE THREAD AT A TIME (every method that
//     touches a model's state is non-const, so a const Model& promises nothing it cannot keep; guard a model shared
//     between threads yourself); a model given as a nested estimator is not fitted, reset or destroyed on another thread
//     while the outer model is being constructed; a model is not destroyed while another thread uses it. The two calls
//     of a model-file save (size, then copy) are one public call here, made under that one thread's use of the model.
// A refusal's text is kept per calling thread by the library, so an Error is always the text of the call that threw it.
// The warning handler is read atomically and called after the lock is released.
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
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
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
// the manifest's vendor words and state-keeping operations (generated: tools/ops/gen_adapters.py --lang cpp)
#include "words.hpp"

// (Deleted, lane parity-wiring round 2: a hand-written assertion of C API version 12, stale since ABI 13. The version
// is asserted where it is generated: estimators.hpp's `static_assert(abi_version == MOJOLEARN_CORE_ABI_VERSION)`,
// written by tools/ops/adapter_templates/cpp_template.py from the manifest's abi_version.)

namespace mojolearn {

/// The layout of a matrix's elements: row-major (C order) or column-major (Fortran, R, Julia order).
enum class Layout { row_major, column_major };

/// Python's None as a parameter value: `params.random_state = mojolearn::none;`.
struct none_t {
    explicit constexpr none_t(int) noexcept {}
};
inline constexpr none_t none{0};

/// 'drop' and 'passthrough' in a list of estimators (a pipeline's or a column transformer's steps), named
/// drop_step / passthrough_step so that an estimator parameter called `drop` (OneHotEncoder) keeps its own name.
struct Special {
    std::int64_t word;
};
inline constexpr Special drop_step{MOJOLEARN_HANDLE_DROP};
inline constexpr Special passthrough_step{MOJOLEARN_HANDLE_PASSTHROUGH};

/// A refusal: what() is its message ("ValueError: n_clusters must be ..."), kind() its Python class word
/// ("ValueError"), code() the C return (1: the core refused; 2: the library refused the arguments; 0: this adapter
/// refused before any call). A refusal of the core is THE CORE'S ANSWER (mojolearn_core_last_error_result, lane
/// adopt-go-cpp, core-forms B8: its "kind", "Error" when the text names no class; its "message"; its field lines
/// "@<name>: <value>" as fields(); its "problems" list), read by detail::core_error: no text of the core is parsed here.
class Error : public std::runtime_error {
public:
    /// One construct an import refused (Python's UnsupportedModel.problems item): its name, its op ("" for a value)
    /// and why.
    struct Problem {
        std::string name, op, why;
    };

    /// This adapter's own refusal, from its own text (a class word, ": ", its words): kind() is that class word ("" when
    /// the text starts with none); it carries no fields. (Lane adopt-go-cpp, B8: deleted split_fields, the parse of a
    /// core text's "@<name>: <value>" lines, which the core answers now.)
    explicit Error(const std::string &text, std::int64_t code = 0)
        : std::runtime_error(text), kind_(kind_of(text)), code_(code) {}

    /// A refusal of the core as it answers it (detail::core_error): its kind, message, fields and problems.
    Error(std::string kind, const std::string &message, std::vector<std::pair<std::string, std::string>> fields,
          std::vector<Problem> problems, std::int64_t code)
        : std::runtime_error(message), kind_(std::move(kind)), code_(code), fields_(std::move(fields)),
          problems_(std::move(problems)) {}

    const std::string &kind() const noexcept { return kind_; }
    std::int64_t code() const noexcept { return code_; }
    /// What the refusal is, for a program: the core's stable identifier ("INVALID_ARGUMENT", "NOT_FITTED", ...;
    /// MOJOLEARN_ERROR_* in mojolearn_estimators.h). field("operation"), field("argument"), field("reason"),
    /// field("supported") and field("see") say more, "" where the refusal states none.
    std::string identifier() const {
        std::string own = field("error");
        return own.empty() ? std::string(generated::error_word(kind_)) : own;
    }
    /// The value of the refusal's field `name` ("source"), "" when it has none.
    std::string field(const std::string &name) const {
        for (const auto &f : fields_) {  // small-loop(a refusal's few fields)
            if (f.first == name) return f.second;
        }
        return std::string();
    }
    /// Every field of the refusal (name, value), in the core's order.
    const std::vector<std::pair<std::string, std::string>> &fields() const noexcept { return fields_; }

    /// The refused constructs of an import refusal, in graph order (the core's "problems" list); empty for any other
    /// refusal. (Lane adopt-go-cpp, B8: deleted the parse of the "problem" field lines.)
    const std::vector<Problem> &problems() const noexcept { return problems_; }

private:
    // The class word of THIS ADAPTER'S OWN text: the text before the first ": " when it is one identifier, else "".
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
    std::vector<std::pair<std::string, std::string>> fields_;
    std::vector<Problem> problems_;
};

template <class T>
class Matrix;
class Model;
class Estimator;
class Keywords;
class SparseMatrix;

namespace detail {

/// A NAME the core reads up to its NUL (a keyword's, an array's, an estimator class's): one holding a NUL byte is
/// refused, never cut there in silence (a text VALUE holding one travels whole: Pack::add).
inline const char *name_c(const std::string &name, const char *what) {
    if (name.find('\0') != std::string::npos) {
        throw Error(std::string("ValueError: mojolearn: ") + what + " holds a NUL byte");
    }
    return name.c_str();
}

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

/// What a Matrix may hold: an array element, or a byte (std::uint8_t: a bool attribute as the core stores it,
/// MOJOLEARN_DTYPE_U8, one byte 0 / 1 per value; read as stored, never passed back to the core as an array).
template <class T>
inline constexpr bool is_matrix_element_v = is_element_v<T> || std::is_same_v<T, std::uint8_t>;

/// The MOJOLEARN_DTYPE_* of an element of a FUNCTION's array or output (ABI 11): every model element (dtype_word), and
/// std::uint8_t (U8), std::uint32_t (U32), std::int8_t (I8), std::complex<float> (C64: re, im) and std::complex<double>
/// (C128); -1 for another type. (The byte types are char types to dtype_word, which keeps a char from passing as a
/// number; here they are named exactly.)
template <class T>
constexpr std::int64_t array_dtype() noexcept {
    using U = std::remove_cv_t<T>;
    if constexpr (dtype_word<U>() >= 0) {
        return dtype_word<U>();
    } else if constexpr (std::is_same_v<U, std::uint8_t>) {
        return MOJOLEARN_DTYPE_U8;
    } else if constexpr (std::is_same_v<U, std::uint32_t>) {
        return MOJOLEARN_DTYPE_U32;
    } else if constexpr (std::is_same_v<U, std::int8_t>) {
        return MOJOLEARN_DTYPE_I8;
    } else if constexpr (std::is_same_v<U, std::complex<float>>) {
        return MOJOLEARN_DTYPE_C64;
    } else if constexpr (std::is_same_v<U, std::complex<double>>) {
        return MOJOLEARN_DTYPE_C128;
    } else {
        return -1;
    }
}

template <class T>
using if_array_element = std::enable_if_t<(array_dtype<T>() >= 0), int>;

/// Bytes per element of a MOJOLEARN_DTYPE_* word (its layout bit ignored); 0 for an unknown word.
inline std::int64_t element_size(std::int64_t dtype) noexcept {
    switch (dtype & (MOJOLEARN_LAYOUT_COLUMN_MAJOR - 1)) {
    case MOJOLEARN_DTYPE_F32:
    case MOJOLEARN_DTYPE_I32:
    case MOJOLEARN_DTYPE_U32:
    case MOJOLEARN_DTYPE_BOOL32:  // thin4-core D2: R's 4-byte logical (the core's MEMBER_BOOL32)
        return 4;
    case MOJOLEARN_DTYPE_F64:
    case MOJOLEARN_DTYPE_I64:
    case MOJOLEARN_DTYPE_C64:
    case MOJOLEARN_DTYPE_DATETIME_NS:
    case MOJOLEARN_DTYPE_ESTIMATOR:  // a state handle, int64 (a function returning an estimator: ABI 11)
        return 8;
    case MOJOLEARN_DTYPE_C128:
        return 16;
    case MOJOLEARN_DTYPE_U8:
    case MOJOLEARN_DTYPE_I8:
    case MOJOLEARN_DTYPE_TEXT:
    case MOJOLEARN_DTYPE_BOOL:  // lane doors-data D1: a classifier's predict / classes_ in its labels' dtype
        return 1;
    case MOJOLEARN_DTYPE_F16:
    case MOJOLEARN_DTYPE_BF16:
    case MOJOLEARN_DTYPE_I16:
    case MOJOLEARN_DTYPE_U16:
        return 2;
    case MOJOLEARN_DTYPE_U64:
        return 8;
    default:
        return 0;
    }
}

/// THE ONE ARRAY DESCRIPTION (header `mojolearn_strided`; lane thin9-g1: the four copies that filled its words, rank1,
/// Input::strided, XView and the float32 value's, merged): `rank` extents (at most 8) of `dtype` at `data`, with the
/// BYTE strides `byte_strides`, or (nullptr) dense row-major ones of `size` bytes per element (0: the dtype's own).
/// The caller's buffer by pointer, nothing copied; once per array per call (at most 8 axes).
inline mojolearn_strided describe(const void *data, std::int64_t dtype, std::int64_t rank, const std::int64_t *extents,
                                  const std::int64_t *byte_strides = nullptr, std::int64_t size = 0,
                                  std::int64_t unit = -1, std::int64_t flags = 0) noexcept {
    mojolearn_strided d{};
    d.data = data;
    d.dtype = dtype;
    d.rank = rank;
    d.unit = unit;
    d.flags = flags;
    d.count = unit >= 0 ? 1 : 0;
    std::int64_t *ext[8] = {&d.extent0, &d.extent1, &d.extent2, &d.extent3,
                            &d.extent4, &d.extent5, &d.extent6, &d.extent7};
    std::int64_t *str[8] = {&d.stride0, &d.stride1, &d.stride2, &d.stride3,
                            &d.stride4, &d.stride5, &d.stride6, &d.stride7};
    std::int64_t step = size > 0 ? size : element_size(dtype);
    for (std::int64_t k = rank; k-- > 0;) {  // driver-loop: over the axes (at most 8), last first
        *ext[k] = extents[k];
        *str[k] = byte_strides != nullptr ? byte_strides[k] : step;
        step *= extents[k] > 0 ? extents[k] : 1;
    }
    return d;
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

/// THE ONE READ OF A RESULT (lane fields-form; capi/mojolearn_core.h mojolearn_result_read): its form words, then the
/// directory of its public fields (in its order) and of its '@' form fields ("@form", "@handles", "@names", "@nesting",
/// "@present", "@result_class", "@given.<output>", ...): dtype, rank, extents, stored bytes and their address. ONE
/// call for a RESULT of up to 16 fields and 1024 name bytes, two for a larger one (the first answers the sizes). Each
/// listed field is copied once from its stored bytes with no further C call (copy_to); a field it does not list is
/// read by name as before. (Was mojolearn_result_form, then two mojolearn_result_name and two to three get / shape
/// calls per field, and each form field by name.) A result read takes no lock.
struct ResultRead {
    static constexpr std::int64_t W = MOJOLEARN_RESULT_FIELD_WORDS;
    std::int64_t handle = 0;
    std::int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<std::int64_t> words;
    std::vector<std::string> names;

    /// The read, RAW (no refusal read of its own: core_error uses it): the call's return code, -1 for an answer it
    /// cannot place.
    std::int64_t read(std::int64_t result) {
        prepare();
        const std::int64_t rc = mojolearn_result_read(result, form, words.data(), kFields, &buf[0], kNames);
        if (rc != 0) return rc;
        return finish(result);
    }

    static constexpr std::int64_t kFields = 16;   // the first read's capacity: fields
    static constexpr std::int64_t kNames = 1024;  // and name bytes
    std::string buf;  // the names' bytes as read

    /// The first read's buffers (kFields fields, kNames name bytes), for read() or the answer-and-read entries
    /// (mojolearn_estimator_present_read / _get_params_read) that fill them with the call that answers.
    void prepare() {
        words.assign(static_cast<std::size_t>(W * kFields), 0);
        buf.assign(static_cast<std::size_t>(kNames), '\0');
    }

    /// The read from the first one already made into form, words and buf: the second read only when the capacity was
    /// short. RAW: the return code, -1 for an answer it cannot place.
    std::int64_t finish(std::int64_t result) {
        handle = result;
        std::int64_t rc = 0, fields = 0, bytes = 0;
        if (form[6] == 0) {
            // (the capacity was short: the sizes the core answered, then the whole read)
            fields = std::max<std::int64_t>(form[1] + form[4], 1);
            bytes = std::max<std::int64_t>(form[5], 1);
            words.assign(static_cast<std::size_t>(W * fields), 0);
            buf.assign(static_cast<std::size_t>(bytes), '\0');
            rc = mojolearn_result_read(result, form, words.data(), fields, &buf[0], bytes);
            if (rc != 0) return rc;
            if (form[6] == 0) return -1;
        }
        const std::size_t listed = static_cast<std::size_t>(form[1] + form[4]);
        names.clear();
        names.reserve(listed);
        std::size_t start = 0;
        for (std::size_t k = 0; k < listed; ++k) {  // driver-loop: over the RESULT's fields, once per RESULT
            const std::size_t end = static_cast<std::size_t>(words[k * W]);
            if (end < start + 1 || end > buf.size()) return -1;
            names.emplace_back(buf, start, end - 1 - start);
            start = end;
        }
        return 0;
    }

    /// The public field count (fields 0 .. count()-1; the form fields follow).
    std::int64_t count() const { return form[1]; }
    /// The index of field `name` (public or form field), -1 when the read does not list it.
    std::int64_t index_of(const std::string &name) const {
        for (std::size_t k = 0; k < names.size(); ++k) {  // small-loop(a RESULT's few names)
            if (names[k] == name) return static_cast<std::int64_t>(k);
        }
        return -1;
    }
    /// Field k's MOJOLEARN_RESULT_FIELD_WORDS words (name end, dtype, rank, eight extents, stored bytes, address,
    /// zero-width mark).
    const std::int64_t *at(std::int64_t k) const { return words.data() + k * W; }
    /// Field k's stored bytes copied into dst (n bytes, n its stored byte count): no C call.
    void copy_to(std::int64_t k, void *dst, std::int64_t n) const {
        const std::int64_t *w = at(k);
        if (n > 0 && w[12] != 0) {
            std::memcpy(dst, reinterpret_cast<const void *>(static_cast<std::intptr_t>(w[12])), static_cast<std::size_t>(n));
        }
    }
    /// A TEXT field as one string, "" when the read does not list it or it is not TEXT (no C call): a rank-0 field
    /// whole, less the one NUL that ends it (a NUL inside kept); a list's first value (up to its NUL).
    std::string text(const std::string &name) const {
        const std::int64_t k = index_of(name);
        if (k < 0 || at(k)[1] != MOJOLEARN_DTYPE_TEXT || at(k)[11] <= 0) return std::string();
        std::string t(static_cast<std::size_t>(at(k)[11]), '\0');
        copy_to(k, &t[0], at(k)[11]);
        const std::size_t nul = at(k)[2] == 0 ? (t.back() == '\0' ? t.size() - 1 : std::string::npos) : t.find('\0');
        if (nul != std::string::npos) t.resize(nul);
        return t;
    }
};

// (Deleted, lane fields-form: result_text_field, a TEXT field by a sizing and a copy call; every caller reads
// ResultRead::text from its RESULT's one read.)

// (Deleted, lane fields-form: result_field_name, core_error's name reader by the text buffer protocol; the names
// come from the refusal's one read.)

/// THE CALLING THREAD'S LAST REFUSAL AS THE CORE ANSWERS IT (the core keeps it per thread; lane adopt-go-cpp, core-forms
/// B8: mojolearn_core_last_error_result): kind() its "kind", what() its "message", fields() its other public fields
/// (one per "@<name>: <value>" line), problems() its "problems" list of (name, op, why) tuples, read by their paths
/// "problems.<k>.<j>". Read now: build it BEFORE any other C call on this thread. (Deleted: the read of the text and
/// Error's split_fields / problems parse of it.) Refusal path only.
inline Error core_error(std::int64_t rc, const char *what) {
    std::int64_t result = 0;
    if (mojolearn_core_last_error_result(&result) != 0 || result == 0) {
        return Error("RuntimeError: mojolearn core: " + std::string(what) + " failed (code " + std::to_string(rc) +
                         ") with no error text",
                     rc);
    }
    struct Freed {  // (the RESULT freed on every path, an allocation's throw included)
        std::int64_t handle;
        ~Freed() { (void)mojolearn_result_free(handle); }
    } freed{result};
    // (lane fields-form: the refusal's ONE read, raw, every part copied from it; was a count call, two name calls per
    // field and two calls per text part. A refused read leaves the parts empty)
    ResultRead read;
    if (read.read(result) != 0) read = ResultRead();
    std::string kind = read.text("kind");
    const std::string message = read.text("message");
    std::vector<std::pair<std::string, std::string>> fields;
    std::vector<Error::Problem> problems;
    const std::int64_t count = static_cast<std::int64_t>(read.names.size()) < read.count()
                                   ? 0 : read.count();
    static const std::string problems_prefix = "problems.";
    for (std::int64_t i = 0; i < count; ++i) {  // small-loop(a refusal's few fields)
        const std::string &name = read.names[static_cast<std::size_t>(i)];
        if (name.empty() || name == "kind" || name == "message" || name == "text" || name[0] == '@') continue;
        if (name.compare(0, problems_prefix.size(), problems_prefix) == 0) {
            // "problems.<k>.<j>": problem k's name (j 0), op (1, "" for a value: MOJOLEARN_DTYPE_NONE), why (2)
            const std::size_t dot = name.find('.', problems_prefix.size());
            if (dot == std::string::npos) continue;
            const std::string ks = name.substr(problems_prefix.size(), dot - problems_prefix.size());
            const std::string js = name.substr(dot + 1);
            if (ks.empty() || js.size() != 1 || js[0] < '0' || js[0] > '2' ||
                ks.find_first_not_of("0123456789") != std::string::npos || ks.size() > 9) {
                continue;
            }
            const std::size_t k = static_cast<std::size_t>(std::stoul(ks));
            if (problems.size() <= k) problems.resize(k + 1);
            std::string value = read.text(name);
            if (js[0] == '0') {
                problems[k].name = std::move(value);
            } else if (js[0] == '1') {
                problems[k].op = std::move(value);
            } else {
                problems[k].why = std::move(value);
            }
            continue;
        }
        fields.emplace_back(name, read.text(name));
    }
    return Error(std::move(kind), message, std::move(fields), std::move(problems), rc);
}

/// Throws the calling thread's last refusal text as an Error.
[[noreturn]] inline void raise_core(std::int64_t rc, const char *what) { throw core_error(rc, what); }

inline void check(std::int64_t rc, const char *what) {
    if (rc != 0) raise_core(rc, what);
}

/// Never stops answer_bytes after its first call.
struct never_stop {
    constexpr bool operator()() const noexcept { return false; }
};

/// THE ONE READER OF THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h: *length written first, always; buf NULL asks the
/// length; a short buffer refused, nothing written). `call(buf, cap, &length)` twice: the length, then the bytes into
/// `out` (a std::string's text or a byte vector's blob, its NUL dropped). `stop()` read after the first call ends the
/// read with `out` empty (a notice past the end). Returns the first nonzero C return (nothing thrown), else 0. Once per
/// read (lane thin9-g1: the nine copies of the two calls, a class name, a field name, a format tag, a model file, a
/// state blob, two warning loops, merged).
template <class Out, class Call, class Stop = never_stop>
inline std::int64_t answer_bytes(Out &out, const Call &call, const Stop &stop = Stop()) {
    std::int64_t length = 0;
    std::int64_t rc = call(nullptr, std::int64_t{0}, &length);
    out.clear();
    if (rc != 0 || stop()) return rc;
    out.resize(static_cast<std::size_t>(length < 0 ? 0 : length) + 1);
    rc = call(out.data(), length + 1, &length);
    out.resize(rc != 0 ? 0 : static_cast<std::size_t>(length < 0 ? 0 : length));
    return rc;
}

/// answer_bytes, a refusal thrown in the core's words.
template <class Out = std::string, class Call>
inline Out answer(const Call &call, const char *what) {
    Out out;
    check(answer_bytes(out, call), what);
    return out;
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
/// rank as mojolearn_estimator_method_output answers it (-1 the estimator itself, 0 a number, 2 a rows x width matrix
/// for a method of one rows output, a vector being width 1; a named output's own rank). No output size: the core
/// answers it for each call (mojolearn_member_outputs).
struct Method {
    std::int64_t op;
    std::int64_t fit_output;
    std::int64_t inputs;
    std::int64_t output;
    std::int64_t query;
    std::int64_t role;
    std::int64_t rank;
};

/// An output's rows and columns as the core answers them (mojolearn_member_call_form, lane behind-c-a E2).
struct Extent {
    std::int64_t rows;
    std::int64_t cols;
    std::int64_t dtype = -1;  // adapters4 (genfix4 G4-4): the presented dtype (the model's own for a float64 model)
    // MOJOLEARN_CALL_FORM_RESULT for a call asked WITH keywords (the spherical transforms' pairs=true: the core forms a
    // keyword-sized answer so, mojolearn_member_call_form): read from the call's RESULT (call_rows_any). (Deleted, lane
    // behind-c-a E2: `keyword_sized`, this adapter's own test of MOJOLEARN_CALL_FORM_KEYWORDS against the keywords.)
    bool result = false;
    std::int64_t check = 0;
};

class Pack;

/// One column of the core verify's report or coverage listing (ABI 12, lane CORE-VERIFY): a TEXT field's values or an
/// int64 field's words.
struct VerifyColumn {
    std::vector<std::string> texts;
    std::vector<std::int64_t> ints;
};

/// The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the core's words).
/// Once per verify call that names a test.
inline std::int64_t verify_lane(const std::string &test) {
    check_library();
    std::int64_t lane = 0;
    check(mojolearn_verify_find(test.c_str(), &lane), "verify_find");
    return lane;
}

/// THE CORE VERIFY (ABI 12, lane CORE-VERIFY): mojolearn_verify_run over lane `lane` with `flags` or,
/// with `coverage`, mojolearn_verify_coverage (the core holds its process-wide lock for the whole run); the RESULT's
/// `fields` (the manifest's names, passed by the
/// generated mojolearn::verify) read once each by name, the RESULT freed on every path. The core compares and hashes;
/// this reads.
inline std::vector<VerifyColumn> verify_columns(bool coverage, std::int64_t flags, std::int64_t lane,
                                                const std::vector<const char *> &fields) {
    check_library();
    std::int64_t result = 0;
    if (coverage) {
        check(mojolearn_verify_coverage(&result), "verify_coverage");
    } else {
        // `lane`: the generated verify's (the manifest's verify_all, or the lane verify_lane answered)
        check(mojolearn_verify_run(lane, flags, &result), "verify_run");
    }
    struct Freed {
        std::int64_t handle;
        ~Freed() { (void)mojolearn_result_free(handle); }
    } freed{result};
    // (lane fields-form: the RESULT's one read; a listed TEXT or int64 column copied from its stored bytes, no call; a
    // column the read does not list, or of another stored dtype, read by name as before)
    ResultRead read;
    check(read.read(result), "result_read");
    std::vector<VerifyColumn> out;
    for (const char *name : fields) {
        const std::int64_t k = read.index_of(name);
        if (k >= 0 && (read.at(k)[1] == MOJOLEARN_DTYPE_TEXT || read.at(k)[1] == MOJOLEARN_DTYPE_I64)) {
            VerifyColumn column;
            const std::int64_t stored = std::max<std::int64_t>(read.at(k)[11], 0);
            if (read.at(k)[1] == MOJOLEARN_DTYPE_TEXT) {
                std::string raw(static_cast<std::size_t>(stored), '\0');
                if (stored > 0) read.copy_to(k, &raw[0], stored);
                std::size_t at = 0;
                while (at < raw.size()) {
                    std::size_t end = raw.find('\0', at);
                    if (end == std::string::npos) end = raw.size();
                    column.texts.emplace_back(raw, at, end - at);
                    at = end + 1;
                }
            } else {
                column.ints.assign(static_cast<std::size_t>(stored / 8), 0);
                if (stored >= 8) read.copy_to(k, column.ints.data(), static_cast<std::int64_t>(column.ints.size() * 8));
            }
            out.push_back(std::move(column));
            continue;
        }
        std::int64_t rows = 0, cols = 0, dtype = -1;
        check(mojolearn_result_get(result, name, nullptr, 0, -1, &rows, &cols, &dtype), "result_get");
        VerifyColumn column;
        if (dtype == MOJOLEARN_DTYPE_TEXT) {
            // rows NUL-ended values back to back, cols their byte count: copied as stored, split at the NULs
            std::string raw(static_cast<std::size_t>(cols > 0 ? cols : 0), '\0');
            if (cols > 0) check(mojolearn_result_get(result, name, &raw[0], cols, -1, &rows, &cols, &dtype), "result_get");
            std::size_t at = 0;
            while (at < raw.size()) {
                std::size_t end = raw.find('\0', at);
                if (end == std::string::npos) end = raw.size();
                column.texts.emplace_back(raw, at, end - at);
                at = end + 1;
            }
        } else {
            column.ints.assign(static_cast<std::size_t>(rows > 0 ? rows : 0), 0);
            if (rows > 0)
                check(mojolearn_result_get(result, name, column.ints.data(), rows * 8, MOJOLEARN_DTYPE_I64, &rows, &cols,
                                           &dtype),
                      "result_get");
        }
        out.push_back(std::move(column));
    }
    return out;
}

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

    // A view of a TEMPORARY vector or array would dangle as soon as the statement ends: refused at compile time. (An
    // Input, the generated methods' parameter, may be made from a temporary: it lives for the call only and is never
    // stored by the runtime or the core: capi/mojolearn_core.h "BORROWED FOR THE CALL ONLY".)
    template <class U, class A>
    MatrixView(std::vector<U, A> &&) = delete;
    template <class U, class A>
    MatrixView(std::vector<U, A> &&, std::int64_t, std::int64_t, Layout = Layout::row_major) = delete;
    template <class U, std::size_t N>
    MatrixView(std::array<U, N> &&) = delete;
    template <class U, std::size_t N>
    MatrixView(std::array<U, N> &&, std::int64_t, std::int64_t, Layout = Layout::row_major) = delete;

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

    template <class U>
    MatrixView(Matrix<U> &&) = delete;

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
    static_assert(detail::is_matrix_element_v<T> && !std::is_const_v<T>,
                  "a Matrix holds float, double, int32 or int64 elements (or uint8: a bool attribute's bytes)");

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

    MatrixView<T> view() & noexcept { return MatrixView<T>(*this); }
    MatrixView<const T> view() const & noexcept { return MatrixView<const T>(*this); }
    /// A view of a temporary Matrix would dangle at the end of the statement: refused at compile time.
    void view() && = delete;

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

/// The text labels a classifier answers (predict_text): the texts themselves, one per row, as a
/// std::vector<std::string>; those of a fit on SEVERAL OUTPUTS are rows() x cols() texts, row by row, label (i, j) by
/// operator(), as a Matrix holds the numeric ones. Given back as a y (a score), its extents go with it.
class LabelMatrix : public std::vector<std::string> {
public:
    LabelMatrix() = default;
    explicit LabelMatrix(std::vector<std::string> labels, std::int64_t cols = 1)
        : std::vector<std::string>(std::move(labels)), cols_(cols > 0 ? cols : 1) {}

    std::int64_t rows() const noexcept { return static_cast<std::int64_t>(size()) / cols_; }
    /// The labels of one row: 1, or the outputs of the fit.
    std::int64_t cols() const noexcept { return cols_; }
    /// Label (i, j) (no bounds check).
    const std::string &operator()(std::int64_t i, std::int64_t j) const noexcept {
        return (*this)[static_cast<std::size_t>(i * cols_ + j)];
    }

private:
    std::int64_t cols_ = 1;
};

/// A classifier's TEXT class labels as the core takes them (capi/mojolearn_core.h "THE LABELS RULE"): the values'
/// UTF-8 bytes in ONE buffer, each followed by a NUL byte, packed once here (the one copy a language holding its strings
/// elsewhere makes). Nothing is sorted or encoded here: the core sorts them as Python sorts str (by code point) and
/// keeps classes_. Pack them once yourself when the same labels go to several calls (fit, then score); a
/// std::vector<std::string> given as a y is packed for that call. A list of strings holds neither a missing label nor a
/// value of another type, so the core's marks for them (MOJOLEARN_TEXT_NA, MOJOLEARN_TEXT_MIXED: one leading byte
/// 0xFF / 0xFE, never valid UTF-8) are never written here.
class TextLabels {
public:
    TextLabels() = default;
    TextLabels(const std::vector<std::string> &labels) { pack(labels.begin(), labels.end(), labels.size()); }
    TextLabels(const std::vector<std::string_view> &labels) { pack(labels.begin(), labels.end(), labels.size()); }
    /// The labels a predict_text answered, with their extents when they are of several outputs.
    TextLabels(const LabelMatrix &labels) {
        pack(labels.begin(), labels.end(), labels.size(), labels.cols() > 1 ? labels.rows() : -1, labels.cols());
    }
    TextLabels(std::initializer_list<std::string_view> labels) { pack(labels.begin(), labels.end(), labels.size()); }

    /// The labels of SEVERAL OUTPUTS: a row-major rows x cols matrix of texts, one column per output, packed as one
    /// output's are; the core encodes each output's classes. A count that is not rows x cols is refused.
    static TextLabels matrix(const std::vector<std::string> &labels, std::int64_t rows, std::int64_t cols) {
        if (rows < 0 || cols < 0 || detail::checked_count(rows, cols) != static_cast<std::int64_t>(labels.size())) {
            throw Error("ValueError: mojolearn: " + std::to_string(labels.size()) + " labels are not a " +
                        std::to_string(rows) + " x " + std::to_string(cols) + " matrix");
        }
        TextLabels made;
        made.pack(labels.begin(), labels.end(), labels.size(), rows, cols);
        return made;
    }

    /// The number of rows (of labels, for one output).
    std::int64_t size() const noexcept { return packed_ ? packed_->words.extent0 : 0; }
    /// The rank of the labels: 1, or 2 for those of `matrix`, with cols() labels a row.
    int rank() const noexcept { return packed_ ? static_cast<int>(packed_->words.rank) : 1; }
    std::int64_t cols() const noexcept { return rank() == 2 ? packed_->words.extent1 : 1; }
    /// The packed buffer: every label's bytes and its NUL, one after the other.
    const char *data() const noexcept { return packed_ ? packed_->bytes.data() : ""; }
    std::int64_t bytes() const noexcept { return packed_ ? packed_->words.count : 0; }
    /// The buffer's `mojolearn_strided` with its byte count (the header's "DESCRIBED TEXTS"), by which the core refuses
    /// a label holding a NUL character; it lives as long as this value or a copy of it.
    const mojolearn_strided *described() const noexcept {
        static const mojolearn_strided none = detail::describe("", MOJOLEARN_DTYPE_TEXT, 1, no_values, nullptr, 1);
        return packed_ ? &packed_->words : &none;
    }

private:
    static constexpr std::int64_t no_values[1] = {0};
    // the buffer and its description, never changed once packed: copies of a TextLabels share it, so its address holds
    struct Packed {
        std::string bytes;
        mojolearn_strided words{};
    };

    /// `n` labels as rank 1, or as rank 2 [rows, cols] when `rows` is given (not negative).
    template <class It>
    void pack(It first, It last, std::size_t n, std::int64_t rows = -1, std::int64_t cols = 1) {
        auto p = std::make_shared<Packed>();
        std::size_t total = 0;
        for (It it = first; it != last; ++it) total += std::string_view(*it).size() + 1;
        p->bytes.reserve(total);
        for (It it = first; it != last; ++it) {
            const std::string_view label(*it);
            p->bytes.append(label.data(), label.size());
            p->bytes.push_back('\0');
        }
        const std::int64_t extents[2] = {rows >= 0 ? rows : static_cast<std::int64_t>(n), cols};
        p->words = detail::describe(p->bytes.data(), MOJOLEARN_DTYPE_TEXT, rows >= 0 ? 2 : 1, extents, nullptr, 1);
        p->words.count = static_cast<std::int64_t>(p->bytes.size());
        packed_ = std::move(p);
    }

    std::shared_ptr<const Packed> packed_;
};

/// A SPARSE MATRIX as the core takes it (capi/mojolearn_core.h `mojolearn_sparse`, ABI 10 decision (g)): the caller's
/// CSR, CSC or COO arrays, BORROWED (never copied here or by the core's input cast), in their own element and index
/// types; the logical matrix is rows x cols (samples x features). Nothing is checked or sorted here: the core checks the
/// bounds and, unless `canonical` promises it, the ascending order. Today the core takes one at UMAP's fit with
/// metric='precomputed' and refuses it in words elsewhere.
class SparseMatrix {
public:
    /// CSR: indptr (rows + 1 offsets), indices (nnz column numbers), data (nnz values; nullptr: every stored value is 1).
    template <class V, class I>
    static SparseMatrix csr(std::int64_t rows, std::int64_t cols, const V *data, const I *indices, const I *indptr,
                            std::int64_t nnz, bool canonical = false) {
        return make(MOJOLEARN_SPARSE_CSR, rows, cols, data, indices, indptr, nnz, canonical);
    }

    /// CSC: indptr (cols + 1 offsets), indices (nnz row numbers), data (nnz values; nullptr: every value is 1).
    template <class V, class I>
    static SparseMatrix csc(std::int64_t rows, std::int64_t cols, const V *data, const I *indices, const I *indptr,
                            std::int64_t nnz, bool canonical = false) {
        return make(MOJOLEARN_SPARSE_CSC, rows, cols, data, indices, indptr, nnz, canonical);
    }

    /// COO: nnz triplets (row[k], col[k], data[k]; data nullptr: every value is 1).
    template <class V, class I>
    static SparseMatrix coo(std::int64_t rows, std::int64_t cols, const V *data, const I *row, const I *col,
                            std::int64_t nnz) {
        return make(MOJOLEARN_SPARSE_COO, rows, cols, data, col, row, nnz, false);
    }

    /// PATTERN matrices (data NULL: every stored value is 1, capi/mojolearn_core.h `mojolearn_sparse` `data`): a literal
    /// nullptr gives the value template no type to deduce, so these overloads take it (audit-a3-cpp; the descriptor's
    /// data_dtype is then F32, unread by the core).
    template <class I>
    static SparseMatrix csr(std::int64_t rows, std::int64_t cols, std::nullptr_t, const I *indices, const I *indptr,
                            std::int64_t nnz, bool canonical = false) {
        return make(MOJOLEARN_SPARSE_CSR, rows, cols, static_cast<const float *>(nullptr), indices, indptr, nnz,
                    canonical);
    }

    template <class I>
    static SparseMatrix csc(std::int64_t rows, std::int64_t cols, std::nullptr_t, const I *indices, const I *indptr,
                            std::int64_t nnz, bool canonical = false) {
        return make(MOJOLEARN_SPARSE_CSC, rows, cols, static_cast<const float *>(nullptr), indices, indptr, nnz,
                    canonical);
    }

    template <class I>
    static SparseMatrix coo(std::int64_t rows, std::int64_t cols, std::nullptr_t, const I *row, const I *col,
                            std::int64_t nnz) {
        return make(MOJOLEARN_SPARSE_COO, rows, cols, static_cast<const float *>(nullptr), col, row, nnz, false);
    }

    /// CSR over the parts of an answer (AnyArray, defined below), each in the dtype the core gave it.
    template <class Part>
    static SparseMatrix parts(std::int64_t rows, std::int64_t cols, const Part &data, const Part &indices,
                              const Part &indptr) {
        SparseMatrix s;
        s.d_.layout = MOJOLEARN_SPARSE_CSR;
        s.d_.rows = rows;
        s.d_.cols = cols;
        s.d_.nnz = indices.size();
        s.d_.data = data.raw();
        s.d_.data_dtype = data.dtype();
        s.d_.indices = indices.raw();
        s.d_.index_dtype = indices.dtype();
        s.d_.pointers = indptr.raw();
        s.d_.pointer_dtype = indptr.dtype();
        return s;
    }

    /// The same arrays counted from 1 (Julia, Fortran).
    SparseMatrix &one_based() noexcept {
        d_.flags |= MOJOLEARN_SPARSE_ONE_BASED;
        return *this;
    }

    std::int64_t rows() const noexcept { return d_.rows; }
    std::int64_t cols() const noexcept { return d_.cols; }
    std::int64_t nnz() const noexcept { return d_.nnz; }
    /// The descriptor the core reads (its pointers are the caller's arrays).
    const mojolearn_sparse &descriptor() const noexcept { return d_; }

private:
    template <class V, class I>
    static SparseMatrix make(std::int64_t layout, std::int64_t rows, std::int64_t cols, const V *data,
                             const I *indices, const I *pointers, std::int64_t nnz, bool canonical) {
        static_assert(detail::is_element_v<V>, "sparse values are float, double, int32 or int64");
        static_assert(detail::dtype_word<I>() == MOJOLEARN_DTYPE_I32 || detail::dtype_word<I>() == MOJOLEARN_DTYPE_I64,
                      "sparse indices and pointers are int32 or int64");
        // a negative shape or entry count goes over as given: the core refuses it in words
        // (src/core/sparse_admit.mojo `_desc_read`, src/core/member_csr_input.mojo)
        SparseMatrix s;
        s.d_.layout = layout;
        s.d_.rows = rows;
        s.d_.cols = cols;
        s.d_.nnz = nnz;
        s.d_.data = data;
        s.d_.data_dtype = detail::dtype_word<V>();
        s.d_.indices = indices;
        s.d_.index_dtype = detail::dtype_word<I>();
        s.d_.pointers = pointers;
        s.d_.pointer_dtype = detail::dtype_word<I>();
        s.d_.flags = canonical ? MOJOLEARN_SPARSE_CANONICAL : 0;
        s.d_.reserved = 0;
        return s;
    }

    mojolearn_sparse d_{};
};

// ---- THE TABLE X (lane forms-c, ABI 15; capi/mojolearn_core.h "A TABLE X", plan.py TABLE_FORM) -----------------------

namespace detail {

/// The MOJOLEARN_DTYPE_* of a categorical column's code type (int8 .. int64, uint8 .. uint64), -1 for another type.
template <class C>
constexpr std::int64_t code_dtype() noexcept {
    using U = std::remove_cv_t<C>;
    if constexpr (!std::is_integral_v<U> || std::is_same_v<U, bool>) {
        return -1;
    } else if constexpr (std::is_signed_v<U>) {
        return sizeof(U) == 1 ? MOJOLEARN_DTYPE_I8
               : sizeof(U) == 2 ? MOJOLEARN_DTYPE_I16
               : sizeof(U) == 4 ? MOJOLEARN_DTYPE_I32
               : sizeof(U) == 8 ? MOJOLEARN_DTYPE_I64
                                : -1;
    } else {
        return sizeof(U) == 1 ? MOJOLEARN_DTYPE_U8
               : sizeof(U) == 2 ? MOJOLEARN_DTYPE_U16
               : sizeof(U) == 4 ? MOJOLEARN_DTYPE_U32
               : sizeof(U) == 8 ? MOJOLEARN_DTYPE_U64
                                : -1;
    }
}

/// A rank-1 strided descriptor over `rows` elements of `dtype` (`size` bytes each) at `data` (header
/// `mojolearn_strided`): the caller's buffer by pointer, nothing copied.
inline mojolearn_strided rank1(const void *data, std::int64_t rows, std::int64_t dtype, std::int64_t size) noexcept {
    static const std::int64_t empty = 0;  // a 0-row piece's non-NULL address (never read)
    return describe(rows > 0 && data != nullptr ? data : &empty, dtype, 1, &rows, &size);
}

} // namespace detail

class Table;

/// lane interchange: a DLPack tensor's deleter, called once by the core (after the last call that reads it; `versioned`
/// for a DLManagedTensorVersioned).
inline void dlpack_free(void *managed, bool versioned = false) noexcept {
    (void)mojolearn_dlpack_free(managed, versioned ? MOJOLEARN_DLPACK_VERSIONED : 0);
}

/// lane w687 (task L4 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 1): THE DLPACK STANDARD'S
/// STRUCTS, declared here under the standard's own layout (dlpack.h, DLPack 0.8 / 1.x) so this header needs no
/// dependency. They live in namespace mojolearn::dl, so a program that also includes dlpack.h has both: a
/// `::DLManagedTensor *` is the same bytes as a `dl::DLManagedTensor *` (static_cast through `void *`).
namespace dl {
struct DLDevice {
    std::int32_t device_type;  // kDLCPU 1, kDLCUDA 2, kDLCUDAHost 3, kDLROCM 10, ...
    std::int32_t device_id;
};
struct DLDataType {
    std::uint8_t code;
    std::uint8_t bits;
    std::uint16_t lanes;
};
struct DLTensor {
    void *data;
    DLDevice device;
    std::int32_t ndim;
    DLDataType dtype;
    std::int64_t *shape;
    std::int64_t *strides;  // in elements; NULL: compact C order
    std::uint64_t byte_offset;
};
struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(DLManagedTensor *self);
};
struct DLPackVersion {
    std::uint32_t major;
    std::uint32_t minor;
};
struct DLManagedTensorVersioned {
    DLPackVersion version;
    void *manager_ctx;
    void (*deleter)(DLManagedTensorVersioned *self);
    std::uint64_t flags;
    DLTensor dl_tensor;
};
}  // namespace dl

/// lane w687 (L4): THE OWNER OF ONE DLPACK MANAGED TENSOR, move-only. It is how a tensor crosses this adapter in both
/// directions:
///   - IN: wrap a producer's export (PyTorch C++ `at::toDLPack(t)`, CuPy, CUDA, any DLPack producer) and pass
///     `Input::dlpack(owner)` where an array goes: the tensor itself (MOJOLEARN_LAYOUT_DLPACK), which the core describes
///     once per call at the call's entry and forgets when the call returns (a host tensor by pointer, a CUDA / ROCm
///     tensor device to device in a Program's run). The owner calls the tensor's deleter EXACTLY ONCE when it is
///     destroyed, on every path, exceptions included (RAII; the core never calls it); the same owner may be lent to any
///     number of calls. Keep the owner alive until the last call that reads it returns.
///   - OUT: a device output of a Program's run (`run_torch` on device tensors: the RESULT fields output0, output1, ...
///     that live on the device) is exported by the core (mojolearn_result_dlpack, kDLCUDA / kDLROCM, writable, no copy)
///     and handed out as an owner: `outputs.take_dlpack("output0")`. Its deleter releases the core's device memory.
///   - TO A FRAMEWORK: `release()` gives the raw `DLManagedTensor *` to a consumer (`at::fromDLPack`, CuPy's
///     fromDlpack) and disarms this owner: DLPack's consume-once rule, the consumer then calls the deleter. `get()`
///     only looks.
/// SYNCHRONIZATION: give the run the producer's stream (its `stream` keyword, a CUstream / hipStream_t as an integer:
/// the core makes its queue wait on that stream before it reads), or synchronize the producer first and give 0. The
/// core synchronizes its own queue after its last copy, so an output is complete when the call returns. Nothing here
/// sleeps or polls.
class DLPackTensor {
public:
    DLPackTensor() noexcept = default;
    /// Owns `managed` (`versioned`: a DLManagedTensorVersioned, DLPack 1.x).
    DLPackTensor(void *managed, bool versioned) noexcept : managed_(managed), versioned_(versioned) {}
    explicit DLPackTensor(dl::DLManagedTensor *managed) noexcept : managed_(managed), versioned_(false) {}
    explicit DLPackTensor(dl::DLManagedTensorVersioned *managed) noexcept : managed_(managed), versioned_(true) {}
    DLPackTensor(const DLPackTensor &) = delete;
    DLPackTensor &operator=(const DLPackTensor &) = delete;
    DLPackTensor(DLPackTensor &&other) noexcept
        : managed_(std::exchange(other.managed_, nullptr)), versioned_(other.versioned_) {}
    DLPackTensor &operator=(DLPackTensor &&other) noexcept {
        if (this != &other) {
            reset();
            managed_ = std::exchange(other.managed_, nullptr);
            versioned_ = other.versioned_;
        }
        return *this;
    }
    ~DLPackTensor() { reset(); }

    /// The managed tensor (still owned here), NULL when empty or released.
    void *get() const noexcept { return managed_; }
    bool versioned() const noexcept { return versioned_; }
    explicit operator bool() const noexcept { return managed_ != nullptr; }
    /// The tensor's DLTensor (NULL when empty): its device, dtype, shape and data, as the producer wrote them.
    const dl::DLTensor *tensor() const noexcept {
        if (managed_ == nullptr) return nullptr;
        return versioned_ ? &static_cast<const dl::DLManagedTensorVersioned *>(managed_)->dl_tensor
                          : &static_cast<const dl::DLManagedTensor *>(managed_)->dl_tensor;
    }
    /// Hands the managed tensor to a DLPack consumer and disarms this owner (the consumer calls its deleter once).
    void *release() noexcept { return std::exchange(managed_, nullptr); }
    /// Calls the deleter now (once); the owner is empty after.
    void reset() noexcept {
        if (managed_ != nullptr) dlpack_free(std::exchange(managed_, nullptr), versioned_);
    }

private:
    void *managed_ = nullptr;
    bool versioned_ = false;
};

/// lane interchange: an Arrow C data interface array's and schema's release callbacks, once each (either may be NULL;
/// a released struct's release is NULL, so a second call does nothing).
inline void arrow_release(void *array, void *schema) noexcept { (void)mojolearn_arrow_release(array, schema); }

/// One column of a Table (a std::variant of the three forms): numbers lent by pointer, texts with missing values laid
/// out ONCE as one CELLS piece, or a categorical by its codes (lent by pointer) and its categories (one texts or numbers
/// column). A column made from a std::vector borrows it: the vector outlives the Table (a temporary is refused at
/// compile time).
class TableColumn {
public:
    /// Numbers (float, double, int32, int64), lent by pointer as a rank-1 `mojolearn_strided` (no copy; the core
    /// converts once).
    template <class T, detail::if_element<T> = 0>
    static TableColumn numbers(const T *data, std::int64_t rows) {
        detail::check_view(data, rows, 1);
        return TableColumn(Lent{data, rows, detail::dtype_word<T>(), static_cast<std::int64_t>(sizeof(T))});
    }

    template <class T, class A, detail::if_element<T> = 0>
    static TableColumn numbers(const std::vector<T, A> &v) {
        return numbers(v.data(), static_cast<std::int64_t>(v.size()));
    }

    template <class T, class A>
    static TableColumn numbers(std::vector<T, A> &&) = delete;

    /// Texts; `missing` (empty: none) marks the rows whose value is missing (the missing category, Python's None).
    /// Laid out ONCE here as one CELLS piece: a tag per row (MOJOLEARN_CELL_TEXT / _NONE), a word per row (0), the
    /// texts' bytes back to back, rows + 1 offsets. The bytes go as they are (UTF-8 expected).
    static TableColumn texts(const std::vector<std::string> &values, const std::vector<bool> &missing = {}) {
        if (!missing.empty() && missing.size() != values.size()) {
            throw Error("ValueError: mojolearn: a texts column of " + std::to_string(values.size()) + " values has " +
                        std::to_string(missing.size()) + " missing marks");
        }
        const std::size_t n = values.size();
        Cells c;
        std::size_t size = 0;
        for (const std::string &s : values) size += s.size();
        c.tags.assign(std::max<std::size_t>(n, 1), static_cast<std::uint8_t>(MOJOLEARN_CELL_NONE));
        c.words.assign(std::max<std::size_t>(n, 1), 0);
        c.text.reserve(std::max<std::size_t>(size, 1));
        c.offsets.assign(n + 1, 0);
        for (std::size_t r = 0; r < n; ++r) {  // driver-loop: over the column's cells, the one layout (CELLS)
            if (missing.empty() || !missing[r]) {
                c.tags[r] = static_cast<std::uint8_t>(MOJOLEARN_CELL_TEXT);
                c.text.append(values[r]);
            }
            c.offsets[r + 1] = static_cast<std::int64_t>(c.text.size());
        }
        if (c.text.empty()) c.text.push_back('\0');
        return TableColumn(std::move(c));
    }

    /// Texts, std::nullopt the missing category.
    static TableColumn texts(const std::vector<std::optional<std::string>> &values) {
        std::vector<std::string> given(values.size());
        std::vector<bool> missing(values.size(), false);
        for (std::size_t r = 0; r < values.size(); ++r) {  // driver-loop: over the column's cells (moved once)
            if (values[r]) {
                given[r] = *values[r];
            } else {
                missing[r] = true;
            }
        }
        return texts(given, missing);
    }

    /// A categorical column: `rows` codes counting from 0 (a negative code is missing; `one_based`: from 1, 0 or below
    /// missing, MOJOLEARN_COLUMN_ONE_BASED) into `categories` (a texts or numbers column: the categories in code order),
    /// the codes lent by pointer as one CODES piece (no code is shifted here).
    template <class C, std::enable_if_t<(detail::code_dtype<C>() >= 0), int> = 0>
    static TableColumn categorical(const C *codes, std::int64_t rows, TableColumn categories, bool one_based = false) {
        detail::check_view(codes, rows, 1);
        if (categories.kind_.index() == 2) {
            throw Error("ValueError: mojolearn: a categorical column's categories are a categorical (give texts or "
                        "numbers)");
        }
        return TableColumn(Codes{Lent{codes, rows, detail::code_dtype<C>(), static_cast<std::int64_t>(sizeof(C))},
                                 one_based ? MOJOLEARN_COLUMN_ONE_BASED : 0,
                                 std::make_shared<TableColumn>(std::move(categories))});
    }

    template <class C, class A, std::enable_if_t<(detail::code_dtype<C>() >= 0), int> = 0>
    static TableColumn categorical(const std::vector<C, A> &codes, TableColumn categories, bool one_based = false) {
        return categorical(codes.data(), static_cast<std::int64_t>(codes.size()), std::move(categories), one_based);
    }

    template <class C, class A>
    static TableColumn categorical(std::vector<C, A> &&, TableColumn, bool = false) = delete;

    /// lane interchange (header "DLPACK AND THE ARROW C DATA INTERFACE"): ONE Arrow C data interface chunk (`struct
    /// ArrowArray *`, `struct ArrowSchema *` of its producer: Arrow C++'s ExportArray, DuckDB, Polars), passed through as
    /// a MOJOLEARN_COLUMN_ARROW piece. The core reads it: numbers by pointer where it can, a fixed-size list as a matrix,
    /// strings and dictionaries as GradientBoosting's categories, nulls by its rule. A Table of such columns is also taken
    /// as a y, a sample_weight or a function's array. Borrowed for the call; release both structs once afterwards
    /// (mojolearn::arrow_release).
    static TableColumn arrow(const void *array, const void *schema) {
        if (array == nullptr || schema == nullptr) {
            throw Error("ValueError: mojolearn: an Arrow column needs its ArrowArray and its ArrowSchema");
        }
        return TableColumn(Arrow{array, schema, *static_cast<const std::int64_t *>(array)});  // the length word
    }

    /// Its rows.
    std::int64_t rows() const noexcept {
        if (const Lent *l = std::get_if<Lent>(&kind_)) return l->rows;
        if (const Cells *c = std::get_if<Cells>(&kind_)) return static_cast<std::int64_t>(c->offsets.size()) - 1;
        if (const Arrow *a = std::get_if<Arrow>(&kind_)) return a->rows;
        return std::get<Codes>(kind_).codes.rows;
    }

private:
    friend class Table;
    struct Lent {
        const void *data;
        std::int64_t rows;
        std::int64_t dtype;
        std::int64_t size;
    };
    struct Cells {
        std::vector<std::uint8_t> tags;
        std::vector<std::int64_t> words;
        std::string text;
        std::vector<std::int64_t> offsets;
    };
    struct Codes {
        Lent codes;
        std::int64_t flags;
        std::shared_ptr<const TableColumn> categories;
    };

    struct Arrow {
        const void *array;
        const void *schema;
        std::int64_t rows;
    };

    explicit TableColumn(Lent l) : kind_(l) {}
    explicit TableColumn(Cells c) : kind_(std::move(c)) {}
    explicit TableColumn(Codes c) : kind_(std::move(c)) {}
    explicit TableColumn(Arrow a) : kind_(a) {}

    std::variant<Lent, Cells, Codes, Arrow> kind_;
};

/// THE TABLE X: an X whose columns are not all numbers (texts with missing values, categoricals), passed where X goes
/// (an Input converts from it) as ONE borrowed `mojolearn_table` with MOJOLEARN_X_TABLE in x_dtype, and as a fit's
/// eval_set X (a keyword array). Its descriptors are built once by the constructor and owned by the table; numbers and
/// codes stay the caller's buffers, texts the cells laid out once. LIFETIME: every piece is lent for the one call (the
/// table and the buffers it borrows outlive it; a temporary Table given to a call lives until the call returns); the
/// core copies what a fitted model keeps (the category map). Only GradientBoosting reads text and categorical columns
/// as categories (its cat_features); every other estimator reads a column whose values are all numbers (a categorical
/// of number categories, cells of numbers) as those numbers and refuses any other column in words. Move-only (its pieces point
/// into its own storage). Nothing here encodes, sorts, hashes, parses or shifts a value or a code.
class Table {
public:
    /// The table of `rows` samples and these columns (X's column order). A column of other rows is refused in words.
    Table(std::int64_t rows, std::vector<TableColumn> columns) : columns_(std::move(columns)) {
        if (rows < 0 || columns_.empty()) {
            throw Error("ValueError: mojolearn: a table of " + std::to_string(rows) + " rows and " +
                        std::to_string(columns_.size()) + " columns");
        }
        pieces_.reserve(columns_.size());
        for (std::size_t j = 0; j < columns_.size(); ++j) {  // driver-loop: over the table's columns (one each)
            if (columns_[j].rows() != rows) {
                throw Error("ValueError: mojolearn: table column " + std::to_string(j) + " holds " +
                            std::to_string(columns_[j].rows()) + " rows; the table has " + std::to_string(rows));
            }
            pieces_.push_back(piece(columns_[j], static_cast<std::int64_t>(j)));
        }
        table_.rows = rows;
        table_.cols = static_cast<std::int64_t>(columns_.size());
        table_.n_pieces = static_cast<std::int64_t>(pieces_.size());
        table_.pieces = pieces_.data();
        table_.flags = 0;
        table_.reserved = 0;
    }

    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;
    Table(Table &&) noexcept = default;  // the vectors' storage moves with them: every pointer stays valid
    Table &operator=(Table &&) noexcept = default;

    std::int64_t rows() const noexcept { return table_.rows; }
    std::int64_t cols() const noexcept { return table_.cols; }
    /// The descriptor the core reads.
    const mojolearn_table &descriptor() const noexcept { return table_; }

private:
    mojolearn_column piece(const TableColumn &c, std::int64_t feature) {
        mojolearn_column p{};
        p.feature = feature;
        p.rows = c.rows();
        if (const TableColumn::Lent *l = std::get_if<TableColumn::Lent>(&c.kind_)) {
            descs_.push_back(std::make_unique<mojolearn_strided>(detail::rank1(l->data, l->rows, l->dtype, l->size)));
            p.kind = MOJOLEARN_COLUMN_NUMBERS;
            p.data = descs_.back().get();
        } else if (const TableColumn::Arrow *a = std::get_if<TableColumn::Arrow>(&c.kind_)) {
            p.kind = MOJOLEARN_COLUMN_ARROW;  // lane interchange: the producer's structs, passed through
            p.data = a->array;
            p.aux = a->schema;
        } else if (const TableColumn::Cells *t = std::get_if<TableColumn::Cells>(&c.kind_)) {
            p.kind = MOJOLEARN_COLUMN_CELLS;
            p.data = t->tags.data();
            p.aux = t->words.data();
            p.text = t->text.data();
            p.offsets = t->offsets.data();
        } else {
            const TableColumn::Codes &k = std::get<TableColumn::Codes>(c.kind_);
            blocks_.push_back(std::make_unique<mojolearn_column>(piece(*k.categories, feature)));
            descs_.push_back(
                std::make_unique<mojolearn_strided>(detail::rank1(k.codes.data, k.codes.rows, k.codes.dtype, k.codes.size)));
            p.kind = MOJOLEARN_COLUMN_CODES;
            p.flags = k.flags;
            p.data = descs_.back().get();
            p.aux = blocks_.back().get();
            p.count = 1;
        }
        return p;
    }

    std::vector<TableColumn> columns_;
    // the descriptors, at stable heap addresses the pieces point at
    std::vector<std::unique_ptr<mojolearn_strided>> descs_;
    std::vector<std::unique_ptr<mojolearn_column>> blocks_;
    std::vector<mojolearn_column> pieces_;
    mojolearn_table table_{};
};

namespace detail {
struct Beside;  // (what goes with an array, below: Input::with_beside)
} // namespace detail

/// A read-only array handed to the core BY VIEW (never copied here): its pointer, its element type, its extents (rank 0
/// to 8; X, y and weights are rank 1 or 2) and its layout. Converts implicitly from a MatrixView, a Matrix, a std::vector
/// (rank 1), a std::array (rank 1) and a std::span (rank 1, C++20); a raw pointer takes its shape. A classifier's text
/// labels (a y) convert from TextLabels (viewed) or a std::vector of std::string / std::string_view (packed once into a
/// buffer this Input keeps). A default Input is an absent one (an optional y or sample_weight not given).
class Input {
public:
    Input() noexcept = default;

    /// A sparse X, viewed (the SparseMatrix and its arrays outlive the call): the core's descriptor is passed where the
    /// dense pointer goes, with x_dtype MOJOLEARN_LAYOUT_SPARSE and the logical rows x cols (capi/mojolearn_core.h
    /// `mojolearn_sparse`). A method that takes no sparse X refuses it in the core's words.
    Input(const SparseMatrix &s) noexcept
        : data_(&s.descriptor()), dtype_(MOJOLEARN_LAYOUT_SPARSE), rank_(2) {
        shape_[0] = s.rows();
        shape_[1] = s.cols();
    }

    /// THE TABLE X (lane forms-c), viewed (the Table outlives the call): its descriptor where X goes, x_dtype
    /// MOJOLEARN_X_TABLE, rank 2 rows x cols (capi/mojolearn_core.h "A TABLE X"); also a fit's eval_set X as a keyword
    /// array. A method whose X is not a matrix of rows refuses it in the core's words.
    Input(const Table &t) noexcept : data_(&t.descriptor()), dtype_(MOJOLEARN_X_TABLE), rank_(2) {
        shape_[0] = t.rows();
        shape_[1] = t.cols();
    }

    /// Text class labels, viewed (the TextLabels outlives the call): a TEXT y of labels.size() values, or of
    /// labels.size() rows x labels.cols() outputs (TextLabels::matrix).
    Input(const TextLabels &labels) noexcept
        : data_(labels.described()), dtype_(MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_DTYPE_TEXT), rank_(labels.rank()) {
        shape_[0] = labels.size();
        if (labels.rank() == 2) shape_[1] = labels.cols();
    }

    /// Text class labels, packed ONCE into one buffer this Input owns for the call. (make_shared of the non-const
    /// type: std::allocator<const T>, which make_shared<const T> would need, is not portable: libc++ removed it.)
    Input(const std::vector<std::string> &labels)
        : Input(std::shared_ptr<const TextLabels>(std::make_shared<TextLabels>(labels))) {}
    Input(const LabelMatrix &labels)
        : Input(std::shared_ptr<const TextLabels>(std::make_shared<TextLabels>(labels))) {}
    Input(const std::vector<std::string_view> &labels)
        : Input(std::shared_ptr<const TextLabels>(std::make_shared<TextLabels>(labels))) {}

    template <class T, detail::if_element<T> = 0>
    Input(const T *data, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : data_(data), dtype_(detail::dtype_word<T>()), rank_(2), layout_(layout) {
        detail::check_view(data, rows, cols);
        shape_[0] = rows;
        shape_[1] = cols;
    }

    /// An array of any rank (0 .. MOJOLEARN_FUNCTION_RANK_MAX), row-major (column-major is a rank-2 layout only), of any
    /// function element type (detail::array_dtype: the model elements, and std::uint8_t, std::uint32_t, std::int8_t,
    /// std::complex<float>, std::complex<double>; ABI 11). A method that does not take the type refuses it in words.
    template <class T, detail::if_array_element<T> = 0>
    Input(const T *data, std::initializer_list<std::int64_t> shape, Layout layout = Layout::row_major)
        : data_(data), dtype_(detail::array_dtype<T>()), rank_(static_cast<std::int64_t>(shape.size())), layout_(layout) {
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

    /// The same, with the extents given at run time (a shape read from data: rank 0 .. MOJOLEARN_FUNCTION_RANK_MAX).
    template <class T, detail::if_array_element<T> = 0>
    static Input shaped(const T *data, const std::vector<std::int64_t> &shape) {
        if (shape.size() > static_cast<std::size_t>(MOJOLEARN_FUNCTION_RANK_MAX)) {
            throw Error("ValueError: mojolearn: an array has at most " + std::to_string(MOJOLEARN_FUNCTION_RANK_MAX) +
                        " axes, not " + std::to_string(shape.size()));
        }
        Input in;
        in.data_ = data;
        in.dtype_ = detail::array_dtype<T>();
        in.rank_ = static_cast<std::int64_t>(shape.size());
        std::int64_t count = 1;
        for (std::size_t k = 0; k < shape.size(); ++k) {
            count = detail::checked_count(count, shape[k]);
            in.shape_[k] = shape[k];
        }
        if (count > 0 && data == nullptr) {
            throw Error("ValueError: mojolearn: an array of " + std::to_string(count) + " elements has no data");
        }
        return in;
    }

    /// A TEXT array of a function (ABI 11: labels or names), VIEWED: `count` NUL-ended UTF-8 values back to back in
    /// `packed` (the caller's buffer outlives the call; TextLabels packs one), rank 1 [count]. Nothing is checked or
    /// copied here: the core finds the values by their NULs.
    static Input texts(const char *packed, std::int64_t count) {
        if (count < 0 || (count > 0 && packed == nullptr)) {
            throw Error("ValueError: mojolearn: a text array of " + std::to_string(count) + " values has no data");
        }
        Input in;
        in.data_ = packed;
        in.dtype_ = MOJOLEARN_DTYPE_TEXT;
        in.rank_ = 1;
        in.shape_[0] = count;
        return in;
    }

    /// A None ITEM of a function's array list: no array (NULL data, RANK 0: the core's one None form; an empty array
    /// of rank 1 is an array), SENT, so the core answers it in the list's words (signal.waverec's "a detail
    /// coefficient of None"); an absent Input elsewhere is "not given" and is not sent. The generated list loops send
    /// an absent item as this.
    static Input none_item() noexcept {
        Input in;
        in.rank_ = 0;
        return in;
    }

    /// lane forms-a: a row-major array of any MOJOLEARN_DTYPE_* word, VIEWED (an output passed on as an argument:
    /// read_smiles' record given to the fingerprints, detail::record_part); `shape` holds `rank` extents.
    static Input raw(const void *data, std::int64_t dtype, std::int64_t rank, const std::int64_t *shape) {
        if (rank < 0 || rank > static_cast<std::int64_t>(MOJOLEARN_FUNCTION_RANK_MAX)) {
            throw Error("ValueError: mojolearn: an array has at most " + std::to_string(MOJOLEARN_FUNCTION_RANK_MAX) +
                        " axes, not " + std::to_string(rank));
        }
        Input in;
        in.data_ = data;
        in.dtype_ = dtype;
        in.rank_ = rank;
        for (std::int64_t k = 0; k < rank; ++k) in.shape_[static_cast<std::size_t>(k)] = shape[k];
        return in;
    }

    template <class T>
    Input(MatrixView<T> v) noexcept
        : data_(v.data()), dtype_(detail::dtype_word<T>()), rank_(2), layout_(v.layout()) {
        shape_[0] = v.rows();
        shape_[1] = v.cols();
    }

    template <class T, detail::if_element<T> = 0>
    Input(const Matrix<T> &m) noexcept : data_(m.data()), dtype_(detail::dtype_word<T>()), rank_(2) {
        shape_[0] = m.rows();
        shape_[1] = m.cols();
    }

    template <class T, class A, detail::if_array_element<T> = 0>
    Input(const std::vector<T, A> &v) noexcept : data_(v.data()), dtype_(detail::array_dtype<T>()), rank_(1) {
        shape_[0] = static_cast<std::int64_t>(v.size());
    }

    template <class T, std::size_t N, detail::if_array_element<T> = 0>
    Input(const std::array<T, N> &a) noexcept : data_(a.data()), dtype_(detail::array_dtype<T>()), rank_(1) {
        shape_[0] = static_cast<std::int64_t>(N);
    }

    /// DATETIMES (ABI 11, a datetime X of a method whose X is "given": Prophet's ds): the time points converted ONCE
    /// into int64 nanoseconds since the epoch (MOJOLEARN_DTYPE_DATETIME_NS), held by this Input for the call; a vector
    /// of `rows` values (cols 0) or a row-major rows x cols matrix. An int64 array is never read as nanoseconds: only
    /// this form passes datetimes.
    template <class Clock, class Duration>
    static Input datetimes(const std::vector<std::chrono::time_point<Clock, Duration>> &values, std::int64_t cols = 0) {
        auto ns = std::make_shared<std::vector<std::int64_t>>();
        ns->reserve(values.size());
        for (const auto &t : values) {
            ns->push_back(static_cast<std::int64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()));
        }
        Input in;
        in.data_ = ns->data();
        in.dtype_ = MOJOLEARN_DTYPE_DATETIME_NS;
        const std::int64_t n = static_cast<std::int64_t>(ns->size());
        if (cols > 0) {
            if (n % cols != 0) {
                throw Error("ValueError: mojolearn: " + std::to_string(n) + " datetimes are not rows of " +
                            std::to_string(cols));
            }
            in.rank_ = 2;
            in.shape_[0] = n / cols;
            in.shape_[1] = cols;
        } else {
            in.rank_ = 1;
            in.shape_[0] = n;
        }
        in.owned_ = std::shared_ptr<const void>(std::move(ns));
        return in;
    }

    /// ANY STRIDED ARRAY (ABI 14, lane adapters2; core-admission rows 1-3: capi/mojolearn_core.h `mojolearn_strided`),
    /// DESCRIBED, never copied: its first element, its MOJOLEARN_DTYPE_* word (BOOL, F16, I16, U16, U64, DATETIME of
    /// `unit` too), its extents and BYTE strides (any sign; a view with gaps, a transposed or reversed view, the other
    /// byte order with `swap`). The core admits it where the argument goes and converts once, refusing a rank or a dtype
    /// the argument does not take in its words. This Input owns the descriptor; the caller's data outlives the call.
    /// Empty `byte_strides`: dense row-major.
    static Input strided(const void *data, std::int64_t dtype, const std::vector<std::int64_t> &extents,
                         const std::vector<std::int64_t> &byte_strides, std::int64_t unit = -1, bool swap = false) {
        if (extents.size() > 8 || (!byte_strides.empty() && byte_strides.size() != extents.size())) {
            throw Error("ValueError: mojolearn: a strided array has at most 8 axes, one byte stride per extent");
        }
        auto d = std::make_shared<mojolearn_strided>(
            detail::describe(data, dtype, static_cast<std::int64_t>(extents.size()), extents.data(),
                             byte_strides.empty() ? nullptr : byte_strides.data(), 0, unit,
                             swap ? MOJOLEARN_STRIDED_SWAP : 0));
        Input in;
        std::copy(extents.begin(), extents.end(), in.shape_.begin());
        in.data_ = d.get();
        in.dtype_ = MOJOLEARN_LAYOUT_STRIDED;
        in.rank_ = d->rank;
        in.owned_ = std::shared_ptr<const void>(std::move(d));
        return in;
    }

    // (Deleted, lane w691, ABI 17: `Input::dlpack(const void *managed, bool versioned)`, the tensor DESCRIBED by the
    // deleted mojolearn_dlpack_describe, a second way in beside the direct form below, which every array argument, a
    // function's included, now takes.)

    /// lane w687 (L4; ABI 17, the DIRECT FORM): the tensor a DLPackTensor owns, given AS ITSELF where an array goes (X,
    /// y, sample_weight, an array of a method's block, a function's array: a Program's `run_torch` / `run` on CUDA /
    /// ROCm tensors): its address where the array goes, MOJOLEARN_LAYOUT_DLPACK (| MOJOLEARN_DLPACK_VERSIONED) as its
    /// dtype word; the core describes it at the call's entry and refuses in its words anything it cannot read (lane
    /// w691: a function's sizing call reads it too). Borrowed: the owner outlives the call and frees the tensor once
    /// afterwards. `out` true marks it a CALLER'S OUTPUT of a run (MOJOLEARN_ARRAY_INOUT: "the core writes this array"),
    /// given after the inputs, one per program output in order, sized from io_layout's `outputs` rows; without such
    /// outputs the core allocates them (Outputs::take_dlpack). DLPackTensor::lend makes one over a host array.
    /// SYNCHRONIZATION: pass the producer's stream as the run's `stream` keyword (a CUstream / hipStream_t as an
    /// integer; the core waits on it before it reads), or synchronize your framework first and pass 0.
    static Input dlpack(const DLPackTensor &tensor, bool out = false) noexcept {
        Input in;
        in.data_ = tensor.get();
        in.dtype_ = MOJOLEARN_LAYOUT_DLPACK | (tensor.versioned() ? MOJOLEARN_DLPACK_VERSIONED : 0) |
                    (out ? MOJOLEARN_ARRAY_INOUT : 0);
        in.rank_ = 0;  // (unread: the tensor states its rank and extents)
        return in;
    }

    /// A row-major BOOL array (one byte 0 / 1 per element: a C++ bool), DESCRIBED as MOJOLEARN_DTYPE_BOOL (ABI 14:
    /// THE form of a bool array), viewed. (A std::vector<bool> packs bits: give its values as a bool array.)
    static Input bools(const bool *data, const std::vector<std::int64_t> &extents) {
        return strided(data, MOJOLEARN_DTYPE_BOOL, extents, {});
    }

#if MOJOLEARN_CPP_HAS_SPAN
    template <class T, std::size_t E, detail::if_element<T> = 0>
    Input(std::span<T, E> s) noexcept : data_(s.data()), dtype_(detail::dtype_word<T>()), rank_(1) {
        shape_[0] = static_cast<std::int64_t>(s.size());
    }
#endif

    bool present() const noexcept { return rank_ >= 0; }
    const void *data() const noexcept { return data_; }
    /// The pointer an ARRAY BLOCK entry takes (capi/mojolearn_core.h: "arrays[i] NULL = an absent optional array"): a
    /// PRESENT array of no elements (an empty std::vector, whose data() may be NULL: image.resize's (0, 4) image) passes
    /// a non-NULL address the core never reads, so it is refused as the empty array it is, never taken as absent (was:
    /// "image must have 1 to 5 dimensions, got 0"). An absent Input() stays NULL. y, the weights and X take the same rule.
    const void *block_data() const noexcept {
        static const double empty = 0.0;
        return rank_ >= 0 && data_ == nullptr ? static_cast<const void *>(&empty) : data_;
    }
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

    /// lane w1325: this array with the further arguments of a function that go with it (the array of a cde::CubicSpline: the
    /// path's knots and its interpolation), which FunctionTable::call adds where the call does not give them itself.
    Input with_beside(std::shared_ptr<const detail::Beside> goes) const {
        Input in = *this;
        in.beside_ = std::move(goes);
        return in;
    }
    const detail::Beside *beside() const noexcept { return beside_.get(); }

private:
    explicit Input(std::shared_ptr<const TextLabels> owned) noexcept : Input(*owned) { owned_ = std::move(owned); }

    const void *data_ = nullptr;
    std::int64_t dtype_ = MOJOLEARN_DTYPE_F32;
    std::int64_t rank_ = -1;
    Layout layout_ = Layout::row_major;
    std::array<std::int64_t, MOJOLEARN_FUNCTION_RANK_MAX> shape_{};
    // what this Input was converted into once and points at: the packed text labels, or the datetimes' nanoseconds
    std::shared_ptr<const void> owned_;
    std::shared_ptr<const detail::Beside> beside_;  // (none for almost every array)
};

/// lane w691 (ABI 17; header "DLPACK AND THE ARROW C DATA INTERFACE", OUT): A CPU DLPACK TENSOR over a HOST array's own
/// memory (kDLCPU, explicit element strides), made by the CORE (mojolearn_dlpack_lend: no copy, the tensor's layout
/// written by the core, never here), owned by the answer: its destructor calls the tensor's deleter EXACTLY ONCE, which
/// ends the core's export. The host array outlives the tensor (no release callback is given). A strided Input lends
/// its own view, a column-major matrix its layout. Refused in the core's words: TEXT, date-time and 4-byte logical
/// arrays. For tests and interchange: give it where an array goes with `Input::dlpack(tensor)`. An Input may view a
/// const array, so the tensor is lent READ-ONLY (lane w701a): the core refuses it where a call writes the array.
inline DLPackTensor dlpack_lend(const Input &host, bool versioned = false) {
    mojolearn_strided d{};
    const std::int64_t word = host.dtype();
    if ((word & MOJOLEARN_LAYOUT_DLPACK) != 0) {
        // lane w691a: an Input that IS a DLPack tensor (Input::dlpack) has no host elements here: its data() is the
        // managed tensor's address, which would have been described as element data
        throw Error("ValueError: mojolearn: dlpack_lend takes a host array; this Input is a DLPack tensor already");
    }
    if ((word & MOJOLEARN_LAYOUT_STRIDED) != 0) {
        d = *static_cast<const mojolearn_strided *>(host.data());
    } else {
        const std::int64_t code = word & ~MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        const std::int64_t item = detail::element_size(code);
        const std::int64_t column[2] = {item, item * host.extent(0)};  // (a column-major matrix's byte strides)
        d = detail::describe(host.data(), code, host.rank(), host.shape(),
                             (word & MOJOLEARN_LAYOUT_COLUMN_MAJOR) != 0 ? column : nullptr);
    }
    std::int64_t managed = 0;
    const std::int64_t flags = MOJOLEARN_DLPACK_READ_ONLY | (versioned ? MOJOLEARN_DLPACK_VERSIONED : 0);
    detail::check(mojolearn_dlpack_lend(&d, flags, nullptr, nullptr, &managed),
                  "dlpack_lend");  // (lane w691a: named as result_dlpack's check names its entry)
    return DLPackTensor(reinterpret_cast<void *>(static_cast<std::intptr_t>(managed)), versioned);
}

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

    template <class T, detail::if_element<T> = 0>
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

/// A caller's WRITABLE array of any rank (lane w682a): the buffer a function writes IN PLACE (an "inplace" array of the
/// manifest: mojolearn::nn::init's `tensor`, clip_grad_norm_'s grads), passed to the core as the Input over the SAME
/// pointer, never copied, so the core writes the caller's own elements (a float64 array the core writes in its float32
/// values, converted once). Made only from NON-CONST storage (a std::vector, std::array, Matrix, writable MatrixView or
/// std::span, or a pointer and its extents), so a const array cannot reach a function that writes it. Was: no such form,
/// and the generated adapter left every function with a required in-place array out of C++.
class InOut {
public:
    /// An absent array (as Input()), the default of an argument after an optional one.
    InOut() noexcept = default;

    template <class T, class A, detail::if_array_element<T> = 0>
    InOut(std::vector<T, A> &v) noexcept : in_(v) {}

    template <class T, std::size_t N, detail::if_array_element<T> = 0>
    InOut(std::array<T, N> &a) noexcept : in_(a) {}

    template <class T, detail::if_element<T> = 0>
    InOut(Matrix<T> &m) noexcept : in_(m) {}

    template <class T, std::enable_if_t<detail::is_element_v<T> && !std::is_const_v<T>, int> = 0>
    InOut(MatrixView<T> v) noexcept : in_(v) {}

#if MOJOLEARN_CPP_HAS_SPAN
    template <class T, std::size_t E, std::enable_if_t<detail::is_element_v<T> && !std::is_const_v<T>, int> = 0>
    InOut(std::span<T, E> s) noexcept : in_(s) {}
#endif

    /// `data` with the extents `shape` (rank 0 .. MOJOLEARN_FUNCTION_RANK_MAX), row-major: InOut(w.data(), {64, 3, 3}).
    template <class T, std::enable_if_t<(detail::array_dtype<T>() >= 0) && !std::is_const_v<T>, int> = 0>
    InOut(T *data, std::initializer_list<std::int64_t> shape) : in_(static_cast<const T *>(data), shape) {}

    /// The same, with the extents given at run time.
    template <class T, std::enable_if_t<(detail::array_dtype<T>() >= 0) && !std::is_const_v<T>, int> = 0>
    static InOut shaped(T *data, const std::vector<std::int64_t> &shape) {
        return InOut(Input::shaped(static_cast<const T *>(data), shape));
    }

    /// A DLPack tensor the function writes in place (lane w701): the owner's tensor in the direct form (Input::dlpack),
    /// taken from a NON-CONST owner of writable memory. A CUDA / ROCm tensor is written on the device by a function that
    /// fills it (nn.init; synchronize the producer first). The core refuses in its words a read-only tensor, a
    /// `dlpack_lend` one included, and a device tensor given to a function that writes host arrays.
    static InOut dlpack(DLPackTensor &tensor) noexcept { return InOut(Input::dlpack(tensor)); }

    /// The Input the call sends (the same pointer, extents and element type).
    const Input &input() const noexcept { return in_; }
    bool present() const noexcept { return in_.present(); }
    operator const Input &() const noexcept { return in_; }

private:
    explicit InOut(Input in) noexcept : in_(std::move(in)) {}

    Input in_;
};

namespace detail {

/// X AS THE CALL PASSES IT (lane adapters-thin, row 22): a dense row-major X of rank 3 (n x t x f, a sequence model's)
/// is ONE `mojolearn_strided` descriptor of rank 3 (MOJOLEARN_LAYOUT_STRIDED), which the core reads as n rows of t * f
/// with t steps; any other X as Input gives it. The descriptor lives on the caller's stack for the call (no
/// allocation). (Deleted: the MOJOLEARN_X_STEPS(t) word this adapter computed into the flags.)
struct XView {
    mojolearn_strided desc{};
    const void *data;
    std::int64_t dtype;

    explicit XView(const Input &X) noexcept : data(X.block_data()), dtype(X.dtype()) {
        // (a plain element dtype only: a described, sparse or table X says its form itself)
        const bool plain = X.dtype() >= 0 && X.dtype() < MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        // (a given empty rank-3 X, data() NULL, is described too, over block_data's non-NULL address, so the core sees
        // its (0, t, f) extents as Go's tensorStrided passes them; was: left a plain 0 x t*f matrix, its steps lost)
        if (X.present() && X.rank() == 3 && plain && element_size(X.dtype()) > 0) {
            desc = describe(data, X.dtype(), 3, X.shape());
            data = &desc;
            dtype = MOJOLEARN_LAYOUT_STRIDED;
        }
    }
    XView(const XView &) = delete;
    XView &operator=(const XView &) = delete;
};

/// THE WEIGHTS AS THE CALL PASSES THEM (lane w39-owners, 2026-12-12; as the Mojo adapter's _Weights, Rust's
/// Options::sample_weight and Go's weightStrided): a dense MATRIX sample_weight of more than one column (a sequence
/// estimator's (n_records, max_length), one weight a step) as ONE rank-2 descriptor (MOJOLEARN_LAYOUT_STRIDED; a
/// column-major matrix by its byte strides), so the core reads its shape and refuses it for an estimator that takes
/// one weight a row in words naming that shape (was: rows * cols elements of a plain vector, refused in its length
/// words). Any other weight as it is. The descriptor lives here, a local of the call: nothing allocated.
struct WView {
    mojolearn_strided desc{};
    const void *data;
    std::int64_t len;
    std::int64_t dtype;

    explicit WView(const Input &w) noexcept : data(w.block_data()), len(w.size()), dtype(w.dtype()) {
        const std::int64_t element = w.dtype() & (MOJOLEARN_LAYOUT_COLUMN_MAJOR - 1);
        const bool plain = w.dtype() >= 0 && (w.dtype() & ~(MOJOLEARN_LAYOUT_COLUMN_MAJOR | 255)) == 0;
        const std::int64_t size = element_size(element);
        if (w.present() && w.data() != nullptr && w.rank() == 2 && w.cols() > 1 && plain && size > 0) {
            const bool column_major = (w.dtype() & MOJOLEARN_LAYOUT_COLUMN_MAJOR) != 0;
            const std::int64_t strides[2] = {column_major ? size : size * w.cols(), column_major ? size * w.rows() : size};
            desc = describe(data, element, 2, w.shape(), strides);
            data = &desc;
            len = w.rows();
            dtype = MOJOLEARN_LAYOUT_STRIDED;
        }
    }
    WView(const WView &) = delete;
    WView &operator=(const WView &) = delete;
};

} // namespace detail

// ---- values: C++ values as the core's named values (capi/mojolearn_core.h MOJOLEARN_VALUE_*) --------------------------

/// One estimator of a list of estimators: a model (its state handle), optionally named, or mojolearn::drop_step /
/// mojolearn::passthrough_step (Python's 'drop' / 'passthrough').
struct Nested {
    Nested(const Model &model);
    Nested(std::string item_name, const Model &model);
    Nested(Special word) noexcept : handle(word.word) {}
    Nested(std::string item_name, Special word) : name(std::move(item_name)), handle(word.word) {}

    std::string name;
    std::int64_t handle = 0;
    // the buffers the nested model lent to the core (ABI 11, decision (q)): the outer model's nested clone borrows the
    // same buffers, so the outer model holds them too (shared, never copied), whatever becomes of the nested model
    std::vector<std::shared_ptr<const void>> lent;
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
                // from 2**63 on, the header's one form of an integer outside int64: UNTYPED | INT with its decimal
                // spelling (a MOJOLEARN_TREE_BIGINT node inside a nested value); the core takes or refuses it in its
                // own words (was a TEXT value)
                kind_ = MOJOLEARN_VALUE_INT | MOJOLEARN_VALUE_UNTYPED;
                text_ = std::to_string(i);
                has_text_ = true;
                return;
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
    // A text PARAMETER is NUL-ended (`const char *`): one holding a NUL byte would be cut there in silence, so Pack::add
    // sends it as a TREE of one TEXT leaf with its byte length (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), as
    // Python does; inside a nested value (digest's tree, a map's key) every TEXT node carries its length. The core takes
    // such a text where it can (a tokenizer's text) and refuses it in its own words elsewhere.
    Value(std::string text) : kind_(MOJOLEARN_VALUE_TEXT), text_(std::move(text)), has_text_(true) {}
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

    /// An array: `row_major` holds its elements row by row (moved in: no copy); `cols` its columns (0: a vector). Given to
    /// a constructor or set_params it is LENT to the core (ABI 11, MOJOLEARN_VALUE_LENT): the model then shares this
    /// buffer (no copy) until its state is freed or the value replaced.
    static Value array(std::vector<double> row_major, std::int64_t cols) {
        if (cols < 0 || (cols > 0 && static_cast<std::int64_t>(row_major.size()) % cols != 0)) {
            throw Error("ValueError: mojolearn: an array value of " + std::to_string(row_major.size()) +
                        " elements does not have " + std::to_string(cols) + " columns");
        }
        Value v;
        v.kind_ = MOJOLEARN_VALUE_ARRAY;
        v.integer_ = static_cast<std::int64_t>(row_major.size());
        v.number_ = static_cast<double>(cols);
        v.array_ = std::make_shared<std::vector<double>>(std::move(row_major));
        return v;
    }

    static Value array(const Matrix<double> &m) { return array(std::vector<double>(m.begin(), m.end()), m.cols()); }

    /// EXACT integers (MOJOLEARN_VALUE_INTEGERS, ABI 10 decision (c)): an int64 vector (cols 0) or a row-major matrix
    /// of `cols` columns; every bit kept (naive Bayes classes above 2^53, a GBDT's index lists, an int list Python
    /// checks by type).
    /// Session tensor ids (lane wire-gen, C52: Python's list of tensors given to one parameter;
    /// MOJOLEARN_VALUE_TENSORS: integers[i] the count, handles[i] the ids). One id alone is a plain int.
    static Value tensors(std::vector<std::int64_t> ids) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_TENSORS;
        v.integer_ = static_cast<std::int64_t>(ids.size());
        v.handles_ = std::move(ids);
        return v;
    }

    /// Byte strings that may hold NUL bytes (ABI 13, wire-core: MOJOLEARN_VALUE_BYTES 15; a vocabulary's tokens): the
    /// items back to back in texts[i], their int64 lengths in handles[i], the count in integers[i].
    static Value bytes(const std::vector<std::string> &items) {
        Value v;
        v.kind_ = 15;  // MOJOLEARN_VALUE_BYTES (ABI 13): a number until every build's header declares it
        v.has_text_ = true;
        v.integer_ = static_cast<std::int64_t>(items.size());
        for (const std::string &s : items) {
            v.text_ += s;
            v.handles_.push_back(static_cast<std::int64_t>(s.size()));
        }
        return v;
    }

    /// A boolean mask (lane wiring-rows, ABI 15: MOJOLEARN_VALUE_INTEGERS marked MOJOLEARN_VALUE_BOOLS), as Python's NumPy
    /// bool array: a parameter that takes a mask or indices (TotalCountNormalizer's columns) reads a mask. Described as
    /// one byte a bool (`shaped`: a std::vector<bool> packs bits, so its elements are copied once; lane w712: were made
    /// int64).
    static Value bools(const std::vector<bool> &mask) {
        Value v = shaped(mask, {static_cast<std::int64_t>(mask.size())});
        v.bools_ = true;
        return v;
    }

    static Value integers(std::vector<std::int64_t> values, std::int64_t cols = 0) {
        if (cols < 0 || (cols > 0 && static_cast<std::int64_t>(values.size()) % cols != 0)) {
            throw Error("ValueError: mojolearn: an integers value of " + std::to_string(values.size()) +
                        " elements does not have " + std::to_string(cols) + " columns");
        }
        Value v;
        v.kind_ = MOJOLEARN_VALUE_INTEGERS;
        v.integer_ = static_cast<std::int64_t>(values.size());
        v.number_ = static_cast<double>(cols);
        v.exact_ = std::make_shared<std::vector<std::int64_t>>(std::move(values));
        return v;
    }

    /// DATETIMES (MOJOLEARN_VALUE_DATETIMES, ABI 11): time points as int64 NANOSECONDS since 1970 (numpy datetime64[ns]),
    /// converted ONCE here; a vector (cols 0) or a row-major matrix of `cols` columns. Read only by a parameter whose
    /// times may be datetimes (ProphetForecaster's changepoints; refused in the parameter's words elsewhere). Laid out
    /// as INTEGERS, and like them LENT by a constructor or set_params (the model shares the buffer).
    template <class Clock, class Duration>
    static Value datetimes(const std::vector<std::chrono::time_point<Clock, Duration>> &values, std::int64_t cols = 0) {
        std::vector<std::int64_t> ns;
        ns.reserve(values.size());
        for (const auto &t : values) {
            ns.push_back(static_cast<std::int64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()));
        }
        Value v = integers(std::move(ns), cols);
        v.kind_ = MOJOLEARN_VALUE_DATETIMES;
        return v;
    }

    /// EXPLICIT FOLDS: a `cv` given as scikit-learn's list of (train, test) row pairs (TargetEncoder's, cross_validate's,
    /// a search's), sent as ONE TREE (lane adapters-thin, rows 7, 8: a LIST of pairs, each a LIST of two LISTS of INT
    /// nodes), the nested value any list is. The core recognises explicit folds in it, makes its splitter of them and
    /// checks them in scikit-learn's words (capi/mojolearn_core.h "EXPLICIT FOLDS AS A TREE"). The rows are 0-based,
    /// as C++ counts. (Deleted: THE FOLDS WORDS layout, MOJOLEARN_VALUE_FOLD_PAIRS.)
    static Value fold_pairs(const std::vector<std::pair<std::vector<std::int64_t>, std::vector<std::int64_t>>> &pairs) {
        std::vector<Value> folds;
        folds.reserve(pairs.size());
        for (const auto &p : pairs) {  // driver-loop: over the caller's folds (once per construction)
            const std::vector<Value> train(p.first.begin(), p.first.end());
            const std::vector<Value> test(p.second.begin(), p.second.end());
            folds.push_back(list({list(train), list(test)}));
        }
        return list(folds);
    }

    /// A FLOAT32 ARRAY (ABI 15, lane forms-a: an NN block's state piece, Mamba's conv / ssm state), row-major (`cols` 0:
    /// a vector), DESCRIBED to the core over the shared buffer (MOJOLEARN_VALUE_STRIDED, no conversion). OWNERSHIP:
    /// given to a constructor or set_params it is LENT for the state's life (the core keeps a view of a dense one of
    /// >= 64 elements and reads and writes the state in place): the model holds a share of `data` (the shared_ptr)
    /// until its state, and every state cloned from it, is freed or the value set again, so the buffer outlives the
    /// state; the caller keeps its own share to read the state between calls, and must not resize the vector (that
    /// would move its elements) while a model holds it.
    static Value float32(std::shared_ptr<std::vector<float>> data, std::int64_t cols = 0) {
        if (!data || cols < 0 || (cols > 0 && static_cast<std::int64_t>(data->size()) % cols != 0)) {
            throw Error("ValueError: mojolearn: a float32 value of " + std::to_string(data ? data->size() : 0) +
                        " elements does not have " + std::to_string(cols) + " columns");
        }
        Value v;
        v.kind_ = MOJOLEARN_VALUE_ARRAY | MOJOLEARN_VALUE_STRIDED;
        v.integer_ = static_cast<std::int64_t>(data->size());
        v.number_ = static_cast<double>(cols);
        v.f32_ = std::move(data);
        return v;
    }

    /// AN ARRAY OF ANY SHAPE AND ELEMENT TYPE (lane w560-array-params): `data` its elements in C (row-major) order,
    /// `shape` its extents (rank 1 .. 8, product data.size()), T float, double, an int8 .. int64 or uint8 .. uint64, or
    /// bool. DESCRIBED to the core (MOJOLEARN_VALUE_STRIDED: an integer type as INTEGERS, a float one as ARRAY), so its
    /// true shape and element type reach the parameter: one that reads them takes any rank (RandomStream's array
    /// parameters broadcast as NumPy's; choice answers in a's own element type), any other refuses a rank above 2 in its
    /// words. The value holds one copy of the elements' bytes; it is never lent.
    template <typename T>
    static Value shaped(const std::vector<T> &data, std::vector<std::int64_t> shape) {
        static_assert(std::is_arithmetic<T>::value, "mojolearn: a shaped value holds numbers or bools");
        std::int64_t count = 1;
        for (std::int64_t e : shape) count *= e;  // driver-loop: over the axes (at most 8)
        if (shape.empty() || shape.size() > 8 || count != static_cast<std::int64_t>(data.size())) {
            throw Error("ValueError: mojolearn: " + std::to_string(data.size()) +
                        " elements are not an array of the given shape (rank 1 .. 8)");
        }
        std::int64_t dtype;
        bool ints = true;
        if (std::is_same<T, float>::value) { dtype = MOJOLEARN_DTYPE_F32; ints = false; }
        else if (std::is_same<T, double>::value) { dtype = MOJOLEARN_DTYPE_F64; ints = false; }
        else if (std::is_same<T, bool>::value) dtype = MOJOLEARN_DTYPE_BOOL;
        else if (std::is_signed<T>::value)
            dtype = sizeof(T) == 1 ? MOJOLEARN_DTYPE_I8 : sizeof(T) == 2 ? MOJOLEARN_DTYPE_I16
                  : sizeof(T) == 4 ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_I64;
        else
            dtype = sizeof(T) == 1 ? MOJOLEARN_DTYPE_U8 : sizeof(T) == 2 ? MOJOLEARN_DTYPE_U16
                  : sizeof(T) == 4 ? MOJOLEARN_DTYPE_U32 : MOJOLEARN_DTYPE_U64;
        Value v;
        v.kind_ = (ints ? MOJOLEARN_VALUE_INTEGERS : MOJOLEARN_VALUE_ARRAY) | MOJOLEARN_VALUE_STRIDED;
        v.integer_ = count;
        v.number_ = shape.size() >= 2 ? static_cast<double>(shape.back()) : 0.0;
        auto bytes = std::make_shared<std::vector<unsigned char>>(data.size() * sizeof(T));
        if (!data.empty()) {
            for (std::size_t k = 0; k < data.size(); ++k) {  // driver-loop: one copy of the elements' bytes
                const T x = data[k];
                std::memcpy(bytes->data() + k * sizeof(T), &x, sizeof(T));
            }
        }
        v.shaped_bytes_ = std::move(bytes);
        v.shaped_shape_ = std::move(shape);
        v.shaped_dtype_ = dtype;
        return v;
    }

    /// A CALLABLE (MOJOLEARN_VALUE_CALLABLE, ABI 11): a function of the caller's where Python takes a callable, passed
    /// by its description only (`repr`). The core never calls back into a language: it refuses the value in the
    /// parameter's own words, naming the native alternative (capi/mojolearn_core.h MOJOLEARN_VALUE_CALLABLE).
    static Value callable(std::string repr = std::string()) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_CALLABLE;
        v.has_text_ = true;
        v.text_ = std::move(repr);
        return v;
    }

    /// A list of texts as ONE TEXT COLUMN (ABI 16, MOJOLEARN_VALUE_TEXT_COLUMN; lane w663, task L2): Harmony's
    /// reference values, a categories list, a partial_fit's text classes, an index's names. Packed ONCE here: the
    /// items' bytes back to back and their n + 1 int64 offsets (one pass over the items, two allocations). A NUL byte
    /// inside an item is an ordinary byte (was: a scan of every item for one, and such a list sent as a TREE).
    static Value texts(const std::vector<std::string> &items) { return texts_of(items); }

    /// The same from any range of strings with `data()` / `size()` (a `std::vector<std::string_view>`, a
    /// `std::span<const std::string_view>`): their bytes are copied once into the column. (One name, not a second
    /// `texts` overload: `Value::texts({"a", "b"})` would be ambiguous between two vectors.)
    template <typename Items>
    static Value texts_of(const Items &items) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_TEXT_COLUMN;
        v.has_text_ = true;
        v.number_ = 8.0;  // the offsets' width: int64
        v.integer_ = static_cast<std::int64_t>(items.size());
        auto offsets = std::make_shared<std::vector<std::int64_t>>();
        offsets->reserve(items.size() + 1);
        offsets->push_back(0);
        std::size_t total = 0;
        for (const auto &s : items) {  // small-loop(the items: their running byte count, serial by nature)
            total += s.size();
            offsets->push_back(static_cast<std::int64_t>(total));
        }
        v.text_.reserve(total);
        for (const auto &s : items) v.text_.append(s.data(), s.size());  // small-loop(one copy of each item's bytes)
        v.offsets_ = std::move(offsets);
        return v;
    }

    /// lane adapt2 (nn1b W4, offer.tuple_texts: a keyword whose manifest "tuple_items" lists item types, Python's list of
    /// tuples; give an int field as its decimal text, std::to_string): ONE nested value, a list of tuples of texts, which
    /// the core reads (lane w712, deleted: each tuple's fields joined by a separator here).
    static Value tuple_texts(const std::vector<std::vector<std::string>> &tuples) {
        std::vector<Value> rows;
        rows.reserve(tuples.size());
        for (const std::vector<std::string> &fields : tuples)  // driver-loop: over the caller's tuples
            rows.push_back(tuple(std::vector<Value>(fields.begin(), fields.end())));
        return list(rows);
    }

    /// lane adapt2 (nn2b2 W2, a function param marked "lent_text"): an integer beyond int64 (a seed up to 2^64 - 1) as
    /// its DECIMAL TEXT; the core reads the digits (nothing converted here).
    static Value decimal(std::string digits) { return Value(std::move(digits)); }

    /// A dict of text keys and numbers ({"a": 1.0}), sent as ONE nested value like `map`: the core reads it as the dict it
    /// is (lane w712, deleted: the keys joined by separators here and the refusals of a key holding one).
    static Value dict(const std::vector<std::pair<std::string, double>> &entries) {
        Value v;
        v.tree_begin(MOJOLEARN_TREE_DICT, entries.size());
        for (const auto &e : entries) {  // driver-loop: over the dict's entries (its structure, once)
            v.tree_add(Value(e.first));
            v.tree_add(Value(e.second));
        }
        return v;
    }

    /// A dict of text keys whose values are numbers or texts ({"type": "linear", "factor": 2.0}): key k's value is the
    /// text texts[k] when that is not empty, else the number numbers[k], sent as ONE nested value like `map`.
    static Value dict(const std::vector<std::string> &keys, const std::vector<double> &numbers,
                      const std::vector<std::string> &texts) {
        if (numbers.size() != keys.size() || texts.size() != keys.size()) {
            throw Error("ValueError: mojolearn: a dict of " + std::to_string(keys.size()) + " keys needs one number and "
                        "one text per key");
        }
        Value v;
        v.tree_begin(MOJOLEARN_TREE_DICT, keys.size());
        for (std::size_t k = 0; k < keys.size(); ++k) {  // driver-loop: over the dict's entries (its structure, once)
            v.tree_add(Value(keys[k]));
            v.tree_add(texts[k].empty() ? Value(numbers[k]) : Value(texts[k]));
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

    /// A list of estimators, named (a list of (name, estimator) pairs) or not, sent as given: an unnamed item's name is
    /// "" (lane adapters-thin, row 36: the core refuses a list naming some items but not all, in its words).
    static Value estimators(const std::vector<Nested> &items) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_ESTIMATOR_LIST;
        v.integer_ = static_cast<std::int64_t>(items.size());
        bool named = false;
        for (const Nested &item : items) named = named || !item.name.empty();
        v.has_text_ = named;
        v.handles_.reserve(items.size());
        for (std::size_t k = 0; k < items.size(); ++k) {
            v.handles_.push_back(items[k].handle);
            v.nested_lent_.insert(v.nested_lent_.end(), items[k].lent.begin(), items[k].lent.end());
            if (v.has_text_) v.text_.append(items[k].name).push_back('\0');  // (described by the pack)
        }
        return v;
    }

    /// A list of values (Python's list: a param_grid's list of dicts, a candidate list), sent as ONE nested value (ABI
    /// 14, MOJOLEARN_VALUE_TREE): the core reads it (a grid's checks, a JSON-text parameter's text).
    static Value list(const std::vector<Value> &items) {
        Value v;
        v.tree_begin(MOJOLEARN_TREE_LIST, items.size());
        for (const Value &x : items) v.tree_add(x);  // driver-loop: over the value's items (its structure, once)
        return v;
    }

    /// A tuple of values of any kind (Python's tuple: a (host, port) pair, a digest's tuple), sent as ONE nested value
    /// (MOJOLEARN_TREE_TUPLE; lane thin3-g1: Value::numbers is a tuple of numbers only).
    static Value tuple(const std::vector<Value> &items) {
        Value v;
        v.tree_begin(MOJOLEARN_TREE_TUPLE, items.size());
        for (const Value &x : items) v.tree_add(x);  // driver-loop: over the value's items (its structure, once)
        return v;
    }

    /// A dict of text keys and values of any kind (Python's dict: one dict of a param_grid, a settings dict), in this
    /// order, sent as ONE nested value (ABI 14, MOJOLEARN_VALUE_TREE).
    static Value map(const std::vector<std::pair<std::string, Value>> &entries) {
        Value v;
        v.tree_begin(MOJOLEARN_TREE_DICT, entries.size());
        for (const auto &e : entries) {  // driver-loop: over the value's entries (its structure, once)
            v.tree_add(Value(e.first));
            v.tree_add(e.second);
        }
        return v;
    }

    // ---- THE TREE LEAVES OF ANY VALUE (lane adapters-thin, row 6: capi/mojolearn_core.h MOJOLEARN_TREE_BYTES ..
    // MOJOLEARN_TREE_OTHER): what digest(value) takes inside a list / map (Python's bytes, a wider int, an object, any
    // other value, an array). Each is a one-node TREE, joined into a list / map as any nested value.

    /// Bytes (Python's bytes), any byte allowed: a MOJOLEARN_TREE_BYTES node, its text the RAW bytes with word 2 = their
    /// count + 1 (thin3-core: the core writes their hex; thin4-g1 deleted this runtime's hex writer).
    static Value byte_string(const std::string &raw) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_TREE;
        v.has_text_ = true;
        v.tree_node(MOJOLEARN_TREE_BYTES, static_cast<std::int64_t>(raw.size()) + 1, 0.0, raw);
        return v;
    }
    /// An int of any size, as its decimal text (an optional '-'; Python's str(int)): a MOJOLEARN_TREE_BIGINT node.
    static Value big_integer(std::string digits) { return leaf(MOJOLEARN_TREE_BIGINT, 0, digits); }
    /// A tensor of a Session (its id) among a function's arguments, told from the number (lane w885):
    /// a function's parameter that is no array, `params.height = Value::tensor(limits)`, and a sparse matrix's parts.
    static Value tensor(std::int64_t id) { return leaf(MOJOLEARN_TREE_TENSOR, id, std::string()); }
    /// A sparse matrix whose parts are tensors of a Session, by the names of SciPy's parts, for a function's argument;
    /// `format` "csc" is a CSC matrix; for "coo", `indices` are the columns and `indptr` the rows. `shape` is
    /// `Value::list({rows, columns})`, or a tensor holding them. Rows and columns count from 0.
    static Value sparse_tensor(const Value &data, const Value &indices, const Value &indptr, const Value &shape,
                               const std::string &format = "csr") {
        const bool coo = format == "coo";
        return map({{"@sparse", Value(format)},
                    {"data", data},
                    {coo ? "col" : "indices", indices},
                    {coo ? "row" : "indptr", indptr},
                    {"shape", shape}});
    }
    /// Any other value, by its type name (the core refuses it in Python's words where it is reached).
    static Value other(std::string type_name) { return leaf(MOJOLEARN_TREE_OTHER, 0, type_name); }
    /// A record (Python's result object, any object): its class name, then EVERY field in order (the core keeps the
    /// public ones): a MOJOLEARN_TREE_RECORD node of the entries, a key node then its value node.
    static Value record(const std::string &class_name, const std::vector<std::pair<std::string, Value>> &fields) {
        no_nul(class_name);
        Value v;
        v.tree_begin(MOJOLEARN_TREE_RECORD, fields.size());
        v.text_.assign(class_name);
        v.text_ += '\0';
        for (const auto &f : fields) {  // driver-loop: over the caller's fields (its structure, once)
            v.tree_add(Value(f.first));
            v.tree_add(f.second);
        }
        return v;
    }
    /// An array inside a nested value (a numeric or bool array, Input's views; viewed, never copied: the caller's
    /// buffer outlives the call): a MOJOLEARN_TREE_ARRAY node whose word is its index in the value's array list
    /// (tree_items(), passed beside the TREE: digest's `items`).
    static Value array_item(const Input &a) {
        Value v = leaf(MOJOLEARN_TREE_ARRAY, 0, std::string());
        v.items_.push_back(a);
        return v;
    }
    /// The value as ONE TREE (a nested value as it is; any other value as a one-node TREE: digest's `structure`).
    static Value tree_of(const Value &x) {
        if (x.kind_ == MOJOLEARN_VALUE_TREE) return x;
        Value v;
        v.kind_ = MOJOLEARN_VALUE_TREE;
        v.has_text_ = true;
        v.tree_add(x);
        return v;
    }
    /// This value where a function takes an array that may be one number (an orbit's mu): a number is an array of rank 0
    /// over this value, an array (Value::array_item, Value::array, Value::shaped) is itself, and None is an array not
    /// given. This value outlives the call.
    Input as_array() const {
        if (kind_ == MOJOLEARN_VALUE_FLOAT) return Input::raw(&number_, MOJOLEARN_DTYPE_F64, 0, nullptr);
        if (kind_ == MOJOLEARN_VALUE_INT) return Input::raw(&integer_, MOJOLEARN_DTYPE_I64, 0, nullptr);
        if (kind_ == MOJOLEARN_VALUE_NONE) return Input();
        // (a bool and a text are the arrays of one that they are: the core refuses them in the argument's words)
        if (kind_ == MOJOLEARN_VALUE_BOOL) return Input::raw(&integer_, MOJOLEARN_DTYPE_BOOL, 0, nullptr);
        if (kind_ == MOJOLEARN_VALUE_TEXT) return Input(std::vector<std::string>{text_});
        if (kind_ == MOJOLEARN_VALUE_NUMBERS) return Input(numbers_);
        const Value tree = tree_of(*this);  // (an array value's one ARRAY node: this value's own elements)
        if (tree.integer_ == 1 && tree.items_.size() == 1) return tree.items_[0];
        throw Error("TypeError: mojolearn: this argument takes a number or an array: give the number, or "
                    "Value::array_item(values)");
    }
    /// The arrays of a TREE's ARRAY nodes, in their index order.
    const std::vector<Input> &tree_items() const noexcept { return items_; }
    /// The same nested value, its ARRAY nodes counted from `n`: a call whose array block holds the `n` arrays of another
    /// nested value before this one's (a session's call: its arguments by position, then by name).
    Value after(std::size_t n) const {
        Value v = *this;
        if (n == 0 || v.items_.empty()) return v;
        for (std::size_t k = 0; k + 1 < v.handles_.size(); k += 2) {  // small-loop(the value's nodes: its structure)
            if ((v.handles_[k] & 255) == MOJOLEARN_TREE_ARRAY) v.handles_[k + 1] += static_cast<std::int64_t>(n);
        }
        return v;
    }

    /// MOJOLEARN_VALUE_*.
    std::int64_t kind() const noexcept { return kind_; }
    /// An INT's value, a BOOL's 0 / 1, an ESTIMATOR's handle, the element / entry / item count of the others.
    std::int64_t integer() const noexcept { return integer_; }
    double number() const noexcept { return number_; }
    const std::string &text() const noexcept { return text_; }
    /// A NUMBERS, ARRAY or DICT value's numbers.
    const std::vector<double> &elements() const noexcept {
        return kind_ == MOJOLEARN_VALUE_ARRAY && array_ ? *array_ : numbers_;
    }
    const std::vector<std::int64_t> &handles() const noexcept { return handles_; }
    /// An INTEGERS value's exact elements.
    const std::vector<std::int64_t> &exact() const noexcept { return exact_ ? *exact_ : handles_none(); }
    /// A TEXTS value's items, a list of estimators' names or a text-keyed dict's keys (else empty).
    std::vector<std::string> items() const {
        std::vector<std::string> out;
        if (kind_ == MOJOLEARN_VALUE_TEXT_COLUMN && offsets_) {
            // lane w663: a TEXT COLUMN's values by their offsets (a NUL inside one kept)
            const std::vector<std::int64_t> &o = *offsets_;
            out.reserve(o.empty() ? 0 : o.size() - 1);
            for (std::size_t k = 0; k + 1 < o.size(); ++k)  // small-loop(the column's values)
                out.emplace_back(text_, static_cast<std::size_t>(o[k]), static_cast<std::size_t>(o[k + 1] - o[k]));
            return out;
        }
        // each ended by its NUL, back to back
        if (!has_text_ || (kind_ != MOJOLEARN_VALUE_TEXTS && kind_ != MOJOLEARN_VALUE_ESTIMATOR_LIST &&
                           kind_ != MOJOLEARN_VALUE_DICT))
            return out;
        for (std::size_t start = 0, end; (end = text_.find('\0', start)) != std::string::npos; start = end + 1)
            out.emplace_back(text_, start, end - start);  // small-loop(the value's texts)
        return out;
    }

private:
    friend class detail::Pack;
    friend class Model;

    static void no_nul(const std::string &text) {
        if (text.find('\0') != std::string::npos) {
            throw Error("ValueError: mojolearn: a text value holds a NUL byte, which a text passed to the library "
                        "cannot hold");
        }
    }

    static const std::vector<std::int64_t> &handles_none() noexcept {
        static const std::vector<std::int64_t> none_items;
        return none_items;
    }

    // THE TREE LAYOUT (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE; ABI 14, lane adapters2): integer_ the node count,
    // handles_ two int64 words per node (kind | child count << 8; an INT's exact value or an ESTIMATOR's handle),
    // numbers_ one double per node (a FLOAT's / BOOL's value), text_ one NUL-ended text per node (a TEXT's), pre-order.
    // Built once by list() / map(): a nested list or map is appended node for node (its own layout), never re-walked.
    void tree_begin(std::int64_t kind, std::size_t count) {
        kind_ = MOJOLEARN_VALUE_TREE;
        has_text_ = true;
        integer_ = 1;
        handles_ = {kind | (static_cast<std::int64_t>(count) << 8), 0};
        numbers_ = {0.0};
        text_.assign(1, '\0');
    }

    void tree_node(std::int64_t kind, std::int64_t exact, double number, const std::string &text) {
        handles_.push_back(kind);
        handles_.push_back(exact);
        numbers_.push_back(number);
        text_ += text;
        text_ += '\0';
        ++integer_;
    }

    /// A one-node TREE of one TEXT leaf with its length (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): the form a
    /// text holding a NUL byte travels in, since a TEXT value ends at its NUL (Python sends the same).
    static Value text_leaf(const std::string &text) {
        Value v;
        v.kind_ = MOJOLEARN_VALUE_TREE;
        v.has_text_ = true;
        v.tree_node(MOJOLEARN_VALUE_TEXT, static_cast<std::int64_t>(text.size()) + 1, 0.0, text);
        return v;
    }

    /// A one-node TREE of a leaf kind (lane adapters-thin: BYTES, BIGINT, OTHER, ARRAY).
    static Value leaf(std::int64_t kind, std::int64_t word, const std::string &text) {
        no_nul(text);
        Value v;
        v.kind_ = MOJOLEARN_VALUE_TREE;
        v.has_text_ = true;
        v.tree_node(kind, word, 0.0, text);
        return v;
    }

    void tree_add(const Value &x) {
        switch (x.kind_) {
        case MOJOLEARN_VALUE_TREE: {
            // a nested value's ARRAY nodes index ITS arrays: their words move past the arrays this value holds already
            const std::int64_t at = static_cast<std::int64_t>(handles_.size());
            const std::int64_t offset = static_cast<std::int64_t>(items_.size());
            handles_.insert(handles_.end(), x.handles_.begin(), x.handles_.end());
            if (!x.items_.empty()) {
                for (std::size_t k = static_cast<std::size_t>(at); k + 1 < handles_.size(); k += 2) {
                    // driver-loop: over the appended nodes (its structure, once)
                    if ((handles_[k] & 255) == MOJOLEARN_TREE_ARRAY) handles_[k + 1] += offset;
                }
                items_.insert(items_.end(), x.items_.begin(), x.items_.end());
            }
            numbers_.insert(numbers_.end(), x.numbers_.begin(), x.numbers_.end());
            text_ += x.text_;
            integer_ += x.integer_;
            nested_lent_.insert(nested_lent_.end(), x.nested_lent_.begin(), x.nested_lent_.end());
            break;
        }
        case MOJOLEARN_VALUE_INT: tree_node(MOJOLEARN_VALUE_INT, x.integer_, x.number_, std::string()); break;
        case MOJOLEARN_VALUE_INT | MOJOLEARN_VALUE_UNTYPED:
            // an integer outside int64 (an unsigned 64-bit from 2**63): a BIGINT node of its spelling
            tree_node(MOJOLEARN_TREE_BIGINT, 0, 0.0, x.text_);
            break;
        case MOJOLEARN_VALUE_FLOAT: tree_node(MOJOLEARN_VALUE_FLOAT, 0, x.number_, std::string()); break;
        case MOJOLEARN_VALUE_BOOL: tree_node(MOJOLEARN_VALUE_BOOL, 0, x.number_, std::string()); break;
        case MOJOLEARN_VALUE_TEXT:
            // thin2-g1 (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): word 2 = its UTF-8 byte length + 1, so the
            // core reads the text whole (a NUL byte inside kept); the NUL tree_node writes after it still ends it
            tree_node(MOJOLEARN_VALUE_TEXT, static_cast<std::int64_t>(x.text_.size()) + 1, 0.0, x.text_);
            break;
        case MOJOLEARN_VALUE_NONE: tree_node(MOJOLEARN_VALUE_NONE, 0, 0.0, std::string()); break;
        case MOJOLEARN_VALUE_ESTIMATOR:
            tree_node(MOJOLEARN_VALUE_ESTIMATOR, x.integer_, 0.0, std::string());
            nested_lent_.insert(nested_lent_.end(), x.nested_lent_.begin(), x.nested_lent_.end());
            break;
        case MOJOLEARN_VALUE_NUMBERS:
            tree_node(MOJOLEARN_TREE_TUPLE | (static_cast<std::int64_t>(x.numbers_.size()) << 8), 0, 0.0,
                      std::string());
            for (double d : x.numbers_) tree_node(MOJOLEARN_VALUE_FLOAT, 0, d, std::string());
            break;
        case MOJOLEARN_VALUE_TEXT_COLUMN: {
            const std::vector<std::string> texts = x.items();
            tree_node(MOJOLEARN_TREE_LIST | (static_cast<std::int64_t>(texts.size()) << 8), 0, 0.0, std::string());
            for (const std::string &t : texts) tree_add(Value(t));  // small-loop(one setting's texts)
            break;
        }
        case MOJOLEARN_VALUE_TENSORS:
            tree_node(MOJOLEARN_TREE_LIST | (static_cast<std::int64_t>(x.handles_.size()) << 8), 0, 0.0, std::string());
            for (std::int64_t id : x.handles_) tree_node(MOJOLEARN_TREE_TENSOR, id, 0.0, std::string());  // small-loop
            break;
        case MOJOLEARN_VALUE_DICT:
            tree_node(MOJOLEARN_TREE_DICT | (x.integer_ << 8), 0, 0.0, std::string());
            for (std::int64_t k = 0; k < x.integer_; ++k) {  // small-loop(a class_weight's entries)
                tree_node(MOJOLEARN_VALUE_FLOAT, 0, x.numbers_[static_cast<std::size_t>(k)], std::string());
                tree_node(MOJOLEARN_VALUE_FLOAT, 0, x.numbers_[static_cast<std::size_t>(x.integer_ + k)], std::string());
            }
            break;
        case MOJOLEARN_VALUE_ESTIMATOR_LIST: {
            // the list as Python writes it: the estimators, or (name, estimator) pairs, a step's word a text
            const std::vector<std::string> names = x.items();
            tree_node(MOJOLEARN_TREE_LIST | (static_cast<std::int64_t>(x.handles_.size()) << 8), 0, 0.0, std::string());
            for (std::size_t k = 0; k < x.handles_.size(); ++k) {  // small-loop(the listed estimators)
                if (!names.empty()) {
                    tree_node(MOJOLEARN_TREE_TUPLE | (std::int64_t(2) << 8), 0, 0.0, std::string());
                    tree_add(Value(names[k]));
                }
                if (x.handles_[k] == MOJOLEARN_HANDLE_DROP) tree_add(Value("drop"));
                else if (x.handles_[k] == MOJOLEARN_HANDLE_PASSTHROUGH) tree_add(Value("passthrough"));
                else tree_node(MOJOLEARN_VALUE_ESTIMATOR, x.handles_[k], 0.0, std::string());
            }
            nested_lent_.insert(nested_lent_.end(), x.nested_lent_.begin(), x.nested_lent_.end());
            break;
        }
        default:
            if (tree_add_array(x)) break;
            throw Error("TypeError: mojolearn: a value of kind " + std::to_string(x.kind_) +
                        " is not taken inside a nested value");
        }
    }

    /// An array value among a nested value's items: one ARRAY node, its elements x's own buffer (shared, so it lives as
    /// long as this value), its shape and element type as they are. False for a value that is no array.
    bool tree_add_array(const Value &x) {
        const void *data = nullptr;
        std::shared_ptr<const void> owner;
        std::int64_t dtype = -1;
        if (x.shaped_bytes_) {
            data = x.shaped_bytes_->data(), owner = x.shaped_bytes_, dtype = x.shaped_dtype_;
        } else if (x.f32_) {
            data = x.f32_->data(), owner = x.f32_, dtype = MOJOLEARN_DTYPE_F32;
        } else if (x.array_) {
            data = x.array_->data(), owner = x.array_, dtype = MOJOLEARN_DTYPE_F64;
        } else if (x.exact_) {
            data = x.exact_->data(), owner = x.exact_;
            dtype = x.kind_ == MOJOLEARN_VALUE_DATETIMES ? MOJOLEARN_DTYPE_DATETIME_NS : MOJOLEARN_DTYPE_I64;
        } else {
            return false;
        }
        std::vector<std::int64_t> shape = x.shaped_shape_;
        const std::int64_t cols = static_cast<std::int64_t>(x.number_);
        if (shape.empty()) shape = cols > 0 ? std::vector<std::int64_t>{x.integer_ / cols, cols}
                                            : std::vector<std::int64_t>{x.integer_};
        tree_node(MOJOLEARN_TREE_ARRAY, static_cast<std::int64_t>(items_.size()), 0.0, std::string());
        items_.push_back(Input::raw(data, dtype, static_cast<std::int64_t>(shape.size()), shape.data()));
        nested_lent_.push_back(std::move(owner));
        return true;
    }

    std::int64_t kind_ = MOJOLEARN_VALUE_NONE;
    double number_ = 0.0;
    std::int64_t integer_ = 0;
    std::string text_;
    bool has_text_ = false;
    bool bools_ = false;  // lane wiring-rows: an INTEGERS value of a boolean mask (MOJOLEARN_VALUE_BOOLS on its kind)
    std::vector<double> numbers_;  // a NUMBERS or DICT value's numbers
    std::vector<std::int64_t> handles_;
    // an ESTIMATOR / ESTIMATOR_LIST value's nested models' lent buffers (ABI 11, decision (q): a meta-estimator's nested
    // clone borrows them): a lending pack holds them for the outer model
    std::vector<std::shared_ptr<const void>> nested_lent_;
    // an ARRAY's and an INTEGERS value's elements, SHARED (ABI 11, decision (q)): a constructor or set_params lends them
    // to the core, and the model keeps this buffer (not a copy) for its state's life; a copied Value shares it too
    std::shared_ptr<const std::vector<double>> array_;
    std::shared_ptr<const std::vector<std::int64_t>> exact_;
    // lane w663 (task L2): a TEXT COLUMN's n + 1 int64 offsets into text_ (Value::texts), shared by a copied Value
    std::shared_ptr<const std::vector<std::int64_t>> offsets_;
    // lane forms-a (ABI 15, Value::float32): a described float32 array's SHARED buffer (the core may write it in place)
    std::shared_ptr<std::vector<float>> f32_;
    // lane w560-array-params (Value::shaped): an array of any shape and element type, its bytes, extents and dtype word
    std::shared_ptr<std::vector<unsigned char>> shaped_bytes_;
    std::vector<std::int64_t> shaped_shape_;
    std::int64_t shaped_dtype_ = -1;
    // lane adapters-thin (row 6): a TREE's arrays (its ARRAY nodes' items, viewed), in index order
    std::vector<Input> items_;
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

    /// lane wire-gen2 (lack-a2 W10): one array of a FIT keyword whose value is arrays (GradientBoosting's eval_set tuple
    /// (X_val, y_val): one call per item, in order, with the same key; group_id, pairs, pairs_weight), sent in the
    /// call's array block under that key. The view is kept; its data is borrowed (it outlives the fit call).
    Keywords &array(std::string key, const Input &a) {
        arrays_.emplace_back(std::move(key), a);
        return *this;
    }

    bool empty() const noexcept { return items_.empty(); }
    std::size_t size() const noexcept { return items_.size(); }
    const std::vector<std::pair<std::string, Value>> &items() const noexcept { return items_; }
    const std::vector<std::pair<std::string, Input>> &arrays() const noexcept { return arrays_; }

private:
    std::vector<std::pair<std::string, Value>> items_;
    std::vector<std::pair<std::string, Input>> arrays_;
};


/// A search's param_grid (or param_distributions): a list of dicts, each a list of (parameter, candidate values).
using GridDict = std::vector<std::pair<std::string, std::vector<Value>>>;
using Grid = std::vector<GridDict>;

/// A grid as the ONE nested value a search's param_grid takes (ABI 14, lane adapters2; core-params row 18): the list of
/// dicts as given (lane adapters-thin, row 34: a list of one dict is sent as that list; the core reads it as the dict
/// and checks it in scikit-learn's words). Layout only.
inline Value grid_value(const Grid &grid) {
    std::vector<Value> dicts;
    dicts.reserve(grid.size());
    for (const GridDict &d : grid) {  // driver-loop: over the grid's dicts (a few, once per construction)
        std::vector<std::pair<std::string, Value>> entries;
        entries.reserve(d.size());
        for (const auto &e : d) entries.emplace_back(e.first, Value::list(e.second));
        dicts.push_back(Value::map(entries));
    }
    return Value::list(dicts);
}

namespace detail {

/// One array-valued method keyword given as a method argument (exog, lengths, a partial fit's classes, a keyword Python
/// takes by position: ABI 11), BORROWED for the call: its name and the caller's Value. A None value is not sent.
struct Named {
    const char *key;
    const Value *value;
};

/// The buffers a constructor or set_params LENT to the core (MOJOLEARN_VALUE_LENT), by parameter name: a model holds
/// them beside its state (shared, never copied) until the state is freed or the value replaced (ABI 11, decision (q)).
/// Every buffer held is a std::vector<double> (only ARRAY values are lent: Pack::add), so get_param may cast it back.
using Lent = std::vector<std::pair<std::string, std::shared_ptr<const void>>>;

/// lane forms-a (ABI 15): the key a lent FLOAT32 buffer is held under (its parameter's name behind "\x1e", a byte no
/// parameter name holds), so get_param's cast of a lent buffer to std::vector<double> never meets it; set_params
/// releases both keys of a parameter it sets again.
inline std::string f32_lent_key(const std::string &key) { return "\x1e" + key; }

/// The named values of one call as the C API takes them (keys, kinds, numbers, integers, texts, tuples, handles): one
/// entry per value, with every string and number list BORROWED from the Values (which outlive the call). A pack made
/// to LEND (a constructor's, set_params') or-s MOJOLEARN_VALUE_LENT into the kind of EVERY ARRAY value (lane
/// adapters-thin, row 9: whatever its size or param; the core alone decides view or copy) and keeps a share of its
/// buffer (lent()), which the model then holds: the core may keep the pointer for the state's life.
class Pack {
public:
    explicit Pack(bool lend = false) noexcept : lend_(lend) {}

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
        if (v.kind_ == MOJOLEARN_VALUE_TEXT && v.text_.find('\0') != std::string::npos) {
            // a TEXT value ends at its NUL (`const char *`), so a text holding one would be cut there in silence: it
            // travels as a TREE of one TEXT leaf with its length instead, held by this pack for the call; the core
            // takes it where it can (a tokenizer's text) and refuses it in its own words elsewhere
            held_.push_back(std::make_shared<const Value>(Value::text_leaf(v.text_)));
            add(key, *held_.back());
            return;
        }
        if (v.kind_ == MOJOLEARN_VALUE_DICT && v.has_text_) {
            // a dict of text keys as get_param answered it (its keys NUL-ended): sent as `Value::dict` sends one
            const std::vector<std::string> names = v.items();
            std::vector<std::pair<std::string, double>> entries;
            entries.reserve(names.size());
            for (std::size_t k = 0; k < names.size() && k < v.numbers_.size(); ++k)  // small-loop(the dict's entries)
                entries.emplace_back(names[k], v.numbers_[k]);
            held_.push_back(std::make_shared<const Value>(Value::dict(entries)));
            add(key, *held_.back());
            return;
        }
        keys_.push_back(key);
        std::int64_t kind = v.kind_;
        numbers_.push_back(v.number_);
        integers_.push_back(v.integer_);
        texts_.push_back(v.has_text_ ? v.text_.c_str() : nullptr);
        // an INTEGERS value's tuples[i] points at its int64 elements (capi/mojolearn_core.h MOJOLEARN_VALUE_INTEGERS:
        // the C type of `tuples` is double**, the words are read as int64 by the core); an ARRAY's at its shared doubles
        if (v.shaped_bytes_) {
            // lane w560-array-params (Value::shaped): tuples[i] is one mojolearn_strided of the value's shape and
            // element type over its bytes, held by this pack for the call (the value keeps the bytes); never lent
            auto d = std::make_shared<mojolearn_strided>(detail::describe(
                v.shaped_bytes_->empty() ? nullptr : v.shaped_bytes_->data(), v.shaped_dtype_,
                static_cast<int>(v.shaped_shape_.size()), v.shaped_shape_.data()));
            tuples_.push_back(reinterpret_cast<const double *>(d.get()));
            descs_.push_back(std::move(d));
            shaped_.push_back(v.shaped_bytes_);
            if (v.bools_) {
                kind |= MOJOLEARN_VALUE_BOOLS;  // lane wiring-rows: a boolean mask, never positions
            }
        } else if (v.kind_ == (MOJOLEARN_VALUE_ARRAY | MOJOLEARN_VALUE_STRIDED) && v.f32_) {
            // lane forms-a (ABI 15, Value::float32): tuples[i] is one mojolearn_strided over the shared float32 buffer
            // (row-major; a vector rank 1), held by this pack for the call; a lending pack LENDS it (the core decides
            // view or copy) and keeps a share of the buffer for the model
            const std::int64_t n = static_cast<std::int64_t>(v.f32_->size());
            const std::int64_t cols = static_cast<std::int64_t>(v.number_);
            const std::int64_t extents[2] = {cols > 0 ? n / cols : n, cols};
            auto d = std::make_shared<mojolearn_strided>(detail::describe(
                v.f32_->empty() ? nullptr : v.f32_->data(), MOJOLEARN_DTYPE_F32, cols > 0 ? 2 : 1, extents));
            tuples_.push_back(reinterpret_cast<const double *>(d.get()));
            descs_.push_back(std::move(d));
            if (lend_) {
                kind |= MOJOLEARN_VALUE_LENT;
                lent_.emplace_back(f32_lent_key(key), std::shared_ptr<const void>(v.f32_));
            }
        } else if (v.kind_ == MOJOLEARN_VALUE_ESTIMATOR_LIST && v.has_text_) {
            // lane w712: tuples[i] is the names' descriptor with their byte count (the header's "DESCRIBED TEXTS"), held
            // by this pack for the call: a name may hold any character but NUL, which the core refuses
            auto d = std::make_shared<mojolearn_strided>(
                detail::describe(v.text_.data(), MOJOLEARN_DTYPE_TEXT, 1, &v.integer_, nullptr, 1));
            d->count = static_cast<std::int64_t>(v.text_.size());
            tuples_.push_back(reinterpret_cast<const double *>(d.get()));
            descs_.push_back(std::move(d));
            kind |= MOJOLEARN_VALUE_STRIDED;
        } else if (v.kind_ == MOJOLEARN_VALUE_TEXT_COLUMN) {
            // lane w663 (task L2): a TEXT COLUMN: texts[i] its bytes (above), tuples[i] its int64 offsets, numbers[i] 8
            tuples_.push_back(v.offsets_ ? reinterpret_cast<const double *>(v.offsets_->data()) : nullptr);
        } else if (v.kind_ == MOJOLEARN_VALUE_INTEGERS || v.kind_ == MOJOLEARN_VALUE_DATETIMES) {
            // (DATETIMES, ABI 11: laid out as INTEGERS, its int64 nanoseconds.) Never lent: the core converts an
            // INTEGERS / DATETIMES value into its own int64 copy (wiring-contracts "## LENT" (1)), so no flag and no
            // buffer kept
            tuples_.push_back(v.exact_ && !v.exact_->empty() ? reinterpret_cast<const double *>(v.exact_->data())
                                                             : nullptr);
        } else if (v.kind_ == MOJOLEARN_VALUE_ARRAY) {
            // the ARRAY's shared buffer IS contiguous row-major float64 (Value::array takes a row-major vector, or
            // copies a Matrix<double> row-major once), so it is lent as it is, every size (the core views or copies)
            tuples_.push_back(v.array_ && !v.array_->empty() ? v.array_->data() : nullptr);
            if (lend_ && v.array_) {
                kind |= MOJOLEARN_VALUE_LENT;
                lent_.emplace_back(key, std::shared_ptr<const void>(v.array_));
            }
        } else {
            tuples_.push_back(v.numbers_.empty() ? nullptr : v.numbers_.data());
        }
        kinds_.push_back(kind);
        // (an ESTIMATOR_LIST's handles; lane wire-gen: a TENSORS value's ids, a BYTES value's lengths, ABI 13)
        // (ABI 14: a TREE value's node words)
        handles_.push_back((v.kind_ == MOJOLEARN_VALUE_ESTIMATOR_LIST || v.kind_ == MOJOLEARN_VALUE_TENSORS ||
                            v.kind_ == 15 || v.kind_ == MOJOLEARN_VALUE_TREE) && !v.handles_.empty()
                               ? v.handles_.data() : nullptr);
        if (lend_) {
            // a nested model's lent buffers, borrowed by the outer state's clone of it (none for most values)
            for (const std::shared_ptr<const void> &held : v.nested_lent_) lent_.emplace_back(key, held);
        }
    }

    void add_all(const Keywords &keywords) {
        reserve(keys_.size() + keywords.size());
        for (const auto &item : keywords.items()) add(name_c(item.first, "a keyword's name"), item.second);
    }

    /// The number, bool, text or None given under `key` (the last one), a copy; nullopt for none and for any other kind
    /// (objects.hpp `HeldFit::answered`: once per object a function answers).
    std::optional<Value> plain(std::string_view key) const {
        for (std::size_t k = keys_.size(); k-- > 0;) {  // small-loop(the values given)
            if (key != keys_[k]) continue;
            switch (kinds_[k]) {
                case MOJOLEARN_VALUE_NONE: return Value();
                case MOJOLEARN_VALUE_BOOL: return Value(integers_[k] != 0);
                case MOJOLEARN_VALUE_INT: return Value(integers_[k]);
                case MOJOLEARN_VALUE_FLOAT: return Value(numbers_[k]);
                case MOJOLEARN_VALUE_TEXT: return Value(texts_[k]);
                default: return std::nullopt;
            }
        }
        return std::nullopt;
    }

    /// The method arguments that travel as keywords (detail::Named), each present (not None) one added, borrowed.
    void add_named(std::initializer_list<Named> extra) {
        for (const Named &n : extra) {
            if (n.value != nullptr && n.value->kind() != MOJOLEARN_VALUE_NONE) add(n.key, *n.value);
        }
    }

    /// The buffers this pack lent (a lending pack's ARRAY and INTEGERS values), by key.
    const Lent &lent() const noexcept { return lent_; }

    std::int64_t size() const noexcept { return static_cast<std::int64_t>(keys_.size()); }
    const char *const *keys() const noexcept { return keys_.empty() ? nullptr : keys_.data(); }
    const std::int64_t *kinds() const noexcept { return kinds_.empty() ? nullptr : kinds_.data(); }
    const double *numbers() const noexcept { return numbers_.empty() ? nullptr : numbers_.data(); }
    const std::int64_t *integers() const noexcept { return integers_.empty() ? nullptr : integers_.data(); }
    const char *const *texts() const noexcept { return texts_.empty() ? nullptr : texts_.data(); }
    const double *const *tuples() const noexcept { return tuples_.empty() ? nullptr : tuples_.data(); }
    const std::int64_t *const *handles() const noexcept { return handles_.empty() ? nullptr : handles_.data(); }

    // (Deleted, lane behind-c-a E1: takes_handles, the scan of a fit's keyword kinds that chose
    // mojolearn_member_call_named over mojolearn_member_fit: every fit is that one call.)

private:
    bool lend_ = false;
    std::vector<const char *> keys_;
    std::vector<std::int64_t> kinds_;
    std::vector<double> numbers_;
    std::vector<std::int64_t> integers_;
    std::vector<const char *> texts_;
    std::vector<const double *> tuples_;
    std::vector<const std::int64_t *> handles_;
    Lent lent_;
    // lane forms-a: the strided descriptors of float32 values, held for the call (shared: a Pack stays copyable)
    std::vector<std::shared_ptr<mojolearn_strided>> descs_;
    // the TREE forms of texts holding a NUL byte (add), held for the call (shared: a Pack stays copyable)
    std::vector<std::shared_ptr<const Value>> held_;
    // lane w560-array-params: the bytes of the shaped values the descriptors point at, held for the call
    std::vector<std::shared_ptr<std::vector<unsigned char>>> shaped_;
};

/// One field of a generated params struct P (lane thin6-g1, decided item 7): its Python name and the member.
template <class P>
struct Field {
    const char *name;
    std::optional<Value> P::*member;
};

/// A generated params struct's pack() as ONE call over its field table (lane thin6-g1, decided item 7: the struct's
/// fields stay typed, one line each; was one generated `if (field) pack.add(...)` line per field): every set field by
/// its Python name, in the struct's order, borrowed from `p` (keep it alive for the call); an unset field is not sent.
/// `kwargs`: a **kwargs class's pass-through keywords, after the fields.
template <class P>
Pack pack_fields(const P &p, bool lend, std::initializer_list<Field<P>> fields, const Keywords *kwargs = nullptr) {
    Pack pack_values(lend);
    pack_values.reserve(fields.size());
    for (const Field<P> &f : fields) {  // driver-loop: over the struct's fields (once per construction or call)
        const std::optional<Value> &v = p.*(f.member);
        if (v) pack_values.add(f.name, *v);
    }
    if (kwargs != nullptr) pack_values.add_all(*kwargs);
    return pack_values;
}

/// A generated wrapper's named values: its params struct's, then the keywords given (borrowed, as every value of a Pack).
inline Pack with(Pack values, const Keywords &keywords) {
    values.add_all(keywords);
    return values;
}

/// lane w885: the same field table as the Pack of a function's own call, or as Keywords (each set field by its name), what
/// a call in a Session sends (session_functions.hpp). The last argument only names which.
template <class P>
Pack pack_fields(const P &p, bool lend, std::initializer_list<Field<P>> fields, const Keywords *kwargs, Pack *) {
    return pack_fields<P>(p, lend, fields, kwargs);
}
template <class P>
Keywords pack_fields(const P &p, bool, std::initializer_list<Field<P>> fields, const Keywords *kwargs, Keywords *) {
    Keywords named;
    for (const Field<P> &f : fields) {  // driver-loop: over the struct's fields (once per call)
        const std::optional<Value> &v = p.*(f.member);
        if (v) named.set(f.name, *v);
    }
    if (kwargs != nullptr) {
        for (const auto &item : kwargs->items()) named.set(item.first, item.second);  // small-loop(as above)
    }
    return named;
}

/// lane w664 (the manifest's class-level "varargs": Sequential({nn::Linear(...), nn::ReLU()}) / Sequential(a, b)): the
/// constructor's items as the list field's ONE estimator-list value, the value `params.layers =
/// Value::estimators({...})` sets (the same C call); no item leaves the field as the caller set it (`Sequential({})` is
/// the plain constructor's call). Once per construction; the items are declarations the core copies (temporaries are
/// fine). Both forms at once (items here and the field set) are refused: one would be dropped. Lane w664a: in the words
/// every language's varargs form refuses it with (`cls`, `param`: the class's and the parameter's Python names).
template <class P>
P &with_items(P &params, std::optional<Value> &field, std::initializer_list<Nested> items, const char *cls,
              const char *param) {
    if (items.size() == 0) return params;
    if (field) {
        throw Error(std::string("TypeError: ") + cls + "() got " + param +
                    " twice: as the arguments and by name; give them once");
    }
    field = Value::estimators(std::vector<Nested>(items.begin(), items.end()));
    return params;
}

/// lane w664: a varargs constructor's template arguments are models (layer declarations), at least one, and not one
/// model of the class itself (that call is the copy or move constructor)
template <class Self, class... L>
inline constexpr bool varargs_items_v = sizeof...(L) > 0 && (std::is_base_of_v<Model, L> && ...) &&
                                         !(sizeof...(L) == 1 && (std::is_same_v<Self, L> && ...));

/// A call's keywords and its keyword arguments (`extra`), packed once; `lend`: a constructor's or set_params' pack.
inline Pack pack(const Keywords &keywords, std::initializer_list<Named> extra = {}, bool lend = false) {
    Pack p(lend);
    p.reserve(keywords.size() + extra.size());
    p.add_all(keywords);
    p.add_named(extra);
    return p;
}

/// THE CALL'S ARRAY BLOCK from its keyword arrays (Keywords::array), each with its own rank, extents and dtype as the
/// Input holds them (a SparseMatrix / Table its descriptor, rank 2). The ONE builder every mojolearn_member_call_named
/// of this header uses (audit of lane behind-c-a: the keyword arrays were built in three places and DROPPED by call_list,
/// list_into and call_pair, which passed an empty block). No keyword array: nothing allocated, every pointer NULL.
class ArrayBlock {
public:
    /// (the admit form with no declared arrays: every keyword array by name; lane adapters-b-owed: was a second copy of
    /// the loop below)
    explicit ArrayBlock(const Keywords &keywords) : ArrayBlock(std::vector<Input>{}, std::vector<std::string>{}, keywords) {}
    /// An ADMIT method's block (lane adopt-go-cpp, core-forms "call_admit's keyword arrays"): its declared arrays in
    /// order (an absent optional one NULL, rank 0), named by `keys` when given, else positional (key "", taken by the
    /// core's member_array_block before the named ones); then the caller's keyword arrays (Keywords::array) by name, which
    /// call_admit dropped. Keys are sent only when some entry is named (none: NULL, as before).
    ArrayBlock(const std::vector<Input> &arrays, const std::vector<std::string> &keys, const Keywords &keywords) {
        const auto &given = keywords.arrays();
        const std::size_t n = arrays.size();
        const std::size_t total = n + given.size();
        if (total == 0) return;
        const bool named = !keys.empty() || !given.empty();
        if (named) keys_.reserve(total);
        ptrs_.reserve(total);
        ranks_.reserve(total);
        dtypes_.reserve(total);
        shapes_.reserve(total);
        for (std::size_t k = 0; k < n; ++k)  // driver-loop: over the method's declared arrays (a few)
            push(named, k < keys.size() ? name_c(keys[k], "an array's name") : "", arrays[k]);
        for (const auto &e : given) push(true, name_c(e.first, "an array's name"), e.second);  // driver-loop: the caller's keyword arrays
    }
    /// A construction's block (mojolearn_estimator_new_with_block): every entry in order, absent ones too; keys sent only
    /// when some entry is named (lane adapters-b-owed: was its own copy of the loop in Model's constructor).
    explicit ArrayBlock(const std::vector<std::pair<std::string, Input>> &block) {
        if (block.empty()) return;
        const bool named = std::any_of(block.begin(), block.end(), [](const auto &e) { return !e.first.empty(); });
        if (named) keys_.reserve(block.size());
        ptrs_.reserve(block.size());
        ranks_.reserve(block.size());
        dtypes_.reserve(block.size());
        shapes_.reserve(block.size());
        for (const auto &e : block) push(named, name_c(e.first, "an array's name"), e.second);  // driver-loop: the construction's arrays
    }
    /// A function's arrays (mojolearn_function_call): the present ones by name, an absent one left out (lane
    /// adapters-b-owed: was its own copy of the loop in FunctionTable::call_locked).
    ArrayBlock(const char *const *names, const Input *arrays, std::size_t n) {
        keys_.reserve(n);
        ptrs_.reserve(n);
        ranks_.reserve(n);
        dtypes_.reserve(n);
        shapes_.reserve(n);
        for (std::size_t i = 0; i < n; ++i)  // driver-loop: over the function's arrays (a few)
            if (arrays[i].present()) push(true, names[i], arrays[i]);
    }
    std::int64_t size() const noexcept { return static_cast<std::int64_t>(ptrs_.size()); }
    const char *const *keys() const noexcept { return keys_.empty() ? nullptr : keys_.data(); }
    const void *const *ptrs() const noexcept { return ptrs_.empty() ? nullptr : ptrs_.data(); }
    const std::int64_t *ranks() const noexcept { return ranks_.empty() ? nullptr : ranks_.data(); }
    const std::int64_t *const *shapes() const noexcept { return shapes_.empty() ? nullptr : shapes_.data(); }
    const std::int64_t *dtypes() const noexcept { return dtypes_.empty() ? nullptr : dtypes_.data(); }

private:
    /// One entry (the one form of every array of a block): its pointer (absent: NULL; present and empty: non-NULL,
    /// Input::block_data), rank, extents and dtype (an absent one F32, rank 0), its key when the block is named.
    void push(bool named, const char *key, const Input &a) {
        if (named) keys_.push_back(key);
        ptrs_.push_back(a.block_data());
        ranks_.push_back(a.rank());
        dtypes_.push_back(a.present() ? a.dtype() : MOJOLEARN_DTYPE_F32);
        shapes_.push_back(a.shape());
    }

    std::vector<const char *> keys_;
    std::vector<const void *> ptrs_;
    std::vector<std::int64_t> ranks_, dtypes_;
    std::vector<const std::int64_t *> shapes_;
};

/// True when no keyword argument of `extra` is given (each None or absent).
inline bool none_given(std::initializer_list<Named> extra) noexcept {
    for (const Named &n : extra) {
        if (n.value != nullptr && n.value->kind() != MOJOLEARN_VALUE_NONE) return false;
    }
    return true;
}

/// The method `method` of `estimator` as the core describes it (the generic Estimator's path: one lookup per call).
inline Method method_of(const char *estimator, const char *method) {
    std::int64_t op = 0, fit_output = 0, inputs = 0, output = 0, dtype = 0, role = 0, query = -1, rank = 0;
    check(mojolearn_estimator_method(estimator, method, 0, nullptr, 0, nullptr, &op, &fit_output, &inputs, &output,
                                     &dtype, &role, &query),
          "estimator_method");
    check(mojolearn_estimator_method_output(estimator, method, 0, nullptr, 0, nullptr, nullptr, &rank),
          "estimator_method_output");
    return Method{op, fit_output, inputs, output, query, role, rank};
}

/// The query field of a call's flags (capi/mojolearn_core.h mojolearn_member_call: the query + 1, 0 none).
constexpr std::int64_t query_flags(const Method &m) noexcept { return m.query >= 0 ? m.query + 1 : 0; }

/// Frees a RESULT handle when it goes (mojolearn_result_free: 0 is nothing to free; a refused free is ignored). Declared
/// before the call that fills it, so a refusal's Error is built (its text read) before the destructor's C call.
struct ResultGuard {
    std::int64_t handle = 0;
    ResultGuard() noexcept = default;
    ResultGuard(const ResultGuard &) = delete;
    ResultGuard &operator=(const ResultGuard &) = delete;
    ~ResultGuard() {
        if (handle != 0) (void)mojolearn_result_free(handle);
    }
};

/// THE DST BLOCK of one call (mojolearn_member_call_named's n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes; lane
/// adopt-go-cpp, as the Rust adapter's DstBlock): n output buffers, each with its rank, shape pointer and dtype, all
/// the caller's (its stack or its vectors); the default: none, NULL to the core.
struct DstBlock {
    std::int64_t n = 0;
    void *const *data = nullptr;
    const std::int64_t *ranks = nullptr;
    const std::int64_t *const *shapes = nullptr;
    const std::int64_t *dtypes = nullptr;
};

/// THE FUNCTION-CALL COUNT (audit adopt-go-cpp; audit predict-cache): bumped by every function call of this header
/// (a function may fit the estimators it is given). A presented form a model kept (Model::call_form) is used only while
/// the count is the one it was asked at. THE RULE (audit predict-cache): a model's OWN call that may change its state (a
/// fit, a partial step, a call with a query word or asking its warnings, set_params, set_attribute) drops ITS kept forms
/// (Model::own_changed: the per-model count, kept as the forms themselves); only a function call reaches a state through
/// another handle: a meta-estimator CLONES the nested estimators it is given when it is made (capi/mojolearn_core.h
/// MOJOLEARN_VALUE_ESTIMATOR) and the states an attribute hands back are new states. (Was bumped by every fit of any
/// model: a serving loop lost its forms whenever another model fitted.)
inline std::atomic<std::uint64_t> form_generation{0};
inline void state_may_change() noexcept { form_generation.fetch_add(1); }

/// The ops whose plain call (no query word, no warnings asked) changes no state: predict, predict_proba, decision,
/// score, transform, inverse_transform, predict_std, score_samples, get_feature_names_out.
/// (The list is the manifest's ops_keep_state, generated into words.hpp; was a list of compares here.)
inline bool plain_query_op(std::int64_t op) noexcept { return generated::op_keeps_state(op); }

} // namespace detail

// ---- outputs of any rank, by name: a function's, a method's RESULT ------------------------------------------------

/// An owning array of any rank (0 .. 8) in the element type the core gave it (MOJOLEARN_DTYPE_*), row-major: a
/// function's or a method's array output, an attribute of a run-time shape. Read it as its own element type (data<T>()
/// refuses another one).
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
    const void *raw() const noexcept { return bytes_.get(); }

    /// Its elements as T (detail::array_dtype: a C64 output is std::complex<float>, a U8 one std::uint8_t, ...); another
    /// element type is refused. A DATETIME_NS array is read as std::int64_t nanoseconds, an ESTIMATOR one as the
    /// std::int64_t state handles (owned by the Outputs that read them: Outputs::take_models).
    template <class T>
    const T *data() const {
        const std::int64_t want = detail::array_dtype<T>();
        const bool ns = (dtype_ == MOJOLEARN_DTYPE_DATETIME_NS || dtype_ == MOJOLEARN_DTYPE_ESTIMATOR) &&
                        want == MOJOLEARN_DTYPE_I64;
        if (want != dtype_ && !ns) {
            throw Error("TypeError: mojolearn: this array's elements are of dtype " + std::to_string(dtype_) +
                        ", not " + std::to_string(want));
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

class Outputs;

/// A warning a fit or a RESULT left, as Python raises it: its category (MOJOLEARN_NOTICE_CATEGORY_*) and its text.
struct Warning {
    std::int64_t category = 0;
    std::string text;

    /// Python's class of the warning ("UserWarning", "RuntimeWarning", ...; "Warning" for a category the core does not
    /// name): the manifest's notice_categories (words.hpp `category_word`; was a table here).
    const char *category_name() const noexcept { return generated::category_word(category); }

    /// What the warning is, for a program: the fields a refusal has (Error::field) as (name, value), "error" the core's
    /// stable identifier ("NOT_CONVERGED"; "" for a warning about none of their conditions), "operation", "argument",
    /// "reason", "supported" and "see". `operation` is what was called ("Lasso"), "" to read it from the words. Worked out
    /// when asked.
    std::vector<std::pair<std::string, std::string>> details(const std::string &operation = std::string()) const {
        std::int64_t result = 0;
        std::int64_t rc = mojolearn_notice_details(text.c_str(), operation.empty() ? nullptr : operation.c_str(), &result);
        if (rc != 0) throw detail::core_error(rc, "notice_details");
        struct Freed {  // (the RESULT freed on every path)
            std::int64_t handle;
            ~Freed() { (void)mojolearn_result_free(handle); }
        } freed{result};
        detail::ResultRead read;
        rc = read.read(result);
        if (rc != 0) throw detail::core_error(rc, "result_read");
        std::vector<std::pair<std::string, std::string>> found;
        for (std::int64_t i = 0; i < read.count(); ++i) {  // small-loop(the six fields)
            const std::string &name = read.names[static_cast<std::size_t>(i)];
            found.emplace_back(name, read.text(name));
        }
        return found;
    }
};

class Outputs;

namespace detail {
class FunctionTable;
struct Adopted;
struct NestedBuild;
// handles_given (lane adopt-go-cpp, core-forms AUDIT ADDENDA): an ESTIMATOR field holds the handles THE CALLER GAVE
// (get_params', present's): read as words, never owned (a function's or a method's are NEW states the caller owns)
inline Outputs read_result(std::int64_t handle, bool handles_given = false);
// lane fields-form: the same over the RESULT's one read (ResultRead, defined above)
inline Outputs read_result(const ResultRead &r, bool handles_given);
} // namespace detail

/// The outputs of one call, by name: a function's visible outputs, or a method's (several outputs, data-sized ones
/// kept in a RESULT, text ones): numbers, arrays of any rank and texts. An output absent for the call's values is not
/// present (present false; a number reads NaN). Every field the call's RESULT kept is here once, read once: a visible
/// output by its name (a nested one, "<output>.<i>" fields, as one entry with its `tree`: nested(name)), and the
/// fields of no visible output after them. A field of state handles (MOJOLEARN_DTYPE_ESTIMATOR: a function
/// returning an estimator) holds NEW states owned here until take_models() makes them models (else freed with the
/// Outputs). warnings(): the RESULT's warnings (mojolearn_result_notice), also given to the warning handler once.
/// lane wire-gen2 (C60 "output" "same" / "csr"): a method's answer for a SparseMatrix X, in CSR form. When
/// `same_structure` is true, `indices` / `indptr` are empty and the answer has X's own structure (its `data` in X's
/// stored order). Each part is the RESULT's field in the CORE'S OWN dtype (lane adapters-cost round 2, as
/// Sequential.predict's AnyArray: `data` float32 or float64, `indptr` / `indices` int32 or int64; read them with
/// data<T>() of that dtype), moved out of the call's Outputs: one copy from the RESULT, no element-by-element widening.
struct SparseResult {
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    bool same_structure = true;
    AnyArray indptr;
    AnyArray indices;
    AnyArray data;
    std::vector<Warning> warnings;
};

// (Deleted, lane thin6-g1 after thin6-core M1: `Item`, one item of a FUNCTION output's container the adapter built; the
// core nests such an output now, read by the one nested reader.)

class NestedValue;

class Outputs {
public:
    struct Entry {
        std::string name;
        std::int64_t kind = MOJOLEARN_OUTPUT_KIND_SCALAR;  // MOJOLEARN_OUTPUT_KIND_*
        bool present = false;
        double number = std::numeric_limits<double>::quiet_NaN();  // a number (a rank-0 field's value)
        AnyArray array;
        std::vector<std::string> texts;  // a TEXT output (get_feature_names_out's names): its values
        // adapters3 (wire6 W6-3): a TEXT output the core declares of rank 0 (Sequential.layers' layer name) is ONE
        // string: `text` holds it and `is_text` is set (`texts` holds it too, as its one value)
        std::string text;
        bool is_text = false;
        std::int64_t text_cols = 1;  // the texts of one row: a rank-2 TEXT field's columns (labels of several outputs)
        // the states of an ESTIMATOR field, owned until taken (Outputs::take_models), freed with the entry otherwise
        std::shared_ptr<std::vector<detail::Adopted>> states;
        // lane adapters-thin (THE CORE FORMS, rows 1, 2, 10, 20): a NESTED output (its fields "<name>.<...>" nested by
        // the RESULT's "@nesting": a split function output, a list output, a nested_result method's dict of dicts):
        // the value the one nested reader built (detail::read_result), else null
        std::shared_ptr<const NestedValue> tree;
        // a flag output as a bool (a scalar the core answers dtype BOOL, thin6-core M3); `given`: the handle answered is
        // the one the caller gave as this parameter (its own model: nothing new owned, `states` empty). (Deleted, lane
        // thin6-g1: `items` / `rows`, a function output's container the adapter built: the core nests it, `tree`.)
        std::optional<bool> flag;
        std::string given;
        // lane w687 (L4): a field that LIVES ON THE DEVICE (a Program's run on device tensors with no output arrays
        // given: MOJOLEARN_LAYOUT_DEVICE in its dtype word): the core's DLPack export of it (mojolearn_result_dlpack,
        // kDLCUDA / kDLROCM, no copy), owned here until Outputs::take_dlpack moves it out; null for every host field
        std::shared_ptr<DLPackTensor> dlpack;
    };

    std::size_t size() const noexcept { return entries_.size(); }
    const Entry &operator[](std::size_t k) const { return entries_.at(k); }

    const Entry &at(std::string_view name) const {
        for (const Entry &e : entries_) {
            if (e.name == name) return e;
        }
        throw Error("KeyError: mojolearn: no output '" + std::string(name) + "'");
    }

    /// A NESTED output by its name (lane adapters-thin: a list of arrays, a split output's parts, a dict of dicts:
    /// nested(name)["inner"]), as the core nested it; an output that is not nested is refused in words.
    const NestedValue &nested(std::string_view name) const {
        const Entry &e = at(name);
        if (!e.tree) throw Error("TypeError: mojolearn: the output '" + std::string(name) + "' is not a nested value");
        return *e.tree;
    }

    double scalar(std::string_view name) const { return at(name).number; }
    double scalar(std::size_t k) const { return entries_.at(k).number; }
    const AnyArray &array(std::string_view name) const { return at(name).array; }
    const std::vector<std::string> &texts(std::string_view name) const { return at(name).texts; }
    /// One text (a TEXT output of rank 0; adapters3, wire6 W6-3).
    const std::string &text(std::string_view name) const { return at(name).text; }
    /// An output as a nested value, moved out: its `tree` when the core nested it, else the field itself (one field).
    NestedValue take_nested(std::string_view name);
    /// The entry named `name`, or nullptr (lane forms-a: a record's part that may be absent).
    const Entry *find(std::string_view name) const noexcept {
        for (const Entry &e : entries_) {
            if (e.name == name) return &e;
        }
        return nullptr;
    }

    /// Moves output k's array out.
    AnyArray take(std::size_t k) { return std::move(entries_.at(k).array); }
    /// The entry named `name`, moved out (lane adopt-go-cpp, core-forms B2: a fit's result object built from its
    /// RESULT's fields); an entry of that name that is not present when the answer holds none.
    Entry take_entry(std::string_view name) {
        for (Entry &e : entries_) {  // small-loop(the answer's few fields)
            if (e.name == name) return std::move(e);
        }
        Entry absent;
        absent.name = std::string(name);
        return absent;
    }
    /// Output k's ONE TEXT value, moved out (lane thin3-g1, row 32: a U8 output of UTF-8 / JSON text, which the core
    /// answers as one TEXT value); empty when the output is absent.
    std::string take_text(std::size_t k) {
        // (thin4-g1: the core answers a multi-value TEXT output as ONE rank-0 TEXT; deleted: the read of a texts list's
        // first item)
        return std::move(entries_.at(k).text);
    }

    /// The NEW states of an ESTIMATOR output (pharmacometrics.from_nmtran, check_cv, get_scorer: Python returns an
    /// estimator) as models of their own classes (mojolearn_estimator_class), moved out: the caller owns them.
    std::vector<Estimator> take_models(std::string_view name);

    /// The ONE NEW state of a "state" output (read_h5ad's adata, import_model's program, importers.onnx.read's graph)
    /// as a model of class M (its generated class, SingleCellData; or Estimator), moved out: the caller owns it and the
    /// model frees it once. Refused in words when the output holds no single state (audit w632a: a function returning
    /// one state returns that model, as Python's does; no data is copied).
    template <class M>
    M take_model(std::string_view name);

    /// lane w687 (L4): the DEVICE output `name` (run_torch / run on CUDA / ROCm tensors: "output0", "output1", ...) as
    /// the owner of the core's DLPack export, moved out: hand it to your framework with `release()` (at::fromDLPack,
    /// cupy.fromDlpack; the framework then calls the deleter), or let the owner free it. The data is complete when the
    /// call returns (the core synchronized its queue). A host read of such a field is refused in the core's words; an
    /// output that is no device field is refused here in words.
    DLPackTensor take_dlpack(std::string_view name) {
        for (Entry &e : entries_) {  // small-loop(the answer's few fields)
            // (lane w687a: an export taken once is gone: a second take is refused below, never an empty owner)
            if (e.name == name && e.dlpack && *e.dlpack) return std::move(*e.dlpack);
        }
        throw Error("KeyError: mojolearn: no device output '" + std::string(name) + "' (a device output is a run's "
                    "output on CUDA / ROCm tensors given no output arrays)");
    }

    /// The warnings the call's RESULT carried, in the order Python raises them.
    const std::vector<Warning> &warnings() const noexcept { return warnings_; }

private:
    friend class detail::FunctionTable;
    friend class Model;
    friend Outputs detail::read_result(std::int64_t handle, bool handles_given);
    friend Outputs detail::read_result(const detail::ResultRead &r, bool handles_given);
    std::vector<Entry> entries_;
    std::vector<Warning> warnings_;
};

/// THE NESTED ANSWER (lane adapters-thin, THE CORE FORMS: capi/mojolearn_core.h mojolearn_result_form and the
/// "@nesting" grammar of core/result_store.mojo): a value the core answers nested, as the core nested it, read by the
/// one nested reader (detail::read_nested): None; one field (a number, a text, an array: `entry()`); a mapping of
/// values by name (FIELDS: dotted names nested; a digit key stays its text); a list or tuple of values (a list form's
/// arrays, a split output's parts, a container attribute's items in their stated types, its rows); a sparse matrix
/// (CSR). Nothing is decided here: the core wrote each item in its type, the rows' width and the CSR's shape.
/// Immutable; copies share the read.
class NestedValue {
public:
    enum class Form { none, value, mapping, list, tuple, csr };

    NestedValue() noexcept = default;

    Form form() const noexcept { return form_; }
    bool is_none() const noexcept { return form_ == Form::none; }

    /// One field (Form::value): its array, its number (rank 0), its text(s) (Outputs::Entry).
    const Outputs::Entry &entry() const {
        if (form_ != Form::value || !leaf_) throw Error("TypeError: mojolearn: this nested value is not one field");
        return *leaf_;
    }
    double number() const { return entry().number; }
    const AnyArray &array() const { return entry().array; }
    const std::string &text() const { return entry().text; }

    /// A mapping's, list's or tuple's items (a mapping in the RESULT's order, with its keys).
    std::size_t size() const noexcept { return items_.size(); }
    const NestedValue &operator[](std::size_t k) const { return items_.at(k); }
    const std::string &key(std::size_t k) const { return keys_.at(k); }
    typename std::vector<NestedValue>::const_iterator begin() const noexcept { return items_.begin(); }
    typename std::vector<NestedValue>::const_iterator end() const noexcept { return items_.end(); }
    /// A mapping's item by its key.
    const NestedValue &at(std::string_view key) const {
        for (std::size_t k = 0; k < keys_.size(); ++k) {  // driver-loop: over one mapping's few keys
            if (keys_[k] == key) return items_[k];
        }
        throw Error("KeyError: mojolearn: no item '" + std::string(key) + "'");
    }

    /// A sparse matrix (Form::csr): data, indices, indptr in the core's dtypes, its shape.
    const SparseResult &sparse() const {
        if (form_ != Form::csr || !csr_) throw Error("TypeError: mojolearn: this nested value is not a sparse matrix");
        return *csr_;
    }

    /// lane w791: a sparse answer, a function's (a mapping of its CSR parts data, indices, indptr and shape:
    /// sparse.linalg.splu's L and U) or a Form::csr value, VIEWED as the SparseMatrix a function takes (Input(view)), so it
    /// goes back in as it came. No copy: this value outlives the view.
    SparseMatrix sparse_view() const {
        if (form_ == Form::csr && csr_) return SparseMatrix::parts(csr_->rows, csr_->cols, csr_->data, csr_->indices, csr_->indptr);
        const std::int64_t *extents = at("shape").array().data<std::int64_t>();
        if (at("shape").array().size() != 2) throw Error("ValueError: mojolearn: a sparse answer's shape is two extents");
        return SparseMatrix::parts(extents[0], extents[1], at("data").array(), at("indices").array(), at("indptr").array());
    }

private:
    friend struct detail::NestedBuild;

    Form form_ = Form::none;
    std::shared_ptr<const Outputs::Entry> leaf_;
    std::vector<std::string> keys_;
    std::vector<NestedValue> items_;
    std::shared_ptr<const SparseResult> csr_;
};

namespace detail {

/// An array's elements as double, one pass (float32 / float64 / int32 / int64; empty for another dtype): a handle
/// output's words (FunctionTable's K8 forms, below).
inline std::vector<double> reals_of(const AnyArray &a) {
    switch (a.dtype()) {
    case MOJOLEARN_DTYPE_F32: return std::vector<double>(a.data<float>(), a.data<float>() + a.size());
    case MOJOLEARN_DTYPE_F64: return std::vector<double>(a.data<double>(), a.data<double>() + a.size());
    case MOJOLEARN_DTYPE_I32: return std::vector<double>(a.data<std::int32_t>(), a.data<std::int32_t>() + a.size());
    case MOJOLEARN_DTYPE_I64: return std::vector<double>(a.data<std::int64_t>(), a.data<std::int64_t>() + a.size());
    default: return {};
    }
}

/// THE NESTING of one RESULT (its "@nesting" / "@nesting_forms" / "@nesting_counts" fields, read by name once): the
/// paths whose form is not a mapping, each with its form (MOJOLEARN_NESTING_LIST / _TUPLE) and count.
struct Nesting {
    std::vector<std::string> paths;
    std::vector<std::int64_t> forms;
    std::vector<std::int64_t> counts;

    /// The form of `path` (0: a mapping or an array, the default) and its count.
    std::int64_t form_of(const std::string &path, std::int64_t *count) const {
        for (std::size_t k = 0; k < paths.size(); ++k) {  // driver-loop: over the RESULT's few nested paths
            if (paths[k] == path) {
                *count = k < counts.size() ? counts[k] : 0;
                return k < forms.size() ? forms[k] : 0;
            }
        }
        *count = 0;
        return 0;
    }
};

/// THE ONE NESTED READER's builder: the RESULT's public fields (already read, each once: read_result) placed by their
/// dotted names into the tree the grammar describes, moved, never copied (a listed rank-1 leaf becomes its elements as
/// a list / tuple of numbers, the grammar's leaf rule: a copy of a few words).
struct NestedBuild {
    struct Node {
        std::string key;
        bool is_leaf = false;
        std::shared_ptr<Outputs::Entry> leaf;
        std::vector<Node> children;
    };

    /// A path segment as the caller's key it encodes, decoded by the core (capi/mojolearn_core.h mojolearn_result_key,
    /// THE KEY SEGMENTS): the key's text, "True" / "False" / "None" for a mark. One C call over the segment in place;
    /// a segment the decoding leaves as it is (every name the core writes itself: its length unchanged) is copied as
    /// before, any other is read into one string of its decoded length (one call more). Once per mapping key.
    static std::string decode_segment(const std::string &s) {
        const auto len = static_cast<std::int64_t>(s.size());
        std::int64_t n = 0;
        if (mojolearn_result_key(s.data(), len, nullptr, nullptr, nullptr, 0, &n) != 0 || n == len) return s;
        std::string out(static_cast<std::size_t>(n) + 1, '\0');
        if (mojolearn_result_key(s.data(), len, nullptr, nullptr, out.data(), n + 1, &n) != 0) return s;
        out.resize(static_cast<std::size_t>(n));
        return out;
    }

    static Node &child(Node &at, std::string_view key) {
        for (Node &c : at.children) {  // driver-loop: over one container's few items
            if (c.key == key) return c;
        }
        at.children.emplace_back();
        at.children.back().key = std::string(key);
        return at.children.back();
    }

    /// Every field placed by its path (segments joined by '.').
    static Node place(std::vector<Outputs::Entry> &entries) {
        Node root;
        for (Outputs::Entry &e : entries) {  // driver-loop: over the RESULT's fields (once per read)
            Node *at = &root;
            std::string_view rest(e.name);
            while (true) {
                const std::size_t dot = rest.find('.');
                at = &child(*at, rest.substr(0, dot));
                if (dot == std::string_view::npos) break;
                rest = rest.substr(dot + 1);
            }
            at->is_leaf = true;
            at->leaf = std::make_shared<Outputs::Entry>(std::move(e));
        }
        return root;
    }

    static NestedValue leaf_value(std::shared_ptr<Outputs::Entry> e) {
        NestedValue v;
        v.form_ = e->present ? NestedValue::Form::value : NestedValue::Form::none;
        v.leaf_ = std::move(e);
        return v;
    }

    static NestedValue csr_value(std::shared_ptr<const SparseResult> csr) {
        NestedValue v;
        v.form_ = NestedValue::Form::csr;
        v.csr_ = std::move(csr);
        return v;
    }

    static NestedValue shared_table(const ResultRead &r, std::vector<Outputs::Entry> fields) {
        NestedValue v;
        v.form_ = NestedValue::Form::mapping;
        if (!fields.empty()) {
            auto table = leaf_value(std::make_shared<Outputs::Entry>(std::move(fields.front())));
            for (std::int64_t i = 0; i < r.count(); ++i) {
                v.keys_.push_back(decode_segment(r.names[static_cast<std::size_t>(i)]));
                v.items_.push_back(table);
            }
        }
        return v;
    }

    /// One element of a listed rank-1 leaf as a rank-0 field of its dtype.
    static NestedValue element(const Outputs::Entry &e, std::int64_t k) {
        auto one = std::make_shared<Outputs::Entry>();
        one->name = e.name + "." + std::to_string(k);
        one->kind = e.kind;
        one->present = true;
        const std::int64_t size = element_size(e.array.dtype());
        one->array = AnyArray(e.array.dtype(), 0, nullptr);
        if (size > 0) std::memcpy(one->array.raw(), static_cast<const unsigned char *>(e.array.raw()) + k * size,
                                  static_cast<std::size_t>(size));
        const std::vector<double> w = reals_of(one->array);
        if (!w.empty()) one->number = w[0];
        return leaf_value(std::move(one));
    }

    static NestedValue build(Node &node, const std::string &path, const Nesting &nesting) {
        std::int64_t count = 0;
        const std::int64_t form = nesting.form_of(path, &count);
        NestedValue v;
        if (node.is_leaf && node.children.empty()) {
            if ((form == MOJOLEARN_NESTING_LIST || form == MOJOLEARN_NESTING_TUPLE) && node.leaf->present &&
                node.leaf->array.rank() == 1) {
                v.form_ = form == MOJOLEARN_NESTING_LIST ? NestedValue::Form::list : NestedValue::Form::tuple;
                const std::int64_t n = node.leaf->array.size();
                for (std::int64_t k = 0; k < n; ++k) {  // driver-loop: over one listed leaf's few elements
                    v.keys_.push_back(std::to_string(k));
                    v.items_.push_back(element(*node.leaf, k));
                }
                return v;
            }
            return leaf_value(std::move(node.leaf));
        }
        if (form == MOJOLEARN_NESTING_LIST || form == MOJOLEARN_NESTING_TUPLE) {
            // a list / tuple: its items 0 .. count-1 in order (an item with no field: an empty mapping)
            v.form_ = form == MOJOLEARN_NESTING_LIST ? NestedValue::Form::list : NestedValue::Form::tuple;
            v.items_.reserve(static_cast<std::size_t>(count < 0 ? 0 : count));
            for (std::int64_t k = 0; k < count; ++k) {  // driver-loop: over one container's items
                const std::string key = std::to_string(k);
                Node *found = nullptr;
                for (Node &c : node.children) {
                    if (c.key == key) found = &c;
                }
                v.keys_.push_back(key);
                if (found == nullptr) {
                    NestedValue empty;
                    empty.form_ = NestedValue::Form::mapping;
                    v.items_.push_back(std::move(empty));
                } else {
                    v.items_.push_back(build(*found, path.empty() ? key : path + "." + key, nesting));
                }
            }
            return v;
        }
        v.form_ = NestedValue::Form::mapping;
        v.items_.reserve(node.children.size());
        for (Node &c : node.children) {  // driver-loop: over one mapping's keys
            // audit core-asks: the caller's key a segment encodes (THE KEY SEGMENTS), as Go's decodeSegment and
            // Rust's segment read it (a label key of LogisticRegressionCV.scores_, a dict parameter's key); the path
            // below keeps the segment as written
            v.keys_.push_back(decode_segment(c.key));
            v.items_.push_back(build(c, path.empty() ? c.key : path + "." + c.key, nesting));
        }
        return v;
    }
};

} // namespace detail

inline NestedValue Outputs::take_nested(std::string_view name) {
    for (Entry &e : entries_) {  // driver-loop: over the call's few outputs
        if (e.name != name) continue;
        if (e.tree) return *e.tree;
        return detail::NestedBuild::leaf_value(std::make_shared<Entry>(std::move(e)));
    }
    throw Error("KeyError: mojolearn: no output '" + std::string(name) + "'");
}

/// One (train, test) split of a lazy split (Windows): the core's pair, two int64 index arrays, shared with the window's
/// answer (no copy).
struct Split {
    NestedValue pair;  // a TUPLE of two leaves (the RESULT's "<j>.0" and "<j>.1")
    const AnyArray &train() const { return pair[0].array(); }
    const AnyArray &test() const { return pair[1].array(); }
};

namespace detail {

/// A splitter's answer as its (train, test) splits (thin4-g1: every splitter's split and split_window state "pairs";
/// the core answers the list of pairs, "<j>.0" / "<j>.1", one top-level entry per split): each entry's pair, shared
/// with the answer (no copy of an index array). Nothing is cut here. (Deleted: the four flat outputs train /
/// train_ends / test / test_ends a caller cut by the ends.)
inline std::vector<Split> splits_of(const Outputs &answer) {
    std::vector<Split> out;
    out.reserve(answer.size());
    for (std::size_t k = 0; k < answer.size(); ++k) {  // driver-loop: over the answer's splits
        const Outputs::Entry &e = answer[k];
        if (!e.tree || e.tree->size() != 2) {
            throw Error("RuntimeError: mojolearn: the split '" + e.name + "' is not a (train, test) pair");
        }
        out.push_back(Split{*e.tree});
    }
    return out;
}

} // namespace detail

/// AN ANSWER READ A WINDOW AT A TIME (lane adapters-thin, leftover; the manifest's "iterated": LeavePOut.split over
/// split_window): Python's generator, as C++ walks it: next() asks the core for the next window of at most `chunk`
/// splits (one window call, answered as its (train, test) splits: detail::splits_of) and moves them out; false past
/// the last split. The total is the core's (one count call, made when the Windows is made). Nothing is computed here.
/// A generated method's Windows views its X and its model (as any Input does): both must outlive the walk. (thin4-g1:
/// defined after Split, so the window function's type names a complete Split.)
class Windows {
public:
    Windows(std::function<std::vector<Split>(std::int64_t start, std::int64_t count)> window, std::int64_t total,
            std::int64_t chunk)
        : window_(std::move(window)), total_(total), chunk_(chunk > 0 ? chunk : 1) {}

    /// The next window's splits into `out` (its items replaced); false (and `out` untouched) past the last split.
    bool next(std::vector<Split> &out);
    /// The number of splits in all (the core's count).
    std::int64_t total() const noexcept { return total_; }

private:
    std::function<std::vector<Split>(std::int64_t, std::int64_t)> window_;  // a window method's splits
    std::int64_t total_ = 0;
    std::int64_t chunk_ = 1;
    std::int64_t start_ = 0;
};

inline bool Windows::next(std::vector<Split> &out) {
    if (start_ >= total_) return false;
    std::vector<Split> window = window_(start_, chunk_);
    start_ += chunk_;
    out = std::move(window);
    return true;
}

namespace detail {

/// The count an output holds: an iterated answer's total, the core's rank-0 field (read_fields set its number; thin5-g1:
/// no "an array's one element is the count" rule of this adapter). A field that is not a number is refused.
inline std::int64_t count_of(const Outputs &outputs, std::string_view name) {
    const Outputs::Entry &e = outputs.at(name);
    if (e.number != e.number) {  // (NaN: not a rank-0 field)
        throw Error("RuntimeError: mojolearn: the core's " + std::string(name) + " is not one number");
    }
    return static_cast<std::int64_t>(e.number);
}

// (Deleted, lane fields-form: result_texts, a TEXT field by name in two calls; read_texts answers it from the
// RESULT's one read.)

/// An int64 field read by name, or empty.
inline std::vector<std::int64_t> result_words(std::int64_t handle, const char *name) {
    std::int64_t rows = 0, cols = 0, dtype = 0;
    if (mojolearn_result_get(handle, name, nullptr, 0, -1, &rows, &cols, &dtype) != 0) return {};
    std::vector<std::int64_t> out(static_cast<std::size_t>(checked_count(rows, cols == 0 ? 1 : cols)));
    if (!out.empty()) {
        check(mojolearn_result_get(handle, name, out.data(), static_cast<std::int64_t>(out.size() * 8),
                                   MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype),
              "result_get");
    }
    return out;
}

/// The RESULT's one read, its refusal thrown in the core's words (lane fields-form).
inline ResultRead read_whole(std::int64_t handle) {
    ResultRead r;
    check(r.read(handle), "result_read");
    return r;
}

/// An answer and its read in ONE call (lane fields-form: mojolearn_estimator_present_read / _get_params_read):
/// `call(form, words, n_fields, names, names_cap)` makes the call, writing its RESULT into `*handle` (the caller's
/// guard, which frees it on every path, a refusal included); then the second read only when the capacity was short.
template <class Call>
inline ResultRead read_with(const std::int64_t *handle, const char *what, Call call) {
    ResultRead r;
    r.prepare();
    check(call(r.form, r.words.data(), ResultRead::kFields, &r.buf[0], ResultRead::kNames), what);
    check(r.finish(*handle), "result_read");
    return r;
}

/// A TEXT field of the one read as its NUL-ended values (result_texts' answer, copied from the read: no C call), or
/// empty when the read does not list it or it is not TEXT.
inline std::vector<std::string> read_texts(const ResultRead &r, const std::string &name) {
    const std::int64_t k = r.index_of(name);
    if (k < 0 || r.at(k)[1] != MOJOLEARN_DTYPE_TEXT) return {};
    const auto *data = reinterpret_cast<const char *>(static_cast<std::intptr_t>(r.at(k)[12]));
    const std::string_view raw = data == nullptr ? std::string_view() :
        std::string_view(data, static_cast<std::size_t>(r.at(k)[11]));
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start < raw.size()) {  // driver-loop: over the field's few texts
        std::size_t end = raw.find('\0', start);
        if (end == std::string::npos) end = raw.size();
        out.emplace_back(raw.substr(start, end - start));
        start = end + 1;
    }
    // a rank-0 TEXT of "" is one empty path (the root)
    if (out.empty() && (r.at(k)[2] == 0 || r.at(k)[3] > 0)) out.emplace_back();
    return out;
}

/// An int64 field of the one read (result_words' answer): its stored words when stored as int64 (no C call), else
/// converted by the core by name; empty when the read does not list it.
inline std::vector<std::int64_t> read_words(const ResultRead &r, const std::string &name) {
    const std::int64_t k = r.index_of(name);
    if (k < 0) return {};
    if (r.at(k)[1] != MOJOLEARN_DTYPE_I64) return result_words(r.handle, name.c_str());
    std::vector<std::int64_t> out(static_cast<std::size_t>(std::max<std::int64_t>(r.at(k)[11], 0) / 8));
    if (!out.empty()) r.copy_to(k, out.data(), static_cast<std::int64_t>(out.size() * 8));
    return out;
}

/// The RESULT's nesting (its three form fields, from its one read: no C call; lane fields-form, was each read by name).
inline Nesting read_nesting(const ResultRead &r) {
    Nesting n;
    n.paths = read_texts(r, "@nesting");
    n.forms = read_words(r, "@nesting_forms");
    n.counts = read_words(r, "@nesting_counts");
    return n;
}

/// THE RECORD SENT AS ITS PARTS (parity-large-a W-b; the manifest's "part_of"): part `name` of a record given as a
/// function's outputs (read_smiles' result to the fingerprints), viewed (the Outputs outlive the call); an absent
/// part is an absent Input (not sent).
inline Input record_part(const Outputs &record, std::string_view name) {
    const Outputs::Entry *e = record.find(name);
    if (e == nullptr || !e->present || e->array.dtype() < 0) return Input();
    std::array<std::int64_t, MOJOLEARN_FUNCTION_RANK_MAX> shape{};
    for (std::size_t k = 0; k < static_cast<std::size_t>(e->array.rank()) && k < shape.size(); ++k) {
        shape[k] = e->array.extent(k);
    }
    return Input::raw(e->array.raw(), e->array.dtype(), e->array.rank(), shape.data());
}

/// One function output's form: `state_rows` NEW states the core answers as int64 rows (family, handle), n x 2 (K8
/// rows 16, 17, state_family; lane thin3-g1: the core pairs them, its families output leaves as a `sizes` one:
/// Entry::states, take_models); `handle` one handle of family `handle_family` (Entry::states), the caller's own model
/// when it is the one given as `given` (Entry::given). lane adapters-thin (contract K3 (a), (b)): `nested` an output
/// the core answers nested in the RESULT (no dst; Outputs::nested: a split, a list and, thin6-core M1, a container
/// output); `sizes` the output another is cut by, which the core uses and leaves (no dst; not offered). (Deleted, lane
/// thin6-g1: `items` / `rows` / `width`, the adapter's container of a function output, thin6-core M1; `boolean`, a
/// flag by the manifest's bool_outputs: the core answers its dtype BOOL, read in FunctionTable::call_locked, M3.)
struct OutputForm {
    const char *name;
    bool state_rows = false;
    bool handle = false;
    std::int64_t handle_family = 0;
    const char *given = "";
    bool nested = false;
    bool sizes = false;
};

/// THE CLASS OF A STATE (ABI 11, mojolearn_estimator_class): the Python class name the core keeps for a state it made
/// by name, loaded, cloned or handed out (the text buffer protocol: the length first, then exactly that buffer). A
/// state call: under the caller's lock (capi/mojolearn_core.h "THREADS").
inline std::string state_class(std::int64_t state) {
    return answer([&](auto buf, std::int64_t cap, std::int64_t *n) { return mojolearn_estimator_class(state, buf, cap, n); },
                  "estimator_class");
}

/// An adopted core state: a handle a core call minted for the caller (a clone, a load, a handle-valued attribute's
/// item), with the estimator class the core answers for it (mojolearn_estimator_class). Move-only; it frees the state
/// unless a model took it.
struct Adopted {
    std::string estimator;
    std::int64_t family = -1;
    std::int64_t state = 0;
    // a FITTED state (a model file's load, a handle-valued attribute's item; a clone is not): its model reads once
    // which labels classes_ holds (audit-a3-cpp: a loaded model fitted on text labels had no classes_text())
    bool fitted = false;
    // ABI 15: made by mojolearn_model_load_as: the model reads the load's warnings once (Model::adopt)
    bool loaded = false;
    // a clone's share of the buffers its source lent to the core (the clone's state may keep the same pointers)
    Lent lent;

    Adopted() noexcept = default;
    Adopted(std::string name, std::int64_t fam, std::int64_t handle, bool is_fitted = false) noexcept
        : estimator(std::move(name)), family(fam), state(handle), fitted(is_fitted) {}
    Adopted(const Adopted &) = delete;
    Adopted &operator=(const Adopted &) = delete;
    Adopted(Adopted &&other) noexcept
        : estimator(std::move(other.estimator)), family(other.family), state(std::exchange(other.state, 0)),
          fitted(other.fitted), loaded(other.loaded), lent(std::move(other.lent)) {}
    Adopted &operator=(Adopted &&other) noexcept {
        if (this != &other) {
            release_state();
            estimator = std::move(other.estimator);
            family = other.family;
            state = std::exchange(other.state, 0);
            fitted = other.fitted;
            loaded = other.loaded;
            lent = std::move(other.lent);
        }
        return *this;
    }
    ~Adopted() { release_state(); }

    void release_state() noexcept {
        if (state != 0) (void)mojolearn_member_free(family, state);
        state = 0;
        lent.clear();  // after the free: the state no longer reads them
    }
};

/// A state made by an estimator entry's NAME (lane wire-gen, C56: a named constructor "<Class>.<method>", its own
/// params and checks) from `keywords`, owned: the class the core answers for it (mojolearn_estimator_class), which the
/// generated class checks it is.
inline Adopted made_by(const char *framework, const char *entry, const char *mode, const Keywords &keywords);
inline Adopted made_by_name(const char *entry, const Keywords &keywords) {
    return made_by(nullptr, entry, nullptr, keywords);
}

/// The one maker of both: `framework` NULL a state made by the entry `entry` (mojolearn_estimator_new_with_handles),
/// else one made from that framework's model description `entry` in `mode` (mojolearn_estimator_new_framework, ABI 14:
/// framework "parsnip", the estimator chosen and the arguments converted by the core). Owned; its class read once.
inline Adopted made_by(const char *framework, const char *entry, const char *mode, const Keywords &keywords) {
    check_library();
    const Pack v = pack(keywords);
    std::int64_t family = -1, state = 0;
    check(framework == nullptr
              ? mojolearn_estimator_new_with_handles(entry, v.size(), v.keys(), v.kinds(), v.numbers(), v.integers(),
                                                     v.texts(), v.tuples(), v.handles(), &family, &state)
              : mojolearn_estimator_new_framework(framework, entry, mode, v.size(), v.keys(), v.kinds(), v.numbers(),
                                                  v.integers(), v.texts(), v.tuples(), v.handles(), &family, &state),
          "estimator_new");
    Adopted made(std::string(), family, state);  // owned now: a refusal below frees it
    made.estimator = state_class(state);
    return made;
}

/// The warnings a RESULT carries (ABI 11, mojolearn_result_notice: notice 0, 1, ... until *category answers -1; the
/// text buffer protocol per notice), in the order Python raises them. A notice read never fails the call that made the
/// RESULT: a refused read ends the list (the warnings read before it are kept), never thrown.
/// THE ONE WARNING READER (lane thin9-g1: the RESULT's and the fitted state's loops merged): notice 0, 1, ... by
/// `notice(i, buf, cap, &length, &category)` (the text buffer protocol per notice), `count` of them (-1: until
/// *category answers -1), into `into`. A refused read ends the list, never thrown. Driver loop: over the notices.
template <class Notice>
inline void read_warnings(std::vector<Warning> &into, std::int64_t count, const Notice &notice) {
    for (std::int64_t i = 0; count < 0 || i < count; ++i) {  // driver-loop: over the call's notices (a few)
        Warning w;
        w.category = -1;
        const auto call = [&](auto buf, std::int64_t cap, std::int64_t *n) { return notice(i, buf, cap, n, &w.category); };
        if (answer_bytes(w.text, call, [&] { return w.category < 0; }) != 0 || w.category < 0) return;
        into.push_back(std::move(w));
    }
}

inline void read_result_notices(std::int64_t handle, std::vector<Warning> &into) {
    read_warnings(into, -1, [&](std::int64_t i, auto buf, std::int64_t cap, std::int64_t *n, std::int64_t *category) {
        return mojolearn_result_notice(handle, i, category, buf, cap, n);
    });
}

// (Deleted, lane fields-form: result_name, a field's name by two mojolearn_result_name calls; the names come from the
// RESULT's one read, ResultRead::names.)

/// Every PUBLIC field of a RESULT handle (mojolearn_result_count / _name / _shape / _get: the core lists no '@' form
/// field and no notices; lane adapters-thin, rows 13-15), in the result's order: its rank and extents, then ONE copy
/// in its own dtype (dst_dtype -1); a TEXT field (capi/mojolearn_core.h ABI 10 decision (a): *rows values, *cols
/// bytes) split at its NULs; a NONE field (Python's None) not present; a rank-0 field's number; an ESTIMATOR field's
/// NEW states owned at once (each handle's class and member family read, a detail::Adopted that frees it unless a model
/// takes it: Outputs::take_models); the RESULT's warnings (mojolearn_result_notice) into warnings(). A NESTED RESULT
/// (mojolearn_result_form's form[2]: it holds "@nesting") has its dotted fields nested by the grammar: each top-level
/// name whose fields are nested is ONE entry of that name with its `tree` (Outputs::nested). A handle of 0 is no
/// result: no fields. The caller holds the lock of the call that made it (a result may also be read from any thread:
/// capi/mojolearn_core.h "RESULT HANDLES"); nothing here takes the runtime's lock (the class and describe reads take
/// none). Once per call: a few C calls per field, nothing per element.
inline std::vector<Outputs::Entry> read_fields(const ResultRead &r, bool handles_given = false);

/// Lane fields-form: every reader below works from the RESULT's ONE read (mojolearn_result_read): the form, each field
/// copied from its stored bytes and the nesting from its form fields; a k-field RESULT is one call (was 1 + 4k).
inline Outputs read_result(const ResultRead &r, bool handles_given);

inline Outputs read_result(std::int64_t handle, bool handles_given) {
    if (handle == 0) return Outputs();
    return read_result(read_whole(handle), handles_given);
}

inline Outputs read_result(const ResultRead &r, bool handles_given) {
    Outputs out;
    const std::int64_t handle = r.handle;
    const std::int64_t *form = r.form;
    out.entries_ = read_fields(r, handles_given);
    // (the grammar: a dotted name is a path, its prefixes mappings unless "@nesting" says otherwise)
    bool dotted = form[2] != 0;
    for (const Outputs::Entry &e : out.entries_) dotted = dotted || e.name.find('.') != std::string::npos;
    if (dotted) {
        // the dotted fields placed by their paths; each top-level item stays an entry (a leaf as read, a container as
        // one entry holding its nested value)
        const Nesting nesting = form[2] != 0 ? read_nesting(r) : Nesting();
        NestedBuild::Node root = NestedBuild::place(out.entries_);
        out.entries_.clear();
        out.entries_.reserve(root.children.size());
        for (NestedBuild::Node &c : root.children) {  // driver-loop: over the RESULT's top-level names
            if (c.is_leaf && c.children.empty()) {
                std::int64_t n = 0;
                if (nesting.form_of(c.key, &n) == 0) {
                    out.entries_.push_back(std::move(*c.leaf));
                    continue;
                }
            }
            Outputs::Entry e;
            e.name = c.key;
            e.kind = MOJOLEARN_OUTPUT_KIND_DATA;
            e.present = true;
            e.tree = std::make_shared<const NestedValue>(NestedBuild::build(c, c.key, nesting));
            out.entries_.push_back(std::move(e));
        }
    }
    read_result_notices(handle, out.warnings_);
    return out;
}

/// THE ONE NESTED READER (lane adapters-thin, K1): a RESULT as the value its form says (mojolearn_result_form): VALUE
/// the one field (None when it is MOJOLEARN_DTYPE_NONE), FIELDS a mapping by name (dotted names nested by the
/// grammar; a root the nesting lists as a LIST / TUPLE is that list / tuple), CSR a sparse matrix of its fields data,
/// indices, indptr and shape. The RESULT's warnings go to `warnings` when given. Once per read: a few C calls per field.
inline NestedValue read_nested(const ResultRead &r, std::vector<Warning> *warnings = nullptr);

inline NestedValue read_nested(std::int64_t handle, std::vector<Warning> *warnings = nullptr) {
    if (handle == 0) return NestedValue();
    return read_nested(read_whole(handle), warnings);
}

inline NestedValue read_nested(const ResultRead &r, std::vector<Warning> *warnings) {
    const std::int64_t handle = r.handle;
    const std::int64_t *form = r.form;
    std::vector<Outputs::Entry> fields = read_fields(r);
    if (warnings != nullptr) read_result_notices(handle, *warnings);
    if (form[0] == MOJOLEARN_RESULT_FORM_SHARED_TABLE) return NestedBuild::shared_table(r, std::move(fields));
    if (form[0] == MOJOLEARN_RESULT_FORM_CSR) {
        auto csr = std::make_shared<SparseResult>();
        csr->same_structure = false;
        for (Outputs::Entry &e : fields) {  // driver-loop: over the record's four fields
            if (e.name == "data") {
                csr->data = std::move(e.array);
            } else if (e.name == "indices") {
                csr->indices = std::move(e.array);
            } else if (e.name == "indptr") {
                csr->indptr = std::move(e.array);
            } else if (e.name == "shape") {
                const std::vector<double> s = reals_of(e.array);
                csr->rows = s.size() > 0 ? static_cast<std::int64_t>(s[0]) : 0;
                csr->cols = s.size() > 1 ? static_cast<std::int64_t>(s[1]) : 0;
            }
        }
        return NestedBuild::csr_value(std::move(csr));
    }
    if (form[0] == MOJOLEARN_RESULT_FORM_VALUE && fields.size() == 1) {
        return NestedBuild::leaf_value(std::make_shared<Outputs::Entry>(std::move(fields[0])));
    }
    const Nesting nesting = form[2] != 0 ? read_nesting(r) : Nesting();
    NestedBuild::Node root = NestedBuild::place(fields);
    return NestedBuild::build(root, std::string(), nesting);
}

inline std::vector<Outputs::Entry> read_fields(const ResultRead &r, bool handles_given) {
    const std::int64_t handle = r.handle;
    const std::int64_t count = std::min<std::int64_t>(r.count(), r.form[0] == MOJOLEARN_RESULT_FORM_SHARED_TABLE
        ? 1 : static_cast<std::int64_t>(r.names.size()));
    std::vector<Outputs::Entry> entries;
    entries.reserve(static_cast<std::size_t>(count < 0 ? 0 : count));
    for (std::int64_t k = 0; k < count; ++k) {  // driver-loop: over the RESULT's public fields, once per RESULT
        Outputs::Entry e;
        e.name = r.names[static_cast<std::size_t>(k)];
        e.kind = MOJOLEARN_OUTPUT_KIND_DATA;
        e.present = true;
        // (lane fields-form: dtype, rank, extents and stored bytes from the one read; each field copied from its
        // stored bytes, no C call)
        const std::int64_t *w = r.at(k);
        const std::int64_t dtype = w[1], rank = w[2], stored = w[11];
        std::int64_t shape[MOJOLEARN_FUNCTION_RANK_MAX] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int a = 0; a < 8; ++a) shape[a] = w[3 + a];
        if (dtype == MOJOLEARN_DTYPE_NONE) {
            e.present = false;  // Python's None: nothing to read (ABI 11)
            entries.push_back(std::move(e));
            continue;
        }
        if (dtype == MOJOLEARN_DTYPE_TEXT) {
            std::string raw(static_cast<std::size_t>(stored > 0 ? stored : 0), '\0');
            if (stored > 0) r.copy_to(k, &raw[0], stored);
            std::size_t start = 0;
            while (start < raw.size()) {
                std::size_t end = raw.find('\0', start);
                if (end == std::string::npos) end = raw.size();
                e.texts.emplace_back(raw, start, end - start);
                start = end + 1;
            }
            // (adapters3, wire6 W6-3: a TEXT field of rank 0 is one string): its stored bytes less the one NUL that
            // ends it, a NUL inside kept (a decoded text may hold one; the first value alone was cut there)
            if (rank == 0) {
                e.is_text = true;
                e.text = raw.substr(0, !raw.empty() && raw.back() == '\0' ? raw.size() - 1 : raw.size());
            }
            if (rank == 2 && shape[1] > 0 && static_cast<std::int64_t>(e.texts.size()) == shape[0] * shape[1]) {
                e.text_cols = shape[1];
            }
            entries.push_back(std::move(e));
            continue;
        }
        if (dtype >= 0 && (dtype & MOJOLEARN_LAYOUT_DEVICE) != 0) {
            // lane w687 (L4): a field on the device: its DLPack export, owned (one bit test per field, once per RESULT;
            // never in an element loop). The export holds the RESULT's device bytes until its deleter runs.
            std::int64_t managed = 0;
            check(mojolearn_result_dlpack(handle, e.name.c_str(), 0, &managed), "result_dlpack");
            e.dlpack = std::make_shared<DLPackTensor>(reinterpret_cast<void *>(managed), false);
            entries.push_back(std::move(e));
            continue;
        }
        e.array = AnyArray(dtype, rank, shape);
        if (e.array.bytes() > 0) {
            if (e.array.bytes() == stored) {
                r.copy_to(k, e.array.raw(), stored);
            } else {
                // (bytes that do not match the stored size: read by name, as before)
                std::int64_t rows = 0, cols = 0, got = 0;
                check(mojolearn_result_get(handle, e.name.c_str(), e.array.raw(), e.array.bytes(), -1, &rows, &cols, &got),
                      "result_get");
            }
        }
        if (dtype == MOJOLEARN_DTYPE_ESTIMATOR && !handles_given) {
            // NEW states the caller owns (capi/mojolearn_core.h ABI 11 "A function that returns an estimator"): each
            // owned at once with its class (mojolearn_estimator_class) and family (mojolearn_estimator_describe, a schema
            // read), so a later refusal or an Outputs never taken frees them. A refused class read of a state just minted
            // leaves it unfreeable here (no family word): a core defect, never a path of a working library.
            const std::int64_t *handles = e.array.data<std::int64_t>();
            e.states = std::make_shared<std::vector<Adopted>>();
            e.states->reserve(static_cast<std::size_t>(e.array.size()));
            for (std::int64_t i = 0; i < e.array.size(); ++i) {
                if (handles[i] == 0) continue;
                std::string cls = state_class(handles[i]);
                std::int64_t family = -1, kind = 0, n_params = 0;
                check(mojolearn_estimator_describe(cls.c_str(), &family, &kind, &n_params), "estimator_describe");
                e.states->emplace_back(std::move(cls), family, handles[i], true);
            }
        }
        if (rank == 0) {
            // a rank-0 field is a number (the core's form: no "one element is a number" rule of this adapter)
            const std::vector<double> w = reals_of(e.array);
            if (!w.empty()) e.number = w[0];
        }
        entries.push_back(std::move(e));
    }
    return entries;
}

/// One mojolearn_model_load (defined with the model files, below; declared here for Model::restore): the state and
/// its class (mojolearn_estimator_class); `expected` non-empty: a file of another class is refused in words.
inline Adopted load_state(const void *bytes, std::int64_t length, const std::string &expected);
/// One mojolearn_state_load (defined with the model files, below; declared here for Model::restore).
inline Adopted load_blob(const void *bytes, std::int64_t length, const std::string &expected);
/// The class a state blob holds, read from the blob by the core (mojolearn_state_class; defined below; declared here for
/// Model::save_blob).
inline std::string state_class_of(const std::vector<unsigned char> &blob);

/// Does model class M state whether the core serves its model file (a generated class's `has_model_file`, from the
/// manifest's "model_file")? A class that says false has no mojolearn::load (refused when the program is compiled).
template <class M, class = void>
struct has_model_file_word : std::false_type {};
template <class M>
struct has_model_file_word<M, std::void_t<decltype(M::has_model_file)>> : std::true_type {};
template <class M>
constexpr bool loadable() noexcept {
    if constexpr (has_model_file_word<M>::value) {
        return M::has_model_file;
    } else {
        return true;
    }
}

/// Does model class M name its Python class (a generated class's `python_class`)?
template <class M, class = void>
struct has_python_class : std::false_type {};
template <class M>
struct has_python_class<M, std::void_t<decltype(M::python_class)>> : std::true_type {};

} // namespace detail

// ---- warnings -------------------------------------------------------------------------------------------------------
// (struct Warning is defined above Outputs, which carries a RESULT's warnings)

/// Called once per warning, right after the fit that left it (each warning is reported once, at its fit); nullptr:
/// none is reported (warnings() still has them). A warning never fails the fit; a handler that throws makes the fit
/// throw its exception (Python's warnings-as-errors), after warnings() was filled.
using WarningHandler = void (*)(const Warning &);

namespace detail {

inline void print_warning(const Warning &w) { std::cerr << w.category_name() << ": " << w.text << '\n'; }

inline std::atomic<WarningHandler> &warning_handler() {
    static std::atomic<WarningHandler> handler{&print_warning};
    return handler;
}

/// The warning handler over `warnings` (a fit's, a RESULT's), each once, AFTER the call's lock is released.
inline void report(const std::vector<Warning> &warnings) {
    if (warnings.empty()) return;
    const WarningHandler handler = warning_handler().load();
    if (handler != nullptr) {
        for (const Warning &w : warnings) handler(w);
    }
}

} // namespace detail

/// Sets the process's warning handler (by default each warning is printed to stderr as Python prints it); returns the
/// previous one.
inline WarningHandler set_warning_handler(WarningHandler handler) noexcept {
    return detail::warning_handler().exchange(handler);
}

// ---- save and restore -----------------------------------------------------------------------------------------------

/// A model's state as plain C++ data (Model::save_blob): the core's ONE state blob (ABI 14, core-state row 15:
/// mojolearn_state_save; fitted or not, the saved-state form of every language). The core refuses a blob of another
/// class or another library build in its words at the restore. (Deleted: the model-file / block-form choice, the
/// export walk and the labels copy.)
struct SavedModel {
    std::string estimator;               // the Python class name the blob holds (read from the blob by the core)
    std::vector<unsigned char> blob;     // the core's state blob
};

// ---- the admit call form (lane wire-gen, 2026-12-07; SCHEMA_READER_SPEC.md C52-C59, WIRE_WAVE1_CONTRACT.md A3) ------

/// What one admit method call answers (a typed core admission: ops.Session, a block, a tokenizer): `words[k]` output
/// k's int64 word (a tensor id, an int; a state's handle), `states[k]` output k's new state (the caller wraps it as its
/// class, or drops it to free it), `outputs` the RESULT's fields (tensors and data outputs) by name, `value` a scalar.
struct AdmitResult {
    std::vector<std::int64_t> words;
    std::vector<detail::Adopted> states;
    Outputs outputs;
    double value = std::numeric_limits<double>::quiet_NaN();
};

/// What a call answers in a Session (session_functions.hpp): its tensors in the reference's order, and their names beside
/// them (a part of one output as "name.part": a sparse matrix's "lap.indptr"). The answer of one tensor is that tensor
/// where a tensor is taken: `std::int64_t spec = s.fft().rfft(x);`.
struct SessionAnswer {
    std::vector<std::int64_t> tensors;
    std::vector<std::string> names;
    /// The estimator each tensor is, by its class's name ("" for a tensor that is an array): SessionEstimator::model.
    std::vector<std::string> classes;
    /// The tensor that is, from this call on, the estimator it was made on (fit); none for a call that left it as it was.
    std::optional<std::int64_t> state;

    /// (The core's outputs: "outputs", "names", "leading", "classes" and, last, "state", the state's place from 1, 0 none.)
    explicit SessionAnswer(const AdmitResult &r)
        : names(r.outputs.texts("names")), classes(r.outputs.texts("classes")) {
        const AnyArray &ids = r.outputs.array("outputs");
        if (ids.size() > 0) tensors.assign(ids.data<std::int64_t>(), ids.data<std::int64_t>() + ids.size());
        const std::int64_t place = r.words.empty() ? 0 : r.words.back();
        if (place > 0) {
            const std::ptrdiff_t at = static_cast<std::ptrdiff_t>(place) - 1;
            state = tensors.at(static_cast<std::size_t>(at));
            tensors.erase(tensors.begin() + at);
            names.erase(names.begin() + at);
            classes.erase(classes.begin() + at);
        }
    }
    /// Tensor k, in the reference's order.
    std::int64_t operator[](std::size_t k) const { return tensors.at(k); }
    /// The one tensor of an answer of one.
    operator std::int64_t() const {
        if (tensors.size() != 1) {
            throw Error("TypeError: mojolearn: the function answered " + std::to_string(tensors.size()) +
                        " tensors: take one by its place, answer[0], or its name, answer.at(\"" +
                        (names.empty() ? std::string("name") : names[0]) + "\")");
        }
        return tensors[0];
    }
    /// The tensor named `name`.
    std::int64_t at(std::string_view name) const {
        for (std::size_t k = 0; k < names.size(); ++k) {
            if (names[k] == name) return tensors.at(k);
        }
        throw Error("KeyError: mojolearn: the function answered no '" + std::string(name) + "'");
    }
};

// ---- the model: one core state, owned ---------------------------------------------------------------------------------

/// One estimator's core state, owned (move-only RAII): the destructor frees it (mojolearn_member_free); a moved-from or
/// release()d model is empty, frees nothing and refuses every call. The generated estimator classes (estimators.hpp)
/// derive from it; Estimator makes any estimator by its name.
///
/// Every generated class (docs once, lane thin6-g1) has: `Params`, the constructor's parameters in Python's names and
/// order (a field left unset is not sent: the core's default applies); `explicit C(const Params &params = Params())`,
/// a new unfitted model whose constructor-stage checks run now, the others at fit, as in Python; `python_class`, the
/// Python class it wraps (a model file is loaded as it: mojolearn::load<C>(path)); where the manifest states it,
/// `has_model_file` (does the core serve its MODEL FILE, mojolearn_model_save / _load?) and `file_format` (its format
/// tag, or nullptr); and `explicit C(detail::Adopted)`, a model of a state the core made for the caller (clone<C>(),
/// mojolearn::load<C>), checked to be of this class.
///
/// This class's own C++ helpers have names no core method, attribute or constructor takes (release, member_family,
/// estimator_name, runtime_vendor, runtime_numeric_mode, save_model, save_blob, ...), so a generated class never hides
/// one: Sobol.reset, Program.save, CausalLM.vendor_used, ModelPlan.family, HostForest.estimator are Python's own,
/// beside these. The generator refuses to write a class whose core name meets one of them.
class Model {
    // a nested-estimator value shares the buffers this model lent (ABI 11, decision (q))
    friend class Value;
    friend struct Nested;

public:
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    virtual ~Model() { release(); }

    /// True while the model owns a core state.
    bool valid() const noexcept { return state_ != 0; }
    explicit operator bool() const noexcept { return valid(); }

    /// The core's state handle (0: empty) and member family; the estimator's Python class name.
    std::int64_t handle() const noexcept { return state_; }
    std::int64_t member_family() const noexcept { return family_; }
    const char *estimator_name() const noexcept { return estimator_; }

    /// Frees the core state now (safe to call again: an empty model frees nothing).
    void release() noexcept {
        if (state_ != 0) (void)mojolearn_member_free(family_, state_);  // a refused free is ignored: never thrown
        state_ = 0;
        n_forms_ = 0;  // (its kept forms: a later state may reuse the handle)
        lent_.clear();  // the buffers lent to the freed state (ABI 11), released after the free, never before
    }

    /// The identity digest of the fitted model: 64 lowercase hex digits over the fitted attributes that decide its
    /// answers and its settings, the core's rule (capi/mojolearn_core.h "THE FITTED DIGESTS", lane M-DIGEST). In
    /// `identical` mode the same fit gives the same digest on the CPU and on every GPU; a fast library refuses it.
    std::string fitted_digest() { return read_digest(false); }

    /// The TRAINING digest (ABI 10): the same form over the fit's training records (iteration counts, losses,
    /// convergence), hashed apart from fitted_digest().
    std::string training_digest() { return read_digest(true); }

    /// Python's numeric_mode_used(): "identical" or "fast", the mode this model runs in (mojolearn_member_used; ABI 10).
    std::string runtime_numeric_mode() {
        std::int64_t mode = -1;
        used(nullptr, nullptr, &mode);
        return mode == MOJOLEARN_MODE_IDENTICAL ? "identical" : "fast";
    }

    /// Python's vendor_used(): "cpu", "metal", "cuda" or "hip", what this model runs on (mojolearn_member_used).
    std::string runtime_vendor() {
        std::int64_t vendor = -1;
        used(nullptr, &vendor, nullptr);
        return generated::vendor_word(vendor);  // (the manifest's vendor_codes; was a fixed table here)
    }

    /// scikit-learn's set_params (mojolearn_estimator_set_params; ABI 10): the named values replace or join the model's
    /// own and the core makes the state again from them (its construct-stage checks run again; another library's
    /// spelling of a parameter is mapped by the core). A FITTED model keeps its fit (its blocks, labels and fitted shape
    /// carried by the core), or the core refuses in words and the model is left as it was. The handle stays the same.
    void set_params(const Keywords &params) {
        require();
        const detail::Pack p = detail::pack(params, {}, true);
        const std::int64_t rc = mojolearn_estimator_set_params(state_, p.size(), p.keys(), p.kinds(), p.numbers(),
                                                               p.integers(), p.texts(), p.tuples(), p.handles());
        own_changed();  // (its kept presented forms: call_form)
        detail::check(rc, "estimator_set_params");
        // ABI 11 (decision (q)): a value set again releases the buffer lent for it before; the new ARRAY / INTEGERS
        // values' buffers are held from now on (shared, no copy). A scan of a handful of keys per set_params call.
        for (const auto &item : params.items()) {
            // (lane forms-a: a float32 buffer is held under its f32 key: released too)
            const std::string f32_key = detail::f32_lent_key(item.first);
            lent_.erase(std::remove_if(lent_.begin(), lent_.end(),
                                       [&item, &f32_key](const auto &held) {
                                           return held.first == item.first || held.first == f32_key;
                                       }),
                        lent_.end());
        }
        lent_.insert(lent_.end(), p.lent().begin(), p.lent().end());
        // the state was made again: its construction warnings read once (the core takes the process lock itself)
        construction_notices();
    }

    /// scikit-learn's get_params()[key] (mojolearn_estimator_get_param, then _get_param_items for a value with elements):
    /// the value the model was made with, else the parameter's default, as a Value of its kind (a list's, array's,
    /// dict's, INTEGERS' or TEXTS' elements read too; a nested estimator answers its handle as given, not owned here).
    Value get_param(const char *key) {
        require();
        Value v;
        std::int64_t kind = MOJOLEARN_VALUE_NONE, integer = 0, handle = 0;
        double number = 0.0;
        // the text buffer protocol's second call only for a TEXT value (detail::answer_bytes)
        detail::check(detail::answer_bytes(
                          v.text_,
                          [&](auto buf, std::int64_t cap, std::int64_t *n) {
                              return mojolearn_estimator_get_param(state_, key, &kind, &number, &integer, buf, cap, n,
                                                                   &handle);
                          },
                          [&] { return kind != MOJOLEARN_VALUE_TEXT; }),
                      "estimator_get_param");
        v.kind_ = kind;
        v.number_ = number;
        v.integer_ = integer;
        switch (kind) {
        case MOJOLEARN_VALUE_TEXT:
            v.has_text_ = true;
            break;
        case MOJOLEARN_VALUE_ESTIMATOR:
            v.integer_ = handle;
            break;
        case MOJOLEARN_VALUE_ARRAY:
            // a LENT value answers *handle = the address this model lent (wiring-contracts "## LENT" (3)): the kept
            // buffer itself is the answer (Python's get_params returns the same object), no element read
            if (handle != 0) {
                bool shared = false;
                for (const auto &held : lent_) {
                    if (held.first != key) continue;
                    auto buffer = std::static_pointer_cast<const std::vector<double>>(held.second);
                    if (reinterpret_cast<std::intptr_t>(buffer->data()) == static_cast<std::intptr_t>(handle)) {
                        v.array_ = std::move(buffer);
                        shared = true;
                        break;
                    }
                }
                if (shared) break;
            }
            read_param_items(key, v);
            break;
        case MOJOLEARN_VALUE_DATETIMES:
            // lane forms-a (ABI 15): the core converts a datetimes value into the caller's tick (nanoseconds since 1970,
            // as Value::datetimes holds them): mojolearn_estimator_get_param_times
            read_param_times(key, v);
            break;
        case MOJOLEARN_VALUE_NUMBERS:
        case MOJOLEARN_VALUE_DICT:
        case MOJOLEARN_VALUE_INTEGERS:
        case MOJOLEARN_VALUE_TEXTS:
        case MOJOLEARN_VALUE_ESTIMATOR_LIST:
            read_param_items(key, v);
            break;
        case MOJOLEARN_VALUE_TREE: {
            // lane thin8-g1 (core8, g2 #6): a NESTED value (a param_grid, param groups) whole, in the TREE form this
            // Value holds a sent one (integer_ nodes, handles_ their two words, numbers_ one double each, text_ one
            // NUL-ended text each): mojolearn_estimator_get_param_tree sized, then filled; nothing decoded here
            std::int64_t nodes = 0, bytes = 0;
            detail::check(mojolearn_estimator_get_param_tree(state_, key, &nodes, nullptr, nullptr, nullptr, 0, &bytes),
                          "estimator_get_param_tree");
            v.handles_.assign(static_cast<std::size_t>(2 * nodes), 0);
            v.numbers_.assign(static_cast<std::size_t>(nodes), 0.0);
            v.text_.assign(static_cast<std::size_t>(bytes), '\0');
            detail::check(mojolearn_estimator_get_param_tree(state_, key, &nodes, v.handles_.data(), v.numbers_.data(),
                                                             bytes ? &v.text_[0] : nullptr, bytes, &bytes),
                          "estimator_get_param_tree");
            v.integer_ = nodes;
            v.has_text_ = true;
            break;
        }
        default:
            break;
        }
        return v;
    }

    /// scikit-learn's clone (mojolearn_estimator_clone; ABI 10): a NEW UNFITTED model with this model's parameters, owned
    /// by the caller. M: Estimator (the generic class), or this model's own generated class (KMeans); another class is
    /// refused in words.
    template <class M = Estimator>
    M clone() {
        require();
        detail::Adopted adopted;
        {
            std::int64_t family = -1, handle = 0;
            detail::check(mojolearn_estimator_clone(state_, &family, &handle), "estimator_clone");
            adopted = detail::Adopted(std::string(), family, handle);  // owned now: a refusal below frees it
            // ABI 11: the clone's class as the core keeps it (mojolearn_estimator_class), never assumed
            adopted.estimator = detail::state_class(handle);
        }
        // the clone's state may keep the pointers this state was lent: it holds the same buffers (shared, no copy)
        adopted.lent = lent_;
        return M(std::move(adopted));
    }

    /// THE MODEL FILE (capi/mojolearn_core.h "MODEL FILES", ABI 10): the bytes the Python package's `save` writes, built
    /// by the core (one format, one writer for every language); refused in the Python save's words (an unfitted model).
    /// The core's two calls (size, which keeps the built file on the state; copy) are one operation here.
    std::vector<unsigned char> save_bytes() {
        require();
        return detail::answer<std::vector<unsigned char>>(
            [&](auto buf, std::int64_t cap, std::int64_t *n) { return mojolearn_model_save(family_, state_, buf, cap, n); },
            "model_save");
    }

    /// The model file written to `path` (save_bytes(); Python's save(path): a file it loads, and one this adapter loads
    /// with mojolearn::load).
    void save_model(const std::string &path) {
        const std::vector<unsigned char> bytes = save_bytes();
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (file) file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!file) throw Error("OSError: mojolearn: cannot write the model file '" + path + "'");
    }

    /// THE RUN-TIME SHAPE of a fitted attribute (mojolearn_estimator_attribute_shape_n, ABI 15; ABI 10 decision (f)): its
    /// extents (rank 0 .. 8), for an attribute whose rank a setting decides (GaussianMixture's covariances_ by
    /// covariance_type) or one of rank 4 (Conv2d weight_).
    std::vector<std::int64_t> attribute_shape(const char *name) {
        require();
        return shape_of(name);
    }

    /// An attribute of any rank (0 .. 3) in its run-time shape (attribute_shape), as one float64 AnyArray converted once
    /// by the core: covariances_, precisions_cholesky_, a rank-3 coefficient path.
    AnyArray shaped_attribute(const char *name) {
        require();
        std::int64_t rows = 0, cols = 0, dtype = 0;
        detail::check(mojolearn_estimator_attribute(estimator_, state_, name, nullptr, 0, -1, &rows, &cols, &dtype),
                      "attribute");
        if (dtype == MOJOLEARN_DTYPE_NONE) return AnyArray();  // ABI 11: a None attribute (rows 0, cols 0): nothing
        const std::vector<std::int64_t> shape = shape_of(name);
        AnyArray out(MOJOLEARN_DTYPE_F64, static_cast<std::int64_t>(shape.size()), shape.data());
        if (out.size() != detail::checked_count(rows, cols)) {
            throw Error("RuntimeError: mojolearn: " + std::string(name) + " holds " + std::to_string(rows * cols) +
                        " values, its run-time shape " + std::to_string(out.size()));
        }
        if (out.bytes() > 0) {
            detail::check(mojolearn_estimator_attribute(estimator_, state_, name, out.raw(), out.bytes(),
                                                        MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype),
                          "attribute");
        }
        return out;
    }

    /// A HANDLE-VALUED attribute (mojolearn_estimator_result; ABI 10 decision (d): a search's best_estimator_, a
    /// meta-estimator's estimators_, a GP's kernel_) as NEW models the caller owns, freed like any other: one model for an
    /// attribute of rank 0, one per item for a list, each of ITS class as the core keeps it (ABI 11,
    /// mojolearn_estimator_class; nothing named by the caller, nothing matched by family).
    std::vector<Estimator> estimators_attribute(const char *name);

    /// An ESTIMATOR-VALUED attribute of rank 0 (the schema's dtype ESTIMATOR: a decode session's state, an optimizer's
    /// lr_schedule) as ONE new model the caller owns, of its own class, or std::nullopt when Python holds None (lane
    /// w660, method parity; was not offered: "dtype ESTIMATOR has no C++ element type"). Go's attributeEstimator read:
    /// the presented form once (mojolearn_estimator_attribute_form: MOJOLEARN_PRESENT_NONE), then estimators_attribute's
    /// one RESULT read. Two C calls per call of the accessor, nothing per element; no other accessor changes.
    std::optional<Estimator> estimator_attribute(const char *name);

    /// An attribute read AS STORED (ABI 11: an attribute whose dtype is the read's, F64, I64 or TEXT per call; a
    /// composed or result object's field): an Outputs::Entry holding its array in the stored dtype and run-time rows x
    /// cols (a vector cols 0), or its texts for a TEXT attribute; a None attribute (MOJOLEARN_DTYPE_NONE) is not present.
    Outputs::Entry stored_attribute(const char *name) {
        require();
        Outputs::Entry e;
        e.name = name;
        e.kind = MOJOLEARN_OUTPUT_KIND_ARRAY;
        std::int64_t rows = 0, cols = 0, dtype = 0;
        detail::check(mojolearn_estimator_attribute(estimator_, state_, name, nullptr, 0, -1, &rows, &cols, &dtype),
                      "attribute");
        if (dtype == MOJOLEARN_DTYPE_NONE) return e;
        e.present = true;
        if (dtype == MOJOLEARN_DTYPE_TEXT) {
            e.texts = split_texts(read_raw(name));
            return e;
        }
        const std::int64_t shape[2] = {rows, cols};
        e.array = AnyArray(dtype, cols == 0 ? 1 : 2, shape);
        if (e.array.bytes() > 0) {
            detail::check(mojolearn_estimator_attribute(estimator_, state_, name, e.array.raw(), e.array.bytes(), -1,
                                                        &rows, &cols, &dtype),
                          "attribute");
        }
        // (thin5-g1: no "one element is a number" rule here; the array is the answer as the core stores it)
        return e;
    }

    /// get_feature_names_out (ABI 11, op MOJOLEARN_OP_NAMES: answered by the core without a member call): ONE
    /// mojolearn_member_call_named with no X, the keyword input_features (texts, a text, or None: not sent) and a RESULT
    /// whose TEXT field "names" is read once, the RESULT freed.
    std::vector<std::string> call_names(const Value &input_features, const Keywords &keywords = Keywords()) {
        require();
        const detail::Pack kw = detail::pack(keywords, {{"input_features", &input_features}});
        const detail::ArrayBlock block(keywords);  // (audit of lane behind-c-a: every call sends its keyword arrays)
        double value = std::numeric_limits<double>::quiet_NaN();
        detail::ResultGuard kept;
        call_named(MOJOLEARN_OP_NAMES, 0, Input(), Input(), Input(), kw, block, detail::DstBlock{}, &value,
                   &kept.handle);  // (the one C call)
        Outputs out = detail::read_result(kept.handle);
        return out.texts("names");
    }

    /// The warnings the last fit left, in the order Python raises them.
    const std::vector<Warning> &warnings() const noexcept { return warnings_; }

    /// The classes_ of a fit on TEXT labels, in the core's order (Python's sorted str: by code point), read from the
    /// state (the core presents it as texts, ABI 14); empty for any other model. Of a fit on several outputs, every
    /// output's classes in turn (`present("classes_")` answers one list an output). predict_proba's columns are in this
    /// order. (ABI 14, lane adapters2: no copy is kept on the model; predict_text answers the core's labels.)
    std::vector<std::string> classes_text() {
        require();
        std::int64_t form[6] = {0, 0, 0, 0, 0, 0};
        if (mojolearn_estimator_attribute_form(estimator_, state_, "classes_", form) != 0) return {};
        if (form[0] == MOJOLEARN_PRESENT_RESULT) {
            // lane r8-cpp-rust: the form the core reports (a classes_ it answers as a RESULT is read with
            // mojolearn_estimator_result, as Go and Rust read it): its text values in order (round 8: ExtraTrees /
            // GaussianProcessClassifier fitted on text labels answered no classes_text)
            std::vector<std::string> out;
            collect_texts(nested_attribute("classes_"), out);
            return out;
        }
        // (a fit on several outputs presents a LIST of texts: read whole, every output's classes in turn)
        const bool several = form[0] == MOJOLEARN_PRESENT_LIST && form[5] == MOJOLEARN_DTYPE_TEXT;
        if (form[0] != MOJOLEARN_PRESENT_TEXTS && !several) return {};
        return split_texts(read_raw("classes_"));
    }

    /// The text values of a nested value, in order (a leaf's texts; a container's items' texts).
    static void collect_texts(const NestedValue &v, std::vector<std::string> &out) {
        if (v.form() == NestedValue::Form::value) {
            const Outputs::Entry &e = v.entry();
            if (e.is_text) {
                out.push_back(e.text);
            } else {
                out.insert(out.end(), e.texts.begin(), e.texts.end());
            }
            return;
        }
        for (const NestedValue &item : v) collect_texts(item, out);  // small-loop(one container's few items)
    }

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

    /// ASSIGN A FITTED ATTRIBUTE (Python's `model.components_ = values`; mojolearn_estimator_set_attribute): `values`
    /// (any Input: a dense matrix or vector by pointer, any other rank or a strided array as its descriptor) converted
    /// once and copied by the core into the fitted state; the next call uses them. Only an attribute the core marks
    /// assignable (IncrementalPCA.components_, a CNN layer's gradients, BatchNorm's running statistics, Dropout's mask_,
    /// SkewedChi2Sampler.random_weights_, ...) is taken; any other is refused by the core in AttributeError's words, a
    /// shape in ValueError's, a dtype in TypeError's.
    void set_attribute(const char *name, const Input &values) {
        require();
        const void *src = values.data();
        std::int64_t dtype = values.dtype();
        mojolearn_strided desc{};
        if (values.rank() > 2 && dtype >= 0 && dtype < MOJOLEARN_LAYOUT_COLUMN_MAJOR) {
            desc = detail::describe(src, dtype, values.rank(), values.shape());
            src = &desc;
            dtype = MOJOLEARN_LAYOUT_STRIDED;
        }
        const std::int64_t rc =
            mojolearn_estimator_set_attribute(estimator_, state_, name, src, values.rows(), values.cols(), dtype);
        own_changed();  // (its kept presented forms: call_form)
        detail::check(rc, "estimator_set_attribute");
    }

    /// A one-number attribute as a double.
    double scalar_attribute(const char *name) { return one(attribute<double>(name), name); }

    /// A one-number integer attribute (n_features_in_) as an int64.
    std::int64_t integer_attribute(const char *name) { return one(attribute<std::int64_t>(name), name); }

    /// A one-number attribute that may be Python's None (best_loss_ after early stopping): std::nullopt for None, which
    /// the core answers as a read of no element. The same one read as scalar_attribute / integer_attribute.
    template <class T>
    std::optional<T> number_or_none(const char *name) {
        const Matrix<T> read = attribute<T>(name);
        if (read.size() == 0) return std::nullopt;
        return one(read, name);
    }

    /// A bool attribute (a feature selector's support_) as the core stores it: one byte 0 / 1 per value, read as
    /// stored (the core converts no byte attribute to another dtype: core/member_convert.mojo `member_convert`).
    Matrix<std::uint8_t> bytes_attribute(const char *name) {
        require();
        std::int64_t rows = 0, cols = 0, dtype = 0;
        detail::check(mojolearn_estimator_attribute(estimator_, state_, name, nullptr, 0, -1, &rows, &cols, &dtype),
                      "attribute");
        Matrix<std::uint8_t> result(rows, cols);
        if (result.size() > 0) {
            // dst_bytes is one byte per value: an attribute not stored as bytes is refused by the core in its words
            detail::check(mojolearn_estimator_attribute(estimator_, state_, name, result.data(), result.size(), -1,
                                                        &rows, &cols, &dtype),
                          "attribute");
        }
        return result;
    }

    /// A one-value bool attribute (converged_).
    bool flag_attribute(const char *name) { return one(bytes_attribute(name), name) != 0; }

    /// A text attribute: its UTF-8 values (each NUL-ended in the core's answer).
    std::vector<std::string> texts_attribute(const char *name) {
        require();
        return split_texts(read_raw(name));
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
        // lane adopt-go-cpp (core-forms R13): *items given as MOJOLEARN_ITEMS_REFUSE: an attribute that is not a list is
        // refused by the core in its one text (deleted: this adapter's test of -1 and its own TypeError words)
        std::int64_t items = MOJOLEARN_ITEMS_REFUSE;
        detail::check(mojolearn_estimator_attribute_items(estimator_, state_, name, &items), "attribute_items");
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

    /// A LIST OF BYTE STRINGS (lm1 G5: a vectorizer's vocabulary_, TrainedBpeVocabulary's tokens: the core splits the
    /// stored bytes by their lengths block and serves a LIST attribute): one byte vector per item, each read as stored
    /// (dst dtype -1: no conversion), as Go's attributeByteItems and Rust's Estimator::attribute_byte_items read it (lane
    /// w660, method parity; was not offered: "a lengths block the manifest names no reader of"). One count call, then a
    /// sizing and a copy call per item, once per call of the accessor; no other accessor changes.
    std::vector<std::vector<std::uint8_t>> byte_items_attribute(const char *name) {
        require();
        std::int64_t items = MOJOLEARN_ITEMS_REFUSE;  // (an attribute that is not a list: refused by the core in its words)
        detail::check(mojolearn_estimator_attribute_items(estimator_, state_, name, &items), "attribute_items");
        std::vector<std::vector<std::uint8_t>> result;
        result.reserve(static_cast<std::size_t>(items < 0 ? 0 : items));
        for (std::int64_t k = 0; k < items; ++k) {  // driver-loop: over the list's items (one sizing, one copy each)
            std::int64_t rows = 0, cols = 0, dtype = 0;
            detail::check(mojolearn_estimator_attribute_item(estimator_, state_, name, k, nullptr, 0, -1, &rows, &cols,
                                                             &dtype),
                          "attribute_item");
            // (cols 0: a vector of `rows` bytes)
            std::vector<std::uint8_t> item(static_cast<std::size_t>(detail::checked_count(rows, cols > 0 ? cols : 1)));
            if (!item.empty()) {
                detail::check(mojolearn_estimator_attribute_item(estimator_, state_, name, k, item.data(),
                                                                 static_cast<std::int64_t>(item.size()), -1, &rows,
                                                                 &cols, &dtype),
                              "attribute_item");
            }
            result.push_back(std::move(item));
        }
        return result;
    }

    /// A CONTAINER ATTRIBUTE (lane adapters-thin, K4: the schema's tuple / list / csr container, which
    /// mojolearn_estimator_attribute_form answers MOJOLEARN_PRESENT_RESULT): ONE mojolearn_estimator_result read by the
    /// one nested reader, as the core nested it (each item in its stated type, a row's width, a CSR's shape: the
    /// core's); Python's None is NestedValue's none. The RESULT is freed after the read.
    NestedValue nested_attribute(const char *name) {
        require();
        detail::ResultGuard kept;
        detail::check(mojolearn_estimator_result(state_, name, &kept.handle), "estimator_result");
        return detail::read_nested(kept.handle);
    }

    /// A RESULT-VALUED attribute (a meta-estimator's cv_results_, best_params_, transformers_, estimator_: the schema's
    /// "result" attribute, mojolearn_estimator_result: its fields by name) read ONCE, as Go's Model.AttributeResult and
    /// Rust's Estimator::attr_result read it: an Outputs, each field by name (get / text / nested as the core nests it);
    /// a field of fitted estimators holds NEW models the caller owns (Outputs::take_models), each sharing the buffers
    /// lent to this model as estimators_attribute's do. The RESULT is freed after the read. Lane w646 (method parity):
    /// was not offered in C++ ("no C++ reader of its fields here yet"). Cost: one C call and the one RESULT read per
    /// call of the accessor, nothing per element; no other accessor changes.
    Outputs attribute_result(const char *name) {
        require();
        detail::ResultGuard kept;
        detail::check(mojolearn_estimator_result(state_, name, &kept.handle), "estimator_result");
        // (lane w646b audit: the RESULT's ONE read, then its form, as present() reads it: a state form's NEW states are
        // the int64 field "@handles" names (else the attribute's own) beside "family", owned at once by adopted_states
        // and ridden on that field's entry; was read_result alone, which adopts only ESTIMATOR-dtype fields, so an
        // int64 handle field came back as numbers and its states were never freed)
        const detail::ResultRead read = detail::read_whole(kept.handle);
        const std::int64_t *form = read.form;
        if (form[0] != MOJOLEARN_RESULT_FORM_STATE && form[0] != MOJOLEARN_RESULT_FORM_STATES &&
            form[0] != MOJOLEARN_RESULT_FORM_NAMED_STATES) {
            Outputs out = detail::read_result(read, false);
            for (Outputs::Entry &e : out.entries_) {  // small-loop(the answer's few fields)
                if (!e.states) continue;
                for (detail::Adopted &s : *e.states) s.lent = lent_;  // small-loop(the field's few models)
            }
            return out;
        }
        std::string handles = read.text("@handles");
        if (handles.empty()) handles = name;
        auto states = std::make_shared<std::vector<detail::Adopted>>(adopted_states(read, handles));
        Outputs out = detail::read_result(read, true);
        for (Outputs::Entry &e : out.entries_) {  // small-loop(the answer's few fields)
            if (e.name == handles) e.states = states;
        }
        return out;
    }

    /// A STATE attribute keyed by another attribute (the manifest's "keys_from": CauseSpecificCoxFitter's fitters_ by
    /// causes_; contract K4 "Kept"): the core's one answer (mojolearn_estimator_present: the new models and their keys'
    /// texts, lane adopt-go-cpp, core-forms B1) as std::map; a count that differs is refused in words. K: double
    /// (numeric keys) or std::string.
    template <class K>
    std::map<K, Estimator> keyed_states(const char *name);

    /// THE ATTRIBUTE'S WHOLE ANSWER, BY THE CORE (lane adopt-go-cpp, core-forms B1: ONE mojolearn_estimator_present,
    /// read once by the one nested reader, detail::read_result): a plain attribute one entry named as the attribute (its
    /// presented value), a class constant one text, a construction value as get_params writes it, a composed object its
    /// fields by Python name, a container nested, a state-valued attribute its new models (take_models). The core
    /// refuses an unknown name in its words. One C call where the typed reads make one per field.
    Outputs present(const char *name) {
        require();
        detail::ResultGuard kept;
        // (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_present_read: its form, fields
        // and "@handles"; was present, then the read)
        const detail::ResultRead read = detail::read_with(
            &kept.handle, "estimator_present",
            [&](std::int64_t *f, std::int64_t *w, std::int64_t nf, char *nm, std::int64_t nb) {
                return mojolearn_estimator_present_read(state_, name, &kept.handle, f, w, nf, nm, nb);
            });
        const std::int64_t *form = read.form;
        if (form[0] != MOJOLEARN_RESULT_FORM_STATE && form[0] != MOJOLEARN_RESULT_FORM_STATES &&
            form[0] != MOJOLEARN_RESULT_FORM_NAMED_STATES) {
            return detail::read_result(read, true);  // (an ESTIMATOR field: the handle the caller gave)
        }
        // a state form: its NEW states owned at once (adopted_states: the field "@handles" names, else the attribute's
        // own), then the fields read as words; the states ride on the handles' entry (Outputs::take_models)
        std::string handles = read.text("@handles");
        if (handles.empty()) handles = name;
        auto states = std::make_shared<std::vector<detail::Adopted>>(adopted_states(read, handles));
        Outputs out = detail::read_result(read, true);
        for (Outputs::Entry &e : out.entries_) {  // small-loop(the answer's few fields)
            if (e.name == handles) e.states = states;
        }
        return out;
    }

    /// scikit-learn's get_params(deep) WHOLE (lane adopt-go-cpp, core-forms B4: ONE mojolearn_estimator_get_params,
    /// read once by the one nested reader): one entry per key in get_params' order, as the core writes it (an int, a
    /// float, a bool, a text, None absent, a tuple or list of numbers, an array, a dict nested by its keys, a nested
    /// estimator the handle given). A key whose read the core refuses refuses the call (as Python). One call where
    /// get_param per key makes one to three; get_param stays the read of one key.
    Outputs get_params(bool deep = false) {
        require();
        detail::ResultGuard kept;
        // (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read)
        const detail::ResultRead read = detail::read_with(
            &kept.handle, "estimator_get_params",
            [&](std::int64_t *f, std::int64_t *w, std::int64_t nf, char *nm, std::int64_t nb) {
                return mojolearn_estimator_get_params_read(state_, deep ? 1 : 0, &kept.handle, f, w, nf, nm, nb);
            });
        return detail::read_result(read, true);  // (an ESTIMATOR field: the handle the caller gave, not owned)
    }

    /// A fitted attribute read COLUMN-MAJOR in float64 at its full shape (core-forms B6: MOJOLEARN_DTYPE_F64 |
    /// MOJOLEARN_LAYOUT_COLUMN_MAJOR, the first axis fastest, written by the core in one pass), and its extents: for a
    /// caller that hands the array to column-major code (Eigen's default, LAPACK). Two reads: the shape, the words.
    std::vector<double> attribute_column_major(const char *name, std::vector<std::int64_t> &extents) {
        require();
        extents = shape_of(name);
        std::int64_t n = 1;
        for (std::int64_t e : extents) n = detail::checked_count(n, e);  // driver-loop: over the axes (at most 8)
        std::vector<double> out(static_cast<std::size_t>(n));
        if (n > 0) {
            std::int64_t rows = 0, cols = 0, dtype = 0;
            detail::check(mojolearn_estimator_attribute(estimator_, state_, name, out.data(), n * 8,
                                                        MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows,
                                                        &cols, &dtype),
                          "attribute");
        }
        return out;
    }

    /// SAVE: the state as the core's ONE blob (ABI 14, core-state row 15: mojolearn_state_save, its two calls under
    /// one lock; fitted or not). The core refuses what it cannot save, in its words.
    SavedModel save_blob() {
        require();
        SavedModel saved;
        saved.blob = detail::answer<std::vector<unsigned char>>(
            [&](auto buf, std::int64_t cap, std::int64_t *n) { return mojolearn_state_save(family_, state_, buf, cap, n); },
            "state_save");
        // (audit adopt-go-cpp, R15: the class is this model's own, the core's class for its state (create / adopt check
        // it), so the blob holds it: no mojolearn_state_class call per save; only a model of no class name asks the
        // blob)
        saved.estimator = *estimator_ != '\0' ? std::string(estimator_) : detail::state_class_of(saved.blob);
        return saved;
    }

    /// RESTORE into this model: the core makes the state the blob holds (mojolearn_state_load with this model's class
    /// expected: another class or another library build is refused in its words, and this model stays as it was),
    /// which then REPLACES this model's state (the old one freed once). The model then predicts, scores and digests as
    /// the saved one did.
    void restore(const SavedModel &saved) {
        require();
        detail::Adopted loaded = detail::load_blob(saved.blob.empty() ? nullptr : saved.blob.data(),
                                                   static_cast<std::int64_t>(saved.blob.size()),
                                                   std::string(estimator_));
        release();
        warnings_.clear();
        adopt(std::move(loaded), estimator_);
    }

protected:
    Model() noexcept = default;

    // The moves are the derived classes' (KMeans, Estimator: public and noexcept there). Protected here so a model is
    // never sliced into a bare Model, whose estimator name could then point into the string of the object it was
    // moved from (Estimator keeps its name in its own std::string). The source is left empty; the destination's old
    // state is freed exactly once (release) before it takes the source's.
    Model(Model &&other) noexcept { steal(other); }

    Model &operator=(Model &&other) noexcept {
        if (this != &other) {
            release();
            steal(other);
        }
        return *this;
    }

    /// A new state of `estimator` (its Python class name; a string that outlives the model) from named values.
    Model(const char *estimator, const detail::Pack &values) { create(estimator, values); }

    /// THE ONE-CALL CONSTRUCTION (ABI 14, lane adapters2; core-state row 28: mojolearn_estimator_new_with_block): the
    /// values, the construction's array block (each array with its name, "" for the declared order: an optimizer's kept
    /// params; else a block's named weights, the arrays a constructing fit reads) handed by the core to the methods the
    /// schema delivers it to, and `x`, the data a class fits on at construction (WaveletPacket(data)), fitted in the
    /// same call. (Deleted: bind_held's bind call, construct_with's array call, the constructing fit.)
    Model(const char *estimator, const detail::Pack &values, const std::vector<std::pair<std::string, Input>> &block,
          const Input &x) {
        detail::check_library();
        estimator_ = estimator;
        const detail::ArrayBlock arrays(block);  // (the one builder: absent NULL, present and empty non-NULL)
        detail::check(mojolearn_estimator_new_with_block(
                          estimator, values.size(), values.keys(), values.kinds(), values.numbers(), values.integers(),
                          values.texts(), values.tuples(), values.handles(), arrays.size(), arrays.keys(),
                          arrays.ptrs(), arrays.ranks(), arrays.shapes(), arrays.dtypes(), x.block_data(), x.rows(),
                          x.cols(), x.present() ? x.dtype() : MOJOLEARN_DTYPE_F32, &family_, &state_),
                      "estimator_new");
        lent_ = values.lent();
        try {
            construction_notices();
        } catch (...) {
            release();
            throw;
        }
        report_warnings();  // a construction's warnings (construction_notices read them; none: nothing)
    }

    void create(const char *estimator, const detail::Pack &values) {
        detail::check_library();
        estimator_ = estimator;
        detail::check(mojolearn_estimator_new_with_handles(estimator, values.size(), values.keys(), values.kinds(),
                                                           values.numbers(), values.integers(), values.texts(),
                                                           values.tuples(), values.handles(), &family_, &state_),
                      "estimator_new");
        // Its construction warnings, read once (construction_notices). A refusal frees the new state first (a throw from
        // here leaves no Model to destroy), after its text was read.
        // ABI 11 (decision (q)): the ARRAY / INTEGERS values a lending pack (the generated Params' pack(), Estimator's
        // construction) passed with MOJOLEARN_VALUE_LENT are held from here, shared, for the state's life
        lent_ = values.lent();
        try {
            construction_notices();
        } catch (...) {
            release();
            throw;
        }
        report_warnings();  // a construction's warnings (construction_notices read them; none: nothing)
    }

    /// A model of a state the core minted for the caller (a clone, a model file's load, a handle-valued attribute's
    /// item) as estimator class `estimator` (a string that outlives the model). The class must be the one the core
    /// answered for the state (mojolearn_estimator_class, ABI 11; refused in words otherwise) and its member family the
    /// state's (mojolearn_estimator_describe, a schema read); then the state is this model's (with the buffers a clone
    /// shares with its source), and a refusal frees it (the Adopted's destructor).
    void adopt(detail::Adopted &&adopted, const char *estimator) {
        detail::check_library();
        if (!adopted.estimator.empty() && adopted.estimator != estimator) {
            throw Error("TypeError: mojolearn: a " + adopted.estimator + " state is not a " + std::string(estimator) +
                        " model");
        }
        std::int64_t family = -1, kind = 0, n_params = 0;
        detail::check(mojolearn_estimator_describe(estimator, &family, &kind, &n_params), "estimator_describe");
        if (family != adopted.family) {
            throw Error("TypeError: mojolearn: the state is of member family " + std::to_string(adopted.family) +
                        ", and a " + std::string(estimator) + " model of family " + std::to_string(family));
        }
        estimator_ = estimator;
        family_ = adopted.family;
        state_ = std::exchange(adopted.state, 0);
        n_forms_ = 0;  // (the kept forms were another state's)
        lent_ = std::move(adopted.lent);
        try {
            construction_notices();
            // ABI 15: a model file's load keeps the load's warnings (a .npy header's DeprecationWarning): read once
            // after the load (one call when there are none), unless construction_notices read them already
            if (adopted.loaded && warnings_.empty()) read_notices();
        } catch (...) {
            release();
            throw;
        }
        report_warnings();  // the load's or the construction's warnings, no lock held
    }

    /// Points the model at its estimator name again (a derived class that owns the name string, after a move).
    void rebind(const char *estimator) noexcept { estimator_ = estimator; }

    // ---- the calls the generated classes make (a few C calls each, under the process lock once; nothing per row) ----

    /// FIT (flags 0) or PARTIAL_FIT (flags MOJOLEARN_OP_PARTIAL_FIT) on the state. A classifier's y (the method's
    /// MOJOLEARN_INPUT_Y_CODES) is the caller's labels, numbers or text, encoded by the core (MOJOLEARN_CLASSES_LABELS).
    /// `extra`: the method's arguments that travel as keywords (ABI 11: a partial fit's classes, exog, lengths, a keyword
    /// Python takes by position), borrowed for the call; a None one is not sent.
    void fit_with(const detail::Method &m, const Input &X, const Input &y, const Input &w, const Keywords &keywords,
                  std::int64_t flags = 0, std::initializer_list<detail::Named> extra = {}) {
        require();
        {
            fit_raw(m, X, y, w, keywords, flags, nullptr, extra);
        }
        report_warnings();
    }

    /// FIT that also writes the training rows' output (fit_predict, fit_transform) into a new Matrix of T, of the size
    /// the core answers BEFORE the fit (mojolearn_member_outputs of the state with op = the fit's output and
    /// MOJOLEARN_SIZE_FIT_OUTPUT, ABI 10 decision (e): answered from the constructor words and THIS X, fitted or not, so
    /// a refit on wider X is never sized by the last fit; or refused in the member's words).
    template <class T>
    Matrix<T> fit_output(const detail::Method &m, const Input &X, const Input &y, const Input &w,
                         const Keywords &keywords, std::initializer_list<detail::Named> extra = {}) {
        require();
        Matrix<T> result;
        {
            // (lane behind-c-a, E2: the fit's own op with its fit output in the query field; the core makes the
            // fit-output ask, y's columns and a table y's word included)
            const detail::Extent size = output_extent(MOJOLEARN_OP_FIT, m.fit_output, X, y, 0);
            if (size.result) {
                result = result_rows<T>(m, X, y, w, keywords, extra);  // (a width only the fit decides)
            } else {
                result = Matrix<T>(size.rows, size.cols);
                const Output dst(result);
                fit_raw(m, X, y, w, keywords, 0, &dst, extra);
            }
        }
        report_warnings();
        return result;
    }

    /// One operation's rows output into a new Matrix of T, of the rows and columns the core answers for this call
    /// (mojolearn_member_outputs with the method's query flags and X's rows: a query method is sized by the core's rule,
    /// or refused in its words). y: a transform's y (a label transformer's text or numeric labels, RegressOut's
    /// covariates; ABI 10), else absent.
    template <class T>
    Matrix<T> call_rows(const detail::Method &m, const Input &X, const Keywords &keywords, const Input &y = Input(),
                        std::initializer_list<detail::Named> extra = {}) {
        require();
        // (audit predict-cache: a kept form's refused call retried once with the extent asked again, with_extent)
        const bool keyworded = !keywords.empty() || !detail::none_given(extra);
        return with_extent(m.op, detail::query_flags(m), X, y, keyworded ? 1 : 0, [&](const detail::Extent &size) {
            if (size.result) return result_rows<T>(m, X, y, Input(), keywords, extra);
            Matrix<T> result(size.rows, size.cols);
            invoke(m, X, y, Input(), result.data(), size.rows, size.cols, detail::dtype_word<T>(), keywords, nullptr,
                   extra, size.check);
            return result;
        });
    }

    /// A rows answer the core keeps in the call's RESULT (MOJOLEARN_CALL_FORM_RESULT: a width only the fit or the call
    /// decides): ONE mojolearn_member_call_named with no dst, its one field read once into a Matrix of T, converted by the
    /// core. A CSR answer (sparse_output=True) has four fields and is no Matrix: refused in words that name the method
    /// that returns it. Under the caller's lock.
    template <class T>
    Matrix<T> result_rows(const detail::Method &m, const Input &X, const Input &y, const Input &w,
                          const Keywords &keywords, std::initializer_list<detail::Named> extra) {
        const detail::Pack kw = detail::pack(keywords, extra);
        const detail::ArrayBlock block(keywords);
        const bool fit = m.op == MOJOLEARN_OP_FIT;
        const std::int64_t flags = fit ? m.fit_output | MOJOLEARN_CALL_NOTICES : detail::query_flags(m);
        detail::ResultGuard kept;
        call_named(m.op, flags, X, y, w, kw, block, detail::DstBlock{}, nullptr, &kept.handle);  // (the one C call)
        if (fit) read_notices();
        const detail::ResultRead read = detail::read_whole(kept.handle);
        refuse_csr(read);
        if (read.count() < 1 || read.names.empty()) {
            throw Error("RuntimeError: mojolearn: this " + std::string(estimator_) + " call answered no array");
        }
        const char *name = read.names[0].c_str();
        std::int64_t rows = 0, cols = 0, dtype = 0;
        detail::check(mojolearn_result_get(kept.handle, name, nullptr, 0, -1, &rows, &cols, &dtype), "result_get");
        Matrix<T> out(rows, cols == MOJOLEARN_COLS_ZERO_WIDTH ? 0 : cols == 0 ? 1 : cols);
        if (out.size() > 0) {
            detail::check(mojolearn_result_get(kept.handle, name, out.data(),
                                               out.size() * static_cast<std::int64_t>(sizeof(T)),
                                               detail::dtype_word<T>(), &rows, &cols, &dtype),
                          "result_get");
        }
        std::vector<Warning> notices;
        detail::read_result_notices(kept.handle, notices);
        detail::report(notices);
        return out;
    }

    /// A RESULT that holds one CSR matrix, asked as a dense one.
    void refuse_csr(const detail::ResultRead &read) const {
        if (read.form[0] != MOJOLEARN_RESULT_FORM_CSR) return;
        throw Error("TypeError: mojolearn: this " + std::string(estimator_) +
                    " answers a sparse matrix here: call the method's _csr form (transform_csr, fit_transform_csr)");
    }

    /// THE LIST FORM's typed companion (the generated `<method>_outputs`; lane thin3-g1: capi/mojolearn_core.h "THE LIST
    /// FORM IN PLACE"): the call's form asked once (rows, dtype), then the fit's per-output columns
    /// (mojolearn_member_list_counts); t 0 (a fit on one output): the plain call into one Matrix of T, a list of one
    /// (the core converts to T as call_rows does); else ONE mojolearn_member_call_named with one dst per output, Matrix j
    /// rows x counts[j] in the method's output dtype, which the core writes straight from its answer (one copy, no RESULT,
    /// nothing copied here). A T other than that dtype's element type (thin4-g1 D1(b): converted, as before thin3-g1,
    /// never refused): the RESULT form of the same call (n_dst 0), each part read from it once by mojolearn_result_get,
    /// which converts to T in the core (one copy and the conversion, as call_rows' plain call converts).
    template <class T>
    std::vector<Matrix<T>> call_list(const detail::Method &m, const Input &X, const Keywords &keywords,
                                     std::initializer_list<detail::Named> extra = {}) {
        require();
        std::vector<Matrix<T>> parts;
        std::vector<Warning> notices;
        bool keepable = true;
        for (;;) {
            const std::int64_t flags = detail::query_flags(m);
            const bool keyworded = !keywords.empty() || !detail::none_given(extra);
            // the first buffer of counts; a fit of more outputs is asked again at the count the core answered (no
            // limit of the adapter's own: the core takes one dst per output for any count)
            constexpr std::int64_t first_ask = 64;
            std::int64_t first[first_ask] = {};
            std::vector<std::int64_t> more;
            const std::int64_t *counts = first;
            std::int64_t t = 0;
            detail::check(mojolearn_member_list_counts(family_, state_, m.op, flags, first, first_ask, &t),
                          "member_list_counts");
            if (t > first_ask) {
                more.assign(static_cast<std::size_t>(t), 0);
                std::int64_t again = 0;
                detail::check(mojolearn_member_list_counts(family_, state_, m.op, flags, more.data(), t, &again),
                              "member_list_counts");
                counts = more.data();
            }
            const detail::Extent size = output_extent(m.op, flags, X, Input(), keyworded ? 1 : 0, t == 0 && keepable);

            if (t == 0) {
                if (size.result) {
                    parts.push_back(result_rows<T>(m, X, Input(), Input(), keywords, extra));
                    return parts;
                }
                parts.emplace_back(size.rows, size.cols);
                try {
                    invoke(m, X, Input(), Input(), parts[0].data(), size.rows, size.cols, detail::dtype_word<T>(),
                           keywords, nullptr, extra, size.check);
                    return parts;
                } catch (const Error &e) {
                    if (size.check == 0 || e.code() != MOJOLEARN_FORM_STALE) throw;
                }
                // A refit can change a one-output model to several. Re-read the count too.
                parts.clear();
                keepable = false;
                continue;
            }

            if (detail::dtype_word<T>() == size.dtype) {
                list_into(m, X, keywords, extra, flags, size, counts, t, parts);
                return parts;
            }
            // (thin4-g1 D1(b)) another T: the core's RESULT of t fields "<output>.<j>", each converted to T by the
            // core's read (the conversion thin3-g1 had replaced by a refusal); its warnings read before it is freed
            const detail::Pack kw = detail::pack(keywords, extra);
            const detail::ArrayBlock block(keywords);  // (audit of lane behind-c-a: was an empty block: dropped)
            detail::ResultGuard kept;
            call_named(m.op, flags, X, Input(), Input(), kw, block, detail::DstBlock{}, nullptr,
                       &kept.handle);  // (the one C call)
            parts.reserve(static_cast<std::size_t>(t));
            // (lane fields-form: the part names from the RESULT's one read; was two name calls per part)
            const detail::ResultRead read = detail::read_whole(kept.handle);
            if (read.count() < t || static_cast<std::int64_t>(read.names.size()) < t) {
                throw Error("RuntimeError: mojolearn: the core answered " + std::to_string(read.count()) + " parts for " +
                            std::to_string(t) + " outputs");
            }
            for (std::int64_t j = 0; j < t; ++j) {  // driver-loop: over the fit's outputs (t fields)
                const std::string &name = read.names[static_cast<std::size_t>(j)];
                parts.emplace_back(size.rows, counts[j]);
                Matrix<T> &part = parts.back();
                std::int64_t rows = 0, cols = 0, dtype = 0;
                if (part.size() > 0) {
                    detail::check(mojolearn_result_get(kept.handle, name.c_str(), part.data(),
                                                       part.size() * static_cast<std::int64_t>(sizeof(T)),
                                                       detail::dtype_word<T>(), &rows, &cols, &dtype),
                                  "result_get");
                }
            }
            detail::read_result_notices(kept.handle, notices);
            break;
        }
        detail::report(notices);
        return parts;
    }

    /// The list form in place (call_list's T = the method's output dtype): ONE mojolearn_member_call_named with one dst
    /// per output, part j rows x counts[j], written by the core (no RESULT, nothing copied here). Under the caller's lock.
    template <class T>
    void list_into(const detail::Method &m, const Input &X, const Keywords &keywords,
                   std::initializer_list<detail::Named> extra, std::int64_t flags, const detail::Extent &size,
                   const std::int64_t *counts, std::int64_t t, std::vector<Matrix<T>> &parts) {
        parts.reserve(static_cast<std::size_t>(t));
        std::vector<void *> dsts(static_cast<std::size_t>(t));
        std::vector<std::int64_t> shapes(static_cast<std::size_t>(2 * t)), ranks(static_cast<std::size_t>(t), 2),
            dtypes(static_cast<std::size_t>(t), size.dtype);
        std::vector<const std::int64_t *> shape_of(static_cast<std::size_t>(t));
        for (std::int64_t j = 0; j < t; ++j) {  // driver-loop: over the fit's outputs (t dsts)
            const std::size_t k = static_cast<std::size_t>(j);
            parts.emplace_back(size.rows, counts[j]);
            dsts[k] = parts[k].data();
            shapes[2 * k] = size.rows;
            shapes[2 * k + 1] = counts[j];
            shape_of[k] = &shapes[2 * k];
        }
        const detail::Pack kw = detail::pack(keywords, extra);
        const detail::ArrayBlock block(keywords);  // (audit of lane behind-c-a: was an empty block: dropped)
        // a call of this form keeps no RESULT; one it keeps anyway is freed by the guard after a refusal's text was read
        detail::ResultGuard kept;
        call_named(m.op, flags, X, Input(), Input(), kw, block,
                   detail::DstBlock{t, dsts.data(), ranks.data(), shape_of.data(), dtypes.data()}, nullptr,
                   &kept.handle);  // (the one C call)
    }

    /// One operation's rows output IN THE DTYPE THE CORE ANSWERS (adapters4, genfix4 G4-4: the manifest's output
    /// "dtype_from_block", a float64 or float16 Sequential's predict): an AnyArray of the presented rows, columns and
    /// dtype, written by the core. Never a fixed float32.
    AnyArray call_rows_any(const detail::Method &m, const Input &X, const Keywords &keywords, const Input &y = Input(),
                           std::initializer_list<detail::Named> extra = {}) {
        require();
        const bool keyworded = !keywords.empty() || !detail::none_given(extra);
        // (audit predict-cache: a kept form's refused call retried once with the extent asked again, with_extent)
        return with_extent(m.op, detail::query_flags(m), X, y, keyworded ? 1 : 0, [&](const detail::Extent &size)
                                                                                     -> AnyArray {
        if (size.result) {
            // lane fix-round2b, audit: an answer the call's keywords size asked WITH keywords, formed
            // MOJOLEARN_CALL_FORM_RESULT by the core (E2): one named call with no dst, its first array field as the core
            // shaped and typed it (pairs=true: float32 pairs). Without keywords the dst below, written with no copy
            Outputs out = named_result(m, X, y, Input(), keywords, extra);
            if (out.find("indptr") != nullptr) {
                throw Error("TypeError: mojolearn: this " + std::string(estimator_) +
                            " answers a sparse matrix here: call the method's _csr form (transform_csr, fit_transform_csr)");
            }
            for (std::size_t k = 0; k < out.size(); ++k) {  // driver-loop: over the RESULT's public fields (one)
                if (out[k].present && out[k].kind == MOJOLEARN_OUTPUT_KIND_ARRAY) return out.take(k);
            }
            throw Error("RuntimeError: mojolearn: this " + std::string(estimator_) + " call answered no array");
        }
        if (detail::element_size(size.dtype) == 0) {
            // adapters5 audit: a dtype this header has no element for is refused in words (before, a zero-byte buffer
            // was handed to the core as the call's dst)
            throw Error("TypeError: mojolearn: this " + std::string(estimator_) + " output has dtype " +
                        std::to_string(size.dtype) + ", which has no C++ element type in this header");
        }
        const std::int64_t shape[2] = {size.rows, size.cols};
        AnyArray result(size.dtype, 2, shape);
        invoke(m, X, y, Input(), result.raw(), size.rows, size.cols, size.dtype, keywords, nullptr, extra, size.check);
        return result;
        });
    }

    /// One operation's rows output into the caller's view (in place when it is X's own buffer), which must have the
    /// rows and columns the core answers for this call.
    void call_into(const detail::Method &m, const Input &X, const Output &dst, const Keywords &keywords,
                   const Input &y = Input(), std::initializer_list<detail::Named> extra = {}) {
        require();
        // lane behind-c-a (E1): EVERY call into the caller's view asks the core to size the answer and refuse another
        // dst IN the call (MOJOLEARN_CALL_CHECK_DST, taken by mojolearn_member_call_named too: one C call). (Deleted: the
        // keyworded / X-less / zero-width path's sizing ask and this adapter's extent check and its refusal text.)
        invoke(m, X, y, Input(), dst.data(), dst.rows(), dst.cols(), dst.dtype(), keywords, nullptr, extra,
               MOJOLEARN_CALL_CHECK_DST);
    }

    /// A method whose outputs are kept in a RESULT (capi/mojolearn_core.h MOJOLEARN_OUTPUT_RESULT: data-sized outputs
    /// such as a splitter's split or radius_neighbors, several outputs, text outputs; or a FIT method whose output width
    /// is known only after it, op MOJOLEARN_OP_FIT): ONE mojolearn_member_call_named with X and y as given (absent: NULL,
    /// a method without X), the RESULT's fields read by name, once each, and the RESULT freed. A fit through it forgets
    /// the labels of the fit before and reads its warnings, as fit does. ABI 11: with n_dst 0 and a RESULT the core keeps
    /// EVERY output of a several-output, keyword-sized or X-less method there, sized by itself during the call.
    Outputs call_result(const detail::Method &m, const Input &X, const Input &y, const Keywords &keywords,
                        std::initializer_list<detail::Named> extra = {}) {
        return call_result(m, X, y, Input(), keywords, extra);
    }

    /// lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a method whose result keeps a sparse X's form,
    /// called with the SparseMatrix as X and its RESULT read once: data, and indices / indptr / shape when the core
    /// gives them (absent: X's own structure, `same_structure` true, nothing copied). The RESULT is a call_result's.
    SparseResult call_sparse(const detail::Method &m, const SparseMatrix &X, const Keywords &keywords) {
        return call_sparse(m, X, Input(), keywords);
    }

    /// The same with a fit's y (audit w481a: fit_transform of a sparse X for a method that takes y,
    /// HighlyVariableGenes' batch labels; the core routes it as given). The one call_result.
    SparseResult call_sparse(const detail::Method &m, const SparseMatrix &X, const Input &y, const Keywords &keywords) {
        return sparse_from(call_result(m, Input(X), y, keywords), X.rows(), X.cols());
    }

    /// A method whose answer is a CSR matrix by the model's settings (sparse_output=True, a ColumnTransformer's
    /// sparse_threshold, a SparseRandomProjection of a SparseMatrix), of any X: its RESULT read as call_sparse's. A
    /// dense answer is refused in words that name the method that returns it.
    SparseResult call_csr(const detail::Method &m, const Input &X, const Input &y, const Keywords &keywords) {
        SparseResult r = sparse_from(call_result(m, X, y, keywords), X.rows(), X.cols());
        if (r.same_structure) {
            throw Error("TypeError: mojolearn: this " + std::string(estimator_) +
                        " answers a dense matrix here: call the method without _csr");
        }
        return r;
    }

    /// The CSR parts of a call's RESULT; rows x cols: X's own shape, for an answer that keeps X's structure.
    SparseResult sparse_from(Outputs out, std::int64_t rows, std::int64_t cols) {
        SparseResult r;
        r.rows = rows;
        r.cols = cols;
        r.same_structure = true;
        // driver-loop: over the RESULT's fields (four at most)
        for (std::size_t k = 0; k < out.size(); ++k) {
            const Outputs::Entry &e = out[k];
            if (!e.present) continue;
            if (e.name == "data") {
                r.data = out.take(k);  // the core's dtype, moved (lane adapters-cost round 2: was copied and widened)
            } else if (e.name == "indices" || e.name == "indptr") {
                r.same_structure = false;
                (e.name == "indices" ? r.indices : r.indptr) = out.take(k);
            } else if (e.name == "shape" && e.array.size() == 2) {
                // the answer's two extents (two words read, nothing kept)
                if (e.array.dtype() == MOJOLEARN_DTYPE_I32) {
                    const std::int32_t *p = e.array.data<std::int32_t>();
                    r.rows = p[0];
                    r.cols = p[1];
                } else {
                    const std::int64_t *p = e.array.data<std::int64_t>();
                    r.rows = p[0];
                    r.cols = p[1];
                }
            }
        }
        r.warnings = out.warnings();
        return r;
    }

    /// An ADMIT method (lane wire-gen, C59; ABI 13 A3): ONE mojolearn_member_call_named with no X, the keywords, the
    /// array block (`arrays` in the declared order, a variadic list last; an absent optional array an empty Input;
    /// `keys` the caller's names for a named block, else empty), one int64 dst per output of kind "tensor" / "int" and an
    /// int64 pair per "state" (family, handle: adopted here, its class read once), a RESULT for "tensors" / "data", the
    /// call's value for "scalar". The arrays are borrowed for the call (no copy).
    AdmitResult call_admit(const detail::Method &m, const std::vector<Input> &arrays,
                           const std::vector<std::string> &keys, std::initializer_list<const char *> kinds,
                           const Keywords &keywords, std::initializer_list<detail::Named> extra = {}) {
        require();
        // the block: the declared arrays, then the caller's keyword arrays by name (detail::ArrayBlock's admit form;
        // lane adopt-go-cpp: they were dropped; was this function's own copy of the block)
        const detail::ArrayBlock block(arrays, keys, keywords);
        const std::vector<const char *> kind(kinds);
        const std::size_t nd = kind.size();
        std::vector<std::array<std::int64_t, 2>> words(nd, std::array<std::int64_t, 2>{0, 0});
        std::vector<void *> dsts(nd, nullptr);
        std::vector<std::int64_t> dranks(nd, 0), ddtypes(nd, MOJOLEARN_DTYPE_I64);
        std::vector<const std::int64_t *> dshapes(nd, nullptr);
        static const std::int64_t one[1] = {1};
        static const std::int64_t two[1] = {2};
        for (std::size_t k = 0; k < nd; ++k) {
            const std::string w(kind[k]);
            if (w == "tensor" || w == "int" || w == "state") {
                dsts[k] = words[k].data();
                dranks[k] = 1;
                dshapes[k] = w == "state" ? two : one;
            }
        }
        AdmitResult out;
        {
            const detail::Pack kw = detail::pack(keywords, extra);
            detail::ResultGuard kept;
            const detail::DstBlock dst = nd ? detail::DstBlock{static_cast<std::int64_t>(nd), dsts.data(), dranks.data(),
                                                               dshapes.data(), ddtypes.data()}
                                            : detail::DstBlock{};
            call_named(m.op, detail::query_flags(m), Input(), Input(), Input(), kw, block, dst, &out.value,
                       &kept.handle);  // (lane adopt-go-cpp: the one C call; was this function's own copy)
            out.outputs = detail::read_result(kept.handle);
        }
        out.words.resize(nd, 0);
        out.states.resize(nd);
        for (std::size_t k = 0; k < nd; ++k) {
            if (std::string(kind[k]) == "state") {
                out.words[k] = words[k][1];
                if (words[k][1] != 0) {
                    out.states[k] = detail::Adopted(std::string(), words[k][0], words[k][1]);
                    out.states[k].estimator = detail::state_class(words[k][1]);
                }
            } else {
                out.words[k] = words[k][0];
            }
        }
        detail::report(out.outputs.warnings());
        return out;
    }

    /// The same with the method's sample_weight `w` (lane AUDIT-W2-GEN: mojolearn_member_call_named takes weights as
    /// mojolearn_member_call does; absent: NULL).
    Outputs call_result(const detail::Method &m, const Input &X, const Input &y, const Input &w,
                        const Keywords &keywords, std::initializer_list<detail::Named> extra = {},
                        double *value_out = nullptr) {
        require();
        Outputs out;
        {
            out = named_result(m, X, y, w, keywords, extra, value_out);
        }
        if (m.op == MOJOLEARN_OP_FIT) report_warnings();
        detail::report(out.warnings());  // ABI 11: the RESULT's own warnings (mojolearn_result_notice), after the lock
        return out;
    }

    /// THE LABEL SETS (lane thin8-g1, after core8: MultiLabelBinarizer's fit / transform / fit_transform): `y` one Input
    /// per sample (its labels: numbers, or texts packed once by Input), each one entry of the call's ARRAY LIST named "y",
    /// no X and no y; the core joins them (its counts and labels) across its workers. ONE call (call_result's: a fit's
    /// warnings read, every output kept by name). Each sample's labels are borrowed for the call (Input views them).
    Outputs call_label_sets(const detail::Method &m, const std::vector<Input> &y, const Keywords &keywords) {
        Keywords with = keywords;
        for (const Input &labels : y) with.array("y", labels);  // driver-loop: over the samples (one view each)
        return call_result(m, Input(), Input(), Input(), with);
    }

    /// A RAGGED X (thin4-g1, after thin3-core row 31: the manifest's "ragged", a tokenizer's encode_batch / decode_batch
    /// / train): the caller's items (byte strings for a U8 X, token-id sequences for an I64 X), each one entry of the
    /// call's ARRAY LIST named "X" (a rank-1 view of the caller's bytes: no copy, no join), no X and no y; the core joins
    /// them across its workers and answers a RESULT. (Deleted: the caller's join into one 1 x total X and its lengths
    /// y.) The items are borrowed for the call.
    /// `Items`: std::vector<std::string> (byte strings, MOJOLEARN_DTYPE_U8) or std::vector<std::vector<std::int64_t>>
    /// (token ids, MOJOLEARN_DTYPE_I64), as the generated method takes them.
    template <class Items>
    Outputs call_ragged(const detail::Method &m, const Items &items, const Keywords &keywords,
                        std::initializer_list<detail::Named> extra = {}) {
        using Item = typename Items::value_type::value_type;
        static_assert(sizeof(Item) == 1 || std::is_same<Item, std::int64_t>::value,
                      "a ragged X's items are byte strings or int64 ids");
        // (lane thin8-g1: the one call is call_result's, every item a rank-1 Input view in the array block under "X"; was
        // its own mojolearn_member_call_named here; a FIT's (a tokenizer's train) warnings are now read as every fit's)
        Keywords with = keywords;
        for (const auto &item : items) {  // driver-loop: over the call's items (one view each, no copy)
            using E = typename std::conditional<sizeof(Item) == 1, std::uint8_t, std::int64_t>::type;
            with.array("X", Input(reinterpret_cast<const E *>(item.data()), {static_cast<std::int64_t>(item.size())}));
        }
        return call_result(m, Input(), Input(), Input(), with, extra);
    }

    /// A method of TWO array outputs (kneighbors' distances and indices, a GP's mean and var, PLS's x_scores and
    /// y_scores): the first sized by the core for the call (mojolearn_member_outputs), the second of the first's shape
    /// (`second_as_first`) or of its rows alone (a vector); both written by ONE mojolearn_member_call_named into new
    /// arrays of the dtypes given (the core converts once), returned by name.
    Outputs call_pair(const detail::Method &m, const Input &X, const Input &y, const Keywords &keywords,
                      const char *first_name, std::int64_t first_dtype, const char *second_name,
                      std::int64_t second_dtype, bool second_as_first,
                      std::initializer_list<detail::Named> extra = {}) {
        require();
        // (audit predict-cache: never a kept form here, `keepable` false: the core's dst check compares output 0 only,
        // and the second output is sized from the first's form)
        const detail::Extent size = output_extent(m.op, detail::query_flags(m), X, y, 0, false);
        Outputs out;
        out.entries_.resize(2);
        Outputs::Entry &a = out.entries_[0];
        Outputs::Entry &b = out.entries_[1];
        a.name = first_name;
        b.name = second_name;
        a.kind = b.kind = MOJOLEARN_OUTPUT_KIND_ARRAY;
        a.present = b.present = true;
        const std::int64_t first_rank = m.rank == 1 ? 1 : 2;
        const std::int64_t shape_a[2] = {size.rows, size.cols};
        const std::int64_t second_rank = second_as_first ? first_rank : 1;
        const std::int64_t shape_b[2] = {size.rows, second_as_first ? size.cols : 0};
        a.array = AnyArray(first_dtype, first_rank, shape_a);
        b.array = AnyArray(second_dtype, second_rank, shape_b);
        const detail::Pack kw = detail::pack(keywords, extra);
        const detail::ArrayBlock block(keywords);  // (audit of lane behind-c-a: was an empty block: dropped)
        void *dsts[2] = {a.array.raw(), b.array.raw()};
        const std::int64_t ranks[2] = {first_rank, second_rank};
        const std::int64_t *shapes[2] = {shape_a, shape_b};
        const std::int64_t dtypes[2] = {first_dtype, second_dtype};
        double value = std::numeric_limits<double>::quiet_NaN();
        detail::ResultGuard kept;
        call_named(m.op, detail::query_flags(m), X, y, Input(), kw, block,
                   detail::DstBlock{2, dsts, ranks, shapes, dtypes}, &value, &kept.handle);  // (the one C call)
        return out;
    }

    /// One operation answering one number (score): y and sample_weight as the method takes them (a classifier fitted
    /// on text labels scores text labels).
    double call_scalar(const detail::Method &m, const Input &X, const Input &y, const Input &w,
                       const Keywords &keywords, std::initializer_list<detail::Named> extra = {}) {
        require();
        double value = 0.0;
        invoke(m, X, y, w, nullptr, 0, 0, 0, keywords, &value, extra);
        return value;
    }

    /// A classifier's labels output (predict) of a model fitted on TEXT labels, as those texts: THE LABELS THE CORE
    /// WRITES (ABI 14, lane adapters2; core-labels-out row 5: mojolearn_member_output_form answers
    /// MOJOLEARN_CALL_FORM_RESULT, the RESULT's field holds the labels). (Deleted: the class-index map through
    /// classes_text().)
    LabelMatrix call_labels(const detail::Method &m, const Input &X, const Keywords &keywords,
                            std::initializer_list<detail::Named> extra = {}) {
        require();
        Outputs out;
        {
            std::int64_t form[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            call_form(m.op, detail::query_flags(m), X, Input(), 0, form, false);
            if (form[7] != MOJOLEARN_CALL_FORM_RESULT) {
                throw Error("TypeError: mojolearn: this " + std::string(estimator_) +
                            " model was not fitted on text labels: its predict answers its labels themselves");
            }
            out = named_result(m, X, Input(), Input(), keywords, extra);
        }
        // (lane adapters-thin: the RESULT lists its public fields only: the labels are its one field)
        if (out.size() == 1 && out[0].present) return LabelMatrix(out[0].texts, out[0].text_cols);
        throw Error("TypeError: mojolearn: this " + std::string(estimator_) +
                    " model was not fitted on text labels: its predict answers its labels themselves");
    }

private:
    /// The NEW states a RESULT holds in its handle field `field` (one, or one per item) with its "family" field, each
    /// owned at once with its class (detail::Adopted) and a share of this model's lent buffers (estimators_attribute,
    /// keyed_states, present; lane adopt-go-cpp: estimators_attribute's body, moved here unchanged).
    std::vector<detail::Adopted> adopted_states(const detail::ResultRead &read, const std::string &field);

    void steal(Model &other) noexcept {
        family_ = other.family_;
        state_ = other.state_;
        estimator_ = other.estimator_;
        warnings_ = std::move(other.warnings_);
        lent_ = std::move(other.lent_);
        other.lent_.clear();
        held_ = std::move(other.held_);
        other.held_.clear();
        other.family_ = -1;
        other.state_ = 0;
        other.warnings_.clear();
        n_forms_ = 0;  // (the kept forms: keyed by the state, asked again for the state taken over)
        other.n_forms_ = 0;
    }

    void require() const {
        if (state_ == 0) {
            // lane del-g1 (core12): the core's words for a closed model of this class (its schema's own, else "this
            // <Class> has been closed"), asked on the refusal path only; no words of the adapter's own. Lane
            // adopt-go-cpp (core-forms B8b): asked AS A REFUSAL (buf NULL, cap -1) and read as every refusal is
            // (detail::core_error: the core's kind and message; deleted: the text read and its class-word parse)
            const std::int64_t rc = mojolearn_estimator_closed_text(estimator_, nullptr, -1, nullptr);
            if (rc == 0) {
                throw Error("RuntimeError: mojolearn core: estimator_closed_text answered no refusal for a closed " +
                            std::string(estimator_));
            }
            detail::raise_core(rc, "estimator_closed_text");
        }
    }

    // (Deleted, lane behind-c-a E1: given_word, the MOJOLEARN_CLASSES_GIVEN word of mojolearn_member_fit's `classes`:
    // every fit is mojolearn_member_call_named, which routes a given y by the method's schema itself.)

    /// y's dtype word, ONE RULE for the fit and the sizing ask (ABI 15; lane adapters-thin, row 21):
    /// MOJOLEARN_LAYOUT_Y_MATRIX or-ed in exactly when y is a dense matrix (rank 2, one column included: a MatrixView,
    /// a Matrix, a rank-2 pointer view), never for a vector (a std::vector, a std::array, a span, text labels), so a fit
    /// whose y is a vector raises scikit-learn's DataConversionWarning for an (n, 1) y as Python does
    /// (MOJOLEARN_INPUT_Y_VECTOR). A described or sparse y says its form itself. A lookup.
    static std::int64_t y_fit_word(const Input &y) noexcept {
        return y_matrix(y) ? y.dtype() | MOJOLEARN_LAYOUT_Y_MATRIX : y.dtype();
    }
    /// THE FORM OF THE COMING CALL (words 0 .. 7; lane behind-c-a, E2: ONE mojolearn_member_call_form with the call's own
    /// op, flags, X as it passes it (detail::XView: a rank-3 X as its strided descriptor), y (its word as the call
    /// passes it: a fit's y_fit_word) and keyword count). (Deleted: ask_form's choice between
    /// mojolearn_member_output_form and _output_form_x, its asked rows of a method without X, output_extent's described
    /// y's element word, its Y_MATRIX bit and targets, and its mojolearn_member_y_word call for a table y: the core makes
    /// the ask.) One C call, under the caller's lock.
    ///
    /// Audit adopt-go-cpp (a steady-state predict is ONE core call): the answer of a plain call (no y, no query word, no
    /// warnings asked, not a fit; X a plain dense array of rank 3 or less) is kept on the model by (state, op, flags,
    /// X's rows, columns, dtype and rank-3 extents, keyword count) and reused while no call that may change a state has
    /// run since (detail::form_generation). Any other ask is made every time.
    std::int64_t call_form(std::int64_t op, std::int64_t flags, const Input &X, const Input &y, std::int64_t n_keywords,
                   std::int64_t *form, bool keepable = true) {
        const std::int64_t xd = X.dtype();
        // (audit predict-cache: `keepable` false for a call whose dst the core's check does not cover whole: call_pair's
        // second output, sized from the first's form)
        const bool keep = keepable && n_keywords == 0 && detail::plain_query_op(op) && flags == 0 &&
                          !y.present() &&
                          X.present() && xd >= 0 && xd < MOJOLEARN_LAYOUT_COLUMN_MAJOR && xd != MOJOLEARN_DTYPE_TEXT &&
                          detail::element_size(xd) > 0 && X.rank() <= 3;
        const std::uint64_t generation = detail::form_generation.load();
        KeptForm asked{};
        if (keep) {
            const std::int64_t *s = X.rank() == 3 ? X.shape() : nullptr;
            const std::int64_t key[KeptForm::words] = {state_,    op,  flags, X.rows(), X.cols(), xd,
                                                       s ? s[0] : 0, s ? s[1] : 0, s ? s[2] : 0};
            std::copy(key, key + KeptForm::words, asked.key);
            asked.generation = generation;
            for (std::size_t i = 0; i < n_forms_; ++i) {  // small-loop(the model's few kept forms)
                const KeptForm &k = forms_[i];
                if (k.generation == generation && std::equal(key, key + KeptForm::words, k.key)) {
                    std::copy(k.form, k.form + 8, form);
                    return k.check;
                }
            }
        }
        const detail::XView x(X);
        std::int64_t wide[MOJOLEARN_X_FORM_WORDS] = {};
        const std::int64_t y_word = op == MOJOLEARN_OP_FIT ? y_fit_word(y) : y.dtype();
        detail::check(mojolearn_member_call_form(family_, state_, op, keep ? flags | MOJOLEARN_CALL_KEEP_FORM : flags,
                                                 X.present() ? x.data : nullptr, X.rows(),
                                                 X.cols(), x.dtype, y.block_data(), y.rows(), y.cols(), y_word,
                                                 n_keywords, wide),
                      "member_call_form");
        std::copy(wide, wide + 8, form);
        if (keep && wide[16] < 0) {
            asked.check = -wide[16];
            std::copy(wide, wide + 8, asked.form);
            std::size_t slot = n_forms_;
            if (slot == forms_.size()) {
                slot = form_next_;
                form_next_ = (form_next_ + 1) % forms_.size();
            } else {
                ++n_forms_;
            }
            forms_[slot] = asked;
        }
        return 0;
    }
    /// A stale destination was refused before execution. Re-ask its form and retry once.
    template <class Body>
    auto with_extent(std::int64_t op, std::int64_t flags, const Input &X, const Input &y, std::int64_t n_keywords,
                     Body &&body) -> decltype(body(std::declval<const detail::Extent &>())) {
        const detail::Extent size = output_extent(op, flags, X, y, n_keywords);
        if (size.check == 0) return body(size);
        try {
            return body(size);
        } catch (const Error &e) {
            if (e.code() != MOJOLEARN_FORM_STALE) throw;
        }
        return body(output_extent(op, flags, X, y, n_keywords));
    }

    static bool y_matrix(const Input &y) noexcept {
        const std::int64_t word = y.dtype();
        const bool described = (word & (MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_LAYOUT_SPARSE)) != 0;
        return y.present() && y.rank() == 2 && !described && word != MOJOLEARN_DTYPE_TEXT;
    }

    /// A call made with MOJOLEARN_CALL_NOTICES in `flags`: its MOJOLEARN_NOTICED answer is success (its warnings are
    /// read after it: read_notices), any other answer as it is.
    static std::int64_t noticed(std::int64_t rc, std::int64_t flags) noexcept {
        return rc == MOJOLEARN_NOTICED && (flags & MOJOLEARN_CALL_NOTICES) != 0 ? 0 : rc;
    }

    /// A new state's construction warnings: one mojolearn_member_capabilities; a refusal thrown. ABI 15: while the new
    /// state holds a construction's warnings (a CausalLM's NumericProfileSpeedWarning) the mask carries
    /// MOJOLEARN_CALL_NOTICES (never a capability): they are read once, here, into warnings(). (lane g1-size2: it no
    /// longer answers MOJOLEARN_GIL_FREE: the process-wide lock is the core's, core/process_lock.mojo.)
    void construction_notices() {
        std::int64_t mask = 0;
        detail::check(mojolearn_member_capabilities(family_, state_, &mask, nullptr, nullptr), "member_capabilities");
        if ((mask & MOJOLEARN_CALL_NOTICES) != 0) read_notices();
    }

    /// mojolearn_member_used under the lock (needs no fit).
    void used(std::int64_t *device, std::int64_t *vendor, std::int64_t *mode) {
        require();
        detail::check(mojolearn_member_used(family_, state_, device, vendor, mode), "member_used");
    }

    /// A digest entry (the fitted digest, or the training one): 64 hex digits and a NUL into a buffer of 80.
    std::string read_digest(bool training) {
        require();
        char text[80];
        std::int64_t length = 0;
        const std::int64_t cap = static_cast<std::int64_t>(sizeof text);
        if (training) {
            detail::check(mojolearn_member_training_digest(family_, state_, text, cap, &length),
                          "member_training_digest");
        } else {
            detail::check(mojolearn_member_digest(family_, state_, text, cap, &length), "member_digest");
        }
        return std::string(text, static_cast<std::size_t>(length));
    }

    /// The run-time extents of an attribute (mojolearn_estimator_attribute_shape), under the caller's lock.
    std::vector<std::int64_t> shape_of(const char *name) {
        // lane forms-a (ABI 15): the full shape, up to MOJOLEARN_SHAPE_MAX extents (Conv2d weight_ is rank 4; the
        // three-extent entry answered its first three only)
        std::int64_t rank = 0;
        std::int64_t extents[MOJOLEARN_SHAPE_MAX] = {};
        detail::check(mojolearn_estimator_attribute_shape_n(estimator_, state_, name, &rank, extents,
                                                            MOJOLEARN_SHAPE_MAX),
                      "estimator_attribute_shape_n");
        if (rank < 0 || rank > MOJOLEARN_SHAPE_MAX) {
            throw Error("RuntimeError: mojolearn: the core answered rank " + std::to_string(rank) + " for " +
                        std::string(name));
        }
        return std::vector<std::int64_t>(extents, extents + rank);
    }

    /// A DATETIMES get_params()[key] (ABI 15, lane forms-a: mojolearn_estimator_get_param_times, unit ns (10)): its
    /// int64 nanoseconds since 1970, as the core converts them (NaT stays INT64_MIN), into `v` as Value::datetimes
    /// holds them. Under the caller's lock.
    void read_param_times(const char *key, Value &v) {
        constexpr std::int64_t unit_ns = 10;  // the mojolearn_strided unit word of nanoseconds
        std::int64_t count = 0;
        detail::check(mojolearn_estimator_get_param_times(state_, key, unit_ns, 1, 0, nullptr, 0, &count),
                      "estimator_get_param_times");
        auto ticks = std::make_shared<std::vector<std::int64_t>>(static_cast<std::size_t>(count < 0 ? 0 : count));
        if (!ticks->empty()) {
            detail::check(mojolearn_estimator_get_param_times(state_, key, unit_ns, 1, 0, ticks->data(),
                                                              static_cast<std::int64_t>(ticks->size()), &count),
                          "estimator_get_param_times");
        }
        v.integer_ = static_cast<std::int64_t>(ticks->size());
        v.exact_ = std::move(ticks);
    }

    /// The elements of get_params()[key] (mojolearn_estimator_get_param_items: the counts first, then every part in
    /// one call), into `v` in the form the Value factories hold them. Under the caller's lock.
    void read_param_items(const char *key, Value &v) {
        // lane behind-c-a (E3): every part sized by the core (mojolearn_estimator_get_param_sizes: the doubles, the
        // integers and the text bytes get_param_items writes). (Deleted: this adapter's per-kind table, a DICT's 2n or n
        // numbers and which kinds carry integers, and the sizing call of get_param_items.)
        std::int64_t count = 0, texts_length = 0, n_numbers = 0, n_integers = 0;
        detail::check(mojolearn_estimator_get_param_sizes(state_, key, &n_numbers, &n_integers, &texts_length),
                      "estimator_get_param_sizes");
        std::vector<double> numbers(static_cast<std::size_t>(n_numbers < 0 ? 0 : n_numbers));
        std::vector<std::int64_t> integers(static_cast<std::size_t>(n_integers < 0 ? 0 : n_integers));
        std::string texts(texts_length > 0 ? static_cast<std::size_t>(texts_length) + 1 : 0, '\0');
        detail::check(mojolearn_estimator_get_param_items(
                          state_, key, 0, numbers.empty() ? nullptr : numbers.data(),
                          static_cast<std::int64_t>(numbers.size()), integers.empty() ? nullptr : integers.data(),
                          static_cast<std::int64_t>(integers.size()), texts.empty() ? nullptr : &texts[0],
                          static_cast<std::int64_t>(texts.size()), &count, &texts_length),
                      "estimator_get_param_items");
        v.integer_ = count;
        if (v.kind_ == MOJOLEARN_VALUE_ARRAY) {
            v.array_ = std::make_shared<std::vector<double>>(std::move(numbers));
        } else {
            v.numbers_ = std::move(numbers);
        }
        if (v.kind_ == MOJOLEARN_VALUE_INTEGERS) {
            v.exact_ = std::make_shared<std::vector<std::int64_t>>(std::move(integers));
        } else if (v.kind_ == MOJOLEARN_VALUE_ESTIMATOR_LIST) {
            v.handles_ = std::move(integers);
        }
        if (v.kind_ == MOJOLEARN_VALUE_TEXTS) {
            // the items NUL-ended back to back, as the core wrote them (lane w712, deleted: the unit separators between
            // them turned into NULs here, one inside an item too); one empty item has no byte to size: its NUL
            v.text_ = texts.empty() && count > 0 ? std::string(1, '\0') : std::move(texts);
            v.has_text_ = true;
        } else if (!texts.empty()) {  // (a DICT's keys, a list's names: the same form)
            v.text_ = std::move(texts);
            v.has_text_ = true;
        }
    }

    /// One mojolearn_member_call_named whose outputs are a RESULT (call_result), under the caller's lock.
    Outputs named_result(const detail::Method &m, const Input &X, const Input &y, const Input &w,
                         const Keywords &keywords, std::initializer_list<detail::Named> extra = {},
                         double *value_out = nullptr) {
        const detail::Pack kw = detail::pack(keywords, extra);
        const bool fit = m.op == MOJOLEARN_OP_FIT;
        // a FIT through this call: the flags' query field is the method's *fit_output (capi/mojolearn_core.h ABI 10);
        // ABI 15: it asks for its warnings (MOJOLEARN_CALL_NOTICES; MOJOLEARN_NOTICED is success, read below)
        const std::int64_t flags = fit ? m.fit_output | MOJOLEARN_CALL_NOTICES : detail::query_flags(m);
        double value = std::numeric_limits<double>::quiet_NaN();
        // lane mrun-g1: the keyword arrays (Keywords::array) in the call's ARRAY BLOCK (detail::ArrayBlock, the one
        // builder; audit of lane behind-c-a: was this function's own copy of it); none: no block, as before
        const detail::ArrayBlock block(keywords);
        detail::ResultGuard kept;
        call_named(m.op, flags, X, y, w, kw, block, detail::DstBlock{}, &value, &kept.handle);  // (the one C call)
        if (fit) read_notices();  // reached only after the fit succeeded
        if (value_out != nullptr) *value_out = value;
        // (lane fields-form: the RESULT's one read serves its fields and its "@result_class" form field)
        const detail::ResultRead read = kept.handle != 0 ? detail::read_whole(kept.handle) : detail::ResultRead();
        Outputs out = kept.handle != 0 ? detail::read_result(read, false) : Outputs();
        if (fit && kept.handle != 0) {
            // core-forms B2: a fit's result object names its Python class in "@result_class" (a form field, listed after
            // the public fields by the one read): kept as an entry of that name, no call of its own
            std::string cls = read.text("@result_class");
            if (!cls.empty()) {
                Outputs::Entry e;
                e.name = "@result_class";
                e.kind = MOJOLEARN_OUTPUT_KIND_DATA;
                e.present = true;
                e.is_text = true;
                e.texts.push_back(cls);
                e.text = std::move(cls);
                out.entries_.push_back(std::move(e));
            }
        }
        return out;
    }

    template <class T>
    static T one(const Matrix<T> &m, const char *name) {
        if (m.size() != 1) {
            throw Error("ValueError: mojolearn: " + std::string(name) + " holds " + std::to_string(m.size()) +
                        " values, not one");
        }
        return m[0];
    }

    /// The values of a TEXT answer. A missing text (MOJOLEARN_TEXT_NA: a missing category of an encoder's column of
    /// texts) stays the one-byte string "\xff", which is no valid UTF-8 and so equals no text.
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

    /// A whole attribute's bytes as stored (dst_dtype -1): a TEXT attribute is rows 1 x cols = its byte count, every
    /// NUL included (capi/mojolearn_core.h MOJOLEARN_DTYPE_TEXT). Under the caller's lock.
    std::string read_raw(const char *name) {
        std::int64_t rows = 0, cols = 0, dtype = 0;
        detail::check(mojolearn_estimator_attribute(estimator_, state_, name, nullptr, 0, -1, &rows, &cols, &dtype),
                      "attribute");
        const std::int64_t bytes = detail::checked_count(detail::checked_count(rows, cols), detail::element_size(dtype));
        std::string raw(static_cast<std::size_t>(bytes), '\0');
        if (bytes > 0) {
            detail::check(mojolearn_estimator_attribute(estimator_, state_, name, &raw[0], bytes, -1, &rows, &cols,
                                                        &dtype),
                          "attribute");
        }
        return raw;
    }

    /// The fit itself, under the caller's lock. A SUCCESSFUL FIT (flags 0) replaces the labels of the fit before: after
    /// a fit on labels it keeps their dtype, and after one on TEXT labels it reads classes_ ONCE (classes_text()); a
    /// successful PARTIAL fit on labels reads them only when the model has none of that dtype yet (its first call's
    /// classes hold for the next ones); a refused fit changes nothing here. `extra`: the method arguments that travel as
    /// keywords (a partial fit's `classes`, exog, lengths: Python's classes= / exog= ...), joined to the keywords' pack
    /// (nothing copied).
    void fit_raw(const detail::Method &m, const Input &X, const Input &y, const Input &w, const Keywords &keywords,
                 std::int64_t flags, const Output *dst, std::initializer_list<detail::Named> extra = {}) {
        const detail::Pack kw = detail::pack(keywords, extra);
        // lane behind-c-a (E1): EVERY fit and partial step is ONE mojolearn_member_call_named: op FIT or PARTIAL_FIT, the
        // fit output's operation in the query field with its dst, y as the caller holds it (routed by the core), its
        // word marking a matrix y (y_fit_word), the keywords (ESTIMATOR / TREE / BYTES values through handles) and the
        // fit's keyword arrays in the array block. ABI 15: it asks for its warnings (MOJOLEARN_CALL_NOTICES:
        // MOJOLEARN_NOTICED is success, read by read_notices below). (Deleted: mojolearn_member_fit and the choice of the
        // named call by the keyword arrays and Pack::takes_handles; given_word, mojolearn_member_fit's classes word.)
        const bool partial = (flags & MOJOLEARN_QUERY_MASK) == MOJOLEARN_OP_PARTIAL_FIT;
        const std::int64_t op = partial ? MOJOLEARN_OP_PARTIAL_FIT : MOJOLEARN_OP_FIT;
        const std::int64_t call_flags = (dst != nullptr ? m.fit_output : 0) | MOJOLEARN_CALL_NOTICES;
        // the fit's keyword arrays (detail::ArrayBlock, the one builder: each Input's own rank and extents; a SparseMatrix
        // or a Table, eval_set's X, rank 2 [rows, cols] as Input gives it). (Audit of lane behind-c-a: was this
        // function's own copy, whose rank was guessed from the width, "cols > 1 ? 2 : 1": an n x 1 matrix went as a
        // vector and a rank-3 array as a matrix; Rust's ArrayBlock takes the rank as stated, lane last-g1.)
        const detail::ArrayBlock block(keywords);
        void *dsts[1] = {dst != nullptr ? dst->data() : nullptr};
        const std::int64_t ranks[1] = {2};
        const std::int64_t shape[2] = {dst != nullptr ? dst->rows() : 0, dst != nullptr ? dst->cols() : 0};
        const std::int64_t *shapes[1] = {shape};
        const std::int64_t dtypes[1] = {dst != nullptr ? dst->dtype() : 0};
        // (lane adopt-go-cpp: the one C call, call_named; no RESULT asked, as before: a result-object fit's fields are
        // asked by the callers that read them, call_result)
        call_named(op, call_flags, X, y, w, kw, block,
                   dst != nullptr ? detail::DstBlock{1, dsts, ranks, shapes, dtypes} : detail::DstBlock{}, nullptr,
                   nullptr);
        // reached only after the fit succeeded (ABI 14: the labels are the core's; nothing kept here)
        read_notices();
    }

    /// ASK (the two-call protocol, capi/mojolearn_core.h mojolearn_member_outputs): the rows and columns of `op`'s output
    /// for this call's flags (its query + 1, MOJOLEARN_SIZE_FIT_OUTPUT of a fit output's ask), X as the call passes it
    /// (ask_form: a strided X by its descriptor) and `targets` y columns.
    /// A method WITHOUT X (a label transformer's transform(y) / fit_transform(y)) asks with y's rows, which the core
    /// sizes it by (core/member_host_door.mojo `member_host_outputs_sized`, `label_sized`) or refuses in words
    /// (audit-a3-cpp: X's absent rows, 0, were asked). Under the caller's lock.
    detail::Extent output_extent(std::int64_t op, std::int64_t flags, const Input &X, const Input &y,
                                 std::int64_t n_keywords, bool keepable = true) {
        // ABI 14 (lane adapters2; core-labels-out rows 5, 7): THE PRESENTED FORM, asked with the call's own arguments
        // (lane behind-c-a, E2: call_form, mojolearn_member_call_form; a FIT op with its fit output in the query field
        // is the fit-output ask): rows and columns; an output the core answers in a RESULT (TEXT labels) is refused
        // here in words: its form is the model's predict_text / call_labels
        std::int64_t form[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const auto check = call_form(op, flags, X, y, n_keywords, form, keepable);
        if (form[7] == MOJOLEARN_CALL_FORM_RESULT && form[3] == 2 && form[1] == 0 && form[0] > 0 &&
            form[2] != MOJOLEARN_DTYPE_TEXT) {
            // parity-api (2026-12-09): a ZERO-WIDTH output (MOJOLEARN_COLS_ZERO_WIDTH: rank 2, extents (rows, 0)): a
            // Matrix of rows x 0, the call made by `invoke` without a dst
            return detail::Extent{form[0], 0, form[2]};
        }
        if (form[7] == MOJOLEARN_CALL_FORM_RESULT && form[2] != MOJOLEARN_DTYPE_TEXT) {
            // lane fix-round2b, audit: an answer the call's keywords size (the spherical transforms' pairs=true) asked
            // WITH keywords, one whose width only the fit decides, or a CSR matrix, formed so by the core: call_rows,
            // call_rows_any and fit_output read the call's RESULT
            return detail::Extent{form[0], form[1], form[2], true};
        }
        if (form[7] == MOJOLEARN_CALL_FORM_RESULT) {
            throw Error("TypeError: mojolearn: this " + std::string(estimator_) +
                        " output is texts, which no Matrix of numbers holds: read a classifier's labels with the "
                        "method's text form (predict_text), an encoder's categories from categories_()");
        }
        return detail::Extent{form[0], form[1], form[2], false, check};
    }

    /// THE ONE C CALL OF A MODEL'S METHODS (lane adopt-go-cpp, the call side collapsed as the Rust adapter's
    /// Estimator::invoke: lane behind-c-a left eight copies of this call, in fit_raw, invoke, call_list's RESULT form,
    /// list_into, call_pair, named_result, call_names and call_admit, each repeating the X view, the y word, the
    /// arguments and the error rule; they make their pack, block and dsts and call this): ONE
    /// mojolearn_member_call_named with op, flags, X as it passes (detail::XView: a rank-3 X as its strided descriptor),
    /// y (a fit's or a partial step's with its one y word, y_fit_word; any other call's as given; a given empty y a
    /// non-NULL pointer, Input::block_data), the weights, the keywords `kw`, the array `block`, the dst block `dst`, `value` and
    /// `result` (NULL: no RESULT asked). A call asking its warnings (MOJOLEARN_CALL_NOTICES) takes MOJOLEARN_NOTICED as
    /// success (noticed); any other non-zero answer throws the core's refusal, its text read before any other C call on
    /// this thread (a ResultGuard the caller declared before this call frees a kept RESULT after it). Nothing is
    /// allocated here. Under the caller's lock.
    void call_named(std::int64_t op, std::int64_t flags, const Input &X, const Input &y, const Input &w,
                    const detail::Pack &kw, const detail::ArrayBlock &block, const detail::DstBlock &dst, double *value,
                    std::int64_t *result) {
        const detail::XView x(X);
        const detail::WView wv(w);  // lane w39-owners: a matrix sample_weight described with its shape
        const bool fitting = op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT;
        // The check word belongs to this invocation's destination.
        const bool kept = (flags & MOJOLEARN_CALL_KEEP_FORM) != 0;
        const std::int64_t rc = mojolearn_member_call_named(
            family_, state_, op, x.data, X.rows(), X.cols(), x.dtype, y.block_data(), y.rows(), y.cols(),
            fitting ? y_fit_word(y) : y.dtype(), wv.data, wv.len, wv.dtype, kw.size(), kw.keys(), kw.kinds(),
            kw.numbers(), kw.integers(), kw.texts(), kw.tuples(), kw.handles(), block.size(), block.keys(), block.ptrs(),
            block.ranks(), block.shapes(), block.dtypes(), dst.n, dst.data, dst.ranks, dst.shapes, dst.dtypes,
            flags, value, result);
        // (the kept presented forms go stale after a call that may change a state; no C call before the refusal read;
        // lane predict-cache: call_into's MOJOLEARN_CALL_CHECK_DST is no such word, it marked every call_into stale)
        if ((!kept && (flags & ~MOJOLEARN_CALL_CHECK_DST) != 0) || !detail::plain_query_op(op) ||
            rc == MOJOLEARN_FORM_STALE) own_changed();
        if (!fitting || noticed(rc, flags) == 0) {
            detail::check(noticed(rc, flags), "call");
            return;
        }
        // a refused fit: the refusal's text is read first (check), then the warnings its members gave before it are
        // kept (warnings()): the state's mask carries MOJOLEARN_CALL_NOTICES while it holds some
        try {
            detail::check(rc, "call");
        } catch (...) {
            std::int64_t mask = 0;
            warnings_.clear();
            if (mojolearn_member_capabilities(family_, state_, &mask, nullptr, nullptr) == 0 &&
                (mask & MOJOLEARN_CALL_NOTICES) != 0) {
                read_notices();
                report_warnings();  // (and given to the warning handler, as a fit's that returned)
            }
            throw;
        }
    }

    /// ONE CALL into one output buffer for every rows method (lane behind-c-a, E1; deleted: mojolearn_member_call for a
    /// call with no keywords and X given, the choice between the two): call_named with the method's query (or-ed with
    /// `check_dst`, MOJOLEARN_CALL_CHECK_DST from call_into), the call's keyword arrays in its array block, each with its
    /// own rank, extents and dtype as the Input holds them, and the one dst on the stack.
    void invoke(const detail::Method &m, const Input &X, const Input &y, const Input &w, void *dst, std::int64_t rows,
                std::int64_t cols, std::int64_t dst_dtype, const Keywords &keywords, double *value,
                std::initializer_list<detail::Named> extra = {}, std::int64_t check_dst = 0) {
        // parity-api (2026-12-09): a ZERO-WIDTH output (rows x 0, scikit-learn's (n, 0); `output_extent` answers cols 0
        // for it, and no other output of this header has 0 columns) has no dst a C call can express (a dst of cols 0 is a
        // vector): it is called with n_dst 0, which checks the state and X in the core's words and keeps a rows x 0
        // RESULT field the guard frees. One compare for every other call
        const bool zero_width = rows > 0 && cols == 0 && value == nullptr;
        const detail::ArrayBlock block(keywords);  // (the one builder; none: nothing allocated)
        const detail::Pack kw = detail::pack(keywords, extra);
        void *dsts[1] = {dst};
        const std::int64_t shape[2] = {rows, cols};
        const std::int64_t *shapes[1] = {shape};
        const std::int64_t ranks[1] = {m.rank == 1 ? 1 : 2};
        const std::int64_t dtypes[1] = {dst_dtype};
        const detail::DstBlock one{1, dsts, ranks, shapes, dtypes};
        // A method of this pass keeps no RESULT; one it keeps anyway is freed by the guard AFTER a refusal's text was
        // read (detail::check builds the Error before the guard's destructor makes another C call on this thread).
        detail::ResultGuard kept;
        call_named(m.op, detail::query_flags(m) | check_dst, X, y, w, kw, block,
                   dst != nullptr && !zero_width ? one : detail::DstBlock{}, value, &kept.handle);
    }

    /// The fit's warnings (capi/mojolearn_core.h mojolearn_estimator_notice), read after a SUCCESSFUL fit, under the
    /// fit's lock. A notice read never fails that fit: a state that keeps no notices answers count 0
    /// (capi/mojolearn_core_capi.mojo mojolearn_estimator_notice: no MOJOLEARN_CAN_NOTICES, index -1 answers 0 and no
    /// member is called), and any refusal of a read is taken as "no more warnings" (the warnings read before it are
    /// kept), never thrown.
    void read_notices() {
        warnings_.clear();
        std::int64_t count = 0;
        if (mojolearn_estimator_notice(family_, state_, -1, nullptr, 0, nullptr, nullptr, &count) != 0 || count <= 0) {
            return;
        }
        warnings_.reserve(static_cast<std::size_t>(count));
        detail::read_warnings(warnings_, count,
                              [&](std::int64_t i, auto buf, std::int64_t cap, std::int64_t *n, std::int64_t *category) {
                                  return mojolearn_estimator_notice(family_, state_, i, buf, cap, n, category, nullptr);
                              });
    }

    /// The warning handler over the last fit's warnings, AFTER the process lock is released (a handler may use other
    /// models of the family).
    void report_warnings() const { detail::report(warnings_); }

    std::int64_t family_ = -1;
    std::int64_t state_ = 0;
    const char *estimator_ = "";
    std::vector<Warning> warnings_;
    detail::Lent lent_;  // ABI 11: the buffers lent to this state (shared, no copy), released after its free

    /// One presented form call_form kept: its key (state, op, flags, X rows, cols, dtype, three rank-3 extents, keyword
    /// count), the form_generation it was asked at and the core's eight words.
    struct KeptForm {
        static constexpr std::size_t words = 9;
        std::int64_t key[words];
        std::uint64_t generation;
        std::int64_t form[8];
        std::int64_t check;
    };
    std::array<KeptForm, 4> forms_{};  // (a model's few plain methods at their few X shapes)
    std::size_t n_forms_ = 0;
    std::size_t form_next_ = 0;
    // lane predict-cache: the last call_form answer came from forms_: the next call_named passes
    // MOJOLEARN_CALL_CHECK_DST (the core refuses a dst of other extents before writing) and, refused, drops forms_

    // audit predict-cache: a call of this model that may change its state ran: ITS kept forms dropped (never another
    // model's). Under the caller's lock
    void own_changed() noexcept {
        n_forms_ = 0;
        form_next_ = 0;
    }

protected:
    // lane adapt2 (nn2b2 W1, offer.held_arrays): the arrays the construction KEEPS (an optimizer's params), the caller's
    // own buffers viewed (the core writes them in place at every step); handed once to the hidden delivering method right
    // after NEW (bind_held) and passed as every "held" array of a later call (held()). Never copied.
    std::vector<Input> held_;

    /// The held arrays (the construction's), passed in place of a method's "held" array.
    const std::vector<Input> &held() const noexcept { return held_; }

    /// ANOTHER model's held arrays (adapters4, genfix4 G4-2, the manifest's "held_by": GradScaler::step's optimizer
    /// passes its own params first in the block); none for a model that keeps none (the core then refuses in its
    /// words). The caller's own buffers, nothing copied.
    static const std::vector<Input> &held_of(const Model &other) noexcept { return other.held_; }

    /// The construction's array block of kept arrays (ABI 14, one-call construction): each under "" (the declared
    /// order of the delivering method's block). (Deleted: bind_held, the second call that bound them.)
    static std::vector<std::pair<std::string, Input>> held_block(const std::vector<Input> &arrays) {
        std::vector<std::pair<std::string, Input>> block;
        block.reserve(arrays.size());
        for (const Input &a : arrays) block.emplace_back(std::string(), a);  // driver-loop: over the kept arrays (once)
        return block;
    }

    /// lane adapt2 (nn2b2 W2, attribute "param"): the attribute IS the construction value (get_params()[name], the
    /// record): no fitted read.
    Value param_attribute(const char *name) { return get_param(name); }

    /// An OPTIONAL list attribute (ABI 14, lane adapters2; core-labels-out row 9: the core's MOJOLEARN_PRESENT_OPTIONAL
    /// form, the manifest's "none_sentinel": OneHotEncoder.drop_idx_): each item std::nullopt (MOJOLEARN_DTYPE_NONE:
    /// Python's None) or its integer; an attribute that is None (MOJOLEARN_PRESENT_NONE) is std::nullopt as a whole.
    /// (Deleted: the sentinel comparison this runtime made.)
    std::optional<std::vector<std::optional<std::int64_t>>> optional_attribute(const char *name) {
        require();
        std::int64_t form[6] = {0, 0, 0, 0, 0, 0};
        detail::check(mojolearn_estimator_attribute_form(estimator_, state_, name, form), "estimator_attribute_form");
        if (form[0] == MOJOLEARN_PRESENT_NONE) return std::nullopt;
        std::int64_t items = 0;
        detail::check(mojolearn_estimator_attribute_items(estimator_, state_, name, &items), "estimator_attribute_items");
        std::vector<std::optional<std::int64_t>> out(static_cast<std::size_t>(items < 0 ? 0 : items));
        for (std::int64_t k = 0; k < items; ++k) {  // driver-loop: over the attribute's items (once per read)
            std::int64_t rows = 0, cols = 0, dtype = 0, cell = 0;
            detail::check(mojolearn_estimator_attribute_item(estimator_, state_, name, k, nullptr, 0, -1, &rows, &cols,
                                                             &dtype),
                          "estimator_attribute_item");
            if (dtype == MOJOLEARN_DTYPE_NONE) continue;
            detail::check(mojolearn_estimator_attribute_item(estimator_, state_, name, k, &cell, 8, MOJOLEARN_DTYPE_I64,
                                                             &rows, &cols, &dtype),
                          "estimator_attribute_item");
            out[static_cast<std::size_t>(k)] = cell;
        }
        return out;
    }
};

inline Value::Value(const Model &model) : kind_(MOJOLEARN_VALUE_ESTIMATOR), integer_(model.handle()) {
    for (const auto &held : model.lent_) nested_lent_.push_back(held.second);
}

inline Nested::Nested(const Model &model) : handle(model.handle()) {
    for (const auto &held : model.lent_) lent.push_back(held.second);
}

inline Nested::Nested(std::string item_name, const Model &model)
    : name(std::move(item_name)), handle(model.handle()) {
    for (const auto &held : model.lent_) lent.push_back(held.second);
}

/// Any estimator by its Python class name, with its parameters by name: the dynamic form of the generated classes
/// (estimators.hpp). Its methods are found by name ONCE per method name per model (mojolearn_estimator_method and
/// _method_output) and kept: the core's answer is a fact of the schema.
class Estimator : public Model {
public:
    explicit Estimator(std::string name, const Keywords &params = Keywords()) : name_(std::move(name)) {
        create(detail::name_c(name_, "an estimator's name"), detail::pack(params, {}, true));  // ARRAY / INTEGERS values lent (ABI 11)
    }

    /// A model made from ANOTHER FRAMEWORK's model description (mojolearn_estimator_new_framework): framework
    /// "parsnip" (tidymodels: model "logistic_reg", mode "classification"; parsnip's main arguments by parsnip's names
    /// and set_engine()'s by the estimator's, in `params`). The core chooses the estimator and converts the arguments.
    static Estimator from_framework(const char *framework, const char *model, const char *mode,
                                    const Keywords &params = Keywords()) {
        return Estimator(detail::made_by(framework, model, mode, params));
    }

    /// A model made by a named constructor "<Class>.<method>" (SCVI.load, ...) or any class name, from `params`
    /// (mojolearn_estimator_new_with_handles): its class the core answers for the state it made.
    static Estimator by_entry(const char *entry, const Keywords &params = Keywords()) {
        return Estimator(detail::made_by(nullptr, entry, nullptr, params));
    }

    // A move takes the name string (and the methods read) too: both models point at their own one again (the moved-from
    // one is empty).
    Estimator(Estimator &&other) noexcept
        : Model(std::move(other)), name_(std::move(other.name_)), methods_(std::move(other.methods_)) {
        rebind(name_.c_str());
        other.rebind(other.name_.c_str());
    }

    Estimator &operator=(Estimator &&other) noexcept {
        if (this != &other) {
            Model::operator=(std::move(other));
            name_ = std::move(other.name_);
            methods_ = std::move(other.methods_);
            rebind(name_.c_str());
            other.rebind(other.name_.c_str());
        }
        return *this;
    }

    /// fit(X, y, sample_weight, keywords): y as given; a y the estimator's fit does not read is ignored by the core
    /// (scikit-learn's y=None). (lane thin8-g1: the adapter's test of the method's inputs deleted, capi-root2 J1)
    Estimator &fit(const Input &X, const Input &y = Input(), const Input &sample_weight = Input(),
                   const Keywords &keywords = Keywords()) {
        fit_with(method("fit"), X, y, sample_weight, keywords);
        return *this;
    }

    /// A method answering rows (predict, transform, predict_proba, ...) by its Python name, as a Matrix of T, of the
    /// size the core answers for the call (a query method such as predict_log_proba by the core's rule). A classifier
    /// fitted on text labels answers the class index (into classes_text()) from predict: see call_text.
    template <class T = double>
    Matrix<T> call(const char *method_name, const Input &X, const Keywords &keywords = Keywords()) {
        return call_rows<T>(method(method_name), X, keywords);
    }

    /// A labels method (predict) of a classifier fitted on TEXT labels, by its Python name: the texts, one per row (of a
    /// fit on several outputs rows() x cols() of them, row by row).
    LabelMatrix call_text(const char *method_name, const Input &X, const Keywords &keywords = Keywords()) {
        return call_labels(method(method_name), X, keywords);
    }

    /// A method answering one number (score) by its Python name.
    double call_number(const char *method_name, const Input &X, const Input &y = Input(),
                       const Input &sample_weight = Input(), const Keywords &keywords = Keywords()) {
        return call_scalar(method(method_name), X, y, sample_weight, keywords);
    }

    /// A method whose outputs are a RESULT (a splitter's split, radius_neighbors, get_n_splits, ...) by its Python
    /// name, X and y as the method takes them (absent: a method without X): every output by name.
    Outputs call_outputs(const char *method_name, const Input &X = Input(), const Input &y = Input(),
                         const Keywords &keywords = Keywords()) {
        return call_result(method(method_name), X, y, keywords);
    }

    /// THE DYNAMIC CALL (lane mrun-g1: the conformance runner's member cases replay through it): method `method_name`
    /// by its Python name with X, y and sample_weight as the method takes them (absent: not given) and its keywords
    /// (Keywords::array: the arrays the method takes by name, in the call's array block). A plain fit (no keyword
    /// arrays, no fit output) or a partial fit is fit_with and answers no outputs; every other call asks the core for a
    /// RESULT and answers its outputs by name, `value` the call's number (a score; NaN when it gives none).
    Outputs call_member(const char *method_name, const Input &X, const Input &y, const Input &sample_weight,
                        const Keywords &keywords, double &value) {
        const detail::Method m = method(method_name);
        value = std::numeric_limits<double>::quiet_NaN();
        // (lane adopt-go-cpp, core-forms B2: a plain fit is call_result's one call too, with a RESULT asked, so a fit
        // whose schema states Python's result object, STL.fit's DecomposeResult, answers its fields; any other fit
        // keeps none. Deleted: the plain fit's detour through fit_with, which asked no RESULT.)
        if (m.op == MOJOLEARN_OP_PARTIAL_FIT) {
            fit_with(m, X, y, sample_weight, keywords, MOJOLEARN_OP_PARTIAL_FIT);
            return Outputs();
        }
        return call_result(m, X, y, sample_weight, keywords, {}, &value);
    }

    /// A model of a state the core minted for the caller (a clone, a model file, a handle-valued attribute's item), as
    /// the class the Adopted names.
    explicit Estimator(detail::Adopted adopted) : name_(adopted.estimator) { adopt(std::move(adopted), name_.c_str()); }

private:
    /// The core's words of `method_name` for this estimator: read ONCE per method name and kept (lane adapters-cost:
    /// was two C lookups by name, mojolearn_estimator_method and _method_output, on every call). A refusal is not kept
    /// (the next call asks again and is refused again, in the core's words). A model has few methods: a short list.
    detail::Method method(const char *method_name) {
        const std::string_view wanted(method_name);
        for (const auto &known : methods_) {
            if (known.first == wanted) return known.second;
        }
        const detail::Method m = detail::method_of(name_.c_str(), method_name);
        methods_.emplace_back(std::string(wanted), m);
        return m;
    }

    std::string name_;
    std::vector<std::pair<std::string, detail::Method>> methods_;
};

inline std::vector<detail::Adopted> Model::adopted_states(const detail::ResultRead &read, const std::string &field) {
    // fields `field` (one NEW state handle, or one per item) and "family", int64, the same rank. Lane fields-form: their
    // rank, extents and stored words from the RESULT's one read (no call; was a shape call and two get calls); a field
    // the read does not list, or not stored as int64, read by name and converted by the core as before
    const std::int64_t result = read.handle;
    std::vector<detail::Adopted> states;
    const std::int64_t at = read.index_of(field), fam = read.index_of("family");
    std::int64_t rank = 0;
    std::int64_t shape[MOJOLEARN_FUNCTION_RANK_MAX] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (at >= 0) {
        rank = read.at(at)[2];
        for (int a = 0; a < 8; ++a) shape[a] = read.at(at)[3 + a];
    } else {
        detail::check(mojolearn_result_shape(result, field.c_str(), &rank, shape), "result_shape");
    }
    const std::int64_t n = rank == 0 ? 1 : shape[0];
    std::vector<std::int64_t> handles(static_cast<std::size_t>(n < 0 ? 0 : n)), families(handles.size());
    std::int64_t rows = 0, cols = 0, dtype = 0;
    const std::int64_t bytes = static_cast<std::int64_t>(handles.size() * sizeof(std::int64_t));
    if (bytes > 0) {
        // both fields first (a state is freed by its family and handle), then every handle owned at once: EVERY
        // HANDLE IS A NEW STATE THE CALLER OWNS, so any later refusal frees each one (detail::Adopted). The one
        // allocation is made BEFORE the handles are read (audit-a3-cpp: a bad_alloc after the reads leaked them);
        // a refused read of the RESULT just minted leaves its states unfreeable here (no family word to free them
        // by): a core defect if it ever happens, never a path of a working library.
        states.reserve(handles.size());
        const auto words = [&](std::int64_t k, const char *name, std::int64_t *dst) {
            if (k >= 0 && read.at(k)[1] == MOJOLEARN_DTYPE_I64 && read.at(k)[11] == bytes) {
                read.copy_to(k, dst, bytes);
                return;
            }
            detail::check(mojolearn_result_get(result, name, dst, bytes, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype),
                          "result_get");
        };
        words(at, field.c_str(), handles.data());
        words(fam, "family", families.data());
        for (std::size_t k = 0; k < handles.size(); ++k) {
            states.emplace_back(std::string(), families[k], handles[k], true);
        }
        // ABI 11: each state's class as the core keeps it (mojolearn_estimator_class), read once per item under the
        // same lock; every state is owned already, so a refused read frees them all (the Adopteds)
        for (detail::Adopted &a : states) a.estimator = detail::state_class(a.state);
    }
    // ABI 11 (decision (q)): a handed-out state is a clone of a nested state, which may borrow the buffers lent to this
    // model (its own and its nested models'): each holds a share of them (shared pointers, once per item)
    for (detail::Adopted &a : states) a.lent = lent_;
    return states;
}

inline std::vector<Estimator> Model::estimators_attribute(const char *name) {
    require();
    std::vector<detail::Adopted> states;
    {
        detail::ResultGuard kept;
        detail::check(mojolearn_estimator_result(state_, name, &kept.handle), "estimator_result");
        // (lane w646b audit: the handles' field is the one "@handles" names, else the attribute's own, as present()
        // and Rust's attr reads take it; was the attribute's own name only)
        const detail::ResultRead read = detail::read_whole(kept.handle);
        std::string handles = read.text("@handles");
        if (handles.empty()) handles = name;
        states = adopted_states(read, handles);
    }
    std::vector<Estimator> out;
    out.reserve(states.size());
    for (std::size_t k = 0; k < states.size(); ++k) out.emplace_back(std::move(states[k]));
    return out;
}

inline std::optional<Estimator> Model::estimator_attribute(const char *name) {
    require();
    // (lane w660: Go's attributeEstimator, runtime_forms.go: Python's None first, then the one RESULT read)
    std::int64_t form[6] = {0, 0, 0, 0, 0, 0};
    detail::check(mojolearn_estimator_attribute_form(estimator_, state_, name, form), "estimator_attribute_form");
    if (form[0] == MOJOLEARN_PRESENT_NONE) return std::nullopt;
    std::vector<Estimator> models = estimators_attribute(name);  // (each owned: any not returned is freed here)
    if (models.empty()) return std::nullopt;
    if (models.size() != 1) {
        throw Error("TypeError: mojolearn: " + std::string(name) + " holds " + std::to_string(models.size()) +
                    " estimators, not one");
    }
    return std::optional<Estimator>(std::move(models[0]));
}

template <class K>
inline std::map<K, Estimator> Model::keyed_states(const char *name) {
    require();
    std::vector<detail::Adopted> states;
    std::vector<K> keys;
    {
        // lane adopt-go-cpp (core-forms B1): ONE mojolearn_estimator_present, the NAMED_STATES form: the new states in
        // the field "@handles" names and their keys, numbers in "@keys" and texts in the field "@names" names. (Was: the
        // keys attribute read, then estimators_attribute's read: two reads; then a number parsed from its text here.)
        detail::ResultGuard kept;
        // (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_present_read: "@handles" /
        // "@names" among its form fields, the states and the names field copied from it; was present, then two calls
        // per form word, three for the states and two for the names)
        const detail::ResultRead read = detail::read_with(
            &kept.handle, "estimator_present",
            [&](std::int64_t *f, std::int64_t *w, std::int64_t nf, char *nm, std::int64_t nb) {
                return mojolearn_estimator_present_read(state_, name, &kept.handle, f, w, nf, nm, nb);
            });
        std::string handles = read.text("@handles");
        const std::string names = read.text("@names");
        if (handles.empty()) handles = name;
        states = adopted_states(read, handles);
        // the one field alone, once (never the whole RESULT through read_result, which would take the states a second time)
        if constexpr (std::is_same_v<K, std::string>) {
            keys = detail::read_texts(read, names);
        } else {
            const std::int64_t k = read.index_of("@keys");
            if (k >= 0 && read.at(k)[1] == MOJOLEARN_DTYPE_F64) {
                if constexpr (std::is_integral_v<K>) {
                    throw Error("TypeError: mojolearn: " + std::string(name) + " has keys that are not whole numbers");
                }
                std::vector<double> numbers(static_cast<std::size_t>(std::max<std::int64_t>(read.at(k)[11], 0) / 8));
                if (!numbers.empty()) read.copy_to(k, numbers.data(), read.at(k)[11]);
                keys.assign(numbers.begin(), numbers.end());
            } else {
                const std::vector<std::int64_t> whole = detail::read_words(read, "@keys");
                keys.reserve(whole.size());
                for (const std::int64_t v : whole) keys.push_back(static_cast<K>(v));  // small-loop(the dict's keys)
            }
        }
    }
    if (keys.size() != states.size()) {
        throw Error("RuntimeError: mojolearn: " + std::string(name) + " answered " + std::to_string(states.size()) +
                    " models for " + std::to_string(keys.size()) + " keys");
    }
    std::map<K, Estimator> out;
    for (std::size_t k = 0; k < keys.size(); ++k) {  // small-loop(the dict's entries)
        out.emplace(std::move(keys[k]), Estimator(std::move(states[k])));
    }
    return out;
}

inline std::vector<Estimator> Outputs::take_models(std::string_view name) {
    Entry *found = nullptr;
    for (Entry &e : entries_) {
        if (e.name == name) found = &e;
    }
    if (found == nullptr) throw Error("KeyError: mojolearn: no output '" + std::string(name) + "'");
    std::vector<Estimator> out;
    if (!found->states) return out;
    // the states were owned when the RESULT was read (detail::read_result); each becomes a model here, outside the call's
    // lock (a model's adoption reads its classes_ under its own), and one not yet taken stays owned by the entry
    std::vector<detail::Adopted> &states = *found->states;
    out.reserve(states.size());
    for (detail::Adopted &a : states) {
        if (a.state != 0) out.emplace_back(std::move(a));
    }
    found->states.reset();
    return out;
}

template <class M>
M Outputs::take_model(std::string_view name) {
    Entry *found = nullptr;
    for (Entry &e : entries_) {  // (the call's few outputs, once per call)
        if (e.name == name) found = &e;
    }
    if (found == nullptr) throw Error("KeyError: mojolearn: no output '" + std::string(name) + "'");
    if (!found->states || found->states->size() != 1 || (*found->states)[0].state == 0) {
        throw Error("RuntimeError: mojolearn: output '" + std::string(name) + "' holds no single new state");
    }
    // moved out of the entry (its slot then holds 0, so the entry frees nothing): owned by `adopted` until the model
    // takes it; a refusal of the model's adoption (another class) frees it with `adopted`
    detail::Adopted adopted = std::move((*found->states)[0]);
    found->states.reset();
    return M(std::move(adopted));
}

// ---- model files (capi/mojolearn_core.h "MODEL FILES", ABI 10) ----------------------------------------------------------

namespace detail {

/// The estimator class a model file must hold: the one given, else M's own (a generated class), else none (an
/// Estimator takes the file's class as the core answers it: ABI 11, mojolearn_estimator_class). A generated class whose
/// manifest says the core serves no model file for it (has_model_file false) has no load: refused at compile time.
template <class M>
std::string load_class(std::string given) {
    static_assert(loadable<M>(), "mojolearn::load: the core serves no model file for this estimator class (the "
                                 "manifest's model_file is false); save_blob() keeps the block form (SavedModel)");
    if constexpr (has_python_class<M>::value) {
        if (given.empty()) given = M::python_class;
    }
    return given;
}

/// One mojolearn_model_load_as on the library's own column, under the process lock (a load runs the member's NEW and
/// IMPORT of a kind not known before the call: capi/mojolearn_core.h "THREADS"), then the state's class read once
/// under the same lock. ABI 14 (core-state row 21): a file of another class than `expected` (when given) is refused
/// by the core in its words.
inline Adopted load_state(const void *bytes, std::int64_t length, const std::string &expected) {
    check_library();
    Adopted loaded;
    std::int64_t family = -1, state = 0;  // (the core takes the process-wide lock for a load)
    check(mojolearn_model_load_as(bytes, length, MOJOLEARN_DEVICE_DEFAULT, expected.c_str(), &family, &state),
          "model_load");
    loaded = Adopted(std::string(), family, state, true);  // owned now
    loaded.estimator = state_class(state);
    loaded.loaded = true;  // ABI 15: its model reads the load's warnings once
    return loaded;
}

/// One mojolearn_state_load (ABI 14, core-state row 15: the state blob, the class expected; another class or another
/// library build refused in the core's words; the core takes the process-wide lock for it, as for a model load).
inline Adopted load_blob(const void *bytes, std::int64_t length, const std::string &expected) {
    check_library();
    Adopted loaded;
    std::int64_t family = -1, state = 0;
    // expected "": NULL, no class expected: the state is made of the class the blob holds (core-forms R15)
    check(mojolearn_state_load(bytes, length, MOJOLEARN_DEVICE_DEFAULT, expected.empty() ? nullptr : expected.c_str(),
                               &family, &state),
          "state_load");
    loaded = Adopted(std::string(), family, state, true);
    loaded.estimator = state_class(state);
    return loaded;
}

inline std::string state_class_of(const std::vector<unsigned char> &blob) {
    const void *bytes = blob.empty() ? nullptr : blob.data();
    const std::int64_t length = static_cast<std::int64_t>(blob.size());
    return answer([&](auto buf, std::int64_t cap, std::int64_t *n) { return mojolearn_state_class(bytes, length, buf, cap, n); },
                  "state_class");
}

inline std::vector<unsigned char> read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw Error("FileNotFoundError: mojolearn: no model file '" + path + "'");
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (file.bad()) throw Error("OSError: mojolearn: cannot read the model file '" + path + "'");
    return bytes;
}

} // namespace detail

/// A fitted model from model file BYTES (the Python package's save, or Model::save_bytes): the core reads and checks
/// them (its refusals in its words) and makes the state by name with the file's parameters. M: a generated class
/// (KMeans: the file must hold one), or Estimator (the file's own class, as the core answers it; `estimator`, when
/// given, must be that class).
template <class M = Estimator>
M load_bytes(const void *bytes, std::size_t length, std::string estimator = std::string()) {
    const std::string cls = detail::load_class<M>(std::move(estimator));
    return M(detail::load_state(bytes, static_cast<std::int64_t>(length), cls));
}

template <class M = Estimator>
M load_bytes(const std::vector<unsigned char> &bytes, std::string estimator = std::string()) {
    return load_bytes<M>(bytes.empty() ? nullptr : bytes.data(), bytes.size(), std::move(estimator));
}

/// A fitted model from the model file at `path` (Python's load(path); a file the Python package saved loads here).
template <class M = Estimator>
M load(const std::string &path, std::string estimator = std::string()) {
    const std::string cls = detail::load_class<M>(std::move(estimator));
    const std::vector<unsigned char> bytes = detail::read_file(path);
    return M(detail::load_state(bytes.empty() ? nullptr : bytes.data(), static_cast<std::int64_t>(bytes.size()), cls));
}

/// The format tag of model file bytes ("mojolearn-kmeans-1"), without loading (mojolearn_model_format: any thread).
inline std::string model_format(const void *bytes, std::size_t length) {
    detail::check_library();
    const auto size = static_cast<std::int64_t>(length);
    return detail::answer(
        [&](auto buf, std::int64_t cap, std::int64_t *n) { return mojolearn_model_format(bytes, size, buf, cap, n); },
        "model_format");
}

inline std::string model_format(const std::vector<unsigned char> &bytes) {
    return model_format(bytes.empty() ? nullptr : bytes.data(), bytes.size());
}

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
    Column c;
    c.device = device == MOJOLEARN_DEVICE_GPU ? "gpu" : "cpu";
    c.vendor = generated::vendor_word(vendor);  // (the manifest's vendor_codes; was a fixed table here)
    c.numeric_mode = mode == MOJOLEARN_MODE_IDENTICAL ? "identical" : "fast";
    return c;
}

// ---- the functions: called by id, outputs by name ---------------------------------------------------------------------

namespace detail {

/// lane w1325 (the schema's "stands_for" with "with"): the arrays and values of a function that go with an object given as
/// one of its arrays, by the function's names (string literals of the generated classes).
struct Beside {
    std::vector<std::pair<const char *, Input>> arrays;
    std::vector<std::pair<const char *, Value>> values;
};

/// The arrays of a call of which one or more are LISTS: a key and a view per item, in order. An item of a named list goes
/// under "<list>.<name>", one named "" under the list's key alone (Python's positional resample(*arrays)); an absent
/// item (Input(): Python's None) is sent as Input::none_item, so the core refuses or takes it in the list's words.
class ArrayList {
public:
    ArrayList &one(const char *key, const Input &array) {
        names_.push_back(key);
        arrays_.push_back(array);
        return *this;
    }
    template <class Items>
    ArrayList &list(const char *key, const Items &items) {
        reserve(items.size());
        for (const Input &item : items) one(key, item.present() ? item : Input::none_item());  // small-loop(the items)
        return *this;
    }
    template <class Items>
    ArrayList &named(const char *key, const Items &items) {
        reserve(items.size());
        for (const auto &item : items) {  // small-loop(the items)
            keys_.push_back(item.first.empty() ? std::string(key) : std::string(key) + "." + item.first);
            const Input array = item.second;
            one(keys_.back().c_str(), array.present() ? array : Input::none_item());
        }
        return *this;
    }

private:
    friend class FunctionTable;
    void reserve(std::size_t more) {
        names_.reserve(names_.size() + more);
        arrays_.reserve(arrays_.size() + more);
    }
    std::vector<const char *> names_;
    std::vector<Input> arrays_;
    std::deque<std::string> keys_;  // (a deque: a key's c_str stays put as others are added)
};

/// One public function, found ONCE by its path (a generated wrapper keeps it in a function-local static) with its
/// visible outputs' names and kinds and its thread word; then called by id (no name lookup per call).
class FunctionTable {
public:
    /// `forms` (contract K8: a flag, a handle, the core's state rows), once per call after it. (lane
    /// adapters-thin: a container output, a split output and a list output are the core's: read nested, `tree`.)
    /// (Deleted, lane behind-c-a E4: `follows`, the generated "dtype_follows" fact that made the call ask
    /// mojolearn_function_output_dtypes a second time; mojolearn_function_call_form answers a following dtype.
    /// Deleted, lane w630a: `by_key`, the outputs of one RESULT field per key, genfix4 G4-1, whose one output was
    /// read_h5ad's elements; read_h5ad answers a SingleCellData now, task L7.)
    explicit FunctionTable(const char *path, std::initializer_list<OutputForm> forms = {})
        : forms_(forms.begin(), forms.end()) {
        check_library();
        check(mojolearn_function_find(path, &id_), "function_find");
        std::int64_t n_params = 0, n_arrays = 0, n_outputs = 0, devices = 0, modes = 0, flags = 0;
        check(mojolearn_function_describe(id_, &n_params, &n_arrays, &n_outputs, &devices, &modes, &flags),
              "function_describe");
        (void)flags;  // (its MOJOLEARN_GIL_FREE word is the core's: function_run takes the process lock itself)
        names_.resize(static_cast<std::size_t>(n_outputs));
        kinds_.resize(static_cast<std::size_t>(n_outputs));
        for (std::int64_t k = 0; k < n_outputs; ++k) {
            // THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h mojolearn_function_output; answer), once per output when
            // the function is found
            std::int64_t dtype = 0, rank = 0;
            std::int64_t &kind = kinds_[static_cast<std::size_t>(k)];
            names_[static_cast<std::size_t>(k)] = answer(
                [&](auto buf, std::int64_t cap, std::int64_t *n) {
                    return mojolearn_function_output(id_, k, buf, cap, n, &kind, &dtype, &rank);
                },
                "function_output");
        }
        // (Deleted, lane behind-c-a E4: in_result_, the nested / sizes outputs resolved from the generated forms to
        // keep them out of a dst: mojolearn_function_call_form forms each output itself.)
    }

    /// ONE CALL: the present arrays by name (an absent optional one is left out), the named values; the outputs sized
    /// first (mojolearn_function_outputs), every array output of known size written by the core into its AnyArray, a
    /// data-sized one read from the RESULT by name and the RESULT freed. (The core takes the process-wide lock for the
    /// call itself, core/process_lock.mojo: nothing is held here.)
    /// `given` (ABI 11, a function parameter of the manifest's "dst_of": Python's out=): an output written into the
    /// caller's Output instead of a new array (its element count must be the core's answer for the call; its dtype is
    /// passed as the dst dtype, which the core converts to or refuses in words); that output is then present with no
    /// array of its own (the caller's holds it). A null Output is not given.
    /// ABI 11: an output of the ENTRY (sized rank -1: "ENTRY-MADE RESULTS") or with an extent known after the call (-1 on
    /// any axis, the counted one may be past the first) is kept in the RESULT, never given a dst; every field the RESULT
    /// keeps is read once (detail::read_result): a visible output by its name (a nested one with its `tree`), the rest
    /// after the visible ones. The RESULT's warnings (mojolearn_result_notice) are on the Outputs
    /// and given to the warning handler once, after the call.
    Outputs call(const char *const *names, const Input *arrays, std::size_t n_arrays, const Pack &values,
                 std::initializer_list<std::pair<const char *, const Output *>> given = {}) const {
        for (std::size_t k = 0; k < n_arrays; ++k) {  // small-loop(the function's arrays)
            if (arrays[k].beside() != nullptr) return call_beside(names, arrays, n_arrays, values, given);
        }
        Outputs result = call_locked(names, arrays, n_arrays, values, given);
        // (contract K8 rows 16, 17, 32), once per call
        if (!forms_.empty()) apply_forms(result);
        report(result.warnings_);
        return result;
    }

    /// The call of a generated wrapper: its arrays under their names, in one order; or its ArrayList.
    Outputs run(std::initializer_list<const char *> names, std::initializer_list<Input> arrays, const Pack &values,
                std::initializer_list<std::pair<const char *, const Output *>> given = {}) const {
        return call(names.begin(), arrays.begin(), arrays.size(), values, given);
    }
    Outputs run_lists(const ArrayList &arrays, const Pack &values,
                      std::initializer_list<std::pair<const char *, const Output *>> given = {}) const {
        return call(arrays.names_.data(), arrays.arrays_.data(), arrays.arrays_.size(), values, given);
    }
    /// The call of a wrapper some of whose named values the core takes among the arrays (`numbers`: an orbit's mu, one
    /// number or one for each body), whether the params struct or the keywords give them; one left unset is not sent.
    Outputs run_numbers(std::initializer_list<const char *> numbers, const ArrayList &arrays, const Keywords &params,
                        const Keywords &keywords) const {
        std::vector<const char *> keys = arrays.names_;
        std::vector<Input> inputs = arrays.arrays_;
        Pack values;
        for (const Keywords *given : {&params, &keywords}) {
            for (const auto &item : given->items()) {  // small-loop(one call's named values)
                const char *key = name_c(item.first, "a keyword's name");
                if (std::find(numbers.begin(), numbers.end(), std::string_view(item.first)) == numbers.end()) {
                    values.add(key, item.second);
                    continue;
                }
                keys.push_back(key);
                inputs.push_back(item.second.as_array());
            }
        }
        return call(keys.data(), inputs.data(), inputs.size(), values);
    }

private:
    /// lane w1325: `call` with what goes with its arrays (Beside); an argument the call gives itself stands.
    Outputs call_beside(const char *const *names, const Input *arrays, std::size_t n_arrays, const Pack &values,
                        std::initializer_list<std::pair<const char *, const Output *>> given) const {
        std::vector<const char *> keys(names, names + n_arrays);
        std::vector<Input> inputs;
        inputs.reserve(n_arrays);
        for (std::size_t k = 0; k < n_arrays; ++k) inputs.push_back(arrays[k].with_beside(nullptr));  // small-loop(the arrays)
        Pack named = values;
        for (std::size_t k = 0; k < n_arrays; ++k) {  // small-loop(as above)
            const Beside *goes = arrays[k].beside();
            if (goes == nullptr) continue;
            for (const auto &a : goes->arrays) {  // small-loop(what goes with one object)
                bool stands = false;
                for (std::size_t j = 0; j < keys.size(); ++j) {
                    stands = stands || (std::string_view(keys[j]) == a.first && inputs[j].present());
                }
                if (stands) continue;
                keys.push_back(a.first);
                inputs.push_back(a.second);
            }
            for (const auto &v : goes->values) {  // small-loop(as above)
                bool stands = false;
                for (std::int64_t j = 0; j < named.size(); ++j) stands = stands || std::string_view(named.keys()[j]) == v.first;
                if (!stands) named.add(v.first, v.second);
            }
        }
        return call(keys.data(), inputs.data(), inputs.size(), named, given);
    }

    /// An output's one word (its number, or the first element of its array): a flag or a handle.
    static std::int64_t first_word(const Outputs::Entry &e) {
        // an int64 word is read exactly (a handle above 2^53 does not survive a double)
        if (e.array.dtype() == MOJOLEARN_DTYPE_I64 && e.array.size() > 0) return e.array.data<std::int64_t>()[0];
        const std::vector<double> w = reals_of(e.array);
        return w.empty() ? static_cast<std::int64_t>(e.number) : static_cast<std::int64_t>(w[0]);
    }

    void apply_forms(Outputs &result) const {
        std::vector<std::string> gone;
        for (std::size_t f = 0; f < forms_.size(); ++f) {  // driver-loop: over the function's output forms (a handful)
            const OutputForm &form = forms_[f];
            Outputs::Entry *e = nullptr;
            for (Outputs::Entry &x : result.entries_) {
                if (x.name == form.name) e = &x;
            }
            if (form.sizes) gone.emplace_back(form.name);  // (lane adapters-thin: the core's, never offered)
            if (e == nullptr || !e->present || form.nested || form.sizes) continue;
            // round 2 (lane wiring-core's output keys): one handle (the caller's own, or NEW); NEW states as the core's
            // (family, handle) rows (each owned by the entry until Outputs::take_models; 0 a failed fit: skipped)
            if (form.handle) {
                // core-forms R17: the caller's own model when the core marked the handle given (Entry::given, set by
                // call_locked from the RESULT's "@given.<output>"); deleted: this adapter's compare of the handle with
                // each given value's
                const std::int64_t h = first_word(*e);
                if (e->given.empty() && h != 0 && !e->states) {
                    auto states = std::make_shared<std::vector<Adopted>>();
                    states->emplace_back(state_class(h), form.handle_family, h, true);
                    e->states = std::move(states);
                }
                continue;
            }
            if (form.state_rows) {
                // (lane thin3-g1, rows 16-17: the core's int64 rows (family, handle); deleted: the families output's
                // lookup, its -1 fallback and the handles' read as doubles)
                if (e->array.dtype() != MOJOLEARN_DTYPE_I64 || e->array.size() % 2 != 0) {
                    throw Error("RuntimeError: mojolearn: the states of '" + e->name +
                                "' are not the core's (family, handle) rows");
                }
                const std::int64_t *pairs = e->array.data<std::int64_t>();
                const std::int64_t n = e->array.size() / 2;
                auto states = std::make_shared<std::vector<Adopted>>();
                states->reserve(static_cast<std::size_t>(n));
                for (std::int64_t k = 0; k < n; ++k) {  // driver-loop: over the call's fitted models
                    const std::int64_t fam = pairs[2 * k], h = pairs[2 * k + 1];
                    states->emplace_back(h != 0 ? state_class(h) : std::string(), fam, h, true);
                }
                e->states = std::move(states);
                continue;
            }
            // (Deleted, lane thin6-g1 after thin6-core M1: a function output's container items / rows the adapter built
            // from the flat read; the core nests such an output, read by its `tree`.)
        }
        if (gone.empty()) return;
        result.entries_.erase(std::remove_if(result.entries_.begin(), result.entries_.end(),
                                             [&gone](const Outputs::Entry &x) {
                                                 return std::find(gone.begin(), gone.end(), x.name) != gone.end();
                                             }),
                              result.entries_.end());
    }

    Outputs call_locked(const char *const *names, const Input *arrays, std::size_t n_arrays, const Pack &values,
                        std::initializer_list<std::pair<const char *, const Output *>> given) const {
        const ArrayBlock block(names, arrays, n_arrays);  // (the one builder; the present arrays by name)
        const std::int64_t na = block.size();
        const std::size_t n = names_.size();
        const std::size_t slots = n > 0 ? n : 1;
        std::vector<std::int64_t> out_ranks(slots, 0), out_dtypes(slots, -1), out_forms(slots, MOJOLEARN_CALL_FORM_NONE);
        std::vector<std::int64_t> out_shapes(slots * MOJOLEARN_FUNCTION_RANK_MAX, 0);
        // lane behind-c-a (E4): ONE sizing call, each output's rank, extents, dtype (one that follows an input array's in
        // it) and CALL FORM from the core. (Deleted: the second call mojolearn_function_output_dtypes for a generated
        // `follows` function, and this adapter's allocation rule on the output's kind, rank, extents and nested /
        // sizes forms.) The given out= below still passes its own dtype. Lane w691 (ABI 17): given the block the call
        // takes, its addresses included, so the core reads a described array's element dtype and a DLPack tensor's
        // shape itself (deleted: THE SIZING CALL'S DTYPE WORDS, this adapter's copy of the words).
        check(mojolearn_function_call_form(id_, values.size(), values.keys(), values.kinds(), values.numbers(),
                                           values.integers(), values.texts(), values.tuples(), values.handles(), na,
                                           block.keys(), block.ptrs(), block.ranks(), block.shapes(), block.dtypes(),
                                           out_ranks.data(), out_shapes.data(), out_dtypes.data(), out_forms.data()),
              "function_call_form");
        Outputs result;
        result.entries_.resize(n);
        std::vector<void *> dsts(slots, nullptr);
        std::vector<const std::int64_t *> dst_shapes(slots, nullptr);
        // a given out='s own extents (rows, cols), only when the call is given one (the one or two of a call)
        std::vector<std::int64_t> given_extents(given.size() != 0 ? 2 * slots : 0);
        for (std::size_t k = 0; k < n; ++k) {
            Outputs::Entry &e = result.entries_[k];
            e.name = names_[k];
            e.kind = kinds_[k];
            e.present = out_forms[k] != MOJOLEARN_CALL_FORM_NONE;
            const std::int64_t *s = &out_shapes[k * MOJOLEARN_FUNCTION_RANK_MAX];
            dst_shapes[k] = s;
            // a given out= goes to the core as this output's dst WHATEVER the sizing answer says: the core refuses one
            // for an output it does not write into a dst, in its words (lane final-core `_check_dsts`); the skips
            // below are taken only when no out= is given (lane final-adapt: a given one was silently left unwritten)
            const Output *mine = nullptr;
            for (const auto &g : given) {
                if (g.second != nullptr && e.name == g.first) mine = g.second;
            }
            // the core's CALL FORM (E4): only a DST output gets a buffer here; a RESULT one (entry-shaped, data-sized,
            // nested, TEXT) is read from the RESULT after the call, a SCALAR one from the numbers, a NONE one is absent
            if (mine == nullptr && out_forms[k] != MOJOLEARN_CALL_FORM_DST) continue;
            if (mine != nullptr) {
                // out=: the caller's buffer described by ITS OWN rank 2 and extents (rows, cols); the core refuses
                // another element count in its words and takes a row-major buffer of the same count in another shape
                // (lane core-audit3 C2; deleted, lane del2: this adapter's element-count check)
                given_extents[2 * k] = mine->rows();
                given_extents[2 * k + 1] = mine->cols();
                dsts[k] = mine->data();
                out_ranks[k] = 2;
                dst_shapes[k] = &given_extents[2 * k];
                out_dtypes[k] = mine->dtype();
                continue;
            }
            e.array = AnyArray(out_dtypes[k], out_ranks[k], s);
            dsts[k] = e.array.raw();
        }
        std::vector<double> numbers(slots, std::numeric_limits<double>::quiet_NaN());
        ResultGuard kept;
        const std::int64_t rc = mojolearn_function_call(
            id_, values.size(), values.keys(), values.kinds(), values.numbers(), values.integers(), values.texts(),
            values.tuples(), values.handles(), na, block.keys(), block.ptrs(), block.ranks(), block.shapes(),
            block.dtypes(),
            static_cast<std::int64_t>(n), dsts.data(), out_ranks.data(), dst_shapes.data(), out_dtypes.data(),
            numbers.data(), static_cast<std::int64_t>(n), &kept.handle);
        // (a function may fit or change the estimators it is given: the kept presented forms go stale; call_form)
        state_may_change();
        if (rc != 0) {
            // the warnings it gave before its refusal are the refusal's (mojolearn_core_last_error_result): given to the
            // warning handler, then the refusal is thrown
            const Error why = core_error(rc, "function_call");
            std::vector<Warning> given_before;
            {
                ResultGuard refusal;
                if (mojolearn_core_last_error_result(&refusal.handle) == 0 && refusal.handle != 0) {
                    read_result_notices(refusal.handle, given_before);
                }
            }
            report(given_before);
            throw why;
        }
        std::size_t scalar = 0;
        for (std::size_t k = 0; k < n; ++k) {
            Outputs::Entry &e = result.entries_[k];
            if (e.kind != MOJOLEARN_OUTPUT_KIND_SCALAR) continue;
            e.number = numbers[scalar++];
            // thin6-core M3: a flag (has_bf16's available) by the core's dtype word, BOOL (deleted, lane thin6-g1: the
            // generated `boolean` form from the manifest's bool_outputs)
            if (out_dtypes[k] == MOJOLEARN_DTYPE_BOOL) e.flag = e.number != 0.0;
        }
        // An output answered from the RESULT that the RESULT lacks, and that the core did not mark absent (the sizing
        // answer's NONE form, or "@present" 0 below), is a core omission: refused in the core's words, as the Python
        // adapter refuses it. It was reported present with an empty array. `filled` marks each visible output a RESULT
        // field answered; checked once per call over the few visible outputs.
        std::vector<char> filled(slots, 0);
        const auto refuse_omitted = [&]() {
            for (std::size_t k = 0; k < n; ++k) {  // small-loop(the visible outputs)
                const Outputs::Entry &e = result.entries_[k];
                if (e.present && !filled[k] && e.kind != MOJOLEARN_OUTPUT_KIND_SCALAR && dsts[k] == nullptr)
                    throw Error("KeyError: mojolearn core: the result has no field '" + e.name + "'");
            }
        };
        if (kept.handle == 0) {
            refuse_omitted();
            return result;
        }
        // every field the RESULT kept, read ONCE (its rank and extents, one copy in its own dtype; TEXT split; NONE
        // absent; ESTIMATOR states owned), with its warnings: a visible output takes its field by name (an entry's
        // output, a data-sized one, one an absent dst left there, a nested one); the fields of no visible output follow
        // the visible outputs, in the RESULT's order
        // (lane fields-form: the RESULT's ONE read, mojolearn_result_read: its fields and its form fields "@present" /
        // "@given.<output>"; was the form, two name calls and two to three reads per field, then each form field by name)
        const ResultRead read = read_whole(kept.handle);
        Outputs kept_fields = read_result(read, false);
        result.warnings_ = std::move(kept_fields.warnings_);
        for (Outputs::Entry &field : kept_fields.entries_) {
            Outputs::Entry *visible = nullptr;
            for (std::size_t k = 0; k < n && visible == nullptr; ++k) {  // the few visible outputs, once per field
                Outputs::Entry &e = result.entries_[k];
                if (e.kind != MOJOLEARN_OUTPUT_KIND_SCALAR && dsts[k] == nullptr && e.name == field.name) {
                    visible = &e;
                    filled[k] = 1;
                }
            }
            if (visible == nullptr && field.array.dtype() == MOJOLEARN_DTYPE_I64 && field.array.size() == 1) {
                // a HANDLE output (a scalar the manifest names a handle) keeps the EXACT int64 word of its RESULT
                // field, as the C program reads it, never the double of the values buffer: a handle is its index plus
                // its generation << 32, and one above 2^53 does not survive a float64 (first_word reads it)
                for (const OutputForm &form : forms_) {  // small-loop(the function's output forms, a handful)
                    if (!form.handle || field.name != form.name) continue;
                    for (std::size_t k = 0; k < n && visible == nullptr; ++k) {  // the few visible outputs
                        Outputs::Entry &e = result.entries_[k];
                        if (e.kind == MOJOLEARN_OUTPUT_KIND_SCALAR && e.name == field.name) visible = &e;
                    }
                }
                if (visible != nullptr) {
                    visible->array = std::move(field.array);
                    continue;
                }
            }
            if (visible == nullptr) {
                result.entries_.push_back(std::move(field));
                continue;
            }
            visible->present = field.present;
            visible->number = field.number;
            visible->array = std::move(field.array);
            visible->texts = std::move(field.texts);
            visible->text = std::move(field.text);
            visible->is_text = field.is_text;
            visible->text_cols = field.text_cols;
            visible->states = std::move(field.states);
            visible->tree = std::move(field.tree);  // lane adapters-thin: a nested output (its fields "<name>.<...>")
        }
        // lane thin8-g1 (core8): WHICH VISIBLE OUTPUTS EXIST for these values, as the call found them: the RESULT's form
        // field "@present" (uint8, one byte per visible output in this function's order; present only when one is
        // absent), read by name once per call that kept a RESULT. The sizing ask's dtype -1 told it before the call;
        // this is the core's answer after it (an absent scalar is told from a real NaN). No guess here.
        // (lane fields-form: from the one read, its stored uint8 bytes; empty when the field is absent)
        std::vector<unsigned char> present;
        const std::int64_t pk = n > 0 ? read.index_of("@present") : -1;
        if (pk >= 0 && read.at(pk)[11] > 0) {
            present.resize(static_cast<std::size_t>(read.at(pk)[11]));
            read.copy_to(pk, present.data(), read.at(pk)[11]);
        }
        for (std::size_t k = 0; k < n && k < present.size(); ++k) {  // small-loop(the visible outputs)
            if (present[k] == 0) result.entries_[k].present = false;
        }
        refuse_omitted();
        // lane adopt-go-cpp (core-forms R17): a handle output that is the model the caller GAVE is marked by the core,
        // the RESULT's "@given.<output>" (the parameter's name): the caller's own model (Entry::given), never a new
        // state here (a state the read took for it is let go unfreed: the caller owns it). One read per handle form
        // that may be given, only for a function whose manifest names one
        for (const OutputForm &form : forms_) {  // small-loop(the function's output forms)
            if (!form.handle || *form.given == '\0') continue;
            std::string param = read.text("@given." + std::string(form.name));
            if (param.empty()) continue;
            for (std::size_t k = 0; k < n; ++k) {  // small-loop(the visible outputs)
                Outputs::Entry &e = result.entries_[k];
                if (e.name != form.name) continue;
                if (e.states) {
                    for (Adopted &a : *e.states) a.state = 0;
                    e.states.reset();
                }
                e.given = param;
            }
        }
        return result;
    }

private:
    std::int64_t id_ = -1;
    std::vector<std::string> names_;
    std::vector<std::int64_t> kinds_;
    std::vector<OutputForm> forms_;  // the outputs' forms the adapter still applies (see OutputForm)
};

} // namespace detail

} // namespace mojolearn

#endif // MOJOLEARN_CPP_MOJOLEARN_HPP
