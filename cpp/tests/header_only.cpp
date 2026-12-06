// SPDX-License-Identifier: Apache-2.0
//
// The header check (cpp/CMakeLists.txt compiles it as C++17, C++20 and C++23 with -Wall -Wextra -Wpedantic -Werror, no
// link): every header of the adapter, the runtime and the three generated ones, with every class template of the
// runtime instantiated for each element type, so a warning anywhere in them fails the build.
#include "mojolearn/constants.hpp"
#include "mojolearn/estimators.hpp"
#include "mojolearn/functions.hpp"
#include "mojolearn/mojolearn.hpp"

#include <cstdint>
#include <string>
#include <vector>

template class mojolearn::Matrix<float>;
template class mojolearn::Matrix<double>;
template class mojolearn::Matrix<std::int32_t>;
template class mojolearn::Matrix<std::int64_t>;
template class mojolearn::MatrixView<float>;
template class mojolearn::MatrixView<const float>;
template class mojolearn::MatrixView<double>;
template class mojolearn::MatrixView<const double>;
template class mojolearn::MatrixView<std::int32_t>;
template class mojolearn::MatrixView<const std::int32_t>;
template class mojolearn::MatrixView<std::int64_t>;
template class mojolearn::MatrixView<const std::int64_t>;

static_assert(mojolearn::detail::dtype_word<float>() == MOJOLEARN_DTYPE_F32, "float is F32");
static_assert(mojolearn::detail::dtype_word<double>() == MOJOLEARN_DTYPE_F64, "double is F64");
static_assert(mojolearn::detail::dtype_word<std::int32_t>() == MOJOLEARN_DTYPE_I32, "int32 is I32");
static_assert(mojolearn::detail::dtype_word<std::int64_t>() == MOJOLEARN_DTYPE_I64, "int64 is I64");
static_assert(mojolearn::detail::dtype_word<long long>() == MOJOLEARN_DTYPE_I64, "long long is I64");
static_assert(mojolearn::detail::dtype_word<bool>() < 0 && mojolearn::detail::dtype_word<char>() < 0,
              "bool and char are no array elements");
static_assert(!std::is_copy_constructible_v<mojolearn::Model>, "a model is never copied");

// The member templates the runtime's users instantiate, once each (never called: compiled only).
void mojolearn_cpp_header_check(mojolearn::Estimator &e, const std::vector<float> &x, std::vector<double> &out) {
    const mojolearn::Input in(x.data(), 1, static_cast<std::int64_t>(x.size()));
    (void)e.call<float>("predict", in);
    (void)e.call<double>("predict", in);
    (void)e.call<std::int32_t>("predict", in);
    (void)e.call<std::int64_t>("predict", in);
    (void)e.attribute<float>("coef_");
    (void)e.attribute<std::int64_t>("n_features_in_");
    const mojolearn::Output dst(out);
    (void)dst;
    const std::vector<std::string> labels = {"a", "b"};
    const mojolearn::Input text(labels);
    const mojolearn::TextLabels packed(labels);
    const mojolearn::Input viewed(packed);
    (void)text;
    (void)viewed;
    (void)e.call_text("predict", in);
    const mojolearn::SavedModel saved = e.save();
    e.restore(saved);
#if MOJOLEARN_CPP_HAS_SPAN
    const mojolearn::Input s{std::span<const float>(x)};
    (void)s;
#endif
}
