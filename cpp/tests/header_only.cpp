// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// The header check (cpp/CMakeLists.txt compiles it as C++17, C++20 and C++23 with -Wall -Wextra -Wpedantic -Werror, no
// link): every header of the adapter, the runtime and the three generated ones, with every class template of the
// runtime instantiated for each element type, so a warning anywhere in them fails the build.
#include "mojolearn/constants.hpp"
#include "mojolearn/estimators.hpp"
#include "mojolearn/functions.hpp"
#include "mojolearn/mojolearn.hpp"
#include "mojolearn/session_functions.hpp"

#include <chrono>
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
    const mojolearn::SavedModel saved = e.save_blob();
    e.restore(saved);
    // ABI 10 (lane A3-CPP): digests, the column used, params, clone, model files, shapes, handle-valued attributes,
    // RESULT outputs, the INTEGERS / TEXTS values, a sparse X
    (void)e.training_digest();
    (void)e.runtime_numeric_mode();
    (void)e.runtime_vendor();
    e.set_params(mojolearn::Keywords{{"ints", mojolearn::Value::integers({1, 2, 3})},
                                     {"texts", mojolearn::Value::texts({"a", "b"})}});
    (void)e.get_param("n_clusters").items();
    mojolearn::Estimator twin = e.clone();
    mojolearn::KMeans typed = twin.clone<mojolearn::KMeans>();
    (void)typed;
    const std::vector<unsigned char> bytes = e.save_bytes();
    e.save_model(std::string("model.npz"));
    (void)mojolearn::model_format(bytes);
    mojolearn::KMeans loaded = mojolearn::load_bytes<mojolearn::KMeans>(bytes);
    mojolearn::Estimator any = mojolearn::load("model.npz", "KMeans");
    (void)loaded;
    (void)any;
    (void)e.attribute_shape("covariances_");
    (void)e.shaped_attribute("covariances_");
    // ABI 11: each handed-out state is a model of ITS class as the core keeps it (mojolearn_estimator_class): the
    // caller names no class (the ABI 10 form's class list is gone)
    std::vector<mojolearn::Estimator> nested = e.estimators_attribute("best_estimator_");
    (void)nested;
    const mojolearn::Outputs result = e.call_outputs("split", in);
    (void)result.texts("names");
    const std::vector<std::int32_t> indptr = {0, 1}, indices = {0};
    const std::vector<float> values = {1.0f};
    const mojolearn::SparseMatrix sparse =
        mojolearn::SparseMatrix::csr(1, 1, values.data(), indices.data(), indptr.data(), 1);
    const mojolearn::Input sparse_in(sparse);
    (void)sparse_in;
    // audit-a3-cpp: a pattern matrix (data nullptr) and SavedModel's model-file form
    const mojolearn::SparseMatrix pattern =
        mojolearn::SparseMatrix::coo(1, 1, nullptr, indices.data(), indices.data(), 1);
    (void)pattern;
    (void)saved.blob.size();  // ABI 14: the core's state blob
    // ABI 11 (lane AUDIT-W2-GEN): DATETIMES and CALLABLE values, a RESULT's warnings, an ESTIMATOR output's models
    const std::vector<std::chrono::system_clock::time_point> times = {std::chrono::system_clock::time_point{}};
    e.set_params(mojolearn::Keywords{{"changepoints", mojolearn::Value::datetimes(times)},
                                     {"f", mojolearn::Value::callable("<function f>")}});
    mojolearn::Outputs held = e.call_outputs("split", in);
    (void)held.warnings().size();
    std::vector<mojolearn::Estimator> made = held.take_models("estimator");
    (void)made;
#if MOJOLEARN_CPP_HAS_SPAN
    const mojolearn::Input s{std::span<const float>(x)};
    (void)s;
#endif
}
