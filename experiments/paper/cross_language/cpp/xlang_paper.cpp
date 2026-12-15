// SPDX-License-Identifier: Apache-2.0
//
// The paper's cross-language experiment, the C++ program (experiments/paper/cross_language/README.md), through the
// C++ adapter (cpp/include/mojolearn/: the estimator classes over the exported C functions). It only calls: one
// estimator with the experiment's settings, fit on the input files (the int32 labels as a std::vector, a 1-D y),
// predict or predict_proba in the element type the adapter's method gives by default (the method's documented dtype;
// the library converts once when it answered another), and the fitted-state digest (Model::fitted_digest).
//
//     xlang_paper <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> <features>
//
// Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
// "XLANG_PAPER error:" line on any error.
#include <mojolearn/estimators.hpp>

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

template <class T>
std::vector<T> read_file(const std::string &path, std::size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<T> v(count);
    f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (static_cast<std::size_t>(f.gcount()) != count * sizeof(T) || f.peek() != std::char_traits<char>::eof())
        throw std::runtime_error(path + " is not " + std::to_string(count * sizeof(T)) + " bytes");
    return v;  // the host is little-endian (the entry script checks): the file's bytes are the values
}

void write_text(const std::string &path, const std::string &text) {
    std::ofstream f(path, std::ios::binary);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f) throw std::runtime_error("cannot write " + path);
}

template <class T>
const char *dtype_name() {
    if constexpr (std::is_same_v<T, float>) return "F32";
    else if constexpr (std::is_same_v<T, double>) return "F64";
    else if constexpr (std::is_same_v<T, std::int32_t>) return "I32";
    else if constexpr (std::is_same_v<T, std::int64_t>) return "I64";
    else return "?";
}

template <class T>
void write_result(const std::string &out, const std::string &algo, const mojolearn::Matrix<T> &pred,
                  const std::string &digest, const std::string &settings) {
    const std::size_t n = static_cast<std::size_t>(pred.rows() * pred.cols());
    write_text(out + "/" + algo + ".pred", std::string(reinterpret_cast<const char *>(pred.data()), n * sizeof(T)));
    write_text(out + "/" + algo + ".meta", std::string("dtype=") + dtype_name<T>() + "\nshape=" +
                                               std::to_string(pred.rows()) + "x" + std::to_string(pred.cols()) + "\n");
    write_text(out + "/" + algo + ".state", digest);
    write_text(out + "/" + algo + ".settings", settings);
    std::cout << "XLANG_PAPER cpp " << algo << ": state " << digest << ", " << dtype_name<T>() << " " << pred.rows()
              << "x" << pred.cols() << "\n";
}

const char *const KMEANS_SETTINGS =
    "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean "
    "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)";
const char *const FOREST_SETTINGS =
    "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 min_samples_leaf=1 "
    "min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 bootstrap=True random_state=11 "
    "ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)";
const char *const BOOSTING_SETTINGS =
    "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 border_count=32 "
    "random_state=5 bootstrap_type=Bernoulli subsample=0.8 leaf_estimation_method=Newton leaf_estimation_iterations=1 "
    "grow_policy=SymmetricTree boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1 "
    "feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 boost_from_average=False "
    "numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)";
const char *const MLP_SETTINGS =
    "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 "
    "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 beta_1=0.9 "
    "beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | fit(X_train, y_train) | "
    "predict_proba(X_test)";

int run(int argc, char **argv) {
    if (argc != 7) throw std::runtime_error("usage: xlang_paper <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>");
    const std::string algo = argv[1], in = argv[2], out = argv[3];
    const std::int64_t n_train = std::atoll(argv[4]), n_test = std::atoll(argv[5]), d = std::atoll(argv[6]);
    const std::vector<float> x_train = read_file<float>(in + "/X_train.f32", static_cast<std::size_t>(n_train * d));
    const std::vector<std::int32_t> y_train = read_file<std::int32_t>(in + "/y_train.i32", static_cast<std::size_t>(n_train));
    const std::vector<float> x_test = read_file<float>(in + "/X_test.f32", static_cast<std::size_t>(n_test * d));
    const mojolearn::MatrixView<const float> X(x_train, n_train, d);
    const mojolearn::MatrixView<const float> Xt(x_test, n_test, d);

    if (algo == "kmeans") {
        mojolearn::KMeans::Params p;
        p.n_clusters = 3;
        p.init = "k-means++";
        p.n_init = 1;
        p.max_iter = 50;
        p.tol = 0.0001;
        p.random_state = 7;
        p.metric = "euclidean";
        p.oversampling_factor = 2.0;
        p.numeric_mode = "identical";
        p.device = "cpu";
        mojolearn::KMeans m(p);
        m.fit(X);
        write_result(out, algo, m.predict(Xt), m.fitted_digest(), KMEANS_SETTINGS);
    } else if (algo == "random_forest") {
        mojolearn::RandomForestClassifier::Params p;
        p.n_estimators = 8;
        p.criterion = "gini";
        p.max_depth = 6;
        p.min_samples_split = 2;
        p.min_samples_leaf = 1;
        p.min_weight_fraction_leaf = 0.0;
        p.max_features = "sqrt";
        p.min_impurity_decrease = 0.0;
        p.bootstrap = true;
        p.random_state = 11;
        p.ccp_alpha = 0.0;
        p.n_bins = 128;
        p.numeric_mode = "identical";
        p.device = "cpu";
        mojolearn::RandomForestClassifier m(p);
        m.fit(X, y_train);
        write_result(out, algo, m.predict_proba(Xt), m.fitted_digest(), FOREST_SETTINGS);
    } else if (algo == "gradient_boosting") {
        mojolearn::GradientBoostingClassifier::Params p;
        p.n_estimators = 16;
        p.max_depth = 4;
        p.learning_rate = 0.1;
        p.l2_leaf_reg = 3.0;
        p.border_count = 32;
        p.random_state = 5;
        p.bootstrap_type = "Bernoulli";
        p.subsample = 0.8;
        p.leaf_estimation_method = "Newton";
        p.leaf_estimation_iterations = 1;
        p.grow_policy = "SymmetricTree";
        p.boosting_type = "Plain";
        p.score_function = "Cosine";
        p.random_strength = 1.0;
        p.min_data_in_leaf = 1;
        p.feature_border_type = "GreedyLogSum";
        p.nan_mode = "Min";
        p.feature_fraction = 1.0;
        p.boost_from_average = false;
        p.numeric_mode = "identical";
        p.device = "cpu";
        mojolearn::GradientBoostingClassifier m(p);
        m.fit(X, y_train);
        write_result(out, algo, m.predict_proba(Xt), m.fitted_digest(), BOOSTING_SETTINGS);
    } else if (algo == "mlp") {
        mojolearn::MLPClassifier::Params p;
        p.hidden_layer_sizes = 16;
        p.activation = "relu";
        p.solver = "adam";
        p.alpha = 0.0001;
        p.batch_size = 32;
        p.learning_rate = "constant";
        p.learning_rate_init = 0.001;
        p.max_iter = 20;
        p.shuffle = true;
        p.random_state = 3;
        p.tol = 0.0001;
        p.beta_1 = 0.9;
        p.beta_2 = 0.999;
        p.epsilon = 1e-08;
        p.n_iter_no_change = 10;
        p.numeric_mode = "identical";
        p.device = "cpu";
        mojolearn::MLPClassifier m(p);
        m.fit(X, y_train);
        write_result(out, algo, m.predict_proba(Xt), m.fitted_digest(), MLP_SETTINGS);
    } else {
        throw std::runtime_error("unknown algorithm " + algo);
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::cout << "XLANG_PAPER error: " << e.what() << "\n";
        return 1;
    }
}
