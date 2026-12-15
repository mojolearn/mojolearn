# SPDX-License-Identifier: Apache-2.0
#
# The paper's cross-language experiment, the Julia program (experiments/paper/cross_language/README.md), through the
# Julia adapter (julia/Mojolearn.jl, Pkg.develop'ed into a fresh project environment by the entry script). It only
# calls: one estimator with the experiment's settings, fit! on the input files (X a Float32 matrix: the row-major file
# read and turned into Julia's column-major rows x features; the labels an Int32 vector), predict or predict_proba in
# the element type the adapter returns, and the fitted-state digest (fitted_digest).
#
#     julia --project=<env> xlang_paper.jl <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> \
#         <n_train> <n_test> <features>
#
# Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
# "XLANG_PAPER error:" line on any error.
using Mojolearn

const SETTINGS = Dict(
    "kmeans" => "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean " *
                "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)",
    "random_forest" => "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 " *
                       "min_samples_leaf=1 min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 " *
                       "bootstrap=True random_state=11 ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | " *
                       "fit(X_train, y_train) | predict_proba(X_test)",
    "gradient_boosting" => "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 " *
                           "border_count=32 random_state=5 bootstrap_type=Bernoulli subsample=0.8 " *
                           "leaf_estimation_method=Newton leaf_estimation_iterations=1 grow_policy=SymmetricTree " *
                           "boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1 " *
                           "feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 " *
                           "boost_from_average=False numeric_mode=identical device=cpu | fit(X_train, y_train) | " *
                           "predict_proba(X_test)",
    "mlp" => "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 " *
             "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 " *
             "beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | " *
             "fit(X_train, y_train) | predict_proba(X_test)",
)

const DTYPES = Dict(Float32 => "F32", Float64 => "F64", Int32 => "I32", Int64 => "I64")

# count elements of T from a little-endian file (the host is little-endian: the entry script checks)
function read_words(path, ::Type{T}, count) where {T}
    filesize(path) == count * sizeof(T) || error("$path is $(filesize(path)) bytes, not $(count * sizeof(T))")
    v = Vector{T}(undef, count)
    read!(path, v)
    return v
end

# rows x features from the row-major file
read_rows(path, rows, cols) = permutedims(reshape(read_words(path, Float32, rows * cols), cols, rows))

function write_result(out, algo, pred, digest)
    T = eltype(pred)
    haskey(DTYPES, T) || error("the prediction's element type is $T")
    # row-major: a matrix's rows one after the other (Julia holds it column-major)
    words = pred isa AbstractMatrix ? vec(permutedims(pred)) : vec(pred)
    shape = pred isa AbstractMatrix ? "$(size(pred, 1))x$(size(pred, 2))" : "$(length(pred))"
    write(joinpath(out, "$algo.pred"), collect(words))
    write(joinpath(out, "$algo.meta"), "dtype=$(DTYPES[T])\nshape=$shape\n")
    write(joinpath(out, "$algo.state"), digest)
    write(joinpath(out, "$algo.settings"), SETTINGS[algo])
    println("XLANG_PAPER julia $algo: state $digest, $(DTYPES[T]) $shape")
end

function main(args)
    length(args) == 6 || error("usage: xlang_paper.jl <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>")
    algo, input, out = args[1], args[2], args[3]
    n_train, n_test, d = parse(Int, args[4]), parse(Int, args[5]), parse(Int, args[6])
    X = read_rows(joinpath(input, "X_train.f32"), n_train, d)
    y = read_words(joinpath(input, "y_train.i32"), Int32, n_train)
    Xt = read_rows(joinpath(input, "X_test.f32"), n_test, d)
    if algo == "kmeans"
        m = Mojolearn.KMeans(n_clusters = 3, init = "k-means++", n_init = 1, max_iter = 50, tol = 0.0001,
                             random_state = 7, metric = "euclidean", oversampling_factor = 2.0,
                             numeric_mode = "identical", device = "cpu")
        Mojolearn.fit!(m, X)
        pred = Mojolearn.predict(m, Xt)
    elseif algo == "random_forest"
        m = Mojolearn.RandomForestClassifier(n_estimators = 8, criterion = "gini", max_depth = 6,
                                             min_samples_split = 2, min_samples_leaf = 1,
                                             min_weight_fraction_leaf = 0.0, max_features = "sqrt",
                                             min_impurity_decrease = 0.0, bootstrap = true, random_state = 11,
                                             ccp_alpha = 0.0, n_bins = 128, numeric_mode = "identical",
                                             device = "cpu")
        Mojolearn.fit!(m, X, y)
        pred = Mojolearn.predict_proba(m, Xt)
    elseif algo == "gradient_boosting"
        m = Mojolearn.GradientBoostingClassifier(n_estimators = 16, max_depth = 4, learning_rate = 0.1,
                                                 l2_leaf_reg = 3.0, border_count = 32, random_state = 5,
                                                 bootstrap_type = "Bernoulli", subsample = 0.8,
                                                 leaf_estimation_method = "Newton", leaf_estimation_iterations = 1,
                                                 grow_policy = "SymmetricTree", boosting_type = "Plain",
                                                 score_function = "Cosine", random_strength = 1.0,
                                                 min_data_in_leaf = 1, feature_border_type = "GreedyLogSum",
                                                 nan_mode = "Min", feature_fraction = 1.0,
                                                 boost_from_average = false, numeric_mode = "identical",
                                                 device = "cpu")
        Mojolearn.fit!(m, X, y)
        pred = Mojolearn.predict_proba(m, Xt)
    elseif algo == "mlp"
        m = Mojolearn.MLPClassifier(hidden_layer_sizes = 16, activation = "relu", solver = "adam", alpha = 0.0001,
                                    batch_size = 32, learning_rate = "constant", learning_rate_init = 0.001,
                                    max_iter = 20, shuffle = true, random_state = 3, tol = 0.0001, beta_1 = 0.9,
                                    beta_2 = 0.999, epsilon = 1e-08, n_iter_no_change = 10,
                                    numeric_mode = "identical", device = "cpu")
        Mojolearn.fit!(m, X, y)
        pred = Mojolearn.predict_proba(m, Xt)
    else
        error("unknown algorithm $algo")
    end
    write_result(out, algo, pred, Mojolearn.fitted_digest(m))
    close(m)
    return 0
end

code = try
    main(ARGS)
catch e
    println("XLANG_PAPER error: ", sprint(showerror, e))
    1
end
exit(code)
