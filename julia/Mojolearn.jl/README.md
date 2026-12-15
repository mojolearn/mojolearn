# Mojolearn.jl

Mojolearn for Julia (beta): the estimators and functions of the Mojolearn core, called through its C library
(`libmojolearn_core`). In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

```julia
using Mojolearn
X = rand(Float32, 200, 3)                    # one row per sample, one column per feature
model = KMeans(n_clusters = 3, random_state = 7)
fit!(model, X)                               # X goes to the core as it is: no copy, no transpose
labels = predict(model, X)                   # Vector{Int32}, clusters numbered from 0
centers = model.cluster_centers_             # 3 x 3 Matrix{Float32}
fitted_digest(model)                         # 64 hex digits, the same for this fit on every column
mojolearn_column()                           # (device = :cpu, vendor = :cpu, numeric_mode = :identical)
close(model)                                 # optional: frees the native state now
```

## Install

```julia
using Pkg
Pkg.add("Mojolearn")
Pkg.test("Mojolearn")                        # loads the library, fits and predicts one model
```

Pkg installs the Mojolearn native library with the package, as an artifact: the libraries of the release, for
macOS on Apple silicon (CPU and Metal) and Linux x86-64 (CPU; the NVIDIA and AMD libraries too where their driver is
installed). Nothing is compiled, and no Python or library path is needed. When the package loads it uses the GPU
library whose device is present, else the CPU library.

To load a library of your own instead (a build of a checkout, `tools/ops/capi_build.sh`), set these variables before
`using Mojolearn`; they take the place of the artifact:

| variable | what it names |
|---|---|
| `MOJOLEARN_LIB_DIR` | the directory holding `libmojolearn_core.so` (Linux) or `.dylib` (macOS) |
| `MOJOLEARN_RUNTIME_LIB_DIR` | the directory holding `libKGENCompilerRTShared` and `libAsyncRTMojoBindings` (the same directory for a released library; the pixi environment's `lib`, `<repo>/.pixi/envs/default/lib`, for a build of a checkout) |
| `MOJOLEARN_LIB_NAME` | optional, with or without the two above: `mojolearn_core` (the CPU column) or `mojolearn_core_<target>_<identical\|fast>` (a GPU column, `target` = `metal`, `sm_80`, `sm_89` or `gfx942`) |

```julia
using Pkg
Pkg.develop(path = "julia/Mojolearn.jl")     # a checkout, from the repository root
```

A library that cannot be found is refused when the package loads, with a message saying what to set. The package
refuses a library of another C API version or estimator schema: regenerate the package
(`python3 tools/ops/gen_adapters.py --lang julia`) from the checkout the library was built from.

Julia 1.9 or later. No dependency beyond Julia's standard library (`Artifacts`, `Libdl`, `Dates`; `Test` for the
tests); SparseArrays and CategoricalArrays are read through optional extensions when you load them. Licensed under
the Apache License 2.0 ([LICENSE](LICENSE)).

Methods of several outputs (`kneighbors`, `predict(model, X; return_std = true)`) return a NamedTuple in Python's
tuple order (`dist, ind = kneighbors(model, X)`); `get_feature_names_out` returns a `Vector{String}`. Row, column and
node positions (kneighbors' indices, a splitter's train / test rows, `support_`) count from 1, as Julia does; a
position parameter is given from 1, and "no position" is `-1`, as in every language. An array given to a
model's constructor or `set_params!` is lent to the model for its life: do not modify it afterwards. A model file is
saved and loaded only for an estimator the core saves; `load_model` refuses a file of another class.
`X` may also be a table: a NamedTuple of column vectors (the Tables.jl column table; `Tables.columntable(df)` makes
one from a DataFrame), for example `(age = [31, 45], city = ["Oslo", missing])`. Number columns are read where they
are; text columns (strings, with `missing`) and CategoricalArrays (with `using CategoricalArrays`: their codes and
levels) are categories, read by the gradient boosting estimators (`GradientBoosting`, `GradientBoostingClassifier`,
`GradientBoostingRegressor`) where `cat_features` names them; every other estimator takes a table of number columns only. The table and its columns are read during the
call only: keep them unchanged until it returns. The fitted model keeps its own copy of the categories it learned.
The function groups are CamelCase submodules (`Mojolearn.Fft.fft`, `Mojolearn.Covariance`, `Mojolearn.ModelSelection`),
because Julia cannot hold a module and a function of the same name in one namespace.

See [docs/index.md](docs/index.md) for the guide.
