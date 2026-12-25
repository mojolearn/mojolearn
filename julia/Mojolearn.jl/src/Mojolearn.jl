# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""
    Mojolearn

Bitwise-Identical Machine Learning Across GPU and CPU Vendors

By default, Mojolearn produces bitwise-identical training and inference results across Apple M-series, NVIDIA
and AMD GPUs and Arm and x86-64 CPUs. This goes beyond same-device determinism. Two GPUs can each produce
repeatable results and still disagree with each other. Mojolearn offers over 100 machine learning algorithms,
including neural networks, classification, regression, clustering, gradient boosting, time series analysis and
statistical methods. Train models and make predictions directly with Julia arrays using fit! and predict.
Julia's package manager, Pkg, installs the native library as an artifact. No Python installation is required.
Mojolearn puts laptop and desktop GPUs to work on classical machine learning. In a benchmark on an M4 MacBook,
Mojolearn trained gradient-boosted decision trees over 3× as fast per tree as CatBoost running on the CPU.
Mojolearn also offers a fast mode for faster training and inference without guaranteeing bitwise identity
across devices.

    KMeans(n_clusters = 3)

Models are made with keywords, fitted with `fit!(model, X[, y])`
and used with `predict`, `transform`, `predict_proba`, `score` and the other methods of the reference API. `X` is a
matrix with one row per sample and one column per feature, passed to the core as it is.

The library is loaded when the package loads: the native library Pkg installed with the package, or a library of
your own named by MOJOLEARN_LIB_DIR and MOJOLEARN_RUNTIME_LIB_DIR (MOJOLEARN_LIB_NAME chooses a GPU column or the
fast mode): see the README.
"""
module Mojolearn

# the manifest's ABI words, the schema hash and the public constants (generated)
include("constants_generated.jl")
# the hand-written runtime: library loading, values, arrays, errors, lifetime
include("runtime.jl")
# the estimators and their methods (generated from capi/mojolearn_api.json)
include("estimators_generated.jl")
# the public functions (generated)
include("functions_generated.jl")

# the generator kept attributes off the model struct's fields by its own list: the two must agree (checked when the
# package is compiled, never per call)
Set(_FIELDS) == Set(_GENERATED_MODEL_FIELDS) ||
    error("Mojolearn: the model fields of src/runtime.jl $(_FIELDS) differ from MODEL_FIELDS of " *
          "tools/ops/adapter_templates/julia_template.py $(_GENERATED_MODEL_FIELDS): update the template and regenerate")

# THE ONE CALL PATH, PRECOMPILED (wave 10, Andrew 2026-12-12): the generic entries every generated wrapper forwards to
# take the model `@nospecialize` (src/runtime.jl), so one compiled instance serves every estimator; these directives
# compile it into the package image for the common data types, so a process (each test shard, each user session) does
# not compile it again on its first fit and call. Base's `precompile` only: no dependency, nothing run, no library
# call (the C library is loaded at __init__, after this). A signature that does not match compiles nothing.
let
    precompile(_fit!, (Estimator, _Method, Any, Any, Any, Any))
    precompile(_apply, (Estimator, _Method, Any, Any, Any, Any))
    precompile(_function_call, (_Function, NamedTuple, NamedTuple, Any))
    precompile(_keywords, (Any,))
    precompile(_construct_any, (Type, String, Any, NamedTuple, Any))
    # the data describers the path reaches for the common arrays (specialized on the array type, as before)
    for X in (Matrix{Float64}, Matrix{Float32}, Vector{Float64}, Vector{Float32}, Vector{Int64}, Vector{Int32})
        precompile(_array_arg, (X, String))
    end
    precompile(_present, (Estimator, Int64, String, Bool))
    precompile(_live, (Estimator,))
    precompile(close, (Estimator,))
end

export AbstractEstimator, Estimator, MojolearnError, attribute, set_attribute!, from_framework, fitted_digest, training_digest, mojolearn_column,
       mojolearn_version, numeric_mode_used, vendor_used, set_params!, get_params, clone_model, save_model, load_model,
       model_format, save_state, restore_state, SavedState, MojolearnTensor, DigestRecord, check_result,
       ArrowColumn, arrow_release,
       # lane w687 (L4): the owner of a DLPack tensor (the direct form in, a run's device outputs out)
       DLPackOwner, dlpack_out, release!,
       # lane w691: a Julia array lent as a CPU DLPack tensor (made by the core)
       dlpack_lend,
       # lane w885: the library's functions in an ops Session (s.fft.rfft(x)) and a sparse matrix of its tensors; lane
       # w897: its estimators there (s.PCA())
       SessionFunctions, SessionEstimator, sparse_tensor

function __init__()
    _load_library()
    _check_library()
    _SESSION[] = (time_ns() ⊻ (UInt64(getpid()) << 40)) | UInt64(1)
    _COLUMN[] = _read_column()
    atexit(() -> (_EXITING[] = true; nothing))      # finalizers at exit make no C call (src/runtime.jl _EXITING)
    # every method's operation words and every function's id, read ONCE here (each call then looks nothing up)
    foreach(_resolve!, _METHODS)
    foreach(_resolve!, _FUNCTIONS)
    return nothing
end

end # module Mojolearn
