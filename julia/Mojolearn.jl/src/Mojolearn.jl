# SPDX-License-Identifier: Apache-2.0
"""
    Mojolearn

Mojolearn for Julia (beta): every estimator and function of the Mojolearn core, through its C library
(libmojolearn_core). Models are made with keywords (`KMeans(n_clusters = 3)`), fitted with `fit!(model, X[, y])`
and used with `predict`, `transform`, `predict_proba`, `score` and the other methods of the reference API. `X` is a
matrix with one row per sample and one column per feature, passed to the core as it is.

The library is found when the package loads, through MOJOLEARN_LIB_DIR and MOJOLEARN_RUNTIME_LIB_DIR (and
MOJOLEARN_LIB_NAME for a GPU column or the fast mode): see the README.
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

export AbstractEstimator, Estimator, MojolearnError, attribute, set_attribute!, from_framework, fitted_digest, training_digest, mojolearn_column,
       mojolearn_version, numeric_mode_used, vendor_used, set_params!, get_params, clone_model, save_model, load_model,
       model_format, save_state, restore_state, SavedState, MojolearnTensor, DigestRecord, check_result,
       DLPackTensor, dlpack_free, ArrowColumn, arrow_release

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
