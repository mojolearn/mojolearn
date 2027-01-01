# SPDX-License-Identifier: Apache-2.0
"""THE JULIA TEMPLATE (tools/ops/gen_adapters.py --lang julia; lane A-JULIA, 2026-12-06).

Writes, from capi/mojolearn_api.json and the member and function conformance of capi/tests/conformance.d (the
function cases INLINE: handed over by gen_adapters.py as `render(..., function_conformance=)`; this template opens no
file):

    julia/Mojolearn.jl/src/constants_generated.jl    the manifest's ABI words and schema hash (the runtime reads them),
                                                     one submodule per public module holding its constants
    julia/Mojolearn.jl/src/estimators_generated.jl   one generic function per offered method name, one constructor per
                                                     offered estimator (`KMeans(; n_clusters = 3)`), its methods, the
                                                     little data the runtime reads (value forms, attribute ranks)
    julia/Mojolearn.jl/src/functions_generated.jl    the public functions, in their modules' submodules
    (lane adapters-thin Layer 3: no conformance file: test/runtests.jl reads src/capi/tests/conformance.d)

The runtime is hand-written and generic: julia/Mojolearn.jl/src/runtime.jl (library loading, values, arrays, errors,
lifetime). Nothing here knows a default, a check or a storage place: every default stays the core's (a keyword not
given is not sent: its Julia default is the runtime's internal `_UNSET`; `nothing` is Python's None and is sent as
None), every refusal is the core's text.

THE NAME RULE (one rule, collisions refused in words):
  - an estimator keeps its Python class name (`KMeans`), a type alias of the runtime's `Estimator{:KMeans}`;
  - a method keeps its Python name, with `!` appended when it changes the model (op FIT or PARTIAL_FIT: `fit!`,
    `fit_predict!`, `fit_transform!`, `partial_fit!`);
  - a method's POSITIONAL arguments follow the manifest's `positional` order (Python's: X, then y): `model, X` and,
    where Python's method has a y (a fit, a partial_fit and a score always do: KMeans.fit(X, y=None) included), `y`
    third, defaulting to `nothing` (a y not given is not sent: the core refuses a missing required y in Python's words;
    a y the C method does not read, KMeans', is not sent either: Python ignores it). The inputs after them in that
    order (sample_weight) are KEYWORDS of the same name (Julia's form of an optional argument); an order the rule
    cannot express is refused in words;
  - a parameter keeps its Python name as a keyword (a Julia reserved word is written var"name");
  - EVERY generated name goes through ONE function, names.ident("julia", name, kind) (adapter_templates/names.py;
    lane adapter-names, 2026-12-09): a dotted core name (a class-scoped function `Class.method`) joins its parts with
    "_" (`LanguageModelTrainer_parameter_registry`: Julia exported the dotted name as written and the package
    did not parse); a reserved word is written var"name" where it is a keyword argument or a NamedTuple key, and
    takes "_" after it anywhere else (Session's methods `where` and `outer`: `where_`, `outer_`); the generated docs
    of a renamed definition give its core name;
  - a function keeps its Python name inside the submodule of its Python module; the submodule is named in Julia's
    CamelCase form for a module (module_names: "fft" -> `Fft`, "models.config" -> `ModelsConfig`; + "Module" where
    that meets a package name; the top-level module "": the package itself), so no snake_case function, method or
    constant name can meet a submodule (lane ADAPTER-FIX: the submodule `covariance` met VariogramModel's method
    `covariance`, and a module binds its own name, so fft.fft could not be defined in a submodule `fft`); a constant
    likewise; a function or constant named as its submodule, `eval`, `include` or `Mojolearn` (every submodule binds
    them) is refused;
  - a name defined in the package itself (an estimator, a module, a top-level function or constant) that Julia's Base
    exports (JULIA_BASE_NAMES, a fixed list documented below) is REFUSED by the generator: not offered, listed with
    its reason, so `using Mojolearn` never shadows Base and the package never fails to load on a name its runtime
    already took from Base. A METHOD of such a name (a splitter's `split`), and a named constructor of one
    (Checkpoint.open: `Base.open(::Type{Checkpoint}; ...)`), extends Base's function for the estimator's type instead
    (`Base.split(model::KFold, X)`: shadows nothing). A function or constant inside a public module's submodule shadows
    nothing outside it and keeps its name; a TOP-LEVEL function of such a name (cumsum, cumprod) is defined in the
    package unexported and called qualified (`Mojolearn.cumsum(x)`), so it too shadows nothing (lane w620b: they were
    left out, and every function of the schema exists in every language);
  - a name that collides with another generated or runtime name is refused the same way (rule zero: listed in the
    generated file's header with its reason, never silently dropped or renamed). `identifiers(plans)` answers every
    name written, for the generator's name check (tools/ops/check_adapter_names.py).

What is offered (lane A3-JULIA, ABI 10): every estimator and method of the manifest the Julia runtime has a form for
(`julia_offered`: offer.py's estimator rules, then this runtime's method rules `julia_method_reason`, read from the
manifest; each method or estimator left out is listed with its reason). The runtime serves methods without X, a y for
TRANSFORM (a label transformer's, a splitter's), outputs kept in a RESULT (read by name: get_feature_names_out's names,
a splitter's folds), X of rank 3, a sparse X (SparseArrays, optional), partial_fit's `classes`, handle-valued attributes
(a model you own) and attributes shaped by a setting; a method marked "protocol" (Python's __len__ / __iter__ /
__getitem__) extends Base.length / Base.iterate / Base.getindex for the estimator's type.

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (tools/ops/adapter_templates/
plan.py `build_plans`) and this module reads only the plans; Julia's offer differences are JULIA_RULES (the class
offered without a fit) and `julia_method_reason` (this runtime's forms, read from a method plan). The helpers tests call
with a manifest method (`julia_call`, `julia_method_reason`, `slot_keywords`) make its plan first.
"""
import json
import re
from pathlib import Path

from adapter_templates import names
from adapter_templates import plan
from adapter_templates import cross_language
from adapter_templates import forms_expect
from adapter_templates import views

LANG = "julia"
PKG = "julia/Mojolearn.jl"
HEAD = "# GENERATED by tools/ops/gen_adapters.py --lang julia from capi/mojolearn_api.json; do not edit."
REGEN = ("# Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_function_schema.py && "
         "python3 tools/ops/gen_adapters.py --lang julia.")

# Julia's reserved words (the one table: names.RESERVED["julia"]): a keyword argument or NamedTuple key of such a name
# is written var"name"; any other name of it takes "_" (names.ident)
JULIA_KEYWORDS = names.RESERVED["julia"]
# THE BASE NAMES (the fixed, documented list the name rule refuses): the names Julia's Base (and Core) export in
# Julia 1.9 .. 1.13 that a scikit-learn-style method, estimator, module, function or constant name can meet, plus
# every Base name src/runtime.jl and src/Mojolearn.jl call (defining one of those in the package after the runtime
# used it is a load error). The generator is Python and cannot ask Julia, so the list is written here once; a Base
# export missing from it shows at package load (a redefinition error, or `using` warning that both Base and
# Mojolearn export the name): add it here, never rename the generated name.
JULIA_BASE_NAMES = {
    # numbers and math
    "abs", "abs2", "acos", "asin", "atan", "angle", "big", "binomial", "cbrt", "ceil", "cld", "clamp", "cmp",
    "complex", "conj", "copysign", "cos", "cosh", "deg2rad", "div", "divrem", "eps", "exp", "exp10", "exp2", "expm1",
    "factorial", "fld", "float", "floatmax", "floatmin", "floor", "fma", "gcd", "hypot", "imag", "inv", "isapprox",
    "isequal", "isfinite", "isinf", "isless", "isnan", "isone", "iszero", "lcm", "log", "log10", "log1p", "log2", "max",
    "min", "minmax", "mod", "mod1", "muladd", "one", "ones", "prevpow", "nextpow", "rad2deg", "rationalize", "real",
    "rem", "round", "sign", "signbit", "sin", "sincos", "sinh", "sqrt", "tan", "tanh", "trunc", "typemax", "typemin",
    "widen", "zero", "zeros", "rand", "randn", "kron",
    # collections and arrays
    "accumulate", "all", "allequal", "allunique", "any", "append!", "argmax", "argmin", "axes", "cat", "circshift",
    "collect", "count", "cumprod", "cumsum", "delete!", "deleteat!", "diff", "dropdims", "eachcol", "eachindex",
    "eachrow", "eachslice", "empty", "empty!", "extrema", "fill", "fill!", "filter", "filter!", "findall", "findfirst",
    "findlast", "findmax", "findmin", "findnext", "findprev", "first", "foldl", "foldr", "foreach", "get", "get!",
    "getindex", "haskey", "hcat", "in", "insert!", "intersect", "invperm", "isempty", "issorted", "issubset", "keys",
    "last", "length", "map", "map!", "mapreduce", "maximum", "merge", "merge!", "minimum", "ndims", "only", "pairs",
    "parent", "partialsort", "permutedims", "pop!", "popfirst!", "prepend!", "prod", "push!", "pushfirst!", "range",
    "reduce", "repeat", "replace", "reshape", "resize!", "reverse", "searchsorted", "searchsortedfirst",
    "searchsortedlast", "selectdim", "setdiff", "setindex!", "similar", "size", "sizehint!", "sort", "sort!",
    "sortperm", "splice!", "stack", "step", "strides", "sum", "symdiff", "union", "unique", "unique!", "values", "vcat",
    "vec", "view", "zip",
    # text, IO, the system
    "close", "contains", "display", "dump", "endswith", "eof", "error", "flush", "isfile", "isopen", "join", "joinpath",
    "lowercase", "match", "occursin", "open", "parse", "position", "print", "println", "read", "readline", "repr",
    "reset", "run", "seek", "show", "showerror", "skip", "split", "sprint", "startswith", "string", "strip",
    "summary", "tryparse", "uppercase", "write", "mark", "peek",
    # the files src/runtime.jl reads to find the package's artifacts (`_artifact_lib_dir`, `_joined_lib_dir`)
    "basename", "dirname", "isdir", "islink", "ispath", "mkpath", "mktempdir", "mv", "pkgdir", "readdir", "rm",
    "symlink",
    # tasks, locks, memory, reflection
    "atexit", "convert", "copy", "deepcopy", "eltype", "enumerate", "eval", "fetch", "fieldnames", "finalize",
    "finalizer", "getfield", "getpid", "unsafe_string", "PermutedDimsArray",
    "getproperty", "hasfield", "hash", "hasmethod", "identity", "include", "isready", "lock", "methods", "nameof",
    "notify", "pointer", "propertynames", "schedule", "setproperty!", "sizeof", "sleep", "take!", "put!", "time",
    "time_ns", "transpose", "trylock", "typeof", "unlock", "wait", "yield",
    # types and modules
    "AbstractArray", "AbstractDict", "AbstractString", "AbstractVector", "AbstractMatrix", "Array", "Bool", "Channel",
    "Char", "Complex", "Condition", "Core", "DataType", "Dict", "Event", "Exception", "Expr", "Function", "IO",
    "Integer", "Iterators", "Main", "Base", "Matrix", "Missing", "Module", "NamedTuple", "Nothing", "Number", "Pair",
    "Ptr", "Rational", "Real", "Ref", "Set", "Some", "String", "Symbol", "Task", "Threads", "Timer", "Tuple", "Type",
    "Union", "Val", "Vector", "GC", "Libc", "Sys", "Docs", "Meta", "Math"}


def base_refusal(name, what):
    """Refuse (rule zero) a package-level generated name that Julia's Base exports (JULIA_BASE_NAMES)."""
    if name in JULIA_BASE_NAMES:
        raise Refused("%s %s is a name Julia's Base exports: defined in the package it would shadow Base" % (what, name))
    return name
# The names the hand-written runtime defines in the package (src/runtime.jl, src/Mojolearn.jl): a generated name equal
# to one is not offered.
RUNTIME_NAMES = {
    "Mojolearn", "Estimator", "AbstractEstimator", "MojolearnError", "attribute",
    # lane thin9-g2: the fitted-attribute assignment over mojolearn_estimator_set_attribute (src/runtime.jl)
    "set_attribute!", "from_framework",
    # lane adapt2: digest's record value (lane thin8-g2: tuple_texts deleted, a list of tuples is one TREE)
    "DigestRecord", "check_result",
    "fitted_digest", "mojolearn_column", "set_params!", "get_params", "save_state", "restore_state", "SavedState",
    "SCHEMA_HASH", "Libdl",
    # pass 3 wave 1 (W1C-GEN reserved them; lane A3-JULIA's runtime defines them, src/runtime.jl): the functions the
    # ABI 10 entries give. attribute_shape and result stay reserved: attribute(model, name) serves both forms
    "training_digest", "numeric_mode_used", "vendor_used", "save_model", "load_model", "clone_model",
    "attribute_shape", "result", "model_format", "mojolearn_version"}
# The fields of the runtime's `Estimator` (src/runtime.jl): an attribute of the same name cannot be a property
# (`model.name`); it stays readable as attribute(model, :name).
# (lane thin8-g2: "grid" deleted, the core answers the grid it holds)
MODEL_FIELDS = ("handle", "family", "mask", "session", "params", "fitted", "state_lock", "lent", "held",
                "kept_forms", "kept_next", "form_own")
#: the Julia protocol of a method the manifest marks "protocol" (Python's __len__ / __iter__ / __getitem__ / __call__):
#: Base's function, extended for the estimator's type (not a package-level name: it shadows nothing), and the runtime
#: body; "call" makes the model a functor (`model(X; kwargs...)`, Julia's form of Python's model(X))
PROTOCOLS = {"len": ("Base.length", "_protocol_length"), "iter": ("Base.iterate", "_protocol_iterate"),
             "getitem": ("Base.getindex", "_protocol_getindex"), "call": ("(model)", "_apply"),
             # audit doors-data D (WaveletPacket's node edit): Python's __setitem__ as Julia's `model[key] = value`
             "setitem": ("Base.setindex!", "_apply"),
             # lane w646 (method parity; was LEFT "protocol contains has no Julia form", 3 classes): Python's
             # __contains__ (`name in checkpoint`) as Julia's `name in model` (Base.in of our own type)
             "contains": ("Base.in", "_call_rich")}
#: the Base functions the runtime extends for every model (src/runtime.jl: close, show, getproperty, propertynames,
#: broadcastable, deepcopy_internal) and those a protocol method generates (PROTOCOLS, firstindex / lastindex): a Python
#: method of one of these names is not offered (it would replace the runtime's method for its type)
RUNTIME_BASE_METHODS = {"close", "show", "getproperty", "propertynames", "broadcastable", "deepcopy", "showerror"}
PROTOCOL_BASE_METHODS = {"length", "iterate", "getindex", "firstindex", "lastindex"}
#: the inputs the Julia runtime passes: X (a matrix, a rank-3 array, a sparse matrix where the method takes one, or none
#: where it is optional), y, sample_weight, and (lane W2-GEN, plan.KEYWORD_INPUTS) exog, lengths and classes as
#: array-valued keywords of the call (ARRAY / INTEGERS / TEXTS under the input's name)
JULIA_INPUTS = {"X", "y", "sample_weight"} | plan.KEYWORD_INPUTS
#: JULIA'S OFFER RULES (plan.estimator_left_reason): a class is offered without a fit when it is predict-only, a named
#: constructor's class, or a family with no fit whose methods include one of the rich form (plan "rich"; the shared
#: rule asks for an admit method); its fit by `julia_method_reason`
JULIA_RULES = dict(plan.OFFER_RULES)  # (adapters4: "fitless" "rich" is the shared rule now)
#: the buffer runtime's rule (plan.buffer_method_reason) as Julia's: the inputs it passes, its name in the words
#: audit w660a (method parity; was LEFT "an output of dtype C64 has no Julia array form here": RealSHT.__call__,
#: RealVectorSHT.__call__): the rows dtypes the runtime writes, BUFFER_ROW_DTYPES and C64, which `_apply`'s presented
#: form already allocates as the core presents it (src/runtime.jl `_formed_call` -> `_form_x_array` / `_form_array`
#: with `_io_type(_DTYPE_C64)` = ComplexF32, one buffer, the core writing it); no runtime change, no other method's form
JULIA_BUFFER_RULES = {"inputs": JULIA_INPUTS, "language": "Julia", "row_dtypes": plan.BUFFER_ROW_DTYPES + ("C64",)}
#: (adapters4, difference 4: a fit's keyword arrays' dtypes are the plan's, plan.KEYWORD_ARRAY_DTYPES: every core real
#: taken as given, the core casts once; the same block in MATLAB)
#: (the value forms of the keyword inputs are the plan's, plan.KEYWORD_INPUT_WORDS: adapters4, difference 7)
# (ABI 14, lane adapters2: the generated attribute table of ranks and dtypes is gone: every attribute is read in the
# form the core presents, mojolearn_estimator_attribute_form)
# a method generic's documentation by its Python name (any other: GENERIC_DOC)
METHOD_DOCS = {
    "fit": ("model, X[, y]; sample_weight = nothing, kwargs...",
            "Fit `model` on `X` (rows = samples, columns = features) and, where the estimator takes them, the targets "
            "or class labels `y`; returns `model`. Keywords are the Python fit method's, checked by the core."),
    "fit_predict": ("model, X[, y]; sample_weight = nothing, kwargs...",
                    "Fit `model` as `fit!` does and return the training rows' predictions from the same call."),
    "fit_transform": ("model, X[, y]; sample_weight = nothing, kwargs...",
                      "Fit `model` as `fit!` does and return the transformed training rows from the same call."),
    "partial_fit": ("model, X[, y]; sample_weight = nothing, kwargs...",
                    "Fit `model` on one more batch; returns `model`."),
    "predict": ("model, X; kwargs...",
                "The predictions of a fitted model for the rows of `X`: values, class labels as the fit saw them, or "
                "cluster numbers from 0."),
    "predict_proba": ("model, X; kwargs...",
                      "The probability of each class (columns in the order of `model.classes_`) for each row of `X`."),
    "transform": ("model, X; kwargs...", "The rows of `X` transformed by a fitted model."),
    "inverse_transform": ("model, X; kwargs...", "Map transformed rows back to the original space."),
    "score": ("model, X[, y]; sample_weight = nothing, kwargs...",
              "The estimator's default score on `X` (and `y`): accuracy for a classifier, R^2 where the estimator "
              "serves it, the estimator's own score elsewhere."),
    "decision_function": ("model, X; kwargs...", "The decision function of a fitted model for the rows of `X`."),
}
# (2026-12-16) a generic shared by models whose methods of this name differ: what each model's method does, takes and
# returns is in that model's docstring, under "# Methods" (the schema's method "doc")
GENERIC_DOC = ("model, X; kwargs...",
               "The fitted model's `%s` (the Python method of that name): see the model's own docstring, under "
               "\"Methods\", for what it does, takes and returns.")
NUMBERS = {"inf": "Inf", "-inf": "-Inf", "nan": "NaN"}


Refused = names.Refused  # what Julia cannot express, with the words


# ---- names


def method_name(m):
    """The Julia generic of a method plan: its PUBLIC name (plan "public": MCMC's fit is Python's `run`, so `run!`), `!`
    when it changes the model (julia_offered refuses one that is a Base name)."""
    name = identifier(m["public"], "method")
    return name + "!" if m["op"] in ("FIT", "PARTIAL_FIT") else name


#: the runtime's functions that are the core's methods of those names, for every model (src/runtime.jl): no second one is
#: written. A method with any other name of the runtime's takes a trailing "_"
RUNTIME_ANSWERED = {"vendor_used", "numeric_mode_used"}


def julia_call(m):
    """The slot's call form (src/runtime.jl `_Method.call`): the plan's route as a Julia symbol (:names, :result,
    :core), :self for the model from an operation that is not a fit (`self_call`), or :scalar for one number from an
    operation that is not SCORE (`scalar_call`, lane w660)."""
    mp = plan.method_of(m)
    if self_call(mp):
        return ":self"
    return ":scalar" if scalar_call(mp) else ":" + mp["route"]


def keyword(name):
    """A keyword argument, binder or NamedTuple key: names.ident (a reserved word written var"name", which Julia reads
    as the core's name)."""
    return names.ident("julia", name, "keyword")


def pascal(name):
    """The parts of a name split at "_" and ".", each with its first letter upper-cased, joined (models.config ->
    ModelsConfig)."""
    return "".join(p[:1].upper() + p[1:] for p in name.replace(".", "_").split("_") if p)


#: the names every submodule binds besides its functions and constants: its own name (a Julia module binds itself),
#: `eval` and `include` (every non-bare module's), and `Mojolearn` (its `import ..Mojolearn`); a function or constant
#: of one of these names is refused in words
SUBMODULE_NAMES = {"eval", "include", "Mojolearn"}


def package_names(plans):
    """Every name the package itself defines or takes besides the submodules: the runtime's, Base's (JULIA_BASE_NAMES),
    the reserved words, every estimator of the manifest (offered or not: a submodule name never depends on what this
    runtime serves), every offered method generic, and every top-level function and constant."""
    taken = set(RUNTIME_NAMES) | JULIA_BASE_NAMES | JULIA_KEYWORDS
    taken |= {identifier(e["name"], "estimator") for e in plans["estimators"]}
    taken |= set(generic_names(julia_offered(plans)[0]))
    taken |= {identifier(f["name"], "function") for f in plans["functions"] if not f["module"]}
    taken |= {identifier(c["name"], "constant") for c in plans["constants"] if not c["module"]}
    return taken


def module_names(plans):
    """THE SUBMODULE RULE (lane ADAPTER-FIX, 2026-12-06): {Python module: its Julia submodule, or a Refused}. A
    submodule is named in Julia's form for a module, CamelCase: pascal(module) (fft -> Fft, model_selection ->
    ModelSelection, models.config -> ModelsConfig). A function, a method generic and a constant keep Python's snake_case
    names, so a submodule never meets one: not a package-level method generic (the precompile error "cannot define
    function covariance; it already has a value": the submodule `covariance` and VariogramModel's method `covariance`),
    and not a function of its own (a Julia module binds its own name: fft.fft and resample.resample could not be
    defined in submodules `fft` and `resample`). A submodule name that still meets a package name (an estimator class,
    a Base or runtime name: package_names) takes the suffix "Module"; one that meets even then, or another
    submodule's, is refused in words (rule zero)."""
    taken = package_names(plans)
    found, used = {}, {}
    modules = [x["module"] for x in plans["functions"] + plans["constants"] if x["module"]]
    for module in modules:
        if module in found:
            continue
        # (the name rule, names.ident, makes any module name an identifier: no "not an identifier" refusal is left)
        jname = identifier(pascal(module), "module")
        if jname in taken:
            jname += "Module"
        if jname in taken or jname in used:
            found[module] = Refused("module %s's submodule %s is also %s" % (
                module, jname, "the module %s's" % used[jname] if jname in used else "a name of the package"))
        else:
            found[module] = jname
            used[jname] = module
    return found


def module_name(module, modules):
    """The submodule of a public module (module_names), or Refused raised in words."""
    jname = modules[module]
    if isinstance(jname, Refused):
        raise Refused(str(jname))
    return jname


def identifier(name, kind):
    """A generated name that is not a keyword argument (an estimator, a method generic, a function, a constant, a type;
    `kind` a names.KINDS word): names.ident, the one name rule (a dot joined with "_", a reserved word with "_" after
    it)."""
    return names.ident("julia", name, kind)


def renamed_doc(core, kind):
    """The docs' sentence giving the core name of a definition the name rule renamed (names.renamed_doc), else []."""
    return [names.renamed_doc(core)] if names.renamed("julia", core, kind) else []


def slot_of(prefix, *parts):
    """A slot constant's name: the prefix and each core name's plain form (names.plain: a dot joined with "_"), so a
    slot never needs a rename (`_F_fft_fft`, `_M_KMeans_fit`)."""
    return prefix + "_".join(names.plain("julia", p) for p in parts)


# ---- literals


def jl_string(text):
    """A Julia string literal (UTF-8 as it is; `$` escaped: Julia interpolates it)."""
    return json.dumps(text, ensure_ascii=False).replace("$", "\\$")


def doc_text(text):
    """Text inside a Julia \"\"\" docstring: backslash and `$` escaped, no closing quotes inside."""
    return text.replace("\\", "\\\\").replace("$", "\\$").replace('"""', '\\"\\"\\"')


def jl_float(v):
    text = repr(float(v))
    return NUMBERS.get(text, text)


def jl_value(v):
    """A manifest value as a Julia literal: nothing, true / false, an Int64, a Float64, a String, a Vector, a Dict
    (Julia infers the element types)."""
    if v is None:
        return "nothing"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        if not -2 ** 63 <= v < 2 ** 63:
            raise Refused("the integer %d does not fit an Int64" % v)
        return str(v)
    if isinstance(v, float):
        return jl_float(v)
    if isinstance(v, str):
        return jl_string(v)
    if isinstance(v, (list, tuple)):
        return "[%s]" % ", ".join(jl_value(x) for x in v)
    if isinstance(v, dict):
        return "Dict(%s)" % ", ".join("%s => %s" % (jl_string(str(k)), jl_value(x)) for k, x in v.items())
    raise Refused("a value of type %s has no Julia form" % type(v).__name__)


def default_doc(p):
    if p["required"]:
        return "required"
    if p["has_default_number"]:
        return "default `%s`" % NUMBERS[str(p["default_number"])]
    if p["default"] is None:
        return "default `nothing`"
    try:
        return "default `%s`" % jl_value(p["default"])
    except Refused:
        # (a default with no Julia literal: documented as the core's; a template never raises on a manifest)
        return "default: the core's"


def doc_line(text):
    return text.replace("\n", " ")


# ---- what Julia offers


def julia_method_reason(m):
    """Why the Julia runtime has no form for a method plan, or None (offered): plan.buffer_method_reason by
    JULIA_BUFFER_RULES, with a positional order whose names after the head are Python's positional KEYWORDS offered
    (`keyword_tail`)."""
    mp = plan.method_of(m)
    if keyword_tail(mp) or python_order(mp) is not None:
        mp = dict(mp, head_refusal=None)
    if rows_of_three(mp):
        # thin6-g2b: a rows output of three axes ([n,t,f]: a Mamba block's forward / step) is written by `_form_array`
        # at the rank and extents the core presents (mojolearn_member_output_form): the buffer rule's other checks
        # (its dtype) still apply
        mp = dict(mp, output_columns="k")
    reason = plan.buffer_method_reason(mp, JULIA_BUFFER_RULES)
    if reason is not None and self_call(mp) and reason.startswith("returns the model from"):
        # thin6-g2b: the model from an operation that is not a fit (Sequential.add and its layer verbs, a module's
        # load_state_dict) is `_apply`'s :self call: the call, then the model (src/runtime.jl `_apply`)
        return None
    # (lane w660: one number from an operation that is not SCORE, which the buffer rule no longer leaves out, is
    # `_apply`'s :scalar call, `scalar_call`)
    return reason


def self_call(mp):
    """True for a method the runtime answers with the model from an operation that is not a fit (call form :self): its
    output form "self", its op neither FIT nor PARTIAL_FIT, not rich, the core route."""
    return (mp["output_form"] == "self" and mp["op"] not in ("FIT", "PARTIAL_FIT") and not mp["rich"]
            and mp["route"] == "core")


def scalar_call(mp):
    """True for a method the runtime answers as one number from an operation that is not SCORE (call form :scalar, lane
    w660): its output form "scalar", its op not SCORE, not rich, the core route: exactly the methods
    plan.buffer_method_reason left out before lane w660 as "one number from an operation that is not SCORE", so no
    method offered before changes form. A SCORE keeps :core (its value word, no RESULT asked)."""
    return (mp["output_form"] == "scalar" and mp["op"] != "SCORE" and not mp["rich"] and mp["route"] == "core")


def rows_of_three(mp):
    """True for a rows output of three axes on the core route (the shape "[n,t,f]"): the runtime writes rank 3."""
    shape = mp.get("output_shape") or ""
    return (mp["output_form"] == "rows" and mp["route"] == "core" and mp["output_columns"] is None
            and len(shape.strip("[]").split(",")) == 3)


def python_order(mp):
    """thin6-g2 (the 17 methods thin5-g2 left refused): the Julia arguments of a method whose positional order the
    head rule refuses for X or y after another name (forecasters' fit(y, X=None), estimate_att(y, X, treatment),
    IPWEstimator.fit(X, treatment, y, p)) or for an input's Python alias (PLS's fit(X, y=None, Y=None)): [(name, role)]
    in Python's order, role "data" (X or y: the call's X / y), "alias" (an input's alias: handed to its input when
    that is not given, as Python's template does), "unused" (a name Python never reads: taken and dropped), "input"
    (another input, sent as a keyword) or "keyword" (Python's positional keyword); None when the order is not refused
    that way (`keyword_tail` takes it), names something else, or names X / y twice. The method is then
    `name(model, <Python's order>...; kwargs...)` (`python_order_def`)."""
    refusal = mp.get("head_refusal")
    if not refusal or refusal[0] != "keyword" or keyword_tail(mp):
        return None
    inputs = {i["name"] for i in mp["inputs"]}
    aliases = {a: t for a, t in (mp.get("python_input_alias") or {}).items() if t in inputs}
    unused = set(plan.unused_names(mp)) - set(aliases)
    keywords = set(mp.get("python_positional") or []) - inputs - unused - set(aliases) - {"X", "y", "kwargs", "model"}
    roles = []
    for n in refusal[1]:
        if n in ("X", "y") and n in inputs:
            role = "data"
        elif n in aliases:
            role = "alias"
        elif n in unused:
            role = "unused"
        elif n in inputs:
            role = "input"
        elif n in keywords:
            role = "keyword"
        else:
            return None
        roles.append((n, role))
    names = [n for n, _ in roles]
    if len(set(names)) != len(names):
        return None
    return roles


def keyword_tail(mp):
    """lane thin5-g2 (D4): True when the plan's head rule refuses the method's positional order only for names after
    the head that are Python's positional KEYWORDS (plan "python_positional": a splitter's split(X, y=None,
    groups=None), get_n_splits likewise, get_feature_names_out(input_features)). Julia takes them as it takes every
    keyword (`split(model, X; groups = g)`) and, by feature 16 (method_def), also as optional positional arguments after
    the data arguments in Python's order (`split(model, X, y, g)`); the core checks them as any keyword. (Was: refused
    with the head rule's words, so no Julia splitter offered split / get_n_splits.) An order that puts X or y after
    another name (forecast(y, h, X, ...), predict(h, X, level)) or names something that is neither an input nor such a
    keyword (a python_unused name, an input's alias) stays refused in the head rule's words."""
    refusal = mp.get("head_refusal")
    if not refusal or refusal[0] != "keyword":
        return False
    inputs = {i["name"] for i in mp["inputs"]}
    # (an unused name or an input's alias, plan.unused_names, is no keyword the core takes: such an order stays refused)
    keywords = (set(mp.get("python_positional") or []) - inputs - set(plan.unused_names(mp))
                - {"X", "y", "kwargs", "model"})
    tail = list(refusal[1])[len(mp["head"]):]
    return bool(tail) and all(n in inputs - {"X", "y"} or n in keywords for n in tail)


def rich_literal(m, keyword_arrays=False):
    """The slot's `_Rich` (src/runtime.jl): Python's positions, the array block, the outputs, the input forms, from the
    method plan. `keyword_arrays`: the block of a fit given keyword arrays (the plan's `keyword_arrays`, each of
    KEYWORD_ARRAY_DTYPES; the outputs those of the method's output form)."""
    if keyword_arrays:
        # (lane adapt2: an admit method's order is Python's, block_signature's: the plan's admit orders)
        order = m["keyword_admit_order"] if m["call"] == "admit" else m["rich_positional_order"]
        block = m["keyword_arrays"]
        listed = m["form_outputs"]
    else:
        # (adapters4, difference 2 closed: the shared rich slots, plan "rich_positional_order"; before
        # block_positional_order, which left unused names out and shifted the later slots)
        # (lane mlb-fix: THE LABEL SETS, plan `label_sets`: the one variadic array "y" is ONE positional argument, the
        # vector of the samples' label sets (`fit!(model, [[1, 2], [3]])`), the plan's `positional`; each set goes as a
        # block entry "y" (runtime.jl `_call_rich`: a declared array's value before the call's y))
        order = m["positional"] if m["label_sets"] else m["rich_positional_order"]
        block = m["arrays"]
        listed = m["outputs"] or m["form_outputs"]
    held = [a["name"] for a in block if a["held"]]
    # adapters4 (genfix4 G4-2, plan "held_by"): array => the param whose model's held arrays it is
    held_by = [(a["name"], a["held_by"]) for a in block if a["held_by"]]
    arr = ["(%s, %s, %s, %s)" % (jl_string(a["name"]), "true" if a.get("role") == "inout" else "false",
                                 "true" if a["optional"] else "false", "true" if a["variadic"] else "false")
           for a in block]
    # (thin3-g2, thin2-core row 32: no text form per output: the core answers a "utf8" / "json" output as one TEXT
    # value and a "bool" one as BOOL in the RESULT)
    outs = ["(%s, :%s, %s, %s)" % (jl_string(o["name"]), o["kind_word"],
                                   jl_string(o["kind_name"] or o["estimator"] or ""), "true" if o["when"] else "false")
            for o in listed]
    # (adapters4, difference 3 closed: every alias of an input, plan "input_aliases", as MATLAB's runtime takes them;
    # before, Julia took an input's alias only when it had one)
    aliases = dict(m["input_aliases"])
    # (adapters4, difference 2: the unused names' slots, a value given there dropped)
    unused = m["rich_unused"] if order is m["rich_positional_order"] else []
    # lane w667 (task O, plan "holds"): the arrays the call adds to the model's held ones (add_param_group)
    holds = [a["name"] for a in block if a.get("holds")]
    tail = []
    if held or held_by or unused or holds:
        tail.append(jl_strings(held))
    if held_by or unused or holds:
        tail.append("Dict{String,String}(%s)" % ", ".join("%s => %s" % (jl_string(k), jl_string(v))
                                                          for k, v in held_by))
    if unused or holds:
        tail.append(jl_strings(unused))
    if holds:
        tail.append(jl_strings(holds))
    return "_Rich(%s, Tuple{String,Bool,Bool,Bool}[%s], %s, Tuple{String,Symbol,String,Bool}[%s], :%s, " \
           "%s, Dict{String,String}(%s)%s)" % (
               jl_strings(order), ", ".join(arr), "true" if m["arrays_named"] else "false", ", ".join(outs),
               m["x_dtype"] or "core", "true" if m["ragged"] else "false",
               ", ".join("%s => %s" % (jl_string(k), jl_string(v)) for k, v in aliases.items()),
               "".join(", " + t for t in tail))


def julia_estimator_reason(e):
    """Why the estimator plan is not offered in Julia, or None: the shared estimator rules (c_pending, no
    route), a specification / splitter offered without a fit,
    a class offered without a fit by JULIA_RULES, any other estimator only with a fit Julia offers."""
    return plan.estimator_left_reason(e, JULIA_RULES, julia_method_reason)


def julia_offered(plans):
    """The estimators Julia offers (julia_estimator_reason, julia_method_reason: this runtime's forms, read from the
    plans), the name rule applied: (estimators, left). Each offered estimator carries `offered_methods` and
    `offered_attributes`."""
    left = []
    estimators = plan.offer(plans["estimators"], julia_estimator_reason,
                            lambda e: dict(e, offered_methods=list(e["methods"])), left)
    out = []
    seen = {}
    named_seen = {}
    top_constants = {identifier(c["name"], "constant") for c in plans["constants"] if not c["module"]}
    for e in estimators:
        jname = identifier(e["name"], "estimator")
        named = e["constructs"]
        if named:
            # lane wire-gen (C56): a named constructor ("BpeTokenizer.from_files") is no type of its own: the
            # generic `from_files(::Type{BpeTokenizer}; ...)` (`named_constructor`); its Julia name by the name
            # rule (named_core: the core's)
            ctor = identifier(named[1], "method")
            # lane w620b (a parity defect: Checkpoint.open was LEFT, "a name Julia's Base exports"): a named
            # constructor of a Base name EXTENDS Base's function for the class's own type, the form a method of a Base
            # name takes (`Base.split(model::KFold, X)`): `Base.open(::Type{Checkpoint}; ...)` shadows nothing and
            # `open(Checkpoint; path = ...)` reaches it; no generic of the package's own and no export
            base_ctor = ctor in JULIA_BASE_NAMES
            # (audit: two entries of one class and one constructor name would define one `ctor(::Type{cls}; ...)`
            # twice: precompilation refuses the module; generation fails here instead)
            if (named[0], ctor) in named_seen:
                raise ValueError("julia_template: %s and %s are both the Julia constructor %s(::Type{%s}; ...)"
                                 % (named_seen[(named[0], ctor)], e["name"], ctor, named[0]))
            named_seen[(named[0], ctor)] = e["name"]
            out.append(dict(e, julia_name=None, named_ctor=(named[0], ctor), named_core=named[1],
                            julia_base_ctor=base_ctor, offered_methods=[], offered_attributes=[]))
            continue
        try:
            base_refusal(jname, "the estimator")
            if jname in RUNTIME_NAMES:
                raise Refused("the name %s is the runtime's" % jname)
            if jname in seen:
                raise Refused("the name %s is also %s's" % (jname, seen[jname]))
            if any(p["name"] == "kwargs" for p in e["params"]):
                raise Refused("a parameter named kwargs: the constructor's `kwargs...` carries the unknown names")
        except Refused as why:
            left.append((e["name"], None, "Julia: %s" % why))
            continue
        seen[jname] = e["name"]
        keep = []
        fit = None
        for m in e["offered_methods"]:
            if m.get("public_taken"):
                # lane fix-julia-r (2026-12-10, plan `public_taken`, as C++ / Rust / Go): Python's ONE name for two core
                # methods (Conv2d's forward on arrays and forward_tensor on a tape tensor id, both Python's `forward`,
                # chosen by the argument's type). Julia offers the second by its CORE name (forward_tensor). Before,
                # both were emitted as `forward(model::Conv2d, args...)`: Julia's "Method overwriting is not
                # permitted during Module precompilation" (12 NN layers' forward + backward, MoEBlock's backward) and
                # a LayerNorm / MoEBlock forward_tensor shadowing nothing but sharing forward's name
                m = dict(m, public=m["name"])
            why = julia_method_reason(m)
            if why:
                left.append((e["name"], m["name"], why if why.startswith("C path") else "Julia: %s" % why))
                continue
            if m.get("protocol"):
                # Python's __len__ / __iter__ / __getitem__: Base's protocol of the estimator's type (PROTOCOLS)
                if m["protocol"] not in PROTOCOLS:
                    left.append((e["name"], m["name"], "Julia: protocol %s has no Julia form" % m["protocol"]))
                else:
                    keep.append(m)
                continue
            name = method_name(m)
            if name.rstrip("!") in RUNTIME_NAMES or name in RUNTIME_NAMES:
                if name in RUNTIME_ANSWERED:
                    left.append((e["name"], m["name"], "Julia: the name %s is the runtime's, which answers it for every "
                                 "model" % name))
                    continue
                # (Session.save_state(path, params), a checkpoint's writer, beside the runtime's save_state(model), a
                # model's bytes: it was left out)
                m = dict(m, public=m["public"] + "_")
                name = method_name(m)
            # (a reserved word is no refusal: method_name renames it, names.ident: Session's `where` is `where_`)
            if name in top_constants:
                # lane ADAPTER-FIX: a package-level constant of the name holds a value; its generic could not be defined
                left.append((e["name"], m["name"], "Julia: the name %s is a top-level constant's" % name))
                continue
            if name in SUBMODULE_NAMES:
                # lane w640b (Sequential.eval, PyTorch's module mode): every Julia module binds its own `eval`, so
                # `eval(model)` in the caller's module is that module's eval (it would return the model, silently, with
                # no mode change) whether we extend Base.eval or Mojolearn.eval; refused as the rule above refuses a
                # function or constant of these names, naming the same call (`train` with mode false)
                left.append((e["name"], m["name"], "Julia: every module binds %s; call train(model, false) (the same "
                             "call)" % name))
                continue
            if name in JULIA_BASE_NAMES:
                # a method named as a Base function (a splitter's `split`) EXTENDS Base's function for the estimator's
                # type (`Base.split(model::KFold, X)`): a method of our own type shadows nothing, and `split(model, X)`
                # reads as Julia's own
                if name == "close" and not m.get("inputs"):
                    # lane w646 (method parity; was LEFT "Base.close is the runtime's for every model", 11 classes):
                    # Python's close() (a session's, a file's, a stream's) extends Base.close for THIS class only
                    # (dispatch on our own type, no piracy): the core's close method, then the runtime's free that
                    # every model's close does (src/runtime.jl `_close_with!`), so close(model) still frees it
                    keep.append(dict(m, julia_close=True, julia_hidden=True))
                    continue
                if name in RUNTIME_BASE_METHODS or name in PROTOCOL_BASE_METHODS:
                    # audit-a3-julia F4: the runtime (or a protocol) already extends this Base function for every model;
                    # a method of that name would replace it for this type (close(model) would no longer free it)
                    left.append((e["name"], m["name"], "Julia: Base.%s is the runtime's for every model" % name))
                    continue
                if not name[:1].islower():
                    # a Base type or module (Dict, Iterators, ...): no function to extend
                    left.append((e["name"], m["name"], "Julia: %s is a Base type or module, not a function" % name))
                    continue
                m = dict(m, julia_base=True)
            if m["constructor_fit"]:
                # lane W2-GEN (feature 16): the constructor takes the data and fits (WaveletPacket(data; ...)): the fit
                # keeps its slot for the constructor and has no fit! of its own
                m = dict(m, julia_hidden=True)
            if m["hidden"] or m["calls_functions"]:
                # lane adapt2 (nn2b2 W2, plan "hidden"): the adapter's own call (bind_params through `_bind_held`, an
                # io document behind attributes): its slot only, no generic; lane w885: Session's "function" is called
                # by its functions' names (s.fft.rfft(x), src/runtime.jl SessionFunctions)
                m = dict(m, julia_hidden=True)
            keep.append(m)
            if m["name"] == "fit":
                fit = m
        # lane fix-julia-r (2026-12-10): ONE Julia generic per name per estimator type. Two core methods offered under
        # one Julia name on one type either overwrite each other (the same signature: precompilation refuses the
        # module) or one silently takes the other's calls (different arities); a manifest that would do so fails
        # GENERATION here, naming both, never the package load
        # (audit: a protocol method takes its Base function's place in the same table: two methods of one protocol on
        # one type, Base.getindex twice, overwrite each other as two generics of one name do)
        generic = {}
        for m in keep:
            if m.get("julia_hidden"):
                continue
            if m.get("protocol"):
                g = PROTOCOLS[m["protocol"]][0]
            else:
                g = ("Base." if m.get("julia_base") else "") + method_name(m)
            if g in generic:
                raise ValueError("julia_template: %s: the core methods %s and %s are both offered as the Julia method "
                                 "%s(model::%s, ...): one would overwrite the other (give one its core name: plan "
                                 "`public_taken`)" % (e["name"], generic[g], m["name"], g, jname))
            generic[g] = m["name"]
        if fit is None and e.get("role") not in ("spec", "splitter") and not plan.offered_without_fit(e, JULIA_RULES):
            # (a SPEC / splitter value has no fit: its constructor is offered, to be passed to another estimator)
            left.append((e["name"], None, "Julia: its fit method is not offered"))
            continue
        attrs = []
        for a in e["attributes"]:
            if a.get("c_pending"):
                left.append((e["name"], a["name"], "C path: %s" % a["c_pending"]))
            # (lane w646, method parity: a meta-estimator's RESULT attribute, LEFT since lane GENFIX3 as "no Julia
            # reader of its fields here yet", is offered: `attribute(model, :name)` / `model.name` reads it through
            # src/runtime.jl `_present`, the one mojolearn_estimator_present_read every attribute takes, as R's
            # `attribute()` reads it: a RESULT form the nested value of its fields by name (`_result_value`), a state
            # form the new models (`_wrap_states`). No runtime change; nothing added to any other attribute's read)
            elif a["name"] in MODEL_FIELDS:
                left.append((e["name"], a["name"], "Julia: a field of the model struct has this name; read it with "
                                                   "attribute(model, :%s)" % a["name"]))
            else:
                attrs.append(a)
        out.append(dict(e, julia_name=jname, offered_methods=keep, offered_attributes=attrs))
    return out, left


# ---- the ABI words and the constants (src/constants_generated.jl)


def named_words(d):
    return "(%s,)" % ", ".join("%s = %d" % (k, v) for k, v in d.items())


def julia_functions(plans):
    """(offered function plans, left): a c_pending function is not offered; the name rule applied per module."""
    out, left = [], []
    claimed = {}
    modules = module_names(plans)
    for f in plans["functions"]:
        if f["c_pending"]:
            left.append((f["path"], None, "C path: %s" % f["c_pending"]))
            continue
        # the name rule (names.ident): a class-scoped function `Class.method` is `Class_method`, a reserved word takes "_"
        jname = identifier(f["name"], "function")
        # lane w620b (a parity defect: cumsum and cumprod were LEFT, "a name Julia's Base exports", so Julia offered
        # them nowhere): a top-level function of a Base name is defined in the package UNEXPORTED, called qualified
        # (`Mojolearn.cumsum(x)`, `ML.cumsum`), the form a submodule's function takes (`Mojolearn.linalg.inv`): `using
        # Mojolearn` brings no such name in, so it shadows nothing; Base's own cumsum is untouched (nothing in the
        # package calls a bare `cumsum`: the Session method is `Base.cumsum(model::Session, ...)`, qualified)
        unexported = not f["module"] and jname in JULIA_BASE_NAMES
        try:
            module = module_name(f["module"], modules) if f["module"] else ""
            if not f["module"] and jname in RUNTIME_NAMES:
                raise Refused("the name %s is the runtime's" % jname)
            if not f["module"] and jname in {m for m in modules.values() if isinstance(m, str)}:
                raise Refused("the name %s is a submodule's" % jname)
            if not f["module"] and jname in {e["name"] for e in plans["estimators"]}:
                # (a top-level function and an estimator class of one name: `const X = Estimator{:X}` and a function
                # X cannot both be defined)
                raise Refused("the name %s is an estimator's" % jname)
            if f["module"] and (jname == module or jname in SUBMODULE_NAMES):
                raise Refused("the name %s is one every submodule binds (its own name, eval, include, Mojolearn)"
                              % jname)
            # the wrapper's own name: the `Mojolearn.` its body calls through (its `kwargs...` gives way: `rest_name`)
            if "Mojolearn" in [s["name"] for s in f["signature"]]:
                raise Refused("an argument named Mojolearn: the wrapper's body uses that name")
            if (module, jname) in claimed:
                raise Refused("the name %s is also %s's" % (jname, claimed[(module, jname)]))
        except Refused as why:
            left.append((f["path"], None, "Julia: %s" % why))
            continue
        claimed[(module, jname)] = f["path"]
        for a in f["arrays"]:
            if a["part_of"]:
                left.append((f["path"], a["name"], "LEFT: a C-only part of %s: Julia passes %s whole and the core "
                             "reads no separate %s from Julia" % (a["part_of"], a["part_of"], a["name"])))
            # (BF16: an array of a BFloat16 eltype, Core.BFloat16 or BFloat16s.BFloat16, is passed as it is:
            # src/runtime.jl `_is_bf16`; a BF16 output is read converted to Float64, Base having no bfloat16 arithmetic)
        out.append(dict(f, julia_module=module, julia_name=jname, julia_unexported=unexported))
    return out, left


def julia_constants(plans, functions):
    out, left = [], []
    taken = {(f["julia_module"], f["julia_name"]) for f in functions}
    modules = module_names(plans)
    for c in plans["constants"]:
        jname = identifier(c["name"], "constant")
        try:
            module = module_name(c["module"], modules) if c["module"] else ""
            if not c["module"]:
                base_refusal(jname, "the top-level constant")
            if not c["module"] and jname in RUNTIME_NAMES:
                raise Refused("the name %s is the runtime's" % jname)
            if not c["module"] and jname in {m for m in modules.values() if isinstance(m, str)}:
                raise Refused("the name %s is a submodule's" % jname)
            if c["module"] and (jname == module or jname in SUBMODULE_NAMES):
                raise Refused("the name %s is one every submodule binds (its own name, eval, include, Mojolearn)"
                              % jname)
            if (module, jname) in taken:
                raise Refused("the name %s is taken in its module" % jname)
            value = c["value"]
            if c["form"] == "pairs":
                text = "[%s]" % ", ".join("(%s)" % ", ".join(jl_value(x) for x in pair) for pair in value)
            else:
                text = jl_value(value)
        except Refused as why:
            left.append((c["full"], None, "Julia: %s" % why))
            continue
        taken.add((module, jname))
        out.append(dict(c, julia_module=module, julia_name=jname, julia_value=text))
    return out, left


def modules_of(functions, constants):
    found = []
    for x in functions + constants:
        if x["julia_module"] and x["julia_module"] not in found:
            found.append(x["julia_module"])
    return found


def constant_doc(c):
    """A constant's docstring line, with its core name where the name rule renamed it."""
    return " ".join([doc_line(c["doc"])] + renamed_doc(c["name"], "constant"))


#: the named word tables of src/constants_generated.jl: (the Julia constant, the plans' "words" key)
WORD_TABLES = (("_VALUE", "value_kinds"), ("_INPUT", "inputs"), ("_OUTPUT", "outputs"), ("_ROLE", "roles"),
               ("_LIST_WORDS", "estimator_list_words_stated"))
#: the hand-written files whose names the generated files must define (`runtime_names_check`)
RUNTIME_FILES = ("src/runtime.jl", "src/Mojolearn.jl")
REPO = Path(__file__).resolve().parents[3]
# a Julia string ("""...""", "...") or char literal, or a comment (#= ... =#, # ...), matched left to right so that a
# `#` inside a string is the string's and a quote inside a comment the comment's
_JULIA_NOT_CODE = re.compile(r'"""[\s\S]*?"""|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)\'|#=[\s\S]*?=#|#[^\n]*')
# a constant-like name: a leading-underscore upper-case word (_VALUE_STRIDED, _OP_FIT, _DTYPE_F32), MOJOLEARN_* and
# SCHEMA_HASH; not after a `.` (a field) and not a mixed-case type (_Method)
_JULIA_CONSTANT = re.compile(r"(?<![\w.])(_[A-Z][A-Z0-9_]*|MOJOLEARN_[A-Z0-9_]+|SCHEMA_HASH)(?![\w(])")
_JULIA_WORD_FIELD = re.compile(r"(?<![\w.])(%s)\.([A-Za-z_]\w*)" % "|".join(jl for jl, _ in WORD_TABLES))
_JULIA_RUNTIME_WORD = re.compile(r"(?m)^const _VALUE_([A-Z0-9_]+) = Int64\((-?\d+)\)")


def julia_code(text):
    """Julia source with its strings, char literals and comments blanked (their names are prose, not references)."""
    return _JULIA_NOT_CODE.sub(lambda m: '""' if m.group(0)[:1] in "\"'" else " ", text)


def runtime_names_check(plans, files, runtime_texts=None):
    """GENERATION FAILS (lane fix-julia-r audit, 2026-12-10) when the hand-written runtime names a constant that neither
    it nor the generated files define, or a word of a manifest table the manifest lacks. Round 5: src/runtime.jl read
    `_VALUE_STRIDED` and nothing defined it, so every construction threw UndefVarError at run time; a check of one name
    finds only that one. Here every constant-like name the runtime's CODE uses (`_JULIA_CONSTANT`, its strings and
    comments blanked) must be assigned somewhere in the package, every `_VALUE.x` / `_INPUT.x` / `_OUTPUT.x` /
    `_ROLE.x` / `_LIST_WORDS.x` field it reads must be a key of the manifest's table, and every `const _VALUE_<X> =
    Int64(n)` the runtime writes by hand for a manifest value kind or flag must equal the manifest's word.
    `runtime_texts`: {path: text} in place of the package's files (a test)."""
    if runtime_texts is None:
        runtime_texts = {p: (REPO / PKG / p).read_text(encoding="utf-8") for p in RUNTIME_FILES}
    code = {p: julia_code(t) for p, t in runtime_texts.items()}
    every = "\n".join(list(code.values()) + [julia_code(t) for t in files.values()])
    defined = set(re.findall(r"(?<![\w.])(_[A-Z][A-Z0-9_]*|MOJOLEARN_[A-Z0-9_]+|SCHEMA_HASH)\s*(?:::[^=\n]*)?=(?!=)",
                             every))
    problems = []
    for path, text in sorted(code.items()):
        for name in sorted(set(_JULIA_CONSTANT.findall(text)) - defined):
            problems.append("%s names %s, which neither it nor the generated files define" % (path, name))
        tables = {jl: plans["words"][key] or {} for jl, key in WORD_TABLES}
        for table, key in sorted(set(_JULIA_WORD_FIELD.findall(text))):
            if key not in tables[table]:
                problems.append("%s reads %s.%s: the manifest's table has no word %s" % (path, table, key, key))
        stated = plans["words"]["stated"]
        manifest_words = dict(stated.get("value_flags") or {}, **(stated.get("value_kinds") or {}))
        for name, value in _JULIA_RUNTIME_WORD.findall(runtime_texts[path]):
            word = manifest_words.get(name.lower())
            if word is not None and int(word) != int(value):
                problems.append("%s: _VALUE_%s = %s, the manifest's %s is %s" % (path, name, value, name.lower(), word))
    if problems:
        raise ValueError("julia_template: the runtime and the manifest disagree (fix the template's emitter or the "
                         "runtime, never a generated file):\n  " + "\n  ".join(problems))


def constants_jl(plans):
    functions, _ = julia_functions(plans)
    constants, left = julia_constants(plans, functions)
    words = plans["words"]
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD,
           "# The words of the core's C API the runtime reads (capi/mojolearn_core.h MOJOLEARN_VALUE_* / _INPUT_* /",
           "# _OUTPUT_* / _ROLE_*, as the manifest carries them), the schema hash, and the public constants, one",
           "# submodule per public module. " + REGEN.lstrip("# "), "#"]
    out += plan.header_lines(left, "#")
    out += ["",
            "\"\"\"The hash of the estimator schema this package was generated from: the loaded library must have been "
            "built from the same (checked when the package loads).\"\"\"",
            "const SCHEMA_HASH = %d" % words["schema_hash"],
            "const _ABI_VERSION = %d" % words["abi_version"],
            ] + ["const %s = %s" % (jl, named_words(words[key])) for jl, key in WORD_TABLES] + [
            "# ABI 11 (decision (q)): the LENT flag or-ed into an ARRAY / INTEGERS value's kind at construction and",
            "# set_params! (0: a manifest without it), and the Mojolearn version the package was generated for",
            "const _VALUE_LENT = Int64(%d)" % int(words["value_lent"]),
            # lane fix-julia-r (2026-12-10): the STRIDED flag (MOJOLEARN_VALUE_STRIDED: tuples[i] is a mojolearn_strided
            # descriptor) src/runtime.jl `_push_described!` / `_lend!` or into a described value's kind. It was read
            # there since lane adapters2 and defined nowhere: every construction with a described array (a
            # Vector{Float32}, a matrix, an integer list of another eltype) threw UndefVarError (round5: 223 errors
            # and 223 refusal mismatches). Read from the manifest's flags; a manifest without it fails generation
            "const _VALUE_STRIDED = Int64(%d)" % int(words["stated"]["value_flags"]["strided"]),
            "const _PACKAGE_VERSION = %s" % jl_string(str(words["package_version"])),
            "# the vendor word of each vendor code (the manifest's vendor_codes) and the operations that change no state",
            "# of the model they are called on (its ops_keep_state): the runtime's tables are these",
            "const _VENDOR_WORDS = Dict{Int64,Symbol}(%s)" % ", ".join(
                "%d => :%s" % (code, word) for word, code in sorted(words["stated"]["vendor_codes"].items(),
                                                                     key=lambda kv: kv[1])),
            "const _PLAIN_OPS = (%s)" % ", ".join(
                "Int64(%d)" % c for c in sorted(words["stated"]["op_codes"][k]
                                                 for k in words["stated"]["ops_keep_state"])),
            "# the Python warning class of each notice category code 1, 2, ... (the manifest's notice_categories, read",
            "# from the core's own lines; :Warning where it names none)",
            "const _NOTICE_CATEGORIES = (%s,)" % ", ".join(
                ":%s" % {int(v): k for k, v in words["stated"]["notice_categories"].items()}.get(code, "Warning")
                for code in range(1, 1 + max(int(v) for v in words["stated"]["notice_categories"].values()))),
            "# the identifier an error's class word alone says (the manifest's error_identifiers): the `code` of an error this",
            "# package words itself",
            "const _ERROR_KINDS = Dict{Symbol,String}(%s)" % ", ".join(
                ":%s => %s" % (kind, jl_string(name)) for kind, name in plan.error_kind_rows(words["stated"])),
            ""]
    for c in constants:
        if not c["julia_module"]:
            out += ['"""%s"""' % doc_text(constant_doc(c)), "const %s = %s" % (c["julia_name"], c["julia_value"]),
                    "export %s" % c["julia_name"], ""]
    python_module = {x["julia_module"]: x["module"] for x in functions + constants if x["julia_module"]}
    for mod in modules_of(functions, constants):
        out += ['"""The public module `%s` of the Mojolearn core (Python\'s `mojolearn.%s`): its functions and '
                'constants."""' % (mod, python_module[mod]),
                "module %s" % mod, "import ..Mojolearn", ""]
        for c in constants:
            if c["julia_module"] == mod:
                out += ['"""%s"""' % doc_text(constant_doc(c)),
                        "const %s = %s" % (c["julia_name"], c["julia_value"]), ""]
        out += ["end # module %s" % mod, "export %s" % mod, ""]
    return "\n".join(out).rstrip("\n") + "\n"


# ---- the estimators (src/estimators_generated.jl)


def slot_name(e, m):
    return slot_of("_M_", e["name"], m["name"])


#: what is said beside `device` and `numeric_mode` (plan.column_doc)
COLUMN_DOC = {"device": " Kernels exist for: %s; the package runs on the column of the library it loaded (mojolearn_column()).",
              "numeric_mode": " Kernels exist for: %s; the loaded library runs one of them (mojolearn_column())."}
#: and beside a position: the core takes Julia's 1 from one it is given (src/core/index_base.mojo)
POSITION_DOC = " A position, counted from 1 as Julia counts (0 and negative values are refused)."


def table_doc(e):
    """lane forms-c (plan TABLE_FORM): the docstring's lines on THE TABLE X, read from the plans: an estimator whose
    family reads text columns (`text_x`) says so; one whose methods take a table (`x_table`) of numbers says that; none
    for an estimator whose methods take no table."""
    table = plan.table_x(e, e["offered_methods"])
    if table is None:
        return []
    if table == "text":
        return ["`X` may also be a table: a NamedTuple of column vectors (a Tables.jl column table, as "
                "`Tables.columntable(df)` gives it). Number columns are read as they are; text columns (strings, "
                "with `missing`) and CategoricalArrays are categories, read where `cat_features` names them.", ""]
    # lane caps2-adapt (item 2): a CategoricalArray or Arrow.jl dictionary column of number levels, or a Vector{Any} of
    # numbers, is read as its numbers by every family (core/admission_table.mojo `table_call_in`)
    return ["`X` may also be a table of number columns: a NamedTuple of column vectors (a Tables.jl column table). A "
            "categorical column whose levels are numbers, or a column of numbers held as `Any`, is read as its "
            "numbers.", ""]


def estimator_doc(e):
    return '"""\n%s\n"""' % doc_text(estimator_doc_body(e))


def estimator_doc_body(e):
    """The estimator's docstring text (estimator_doc writes it as a \"\"\" docstring; a row of the estimator table as
    the same text composed from its parts, `estimator_doc_parts`, whose value is this text and a newline, as the \"\"\"
    form's is)."""
    head, kws, tail = estimator_doc_parts(e)
    return "\n".join(head + kws + tail)


def method_value_docs(m):
    """(2026-12-16) A method's keyword and output lines for the model's "# Methods" list: "- keyword `name` (default
    ...): text" for each keyword with a text, "- returns `name`: text" for each output with one (the schema's param
    and output "doc"); [] for none."""
    mp = plan.method_of(m)
    return (["- array `%s`: %s" % (a["name"], doc_line(a["doc"])) for a in mp.get("arrays") or [] if a.get("doc")]
            + ["- keyword `%s` (%s): %s" % (keyword(p["name"]), default_doc(p), doc_line(p["doc"]))
               for p in mp.get("params") or [] if p.get("doc")]
            + ["- returns `%s`: %s" % (o["name"], doc_line(o["doc"]))
               for o in mp.get("outputs") or [] if o.get("doc")])


def estimator_doc_parts(e):
    """The docstring's lines in three parts (lane thin4-g2, docs once): the lines up to and with "# Keywords" (none
    without keywords: then every line is in `head`), one line per keyword ("- `name` (default ...): doc ..."), and the
    lines after them. The keyword lines are the text a row of the estimator table stores ONCE in `_KW_DOCS` (the same
    line of a parameter every estimator shares: device, numeric_mode, n_jobs, ...); "\\n".join of the three is
    estimator_doc_body."""
    jname = e["julia_name"]
    shown = []
    for p in e["params"]:
        shown.append(keyword(p["name"]))
    lines = ["    %s(%s; %s)" % (jname, "data" if e.get("construct_input") == "data" else "", ", ".join(shown))]
    vp = e.get("varargs_param")
    if vp is not None and not e.get("construct_input") and not e.get("held"):
        # lane w664: the varargs form's signature too (`varargs_lines`), the items positional
        lines.append("    %s(%s...; %s)" % (jname, keyword(vp["name"]), ", ".join(
            keyword(p["name"]) for p in e["params"] if p["name"] != vp["name"])))
    lines += ["",
             " ".join([doc_line(e["doc"])] + renamed_doc(e["name"], "estimator")), "",
             "A keyword you do not pass keeps the default shown below; `nothing` is Python's None.", ""]
    if e.get("construct_input") == "data":
        lines += ["The model is made from `data` (a matrix, or a Vector for one signal) at construction: there is no "
                  "`fit!` to call.", ""]
    lines += table_doc(e)
    kws = []
    tail = []
    if e["params"]:
        lines.append("# Keywords")
        for p in e["params"]:
            choices = " One of: %s." % ", ".join(json.dumps(c) for c in p["choices"]) if p.get("choices") else ""
            kws.append("- `%s` (%s): %s%s%s" % (p["name"], default_doc(p), doc_line(p["doc"]), choices,
                                                 plan.column_doc(e, p["name"], COLUMN_DOC)
                                                 or (POSITION_DOC if p.get("positions") else "")))
        tail.append("")
    tail.append("# Methods")
    shown_methods = [m for m in e["offered_methods"] if not m.get("julia_hidden")]
    names_of = ["`%s`" % (PROTOCOLS[m["protocol"]][0] if m.get("protocol") else
                          ("Base." if m.get("julia_base") else "") + method_name(m)) for m in shown_methods]
    if any(m.get("doc") or method_value_docs(m) for m in shown_methods):
        # (2026-12-16) a method's own text (the schema's method "doc"), its keywords' and its outputs' texts: the
        # generic function's docstring is shared by every model, so what this model's method does, takes and returns
        # is said here, one item per method, its keywords and outputs nested below it
        for n, m in zip(names_of, shown_methods):  # driver-loop: over the model's methods (generation time)
            tail.append("- %s%s" % (n, (": " + doc_line(m["doc"])) if m.get("doc") else ""))
            tail += ["  " + line for line in method_value_docs(m)]
    else:
        tail.append(", ".join(names_of))
    if e["offered_attributes"]:
        tail += ["", "# Fitted attributes (`model.name`, or `attribute(model, :name)`)"]
        for a in e["offered_attributes"]:
            tail.append("- `%s` (%s): %s" % (a["name"], a["shape"], doc_line(a["doc"])))
    return lines, kws, tail


def row_doc(e, kw_docs):
    """lane thin4-g2 (docs once): a row's docstring as the estimator table stores it. Without keywords the text itself
    (a String literal: the body and its newline, as before); with them (head, (k, ...), tail): `head` the text up to and
    with "# Keywords" and its newline, k the 1-based places of the keyword lines in `_KW_DOCS` (`kw_docs`: line ->
    place, filled in first-seen order across the rows), `tail` a newline and the rest with the closing newline.
    src/runtime.jl `_row_doc` composes head * join(lines, "\\n") * tail, which is byte for byte the body and its
    newline: "\\n".join(head + kws + tail) + "\\n"."""
    head, kws, tail = estimator_doc_parts(e)
    if not kws:
        return jl_string("\n".join(head + kws + tail) + "\n")
    places = []
    for line in kws:
        if line not in kw_docs:
            kw_docs[line] = len(kw_docs) + 1
        places.append(str(kw_docs[line]))
    return "(%s, %s, %s)" % (jl_string("\n".join(head) + "\n"), jl_tuple(places), jl_string("\n" + "\n".join(tail) + "\n"))


def given_of(params, replace=None):
    """The NamedTuple literal of the constructor's keywords (`replace`: {name: expression} put in place of a keyword)."""
    if not params:
        return "NamedTuple()"
    replace = replace or {}
    return "(%s%s)" % (", ".join("%s = %s" % (keyword(p["name"]), replace.get(p["name"], keyword(p["name"])))
                                 for p in params), "," if len(params) == 1 else "")


def jl_symbol(name):
    """A Julia Symbol literal of a name, or of an identifier as names.ident wrote it (var"end" is the Symbol end)."""
    if name.startswith('var"') and name.endswith('"'):
        name = json.loads(name[3:])
    return "Symbol(%s)" % jl_string(name)


def jl_tuple(items):
    """A Julia tuple literal of these literals (one item with its trailing comma)."""
    items = list(items)
    return "(%s%s)" % (", ".join(items), "," if len(items) == 1 else "")


def unset_kws(params):
    """Every constructor keyword defaulting to `_UNSET` (not sent), a parameter Python requires too: whether it may be
    left out, and the refusal when it may not, are the core's, in Python's words (wave 2: a required Julia keyword was
    the adapter's own check, an UndefKeywordError before the core; src/runtime.jl `_define_estimators` does the same for
    the table's rows). The schema's flag stays in the rows for the docstring."""
    return ["%s = _UNSET" % keyword(p["name"]) for p in params]


def varargs_lines(e, T, jname):
    """lane w664 (the manifest's class-level "varargs", plan `varargs_param`; Sequential's `layers`): the constructor
    whose positional arguments are the list's items, `Sequential(Linear(; in_features = 4, out_features = 8), ReLU();
    numeric_mode = "identical")`, Flux's Chain(...) idiom. It calls the keyword constructor with the items as ONE tuple
    under the parameter's name, so the C call is the one `Sequential(; layers = [...])` makes (one estimator list of
    handles, src/runtime.jl `_estimator_list`); nothing is read or copied here. At least one item: `Sequential()` stays
    the keyword constructor alone (no second method of zero arguments). The items are declarations the core copies at
    admission (autograd/sequential_admit.mojo sequential_layers_hook): temporaries are fine. Then, for a class whose
    manifest states "sequence_of" (plan `sequence_of`: Sequential.layers), Base.length / Base.getindex over that
    method's answer, Python's len(model) / model[i]. Every other class: no line (its text unchanged)."""
    out = []
    vp = e.get("varargs_param")
    if vp is not None and not e.get("construct_input") and not e.get("held"):
        k = keyword(vp["name"])
        out.append("# %s(%s...; keywords...): the items are the positional arguments, sent as the one list `%s = "
                   "(...)` sends; they are declarations the core copies at construction (temporaries are fine)"
                   % (jname, k, k))
        # (lane w664a: the list given by name too is refused, in the words every language's varargs form uses; was:
        # the positional items silently replaced it)
        out.append("(::Type{%s})(item_, %s...; kwargs...) = haskey(kwargs, :%s) ? throw(MojolearnError(:TypeError, "
                   "%s)) : %s(; kwargs..., %s = (item_, %s...))" % (
                       T, k, k, jl_string("TypeError: %s() got %s twice: as the arguments and by name; give them once"
                                          % (e["name"], vp["name"])), jname, k, k))
    seq = e.get("sequence_of")
    m = next((m for m in e.get("offered_methods", ()) if m["name"] == seq and not m.get("julia_hidden")
              and not m.get("protocol")), None) if seq else None
    if m is not None:
        if any(x.get("protocol") in ("len", "getitem") for x in e["offered_methods"]):
            raise ValueError("julia_template: %s states sequence_of %s and a len / getitem protocol method: both would "
                             "define Base.length / Base.getindex for its type" % (e["name"], seq))
        g = ("Base." if m.get("julia_base") else "") + method_name(m)
        out.append("# len(model) / model[i] of Python: over %s(model)'s answer (the core's), nothing counted here" % g)
        out.append("Base.length(model::%s) = length(%s(model))" % (jname, g))
        out.append("Base.getindex(model::%s, i::Integer) = %s(model)[i]" % (jname, g))
    return out


def constructor(e, rows=None, kw_docs=None):
    """The lines of one estimator. `rows` (estimators_jl: lane thin-g2, adapters-dedup PLAN Layer 2): a list that takes
    the estimator's ROW of the estimator table (src/runtime.jl `_define_estimators`) when its constructor is the plain
    one: its const and docstring, constructor, `_param_names`, `_attribute_names`, `_methods`, export and plain methods
    are then the row's, and the lines keep everything else; None: every line written out. `kw_docs` (lane thin4-g2,
    docs once): the keyword doc lines the rows share, line -> place in `_KW_DOCS` (`row_doc`)."""
    if kw_docs is None:
        kw_docs = {}
    jname = e["julia_name"]
    T = "Estimator{:%s}" % e["name"]
    kws = unset_kws(e["params"])
    sig = ", ".join(kws + ["kwargs..."])
    if e["params"]:
        given = "(%s%s)" % (", ".join("%s = %s" % (keyword(p["name"]), keyword(p["name"])) for p in e["params"]),
                            "," if len(e["params"]) == 1 else "")
    else:
        given = "NamedTuple()"
    out = [estimator_doc(e), "const %s = %s" % (jname, T),
           "(::Type{%s})(; %s) = _construct(%s, %s, kwargs)" % (T, sig, T, given)]
    fit = next((m for m in e["offered_methods"] if m["name"] == "fit"), None)
    if e.get("construct_input") == "data" and fit is not None:
        # lane W2-GEN (feature 16): Python's WaveletPacket(data, ...) decomposes at construction. ABI 14 (lane
        # adapters2, core-state row 28): the state and that fit on the data in ONE C call (mojolearn_estimator_new_with_
        # block's x; a Vector is described as rank 1, the core reads it as one signal)
        out.append("(::Type{%s})(data; %s) = _construct(%s, %s, kwargs; x = data, fits = true)" % (T, sig, T, given))
    out += varargs_lines(e, T, jname)
    # lane W2-GEN: position parameters (feature 4), "compose" attributes, model files (feature 5). (thin6-g2: no
    # `_positions` of attributes: the core writes them in Julia's base, "none" -1, read as written.)
    pp =[p["name"] for p in e["params"] if p.get("positions")]
    if pp:
        out.append("_position_params(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in pp)))
    # (lane adopt-jl-lean, core-forms B1: no `_composes` table: the core answers a "compose" attribute's FIELDS,
    # mojolearn_estimator_present, src/runtime.jl `_present`)
    # (thin6-g2: no `_model_file`: the core refuses a save or load of a class without model files, in its words)
    # lane wire-gen (G2): the attributes that are the model itself, hold a text, or are lists of byte strings
    selves = [a["name"] for a in e["offered_attributes"] if a.get("self")]
    if selves:
        out.append("_selves(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in selves)))
    # (lane adopt-jl-lean, core-forms B1: no `_texts` table: the core decodes a "text" attribute by its form)
    # (lane adopt-jl-lean, core-forms B1: no `_raggeds` table: the core answers a list of byte strings as a LIST)
    rc_name = e["result_class_name"]
    rc = identifier(rc_name, "type") if rc_name and rc_name.isidentifier() else None
    if rc and rc != jname:
        # (G0: Python's results class whose instance is this fitted estimator: GEEResults, the same type; its name by
        # the name rule, names.ident)
        out.append("const %s = %s" % (rc, T))
        out.append("export %s" % rc)
    # ABI 14 (lane adapters2; core-state row 28, WIRE_MOVE_CONTRACT.md A5): ONE C call makes the state, hands the
    # construction's array block to the methods the schema delivers it to and runs the fit of a class that fits on its
    # data (mojolearn_estimator_new_with_block, src/runtime.jl `_construct`'s block / held / x). The constructor only
    # lays its values and arrays out. (Deleted: the second and third calls: `_construct_with`, `_bind_held`,
    # `_deliver_named`, `_construct_input`.)
    plain_line = "(::Type{%s})(; %s) = _construct(%s, %s, kwargs)" % (T, sig, T, given)
    k_ = e["named_arrays_index"]
    arrays_param = e["params"][k_] if k_ is not None else None
    with_m = next((m for m in e["offered_methods"] if m["name"] == e.get("construct_with")), None)
    if arrays_param is not None and with_m is not None:
        # lane wire-gen (ABI 13, "construct_with"): the named arrays (a Dict / NamedTuple) are the construction's block
        others = [p for p in e["params"] if p is not arrays_param]
        out[out.index(plain_line)] = "(::Type{%s})(; %s) = _construct(%s, %s, kwargs; block = _named_block(%s))" % (
            T, ", ".join(unset_kws([arrays_param] + others) + ["kwargs..."]), T, given_of(others),
            keyword(arrays_param["name"]))
    held = e["held"]
    if held:
        # lane adapt2 (nn2b2 W1, plan "held"): the kept arrays are not a value of the construction: the model keeps
        # them and they go in the construction's block (torch's group dicts ONE TREE value, the core lifts each)
        hp = e["params"][held[0]["param_index"]]
        others = [p for p in e["params"] if p is not hp]
        okws = unset_kws(others)
        lift = held[0]["lift"]
        out[out.index(plain_line)] = (
            "(::Type{%s})(; %s) = _construct(%s, %s, kwargs; held = %s, held_name = %s, lift = %s)" % (
                T, ", ".join(unset_kws([hp]) + okws + ["kwargs..."]), T, given_of(others), keyword(hp["name"]),
                jl_string(hp["name"]), jl_string(lift) if lift else "nothing"))
        # (Python's SGD(params, lr=...) takes the arrays first: the positional form too)
        out.append("(::Type{%s})(%s; %s) = %s(; %s = %s, kwargs...)" % (
            T, keyword(hp["name"]), ", ".join(okws + ["kwargs..."]), jname, keyword(hp["name"]),
            ", ".join([keyword(hp["name"])] + ["%s = %s" % (keyword(p["name"]), keyword(p["name"])) for p in others])))
    for d in e["dict_delivered"]:
        # lane adapt2 (lm2b GEN 3; leftovers3 W-LO13): the value's dict / array form is a Dict naming what follows at
        # NEW (`_delivered`); adapters3 (wire6 W6-4): its arrays are the construction's block in the ONE call
        # (mojolearn_estimator_new_with_block delivers them to the "delivered_by" method itself; `_deliver!` deleted)
        k = keyword(d["param"])
        if plain_line in out:
            out[out.index(plain_line)] = (
                "(::Type{%s})(; %s) = (d_ = _delivered(%s, \"parameters\"); _construct(%s, %s, kwargs; block = d_[2]))"
                % (T, sig, k, T, given_of(e["params"], {d["param"]: "d_[1]"})))
    # (lane adapters-thin K7 row 9: `_lent_params` deleted: every construction ARRAY is offered LENT, the core decides)
    answers = []
    for a in e["offered_attributes"]:
        form = a["answer"]
        if form == "class_value":
            answers.append("%s => (:class_value, %s)" % (jl_string(a["name"]), jl_string(str(a["class_value"]))))
        elif form == "param":
            # (lane adopt-jl-lean, core-forms B1: the core answers the construction value; the mark says its dict
            # values are Julia's Dicts, as get_params gives them: src/runtime.jl `_present`'s `dicts`)
            answers.append("%s => (:param,)" % jl_string(a["name"]))
        elif a.get("dense"):
            # audit adopt-jl-lean (No refactor adds cost on a hot path): a dense array attribute (plan
            # `dense_attribute`) is read in ONE copy straight into its Julia Array, src/runtime.jl `_dense` (as before
            # core-forms B1); mojolearn_estimator_present would copy it twice (into the RESULT, then out)
            answers.append("%s => (:dense, _DTYPE_%s)" % (jl_string(a["name"]), a["dense"]))
        # (lane adopt-jl-lean, core-forms B1: no (:dict_keys, keys) and no (:keyed, keys attribute) answers: the core
        # answers a mapping container and keyed states (NAMED_STATES), mojolearn_estimator_present. thin6-g2: no
        # (:rows, ...) answer. ABI 14: a "none_sentinel" attribute is the core's PRESENT_OPTIONAL / PRESENT_NONE form)
    offered = {m["name"] for m in e["offered_methods"]}
    for attr, method in e["json_answers"]:
        # (an attribute Python builds from the hidden method's JSON document (plan "json_answers"): that document,
        # decoded as the method's text output is; Julia answers it through the method's slot, so an offered method's)
        if method in offered:
            answers.append("%s => (:json_of, %s)" % (jl_string(attr), slot_name(e, {"name": method})))
    if answers:
        out.append("_answers(::Type{%s}) = Dict{String,Tuple}(%s)" % (T, ", ".join(answers)))
    data_name = e.get("construct_input")
    if data_name and data_name != "data":
        # lane wire-gen (ABI 13, "construct_input"): BatchFeed(batches; ...): the fit's array block under that name, in
        # the construction's one call (ABI 14)
        out.append("(::Type{%s})(%s; %s) = _construct(%s, %s, kwargs; block = _input_block(%s, %s), fits = true)" % (
            T, keyword(data_name), sig, T, given, jl_string(data_name), keyword(data_name)))
    readings = e["readings"]
    if readings:
        out.append("_readings(::Type{%s}) = Dict{String,String}(%s)" % (T, ", ".join(
            "%s => %s" % (jl_string(k), jl_string(v)) for k, v in readings)))
    out.append("_param_names(::Type{%s}) = (%s%s)" % (T, ", ".join(jl_string(p["name"]) for p in e["params"]),
                                                     "," if len(e["params"]) == 1 else ""))
    attrs = e["offered_attributes"]
    tp = e["tree_params"]
    if tp:
        out.append("_tree_params(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in tp)))
    out.append("_attribute_names(::Type{%s}) = (%s%s)" % (T, ", ".join("Symbol(%s)" % jl_string(a["name"])
                                                                      for a in attrs), "," if len(attrs) == 1 else ""))
    methods = e["offered_methods"]
    out.append("_methods(::Type{%s}) = (%s%s)" % (T, ", ".join(jl_string(m["name"]) for m in methods),
                                                 "," if len(methods) == 1 else ""))
    # the plain constructor (no data, held, delivered, construct_with or construct_input form): the table's row
    plain = rows is not None and plain_line in out and not e.get("construct_input")
    defs = [] if plain else None
    for m in methods:
        out += method_def(e, m, defs)
    out.append("export %s" % jname)
    if plain:
        done = {estimator_doc(e), "const %s = %s" % (jname, T), plain_line, "export %s" % jname,
                next(x for x in out if x.startswith("_param_names(::Type{%s})" % T)),
                next(x for x in out if x.startswith("_attribute_names(::Type{%s})" % T)),
                next(x for x in out if x.startswith("_methods(::Type{%s})" % T))}
        out = [x for x in out if x not in done]
        rows.append("    (%s, %s, %s, %s, %s, %s, %s)," % (
            T, jl_symbol(jname), row_doc(e, kw_docs),
            jl_tuple("(%s, %s, %s)" % (jl_symbol(keyword(p["name"])), jl_string(p["name"]),
                                       "true" if p.get("required") else "false") for p in e["params"]),
            jl_tuple(jl_symbol(a["name"]) for a in attrs), jl_tuple(jl_string(m["name"]) for m in methods),
            jl_tuple(defs)))
    return out


def named_constructor(e):
    """lane wire-gen (C56): `<method>(::Type{Estimator{:<Class>}}; params...)`: the state made by the ENTRY's name
    ("BpeTokenizer.from_files") from these values, a model of <Class> (src/runtime.jl `_construct`'s `entry`)."""
    cls, ctor = e["named_ctor"]
    T = "Estimator{:%s}" % cls
    kws = unset_kws(e["params"])
    given = "(%s%s)" % (", ".join("%s = %s" % (keyword(p["name"]), keyword(p["name"])) for p in e["params"]),
                        "," if len(e["params"]) == 1 else "") if e["params"] else "NamedTuple()"
    doc = ['"""', "    %s(%s; %s)" % (ctor, cls, ", ".join(keyword(p["name"]) for p in e["params"])), "",
           " ".join([doc_line(e["doc"])] + renamed_doc(e.get("named_core", ctor), "method")), '"""']
    # (lane w620b) a Base name (Checkpoint.open): Base's function extended for this class's own type (julia_offered)
    where = "Base." if e.get("julia_base_ctor") else ""
    return ['\n'.join(doc), "%s%s(::Type{%s}; %s) = _construct(%s, %s, kwargs; entry = %s)" % (
        where, ctor, T, ", ".join(kws + ["kwargs..."]), T, given, jl_string(e["name"]))]


def jl_strings(names):
    return "String[%s]" % ", ".join(jl_string(n) for n in names)


def slot_keywords(e, m):
    """The generated slot's manifest-read keywords (src/runtime.jl `_Method`): its call form, the keywords that are
    positions, Python's result object, a nested result and an X of its own dtype; empty
    for a method with none of them (the slot reads as before)."""
    m = plan.method_of(m)
    out = []
    call = julia_call(m)
    if call != ":core":
        out.append("call = %s" % call)
        # (lane thin8-g2, core8 g2b J6: no `outputs` order: the core keeps a RESULT's fields in the output order)
    # (thin6-g2: no `positions` of outputs: the core writes them in Julia's base, "none" -1, read as written)
    pp = [q["name"] for q in m["params"] if q["positions"]]
    if pp:
        out.append("position_params = %s" % jl_strings(pp))
    if m["result_object_attributes"]:
        out.append("result_object = %s" % jl_strings(m["result_object_attributes"]))
    if m["grid_candidates"]:
        # lane adopt-jl-lean (core-forms B3): the call answers grid candidates as their values (src/runtime.jl
        # `_candidates`: Python's dicts)
        out.append("grid = true")
    # (lane adapters-thin K6: no "nested" keyword: a nested_result RESULT arrives with dotted names, read nested)
    # (lane last-g2: no `x_dtype`: the runtime describes every X and the core reads the method's dtypes)
    # (lane del-g2, core12: no `x_table`: a table X is always sent as one mojolearn_table (src/runtime.jl `_table_arg`)
    # and the core refuses it in its words for a method that takes X as an array, SchemaMethod.x_table)
    # (lane behind-c-b, E2: no `xform`: mojolearn_member_call_form answers every call's form in X's terms, src/runtime.jl
    # `_call_form`; the runtime no longer chooses the ask by the method's x form)
    # (ABI 14, lane adapters2: a y goes as the caller holds it and the core routes it by the method's schema: the
    # "y_rows" form of a method without X is gone)
    return out


def method_def(e, m, defs=None):
    """The slot (the method's core words, read once when the package loads) and the method itself: a generic method,
    or, for a method the manifest marks "protocol", Base's protocol function of the estimator's type. `defs` (a list:
    the estimator is a row of the estimator table, `constructor`): a PLAIN method (a `_apply` / `_fit!` of its data
    arguments, no Python positional keyword, result object or list-form docstring) goes there as its table entry
    (src/runtime.jl `_define_estimators`) instead of its line."""
    slot = slot_name(e, m)
    # (an admit method of no output may give none: lane wire-gen)
    shape = ":" + ((m["output_columns"] if m["output_form"] == "rows" else "none") or "none")
    kws = slot_keywords(e, m)
    if m["rich"]:
        kws.append("rich = %s" % rich_literal(m))
    if m["sparse_output"] in ("same", "csr"):
        # lane wire-gen2 (C60): a sparse X (SparseArrays) answered sparse, from the RESULT (`_sparse_answer`)
        kws.append("sparse_out = true")
    akw = m["keyword_arrays"]
    if akw:
        # lane wire-gen2 (lack-a2 W10): the fit's keyword arrays as a rich form used when one of them is given
        # (every core real taken as given: plan.KEYWORD_ARRAY_DTYPES)
        kws.append("rich_kw = %s" % rich_literal(m, keyword_arrays=True))
        kws.append("array_kw = %s" % jl_strings([p["name"] for p in akw]))
    lines = ['const %s = _Method(%s, %s, %s%s)' % (slot, jl_string(e["name"]), jl_string(m["name"]), shape,
                                                      "; " + ", ".join(kws) if kws else "")]
    if m.get("julia_close"):
        # lane w646 (method parity): Base.close of THIS class: the core's close, then the model freed (`_close_with!`)
        call = ("_call_rich(model, %s, (), pairs(NamedTuple()))" % slot if m["rich"] else
                "_apply(model, %s, nothing, nothing, nothing, pairs(NamedTuple()))" % slot)
        lines.append("Base.close(model::%s) = _close_with!(() -> %s, model)" % (e["julia_name"], call))
        return lines
    if m.get("julia_hidden"):
        # (a construct_input estimator's fit: its constructor calls it; no fit! of its own)
        return lines
    model = "model::%s" % e["julia_name"]
    if m.get("protocol"):
        base, body = PROTOCOLS[m["protocol"]]
        if m["protocol"] == "call":
            # Python's __call__: the model is a functor, model(X; kwargs...) (X optional where Python's is)
            lines.append("(%s)(X = nothing; kwargs...) = _apply(model, %s, X, nothing, nothing, kwargs)" % (model, slot))
            return lines
        if m["protocol"] == "setitem":
            # Python's __setitem__(key, value) (its two positional keywords, in order) as Julia's
            # `model[key] = value`: Base.setindex!(model, value, key), the model returned (Julia's setindex! form)
            ps = [p["name"] for p in m.get("params", [])]
            if len(ps) != 2:
                raise ValueError("julia_template: %s.%s: __setitem__ takes two keywords (key, value), the manifest "
                                 "gives %d" % (e["name"], m["name"], len(ps)))
            if m["rich"]:
                lines.append("%s(%s, value, key) = (_call_rich(model, %s, (key, value), pairs(NamedTuple())); model)" % (
                    base, model, slot))
            else:
                lines.append("%s(%s, value, key) = (_apply(model, %s, nothing, nothing, nothing, pairs((%s = key, %s = "
                             "value))); model)" % (base, model, slot, keyword(ps[0]), keyword(ps[1])))
            return lines
        if m["protocol"] == "contains":
            # lane w646 (method parity): Python's __contains__(key) as Julia's `key in model` (Base.in(key, model)): its
            # one keyword the key as given, its one number answer true when nonzero
            ps = [p["name"] for p in m.get("params", [])]
            if len(ps) != 1:
                raise ValueError("julia_template: %s.%s: __contains__ takes one keyword (its key), the manifest gives %d"
                                 % (e["name"], m["name"], len(ps)))
            call = ("_call_rich(model, %s, (key,), pairs(NamedTuple()))" % slot if m["rich"] else
                    "_apply(model, %s, nothing, nothing, nothing, pairs((%s = key,)))" % (slot, keyword(ps[0])))
            lines.append("%s(key, %s) = !iszero(%s)" % (base, model, call))
            return lines
        if m["protocol"] == "len":
            lines.append("%s(%s) = %s(model, %s)" % (base, model, body, slot))
        elif m["protocol"] == "getitem" and not m.get("grid_candidates"):
            # audit adopt-py (the Python template's getitem bug, in this layout too): only a GRID's __getitem__ is the
            # candidate read (`_protocol_getindex`: keyword `ind`, the grid's choices); any other (HFConfig[key],
            # WaveletPacket[path]) is its method called with its own one keyword, the key as given (was laid out as a
            # grid read: `ind`, an Integer, and `r.choices`, so every such call was refused)
            ps = [p["name"] for p in m.get("params", [])]
            if len(ps) != 1:
                raise ValueError("julia_template: %s.%s: __getitem__ takes one keyword (its key), the manifest gives %d"
                                 % (e["name"], m["name"], len(ps)))
            if m.get("rich"):
                lines.append("%s(%s, key) = _call_rich(model, %s, (key,), pairs(NamedTuple()))" % (base, model, slot))
            else:
                lines.append("%s(%s, key) = _apply(model, %s, nothing, nothing, nothing, (%s = key,))" % (
                    base, model, slot, keyword(ps[0])))
        elif m["protocol"] == "getitem":
            lines.append("%s(%s, i::Integer) = %s(model, %s, i)" % (base, model, body, slot))
            lines.append("Base.firstindex(%s) = 1" % model)
            if any(o.get("protocol") == "len" for o in e["offered_methods"]):
                lines.append("Base.lastindex(%s) = length(model)" % model)
        else:
            lines.append("%s(%s, st = nothing) = %s(model, %s, st)" % (base, model, body, slot))
        return lines
    it = plan.iterated_of(m, {x["name"]: method_name(x) for x in e["offered_methods"]})
    if it is not None:
        # thin3-g2 (manifest "iterated": {"window", "total", "chunk"}: LeavePOut.split over split_window, as
        # python_template.py's generator; put back after thin2-core: the window method answers (train, test) pairs):
        # the public method is Julia's LAZY sequence of the window method's pairs, `chunk` splits per core call, the
        # count read once (src/runtime.jl `_windows`); the whole answer is never asked
        window, total, chunk = it
        lines.append('"""\n    %s(model, X; kwargs...)\n\nLazily: an iterator of (train, test), %d splits read from '
                     'the core at a time (`%s`); its length is the count (`%s`).\n"""' % (
                         method_name(m), chunk, window, total))
        lines.append("%s%s(%s, X = nothing; kwargs...) = _windows(model, X, kwargs, %s, %s, %d)" % (
            "Base." if m.get("julia_base") else "", method_name(m), model, total, window, chunk))
        return lines
    if m["rich"]:
        # lane wire-gen (ABI 13): every argument as Julia gives it (Python's positions in order: src/runtime.jl
        # `_call_rich`), the keywords by name
        lines.append("%s%s(%s, args...; kwargs...) = _call_rich(model, %s, args, kwargs)" % (
            "Base." if m.get("julia_base") else "", method_name(m), model, slot))
        return lines
    po = python_order(m)
    if po is not None:
        lines.extend(python_order_def(m, model, slot, po))
        return lines
    # the data arguments (plan.call_args: the head rule; X optional where Python's is; y given, sent only where the C
    # method reads one; sample_weight a keyword of a fit and a score)
    ca = plan.call_args(m)
    args = [model] + (["X = nothing" if ca["x_optional"] else "X"] if ca["x"] else []) + (
        ["y = nothing"] if ca["y"] else [])
    x = "X" if ca["x"] else "nothing"
    kws = (["sample_weight = nothing"] if ca["weight"] else []) + ["kwargs..."]
    call = "%s(model, %s, %s, %s, %s, kwargs)" % ("_fit!" if ca["fit"] else "_apply", slot, x,
                                                  "y" if ca["send_y"] else "nothing",
                                                  "sample_weight" if ca["weight"] else "nothing")
    # lane W2-GEN (feature 16): Python's positional keywords (plan "python_positional") are optional positional
    # arguments after the inputs (not given: `_UNSET`, not sent), merged into the keywords
    taken = {a.split(" = ")[0].split("::")[0] for a in args} | {k.split(" = ")[0] for k in kws}
    extra = [k for k in m["python_positional"] if k not in taken and k not in ("kwargs", "model")]
    if extra:
        args += ["%s = _UNSET" % keyword(k) for k in extra]
        call = call.replace(", kwargs)", ", _with_positional(kwargs, (%s,)))" % ", ".join(
            "%s = %s" % (keyword(k), keyword(k)) for k in extra))
    # feature 6: a method returning Python's result object (STL fit's DecomposeResult): the NamedTuple of its fields is
    # the fit's own answer (lane adopt-jl-lean, core-forms B2: the call's RESULT holds it, src/runtime.jl `_fit!`; the
    # `_result_object` wrap is deleted)
    lf = plan.list_form(m)
    if defs is not None and not extra and not m["result_object_attributes"] and not lf:
        # (lane thin-g2, Layer 2: the plain method as its entry of the estimator table: (function, slot, X form 0 none /
        # 1 X / 2 X = nothing, y = nothing, sample_weight = nothing, `_fit!`, y sent, Base's function); the same
        # definition `_define_estimators` makes from it)
        defs.append("(%s, %s, %d, %s, %s, %s, %s, %s)" % (
            jl_symbol(method_name(m)), jl_symbol(slot), (2 if ca["x_optional"] else 1) if ca["x"] else 0,
            *("true" if v else "false" for v in (ca["y"], ca["weight"], ca["fit"], ca["send_y"],
                                                  m.get("julia_base")))))
        return lines
    if lf:
        # lane adapters-thin (K2, plan THE LIST FORM): the core answers a fit of several outputs as a list of arrays
        # (MOJOLEARN_CALL_FORM_LIST; src/runtime.jl `_apply` reads it nested), one output as the array; the docstring
        # says so in the rule's words. (Deleted: the `_split_outputs` wrap, the counts read after the call and the cut.)
        lines.append('"""\n    %s(%s)\n\n%s\n"""' % (method_name(m), ", ".join(args), doc_line(plan.split_doc(lf))))
    lines.append("%s%s(%s; %s) = %s" % ("Base." if m.get("julia_base") else "", method_name(m), ", ".join(args),
                                         ", ".join(kws), call))
    return lines


def python_order_def(m, model, slot, po):
    """thin6-g2: the method line of a `python_order` method: Julia's positional arguments in Python's order. X and y
    are the call's X / y (y sent whenever given, as `plan.call_args`), an input's alias is handed to its
    input when that is not given, an unused name is taken and dropped, another input or a positional keyword goes with
    the keywords (not given: `_UNSET`, not sent). An argument is required while every earlier one is and its input is
    not optional; every later one takes a default (`nothing`, or `_UNSET` for a keyword). Layout only: the core checks
    every value."""
    inputs = {i["name"]: i for i in m["inputs"]}
    fit = m["op"] in ("FIT", "PARTIAL_FIT")
    args, merged, defaulted = [model], [], False
    given = {}
    for name, role in po:
        jn = keyword(name)
        required = (not defaulted and role in ("data", "input")
                    and not (inputs.get(name) or {}).get("optional"))
        if required:
            args.append(jn)
        else:
            defaulted = True
            args.append("%s = %s" % (jn, "_UNSET" if role in ("input", "keyword") else "nothing"))
        if role == "data":
            given[name] = jn
        elif role in ("input", "keyword"):
            merged.append(jn)
    for name, role in po:
        if role == "alias":
            target = dict(m.get("python_input_alias") or {})[name]
            if target in given:
                given[target] = "(%s === nothing ? %s : %s)" % (given[target], keyword(name), given[target])
            elif target in ("X", "y"):
                given[target] = keyword(name)
            else:
                merged.append("%s = %s" % (keyword(target), keyword(name)))
    x = given.get("X", "nothing")
    # (lane thin8-g2, core9 item 4: a y given is sent on every call, the core ignores one its method does not read;
    # deleted: the plan.Y_CALL_OPS test)
    y = given.get("y", "nothing")
    weight = m["takes_weight"] and (fit or m["op"] == "SCORE") and "sample_weight" not in dict(po)
    kw = "kwargs"
    if merged:
        kw = "_with_positional(kwargs, (%s,))" % ", ".join(
            k if " = " in k else "%s = %s" % (k, k) for k in merged)
    call = "%s(model, %s, %s, %s, %s, %s)" % ("_fit!" if fit else "_apply", slot, x, y,
                                              "sample_weight" if weight else "nothing", kw)
    # (lane adopt-jl-lean, core-forms B2: no `_result_object` wrap: a fit's result object is its RESULT, `_fit!`)
    kws =(["sample_weight = nothing"] if weight else []) + ["kwargs..."]
    return ["%s%s(%s; %s) = %s" % ("Base." if m.get("julia_base") else "", method_name(m), ", ".join(args),
                                    ", ".join(kws), call)]


def generic_names(estimators):
    """The offered method generics in first-seen order: {julia name: python name} (a protocol method extends Base's
    function instead)."""
    found = {}
    for e in estimators:
        for m in e["offered_methods"]:
            if not m.get("protocol") and not m.get("julia_base") and not m.get("julia_hidden"):
                found.setdefault(method_name(m), m["public"])
    return found


def generic_text(jname, pname):
    form, text = METHOD_DOCS.get(pname, GENERIC_DOC)
    if "%s" in text:
        text = text % pname
    taken = pname.endswith("_") and pname[:-1] in RUNTIME_NAMES  # (`julia_offered`: save_state_)
    text = " ".join([text] + ([names.renamed_doc(pname[:-1])] if taken else renamed_doc(pname, "method")))
    return ['"""', "    %s(%s)" % (jname, form), "", doc_text(text), '"""', "function %s end" % jname]


def estimators_jl(plans):
    estimators, left = julia_offered(plans)
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD,
           "# The estimators of the Julia adapter: one constructor per estimator (keywords named as the Python class's,",
           "# not given = `_UNSET`: the core's default; `nothing` = None), one method per offered Python method, the value forms and",
           "# attribute ranks the runtime (src/runtime.jl) reads, and each method's slot, whose core words are read once",
           "# when the package loads. " + REGEN.lstrip("# "), "#"]
    out += plan.header_lines(left, "#")
    # lane wire-gen (G2): what Julia gives in another form than Python's
    for e in estimators:
        for m in e["offered_methods"]:
            if any(o.get("text") == "json" for o in m.get("outputs") or []):
                out.append("# LEFT: %s.%s: a JSON output is returned as its JSON String (the package depends on no "
                           "JSON reader)" % (e["name"], m["name"]))
        for a in e["offered_attributes"]:
            if a.get("text") == "json":
                out.append("# LEFT: %s.%s: a JSON attribute is read as its JSON String (no JSON reader)" % (
                    e["name"], a["name"]))
    out += ["", "# ---- the method generics (one per offered Python method name; `!` where the method changes the model)", ""]
    generics = generic_names(estimators)
    for jname, pname in generics.items():
        out += generic_text(jname, pname)
        out.append("")
    if generics:
        out.append("export %s" % ", ".join(generics))
    out += ["", "# ---- the estimators", ""]
    slots = []
    ctor_generics = []
    rows = []
    kw_docs = {}  # (lane thin4-g2, docs once: every row's keyword doc line, stored once in `_KW_DOCS`)
    body = []
    for e in estimators:
        if e.get("named_ctor"):
            cls, ctor = e["named_ctor"]
            # (lane w620b: a Base name's constructor extends Base's function, `named_constructor`: no generic here)
            if ctor not in ctor_generics and ctor not in generics and not e.get("julia_base_ctor"):
                ctor_generics.append(ctor)
                body += ['"""', "    %s(::Type{<:AbstractEstimator}; kwargs...)" % ctor, "",
                         "A named constructor of a Mojolearn class (Python's classmethod `<Class>.%s`)." % e.get(
                             "named_core", ctor), '"""',
                         "function %s end" % ctor, "export %s" % ctor, ""]
            body += named_constructor(e)
            body.append("")
            continue
        lines = constructor(e, rows, kw_docs)
        if lines:
            body += lines + [""]
        slots += [slot_name(e, m) for m in e["offered_methods"]]
    if rows:
        # lane thin-g2 (adapters-dedup PLAN Layer 2): every estimator of the plain constructor as ONE ROW, defined by
        # one loop at load (src/runtime.jl `_define_estimators`: the same const, docstring, constructor and keywords,
        # traits, export and plain methods its lines defined); before every other estimator line, which may name the
        # type the row defines
        # lane thin4-g2 (docs once): a keyword's doc line every row shares (device, numeric_mode, n_jobs, ...) is
        # stored ONCE in `_KW_DOCS`; a row's docstring is (head, places in _KW_DOCS, tail), composed at load by
        # src/runtime.jl `_row_doc` into the same text `?Name` showed before (a row without keywords keeps its String)
        out += ["# the keyword doc lines the rows' docstrings share, each stored once",
                "const _KW_DOCS = String["] + ["    %s," % jl_string(line) for line in kw_docs] + ["]",
                "# the estimator table: (type, Julia name, docstring, ((keyword, param name, required), ...), attribute",
                "# names, method names, ((function, slot, X form, y, sample_weight, fit, y sent, Base), ...))",
                "# (a Vector{Any}: no tuple type of every row for the compiler to infer)",
                "const _ESTIMATOR_ROWS = Any["] + rows + ["]", "_define_estimators(_ESTIMATOR_ROWS, _KW_DOCS)", ""]
    out += body
    out.append("# every slot, read once by __init__ (src/Mojolearn.jl)")
    out.append("const _METHODS = _Method[%s]" % ", ".join(slots))
    # (2026-12-14: `_GENERIC_OF`, the renamed methods' table only the member-case runner test/member_cases.jl read, is
    # deleted with that runner: the Julia adapter's test is its forms test over the stub library)
    # (lane W2-GEN: no estimator-name list: the class of a model the core hands back is the core's answer,
    # mojolearn_estimator_class)
    out.append("# the model fields the name rule kept attributes off (MODEL_FIELDS); src/Mojolearn.jl compares them with")
    out.append("# the runtime's struct when the package is compiled, so an attribute never hides behind a new field")
    out.append("const _GENERATED_MODEL_FIELDS = (%s,)" % ", ".join(":%s" % f for f in MODEL_FIELDS))
    return "\n".join(out).rstrip("\n") + "\n"


# ---- the functions (src/functions_generated.jl)


def function_signature(f):
    """(positional, keyword) Julia arguments of a function: its required arrays positional in the Python order;
    every other array a keyword defaulting to `nothing` (absent: an optional array's None); every value a keyword
    defaulting to `Mojolearn._UNSET` (not given: the core's default; `nothing` sends None), a required value without
    a default (plan "signature_forms"). Qualified: the wrappers live in the public modules' submodules."""
    positional, keywords = [], []
    own = {p["name"]: jl_string(plan.own_language(p, LANG)) for p in f["params"] if plan.own_language(p, LANG)}
    for name, form in f["signature_forms"]:
        # (an ARRAY LIST is one argument: a Vector, or a Dict / NamedTuple of arrays for a named one; an out= value the
        # caller's array, written in place and returned)
        if form == "array":
            positional.append(keyword(name))
        elif form in ("array_keyword", "dst"):
            keywords.append("%s = nothing" % keyword(name))
        elif form == "required":
            keywords.append(keyword(name))
        else:
            keywords.append("%s = %s" % (keyword(name), own.get(name, "Mojolearn._UNSET")))
    return positional, keywords + [rest_name(f) + "..."]


def rest_name(f):
    """The wrapper's name for the keywords it does not list: `kwargs`, or `rest_` where that is an argument of the function
    (SciPy's least_squares(fun, x0, .., args=(), kwargs={}))."""
    return "rest_" if any(name == "kwargs" for name, _form in f["signature_forms"]) else "kwargs"


def function_finish(f, call):
    """lane wire-gen (G2): the call wrapped in src/runtime.jl `_function_finish` when the function has a "state" output
    or a result class with parts; else the call itself. (thin3-g2, thin2-core row 32: text outputs are the core's
    TEXT / BOOL answers, kept in the RESULT by the slot's `texts`: nothing decoded here.)"""
    states = f["state_outputs"]
    parts = []
    for attribute, fields in f["result_class_parts"]:
        parts.append("%s => Pair{String,String}[%s]" % (jl_string(attribute), ", ".join(
            "%s => %s" % (jl_string(k), jl_string(v)) for k, v in fields)))
    if not states and not parts:
        return call
    return "Mojolearn._function_finish(%s; states = Dict{String,String}(%s), " \
           "parts = Pair{String,Vector{Pair{String,String}}}[%s])" % (
               call, ", ".join("%s => %s" % (jl_string(n), jl_string(c)) for n, c in states), ", ".join(parts))


def signature_arrays(f):
    """The arrays of the Julia signature (plan "signature_arrays": a "part_of" array is a C-only part of another
    argument: no Julia argument)."""
    return f["signature_arrays"]


def function_slot(f):
    """The function's slot constructor (src/runtime.jl `_Function`): its value forms and, from the manifest (lane
    W2-GEN), its ARRAY LIST arguments, its outputs and values that are positions, its out= values."""
    kws = []
    if f.get("python_frame"):
        # lane w818: a table (a NamedTuple of column vectors) given for the column names (src/runtime.jl `_frame_given`)
        kws.append("frame = %s" % jl_strings([f["python_frame"]["columns"], f["python_frame"]["dtypes"]]))
    lists = f["list_arrays"]
    if lists:
        kws.append("lists = %s" % jl_strings(lists))
    named = f["named_list_arrays"]
    if named:
        kws.append("named = %s" % jl_strings(named))
    pos = f["position_outputs"]
    if pos:
        kws.append("positions = %s" % jl_strings(pos))
    pp = f["position_params"]
    if pp:
        kws.append("position_params = %s" % jl_strings(pp))
    dst = f["dst_pairs"]
    if dst:
        kws.append("dst_of = Dict{String,String}(%s)" % ", ".join("%s => %s" % (jl_string(k), jl_string(v))
                                                                   for k, v in dst))
    # (thin3-g2, thin2-core row 18: no `follows`: the core sets an output's followed dtype,
    # mojolearn_function_output_dtypes in src/runtime.jl `_function_call`)
    # (lane behind-c-b, E4: no `nested`: an output the core forms MOJOLEARN_CALL_FORM_RESULT with no field of its name is
    # read nested by the runtime, `_function_call`; no `texts` below: mojolearn_function_call_form forms text outputs)
    if f["sizes_outputs"]:
        # the outputs the core cuts by and leaves out of the RESULT (plan "sizes_outputs"): never offered
        kws.append("sizes = %s" % jl_strings(f["sizes_outputs"]))
    # (thin6-g2: no "bools": a scalar flag output is answered as MOJOLEARN_DTYPE_BOOL by the core, thin6-core M3)
    if f["state_rows_outputs"]:
        # thin3-g2 (thin2-core rows 16-17, plan `state_rows_outputs`): an output of NEW state handles the core answers
        # as (family, handle) rows, as models (its families output is no longer in the RESULT)
        kws.append("state_rows = %s" % jl_strings(f["state_rows_outputs"]))
    handles = [o for o in f["outputs"] if "handle_family" in o]
    if handles:
        # lane wiring-core (G18 W4): the state handle an output answers, as a model (the caller's own when given)
        kws.append("handles = Dict{String,Tuple{Int64,String}}(%s)" % ", ".join(
            "%s => (%d, %s)" % (jl_string(o["name"]), o["handle_family"], jl_string(o.get("given_param") or ""))
            for o in handles))
    return "_Function(%s%s)" % (jl_string(f["path"]),
                                    "; " + ", ".join(kws) if kws else "")


def function_doc(f):
    """A function's docstring paragraph, with its core name where the name rule renamed it (the seed:
    `LanguageModelTrainer_parameter_registry`: "Its core name is `LanguageModelTrainer.
    parameter_registry`.")."""
    return " ".join([doc_line(f["doc"])] + renamed_doc(f["name"], "function"))


def named_tuple(names):
    if not names:
        return "NamedTuple()"
    return "(%s%s)" % (", ".join("%s = %s" % (keyword(n), keyword(n)) for n in names), "," if len(names) == 1 else "")


def given_arrays(f):
    """The arrays of a function's call as a NamedTuple; one that has a mask beside it, and that mask, through src/runtime.jl
    `_unmasked` and `_mask_given`, which split an array with missing values (lane w1232a, the schema's "mask_of")."""
    arrays, masks = signature_arrays(f), plan.array_masks(f)
    if not masks:
        return named_tuple([a["name"] for a in arrays])
    given = []
    for a in arrays:
        name = value = keyword(a["name"])
        if a["name"] in masks:
            value = "Mojolearn.%s(%s)" % ("_unmasked_each" if a.get("list") else "_unmasked", name)
        elif a.get("mask_of"):
            value = "Mojolearn.%s(%s, %s, %s)" % ("_masks_given" if a.get("list") else "_mask_given", keyword(a["mask_of"]),
                                                  name, jl_string(a["name"]))
        given.append("%s = %s" % (name, value))
    return "(%s)" % ", ".join(given)


def given_values(f):
    """The values of a function's call as a NamedTuple; one that may be an array with a mask beside it (audit w1241a:
    mstats.kstest's data2) through `_unmasked`, as `given_arrays`."""
    masks = plan.array_masks(f)
    names = f["signature_params"]
    if not any(n in masks for n in names):
        return named_tuple(names)
    given = ["%s = %s" % (keyword(n), "Mojolearn._unmasked(%s)" % keyword(n) if n in masks else keyword(n)) for n in names]
    return "(%s%s)" % (", ".join(given), "," if len(given) == 1 else "")


def tree_function_text(f, slot, filled):
    """lane adapters-thin (K5, plan "tree_filled": digest(value)): ONE public argument of any Julia value: a numeric
    array goes as the source array itself, any other value as ONE TREE under the structure param (the runtime's tree
    packer with the four leaf kinds), its arrays the items list (src/runtime.jl `_digest_call`); the core writes the
    structure text. (Deleted: `filled_function_text` over `_digest_parts`, the structure encoder.)"""
    src, structure, items = filled
    if not src or not items:
        raise Refused("function %s: a tree_structure param %s without its source / items (%s / %s)" % (
            f["path"], structure, src, items))
    s = keyword(src)
    doc = ["    %s(%s; kwargs...)" % (f["julia_name"], s), "", function_doc(f), "",
           "- `%s`: any value: `nothing`, a Bool, an Integer, a float, a String, bytes (a Vector{UInt8}), a Tuple or "
           "Vector, a Dict or NamedTuple, a `Mojolearn.DigestRecord` or any struct, numeric arrays inside (passed as "
           "they are)." % src,
           "", "Returns its output, or a NamedTuple of its outputs by name (%s)." % ", ".join(
               shown_outputs(f))]
    call = "Mojolearn._digest_call(Mojolearn.%s, %s, %s, %s, %s, kwargs)" % (
        slot, s, jl_string(src), jl_string(structure), jl_string(items))
    return ['"""\n%s\n"""' % doc_text("\n".join(doc)),
            "%s(%s; kwargs...) = %s" % (f["julia_name"], s, function_finish(f, call)), ""]


def shown_outputs(f):
    """The outputs a call answers (the core's sizes outputs are never offered: plan "sizes_outputs")."""
    return [o["name"] for o in f["outputs"] if o["name"] not in f["sizes_outputs"]]


def function_text(f):
    positional, keywords = function_signature(f)
    slot = slot_of("_F_", f["path"])
    filled = f["tree_filled"]
    if filled:
        return tree_function_text(f, slot, filled)
    # the docstring's signature names the keywords (their defaults are listed below; `_UNSET` is internal)
    shown = [k.split(" = ")[0] for k in keywords]
    # (lane w620b) an unexported Base name is shown as it is called: Mojolearn.cumsum(...)
    doc = ["    %s%s(%s; %s)" % ("Mojolearn." if f.get("julia_unexported") else "", f["julia_name"],
                                 ", ".join(positional), ", ".join(shown)), "", function_doc(f), ""]
    for a in signature_arrays(f):
        doc.append("- `%s`: %s (%s)%s.%s" % (a["name"], "a list of arrays" if a.get("list") else "an array",
                                             "/".join(a.get("dtypes", [])), plan.array_absent(a),
                                             (" " + doc_line(a["doc"])) if a.get("doc") else ""))
    for p in f["params"]:
        doc.append("- `%s` (%s): %s" % (p["name"], default_doc(p), doc_line(p["doc"])))
    doc += ["", "Returns its output, or a NamedTuple of its outputs by name (%s)." % ", ".join(shown_outputs(f))]
    # (lane w846) the outputs' own texts, as a method's (`method_value_docs`)
    texts = ["- returns `%s`: %s" % (o["name"], doc_line(o["doc"])) for o in f["outputs"]
             if o.get("doc") and o["name"] not in f["sizes_outputs"]]
    doc += ([""] + texts) if texts else []
    call = "Mojolearn._function_call(Mojolearn.%s, %s, %s, %s)" % (
        slot, given_arrays(f),
        given_values(f), rest_name(f))
    return ['"""\n%s\n"""' % doc_text("\n".join(doc)),
            "%s(%s; %s) = %s" % (f["julia_name"], ", ".join(positional), ", ".join(keywords),
                                 function_finish(f, call)), ""]


def functions_jl(plans):
    functions, left = julia_functions(plans)
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD,
           "# The public functions of the core, each in its module's submodule (constants_generated.jl defines the",
           "# submodules); each function's slot holds its id, found once when the package loads. " + REGEN.lstrip("# "),
           "#"]
    out += plan.header_lines(left, "#")
    out.append("")
    slots = []
    for f in functions:
        slot = slot_of("_F_", f["path"])
        slots.append(slot)
        out.append("const %s = %s" % (slot, function_slot(f)))
    out.append("# every function slot, found once by __init__ (src/Mojolearn.jl)")
    out.append("const _FUNCTIONS = _Function[%s]" % ", ".join(slots))
    out.append("")
    # (a class's method body has its slot, which its class calls, and no function of its own: plan.method_bodies)
    bodies = plan.method_bodies(functions)
    top = [f for f in functions if not f["julia_module"] and f["path"] not in bodies]
    for f in top:
        out += function_text(f)
        if f.get("julia_unexported"):
            # (lane w620b) a Base name: defined here, never exported, called as Mojolearn.<name> (julia_functions)
            out.append("# not exported: Base exports %s; call it as Mojolearn.%s" % (f["julia_name"], f["julia_name"]))
        else:
            out.append("export %s" % f["julia_name"])
        out.append("")
    frozen = plan.frozen_modules(functions)
    laws = plan.frozen_laws(functions)
    held = plan.objects(functions)
    answers = plan.object_answers(functions)  # (make_interp_spline and its like: `object_text` in the function's place)
    out += object_tables(held)
    for mod in [m for m in modules_of(functions, []) if m]:
        out += ["@eval %s begin" % mod, ""]
        for f in functions:
            if f["julia_module"] == mod and f["path"] not in answers and f["path"] not in bodies:
                out += function_text(f)
        for module, (_holds, fs) in frozen.items():
            if fs[0]["julia_module"] == mod:
                out += frozen_text(module, fs, laws.get(module))
        for o in held:
            if o["kind"]["methods"][0]["function"]["julia_module"] == mod:
                out += object_text(o)
        for ask in plan.object_asks(functions):
            if ask["function"]["julia_module"] == mod:
                out += object_ask_text(ask)
        out += ["end # @eval %s" % mod, ""]
    out += verify_jl(plans["verify"])
    return "\n".join(out).rstrip("\n") + "\n"


def frozen_text(module, fs, law=None):
    """`law`: lane w805, plan.frozen_laws' record of the module: src/runtime.jl `_frozen_law`'s method, what
    make_distribution reads of the object given to it.

    lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4; plan.frozen_modules): scipy.stats' frozen distribution in the
    module's submodule, as Distributions.jl's users write a distribution object: `d = StatsNorm.Frozen(loc = 1.0,
    scale = 2.0)`, then `StatsNorm.cdf(d, x)`. `Frozen` holds the arguments the module's functions take after their
    own first one (the functions' own positional and keyword split and defaults); each method `name(d::Frozen, x)` is
    the function form `name(x, d.args...; d.kwargs...)`: the same call, so the same answer, bit for bit. The inner
    constructor's `Val(:held)` keeps Julia's default constructors away from the public one (a frozen beta's
    `Frozen(a, b)` would otherwise replace the two-field default). Lane w705b: a method takes its function's own
    required arrays (none: `mean(d)`) and its own optional arguments as keywords (`rvs(d; size = 3)`), after the held
    ones in the one keyword list."""
    holds = plan.frozen_modules(fs)[module][0]
    positional, keywords = function_signature(fs[0])
    # the method's own arguments are no held ones; the trailing kwargs... stays the function form's own
    held = {keyword(n) for n in holds}
    positional = [p for p in positional if p in held]
    keywords = [k for k in keywords if k.split(" = ")[0] in held]
    names = [n for n, form in fs[0]["signature_forms"] if form != "array" and n in holds]
    if len(names) != len(keywords) or positional != [keyword(n) for n, form in fs[0]["signature_forms"]
                                                     if form == "array" and n in holds]:
        raise ValueError("%s: the frozen form's arguments do not follow the function form's" % module)
    own_of = {f["path"]: ([keyword(n) for n in leading], bool(trailing)) for f, leading, trailing in plan.frozen_methods(fs)}

    def shown(f):
        own, late = own_of[f["path"]]
        return "%s(d%s%s)" % (f["julia_name"], "".join(", " + n for n in own), "; ..." if late else "")
    doc = ("    Frozen(%s; %s)\n\nThe frozen form of `%s` (scipy.stats' frozen distribution): it holds the arguments "
           "and each method of this module that takes a `d::Frozen` first is the function of that name called with "
           "them (the same call, so the same answer, bit for bit). Methods: %s." % (
               ", ".join(positional), ", ".join(names), module, ", ".join(shown(f) for f in fs)))
    out = ['"""\n%s\n"""' % doc_text(doc),
           "struct Frozen",
           "    args::Tuple",
           "    kwargs::NamedTuple",
           "    Frozen(::Val{:held}, args::Tuple, kwargs::NamedTuple) = new(args, kwargs)",
           "end",
           "Frozen(%s; %s) = Frozen(Val(:held), %s, %s)" % (
               ", ".join(positional), ", ".join(keywords), jl_tuple(positional), named_tuple(names)), ""]
    for f in fs:
        own, late = own_of[f["path"]]
        out.append("%s(%s%s) = %s(%s; d.kwargs...%s)" % (
            f["julia_name"], ", ".join(["d::Frozen"] + own), "; own..." if late else "", f["julia_name"],
            ", ".join(own + ["d.args..."]), ", own..." if late else ""))
    if law:
        targets = dict(law["names"])
        by_place = [n for n, form in fs[0]["signature_forms"] if form == "array" and n in holds]
        renamed = [(n, targets[n]) for n in names if targets[n] != n]
        held_kwargs = "d.kwargs"
        if renamed:
            # (an optional shape array is a keyword of the frozen form: it goes over under the object's name for it, the
            # others as they are)
            held_kwargs = "(; (get(Dict(%s), k, k) => v for (k, v) in pairs(d.kwargs))...)" % ", ".join(
                ":%s => :%s" % pair for pair in renamed)
        out.append("Mojolearn._frozen_law(d::Frozen) = (%s, merge((; %s), %s))" % (jl_string(law["name"]), ", ".join(
            "%s = d.args[%d]" % (targets[n], k + 1) for k, n in enumerate(by_place)), held_kwargs))
    return out + [""]


def object_tables(rows):
    """lane w779 (plan.objects): the data of the objects that hold a fit, read by src/runtime.jl `_object_new` and
    `_object_call`: `_OBJECTS`, a row an object, and `_OBJECT_KINDS`, the methods of the ones that have their own. Written
    without objects too (empty): the runtime names them."""
    def key(o, name):
        return jl_string("%s.%s" % (o["module"], name))

    def rules(items):
        return "_ObjectRule[%s]" % ", ".join("_ObjectRule(%s, %s, %s, %s)" % (
            jl_string(r["param"]), jl_value(r["value"]), jl_string(r["when"][0] if r["when"] else ""),
            jl_string(r["when"][1] if r["when"] else "")) for r in items)

    def split(given):
        return "%s, %s" % tuple(map(jl_strings, given))
    out = ["# the objects that hold a fit (lane w779; src/runtime.jl _object_new, _object_call)",
           "const _OBJECTS = Dict{String,_ObjectRow}("]
    for o in rows:
        out.append("    %s => _ObjectRow(%s, %s, %s, %s, %s, %s, %s)," % (
            key(o, o["name"]), key(o, o["makes"]), "%s, %s" % (slot_of("_F_", o["fit"]["path"]), split(
                o["fit_given"])) if o["fit"] else "nothing, String[], String[]",
            jl_strings(o["kept"]), jl_strings(o["numbers"]), jl_strings(o["holds"]), rules(o["defaults"]),
            jl_string((o.get("takes_frozen") or {}).get("text", ""))))
    out += [")", "const _OBJECT_KINDS = Dict{String,Dict{String,_ObjectMethod}}("]
    for o in rows:
        if o["makes"] != o["name"]:
            continue
        out.append("    %s => Dict{String,_ObjectMethod}(" % key(o, o["name"]))
        for m in o["kind"]["methods"]:
            f = m["function"]
            out.append("        %s => _ObjectMethod(%s, Pair{String,String}[%s], %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)," % (
                jl_string(m["name"]), slot_of("_F_", f["path"]),
                ", ".join("%s => %s" % (jl_string(a["name"]), jl_string(a["argument"])) for a in m["own"]),
                jl_strings([a["name"] for a in m["own"] if a["required"]]),
                jl_strings([a["name"] for a in m["own"] if a["held"]]),
                split(m["given"]),
                key(o, m["answers"]) if m["answers"] else '""', rules(m["sets"]), "true" if m.get("varargs") else "false",
                jl_strings(m["kept"]), jl_strings(m["numbers"]), jl_strings(m["replaced"]), jl_strings(m["drops"])))
        out.append("    ),")
    return out + [")"] + object_operators_jl(rows) + [""]


def object_operators_jl(rows):
    """lane w813: the objects' operators, (kind, operator, form) => its method, what a method is given of the other object,
    and the array an object is where a function takes one."""
    def key(o, name):
        return jl_string("%s.%s" % (o["module"], name))
    out = ["const _OBJECT_OPERATORS = Dict{Tuple{String,Symbol,Symbol},String}("]
    out += ["    (%s, Symbol(%s), :%s) => %s," % (key(o, o["name"]), jl_string(symbol), form, jl_string(method))
            for o in rows if o["makes"] == o["name"] for symbol, forms in plan.object_operators(o, "spellings").items()
            for form, method in sorted(forms.items())]
    out += [")", "const _OBJECT_OPERANDS = Dict{String,Vector{Pair{String,Symbol}}}("]
    out += ["    %s => [%s]," % (key(o, o["name"]), ", ".join(
        "%s => Symbol(%s)" % (jl_string(a), jl_string(b)) for a, b in o["kind"]["operand"].items()))
            for o in rows if o["makes"] == o["name"] and o["kind"].get("operand")]
    out += [")", "# the held array that is the object where a function takes one", "const _OBJECT_GIVEN = Dict{String,String}("]
    out += ["    %s => %s," % (key(o, o["name"]), jl_string(plan.object_stands_for(o)))  # (the schema's "stands_for")
            for o in rows if o["makes"] == o["name"] and plan.object_stands_for(o)]
    out += [")", "# what goes with that array: (the function's argument, the held array it is or \"\", the value it is)",
            "const _OBJECT_BESIDE = Dict{String,Vector{Tuple{String,String,Any}}}("]
    out += ["    %s => [%s]," % (key(o, o["name"]), ", ".join(
        "(%s, %s, %s)" % (jl_string(n), jl_string(h or ""), jl_value(v)) for n, h, _, v in plan.object_stands_with(o)))
            for o in rows if o["makes"] == o["name"] and plan.object_stands_with(o)]  # (lane w1325)
    return out + [")"]


def object_text(o):
    """One object's constructor in its module's submodule: `Interpolate.CubicSpline(x, y; bc_type = "natural")`, the
    required arguments by position in the reference's order, the others keywords, as the functions are; then `s(t)`,
    `s.derivative()` (src/runtime.jl `FittedObject`)."""
    positional, keywords, shown = [], [], []
    for s in o["signature"]:
        is_array, spec = plan.object_spec(o, s["name"])
        needed = not spec["optional"] if is_array else bool(spec.get("required"))
        (positional if needed else keywords).append(keyword(s["name"]))
        shown.append("- `%s`: %s" % (s["name"], "an array." if is_array else doc_line(spec["doc"])))
    name = identifier(o["name"], "function")
    methods = "; ".join("called with (%s)" % ", ".join(a["name"] for a in m["own"]) if m["name"] == "__call__" else
                        "`.%s(%s)`" % (m["name"], ", ".join(a["name"] for a in m["own"])) for m in o["kind"]["methods"])
    if o.get("ready"):  # (lane w1232a: Odr.unilinear, a value; src/runtime.jl `_ReadyObject`)
        return ['"""\n%s\n"""' % doc_text("    %s\n\n%s\n\nA `Mojolearn.FittedObject`: %s." % (name, doc_line(o["doc"]), methods)),
                "const %s = Mojolearn._ReadyObject(%s)" % (name, jl_string("%s.%s" % (o["module"], o["name"]))), ""]
    doc = "\n".join(["    %s(%s; %s)" % (name, ", ".join(positional), ", ".join(keywords)), "", doc_line(o["doc"]), ""]
                    + shown + ["", "Returns a `Mojolearn.FittedObject`: %s." % methods])
    return ['"""\n%s\n"""' % doc_text(doc),
            "%s(%s; %s) = Mojolearn._object_new(%s, %s)" % (
                name, ", ".join(positional), ", ".join("%s = Mojolearn._UNSET" % k for k in keywords),
                jl_string("%s.%s" % (o["module"], o["name"])), named_tuple([s["name"] for s in o["signature"]])), ""]


def object_ask_text(ask):
    """lane w1332 (plan.object_asks): a base class of a module's objects, `x in Sparse.spmatrix` (every object is a
    `FittedObject`, so the class is a value that holds which ones; src/runtime.jl `_ObjectFamily`), or a function that asks for
    a class, `Sparse.isspmatrix(x)`."""
    name = identifier(ask["name"], "function")
    doc = "    %s\n\n%s." % ("x in %s" % name if ask["base"] else "%s(x)" % name, doc_line(plan.ask_doc(ask)))
    made = "Mojolearn._ObjectFamily(%s)" % jl_strings(ask["kinds"])
    return ['"""\n%s\n"""' % doc_text(doc), "const %s = %s" % (name, made) if ask["base"] else
            "%s(x) = x in %s" % (name, made), ""]


def verify_jl(verify):
    """ABI 12 (lane CORE-VERIFY): `mojolearn_verify()` and `mojolearn_verify_coverage()` (the package's mojolearn_
    prefix, as mojolearn_column), from the manifest's "verify" tables: one call each (src/runtime.jl `_verify_columns`:
    the C call, the core holding its process lock, the RESULT's fields read by name), the report as a column table (a NamedTuple
    of vectors, which Tables.jl and DataFrames take as is), the outcome and kind codes as the manifest's words. Nothing
    is compared or hashed here. [] for a manifest without the tables."""
    if not verify:
        return []

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise ValueError("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "String[%s]" % ", ".join(json.dumps(w) for w, _ in ordered)

    def strings(values):
        return "String[%s]" % ", ".join(json.dumps(v) for v in values)

    report, coverage = verify["report"], verify["coverage"]
    return ["# ---- THE CORE VERIFY (ABI 12; the manifest's \"verify\" tables; src/runtime.jl _verify_columns)", "",
            "const _VERIFY_REPORT = %s" % strings(n for n, _ in report),
            "const _VERIFY_REPORT_KINDS = %s" % strings(k for _, k in report),
            "const _VERIFY_COVERAGE = %s" % strings(n for n, _ in coverage),
            "const _VERIFY_COVERAGE_KINDS = %s" % strings(k for _, k in coverage),
            "const _VERIFY_OUTCOMES = %s" % words(verify["outcomes"]),
            "const _VERIFY_KINDS = %s" % words(verify["kinds"]),
            "const _VERIFY_TAMPER = Int64(%d)" % verify["tamper"],
            "const _VERIFY_ALL = Int64(%d)" % verify["all"], "",
            "function _verify_table(cols::Dict{String,Any}, names::Vector{String}, kinds::Vector{String}, flags::Bool)",
            "    values = Any[]",
            "    for (name, kind) in zip(names, kinds)",
            "        v = cols[name]",
            "        if name == \"outcome\"",
            "            push!(values, String[_VERIFY_OUTCOMES[Int(x) + 1] for x in v])",
            "        elseif name == \"kind\"",
            "            push!(values, String[_VERIFY_KINDS[Int(x) + 1] for x in v])",
            "        elseif kind == \"int64\"",
            "            push!(values, flags ? Bool[x != 0 for x in v] : Int64[Int64(x) for x in v])",
            "        else",
            "            push!(values, String[String(x) for x in v])",
            "        end",
            "    end",
            "    return NamedTuple{Tuple(Symbol.(names))}(Tuple(values))",
            "end", "",
            '"""',
            "    mojolearn_verify(; tamper = false, %s = nothing)" % verify["test"],
            "",
            "Verify this library's bits: every estimator and function lane of the core's verify runs on its small fixture,",
            "and the core compares its digest with the one reference recorded for the lane (the same on every device in",
            "identical mode). `tamper = true` changes each lane's first input word by one unit in its last place first.",
            "`%s` names one lane to run (an estimator's class name or a function's path); `nothing` runs every lane." %
            verify["test"],
            "Returns a column table: `lane`, `kind`, `outcome` (\"matched\", \"differs\", \"owed\", \"refused\",",
            "\"not_on_column\", \"unstable\"), `digest`, `expected`, `text`. Only \"matched\" is a pass: an \"owed\" lane has no",
            "recorded reference yet, so it is not verified.",
            '"""',
            "mojolearn_verify(; tamper::Bool = false, %s::Union{Nothing,AbstractString} = nothing) = _verify_table(" %
            verify["test"],
            "    _verify_columns(false, tamper ? _VERIFY_TAMPER : Int64(0), _VERIFY_REPORT,",
            "                    %s === nothing ? _VERIFY_ALL : _verify_lane(%s)), _VERIFY_REPORT," % (
                verify["test"], verify["test"]),
            "    _VERIFY_REPORT_KINDS, false)",
            "export mojolearn_verify", "",
            '"""',
            "    mojolearn_verify_coverage()",
            "",
            "Which estimators and functions the verify covers: a column table of `name`, `kind`, whether each has a verify",
            "`lane`, a `fixture`, a `digest` and a recorded `reference`, and `why` it has no lane.",
            '"""',
            "mojolearn_verify_coverage() = _verify_table(_verify_columns(true, Int64(0), _VERIFY_COVERAGE, _VERIFY_ALL),",
            "                                           _VERIFY_COVERAGE, _VERIFY_COVERAGE_KINDS, true)",
            "export mojolearn_verify_coverage", ""]


# ---- the conformance cases: lane adapters-thin (Layer 3) deleted test/conformance_generated.jl and its emitters
# (case_value, fixture_jl, construct_jl, column_case, CASE_ARRAY_TYPES, case_number, function_case_*,
# function_cases_jl, split_method_name, conformance_jl): test/runtests.jl reads src/capi/tests/conformance.d
# itself (tools/ops/conformance_cases.py), its skip rules in its own table.


def identifiers(plans):
    """EVERY NAME THIS TEMPLATE WRITES from the manifest (lane adapter-names; tools/ops/check_adapter_names.py checks
    them legal and collision-free): (scope, kind, core name, emitted text), from the same offer filters and the same
    name functions render uses. Scopes are Julia's namespaces: "package" (the module Mojolearn: estimators, result
    types, method generics, named-constructor generics, top-level functions and constants, submodules, slots),
    "module:<Submodule>" (a public module's functions and constants), "call:<owner>" (the keyword and positional
    argument names of one constructor, method or function), "struct:<case>" (a conformance fixture's NamedTuple
    keys)."""
    plans = plan.plans_of(plans)
    estimators, _ = julia_offered(plans)
    for e in estimators:
        if e.get("named_ctor"):
            cls, ctor = e["named_ctor"]
            yield ("package", "method", e.get("named_core", ctor), ctor)
            for p in e["params"]:
                yield ("call:%s" % e["name"], "keyword", p["name"], keyword(p["name"]))
            continue
        yield ("package", "estimator", e["name"], e["julia_name"])
        rc_name = e["result_class_name"]
        if rc_name and rc_name.isidentifier():
            rc = identifier(rc_name, "type")
            if rc != e["julia_name"]:
                yield ("package", "type", rc_name, rc)
        for p in e["params"]:
            yield ("call:%s" % e["name"], "keyword", p["name"], keyword(p["name"]))
        if e.get("construct_input") and e["construct_input"] != "data":
            yield ("call:%s" % e["name"], "param", e["construct_input"], keyword(e["construct_input"]))
        for m in e["offered_methods"]:
            yield ("package", "constant", "%s.%s" % (e["name"], m["name"]), slot_name(e, m))
            if not m.get("protocol") and not m.get("julia_base") and not m.get("julia_hidden"):
                yield ("package", "method", m["public"], method_name(m))
            for k in m.get("python_positional") or []:
                if k not in ("kwargs", "model", "X", "y", "sample_weight"):
                    yield ("call:%s.%s" % (e["name"], m["name"]), "param", k, keyword(k))
    functions, _ = julia_functions(plans)
    constants, _ = julia_constants(plans, functions)
    bodies = plan.method_bodies(functions)  # (a slot each, and no function)
    for f in functions:
        scope = "module:%s" % f["julia_module"] if f["julia_module"] else "package"
        yield ("package", "constant", f["path"], slot_of("_F_", f["path"]))
        if f["path"] in bodies:
            continue
        yield (scope, "function", f["name"], f["julia_name"])
        for name, _form in f["signature_forms"]:
            yield ("call:%s" % f["path"], "keyword", name, keyword(name))
    # lane w656 (T9): each frozen distribution's type in its module (`frozen_text`)
    for module, (_holds, fs) in plan.frozen_modules(functions).items():
        yield ("module:%s" % fs[0]["julia_module"], "type", module, "Frozen")
    for o in plan.objects(functions):  # lane w779 (`object_text`)
        if not o["same_name"]:
            yield ("module:%s" % o["kind"]["methods"][0]["function"]["julia_module"], "function",
                   "%s.%s" % (o["module"], o["name"]), identifier(o["name"], "function"))
            for s in o["signature"]:
                yield ("call:%s.%s" % (o["module"], o["name"]), "keyword", s["name"], keyword(s["name"]))
    for ask in plan.object_asks(functions):  # lane w1332 (`object_ask_text`)
        yield ("module:%s" % ask["function"]["julia_module"], "function", "%s.%s" % (ask["module"], ask["name"]),
               identifier(ask["name"], "function"))
    for c in constants:
        scope = "module:%s" % c["julia_module"] if c["julia_module"] else "package"
        yield (scope, "constant", c["name"], c["julia_name"])
    for module, jname in module_names(plans).items():
        if isinstance(jname, str):
            yield ("package", "module", module, jname)
    # (lane adapters-thin Layer 3: no generated conformance file, so no fixture NamedTuple keys are written here)


def _jl_value(kind, value):
    """The Julia literal of a case's value (a state handle argument: the model `state`)."""
    if kind == "estimator":
        return "state"
    if kind == "int":
        return str(int(value))
    if kind == "float":
        return repr(float(value))
    if kind == "bool":
        return "true" if value else "false"
    return jl_string(value)


def forms_typed_jl(plans):
    """THE TYPED ENTRIES OF THE FORMS TEST (test/stub_forms_typed.jl): one generated function and one generated
    constructor per distinct signature shape (plan.forms_cases, filtered by this language's offer), each called with
    plain values over the stub library and its record (stub_last_call) checked."""
    functions, _ = julia_functions(plans)
    by_path = {f["path"]: f for f in functions}
    offered = {e["name"] for e in julia_offered(plans)[0]}
    cases = plan.forms_cases(by_path, offered, LANG)
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD, REGEN, "#"] + forms_expect.notice(
        "# ", "constructor", "stub_last_call") + ["",
           "using Test", "using Mojolearn", "const ML = Mojolearn", "",
           "function last_call()", "    fn = ML.Libdl.dlsym(ML._LIB[], :stub_last_call)", "    n = Ref{Int64}(0)",
           "    @assert ccall(fn, Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), C_NULL, 0, n) == 0",
           "    buf = Vector{UInt8}(undef, n[] + 1)",
           "    @assert ccall(fn, Int64, (Ptr{UInt8}, Int64, Ptr{Int64}), buf, length(buf), n) == 0",
           "    return String(buf[1:n[]])", "end", "",
           "# " + forms_expect.ARRAYS_SENT,
           "typed_array(rank, offset) = (rank == 2 ? [1.0 2.0; 3.0 4.0] : [1.0, 2.0, 3.0]) .+ offset", "",
           "# " + forms_expect.BY_HEAD,
           "function check(record, expect)", "    lines = split(record, '\\n')",
           "    for (head, parts) in expect",
           "        at = findfirst(l -> l == head || startswith(l, head * \" \"), lines)",
           "        @test at !== nothing", "        at === nothing && continue",
           "        for p in parts", "            @test occursin(p, lines[at])", "        end",
           "    end", "end", "",
           "# whether a record holds every expected line (a planted fault's does not)",
           "holds(record, expect) = all(expect) do (head, parts)",
           "    any(l -> (l == head || startswith(l, head * \" \")) && all(p -> occursin(p, l), parts), split(record, '\\n'))",
           "end", "",
           "@testset \"Mojolearn.jl typed entries (stub library)\" begin",
           "    state = ML.%s()" % identifier(plan.FORMS_STATE_CLASS, "estimator")]

    def expect_jl(expect):
        return forms_expect.expected(expect, jl_string, "[%s]", "(%s, String[%s])")

    for c in cases["functions"]:
        f = by_path[c["path"]]
        where = "ML.%s.%s" % (f["julia_module"], f["julia_name"]) if f["julia_module"] else "ML.%s" % f["julia_name"]
        pos = ["typed_array(%d, %d)" % (r, c["offsets"][n]) for n, form, r in c["arrays"] if form == "positional"]
        kws = ["%s = typed_array(%d, %d)" % (keyword(n), r, c["offsets"][n]) for n, form, r in c["arrays"]
               if form == "keyword"]
        kws += ["%s = %s" % (keyword(n), _jl_value(k, v)) for n, k, v, _req in c["values"]]
        out += ["    @testset %s begin" % jl_string(c["path"]),
                "        %s(%s%s)" % (where, ", ".join(pos), "; " + ", ".join(kws) if kws else ""),
                "        check(last_call(), %s)" % expect_jl(c["expect"]), "    end"]
    for c in [c for c in cases["functions"] if c["session"]]:
        # lane w885: the same function called in a session, a tensor for each array
        kws = ["%s = x_" % keyword(n) for n, _form, _r in c["arrays"]]
        kws += ["%s = %s" % (keyword(n), _jl_value(k, v)) for n, k, v, _req in c["values"]]
        out += ["    @testset %s begin" % jl_string(c["path"] + " in a session"),
                "        s_ = ML.Session()", "        x_ = ML.tensor(s_, Float32[1, 2])",
                "        s_.%s(; %s)" % (".".join(keyword(p) for p in c["path"].split(".")), ", ".join(kws)),
                "        check(last_call(), %s)" % expect_jl(c["session"]), "        close(s_)", "    end"]
    out += session_script_jl(cases["session_calls"], expect_jl)
    for c in cases["estimators"]:
        kws = ["%s = %s" % (keyword(n), _jl_value(k, v)) for n, k, v, _req in c["values"]]
        out += ["    @testset %s begin" % jl_string(c["name"]),
                "        m = ML.%s(%s)" % (identifier(c["name"], "estimator"), "; " + ", ".join(kws) if kws else ""),
                "        check(last_call(), %s)" % expect_jl(c["expect"]), "        close(m)", "    end"]
    state_name = identifier(plan.FORMS_STATE_CLASS, "estimator")
    for e in julia_offered(plans)[0]:
        if (e.get("varargs_param") is None or e.get("construct_input") or e.get("held")
                or not e.get("julia_name")):
            continue   # (the condition `varargs_lines` writes the form under)
        # lane w664 (the manifest's class-level "varargs", `varargs_lines`): the positional items make the SAME C call
        # as the list keyword (one estimator list of the same two handles): the two records are equal
        k = keyword(e["varargs_param"]["name"])
        out += ["    @testset %s begin" % jl_string(e["name"] + " varargs"),
                "        a_ = ML.%s(); b_ = ML.%s()" % (state_name, state_name),
                "        m1 = ML.%s(; %s = [a_, b_]); listed = last_call()" % (e["julia_name"], k),
                "        m2 = ML.%s(a_, b_); varied = last_call()" % e["julia_name"],
                "        @test occursin(\"kind=ESTIMATOR_LIST\", listed)", "        @test varied == listed",
                "        close(m1); close(m2); close(a_); close(b_)", "    end"]
    out += ["    close(state)", "end", ""]
    return "\n".join(out)


def session_script_jl(script, expect_jl):
    """lane w897: the session's script (expected_calls.json "session_calls") as this language writes it."""
    if script is None:
        return []
    ids, cls = script["ids"], keyword(script["class"])
    opened = ["        s_ = ML.Session()", "        x_ = ML.tensor(s_, Float32[1, 2])"]

    def checked(expect):
        return "        check(last_call(), %s)" % expect_jl(expect)

    def path(p):
        return "s_." + ".".join(keyword(part) for part in p.split("."))

    out = ["    @testset \"an estimator in a session\" begin"] + opened + [
        "        est = s_.%s(; %s)" % (cls, ", ".join("%s = %s" % (keyword(v["name"]), _jl_value(v["kind"], v["value"]))
                                                      for v in script["values"])), checked(script["made"])]
    out += ["        @test !occursin(%s, last_call())" % jl_string("t%s," % n) for n in script["absent"]]
    out += ["        @test est.fit(x_) === est", checked(script["fit"]),
            "        @test est.transform(x_).id == %d" % ids["transform"], checked(script["transform"]),
            "        @test est.fit_transform(x_).id == %d" % ids["fit_transform"], checked(script["fit_transform"]),
            "        @test est.%s.id == %d" % (keyword(script["attribute"]), ids["attribute"]), checked(script["read"]),
            "        refused = try est.%s(x_); \"\" catch e; sprint(showerror, e) end" % keyword(script["refused"]["member"]),
            "        @test occursin(%s, refused)" % jl_string(script["refused"]["words"]),
            "        # PLANTED: a call that lost its keywords does not pass the check above", "        s_.%s()" % cls,
            "        @test !holds(last_call(), %s)" % expect_jl(script["made"]), "        close(s_)", "    end"]
    one, several = script["array"], script["several"]
    if one is not None:
        out += ["    @testset \"an array of the caller's in a session\" begin"] + opened + [
            "        %s(; %s = [%s])" % (path(one["path"]), keyword(one["name"]), ", ".join(repr(float(v)) for v in one["data"])),
            checked(one["expect"]), "        close(s_)", "    end"]
    if several is not None:
        out += ["    @testset \"several outputs in a session\" begin"] + opened + [
            "        answer = %s(x_, 0.0)" % path(several["path"])]
        out += ["        @test answer.%s.id == %d" % (keyword(n), ids[n]) for n in several["leading"] + several["more"]]
        out += ["        close(s_)", "    end"]
    return out


JL_ELEM = {"F32": "Float32", "F64": "Float64", "I32": "Int32", "I64": "Int64"}


def _jl_array(dtype, shape, data):
    """A case array as Julia holds it: a Vector, or a rows x cols Matrix (the row-major data laid out column-major once,
    values unchanged; the adapter hands it to the core row-major)."""
    items = "%s[%s]" % (JL_ELEM[dtype], ", ".join(str(int(v)) if dtype in ("I32", "I64") else repr(float(v))
                                                    for v in data))
    if len(shape) == 1:
        return items
    if len(shape) >= 3:
        # (lane w620c) a rank-3 X, rows x steps x features: the row-major data reshaped in reverse order and its axes
        # reversed, so X[i, j, k] is the case's element (i, j, k); the adapter hands it as one rank-3 descriptor;
        # (lane w651) any rank above 2 the same way (the reversed extents filled, the axes reversed)
        n = len(shape)
        return "permutedims(reshape(%s, %s), (%s))" % (items, ", ".join("%d" % s for s in reversed(shape)),
                                                       ", ".join(str(k) for k in range(n, 0, -1)))
    return "permutedims(reshape(%s, %d, %d))" % (items, shape[1], shape[0])


def _xl_states_jl(plans, offered, by_path, methods):
    """(lane w651) The state cases of the cross-language test (cross_language.state_cases) in the Julia runner, as a
    Julia user writes them: `data = ML.SingleCellData()`, `set(data, X; slot = "X", key = "")`, the generated
    write_h5ad / `back = ML.adapters.h5ad.read_h5ad(; path = p)` (the container it returns), `get(back; slot, key).data`;
    `program = ML.import_model(; source = ...)`, `run(program; arrays = Dict(name => x))` and the first item of its per-output
    list. The names are the ones this template offers (julia_offered, julia_functions); the h5ad file goes in a
    directory the runner makes (mktempdir) and removes."""
    states = cross_language.state_cases(plans)
    out = []

    def where(path):
        f = by_path[path]
        return "ML.%s.%s" % (f["julia_module"], f["julia_name"]) if f["julia_module"] else "ML.%s" % f["julia_name"]

    for c in states:
        out.append("    # %s" % c["case"])
        if c["form"] == "h5ad":
            e = offered.get("SingleCellData")
            if e is None or not e.get("julia_name") or any(p not in by_path for p in (
                    "adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "adapters.single_cell.run")):
                cross_language.GAPS.append((c["case"], "the Julia adapter offers no SingleCellData, write_h5ad, "
                                                       "read_h5ad or adapters.single_cell.run"))
                continue
            set_, get_ = (method_name(methods["SingleCellData"][n]) for n in ("set", "get"))
            parts = c["elements"]
            out += ["    let", "        RUN[] += 1", "        dir = mktempdir()", "        back = nothing",
                    "        try", "            data = ML.%s()" % e["julia_name"]]
            for slot, key, dtype, rows, cols, data, _part in parts:
                # (lane w669) the text element is Julia's own Vector{String} (the adapter packs it once as a TEXT array)
                given = ("String[%s]" % ", ".join(jl_string(v) for v in data) if dtype == cross_language.TEXT_DTYPE
                         else _jl_array(dtype, (rows, cols), data))
                out.append("            ML.%s(data, %s; slot = %s, key = %s)" % (
                    set_, given, jl_string(slot), jl_string(key)))
            # (lane w657a) one workflow step run by the core on the container; `function` is a Julia keyword, so the
            # generated signature names it var"function"
            out += ["            %s(; var\"function\" = %s, arguments = %s, container = data)" % (
                        where("adapters.single_cell.run"), jl_string(c["step"]["function"]),
                        jl_string(c["step"]["arguments"])),
                    "            path = joinpath(dir, %s)" % jl_string(c["file"]),
                    "            %s(; filepath = path, adata = data)" % where("adapters.h5ad.write_h5ad"),
                    "            back = %s(; path = path)" % where("adapters.h5ad.read_h5ad"),
                    "            close(data)",
                    "        catch e"]
            out += ["            refused(%s, %s, e)" % (jl_string(c["case"]), jl_string(p[6])) for p in parts]
            out += ["        finally", "            rm(dir; recursive = true, force = true)", "        end",
                    "        if back !== nothing"]
            for slot, key, dtype, _rows, _cols, _data, part in parts:
                # (lane w669) the text element's answer is Julia's list of str, digested as that list (text_line)
                out += ["            try",
                        "                %s(%s, %s, getproperty(ML.%s(back; slot = %s, key = %s), :%s))" % (
                            "text_line" if dtype == cross_language.TEXT_DTYPE else "answer_line",
                            jl_string(c["case"]), jl_string(part), get_, jl_string(slot), jl_string(key),
                            c["get_output"]),
                        "            catch e", "                refused(%s, %s, e)" % (jl_string(c["case"]), jl_string(part)),
                        "            end"]
            out += ["            close(back)", "        end", "    end"]
        else:
            if "import_model" not in by_path or "ImportedProgram" not in methods:
                cross_language.GAPS.append((c["case"], "the Julia adapter offers no import_model"))
                continue
            run = method_name(methods["ImportedProgram"]["run"])
            out += ["    let", "        RUN[] += 1", "        try",
                    "            program = %s(; source = %s)" % (where("import_model"), jl_string(c["source"])),
                    # (lane w705b: every input of the model; a float32 one's elements all `fill`: Julia's column-major
                    # Array of the stated extents holds the same bytes the core reads row-major)
                    ] + ["            x%d = %s" % (j, "fill(Float32(%r), %s)" % (
                             float(c["fill"]), ", ".join(str(s) for s in shape)) if data is None
                             else _jl_array(dtype, shape, data))
                         for j, (_key, dtype, shape, data) in enumerate(c["inputs"])] + [
                    # (audit w651a: the inputs by name are the `arrays` keyword, a Dict of the declared input names,
                    # src/runtime.jl _call_rich's named-block branch; a Dict given by POSITION is one array item, which
                    # the block cannot describe)
                    "            answer = ML.%s(program; arrays = Dict(%s))" % (run, ", ".join(
                        "%s => x%d" % (jl_string(i[0]), j) for j, i in enumerate(c["inputs"]))),
                    "            # (the per-output list's item; one array answered as itself)",
                    "            answer_line(%s, %s, answer isa AbstractVector && !(answer isa AbstractVector{<:Number}) ?"
                    " answer[%d] : answer)" % (jl_string(c["case"]), jl_string(c["output"]), c["index"] + 1),
                    "            close(program)",
                    "        catch e", "            refused(%s, %s, e)" % (jl_string(c["case"]), jl_string(c["output"])),
                    "        end", "    end"]
    return out


def cross_language_jl(plans):
    """THE JULIA CASE RUNNER of the one-time cross-language identity test (julia/cross_language/cross_language.jl;
    adapter_templates/cross_language.py: the cases and the lines printed). Run only by that test, as the install check's
    program of tools/ops/install_checks.sh's julia unit (INSTALL_PROGRAM=cross_language): the package added into a
    clean depot. The generated constructors, fit! and methods, and the generated functions; every digest is the core's
    (fitted_digest, digest)."""
    cases = cross_language.cases(plans)
    offered = {e["name"]: e for e in julia_offered(plans)[0]}
    by_path = {f["path"]: f for f in julia_functions(plans)[0]}
    methods = {e["name"]: {m["name"]: m for m in e["methods"]} for e in plans["estimators"]}
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD, "#"] + cross_language.heading("#", "Julia") + [
        "using Mojolearn", "const ML = Mojolearn", "",
        "# the JSON text of a function's answer (one TEXT value, texts or bytes: the same text)",
        "as_text(v) = v isa AbstractString ? String(v) : v isa AbstractVector{<:AbstractString} ? join(v) :",
        "             v isa AbstractArray{UInt8} ? rstrip(String(copy(vec(v))), '\\0') :",
        "             error(\"the answer is a $(typeof(v)), not its JSON text\")", "",
        "# THE ANSWER'S FORM (every language's rule, adapter_templates/cross_language.py): a rows x cols Matrix in its",
        "# own element type (a Vector n x 1, a number 1 x 1); only the shape is set (reshape shares the elements)",
        "form2(a::AbstractMatrix) = a",
        "form2(a::AbstractVector) = reshape(a, length(a), 1)",
        "form2(a::Number) = reshape([a], 1, 1)",
        "form2(a) = error(\"the answer is a $(typeof(a)) (the test digests rank 2 at most)\")",
        "const WORDS = Dict{DataType,String}(Float32 => \"F32\", Float64 => \"F64\", Int32 => \"I32\", Int64 => \"I64\")",
        "line(name, part, text) = println(\"XLANG\\t\", name, \"\\t\", part, \"\\t\", text)",
        "# the digest of the matrix this program holds, with its dtype and rows x cols (the verdict compares them)",
        "function answer_line(name, part, answer)",
        "    a = form2(answer)",
        "    line(name, part, string(as_text(ML.digest(a)), \"\\t\", get(WORDS, eltype(a), string(eltype(a))), \"\\t\",",
        "                            size(a, 1), \"x\", size(a, 2)))",
        "end",
        "# (lane w669) a list of str (a text column's answer): digested as the list this program holds (the core's text",
        "# digest, the same in every language); its dtype word TEXT and rows x cols its count x 1",
        "function text_line(name, part, answer)",
        "    values = Vector{String}(answer)",
        "    line(name, part, string(as_text(ML.digest(values)), \"\\tTEXT\\t\", length(values), \"x1\"))",
        "end",
        "refused(name, part, e) = line(name, part, \"REFUSED\\t\" * join(split(sprint(showerror, e)), \" \"))", "",
        "const RUN = Ref(0)", "",
        "# an estimator case: made with its values, fitted, its fitted digest, then its method's answer digested",
        "function estimator(name, make, fit, X, y, method)",
        "    RUN[] += 1", "    part = fit ? \"state\" : method[1]",
        "    try", "        m = make()",
        "        if fit", "            y === nothing ? ML.fit!(m, X) : ML.fit!(m, X, y)",
        "            line(name, \"state\", ML.fitted_digest(m))", "        end",
        "        if method !== nothing", "            part = method[1]",
        "            answer_line(name, part, method[2](m, X))", "        end",
        "        close(m)", "    catch e", "        refused(name, part, e)", "    end", "end", "",
        # lane w646b (the attribute kind): fitted, then the attribute read by name (ML.attribute, the core's one
        # attribute answer through `_present`: a dense attribute its array, a composed one its fields by Python name)
        "# one field of an attribute's answer: the value itself, or a composed answer's field by its Python name",
        "field_of(v, f) = v isa AbstractDict ? v[f] : v isa NamedTuple ? v[Symbol(f)] : getproperty(v, Symbol(f))",
        "function attribute_case(name, make, X, y, attr, fields)",
        "    RUN[] += 1", "    part = \"state\"",
        "    try", "        m = make()",
        "        y === nothing ? ML.fit!(m, X) : ML.fit!(m, X, y)",
        "        line(name, \"state\", ML.fitted_digest(m))",
        "        part = fields[1][2]",
        "        v = ML.attribute(m, attr)",
        "        for (field, p) in fields",
        "            part = p",
        "            answer_line(name, part, field == attr ? v : field_of(v, field))",
        "        end",
        "        close(m)", "    catch e", "        refused(name, part, e)", "    end", "end", "",
        "function function_case(name, output, call)", "    RUN[] += 1",
        "    try", "        answer_line(name, output, call())", "    catch e",
        "        refused(name, output, e)", "    end", "end", "",
        "function main()",
        "    println(\"INSTALL_CHECK library \", ML._LIB_DIR[])",
        "    println(\"INSTALL_CHECK report \", as_text(ML.runtime_report()))"]
    for c in cases:
        out.append("    # %s" % c["case"])
        if c["kind"] in ("estimator", "attribute"):
            e = offered.get(c["estimator"])
            if e is None or not e.get("julia_name"):
                # (audit w620a) julia_offered keeps a named constructor's entry with julia_name None (its class is made
                # by `ctor(::Type{C}; ...)`): not a type of its own to call, so a gap, never `ML.None(...)`
                cross_language.GAPS.append((c["case"], "the Julia adapter offers no %s type" % c["estimator"]))
                continue
            kws = ", ".join("%s = %s" % (keyword(n), _jl_value(kind, v)) for n, kind, v in c["values"])
            make = "() -> ML.%s(%s)" % (e["julia_name"], "; " + kws if kws else "")
            x, y = _jl_array(*c["x_array"]), _jl_array(*c["y_array"]) if c["y_array"] else "nothing"
            method = "nothing"
            if c["method"]:
                method = "(%s, ML.%s)" % (jl_string(c["method"]), method_name(methods[c["estimator"]][c["method"]]))
            if c["kind"] == "attribute":
                # lane w646b (the attribute kind): `attribute_case` above, (field, part) per listed field
                fields = ", ".join("(%s, %s)" % (jl_string(f), jl_string(part)) for f, part, _dtype in c["attribute_rows"])
                out.append("    attribute_case(%s, %s, %s, %s, %s, [%s])" % (
                    jl_string(c["case"]), make, x, y, jl_string(c["attribute"]), fields))
                continue
            out.append("    estimator(%s, %s, %s, %s, %s, %s)" % (
                jl_string(c["case"]), make, "true" if c["fit"] else "false", x, y, method))
            continue
        f = by_path.get(c["path"])
        if f is None:
            cross_language.GAPS.append((c["case"], "the Julia adapter offers no %s" % c["path"]))
            continue
        where = "ML.%s.%s" % (f["julia_module"], f["julia_name"]) if f["julia_module"] else "ML.%s" % f["julia_name"]
        if c.get("dlpack"):
            # lane w691 (the CPU DLPack element, cross_language.py `_dlpack_case`): each array lent as a kDLCPU tensor by
            # the core (ML.dlpack_lend), given as itself (a DLPackOwner, the direct form), closed once after the call
            lent = [_jl_array(d, s, data) for _k, d, s, data, _p in c["arrays"]]
            at = {k: "ts[%d]" % (i + 1) for i, (k, *_rest) in enumerate(c["arrays"])}
            pos = [at[k] for k, _d, _s, _data, p in c["arrays"] if p]
            kws = ["%s = %s" % (keyword(k), at[k]) for k, _d, _s, _data, p in c["arrays"] if not p]
            kws += ["%s = %s" % (keyword(n), _jl_value(kind, v)) for n, kind, v in c["values"]]
            out.append("    function_case(%s, %s, () -> (ts = [%s]; try; %s(%s%s); finally; foreach(close, ts); end))" % (
                jl_string(c["case"]), jl_string(c["output_name"]), ", ".join("ML.dlpack_lend(%s)" % a for a in lent),
                where, ", ".join(pos), "; " + ", ".join(kws) if kws else ""))
            continue
        pos = [_jl_array(d, s, data) for _k, d, s, data, p in c["arrays"] if p]
        kws = ["%s = %s" % (keyword(k), _jl_array(d, s, data)) for k, d, s, data, p in c["arrays"] if not p]
        kws += ["%s = %s" % (keyword(n), _jl_value(kind, v)) for n, kind, v in c["values"]]
        out.append("    function_case(%s, %s, () -> %s(%s%s))" % (
            jl_string(c["case"]), jl_string(c["output_name"]), where, ", ".join(pos),
            "; " + ", ".join(kws) if kws else ""))
    out += _xl_states_jl(plans, offered, by_path, methods)
    out += ["    println(\"XLANG_END\\t\", RUN[])", "    return 0", "end", "",
            "code = try", "    main()", "catch e", "    println(\"INSTALL_CHECK error: \", sprint(showerror, e))", "    1",
            "end", "exit(code)", ""]
    return "\n".join(out)


def render(manifest, conformance, function_conformance=None):
    """The Julia package's generated files. `function_conformance`: conformance.d' X records as
    gen_adapters.py hands it over (its cases inline); None renders no function case. The manifest is read once, by
    plan.build_plans; everything below renders plans."""
    plan.manifest_facts_check(manifest)  # a manifest without the core's facts is refused in words (plan.MANIFEST_FACTS)
    plans = plan.build_plans(manifest, conformance, function_conformance)
    files = {PKG + "/src/constants_generated.jl": constants_jl(plans),
             PKG + "/src/estimators_generated.jl": estimators_jl(plans),
             PKG + "/src/functions_generated.jl": functions_jl(plans)}
    runtime_names_check(plans, files)
    files[PKG + "/test/stub_forms_typed.jl"] = forms_typed_jl(plans)
    files[cross_language.RUNNERS["julia"]] = cross_language_jl(plans)  # the one-time cross-language identity test's
    return files


# ---- the catalog's view of an operation (adapter_templates/views.py) -----------------------------------------------

#: what holds for every Julia operation (views.WORDS): data for the catalog and the language's page
VIEW = {
    "import": "using Mojolearn",
    "arrays": {
        "dense": "a Julia array: a Matrix with a row per sample, column-major as Julia holds it, read where it lies; a Vector",
        "sparse": "a sparse matrix (SparseArrays)", "table": "a NamedTuple of column vectors", "text": "a Vector{String}",
        "absent": "nothing"},
    "settings": "by keyword under the parameter's own name, KMeans(n_clusters = 3) and predict(model, X; return_std = true); "
                "one not given takes the default",
    "answers": "one output is an array or a number; several are a NamedTuple",
    "errors": "a thrown MojolearnError whose message is the library's, beginning with its class (ValueError, TypeError, ...); "
              "e.code is the stable code (INVALID_ARGUMENT, NOT_FITTED, ...) and e.argument the argument it is about; "
              "warnings are log records of level Warn, with a code (NOT_CONVERGED) too",
    "lifetime": "the model frees its native memory when it is collected, or now by close(model); an array given to a "
                "constructor is kept, not copied, until then",
    "function_lifetime": "nothing to free: the answers are Julia values",
    "comment": "# %s", "make": "%s", "run": "%s", "keep": "answer = %s",
}
#: the call of a method offered as a function of Base's (PROTOCOLS)
VIEW_PROTOCOLS = {"len": "length(model)", "iter": "iterate(model)", "getitem": "model[%s]", "call": "model(%s)",
                  "setitem": "model[%s] = %s", "contains": "%s in model"}


def view_entries(plans):
    """The catalog entries this package offers (views.entries), by the offer `render` uses."""
    estimators, left = julia_offered(plans)
    functions, functions_left = julia_functions(plans)
    return views.entries(plans, {e["name"]: e for e in estimators}, {f["path"]: f for f in functions},
                         left + functions_left, plan.method_bodies(functions), views.object_rows(functions))


def _view_shown(arguments):
    """A generated definition's arguments as a reader sees them: a keyword that is not sent unless given has no default."""
    return re.sub(r" = (?:Mojolearn\.)?_UNSET\b", "", arguments)


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS), its declarations read from the text the writers above give."""
    p, where = entry["plan"], "julia_template: %s" % entry["path"]

    def by_name(names_given):
        return ", ".join("%s = %s" % (keyword(n), keyword(n)) for n in names_given)

    if entry["kind"] == "object":
        name = identifier(p["name"], "function")
        spelled = "Mojolearn.%s.%s" % (p["kind"]["methods"][0]["function"]["julia_module"], name)
        if p.get("ready"):  # (a value of its module)
            made, declared = "model = %s" % spelled, spelled
        else:
            found = views.head(where, object_text(p), r"^%s\(" % re.escape(name))
            made = "model = %s(%s)" % (spelled, views.required_call(found["arguments"], "bare"))
            declared = "%s(%s)" % (spelled, _view_shown(found["arguments"]))
        methods = []
        for m in entry["class"]["kind"]["methods"]:  # (src/runtime.jl FittedObject: `s(x)`, `s.derivative(nu)`)
            wanted, every = views.own_arguments(m)
            called = "" if m["name"] == "__call__" else "." + m["name"]
            methods.append((m["name"], "model%s(%s)" % (called, ", ".join(wanted)), "model%s(%s)" % (called, ", ".join(every)),
                            views.object_answer_words(m, "a NamedTuple of its outputs: %s")))
        return views.object_view(entry, VIEW["import"], made, declared, methods)

    renamed = {q["name"]: keyword(q["name"]) for q in p["params"] if keyword(q["name"]) != q["name"]}
    if entry["kind"] == "function":
        name = p["julia_name"]
        found = views.head(where, function_text(p), r"^%s\(" % re.escape(name))
        spelled = ("Mojolearn.%s.%s" % (p["julia_module"], name) if p["julia_module"] else
                   "Mojolearn." + name if p["julia_unexported"] else name)
        return views.view(entry, VIEW["import"], renamed=renamed,
                          calls={"call": "%s(%s)" % (spelled, views.required_call(found["arguments"], "bare"))},
                          signatures={"call": "%s(%s)" % (spelled, _view_shown(found["arguments"]))},
                          returns={"call": views.function_answer_words(p, "a NamedTuple of its outputs: %s")})
    required = [q["name"] for q in p["params"] if q["required"]]
    if p["constructs"]:
        cls, ctor = p["named_ctor"]
        found = views.head(where, named_constructor(p), r"^(?:Base\.)?%s\(" % re.escape(ctor))
        return views.view(entry, VIEW["import"], "model = %s(%s%s)" % (ctor, cls, "; " + by_name(required) if required else ""),
                          signatures={"construct": "%s(%s)" % (ctor, _view_shown(found["arguments"]))}, renamed=renamed)
    jname = p["julia_name"]
    forms = views.heads(constructor(p), r"^\(::Type\{Estimator\{:%s\}\}\)\(" % re.escape(p["name"]))
    if not forms:
        raise views.NoDeclaration("%s: the template wrote no constructor" % where)
    # (the form that takes the data or the kept arrays by position, where there is one: Python's own)
    first = next((h for h in forms if not h["arguments"].startswith((";", "item_"))), forms[0])
    taken = [views.argument(a, "bare")["name"] for a in views.split(first["arguments"].partition(";")[0])]
    rest = by_name(n for n in required if keyword(n) not in taken)
    calls, signatures, returns = {}, {"construct": "%s(%s)" % (jname, _view_shown(first["arguments"]))}, {}
    for shown, m in views.shown_methods(p):
        if m.get("julia_hidden"):
            continue
        protocol = m.get("protocol")
        written = PROTOCOLS[protocol][0] if protocol else method_name(m)
        pattern = (r"^\(model::%s\)\(" % re.escape(jname) if protocol == "call" else
                   r"^(?:Base\.)?%s\(" % re.escape(written.replace("Base.", "", 1)))
        found = views.head("%s.%s" % (where, shown), method_def(p, m), pattern)
        order = [views.argument(a, "bare")["name"].partition("::")[0]
                 for a in views.split(found["arguments"].partition(";")[0])]
        if "args" in order:  # (`args...`: the positions the runtime reads, `rich_literal`)
            order = m["positional"] if m["label_sets"] else m["rich_positional_order"]
        given, named = views.call_arguments(m, [n for n in order if n != "model"])
        if protocol:
            form = VIEW_PROTOCOLS[protocol]
            items = [keyword(q["name"]) for q in m["params"]] or ["i"]
            calls[shown] = (form % tuple(items[:2]) if form.count("%s") == 2 else
                            form % (", ".join(given) if protocol == "call" else items[0]) if "%s" in form else form)
        else:
            calls[shown] = "%s(%s%s)" % (written, ", ".join(["model"] + given), "; " + by_name(named) if named else "")
        signatures[shown] = "%s(%s)" % (written, _view_shown(found["arguments"]))
        returns[shown] = views.answer_words(m, "the model", "a NamedTuple of its outputs: %s")
    return views.view(entry, VIEW["import"],
                      "model = %s(%s%s)" % (jname, ", ".join(taken), "; " + rest if rest else ""), calls, signatures,
                      returns, renamed)
