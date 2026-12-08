# SPDX-License-Identifier: Apache-2.0
"""THE JULIA TEMPLATE (tools/ops/gen_adapters.py --lang julia; lane A-JULIA, 2026-12-06).

Writes, from capi/mojolearn_api.json, capi/tests/conformance.json and capi/tests/function_conformance.json (the
function cases INLINE: handed over by gen_adapters.py as `render(..., function_conformance=)`; this template opens no
file):

    julia/Mojolearn.jl/src/constants_generated.jl    the manifest's ABI words and schema hash (the runtime reads them),
                                                     one submodule per public module holding its constants
    julia/Mojolearn.jl/src/estimators_generated.jl   one generic function per offered method name, one constructor per
                                                     offered estimator (`KMeans(; n_clusters = 3)`), its methods, the
                                                     little data the runtime reads (value forms, attribute ranks)
    julia/Mojolearn.jl/src/functions_generated.jl    the public functions, in their modules' submodules
    julia/Mojolearn.jl/test/conformance_generated.jl the conformance cases as Julia data (test/runtests.jl replays)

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
    already took from Base. A METHOD of such a name (a splitter's `split`) extends Base's function for the estimator's
    type instead (`Base.split(model::KFold, X)`: shadows nothing). A function or constant inside a public module's
    submodule shadows nothing outside it and keeps its name;
  - a name that collides with another generated or runtime name is refused the same way (rule zero: listed in the
    generated file's header with its reason, never silently dropped or renamed).

What is offered (lane A3-JULIA, ABI 10): every estimator and method of the manifest the Julia runtime has a form for
(`julia_offered`: offer.py's estimator rules, then this runtime's method rules `julia_method_reason`, read from the
manifest; each method or estimator left out is listed with its reason). The runtime serves methods without X, a y for
TRANSFORM (a label transformer's, a splitter's), outputs kept in a RESULT (read by name: get_feature_names_out's names,
a splitter's folds), X of rank 3, a sparse X (SparseArrays, optional), partial_fit's `classes`, handle-valued attributes
(a model you own) and attributes shaped by a setting; a method marked "protocol" (Python's __len__ / __iter__ /
__getitem__) extends Base.length / Base.iterate / Base.getindex for the estimator's type.
"""
import json

from adapter_templates import offer

LANG = "julia"
PKG = "julia/Mojolearn.jl"
HEAD = "# GENERATED by tools/ops/gen_adapters.py --lang julia from capi/mojolearn_api.json; do not edit."
REGEN = ("# Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_function_schema.py && "
         "python3 tools/ops/gen_adapters.py --lang julia.")

# Julia's reserved words: a parameter of such a name is written var"name"; any other name of it is refused.
JULIA_KEYWORDS = {
    "baremodule", "begin", "break", "catch", "const", "continue", "do", "else", "elseif", "end", "export", "false",
    "finally", "for", "function", "global", "if", "import", "let", "local", "macro", "module", "quote", "return",
    "struct", "true", "try", "using", "while", "abstract", "mutable", "primitive", "type", "where", "in", "isa",
    "outer", "public"}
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
    # lane adapt2: a list of tuples' texts, digest's record value
    "tuple_texts", "DigestRecord",
    "fitted_digest", "mojolearn_column", "set_params!", "get_params", "save_state", "restore_state", "SavedState",
    "SCHEMA_HASH", "Libdl",
    # pass 3 wave 1 (W1C-GEN reserved them; lane A3-JULIA's runtime defines them, src/runtime.jl): the functions the
    # ABI 10 entries give. attribute_shape and result stay reserved: attribute(model, name) serves both forms
    "training_digest", "numeric_mode_used", "vendor_used", "save_model", "load_model", "clone_model",
    "attribute_shape", "result", "model_format", "mojolearn_version"}
# The fields of the runtime's `Estimator` (src/runtime.jl): an attribute of the same name cannot be a property
# (`model.name`); it stays readable as attribute(model, :name).
MODEL_FIELDS = ("handle", "family", "mask", "session", "params", "label_dtype", "y_matrix", "fitted", "text_classes",
                "state_lock", "grid", "lent", "held")
#: the Julia protocol of a method the manifest marks "protocol" (Python's __len__ / __iter__ / __getitem__ / __call__):
#: Base's function, extended for the estimator's type (not a package-level name: it shadows nothing), and the runtime
#: body; "call" makes the model a functor (`model(X; kwargs...)`, Julia's form of Python's model(X))
PROTOCOLS = {"len": ("Base.length", "_protocol_length"), "iter": ("Base.iterate", "_protocol_iterate"),
             "getitem": ("Base.getindex", "_protocol_getindex"), "call": ("(model)", "_apply")}
#: the Base functions the runtime extends for every model (src/runtime.jl: close, show, getproperty, propertynames,
#: broadcastable, deepcopy_internal) and those a protocol method generates (PROTOCOLS, firstindex / lastindex): a Python
#: method of one of these names is not offered (it would replace the runtime's method for its type)
RUNTIME_BASE_METHODS = {"close", "show", "getproperty", "propertynames", "broadcastable", "deepcopy", "showerror"}
PROTOCOL_BASE_METHODS = {"length", "iterate", "getindex", "firstindex", "lastindex"}
#: the inputs the Julia runtime passes: X (a matrix, a rank-3 array, a sparse matrix where the method takes one, or none
#: where it is optional), y, sample_weight, and (lane W2-GEN, offer.KEYWORD_INPUTS) exog, lengths and classes as
#: array-valued keywords of the call (ARRAY / INTEGERS / TEXTS under the input's name)
JULIA_INPUTS = {"X", "y", "sample_weight"} | offer.KEYWORD_INPUTS
#: the value forms of the keyword inputs (src/runtime.jl `_pack!`)
KEYWORD_INPUT_TYPES = {"exog": "array", "lengths": "integers|array", "classes": "integers|array"}
#: the generated rank of an attribute that is always Python's None (src/runtime.jl _ATTR_NONE)
RANK_NONE = -4
#: the operations a call passes a y to (capi/mojolearn_core.h: SCORE's y; ABI 10 TRANSFORM's y, a label transformer's or a
#: splitter's)
Y_CALL_OPS = ("SCORE", "TRANSFORM")
#: the generated rank of a handle-valued attribute (src/runtime.jl _ATTR_STATE) and of one whose rank a setting decides
#: (_ATTR_SHAPE_BY_STATE, the core's attribute_info answer)
RANK_STATE = -3
RANK_BY_STATE = -2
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
GENERIC_DOC = ("model, X; kwargs...",
               "The fitted model's `%s` (the Python method of that name): the core runs it and returns its output.")
NUMBERS = {"inf": "Inf", "-inf": "-Inf", "nan": "NaN"}
SPECIAL_VALUES = ("array", "tuple", "list", "dict")


class Refused(Exception):
    """A name or value the template cannot express (listed as not offered with its reason, never dropped
    silently)."""


# ---- names


def method_name(m):
    """The Julia generic of a method: its PUBLIC name (offer.public_name: MCMC's fit is Python's `run`, so `run!`), `!`
    when it changes the model (julia_offered refuses one that is a Base name)."""
    name = offer.public_name(m)
    return name + "!" if m.get("op") in ("FIT", "PARTIAL_FIT") else name


def call_form(m):
    """offer.call_form, or the manifest's own output form for a method the rule cannot read (never a raise)."""
    try:
        return offer.call_form(m)
    except (KeyError, TypeError, AttributeError):
        return (m.get("output") or {}).get("form")


def julia_call(m):
    """The slot's call form (src/runtime.jl `_Method.call`): ":names" (op NAMES), ":result" (offer.call_form "result":
    several, data-sized, X-less or keyword-sized outputs from a RESULT), ":core" (the core's method answer). A FIT
    method keeps the fit path unless it gives several or data-sized outputs (a label transformer's fit_transform! without
    X stays sized by y's rows)."""
    form = call_form(m)
    if form == "names":
        return ":names"
    if form != "result":
        return ":core"
    if m.get("op") in ("FIT", "PARTIAL_FIT"):
        outs = m.get("outputs") or []
        several = len(outs) > 1 or any(o.get("kind") == "data" for o in outs)
        return ":result" if several or (m.get("output") or {}).get("form") == "result" else ":core"
    return ":result"


def keyword(name):
    return 'var"%s"' % name if name in JULIA_KEYWORDS else name


def pascal(name):
    """The parts of a name split at "_" and ".", each with its first letter upper-cased, joined (models.config ->
    ModelsConfig)."""
    return "".join(p[:1].upper() + p[1:] for p in name.replace(".", "_").split("_") if p)


#: the names every submodule binds besides its functions and constants: its own name (a Julia module binds itself),
#: `eval` and `include` (every non-bare module's), and `Mojolearn` (its `import ..Mojolearn`); a function or constant
#: of one of these names is refused in words
SUBMODULE_NAMES = {"eval", "include", "Mojolearn"}


def package_names(manifest):
    """Every name the package itself defines or takes besides the submodules: the runtime's, Base's (JULIA_BASE_NAMES),
    the reserved words, every estimator of the manifest (offered or not: a submodule name never depends on what this
    runtime serves), every offered method generic, and every top-level function and constant."""
    names = set(RUNTIME_NAMES) | JULIA_BASE_NAMES | JULIA_KEYWORDS
    names |= {e["name"] for e in manifest.get("estimators", [])}
    names |= set(generic_names(julia_offered(manifest)[0]))
    names |= {f["name"] for f in manifest.get("functions", []) if not f.get("module")}
    names |= {c["name"] for c in manifest.get("constants", []) if not c.get("module")}
    return names


def module_names(manifest):
    """THE SUBMODULE RULE (lane ADAPTER-FIX, 2026-12-06): {Python module: its Julia submodule, or a Refused}. A
    submodule is named in Julia's form for a module, CamelCase: pascal(module) (fft -> Fft, model_selection ->
    ModelSelection, models.config -> ModelsConfig). A function, a method generic and a constant keep Python's snake_case
    names, so a submodule never meets one: not a package-level method generic (the precompile error "cannot define
    function covariance; it already has a value": the submodule `covariance` and VariogramModel's method `covariance`),
    and not a function of its own (a Julia module binds its own name: fft.fft and resample.resample could not be
    defined in submodules `fft` and `resample`). A submodule name that still meets a package name (an estimator class,
    a Base or runtime name: package_names) takes the suffix "Module"; one that meets even then, or another
    submodule's, is refused in words (rule zero)."""
    taken = package_names(manifest)
    found, used = {}, {}
    modules = [x["module"] for x in manifest.get("functions", []) + manifest.get("constants", []) if x.get("module")]
    for module in modules:
        if module in found:
            continue
        jname = pascal(module)
        if jname in taken:
            jname += "Module"
        if not jname[:1].isalpha() or not jname.replace("_", "").isalnum():
            found[module] = Refused("module %s gives %r, which is not a Julia identifier" % (module, jname))
        elif jname in taken or jname in used:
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


def identifier(name, what):
    """A generated name that is not a keyword parameter: refused in words when it is a Julia reserved word."""
    if name in JULIA_KEYWORDS:
        raise Refused("%s %s is a Julia reserved word" % (what, name))
    return name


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
    if p.get("required"):
        return "required"
    if "default_number" in p:
        return "default `%s`" % NUMBERS[str(p["default_number"])]
    if p.get("default") is None:
        return "default `nothing`"
    try:
        return "default `%s`" % jl_value(p["default"])
    except Refused:
        # (a default with no Julia literal: documented as the core's; a template never raises on a manifest)
        return "default: the core's"


def doc_line(text):
    return text.replace("\n", " ")


# ---- what Julia offers


def output_shape(shape):
    """The column rule of a rows output (src/runtime.jl `_out_cols`): :one ("[n]"), :d ("[n,d]": X's columns),
    :t ("[n,t]": y's columns), :k (any other second axis: the core sizes it), None (more than two axes)."""
    if not shape:
        return ":none"
    dims = shape.strip("[]").split(",")
    if len(dims) == 1:
        return ":one"
    if len(dims) > 2:
        return None
    return {"d": ":d", "t": ":t"}.get(dims[1], ":k")


def positional_args(m):
    """The method's positional arguments after the model by the manifest's `positional` order (the name rule): its
    leading "X" and "y" in Python's order ("X", "X" then "y", "y" alone for a label transformer's or a forecaster's
    method without X, none for a method of keywords only); the rest of the order (sample_weight, partial_fit's classes)
    are keywords. Refused (rule zero) when the manifest gives no order or an order this rule cannot express."""
    order = m.get("positional")
    if order is None:
        raise Refused("the manifest gives no positional order (regenerate it: tools/ops/gen_member_schema.py)")
    head = []
    for name in order:
        if name in ("X", "y") and name not in head and (name == "y" or not head):
            head.append(name)
        else:
            break
    names = {i["name"] for i in m["inputs"]}
    for name in order[len(head):]:
        if name in ("X", "y") or name not in names:
            raise Refused("its positional order %s puts %s where the Julia rule has a keyword" % (order, name))
    return head


def julia_method_reason(m):
    """Why the Julia runtime has no form for a method of the manifest, or None (offered). Read from the manifest alone
    (offer.py's shared rules less what this runtime now serves: methods without X, several outputs read from a RESULT,
    a y for TRANSFORM, partial_fit's classes, X of rank 3)."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    if is_rich(m):
        # lane wire-gen (ABI 13): src/runtime.jl `_call_rich`; an array the core writes in place must be float32
        # ROW-major (MOJOLEARN_ARRAY_INOUT), which a Julia array is not (column-major: a copy would not be written back)
        inout = [a["name"] for a in m.get("arrays") or [] if a.get("role") == "inout"]
        if inout:
            return "writes %s in place as row-major float32: a Julia array is column-major" % ", ".join(inout)
        return None
    form = (m.get("output") or {}).get("form")
    outputs = m.get("outputs") or []
    if form != "result" and len(outputs) > 1 and julia_call(m) != ":result":
        # (lane W2-GEN: several outputs of a call come back in a RESULT, read by name: `julia_call`; a fit of several
        # outputs too)
        return ("gives %s into the caller's buffers: the C library sizes a method's first output only "
                "(mojolearn_member_outputs; no entry answers a second output's extents)" % ", ".join(
                    o["name"] for o in outputs))
    if any(i.get("scalar") for i in m["inputs"]):
        return "takes a scalar argument (%s): its C encoding is open (spec C23, Q4)" % ", ".join(
            i["name"] for i in m["inputs"] if i.get("scalar"))
    other = [i["name"] for i in m["inputs"] if i["name"] not in JULIA_INPUTS]
    if other:
        return ("takes %s: no argument of the C library carries it (the header names its input bit, no entry takes "
                "the array)" % ", ".join(other))
    try:
        positional_args(m)
    except Refused as why:
        return str(why)
    y = next((i for i in m["inputs"] if i["name"] == "y"), None)
    if y is not None and y.get("class_codes") and not y.get("labels"):
        # the core takes a classifier's NUMERIC labels and encodes them (MOJOLEARN_CLASSES_LABELS); class codes would
        # be the adapter's encoding (a sort of the distinct labels: computation), which no adapter does
        return "its y is class codes the core does not take as labels here: encoding labels is the core's"
    if (m["op"] not in ("FIT", "PARTIAL_FIT") + Y_CALL_OPS and y is not None and not y.get("optional")):
        return "takes y outside fit, score and transform: the C library reads a call's y for SCORE and TRANSFORM only"
    if form == "self" and m["op"] not in ("FIT", "PARTIAL_FIT"):
        return "returns the model from an operation that is not a fit: the runtime has no such call"
    if form == "scalar" and m["op"] != "SCORE" and julia_call(m) == ":core":
        return "one number from an operation that is not SCORE: mojolearn_member_call answers a value for SCORE only"
    if form == "rows" and julia_call(m) == ":core":
        if output_shape(m["output"]["shape"]) is None:
            return "an output of shape %s: the runtime writes a vector or a matrix" % m["output"]["shape"]
        if m["output"]["dtype"] not in ("F32", "F64", "I32", "I64", "labels", None):
            return "an output of dtype %s has no Julia array form here" % m["output"]["dtype"]
    if form not in ("self", "rows", "scalar", "result"):
        return "an output of form %s has no Julia form" % form
    # a training output (fit_transform, fit_predict) of any width is offered: the core sizes it before the fit (the
    # two-call protocol with MOJOLEARN_SIZE_FIT_OUTPUT) or refuses in its words; the template guesses no width
    return None


#: lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G2): the C55 output kinds a rich call receives
RICH_KINDS = ("tensor", "tensors", "state", "int", "self", "none")


def is_rich(m):
    """A method Julia calls through the rich form (src/runtime.jl `_call_rich`): a typed core admission (C59), an array
    block (C54), an output of a C55 kind, or an input taken as given bytes / ids ("x_dtype", "ragged")."""
    outs = m.get("outputs") or []
    return bool(m.get("call") == "admit" or m.get("arrays") or m.get("x_dtype") or m.get("ragged")
                or any(o.get("kind") in RICH_KINDS for o in outs))


def no_fit_offered(e):
    """lane wire-gen: a class offered without a fit: "predict_only" (made from a saved model's fields), a named
    constructor (C56), a family of typed admissions with no fit (an ops Session, a block, a tokenizer)."""
    if e.get("predict_only") or e.get("constructs"):
        return True
    methods = e.get("methods") or []
    return not any(m["name"] == "fit" for m in methods) and any(is_rich(m) for m in methods)


def rich_literal(m):
    """The slot's `_Rich` (src/runtime.jl): Python's positions, the array block, the outputs, the input forms."""
    arrays = [a["name"] for a in m.get("arrays") or [] if not a.get("variadic")]
    listed = set(m.get("python_positional") or ())
    held = [a["name"] for a in m.get("arrays") or [] if offer.held_array(a)]
    if m.get("call") == "admit":
        # (lane adapt2: Python's order, block_signature's: the declared arrays that are not held, a variadic one only
        # when Python takes it as ONE positional list (python_positional: step(grads)), then the values not keyword-only)
        positional = [a["name"] for a in m.get("arrays") or [] if not offer.held_array(a)
                      and (not a.get("variadic") or a["name"] in listed)]
        order = positional + [q["name"] for q in m.get("params") or [] if not q.get("keyword_only")]
    else:
        unused = set(offer.unused_names(m))
        order = [n for n in (m.get("positional") or []) if n not in unused] + [
            a for a in arrays if a not in (m.get("positional") or [])]
    arr = ["(%s, %s, %s, %s)" % (jl_string(a["name"]), jl_strings(a.get("dtypes") or ["F32"]),
                                 "true" if a.get("optional") else "false", "true" if a.get("variadic") else "false")
           for a in m.get("arrays") or []]
    listed = m.get("outputs") or []
    if not listed:
        form = (m.get("output") or {}).get("form")
        listed = [{"name": m["name"], "kind": {"self": "self", "scalar": "scalar"}.get(form, "array")}]
    outs = ["(%s, :%s, %s, %s, %s)" % (jl_string(o["name"]), o.get("kind", "array"),
                                       jl_string(o.get("kind_name") or o.get("estimator") or ""),
                                       jl_string(o.get("text") or ""), "true" if o.get("when") else "false")
            for o in listed]
    aliases = {}
    for inp, py in (m.get("input_names") or {}).items():
        for n in ([py] if isinstance(py, str) else py if len(py) == 1 else []):
            aliases[n] = inp
    return "_Rich(%s, Tuple{String,Vector{String},Bool,Bool}[%s], %s, Tuple{String,Symbol,String,String,Bool}[%s], :%s, " \
           "%s, Dict{String,String}(%s)%s)" % (
               jl_strings(order), ", ".join(arr), "true" if m.get("arrays_named") else "false", ", ".join(outs),
               m.get("x_dtype") or "core", "true" if m.get("ragged") else "false",
               ", ".join("%s => %s" % (jl_string(k), jl_string(v)) for k, v in aliases.items()),
               (", " + jl_strings(held)) if held else "")


def julia_estimator_reason(e):
    """Why the estimator is not offered in Julia, or None: offer.py's estimator rules (c_pending, an alias, no route),
    a specification / splitter offered without a fit, any other estimator only with a fit Julia offers."""
    if e.get("c_pending"):
        return "C path: %s" % e["c_pending"]
    # (lane parity29: a PUBLIC alias is judged as its target is, offer.estimator_reason)
    if (e.get("alias_of") and not e.get("public_alias")) or not e.get("routed", True):
        return offer.estimator_reason(e)
    if e.get("role") in ("spec", "splitter") or no_fit_offered(e):
        return None
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    if fit is None:
        return "no fit method"
    why = julia_method_reason(fit)
    return "fit %s" % why if why else None


def julia_offered(manifest):
    """The estimators Julia offers (julia_estimator_reason, julia_method_reason: this runtime's forms, read from the
    manifest), the name rule applied: (estimators, left). Each offered estimator carries `offered_methods` and
    `offered_attributes`."""
    estimators, left = [], []
    for e in manifest["estimators"]:
        reason = julia_estimator_reason(e)
        if reason:
            left.append((e["name"], None, reason))
            continue
        estimators.append(dict(e, offered_methods=list(e["methods"])))
    out = []
    seen = {}
    top_constants = {c["name"] for c in manifest.get("constants", []) if not c.get("module")}
    for e in estimators:
        jname = e["name"]
        named = offer.constructor_of(e)
        if named:
            # lane wire-gen (C56): a named constructor ("BpeTokenizer.from_ranks_file") is no type of its own: the
            # generic `from_ranks_file(::Type{BpeTokenizer}; ...)` (`named_constructor`)
            try:
                identifier(named[1], "constructor")
                base_refusal(named[1], "the constructor")
            except Refused as why:
                left.append((e["name"], None, "Julia: %s" % why))
                continue
            out.append(dict(e, julia_name=None, named_ctor=named, offered_methods=[], offered_attributes=[]))
            continue
        try:
            identifier(jname, "estimator")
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
                left.append((e["name"], m["name"], "Julia: the name %s is the runtime's" % name))
                continue
            if name in JULIA_KEYWORDS:
                left.append((e["name"], m["name"], "Julia: the method %s is a reserved word" % name))
                continue
            if name in top_constants:
                # lane ADAPTER-FIX: a package-level constant of the name holds a value; its generic could not be defined
                left.append((e["name"], m["name"], "Julia: the name %s is a top-level constant's" % name))
                continue
            if name in JULIA_BASE_NAMES:
                # a method named as a Base function (a splitter's `split`) EXTENDS Base's function for the estimator's
                # type (`Base.split(model::KFold, X)`): a method of our own type shadows nothing, and `split(model, X)`
                # reads as Julia's own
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
            if m["name"] == "fit" and e.get("construct_input") == "data":
                # lane W2-GEN (feature 16): the constructor takes the data and fits (WaveletPacket(data; ...)): the fit
                # keeps its slot for the constructor and has no fit! of its own
                m = dict(m, julia_hidden=True)
            if offer.hidden(m):
                # lane adapt2 (nn2b2 W2, offer.hidden): the adapter's own call (bind_params through `_bind_held`, an
                # io document behind attributes): its slot only, no generic
                m = dict(m, julia_hidden=True)
            keep.append(m)
            if m["name"] == "fit":
                fit = m
        if fit is None and e.get("role") not in ("spec", "splitter") and not no_fit_offered(e):
            # (a SPEC / splitter value has no fit: its constructor is offered, to be passed to another estimator)
            left.append((e["name"], None, "Julia: its fit method is not offered"))
            continue
        attrs = []
        for a in e["attributes"]:
            if a.get("c_pending"):
                left.append((e["name"], a["name"], "C path: %s" % a["c_pending"]))
            elif a.get("result"):
                # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name)
                left.append((e["name"], a["name"], "a RESULT attribute (mojolearn_estimator_result): no Julia "
                                                   "reader of its fields here yet"))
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


def julia_functions(manifest):
    """(offered functions, left): a c_pending function is not offered; the name rule applied per module."""
    out, left = [], []
    names = {}
    modules = module_names(manifest)
    for f in manifest.get("functions", []):
        if f.get("c_pending"):
            left.append((f["path"], None, "C path: %s" % f["c_pending"]))
            continue
        jname = f["name"]
        try:
            module = module_name(f["module"], modules) if f["module"] else ""
            identifier(jname, "function")
            if not f["module"]:
                base_refusal(jname, "the top-level function")
            if not f["module"] and jname in RUNTIME_NAMES:
                raise Refused("the name %s is the runtime's" % jname)
            if not f["module"] and jname in {m for m in modules.values() if isinstance(m, str)}:
                raise Refused("the name %s is a submodule's" % jname)
            if not f["module"] and jname in {e["name"] for e in manifest.get("estimators", [])}:
                # (a top-level function and an estimator class of one name: `const X = Estimator{:X}` and a function
                # X cannot both be defined)
                raise Refused("the name %s is an estimator's" % jname)
            if f["module"] and (jname == module or jname in SUBMODULE_NAMES):
                raise Refused("the name %s is one every submodule binds (its own name, eval, include, Mojolearn)"
                              % jname)
            # the wrapper's own names: its `kwargs...` and the `Mojolearn.` its body calls through
            given = [s["name"] for s in f["signature"]]
            for word in ("kwargs", "Mojolearn"):
                if word in given:
                    raise Refused("an argument named %s: the wrapper's body uses that name" % word)
            if (module, jname) in names:
                raise Refused("the name %s is also %s's" % (jname, names[(module, jname)]))
        except Refused as why:
            left.append((f["path"], None, "Julia: %s" % why))
            continue
        names[(module, jname)] = f["path"]
        for a in f.get("arrays") or []:
            if a.get("part_of"):
                left.append((f["path"], a["name"], "LEFT: a C-only part of %s: Julia passes %s whole and the core "
                             "reads no separate %s from Julia" % (a["part_of"], a["part_of"], a["name"])))
            # (BF16: an array of a BFloat16 eltype, Core.BFloat16 or BFloat16s.BFloat16, is passed as it is:
            # src/runtime.jl `_is_bf16`; a BF16 output is read converted to Float64, Base having no bfloat16 arithmetic)
        out.append(dict(f, julia_module=module, julia_name=jname))
    return out, left


def julia_constants(manifest, functions):
    out, left = [], []
    taken = {(f["julia_module"], f["julia_name"]) for f in functions}
    modules = module_names(manifest)
    for c in manifest.get("constants", []):
        jname = c["name"]
        try:
            module = module_name(c["module"], modules) if c["module"] else ""
            identifier(jname, "constant")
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
            if c.get("form") == "pairs":
                text = "[%s]" % ", ".join("(%s)" % ", ".join(jl_value(x) for x in pair) for pair in value)
            else:
                text = jl_value(value)
        except Refused as why:
            left.append(("%s.%s" % (c["module"], c["name"]) if c["module"] else c["name"], None, "Julia: %s" % why))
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


def constants_jl(manifest):
    functions, _ = julia_functions(manifest)
    constants, left = julia_constants(manifest, functions)
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD,
           "# The words of the core's C API the runtime reads (capi/mojolearn_core.h MOJOLEARN_VALUE_* / _INPUT_* /",
           "# _OUTPUT_* / _ROLE_*, as the manifest carries them), the schema hash, and the public constants, one",
           "# submodule per public module. " + REGEN.lstrip("# "), "#"]
    out += offer.header_lines(left, "#")
    out += ["",
            "\"\"\"The hash of the estimator schema this package was generated from: the loaded library must have been "
            "built from the same (checked when the package loads).\"\"\"",
            "const SCHEMA_HASH = %d" % manifest["schema_hash"],
            "const _ABI_VERSION = %d" % manifest["abi_version"],
            "const _VALUE = %s" % named_words(manifest["value_kinds"]),
            "const _INPUT = %s" % named_words(manifest["inputs"]),
            "const _OUTPUT = %s" % named_words(manifest["outputs"]),
            "const _ROLE = %s" % named_words(manifest["roles"]),
            "const _LIST_WORDS = %s" % named_words(manifest["estimator_list_words"]),
            "# ABI 11 (decision (q)): the LENT flag or-ed into an ARRAY / INTEGERS value's kind at construction and",
            "# set_params! (0: a manifest without it), and the Mojolearn version the package was generated for",
            "const _VALUE_LENT = Int64(%d)" % int((manifest.get("value_flags") or {}).get("lent", 0)),
            "const _PACKAGE_VERSION = %s" % jl_string(str(manifest.get("package_version", ""))),
            ""]
    for c in constants:
        if not c["julia_module"]:
            out += ['"""%s"""' % doc_text(doc_line(c["doc"])), "const %s = %s" % (c["julia_name"], c["julia_value"]),
                    "export %s" % c["julia_name"], ""]
    python_module = {x["julia_module"]: x["module"] for x in functions + constants if x["julia_module"]}
    for mod in modules_of(functions, constants):
        out += ['"""The public module `%s` of the Mojolearn core (Python\'s `mojolearn.%s`): its functions and '
                'constants."""' % (mod, python_module[mod]),
                "module %s" % mod, "import ..Mojolearn", ""]
        for c in constants:
            if c["julia_module"] == mod:
                out += ['"""%s"""' % doc_text(doc_line(c["doc"])),
                        "const %s = %s" % (c["julia_name"], c["julia_value"]), ""]
        out += ["end # module %s" % mod, "export %s" % mod, ""]
    return "\n".join(out).rstrip("\n") + "\n"


# ---- the estimators (src/estimators_generated.jl)


def special_types(params):
    """The value types the runtime needs to read a Julia value (src/runtime.jl `_pack!`): those of the parameters
    whose value may be an array, a tuple / list of numbers or a dict."""
    found = []
    for p in params:
        parts = p.get("value", "").split("|")
        if any(s in parts for s in SPECIAL_VALUES):
            found.append((p["name"], p["value"]))
    return found


def types_literal(pairs):
    if not pairs:
        return "_NO_TYPES"
    return "Dict{String,String}(%s)" % ", ".join("%s => %s" % (jl_string(k), jl_string(v)) for k, v in pairs)


def slot_name(e, m):
    return "_M_%s_%s" % (e["name"], m["name"])


def column_doc(e, p):
    if p["name"] == "device":
        return " Kernels exist for: %s; the package runs on the column of the library it loaded (mojolearn_column())." % (
            ", ".join(e["devices"]))
    if p["name"] == "numeric_mode":
        return " Kernels exist for: %s; the loaded library runs one of them (mojolearn_column())." % (
            ", ".join(e["modes"]))
    return ""


def estimator_doc(e):
    jname = e["julia_name"]
    shown = []
    for p in e["params"]:
        shown.append(keyword(p["name"]))
    lines = ["    %s(%s; %s)" % (jname, "data" if e.get("construct_input") == "data" else "", ", ".join(shown)), "",
             doc_line(e["doc"]), "",
             "A keyword you do not pass keeps the default shown below; `nothing` is Python's None.", ""]
    if e.get("construct_input") == "data":
        lines += ["The model is made from `data` (a matrix, or a Vector for one signal) at construction: there is no "
                  "`fit!` to call.", ""]
    if e["params"]:
        lines.append("# Keywords")
        for p in e["params"]:
            choices = " One of: %s." % ", ".join(json.dumps(c) for c in p["choices"]) if p.get("choices") else ""
            lines.append("- `%s` (%s): %s%s%s" % (p["name"], default_doc(p), doc_line(p["doc"]), choices,
                                                   column_doc(e, p)))
        lines.append("")
    lines.append("# Methods")
    lines.append(", ".join("`%s`" % (PROTOCOLS[m["protocol"]][0] if m.get("protocol") else
                                     ("Base." if m.get("julia_base") else "") + method_name(m))
                           for m in e["offered_methods"] if not m.get("julia_hidden")))
    if e["offered_attributes"]:
        lines += ["", "# Fitted attributes (`model.name`, or `attribute(model, :name)`)"]
        for a in e["offered_attributes"]:
            lines.append("- `%s` (%s): %s" % (a["name"], a["shape"], doc_line(a["doc"])))
    return '"""\n%s\n"""' % doc_text("\n".join(lines))


ATTR_DTYPES = {"F32": 0, "F64": 1, "I32": 2, "I64": 3}


def attribute_entry(a):
    """(rank, dtype code wanted or -1): rank -1 for a list attribute, RANK_STATE for a handle-valued one (a fitted
    model: mojolearn_estimator_result), RANK_BY_STATE for one whose rank a setting decides (asked of the state:
    mojolearn_estimator_attribute_shape), else its rank (3: read through the state's shape too); the dtype the attribute
    is presented in (its "as", e.g. an iteration count stored as float64 and read as an Int64), else -1 (as stored)."""
    if a.get("none"):
        rank = RANK_NONE        # lane W2-GEN (feature 11): always Python's None, no C read
    elif a.get("state"):
        rank = RANK_STATE
    elif a.get("shape_by_state"):
        rank = RANK_BY_STATE
    else:
        rank = -1 if a.get("list") else int(a.get("rank", 2))
    want = ATTR_DTYPES.get(a.get("as", ""), -1)
    return rank, want


def constructor(e):
    jname = e["julia_name"]
    T = "Estimator{:%s}" % e["name"]
    kws = [keyword(p["name"]) if p.get("required") else "%s = _UNSET" % keyword(p["name"]) for p in e["params"]]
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
        # lane W2-GEN (feature 16): Python's WaveletPacket(data, ...) decomposes at construction; the C form takes the
        # data as fit's X (a Vector is one signal: X of one row), so this constructor makes the model and fits it
        out.append("(::Type{%s})(data; %s) = _fit!(_construct(%s, %s, kwargs), %s, "
                   "data isa AbstractVector ? reshape(data, 1, :) : data, nothing, nothing, NamedTuple())"
                   % (T, sig, T, given, slot_name(e, fit)))
    # lane W2-GEN: positions (feature 4), "compose" attributes, model files (feature 5)
    pos = [a["name"] for a in e["offered_attributes"] if a.get("positions")]
    if pos:
        out.append("_positions(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in pos)))
    pp = [p["name"] for p in e["params"] if p.get("positions")]
    if pp:
        out.append("_position_params(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in pp)))
    composes = [(a["name"], a["compose"]) for a in e["offered_attributes"] if isinstance(a.get("compose"), dict)]
    if composes:
        out.append("const _C_%s = Dict{String,Tuple{Vector{Pair{Symbol,String}},Vector{Pair{Symbol,String}}}}(%s)" % (
            e["name"], ", ".join("%s => (Pair{Symbol,String}[%s], Pair{Symbol,String}[%s])" % (
                jl_string(n), ", ".join("Symbol(%s) => %s" % (jl_string(k), jl_string(v))
                                        for k, v in (c.get("fields") or {}).items()),
                ", ".join("Symbol(%s) => %s" % (jl_string(k), jl_string(v)) for k, v in (c.get("params") or {}).items()))
                for n, c in composes)))
        out.append("_composes(::Type{%s}) = _C_%s" % (T, e["name"]))
    if e.get("model_file") is False:
        out.append("_model_file(::Type{%s}) = false" % T)
    # lane wire-gen (G2): the attributes that are the model itself, hold a text, or are lists of byte strings
    selves = [a["name"] for a in e["offered_attributes"] if a.get("self")]
    if selves:
        out.append("_selves(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in selves)))
    texts = [(a["name"], a["text"]) for a in e["offered_attributes"] if a.get("text")]
    if texts:
        out.append("_texts(::Type{%s}) = Dict{String,String}(%s)" % (T, ", ".join(
            "%s => %s" % (jl_string(n), jl_string(t)) for n, t in texts)))
    raggeds = [a["name"] for a in e["offered_attributes"] if a.get("ragged_lengths")]
    if raggeds:
        out.append("_raggeds(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in raggeds)))
    rc = e.get("result_class")
    if isinstance(rc, dict) and rc.get("name") and rc["name"].isidentifier() and rc["name"] != jname:
        # (G0: Python's results class whose instance is this fitted estimator: GEEResults, the same type)
        out.append("const %s = %s" % (rc["name"], T))
        out.append("export %s" % rc["name"])
    arrays_param = next((p for p in e["params"] if p.get("reading") == "named_arrays"), None)
    with_m = next((m for m in e["offered_methods"] if m["name"] == e.get("construct_with")), None)
    if arrays_param is not None and with_m is not None:
        # lane wire-gen (ABI 13, "construct_with"): the state from the other values, then the method's array block
        others = [p for p in e["params"] if p is not arrays_param]
        okws = [keyword(p["name"]) if p.get("required") else "%s = _UNSET" % keyword(p["name"]) for p in others]
        ogiven = "(%s%s)" % (", ".join("%s = %s" % (keyword(p["name"]), keyword(p["name"])) for p in others),
                             "," if len(others) == 1 else "") if others else "NamedTuple()"
        out[out.index("(::Type{%s})(; %s) = _construct(%s, %s, kwargs)" % (T, sig, T, given))] = (
            "(::Type{%s})(; %s) = _construct_with(_construct(%s, %s, kwargs), %s, %s)" % (
                T, ", ".join([keyword(arrays_param["name"])] + okws + ["kwargs..."]), T, ogiven,
                slot_name(e, with_m), keyword(arrays_param["name"])))
    held = offer.held_arrays(e)
    if held:
        # lane adapt2 (nn2b2 W1, offer.held_arrays): the kept arrays are not a value of the construction: the model
        # keeps them and hands them once to the hidden delivering method (`_bind_held`)
        hp, hm = held[0]
        others = [p for p in e["params"] if p is not hp]
        okws = [keyword(p["name"]) if p.get("required") else "%s = _UNSET" % keyword(p["name"]) for p in others]
        ogiven = "(%s%s)" % (", ".join("%s = %s" % (keyword(p["name"]), keyword(p["name"])) for p in others),
                             "," if len(others) == 1 else "") if others else "NamedTuple()"
        npos = (len([q for q in hm.get("params") or [] if not q.get("keyword_only")])
                + len([a for a in hm.get("arrays") or [] if not a.get("variadic")]))
        out[out.index("(::Type{%s})(; %s) = _construct(%s, %s, kwargs)" % (T, sig, T, given))] = (
            "(::Type{%s})(; %s) = _bind_held(_construct(%s, %s, kwargs), %s, %s, %d)" % (
                T, ", ".join([keyword(hp["name"])] + okws + ["kwargs..."]), T, ogiven, slot_name(e, hm),
                keyword(hp["name"]), npos))
        # (Python's SGD(params, lr=...) takes the arrays first: the positional form too)
        out.append("(::Type{%s})(%s; %s) = %s(; %s = %s, kwargs...)" % (
            T, keyword(hp["name"]), ", ".join(okws + ["kwargs..."]), jname, keyword(hp["name"]),
            ", ".join([keyword(hp["name"])] + ["%s = %s" % (keyword(p["name"]), keyword(p["name"])) for p in others])))
    for p, dm in offer.dict_delivered(e):
        # lane adapt2 (lm2b GEN 3): the value's dict form (a Dict / NamedTuple of arrays) is None at the construction
        # and handed to the delivering method's named array block after it (`_deliver_named`)
        k = keyword(p["name"])
        dgiven = "(%s%s)" % (", ".join("%s = %s" % (keyword(q["name"]), (
            "(%s isa AbstractDict || %s isa NamedTuple) ? nothing : %s" % (k, k, k)) if q is p else keyword(q["name"]))
                                         for q in e["params"]), "," if len(e["params"]) == 1 else "")
        line = "(::Type{%s})(; %s) = _construct(%s, %s, kwargs)" % (T, sig, T, given)
        if line in out:
            out[out.index(line)] = "(::Type{%s})(; %s) = _deliver_named(_construct(%s, %s, kwargs), %s, %s)" % (
                T, sig, T, dgiven, slot_name(e, dm), k)
    lent = offer.lent_params(e)
    if lent:
        out.append("_lent_params(::Type{%s}) = (%s,)" % (T, ", ".join(jl_string(n) for n in lent)))
    answers = []
    for a in e["offered_attributes"]:
        form = offer.attribute_answer(a)
        if form == "class_value":
            answers.append("%s => (:class_value, %s)" % (jl_string(a["name"]), jl_string(str(a["class_value"]))))
        elif form == "param":
            answers.append("%s => (:param,)" % jl_string(a["name"]))
        elif form == "dict_keys":
            answers.append("%s => (:dict_keys, %s)" % (jl_string(a["name"]), jl_strings(a["dict_keys"])))
        elif form == "none_sentinel":
            answers.append("%s => (:none_sentinel, Int64(%d))" % (jl_string(a["name"]), int(a["none_sentinel"])))
    for m in e["offered_methods"]:
        outs = m.get("outputs") or []
        if offer.hidden(m) and len(outs) == 1 and outs[0].get("text") == "json":
            # (an attribute Python builds from the hidden method's JSON document: that document, decoded as the
            # method's text output is)
            for attr in m.get("python_attributes_from") or []:
                answers.append("%s => (:json_of, %s)" % (jl_string(attr), slot_name(e, m)))
    if answers:
        out.append("_answers(::Type{%s}) = Dict{String,Tuple}(%s)" % (T, ", ".join(answers)))
    data_name = e.get("construct_input")
    if data_name and data_name != "data":
        # lane wire-gen (ABI 13, "construct_input"): BatchFeed(batches; ...): the fit's array block under that name
        out.append("(::Type{%s})(%s; %s) = _construct_input(_construct(%s, %s, kwargs), %s, %s)" % (
            T, keyword(data_name), sig, T, given, jl_string(data_name), keyword(data_name)))
    types = special_types(e["params"])
    if types:
        out.append("_param_types(::Type{%s}) = %s" % (T, "_T_%s" % e["name"]))
        out.insert(0, "const _T_%s = %s" % (e["name"], types_literal(types)))
    readings = [(p["name"], p["reading"]) for p in e["params"] if p.get("reading")]
    if readings:
        out.append("_readings(::Type{%s}) = Dict{String,String}(%s)" % (T, ", ".join(
            "%s => %s" % (jl_string(k), jl_string(v)) for k, v in readings)))
    out.append("_param_names(::Type{%s}) = (%s%s)" % (T, ", ".join(jl_string(p["name"]) for p in e["params"]),
                                                     "," if len(e["params"]) == 1 else ""))
    attrs = e["offered_attributes"]
    out.append("const _A_%s = Dict{String,Tuple{Int64,Int64}}(%s)" % (e["name"], ", ".join(
        "%s => (%d, %d)" % ((jl_string(a["name"]),) + attribute_entry(a)) for a in attrs)))
    out.append("_attributes(::Type{%s}) = _A_%s" % (T, e["name"]))
    out.append("_attribute_names(::Type{%s}) = (%s%s)" % (T, ", ".join("Symbol(%s)" % jl_string(a["name"])
                                                                      for a in attrs), "," if len(attrs) == 1 else ""))
    methods = e["offered_methods"]
    out.append("_methods(::Type{%s}) = (%s%s)" % (T, ", ".join(jl_string(m["name"]) for m in methods),
                                                 "," if len(methods) == 1 else ""))
    for m in methods:
        out += method_def(e, m)
    out.append("export %s" % jname)
    return out


def named_constructor(e):
    """lane wire-gen (C56): `<method>(::Type{Estimator{:<Class>}}; params...)`: the state made by the ENTRY's name
    ("BpeTokenizer.from_ranks_file") from these values, a model of <Class> (src/runtime.jl `_construct`'s `entry`)."""
    cls, ctor = e["named_ctor"]
    T = "Estimator{:%s}" % cls
    kws = [keyword(p["name"]) if p.get("required") else "%s = _UNSET" % keyword(p["name"]) for p in e["params"]]
    given = "(%s%s)" % (", ".join("%s = %s" % (keyword(p["name"]), keyword(p["name"])) for p in e["params"]),
                        "," if len(e["params"]) == 1 else "") if e["params"] else "NamedTuple()"
    types = special_types(e["params"])
    doc = ['"""', "    %s(%s; %s)" % (ctor, cls, ", ".join(keyword(p["name"]) for p in e["params"])), "",
           doc_line(e["doc"]), '"""']
    return ['\n'.join(doc), "%s(::Type{%s}; %s) = _construct(%s, %s, kwargs; entry = %s, entry_types = %s)" % (
        ctor, T, ", ".join(kws + ["kwargs..."]), T, given, jl_string(e["name"]),
        types_literal(types) if types else "Dict{String,String}()")]


def method_types(m):
    """The value forms of a method's keywords (src/runtime.jl `_pack!`): its params' special forms, and the keyword
    inputs (offer.KEYWORD_INPUTS: partial_fit's `classes`, whole numbers exact as INTEGERS, other numbers an ARRAY,
    texts a TEXTS list; a forecaster's `exog` an ARRAY; `lengths` INTEGERS)."""
    types = special_types(m.get("params") or [])
    taken = {n for n, _ in types}
    for i in m["inputs"]:
        if i["name"] in KEYWORD_INPUT_TYPES and i["name"] not in taken:
            types.append((i["name"], KEYWORD_INPUT_TYPES[i["name"]]))
    return types


def jl_strings(names):
    return "String[%s]" % ", ".join(jl_string(n) for n in names)


def slot_keywords(e, m):
    """The generated slot's manifest-read keywords (src/runtime.jl `_Method`): its call form, its outputs' order, the
    outputs and keywords that are positions, Python's result object, a nested result and an X of its own dtype; empty
    for a method with none of them (the slot reads as before)."""
    out = []
    call = julia_call(m)
    if call != ":core":
        out.append("call = %s" % call)
        names = [o["name"] for o in m.get("outputs") or []]
        if names:
            out.append("outputs = %s" % jl_strings(names))
    pos = []
    if (m.get("output") or {}).get("positions"):
        pos.append(m["name"])
    pos += [o["name"] for o in m.get("outputs") or [] if o.get("positions") and o["name"] not in pos]
    if pos:
        out.append("positions = %s" % jl_strings(pos))
    pp = [q["name"] for q in m.get("params") or [] if q.get("positions")]
    if pp:
        out.append("position_params = %s" % jl_strings(pp))
    ro = m.get("result_object")
    if isinstance(ro, dict) and ro.get("attributes"):
        out.append("result_object = %s" % jl_strings(ro["attributes"]))
    if m.get("nested_result") == "__":
        out.append("nested = true")
    x = next((i for i in m["inputs"] if i["name"] == "X"), None)
    if x is not None and x.get("dtype") in ("given", "C64"):
        out.append("x_dtype = :%s" % x["dtype"])
    # a method without X whose y is one value per sample (schema shape "[n,1]" or "[n]": KaplanMeierFitter's
    # durations, the conformance fit form "y_column"): a Vector y goes as n x 1, not as one series of n observations
    # (a forecaster's "[s,o]")
    y = next((i for i in m["inputs"] if i["name"] == "y"), None)
    if x is None and y is not None and not y.get("class_codes") and not y.get("labels"):
        axes = (y.get("shape") or "").strip("[]").split(",")
        if axes and axes[0].strip() == "n":
            out.append("y_rows = true")
    return out


def method_def(e, m):
    """The slot (the method's core words, read once when the package loads) and the method itself: a generic method,
    or, for a method the manifest marks "protocol", Base's protocol function of the estimator's type."""
    slot = slot_name(e, m)
    output = m.get("output") or {}  # (an admit method of no output may give none: lane wire-gen)
    shape = (output_shape(output.get("shape")) if output.get("form") == "rows" else ":none") or ":none"
    kws = slot_keywords(e, m)
    if is_rich(m):
        kws.append("rich = %s" % rich_literal(m))
    if (m.get("sparse") or {}).get("output") in ("same", "csr"):
        # lane wire-gen2 (C60): a sparse X (SparseArrays) answered sparse, from the RESULT (`_sparse_answer`)
        kws.append("sparse_out = true")
    akw = [p for p in m.get("params") or [] if p.get("array_block")]
    if akw:
        # lane wire-gen2 (lack-a2 W10): the fit's keyword arrays as a rich form used when one of them is given
        # (every core real taken as given: ids and labels never narrowed; the core casts once, member_fit_arrays)
        kws.append("rich_kw = %s" % rich_literal(dict(m, arrays=[{"name": p["name"],
                                                                  "dtypes": ["F32", "F64", "I32", "I64"],
                                                                  "optional": True, "variadic": False} for p in akw],
                                                      outputs=[])))
        kws.append("array_kw = %s" % jl_strings([p["name"] for p in akw]))
    lines = ['const %s = _Method(%s, %s, %s, %s%s)' % (slot, jl_string(e["name"]), jl_string(m["name"]), shape,
                                                      types_literal(method_types(m)),
                                                      "; " + ", ".join(kws) if kws else "")]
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
        if m["protocol"] == "len":
            lines.append("%s(%s) = %s(model, %s)" % (base, model, body, slot))
        elif m["protocol"] == "getitem":
            lines.append("%s(%s, i::Integer) = %s(model, %s, i)" % (base, model, body, slot))
            lines.append("Base.firstindex(%s) = 1" % model)
            if any(o.get("protocol") == "len" for o in e["offered_methods"]):
                lines.append("Base.lastindex(%s) = length(model)" % model)
        else:
            lines.append("%s(%s, st = nothing) = %s(model, %s, st)" % (base, model, body, slot))
        return lines
    if is_rich(m):
        # lane wire-gen (ABI 13): every argument as Julia gives it (Python's positions in order: src/runtime.jl
        # `_call_rich`), the keywords by name
        lines.append("%s%s(%s, args...; kwargs...) = _call_rich(model, %s, args, kwargs)" % (
            "Base." if m.get("julia_base") else "", method_name(m), model, slot))
        return lines
    names = {i["name"]: i for i in m["inputs"]}
    # the positional order (the name rule; julia_method_reason refused any order positional_args cannot express)
    head = positional_args(m)
    has_x = "X" in head
    has_y = "y" in head
    weighted = "sample_weight" in names
    # X: required, or `nothing` where Python's X is optional (a splitter's split); y defaults to `nothing` (not sent): the
    # core refuses a missing required y in Python's words, and a y Python's method ignores (KMeans.fit(X, y=None)) is
    # taken here and not sent (the runtime sends y only where the C method reads one)
    x_optional = has_x and names.get("X", {}).get("optional")  # X may be positional only (no named entry)
    args = [model] + (["X = nothing" if x_optional else "X"] if has_x else []) + (["y = nothing"] if has_y else [])
    x = "X" if has_x else "nothing"
    if m["op"] in ("FIT", "PARTIAL_FIT"):
        kws = (["sample_weight = nothing"] if weighted else []) + ["kwargs..."]
        call = "_fit!(model, %s, %s, %s, %s, kwargs)" % (slot, x, "y" if has_y else "nothing",
                                                         "sample_weight" if weighted else "nothing")
    else:
        weighted = weighted and m["op"] == "SCORE"
        kws = (["sample_weight = nothing"] if weighted else []) + ["kwargs..."]
        # the C library reads a call's y for SCORE and TRANSFORM (Y_CALL_OPS); another method's optional y (Python's
        # y=None) is not sent
        call = "_apply(model, %s, %s, %s, %s, kwargs)" % (slot, x, "y" if has_y and m["op"] in Y_CALL_OPS else "nothing",
                                                          "sample_weight" if weighted else "nothing")
    # lane W2-GEN (feature 16): Python's positional keywords (manifest "python_positional", offer.positional_keywords)
    # are optional positional arguments after the inputs (not given: `_UNSET`, not sent), merged into the keywords
    taken = {a.split(" = ")[0].split("::")[0] for a in args} | {k.split(" = ")[0] for k in kws}
    extra = [k for k in offer.positional_keywords(m) if k not in taken and k not in ("kwargs", "model")]
    if extra:
        args += ["%s = _UNSET" % keyword(k) for k in extra]
        call = call.replace(", kwargs)", ", _with_positional(kwargs, (%s,)))" % ", ".join(
            "%s = %s" % (keyword(k), keyword(k)) for k in extra))
    # feature 6: a method returning Python's result object (STL fit's DecomposeResult): the NamedTuple of its fields
    ro = m.get("result_object")
    if isinstance(ro, dict) and ro.get("attributes"):
        call = "_result_object(model, %s, %s)" % (slot, call)
    lines.append("%s%s(%s; %s) = %s" % ("Base." if m.get("julia_base") else "", method_name(m), ", ".join(args),
                                         ", ".join(kws), call))
    return lines


def generic_names(estimators):
    """The offered method generics in first-seen order: {julia name: python name} (a protocol method extends Base's
    function instead)."""
    found = {}
    for e in estimators:
        for m in e["offered_methods"]:
            if not m.get("protocol") and not m.get("julia_base") and not m.get("julia_hidden"):
                found.setdefault(method_name(m), offer.public_name(m))
    return found


def generic_text(jname, pname):
    form, text = METHOD_DOCS.get(pname, GENERIC_DOC)
    if "%s" in text:
        text = text % pname
    return ['"""', "    %s(%s)" % (jname, form), "", doc_text(text), '"""', "function %s end" % jname]


def estimators_jl(manifest):
    estimators, left = julia_offered(manifest)
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD,
           "# The estimators of the Julia adapter: one constructor per estimator (keywords named as the Python class's,",
           "# not given = `_UNSET`: the core's default; `nothing` = None), one method per offered Python method, the value forms and",
           "# attribute ranks the runtime (src/runtime.jl) reads, and each method's slot, whose core words are read once",
           "# when the package loads. " + REGEN.lstrip("# "), "#"]
    out += offer.header_lines(left, "#")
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
    for e in estimators:
        if e.get("named_ctor"):
            cls, ctor = e["named_ctor"]
            if ctor not in ctor_generics and ctor not in generics:
                ctor_generics.append(ctor)
                out += ['"""', "    %s(::Type{<:AbstractEstimator}; kwargs...)" % ctor, "",
                        "A named constructor of a Mojolearn class (Python's classmethod `<Class>.%s`)." % ctor, '"""',
                        "function %s end" % ctor, "export %s" % ctor, ""]
            out += named_constructor(e)
            out.append("")
            continue
        out += constructor(e)
        out.append("")
        slots += [slot_name(e, m) for m in e["offered_methods"]]
    out.append("# every slot, read once by __init__ (src/Mojolearn.jl)")
    out.append("const _METHODS = _Method[%s]" % ", ".join(slots))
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
    a default. Qualified: the wrappers live in the public modules' submodules."""
    params = {p["name"]: p for p in f["params"]}
    arrays = {a["name"]: a for a in f["arrays"]}
    # lane wire-gen (lack-b W3, manifest "python_required"): names Python requires though the C form has a default
    required = set(f.get("python_required") or [])
    positional, keywords = [], []
    for s in f["signature"]:
        if s["array"]:
            a = arrays.get(s["name"])
            if a is None:
                continue
            # (an ARRAY LIST is one argument: a Vector, or a Dict / NamedTuple of arrays for a named one)
            if (not a.get("optional") and not a.get("none_positional")) or s["name"] in required:
                positional.append(keyword(s["name"]))
            else:
                keywords.append("%s = nothing" % keyword(s["name"]))
        else:
            p = params.get(s["name"])
            if p is None:
                continue
            if p.get("dst_of"):
                # lane W2-GEN (feature 7): Python's out=: the caller's array, written in place and returned
                keywords.append("%s = nothing" % keyword(p["name"]))
            else:
                keywords.append(keyword(p["name"]) if p.get("required") or p["name"] in required else
                                "%s = Mojolearn._UNSET" % keyword(p["name"]))
    return positional, keywords + ["kwargs..."]


def function_finish(f, call):
    """lane wire-gen (G2): the call wrapped in src/runtime.jl `_function_finish` when the function has text outputs, a
    "state" output or a result class with parts; else the call itself."""
    texts = [(o["name"], o["text"]) for o in f.get("outputs") or [] if o.get("text")]
    states = [(o["name"], o.get("kind_name") or "") for o in f.get("outputs") or [] if o.get("kind") == "state"]
    rc = f.get("result_class") if isinstance(f.get("result_class"), dict) else {}
    parts = []
    for p in rc.get("parts") or []:
        fields = p.get("fields") or {}
        if isinstance(fields, list):
            fields = {x: x for x in fields}
        parts.append("%s => Pair{String,String}[%s]" % (jl_string(p.get("attribute", "")), ", ".join(
            "%s => %s" % (jl_string(k), jl_string(v)) for k, v in fields.items())))
    if not texts and not states and not parts:
        return call
    return "Mojolearn._function_finish(%s; texts = Dict{String,String}(%s), states = Dict{String,String}(%s), " \
           "parts = Pair{String,Vector{Pair{String,String}}}[%s])" % (
               call, ", ".join("%s => %s" % (jl_string(n), jl_string(t)) for n, t in texts),
               ", ".join("%s => %s" % (jl_string(n), jl_string(c)) for n, c in states), ", ".join(parts))


def signature_arrays(f):
    """The arrays of the Julia signature (a "part_of" array is a C-only part of another argument: no Julia argument)."""
    named = {s["name"] for s in f["signature"] if s["array"]}
    return [a for a in f["arrays"] if a["name"] in named]


def function_slot(f):
    """The function's slot constructor (src/runtime.jl `_Function`): its value forms and, from the manifest (lane
    W2-GEN), its ARRAY LIST arguments, its outputs and values that are positions, its out= values."""
    kws = []
    lists = [a["name"] for a in f["arrays"] if a.get("list")]
    if lists:
        kws.append("lists = %s" % jl_strings(lists))
    named = [a["name"] for a in f["arrays"] if a.get("list") and a.get("named")]
    if named:
        kws.append("named = %s" % jl_strings(named))
    pos = [o["name"] for o in f["outputs"] if o.get("positions")]
    if pos:
        kws.append("positions = %s" % jl_strings(pos))
    pp = [p["name"] for p in f["params"] if p.get("positions")]
    if pp:
        kws.append("position_params = %s" % jl_strings(pp))
    dst = [(p["name"], p["dst_of"]) for p in f["params"] if p.get("dst_of")]
    if dst:
        kws.append("dst_of = Dict{String,String}(%s)" % ", ".join("%s => %s" % (jl_string(k), jl_string(v))
                                                                   for k, v in dst))
    return "_Function(%s, %s%s)" % (jl_string(f["path"]), types_literal(special_types(f["params"])),
                                    "; " + ", ".join(kws) if kws else "")


def named_tuple(names):
    if not names:
        return "NamedTuple()"
    return "(%s%s)" % (", ".join("%s = %s" % (keyword(n), keyword(n)) for n in names), "," if len(names) == 1 else "")


def filled_function_text(f, slot, filled):
    """lane adapt2 (misc-b2 W-DIGEST, offer.filled_from): a function whose C-only arrays / params the adapter fills from
    ONE public argument of any Julia value (src/runtime.jl `_digest_parts`, the one encoder): a numeric array goes as
    the argument itself, any other value as its structure text and the arrays inside it."""
    src, farrays, fparams = filled
    if len(farrays) != 1 or len(fparams) != 1:
        raise Refused("function %s fills %s / %s from %s: one array list and one text expected" % (
            f["path"], farrays, fparams, src))
    s = keyword(src)
    doc = ["    %s(%s; kwargs...)" % (f["julia_name"], s), "", doc_line(f["doc"]), "",
           "- `%s`: any value: `nothing`, a Bool, an Integer, a float, a String, bytes (a Vector{UInt8}), a Tuple or "
           "Vector, a Dict or NamedTuple, a `Mojolearn.DigestRecord`, numeric arrays inside (passed as they are)." % src,
           "", "Returns its output, or a NamedTuple of its outputs by name (%s)." % ", ".join(
               o["name"] for o in f["outputs"])]
    whole = "Mojolearn._function_call(Mojolearn.%s, (%s = whole_,), NamedTuple(), kwargs)" % (slot, keyword(src))
    parts = "Mojolearn._function_call(Mojolearn.%s, (%s = items_,), (%s = structure_,), kwargs)" % (
        slot, keyword(farrays[0]), keyword(fparams[0]))
    return ['"""\n%s\n"""' % doc_text("\n".join(doc)),
            "function %s(%s; kwargs...)" % (f["julia_name"], s),
            "    whole_, structure_, items_ = Mojolearn._digest_parts(%s)" % s,
            "    whole_ === nothing || return %s" % function_finish(f, whole),
            "    return %s" % function_finish(f, parts),
            "end", ""]


def function_text(f):
    positional, keywords = function_signature(f)
    slot = "_F_%s" % f["path"].replace(".", "_")
    filled = offer.filled_from(f)
    if filled:
        return filled_function_text(f, slot, filled)
    # the docstring's signature names the keywords (their defaults are listed below; `_UNSET` is internal)
    shown = [k.split(" = ")[0] for k in keywords]
    doc = ["    %s(%s; %s)" % (f["julia_name"], ", ".join(positional), ", ".join(shown)), "", doc_line(f["doc"]), ""]
    for a in signature_arrays(f):
        doc.append("- `%s`: %s (%s)%s." % (a["name"], "a list of arrays" if a.get("list") else "an array",
                                           "/".join(a.get("dtypes", [])), ", optional" if a.get("optional") else ""))
    for p in f["params"]:
        doc.append("- `%s` (%s): %s" % (p["name"], default_doc(p), doc_line(p["doc"])))
    doc += ["", "Returns its output, or a NamedTuple of its outputs by name (%s)." % ", ".join(
        o["name"] for o in f["outputs"])]
    call = "Mojolearn._function_call(Mojolearn.%s, %s, %s, kwargs)" % (
        slot, named_tuple([a["name"] for a in signature_arrays(f)]),
        named_tuple([p["name"] for p in f["params"] if p["name"] in {s["name"] for s in f["signature"]
                                                                     if not s["array"]}]))
    return ['"""\n%s\n"""' % doc_text("\n".join(doc)),
            "%s(%s; %s) = %s" % (f["julia_name"], ", ".join(positional), ", ".join(keywords),
                                 function_finish(f, call)), ""]


def functions_jl(manifest):
    functions, left = julia_functions(manifest)
    out = ["# SPDX-License-Identifier: Apache-2.0", HEAD,
           "# The public functions of the core, each in its module's submodule (constants_generated.jl defines the",
           "# submodules); each function's slot holds its id, found once when the package loads. " + REGEN.lstrip("# "),
           "#"]
    out += offer.header_lines(left, "#")
    out.append("")
    slots = []
    for f in functions:
        slot = "_F_%s" % f["path"].replace(".", "_")
        slots.append(slot)
        out.append("const %s = %s" % (slot, function_slot(f)))
    out.append("# every function slot, found once by __init__ (src/Mojolearn.jl)")
    out.append("const _FUNCTIONS = _Function[%s]" % ", ".join(slots))
    out.append("")
    top = [f for f in functions if not f["julia_module"]]
    for f in top:
        out += function_text(f)
        out.append("export %s" % f["julia_name"])
        out.append("")
    for mod in [m for m in modules_of(functions, []) if m]:
        out += ["@eval %s begin" % mod, ""]
        for f in functions:
            if f["julia_module"] == mod:
                out += function_text(f)
        out += ["end # @eval %s" % mod, ""]
    out += verify_jl(manifest)
    return "\n".join(out).rstrip("\n") + "\n"


def verify_jl(manifest):
    """ABI 12 (lane CORE-VERIFY): `mojolearn_verify()` and `mojolearn_verify_coverage()` (the package's mojolearn_
    prefix, as mojolearn_column), from the manifest's "verify" tables: one call each (src/runtime.jl `_verify_columns`:
    the C call under the process lock, the RESULT's fields read by name), the report as a column table (a NamedTuple
    of vectors, which Tables.jl and DataFrames take as is), the outcome and kind codes as the manifest's words. Nothing
    is compared or hashed here. [] for a manifest without the tables."""
    if not manifest.get("verify_report"):
        return []

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise ValueError("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "String[%s]" % ", ".join(json.dumps(w) for w, _ in ordered)

    def strings(values):
        return "String[%s]" % ", ".join(json.dumps(v) for v in values)

    report, coverage = manifest["verify_report"], manifest["verify_coverage"]
    return ["# ---- THE CORE VERIFY (ABI 12; the manifest's \"verify\" tables; src/runtime.jl _verify_columns)", "",
            "const _VERIFY_REPORT = %s" % strings(n for n, _ in report),
            "const _VERIFY_REPORT_KINDS = %s" % strings(k for _, k in report),
            "const _VERIFY_COVERAGE = %s" % strings(n for n, _ in coverage),
            "const _VERIFY_COVERAGE_KINDS = %s" % strings(k for _, k in coverage),
            "const _VERIFY_OUTCOMES = %s" % words(manifest["verify_outcomes"]),
            "const _VERIFY_KINDS = %s" % words(manifest["verify_kinds"]),
            "const _VERIFY_TAMPER = Int64(%d)" % manifest["verify_flags"]["tamper"], "",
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
            "    mojolearn_verify(; tamper = false)",
            "",
            "Verify this library's bits: every estimator and function lane of the core's verify runs on its small fixture,",
            "and the core compares its digest with the one reference recorded for the lane (the same on every device in",
            "identical mode). `tamper = true` changes each lane's first input word by one unit in its last place first.",
            "Returns a column table: `lane`, `kind`, `outcome` (\"matched\", \"differs\", \"owed\", \"refused\",",
            "\"not_on_column\"), `digest`, `expected`, `text`. Only \"matched\" is a pass: an \"owed\" lane has no",
            "recorded reference yet, so it is not verified.",
            '"""',
            "mojolearn_verify(; tamper::Bool = false) = _verify_table(",
            "    _verify_columns(false, tamper ? _VERIFY_TAMPER : Int64(0), _VERIFY_REPORT), _VERIFY_REPORT,",
            "    _VERIFY_REPORT_KINDS, false)",
            "export mojolearn_verify", "",
            '"""',
            "    mojolearn_verify_coverage()",
            "",
            "Which estimators and functions the verify covers: a column table of `name`, `kind`, whether each has a verify",
            "`lane`, a `fixture`, a `digest` and a recorded `reference`, and `why` it has no lane.",
            '"""',
            "mojolearn_verify_coverage() = _verify_table(_verify_columns(true, Int64(0), _VERIFY_COVERAGE),",
            "                                           _VERIFY_COVERAGE, _VERIFY_COVERAGE_KINDS, true)",
            "export mojolearn_verify_coverage", ""]


# ---- the conformance cases (test/conformance_generated.jl)

#: the skip kinds whose estimator the C library refuses by name; with "spec" (no fit) the kinds with no case at all
REFUSED_BY_NAME = ("c_pending", "unrouted")
WHOLE_SKIPS = REFUSED_BY_NAME + ("spec", "nested", "own_smoke")  # lanes E1a / W1C-GEN (gen_member_schema.py)


def case_value(kind, value, cols=None):
    """A conformance value as a Julia literal: a Python tuple of numbers a Tuple of Float64 (the runtime sends a
    Tuple as a tuple), an array a Matrix (rows given) or a Vector of Float64, None `nothing` (the runtime sends
    `nothing` as None). Lane FIX-TEMPLATES: the value is read as its kind first (offer.py `stated_value`: a function
    schema states kind int, value "3", the Int64 3 the refused call passes; kind bool, value "False", false); a value
    of no Julia form raises Refused, which every caller turns into a skip or a LEFT line."""
    value, why = offer.stated_value(kind, value)
    if why:
        raise Refused(why)
    if kind in ("None", "none"):
        return "nothing"
    if kind == "int":
        return jl_value(int(value))
    if kind == "float":
        return jl_float(value)
    if kind == "bool":
        return "true" if value else "false"
    if kind == "str":
        return jl_string(value)
    if kind == "numbers":
        return "(%s%s)" % (", ".join(jl_float(x) for x in value), "," if len(value) == 1 else "")
    if kind == "texts":
        # lane W2-GEN: a list of texts, a Vector{String} (the runtime sends TEXTS)
        return "String[%s]" % ", ".join(jl_string(x) for x in value)
    if kind == "integers":
        # lane W2-GEN: exact int64 elements, a Vector{Int64} (the runtime sends INTEGERS)
        return "Int64[%s]" % ", ".join(jl_value(int(x)) for x in value)
    if value and isinstance(value[0], list):  # kind array: a Matrix (rows given), else a Vector
        rows, width = len(value), len(value[0])
        if not all(isinstance(row, list) and len(row) == width and
                   all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in row) for row in value):
            raise Refused("an array value that is no matrix of numbers (rank above 2, ragged rows)")
        flat = ", ".join(jl_float(x) for row in value for x in row)
        return "permutedims(reshape(Float64[%s], %d, %d))" % (flat, width, rows)
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
        raise Refused("an array value that is no vector of numbers")
    return "Float64[%s]" % ", ".join(jl_float(x) for x in value)


def fixture_jl(fx):
    """A fixture as a NamedTuple: rows, cols, x, y, y_codes as before; any other field of a newer fixture (lane W2-GEN:
    "two_features", "records", "series_times") by `jl_value`, or LEFT out with a comment-free `nothing` when it has no
    Julia literal (a template never raises on a fixture)."""
    text = "(rows = %d, cols = %d, x = Float64[%s], y = Float64[%s], y_codes = Int32[%s]" % (
        int(fx.get("rows", 0)), int(fx.get("cols", 0)), ", ".join(jl_float(v) for v in fx.get("x") or []),
        ", ".join(jl_float(v) for v in fx.get("y") or []), ", ".join(str(int(v)) for v in fx.get("y_codes") or []))
    for k, v in fx.items():
        if k in ("rows", "cols", "x", "y", "y_codes") or not k.isidentifier() or k in JULIA_KEYWORDS:
            continue
        try:
            shown = jl_value(v)
        except Refused:
            shown = "nothing"
        text += ", %s = %s" % (k, shown)
    return text + ")"


def construct_jl(construct):
    return "Pair{Symbol,Any}[%s]" % ", ".join(
        "Symbol(%s) => %s" % (jl_string(c["param"]), case_value(c["kind"], c["value"])) for c in construct)


def column_case(e):
    dev = e.get("device")
    device = ("(param = %s, stage = %s, on_cpu = %s, on_gpu = %s)" % (
        jl_string(dev["param"]), jl_string(dev["stage"]), jl_string(dev["on_cpu"]["text"]),
        jl_string(dev["on_gpu"]["text"])) if dev else "nothing")
    md = e.get("mode")
    mode = ("(param = %s, stage = %s, on_fast = %s)" % (jl_string(md["param"]), jl_string(md["stage"]),
                                                       jl_string(md["on_fast"]["text"])) if md else "nothing")
    return device, mode


#: an inline case array's dtype -> its Julia eltype (capi/tests/function_conformance.json, gen_function_schema.py
#: CASE_C_TYPES)
CASE_ARRAY_TYPES = {"F32": "Float32", "F64": "Float64", "I32": "Int32", "I64": "Int64",
                    # lane W2-GEN (feature 10)
                    "U8": "UInt8", "U32": "UInt32", "I8": "Int8"}


def case_number(x, integer):
    """One element of an inline case (a number, or "inf" / "-inf" / "nan") as a Julia literal."""
    if integer:
        return str(int(x))
    return jl_float(float(x))


def function_case_value(v):
    """An inline case's named value {key, kind, number | integer | text | tuple} as `:key => literal` (the runtime
    sends a Julia value as the kind it is: an Int64 as int, a Float64 as float, a Bool, a String, `nothing` as None, a
    Tuple of numbers as numbers)."""
    kind = v.get("kind")
    # lane FIX-TEMPLATES: each kind's own field read AS that kind (offer.py `stated_value`, through case_value); a
    # value that does not read as its kind raises Refused (the case is LEFT), never another error
    try:
        if kind == "numbers":
            t = v.get("tuple") or []
            literal = "(%s%s)" % (", ".join(jl_float(float(x)) for x in t), "," if len(t) == 1 else "")
        elif kind == "float" and isinstance(v.get("number"), str):
            literal = jl_float(float(v["number"]))  # "inf" / "-inf" / "nan"
        elif kind in ("int", "float", "bool", "str", "None", "texts", "integers"):
            field = {"int": "integer", "float": "number", "bool": "integer", "str": "text", "texts": "texts",
                     "integers": "integers"}.get(kind)
            raw = v.get(field) if field else None
            if raw is None and kind in ("int", "bool"):
                raw = v.get("number", 0)
            if raw is None and kind in ("float", "str"):
                raw = 0.0 if kind == "float" else ""
            literal = case_value(kind, raw)
        else:
            raise Refused("a case value of kind %s has no Julia form" % kind)
    except (ValueError, TypeError) as why:
        raise Refused("the value %s: %s" % (v.get("key"), why))
    return "Symbol(%s) => %s" % (jl_string(v["key"]), literal)


def function_case_array_literal(a):
    """An inline case's array {key, dtype, rows, cols (0: a vector), data row-major, shape (lane W2-GEN: its rank and
    extents)} as a Julia literal: a Vector, a Matrix of rows x cols built from the row-major data, or an array of rank 0
    or above 2 viewed in its extents from the row-major data (a PermutedDimsArray, as the runtime passes it). Lane
    W2-GEN (feature 10): TEXT a Vector{String}; C64 / C128 the (re, im) parts as ComplexF32 / ComplexF64; U8 / U32 / I8
    their integer types. BF16 has no Julia type in Base: refused."""
    dtype = a.get("dtype")
    data_in = a.get("data") or []
    if dtype == "TEXT":
        if a.get("cols", 0) or not all(isinstance(x, str) for x in data_in):
            raise Refused("a TEXT case array is a vector of texts")
        return "String[%s]" % ", ".join(jl_string(x) for x in data_in)
    if dtype in ("C64", "C128"):
        if len(data_in) % 2:
            raise Refused("a complex case array gives (re, im) pairs")
        T = "ComplexF32" if dtype == "C64" else "ComplexF64"
        data = "%s[%s]" % (T, ", ".join("complex(%s, %s)" % (jl_float(float(data_in[i])), jl_float(float(data_in[i + 1])))
                                        for i in range(0, len(data_in), 2)))
    else:
        T = CASE_ARRAY_TYPES.get(dtype)
        if T is None:
            raise Refused("a case array of dtype %s has no Julia form" % dtype)
        data = "%s[%s]" % (T, ", ".join(case_number(x, T.startswith("Int") or T.startswith("UInt"))
                                         for x in data_in))
    shape = a.get("shape")
    if isinstance(shape, list) and len(shape) not in (1, 2):
        if not all(isinstance(n, int) and n >= 0 for n in shape):
            raise Refused("the shape %r is no list of extents" % (shape,))
        if not shape:
            return "fill(%s[1])" % data  # rank 0: a 0-dimensional array
        rev = ", ".join(str(n) for n in reversed(shape))
        perm = ", ".join(str(len(shape) - i) for i in range(len(shape)))
        return "PermutedDimsArray(reshape(%s, %s), (%s,))" % (data, rev, perm)
    if isinstance(shape, list) and len(shape) == 2:
        rows, cols = shape
    else:
        rows, cols = a.get("rows", 0), a.get("cols", 0)
    return data if not cols else "permutedims(reshape(%s, %d, %d))" % (data, cols, rows)


def function_case_array(a):
    return "Symbol(%s) => %s" % (jl_string(a["key"]), function_case_array_literal(a))


def function_case_arrays(arrays):
    """The case's arrays as `:key => literal` pairs; a key given several times (an ARRAY LIST's items, lane W2-GEN
    feature 9) is ONE pair of a Vector of its arrays, in order (the runtime passes the key once per item)."""
    order, items = [], {}
    for a in arrays:
        if a["key"] not in items:
            order.append(a["key"])
            items[a["key"]] = []
        items[a["key"]].append(function_case_array_literal(a))
    return ", ".join("Symbol(%s) => %s" % (jl_string(k), items[k][0] if len(items[k]) == 1 else
                                           "Any[%s]" % ", ".join(items[k])) for k in order)


def function_case_jl(c):
    # lane W2-GEN (feature 15): an exact TEXT expectation ("text"), the expected dtype name ("dtype": C64 values are
    # (re, im) parts) and the expected shape ride beside the values
    expect = ", ".join("(name = %s, values = Float64[%s], tolerance = %s%s%s%s)" % (
        jl_string(x["name"]), ", ".join(case_number(v, False) for v in x.get("values") or []),
        jl_float(float(x.get("tolerance", 0))),
        ", text = %s" % jl_string(x["text"]) if isinstance(x.get("text"), str) else "",
        ", dtype = %s" % jl_string(x["dtype"]) if isinstance(x.get("dtype"), str) else "",
        ", shape = Int64[%s]" % ", ".join(str(int(n)) for n in x["shape"]) if isinstance(x.get("shape"), list) else "")
        for x in c.get("expect", []))
    return ("(source = %s, values = Pair{Symbol,Any}[%s], arrays = Pair{Symbol,Any}[%s],\n"
            "      expect = Any[%s], refusal = %s)" % (
                jl_string(c.get("source") or ""), ", ".join(function_case_value(v) for v in c.get("values", [])),
                function_case_arrays(c.get("arrays", [])), expect,
                jl_string(c["refusal"]) if c.get("refusal") else "nothing"))


def function_cases_jl(function_conformance):
    """The functions' conformance (capi/tests/function_conformance.json, handed over by gen_adapters.py) as Julia data:
    each function's cases INLINE (values, arrays as data, expectations, refusal), the schema's refusal and the
    unknown keyword; test/runtests.jl replays every case. A case this template cannot express is listed with its
    reason in `skip` (rule zero), never dropped; a case or stated refusal it cannot pass is a LEFT line (returned
    with the text: (text, left lines))."""
    entries = (function_conformance or {}).get("functions", [])
    rows, left = [], []
    for f in entries:
        r = f.get("refusal")
        skip = f.get("skip")
        cases = []
        refusal = "nothing"
        if not skip:
            # lane FIX-TEMPLATES: one case (or the stated refusal) Julia cannot pass is LEFT with its reason (a comment
            # line above FUNCTION_CASES); the function's other cases still replay
            for n, c in enumerate(f.get("cases", [])):
                try:
                    cases.append(function_case_jl(c))
                except (Refused, ValueError, TypeError, KeyError) as why:
                    left.append("# LEFT: %s: case %d (%s): %s" % (f["function"], n, c.get("source") or "",
                                                                 " ".join(str(why).split())))
            if r:
                try:
                    refusal = "(param = %s, value = %s, stage = %s, text = %s)" % (
                        jl_string(r["param"]), case_value(r["kind"], r.get("value")), jl_string(r.get("stage", "")),
                        jl_string(r["text"]))
                except (Refused, ValueError, TypeError, KeyError) as why:
                    left.append("# LEFT: %s: its stated refusal: %s" % (f["function"], " ".join(str(why).split())))
        # lane AUDIT-ADAPTERS2: `twice` false (a process-state function: set_numeric_profile answers the default it
        # replaces) and test/runtests.jl calls its case once
        rows.append("  (path = %s, skip = %s, owes_case = %s, twice = %s, unknown_keyword = %s, refusal = %s,\n"
                    "   cases = Any[%s])" % (
                        jl_string(f["function"]), jl_string(skip) if skip else "nothing",
                        "true" if f.get("owes_case") else "false", "true" if f.get("twice", True) else "false",
                        jl_string(f["unknown_keyword"]) if f.get("unknown_keyword") else "nothing", refusal,
                        "".join("\n    %s," % c for c in cases)))
    return ("Any[\n%s\n]" % ",\n".join(rows) if rows else "Any[]"), left


def conformance_jl(conformance, manifest, function_conformance=None):
    estimators, _ = julia_offered(manifest)
    # (a named constructor, lane wire-gen C56, has no type of its own: its class's cases cover it)
    served = {e["name"]: e for e in estimators if not e.get("named_ctor")}
    reasons = {e["name"]: offer.estimator_reason(e) for e in manifest["estimators"]}
    fixtures = conformance.get("fixtures", {"shared": conformance.get("fixture", {})})
    skipped = []
    for e in conformance["estimators"]:
        if e.get("skip") in WHOLE_SKIPS:
            skipped.append((e["name"], e["skip"]))
        elif e["name"] not in served:
            skipped.append((e["name"], reasons.get(e["name"]) or "not offered in Julia (see estimators_generated.jl)"))
        else:
            # lane FIX-TEMPLATES: a construct value Julia cannot pass as its kind skips the case with its reason (lane
            # W2-GEN: the case's fit_keywords too)
            try:
                construct_jl(e.get("construct", []))
            except (Refused, KeyError, ValueError, TypeError) as why:
                skipped.append((e["name"], "LEFT: a construct value Julia cannot pass: %s" % why))
                continue
            try:
                construct_jl(e.get("fit_keywords") or [])
            except (Refused, KeyError, ValueError, TypeError) as why:
                skipped.append((e["name"], "LEFT: a fit keyword Julia cannot pass: %s" % why))
    left = {name for name, _ in skipped}
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang julia from capi/tests/conformance.json; do not edit.",
           "# The language-neutral conformance cases as Julia data; test/runtests.jl replays them (a case's fixture:",
           "# FIXTURES[case.fixture]; its construct values: case.construct).", "",
           "const CONFORMANCE_SCHEMA_HASH = %d" % conformance["schema_hash"], "",
           "const FIXTURES = Dict{String,Any}("]
    out.append(",\n".join("  %s => %s" % (jl_string(k), fixture_jl(v)) for k, v in fixtures.items()))
    out += [")", "", "# estimator => why it has no case here (c_pending / unrouted: the core refuses it by name)",
            "const SKIPPED = Pair{String,String}["]
    out.append(",\n".join("  %s => %s" % (jl_string(n), jl_string(w)) for n, w in skipped))
    out += ["]", ""]
    cases_at = len(out)
    out += ["const CASES = Any["]
    cases, cases_left = [], []
    for e in conformance["estimators"]:
        if e["name"] in left:
            continue
        r = e.get("refusal")
        if r:
            # lane FIX-TEMPLATES: a refusal value Julia cannot pass as its kind: the case replays without it (param
            # nothing, as a "no_refusal" one), its reason a LEFT comment line
            try:
                case_value(r["kind"], r.get("value"))
            except Refused as why:
                cases_left.append("# LEFT: %s: its refusal case: %s" % (e["name"], " ".join(str(why).split())))
                r = None
        device, mode = column_case(e)
        fit_form = e.get("fit_form", "xy")
        before = e.get("before_fit")
        cases.append(
            "  (estimator = %s, fixture = %s, param = %s, value = %s, stage = %s,\n   text = %s,\n"
            "   construct = %s,\n   fit_keywords = %s, before_fit = %s,\n"
            "   unknown_keyword = %s, labels = %s, targets = %d, digest = %s,\n"
            "   fit_form = %s, gpu_only = %s,\n"
            "   device = %s,\n   mode = %s)" % (
                jl_string(e["name"]), jl_string(e.get("fixture", "shared")),
                jl_string(r["param"]) if r else "nothing",
                case_value(r["kind"], r.get("value")) if r else "nothing",
                jl_string(r.get("stage", "")) if r else "nothing", jl_string(r.get("text", "")) if r else "nothing",
                construct_jl(e.get("construct", [])),
                # lane W2-GEN (feature 15): the keywords passed on EVERY fit of the case, and the call run first
                # ("PARTIAL_FIT": an X-less keyword-free partial fit)
                construct_jl(e.get("fit_keywords") or []), jl_string(before) if before else "nothing",
                jl_string(e.get("unknown_keyword", "")),
                "true" if e.get("labels") else "false", int(e.get("targets", 0)),
                "true" if e.get("digest") else "false",
                # lane W1C-GEN's fit form ("xy", "y_only", "label_counts"; W2-GEN: or its number, 3 y_column,
                # 4 y_pairs) and column rule (gpu_only: the fit is refused on a CPU library), gen_member_schema.py
                jl_string(fit_form) if isinstance(fit_form, str) else str(int(fit_form)),
                "true" if e.get("gpu_only") else "false",
                device, mode))
    out[cases_at:cases_at] = cases_left
    out.append(",\n".join(cases))
    out += ["]", ""]
    # the estimators with a nested-estimator parameter (pass 3, spec 3.3): the runtime's handle path is replayed on them
    nested = [(e["name"], p["name"]) for e in estimators if not e.get("named_ctor") for p in e["params"]
              if p.get("reading") in ("estimator", "estimator_list")]
    out.append("const NESTED_PARAMS = Tuple{String,String}[%s]" % ", ".join(
        "(%s, %s)" % (jl_string(a), jl_string(b)) for a, b in nested))
    function_cases, function_left = function_cases_jl(function_conformance)
    out += ["", "# the functions' conformance, cases inline (capi/tests/function_conformance.json)"]
    out += function_left
    out += ["const FUNCTION_CASES = %s" % function_cases]
    return "\n".join(out) + "\n"


def render(manifest, conformance, function_conformance=None):
    """The Julia package's generated files. `function_conformance`: capi/tests/function_conformance.json as
    gen_adapters.py hands it over (its cases inline); None renders no function case."""
    return {PKG + "/src/constants_generated.jl": constants_jl(manifest),
            PKG + "/src/estimators_generated.jl": estimators_jl(manifest),
            PKG + "/src/functions_generated.jl": functions_jl(manifest),
            PKG + "/test/conformance_generated.jl": conformance_jl(conformance, manifest, function_conformance)}
