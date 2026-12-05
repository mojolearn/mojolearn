#!/usr/bin/env python3
"""Python out of the core, the PYTHON-SIDE sweep: what the .py files of `bindings/mojolearn/` compute on data.

Read-only over source text (`ast`; no import of mojolearn, no compile, no network). The two earlier passes counted
work by public name (tools/ops/python_out_of_core_status.py) and by Mojo file (tools/ops/python_adapter_file_sweep.py);
neither reads the Python package. The end state is that Python is ONE adapter, so whatever a .py file computes is work
another language's adapter would have to write again. Lane PS of wave 6 (pyout-w6-sweep-python.md).

One TSV row per function or method (and one `<module>` row per file for import-time code) of every .py file under
`bindings/mojolearn/` except `tests/`. A nested function, lambda or class inside a function belongs to it. Columns: scope,
module, qualified name, first and last line, code lines (non-blank, non-comment, docstring excluded), class, the rule
terms that decided it, the public name and family it serves (tools/oracle/endpoint_map.tsv `defined_at`; else the
module's majority family), the signals (count@first line), and with --lanes / --core the briefs that name it and the
Python-free Mojo defs of the same name.

SCOPE (not a class; the class is computed the same way in every scope):
  VERIFY   the verification tooling AGENTS.md "The verify command is protected" exempts ("its Python is never a
           violation of that rule"): `_verify*`, `_verification*`, `_identity`, `_check_both`, `_conformance`,
           `_gpu_witness`, `_causal_lm_fixtures`.
  TOOL     the command line (`__main__`).
  RUNTIME  how Python finds, checks and loads the compiled files and reads its environment (RUNTIME_FILES): loader,
           host-instruction guard, ROCm runtime, allocation, packaging manifests, lazy family import.
  PRODUCT  everything else.

CONNECTION CODE (connect_units). The module's import-time code, the top-level functions it calls or whose name says
connection (CONNECT_RE), decorators that register and return what they decorate, and the private top-level functions
those call. Connection code runs once over metadata: its parameters are never data, its file reads are manifests,
its records and registry appends are not state, and its by-name entry fetches are wiring.

DATA FLOW. A function's DATA values are: its parameters named like data (DATA_PARAM: X, y, data, values, arrays,
labels, tokens, texts, sample_weight, ...; none in connection code), the results of a door call, of a NumPy
computation, of `.tolist()`, of a public estimator method on self or another object, fitted attributes
(`self.<name>_`), file contents a product function reads, and every name assigned from an expression holding one of
those. Reading a data value's size or type (`len`, `.shape`, `.dtype`, `.ndim`, `isinstance`, `is None`) does not
carry data. SIZES are names assigned from such a size read. DATA_COLLECTION parameters (arrays, texts, files,
modalities) are collections: a loop over one is over its items, not its elements.

SIGNALS (string literals and docstrings are never read as code)
  loop_data     a for / while / comprehension over the ELEMENTS of data: a data parameter itself or a subscript of
                it, `.tolist()` / `.ravel()` / `.flat`, the range of a data size. Counted whatever its body does: a
                Python loop over values is forbidden whether it computes or crosses into a binding per element.
  loop_value    a loop over anything but a handful (a data collection such as a door's result tuple, model
                structure: classes, folds, trees, estimators, iterations, candidates; or an unknown iterable) whose
                body computes on values: value arithmetic, a NumPy / math call, a value comparison that keeps or
                selects (not one that only raises), or a reduction.
  loop_tglue    a loop over a data collection (not its elements) whose body calls something per item (a body of
                plain assignments copying fields is glue).
  compose       a public estimator method (`fit`, `predict`, `predict_proba`, `transform`, `score`, ...) called on an
                object other than `self` / a binding; `compose_loop` the subset inside a loop over non-handful
                values; `clone` / `deepcopy` inside such a loop counts there too.
  np_math       a NumPy call that computes (anything but the allocation, conversion, dtype, layout and interchange
                names of NP_ADAPTER and np.rec / np.char), and a reduction method (`.sum()`, `.mean()`,
                `.argsort()`, `.cumsum()`, `.dot()`, ...) on data.
  value_arith   arithmetic (+ - * / // % ** @, unary minus, min / max of two) with a data operand, and `math.*` calls
                on data (isfinite / isnan / isinf are checks). `param_arith` the same with a value-named parameter
                or a float literal but no data operand (a learning-rate schedule, a resolved default). Size, offset,
                counter, text and constant arithmetic is neither.
  reduce        builtin sum / min / max / sorted / any / all over data or a generator over data (any / all of
                isinstance tests is admission, not a reduction).
  enum          itertools.product / combinations / permutations / accumulate, collections.Counter, bisect, heapq:
                candidate enumeration and counting.
  random        draws: `random.*`, `np.random.*`, `default_rng`, a generator's draw methods, `SeedSequence`, seed
                arithmetic (a seed / random_state name in arithmetic).
  py_counter    state the result depends on kept in Python: an augmented assignment to a `self.` attribute or to a
                `global` name (step counters, schedules), outside connection code. `py_state` a dict or list held on
                the instance and filled at call time (`self.h[k] = ...`); `py_cache` a module-level cache of COMPUTED
                values (data or a door's result), a `self.` cache / memo / history attribute filled outside
                `__init__`, or an lru_cache decorator. A module record of connections, entries or class metadata is
                `py_record` (information).
  byname        an entry reached by a computed name and called with values here: `getattr(<binding>, <expr>)(...)`,
                `table[name](...)` (a refusal class looked up in a raise is not; a zero-argument probe is not).
  multi_native  the distinct native entries a unit calls with values (door calls, entry calls; not binding loads or
                zero-argument probes; a nested function's call is its own) plus the same-module functions and
                same-class methods it calls that reach one, two levels deep: an operation composed in Python.
  fmt_parse     a file or wire format parsed or written in Python on data or file contents: struct, zipfile,
                tarfile, zlib/gzip, int.from_bytes, np.load / np.save*, pickle, hashlib, base64, csv. On constants,
                manifests or metadata it is `fmt_meta`; `fmt_io` open / json / read_* / write_* (information).
  num_table     a module-level literal table holding 8 or more float constants (coefficients or parameter defaults:
                read to decide).
  door          the adapter's call into the compiled door: a call of a name bound at module level by
                `X, X_CONTEXT = ...`, any call shaped `X(obj, "entry", ..., <name>_CONTEXT)`, or an ALL-CAPS
                module callable called as `X(obj, "entry" | _OP.entry, ...)`; `binding` a call reaching a loaded
                binding (`_backend.*`, `_merged.*`, `_binding()`, `entry("name")(...)`, `self.b.entry(...)`).
  checks / raises / warns  isinstance / type tests, raise statements, warnings.

THE RULE (a class per function; calibrated by reading, pyout-w6-sweep-python-RESULT.md). See classify().
  WORK        loop_data, loop_value, compose_loop, np_math, random, enum, reduce, fmt_parse or py_counter >= 1;
              value_arith >= 2; compose >= 2; compose >= 1 with value_arith >= 1; or multi_native >= 2 outside
              connection code.
  PYTHON-ONLY no WORK term and a Python protocol: a dunder other than the data dunders, get_params / set_params,
              metadata routing, repr helpers, or scikit-learn compatibility (PY_ONLY_FILES, PY_ONLY_NAME_RE); then,
              after the UNSURE test, an `__init__` that calls no door, or a body that validates, warns or raises
              with no door call and no loop.
  UNSURE      no WORK term but one of: value_arith == 1, param_arith >= 1, compose == 1, loop_tglue, byname,
              py_cache, py_state, num_table (byname and py_cache not in connection code nor next to a binding reach
              with no value signal: a lazy connection).
  ADAPTER     the rest: door calls with argument reads, checks, wrapping and refusals around them, or plain glue.
"""
from __future__ import annotations

import argparse
import ast
import collections
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

PKG = "bindings/mojolearn"

VERIFY_RE = re.compile(r"^(?:_verify\w*|_verification\w*|_identity|_check_both|_conformance|_gpu_witness"
                       r"|_causal_lm_fixtures|_tokenizer_synthetic)\.py$|^verify_reference/")
TOOL_RE = re.compile(r"^__main__\.py$")
RUNTIME_FILES = {"_backend.py", "_merged.py", "_rocm_runtime.py", "_allocation.py", "_host_guard.py", "gpu_plugins.py",
                 "_native_loaded_modules.py", "_families.py", "_optional.py", "_optional_numpy.py", "_version.py",
                 "_runtime_fallbacks.py", "_host_import_aliases.py", "_native_operation_lock.py",
                 "_native_owner_lifetime.py", "_sklearn_modules.py"}

# ---------------------------------------------------------------- vocabularies
ESTIMATOR_METHODS = {"fit", "partial_fit", "predict", "predict_proba", "predict_log_proba", "decision_function",
                     "transform", "fit_transform", "fit_predict", "inverse_transform", "score", "score_samples",
                     "kneighbors", "radius_neighbors", "staged_predict", "staged_predict_proba", "forecast",
                     "predict_quantiles", "predict_interval", "generate"}
NP_NAMES = {"np", "numpy", "_np", "onp"}
NP_ADAPTER = {"asarray", "ascontiguousarray", "asfortranarray", "asanyarray", "array", "dtype", "float16", "float32",
              "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "bool_", "intp",
              "uintp", "empty", "empty_like", "frombuffer", "ndarray", "issubdtype", "result_type", "can_cast",
              "iinfo", "finfo", "ndim", "shape", "isscalar", "require", "errstate", "generic", "integer", "floating",
              "number", "signedinteger", "unsignedinteger", "complexfloating", "str_", "bytes_", "object_",
              "ctypeslib", "lib", "void", "datetime64", "timedelta64", "character", "flexible", "inexact",
              "complex64", "complex128", "longdouble", "half", "single", "double", "byte", "short", "intc",
              "longlong", "ubyte", "ushort", "uintc", "ulonglong", "dtypes", "promote_types", "min_scalar_type",
              "memmap", "shares_memory", "may_share_memory", "zeros", "ones", "full", "zeros_like", "ones_like",
              "full_like", "copy", "atleast_1d", "atleast_2d", "reshape", "ravel", "squeeze", "expand_dims",
              "transpose", "broadcast_to", "isfortran", "size", "set_printoptions", "get_printoptions",
              # layout and interchange (round 1: a gather / tile / stack of results computes no value)
              "from_dlpack", "tile", "repeat", "take", "concatenate", "stack", "hstack", "vstack", "column_stack",
              "rec", "arange", "split", "array_split", "moveaxis", "swapaxes", "ascontiguous"}
ARRAY_REDUCE_METHODS = {"sum", "mean", "std", "var", "argmin", "argmax", "argsort", "cumsum", "cumprod", "prod",
                        "dot", "round", "clip", "nonzero", "searchsorted", "ptp", "trace", "max", "min", "any",
                        "all", "argpartition", "partition", "sort"}
MATH_MODULES = {"math", "cmath", "_math", "statistics", "_portable_math"}  # decimal.Context is setup (round 3)
MATH_CHECKS = {"isfinite", "isnan", "isinf", "copysign"}
REDUCE_BUILTINS = {"sum", "min", "max", "sorted", "any", "all"}
ENUM_CALLS = {("itertools", "product"), ("itertools", "combinations"), ("itertools", "permutations"),
              ("itertools", "combinations_with_replacement"), ("itertools", "accumulate"),
              ("collections", "Counter"), ("bisect", "*"), ("heapq", "*")}
ENUM_BARE = {"product", "combinations", "permutations", "combinations_with_replacement", "accumulate", "Counter",
             "bisect_left", "bisect_right", "insort", "heappush", "heappop", "nlargest", "nsmallest"}
RANDOM_MODULES = {"random"}  # a `secrets` nonce is provenance, not a draw on data (round 3: seal_document)
RANDOM_METHODS = {"permutation", "shuffle", "choice", "integers", "randint", "normal", "uniform", "standard_normal",
                  "binomial", "poisson", "gamma", "beta", "exponential", "multinomial", "random_sample", "rand",
                  "randn", "spawn"}
RANDOM_CALLS = {"default_rng", "SeedSequence", "RandomState", "PCG64", "Philox", "Generator", "check_random_state"}
SEED_RE = re.compile(r"(?:^|_)(?:seed|seeds|random_state|rng_state)$")
FMT_PARSE = {("struct", "*"), ("zipfile", "*"), ("tarfile", "*"), ("zlib", "*"), ("gzip", "*"), ("lzma", "*"),
             ("bz2", "*"), ("hashlib", "*"), ("int", "from_bytes"), ("pickle", "loads"),
             ("pickle", "load"), ("pickle", "dump"), ("pickle", "dumps"), ("base64", "*"), ("csv", "*")}
NP_FMT = {"load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile"}
FMT_IO_CALLS = {("json", "load"), ("json", "loads"), ("json", "dump"), ("json", "dumps")}
FMT_IO_METHODS = {"read_bytes", "read_text", "write_bytes", "write_text"}
BINDING_HINT = re.compile(r"(?:^|_)(?:binding|bindings|mod|module|modules|lib|native|entry|entries|ext|image|so|"
                          r"host_module|door)s?$|^_?b$|^m$")
PY_ONLY_NAMES = {"__repr__", "__str__", "__format__", "__getstate__", "__setstate__", "__reduce__", "__reduce_ex__",
                 "__copy__", "__deepcopy__", "__sklearn_tags__", "_more_tags", "_get_tags", "__sklearn_is_fitted__",
                 "get_params", "set_params", "_get_param_names", "__dir__", "__init_subclass__",
                 "get_metadata_routing", "__eq__", "__ne__", "__hash__", "__class_getitem__", "_repr_html_",
                 "_repr_mimebundle_", "__enter__", "__exit__", "__del__", "__bool__", "__getattr__",
                 "_sklearn_instance_target_tags", "__getnewargs__", "__getnewargs_ex__", "__new__", "__set_name__"}
DATA_DUNDERS = {"__call__", "__iter__", "__next__", "__getitem__", "__len__", "__array__", "__dlpack__",
                "__setitem__", "__contains__", "__add__", "__sub__", "__mul__", "__matmul__", "__truediv__",
                "__neg__", "__abs__", "__lt__", "__le__", "__gt__", "__ge__", "__radd__", "__rmul__", "__rsub__",
                "__rtruediv__", "__pow__", "__float__", "__int__", "__index__", "__array_ufunc__",
                "__array_function__", "__buffer__", "__init__"}

DATA_PARAM = re.compile(
    r"^_?(?:X|x|Y|y|xs|ys|X_\w+|x_\w+|y_\w+|Xt|data|values|arrays?|arr|labels|groups|tokens|ids|token_ids|"
    r"input_ids|text|texts|documents?|corpus|batch|inputs|targets?|times|events|durations|adata|mdata|"
    r"images|volume|signal|series|counts|matrix|points|coords|positions|observations|scores|"
    r"logits|sample_weight|sample_weights|weights|probas?|pred|preds|samples|sequences|frames|"
    r"pixels|endog|exog|returns|prices|doses|concentrations|distances|embeddings|grads|lengths)$")
#: Data parameters that are COLLECTIONS of objects (files, documents, arrays, modalities): a loop over one is a loop
#: over a data collection (loop_tglue / loop_value), not over elements (round 1: read_pairs looped over image files).
DATA_COLLECTION = re.compile(r"^_?(?:arrays|groups|texts|documents?|corpus|inputs|images|series|sequences|frames|"
                             r"adata|mdata|rows|targets?|events)$")
DATA_ITER = re.compile(
    r"^_?(?:X|x|Y|y|xs|ys|rows?|samples?|data|values?|vals|tokens?|token_ids|ids|input_ids|texts?|documents?|docs?|"
    r"sentences?|words?|lines?|records?|labels?|y_true|y_pred|y_score|y_prob|scores|probs?|probas?|preds?|"
    r"predictions|pairs|elements?|cells|points|obs|observations|times|events|subjects?|series|sequences?|batch|"
    r"batches|chunks?|spans|indices|idx|perm|permutation|order|mask|weights|sample_weights?|group_ids|query_ids|"
    r"arr|array|matrix|column|buf|buffer|blob|payload|text|corpus|vocab|merges|pieces|leaves|nodes|edges|"
    r"neighbors|distances|counts|codes|flat|ranks)$")
DATA_SIZE = re.compile(
    r"^_?(?:n_samples\w*|n_rows|nrows|n_obs|n_tokens|n_points|n_cells|nnz|n_events|n_subjects|n_pairs|n_items|"
    r"n_elements|n_docs|n_batches|n_values|seq_len|n_seq|num_samples|num_rows|n_nodes|n_edges|vocab_size|"
    r"n_vocab)$")
MODEL_ITER = re.compile(
    r"(?:^|_)(?:features?|n_features\w*|classes_?|n_classes|components|n_components|estimators_?|members?|models?|"
    r"learners?|trees_?|n_trees|n_estimators|folds?|n_folds|splits?|n_splits|cv|candidates?|grid|param_grid|"
    r"params_list|combos|iterations?|n_iter\w*|max_iter|epochs?|n_epochs|steps|n_steps|layers?|n_layers|outputs?|"
    r"n_outputs|targets|n_targets|lags|bins|n_bins|quantiles|clusters|n_clusters|centers|centroids|heads|experts|"
    r"stages|rounds|repeats|n_repeats|permutations|n_permutations|chains|draws|n_draws|train_sizes|param_range|"
    r"alphas|lambdas|cs|l1_ratios|results|arrays|parts|blocks|groups|columns|cols|shards|workers|devices|"
    r"batches_list|k|n|m)$", re.I)
HANDFUL_ITER = re.compile(
    r"(?:^|_)(?:names?|params?|parameters|kwargs|kw|kwds|fields?|attrs?|attributes|keys|options|opts|flags|args|"
    r"argv|entries|bindings?|modules?|paths?|files?|dirs?|specs?|schema|aliases|methods|ops|operations|kinds|types|"
    r"dtypes|formats|rules|checks|lanes|vendors|families|tables|registry|hooks|warnings?|messages|errors|tags|"
    r"exports|slots|defaults|choices|losses|fixtures|cases|items_|pending|later|rows_spec|steps_spec|mro|bases|"
    r"contexts|handlers|callbacks|libs|libraries|plugins|wheels|sets|groups_spec|codes_spec|env|environ|"
    r"signature|annotations|classes_spec|members_spec|stems|suffixes|prefixes|events_spec|records_spec)$", re.I)
VALUE_NAME = re.compile(
    r"^_?(?:score|scores|loss|losses|grad|grads|gradient|weight|coef|coefs|intercept|alpha|beta|gamma|lam|lambda_|"
    r"lr|learning_rate|rate|mean|means|var|variance|std|sigma|mu|theta|acc|accum|prob|probs|proba|probas|pred|"
    r"preds|logit|logits|err|error|resid|residual|dist|distance|eps|epsilon|tol|temp|temperature|decay|momentum|"
    r"ratio|frac|fraction|scale|bias|norm|energy|cost|reward|ll|nll|logp|logl|ppl|power|best_score|improvement|"
    r"delta|diff|r2|auc|f1|mse|rmse|mae|precision|recall|avg|average|median|quantile|warmup|lr_min|lr_max|"
    r"base_lr|eta|eta0|l1_ratio|C|nu|shrinkage|subsample|dropout)$"
    r"|_(?:score|scores|loss|mean|std|var|prob|probs|rate|ratio|frac|scale|err|error|grad|logits|lr)$")
STRUCT_NAME = re.compile(
    r"^_?(?:i|j|k|n|m|t|ii|jj|idx|index|pos|offset|off|start|stop|end|lo|hi|step|stride|size|count|cnt|length|"
    r"dim|ndim|rank|axis|width|height|depth|nbytes|itemsize|word|words|bits|shift|chunk|block|code|flag|flags|"
    r"version|level|base|cursor|pad|align|cap|limit|slot|kind|mode|nb|nr|nc|row|col|last|first|prev|next|need|"
    r"have|used|left|right|half|line|lineno|attempt|tries|retries|timeout|seconds|elapsed|deadline|depth_|"
    r"n_jobs|jobs|workers|cores|threads|pid|fd|port|rc|status|errno|ver|major|minor|patch)$"
    r"|^_?(?:n|num|len|max|min|total)_\w+$"
    r"|_(?:count|size|len|length|offset|stride|dim|index|idx|pos|start|stop|end|bytes|words|bits|n|id|shape|"
    r"width|height|cap|limit|rows|cols|code|flag|flags|mode|kind|jobs|line)$")
STRUCT_ATTR = {"shape", "ndim", "size", "nbytes", "itemsize", "strides", "dtype", "__len__", "flags", "itemsize",
               "__class__", "__name__", "__qualname__", "__module__", "__dict__", "__array_interface__",
               "__cuda_array_interface__", "base", "names", "kind", "char", "format", "readonly", "contiguous",
               "c_contiguous", "f_contiguous", "obj", "typecode"}
STRUCT_CALLS = {"len", "isinstance", "issubclass", "type", "id", "hasattr", "callable", "repr", "str", "hash",
                "memoryview"}


def _ids(node):
    """Last identifier of a Name / Attribute / Subscript / Call."""
    while isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _ids(node.func)
    return None


def _root(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _dotted(func):
    """('np', 'sum') for np.sum, ('', 'sum') for sum, ('np.linalg', 'norm') for np.linalg.norm, ('?', m) else."""
    if isinstance(func, ast.Name):
        return "", func.id
    if isinstance(func, ast.Attribute):
        parts = []
        node = func.value
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
            return ".".join(reversed(parts)), func.attr
        return "?", func.attr
    return "?", None


def _is_str(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return True
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.Call):
        mod, name = _dotted(node.func)
        if name in ("str", "repr", "hex", "chr") and mod == "" or name in ("format", "join", "decode", "encode",
                                                                         "upper", "lower", "strip", "replace"):
            return True
    return False


def iter_kind(expr):
    """'model', 'unknown' or 'handful' for an iterable that carries no data (the data cases are Scanner.loop_kind)."""
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Constant, ast.JoinedStr)):
        return "handful"
    if isinstance(expr, ast.Call):
        mod, name = _dotted(expr.func)
        if name == "range" and mod == "":
            kinds = []
            for a in expr.args:
                if isinstance(a, ast.Constant):
                    kinds.append("handful")
                    continue
                ident = None
                for sub in ast.walk(a):
                    if isinstance(sub, ast.Call) and _dotted(sub.func)[1] == "len" and sub.args:
                        ident = iter_kind(sub.args[0])
                        break
                    if isinstance(sub, (ast.Name, ast.Attribute)):
                        nm = _ids(sub) or ""
                        if nm.isupper() or HANDFUL_ITER.search(nm):
                            ident = "handful"
                        elif MODEL_ITER.search(nm) or DATA_SIZE.match(nm):
                            ident = "model"
                        break
                kinds.append(ident or "unknown")
            return _max_kind(kinds)
        if name in ("enumerate", "zip", "reversed", "sorted", "list", "tuple", "iter", "set", "frozenset") and \
                mod == "":
            return _max_kind([iter_kind(a) for a in expr.args] or ["unknown"])
        if name in ("filter", "map") and mod == "":
            return _max_kind([iter_kind(a) for a in expr.args[1:]] or ["unknown"])
        if name in ("items", "keys", "values"):
            recv = expr.func.value if isinstance(expr.func, ast.Attribute) else None
            if recv is None:
                return "handful"
            if isinstance(recv, ast.Call) and _dotted(recv.func)[1] in ("vars", "dict", "signature"):
                return "handful"
            ident = _ids(recv) or ""
            if ident == "__dict__" or HANDFUL_ITER.search(ident) or ident.isupper():
                return "handful"
            return "model" if MODEL_ITER.search(ident) else "unknown"
        if name in ("listdir", "glob", "iterdir", "walk", "rglob", "scandir", "dir", "vars", "getmembers",
                    "signature", "parameters", "fields", "mro", "walk_packages", "iter_modules", "getattr",
                    "get_type_hints", "co_lines", "split", "splitlines", "finditer", "findall", "readlines"):
            return "handful"
        if name in ("product", "combinations", "permutations", "combinations_with_replacement"):
            return "model"
        ident = _ids(expr.func) or ""
        if HANDFUL_ITER.search(ident):
            return "handful"
        return "model" if MODEL_ITER.search(ident) else "unknown"
    if isinstance(expr, (ast.Name, ast.Attribute, ast.Subscript)):
        if isinstance(expr, ast.Attribute) and expr.attr in ("parameters", "__mro__", "__bases__", "__slots__"):
            return "handful"
        if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute) and expr.value.attr in STRUCT_ATTR:
            return "handful"
        ident = _ids(expr) or ""
        if ident.isupper() or HANDFUL_ITER.search(ident):
            return "handful"
        return "model" if MODEL_ITER.search(ident) else "unknown"
    if isinstance(expr, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
        return _max_kind([iter_kind(g.iter) for g in expr.generators])
    if isinstance(expr, ast.BinOp):
        return _max_kind([iter_kind(expr.left), iter_kind(expr.right)])
    return "unknown"


_ORDER = {"handful": 0, "unknown": 1, "model": 2, "tdata": 3, "data": 4}


def _max_kind(kinds):
    return max(kinds, key=lambda k: _ORDER[k]) if kinds else "unknown"


def _targets(t):
    if isinstance(t, ast.Name):
        yield t.id
    elif isinstance(t, (ast.Tuple, ast.List)):
        for e in t.elts:
            yield from _targets(e)
    elif isinstance(t, ast.Starred):
        yield from _targets(t.value)


def _ordered_nodes(stmts):
    """Statements and expressions in source order (depth first), for the data-flow pass."""
    for s in stmts:
        yield s
        for child in ast.iter_child_nodes(s):
            yield from _ordered_nodes([child])


# ---------------------------------------------------------------- per-function scan
class Unit:
    __slots__ = ("qual", "node", "stmts", "cls", "lineno", "end", "signals", "decorators", "natives", "self_calls",
                 "func_calls")

    def __init__(self, qual, node, stmts, cls, lineno, end, decorators=()):
        self.qual, self.node, self.stmts, self.cls = qual, node, stmts, cls
        self.lineno, self.end, self.decorators = lineno, end, decorators
        self.signals = collections.OrderedDict()
        self.natives, self.self_calls, self.func_calls = set(), set(), set()


class Scanner:
    def __init__(self, door_names, module_dicts):
        self.door_names = door_names
        self.module_dicts = module_dicts

    def sig(self, key, line):
        cur = self.unit.signals.get(key)
        if cur is None:
            self.unit.signals[key] = [1, line]
        else:
            cur[0] += 1
            cur[1] = min(cur[1], line)

    # --- data flow
    def is_door_call(self, node):
        if not isinstance(node, ast.Call):
            return False
        fname = node.func.id if isinstance(node.func, ast.Name) else None
        if fname and fname in self.door_names:
            return True
        if fname and len(node.args) >= 3 and str(_ids(node.args[-1]) or "").endswith("_CONTEXT"):
            return True  # X(obj, "entry" | _OP.entry, (args), <family>_CONTEXT): the door idiom, wherever X is bound
        if fname and fname.lstrip("_").isupper() and len(node.args) >= 2 and (
                isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
                or isinstance(node.args[1], ast.Attribute)):
            return True  # _SESSION_CALL(self, "op", (args)): a module-level door callable (round 2: ops.Session)
        return False

    def is_binding_call(self, node):
        if not isinstance(node, ast.Call):
            return False
        mod, name = _dotted(node.func)
        root = mod.split(".")[0] if mod else ""
        if root in ("_backend", "_merged"):
            return True
        # binding().entry(...) / _binding().entry(...)
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Call) and \
                _dotted(f.value.func)[1] in ("_binding", "binding", "_native", "native"):
            return True
        if mod == "" and name in ("_binding", "binding"):
            return True
        # entry("name")(...): a compiled entry fetched by name, then called with boxed addresses / ints
        if isinstance(f, ast.Call) and len(f.args) == 1 and isinstance(f.args[0], ast.Constant) and \
                isinstance(f.args[0].value, str):
            return True
        # bindvar.entry(...) where bindvar holds a loaded binding
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.bindvars:
            return True
        # self.<binding>.entry(...) / self._bind().entry(...) (round 1: _Dev.get calls self.b.x_cnn_res_alloc)
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute) and \
                isinstance(f.value.value, ast.Name) and f.value.value.id == "self" and \
                re.match(r"^_?(?:b|binding|bind|mod|module|lib|native|ext|_b)$", f.value.attr):
            return True
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Call) and \
                _dotted(f.value.func)[1] in ("_bind", "bind", "_module", "_extension"):
            return True
        return False

    def native_key(self, node):
        """A name for the native entry a door / binding call reaches (for multi_native), or None."""
        if self.is_door_call(node):
            a = node.args[1] if len(node.args) > 1 else None
            return a.value if isinstance(a, ast.Constant) else (_ids(a) or "door")
        f = node.func
        if isinstance(f, ast.Call) and f.args and isinstance(f.args[0], ast.Constant):
            return f.args[0].value
        if isinstance(f, ast.Attribute):
            return f.attr
        return _ids(f)

    def carries(self, e):
        """True when expression `e` carries data (see DATA FLOW)."""
        if e is None:
            return False
        if isinstance(e, ast.Name):
            return e.id in self.taint
        if isinstance(e, ast.Attribute):
            if e.attr in STRUCT_ATTR:
                return False
            if isinstance(e.value, ast.Name) and e.value.id in ("self", "cls", "model", "estimator", "est") and \
                    e.attr.endswith("_") and not e.attr.startswith("__") and not STRUCT_NAME.search(e.attr) \
                    and not e.attr.endswith("__"):
                return True
            return self.carries(e.value)
        if isinstance(e, ast.Subscript):
            if isinstance(e.value, ast.Attribute) and e.value.attr in STRUCT_ATTR:
                return False
            return self.carries(e.value)
        if isinstance(e, ast.Call):
            mod, name = _dotted(e.func)
            root = mod.split(".")[0] if mod else ""
            if mod == "" and name in STRUCT_CALLS:
                return False
            if mod == "" and name == "getattr":
                return False
            if self.is_door_call(e):
                return True
            if root in NP_NAMES and name not in NP_ADAPTER:
                return True
            if name in ("tolist", "ravel", "flatten") and isinstance(e.func, ast.Attribute):
                return True
            if self.reads_files and (name in ("read", "read_bytes", "read_text", "readlines") and isinstance(
                    e.func, ast.Attribute) or (root, name) in (("json", "load"), ("json", "loads")) or (
                    root in NP_NAMES and name in ("load", "loadtxt", "fromfile", "genfromtxt"))):
                return True  # file contents read by a product function: the data a format parser works on
            if isinstance(e.func, ast.Attribute) and name in ESTIMATOR_METHODS:
                return True
            args = list(e.args) + [k.value for k in e.keywords]
            if isinstance(e.func, ast.Attribute) and self.carries(e.func.value):
                return True  # a method of a data value returns data (x.copy(), x.reshape(...), outputs.get(...))
            return any(self.carries(a) for a in args) and name in (
                "float", "int", "bool", "abs", "sum", "min", "max", "sorted", "list", "tuple", "zip", "enumerate",
                "reversed", "map", "filter", "iter", "next", "round", "divmod", "pow", "array", "bytes",
                "bytearray") or (root in NP_NAMES and any(self.carries(a) for a in args))
        if isinstance(e, ast.Compare):
            if any(isinstance(op, (ast.Is, ast.IsNot)) for op in e.ops):
                return False
            return any(self.carries(x) for x in [e.left] + list(e.comparators))
        if isinstance(e, (ast.BinOp,)):
            return self.carries(e.left) or self.carries(e.right)
        if isinstance(e, ast.UnaryOp):
            return self.carries(e.operand)
        if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
            return any(self.carries(x) for x in e.elts)
        if isinstance(e, ast.IfExp):
            return self.carries(e.body) or self.carries(e.orelse)
        if isinstance(e, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            return any(self.carries(g.iter) for g in e.generators) or self.carries(e.elt)
        if isinstance(e, ast.DictComp):
            return any(self.carries(g.iter) for g in e.generators)
        if isinstance(e, ast.Starred):
            return self.carries(e.value)
        if isinstance(e, ast.NamedExpr):
            return self.carries(e.value)
        return False

    def size_of_data(self, e):
        """True when `e` reads the size of data (len(data), data.shape[...], a SIZES name, a data-size name)."""
        for sub in ast.walk(e):
            if isinstance(sub, ast.Call) and _dotted(sub.func) == ("", "len") and sub.args and \
                    self.carries(sub.args[0]):
                return True
            if isinstance(sub, ast.Attribute) and sub.attr in ("shape", "size") and self.carries(sub.value):
                return True
            if isinstance(sub, ast.Name) and (sub.id in self.sizes or DATA_SIZE.match(sub.id)):
                return True
        return False

    def flow(self, unit):
        self.taint, self.sizes, self.bindvars, self.natives = set(), set(), set(), set()
        # Import-time connection code runs once over metadata: its parameters are never data, and the files it
        # reads are manifests (round 1: connect functions whose `rows` / `groups` / `sequence` read as data).
        self.reads_files = not self.connect and self.scope != "RUNTIME"
        node = unit.node
        if node is not None and not self.connect:
            a = node.args
            for arg in list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs):
                if DATA_PARAM.match(arg.arg):
                    self.taint.add(arg.arg)
            if a.vararg is not None and DATA_PARAM.match(a.vararg.arg):
                self.taint.add(a.vararg.arg)
        self.data_params = set(self.taint)
        for _ in range(2):
            for n in _ordered_nodes(unit.stmts):
                if isinstance(n, ast.Assign):
                    pairs = [(t, n.value) for t in n.targets]
                elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and n.value is not None:
                    pairs = [(n.target, n.value)]
                elif isinstance(n, ast.NamedExpr):
                    pairs = [(n.target, n.value)]
                elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
                    pairs = [(n.target, n.iter)]
                elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                    pairs = [(n.optional_vars, n.context_expr)]
                else:
                    continue
                for t, v in pairs:
                    if isinstance(v, ast.Call) and (self.is_binding_call(v) or _dotted(v.func)[1] in (
                            "load_host_module", "exact_host_module", "load_door_host", "import_module", "CDLL",
                            "_load", "binding", "_binding")) and not self.is_door_call(v):
                        self.bindvars.update(_targets(t))
                        continue
                    if self.carries(v):
                        self.taint.update(_targets(t))
                    elif self.size_of_data(v):
                        self.sizes.update(_targets(t))

    # --- leaves of arithmetic
    def leaf(self, node, kinds):
        if isinstance(node, ast.BinOp):
            self.leaf(node.left, kinds)
            self.leaf(node.right, kinds)
            return
        if isinstance(node, ast.UnaryOp):
            self.leaf(node.operand, kinds)
            return
        if isinstance(node, ast.Constant):
            kinds.add("text" if isinstance(node.value, (str, bytes)) else
                      "float" if isinstance(node.value, float) else "struct")
            return
        if isinstance(node, ast.JoinedStr):
            kinds.add("text")
            return
        if isinstance(node, (ast.List, ast.Tuple, ast.ListComp, ast.Set, ast.Dict, ast.SetComp, ast.DictComp)):
            kinds.add("container")
            return
        if isinstance(node, ast.Call):
            mod, name = _dotted(node.func)
            root = mod.split(".")[0] if mod else ""
            if _is_str(node):
                kinds.add("text")
            elif mod == "" and name in ("int", "bool") and node.args and self.carries(node.args[0]):
                kinds.add("value")
            elif mod == "" and name in ("len", "int", "bool", "id", "hash", "ord", "chr", "getattr"):
                kinds.add("struct")
            elif root in NP_NAMES and name not in NP_ADAPTER or root in MATH_MODULES and name not in MATH_CHECKS:
                kinds.add("value" if any(self.carries(a) for a in node.args) or root in NP_NAMES else "param")
            elif mod == "" and name in ("float", "abs", "round"):
                inner = set()
                for a in node.args:
                    self.leaf(a, inner)
                kinds.add("value" if "value" in inner else "param" if inner & {"param", "float"} else "struct"
                          if inner <= {"struct"} else "other")
            elif mod == "" and name in ("tuple", "list", "range", "dict", "set", "sorted", "bytes", "bytearray"):
                kinds.add("container")
            elif self.carries(node):
                kinds.add("value")
            else:
                kinds.add("other")
            return
        if isinstance(node, ast.Compare):
            kinds.add("value" if self.carries(node) else "other")
            return
        if isinstance(node, ast.Subscript):
            base = node.value
            if isinstance(base, ast.Attribute) and base.attr in STRUCT_ATTR:
                kinds.add("struct")
            elif self.carries(base):
                kinds.add("value")
            else:
                ident = _ids(base) or ""
                kinds.add("param" if VALUE_NAME.search(ident) else "struct" if ident.isupper() else "other")
            return
        if isinstance(node, ast.Attribute):
            if node.attr in STRUCT_ATTR or STRUCT_NAME.search(node.attr):
                kinds.add("struct")
            elif self.carries(node):
                kinds.add("value")
            elif VALUE_NAME.search(node.attr):
                kinds.add("param")
            else:
                kinds.add("other")
            return
        if isinstance(node, ast.Name):
            if node.id in self.sizes or STRUCT_NAME.search(node.id) or node.id.isupper() or DATA_SIZE.match(node.id):
                kinds.add("struct")
            elif node.id in self.taint:
                kinds.add("value")
            elif VALUE_NAME.search(node.id):
                kinds.add("param")
            else:
                kinds.add("other")
            return
        kinds.add("other")

    def arith_kind(self, node):
        kinds = set()
        self.leaf(node, kinds)
        if "text" in kinds:
            return "text"
        if all(isinstance(sub, (ast.Constant, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop))
               for sub in ast.walk(node)):
            return "struct"  # a constant expression (round 2: `2.0 ** -20`)
        if "container" in kinds and "value" not in kinds:
            return "container"
        if "value" in kinds:
            return "value"
        if kinds & {"param", "float"} and not kinds & {"other"}:
            return "param"
        if kinds & {"param"}:
            return "param"
        if kinds <= {"struct"}:
            return "struct"
        return "other"

    # --- the walk
    def scan_unit(self, unit, connect, scope):
        self.unit = unit
        self.connect = connect
        self.scope = scope
        self.nest = 0
        self.in_raise = False
        self.globals_ = set()
        for stmt in unit.stmts:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Global):
                    self.globals_.update(node.names)
        self.flow(unit)
        for stmt in unit.stmts:
            self.visit(stmt, None)
        self.natives.discard(None)
        unit.natives = set(self.natives)
        unit.self_calls, unit.func_calls = set(), set()
        local = set()  # names the unit binds itself shadow the module's functions (round 2: fsum imports _native)
        for stmt in unit.stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    local.update((a.asname or a.name).split(".")[0] for a in sub.names)
                elif isinstance(sub, (ast.Assign, ast.AnnAssign)):
                    for t in (sub.targets if isinstance(sub, ast.Assign) else [sub.target]):
                        local.update(_targets(t))
        for stmt in unit.stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in local:
                    continue
                if isinstance(sub, ast.Call):
                    f = sub.func
                    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self":
                        unit.self_calls.add(f.attr)
                    elif isinstance(f, ast.Name):
                        unit.func_calls.add(f.id)
        if unit.qual == "<module>":
            # numeric tables held in Python (coefficients, thresholds): data of the product a door reads from here
            for stmt in unit.stmts:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and isinstance(
                        stmt.value, (ast.Dict, ast.List, ast.Tuple, ast.Set, ast.Call)):
                    floats = sum(1 for sub in ast.walk(stmt.value) if isinstance(sub, ast.Constant) and
                                 isinstance(sub.value, float))
                    if floats >= 8:
                        cur = unit.signals.get("num_table")
                        if cur is None:
                            unit.signals["num_table"] = [floats, stmt.lineno]
                        else:
                            cur[0] += floats
        for dec in unit.decorators:
            d = dec.func if isinstance(dec, ast.Call) else dec
            if _dotted(d)[1] in ("lru_cache", "cache"):
                self.sig("py_cache", dec.lineno)

    def visit(self, node, ctx):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self.loop(node, [node.iter], node.body + node.orelse, ctx, False)
            return
        if isinstance(node, ast.While):
            self.loop(node, [], [node.test] + node.body + node.orelse, ctx, True)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            elts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            body = elts + [c for g in node.generators for c in g.ifs]
            for g in node.generators[1:]:
                body.append(g.iter)
            self.loop(node, [node.generators[0].iter], body, ctx, False)
            return
        if isinstance(node, ast.Call):
            self.call(node, ctx)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
                self.arith(node, node, ctx)
            for child in ast.iter_child_nodes(node):
                self.visit_operand(child, ctx)
            return
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and \
                not isinstance(node.operand, ast.Constant):
            self.arith(node, node.operand, ctx)
        elif isinstance(node, ast.AugAssign):
            tgt = node.target
            if self.connect:
                pass  # an import-time registry append is the connection's own record (round 1: connect_module)
            elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                self.sig("py_counter", node.lineno)
            elif isinstance(tgt, ast.Name) and tgt.id in self.globals_:
                self.sig("py_counter", node.lineno)
            if not isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
                self.arith(node, ast.BinOp(left=tgt, op=node.op, right=node.value), ctx)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                self.assign_target(tgt, node)
        elif isinstance(node, ast.If) and ctx is not None:
            if self.value_compare(node.test) and not self.only_raises(node.body):
                ctx["value"] = True
        elif isinstance(node, ast.IfExp) and ctx is not None:
            if self.value_compare(node.test):
                ctx["value"] = True
        elif isinstance(node, ast.Raise):
            self.sig("raises", node.lineno)
            self.in_raise = True
            for child in ast.iter_child_nodes(node):
                self.visit(child, ctx)
            self.in_raise = False
            return
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # a nested function's native call is its own one call (round 2: _training_field's three properties)
            self.nest += 1
            for child in ast.iter_child_nodes(node):
                self.visit(child, ctx)
            self.nest -= 1
            return
        for child in ast.iter_child_nodes(node):
            self.visit(child, ctx)

    def visit_operand(self, node, ctx):
        """Visit an arithmetic operand without counting its inner arithmetic again (the outermost counts)."""
        if isinstance(node, ast.BinOp) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)):
            for child in ast.iter_child_nodes(node):
                self.visit_operand(child, ctx)
            return
        self.visit(node, ctx)

    def arith(self, node, expr, ctx):
        k = self.arith_kind(expr)
        if k == "value":
            self.sig("value_arith", node.lineno)
            if ctx is not None:
                ctx["value"] = True
        elif k == "param":
            self.sig("param_arith", node.lineno)
        elif k == "other":
            self.sig("arith_other", node.lineno)
        if k in ("value", "other", "struct", "param"):
            for sub in ast.walk(expr):
                ident = _ids(sub) if isinstance(sub, (ast.Name, ast.Attribute)) else None
                if ident and SEED_RE.search(ident):
                    self.sig("random", node.lineno)
                    break

    def value_compare(self, test):
        for sub in ast.walk(test):
            if isinstance(sub, ast.Compare):
                if any(isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for op in sub.ops):
                    continue
                ops = [sub.left] + list(sub.comparators)
                if any(isinstance(o, ast.Constant) and isinstance(o.value, str) for o in ops):
                    continue
                if any(self.carries(o) for o in ops):
                    return True
        return False

    @staticmethod
    def only_raises(body):
        return all(isinstance(s, (ast.Raise, ast.Pass)) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                   and _dotted(s.value.func)[1] in ("warn", "_raise", "refuse")) for s in body)

    def assign_target(self, tgt, node):
        qual = self.unit.qual
        if self.connect:
            return  # import-time records are the connection's own
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in self.module_dicts:
            key = tgt.slice
            # a record keyed by a class is Python class metadata (round 1: _sk_validate._x_words)
            if qual != "<module>" and not (isinstance(key, ast.Name) and key.id in ("cls", "klass", "owner", "base")) and \
                    not (isinstance(key, ast.Call) and _dotted(key.func)[1] == "type"):
                # a module cache of COMPUTED values (data, a door's result) is state; one of connections, entries or
                # class metadata is the adapter's wiring (round 3: label_context_cpu, _merged._index)
                value = getattr(node, "value", None)
                computed = value is not None and (self.carries(value) or any(
                    self.is_door_call(sub) for sub in ast.walk(value)))
                self.sig("py_cache" if computed else "py_record", node.lineno)
        elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Attribute) and \
                isinstance(tgt.value.value, ast.Name) and tgt.value.value.id == "self" and \
                not qual.endswith("__init__") and not tgt.value.attr.startswith("__"):
            # a dict or list held on the instance and filled at call time (round 1: _Dev.get's resource handles)
            self.sig("py_state", node.lineno)
        elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
            # whole words only (round 2: `lbfgs_memory` matched `memo`)
            if re.search(r"(?:^|_)(?:cache|cached|memo|history|schedule|counter|n_calls)(?:_|$)", tgt.attr) and \
                    not qual.endswith("__init__"):
                self.sig("py_cache", node.lineno)
        elif isinstance(tgt, ast.Name) and tgt.id in self.globals_ and qual != "<module>":
            value = getattr(node, "value", None)
            if re.search(r"cache|memo|count|counter|history|seen|calls", tgt.id, re.I) and value is not None and (
                    self.carries(value) or any(self.is_door_call(sub) for sub in ast.walk(value))):
                self.sig("py_cache", node.lineno)

    def loop_kind(self, iters, is_while, node):
        if is_while:
            if self.size_of_data(node.test):
                return "data"
            return "tdata" if self.carries(node.test) else "model"
        kinds = []
        for it in iters:
            kinds.append(self.iter_data_kind(it))
        return _max_kind(kinds)

    def iter_data_kind(self, it):
        if isinstance(it, ast.Call):
            mod, name = _dotted(it.func)
            if mod == "" and name in ("enumerate", "zip", "reversed", "sorted", "list", "tuple", "iter", "set"):
                return _max_kind([self.iter_data_kind(a) for a in it.args] or ["unknown"])
            if mod == "" and name in ("map", "filter"):
                return _max_kind([self.iter_data_kind(a) for a in it.args[1:]] or ["unknown"])
            if mod == "" and name == "range":
                return "data" if any(self.size_of_data(a) for a in it.args) else iter_kind(it)
            if isinstance(it.func, ast.Attribute) and name in ("tolist", "ravel", "flatten", "nditer") and \
                    self.carries(it.func.value):
                return "data"
            if isinstance(it.func, ast.Attribute) and name in ("items", "keys", "values") and \
                    self.carries(it.func.value):
                return "tdata"
        if isinstance(it, ast.Attribute) and it.attr == "flat" and self.carries(it.value):
            return "data"
        if isinstance(it, ast.Name) and it.id in self.data_params:
            return "tdata" if DATA_COLLECTION.match(it.id) else "data"
        if isinstance(it, ast.Subscript) and isinstance(it.value, ast.Name) and it.value.id in self.data_params:
            return "tdata" if DATA_COLLECTION.match(it.value.id) else "data"
        if self.carries(it):
            return "tdata"
        return iter_kind(it)

    def loop(self, node, iters, body, outer, is_while):
        kind = self.loop_kind(iters, is_while, node)
        ctx = {"value": False, "compose": False, "kind": kind, "counted": False}
        for it in iters:
            self.visit(it, outer)
        for stmt in body:
            self.visit(stmt, ctx)
        line = node.lineno
        inside = outer is not None and outer.get("counted")
        if kind == "data" and not inside:
            self.sig("loop_data", line)
            ctx["counted"] = True
        elif kind in ("model", "unknown", "tdata") and ctx["value"] and not inside:
            self.sig("loop_value", line)
            ctx["counted"] = True
        elif kind in ("model", "unknown", "tdata") and ctx["compose"] and not inside:
            self.sig("compose_loop", line)
            ctx["counted"] = True
        elif kind == "tdata" and not inside and self.calls_per_item(body):
            # per item of a data collection, a call (a crossing or a conversion); a body of plain assignments
            # copying fields is PACK glue (round 2: _mojolearn_device_state)
            self.sig("loop_tglue", line)
        elif kind == "tdata" and not inside:
            self.sig("loop_glue", line)
        elif kind != "handful":
            self.sig("loop_glue", line)
        else:
            self.sig("loop_handful", line)
        if outer is not None:
            outer["value"] = outer["value"] or ctx["value"]
            outer["compose"] = outer["compose"] or ctx["compose"]

    @staticmethod
    def byname_entry(func):
        """`getattr(<binding-like>, <non-literal name>)` as a call's callee."""
        if not (isinstance(func, ast.Call) and _dotted(func.func) == ("", "getattr") and len(func.args) >= 2):
            return False
        tgt = func.args[0]
        if isinstance(func.args[1], ast.Constant):
            return False  # getattr(b, "x") is b.x (round 1: _fast_defines)
        return bool(BINDING_HINT.search(_ids(tgt) or "") or (isinstance(tgt, ast.Call) and _dotted(tgt.func)[1] in (
            "binding", "_binding", "load_host_module", "exact_host_module", "load_door_host", "_bind", "bind",
            "_load", "_extension")))

    @staticmethod
    def calls_per_item(body):
        for stmt in body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and _dotted(sub.func) not in (
                        ("", "isinstance"), ("", "len"), ("", "type"), ("", "str"), ("", "repr")):
                    return True
        return False

    def call(self, node, ctx):
        mod, name = _dotted(node.func)
        root = mod.split(".")[0] if mod else ""
        line = node.lineno

        def value_hit():
            if ctx is not None:
                ctx["value"] = True

        if self.is_door_call(node):
            self.sig("door", line)
            if not self.nest:
                self.natives.add(self.native_key(node))
            return
        if self.is_binding_call(node):
            self.sig("binding", line)
            # a native ENTRY called with values counts toward multi_native; loading a binding (`_binding()`,
            # `_backend.*`) and a zero-argument probe of its tier or vendor do not (round 2: connection code)
            loader = root in ("_backend", "_merged") or (mod == "" and name in ("_binding", "binding"))
            if not loader and (node.args or node.keywords) and not self.nest:
                self.natives.add(self.native_key(node))
            f = node.func
            if isinstance(f, ast.Call) and f.args and isinstance(f.args[0], ast.Constant):
                self.sig("entry_byname", line)
        if root in NP_NAMES:
            sub = mod.split(".")[1] if "." in mod else ""
            if sub == "random" or name in RANDOM_CALLS:
                self.sig("random", line)
                value_hit()
            elif name in NP_FMT and sub == "":
                self.sig("fmt_parse" if self.reads_files else "fmt_meta", line)
            elif sub in ("rec", "char", "dtypes", "lib"):
                pass  # record / string arrays built from results (round 2: _rank_genes' np.rec.fromarrays)
            elif name not in NP_ADAPTER or sub in ("linalg", "fft", "polynomial", "emath"):
                self.sig("np_math", line)
                value_hit()
            return
        if root in MATH_MODULES:
            if name in MATH_CHECKS:
                self.sig("checks", line)
            elif any(self.carries(a) for a in node.args):
                self.sig("value_arith", line)
                value_hit()
            else:
                self.sig("param_arith", line)
            return
        if root in RANDOM_MODULES or (mod == "" and name in RANDOM_CALLS) or name in RANDOM_CALLS:
            self.sig("random", line)
            value_hit()
            return
        if isinstance(node.func, ast.Attribute) and name in RANDOM_METHODS:
            r = (_ids(node.func.value) or "").lower()
            if "rng" in r or "random" in r or r in ("gen", "generator", "rs", "g"):
                self.sig("random", line)
                value_hit()
                return
        if (root, name) in ENUM_CALLS or (root, "*") in ENUM_CALLS or (mod == "" and name in ENUM_BARE):
            self.sig("enum", line)
            value_hit()
            return
        if (root, name) in FMT_PARSE or (root, "*") in FMT_PARSE:
            # a format on data or file contents; a constant probe, a manifest digest or a buffer-to-scalars
            # conversion is not (round 1: connect's half-float probe, _ptx_base's digests, _to_py_values)
            args = list(node.args) + [k.value for k in node.keywords]
            on_data = any(self.carries(a) for a in args)
            self.sig("fmt_parse" if on_data else "fmt_meta", line)
            if on_data:
                value_hit()
            return
        if (root, name) in FMT_IO_CALLS or (mod == "" and name == "open") or (
                isinstance(node.func, ast.Attribute) and name in FMT_IO_METHODS):
            self.sig("fmt_io", line)
            return
        if self.byname_entry(node.func) and (node.args or node.keywords):  # a zero-argument probe is metadata (r3)
            # getattr(<binding>, <computed name>)(values): an entry reached by name and called with boxed values
            # here. Fetching entries into a table without calling them is connection (round 2: cpu_prog_context).
            self.sig("byname", line)
            if not self.nest and (node.args or node.keywords):
                self.natives.add("byname:" + (ast.unparse(node.func.args[1]) if hasattr(ast, "unparse") else "?"))
        # importing a Python module by name is Python's own mechanics, not a binding reach (round 2: import_attr)
        if isinstance(node.func, ast.Subscript) and not self.in_raise:
            sl = node.func.slice
            if not (isinstance(sl, ast.Constant) and isinstance(sl.value, int)):
                self.sig("byname", line)  # a refusal class looked up in a table is not (round 2: _user_objects)
        if isinstance(node.func, ast.Attribute) and name in ESTIMATOR_METHODS:
            recv = node.func.value
            rid = _root(recv)
            if rid not in ("self", "cls", "super", "np", "numpy", "_backend") and \
                    not BINDING_HINT.search(_ids(recv) or "") and not self.is_door_call(recv):
                self.sig("compose", line)
                if ctx is not None:
                    ctx["compose"] = True
            elif rid == "self" and isinstance(recv, ast.Call):
                self.sig("self_chain", line)
        if mod == "" and name in ("clone", "deepcopy") and ctx is not None and ctx["kind"] != "handful":
            ctx["compose"] = True
        if isinstance(node.func, ast.Attribute) and name in ARRAY_REDUCE_METHODS and self.carries(node.func.value):
            self.sig("np_math", line)
            value_hit()
        if mod == "" and name in REDUCE_BUILTINS and node.args:
            arg0 = node.args[0]
            type_scan = name in ("any", "all") and isinstance(arg0, ast.GeneratorExp) and any(
                isinstance(sub, ast.Call) and _dotted(sub.func) in (("", "isinstance"), ("", "type"))
                for sub in ast.walk(arg0.elt))  # a type check over a list is admission (round 2)
            if len(node.args) == 1 and self.carries(arg0) and not type_scan:
                self.sig("reduce", line)
                value_hit()
            elif name in ("min", "max") and len(node.args) >= 2:
                k = self.arith_kind(ast.BinOp(left=node.args[0], op=ast.Add(), right=node.args[1]))
                if k == "value":
                    self.sig("value_arith", line)
                    value_hit()
                elif k == "param":
                    self.sig("param_arith", line)
        if mod == "" and name in ("isinstance", "issubclass", "callable", "hasattr"):
            self.sig("checks", line)
        if name == "warn" and root in ("warnings", ""):
            self.sig("warns", line)


def module_info(tree):
    """(door callables, module-level dict names) of a module."""
    doors, dicts = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            names = [e.id for e in node.targets[0].elts if isinstance(e, ast.Name)]
            if len(names) == 2 and names[1].endswith("_CONTEXT"):
                doors.add(names[0])
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            is_dict = isinstance(value, ast.Dict) or (isinstance(value, ast.Call) and _dotted(value.func)[1] in (
                "dict", "OrderedDict", "WeakKeyDictionary", "WeakValueDictionary", "defaultdict"))
            if is_dict:
                for t in targets:
                    if isinstance(t, ast.Name):
                        dicts.add(t.id)
    return doors, dicts


def code_lines(lines, start, end, doc_range):
    n = 0
    for i in range(start, end + 1):
        if doc_range and doc_range[0] <= i <= doc_range[1]:
            continue
        s = lines[i - 1].strip() if i - 1 < len(lines) else ""
        if s and not s.startswith("#"):
            n += 1
    return n


def _doc_range(node):
    body = getattr(node, "body", None)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(
            body[0].value.value, str):
        return body[0].lineno, body[0].end_lineno
    return None


def collect_units(tree):
    units = []
    module_stmts = []

    def add_func(node, qual, cls):
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        units.append(Unit(qual, node, node.body, cls, start, node.end_lineno, node.decorator_list))

    def walk_body(body, prefix, cls, top):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add_func(node, prefix + node.name, cls)
            elif isinstance(node, ast.ClassDef):
                walk_body(node.body, prefix + node.name + ".", node.name, False)
            elif isinstance(node, (ast.If, ast.Try, ast.With)) and top:
                inner = list(getattr(node, "body", [])) + list(getattr(node, "orelse", [])) + list(
                    getattr(node, "finalbody", []))
                for h in getattr(node, "handlers", []):
                    inner += h.body
                if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in inner):
                    walk_body(inner, prefix, cls, top)
                    if isinstance(node, ast.If):
                        module_stmts.append(node.test)
                else:
                    module_stmts.append(node)
            else:
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str):
                    continue
                if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
                    continue
                module_stmts.append(node)

    walk_body(tree.body, "", None, True)
    if module_stmts:
        first = min(getattr(s, "lineno", 1) for s in module_stmts)
        last = max(getattr(s, "end_lineno", 1) for s in module_stmts)
        units.append(Unit("<module>", None, module_stmts, None, first, last))
    return units


# ---------------------------------------------------------------- the rule
WORK_TERMS = ("loop_data", "loop_value", "compose_loop", "np_math", "random", "enum", "reduce", "fmt_parse",
              "py_counter")


CONNECT_RE = re.compile(r"^_?(?:connect|install|register|load|bind|capture|entries|retain|init_)\w*$|"
                        r"^_?\w*_(?:connect|connection|entries|install|bindings?|cells|load|loader)$")


def connect_units(units):
    """Quals of the import-time connection units: the module code, the top-level functions it calls or whose name
    says connection (CONNECT_RE), and the private top-level functions those call (round 1: `_routes`, `_hw_cells`,
    `_native_key` run only under a connect function)."""
    tops = {u.qual: u for u in units if u.cls is None and u.qual != "<module>"}
    calls = {}
    for u in units:
        names = set()
        for stmt in u.stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    names.add(sub.func.id)
        calls[u.qual] = names
    connect = {"<module>"} | {q for q in tops if CONNECT_RE.match(q) or q in calls.get("<module>", ())}
    for q, u in tops.items():
        # a decorator that registers and returns what it decorates runs at class definition (round 3)
        args = u.node.args.args
        last = u.node.body[-1] if u.node.body else None
        if args and isinstance(last, ast.Return) and isinstance(last.value, ast.Name) and \
                last.value.id == args[0].arg and args[0].arg in ("method", "func", "fn", "cls", "f", "function"):
            connect.add(q)
    frontier = list(connect)
    while frontier:  # driver-loop: over the module's own functions, a fixed point
        q = frontier.pop()
        for callee in calls.get(q, ()):
            if callee in tops and callee not in connect and callee.startswith("_") and q != "<module>":
                connect.add(callee)
                frontier.append(callee)
    return connect


def native_closure(units, connect):
    """Set the `multi_native` signal: distinct native entries a unit reaches itself plus the same-module functions
    and same-class methods it calls that reach one (round 1: ragged_forward composes three native passes through
    module helpers; _XNeighbors._knn chains two primitive-op methods)."""
    by_qual = {u.qual: u for u in units}
    native = {u.qual for u in units if u.natives and u.qual not in connect}
    # Two levels only: a primitive (one entry call) and a helper over primitives (round 3: deeper propagation made
    # a command-line dispatcher, _verify.cmd_verify, a composition of operations).
    for _ in range(1):  # driver-loop: one extra level over the module's units
        level = set()
        for u in units:
            if u.qual in native or u.qual in connect:
                continue
            if any(c in native for c in _callees(u, by_qual)):
                level.add(u.qual)
        native |= level
    for u in units:
        if u.qual in connect:
            continue
        reached = set(u.natives) | {"call:" + c for c in _callees(u, by_qual) if c in native and c != u.qual}
        if len(reached) >= 2:
            u.signals["multi_native"] = [len(reached), u.lineno]


def _callees(u, by_qual):
    out = [c for c in u.func_calls if c in by_qual and by_qual[c].cls is None]
    if u.cls is not None:
        prefix = u.qual.rsplit(".", 1)[0] + "."
        out += [prefix + m for m in u.self_calls if prefix + m in by_qual]
    return out


#: scikit-learn compatibility and Python mechanics (round 2): its validation for application subclasses, tags,
#: caller-frame tests.
PY_ONLY_FILES = {"_sk_validate.py", "_sklearn_modules.py", "exceptions.py"}
PY_ONLY_NAME_RE = re.compile(r"sklearn|_tags?$|^_?caller_|^_?frame")


def classify(unit, connect=False, rel=""):
    """(class, rule terms) of one unit; `connect`: it is import-time connection code (connect_units)."""
    s = {k: v[0] for k, v in unit.signals.items()}
    g = s.get
    terms = [t for t in WORK_TERMS if g(t, 0) >= 1]
    if g("value_arith", 0) >= 2:
        terms.append("value_arith>=2")
    if g("compose", 0) >= 2:
        terms.append("compose>=2")
    elif g("compose", 0) >= 1 and g("value_arith", 0) >= 1:
        terms.append("compose+arith")
    if g("multi_native", 0) >= 2 and not connect:
        terms.append("multi_native")
    if terms:
        return "WORK", terms
    name = unit.qual.rsplit(".", 1)[-1]
    if name in PY_ONLY_NAMES or (name.startswith("set_") and name.endswith("_request")) or (
            name.startswith("__") and name.endswith("__") and name not in DATA_DUNDERS):
        return "PYTHON-ONLY", ["protocol"]  # round 1: a module __getattr__ (lazy import) was UNSURE
    if (rel in PY_ONLY_FILES or PY_ONLY_NAME_RE.search(name)) and unit.qual != "<module>":
        return "PYTHON-ONLY", ["sklearn-compat"]
    # an entry or binding resolved once and kept (_buffer._native): a cache next to a binding reach, no value signal
    lazy_connection = g("py_cache", 0) and (g("byname", 0) or g("binding", 0)) and not (
        g("value_arith", 0) or g("param_arith", 0) or g("loop_tglue", 0))
    unsure = []
    if g("value_arith", 0) == 1:
        unsure.append("value_arith==1")
    if g("param_arith", 0) >= 1:
        unsure.append("param_arith")
    if g("compose", 0) == 1:
        unsure.append("compose==1")
    for t in ("loop_tglue", "byname", "py_cache", "py_state", "num_table"):  # fmt_io is information (round 2)
        if g(t, 0) >= 1:
            if (connect or lazy_connection) and t in ("byname", "py_cache"):
                continue  # import-time / lazy connection: entries fetched and kept once, the adapter's own wiring
            unsure.append(t)
    if unsure:
        return "UNSURE", unsure
    door = g("door", 0) + g("binding", 0)
    if name == "__init__" and door == 0:
        return "PYTHON-ONLY", ["init-params"]
    if door == 0 and unit.qual != "<module>" and (g("raises", 0) or g("warns", 0)) and not (
            g("loop_glue", 0) or g("loop_handful", 0)):
        return "PYTHON-ONLY", ["validate"]
    return "ADAPTER", (["door"] if door else ["glue"])


# ---------------------------------------------------------------- files
def scope_of(rel):
    if VERIFY_RE.search(rel):
        return "VERIFY"
    if TOOL_RE.search(rel):
        return "TOOL"
    if rel in RUNTIME_FILES:
        return "RUNTIME"
    return "PRODUCT"


def scan_file(args):
    repo, rel = args
    path = os.path.join(repo, PKG, rel)
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    lines = src.splitlines()
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError as exc:
        return [(rel, "<syntax-error>", 1, 1, 0, "UNSURE", [f"syntax {exc.lineno}"], {}, scope_of(rel))]
    doors, dicts = module_info(tree)
    sc = Scanner(doors, dicts)
    rows = []
    scope = scope_of(rel)
    units = collect_units(tree)
    connect = connect_units(units)
    for unit in units:
        sc.scan_unit(unit, unit.qual in connect, scope)
    native_closure(units, connect)
    for unit in units:
        if unit.node is None:
            n = sum(code_lines(lines, getattr(s, "lineno", 1), getattr(s, "end_lineno", 1), None)
                    for s in unit.stmts)
        else:
            n = code_lines(lines, unit.lineno, unit.end, _doc_range(unit.node))
        cls, terms = classify(unit, unit.qual in connect, rel)
        rows.append((rel, unit.qual, unit.lineno, unit.end, n, cls, terms,
                     {k: tuple(v) for k, v in unit.signals.items()}, scope))
    return rows


def package_files(repo):
    base = os.path.join(repo, PKG)
    out = []
    for d, dirs, files in os.walk(base):
        dirs[:] = sorted(x for x in dirs if x not in ("tests", "__pycache__"))
        for f in sorted(files):
            if f.endswith(".py"):
                out.append(os.path.relpath(os.path.join(d, f), base))
    return sorted(out)


# ---------------------------------------------------------------- public names, lanes, core
def public_map(repo):
    """({file: [(line, name, family, kind)]}, {file: majority family})."""
    path = os.path.join(repo, "tools/oracle/endpoint_map.tsv")
    by_file = collections.defaultdict(list)
    if not os.path.exists(path):
        return {}, {}
    with open(path, encoding="utf-8") as fh:
        header = None
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if header is None:
                header = cols
                continue
            row = dict(zip(header, cols))
            at = row.get("defined_at", "")
            if not at.startswith(PKG + "/") or ":" not in at:
                continue
            f, ln = at[len(PKG) + 1:].rsplit(":", 1)
            try:
                by_file[f].append((int(ln), row["name"], row.get("family", "-"), row.get("kind", "")))
            except ValueError:
                continue
    majority = {}
    for f, rows in by_file.items():
        c = collections.Counter(r[2] for r in rows if r[3] != "module")
        if c:
            majority[f] = c.most_common(1)[0][0]
    return by_file, majority


def top_def_lines(repo, rel):
    try:
        with open(os.path.join(repo, PKG, rel), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
    except (SyntaxError, OSError):
        return {}
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = n.lineno
    return out


def attach_public(rows, by_file, majority, defs_by_file):
    """public name and family per row: the class or function defined at that line, else the module's majority."""
    out = []
    for r in rows:
        rel, qual = r[0], r[1]
        top = qual.split(".")[0]
        name, family = "-", majority.get(rel, "(no public name)")
        line = defs_by_file.get(rel, {}).get(top)
        for ln, pub, fam, kind in by_file.get(rel, ()):
            if line is not None and ln == line:
                name, family = pub, fam
                break
        out.append(r + (name, family))
    return out


GENERIC = {"fit", "predict", "transform", "score", "__init__", "__call__", "load", "save", "run", "call", "step",
           "split", "check", "get", "build", "main", "apply", "connect", "forward", "update", "reset", "install",
           "register", "close", "_call", "_fit", "_predict", "_run"}


def lane_index(lanes_dir):
    texts = {}
    if not lanes_dir or not os.path.isdir(lanes_dir):
        return texts
    for f in sorted(os.listdir(lanes_dir)):
        if f.endswith(".md") and not f.startswith("pyout-w6-sweep-python"):
            with open(os.path.join(lanes_dir, f), encoding="utf-8", errors="replace") as fh:
                texts[f[:-3]] = fh.read()
    return texts


def lanes_naming(texts, rel, qual):
    """Briefs / RESULTs that name the function: its module file and its bare name (or its qualified name)."""
    mod = os.path.basename(rel)
    bare = qual.rsplit(".", 1)[-1]
    out = []
    for lane, text in texts.items():
        if mod not in text:
            continue
        if "." in qual and qual in text:
            out.append(lane)
        elif bare not in GENERIC and len(bare) >= 5 and re.search(r"(?<![\w.])" + re.escape(bare) + r"\b", text):
            out.append(lane)
    return out


PY_RE = re.compile(r"^[ \t]*(from|import)[ \t]+((std\.)?python|providers\.python)([.\s]|$)|PythonObject", re.M)
MOJO_DEF = re.compile(r"^\s*(?:def|fn)\s+(\w+)", re.M)


def core_index(repo):
    """{def name: [paths]} over Mojo files that name no Python, outside tests / bench / experiments / docs."""
    idx = collections.defaultdict(list)
    for d, dirs, files in os.walk(repo):
        rel_d = os.path.relpath(d, repo)
        top = rel_d.split(os.sep)[0]
        if top in (".git", "tests", "bench", "experiments", "build", ".pixi", "node_modules", "python", "docs",
                   "checks"):
            dirs[:] = []
            continue
        for f in files:
            if not f.endswith(".mojo"):
                continue
            p = os.path.join(d, f)
            try:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if PY_RE.search(text):
                continue
            for m in MOJO_DEF.finditer(text):
                idx[m.group(1)].append(os.path.relpath(p, repo))
    return idx


def core_hint(idx, qual):
    bare = qual.rsplit(".", 1)[-1].strip("_")
    if not bare or bare in GENERIC or len(bare) < 4:
        return "-"
    hits = sorted(set(idx.get(bare, []) + idx.get("_" + bare, [])))
    if not hits:
        return "-"
    return ";".join(hits[:3]) + (f";+{len(hits) - 3}" if len(hits) > 3 else "")


# ---------------------------------------------------------------- main
def fmt_signals(sig):
    return "; ".join(f"{k} {v[0]}@{v[1]}" for k, v in sig.items())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    ap.add_argument("--tsv", help="write the per-function table here")
    ap.add_argument("--lanes", help="briefs directory: name the briefs / RESULTs that name each WORK function")
    ap.add_argument("--core", action="store_true", help="add Python-free Mojo defs of the same name (WORK rows)")
    ap.add_argument("--summary", action="store_true", help="print the per-scope / class table")
    ap.add_argument("--tables", help="write modules.tsv and families.tsv (units / code lines per class) here")
    ap.add_argument("--integration", help="a ref whose commit the table header names (the integration snapshot)")
    ap.add_argument("--explain", nargs="*", help="FILE[:QUALNAME] ... print each unit's class, terms and signals")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    repo = args.repo
    files = package_files(repo)
    # One process per core over the files: each file is parsed and scanned independently.
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        results = list(ex.map(scan_file, [(repo, f) for f in files], chunksize=8))
        defs = list(ex.map(top_def_lines, [repo] * len(files), files, chunksize=8))
    rows = [r for res in results for r in res]
    by_file, majority = public_map(repo)
    rows = attach_public(rows, by_file, majority, dict(zip(files, defs)))
    if args.explain is not None:
        for spec in args.explain:
            f, _, q = spec.partition(":")
            for r in rows:
                if r[0] == f and (not q or r[1] == q):
                    print(f"{r[0]}:{r[2]}-{r[3]} {r[1]} [{r[8]}] {r[5]} lines={r[4]} terms={','.join(r[6])} :: "
                          f"{fmt_signals(r[7])}")
        return 0
    texts = lane_index(args.lanes) if args.lanes else {}
    idx = core_index(repo) if args.core else {}
    head = os.popen(f"git -C {repo} rev-parse --short=10 HEAD 2>/dev/null").read().strip()
    if args.integration:
        head += " (integration %s)" % os.popen(
            f"git -C {repo} rev-parse --short=10 {args.integration} 2>/dev/null").read().strip()
    if args.tables:
        classes = ("WORK", "UNSURE", "ADAPTER", "PYTHON-ONLY")
        for fname, label, keyf in (("modules.tsv", "module", lambda r: (r[8], r[0])),
                                   ("families.tsv", "family", lambda r: (r[8], r[10]))):
            agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
            for r in rows:
                cell = agg[keyf(r)][r[5]]
                cell[0] += 1
                cell[1] += r[4]
            with open(os.path.join(args.tables, fname), "w", encoding="utf-8") as out:
                out.write(f"# python_package_work_sweep.py at {head}: units / code lines per class\n")
                out.write("scope\t%s\t%s\n" % (label, "\t".join(classes)))
                for key in sorted(agg, key=lambda k: (k[0], -agg[k]["WORK"][1], -agg[k]["UNSURE"][1], k[1])):
                    out.write("%s\t%s\t%s\n" % (key[0], key[1], "\t".join(
                        "%d/%d" % tuple(agg[key][c]) for c in classes)))
    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as out:
            out.write(f"# python_package_work_sweep.py at {head}; {len(files)} files; {len(rows)} units\n")
            out.write("scope\tmodule\tfunction\tline\tend\tcode_lines\tclass\tterms\tpublic\tfamily\tsignals\t"
                      "lanes\tcore\n")
            for r in rows:
                lanes = ",".join(lanes_naming(texts, r[0], r[1])) if (texts and r[5] == "WORK") else "-"
                core = core_hint(idx, r[1]) if (idx and r[5] == "WORK") else "-"
                out.write("\t".join(map(str, (r[8], r[0], r[1], r[2], r[3], r[4], r[5], ",".join(r[6]), r[9],
                                              r[10], fmt_signals(r[7]) or "-", lanes or "-", core))) + "\n")
    if args.summary:
        tot = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            t = tot[(r[8], r[5])]
            t[0] += 1
            t[1] += r[4]
        print(f"# head {head}: {len(files)} files, {len(rows)} units")
        print("scope\tclass\tunits\tcode_lines")
        for k in sorted(tot):
            print(f"{k[0]}\t{k[1]}\t{tot[k][0]}\t{tot[k][1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
