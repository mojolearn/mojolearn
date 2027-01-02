# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PYTHON TYPE STUBS (tools/ops/gen_adapters.py --lang python; called once by python_template.render).

One `.pyi` file per public module of the Python package (python_capi/mojolearn_capi/linear_model.pyi is what a type
checker, an editor or a program reads for `mojolearn.linear_model`), so every public class, method, fitted attribute,
function and constant has its parameter names, kinds, defaults (`= ...`), types and one-line summary in one small text
file. Stub files, not annotations in the generated code: the public modules have no file of their own (the package's
__init__ makes them at import from the tables of _generated_estimators.py and _generated_functions.py), so nothing else
can hold a module's signatures; and an annotation would be evaluated at every import.

TWO SOURCES, each read for what it alone knows:
  - THE NAMES, KINDS AND DEFAULTS of every signature are read from the source the template has just rendered (its syntax
    tree), so a stub cannot say another signature than the def that runs. The module layout is read from that source's
    tables (FUNCTIONS, MODULES, CONSTANTS, OBJECTS, FROZEN), as the package's __init__ reads them.
  - THE TYPES AND THE SUMMARIES come from the call plans (plan.py) through the tables below: one row per value kind,
    element type, output kind, container, reading and answer form.

A KIND WITH NO ROW IS REFUSED (`StubError`, every one of them listed at once), never written as `Any`. Where Python's
answer depends on the arguments, the annotation says so with a named alias of _typing.pyi (`Varies`, `NestedValue`,
`JsonValue`, `SparseAnswer`), each a row here.

The hand-written modules: `_runtime.pyi` (the base classes and the package's own names) and `adapters/max.pyi` are
written by hand beside their module, and tools/tests/test_python_stubs.py compares them with it; adapters/anndata.pyi
and adapters/mudata.pyi are written here, from the same table their functions are made from.

Serial: one walk of two syntax trees (seconds), inside a generator that is serial by nature (gen_adapters.py's note).
"""
import ast
import itertools
import json
import keyword
import re
from pathlib import Path

from adapter_templates import plan
from adapter_templates import python_template as pt
from adapter_templates.summary import summary

PACKAGE = Path(__file__).resolve().parents[3] / pt.MOD


class StubError(ValueError):
    """The kinds, forms or arguments no row of the tables says the type of, one per line."""


# ---- THE TABLES -----------------------------------------------------------------------------------------------------

#: a parameter's value kind (the words of the schema's "value", and the wire kinds of the manifest's "value_kinds")
VALUES = {
    "int": "Int",
    "float": "Float",
    "bool": "bool",
    "str": "str",
    "None": "None",
    "complex": "complex",
    "bytes": "bytes | bytearray | memoryview",
    "tuple": "tuple[Any, ...]",
    "list": "Sequence[Any]",
    "array": "ArrayLike",
    "dict": "Mapping[Any, Any]",
    "estimator": "Estimator",
    "estimator_list": "Sequence[Estimator | tuple[Any, ...] | str | None]",
    "integers": "Sequence[Int]",
    "texts": "Sequence[str]",
    "datetimes": "ArrayLike",
    "callable": "Callable[..., Any]",
    "tensors": "Sequence[TensorLike]",
    "tree": "Sequence[Any] | Mapping[Any, Any]",
    "object": "object",
    "text_column": "Sequence[str]",
}

#: a list parameter's items (plan.LIST_ITEMS): the list's type
LIST_ITEMS = {
    "number": "Sequence[Float]",
    "text": "Sequence[str]",
    "integer_lists": "Sequence[Sequence[Int]]",
    "any": "Sequence[Any]",
}

#: how a parameter's value is read; None: by its value kinds alone
READINGS = {
    "tensor": "TensorLike",
    "tensor_or_number": "TensorLike | Float",
    "held_arrays": "ArrayLike | Iterable[Any]",
    "named_arrays": "Mapping[str, ArrayLike]",
    "param_grid": "Mapping[str, Any] | Sequence[Mapping[str, Any]]",
    "estimator": None,
    "estimator_list": None,
    "cv": None,
    "scorer": None,
    "hook": None,
    "program": None,
    "union": None,
}

#: what a parameter also takes when its entry carries this key
ALSO_TAKES = {
    "callable_by_name": "Callable[..., Any]",
    "type_as_name": "type[Any]",
    "path": "PathLike[str]",
    "bytes": "bytes | bytearray | memoryview",
}

#: one item of a parameter Python takes as *args, by its reading or its value kind
STAR_ITEMS = {
    "tensor": "TensorLike",
    "estimator_list": "Estimator | tuple[Any, ...] | str",
    "list": "Varies",
    "tuple": "Varies",
}

#: the element types an array argument states: each is taken as an array-like (the core admits the dtype)
ARRAY_DTYPES = dict.fromkeys(
    ("F16", "F32", "F64", "BF16", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL", "C64", "C128",
     "DATETIME", "DATETIME_NS", "TEXT", "text", "labels", "SPARSE", "given", "ESTIMATOR"), "ArrayLike")

#: an answered array by its element type ("entry": the function decides it; None: the schema states none)
ANSWER_ARRAYS = dict.fromkeys(
    ("F16", "F32", "F64", "BF16", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL", "C64", "C128",
     "DATETIME", "TEXT", "text", "labels", "given", "entry", "as_item", "dtype", None), "NDArray")
ANSWER_ARRAYS["ESTIMATOR"] = "Varies"

#: an answered number (an output or attribute of no axes) by its element type
ANSWER_NUMBERS = {
    "F16": "float", "F32": "float", "F64": "float", "BF16": "float",
    "I8": "int", "I16": "int", "I32": "int", "I64": "int", "U8": "int", "U16": "int", "U32": "int", "U64": "int",
    "BOOL": "bool", "C64": "complex", "C128": "complex", "TEXT": "str", "text": "str",
    "labels": "Varies", "given": "Varies", "entry": "Varies", "as_item": "Varies", "dtype": "Varies", None: "Varies",
    "ESTIMATOR": "Varies", "DATETIME": "Varies",
}

#: an output or attribute the schema marks "text": what its bytes are read as
TEXTS = {
    "json": "JsonValue",
    "utf8": "str",
    "bool": "Varies",  # (one bool, or a bool array, as the arguments ask)
    "uint8": "NDArray",
    "json_tuple": "tuple[Any, ...]",
}

#: an output's kind; None: by its element type, rank and text ("state": the class its "kind_name" names)
OUTPUTS = {
    "array": None,
    "data": None,
    "container": None,
    "state": None,
    "scalar": "float",
    "int": "int",
    "tensor": None,
    "tensors": None,
    "self": "Self",
    "none": "None",
}

#: a container the core answers: its type over an item's
CONTAINERS = {
    "tuple": "tuple[%s, ...]",
    "list": "list[%s]",
    "ragged": "list[%s]",
    "rows_tuple": "tuple[%s, ...]",
    "mapping": "dict[str, Any]",
    "named": "dict[str, Any]",
    "labels_dict": "dict[Any, Any]",
    "dict": "dict[Any, Any]",
    "csr": "SparseAnswer",
}

#: a container's stated item types
ITEMS = {"int": "int", "float": "float", "bool": "bool", "str": "str", "text": "str"}

#: a method's "python_result": the Python form of its answer
METHOD_RESULTS = {
    "flat_dict": "NestedValue",
    "dict": "dict[str, NDArray]",
    "iter_values": "Iterator[NDArray]",
    "iter_items": "Iterator[tuple[str, NDArray]]",
    "module_values": "Iterator[NDArray]",
    "module_items": "Iterator[tuple[str, NDArray]]",
    "names_dict": "dict[str, NDArray]",
    "names_values": "Iterator[NDArray]",
    "names_items": "Iterator[tuple[str, NDArray]]",
    "list": "list[Any]",
    "lists": "list[list[Any]]",
    "bytes_list": "list[bytes]",
    "text_list": "list[str]",
    "incompatible_keys": "_IncompatibleKeys",
    "bunch": "_Bunch",
}

#: a method's "python_answer" form; None: made from the call's own type (`Stubs.answered`)
ANSWER_FORMS = {
    "self": "Self",
    "none": "None",
    "attribute": None,
    "with_attributes": "Varies",
    "dict_of": "dict[str, Any]",
    "list": "list[Any]",
    "namespace": "SimpleNamespace",
    "node": "_Node",
    "nodes": "list[_Node]",
    "steps": "Iterator[tuple[int, Any]]",
    "torch": "Varies",
}

#: a function's "python_result"
FUNCTION_RESULTS = {"dict": "dict[str, Any]", "namespace": "SimpleNamespace"}

#: an argument or an answer whose form is Python's own layout of several core arguments or outputs
FORMS = {
    "unused": "object",  # (taken and never read, as the reference takes it)
    "input": "ArrayLike",
    "label sets": "Iterable[Iterable[Any]]",
    "flag": "bool",
    "tuple of values": "Sequence[Any] | FittedObject",
    "pair of bounds": "tuple[ArrayLike | None, ArrayLike | None]",
    "array and a list": "tuple[ArrayLike | None, Sequence[ArrayLike]]",
    "tuple of keyword arrays": "ArrayLike | tuple[ArrayLike | None, ...]",
    "named arrays": "Mapping[str, ArrayLike]",
    "named or listed arrays": "Mapping[str, ArrayLike] | Sequence[ArrayLike] | ArrayLike",
    "state dict": "Mapping[str, Any]",
    "record": "Mapping[str, Any]",
    "value object": "FittedObject | Estimator | Sequence[Any]",
    "shards": "Sequence[Sequence[ArrayLike] | None]",
    "any value": "object",
    "layer arguments": "Any",
    "frozen distribution": "_Frozen | ModuleType | FittedObject",
    "source object": "Sequence[Any] | FittedObject",
    "folds": "tuple[NDArray, NDArray]",
    "candidate": "dict[str, Any]",
    "nested dict": "dict[str, Any]",
    "layout rows": "list[tuple[str, tuple[int, ...], str]]",
    "per parameter": "list[dict[str, NDArray]]",
    "state dict answered": "dict[str, Any]",
    "rows of tuples": "list[tuple[Any, ...]]",
    "answer pair": "tuple[NDArray, dict[str, Any]]",
    "gathered": "tuple[Any, ...]",
    "extrapolate": "bool | str | None",
}

#: where each name an annotation uses is imported from ("." first: the package's own module)
IMPORTS = {
    "Any": "typing", "Literal": "typing", "overload": "typing",
    "Callable": "collections.abc", "Iterable": "collections.abc", "Iterator": "collections.abc",
    "Mapping": "collections.abc", "Sequence": "collections.abc",
    "PathLike": "os", "ModuleType": "types", "SimpleNamespace": "types", "Self": "typing_extensions",
    "AnnData": "anndata", "MuData": "mudata",
}
IMPORTS.update(dict.fromkeys(("ArrayLike", "Estimator", "FittedObject", "Float", "Int", "JsonValue", "NDArray",
                              "NestedValue", "SparseAnswer", "TensorLike", "Varies"), "._typing"))
IMPORTS.update(dict.fromkeys(("Array", "_Bunch", "_Estimator", "_FittedObject", "_Frozen", "_FrozenModule",
                              "_Functions", "_IncompatibleKeys", "_Node", "_Record", "_SavedEstimator"), "._runtime"))

#: the builtins an annotation uses: written `builtins.int` where a member or a function of that name is in reach
BUILTINS = frozenset(("bool", "bytearray", "bytes", "complex", "dict", "float", "int", "list", "memoryview", "object",
                      "str", "tuple", "type"))

#: the names the package's __init__ places in a public module by hand (test_python_stubs.py holds them to its text)
RUNTIME_PLACES = {
    "ops": ("SparseTensor", "SessionEstimator"),
    "stats": ("DegenerateDataWarning", "ConstantInputWarning", "NearConstantInputWarning"),
    "stats.qmc": ("QMCEngine",),
    "cluster.hierarchy": ("ClusterWarning",),
    "linalg": ("LinAlgWarning",),
    "integrate": ("IntegrationWarning", "ODEintWarning"),
    "io": ("MatWriteWarning",),
    "io.wavfile": ("WavFileWarning",),
    "optimize": ("OptimizeWarning",),
    "signal": ("BadCoefficients",),
    "sparse": ("SparseWarning", "SparseEfficiencyWarning"),
    "sparse.linalg": ("MatrixRankWarning",),
}

#: what every estimator has (python_capi/mojolearn_capi/_runtime.pyi `_Estimator`): a class's own form of one overrides it
RUNTIME_MEMBERS = frozenset(pt.RUNTIME_METHODS)

#: the members of a tuple a result's field may share its name with
TUPLE_MEMBERS = frozenset(("count", "index"))

#: a def whose answer's form follows its arguments is written as one overload a form, up to this many (three yes-or-no
#: arguments, as numpy.unique's); above it, the form of its defaults and one def for every other call
FORMS_MOST = 8

#: the dunder methods written into a stub (any other is Python's own business)
DUNDERS = frozenset(("__init__", "__call__", "__len__", "__iter__", "__getitem__", "__setitem__", "__contains__", "__eq__",
                     "__hash__", "__add__", "__mul__", "__pow__", "__sub__", "__truediv__", "__matmul__", "__neg__",
                     "__abs__", "__radd__", "__rmul__", "__rpow__", "__rsub__", "__rtruediv__", "__rmatmul__"))

#: the text of _typing.pyi below its head
TYPING = '''"""The types Mojolearn's public signatures are written with. For type checkers: there is no such module at run time, so
import from it under `if typing.TYPE_CHECKING:`."""
from collections.abc import Sequence
from typing import Any, Protocol, TypeAlias

import numpy
import numpy.typing

from ._runtime import Array, DLPackTensor, _Estimator, _FittedObject, _Frozen


class SupportsArray(Protocol):
    """An object NumPy reads as an array (a pandas column, a PyTorch tensor in host memory)."""

    def __array__(self, *args: Any, **kwargs: Any) -> Any: ...


class SupportsDLPack(Protocol):
    """An array or tensor of another library, on the host or the GPU, handed over through DLPack."""

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any: ...


class SupportsArrowArray(Protocol):
    """An Arrow array or record batch, through Arrow's C interface."""

    def __arrow_c_array__(self, *args: Any, **kwargs: Any) -> Any: ...


class SupportsArrowStream(Protocol):
    """An Arrow table or a data frame, through Arrow's C stream interface."""

    def __arrow_c_stream__(self, *args: Any, **kwargs: Any) -> Any: ...


class SupportsSparse(Protocol):
    """A sparse matrix with SciPy's attributes."""

    @property
    def nnz(self) -> Any: ...
    @property
    def shape(self) -> Any: ...


#: a whole number, Python's or NumPy's
Int: TypeAlias = int | numpy.integer[Any]
#: a number, Python's or NumPy's
Float: TypeAlias = float | numpy.floating[Any] | numpy.integer[Any]
#: what an array argument takes: arrays, nested sequences of numbers, tensors of other libraries, sparse matrices,
#: tables, and Mojolearn's own objects that stand for an array
ArrayLike: TypeAlias = (
    numpy.typing.ArrayLike | Array | DLPackTensor | SupportsArray | SupportsDLPack | SupportsArrowArray
    | SupportsArrowStream | SupportsSparse | _FittedObject | _Frozen | Sequence[Any]
)
#: an answered array: a NumPy array. (`mojolearn.Array` when NumPy is not installed; an array of the first argument's own
#: library when that is a PyTorch, CuPy, JAX, TensorFlow or MAX one.)
NDArray: TypeAlias = numpy.ndarray[Any, Any]
#: an estimator, splitter, kernel or any other object of Mojolearn made with parameters
Estimator: TypeAlias = _Estimator
#: an object that holds what a fit answered (`interpolate.CubicSpline`)
FittedObject: TypeAlias = _FittedObject
#: a tensor of an `ops.Session` (an `ops.Tensor` is the session's int handle)
TensorLike: TypeAlias = int
#: a sparse answer: SciPy's CSR matrix when SciPy is imported, else a record of its parts
SparseAnswer: TypeAlias = Any
#: a JSON document as Python values
JsonValue: TypeAlias = Any
#: dicts, lists and tuples of arrays and values, nested as the documentation of the name says
NestedValue: TypeAlias = Any
#: a value whose type depends on the arguments, as the documentation of the name says
Varies: TypeAlias = Any
'''

# ---- annotations as text --------------------------------------------------------------------------------------------


def parts(annotation):
    """The members of a union's text (`Int | tuple[Int | None, ...]`: two)."""
    out, depth, start, quoted = [], 0, 0, False
    for k, c in enumerate(annotation):
        if quoted:
            if c == '"' and annotation[k - 1] != "\\":
                quoted = False
        elif c == '"':
            quoted = True
        elif c in "[(":
            depth += 1
        elif c in "])":
            depth -= 1
        elif c == "|" and depth == 0:
            out.append(annotation[start:k].strip())
            start = k + 1
    return out + [annotation[start:].strip()]


def union(*annotations):
    """One union of several, each member once, None last."""
    found = []
    for annotation in annotations:
        for part in parts(annotation):
            if part not in found:
                found.append(part)
    if "object" in found:
        return "object"
    if "None" in found:
        found = [x for x in found if x != "None"] + ["None"]
    return " | ".join(found)


def optional(annotation):
    return annotation if annotation in ("Any", "Varies", "object") else union(annotation, "None")


def literal(choices):
    return "Literal[%s]" % ", ".join(repr(c) if isinstance(c, bool) else json.dumps(c) for c in choices)


_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|@[^@]+@|[A-Za-z_]\w*')


class File:
    """One `.pyi` file: its definitions, the names other modules lend it and the imports its annotations need."""

    def __init__(self, module, path, depth, doc, own=()):
        self.module = module  # ("" the package itself)
        self.path = path  # relative to the package's directory
        self.dots = "." * (depth + 1)  # the package itself, seen from this file
        self.doc = doc
        self.own = set(own)
        self.lines = []
        self.helpers = {}  # {name: lines}: the classes of the answers of several outputs
        self.lent = []  # [(module, name, public name)]
        self.children = []
        self.needs = {}  # {module: {(name, name here)}}

    def need(self, module, name, here=None):
        at = self.dots + module[1:] if module.startswith(".") else module
        self.needs.setdefault(at, set()).add((name, here or name))
        return here or name

    def text(self):
        out = ["# SPDX-License-Identifier: Apache-2.0", pt.HEAD, '"""%s"""' % self.doc]
        for name in sorted(n for m, ns in self.needs.items() if m == "builtins" for n, _ in ns):
            out.append("import %s" % name)
        for module in sorted((m for m in self.needs if m != "builtins"), key=lambda m: (m.startswith("."), m)):
            out.append("from %s import %s" % (module, ", ".join(
                name if name == here else "%s as %s" % (name, here) for name, here in sorted(self.needs[module]))))
        for child in self.children:
            out.append("from . import %s as %s" % (child, child))
        # (another name for it here than there is public by __all__, below)
        for module, name, public in sorted(self.lent):
            out.append("from %s import %s as %s" % (self.dots + module[1:], name, public))
        out.append("")
        if self.own:
            out += ["__all__ = [", *("    %r," % n for n in sorted(self.own)), "]", ""]
        for name in sorted(self.helpers):
            out += self.helpers[name] + [""]
        return "\n".join(out + self.lines).rstrip("\n") + "\n"


# ---- the generated source, read -------------------------------------------------------------------------------------


def _bodies(tree):
    """({name: the last class or def of that name}, {name: the value of the last assignment}) of a module or a class."""
    defs, values = {}, {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defs[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            values[node.targets[0].id] = node.value
    return defs, values


def _table(values, name):
    """{module: {public name: its node}} of a generated table of tables; {} when the file has none."""
    node = values.get(name)
    if node is None:
        return {}
    return {k.value: {n.value: v for n, v in zip(row.keys, row.values)} for k, row in zip(node.keys, node.values)}


def _called(node):
    """The name of the function a call node calls, or None."""
    return node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else None


def package_names(init_text):
    """(the runtime's names at the top of the package, the names of `mojolearn.exceptions`) from __init__.py's own
    `_public` and `exceptions.__all__`."""
    top, exceptions = [], []
    for node in ast.walk(ast.parse(init_text)):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
            target = node.targets[0]
        elif isinstance(node, ast.AugAssign) and isinstance(node.value, ast.List):
            target = node.target
        else:
            continue
        names = [x.value for x in node.value.elts if isinstance(x, ast.Constant)]
        if isinstance(target, ast.Name) and target.id == "_public":
            top += names
        elif isinstance(target, ast.Attribute) and target.attr == "__all__" and isinstance(target.value, ast.Name) \
                and target.value.id == "exceptions":
            exceptions += names
    return top, exceptions


def exception_modules(runtime_text):
    """The runtime's table of the refusal classes and the public modules each is also in."""
    _, values = _bodies(ast.parse(runtime_text))
    return ast.literal_eval(values["EXCEPTION_MODULES"])


# ---- the writer -----------------------------------------------------------------------------------------------------


class Stubs:
    """The stubs of one package: `files()` answers {path relative to the package: text}."""

    def __init__(self, plans, sources, tables=None, init_text=None, runtime_text=None):
        self.plans = plans
        self.tables = tables or {}
        self.unknown = []
        self.estimators, _ = pt.python_offered(plans)
        self.by_name = {e["name"]: e for e in self.estimators}
        self.functions, _ = pt.python_functions(plans, pt.package_names(self.estimators))
        def_names = pt.function_def_names(self.functions)
        self.function_of = {def_names[f["path"]]: f for f in self.functions}
        self.def_of = def_names
        self.edefs, self.evalues = _bodies(ast.parse(sources["estimators"]))
        self.fdefs, self.fvalues = _bodies(ast.parse(sources["functions"]))
        _, cvalues = _bodies(ast.parse(sources["constants"]))
        self.objects = plan.objects(self.functions)
        self.object_rows = {(o["module"], o["name"]): o for o in self.objects}
        self.frozen = plan.frozen_modules(self.functions)
        self.records = {}  # {class name: {"fields": {name: type}, "methods": set, "doc": text}}
        self.homes = {}  # {key: (module, name)}: where each class an annotation names is defined
        init_text = init_text if init_text is not None else (PACKAGE / "__init__.py").read_text(encoding="utf-8")
        runtime_text = runtime_text if runtime_text is not None else (PACKAGE / "_runtime.py").read_text(encoding="utf-8")
        self.object_answers = plan.object_answers(self.functions)
        # {(module, name): the argument that also takes a frozen distribution}
        self.taken_frozen = {(law["object"]["module"], law["object"]["name"]): law["text"]
                             for law in plan.frozen_laws(self.functions).values()}
        self.top, self.exception_names = package_names(init_text)
        refusals = exception_modules(runtime_text)
        self.exception_names += [n for n in refusals if n not in self.exception_names]
        self._lay_out(cvalues, refusals)

    def refuse(self, where, what):
        self.unknown.append("%s: %s" % (where, what))
        return "object"

    def row(self, table, name, kind, where):
        """The table's row for `kind`; a kind it has no row for is refused."""
        if kind not in table:
            return self.refuse(where, "%s has no row for %r" % (name, kind))
        return table[kind]

    # ---- the layout

    def _lay_out(self, cvalues, refusals):
        """`places` {module: {public name: (kind, reference)}} as the package's __init__ lays them out, `homes`."""
        self.places = {"": {}}
        place = self.places.setdefault
        self.modules = ast.literal_eval(self.evalues["MODULES"]) if "MODULES" in self.evalues else {}
        for module, names in _table(self.fvalues, "FUNCTIONS").items():
            for name, node in names.items():
                if _called(node) == "_record_class":
                    place(module, {})[name] = ("record", name)
                    self.homes.setdefault("R:" + name, (module, name))
                else:
                    place(module, {})[name] = ("function", node.id)
        for module, names in _table(cvalues, "CONSTANTS").items():
            for name, node in names.items():
                place(module, {})[name] = ("constant", node)
        for module, names in self.modules.items():
            for name in names:
                place(module, {})[name] = ("estimator", name)
        for table in ("ESTIMATORS", "PUBLIC_DEFS"):
            for name in ast.literal_eval(self.evalues[table]) if table in self.evalues else ():
                self.places[""][name] = ("estimator", name)
        self.estimator_home = {}
        for e in self.estimators:
            self._home(e["name"], list(e.get("modules") or ()))
            beside = [c["ctor_name"] for c in e.get("maker_defs") or ()]
            beside += [m["python_function"] for m in e["offered_methods"] if m.get("python_function")]
            beside += [a["compose"]["class"] for a in e["offered_attributes"] if (a["compose"] or {}).get("class")]
            beside += [t for t in ((e.get("python_tensor_class") or {}).get("name"),
                                   (e.get("result_class") or {}).get("name"), e.get("py_def")) if t]
            for name in beside:
                if name in self.edefs or name in self.evalues:
                    self._home(name, list(e.get("modules") or ()))
        for name, node in self.evalues.items():
            if _called(node) == "_record_class" and name in self.estimator_home:
                self.homes.setdefault("R:" + name, (self.estimator_home[name], name))
        for module, names in _table(self.fvalues, "OBJECTS").items():
            for name, node in names.items():
                place(module, {})[name] = ("object", node.id)
                self.homes["O:%s.%s" % (module, name)] = (module, name)
        for table, kind in (("FAMILIES", "family"), ("FAMILY_TESTS", "family_test")):  # (an object's base class, and its tests)
            for module, names in _table(self.fvalues, table).items():
                for name, node in names.items():
                    place(module, {})[name] = (kind, ast.literal_eval(node))
        for module, names in RUNTIME_PLACES.items():
            if module in self.places:
                self.places[module].update((n, ("runtime", n)) for n in names)
        for name, modules in refusals.items():
            self.places[""][name] = ("runtime", name)
            for module in modules:
                place(module, {})[name] = ("runtime", name)
        for name in self.top:
            if name != "__version__":
                self.places[""][name] = ("runtime", name)
        for module in list(self.places):  # (a module's parents are modules too)
            words = module.split(".")
            for k in range(1, len(words)):
                place(".".join(words[:k]), {})

    def _home(self, name, preferred):
        """The module a class or def of _generated_estimators.py is written in: the first of its estimator's modules
        that holds it, else the first module that does, else the package itself."""
        holding = [m for m in preferred if name in self.modules.get(m, ())]
        holding += sorted(m for m, names in self.modules.items() if name in names)
        if name in self.estimator_home:
            return
        self.estimator_home[name] = holding[0] if holding else ""
        self.homes["C:" + name] = (self.estimator_home[name], name)

    def children(self, module):
        lead = module + "." if module else ""
        return sorted({m[len(lead):].split(".")[0] for m in self.places if m and m.startswith(lead)})

    # ---- writing an annotation into a file

    def write(self, file, annotation, members=frozenset()):
        """`annotation` as text of `file`: a class's reference `@key@` its name there, every name imported, a builtin or
        an imported name that a member or a public name hides written so that it is not."""
        hidden = members | file.own

        def one(found):
            word = found.group(0)
            if word[0] == '"' or word in ("None", "True", "False"):
                return word
            if word[0] == "@":
                key = word[1:-1]
                if key.startswith("="):
                    return key[1:]
                module, name = self.homes[key]
                if module == file.module:
                    return name
                return file.need("." + module, name,
                                 "_%s_" % name.lstrip("_") if name in hidden or name.startswith("_") else None)
            if word in BUILTINS:
                if word not in hidden:
                    return word
                file.need("builtins", "builtins")
                return "builtins." + word
            if word not in IMPORTS:
                raise StubError("python_stubs: the annotation %r names %s, which IMPORTS does not say the place of"
                                % (annotation, word))
            return file.need(IMPORTS[word], word, "_%s_" % word.lstrip("_") if word in hidden else None)
        return _TOKEN.sub(one, annotation)

    def state(self, name):
        """The class of a native state the schema names, or any estimator."""
        return "@C:%s@" % name if name in self.by_name else "Estimator"

    # ---- the types of arguments

    def value_type(self, p, where):
        """A parameter's type: its reading's row or its value kinds' rows, a text's allowed words as Literal."""
        where = "%s %s" % (where, p["name"])
        kinds = [k.strip() for k in (p.get("value") or "").split("|")]
        named = self.row(READINGS, "READINGS", p["reading"], where) if p.get("reading") is not None else None
        if named is not None:
            found = [named]
            if p.get("reading") == "tensor" and (p.get("list") or "list" in kinds):
                found.append("Sequence[TensorLike]")
            if "None" in kinds or p.get("none") is True:
                found.append("None")
        else:
            found = []
            for kind in kinds:
                if kind == "str" and p.get("choices"):
                    continue
                if kind == "list" and p.get("items") is not None:
                    found.append(self.row(LIST_ITEMS, "LIST_ITEMS", p["items"], where))
                elif kind == "list" and p.get("tuple_texts"):
                    found.append("Sequence[tuple[Any, ...]]")
                else:
                    found.append(self.row(VALUES, "VALUES", kind, where))
            if p.get("choices"):
                found.insert(0, literal(p["choices"]))
        found += [also for key, also in ALSO_TAKES.items() if p.get(key)]
        if p.get("default") is None and not p.get("required") and not p.get("has_default_number") \
                and not isinstance(p.get("default_python"), str):
            found.append("None")
        return union(*found)

    def star_type(self, p, where):
        """The type of one item of a parameter Python takes as *args."""
        kinds = (p.get("value") or "").split("|")
        for kind in [p.get("reading"), *kinds]:
            if kind in STAR_ITEMS:
                return STAR_ITEMS[kind]
        return self.refuse("%s %s" % (where, p["name"]), "STAR_ITEMS has no row for %r" % p.get("value"))

    def array_type(self, a, where):
        """An array argument's type."""
        where = "%s %s" % (where, a["name"])
        found = "ArrayLike"
        for dtype in a.get("dtypes") or ():
            found = self.row(ARRAY_DTYPES, "ARRAY_DTYPES", dtype, where)
        if isinstance(a.get("python_shards"), dict):
            found = FORMS["shards"]
        elif a.get("named"):
            found = "Mapping[str, %s]" % found
        elif a.get("or_array"):
            found = "%s | tuple[%s, ...]" % (found, found)
        elif a.get("python_one_alone"):
            found = "Sequence[%s] | %s" % (found, found)  # (SciPy's args: one value alone is its one item)
        elif a.get("list"):
            found = "Sequence[%s]" % found
        if a.get("from_result"):
            found = union(found, FORMS["record"])
        if a.get("as_bytes"):
            found = union(found, VALUES["bytes"])
        return optional(found) if a.get("optional") else found

    def param_types(self, params, where, star=None):
        return {p["name"]: self.star_type(p, where) if p["name"] == star else self.value_type(p, where) for p in params}

    def construct_types(self, e):
        """{argument: type} of a constructor (a class's, a named one's, a maker's)."""
        star = e.get("varargs") if isinstance(e.get("varargs"), str) else None
        types = self.param_types(e["params"], e["name"], star)
        if e.get("construct_input"):
            types[e["construct_input"]] = FORMS["input"]
        return types

    def method_types(self, e, m):
        """{argument: type} of a method, for every form the template lays one out in."""
        where = "%s.%s" % (e["name"], m["name"])
        types = {n: FORMS["unused"] for n in list(pt.unused(m)) + list(pt.positional_order(m))}
        for i in m["inputs"]:
            found = optional(FORMS["input"]) if i.get("optional") else FORMS["input"]
            types.update((n, found) for n in pt.input_python_names(m, i["name"]))
        types.update((n, FORMS["unused"]) for n in dict(m["ragged_items"]).values())
        types.update((n, optional(FORMS["input"])) for n in pt.aliases(m))
        for a in m.get("arrays") or ():
            if a.get("held") or a.get("held_by"):
                continue
            found = self.array_type(a, where)
            if a.get("variadic") and a["name"] in (m.get("python_positional") or ()):
                found = "Sequence[Sequence[ArrayLike]]" if a.get("python_nested") else "Sequence[ArrayLike]"
                found = optional(found) if a.get("optional") else found
            elif a.get("variadic") and a["name"] in pt.fit_keyword_arrays(m):
                found = optional("Sequence[ArrayLike]")
            types[a["name"]] = found
        star = m.get("varargs") if isinstance(m.get("varargs"), str) else None
        for p in m.get("params") or ():
            found = self.star_type(p, where) if p["name"] == star else self.value_type(p, where)
            if p.get("form_of"):  # (the tensor form of an argument whose array form is the array of that name)
                types[p["form_of"]] = union(types.get(p["form_of"], FORMS["input"]), found)
            if p.get("python_dict_flatten"):
                found = union(found, FORMS["state dict"])
            types[p["name"]] = found
        for a in m.get("arrays") or ():
            if a.get("form_of") in types:  # (the bytes form of a parameter)
                types[a["form_of"]] = union(types[a["form_of"]], FORMS["input"])
        for name, _method, _returns in m["flags"]:
            types.setdefault(name, FORMS["flag"])
        for name in m.get("python_tuple_keyword") or {}:
            types[name] = optional(FORMS["tuple of keyword arrays"])
        if m.get("arrays_named") and not pt.dict_of_params(m) and not pt.flattened(m):
            name = pt.dict_argument(m)
            both = len(m["arrays"]) == 1 and m["arrays"][0].get("variadic")
            form = FORMS["named or listed arrays" if both else "named arrays"]
            types[name] = union(types[name], form) if name in types else form
        if m.get("dict_keywords") and m.get("python_dict_keyword"):
            types[m["python_dict_keyword"]] = FORMS["state dict"]
        if pt.state_dict_in(m):
            types[m["python_state_dict"]["text"]] = FORMS["state dict"]
        for item in m.get("python_block_keywords") or ():
            found = "Sequence[ArrayLike]" if item.get("list") else FORMS["input"]
            types[item["name"]] = found if item.get("required") else optional(found)
        if m.get("label_sets"):
            types["y"] = FORMS["label sets"]
        if m.get("python_layer_args"):  # (add(kind, *args, **kwargs): the arguments of the layer method it names)
            types["args"] = FORMS["layer arguments"]
        return types

    def function_types(self, f):
        """{argument: type} of a function, for every form the template lays one out in."""
        where = f["path"]
        types = {a["name"]: self.array_type(a, where) for a in f["arrays"]}
        types.update(self.param_types(f["params"], where))
        types.update((p["name"], optional("NDArray")) for p in f["params"] if p.get("dst_of"))
        for a in f["arrays"]:
            if a.get("part_of") in types:
                types[a["part_of"]] = union(types[a["part_of"]], FORMS["record"])
        if pt.star_list(f):
            types[pt.star_list(f)] = FORMS["input"]
        listed = {a["name"] for a in f["arrays"] if a.get("list")}
        for name, two in (f.get("python_pair") or {}).items():  # (audit w1391: tensor's (weights, factors))
            types[name] = FORMS["array and a list"] if two[1] in listed else optional(FORMS["pair of bounds"])
        for a in list(f["arrays"]) + list(f["params"]):
            held = a.get("python_tuple")
            if isinstance(held, dict):
                alone = held.get("alone") in (True, "each")
                types[held["param"]] = union(types.get(held["param"], FORMS["tuple of values"]),
                                             FORMS["tuple of values"], *([FORMS["input"]] if alone else []))
                if a in f["params"] and held.get("alone") == "each":  # (None: none of the values, `_end_of`)
                    types[held["param"]] = optional(types[held["param"]])
        for name in f.get("python_given") or {}:
            types[name] = union(types.get(name, FORMS["value object"]), "str" if "text" in f["python_given"][name]
                                else FORMS["value object"])
        if isinstance(f.get("python_unpack"), dict):
            name = f["python_unpack"]["param"]
            types[name] = union(types[name], "tuple[Any, ...]")
        if isinstance(f.get("python_held"), dict):
            name = f["python_held"]["param"]
            types[name] = union(types[name], FORMS["any value"])
        if isinstance(f.get("python_carry"), dict):
            name = f["python_carry"]["param"]
            types[name] = union(types[name], "list[Any]")
        if isinstance(f.get("python_dict_data"), dict):
            name = f["python_dict_data"]["array"]
            types[name] = union(types[name], FORMS["named arrays"])
        if f.get("python_frame"):
            for key in ("columns", "dtypes"):
                name = f["python_frame"][key]
                types[name] = union(types.get(name, FORMS["input"]), FORMS["any value"])
        if f.get("tree_filled"):
            types[f["tree_filled"][0]] = FORMS["any value"]
        taken = self.taken_frozen.get((f["module"], f["name"]))
        if taken:
            types[taken] = union(types[taken], FORMS["frozen distribution"])
        return types

    # ---- the types of answers

    def number_or_array(self, x, where):
        """An output's or attribute's plain type: its text form, a number when it has no axis, else an array."""
        if x.get("text"):
            return self.row(TEXTS, "TEXTS", x["text"], where)
        dtype = x.get("as") or x.get("dtype")
        if x.get("rank") in (0, [0, 0]) or x.get("shape") == "scalar":
            return self.row(ANSWER_NUMBERS, "ANSWER_NUMBERS", dtype, where)
        return self.row(ANSWER_ARRAYS, "ANSWER_ARRAYS", dtype, where)

    def container(self, x, where):
        """A container's type over its stated item types (else its arrays, or numbers of its element type)."""
        form = self.row(CONTAINERS, "CONTAINERS", x["container"], where)
        if "%s" not in form:
            return form
        items = [self.row(ITEMS, "ITEMS", i, where) for i in x.get("item_types") or ()]
        if not items:
            dtype = x.get("as") or x.get("dtype")
            items = ["NDArray" if x.get("list") or (x.get("rank") or 0) not in (0, 1)
                     else self.row(ANSWER_NUMBERS, "ANSWER_NUMBERS", dtype, where)]
        if len(items) > 1:
            whole = "tuple[%s]" % ", ".join(items)
            return form % whole if x.get("container_rows") else whole
        return form % (form % items[0]) if x.get("container_rows") else form % items[0]

    def tensor(self, e):
        name = (e.get("python_tensor_class") or {}).get("name") if e else None
        return "@C:%s@" % name if name and "C:" + name in self.homes else "int"

    def output_type(self, o, where, owner=None):
        """One output's type."""
        where = "%s output %s" % (where, o["name"])
        found = self.row(OUTPUTS, "OUTPUTS", o["kind_word"], where)
        if o["kind_word"] == "tensor":
            return self.tensor(owner)
        if o["kind_word"] == "tensors":
            return "list[%s]" % self.tensor(owner)
        if o["kind_word"] == "state":
            return self.state(o.get("kind_name"))
        if o["kind_word"] == "scalar" and (o.get("text") == "bool" or o.get("dtype")):
            found = "bool" if o.get("text") == "bool" else self.row(ANSWER_NUMBERS, "ANSWER_NUMBERS", o["dtype"], where)
        if o.get("handle_family"):
            return "Estimator | None"
        if o.get("state_family"):
            return "Estimator" if o.get("python_one") else "list[Estimator | None]"
        if found is not None:
            return found
        if o.get("sparse"):
            return "SparseAnswer"
        if o.get("python_namedtuple"):
            return "tuple[Any, ...]"
        if o.get("container"):
            return self.container(o, where)
        if o.get("core_nested") and not (o.get("split_by") or o.get("list") or o.get("per_item")):
            return "NestedValue"
        if o.get("split_by") or o.get("list") or o.get("per_item"):
            return "list[%s]" % self.row(ANSWER_ARRAYS, "ANSWER_ARRAYS", o.get("dtype"), where)
        return self.number_or_array(o, where)

    @staticmethod
    def conditional(o):
        """Whether an output exists for some arguments only."""
        return bool(o.get("conditional") or o.get("when") or o.get("entry_omits") or o.get("absent_when_empty"))

    @staticmethod
    def present(outs, chosen):
        """The outputs that exist when each argument of `chosen` has one of its values there, with no condition on such
        an argument left on them."""
        found = []
        for o in outs:
            rule = o.get("exists_for")
            if rule and rule["param"] in chosen:
                if chosen[rule["param"]][0] not in rule["values"]:
                    continue
                o = dict(o, when=False, conditional=False, exists_for=None)
            found.append(o)
        return found

    @staticmethod
    def asked(node, params, outs):
        """[(argument, its values in groups, its default)]: the def's yes-or-no and enumerated arguments that decide which
        outputs exist (plan "exists_for"); the values of a group give the same outputs."""
        taken = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
        by_name = {p["name"]: p for p in params if p["name"] in taken}
        rules = {}
        for o in outs:
            rule = o.get("exists_for")
            if rule and rule["param"] in by_name:
                rules.setdefault(rule["param"], []).append(rule["values"])
        found = []
        for name, sets in rules.items():
            default = by_name[name].get("default")
            values = (False, True) if isinstance(default, bool) else by_name[name].get("choices") or ()
            if default not in values:
                continue
            groups = {}
            for v in values:
                groups.setdefault(tuple(v in s for s in sets), []).append(v)
            found.append((name, [tuple(g) for g in groups.values()], default))
        return found

    def forms_of(self, node, params, outs, answer_of):
        """The forms a def's answer has: ([({argument: its type there}, the arguments that must be given, the answer)],
        the answer when a yes-or-no argument's value is known at run time only, or None). `answer_of({argument:
        values})` says one form's answer. One row and None: one form."""
        asked = self.asked(node, params, outs)
        if not asked:
            return [({}, (), answer_of({}))], None
        chosen = [dict(zip([n for n, _, _ in asked], groups)) for groups in itertools.product(*(g for _, g, _ in asked))]
        made = [(values, answer_of(values)) for values in chosen]
        if len({answer for _, answer in made}) == 1:
            return [({}, (), made[0][1])], None
        rest = union(*(a for _, a in made)) if any(isinstance(d, bool) for _, _, d in asked) else None
        if len(made) > FORMS_MOST:
            made = [(values, a) for values, a in made if all(d in values[n] for n, _, d in asked)]
            rest = "Varies"
        return [({n: literal(g) for n, g in values.items()}, {n for n, _, d in asked if d not in values[n]}, answer)
                for values, answer in made], rest

    def method_forms(self, file, e, m, node):
        """`forms_of` a method, whose flags (`predict(X, return_std=True)`) may each answer another method's outputs."""
        params = {p["name"]: p for p in m.get("params") or ()}
        if not m["flags"]:
            return self.forms_of(node, params.values(), m.get("outputs") or (),
                                 lambda chosen: self.method_answer(file, e, m, chosen))
        where = "%s.%s" % (e["name"], m["name"])
        base = self.method_answer(file, e, m, {})
        targets = {x["name"]: x for x in e["offered_methods"]}
        found = []
        for name, method, returns in m["flags"]:
            if method not in targets:
                continue  # (refused by the core in its words)
            by = {o["name"]: self.output_type(o, where, e) for o in targets[method].get("outputs") or ()}
            typed = [by.get(n, "Varies") for n in returns]
            # (runtime `_flag`: a forecaster's bounds are one dict, one output is itself)
            answer = "dict[str, NDArray]" if "lo" in returns else typed[0] if len(typed) == 1 else "tuple[%s]" % ", ".join(typed)
            found.append((name, params[name].get("default") if name in params else False, answer))
        if all(answer == base for _, _, answer in found):
            return [({}, (), base)], None
        if len({method for _, method, _ in m["flags"]}) < len(m["flags"]) or any(d not in (False, None) for _, d, _ in found):
            return [({}, (), union(base, "Varies"))], None  # (two flags of one method: no value of one says the form)
        off = {name: "None" if default is None else literal([False]) for name, default, _ in found}
        rows = [(off, (), base)]
        for name, default, answer in found:
            on = literal([True]) if default is not None else union(*(
                x for x in parts(self.value_type(params[name], where)) if x != "None"))
            rows.append((dict(off, **{name: on}), {name}, answer))
        return rows, union(base, *(answer for _, _, answer in found))

    def tuple_class(self, file, name, items, more=(), methods=(), listed=False):
        """The class of an answer of several outputs that are items of a tuple and attributes too: written once into
        `file`; its reference. `listed`: the one output is a list, and the class that list with methods (lane w1362)."""
        name = "_" + name.strip("_")
        if name not in file.helpers:
            members = frozenset(n for n, _ in [*items, *more]) | frozenset(methods)
            base = items[0][1] if listed else "tuple[%s]" % ", ".join(t for _, t in items)
            lines = ["class %s(%s):" % (name, self.write(file, base))]
            for n, t in [*items, *more]:
                if keyword.iskeyword(n) or not n.isidentifier():
                    continue
                lines.append("    %s: %s%s" % (n, self.write(file, t, members),
                                               "  # type: ignore[assignment]" if n in TUPLE_MEMBERS else ""))
            lines += self.answer_methods(file, methods, members)
            if len(lines) == 1:
                # no output's name is a Python name (a block's state_dict: "q_proj.weight"): items alone, no attribute
                lines[0] += " ..."
            file.helpers[name] = lines
        return "@=%s@" % name

    def answer_methods(self, file, methods, members):
        """The methods a result has that call the core again, whose arguments and answer its documentation states."""
        return ["    def %s(self, *args: %s, **kwargs: %s) -> %s: ..." % (
            (n,) + (self.write(file, "Any", members),) * 2 + (self.write(file, "Varies", members),)) for n in methods]

    def record(self, name, module, fields, methods=(), doc=""):
        """The result class `name` with these fields added to what other functions answer it with; its reference. A
        class no public module holds is written beside its function under a private name."""
        self.homes.setdefault("R:" + name, (module, "_" + name))
        row = self.records.setdefault(name, {"fields": {}, "methods": set(), "doc": ""})
        for n, t in fields:
            row["fields"][n] = t if row["fields"].get(n, t) == t else "Varies"
        row["methods"].update(methods)
        row["doc"] = row["doc"] or doc
        return "@R:%s@" % name

    def several(self, file, name, typed, open_):
        """Several outputs of a method: a tuple whose items have names; `open_`: some exist for some arguments only."""
        found = self.tuple_class(file, name, typed)
        return union(found, "Varies") if open_ else found

    def rows_type(self, m, where):
        """A method's one array of rows."""
        found = self.row(ANSWER_ARRAYS, "ANSWER_ARRAYS", m["output"].get("dtype"), where)
        if (m.get("sparse") or {}).get("output", "dense") not in ("dense", None):
            found = union(found, "SparseAnswer")
        if plan.list_form(m):
            found = union(found, "Varies")  # (a list of one array per output of a fit on several)
        return found

    def method_answer(self, file, e, m, chosen=None):
        """What a method answers; `chosen` {argument: values} for one form of a call (`method_forms`), None for any."""
        where = "%s.%s" % (e["name"], m["name"])
        form = pt.method_form(m)
        outs = self.present(m.get("outputs") or [], chosen or {})
        some_gone = len(outs) < len(m.get("outputs") or [])
        output = m["output"]["form"]
        helper = "%s_%s" % (e["name"], pt.def_name(m))
        by_attribute = {a["name"]: a for a in e["attributes"]}
        if m.get("result_object"):
            fields = [(n, self.attribute_type(e, by_attribute[n])) for n in m["result_object"].get("attributes") or ()
                      if n in by_attribute]
            return self.record(m["result_object"]["class"], self.estimator_home[e["name"]], fields)
        if m.get("label_sets"):
            found = "Self" if output == "self" else "NDArray"
        elif m.get("protocol") == "len":
            found = "int"
        elif m.get("grid_candidates") or m.get("protocol") == "iter":
            found = FORMS["candidate"] if m.get("protocol") == "getitem" else "Iterator[%s]" % FORMS["candidate"]
        elif form in ("fit_arrays", "named_self"):
            found = "Self"
        elif form == "fit":
            found = "Self" if output == "self" else self.rows_type(m, where)
        elif form == "apply":
            found = "float" if output == "scalar" else self.rows_type(m, where)
        elif form == "named":
            found = self.named_answer(file, e, m, where, outs, output, helper, some_gone)
        else:
            found = self.admitted_answer(file, e, m, where, outs, helper)
        if m.get("output_key"):
            found = "dict[str, %s]" % found
        found = self.answered(e, m, found, by_attribute)
        return union(found, "Varies") if chosen is None and m["flags"] and found != "Self" else found

    def named_answer(self, file, e, m, where, outs, output, helper, some_gone):
        """The answer of a method read from its named outputs (python_template `method_lines`, runtime `_named`);
        `some_gone`: outputs of it do not exist in this form, and those left are a plain tuple (`_shape_result`)."""
        if output == "self":
            return "Self"
        if isinstance(m.get("python_state_dict"), dict):
            return FORMS["state dict answered"]
        if m.get("nested_result"):
            return FORMS["nested dict"]
        if m.get("pairs"):
            return ("list[%s]" if m["name"] in plan.window_methods(e["offered_methods"]) else "Iterator[%s]") % FORMS["folds"]
        if m.get("answer_pair"):
            return FORMS["answer pair"]
        if (m.get("python_ragged_output") or {}).get("counts"):
            return FORMS["rows of tuples"]
        if m.get("python_result") is not None:
            return self.row(METHOD_RESULTS, "METHOD_RESULTS", m["python_result"], where)
        if not outs:
            return "None" if some_gone else "float" if output == "scalar" else self.rows_type(m, where)
        typed = [(o["name"], self.output_type(o, where, e)) for o in outs]
        if some_gone and len(outs) > 1:
            found = "tuple[%s]" % ", ".join(t for _, t in typed)
            found = union(found, "Varies") if any(self.conditional(o) for o in outs) else found
        elif len(outs) == 1:
            found = typed[0][1]
            if outs[0].get("absent_when_empty"):
                found = optional(found)
            elif self.conditional(outs[0]):
                found = union(found, "Varies")
        elif all(o.get("absent_when_empty") for o in outs):
            found = "dict[str, NDArray] | None"  # (by name: the ones this model has)
        else:
            found = self.several(file, helper, typed, any(self.conditional(o) for o in outs))
        return union(found, "SparseAnswer") if m.get("csr_answer") else found

    def admitted_answer(self, file, e, m, where, outs, helper):
        """The answer of a typed admission or of a method with an array block (runtime `_block_call`)."""
        if isinstance(m.get("python_state_dict"), dict) and not pt.state_dict_in(m):
            return FORMS["state dict answered"]
        listed = ("list", "lists", "bytes_list", "text_list", "incompatible_keys", "bunch")
        if m.get("python_result") in listed:
            return METHOD_RESULTS[m["python_result"]]
        typed = []
        for o in outs:
            if o["kind_word"] in ("self", "none"):
                continue
            if o.get("named") or str(m.get("python_result")).startswith("names_"):
                form = m.get("python_result") or "dict"
                typed.append((o["name"], self.row(METHOD_RESULTS, "METHOD_RESULTS", form, where)))
            elif o.get("per_output"):
                typed.append((o["name"], "list[NDArray]"))
            else:
                found = self.output_type(o, where, e)
                typed.append((o["name"], optional(found) if o.get("absent_when_empty") else found))
        if not typed:
            return "Self" if any(o["kind_word"] == "self" for o in outs) else "None"
        if len(outs) == 1 and outs[0].get("per_output"):
            return "NDArray | Varies"  # (one array for one output, a tuple of them for several)
        found = typed[0][1] if len(typed) == 1 else "tuple[%s]" % ", ".join(t for _, t in typed)
        if any(o.get("conditional") or o.get("when") or o.get("dst") for o in outs):
            found = union(found, "Varies")
        return found

    def answered(self, e, m, found, by_attribute):
        """The method's answer in the form its "python_answer" gives it."""
        answer = m.get("python_answer") if isinstance(m.get("python_answer"), dict) else None
        if not answer:
            return found
        where = "%s.%s" % (e["name"], m["name"])
        form = self.row(ANSWER_FORMS, "ANSWER_FORMS", answer.get("form"), where)
        if answer.get("form") == "attribute":
            held = by_attribute.get(answer["values"])
            return self.attribute_type(e, held) if held else self.refuse(where, "no attribute %s" % answer["values"])
        if answer.get("when_param") or answer.get("form") == "with_attributes":
            return union(found, form)
        return form

    def attribute_type(self, e, a):
        """A fitted attribute's type."""
        where = "%s.%s" % (e["name"], a["name"])
        if a["answer"] == "class_value":
            return self.constant_type(ast.parse(repr(a["class_value"]), mode="eval").body)
        if a.get("param"):
            held = next((p for p in e["params"] if p["name"] == a["name"]), None)
            return self.value_type(held, e["name"]) if held else "Varies"
        if a.get("self"):
            return "Self"
        if a.get("none"):
            return "None"
        if a.get("list_of"):
            return FORMS["per parameter"]
        if a.get("ragged_lengths"):
            return "list[bytes]"
        if a["compose_given"]:
            fields = {x["name"]: x for x in e["attributes"]}
            typed = [(n, self.attribute_type(e, fields[x])) for n, x in a["compose"]["fields"] if x in fields]
            typed += [(n, self.value_type(p, e["name"])) for n, x in a["compose"]["params"]
                      for p in e["params"] if p["name"] == x]
            if not a["compose"]["class"]:
                return "Varies"
            return self.record(a["compose"]["class"], self.estimator_home[e["name"]], typed)
        if a.get("state"):
            found = "dict[Any, Estimator]" if a.get("keyed_states") else "list[Estimator]" if a.get("list") else "Estimator"
        elif a.get("result"):
            found = "NestedValue"
        elif a.get("container"):
            found = self.container(a, where)
        elif a.get("list"):
            found = "list[%s]" % self.row(ANSWER_ARRAYS, "ANSWER_ARRAYS", a.get("as") or a.get("dtype"), where)
        else:
            found = self.number_or_array(a, where)
            if a.get("shape_by_state") or a.get("sparse_form"):
                found = union(found, "Varies")  # (a number for one target; the CSR form after sparsify())
        if a.get("when_word"):
            found = union(found, "str")
        if a.get("nullable") or a.get("none_negative") or a["answer"] == "none_sentinel":
            found = optional(found)
        return found

    def function_answer(self, file, f, chosen=None):
        """What a function answers (runtime `_function_call_body`, in its order); `chosen` {argument: values} for one form
        of a call (`forms_of`)."""
        where = f["path"]
        helper = self.def_of[f["path"]] + "_answer"
        if f.get("python_in_place"):
            return "None"
        if f.get("returns_param"):
            return "Estimator"
        if f.get("python_class"):
            return self.state(f["python_class"])
        gone = set(f["sizes_outputs"]) | {o["name"] for o in f["outputs"] if o.get("python_hidden")}
        gone |= {o["result_word"] for o in f["outputs"] if o.get("result_word")}
        gone |= set((f.get("python_masked") or {}).values())  # (lane w1241: joined into its values)
        outs = [o for o in f["outputs"] if o["name"] not in gone]
        typed = [(o["name"], self.function_output(f, o)) for o in outs]
        found = self.function_form(file, f, where, helper, outs, typed, self.present(outs, chosen or {}))
        if isinstance(f.get("python_dict_data"), dict):
            found = union(found, "Varies")  # (a dict of arrays given: one answer per key)
        if f.get("undefined_returns"):
            found = union(found, "Varies")  # (the argument it names, when the answer is undefined)
        return found

    def function_output(self, f, o):
        found = self.output_type(o, f["path"])
        listed = next((a for a in f["arrays"] if a["name"] == o.get("per_item")), None)
        if listed is not None and listed.get("named") and pt.star_list(f) != listed["name"]:
            found = "dict[str, NDArray]"
        return found

    def function_form(self, file, f, where, helper, outs, typed, here):
        """The outputs in the form the function's keys give them; `here`: those of `outs` that exist in this form."""
        by = dict(typed)
        absent = set(by) - {o["name"] for o in here}
        kept, bunch = f.get("python_kept"), f.get("python_bunch")
        for form in (kept, bunch):
            if isinstance(form, dict):
                left = [n for n in form["tuple"] if n not in absent]
                if len(left) < len(form["tuple"]):  # (svd(compute_uv=False): the one left itself, else the plain tuple)
                    if len(left) == 1:
                        return by.get(left[0], "Varies")
                    continue
                items = [(n, by.get(n, "Varies")) for n in form["tuple"]]
                more = [(n, t) for n, t in typed if n not in form["tuple"]]
                found = self.tuple_class(file, helper, items, more, sorted(form.get("methods") or ()), form.get("list", False))
                some = [o for o in here if o["name"] in form["tuple"] and self.conditional(o)]
                return union(found, "Varies") if some else found
        if f.get("python_zip"):
            return FORMS["rows of tuples"]
        if f.get("python_gather"):
            return FORMS["gathered"]
        if f.get("python_result") is not None:
            return self.row(FUNCTION_RESULTS, "FUNCTION_RESULTS", f["python_result"], where)
        spec = pt.result_class_spec(f)
        if spec is not None:
            maybe = {o["name"] for o in outs if self.conditional(o)}
            pairs = [(x, x) if isinstance(x, str) else tuple(x) for x in spec[1]] if spec[1] is not None else [
                (n, n) for n, _ in typed]
            fields = [(py, optional(by.get(out, "Varies")) if out in maybe else by.get(out, "Varies")) for py, out in pairs]
            for attribute, part, mapping in spec[2]:
                inner = [(py, by.get(out, "Varies")) for py, out in mapping]
                fields.append((attribute, self.record(part, f["module"], inner)))
            if f.get("python_object_field"):
                fields.append((f["python_object_field"]["field"], "Varies"))
            methods = [name for name, _ in spec[3]] if len(spec) > 3 else []
            if f.get("python_grows"):
                methods += [f["python_grows"]["method"], "close"]
            found = self.record(spec[0], f["module"], fields, methods, summary(f["result_class"].get("doc")))
            return union(found, "Varies") if len(spec) > 4 or f.get("python_second") else found
        if f.get("result_object"):  # (an output that does not exist is None there)
            whole = [(o["name"], optional(by[o["name"]]) if self.conditional(o) else by[o["name"]]) for o in outs]
            return self.tuple_class(file, helper + "_outputs" if bunch else helper, whole) if whole else "None"
        if pt.star_rows(f):
            return union("list[Any]", "Varies") if any(o.get("one_item_itself") for o in outs) else "list[Any]"
        # (an "optional" output keeps its place as None; any other that does not exist is left out)
        places = [by[o["name"]] if o["name"] not in absent else "None" for o in outs
                  if o["name"] not in absent or o.get("optional")]
        if not places:
            return "None"
        found = places[0] if len(places) == 1 else "tuple[%s]" % ", ".join(places)
        return union(found, "Varies") if any(self.conditional(o) for o in here) else found

    def constant_type(self, node):
        """The type of a literal of the generated constants."""
        if isinstance(node, ast.Constant):
            return "None" if node.value is None else type(node.value).__name__
        if isinstance(node, ast.UnaryOp):
            return self.constant_type(node.operand)
        if isinstance(node, ast.Name) and node.id in ("_INF", "_NAN"):
            return "float"
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            def one(values):
                kinds = {self.constant_type(v) for v in values}
                return kinds.pop() if len(kinds) == 1 else "Any"
            if isinstance(node, ast.Dict):
                return "dict[%s, %s]" % (one(node.keys), one(node.values))
            return ("list[%s]" if isinstance(node, ast.List) else "tuple[%s, ...]") % one(node.elts)
        return self.refuse("a constant", "no type for a %s" % type(node).__name__)

    # ---- the definitions

    def arguments(self, file, node, types, where, members=frozenset(), drop=(), must=(), by_place=False):
        """A def's argument list with its types: the names, kinds and defaults of the syntax tree `node`. `must`: the
        arguments this form of the call is asked for by, which have no default in it; where one stands behind an argument
        that has a default, it and what follows go by name, or (`by_place`) every argument before it is given too."""
        given = node.args
        out = []

        def one(a, default, lead="", needed=False):
            if a.arg in drop:
                return
            if a.arg in ("self", "cls") and not out:
                out.append(a.arg)
                return
            found = "Any" if lead == "**" else types.get(a.arg)
            if found is None:
                found = self.refuse(where, "no type for its argument %s" % a.arg)
            if isinstance(default, ast.Constant) and default.value is None and a.arg not in must:
                found = optional(found)
            has = default is not None and a.arg not in must and not needed
            out.append("%s%s: %s%s" % (lead, a.arg, self.write(file, found, members), " = ..." if has else ""))
        plain = given.posonlyargs + given.args
        defaults = [None] * (len(plain) - len(given.defaults)) + list(given.defaults)
        behind = [k for k, a in enumerate(plain) if a.arg in must and any(
            d is not None and b.arg not in must for b, d in zip(plain[:k], defaults))]
        for k, (a, default) in enumerate(zip(plain, defaults)):
            if behind and not by_place and k == behind[0]:
                out.append("*")
            one(a, default, needed=by_place and bool(behind) and k < behind[-1])
        if given.vararg:
            one(given.vararg, None, "*")
        elif any(a.arg not in drop for a in given.kwonlyargs) and "*" not in out:
            out.append("*")
        for a, default in zip(given.kwonlyargs, given.kw_defaults):
            one(a, default)
        if given.kwarg and given.kwarg.arg != "_unknown":  # (`**_unknown`: what the core refuses, in its own words)
            one(given.kwarg, None, "**")
        return ", ".join(out)

    def define(self, file, name, arguments, answer, doc="", indent="", members=frozenset(), decorators=(), override=False):
        """The lines of one def."""
        head = "%sdef %s(%s) -> %s:" % (indent, name, arguments, self.write(file, answer, members))
        note = "  # type: ignore[override]" if override else ""
        text = pt.doc_text(summary(doc))
        lines = [indent + "@" + d for d in decorators]
        if not text:
            return lines + [head + " ..." + note]
        return lines + [head + note, '%s    """%s%s"""' % (indent, text, " " if text.endswith('"') else "")]

    def define_forms(self, file, name, node, types, where, forms, doc="", indent="", members=frozenset(), decorators=(),
                     override=False, lead="", drop=()):
        """The lines of a def by the `forms` of its answer (`forms_of`): one def, or an `@overload` for each form, its
        arguments' types the values that ask for it, and a last one for a value known at run time only."""
        rows, rest = forms
        if rest is None and len(rows) == 1:
            values, must, answer = rows[0]
            return self.define(file, name, lead + self.arguments(file, node, dict(types, **values), where, members, drop, must),
                               answer, doc, indent, members, decorators, override)
        mark = self.write(file, "overload", members)
        marks = tuple(decorators) if mark in decorators else (mark, *decorators)
        lines = []
        for values, must, answer in rows:
            texts = [self.arguments(file, node, dict(types, **values), where, members, drop, must, by_place)
                     for by_place in (False, True)]
            for text in texts if texts[0] != texts[1] else texts[:1]:
                lines += self.define(file, name, lead + text, answer, doc, indent, members, marks, override)
        if rest is not None:
            lines += self.define(file, name, lead + self.arguments(file, node, types, where, members, drop), rest, doc, indent,
                                 members, marks, override)
        return lines

    @staticmethod
    def class_head(name, bases, doc):
        text = pt.doc_text(summary(doc))
        lines = ["class %s%s:" % (name, "(%s)" % bases if bases else "")]
        return lines + (['    """%s%s"""' % (text, " " if text.endswith('"') else ""), ""] if text else [])

    def held(self, file, name, annotation, doc, members):
        """An attribute's lines: its annotation, and its summary as the string below it."""
        lines = ["    %s: %s" % (name, self.write(file, annotation, members))]
        text = pt.doc_text(summary(doc))
        return lines + (['    """%s%s"""' % (text, " " if text.endswith('"') else "")] if text else [])

    def function_def(self, file, name, f, indent="", members=frozenset(), decorators=(), drop=()):
        node = self.fdefs[self.def_of[f["path"]]]
        return self.define_forms(file, name, node, self.function_types(f), f["path"], self.function_forms(file, f, node),
                                 f["doc"], indent, members, decorators, lead="self, " if drop else "", drop=drop)

    def function_forms(self, file, f, node):
        """`forms_of` a function, by the arguments of the def `node`."""
        return self.forms_of(node, f["params"], f["outputs"], lambda chosen: self.function_answer(file, f, chosen))

    def record_type_def(self, file, name, f):
        """A function Python spells as a class (lowbit.BF16Weight): constructing it is its one call."""
        node = self.fdefs["_%s_make" % self.def_of[f["path"]]]
        constants = f["python_record_class"].get("constants") or {}
        members = frozenset(o["name"] for o in f["outputs"]) | frozenset(constants)
        lines = self.class_head(name, "", f["doc"])
        for n, value in constants.items():
            lines.append("    %s: %s" % (n, self.write(file, self.constant_type(ast.parse(repr(value), mode="eval").body),
                                                      members)))
        for o in f["outputs"]:
            lines += self.held(file, o["name"], self.function_output(f, o), o.get("doc", ""), members)
        arguments = self.arguments(file, node, self.function_types(f), f["path"], members)
        return lines + self.define(file, "__init__", "self" + (", " + arguments if arguments else ""), "None",
                                   indent="    ", members=members)

    # ---- estimators

    def estimator_def(self, file, name):
        """The lines of a public name of _generated_estimators.py: a class, a tensor class, a maker, a module's form of a
        method, a second name of a class."""
        if name in self.by_name:
            return self.estimator_class(file, self.by_name[name])
        if name not in self.edefs:
            value = self.evalues[name]
            if isinstance(value, ast.Name):
                return ["%s = %s" % (name, self.write(file, "@C:%s@" % value.id))]
            return []  # (a record class: written with the other records, once every field of it is known)
        node = self.edefs[name]
        for e in self.estimators:
            if (e.get("python_tensor_class") or {}).get("name") == name:
                return self.tensor_class(file, e)
            for c in e.get("maker_defs") or ():
                if c["ctor_name"] == name:
                    return self.define(file, name, self.arguments(file, node, self.construct_types(c), name),
                                       "@C:%s@" % e["name"], c.get("doc"))
            if e.get("py_def") == name:
                return self.define(file, name, self.arguments(file, node, self.construct_types(e), name),
                                   "@C:%s@" % e["name"], e.get("doc"))
            for m in e["offered_methods"]:
                if m.get("python_function") == name:
                    types = self.method_types(e, m)
                    if not m.get("python_function_tensor"):
                        types[m.get("python_function_self") or "estimator"] = "@C:%s@" % e["name"]
                    answer = self.method_answer(file, e, m)
                    return self.define(file, name, self.arguments(file, node, types, name),
                                       "@C:%s@" % e["name"] if answer == "Self" else answer, pt.method_lead(m, name))
        self.refuse(name, "a def of _generated_estimators.py that no plan makes")
        return []

    def estimator_class(self, file, e):
        """One estimator: its parameters and fitted attributes as attributes, its constructor, its methods."""
        name = e["name"]
        node = self.edefs[name]
        defs, values = _bodies(node)
        attributes = {a.get("py_name", a["name"]): a for a in e["offered_attributes"]}
        params = {p["name"]: p for p in e["params"]}
        refused = {n for n, v in values.items() if _called(v) == "_Unavailable"}
        shown = [n for n in values if not n.startswith("_") and n not in refused]
        members = frozenset(n for n in [*defs, *shown, *params, *attributes] if not n.startswith("_"))
        base = "_Estimator" if "save" in refused else "_SavedEstimator"
        lines = self.class_head(name, self.write(file, base), e["doc"])
        given = self.construct_types(e)
        for n in params:
            if n not in attributes and n not in defs and _called(values.get(n)) != "_LiveAttribute":
                kept = given[n] if n != e.get("varargs") else optional("Sequence[%s]" % given[n])
                lines += self.held(file, n, kept, "", members)
        methods = {}
        for m in e["offered_methods"]:
            methods.setdefault(pt.def_name(m), []).append(m)
        ctors = {c["ctor_name"]: c for c in e.get("named_ctors") or ()}
        shared = {f["class_method"]: f for f in self.functions if f.get("class_method_of") == name}
        for n in defs:
            if n.startswith("_") and n not in DUNDERS:
                continue
            lines += self.member(file, e, n, defs, methods, ctors, members)
        for n in shown:
            lines += self.value_member(file, e, n, values[n], attributes, methods, members)
        if "__call__" in values and "__call__" not in defs:  # (`__call__ = forward`: a block is its forward)
            for line in self.member(file, e, "forward", defs, methods, ctors, members):
                lines.append(line.replace("def forward(", "def __call__(", 1))
        for n, f in shared.items():
            lines += self.function_def(file, n, f, "    ", members, ("staticmethod",))
        if any(m.get("calls_functions") for m in e["offered_methods"]):
            lines += self.define(file, "__getattr__", "self, name: %s" % self.write(file, "str", members), "_Functions",
                                 "The library's functions and estimators on this session's tensors, by the paths their "
                                 "references give them.", "    ", members)
        return lines + ([] if len(lines) > 1 else ["    ..."])

    def method_def(self, file, e, m, node, public, members, decorators=(), answer=None):
        forms = ([({}, (), answer)], None) if answer else self.method_forms(file, e, m, node)
        return self.define_forms(file, public, node, self.method_types(e, m), "%s.%s" % (e["name"], m["name"]), forms,
                                 pt.method_lead(m, m["public"]), "    ", members, decorators, public in RUNTIME_MEMBERS)

    def member(self, file, e, n, defs, methods, ctors, members):
        """The lines of the def `n` of an estimator's class (python_template `_class_body` writes each of these)."""
        node, where = defs[n], "%s.%s" % (e["name"], n)
        if n == "__init__":
            return self.define(file, n, self.arguments(file, node, self.construct_types(e), where, members), "None",
                               indent="    ", members=members)
        if n in ctors:
            return self.define(file, n, self.arguments(file, node, self.construct_types(ctors[n]), where, members), "Self",
                               ctors[n].get("doc"), "    ", members, ("classmethod",), n in RUNTIME_MEMBERS)
        found = methods.get(n, [])
        if "_%s_tensor" % n in defs and "_%s_array" % n in defs:  # (one name, a tensor's form and an array's)
            lines, decorator = [], self.write(file, "overload", members)
            for form in ("tensor", "array"):
                m = next(m for m in found if bool(pt.tensor_first(m)) == (form == "tensor"))
                lines += self.method_def(file, e, m, defs["_%s_%s" % (n, form)], n, members, (decorator,))
            return lines
        if "_%s_all" % n in defs:
            return self.method_def(file, e, found[0], defs["_%s_all" % n], n, members,
                                   answer="Iterator[%s]" % FORMS["folds"])
        if "_%s_at" % n in defs:
            return self.define(file, n, "self", "tuple[%s, ...]" % self.method_answer(file, e, found[0]),
                               pt.method_lead(found[0], n), "    ", members, ("property",))
        if found:
            return self.method_def(file, e, found[0], node, n, members)
        if n in (e.get("python_static_functions") or {}):
            f = self.function_at(e["python_static_functions"][n])
            return self.function_def(file, n, f, "    ", members, ("staticmethod",))
        if n == "__call__" and isinstance(e.get("python_call_function"), str):
            f = self.function_at(e["python_call_function"])
            first = f["signature"][0]["name"]
            return self.function_def(file, n, f, "    ", members, drop=(first,))
        if n in (e.get("python_operators") or {}):
            made = "@C:%s@" % e["python_operators"][n]
            return self.define(file, n, "self, other: %s" % self.write(file, "Estimator | Float", members), made,
                               indent="    ", members=members)
        if n == "__eq__":
            return self.define(file, n, "self, other: %s" % self.write(file, "object", members), "bool", indent="    ",
                               members=members)
        if n == "__hash__":
            return self.define(file, n, "self", "int", indent="    ", members=members)
        if isinstance(e.get("sequence_of"), str) and n == "__len__":
            return self.define(file, n, "self", "int", indent="    ", members=members)
        if isinstance(e.get("sequence_of"), str) and n == "__getitem__":
            return self.define(file, n, "self, index: %s | slice" % self.write(file, "int", members), "NestedValue",
                               indent="    ", members=members)
        if n == "check":  # (the runtime's check under the name the schema gives its data)
            data = node.args.args[1].arg
            return self.define(file, n, "self, %s: %s, *, method: %s = ..., **kwargs: %s" % (
                data, self.write(file, "ArrayLike", members), self.write(file, "str | None", members),
                self.write(file, "Any", members)), "JsonValue",
                "Compare one method's answer on this device with the other device's, bit for bit.", "    ", members,
                override=True)
        self.refuse(where, "a def of the class that no plan makes")
        return []

    def function_at(self, path):
        return next(f for f in self.functions if f["path"] == path)

    def value_member(self, file, e, n, value, attributes, methods, members):
        """The lines of an assignment of an estimator's class body: a fitted attribute, a property, a shared method."""
        called = _called(value)
        a = attributes.get(n)
        if called == "_LiveAttribute" and a is None:  # (a property with a parameter's name: Sequential.layers)
            value = value.args[1]
            called = _called(value)
        if a is not None:
            if a.get("python_method"):  # (the reference spells it as a method of no argument)
                return self.define(file, n, "self", self.attribute_type(e, a), pt.attribute_doc(a), "    ", members)
            return self.held(file, n, self.attribute_type(e, a), pt.attribute_doc(a), members)
        if isinstance(value, ast.Name) and value.id == "_model_sha256":
            return self.define(file, n, "self", "str", "The SHA-256 digest of the fitted model's file.", "    ", members)
        if called == "_Attribute":  # (feature_names_in_, which every class has)
            return self.held(file, n, "NDArray", ast.literal_eval(value.args[-1]), members)
        if called == "_PropertySetter":
            return self.held(file, n, "Varies", "", members)  # (a value that is set, with no read of its own)
        if called == "property" and isinstance(value.args[0], ast.Name):
            m = methods[n][0]
            return self.define(file, n, "self", self.method_answer(file, e, m), pt.method_lead(m, n), "    ", members,
                               ("property",))
        if called == "property":
            inner = _called(value.args[0].body) if isinstance(value.args[0], ast.Lambda) else None
            return self.held(file, n, FORMS["layout rows"] if inner == "_layout_attribute" else "JsonValue", "", members)
        self.refuse("%s.%s" % (e["name"], n), "an assignment of the class that no plan makes")
        return []

    def tensor_class(self, file, e):
        """The tensor of a session (python_template `tensor_class_lines`): each method is the session's of that name with
        the tensor as its first argument."""
        t = e["python_tensor_class"]
        name = t["name"]
        defs, _ = _bodies(self.edefs[name])
        session, _ = _bodies(self.edefs[e["name"]])
        methods = {pt.def_name(m): m for m in e["offered_methods"]}
        members = frozenset(n for n in defs if not n.startswith("_"))
        me = "@C:%s@" % name
        own = "  # type: ignore[override]"
        lines = self.class_head(name, "int", "A tensor of a %s, with the operators and methods of a PyTorch tensor."
                                % e["name"])
        lines += ["    def __new__(cls, session: %s, handle: %s) -> %s: ..." % (
            e["name"], self.write(file, "int", members), self.write(file, "Self", members))]
        other = self.write(file, "%s | Float" % me, members)
        tensor = self.write(file, me, members)
        for op in sorted(t.get("binary") or {}) + (["floordiv"] if t.get("floor") else []):
            if op == "matmul":  # (tensors alone; Python asks the left one)
                lines.append("    def __matmul__(self, other: %s) -> %s: ..." % (tensor, name))
                continue
            for lead in ("", "r"):
                lines.append("    def __%s%s__(self, other: %s) -> %s: ...%s" % (lead, op, other, name, own))
        for op in sorted(t.get("compare") or {}):
            lines.append("    def __%s__(self, other: %s) -> %s: ...%s" % (op, other, name, own))
        for op in sorted(t.get("unary") or {}):
            lines.append("    def __%s__(self) -> %s: ...%s" % (op, name, own))
        for n in t.get("methods") or ():
            m = methods[n]
            node = session[n]
            first = node.args.args[1].arg
            types = self.method_types(e, m)
            lines += self.define(file, n, self.arguments(file, node, types, "%s.%s" % (name, n), members, (first,)),
                                 self.method_answer(file, e, m), pt.method_lead(m, n), "    ", members)
        if t.get("item"):
            lines += self.define(file, "item", "self", "float", "The tensor's one value.", "    ", members)
        if t.get("eq"):
            lines += self.define(file, "eq", "self, other: %s" % other, me, "1 where the two are equal, else 0.", "    ",
                                 members)
        for n, method in sorted((t.get("properties") or {}).items()):
            m = methods[method]
            lines += self.define(file, n, "self", self.method_answer(file, e, m), pt.method_lead(m, method), "    ",
                                 members, ("property",))
        if t.get("slice") and t.get("squeeze"):
            lines.append("    def __getitem__(self, index: %s) -> %s: ..." % (
                self.write(file, "int | tuple[Any, ...]", members) + " | slice", name))
        return lines

    # ---- objects that hold a fit, and frozen distributions

    def object_types(self, o):
        """{argument: type} of an object's constructor."""
        types = {}
        for f in ([o["fit"]] if o["fit"] else []) + [m["function"] for m in o["kind"]["methods"]]:
            for n, t in self.function_types(f).items():
                types.setdefault(n, t)
        where = "%s.%s" % (o["module"], o["name"])
        for s in o["signature"]:
            is_array, spec = plan.object_spec(o, s["name"])
            types[s["name"]] = self.array_type(spec, where) if is_array else self.value_type(spec, where)
        if o.get("varargs"):
            types[o["varargs"]] = FORMS["input"]
        return types

    def object_def(self, file, module, name, cls):
        """The lines of a public object: its class, or the function that answers one (make_interp_spline)."""
        o = self.object_rows[(module, name)]
        if o.get("ready"):  # (lane w1232a: scipy.odr.unilinear, the object itself)
            return ["%s: %s" % (name, self.write(file, "@O:%s.%s@" % (module, o["makes"])))]
        node = self.fdefs[cls]
        types = self.object_types(o)
        if o["same_name"]:
            return self.define(file, name, self.arguments(file, node, types, "%s.%s" % (module, name)),
                               "@O:%s.%s@" % (module, o["makes"]), o["doc"])
        defs, values = _bodies(node)
        kind = o["kind"]
        methods = {m["name"]: m for m in kind["methods"]}
        statics = {s["name"]: s for s in kind["statics"]}
        made = o["makes"] == name
        shown = [n for n, v in values.items() if n in DUNDERS and isinstance(v, ast.Name)]
        fields = {} if not made else {**{n: types.get(n, "Varies") for n in o["holds"]},
                                      **{n: "int" if value else "NDArray" for n, value in o["keeps"]}}
        if made and plan.object_remembers(o):  # (lane w1232a: the last answer, and what the methods take of it)
            fields.update((n, "Varies") for n in ["output"] + plan.object_remembers(o))
        members = frozenset(n for n in [*defs, *fields] if not n.startswith("_"))
        base = "_FittedObject" if made else "@O:%s.%s@" % (module, o["makes"])
        lines = self.class_head(name, self.write(file, base), o["doc"])
        for n, t in fields.items():
            if n not in defs:
                lines += self.held(file, n, t, "", members)
        for n, item in defs.items():
            if n.startswith("_") and n not in DUNDERS:
                continue
            where = "%s.%s.%s" % (module, name, n)
            if n == "__init__":
                lines += self.define(file, n, self.arguments(file, item, types, where, members), "None", indent="    ",
                                     members=members)
            elif n in methods:
                lines += self.object_method(file, o, methods[n], item, n, where, members)
            elif n in statics:
                lines += self.object_static(file, o, statics[n], item, types, where, members)
            elif n in kind["tuples"]:
                lines += self.define(file, n, "self", "tuple[Any, ...]", "(%s)." % ", ".join(kind["tuples"][n]), "    ",
                                     members, ("property",))
            elif n in DUNDERS:  # (the reference's operators: `object_operators_py`)
                other = ", other: %s" % self.write(file, "Any", members) if len(item.args.args) > 1 else ""
                lines += self.define(file, n, "self" + other, "Varies", indent="    ", members=members)
            elif n in ("D", "symbol") and any(m.get("python_symbols") for m in kind["methods"]):  # (lane S13)
                lines += self.define(file, n, "%s: %s" % (item.args.args[0].arg, self.write(file, "Any", members)), "Varies",
                                     ast.get_docstring(item), "    ", members, ("staticmethod",))
            else:
                self.refuse(where, "a def of the object that no plan makes")
        for n in shown:  # (`__mul__ = multiply`)
            target = values[n].id
            lines += self.object_method(file, o, methods[target], defs[target], n, "%s.%s.%s" % (module, name, n), members)
        return lines + ([] if len(lines) > 1 else ["    ..."])

    def object_method(self, file, o, m, node, name, where, members):
        """One method of an object: one call of a function with what the object holds."""
        f = m["function"]
        types = self.function_types(f)
        for a in m["own"]:
            found = self.array_type(a["spec"], where) if a["array"] else self.value_type(a["spec"], where)
            types[a["name"]] = optional(found) if a["held"] else found
        another = "@O:%s.%s@" % (o["module"], m["answers"]) if m["answers"] else None
        if name == "__call__" and "()" in plan.object_operators(o, "spellings"):  # (lane w1232a: p(q) is another object)
            same = "@O:%s.%s@" % (o["module"], o["name"])
            types[m["own"][0]["name"]] = union(types[m["own"][0]["name"]], same)
            answer = "%s | Varies" % same
        elif m.get("python_beside"):
            answer = union(another, "Varies")
        elif m.get("python_symbols"):  # (lane S13: a symbol, or the object itself behind a list of equations)
            answer = "Varies" if m["python_symbols"] == "answers" else "Self" if m.get("returns") == "self" else "None"
            if m["python_symbols"] == "takes":
                types[m["own"][0]["name"]] = "Any"
        elif m["answers"] and m["in_place"]:
            answer = "Self" if m.get("returns") == "self" else "Varies" if m.get("returns") else "None"
        elif m["answers"]:
            answer = another
        elif m.get("wraps"):
            answer = "@O:%s.%s@ | Varies" % (o["module"], m["wraps"]["object"])
        else:
            answer = None
        # (an argument the object holds a value of has that one as its default: it says no form)
        own = {a["name"] for a in m["own"] if not a["held"]}
        forms = ([({}, (), answer)], None) if answer else self.forms_of(
            node, [p for p in f["params"] if p["name"] in own], f["outputs"],
            lambda chosen: self.function_answer(file, f, chosen))
        return self.define_forms(file, name, node, types, where, forms, plan.body_doc(f["doc"]), "    ", members,
                                 ("property",) if m.get("property") else ())

    def object_static(self, file, o, s, node, types, where, members):
        """One of a class's constructors of another kind, or a function under the class's name."""
        f = s["function"]
        if f is None:
            return self.define(file, s["name"], self.arguments(file, node, types, where, members), "Self",
                               "The object of these arguments as they are.", "    ", members, ("classmethod",))
        found = dict(self.function_types(f))
        if s["source"]:
            found[s["source"]["name"]] = FORMS["source object"]
        found.setdefault("extrapolate", FORMS["extrapolate"])
        found.setdefault("device", optional(literal(["gpu", "cpu"])))
        row = self.object_answers.get(f["path"])
        if s.get("wraps"):
            answer = "tuple[Any, ...]"
        elif row is not None:
            answer = "@O:%s.%s@" % (row["module"], row["makes"])
        else:
            answer = self.function_answer(file, f)
        return self.define(file, s["name"], self.arguments(file, node, found, where, members), answer,
                           plan.body_doc(f["doc"]), "    ", members, ("staticmethod",))

    def frozen_module(self, file, module):
        """A distribution's module: its functions as the static methods of the class of the callable module, each public
        name that method, and the class of its frozen form."""
        names = self.places[module]
        _holds, methods = self.frozen[module]
        node = self.fdefs["%s_frozen" % module.replace(".", "_")]
        defs, _ = _bodies(node)
        types = self.function_types(methods[0])
        members = frozenset(names)
        lines = self.class_head("_law", self.write(file, "_FrozenModule"),
                                "The module itself: called with a distribution's parameters it answers the frozen form.")
        lines += self.define(file, "__call__", ", ".join(["self"] + [a for a in [self.arguments(
            file, defs["_bind"], types, module, members)] if a]), "@=_frozen@", methods[0]["frozen"].get("doc"), "    ",
            members)
        for n, (kind, held) in sorted(names.items()):
            if kind == "function":
                lines += self.function_def(file, n, self.function_of[held], "    ", members, ("staticmethod",))
        lines += [""] + self.class_head("_frozen", self.write(file, "_Frozen"), methods[0]["frozen"].get("doc"))
        for f in methods:
            lines += self.define_forms(file, f["name"], defs[f["name"]], self.function_types(f), f["path"],
                                       self.function_forms(file, f, defs[f["name"]]), f["doc"], "    ", members)
        lines.append("")
        return lines + ["%s = _law.%s" % (n, n) for n, (kind, _) in sorted(names.items()) if kind == "function"]

    # ---- the files

    def verify_defs(self, file, name):
        """`verify` and `verify_coverage` (python_template `verify_lines`)."""
        types = {"tamper": "bool", self.plans["verify"]["test"]: "str | None"} if self.plans["verify"] else {}
        doc = ast.get_docstring(self.fdefs[name])
        return self.define(file, name, self.arguments(file, self.fdefs[name], types, name), "list[dict[str, Any]]", doc)

    def definition(self, file, module, name, kind, held):
        """The lines of one public name written in this module; None when another module defines it and lends it."""
        if kind == "constant":
            row = next((c for c in self.plans["constants"] if c["name"] == name
                        and module in [c.get("module") or "", *(c.get("also_modules") or ())]), {})
            lines = ["%s: %s" % (name, self.write(file, self.constant_type(held)))]
            text = pt.doc_text(summary(row.get("doc")))
            return lines + (['"""%s%s"""' % (text, " " if text.endswith('"') else "")] if text else [])
        if kind == "runtime":
            file.lent.append(("._runtime", name, name))
            return None
        if kind == "family":  # (held: the names of the classes that are instances of it)
            return self.class_head(name, "", "The type every %s is an instance of." % ", ".join(held)) + self.define(
                file, "__init__", "self, *args: %s, **kwds: %s" % ((self.write(file, "object"),) * 2), "None", indent="    ")
        if kind == "family_test":
            return self.define(file, name, "x: " + self.write(file, "object"), "bool",
                               "Whether x is a %s." % " or a ".join(held))
        if kind == "record":
            home = self.homes["R:" + name]
        elif kind == "estimator":
            home = (self.estimator_home[name], name)
        elif kind == "object":
            home = (module, name)
        elif held in self.function_of:
            home = (self.function_of[held]["module"], self.function_of[held]["name"])
        else:
            return self.verify_defs(file, name)
        if home[0] != module:
            file.lent.append(("." + home[0], home[1], name))
            return None
        if kind == "record":
            return []
        if kind == "estimator":
            return self.estimator_def(file, name)
        if kind == "object":
            return self.object_def(file, module, name, held)
        f = self.function_of[held]
        if isinstance(f.get("python_record_class"), dict):
            return self.record_type_def(file, name, f)
        return self.function_def(file, name, f)

    def module_file(self, module):
        """The stub of one public module."""
        children = self.children(module)
        words = module.split(".") if module else []
        package = bool(children) or not module
        path = "/".join(words + ["__init__.pyi"] if package else words) + ("" if package else ".pyi")
        doc = "The public module `mojolearn%s`." % ("." + module if module else "")
        file = File(module, path, len(words) if package else len(words) - 1, doc,
                    set(self.places[module]) | set(children))
        if not module:
            children = sorted(set(children) | {"adapters", "exceptions", "gpu_plugins"})
            file.own |= {"__version__"} | set(children)
            file.lines += ["__version__: str", ""]
        for child in children:
            if child in self.places[module]:
                continue  # (the public name of that spelling is what the package has there)
            law = "%s.%s" % (module, child) if module else child
            if law in self.frozen:  # (a distribution's module is callable: `stats.norm(loc, scale)`)
                file.lines.append("%s: %s" % (child, file.need("." + law, "_law", "_law_" + child)))
            else:
                file.children.append(child)
        if module in self.frozen:
            file.lines += self.frozen_module(file, module)
        else:
            for name, (kind, held) in sorted(self.places[module].items()):
                lines = self.definition(file, module, name, kind, held)
                if lines:
                    file.lines += lines + [""]
        return file

    def record_defs(self, files):
        """Every result class, in the module that holds it, with the fields the functions that answer it give it."""
        for name in sorted(set(self.records) | {k[2:] for k in self.homes if k.startswith("R:")}):
            module, here = self.homes["R:" + name]
            row = self.records.get(name, {"fields": {}, "methods": (), "doc": ""})
            file = files[module]
            members = frozenset(row["fields"]) | frozenset(row["methods"])
            lines = self.class_head(here, self.write(file, "_Record"), row["doc"] or
                                    "A result whose fields are attributes and keys.")
            for n, t in sorted(row["fields"].items()):
                if n.isidentifier() and not keyword.iskeyword(n):
                    lines.append("    %s: %s%s" % (n, self.write(file, t, members),
                                                   "  # type: ignore[assignment]" if hasattr(dict, n) else ""))
            file.lines += lines + self.answer_methods(file, sorted(row["methods"]), members) + [""]

    def front_end(self, name):
        """adapters/anndata.pyi or adapters/mudata.pyi: the functions their module makes from the front-end's table."""
        table = self.tables["anndata"]
        joint = name == "mudata"
        file = File("adapters." + name, "adapters/%s.pyi" % name, 1, pt.doc_text(summary(self.tables[name].get("doc"))) or
                    "The front-end for %s objects." % name)
        whole = "MuData" if joint else "AnnData"
        docs = self.tables[name].get("docs") or {}
        for space in ("pp", "tl") if joint else ("pp", "tl", "gr"):
            file.lines += ["class _%s:" % space]
            for row in table["functions"]:
                if row.get("lane") != "main" or not row["name"].startswith(space + "."):
                    continue
                taken = [self.front_end_argument(file, row, p) for p in row["params"]]
                plain = [t for t, by_place in taken if by_place]
                named = [t for t, by_place in taken if not by_place]
                if joint:
                    named.insert(0, "mod: str | None = ...")
                arguments = ["%s: %s" % ("mdata" if joint else "adata", self.write(file, whole))] + plain
                arguments += ["*"] + named if named else []
                file.lines += self.define(file, row["name"].split(".", 1)[1], ", ".join(arguments), whole + " | None",
                                          docs.get(row["name"]) or row.get("doc"), "    ", decorators=("staticmethod",))
            if joint and space == "pp":
                row = next((r for r in self.tables[name]["functions"] if r["name"] == "pp.intersect_obs"), {})
                file.lines += self.define(file, "intersect_obs", "mdata: MuData", "None", row.get("doc"), "    ",
                                          decorators=("staticmethod",))
            file.lines += ["", "%s: _%s" % (space, space), ""]
        file.lines.append("TABLE: %s" % self.write(file, "dict[str, Any]"))
        file.own = {"pp", "tl", "TABLE"}
        if not joint:
            file.lines += ["FUNCTIONS: dict[str, Any]", "ROWS: dict[str, dict[str, Any]]", ""]
            for n, arguments, answer, doc in FRONT_END_FUNCTIONS:
                file.lines += self.define(file, n, ", ".join("%s: %s%s" % (a, self.write(file, t), " = ..." if held else "")
                                                             if t else a for a, t, held in arguments), answer, doc)
            file.own |= {"gr", "FUNCTIONS"} | {n for n, *_ in FRONT_END_FUNCTIONS}
        return file

    def front_end_argument(self, file, row, p):
        """("name: type = ...", whether it is taken by position too) of a front-end function's parameter: the type of the
        parameter of the Mojolearn name it is passed to, else its default's."""
        found = None
        api = self.by_name.get(row["api"])
        if api is not None:
            found = next((self.value_type(q, row["name"]) for q in api["params"] if q["name"] == p.get("target")), None)
        else:
            f = next((f for f in self.functions if f["name"] == row["api"]), None)
            if f is not None:
                found = self.function_types(f).get(p.get("target"))
        default = p.get("default")
        if found is None or p.get("rule"):  # (a rule turns the front-end's word into the parameter's)
            kind = "float" if isinstance(default, dict) else "None" if default is None else type(default).__name__
            found = "object" if kind == "None" or p.get("rule") else self.row(VALUES, "VALUES", kind, row["name"])
        return "%s: %s = ..." % (p["name"], self.write(file, optional(found) if default is None else found)), bool(p.get("pos"))

    def files(self):
        """{path relative to the package: text}; StubError with every kind that has no row."""
        made = {module: self.module_file(module) for module in sorted(self.places)}
        self.record_defs(made)
        out = {file.path: file for file in made.values()}
        exceptions = File("exceptions", "exceptions.pyi", 0, "The exceptions and warnings of the package.",
                          self.exception_names)
        exceptions.lent = [("._runtime", n, n) for n in self.exception_names]
        out[exceptions.path] = exceptions
        if "anndata" in self.tables:
            for name in ("anndata", "mudata"):
                if name in self.tables:
                    file = self.front_end(name)
                    out[file.path] = file
        texts = {path: file.text() for path, file in out.items()}
        texts["_typing.pyi"] = "\n".join(["# SPDX-License-Identifier: Apache-2.0", pt.HEAD, TYPING])
        if self.unknown:
            raise StubError("python_stubs: %d things have no type (add the row that says it):\n  %s" % (
                len(self.unknown), "\n  ".join(sorted(set(self.unknown)))))
        return texts


#: the hand-written functions of adapters/anndata.py: (name, [(argument, type or None for a bare mark, has a default)],
#: answer, summary); test_python_stubs.py compares the arguments with the module's
FRONT_END_FUNCTIONS = (
    ("as_single_cell_data", [("adata", "AnnData", False)], "@C:SingleCellData@",
     "Wrap an AnnData onto a Mojolearn SingleCellData without copying its arrays."),
    ("as_anndata", [("data", "@C:SingleCellData@", False), ("*", None, False), ("take", "bool", True)], "AnnData",
     "The AnnData of a Mojolearn SingleCellData."),
    ("read_h5ad", [("filename", "str | PathLike[str]", False), ("backed", "None", True), ("*", None, False),
                   ("as_sparse", "Sequence[str]", True), ("as_sparse_fmt", "None", True), ("chunk_size", "None", True)],
     "AnnData", "Read an .h5ad file into an AnnData, with Mojolearn's own reader (no h5py)."),
)


def stub_files(plans, sources, tables=None):
    """{repo-relative path: text} of every generated stub. `sources`: the text of the three generated modules
    ("estimators", "functions", "constants") as rendered now; `tables`: the manifest's "framework_adapters"."""
    return {"%s/%s" % (pt.MOD, path): text for path, text in Stubs(plans, sources, tables).files().items()}
