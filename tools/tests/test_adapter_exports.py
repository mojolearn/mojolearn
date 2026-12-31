# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Every name an adapter says it exports is defined in it, in each language that lists its exports apart from their
definitions: R's NAMESPACE, Julia's `export`, Rust's `pub use`, Python's tables of public names, Lean's imported modules, and
MATLAB, where a file's name is the name it exports. (Go, C++, C and Mojo have no such list: what is declared is what is there.)

    python3 -m pytest -q tools/tests/test_adapter_exports.py

It reads the adapters in the checkout, the generated files beside the hand-written ones, because the lists name both;
`python3 tools/ops/gen_adapters.py --check` holds the generated ones to the templates. Regenerate first. No language's
toolchain and no core. The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
#: a definition that starts a line of R
R_DEFINED = re.compile(r"^(?:`([^`\n]+)`|([A-Za-z.][\w.]*)) *<- ", re.M)
#: a definition in Julia: a declared word, or the short form `name(...) = `
JULIA_DEFINED = re.compile(r"^[ \t]*(?:(?:@\w+ )*(?:function|const|module|(?:mutable )?struct|abstract type|macro) +([\w!]+)"
                           r"|([\w!]+)\(.*\)[^=()\n]*=)", re.M)
RUST_DEFINED = re.compile(r"\bpub (?:unsafe |const )*(?:struct|enum|fn|trait|type|const|static) (\w+)|\bpub use [\w:]+::(\w+);")
#: a definition that starts a line of Python
PYTHON_DEFINED = re.compile(r"^(?:def |class )?(\w+)(?: = |\(|:)", re.M)
#: Python's tables of public names: those that hold the objects, and those that hold their names as texts
PYTHON_TABLES = {"_generated_functions.py": (("FUNCTIONS", "METHOD_BODIES", "CLASS_METHODS", "FROZEN", "OBJECTS"), ()),
                 "_generated_constants.py": (("CONSTANTS",), ()),
                 "_generated_estimators.py": ((), ("ESTIMATORS", "PUBLIC_DEFS", "MODULES"))}


def text_of(*paths):
    return "\n".join(p.read_text(encoding="utf-8") for p in paths)


def names(pattern, text):
    """The names a pattern finds, whichever of its groups holds them."""
    return {next(g for g in hit.groups() if g) for hit in pattern.finditer(text)}


def r_lists(root):
    package = root / "r" / "mojolearn"
    defined = names(R_DEFINED, text_of(*sorted((package / "R").glob("*.R"))))
    lists = (package / "NAMESPACE").read_text(encoding="utf-8")
    exported = re.findall(r"^export\((.+)\)$", lists, re.M)
    exported += ["%s.%s" % pair for pair in re.findall(r'^S3method\("?([^",]+)"?, "?([^")]+)"?\)$', lists, re.M)]
    return exported, defined


def julia_lists(root):
    text = re.sub(r"#.*", "", text_of(*sorted((root / "julia" / "Mojolearn.jl" / "src").glob("*.jl"))))
    exported = [n for group in re.findall(r"^export\s+([\w!]+(?:\s*,\s*[\w!]+)*)", text, re.M) for n in re.split(r"\s*,\s*", group)]
    return exported, names(JULIA_DEFINED, text)


def rust_lists(root):
    source = root / "rust" / "mojolearn" / "src"
    exported, defined = [], set()
    lists = re.sub(r"//.*", "", (source / "lib.rs").read_text(encoding="utf-8"))
    for module, many, one in re.findall(r"\bpub use (\w+)::(?:\{([^}]*)\}|(\w+));", lists):
        exported += ["%s::%s" % (module, n) for n in re.findall(r"\w+", many or one)]
        defined |= {"%s::%s" % (module, n) for n in names(RUST_DEFINED, text_of(source / (module + ".rs")))}
    return exported, defined


def python_table(text, name):
    """The value of a module-level table written on one line or up to a closing bracket at the margin."""
    hit = re.search(r"^%s = (.*)$" % name, text, re.M)
    assert hit, "no table %s" % name
    end = text.index("\n}", hit.end()) + 2 if hit.group(1) == "{" else hit.end()
    return ast.parse(text[hit.start():end]).body[0].value


def python_lists(root):
    package, exported, defined = root / "python_capi" / "mojolearn_capi", [], set()
    others = {}  # {a file beside the tables', without .py: the names it defines}
    for file, (held, said) in PYTHON_TABLES.items():
        text = (package / file).read_text(encoding="utf-8")
        defined |= {"%s: %s" % (file, n) for n in PYTHON_DEFINED.findall(text)}
        # a table's entry may be made by a name of a file beside it (`'DdeResult': _record_class('DdeResult')`): it is defined when
        # that file defines it
        for module, listed in re.findall(r"^from \.(\w+) import (\([^)]*\)|[^#\n]*)", text, re.M):
            beside = package / (module + ".py")
            if module not in others:
                others[module] = set(PYTHON_DEFINED.findall(text_of(beside))) if beside.exists() else set()
            defined |= {"%s: %s" % (file, n) for n in re.findall(r"\w+", re.sub(r"#.*", "", listed)) if n in others[module]}
        found = [n.id for t in held for n in ast.walk(python_table(text, t)) if isinstance(n, ast.Name)]
        for t in said:
            table = python_table(text, t)
            for part in table.values if isinstance(table, ast.Dict) else [table]:
                found += [n.value for n in ast.walk(part) if isinstance(n, ast.Constant)]
        exported += ["%s: %s" % (file, n) for n in found]
    return exported, defined


def lean_lists(root):
    exported = re.findall(r"^import (Mojolearn\S*)", text_of(root / "lean" / "Mojolearn.lean", *sorted(
        (root / "lean" / "Mojolearn").rglob("*.lean"))), re.M)
    return exported, {p.relative_to(root / "lean").with_suffix("").as_posix().replace("/", ".")
                      for p in (root / "lean").rglob("*.lean")}


def matlab_lists(root):
    package, exported, defined = root / "matlab" / "mojolearn" / "+mojolearn", [], set()
    for path in sorted(package.rglob("*.m")):
        where = path.relative_to(package).with_suffix("").as_posix()
        first = re.search(r"^(?:classdef(?: *\([^)\n]*\))? +|function +(?:[^\n(]*= *)?)(\w+)", path.read_text(encoding="utf-8"), re.M)
        exported.append(where)
        if first:
            defined.add(where.rpartition("/")[0] + "/" * ("/" in where) + first.group(1))
    return exported, defined


#: {language: a function of the checkout's root that answers (the names its lists export, the names it defines)}
READERS = {"r": r_lists, "julia": julia_lists, "rust": rust_lists, "python": python_lists, "lean": lean_lists, "matlab": matlab_lists}

#: {language: ({file: text}, what of its list is not defined)}: a small adapter with one defined name and one that is not
PLANTED = {
    "r": ({"r/mojolearn/NAMESPACE": 'export(relu)\nexport(nn_relu)\nS3method("[[", mojolearn_model)\n',
           "r/mojolearn/R/a.R": "relu <- function(x) x\n`[[.mojolearn_model` <- function(x, i) x\n"}, ["nn_relu"]),
    "julia": ({"julia/Mojolearn.jl/src/a.jl": "export fit!,\n    # why\n    gone\nfit!(m::Model, X) =_fit(m, X)\n"}, ["gone"]),
    "rust": ({"rust/mojolearn/src/lib.rs": "pub use estimators::*;\npub use runtime::{\n    // why\n    Matrix, Gone,\n};\n",
              "rust/mojolearn/src/runtime.rs": "pub struct Matrix;\nstruct Gone;\n"}, ["runtime::Gone"]),
    "python": ({"python_capi/mojolearn_capi/_generated_functions.py":
                "from ._runtime import _made, _lost  # noqa: F401\n\n\ndef f(x):\n    return x\n\n\n"
                "FUNCTIONS = {\n    '': {'f': f, 'g': gone, 'R': _made('R'), 'S': _lost('S')},\n}\nMETHOD_BODIES = {\n}\n"
                "CLASS_METHODS = ()\nFROZEN = {}\nOBJECTS = {\n}\n",
                "python_capi/mojolearn_capi/_runtime.py": "def _made(name):\n    return name\n",
                "python_capi/mojolearn_capi/_generated_constants.py": "E = 2.7\nCONSTANTS = {\n    '': {'e': E},\n}\n",
                "python_capi/mojolearn_capi/_generated_estimators.py":
                "class A(object):\n    pass\n\n\nESTIMATORS = ('A',)\nPUBLIC_DEFS = ()\nMODULES = {\n    'm': ('A', 'B'),\n}\n"},
               ["_generated_estimators.py: B", "_generated_functions.py: _lost", "_generated_functions.py: gone"]),
    "lean": ({"lean/Mojolearn.lean": "import Mojolearn.Runtime\nimport Mojolearn.Gone\n", "lean/Mojolearn/Runtime.lean": "\n"},
             ["Mojolearn.Gone"]),
    "matlab": ({"matlab/mojolearn/+mojolearn/KMeans.m": "classdef KMeans < mojolearn.Model\nend\n",
                "matlab/mojolearn/+mojolearn/+metrics/r2.m": "function varargout = r2_score(varargin)\nend\n"}, ["+metrics/r2"]),
}


@pytest.mark.parametrize("language", sorted(READERS))
def test_every_exported_name_is_defined(language):
    exported, defined = READERS[language](ROOT)
    assert exported, "no list of exports was read"
    lost = sorted(set(exported) - defined)
    assert not lost, "%s exports %d names nothing defines: %s" % (language, len(lost), ", ".join(lost[:80]))


@pytest.mark.parametrize("language", sorted(READERS))
def test_a_name_that_is_exported_and_not_defined_is_found(language, tmp_path):
    files, lost = PLANTED[language]
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    exported, defined = READERS[language](tmp_path)
    assert sorted(set(exported) - defined) == lost


def test_no_generated_r_name_is_defined_twice():
    """A later definition of a name replaces the earlier one without a word in R: a constructor under its method's name."""
    text = text_of(*sorted((ROOT / "r" / "mojolearn" / "R").glob("*.R")))
    found = [a or b for a, b in R_DEFINED.findall(text)]
    twice = sorted({n for n in found if found.count(n) > 1}) if len(set(found)) != len(found) else []
    assert not twice, "defined twice in r/mojolearn/R: %s" % ", ".join(twice)
