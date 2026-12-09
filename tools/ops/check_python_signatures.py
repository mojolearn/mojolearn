#!/usr/bin/env python3
"""The Python adapter's ctypes declarations agree with the C header (2026-12-09).

Why. python_capi/mojolearn_capi/_runtime.py declares every C entry once, by hand, in `_SIGNATURES` (name -> argument
types; every entry returns int64_t). ctypes checks nothing against the header: a missing argument or an int64_t
declared as a pointer passes import and corrupts the call. This check reads the two texts (no compiler, no import of
the package, no library) and fails when they differ, so the table cannot drift from src/capi/mojolearn_core.h.

The comparison, per function of the header (`int64_t mojolearn_<name>(...);`):
  - `_SIGNATURES` names no function the header lacks (a header function the adapter never calls need not be declared);
  - the argument count is equal;
  - each argument's KIND is the one the runtime's stated convention gives its C type:
      int64_t                           -> _I   (c_int64)
      double                            -> _D   (c_double)
      const char *                      -> _S   (c_char_p)
      const char *const *               -> _PS  (POINTER(c_char_p))
      int64_t * / const int64_t *       -> _PI  (POINTER(c_int64)), or _V where the runtime passes an address
      double * / const double *         -> _PD  (POINTER(c_double)), or _V
      any other pointer                 -> _V   (c_void_p)
    A scalar declared as a pointer, a pointer declared as a scalar, or a pointer kind of the wrong pointee fails.

rc 0 clean; rc 1 with one line per problem; rc 2 when a file it reads is missing or the table is not found.
Usage: python3 tools/ops/check_python_signatures.py [--root DIR]
"""
from __future__ import annotations

import ast
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADER = "src/capi/mojolearn_core.h"
RUNTIME = "python_capi/mojolearn_capi/_runtime.py"

PROTOTYPE = re.compile(r"^int64_t\s+(mojolearn_\w+)\s*\(([^;{]*?)\)\s*;", re.M | re.S)


def _strip_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", " ", text, flags=re.S)


def header_functions(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, params in PROTOTYPE.findall(_strip_comments(text)):
        params = " ".join(params.split())
        out[name] = [] if params in ("", "void") else [p.strip() for p in params.split(",")]
    return out


def c_kinds(param: str) -> set[str]:
    """The ctypes kinds the convention allows for one C parameter (its name removed)."""
    ctype = re.sub(r"\b[A-Za-z_]\w*$", "", param).strip() if not param.endswith("*") else param
    ctype = re.sub(r"\s*\*\s*", "*", ctype).replace(" const", "const")
    compact = ctype.replace(" ", "")
    if "*" not in compact:
        return {"_D"} if compact in ("double", "constdouble") else {"_I"}
    if compact in ("constchar*",):
        return {"_S"}
    if compact in ("constchar*const*",):
        return {"_PS"}
    if compact in ("int64_t*", "constint64_t*"):
        return {"_PI", "_V"}
    if compact in ("double*", "constdouble*"):
        return {"_PD", "_V"}
    return {"_V"}


def runtime_signatures(text: str) -> dict[str, list[str]] | None:
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_SIGNATURES" for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                return None
            out = {}
            for key, value in zip(node.value.keys, node.value.values):
                if not isinstance(key, ast.Constant) or not isinstance(value, ast.Tuple):
                    return None
                out[key.value] = [ast.unparse(e) for e in value.elts]
            return out
    return None


def problems(header_text: str, runtime_text: str) -> list[str] | None:
    want = header_functions(header_text)
    have = runtime_signatures(runtime_text)
    if have is None or not want:
        return None
    out = []
    # a header function the adapter does not call is not declared and is not a problem: nothing can call it wrongly
    for name in sorted(set(have) - set(want)):
        out.append(f"{name}: in _SIGNATURES, not in the header")
    for name in sorted(set(want) & set(have)):
        if len(want[name]) != len(have[name]):
            out.append(f"{name}: the header has {len(want[name])} arguments, _SIGNATURES has {len(have[name])}")
            continue
        for index, (param, kind) in enumerate(zip(want[name], have[name])):
            allowed = c_kinds(param)
            if kind not in allowed:
                out.append(f"{name}: argument {index + 1} `{param}` is declared {kind}; the convention gives "
                           f"{' or '.join(sorted(allowed))}")
    return out


def main(argv: list[str]) -> int:
    root = argv[argv.index("--root") + 1] if "--root" in argv else REPO
    try:
        with open(os.path.join(root, HEADER), encoding="utf-8") as fh:
            header_text = fh.read()
        with open(os.path.join(root, RUNTIME), encoding="utf-8") as fh:
            runtime_text = fh.read()
    except OSError as err:
        print(f"check_python_signatures: {err}")
        return 2
    found = problems(header_text, runtime_text)
    if found is None:
        print("check_python_signatures: no prototypes in the header or no literal _SIGNATURES table in the runtime")
        return 2
    for line in found:
        print(f"check_python_signatures: {line}")
    print(f"check_python_signatures: {len(header_functions(header_text))} header functions, {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
