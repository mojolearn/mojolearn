#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Invariant checks of the linear-algebra and manifold surface that carries no arithmetic (lane oracle-G3b,
2026-12-04). Read statically (`ast` and the Mojo source text; the package is never imported); exit 1 on a mismatch.

    python3 -I tools/oracle/check_linalg_surface.py

1. The profile constants of `mojolearn.linalg` (python/mojolearn/_linalg_impl.py) are the names and numbers the
   compiled contract carries (gemm/contract.mojo), which the binary reads back and `profile()` reports; a constant
   that drifted from the contract would make `require_identical` / the profile admission refuse or, worse, quote a
   profile the binary does not compute:
     PROFILE == GEMM_NUMERICAL_PROFILE (its default, non-experiment branch), PROFILE_FAMILY its prefix before
     `.v`, PROFILE_VERSION == GEMM_NUMERICAL_PROFILE_VERSION (default branch); PROFILE_BF16 / PROFILE_INT8 end in
     `.v{LOWBIT_PROFILE_VERSION}`, PROFILE_INT15 in `.v{INT15_PROFILE_VERSION}`; INT15_MAX_K == INT15_MAX_K of the
     contract and is the bound the contract's clause W-4 states (gemm/IDENTICAL_LOWBIT_CONTRACT.md).
2. The modules `linalg`, `manifold`, `umap` and `importers` have no behaviour of their own: every name of their
   literal `__all__` is a row of its own in the pinned public snapshot (tools/oracle/public_api_0.9.1.json), as
   `<module>.<name>` or as the package-level name it re-exports.

# oracle-invariant: mojolearn.linalg.PROFILE mojolearn.linalg.PROFILE_FAMILY mojolearn.linalg.PROFILE_VERSION
# oracle-invariant: mojolearn.linalg.PROFILE_BF16 mojolearn.linalg.PROFILE_INT8 mojolearn.linalg.PROFILE_INT15
# oracle-invariant: mojolearn.linalg.INT15_MAX_K
# oracle-invariant: mojolearn.linalg mojolearn.manifold mojolearn.umap mojolearn.importers
"""
import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = ROOT / "python" / "mojolearn"


def _py_constants(path):
    """Module-level constants of `path`, evaluated from literals, f-strings over earlier constants included."""
    env = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                env[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(path), "eval"),
                                               {"__builtins__": {}}, dict(env))
            except Exception:
                pass
    return env


def _mojo_comptime(text, name):
    """The default (last, `else`) value of `comptime NAME = ...` in gemm/contract.mojo."""
    m = re.search(r"^comptime " + name + r"\s*=\s*(\(.*?\)\n|.*?\n)", text, re.S | re.M)
    if not m:
        raise SystemExit(f"gemm/contract.mojo: no comptime {name}")
    value = m.group(1)
    if "else" in value:
        value = value.rsplit("else", 1)[1]
    value = value.strip().rstrip(")").strip()
    return ast.literal_eval(value)


def check_profiles(errors):
    py = _py_constants(PKG / "_linalg_impl.py")
    mojo = (ROOT / "gemm" / "contract.mojo").read_text()
    profile = _mojo_comptime(mojo, "GEMM_NUMERICAL_PROFILE")
    version = _mojo_comptime(mojo, "GEMM_NUMERICAL_PROFILE_VERSION")
    lowbit = _mojo_comptime(mojo, "LOWBIT_PROFILE_VERSION")
    int15 = _mojo_comptime(mojo, "INT15_PROFILE_VERSION")
    max_k = _mojo_comptime(mojo, "INT15_MAX_K")
    want = {
        "PROFILE": profile,
        "PROFILE_FAMILY": profile.rsplit(".v", 1)[0],
        "PROFILE_VERSION": version,
        "INT15_MAX_K": max_k,
    }
    for name, value in want.items():
        if py.get(name) != value:
            errors.append(f"linalg.{name} = {py.get(name)!r}, the contract says {value!r}")
    if py.get("PROFILE") != f"{py.get('PROFILE_FAMILY')}.v{py.get('PROFILE_VERSION')}":
        errors.append("linalg.PROFILE is not PROFILE_FAMILY.vPROFILE_VERSION")
    for name, v in (("PROFILE_BF16", lowbit), ("PROFILE_INT8", lowbit), ("PROFILE_INT15", int15)):
        if not str(py.get(name, "")).endswith(f".v{v}"):
            errors.append(f"linalg.{name} = {py.get(name)!r} does not carry the contract's version v{v}")
    w4 = (ROOT / "gemm" / "IDENTICAL_LOWBIT_CONTRACT.md").read_text()
    if not re.search(r"\| W-4 \|[^\n]*k <= " + str(max_k), w4):
        errors.append(f"contract clause W-4 does not state k <= {max_k}")


def _literal_all(path):
    names = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                try:
                    names += list(ast.literal_eval(node.value))
                except ValueError:
                    pass  # a computed extension (scikit-learn's layout): those names are rows of their own modules
    return names


def check_modules(errors):
    snap = json.loads((ROOT / "tools" / "oracle" / "public_api_0.9.1.json").read_text())["names"]
    rows = {(e["submodule"] or "", e["name"]) for e in snap}
    top = {e["name"] for e in snap if not e["submodule"]}
    for module, path in (("linalg", PKG / "linalg.py"), ("manifold", PKG / "manifold.py"),
                         ("umap", PKG / "umap.py"), ("importers", PKG / "importers" / "__init__.py")):
        if (("", module)) not in rows:
            errors.append(f"{module}: not a row of the snapshot")
        names = _literal_all(path)
        if not names:
            errors.append(f"{module}: no literal __all__")
        for name in names:
            if (module, name) not in rows and name not in top:
                errors.append(f"{module}.{name}: in __all__ but not a row of the snapshot")


def main():
    errors = []
    check_profiles(errors)
    check_modules(errors)
    for e in errors:
        print("FAIL", e)
    print(f"check_linalg_surface: {'FAIL' if errors else 'PASS'} ({len(errors)} errors)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
