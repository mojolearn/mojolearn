#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Invariant checks of the linear-algebra and manifold surface that carries no arithmetic (lane oracle-G3b,
2026-12-04). Read statically (`ast` and the Mojo source text; the package is never imported); exit 1 on a mismatch.

    python3 -I tools/oracle/check_linalg_surface.py

The profile constants of `mojolearn.linalg` (core/schema/constants/constants.json) are the names and numbers the
   compiled contract carries (gemm/contract.mojo), which the binary reads back and `profile()` reports; a constant
   that drifted from the contract would make `require_identical` / the profile admission refuse or, worse, quote a
   profile the binary does not compute:
     PROFILE == GEMM_NUMERICAL_PROFILE (its default, non-experiment branch), PROFILE_FAMILY its prefix before
     `.v`, PROFILE_VERSION == GEMM_NUMERICAL_PROFILE_VERSION (default branch); PROFILE_BF16 / PROFILE_INT8 end in
     `.v{LOWBIT_PROFILE_VERSION}`, PROFILE_INT15 in `.v{INT15_PROFILE_VERSION}`; INT15_MAX_K == INT15_MAX_K of the
     contract.
(The old second check, the old package's module `__all__` lists against a snapshot, is removed: see above main.)

# oracle-invariant: mojolearn.linalg.PROFILE mojolearn.linalg.PROFILE_FAMILY mojolearn.linalg.PROFILE_VERSION
# oracle-invariant: mojolearn.linalg.PROFILE_BF16 mojolearn.linalg.PROFILE_INT8 mojolearn.linalg.PROFILE_INT15
# oracle-invariant: mojolearn.linalg.INT15_MAX_K
"""
import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
#: the public constants' one definition (old-python-tools, 2026-12-08: the core's schema, which every adapter's
#: `linalg` constants are generated from; the old package's _linalg_impl.py copy is no longer read)
CONSTANTS_JSON = ROOT / "src" / "core" / "schema" / "constants" / "constants.json"


def _py_constants(module):
    """{name: value} of the public module `module`'s constants in CONSTANTS_JSON."""
    return {row["name"]: row.get("value") for row in json.loads(CONSTANTS_JSON.read_text())["constants"]
            if row.get("module") == module}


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
    py = _py_constants("linalg")
    mojo = (ROOT / "src" / "gemm" / "contract.mojo").read_text()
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


# old-python-tools (2026-12-08): check 2 (the literal `__all__` of the old package's linalg.py, manifold.py, umap.py and
# importers/__init__.py against tools/oracle/public_api_0.9.1.json) is removed: its subject was the old package's own
# module files. The adapters' public modules are generated from the manifest (capi/mojolearn_api.json), and
# tools/ops/python_adapter_parity.py compares that surface with the old one while the old package exists.


def main():
    errors = []
    check_profiles(errors)
    for e in errors:
        print("FAIL", e)
    print(f"check_linalg_surface: {'FAIL' if errors else 'PASS'} ({len(errors)} errors)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
