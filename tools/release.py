#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`python3 tools/release.py ...` is `pixi run release ...`: the release of the core's C library and the Python
adapter over it, tools/release_capi.py (its docstring lists the steps; `candidate --commit SHA` is a measurement
build). This name stays because the rules and the tools' docs say `tools/release.py candidate`.

The old step graph that lived here (the Release class: the old Python package's bindings, legs, packs, reuse plan,
gates and ledger, with tools/release_reuse.py, release_host_build.py, release_ptx_assembly.py, release_github_build.py,
release_linux_build.sh, release061_remote_build.sh and the rest of tools/release_*.py but release_capi.py,
release_core_columns.py and release_evidence_set.py) built and smoked the old package, deleted with bindings/. It was
deleted by lane leftovers-tools, 2026-12-09; recoverable at 6911e48025."""
import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import release_capi
    raise SystemExit(release_capi.main())
