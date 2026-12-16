# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN leaf: the typed address casts and loads of the metrics entries
(`_f32_ptr`, `_i32_ptr`, `_load_i32`, `_load_f32`), moved verbatim out of
metrics/mojolearn_metrics_run.mojo by lane metrics-split-1 (2026-11-28), so
the score binding (bindings/score_entries_pack.mojo) reads them without that
file's import of metrics/estimator.mojo (every metric kernel). Typed Mojo
only, no Python import (tools/python_free_dirs.sh)."""
from core.hostptr import f32_ptr, i32_ptr, read_f32, read_i32


def _f32_ptr(addr: Int) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    return f32_ptr(addr)


def _i32_ptr(addr: Int) raises -> MutPointer[Int32, MutUntrackedOrigin]:
    return i32_ptr(addr)


def _load_i32(addr: Int, n: Int) raises -> List[Int32]:
    return read_i32(addr, max(0, n))


def _load_f32(addr: Int, n: Int) raises -> List[Float32]:
    return read_f32(addr, max(0, n))
