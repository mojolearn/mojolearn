# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of GaussianRandomProjection / SparseRandomProjection (lane typed-core-L5, 2026-12-04; docs/plans/TYPED_CORE.md):
the decisions the door (bindings/rp_native_door.mojo) took inline between UNPACK and the driver call, as typed
functions of typed words. Python-free (`*_run.mojo`, tools/python_free_dirs.sh).

    rp_check_components(kc)                      an explicit n_components must be > 0 (the door's words)
    rp_density(d, auto, given)                   the sparse density: 1/sqrt(d) for "auto", else the given value
    rp_density_ok(density)                       the range ]0, 1] (the door raises with Python's repr of the value)
    rp_fit_fused_ok(auto, inverse, sparse_input) the driver may fuse the fit (an explicit width, no inverse, dense X)
    rp_check_features(width, fitted, name)       transform's feature-count refusal
    rp_project_tiled(inverse, sparse_input, unchecked)
                                                 the projection's route word: 0 plain product, 1 tiled, 2 tiled and X
                                                 not yet tested finite

Every function is the door's own expression moved here (no value changes; TYPED_CORE.md section 4 form, the table is
in ~/mojolearn-evidence/briefs-20261204/typed-core-L5-RESULT.md).
"""
from std.math import sqrt


def rp_check_components(kc: Int) raises:
    if kc <= 0:
        raise Error("n_components must be greater than 0, got " + String(kc))


@always_inline
def rp_density(d: Int, auto: Bool, given: Float64) -> Float64:
    return 1.0 / sqrt(Float64(d)) if auto else given


@always_inline
def rp_density_ok(density: Float64) -> Bool:
    return density > 0 and density <= 1


@always_inline
def rp_fit_fused_ok(auto: Bool, inverse: Bool, sparse_input: Bool) -> Bool:
    return not auto and not inverse and not sparse_input


def rp_check_features(width: Int, fitted: Int, name: String) raises:
    if width != fitted:
        raise Error("X has " + String(width) + " features, but " + name + " is expecting " + String(fitted))


@always_inline
def rp_project_tiled(inverse: Bool, sparse_input: Bool, unchecked: Bool) -> Int:
    var tiled = not inverse and not sparse_input
    return (2 if unchecked else 1) if tiled else 0
