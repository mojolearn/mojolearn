# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP option parity (lane/algos-decomp, 2026-09-27): what is accepted and
what is refused by name. Construction validates, so these need no binary.

    .pixi/envs/test/bin/python -m pytest bindings/mojolearn/tests/test_umap_options.py -q
"""
import pytest

from mojolearn._umap_impl import UMAP


@pytest.mark.parametrize("kw", [
    dict(metric="manhattan"), dict(metric="cosine"), dict(metric="chebyshev"), dict(metric="sqeuclidean"),
    dict(metric="minkowski", metric_kwds={"p": 3.0}), dict(local_connectivity=2.5), dict(n_components=1),
    dict(n_components=12), dict(init="random"), dict(init="pca"), dict(a=1.5, b=0.8),
    dict(init="multi_component"),
])
def test_accepted(kw):
    UMAP(**kw)


@pytest.mark.parametrize("kw, err", [
    (dict(densmap=True), NotImplementedError),
    (dict(output_metric="haversine"), NotImplementedError),
    (dict(metric="hamming"), ValueError),
    # A callable metric is refused natively as a non-string, before it is
    # called (bindings/umap_parameters_native_door.mojo `_string`).
    (dict(metric=lambda a, b: 0.0), TypeError),
    (dict(metric="manhattan", metric_kwds={"p": 3}), ValueError),
    (dict(a=1.0), ValueError),
    (dict(a=-1.0, b=1.0), ValueError),
    (dict(init="tswspectral"), ValueError),
    (dict(local_connectivity=-1.0), ValueError),
    (dict(n_components=33), ValueError),
])
def test_refused_by_name(kw, err):
    with pytest.raises(err):
        UMAP(**kw)


def test_target_metric_refused_by_name():
    # The target is checked inside the compiled fit (bindings/mani_umap_native_door.mojo),
    # before any kernel runs.
    X = [[float(i), float(i % 3)] for i in range(10)]
    m = UMAP(target_metric="hamming", n_neighbors=2)
    with pytest.raises(NotImplementedError):
        m.fit(X, [0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
