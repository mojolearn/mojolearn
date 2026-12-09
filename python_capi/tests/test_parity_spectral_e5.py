# SPDX-License-Identifier: Apache-2.0
"""Spectral embedding and clustering at the Python boundary (audit parity-tests E, chunk 5, 2026-12-09): the
refusals of hook-carrying arguments the old package's bindings/mojolearn/tests/test_spectral_native_boundary.py (at
e8b04101e1^) held, which no current file does. A refused argument is refused WITHOUT running any of its Python
hooks (its `__class__` property, `__int__`, `__float__`, `__bool__`, `shape`, `__array__`, its metaclass's
`__name__`, NumPy's printing callbacks): AGENTS.md part 2, "Testing is in Mojo", callback refusal at the Python
boundary. The embedding's numbers are the native spectral checks (src/checks/native_tests/spectral_*.mojo); chunk 7's
python_capi/tests/test_parity_spectral.py holds the parameter refusals, shapes and predict boundary.

No expected value is computed: the assertions are the exception class, the words that name the refused type, and
that no hook ran.

Every name called exists in python_capi/mojolearn_capi/_generated_estimators.py (SpectralClustering,
SpectralEmbedding) and _generated_functions.py (FUNCTIONS 'manifold': spectral_embedding).

PARALLEL PLAN: every test is independent (no shared state, no file written): `pytest -n <cores>` splits them.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml


@pytest.mark.parametrize("parameter", ["n_components", "n_neighbors", "random_state", "affinity"])
def test_standalone_embedding_admits_scalars_without_their_hooks(parameter):
    calls = []

    class ConversionHook:
        @property
        def __class__(self):
            calls.append("class")
            return int

        def __int__(self):
            calls.append("int")
            return 2

        def __float__(self):
            calls.append("float")
            return 2.0

    with pytest.raises(TypeError):
        ml.manifold.spectral_embedding(np.eye(4, dtype=np.float32), **{parameter: ConversionHook()})
    assert calls == []


def test_standalone_embedding_refuses_an_input_shape_hook():
    calls = []

    class ShapeHook:
        @property
        def shape(self):
            calls.append("shape")
            return (4, 4)

        def __array__(self, *args, **kwargs):
            calls.append("array")
            return np.eye(4, dtype=np.float32)

    with pytest.raises(TypeError):
        ml.manifold.spectral_embedding(ShapeHook(), n_components=2, affinity="precomputed")
    assert calls == []


@pytest.mark.parametrize("flag", ["norm_laplacian", "drop_first"])
def test_standalone_flag_refusal_names_the_type_without_its_metaclass_name(flag):
    calls = []

    class NamingMeta(type):
        @property
        def __name__(cls):
            calls.append("name")
            return "spoofed"

    class BadBool(metaclass=NamingMeta):
        def __bool__(self):
            calls.append("bool")
            return True

    with pytest.raises(TypeError, match="BadBool"):
        ml.manifold.spectral_embedding(np.eye(4, dtype=np.float32), **{flag: BadBool()})
    assert calls == []


@pytest.mark.parametrize("clustering,parameter", [
    (False, "random_state"), (False, "eigen_solver"), (False, "eigen_tol"),
    (True, "random_state"), (True, "eigen_solver"),
])
@pytest.mark.parametrize("printing", ["formatter", "override_repr"])
def test_spectral_scalar_refusal_does_not_invoke_numpy_printing(clustering, parameter, printing):
    calls = []

    def forbidden(value):
        calls.append("printing")
        raise AssertionError("NumPy Python printing callback executed")

    if printing == "override_repr" and printing not in np.get_printoptions():
        pytest.skip("this NumPy has no override_repr option; the formatter case still runs")
    options = {parameter: np.array(-1, dtype=np.int64)}
    model = (ml.SpectralClustering(n_clusters=2, n_components=2, n_neighbors=2, **options)
             if clustering else ml.SpectralEmbedding(n_components=2, n_neighbors=2, **options))
    option = {"all": forbidden} if printing == "formatter" else forbidden
    error = NotImplementedError if parameter == "eigen_solver" else ValueError
    with np.printoptions(**{printing: option}):
        with pytest.raises(error):
            model.fit(np.eye(4, dtype=np.float32))
    assert calls == []
