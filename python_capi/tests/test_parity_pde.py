# SPDX-License-Identifier: Apache-2.0
"""mojolearn.pde at the Python boundary, through the shipped adapter over the C library (audit parity-tests E, chunk 6,
2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_pde_boundary.py (last held at e8b04101e1^): an input of
another dtype is converted once (a float64 field gives the float32 field's words) and every refusal the old test listed
raises its exception class. The closed-form numerics are native (pde/checks/pde_suite.mojo,
src/checks/native_tests/parity_pde.mojo); the C conformance (src/capi/tests/function_conformance_pde.json) holds a
further eleven refusal texts. Independent tests (pytest -n <cores>).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

pde = ml.pde


def test_other_dtypes_are_converted_once():
    u0 = np.random.default_rng(5).standard_normal(16)
    a = np.asarray(pde.heat(u0, diffusivity=0.1, dt=1.0, steps=2))
    b = np.asarray(pde.heat(u0.astype(np.float32), diffusivity=0.1, dt=1.0, steps=2))
    assert a.dtype == b.dtype == np.float32
    assert a.tobytes() == b.tobytes()


_Z8 = lambda: np.zeros(8, np.float32)  # noqa: E731

REFUSALS = [
    ("heat bc robin", lambda: pde.heat(_Z8(), diffusivity=1.0, dt=0.1, steps=1, bc="robin"), ValueError),
    ("heat method rk4", lambda: pde.heat(_Z8(), diffusivity=1.0, dt=0.1, steps=1, method="rk4"), ValueError),
    ("heat dt 0", lambda: pde.heat(_Z8(), diffusivity=1.0, dt=0.0, steps=1), ValueError),
    ("heat dt nan", lambda: pde.heat(_Z8(), diffusivity=1.0, dt=float("nan"), steps=1), ValueError),
    ("heat steps -1", lambda: pde.heat(_Z8(), diffusivity=1.0, dt=0.1, steps=-1), ValueError),
    ("heat steps bool", lambda: pde.heat(_Z8(), diffusivity=1.0, dt=0.1, steps=True), TypeError),
    ("heat dx rank", lambda: pde.heat(_Z8(), diffusivity=1.0, dt=0.1, steps=1, dx=(1.0, 2.0)), ValueError),
    ("heat 2 points", lambda: pde.heat(np.zeros((2, 8), np.float32), diffusivity=1.0, dt=0.1, steps=1), ValueError),
    ("heat 4-D", lambda: pde.heat(np.zeros((3, 3, 3, 3), np.float32), diffusivity=1.0, dt=0.1, steps=1), ValueError),
    ("heat complex", lambda: pde.heat(np.zeros(8, np.complex64), diffusivity=1.0, dt=0.1, steps=1), TypeError),
    ("heat cg iterations 0",
     lambda: pde.heat(_Z8(), diffusivity=1.0, dt=0.1, steps=1, method="cg", iterations=0), ValueError),
    ("advection weno", lambda: pde.advection(_Z8(), 1.0, dt=0.1, steps=1, scheme="weno"), ValueError),
    ("wave v0 shape",
     lambda: pde.wave(_Z8(), speed=1.0, dt=0.1, steps=1, v0=np.zeros(9, np.float32)), ValueError),
    ("shallow water hu shape",
     lambda: pde.shallow_water(np.ones((4, 4), np.float32), np.zeros((4, 5), np.float32),
                               np.zeros((4, 4), np.float32), steps=1), ValueError),
    ("shallow water 1-D",
     lambda: pde.shallow_water(np.ones(8, np.float32), np.zeros(8, np.float32), np.zeros(8, np.float32), steps=1),
     ValueError),
    ("shallow water bc dirichlet",
     lambda: pde.shallow_water(np.ones((4, 4), np.float32), np.zeros((4, 4), np.float32),
                               np.zeros((4, 4), np.float32), steps=1, bc="dirichlet"), ValueError),
    ("burgers 2-D", lambda: pde.spectral_burgers(np.zeros((4, 4), np.float32), viscosity=0.1, dt=0.1, steps=1),
     ValueError),
    ("poisson length 0", lambda: pde.spectral_poisson(_Z8(), length=0.0), ValueError),
]


@pytest.mark.parametrize("name,call,error", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_refusals(name, call, error):
    with pytest.raises(error):
        call()
