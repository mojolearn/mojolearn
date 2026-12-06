# SPDX-License-Identifier: Apache-2.0
"""The generated adapter against the existing `mojolearn` package, when both are importable in one environment: for
every served estimator, fit both on the conformance fixture with the case's values and require EQUAL BYTES (dtype,
shape and every element) for every output of every offered call and every served fitted attribute, and the same
digest. A difference that the old package has by a recorded Python surface defect (docs/plans/C_LIBRARY_PASS3_SPEC.md
section 7.4, P1-P44) is skipped with its number and reason (KNOWN below), never loosened; any other difference fails.

This is the comparison Andrew asked for before the old package is retired (docs/plans/PYTHON_ADAPTER_PARITY.md is its
static half). One test per estimator case: independent (pytest -n <cores>)."""
import pytest

import conformance_generated as C

np = pytest.importorskip("numpy")
old = pytest.importorskip("mojolearn", reason="the existing mojolearn package is not importable here")

import mojolearn_capi as ml  # noqa: E402,F401
from mojolearn_capi import _generated_estimators as gen  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

OP_FIT = 3  # capi/mojolearn_core.h MOJOLEARN_OP_FIT

# (estimator or "*", output or attribute name) -> the recorded defect that makes the old package differ
KNOWN = {
    ("*", "digest_"): "P34: the digest is the core's (Andrew, 2026-12-06; lane M-DIGEST, core/member_digest.mojo); the "
                      "existing package's digest_ switches to it in the Python pass",
    ("*", "training_digest_"): "P34: as digest_ (the core's training digest)",
    ("EllipticEnvelope", "score_samples"): "P43: the old package returns float32 where it documents float64",
    ("EllipticEnvelope", "decision_function"): "P43: the old package returns float32 where it documents float64",
    ("GaussianRandomProjection", "inverse_transform"): "P36: the pseudo-inverse is computed in core for both "
                                                       "adapters by lane M-XDEC (bits change)",
    ("SparseRandomProjection", "inverse_transform"): "P36: as GaussianRandomProjection",
}


def known(est, name):
    return KNOWN.get((est, name)) or KNOWN.get(("*", name))


def fixture_x(name):
    fx = C.FIXTURES[name]
    return np.asarray(fx["x"], dtype=np.float64).reshape(fx["rows"], fx["cols"])


def case_y(cls, fx):
    slot = cls._FIT
    if slot.inputs & rt._IN["y_codes"]:
        return np.asarray(fx["y_codes"], dtype=np.int64)
    if slot.inputs & rt._IN["y"]:
        return np.asarray(fx["y"], dtype=np.float64)
    return None


def as_array(v):
    return v if isinstance(v, (int, float, bool, str, list)) or v is None else np.asarray(v)


def assert_same(est, name, a, b, known_found):
    """Equal bytes: the same dtype, shape and elements (a scalar by its value, NaN equal to NaN). A difference by a
    recorded defect is collected in `known_found` (the test goes on comparing every other output and skips with the
    reasons at the end, so a known difference never hides an unknown one); any other difference fails at once."""
    a, b = as_array(a), as_array(b)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        same = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        detail = "%s %s vs %s %s" % (a.dtype, a.shape, b.dtype, b.shape)
    else:
        try:
            same = (a == b) or (a != a and b != b)
        except Exception:
            same = False
        detail = "%r vs %r" % (a, b)
    if not same:
        why = known(est, name)
        if why:
            known_found.append("%s.%s: %s" % (est, name, why))
            return
        raise AssertionError("%s.%s differs from the old package (generated adapter vs old: %s)" % (est, name, detail))


IDS = [c["estimator"] for c in C.CASES]


@pytest.mark.parametrize("case", C.CASES, ids=IDS)
def test_same_bytes_as_the_existing_package(case):
    est = case["estimator"]
    old_cls = getattr(old, est, None)
    if old_cls is None:
        pytest.skip("the old package has no public %s" % est)
    new_cls = getattr(gen, est)
    fx = C.FIXTURES[case["fixture"]]
    X = fixture_x(case["fixture"])
    y = case_y(new_cls, fx)
    params = {k: (np.asarray(v, dtype=np.float64) if isinstance(v, list) else v) for k, v in case["construct"]}
    new = new_cls(**params)
    ref = old_cls(**params)
    if y is None:
        new.fit(X)
        ref.fit(X)
    else:
        new.fit(X, y)
        ref.fit(X, y)
    found = []
    for slot in gen._METHODS:
        if slot.estimator != est.encode("utf-8") or slot.op == OP_FIT or slot.op == rt.OP_PARTIAL_FIT:
            continue
        name = slot.name.decode()
        if not hasattr(ref, name):
            continue
        if slot.output == rt._OUT["scalar"]:
            args = (X,) if y is None or not slot.takes_y else (X, y)
            assert_same(est, name, getattr(new, name)(*args), getattr(ref, name)(*args), found)
        elif slot.output == rt._OUT["rows"]:
            assert_same(est, name, getattr(new, name)(X), getattr(ref, name)(X), found)
    for attr in new_cls._ATTRIBUTE_NAMES:
        try:
            want = getattr(ref, attr)
        except AttributeError:
            continue
        assert_same(est, attr, getattr(new, attr), want, found)
    if case["digest"] and ml.column()["numeric_mode"] == "identical" and hasattr(ref, "digest_"):
        assert_same(est, "digest_", new.fitted_digest(), ref.digest_, found)
    if found:
        pytest.skip("differs from the old package only by recorded defects: %s" % "; ".join(found))
