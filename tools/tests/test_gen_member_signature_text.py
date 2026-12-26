# SPDX-License-Identifier: Apache-2.0
"""The signature texts a Session's estimator call is bound by (lane w907, 2026-12-25): `class_signature_text` and
`member_signature_text` of tools/ops/gen_member_schema.py, read by src/autograd/session_member.mojo
`_member_signature_read`. The expected texts are written from scikit-learn's own signatures. No build.

    python3 -m pytest -q tools/tests/test_gen_member_signature_text.py
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("gen_member_schema", ROOT / "tools" / "ops" / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


@pytest.fixture(scope="module")
def classes():
    estimators, _digest = gen.load()
    return {e["name"]: e for e in estimators}


@pytest.mark.parametrize("name, want", [
    ("KMeans", "n_clusters"),  # KMeans(n_clusters=8, *, ...)
    ("StandardScaler", ""),  # StandardScaler(*, ...)
    ("Ridge", "alpha"),  # Ridge(alpha=1.0, *, ...)
    ("BaggingRegressor", "estimator,n_estimators"),  # BaggingRegressor(estimator=None, n_estimators=10, *, ...)
    ("Pipeline", "steps|1||"),  # Pipeline(steps, *, ...)
    ("GridSearchCV", "estimator,param_grid|2||"),  # GridSearchCV(estimator, param_grid, *, ...)
    ("make_pipeline", "steps|1|steps|Pipeline"),  # make_pipeline(*steps, ...)
])
def test_class(classes, name, want):
    assert gen.class_signature_text(classes[name]) == want


@pytest.mark.parametrize("name, method, want", [
    ("Ridge", "fit", "@X,@y,@sample_weight"),
    ("PCA", "fit", "@X,-y"),
    ("RFE", "get_support", "|indices=get_support_indices=indices"),
])
def test_method(classes, name, method, want):
    row = next(m for m in classes[name]["methods"] if m["name"] == method)
    assert gen.member_signature_text(row) == want


def test_flags_and_their_refusal(classes):
    row = next(m for m in classes["GaussianProcessRegressor"]["methods"] if m["name"] == "predict")
    own, flags, refusal = gen.member_signature_text(row).split("|")
    assert own == "@X"
    assert flags == "return_std=predict_std=mean=std,return_cov=predict_cov=mean=cov"
    assert "at most one of return_std or return_cov" in refusal
