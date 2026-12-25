# SPDX-License-Identifier: Apache-2.0
"""Lane w876: tools/ops/gen_verify_table.py `check_same_as`: a "same_as" pair whose digests can never be equal (each a
RESULT of a method call of its own class, whose name the digest holds) is refused when the table is written. The planted
fault is the form run r44 found: ElasticNet.predict held to Lasso.predict's digest.

    python3 -m pytest -q tools/tests/test_gen_verify_same_as.py
"""
import importlib.util
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(OPS))
_SPEC = importlib.util.spec_from_file_location("gen_verify_table_same_as", OPS / "gen_verify_table.py")
T = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(T)

BY_CLASS = {name: {"name": name, "methods": [{"name": "fit"}, {"name": "predict"},
                                             {"name": "capture", "outputs": [{"name": "p", "kind": "state"}]}]}
            for name in ("Lasso", "ElasticNet")}


def _lane(name, estimator, same_as="", method="predict", **call):
    calls = [{"method": "fit"}, dict({"method": method, "digest": True}, **call)]
    return {"name": name, "kind": 0, "same_as": same_as, "src": {"estimator": estimator, "calls": calls}}


def test_two_classes_calls_can_never_agree():
    with pytest.raises(T.TableError, match="ElasticNet.predict and the other's of Lasso.predict"):
        T.check_same_as([_lane("a", "Lasso"), _lane("b", "ElasticNet", "a")], BY_CLASS)


def test_one_class_is_served():
    T.check_same_as([_lane("a", "Lasso"), _lane("b", "Lasso", "a")], BY_CLASS)


def test_forms_whose_digest_names_no_class_call_are_left_to_the_run():
    # a state a call made, and a call on a make's state, are digested under their own state's words
    T.check_same_as([_lane("a", "Lasso", method="capture"), _lane("b", "ElasticNet", "a", method="capture")], BY_CLASS)
    T.check_same_as([_lane("a", "Lasso"), _lane("b", "ElasticNet", "a", on=0)], BY_CLASS)


def test_a_missing_or_own_name_is_still_refused():
    for other in ("gone", "b"):
        with pytest.raises(T.TableError, match="names no other lane"):
            T.check_same_as([_lane("b", "Lasso", other)], BY_CLASS)
