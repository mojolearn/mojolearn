# SPDX-License-Identifier: Apache-2.0
"""The glue library's role table (lane w120-glue-tests, 2026-12-14; tools/ops/gen_glue_lib.py, docs/ADAPTERS_GLUE_TESTS.md):
every C function of the public header has exactly one place (generated from its role, written by hand in
src/capi/tests/glue/glue_runtime.c, or refused as an interchange entry), every parameter of a generated one has a role,
and the three member entries and the three construction entries share their canonical names. Reads files only;
compiles nothing."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import gen_capi_stub  # noqa: E402
import gen_glue_lib  # noqa: E402

HEADER = ROOT / "src" / "capi" / "mojolearn_core.h"
RUNTIME = ROOT / "src" / "capi" / "tests" / "glue" / "glue_runtime.c"


def _functions():
    return gen_capi_stub.header_functions(gen_capi_stub.header_text(str(HEADER)))


def test_every_header_function_has_one_place():
    defined = gen_glue_lib.runtime_definitions(RUNTIME.read_text(encoding="utf-8"))
    assert gen_glue_lib.check(_functions(), defined) == []


def test_every_parameter_of_a_generated_wrapper_has_a_role():
    # render raises TableError naming a function and a parameter without a role
    text = gen_glue_lib.render(_functions())
    generated = set(re.findall(r"^int64_t\s+((?:glue_gen_)?mojolearn_\w+)\s*\(", text, flags=re.M))
    for name, _p in _functions():
        if name in gen_glue_lib.SPECIAL:
            assert name not in generated
        elif name in gen_glue_lib.WRAPPED:
            assert "glue_gen_" + name in generated
        else:
            assert name in generated


def test_the_one_member_operation_and_the_one_construction():
    roles = gen_glue_lib.ROLES
    for name in ("mojolearn_member_fit", "mojolearn_member_call", "mojolearn_member_call_named"):
        assert roles[name]["canon"] == "member.op"
        labels = [s[1] if s[0] not in ("op", "classes", "set") else s[0] for s in roles[name]["ins"]]
        # one token order for the three (docs: "the three member entries are one call")
        assert labels == ["set", "family", "state", "op", "x", "y", "weights", "keywords", "arrays", "classes"]
    for name in ("mojolearn_estimator_new_named", "mojolearn_estimator_new_with_handles",
                 "mojolearn_estimator_new_with_block"):
        assert roles[name]["canon"] == "estimator.new"
        assert [s[1] for s in roles[name]["ins"]] == ["name", "values", "arrays", "x"]
