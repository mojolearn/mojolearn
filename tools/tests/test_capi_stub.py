# SPDX-License-Identifier: Apache-2.0
"""The stub core library's export list (lane w18-stub, 2026-12-12; tools/ops/gen_capi_stub.py): every C function of the
public header is exported by the stub, by its own definition or by the generated default, and the stub defines nothing
the header does not declare. Fails when the parse misses a declaration (a new function, a new layout of one) or the
stub drifts from the header. Reads files only; compiles nothing."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import gen_capi_stub  # noqa: E402

HEADER = ROOT / "src" / "capi" / "mojolearn_core.h"
STUB = ROOT / "src" / "capi" / "tests" / "stub" / "mojolearn_stub.c"


def _header_names_by_line():
    """Every `mojolearn_<name>(` that opens a line of code in the headers outside comments: an independent count of
    the declarations the generator's parse must find."""
    code = re.sub(r"/\*.*?\*/", " ", gen_capi_stub.header_text(str(HEADER)), flags=re.S)
    return re.findall(r"^int64_t\s+(mojolearn_\w+)\s*\(", code, flags=re.M)


def test_the_parse_finds_every_declaration():
    parsed = [n for n, _p in gen_capi_stub.header_functions(gen_capi_stub.header_text(str(HEADER)))]
    by_line = _header_names_by_line()
    assert parsed == by_line, "the generator's parse differs from the headers' declarations: %s" % (
        sorted(set(parsed) ^ set(by_line)))
    assert len(parsed) >= 100  # (113 on 2026-12-12: a parse that finds a handful is broken)
    # the handshake and the RESULT reader every adapter calls at load are among them
    for name in ("mojolearn_core_abi_version", "mojolearn_core_schema_hash", "mojolearn_result_read",
                 "mojolearn_function_call", "mojolearn_estimator_get_params_read"):
        assert name in parsed


def test_every_header_function_is_exported_by_the_stub():
    functions = gen_capi_stub.header_functions(gen_capi_stub.header_text(str(HEADER)))
    defined = set(gen_capi_stub.stub_definitions(STUB.read_text(encoding="utf-8")))
    text = gen_capi_stub.render(functions, defined)
    generated = set(re.findall(r"^int64_t\s+(mojolearn_\w+)\s*\(", text, flags=re.M)) - {"mojolearn_stub_unanswered"}
    missing = [n for n, _p in functions if n not in defined and n not in generated]
    assert not missing, "the stub exports no %s" % missing
    twice = sorted(defined & generated)
    assert not twice, "defined by the stub and by the generated file: %s" % twice
    # each default keeps the header's parameter list as written there
    for name, params in functions:
        if name not in defined:
            assert "int64_t %s(%s) {" % (name, params) in text


def test_the_stub_defines_nothing_the_header_lacks():
    names = {n for n, _p in gen_capi_stub.header_functions(gen_capi_stub.header_text(str(HEADER)))}
    defined = gen_capi_stub.stub_definitions(STUB.read_text(encoding="utf-8"))
    stray = sorted(d for d in defined if d not in names and not d.startswith("mojolearn_stub_"))
    assert not stray, "the stub defines functions the header does not declare: %s" % stray
    # the forms the light tier reads are the stub's own, not defaults
    for name in ("mojolearn_core_abi_version", "mojolearn_core_schema_hash", "mojolearn_core_last_error_result",
                 "mojolearn_function_find", "mojolearn_function_call_form", "mojolearn_function_call",
                 "mojolearn_result_read", "mojolearn_result_get", "mojolearn_result_notice",
                 "mojolearn_estimator_new_with_handles", "mojolearn_estimator_set_params",
                 "mojolearn_estimator_get_params_read"):
        assert name in defined, "%s must be answered by the stub itself" % name


def test_the_schema_functions_table_follows_the_manifest():
    # the forms test's typed cases (plan.py forms_cases) call functions the stub answers by the table this file holds
    cases = gen_capi_stub.schema_cases(gen_capi_stub.MANIFEST)
    assert cases, "no function of the manifest is answerable by the stub: the typed cases would call nothing"
    paths = [c["path"] for c in cases]
    assert len(paths) == len(set(paths))
    functions = gen_capi_stub.header_functions(gen_capi_stub.header_text(str(HEADER)))
    defined = set(gen_capi_stub.stub_definitions(STUB.read_text(encoding="utf-8")))
    text = gen_capi_stub.render(functions, defined, cases)
    assert "int64_t stub_schema_count(void) { return %d; }" % len(cases) in text
    for c in cases[:5]:
        assert '"%s"' % c["path"] in text
    # every typed case a template renders is among the answerable functions
    from adapter_templates import plan
    import json
    plans = plan.build_plans(json.loads(Path(gen_capi_stub.MANIFEST).read_text(encoding="utf-8")))
    for c in plan.forms_cases(plans)["functions"]:
        assert c["path"] in paths
    # an empty table still links (no manifest)
    assert "int64_t stub_schema_count(void) { return 0; }" in gen_capi_stub.render(functions, defined, [])


def test_a_new_header_function_gets_a_default(tmp_path):
    header = tmp_path / "mojolearn_core.h"
    header.write_text(HEADER.read_text(encoding="utf-8").replace(
        "int64_t mojolearn_core_abi_version(void);",
        "int64_t mojolearn_core_abi_version(void);\n/* a new entry */\nint64_t mojolearn_stub_probe_new(int64_t a,\n"
        "                                 const char *const *b);"), encoding="utf-8")
    out = tmp_path / "gen.c"
    assert gen_capi_stub.main(["--header", str(header), "--stub", str(STUB), "--out", str(out)]) == 0
    assert "int64_t mojolearn_stub_probe_new(int64_t a, const char *const *b) {" in out.read_text(encoding="utf-8")
