# SPDX-License-Identifier: Apache-2.0
"""tools/ops/gen_core_header.py (lane w141, 2026-12-14): capi/mojolearn_core.h generated from
capi/mojolearn_core_header.json and the library root's @export functions. The reader of the Mojo exports (names,
arguments across lines, Int words only), the refusal of a function the data file misses, names twice or names
wrongly (an export it lacks, an internal entry, another argument count or name), the C-type rule, the render, --check
on a temporary checkout, and the checked-in header against its own inputs. Reads files only; compiles nothing.

    python3 -m pytest -q tools/tests/test_gen_core_header.py
"""
import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("gen_core_header", ROOT / "tools" / "ops" / "gen_core_header.py")
gch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gch)

MOJO = '''# SPDX-License-Identifier: Apache-2.0
"""a library root for the test: `@export ... abi("C")` in a docstring is no export"""


@export
def mojolearn_core_abi_version() abi("C") -> Int:
    return 15


@export
def mojolearn_member_new(family: Int, params: Int, n_params: Int,
                         device: Int, state: Int) abi("C") -> Int:
    return 0


@export
def mojolearn_model_format(bytes: Int, length: Int, out_length: Int) abi("C") -> Int:
    return 0


@export
def mojolearn_internal_probe(word: Int) abi("C") -> Int:
    return 0


def _helper(x: Int) -> Int:
    return x
'''
INTERNAL = {"mojolearn_internal_probe": 1}


def data():
    return {"about": ["a test data file"], "abi_version": 15, "items": [
        {"text": [" *", " * a test header", " */"]},
        {"section": "info", "width": 30},
        {"abi": "MOJOLEARN_CORE_ABI_VERSION"},
        {"function": "mojolearn_core_abi_version", "doc": ["/* the version */"], "args": []},
        {"function": "mojolearn_member_new",
         "args": [["int64_t family", "const double *params", "int64_t n_params"], ["int64_t device", "int64_t *state"]]},
        {"function": "mojolearn_model_format", "args": [["const void *bytes", "int64_t length", "int64_t *len"]],
         "renamed": [{"position": 2, "c": "len", "export": "out_length"}]},
        {"text": ["#endif"]}]}


def problems(d, mojo=MOJO):
    exports, found = gch.parse_exports(mojo)
    return found + gch.data_problems(d, exports, INTERNAL)


def test_the_exports_are_read_across_lines_with_their_argument_names():
    exports, found = gch.parse_exports(MOJO)
    assert found == []
    assert list(exports) == ["mojolearn_core_abi_version", "mojolearn_member_new", "mojolearn_model_format",
                             "mojolearn_internal_probe"]
    assert exports["mojolearn_member_new"]["args"] == ["family", "params", "n_params", "device", "state"]
    assert exports["mojolearn_core_abi_version"]["args"] == []
    assert MOJO.splitlines()[exports["mojolearn_member_new"]["line"] - 1].startswith("def mojolearn_member_new(")


def test_an_export_of_another_mojo_type_or_without_abi_c_is_refused():
    _, found = gch.parse_exports(MOJO.replace("device: Int", "device: Float64"))
    assert any("argument device is Float64" in p for p in found)
    _, found = gch.parse_exports(MOJO.replace('state: Int) abi("C") -> Int', 'state: Int) abi("C") -> Bool'))
    assert any("returns Bool" in p for p in found)
    _, found = gch.parse_exports(MOJO.replace('def mojolearn_model_format(bytes: Int, length: Int, out_length: Int) '
                                              'abi("C")', 'def mojolearn_model_format(bytes: Int, length: Int, '
                                              'out_length: Int)'))
    assert any("@export mojolearn_model_format is not" in p for p in found)


def test_a_good_data_file_renders_the_header():
    d = data()
    assert problems(d) == []
    text = gch.render(d)
    assert text == "\n".join([
        gch.SPDX_LINE, gch.GENERATED_LINES[0], gch.GENERATED_LINES[1],
        " *", " * a test header", " */",
        "/* ---- info " + "-" * 14 + " */",
        "#define MOJOLEARN_CORE_ABI_VERSION 15",
        "/* the version */",
        "int64_t mojolearn_core_abi_version(void);",
        "int64_t mojolearn_member_new(int64_t family, const double *params, int64_t n_params,",
        "                             int64_t device, int64_t *state);",
        "int64_t mojolearn_model_format(const void *bytes, int64_t length, int64_t *len);",
        "#endif"]) + "\n"
    assert len("/* ---- info " + "-" * 14 + " */") == 30
    d["items"][4]["indent"] = 4
    assert "\n    int64_t device, int64_t *state);\n" in gch.render(d)


def test_an_exported_function_without_an_entry_is_refused():
    d = data()
    del d["items"][4]
    assert any("exports mojolearn_member_new, which" in p for p in problems(d))


def test_an_entry_the_library_does_not_export_is_refused():
    d = data()
    d["items"].insert(5, {"function": "mojolearn_member_gone", "args": [["int64_t state"]]})
    assert any("(mojolearn_member_gone): capi/mojolearn_core_capi.mojo does not @export it" in p for p in problems(d))


def test_an_internal_export_stays_out_and_a_twice_named_function_is_refused():
    d = data()
    d["items"].insert(5, {"function": "mojolearn_internal_probe", "args": [["const char *word"]]})
    assert any("an INTERNAL entry" in p for p in problems(d))
    d = data()
    d["items"].append(copy.deepcopy(d["items"][3]))
    assert any("named twice" in p for p in problems(d))


def test_another_argument_count_or_name_is_refused_and_renamed_must_map_something():
    d = data()
    d["items"][4]["args"][1].pop()
    assert any("takes 4 arguments, its export" in p and "5" in p for p in problems(d))
    d = data()
    d["items"][4]["args"][0][1] = "const double *weights"
    assert any("argument 1 weights is params in its export" in p for p in problems(d))
    d = data()
    del d["items"][5]["renamed"]
    assert any("argument 2 len is out_length in its export" in p for p in problems(d))


def test_a_renamed_entry_is_exact_and_refused_when_stale():
    # audit w14xa: position and both names must hold; a moved argument, a changed name on either side, a position
    # past the end, a position named twice, an identity entry or the old {c: export} form is refused
    d = data()
    d["items"][5]["renamed"] = [{"position": 1, "c": "len", "export": "out_length"}]
    found = problems(d)
    assert any("\"renamed\" argument 1 is len -> out_length" in p and "stale" in p for p in found)
    assert any("argument 2 len is out_length in its export" in p for p in found)
    d = data()
    d["items"][5]["renamed"] = [{"position": 2, "c": "len", "export": "out_len"}]
    assert any("\"renamed\" argument 2 is len -> out_len" in p and "out_length" in p for p in problems(d))
    d = data()
    d["items"][5]["renamed"].append({"position": 7, "c": "x", "export": "y"})
    assert any("names argument 7, which mojolearn_model_format does not have: stale" in p for p in problems(d))
    d = data()
    d["items"][5]["renamed"].append({"position": 2, "c": "len", "export": "out_length"})
    assert any("names argument 2 twice" in p for p in problems(d))
    d = data()
    d["items"][4]["renamed"] = [{"position": 3, "c": "device", "export": "device"}]
    assert any("maps device to itself" in p for p in problems(d))
    d = data()
    d["items"][5]["renamed"] = {"len": "out_length"}
    assert any("\"renamed\" must be a list" in p for p in problems(d))
    d = data()
    d["items"][5]["renamed"] = [{"position": 2, "c": "len"}]
    assert any("must be {\"position\": n" in p for p in problems(d))


def test_every_export_form_the_full_form_does_not_read_is_refused():
    # audit w14xa: an @export the full form does not read is never skipped silently
    forms = [MOJO.replace("@export\ndef mojolearn_model_format", '@export("x")\ndef mojolearn_model_format'),
             MOJO.replace("@export\ndef mojolearn_model_format", "@export\nfn mojolearn_model_format"),
             MOJO.replace("@export\ndef mojolearn_model_format", "@export\n# a note\ndef mojolearn_model_format"),
             MOJO.replace("@export\ndef mojolearn_model_format", "@export\ndef ml_model_format"),
             MOJO.replace("length: Int, out_length", "length: Int = 0, out_length"),
             MOJO.replace("def _helper", "@export\ndef _helper")]
    for text in forms:
        exports, found = gch.parse_exports(text)
        assert any("is not `@export` over" in p or "is not `name: Type`" in p for p in found), text


def test_a_text_line_naming_a_function_outside_a_comment_is_refused():
    d = data()
    d["items"][0]["text"].append("void mojolearn_member_gone(void);")
    assert any("outside a comment" in p for p in problems(d))
    d = data()
    d["items"][0]["text"].append(" * mojolearn_member_new(...) makes a member")
    assert problems(d) == []


def test_a_by_value_argument_must_be_int64():
    d = data()
    d["items"][4]["args"][0][2] = "double n_params"
    assert any("n_params is passed by value as double" in p for p in problems(d))
    d = data()
    d["items"][4]["args"][0][2] = "int n_params"
    assert any("passed by value as int" in p for p in problems(d))
    d = data()
    d["items"][4]["args"][0][2] = "n_params"
    assert any("is not a C declaration" in p for p in problems(d))


def test_rule_zero_unknown_keys_and_lines_that_belong_to_items():
    d = data()
    d["items"][0]["lines"] = []
    assert any("unknown key 'lines' of a text item" in p for p in problems(d))
    d = data()
    d["extra"] = 1
    assert any("unknown key 'extra' at the top level" in p for p in problems(d))
    d = data()
    d["items"][0]["text"].append("int64_t mojolearn_member_new(int64_t family);")
    assert any("declares a function" in p for p in problems(d))
    d = data()
    d["items"][3]["doc"].append("#define MOJOLEARN_CORE_ABI_VERSION 16")
    assert any("it is the \"abi\" item" in p for p in problems(d))
    d = data()
    del d["items"][2]
    assert any("0 \"abi\" items" in p for p in problems(d))
    d = data()
    d["items"][1]["width"] = 12
    assert any("leaves no rule after the title" in p for p in problems(d))


def _checkout(tmp_path, d):
    capi = tmp_path / "src" / "capi"
    capi.mkdir(parents=True)
    (capi / "mojolearn_core_capi.mojo").write_text(MOJO.replace("mojolearn_internal_probe", "mojolearn_verify_multi_gpu"
                                                                ).replace("(word: Int)", "(a: Int, b: Int, c: Int, "
                                                                                         "d: Int, e: Int)"))
    (capi / "mojolearn_core_header.json").write_text(json.dumps(d, indent=2))
    return capi / "mojolearn_core.h"


def test_check_fails_on_a_stale_header_and_passes_once_written(tmp_path, capsys):
    # the temporary library's internal entry is one check_capi_header.py INTERNAL_EXPORTS names (the generator reads
    # that list from the check itself)
    header = _checkout(tmp_path, data())
    assert gch.main(["--root", str(tmp_path), "--check"]) == 1  # no header yet
    assert "differs" in capsys.readouterr().out
    assert gch.main(["--root", str(tmp_path)]) == 0
    assert header.read_text().startswith(gch.SPDX_LINE + "\n" + gch.GENERATED_LINES[0] + "\n")
    assert gch.main(["--root", str(tmp_path), "--check"]) == 0
    out = capsys.readouterr().out
    assert "gen_core_header: 3 functions, 0 problems, 0 files differ" in out
    header.write_text(header.read_text().replace("int64_t n_params", "int64_t count"))
    assert gch.main(["--root", str(tmp_path), "--check"]) == 1
    assert "1 files differ" in capsys.readouterr().out


def test_check_fails_on_a_data_problem_and_writes_nothing(tmp_path, capsys):
    d = data()
    del d["items"][4]
    header = _checkout(tmp_path, d)
    assert gch.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "CORE_HEADER" in out and "1 files differ" in out
    assert not header.exists()


def test_the_checked_in_header_is_what_its_inputs_give():
    src = ROOT / "src"
    exports, found = gch.parse_exports((src / gch.LIBRARY).read_text(encoding="utf-8"))
    d = json.loads((src / gch.DATA).read_text(encoding="utf-8"))
    assert found + gch.data_problems(d, exports, gch.internal_exports()) == []
    assert gch.render(d) == (src / gch.HEADER).read_text(encoding="utf-8")
    assert sum(1 for item in d["items"] if "function" in item) >= 100  # (113 on 2026-12-14)
