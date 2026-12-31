# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Self-tests of the native command line's table (tools/ops/adapter_templates/cli_template.py), its build tool
(tools/ops/cli_program.py) and the comparison of the two command lines (tools/ops/cli_check.py). Nothing is compiled
and no library is loaded.

    python3 -m pytest -q tools/tests/test_cli_template.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import cli_check  # noqa: E402
import cli_program  # noqa: E402
from adapter_templates import cli_template as ct, plan, python_template as pt  # noqa: E402

COMMAND_CELLS, PARAM_CELLS = 11, 7


@pytest.fixture(scope="module")
def small():
    """The generated manifest with the functions and the class the commands name, and nothing else."""
    m = json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())
    keep = ("verification.", "conformance_", "catalog.")
    m["functions"] = [f for f in m["functions"] if f["path"].startswith(keep) or f["path"] == "cite"]
    m["estimators"] = [e for e in m["estimators"] if e["name"] == "Coordinator"]
    m["constants"] = []
    return m


@pytest.fixture(scope="module")
def rows(small):
    return [r.split("\t") for r in ct.rows_of(plan.build_plans(small))]


def command(rows, words, selector=""):
    """(the C row, its P rows by flag or name)"""
    at = next(i for i, r in enumerate(rows) if r[0] == "C" and r[1] == words and r[2] == selector)
    params = {}
    for r in rows[at + 1:]:
        if r[0] == "C":
            break
        params[r[4] or r[1]] = r
    return rows[at], params


def test_every_row_has_its_cells_and_a_place_a_kind_the_reader_knows(rows):
    for r in rows:
        assert r[0] in ("C", "P") and len(r) == (COMMAND_CELLS if r[0] == "C" else PARAM_CELLS), r
        if r[0] == "C":
            assert r[4] in ("function", "coverage", "estimator", "python") and r[6] in ("json", "text") and r[8] in ("0", "1"), r
        else:
            assert r[2] in ("int", "bool", "str", "yesno", "pair") and r[3] in ("0", "1", "2"), r
            assert (r[4] == "") == (r[3] != "0"), r
    table = (ROOT / "src/cli/cli_table.mojo").read_text()
    assert "comptime _COMMAND_CELLS = %d\n" % COMMAND_CELLS in table
    assert "comptime _PARAM_CELLS = %d\n" % PARAM_CELLS in table


def test_the_two_command_lines_have_the_same_commands(rows, small):
    tables = ct.python_tables(plan.build_plans(small))
    here = {(r[1], r[2]): r[5] for r in rows if r[0] == "C"}
    for words, path in tables["COMMANDS"].items():
        assert here[(words, "")] == path
    for flag, path, nargs in tables["SELECTORS"]:
        assert here[("verify", flag)] == path and command(rows, "verify", flag)[0][3] == str(nargs)
    assert here[("verify", "")] == "verification.lanes" and here[("--cite", "")] == "cite"
    assert {c for c, _p in pt.CLI_COMMANDS} <= {w for w, _s in here}


def test_the_python_only_commands_are_the_diagnostics_modules_own_list(rows, tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("diagnostics_for_rows", ct.DIAGNOSTICS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    here = {r[1]: r[5] for r in rows if r[0] == "C" and r[4] == "python"}
    assert here == {w: "python -m mojolearn_diagnostics " + w for w in module.OWN_COMMANDS}
    # PLANTED: a command with no help, and a module that no longer states its list, are named
    for text, words in (("OWN_COMMANDS = ('doctor',)\n", "gives the command doctor no help"), ("X = 1\n", "no OWN_COMMANDS")):
        monkeypatch.setattr(ct, "DIAGNOSTICS", tmp_path / "mojolearn_diagnostics.py")
        ct.DIAGNOSTICS.write_text(text)
        with pytest.raises(ct.CliTableError, match=words):
            ct.python_only_rows()


def test_every_command_is_compared_on_both_command_lines(rows):
    """tools/ops/cli_check.py runs each command and each form of `verify` at least once."""
    lines = [" ".join(c) for c in cli_check.CASES]
    for r in rows:
        if r[0] == "C" and r[4] != "python":
            asked = (r[1] + " " + r[2]).strip()
            assert [x for x in lines if x == asked or x.startswith(asked + " ")], asked


def test_the_verify_rows_put_the_selectors_before_the_default(rows):
    verify = [r[2] for r in rows if r[0] == "C" and r[1] == "verify"]
    assert verify[0] == "--coverage" and verify[-1] == "" and "" not in verify[:-1]


def test_the_options_are_the_ones_python_takes(rows):
    _c, lanes = command(rows, "verify")
    assert lanes["--repeats"][2] == "int" and lanes["--quick"][2] == "bool" and lanes["--json-out"][1] == "out"
    assert lanes["--json"][1] == "as_json" and "--out" not in lanes
    _c, challenge = command(rows, "verify", "--challenge")
    assert challenge["--challenge-from"][1:4] == ["challenge_from_a,challenge_from_b", "pair", "0"]
    assert challenge["doc"][3] == "1"
    _c, paths = command(rows, "verify", "--show-paths")
    assert paths["lanes"][3] == "2" and paths["--from"][1] == "from_doc"
    _c, export = command(rows, "conformance export")
    assert export["out"][3] == "1" and export["--from-card"][2] == "str" and export["--force"][2] == "bool"


def test_the_coordinator_takes_its_own_options_and_default_port(rows):
    c, params = command(rows, "cross-vendor coordinator")
    assert c[4:6] == ["estimator", "Coordinator.run"] and "{rows:step}" in c[9]
    assert params["--shards"][1] == "logical_shards" and params["--port"][5] == "7777"
    assert params["--chained"][2] == "bool" and params["--host"][2] == "str" and params["--workers"][2] == "int"


def test_a_text_answer_a_yes_or_no_option_and_a_command_that_reads_files_only():
    f = {"path": "catalog.search", "doc": "Find. More.", "devices": ["cpu", "gpu"], "params": [],
         "outputs": [{"name": "text"}], "text_outputs": [("text", "utf8")]}
    tables = {"SPECS": {"catalog.search": [("query", "str", True), ("composable", "bool|None", False)]}, "FLAGS": {}}
    c, query, composable = [r.split("\t") for r in ct.function_rows("search", "", 0, "catalog.search", tables,
                                                                    {"catalog.search": f})]
    assert c[6:9] == ["text", "text", "1"] and c[10] == "Find." and query[3] == "1"
    assert composable[2:5] == ["yesno", "0", "--composable"]
    tables["SPECS"]["catalog.search"][1] = ("composable", "float", False)
    with pytest.raises(ct.CliTableError, match="has the kind 'float'"):
        ct.function_rows("search", "", 0, "catalog.search", tables, {"catalog.search": f})


def test_the_coverage_columns_are_in_name_order_and_the_kind_has_its_words(rows):
    c, _p = command(rows, "verify", "--coverage")
    cells = c[5].split(";")
    names = [x.split("=")[0] for x in cells]
    assert names == sorted(names) and "kind=code:estimator|function" in cells
    assert "covered=flag" in cells and "why=text" in cells


def test_the_generated_module_is_one_mojo_list_of_the_rows(small):
    text = ct.commands_mojo(plan.build_plans(small), small)
    assert "comptime CLI_ABI_VERSION = %d\n" % small["abi_version"] in text
    assert "comptime CLI_SCHEMA_HASH = %d\n" % small["schema_hash"] in text
    assert "comptime CLI_DTYPE_TEXT = 5  # MOJOLEARN_DTYPE_TEXT" in text and "comptime CLI_NOTICED = 3" in text
    quoted = re.findall(r'^        (".*"),$', text, re.M)
    assert [json.loads(q) for q in quoted] == ct.rows_of(plan.build_plans(small))
    # (what a Mojo string literal reads as JSON does: no \u or \/ escape in any row)
    assert not re.search(r"\\[^nt\"\\]", "".join(quoted).replace("\\\\", ""))


def test_a_table_python_no_longer_writes_is_named(small, monkeypatch):
    real = pt.main_py
    monkeypatch.setattr(pt, "main_py", lambda plans: real(plans).replace("\nSELECTORS = ", "\nCHOICES = "))
    with pytest.raises(ct.CliTableError, match="assigns no SELECTORS"):
        ct.rows_of(plan.build_plans(small))


def test_a_tab_inside_a_cell_is_refused():
    with pytest.raises(ct.CliTableError, match="a tab or a line break"):
        ct.row("P", "a\tb")


# ---- the program

def test_no_module_of_the_program_names_a_command(rows):
    words = {r[1] for r in rows if r[0] == "C" and r[1] not in ("verify",)}
    for path in sorted((ROOT / "src/cli").glob("*.mojo")):
        if path.name == "commands_generated.mojo":
            continue
        code = re.sub(r'"""[\s\S]*?"""|#.*', "", path.read_text())
        assert not [w for w in words if '"%s"' % w in code], path.name


def test_the_build_line_names_its_own_directory_and_one_thread(tmp_path):
    linux = cli_program.command(["mojo"], tmp_path, tmp_path / "mojolearn", ["--target-cpu", "x"], "linux")
    assert linux[:4] == ["mojo", "build", "-j", "1"] and linux[-1].endswith("cli/mojolearn.mojo")
    assert not [w for w in linux if "$" in w]  # (`pixi run` would read it; the pack writes $ORIGIN)
    mac = cli_program.command(["mojo"], tmp_path, tmp_path / "mojolearn", [], "darwin")
    assert mac[0] == "bash" and mac[1].endswith("tools/compile_slot.sh") and "@loader_path/../lib" in mac


def test_the_program_compiles_its_own_files_and_the_leaves_only():
    rels = cli_program.closure()
    assert "cli/commands_generated.mojo" in rels and "cli/cli_run.mojo" in rels
    assert {r for r in rels if r.startswith("core/")} <= set(cli_program.LEAVES)


def test_the_program_is_in_no_verify_key():
    import capi_split
    keyed = set(capi_split.KEY_BUILD) | set(capi_split.KEY_TOOLCHAIN)
    assert not [f for f in keyed if "cli" in f]


def program(path, body):
    path.write_text("#!%s\nimport sys\n%s\n" % (sys.executable, body))
    path.chmod(0o755)
    return path


# ---- the Python package's `mojolearn` (python_capi/mojolearn_diagnostics.py) over a package written here

def installed(tmp_path, monkeypatch, body):
    """The diagnostics module with a package whose lib/mojolearn is `body`."""
    spec = importlib.util.spec_from_file_location("diagnostics_for_cli", ROOT / "python_capi/mojolearn_diagnostics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "lib").mkdir()
    program(tmp_path / "lib" / "mojolearn", body)
    program(tmp_path / "lib" / "mojolearn_select", "print('mojolearn_core_x_identical')")
    (tmp_path / "_packed.py").write_text("def place_of(libdir, name):\n    return libdir + '/' + name\n")
    package = types.SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    monkeypatch.setattr(module, "_package", lambda: ("mojolearn", package))
    for name in ("MOJOLEARN_LIB_DIR", "MOJOLEARN_LIB_NAME", "MOJOLEARN_MODELS_DIR"):
        monkeypatch.delenv(name, raising=False)
    return module


def test_a_word_that_is_no_diagnostic_is_the_native_command_lines(tmp_path, monkeypatch, capfd):
    d = installed(tmp_path, monkeypatch, "import os\nprint(sys.argv[1:], os.environ['MOJOLEARN_MODELS_DIR'])\nsys.exit(5)")
    assert d.main(["search", "a b"]) == 5
    assert capfd.readouterr().out == "['search', 'a b'] %s\n" % (tmp_path / "models")


def test_a_packed_library_is_unpacked_and_the_command_run_again(tmp_path, monkeypatch, capfd):
    d = installed(tmp_path, monkeypatch, "import os\nname = os.environ.get('MOJOLEARN_LIB_NAME')\n"
                                         "print(name, os.environ.get('MOJOLEARN_LIB_DIR'), "
                                         "os.environ.get('MOJOLEARN_CLI_PACKED_QUIET'))\nsys.exit(0 if name else 78)")
    assert d.main(["env"]) == 0
    where = "%s/mojolearn_core_x_identical" % (tmp_path / "lib")
    # (the first run is told to give its status alone, the second is not: one answer is printed)
    assert capfd.readouterr().out == "None None 1\nmojolearn_core_x_identical %s None\n" % where
    assert "comptime CLI_PACKED_STATUS = %d\n" % d.PACKED_STATUS in (ROOT / "src/cli/cli_args.mojo").read_text()
    assert 'getenv("MOJOLEARN_CLI_PACKED_QUIET") == "1"' in (ROOT / "src/cli/cli_run.mojo").read_text()
    # a library directory you name is yours: nothing is unpacked, and the program says why itself
    monkeypatch.setenv("MOJOLEARN_LIB_DIR", str(tmp_path))
    assert d.main(["env"]) == 78 and capfd.readouterr().out == "None %s None\n" % tmp_path


# ---- the comparison of the two command lines (tools/ops/cli_check.py), over two programs written here


SAME = "print('a'); print('To cite this run: %s --cite'); sys.exit(3 if 'fails' in sys.argv else 0)"


def test_the_comparison_passes_equal_command_lines_and_fails_a_different_one(tmp_path):
    native = program(tmp_path / "native", SAME % "mojolearn")
    python = [str(program(tmp_path / "python", SAME % "python -m mojolearn"))]
    cases = [["env"], ["env", "fails"]]
    assert cli_check.compare(str(native), python, cases, {}) == []
    for body in ("print('b')", SAME % "mojolearn" + "\n", "print('a')"):
        other = program(tmp_path / "other", body.replace("sys.exit(3 if", "sys.exit(4 if"))
        found = cli_check.compare(str(other), python, cases, {})
        assert len(found) in (1, 2) and all("env" in f for f in found), body
