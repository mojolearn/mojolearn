# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_verify_coverage.py (lane verify-cover2, 2026-12-10): a public name no verify lane executes fails
unless the exemptions file lists it with a class and a reason; a stale or unknown exemption fails; a malformed line
fails; and tools/ops/gen_verify_table.py's per-name coverage reads each lane's own source (a named constructor's class,
a function's state output, a method's state output, a refusal lane apart)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_verify_coverage as c  # noqa: E402

HEAD = "# generated\nname\tkind\town\tcovered\tlanes\trefused_by\twhy\n"


def _table(tmp_path, rows):
    p = tmp_path / "verify_coverage.tsv"
    p.write_text(HEAD + "".join("\t".join(r) + "\n" for r in rows))
    return p


def _exempt(tmp_path, lines):
    p = tmp_path / "exempt.tsv"
    p.write_text("# exemptions\n" + "".join(line + "\n" for line in lines))
    return p


def _run(tmp_path, rows, lines, capsys):
    rc = c.main(["--table", str(_table(tmp_path, rows)), "--exempt", str(_exempt(tmp_path, lines))])
    return rc, capsys.readouterr().out


def test_executed_and_exempt_names_pass(tmp_path, capsys):
    rows = [["Ridge", "estimator", "1", "2", "Ridge[fit]; identity.x[fit]", "", "-"],
            ["PermutationMethod", "estimator", "0", "0", "", "", "a config"]]
    rc, out = _run(tmp_path, rows, ["PermutationMethod\thelper\tA configuration with no method."], capsys)
    assert rc == 0, out
    assert "2 rows, 1 executed by a lane, 1 exempt, 0 problems" in out


def test_an_uncovered_name_fails(tmp_path, capsys):
    rows = [["metrics.ranking_report", "function", "0", "0", "", "", "no succeeding conformance case"]]
    rc, out = _run(tmp_path, rows, [], capsys)
    assert rc == 1
    assert "VERIFY_UNCOVERED function metrics.ranking_report: no succeeding conformance case" in out


def test_a_refusal_lane_alone_does_not_cover(tmp_path, capsys):
    rows = [["array_reduce", "function", "0", "0", "", "identity.array-reduce.refused", "why"]]
    rc, out = _run(tmp_path, rows, [], capsys)
    assert rc == 1 and "VERIFY_UNCOVERED function array_reduce" in out


def test_stale_unknown_and_bad_exemptions_fail(tmp_path, capsys):
    rows = [["Ridge", "estimator", "1", "1", "Ridge[fit]", "", "-"]]
    lines = ["Ridge\thelper\tno longer true", "Gone\thelper\tremoved from the manifest", "Bad line without tabs",
             "X\tnot-a-class\twhy", "Y\tcovered-by\tno lane named"]
    rc, out = _run(tmp_path, rows, lines, capsys)
    assert rc == 1
    assert "VERIFY_EXEMPT_STALE Ridge: executed by 1 lane(s)" in out
    assert "VERIFY_EXEMPT_UNKNOWN Gone" in out
    assert out.count("VERIFY_EXEMPT_BAD") == 3


def test_a_missing_table_says_which_generator(tmp_path, capsys):
    rc = c.main(["--table", str(tmp_path / "none.tsv"), "--exempt", str(_exempt(tmp_path, []))])
    assert rc == 2 and "gen_verify_table.py" in capsys.readouterr().out


def _gen():
    spec = importlib.util.spec_from_file_location("gen_verify_table_cover2", ROOT / "tools" / "ops" /
                                                  "gen_verify_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lane_executes_reads_the_source():
    g = _gen()
    est_rows = {
        "CausalLM": {"name": "CausalLM", "methods": [
            {"name": "allocate_state", "outputs": [{"kind": "state", "kind_name": "CausalLMState"}]},
            {"name": "stream", "outputs": [{"kind": "state", "kind_name": "GenerationStream"}]}]},
        "CausalLM.load": {"name": "CausalLM.load", "constructs": "CausalLM", "methods": []},
        "CausalLMState": {"name": "CausalLMState", "methods": []},
        "GenerationStream": {"name": "GenerationStream", "methods": []},
        "GraphIR": {"name": "GraphIR", "methods": []},
        "ImportedProgram": {"name": "ImportedProgram", "methods": []},
        "StandardScaler": {"name": "StandardScaler", "methods": []}}
    fn_rows = {"importers.onnx.read": {"path": "importers.onnx.read",
                                       "outputs": [{"kind": "state", "kind_name": "GraphIR"}]},
               "import_model": {"path": "import_model", "outputs": [{"kind": "state", "kind_name": "ImportedProgram"}]}}
    lane = {"kind": 0, "own": "", "src": {"estimator": "CausalLM.load", "calls": [{"method": "allocate_state"}]},
            "lines": [], "gpu_only": False}
    est, fns = g.lane_executes(lane, est_rows, fn_rows)
    assert est == {"CausalLM.load", "CausalLM", "CausalLMState"} and fns == set()
    lane = {"kind": 0, "own": "", "src": {"estimator": "StandardScaler", "makes": [
        {"estimator": "GraphIR", "function": "importers.onnx.read"},
        {"estimator": "ImportedProgram", "function": "import_model"}]}, "lines": [], "gpu_only": False}
    est, fns = g.lane_executes(lane, est_rows, fn_rows)
    assert est == {"StandardScaler", "GraphIR", "ImportedProgram"}
    assert fns == {"importers.onnx.read", "import_model"}
    lane = {"kind": 1, "own": "metrics.x", "function": "importers.onnx.read", "src": {}, "lines": [], "gpu_only": False}
    est, fns = g.lane_executes(lane, est_rows, fn_rows)
    assert fns == {"importers.onnx.read"} and est == {"GraphIR"}


def test_refusal_lanes_are_listed_apart_and_arms_come_from_the_statements():
    g = _gen()
    manifest = {"estimators": [{"name": "Ridge", "methods": []}], "functions": [{"path": "array_reduce"}]}
    lanes = [{"kind": 0, "own": "Ridge", "name": "Ridge", "src": {}, "gpu_only": False,
              "lines": ["    lane.roundtrip = True", "    lane.batch = True"]},
             {"kind": 1, "own": "array_reduce", "function": "array_reduce", "name": "identity.r", "src": {},
              "gpu_only": True, "lines": ["    lane.expect_refusal = String(\"ValueError\")"]}]
    cover = g.coverage_lanes(manifest, lanes)
    assert cover == [([0], []), ([], [1])]
    assert g.lane_arms(lanes[0]) == ["fit", "roundtrip", "batch"]
    assert g.lane_arms(lanes[1]) == ["refusal", "gpu"]
