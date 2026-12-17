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


def test_a_covered_by_exemption_names_a_lane_or_an_executed_row(tmp_path, capsys):
    # audit verify-cover2: the claim "covered under another name" is checked against the table
    rows = [["Ridge", "estimator", "1", "1", "identity.ridge.fit[fit]", "", "-"],
            ["host_predict", "function", "1", "1", "host_predict[fn:host_predict]", "", "-"],
            ["Alias", "estimator", "0", "0", "", "", "an alias"],
            ["host_model", "function", "0", "0", "", "", "a handle"],
            ["Gone", "estimator", "0", "0", "", "", "why"]]
    lines = ["Alias\tcovered-by:identity.ridge.fit\tThe same body.",
             "host_model\tcovered-by:host_predict\tThe same load body.",
             "Gone\tcovered-by:identity.renamed\tA lane that no longer exists."]
    rc, out = _run(tmp_path, rows, lines, capsys)
    assert rc == 1
    assert "VERIFY_EXEMPT_DANGLING Gone: covered-by identity.renamed" in out
    assert "Alias" not in out.split("check_verify_coverage:")[0] and "host_model" not in out
    assert out.count("VERIFY_") == 1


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


def test_a_verify_form_state_counts_only_when_the_lane_runs_it():
    # audit verify-cover2: a verify form (it names fit_method) whose calls all run on its makes does not execute its
    # own state's class (identity.sequence-onnx-import-*'s StandardScaler placeholder); a call on it, its fit, or a
    # "lane" value does; a name only under a same_as comparison target is never executed
    g = _gen()
    est_rows = {"StandardScaler": {"name": "StandardScaler", "methods": []},
                "GraphIR": {"name": "GraphIR", "methods": []},
                "Ridge": {"name": "Ridge", "methods": []}}
    fn_rows = {"importers.onnx.read": {"path": "importers.onnx.read",
                                       "outputs": [{"kind": "state", "kind_name": "GraphIR"}]}}
    on_makes = {"estimator": "StandardScaler", "fit_method": "", "call": None, "grid": [],
                "makes": [{"estimator": "", "function": "importers.onnx.read"}],
                "calls": [{"on": 0, "method": "run", "digest": True}]}
    lane = {"kind": 0, "own": "", "src": on_makes, "lines": [], "gpu_only": False}
    est, fns = g.lane_executes(lane, est_rows, fn_rows)
    assert est == {"GraphIR"} and fns == {"importers.onnx.read"}
    for used in ({"calls": [{"method": "predict", "digest": True}]}, {"fit_method": "fit"},
                 {"calls": [{"on": 0, "method": "run", "values": [{"key": "path", "saved": "lane"}], "digest": True}]}):
        lane = {"kind": 0, "own": "", "src": dict(on_makes, **used), "lines": [], "gpu_only": False}
        assert "StandardScaler" in g.lane_executes(lane, est_rows, fn_rows)[0], used
    lane = {"kind": 1, "own": "f", "function": "importers.onnx.read", "lines": [], "gpu_only": False,
            "src": {"function": "importers.onnx.read", "same_as": {"estimator": "Ridge", "method": "score"}}}
    assert "Ridge" not in g.lane_executes(lane, est_rows, fn_rows)[0]


def test_a_lane_of_a_cpu_only_class_is_the_cpu_columns():
    # audit verify-cover2: a lane that runs a class the manifest serves on the CPU only is marked cpu_column (core
    # VerifyLane.cpu_column: NOT_ON_COLUMN on a GPU column), written into its table statements; gpu_only too: refused
    g = _gen()
    manifest = {"estimators": [{"name": "CpuOnly", "devices": ["cpu"], "methods": []},
                               {"name": "CpuOnly.from_file", "devices": ["cpu"], "constructs": "CpuOnly",
                                "methods": []},
                               {"name": "GradientBoosting", "devices": ["cpu", "gpu"], "methods": []}],
                "functions": []}
    form = {"estimator": "GradientBoosting", "fit_method": "fit", "call": None, "grid": [], "makes": [],
            "calls": [{"make": "CpuOnly.from_file", "values": [{"key": "path", "saved": "lane"}], "as": "$made"}]}
    lanes = [{"kind": 0, "own": "", "name": "identity.cpu-only", "src": form, "gpu_only": False, "lines": [],
              "fixture": 0, "fit_form": 0, "before_fit": False, "expected": ""},
             {"kind": 0, "own": "GradientBoosting", "name": "GradientBoosting", "src": {}, "gpu_only": False,
              "lines": [], "fixture": 0, "fit_form": 0, "before_fit": False, "expected": ""}]
    cover = g.coverage_lanes(manifest, lanes)
    assert cover[0] == ([0], []) and cover[1] == ([0], []) and cover[2] == ([0, 1], [])
    assert lanes[0]["cpu_column"] == ["CpuOnly", "CpuOnly.from_file"] and "cpu_column" not in lanes[1]
    assert "    lane.cpu_column = True" in g.lane_lines(0, lanes[0])
    assert "    lane.cpu_column = True" not in g.lane_lines(1, lanes[1])
    assert g.lane_arms(lanes[0])[-1] == "cpu"
    lanes[0]["gpu_only"] = True
    try:
        g.coverage_lanes(manifest, lanes)
    except g.TableError as e:
        assert "no column runs it" in str(e)
    else:
        raise AssertionError("a gpu_only lane of a CPU-only class is refused")


def test_a_lane_made_with_device_cpu_is_the_cpu_columns():
    # 2026-12-17: the device='cpu' twins (identity.*.cpu) of the lanes of the names that replaced HostForest, HostGBDT
    # and LanguageModelInference run on the CPU column: inside a GPU library the core verify does not pass through the C
    # entries that forward device='cpu'. A construct, a make's construct and a MAKE call's value each mark it; a lane
    # without device='cpu' is not marked (planted fault: a `_cpu_route_lane` that answers False leaves the twin
    # unmarked, and a GPU column would report it REFUSED)
    g = _gen()
    manifest = {"estimators": [{"name": "RandomForestRegressor", "devices": ["cpu", "gpu"], "methods": []},
                               {"name": "RandomForestRegressor.from_arrays", "devices": ["cpu", "gpu"],
                                "constructs": "RandomForestRegressor", "methods": []}],
                "functions": []}

    def lane(name, src):
        return {"kind": 0, "own": "", "name": name, "src": src, "gpu_only": False, "lines": [], "fixture": 0,
                "fit_form": 0, "before_fit": False, "expected": ""}

    lanes = [lane("a.cpu", {"estimator": "RandomForestRegressor.from_arrays", "construct": {"device": "cpu"},
                            "calls": []}),
             lane("b", {"estimator": "RandomForestRegressor.from_arrays", "construct": {}, "calls": []}),
             lane("c.cpu", {"estimator": "RandomForestRegressor", "construct": {},
                            "calls": [{"make": "RandomForestRegressor.from_arrays",
                                       "values": [{"key": "device", "kind": "str", "text": "cpu"}], "as": "$m"}]})]
    g.coverage_lanes(manifest, lanes)
    assert lanes[0]["cpu_column"] == ["device=cpu"] and "cpu_column" not in lanes[1]
    assert lanes[2]["cpu_column"] == ["device=cpu"]
    lanes[0]["gpu_only"] = True
    try:
        g.coverage_lanes(manifest, lanes)
    except g.TableError as e:
        assert "no column runs it" in str(e)
    else:
        raise AssertionError("a gpu_only lane made with device='cpu' is refused")
