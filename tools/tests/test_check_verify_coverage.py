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


def test_a_name_that_refuses_every_call_has_no_exemption(tmp_path, capsys):
    # a lane that judges its refusal is no execution, and no class of exemption takes the name
    rows = [["ndimage.generic_filter", "function", "0", "0", "", "identity.refused", "why"]]
    lines = ["ndimage.generic_filter\trefuses-every-call\tIt calls a function of the caller's."]
    rc, out = _run(tmp_path, rows, lines, capsys)
    assert rc == 1
    assert "VERIFY_UNCOVERED function ndimage.generic_filter" in out and out.count("VERIFY_EXEMPT_BAD") == 1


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


def test_a_lane_of_a_cpu_only_class_runs_through_the_forward():
    # a lane that runs a class the manifest serves on the CPU only is marked cpu_route FORWARD (core
    # VerifyLane.cpu_route: a GPU column runs it through its C functions' forward to the CPU column's library), written
    # into its table statements; gpu_only too: refused (it contradicts its own CPU route)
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
    assert lanes[0]["cpu_route"] == g.CPU_ROUTE_FORWARD and "cpu_route" not in lanes[1]
    assert "    lane.cpu_route = 1" in g.lane_lines(0, lanes[0])
    assert not any(line.startswith("    lane.cpu_route") for line in g.lane_lines(1, lanes[1]))
    assert g.lane_arms(lanes[0])[-1] == "cpu-forward"
    lanes[0]["gpu_only"] = True
    try:
        g.coverage_lanes(manifest, lanes)
    except g.TableError as e:
        assert "no column runs it" in str(e)
    else:
        raise AssertionError("a gpu_only lane of a CPU-only class is refused")


def test_a_lane_made_with_device_cpu_runs_on_every_gpu_column():
    # 2026-12-17: a lane made with device='cpu' (identity.*.cpu) runs on every GPU column through the C functions'
    # forward to the CPU column's library (cpu_route FORWARD); one whose source is its same_as twin's but for the device
    # would only repeat the twin on the CPU column (cpu_route REPEAT: NOT_ON_COLUMN there, an extra "gpu" arm); one
    # that changes another setting too (threaded=False) is FORWARD. A construct, a make's construct and a MAKE call's
    # value each mark it; a lane without device='cpu' is not marked (planted fault: a `_cpu_route_lane` that answers
    # False leaves a device='cpu' lane unmarked; a `_repeats_twin` that ignores the other settings marks d.cpu REPEAT)
    g = _gen()
    manifest = {"estimators": [{"name": "RandomForestRegressor", "devices": ["cpu", "gpu"], "methods": []},
                               {"name": "RandomForestRegressor.from_arrays", "devices": ["cpu", "gpu"],
                                "constructs": "RandomForestRegressor", "methods": []}],
                "functions": []}

    def lane(name, src, same_as=""):
        return {"kind": 0, "own": "", "name": name, "src": dict(src, same_as=same_as) if same_as else src,
                "gpu_only": False, "lines": [], "fixture": 0, "fit_form": 0, "before_fit": False, "expected": "",
                "same_as": same_as}

    lanes = [lane("a.cpu", {"estimator": "RandomForestRegressor.from_arrays", "construct": {"device": "cpu"},
                            "calls": []}, same_as="b"),
             lane("b", {"estimator": "RandomForestRegressor.from_arrays", "construct": {}, "calls": []}),
             lane("c.cpu", {"estimator": "RandomForestRegressor", "construct": {},
                            "calls": [{"make": "RandomForestRegressor.from_arrays",
                                       "values": [{"key": "device", "kind": "str", "text": "cpu"}], "as": "$m"}]}),
             lane("d.cpu", {"estimator": "RandomForestRegressor.from_arrays",
                            "construct": {"device": "cpu", "threaded": False}, "calls": []}, same_as="b")]
    g.coverage_lanes(manifest, lanes)
    assert lanes[0]["cpu_route"] == g.CPU_ROUTE_REPEAT and "cpu_route" not in lanes[1]
    assert lanes[2]["cpu_route"] == g.CPU_ROUTE_FORWARD
    assert lanes[3]["cpu_route"] == g.CPU_ROUTE_FORWARD
    assert g.lane_arms(lanes[0])[-2:] == ["cpu-forward", "gpu"] and g.lane_arms(lanes[2])[-1] == "cpu-forward"
    assert "    lane.cpu_route = 2" in g.lane_lines(0, lanes[0])
    lanes[0]["gpu_only"] = True
    try:
        g.coverage_lanes(manifest, lanes)
    except g.TableError as e:
        assert "no column runs it" in str(e)
    else:
        raise AssertionError("a gpu_only lane made with device='cpu' is refused")


# ---- lane w509 (2026-12-20; lane w509b): ColumnTransformer gets one lane, its entries a TREE construct value; the three
# named constructors are covered by their classes' lanes (no lane of their own: AGENTS.md "No duplicates"); the check
# is a merge check


def _schema_gen():
    spec = importlib.util.spec_from_file_location("gen_member_schema_w509", ROOT / "tools" / "ops" /
                                                  "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_column_transformer_entries_are_a_tree_construct_value():
    # ColumnTransformer's transformers [[name, 'passthrough' | 'drop', [column, ...]], ...] is a TREE value on a list
    # param, built by the verify table as TREE_LIST nodes (core/meta_make_names.mojo `meta_columns_value` reads it);
    # (planted fault: a kind that drops the entry lists gives None and the lane's construct is a problem)
    s = _schema_gen()
    p = {"name": "transformers", "type": "estimator_list", "value": "list|estimator_list"}
    entries = [["col1", "passthrough", [1]], ["col0", "passthrough", [0]]]
    assert s._construct_kind(p, entries) == "tree"
    assert s._construct_kind({"name": "x", "value": "estimator_list"}, entries) is None  # no list value type
    for bad in ([["a", "passthrough", [True]]], [["a", None, [0]]], [[]], [["a", "drop", []]], [["a", 1.5, [0]]]):
        assert s._construct_kind(p, bad) is None, bad
    del s._PROBLEMS[:]
    got = s._verify_values("ColumnTransformer", {"transformers": entries}, "w", [p])
    assert s._PROBLEMS == [] and got == [{"param": "transformers", "kind": "tree", "value": entries}]
    g = _gen()
    exact, numbers, texts = g.tree_value_nodes(entries, "w")
    # the root list of 2, then per entry: a list of 3, its name, its transformer word, a list of 1, its column
    kinds = [w & 0xFF for w in exact[0::2]]
    counts = [w >> 8 for w in exact[0::2]]
    assert kinds == [20, 20, 3, 3, 20, 0, 20, 3, 3, 20, 0]
    assert counts == [2, 3, 0, 0, 1, 0, 3, 0, 0, 1, 0]
    assert exact[1::2] == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert texts == ["", "", "col1", "passthrough", "", "", "", "col0", "passthrough", "", ""]
    assert len(numbers) == len(texts) == 11


def test_a_window_tuple_is_a_tree_of_its_items():
    # lane w783: the nodes python_capi `_pack_tree` lays out for ('taylor', 4, 30.0, True, None, [1.0]): a bool is a BOOL
    # node (its number 1), None a NONE node; (planted fault: a bool read as the int it also is gives kind 0)
    exact, numbers, texts = _gen().tree_value_nodes(["taylor", 4, 30.0, True, None, [1.0]], "w")
    assert [w & 0xFF for w in exact[0::2]] == [20, 3, 0, 1, 2, 4, 20, 1]
    assert exact[0] >> 8 == 6 and exact[12] >> 8 == 1 and exact[5] == 4
    assert numbers == [0.0, 0.0, 0.0, 30.0, 1.0, 0.0, 0.0, 1.0] and texts[1] == "taylor"


def test_a_refs_names_that_is_no_list_is_a_problem_not_a_crash():
    # (audit w509a) {"names": None, "makes": [...]} was read by list(names) and crashed the generator
    s = _schema_gen()
    target = {"name": "Pipeline", "params": [{"name": "steps", "type": "estimator_list"}]}
    for names in (None, "scaler"):
        del s._PROBLEMS[:]
        assert s._verify_refs(target, {"steps": {"names": names, "makes": [0, 1]}}, 2, "w") == []
        assert len(s._PROBLEMS) == 1 and "names are one nonempty text per make" in s._PROBLEMS[0]


def test_the_column_transformer_lane_executes_it_and_its_remainder():
    # identity.column-transformer.passthrough-remainder's form: ColumnTransformer and the remainder it is given
    g = _gen()
    est_rows = {"ColumnTransformer": {"name": "ColumnTransformer", "methods": []},
                "MaxAbsScaler": {"name": "MaxAbsScaler", "methods": []}}
    form = {"estimator": "ColumnTransformer", "fit_method": "fit", "call": {"method": "transform"}, "grid": [],
            "construct": [{"param": "transformers", "kind": "tree",
                           "value": [["col1", "passthrough", [1]], ["col0", "passthrough", [0]]]}],
            "makes": [{"estimator": "MaxAbsScaler"}],
            "refs": [{"param": "remainder", "list": False, "makes": [0], "names": []}]}
    lane = {"kind": 0, "own": "", "src": form, "lines": [], "gpu_only": False}
    est, _fns = g.lane_executes(lane, est_rows, {})
    assert est == {"ColumnTransformer", "MaxAbsScaler"}


def test_the_named_constructors_are_covered_by_their_classes_lanes(tmp_path, capsys):
    # make_column_transformer, make_pipeline and make_union each have a verify test of their own since lane w863
    # (identity.makers.*), so the shipped exemptions file no longer lists them. The covered-by form itself is still
    # served: with the class's lane in the table a covered-by row passes, and without it the row dangles (planted
    # fault: a covered-by row naming a deleted lane, identity.make-union.std-minmax, fails)
    exempt, problems = c.read_exempt(ROOT / "tools" / "ops" / "verify_coverage_exempt.tsv")
    assert problems == []
    want = {"make_column_transformer": "covered-by:identity.column-transformer.passthrough-remainder",
            "make_pipeline": "covered-by:Pipeline",
            "make_union": "covered-by:FeatureUnion"}
    assert not set(want) & set(exempt)
    shipped = (ROOT / "src" / "core" / "verify_coverage.tsv").read_text(encoding="utf-8")
    for name, lane in (("make_column_transformer", "identity.makers.make-column-transformer"),
                       ("make_pipeline", "identity.makers.make-pipeline"),
                       ("make_union", "identity.makers.make-union")):
        assert "\n%s\testimator\t0\t1\t%s[" % (name, lane) in shipped, name
    rows = [["ColumnTransformer", "estimator", "0", "1",
             "identity.column-transformer.passthrough-remainder[fit,call:transform,batch,answer]", "", "-"],
            ["make_column_transformer", "estimator", "0", "0", "", "", "a named constructor"],
            ["Pipeline", "estimator", "1", "1",
             "Pipeline[fit,call:predict_proba]", "", "-"],
            ["make_pipeline", "estimator", "0", "0", "", "", "a named constructor"],
            ["FeatureUnion", "estimator", "1", "1", "FeatureUnion[fit,call:transform]", "", "-"],
            ["make_union", "estimator", "0", "0", "", "", "a named constructor"]]
    lines = ["%s\t%s\ta named constructor" % (name, want[name]) for name in want]
    rc, out = _run(tmp_path, rows, lines, capsys)
    assert rc == 0 and "0 problems" in out, out
    lines[2] = "make_union\tcovered-by:identity.make-union.std-minmax\tthe deleted lane"
    rc, out = _run(tmp_path, rows, lines, capsys)
    assert rc == 1 and "VERIFY_EXEMPT_DANGLING make_union" in out, out


def test_the_coverage_check_is_a_merge_check():
    # tools/ops/merge_checks.sh runs it as its own check (read, not run: running it starts every merge check), after
    # the verify table is compared with its inputs, and counts the lines this checker prints
    script = (ROOT / "tools" / "ops" / "merge_checks.sh").read_text()
    import re
    names = re.search(r"^names=\(([^)]*)\)$", script, re.M).group(1).split()
    assert "vcover" in names and len(names) == len(set(names))
    assert "        vcover) echo tools/ops/check_verify_coverage.py ;;\n" in script
    assert ("        vcover) python3 tools/ops/gen_verify_table.py --check && "
            "python3 tools/ops/check_verify_coverage.py ;;\n") in script
    assert "        vcover) count=$(grep -c -E '^VERIFY_(UNCOVERED|EXEMPT_[A-Z]+) |^VERIFY TABLE ' \"$log\") ;;\n" in script
    # every prefix the count reads is one this checker (or the table's --check) prints
    for prefix in ("VERIFY_UNCOVERED", "VERIFY_EXEMPT_STALE", "VERIFY_EXEMPT_UNKNOWN", "VERIFY_EXEMPT_DANGLING",
                   "VERIFY_EXEMPT_BAD"):
        assert prefix in (ROOT / "tools" / "ops" / "check_verify_coverage.py").read_text(), prefix
    assert "VERIFY TABLE %s differs" in (ROOT / "tools" / "ops" / "gen_verify_table.py").read_text()
