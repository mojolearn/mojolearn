# SPDX-License-Identifier: Apache-2.0
"""THE TABLE OF THE CORE VERIFY'S MULTI-DRIVER CHECK (src/core/verify_devices.mojo `multi_driver_fact`; 2026-12-20).

Which lanes the check reruns with two ranks on one device is decided before the run by three stated facts, never by a
refusal's words. The table itself is Mojo and is compiled and run by the native checks; this file holds what a tool
test can hold without a compiler:

  * the three rows restated in a few lines of Python and applied to the lane definitions the core is built from
    (src/core/schema/verify_lanes.json and verify_lanes.d/): the lanes the first Mac and CPU runs named come out as
    the table says, and no lane that names `devices` falls outside the rows by accident;
  * the Mojo source holds the rows and nothing reads a refusal's words; the three one-GPU doors use the one rule; the
    optimizer's logical plan is bound;
  * tools/ops/run_with_timeout.py, the deadline of a verify unit where there is no GNU timeout.

    python3 -m pytest -q tools/tests/test_multi_driver_table.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "src" / "core" / "schema"
RANKS = 2
# (lane w540-p4: the retired multi-device byte LM trainer class is LanguageModelTrainer(devices=); its load (lane w685:
# was from_checkpoint) takes logical_shards as the constructor does, core/verify_devices.mojo `_shard_mapped`)
PROGRAMS = ("DistributedProgram", "PartitionedProgram", "LanguageModelTrainer")


def _lanes():
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("lane"), str):
                found.append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    for path in [SCHEMA / "verify_lanes.json", *sorted((SCHEMA / "verify_lanes.d").glob("*.json"))]:
        walk(json.loads(path.read_text()))
    return {lane["lane"]: lane for lane in found}


def _value(item):
    """A call value's plain form ({"key", "integer" | "text" | "tuple" | "integers" | "number"})."""
    for word in ("integer", "text", "tuple", "integers", "number"):
        if word in item:
            return item[word]
    return None


def _lists(lane):
    """(owner, method, {name: value}) of every list of values the lane names: its construction and fit keywords
    (plain objects), each make's construction, each call's values."""
    owner = lane.get("estimator") or lane["lane"]
    out = []

    def plain(node, who):
        # an object written as {"devices": [...], "logical_shards": n, ...}
        if isinstance(node, dict):
            if "devices" in node and not isinstance(node.get("key"), str):
                out.append((who, "", node))
            for k, v in node.items():
                if k not in ("calls", "make"):
                    plain(v, who)
        elif isinstance(node, list):
            for v in node:
                plain(v, who)
    plain({k: v for k, v in lane.items() if k not in ("calls", "make")}, owner)
    for make in lane.get("make") or []:
        plain(make, make.get("estimator") or owner)
    for call in lane.get("calls") or []:
        values = {v["key"]: _value(v) for v in call.get("values") or [] if isinstance(v, dict) and "key" in v}
        if values:
            out.append((owner, call.get("method", ""), values))
    return out


def _driver_classes():
    """The classes with the drivers' `devices` (src/core/member_devices.mojo `member_devices_class`): a param of that
    name that is an int list packing nothing."""
    names = set()
    for path in sorted(SCHEMA.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except ValueError:
            continue
        for e in data.get("estimators") or [] if isinstance(data, dict) else []:
            for p in e.get("params") or []:
                if p.get("name") == "devices" and p.get("type") == "int_list" and "pack" not in p:
                    names.add(e.get("name"))
    return names


def fact(lane, host=False):
    """The table's answer for a lane, restated: "" rerun, else the row."""
    if lane.get("estimator") in ("CausalLM", "CausalLM.load") and "devices" in (lane.get("construct") or {}):
        # row 5 (lane w540-p4): CausalLM's devices name one device per layer of its model, a placement, not ranks
        return "row 5"
    lists = _lists(lane)
    schedule = next((v["schedule"] for _o, _m, v in lists if isinstance(v.get("schedule"), str)), "")
    for owner, method, values in lists:
        if "devices" not in values:
            continue
        if schedule == "offload":
            return "row 1"
        if schedule == "model_pool":
            continue
        count = values.get("logical_shards", values.get("stages"))
        if count is None:
            if method in ("load_distributed", "load_partitioned") or (
                    method == "load" and owner not in ("LanguageModelTrainer", "LanguageModelTrainer.load")):
                continue
            # (Sequential's count, unnamed, is its device count: two ranks are two shards, so it is rerun)
            if method in ("distribute", "partition") or owner in PROGRAMS:
                count = 1
            else:
                continue
        if count < RANKS:
            return "row 2"
    if host:
        owner = lane.get("estimator") or lane["lane"]
        # (lane w520-d2a) an estimator's own devices, or a make's: the CPU library does not read them
        if lane.get("estimator") and "devices" in (lane.get("construct") or {}) and owner in _driver_classes():
            return "row 3"
        for make in lane.get("make") or []:
            if "devices" in (make.get("construct") or {}) and make.get("estimator") in _driver_classes():
                return "row 3"
        for who, method, values in lists:
            if "devices" in values and (method in ("distribute", "partition", "load_distributed", "load_partitioned")
                                        or who in ("DistributedProgram", "PartitionedProgram", "Sequential")
                                        or owner == "Sequential"):
                return "row 3"
    return ""


def test_the_lanes_the_first_runs_named_come_out_as_the_table_says():
    lanes = _lanes()
    # two ranks have a form: two or more logical shards or stages beside the devices value
    for name in ("distributed.checkpoint_saved", "distributed.checkpoint_restored", "distributed.midepoch_resume",
                 "distributed.sequential_shards", "distributed.sequential_period", "distributed.sequential_steps",
                 "distributed.sequential_step_pair", "distributed.session_custom", "partitioned.tensor_analytic_sgd",
                 "partitioned.checkpoint_restored"):
        assert fact(lanes[name]) == "", name
    # the same lanes on the CPU column: its one-device doors (row 3)
    for name in ("distributed.checkpoint_saved", "distributed.checkpoint_restored", "distributed.sequential_shards",
                 "distributed.sequential_steps", "partitioned.checkpoint_restored"):
        assert fact(lanes[name], host=True) == "row 3", name
    # one logical shard: no two-rank form on any column (row 2); an offloaded replay: one device by definition (row 1)
    byte = [n for n, lane in lanes.items() if any(
        v.get("logical_shards") == 1 and "devices" in v for _o, _m, v in _lists(lane))]
    assert byte, "no lane names devices beside logical_shards 1: the row would have nothing to decide"
    for name in byte:
        pool = any(v.get("schedule") == "model_pool" for _o, _m, v in _lists(lanes[name]))
        # (the layer pool's ranks are layer owners, not shards: it is rerun whatever its shard count)
        assert fact(lanes[name]) == "" if pool else fact(lanes[name]) in ("row 1", "row 2"), name
    offload = [n for n, lane in lanes.items() if any(v.get("schedule") == "offload" and "devices" in v
                                                     for _o, _m, v in _lists(lane))]
    for name in offload:
        assert fact(lanes[name]) == "row 1", name
    # the plan-door drivers (no shard count beside their devices value) are rerun on every GPU column; lane w540-p4: the
    # four PARALLEL holders' lanes are the estimators' own devices now, which the CPU library does not read (row 3)
    for name in ("identity.neighbors-devices.kneighbors", "identity.neighbors-devices.radius",
                 "identity.neighbors-devices.reference-predict", "identity.psd-queries-kde",
                 "identity.forest-devices.predict", "identity.ivf-devices.search", "identity.ivf-distributed"):
        assert fact(lanes[name]) == "" and fact(lanes[name], host=True) == "row 3", name
    # a CausalLM's layer placement is not ranks (row 5), on every column
    for name in ("identity.psd-causal-lm.forward", "identity.psd-causal-lm.generate",
                 "identity.psd-causal-lm-text.generate-text"):
        assert fact(lanes[name]) == "row 5" and fact(lanes[name], host=True) == "row 5", name
    drivers = json.loads((SCHEMA / "verify_lanes.d" / "multi_gpu_drivers.json").read_text())
    listed = [n for n in lanes if n.startswith("distributed.driver_")]
    assert listed and "MULTI-DRIVER CHECK" in drivers["source"]
    for name in listed:
        assert fact(lanes[name]) == "", name


def test_the_table_is_in_the_core_and_no_refusal_is_read_after_the_run():
    table = (ROOT / "src" / "core" / "verify_devices.mojo").read_text()
    for words in ("AN OFFLOADED REPLAY IS ONE DEVICE BY DEFINITION",
                  "A SHARD-MAPPED DRIVER TAKES AT MOST ONE RANK PER LOGICAL SHARD OR STAGE",
                  "THE CPU LIBRARY HAS ONE DEVICE, THE HOST", "A LAYER PLACEMENT IS NOT RANKS",
                  "def multi_driver_fact(lane: VerifyLane, ranks: Int, "
                  "host: Bool) -> String:"):
        assert words in table, words
    for owner in PROGRAMS + ("Sequential",):
        assert '"%s"' % owner in table, owner
    run = (ROOT / "src" / "core" / "verify_run.mojo").read_text()
    assert "multi_driver_fact(lane, _MULTI_DRIVER_RANKS, MEMBER_ROUTE_COLUMN_HOST).byte_length() == 0" in run
    check = run[run.index("def _multi_driver_check("):run.index("def _outcome_run(")]
    assert ".find(" not in check                     # the rerun's refusal is never matched by its words
    core = "".join(p.read_text() for p in (ROOT / "src" / "core").glob("*.mojo"))
    assert "MEMBER_ROUTE_HOST_ONE_DEVICE_MARK" not in core
    # the one-GPU doors (Metal): one rule, at the three of them
    rule = (ROOT / "src" / "parallel" / "parallel_plan_run.mojo").read_text()
    assert "def plan_one_gpu_admits(devices: List[Int]) -> Bool:" in rule
    # (lane w520-d2: the estimators' devices, resample's and cross_val_score's: the drivers' entry, the resample entry
    # and the cross-validation tool hold the doors the deleted function entries held)
    # (lane w1099, 16a6cf7753, deleted `plan_vendor_admit`, a fourth copy of the rule inside the cooperative driver's bind:
    # the drivers' one entry admits the list first, for every form of call, and that bind is reached from nowhere else)
    entry = (ROOT / "src" / "parallel" / "parallel_devices_entry.mojo").read_text()
    door = entry[entry.index("\ndef _devices("):entry.index("\ndef _plan_enter(")]
    assert "comptime if MEMBER_ROUTE_VENDOR == VENDOR_METAL:\n        if not plan_one_gpu_admits(found):" in door
    assert "raise Error(PLAN_VENDOR_REFUSAL)" in door
    body = entry[entry.index("\ndef parallel_devices_entry_v1("):].split("\ndef ", 2)[1]
    admitted = body.index("var devices = _devices(entry[].record.devices)")
    assert all(admitted < body.index(call) for call in ("_coop(", "_fit(", "_fit_result(", "_call("))
    assert entry.count("record.devices)") == 1       # no form of call reads the list past its admission
    binds = [p.name for p in sorted((ROOT / "src").rglob("*.mojo"))
             if "par_coop_enter(" in p.read_text() and "native_tests" not in p.parts]
    assert binds == ["parallel_devices_kept.mojo", "parallel_drive.mojo"], binds
    assert "if not plan_one_gpu_admits(devices):" in (ROOT / "src" / "resample" / "fn_entry.mojo").read_text()
    assert 'if par_vendor_name() == "metal" and not plan_one_gpu_admits(devices):' in (
        ROOT / "src" / "model_selection" / "msel_cv_entry.mojo").read_text()
    for path in ("src/parallel/parallel_plan_run.mojo", "src/parallel/parallel_devices_entry.mojo",
                 "src/resample/fn_entry.mojo", "src/model_selection/msel_cv_entry.mojo"):
        assert "!= 1 or devices[0] != 0" not in (ROOT / path).read_text(), path
        assert "!= 1 or found[0] != 0" not in (ROOT / path).read_text(), path
    # both ranks of the optimizer's logical plan are device 0: the plan is bound, so a rank is never a device id
    plan = (ROOT / "src" / "training" / "optimizer_device_plan.mojo").read_text()
    assert "return DevicePlan(String(logical), logical, 0, ranks^, True)" in plan
    # the Mac GPU check runs with the CPU library beside the metal one
    build = (ROOT / "tools" / "ops" / "apple_release_build.sh").read_text()
    assert 'BUILD_ORDER=("host identical" "metal identical" "metal fast")' in build


def test_row_four_and_the_second_mac_run():
    """The second Mac run (3f25f35394: 10 refused). Six were the functions' eight-row conformance case under its
    cooperative driver's split (row 4, four stated facts); two an optimizer path that used the rank as the device
    id; two the k-means split copying a whole centroid buffer into a rank's `n_clusters` rows."""
    table = (ROOT / "src" / "core" / "verify_devices.mojo").read_text()
    for words in ("THE LANE'S OWN REQUEST LIES UNDER ITS COOPERATIVE DRIVER'S SPLIT", "WHOLE PACKED",
                  "SINGLE-LINKAGE SOLVER ROUTE ONLY", "A TRANSFORM OF THE FITTED ROWS ANSWERS THE STORED EMBEDDING",
                  "def _split_fact(lane: VerifyLane, ranks: Int) -> String:", "comptime _GBDT_SMALLEST_GROUP = 4"):
        assert words in table, words
    # (lane w520-d2: the drivers are the estimators' own calls with devices; row 4 reads the lane's estimator, and 4b,
    # a score over a plainly fitted state, cannot arise: the fit of an estimator with devices is the multi-device fit)
    split = table[table.index("def _split_fact("):table.index("def _first_device(")]
    assert '"parallel_' not in split and "function_path" not in split
    for owner in ("GradientBoostingRegressor", "OrderedRMSE", "ExperimentalTwoLevelFeatureFreq",
                  "AgglomerativeClustering", "UMAP"):
        assert '"%s"' % owner in split, owner
    # each fact is the family's own code
    shards = (ROOT / "src" / "gbdt" / "methods" / "pointwise_multi_gpu.mojo").read_text()
    assert "var group = 32 if policy == 0 else (8 if policy == 1 else 4)" in shards
    assert "var count = min(requested, groups)" in shards
    assert "the same-input reuse of the fitted embedding" in (ROOT / "src" / "umap" / "manifold_member.mojo").read_text()
    assert "x_cluster tree route" in (ROOT / "src" / "hierarchy" / "hierarchy_member.mojo").read_text()
    # the boosting driver's own lane is over the split (three groups of four): it stays rerun
    drivers = (SCHEMA / "verify_lanes.d" / "multi_gpu_drivers.json").read_text()
    assert '"shape": [64, 12]' in drivers
    # a rank's device is the plan's, never the rank index, in the optimizer's step, clip, accumulate and all-reduce
    ctx = (ROOT / "src" / "core" / "driver_device_ctx.mojo").read_text()
    assert "def driver_rank_ctx[name: StaticString = MULTI_GPU_DRIVER_CTX](" in ctx
    for name in ("optimizer_multi_gpu", "clip_multi_gpu", "accumulate_multi_gpu", "optimizer_all_reduce"):
        text = (ROOT / "src" / "training" / (name + ".mojo")).read_text()
        assert "driver_rank_ctx[MULTI_GPU_DRIVER_CTX](plan, caller, rank)" in text, name
        assert "(caller, rank)" not in text, name
    # the k-means split copies the centroids by their count, not by their buffer
    kmeans = (ROOT / "src" / "cluster" / "multi_gpu.mojo").read_text()
    assert "centroids.create_sub_buffer[DType.float32](0, n_clusters * n_features)" in kmeans
    assert "centroid_norm.create_sub_buffer[DType.float32](0, n_clusters)" in kmeans
    assert "centroids.enqueue_copy_to(sc)" not in kmeans and "centroid_norm.enqueue_copy_to(scn)" not in kmeans


def test_every_split_row_four_names_has_a_lane_over_it():
    """Row 4 leaves the functions' six small lanes un-rerun for their stated reasons; each of the splits those
    reasons name has a driver lane built OVER the split, so the check runs two ranks through it."""
    lanes = {x["lane"]: x for x in json.loads(
        (SCHEMA / "verify_lanes.d" / "multi_gpu_drivers.json").read_text())["lanes"]}

    # (lane w520-d2: every driver lane is the estimator's own calls with `devices` in its construction)
    def x_of(lane, method="fit"):
        call = next(c for c in lane["calls"] if c["method"] == method)
        return next(a for a in call["arrays"] if a["key"] == "X")
    # 4a: at least two packed feature groups under every packing (32, 8 or 4 features a group)
    for name, owner in (("distributed.driver_ordered_rmse", "OrderedRMSE"),
                        ("distributed.driver_feature_freq", "ExperimentalTwoLevelFeatureFreq")):
        lane = lanes[name]
        assert lane["estimator"] == owner and -(-x_of(lane)["shape"][1] // 32) >= RANKS, name
    assert -(-x_of(lanes["distributed.driver_boosting"])["shape"][1] // 4) >= RANKS
    fit = next(c for c in lanes["distributed.driver_ordered_rmse"]["calls"] if c["method"] == "fit")
    perm = next(v for v in fit["values"] if v["key"] == "permutation")
    assert sorted(perm["integers"]) == list(range(64))                              # a bijection of the row ids
    # the forest is fitted with devices (its trees on every rank), and that ONE fit is scored by its rider (lane
    # w520-d2a: w520-v1's "digests" form, B5; the score lane's own fit was the whole fit lane)
    forest = lanes["distributed.driver_isolation_forest"]
    assert forest["estimator"] == "IsolationForest" and forest["construct"]["devices"] == [0]
    assert "calls" not in forest and forest["construct"]["n_estimators"] >= RANKS   # a tree for every rank
    riders = [d["lane"] for d in forest["digests"]]
    assert riders == ["distributed.driver_isolation_forest_score"]
    assert forest["digests"][0]["call"]["method"] == "score_samples"
    # (lane w520-d2a, item 6) no lane here repeats another's fit with the same inputs before its digested call: a
    # second digest of one fit is a rider of the lane that makes it
    fits = {}
    for name, lane in lanes.items():
        if "calls" not in lane or "estimator" not in lane:
            continue
        fit = next((c for c in lane["calls"] if c["method"] == "fit"), None)
        if fit is None:
            continue
        plain = {k: v for k, v in fit.items() if k != "digest"}
        key = json.dumps([lane["estimator"], lane.get("construct"), plain], sort_keys=True)
        fits.setdefault(key, []).append(name)
    for names in fits.values():
        if len(names) > 1:
            # a lane whose one call is the digested fit would repeat the fit another lane makes before its call
            fit_only = [n for n in names if len(lanes[n]["calls"]) == 1]
            assert not fit_only, names
    # the seven fitted-state digests of the deleted fit-only tests ride the one fit of the test that makes it (lane
    # w520-d2a: a multi-call owner's rider, "digest_call" 0, under its old name)
    riders = {d["lane"]: (owner, d) for owner, lane in lanes.items() for d in lane.get("digests") or []}
    for rider, owner in (("distributed.driver_svm", "distributed.driver_svm_predict"),
                         ("distributed.driver_gaussian_process", "distributed.driver_gaussian_process_predict"),
                         ("distributed.driver_gaussian_mixture", "distributed.driver_gaussian_mixture_predict"),
                         ("distributed.driver_cholesky", "distributed.driver_cholesky_solve"),
                         ("distributed.driver_gpc", "distributed.driver_gpc_predict"),
                         ("distributed.driver_arima_fit", "distributed.driver_arima_predict"),
                         ("distributed.driver_exponential_smoothing_fit",
                          "distributed.driver_exponential_smoothing_forecast")):
        assert rider not in lanes and riders[rider][0] == owner, rider
        assert riders[rider][1]["digest_call"] == 0 and lanes[owner]["calls"][0]["method"] == "fit", rider
    # the nested estimator's devices: a Pipeline step (item 2)
    nested = lanes["distributed.driver_nested_pipeline"]
    assert nested["estimator"] == "Pipeline" and nested["make"][1]["construct"]["devices"] == [0]
    assert fact(nested) == "" and fact(nested, host=True) == "row 3"
    # 4c: the single-linkage route, at least a row for every rank
    graph = lanes["distributed.driver_graph_single"]
    assert graph["estimator"] == "AgglomerativeClustering"
    assert graph["construct"]["linkage"] == "single" and x_of(graph)["shape"][0] >= RANKS
    # 4d: new rows (not the fitted ones), at least a query row for every rank
    umap = lanes["distributed.driver_umap_transform"]
    fitted, asked = x_of(umap), x_of(umap, "transform")
    assert (fitted["shape"], fitted["gen"]) != (asked["shape"], asked["gen"])
    assert asked["shape"][0] >= RANKS and asked["shape"][1] == fitted["shape"][1]
    # light: under the fixture budget of tools/ops/verify_fixture_cost.py (4096 values a lane)
    for name in ("distributed.driver_graph_single", "distributed.driver_umap_transform",
                 "distributed.driver_ordered_rmse", "distributed.driver_feature_freq"):
        lane = lanes[name]
        arrays = [a for c in lane["calls"] for a in c.get("arrays", [])]
        total = 0
        for a in arrays:
            n = 1
            for e in a.get("shape") or [a["rows"]]:
                n *= e
            total += n
        assert total <= 4096, (name, total)
        assert lane["construct"]["devices"] == [0], name


def test_a_command_is_stopped_at_its_deadline_without_gnu_timeout(tmp_path):
    tool = str(ROOT / "tools" / "ops" / "run_with_timeout.py")

    def run(*args):
        return subprocess.run([sys.executable, tool, *args], capture_output=True, text=True, timeout=60)
    assert run("5", "1", "--", sys.executable, "-c", "raise SystemExit(7)").returncode == 7      # the command's own code
    assert run("5", "1", "--", sys.executable, "-c", "print('ok')").stdout == "ok\n"
    began = time.time()
    marker = tmp_path / "child-alive"
    # a command that ignores TERM and leaves a child: both are gone after the deadline and the grace
    writer = tmp_path / "writer.py"
    writer.write_text("import pathlib, sys, time\nwhile True:\n    pathlib.Path(sys.argv[1]).write_text(str(time.time()))\n"
                      "    time.sleep(0.2)\n")
    got = run("1", "1", "--", sys.executable, "-c",
              "import signal, subprocess, sys, time\n"
              "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
              "subprocess.Popen([sys.executable, sys.argv[2], sys.argv[1]])\n"
              "time.sleep(60)\n", str(marker), str(writer))
    assert got.returncode == 124 and "stopped" in got.stderr and time.time() - began < 30
    time.sleep(1.0)
    last = marker.read_text() if marker.exists() else ""
    time.sleep(1.0)
    assert (marker.read_text() if marker.exists() else "") == last       # the child no longer writes
    assert run("0", "1", "--", "true").returncode == 2 and run("x", "1", "--", "true").returncode == 2
    assert run("5", "1", "true").returncode == 2
    assert run("5", "1", "--", "/no/such/command").returncode == 127
    column = (ROOT / "tools" / "ops" / "core_verify_column.sh").read_text()
    assert 'TIMEOUT="$PY $ROOT/tools/ops/run_with_timeout.py $unit_timeout 30 --"' in column
    assert "is NOT enforced" not in column
