# SPDX-License-Identifier: Apache-2.0
"""Lane w520-v1 (2026-12-20; audit w520-v1a): THE RIDERS and THE CPU ROUTE RERUN of the verify lanes, as the
generators write them (B2 and B3 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md).

- tools/ops/gen_member_schema.py `_rider_lanes`: an owner's "digests" items become whole lanes of their own (the
  owner's source with the item's words in place of its call, name and description), in item order, each named as the
  owner's rider; a malformed item is a problem and is left out.
- tools/ops/gen_member_schema.py `_cpu_rerun`: "cpu_rerun" (true, or {"threaded": false, "call": a MAKE call's
  index}) becomes the generator's form, device='cpu' first; anything else is a problem.
- tools/ops/gen_verify_table.py `check_riders`: one fit for owner and rider (the source equal but for the rider's own
  words), and every refusal (no such owner, an owner that rides, another kind, an owner with a multi-call form, a fit
  output, a resident scope, a refusal or a get_params read, a rider with same_as or a rerun, an estimator rider with no
  call, a function rider that digests no make or states an expectation).
- tools/ops/gen_verify_table.py `cpu_rerun_lines`: the rerun's statements, packed into the lane's row and read back
  by the Python mirror of the decoder; a row of another layout (the stamp before the rerun's fields) is refused.
- core/verify_types.mojo: VerifyLane holds the rerun's three fields and no second copy of a rider's owner (the
  index's VERIFY_LANE_OWNERS is the one place), so the layout's stamp moved.

Pure functions of their inputs; no build, no core.

    python3 -m pytest -q tools/tests/test_verify_riders.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))


def _load(name, file_name):
    spec = importlib.util.spec_from_file_location(name, OPS / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _load("gen_verify_table_riders", "gen_verify_table.py")
M = _load("gen_member_schema_riders", "gen_member_schema.py")


class _File:
    """A verify_lanes.d fragment's path, as `_rider_lanes` reads it (its name only)."""
    name = "G.json"


def _problems():
    return list(M._PROBLEMS)


# ---- gen_member_schema `_rider_lanes`


def _owner(**more):
    x = {"lane": "identity.o", "estimator": "Ridge", "construct": {"alpha": 1.0}, "fixture": "shared",
         "call": {"method": "predict", "input": "x"}, "note": "the owner", "profile": "identity",
         "digests": [{"lane": "identity.o.score", "call": {"method": "score", "input": "xy"}, "note": "its score"},
                     {"lane": "identity.o.decision", "call": {"method": "decision_function", "input": "x"},
                      "batch": False}]}
    x.update(more)
    return x


def test_an_owners_items_become_whole_lanes_in_their_order():
    del M._PROBLEMS[:]
    out, owner_of = M._rider_lanes([(_File, 0, _owner())])
    assert _problems() == []
    assert [x["lane"] for _p, _k, x in out] == ["identity.o", "identity.o.score", "identity.o.decision"]
    assert owner_of == {"identity.o.score": "identity.o", "identity.o.decision": "identity.o"}
    assert "digests" not in out[0][2]
    score, decision = out[1][2], out[2][2]
    # the owner's construction, fixture and profile; the item's call, name and description
    assert score["construct"] == {"alpha": 1.0} and score["fixture"] == "shared" and score["profile"] == "identity"
    assert score["call"] == {"method": "score", "input": "xy"} and score["note"] == "its score"
    # the owner's description, call and riders are never inherited
    assert "note" not in decision and decision["batch"] is False and "digests" not in decision
    # a lane without "digests" passes through untouched
    plain = {"lane": "identity.p", "estimator": "Ridge"}
    out, owner_of = M._rider_lanes([(_File, 1, plain)])
    assert out == [(_File, 1, plain)] and owner_of == {}


def test_a_malformed_item_is_a_problem_and_is_left_out():
    cases = [
        (_owner(digests=[]), "nonempty list"),
        (_owner(digests=[{"lane": "identity.o.again", "call": {"method": "predict", "input": "x"}}]), "duplicate"),
        (_owner(digests=[{"lane": "identity.o.nocall"}]), "gives its one call"),
        # (lane w520-d2a: an owner with calls takes items that name one of its calls, "digest_call", never a "call")
        (_owner(calls=[{"method": "fit"}]), "digest_call"),
        (_owner(fit_output={"method": "fit_transform"}), "plain fit"),
        (_owner(expect_refusal="ValueError: no"), "plain fit"),
    ]
    for x, words in cases:
        del M._PROBLEMS[:]
        out, owner_of = M._rider_lanes([(_File, 0, x)])
        assert any(words in p for p in _problems()), (words, _problems())
        assert owner_of == {} and len(out) == 1, words


def test_a_function_owners_item_digests_one_make():
    fn = {"lane": "distributed.f", "function": "parallel_ensemble.score_isolation_forest",
          "verify": {"makes": [{"estimator": "IsolationForest", "construct": {}}], "values": [], "arrays": []},
          "digests": [{"lane": "distributed.f.forest", "digest": "make:0", "note": "the forest"}]}
    del M._PROBLEMS[:]
    out, owner_of = M._rider_lanes([(_File, 0, fn)])
    assert _problems() == [] and owner_of == {"distributed.f.forest": "distributed.f"}
    rider = out[1][2]
    assert rider["verify"]["digest"] == "make:0" and rider["verify"]["makes"] == fn["verify"]["makes"]
    assert rider["function"] == fn["function"] and rider["note"] == "the forest"
    for item in ({"lane": "distributed.f.x", "digest": "state"}, {"lane": "distributed.f.x"}):
        del M._PROBLEMS[:]
        out, owner_of = M._rider_lanes([(_File, 0, dict(fn, digests=[item]))])
        assert any("make:<k>" in p for p in _problems()) and owner_of == {}
    del M._PROBLEMS[:]
    no_makes = dict(fn, verify={"values": [], "arrays": []})
    out, owner_of = M._rider_lanes([(_File, 0, no_makes)])
    assert any("make:<k>" in p for p in _problems()) and owner_of == {}


# ---- gen_member_schema `_cpu_rerun`


def test_the_cpu_route_rerun_form():
    del M._PROBLEMS[:]
    assert M._cpu_rerun({"cpu_rerun": True}, "w") == {"values": [{"key": "device", "kind": "str", "text": "cpu"}],
                                                       "call": -1}
    calls = [{"method": "train_step"}, {"make": "SmallByteLanguageModelTrainer.for_inference_from_checkpoint",
                                         "values": []}]
    got = M._cpu_rerun({"cpu_rerun": {"threaded": False, "call": 1}, "calls": calls}, "w")
    assert got == {"values": [{"key": "device", "kind": "str", "text": "cpu"},
                              {"key": "threaded", "kind": "bool", "integer": 0}], "call": 1}
    assert _problems() == []
    for bad in ({"threaded": True}, {"call": 0}, {"call": 2}, {"call": True}, {"device": "cpu"}, "yes"):
        del M._PROBLEMS[:]
        assert M._cpu_rerun({"cpu_rerun": bad, "calls": calls}, "w") is None, bad
        assert len(_problems()) == 1, bad


# ---- gen_verify_table `check_riders`


def _est(name, call=None, fit_of="", **src):
    s = {"estimator": "Ridge", "fixture": "shared", "construct": [{"param": "alpha", "kind": "float", "value": 1.0}],
         "makes": [], "refs": [], "fit_method": "fit", "call": call}
    s.update(src)
    # (the twin's name stands on the lane too, as gen_verify_table.py `estimator_lanes` writes it)
    lane = {"name": name, "kind": 0, "src": s, "same_as": s.get("same_as", "")}
    if fit_of:
        lane["fit_of"] = fit_of
        s["fit_of"] = fit_of
    return lane


def _fn(name, digest, fit_of="", **src):
    s = {"function": "parallel_ensemble.score_isolation_forest", "values": [], "arrays": [],
         "verify": {"makes": [{"estimator": "IsolationForest"}], "calls": [], "digest": digest}}
    s.update(src)
    lane = {"name": name, "kind": 1, "src": s}
    if fit_of:
        lane["fit_of"] = fit_of
        s["fit_of"] = fit_of
    return lane


PREDICT = {"method": "predict", "input": "x"}
SCORE = {"method": "score", "input": "xy"}


def _refused(lanes, words):
    with pytest.raises(T.TableError) as e:
        T.check_riders(lanes)
    assert words in str(e.value), str(e.value)


def test_one_fit_for_owner_and_rider_passes():
    T.check_riders([_est("o", PREDICT), _est("r", SCORE, fit_of="o", note="its own", batch=False)])
    # the owner's own same_as and CPU route rerun are its own (a rider never inherits them)
    T.check_riders([_est("o", PREDICT, same_as="p", cpu_rerun={"values": [], "call": -1}), _est("p", PREDICT),
                    _est("r", SCORE, fit_of="o")])
    T.check_riders([_fn("f", None), _fn("f.forest", "make:0", fit_of="f")])


def test_every_rider_refusal():
    _refused([_est("r", SCORE, fit_of="o")], "names no other lane")
    _refused([_est("r", SCORE, fit_of="r")], "names no other lane")
    _refused([_est("o", PREDICT), _est("r", SCORE, fit_of="o"), _est("s", SCORE, fit_of="r")], "names a rider")
    _refused([_fn("o", None), _est("r", SCORE, fit_of="o")], "other kind")
    # (lane w520-d2a: a plain owner's rider with calls is refused; a multi-call owner is
    # test_a_multi_call_owner_carries_the_fit_digest_as_its_rider's)
    _refused([_est("o", PREDICT), _est("r", SCORE, fit_of="o", calls=[{"method": "fit"}])], "calls")
    for word, value in (("fit_output", {"method": "fit_transform"}),
                        ("resident", True), ("expect_refusal", "ValueError: no"), ("params", ["alpha"])):
        _refused([_est("o", PREDICT, **{word: value}), _est("r", SCORE, fit_of="o", **{word: value})], word)
    _refused([_est("o", PREDICT), _est("r", SCORE, fit_of="o", same_as="o")], "same_as")
    _refused([_est("o", PREDICT), _est("r", SCORE, fit_of="o", cpu_rerun={"values": [], "call": -1})], "cpu_rerun")
    _refused([_est("o", PREDICT), _est("r", None, fit_of="o")], "digests one call")
    other = _est("r", SCORE, fit_of="o")
    other["src"]["construct"] = [{"param": "alpha", "kind": "float", "value": 2.0}]
    _refused([_est("o", PREDICT), other], "differ from its owner's")
    _refused([_est("o", PREDICT), _est("r", SCORE, fit_of="o", fixture="square")], "differ from its owner's")
    _refused([_fn("f", None), _fn("f.x", None, fit_of="f")], "digests one make")
    no_makes = _fn("f", None)
    no_makes["src"]["verify"] = {"calls": [], "digest": None}
    _refused([no_makes, _fn("f.x", "make:0", fit_of="f")], "digests one make")
    _refused([_fn("f", None), _fn("f.x", "make:0", fit_of="f", expect=[{"name": "s"}])], "states no expectation")
    _refused([_fn("f", None), _fn("f.x", "make:0", fit_of="f", values=[{"key": "n", "kind": "int"}])],
             "differ from its owner's")


# ---- lane w1352: THE DERIVED RIDERS (tests written apart that repeat one fit)

MOVES = M.INPUT_BITS["changes_state"]


def _method(name, op, word=1, **more):
    """A method's row as the manifest holds it: what it changes is a bit of "inputs_word" and nothing else."""
    return dict({"name": name, "op": op, "inputs_word": word, "output": {"form": "rows"}}, **more)


RIDGE = {"Ridge": {"name": "Ridge", "family": "LINEAR", "methods": [
    _method("fit", "FIT", 3 | MOVES), _method("predict", "PREDICT"), _method("score", "SCORE", 3),
    _method("transform", "TRANSFORM", 1 | MOVES, output={"form": "self"}), _method("apply", "PREDICT", 1 | MOVES),
    _method("decision_function", "DECISION", params=[{"name": "random_state"}]),
    _method("score_samples", "SCORE_SAMPLES", None),
    _method("partial_fit", "PARTIAL_FIT", 3 | MOVES)]},
    "Tree": {"name": "Tree", "family": "TREE", "methods": [_method("fit", "FIT", 3 | MOVES), _method("predict", "PREDICT")]},
    "Stream": {"name": "Stream", "family": "RANDSTREAM", "methods": [_method("random", "TRANSFORM", MOVES)]},
    "Conv": {"name": "Conv", "family": "NN_LAYER", "methods": [_method("predict", "PREDICT")]}}


def test_tests_that_repeat_a_fit_ride_on_it_and_pass_the_riders_proof():
    lanes = [_est("state"), _est("p", PREDICT, note="one"), _est("s", SCORE, expect=[{"values": [1.0], "atol": 0.0}]),
             _est("other", PREDICT, construct=[{"param": "alpha", "kind": "float", "value": 2.0}])]
    assert T.derive_riders(lanes, RIDGE) == 2
    # the owner is the test that digests its fitted state (it has no call to ride with); another construction is
    # another fit and rides on nothing
    assert [l.get("fit_of", "") for l in lanes] == ["", "state", "state", ""]
    assert [bool(l.get("derived_rider")) for l in lanes] == [False, True, True, False]
    T.check_riders(lanes)
    # with no such test the first is the owner; a second run derives nothing more
    lanes = [_est("p", PREDICT), _est("s", SCORE)]
    assert T.derive_riders(lanes, RIDGE) == 1 and lanes[1]["fit_of"] == "p" and "fit_of" not in lanes[0]
    assert T.derive_riders(lanes, RIDGE) == 0
    T.check_riders(lanes)
    # a written owner stays the owner of the tests derived beside its written riders
    lanes = [_est("a", PREDICT), _est("o", PREDICT), _est("r", SCORE, fit_of="o")]
    assert T.derive_riders(lanes, RIDGE) == 1 and lanes[0]["fit_of"] == "o"
    T.check_riders(lanes)


def test_what_is_never_derived():
    def none(lanes, by_class=RIDGE):
        assert T.derive_riders(lanes, by_class) == 0, [l["name"] for l in lanes]
        assert not any(l.get("derived_rider") for l in lanes)
    # a call that changes the fitted state, or answers it, or is not of the reading methods; a class of no known row
    none([_est("p", PREDICT), _est("f", {"method": "partial_fit", "input": "xy"})])
    none([_est("p", PREDICT), _est("t", {"method": "transform", "input": "x"})])
    none([_est("p", PREDICT), _est("g", {"method": "get_booster", "input": "none"})])
    none([_est("p", PREDICT), _est("s", SCORE)], {})
    # any word beyond the plain form, on either test; a test another names as its twin; a class's own form; a test
    # that fits by no fit method; two tests with no call (neither can ride)
    for word, value in (("calls", [{"method": "fit"}]), ("fit_output", {"method": "fit_transform"}), ("resident", True),
                        ("expect_refusal", "ValueError: no"), ("params", ["alpha"]), ("batch", True), ("quick", True),
                        ("cpu_rerun", {"values": [], "call": -1}), ("before_fit", True), ("files", [{"name": "f"}])):
        none([_est("p", PREDICT), _est("s", SCORE, **{word: value})])
    none([_est("p", PREDICT), _est("s", SCORE), _est("t", SCORE, same_as="s"), _est("u", SCORE, same_as="p")])
    own = _est("Ridge", SCORE)
    own["own"] = "Ridge"
    none([_est("p", PREDICT), own])
    none([_est("p", PREDICT, fit_method=""), _est("s", SCORE, fit_method="")])
    none([_est("a"), _est("b")])
    none([_fn("f", None), _fn("g", None)])


def _pair(call=SCORE, **both):
    """Two tests of one fit, the words of `both` on each."""
    return [_est("p", PREDICT, **both), _est("s", call, **both)]


def test_a_call_that_could_move_what_the_other_reads_is_never_derived():
    # audit w1372: the pair without any of it shares, so each case below is refused for its own word
    def derived(lanes):
        return T.derive_riders(lanes, RIDGE)
    assert derived(_pair()) == 1
    # a method the schema says changes its state (the manifest's one bit), one whose row does not say, one that draws
    for method in ("apply", "transform", "score_samples", "decision_function"):
        assert derived(_pair({"method": method, "input": "x"})) == 0, method
    # THE DEFAULT RANDOM SEQUENCE: an owner and its riders are one run on one sequence, so a test that makes a neural
    # layer (its weights are the sequence's next draw when it is given no seed) rides on nothing and carries no rider
    assert derived(_pair(PREDICT, estimator="Tree")) == 1 and derived(_pair(PREDICT, estimator="Conv")) == 0
    assert derived(_pair(makes=[{"estimator": "Conv", "construct": []}])) == 0
    # a made stream goes on with every draw; a made tree is only fitted
    assert derived(_pair(makes=[{"estimator": "Stream", "construct": []}])) == 0
    assert derived(_pair(makes=[{"estimator": "Tree", "construct": []}])) == 1
    assert derived(_pair(makes=[{"estimator": "", "function": "import_model", "state": "Tree"}])) == 0
    # the caller's array written in place, by either fit or either call
    for name, value, shared in (("copy", False, 0), ("copy_X", False, 0), ("overwrite_a", True, 0), ("inplace", True, 0),
                                ("copy", True, 1), ("warm_start", True, 1)):
        word = [{"param": name, "kind": "bool", "value": value}]
        assert derived(_pair(construct=word)) == shared, (name, value)
        assert derived(_pair(fit_keywords=word)) == shared, (name, value)
    for name, value in (("copy", False), ("device", "cpu"), ("seed", 3)):
        call = dict(SCORE, keywords=[{"param": name, "kind": "str", "value": value}])
        assert derived(_pair(call)) == 0, name
    assert derived(_pair(dict(SCORE, then_digest="member"))) == 0


def test_an_owner_whose_written_rider_moves_the_state_carries_no_derived_one():
    lanes = [_est("o", PREDICT), _est("r", {"method": "apply", "input": "x"}, fit_of="o"), _est("a", SCORE)]
    assert T.derive_riders(lanes, RIDGE) == 0 and "fit_of" not in lanes[2]
    lanes = [_est("o", PREDICT), _est("r", {"method": "attribute:coef_", "input": "none"}, fit_of="o"), _est("a", SCORE)]
    assert T.derive_riders(lanes, RIDGE) == 1 and lanes[2]["fit_of"] == "o"


def test_the_proof_catches_a_wrong_derived_pair():
    # `check_riders` is no echo of the derivation: a pair marked as derived whose tests differ in any word of the fit,
    # or that has no call to ride with, is refused
    lanes = _pair()
    assert T.derive_riders(lanes, RIDGE) == 1
    T.check_riders(lanes)
    for word, value in (("construct", []), ("fixture", "square"), ("fit_method", "partial_fit"), ("fit_form", "x"),
                        ("fit_keywords", [{"param": "epochs", "kind": "int", "value": 2}]), ("gpu_only", True),
                        ("makes", [{"estimator": "Tree"}]), ("refs", [{"param": "estimator", "makes": [0]}]),
                        ("grid", [{"key": "alpha", "values": []}])):
        wrong = [dict(l, src=dict(l["src"])) for l in lanes]
        wrong[1]["src"][word] = value
        _refused(wrong, "differ from its owner's")
    wrong = [dict(l, src=dict(l["src"])) for l in lanes]
    wrong[1]["src"]["call"] = None
    _refused(wrong, "digests one call")


def test_the_committed_manifest_says_what_a_method_changes():
    # the derivation reads the manifest's rows, never the schema's: the form it reads is the form that is there
    rows = {e["name"]: e for e in json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())["estimators"]}
    gen = T.member_schema()

    def moves(cls, method):
        return T._row_changes_state(T._method_row(rows[cls], method), gen)
    assert moves("Ridge", "fit") and moves("Generator", "next_stream") and moves("RandomStream", "random")
    assert not moves("Ridge", "predict") and not moves("StandardScaler", "transform")
    assert T._call_reads_only(PREDICT, rows["Ridge"], gen)
    assert rows["Conv2d"]["family"] == "NN_LAYER"


# ---- lane w520-d2a: a MULTI-CALL owner (sized or generated arrays in its calls) carries riders too

X64 = {"key": "X", "dtype": "F32", "shape": [64, 4], "gen": "hash"}
Y64 = {"key": "y", "dtype": "I64", "shape": [64], "gen": "mod", "k": 2}


def _calls(digested):
    """SVC's fit on generated arrays, then decision_function on the same rows; `digested` the index marked."""
    calls = [{"method": "fit", "arrays": [X64, Y64]}, {"method": "decision_function", "arrays": [X64]}]
    calls[digested] = dict(calls[digested], digest=True)
    return calls


def test_a_multi_call_owner_carries_the_fit_digest_as_its_riders():
    # the generator: the item names the owner's call it digests; the rider is the owner's calls with only that call
    # marked, so selected alone it runs the same calls on the same arrays and digests the fit (the fitted state)
    owner = {"lane": "distributed.driver_svm_predict", "estimator": "SVC", "profile": "distributed",
             "construct": {"kernel": "rbf", "devices": [0]}, "fixture": "shared", "fit": False, "calls": _calls(1),
             "note": "the owner", "digests": [{"lane": "distributed.driver_svm", "digest_call": 0, "note": "the fit"}]}
    del M._PROBLEMS[:]
    out, owner_of = M._rider_lanes([(_File, 0, owner)])
    assert _problems() == [] and owner_of == {"distributed.driver_svm": "distributed.driver_svm_predict"}
    rider = out[1][2]
    assert rider["calls"] == _calls(0) and rider["note"] == "the fit" and "digest_call" not in rider
    assert rider["construct"] == owner["construct"] and rider["profile"] == "distributed" and "digests" not in rider
    assert out[0][2]["calls"] == _calls(1)                                   # the owner's own marks are untouched
    for item, words in (({"lane": "r", "digest_call": 2}, "digest_call"), ({"lane": "r", "digest_call": True},
                                                                              "digest_call"),
                        ({"lane": "r", "digest_call": 0, "call": PREDICT}, "digest_call"),
                        ({"lane": "r", "digest_call": 1}, "own digested call")):
        del M._PROBLEMS[:]
        out, owner_of = M._rider_lanes([(_File, 0, dict(owner, digests=[item]))])
        assert any(words in p for p in _problems()), (item, _problems())
        assert owner_of == {} and len(out) == 1, item
    # a plain owner's item never names a call index
    del M._PROBLEMS[:]
    out, owner_of = M._rider_lanes([(_File, 0, _owner(digests=[{"lane": "r", "digest_call": 0, "call": SCORE}]))])
    assert any("digest_call" in p for p in _problems()) and owner_of == {}
    # check_riders: one run for owner and rider, only the digest marks differ
    T.check_riders([_est("o", None, calls=_calls(1)), _est("r", None, fit_of="o", calls=_calls(0))])
    _refused([_est("o", None, calls=_calls(1)), _est("r", None, fit_of="o", calls=_calls(1))], "owner's digested")
    both = _calls(0)
    both[1] = dict(both[1], digest=True)
    _refused([_est("o", None, calls=_calls(1)), _est("r", None, fit_of="o", calls=both)], "exactly one call")
    other = _calls(0)
    other[0] = dict(other[0], arrays=[dict(X64, shape=[32, 4]), Y64])           # other arrays: another fit
    _refused([_est("o", None, calls=_calls(1)), _est("r", None, fit_of="o", calls=other)], "calls differ")
    _refused([_est("o", None, calls=_calls(1)), _est("r", SCORE, fit_of="o", calls=_calls(0))], "carries 'call'")
    _refused([_est("o", None, calls=_calls(1), peer={"estimator": "Worker"}),
              _est("r", None, fit_of="o", calls=_calls(0), peer={"estimator": "Worker"})], "peer")
    moved = _est("r", None, fit_of="o", calls=_calls(0))
    moved["src"]["construct"] = [{"param": "alpha", "kind": "float", "value": 2.0}]
    _refused([_est("o", None, calls=_calls(1)), moved], "differ from its owner's")


# ---- gen_verify_table `cpu_rerun_lines`, packed and read back


def _lane(lines):
    return {"name": "identity.from-arrays.rfc", "kind": 0, "gpu_only": False, "fixture": 0, "fit_form": 0,
            "before_fit": False, "lines": lines, "src": {}}


RERUN = {"values": [{"key": "device", "kind": "str", "text": "cpu"}, {"key": "threaded", "kind": "bool",
                                                                         "integer": 0}], "call": 3}


def test_the_rerun_statements():
    assert T.cpu_rerun_lines(None, "x") == [] and T.cpu_rerun_lines({}, "x") == []
    lines = T.cpu_rerun_lines(RERUN, "x")
    assert len(lines) == 3
    assert lines[0].startswith("    _kt(lane.cpu_rerun_keys, lane.cpu_rerun_values, String(") and '"device"' in lines[0]
    assert '"cpu"' in lines[0]
    assert lines[1].startswith("    _kb(lane.cpu_rerun_keys, lane.cpu_rerun_values, String(") and "False" in lines[1]
    assert lines[2] == "    lane.cpu_rerun_call = 3"
    # the lane's own construction (call -1, the default) writes no call line
    assert not any("cpu_rerun_call" in line for line in T.cpu_rerun_lines(dict(RERUN, call=-1), "x"))


def test_the_rerun_packs_and_reads_back_and_another_layout_is_refused():
    packing = T.LanePacking()
    pool = packing.pr.Pool()
    row = packing.row(_lane(T.cpu_rerun_lines(RERUN, "x")), pool)
    _struct, _head, ops = packing.unpacked(row, pool.packed())
    keys = [(key, value) for key, value in ops if key == "cpu_rerun_keys"]
    assert keys == [("cpu_rerun_keys", "device"), ("cpu_rerun_keys", "threaded")]
    assert len([key for key, _value in ops if key == "cpu_rerun_values"]) == 2
    assert ("cpu_rerun_call", 3) in ops
    # a row stamped with another layout is refused in words, never misread
    head = packing.pr.cell_int(packing.stamp)
    assert row[:len(head)] == head
    stale = packing.pr.cell_int(packing.stamp ^ 1) + row[len(head):]
    with pytest.raises(T.TableError) as e:
        packing.unpacked(stale, pool.packed())
    assert "stamp" in str(e.value)


def test_the_lane_record_holds_the_rerun_and_no_second_owner_and_its_stamp_moved():
    pr, _ps = T.packed_tools()
    text = T.VERIFY_TYPES.read_text()
    fields = dict(pr.parse_structs(text)["VerifyLane"])
    assert fields["cpu_rerun_keys"] == "List[String]" and fields["cpu_rerun_values"] == "List[SchemaValue]"
    assert fields["cpu_rerun_call"] == "Int"
    # the index's VERIFY_LANE_OWNERS is the one place a rider's owner is named (audit w520-v1a)
    assert "fit_of" not in fields
    before = "\n".join(line for line in text.split("\n")
                       if not re.match(r"\s+var cpu_rerun_(keys|values|call): ", line))

    def stamp(source):
        return pr.Layout(pr.parse_structs(source), T.LANE_CTORS, custom=T.LANE_CUSTOM,
                         specials=T.LANE_SPECIALS).stamp()

    assert stamp(text) == T.LanePacking().stamp
    assert stamp(before) != stamp(text)
