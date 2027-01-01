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
    # audit w1438: nor one whose written rider reads an attribute, which a derived rider's call before it may have set
    # (GaussianProcessRegressor.clamped_ is the last predict's)
    for method, derived in (("apply", 0), ("attribute:clamped_", 0), ("predict", 1)):
        lanes = [_est("o", PREDICT), _est("r", {"method": method, "input": "x"}, fit_of="o"), _est("a", SCORE)]
        assert T.derive_riders(lanes, RIDGE) == derived, method
        assert lanes[2].get("fit_of", "") == ("o" if derived else ""), method


def test_a_setting_that_makes_a_later_call_draw_shares_nothing():
    # audit w1438: IterativeImputer(sample_posterior=True): each transform takes the next draws (x_prep/
    # meta_iterimp_owner.mojo moves the state's generator word and its posterior step)
    # the schema says it ("changes_state_when"), and so does the manifest's row of the method
    when = {"param": "sample_posterior", "not_in": [False]}
    rows = {name: dict(RIDGE[name], params=[{"name": "sample_posterior", "default": False}], methods=RIDGE[name]["methods"] + [
        _method("impute", "TRANSFORM", changes_state_when=when)]) for name in ("Ridge", "Tree")}
    for word, shared in (([_value("sample_posterior", "bool", True)], 0), ([_value("sample_posterior", "int", 1)], 0),
                         ([_value("sample_posterior", "bool", False)], 1), ([], 1)):
        assert T.derive_riders(_pair(construct=word), rows) == shared, word
        assert T.derive_riders(_pair(makes=[{"estimator": "Tree", "construct": word}]), rows) == shared, word
    schema = json.loads((ROOT / "src" / "core" / "schema" / "ensemble_select.json").read_text())
    imputer = next(e for e in schema["estimators"] if e["name"] == "IterativeImputer")
    assert [m.get("changes_state_when") for m in imputer["methods"] if m["name"] == "transform"] == [when]
    owner = (ROOT / "src" / "x_prep" / "meta_iterimp_owner.mojo").read_text()
    assert "slot[].rng = box.rng" in owner and "slot[].post_step = box.post_step" in owner


def test_a_name_that_reads_in_one_family_alone_is_listed_for_that_family():
    def reads(method, family, word=1):
        row = {"name": "C", "family": family, "methods": [_method(method, "PREDICT", word)]}
        return T._call_reads_only({"method": method, "input": "x"}, row, M)
    # Croston's forecast fits and GARCH's may fit again; an optimizer's or a schedule's step advances it
    assert reads("forecast", "FORECAST") and not reads("forecast", "FORECAST_X") and not reads("forecast", "FORECAST_SEQ")
    assert reads("step", "SEQUENCE") and not reads("step", "NN_SCHEDULE") and not reads("step", "NN_BLOCK")
    # the manifest's word is asked all the same
    assert reads("decode", "SEQMC") and not reads("decode", "NN_BLOCK", 1 | MOVES)
    # read by lane w1438 and found to change what a later call answers, each in its member
    for method in ("query", "reconstruct", "log_marginal_likelihood", "gibbs", "sample", "correct_covariance",
                   "reweight_covariance", "densify", "sparsify", "match", "estimate_att", "partial_fit", "set_params"):
        assert not reads(method, "LINEAR"), method
    rows = {e["name"]: e for e in json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())["estimators"]}
    for name, method in (("ARIMA", "forecast"), ("DRLearner", "effect"), ("GaussianHMM", "decode"),
                         ("DiffusionMap", "pseudotime"), ("HDBSCAN", "dbscan_clustering")):
        assert T._call_reads_only({"method": method, "input": "x"}, rows[name], M), name
    assert not T._call_reads_only({"method": "forecast", "input": "x"}, rows["GARCH"], M)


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


# ---- lane w1429: one construction written in two ways, and the calls two tests share


def _value(name, kind, value):
    return {"param": name, "kind": kind, "value": value}


PARAMS = [{"name": "alpha", "default": 1.0}, {"name": "max_iter", "default": 50}, {"name": "fit_intercept", "default": True},
          {"name": "solver", "default": "auto"}, {"name": "tol", "default": None}, {"name": "n", "default": None, "required": True},
          {"name": "shape", "default": [1, 1], "default_python": "(1, 1)"}, {"name": "shift", "default": 0.0},
          {"name": "leaf", "default": 1}, {"name": "padding", "default": "same"}]
WRITTEN = {"Ridge": dict(RIDGE["Ridge"], params=PARAMS, attributes=[{"name": "coef_"}, {"name": "padding"}]),
           "Tree": dict(RIDGE["Tree"], params=PARAMS),
           "Boost": dict(RIDGE["Ridge"], name="Boost", family="GBDT", params=PARAMS)}


def test_a_default_written_out_and_the_order_of_the_names_split_no_fit():
    def derived(one, two, **both):
        lanes = [_est("p", PREDICT, construct=one, **both), _est("s", SCORE, construct=two, **both)]
        n = T.derive_riders(lanes, WRITTEN)
        T.check_riders(lanes, WRITTEN)
        if n:
            _refused(lanes, "differ from its owner's")   # (without the class rows the two sources are two constructions)
        return n
    alpha = _value("alpha", "float", 2.0)
    for name, kind, value in (("max_iter", "int", 50), ("fit_intercept", "bool", True), ("solver", "str", "auto"),
                              ("shift", "float", 0.0), ("shift", "float", 0)):
        assert derived([alpha], [_value(name, kind, value), alpha]) == 1, name
        # (audit w1438: a boosting class too; what its fit resolves from the others is left out as None, below)
        assert derived([alpha], [_value(name, kind, value), alpha], estimator="Boost") == 1, name
    # audit w1438, what the run tells apart (section note A DEFAULT WRITTEN OUT): a None given and one left out, a share and a
    # count (1.0 and 1), the two zeros, and a parameter that an attribute of its name answers as it was given
    for name, kind, value in (("tol", "None", None), ("leaf", "float", 1.0), ("leaf", "float", 1), ("alpha", "int", 1),
                              ("shift", "float", -0.0), ("padding", "str", "same")):
        for estimator in ("Ridge", "Boost") if name != "padding" else ("Ridge",):
            assert derived([], [_value(name, kind, value)], estimator=estimator) == 0, (name, value)
    types = (ROOT / "src" / "core" / "member_schema.mojo").read_text()
    assert "d.integer = Int64(SCHEMA_NONE_UNSET)" in types and "finals.append(d^)" in types
    assert derived([alpha, _value("max_iter", "int", 9)], [_value("max_iter", "int", 9), _value("alpha", "float", 2)]) == 1
    # another value, a value of another type, a default that is none or is stated in another form, a name that is no
    # parameter of the class (an alias), a name given twice: two constructions
    for two in ([_value("max_iter", "int", 51), alpha], [_value("max_iter", "str", "50"), alpha],
                [_value("fit_intercept", "int", 1), alpha], [_value("n", "None", None), alpha],
                [_value("shape", "numbers", [1, 1]), alpha], [_value("lambda_l2", "float", 1.0), alpha],
                [_value("max_iter", "int", 50), _value("max_iter", "int", 50), alpha], [_value("alpha", "float", 1.0)]):
        assert derived([alpha], two) == 0, two
    # a made state's construction is compared as it is written: the class that takes it may read the names it was given
    made = [{"estimator": "Tree", "construct": []}]
    lanes = [_est("p", PREDICT, makes=made), _est("s", SCORE, makes=[{"estimator": "Tree", "construct": [
        _value("max_iter", "int", 50)]}])]
    assert T.derive_riders(lanes, WRITTEN) == 0
    assert T.derive_riders([_est("p", PREDICT, makes=made), _est("s", SCORE, makes=made)], WRITTEN) == 1


def test_numbers_that_python_holds_equal_are_told_apart():
    # audit w1438: 1 == 1.0 == True and 0.0 == -0.0 in Python; the run is given an int, a float, a bool and two other words
    texts = [T.exact_text({"n": x}) for x in (1, 1.0, True, 0.0, -0.0, 0, False)]
    assert len(set(texts)) == len(texts)
    for one, two in ((1, 1.0), (1, True), (0.0, -0.0)):
        assert T.derive_riders(_two("fit_keywords", one, two), RIDGE) == 0, (one, two)
        a, b = (dict(FIT, keywords={"n": x}) for x in (one, two))
        assert _prefixes(_of_calls("p", a, _read("predict")), _of_calls("s", b, _read("score"))) == [], (one, two)
        # and the proof refuses a pair that says they are one
        pair = _two("fit_keywords", one, two)
        pair[1].update(fit_of="p", derived_rider=True)
        pair[1]["src"]["fit_of"] = "p"
        _refused(pair, "differ from its owner's")
    # a float array's numbers are its words however they are written, but for the sign of a zero
    zero = [dict(FX, data=[x, 2.0]) for x in (0, 0.0, -0.0)]
    a, b, c = (_of_calls("t%d" % k, dict(FIT, arrays=[x]), _read("predict")) for k, x in enumerate(zero))
    assert _prefixes(a, b, c) == [("t1", "t0", 2)]


def _two(word, one, two):
    """Two plain tests that differ in the value of one named number of `word` alone."""
    return [_est(name, call, **{word: [{"param": "n", "kind": "int", "value": x}]})
            for name, call, x in (("p", PREDICT, one), ("s", SCORE, two))]


FX = {"key": "X", "dtype": "F32", "shape": [2, 1], "data": [1.0, 2.0]}
FIT = {"method": "fit", "arrays": [FX]}


def _read(method, **more):
    return dict({"method": method, "arrays": [FX], "digest": True}, **more)


def _of_calls(name, *calls, **src):
    return _est(name, None, fit_method="", calls=list(calls), **src)


def _prefixes(*lanes):
    lanes = list(lanes)
    T.derive_riders(lanes, RIDGE)
    T.check_riders(lanes, RIDGE)
    return [(lane["name"], lane["fit_of"], lane.get("shared_calls")) for lane in lanes if lane.get("fit_of")]


def test_tests_that_share_their_calls_through_the_fit_ride_on_one_run():
    assert _prefixes(_of_calls("p", FIT, _read("predict")), _of_calls("s", FIT, _read("score")),
                     _of_calls("f", dict(FIT, digest=True))) == [("s", "p", 1), ("f", "p", 1)]
    # one array written in whole numbers by the one and in floats by the other is one array
    assert _prefixes(_of_calls("p", FIT, _read("predict")),
                     _of_calls("s", dict(FIT, arrays=[dict(FX, data=[1, 2])]), _read("score"))) == [("s", "p", 1)]
    # the same calls further on are shared too; each test's own marks and expectations split nothing
    assert _prefixes(_of_calls("p", FIT, _read("predict"), _read("score")),
                     _of_calls("s", dict(FIT, expect=[{"name": "n", "values": [1]}]), _read("predict", digest=False),
                               _read("score"))) == [("s", "p", 3)]
    # a test that changes the state after the shared calls owns, wherever it stands in the table: its calls run after the riders'
    more = {"method": "partial_fit", "arrays": [FX], "digest": True}
    assert _prefixes(_of_calls("p", FIT, _read("predict")), _of_calls("m", FIT, more)) == [("p", "m", 1)]
    assert _prefixes(_of_calls("m", FIT, more), _of_calls("n", FIT, dict(more, arrays=[dict(FX, data=[3.0, 4.0])]))) == []
    # an owner of written riders carries those of a prefix beside them, and rides on nothing
    calls = [FIT, _read("predict")]
    written = _of_calls("r", dict(FIT, digest=True), _read("predict", digest=False), fit_of="o")
    assert _prefixes(_of_calls("s", FIT, _read("score")), _of_calls("o", *calls), written) == [
        ("s", "o", 1), ("r", "o", None)]


def test_what_rides_on_no_prefix():
    def rides(other):
        """Whether `other` ("s") rides on the plain test p (p may ride on it: what s does after the fit comes after p's calls)."""
        return [x for x in _prefixes(_of_calls("p", FIT, _read("predict")), other) if x[0] == "s"]
    given = {"key": "n", "kind": "int", "integer": 1}
    for name, other in (
            ("other rows", _of_calls("s", dict(FIT, arrays=[dict(FX, data=[1.0, 3.0])]), _read("score"))),
            ("another construction", _of_calls("s", FIT, _read("score"), construct=[])),
            ("no fit among the shared calls", _of_calls("s", _read("predict"), FIT)),
            ("a call that changes the state", _of_calls("s", FIT, _read("apply"))),
            ("a call that is not known to read", _of_calls("s", FIT, _read("get_booster"))),
            ("a call on a made state", _of_calls("s", FIT, _read("score", on=0))),
            ("an earlier call's answer as an array", _of_calls("s", FIT, _read("score", arrays=[{"key": "X", "ref": "$a"}]))),
            ("an earlier call's answer as a value", _of_calls("s", FIT, _read("score", values=[{"key": "n", "ref": "$a"}]))),
            ("a call that is to be refused", _of_calls("s", FIT, _read("score", refusal="ValueError: no"))),
            ("a call that draws", _of_calls("s", FIT, _read("score", values=[dict(given, key="seed")]))),
            ("a call that may write its input", _of_calls("s", FIT, _read("score", values=[
                {"key": "copy", "kind": "bool", "integer": 0}]))),
            ("the tamper after the fit", _of_calls("s", FIT, _read("score", tamper=True))),
            ("a fit with no word to move", _of_calls("s", dict(FIT, arrays=[dict(FX, dtype="I32")]), _read("score"))),
            ("a fixture fit before the calls", _est("s", None, calls=[FIT, _read("score")])),
            ("a word beyond the form", _of_calls("s", FIT, _read("score"), files=[{"name": "f"}])),
            ("no digest", _of_calls("s", FIT, _read("score", digest=False)))):
        assert rides(other) == [], name
    assert rides(_of_calls("s", FIT, _read("score", values=[given]))) == [("s", "p", 1)]
    # the tamper's word in another call than the owner's: neither rides on the other
    assert _prefixes(_of_calls("p", FIT, _read("predict")), _of_calls("s", FIT, _read("score", tamper=True))) == []
    # two that fit whole numbers alike: no word of a shared call for a tamper run to move
    whole = dict(FIT, arrays=[dict(FX, dtype="I32")])
    assert _prefixes(_of_calls("p", whole, _read("predict")), _of_calls("s", whole, _read("score"))) == []


TREND = {"method": "attribute:trend_", "digest": True}


def test_an_owner_that_reads_what_a_call_leaves_carries_no_rider_with_calls():
    # audit w1438: ProphetForecaster.trend_ is the last predict's. A rider's predict runs before the owner's next call, so an
    # owner that reads the attribute without a predict of its own in between would read the rider's
    def rides(*after):
        owner = _of_calls("o", FIT, _read("predict"), *after)
        return [x for x in _prefixes(owner, _of_calls("s", FIT, _read("score"))) if x[0] == "s"]
    assert rides() == [("s", "o", 1)]
    for after in (TREND, {"function": "diagnostics.transfers", "digest": True}, {"make": "Ridge", "digest": True},
                  {"load": "lane", "digest": True}, _read("score", values=[{"key": "path", "saved": "lane"}]),
                  _read("score", values=[{"key": "model", "ref": "lane"}])):
        assert rides(after) == [], after
    # a new fit drops what was left; a partial one may not
    assert rides(dict(FIT, arrays=[dict(FX, data=[5.0, 6.0])]), TREND) == [("s", "o", 1)]
    assert rides({"method": "partial_fit", "arrays": [FX]}, TREND) == []
    # a rider with no call of its own leaves nothing
    fitted = _of_calls("f", dict(FIT, digest=True))
    assert _prefixes(_of_calls("o", FIT, _read("predict"), TREND), fitted) == [("f", "o", 1)]
    # a test that states attributes of its own is judged on them after its last call, which a rider's run does not do
    stated = _of_calls("s", FIT, _read("score"), expect_attributes=[{"of": "trend_", "values": [1.0]}])
    assert _prefixes(_of_calls("p", FIT, _read("predict")), stated) == []


def test_the_run_gives_every_rider_the_state_its_own_run_would():
    run = (ROOT / "src" / "core" / "verify_run.mojo").read_text()
    step = run[run.index("\ndef _prefix_riders_at("):run.index("\ndef _calls_digest(")]
    # every rider takes the owner's call before any rider's own calls follow: two passes, never one
    assert step.count("for r in range(len(riders.lanes))") == 2
    assert step.index("_prefix_rider_take(") < step.index("_prefix_rider_tail(")
    body = run[run.index("\ndef _calls_digest("):run.index("\ndef _run_calls(")]
    # and the riders of the whole run read the state as the call left it, before them
    assert body.index("var ridden_part = _call_part(") < body.index("_prefix_riders_at(c, ")
    # a refusal of the owner names itself in every rider it leaves unanswered
    assert body.count("riders.cut_short(lane.name, ") == 2


def test_the_three_tests_of_one_fit_share_it_and_part():
    # audit w1438: the verify's own tests of the shared run; their arms run a rider after, or judge it on, the owner's next calls
    rows = {e["name"]: e for e in json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())["estimators"]}
    path = ROOT / "src" / "core" / "schema" / "verify_lanes.d" / "shared_prefix_w1438.json"
    tests = json.loads(path.read_text())["lanes"]
    lanes = [_of_calls(x["lane"], *x["calls"], estimator=x["estimator"], construct=[], expect=[x["expect"]])
             for x in reversed(tests) if "calls" in x]   # (the owner is the one that fits on, wherever it stands)
    assert T.derive_riders(lanes, rows) == 2
    T.check_riders(lanes, rows)
    owner = "identity.w1438.prefix-owner"
    assert {lane["name"]: (lane.get("fit_of"), lane.get("shared_calls")) for lane in lanes} == {
        owner: (None, None), "identity.w1438.prefix-transform": (owner, 1), "identity.w1438.prefix-inverse": (owner, 1)}
    named = tests[-1]["verify"]["values"][0]["text"].split(",")
    assert sorted(named) == sorted(lane["name"] for lane in lanes)


def test_the_proof_catches_a_wrong_prefix_pair():
    def wrong(words, owner=None, n=1, calls=(FIT, _read("score")), **src):
        rider = _of_calls("s", *calls, **src)
        rider.update(fit_of="p", derived_rider=True, shared_calls=n)
        with pytest.raises(T.TableError) as e:
            T.check_riders([owner or _of_calls("p", FIT, _read("predict")), rider], RIDGE)
        assert words in str(e.value), str(e.value)
    wrong("are not its owner's", n=2)
    wrong("are not its owner's", n=0)
    wrong("are not its owner's", n=3)
    wrong("are not its owner's", calls=(dict(FIT, arrays=[dict(FX, data=[9.0, 2.0])]), _read("score")))
    wrong("differ from its owner's", construct=[])
    wrong("may change what its owner reads", calls=(FIT, _read("apply")))
    wrong("may change what its owner reads", calls=(FIT, _read("partial_fit")))
    wrong("reads what the rider's calls may leave", owner=_of_calls("p", FIT, _read("predict"), TREND))
    wrong("the tamper's word", calls=(FIT, _read("score", tamper=True)))
    wrong("digests no call", calls=(FIT, _read("score", digest=False)))
    wrong("no call of the shared prefix fits", calls=(_read("predict"), _read("score")),
          owner=_of_calls("p", _read("predict"), FIT))
    wrong("the multi-call form alone", resident=True)
    wrong("the multi-call form alone", owner=_est("p", PREDICT))


def test_the_index_says_how_many_calls_a_rider_shares_and_the_keys_read_it():
    import verify_data as VD
    ix = {"names": ["p", "s"], "owners": [-1, 0], "shared_calls": [-1, 1]}
    assert [VD._owner_words(ix, k) for k in (0, 1)] == ["-", "p@1"]
    assert VD._owner_words(dict(ix, shared_calls=None), 1) == "p" and VD._owner_words(dict(ix, shared_calls=[-1, -1]), 1) == "p"
    # the front hands the number over beside the rider, and the run's record holds it
    front = (ROOT / "src" / "core" / "core_verify.mojo").read_text()
    assert "held.shared.append(shared)" in front and "verify_lane_shared_calls(riders[r])" in front
    run = (ROOT / "src" / "core" / "verify_run.mojo").read_text()
    body = run[run.index("\ndef _calls_digest("):run.index("\ndef _run_calls(")]
    # the riders of a prefix take a call when the owner's run has made it, before the owner's next
    assert body.index("_lane_or_peer_call(") < body.index("_prefix_riders_at(c, ") < body.index("_free_held(minted)")


def test_the_listing_of_the_repeated_fits():
    lanes = [_est("p", PREDICT), _est("s", SCORE), _est("t", {"method": "transform", "input": "x"}),
             _of_calls("a", FIT, _read("predict")), _of_calls("b", FIT, _read("score")), _est("alone", PREDICT, fixture="square"),
             _est("nothing", PREDICT, fit_method="")]
    for lane in lanes:
        lane["table"] = 0
    T.derive_riders(lanes, RIDGE)
    text, line = T.fit_repeats(lanes, RIDGE, ["linear"])
    rows = [r.split("\t") for r in text.splitlines()[2:]]
    assert len(rows) == 2 and all(r[0] == "linear" and len(r) == 9 for r in rows)
    by_first = {r[8]: r for r in rows}
    assert by_first["p"][2:7] == ["3", "0", "1", "0", "2"] and "transform" in by_first["p"][7]
    assert by_first["a"][2:8] == ["2", "0", "1", "1", "1", "-"]
    assert line.startswith("6 tests of 3 fits: 0 ride as written, 2 by derivation (1 of them on a shared prefix of calls); "
                           "4 fits run, 1 of them repeat")


# ---- lane w1429: a table has one pool


def test_an_array_that_many_tests_hold_is_written_once_a_table_and_never_in_a_row():
    packing = T.LanePacking()

    def lane(name, byte):
        x = {"key": "X", "dtype": "U8", "shape": [70000], "data": [byte] * 70000}
        return dict(_lane(["    var call_0 = VerifyCall(String(\"fit\"))", T.array_line("call_0", "arrays", x, name),
                           "    lane.calls.append(call_0^)"]), name=name)
    groups = packing.groups([lane("t%d" % k, k % 3) for k in range(6)], "linear")
    assert len(groups) == 1
    pool, rows = groups[0]
    assert len(rows) == 6 and all(len(row) < 1000 for row in rows)
    # 70,000 bytes are two parts of 32,768 (alike, so one entry) and one of 4,464: 2 x 37,232 = 74,464 digits for each of the
    # three arrays, 223,392 in all, beside the cells' own heads (the pool of a group ended at 180,000)
    assert 223392 <= len(pool) < 223392 + 200
    # a test's row does not say where the arrays of the tests before it stand but by the reference, which the keys write out
    import verify_data as VD
    alone = packing.groups([lane("t1", 1)], "linear")[0]
    assert VD.row_cells(rows[1].encode(), pool.encode()) == VD.row_cells(alone[1][0].encode(), alone[0].encode())


def _keys(lanes, owners=None, shared=None):
    """{test: its part of the verify's data (tools/ops/verify_data.py `test_parts`)} of one table that holds `lanes`."""
    import verify_data as VD
    packing = T.LanePacking()
    pool, rows = packing.groups(lanes, "linear")[0]
    n = len(lanes)
    ix = {"names": [lane["name"] for lane in lanes], "tables": ["linear"], "places": [(0, k) for k in range(n)],
          "references": [""] * n, "families": [1] * n, "owners": owners or [-1] * n, "twins": [-1] * n,
          "shared_calls": shared or [-1] * n, "quick": [False] * n, "fixtures": [b"shared"], "estimators": n,
          "layout": packing.stamp, "table_sha": {"linear": "-"}, "every": "-",
          "table_data": {"linear": {"rows": [(0, row.encode()) for row in rows], "pools": [pool.encode()]}}}
    return {name: key for name, (key, texts) in VD.test_parts(ix, "linear", {}).items() if texts is not None}


def test_an_edit_of_a_tests_data_moves_its_own_key_and_no_others():
    # audit w1438, over one pool a table: the array stands in the pool, so the key must read through the reference
    def lane(name, byte, n=64):
        x = {"key": "X", "dtype": "U8", "shape": [n], "data": [byte] * n}
        return dict(_lane(["    var call_0 = VerifyCall(String(\"fit\"))", T.array_line("call_0", "arrays", x, name),
                           "    lane.calls.append(call_0^)"]), name=name)
    a, b, c = lane("a", 1), lane("b", 2), lane("c", 3)
    base = _keys([a, b, c])
    assert sorted(base) == ["a", "b", "c"] and len(set(base.values())) == 3

    def moved(now):
        return sorted(name for name in base if now[name] != base[name])
    assert moved(_keys([a, lane("b", 9), c])) == ["b"]
    assert moved(_keys([a, lane("b", 2, 65), c])) == ["b"]
    short = lane("b", 2, 4)   # (four bytes stand in the row, sixty-four in the pool)
    with_short = _keys([a, short, c])
    assert moved(with_short) == ["b"]
    added = _keys([lane("z", 2, 4), a, short, c])
    assert {name: added[name] for name in with_short} == with_short
    # a test added before them, of an array they hold or of another, moves none
    for added in (lane("z", 2), lane("z", 7)):
        assert moved(_keys([added, a, b, c])) == []
    # a rider and its owner answer in one run: an edit of either moves both, and so does how much they share
    ridden = _keys([a, b, c], owners=[-1, 0, -1], shared=[-1, 1, -1])
    for now in (_keys([lane("a", 9), b, c], [-1, 0, -1], [-1, 1, -1]), _keys([a, lane("b", 9), c], [-1, 0, -1], [-1, 1, -1]),
                _keys([a, b, c], [-1, 0, -1], [-1, 2, -1]), _keys([a, b, c], [-1, 0, -1])):
        assert now["a"] != ridden["a"] and now["b"] != ridden["b"] and now["c"] == ridden["c"]


def test_an_entry_of_a_name_and_a_form_is_one_op_and_reads_back_as_its_seven_words():
    packing = T.LanePacking()
    plain = T.entry_lines("loss", T.EXPECT_FINITE, [], 0.0, "", -1, None)
    others = [T.entry_lines("loss", T.EXPECT_FINITE, [], 1e-3, "", -1, None), T.entry_lines("loss", T.EXPECT_TEXT, [], 0.0, "x", -1, None),
              T.entry_lines("loss", T.EXPECT_SHAPE, [], 0.0, "", -1, [2]), T.entry_lines("loss", T.EXPECT_VALUES, [1.0], 0.0, "", -1, None)]
    assert T.plain_entry_at(plain, 0) == ('String("loss")', T.EXPECT_FINITE)
    assert all(T.plain_entry_at(x, 0) is None for x in others)

    def ops(lines):
        pool = packing.pr.Pool()
        row = packing.row(_lane(lines), pool)
        return row, [x for x in packing.unpacked(row, pool.packed())[2] if x[0].startswith("expect_")]
    row, got = ops(plain)
    assert got == [("expect_names", "loss"), ("expect_forms", T.EXPECT_FINITE), ("expect_counts", 0), ("expect_tolerances", 0.0),
                   ("expect_texts", ""), ("expect_dtypes", -1), ("expect_ranks", -1)]
    assert len(row) - len(ops([])[0]) < 24
    # beside the others, in the order they are stated: an entry is the same place of every list
    every = others[0] + plain + others[3] + plain
    _row, got = ops(every)
    assert [v for k, v in got if k == "expect_forms"] == [T.EXPECT_FINITE, T.EXPECT_FINITE, T.EXPECT_VALUES, T.EXPECT_FINITE]
    assert [v for k, v in got if k == "expect_counts"] == [0, 0, 1, 0]
    assert len({sum(1 for k, _v in got if k == name) for name in ("expect_names", "expect_forms", "expect_counts",
                "expect_tolerances", "expect_texts", "expect_dtypes", "expect_ranks")}) == 1
    # the decoder writes the same seven words
    branch = packing.decoder_text().split("v.expect_counts.append(0)", 1)
    assert len(branch) == 2 and branch[0].endswith(
        "v.expect_names.append(r.next_text())\n            v.expect_forms.append(r.next_int())\n            ")
    assert branch[1].startswith("\n            v.expect_tolerances.append(0.0)\n            v.expect_texts.append(String(\"\"))\n"
                                "            v.expect_dtypes.append(-1)\n            v.expect_ranks.append(-1)\n")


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
