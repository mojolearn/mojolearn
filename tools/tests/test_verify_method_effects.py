# SPDX-License-Identifier: Apache-2.0
"""Lane w1035: WHAT JUDGES A CALL WHOSE EFFECT IS NOT ITS ANSWER (tools/ops/verify_method_coverage.py, rules T5 to T8): a
state's handle is no value; a file, a container or a handle is judged by the judged call that reads it; a guard by the run
that goes on; a closer by a later refusal; a method that refuses always by its refusal's words; and an estimator test's note
is carried to where its derivation is read. Each rule both ways: what it credits, and the neighbour it does not. Small
manifests written here; no build, no core.

    python3 -m pytest -q tools/tests/test_verify_method_effects.py
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import gen_member_schema as gen  # noqa: E402
import verify_method_coverage as m  # noqa: E402
import verify_relations as VR  # noqa: E402


def _out(name, kind="data", **more):
    return dict({"name": name, "kind": kind}, **more)


def _method(name, *outputs):
    return {"name": name, "output": {"form": "result"}, "outputs": list(outputs)}


MANIFEST = {
    "estimators": [
        {"name": "KMeans", "family": "KMEANS", "methods": [
            {"name": "fit", "output": {"form": "self"}}, {"name": "score", "output": {"form": "scalar"}}]},
        {"name": "Data", "family": "DATA", "methods": [
            _method("set"), _method("get", _out("data")), _method("save"), _method("close"),
            _method("write_ranks", _out("path"))]},
        {"name": "Data.load", "family": "DATA", "constructs": "Data", "methods": []},
        {"name": "OrderedRMSE", "family": "GBDT", "methods": [
            _method("predict_proba", _out("p")), _method("predict", _out("y"))]}],
    "functions": [
        {"path": "base.clone", "module": "base", "outputs": [
            _out("estimator", state_family="estimator_family"), _out("estimator_family", layout_of=True)]},
        {"path": "metrics.get_scorer", "module": "metrics", "outputs": [_out("scorer", "scalar", handle_family=57)]},
        {"path": "scorer_call", "module": "", "outputs": [_out("score", "scalar")]},
        {"path": "linalg.require_identical", "module": "linalg", "outputs": []},
        {"path": "check_rows", "module": "", "outputs": []},
        {"path": "reset_all", "module": "", "outputs": []},
        {"path": "datasets.dump_svmlight_file", "module": "datasets", "outputs": []},
        {"path": "load_svmlight_file", "module": "", "outputs": [_out("y")]},
        {"path": "adapters.h5ad.write_h5ad", "module": "adapters", "outputs": []},
        {"path": "adapters.medimage.write_dicom", "module": "adapters", "outputs": [_out("files", dtype="TEXT")]},
        {"path": "read_mask", "module": "", "outputs": [_out("array")]},
        {"path": "verification.commitment", "module": "verification", "outputs": [_out("value")]},
        {"path": "verification.compare", "module": "verification", "outputs": [_out("value")]},
        {"path": "adapters.single_cell.run", "module": "adapters", "outputs": [_out("slots", dtype="TEXT")]},
        {"path": "resident_open", "module": "", "outputs": [_out("value")]},
        {"path": "resident_close", "module": "", "outputs": [_out("value")]}]}


def _status(src, kind=0, **more):
    """{name: status} of one test, its statements written by the generator's own functions."""
    G = m._generator()
    if kind:
        lines = G.function_verify_lines(src["verify"], "t") if src.get("verify") else []
        lines += G.expectation_lines(src.get("expect") or [], "t")
    else:
        lines = [line for x in src.get("expect") or [] for line in G.stated_oracle_lines(x)]
        lines += G.own_call_lines(src.get("calls"), lines)
    lane = dict({"name": "t", "kind": kind, "src": src, "lines": lines, "estimator": src.get("estimator")}, **more)
    rows = m.table_rows(MANIFEST, [m.lane_words(m.Classes(MANIFEST), lane)], {})
    return {row["name"]: row["status"] for row in rows}


def _text(key, text):
    return {"key": key, "kind": "str", "text": text}


def _calls(*calls, estimator="Data", **more):
    return dict({"estimator": estimator, "fit_method": "", "note": "by hand", "calls": list(calls),
                 "expect": [{"values": [1.0], "atol": 0.0}]}, **more)


def test_a_states_handle_is_no_value_whatever_its_kind():
    by_path = {f["path"]: f for f in MANIFEST["functions"]}
    assert not m.answers_value(by_path["base.clone"]) and not m.answers_value(by_path["metrics.get_scorer"])
    # a value beside the handle is still a value, and a layout word alone is one too
    assert m.answers_value({"outputs": [_out("scorer", handle_family=57), _out("score", "scalar")]})
    assert m.answers_value({"outputs": [_out("ends", layout_of=True)]})


def test_a_clone_is_judged_by_what_it_then_answers():
    fit, score = {"on": "$c", "method": "fit"}, {"on": "$c", "method": "score", "digest": True}
    clone = {"function": "base.clone", "values": [{"key": "estimator", "ref": "lane"}], "as": "$c"}
    status = _status(_calls(clone, fit, score, estimator="KMeans"))
    assert (status["base.clone"], status["KMeans.fit"], status["KMeans.score"]) == ("through", "through", "judged")
    # the original's score says nothing of the clone
    status = _status(_calls(clone, {"method": "score", "digest": True}, dict(score, digest=False), estimator="KMeans"))
    assert status["KMeans.score"] == "judged"
    assert _status(_calls({"method": "score", "digest": True}, clone, estimator="KMeans"))["base.clone"] == "executed"


def test_a_function_that_answers_a_handle_is_judged_by_the_call_that_is_given_it():
    after = {"function": "scorer_call", "values": [{"key": "scoring", "ref": "lane"}], "digest": True,
             "expect": [{"name": "score", "values": [-4.0]}]}
    src = {"function": "metrics.get_scorer", "verify": {"values": [_text("scoring", "r2")], "after": [after]}}
    assert _status(src, 1, function="metrics.get_scorer", expect_source="by hand")["metrics.get_scorer"] == "through"
    alone = {"function": "metrics.get_scorer", "verify": {"values": [_text("scoring", "r2")], "after": [
        dict(after, values=[_text("scoring", "r2")])]}}
    assert _status(alone, 1, function="metrics.get_scorer", expect_source="by hand")["metrics.get_scorer"] == "digest"


DUMP = {"function": "datasets.dump_svmlight_file", "values": [_text("f", "{verify_dir}/a.svm")]}
LOAD = {"function": "load_svmlight_file", "digest": True, "values": [_text("f", "{verify_dir}/a.svm")]}


def test_a_writer_is_judged_by_the_judged_call_that_reads_its_file():
    assert _status(_calls(DUMP, LOAD))["datasets.dump_svmlight_file"] == "through"
    listed = dict(LOAD, values=[{"key": "files", "kind": "texts", "texts": ["{verify_dir}/a.svm", "{verify_dir}/b.svm"]}])
    assert _status(_calls(DUMP, listed))["datasets.dump_svmlight_file"] == "through"


@pytest.mark.parametrize("calls, more", [
    ((DUMP, dict(LOAD, values=[_text("f", "{verify_dir}/ab.svm")])), {}),  # another file
    ((LOAD, DUMP), {}),                                                    # read before it was written
    ((DUMP, LOAD), {"note": "a number"}),                                  # nothing derives the reader's answer
    ((DUMP, LOAD), {"expect": []})])                                       # nothing states it
def test_a_file_nothing_judged_reads_judges_no_writer(calls, more):
    assert _status(_calls(*calls, **more))["datasets.dump_svmlight_file"] == "executed"


def test_two_readers_of_one_file_are_not_joined():
    # (a file the test wrote itself: reading it twice joins nothing)
    twice = _calls({"make": "Data.load", "as": "$d", "values": [_text("path", "{verify_dir}/a.svm")]}, LOAD)
    assert _status(twice)["Data.load"] == "executed"


def test_a_container_written_out_is_judged_by_its_file_and_not_by_itself():
    write = {"function": "adapters.h5ad.write_h5ad", "values": [_text("filepath", "{verify_dir}/a.h5ad"),
                                                                 {"key": "adata", "ref": "lane"}]}
    status = _status(_calls({"method": "set"}, write, {"method": "get", "digest": True}))
    assert (status["adapters.h5ad.write_h5ad"], status["Data.set"], status["Data.get"]) == ("executed", "through", "judged")
    back = {"make": "Data.load", "as": "$b", "values": [_text("path", "{verify_dir}/a.h5ad")]}
    status = _status(_calls({"method": "set"}, write, back, {"on": "$b", "method": "get", "digest": True}))
    assert (status["adapters.h5ad.write_h5ad"], status["Data.set"]) == ("through", "through")


def test_a_directory_and_a_file_beside_the_one_named():
    write = {"function": "adapters.medimage.write_dicom", "values": [_text("directory", "{verify_dir}/d")]}
    read = {"function": "read_mask", "digest": True, "values": [_text("source", "{verify_dir}/d/mask_0.dcm")]}
    assert _status(_calls(write, read))["adapters.medimage.write_dicom"] == "through"
    other = dict(read, values=[_text("source", "{verify_dir}/d2/mask_0.dcm")])
    assert _status(_calls(write, other))["adapters.medimage.write_dicom"] == "executed"
    # commitment writes the file beside the document it is given: a reader of the document alone says nothing of it
    commit = {"function": "verification.commitment", "values": [_text("doc", "{verify_dir}/a.json")]}

    def compared(*texts):
        src = {"function": "verification.compare", "expect": [{"name": "value", "contains": "MATCH"}],
               "verify": {"calls": [commit], "values": [_text("v%d" % k, t) for k, t in enumerate(texts)]}}
        return _status(src, 1, function="verification.compare", expect_source="by hand")["verification.commitment"]
    assert compared("{verify_dir}/a.json", "{verify_dir}/a.json.commitment") == "through"
    assert compared("{verify_dir}/a.json") == "executed"


def test_a_container_changed_in_place_and_a_handle_opened():
    run = {"function": "adapters.single_cell.run", "values": [_text("function", "pp.log1p"),
                                                               {"key": "container", "ref": "lane"}]}
    get = {"method": "get", "digest": True}
    assert _status(_calls({"method": "set"}, run, get))["adapters.single_cell.run"] == "through"
    assert _status(_calls({"method": "set"}, get, run))["adapters.single_cell.run"] == "executed"
    other = dict(run, values=[run["values"][0], {"key": "container", "ref": "make:0"}])
    assert _status(_calls(other, get, makes=[{"estimator": "Data"}]))["adapters.single_cell.run"] == "executed"
    opened = {"function": "resident_open", "as": "$s"}
    close = {"function": "resident_close", "values": [{"key": "scope", "ref": "$s"}], "digest": True}
    assert _status(_calls(opened, close))["resident_open"] == "through"
    assert _status(_calls(opened, dict(close, values=[])))["resident_open"] == "executed"


def test_a_method_that_answers_its_own_path_is_not_judged_by_the_file():
    # (its answer is a value a test can state, and it stands in no table)
    write = {"method": "write_ranks", "values": [_text("path", "{verify_dir}/r.tsv")]}
    assert _status(_calls(write, dict(LOAD, values=[_text("f", "{verify_dir}/r.tsv")])))["Data.write_ranks"] == "executed"
    save = {"method": "save", "on": 0, "values": [_text("path", "{verify_dir}/m")]}
    read = dict(LOAD, values=[_text("f", "{verify_dir}/m")])
    assert _status(_calls(save, read, makes=[{"estimator": "Data"}]))["Data.save"] == "through"


def test_a_save_nothing_reads_is_not_judged_by_the_state_it_was_made_of():
    # audit w1035a: the judged call runs on the saved state and says nothing of the file
    save = {"method": "save", "values": [_text("path", "{verify_dir}/m")]}
    get = {"method": "get", "digest": True}
    status = _status(_calls({"method": "set"}, save, get))
    assert (status["Data.save"], status["Data.set"], status["Data.get"]) == ("executed", "through", "judged")
    # the save every class has, by the same rule, and by the state loaded from its file
    score = {"method": "score", "digest": True}
    assert _status(_calls(save, score, estimator="KMeans"))["*.save"] == "executed"
    back = {"load": "{verify_dir}/m", "class": "KMeans", "as": "$b"}
    assert _status(_calls(save, back, dict(score, on="$b"), estimator="KMeans"))["*.save"] == "through"


def test_a_statistic_a_constant_answer_has_states_no_answer():
    # audit w1035a: a constant 1 / 2 has the mean of a uniform's draws; its rank correlation is 0
    def of(statistic, lo, hi, excludes):
        x = {"name": "y", "relation": "within", "of": statistic, "values": [lo, hi], "excludes": excludes}
        assert VR.read_relation(x) is not None
        return m.states_value([x])
    assert not of("mean", 0.4, 0.6, [0]) and not of("min", 0, 0.05, [-3]) and not of("kendall", -0.1, 0.1, [1])
    assert of("kendall", 0.2, 0.8, [0]) and of("kendall", -0.8, -0.2, [0])


def test_a_guard_is_given_nothing():
    get = {"method": "get", "digest": True}
    assert _status(_calls({"function": "linalg.require_identical"}, get))["linalg.require_identical"] == "through"
    assert _status(_calls(get, {"function": "linalg.require_identical"}))["linalg.require_identical"] == "executed"
    # one that is given rows should refuse some: the run that goes on does not show it
    given = {"function": "check_rows", "arrays": [{"key": "X", "dtype": "F32", "shape": [1], "data": [1.0]}]}
    assert _status(_calls(given, get))["check_rows"] == "executed"
    # and one that is given nothing and stands in no table has an effect the run that goes on does not show either
    assert _status(_calls({"function": "reset_all"}, get))["reset_all"] == "executed"


def test_a_closer_is_judged_by_the_refusal_that_says_closed():
    get, close = {"method": "get", "digest": True}, {"method": "close"}
    refused = {"method": "get", "refusal": "this Data has been closed"}
    assert _status(_calls(get, close, refused))["Data.close"] == "through"
    for calls in ((get, close), (get, refused, close), (get, close, dict(refused, refusal="rows must be 3")),
                  (get, close, dict(refused, on=0))):
        assert _status(_calls(*calls, makes=[{"estimator": "Data"}]))["Data.close"] == "executed", calls


def test_a_method_that_refuses_always_is_judged_by_its_words_and_no_other_is():
    words = m.ALWAYS_REFUSES[("OrderedRMSE", "predict_proba")]
    predict = {"method": "predict", "digest": True}

    def of(method, text):
        return _status(_calls({"method": method, "refusal": text}, predict, estimator="OrderedRMSE"))
    assert of("predict_proba", "no probabilities; " + words)["OrderedRMSE.predict_proba"] == "judged"
    assert of("predict_proba", "X has 3 features")["OrderedRMSE.predict_proba"] == "none"
    refused = _status(_calls({"method": "get", "refusal": words}, {"method": "set", "digest": True}))
    assert refused["Data.get"] == "none"


def test_the_closed_tables_name_public_functions_and_their_arguments():
    # (a renamed function or argument would leave its row judging nothing, silently)
    manifest = json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text())
    rows = {f["path"]: f for f in manifest["functions"]}
    for path, argument in [(p, a) for p, (a, _added) in m.WRITERS.items()] + list(m.CHANGES.items()):
        assert argument in {p.get("name") for p in rows[path]["params"]}, path
    assert all(path in rows for path in m.HANDLES + m.GUARDS)
    classes = m.Classes(manifest)
    assert all(classes.method(*asked) for asked in m.ALWAYS_REFUSES)


def test_a_verify_command_is_the_release_checks_where_the_exemptions_say_so():
    # lane w1035: a command that starts verify tests cannot be one: its row names the native check and the reason
    listed = {"verification.commitment": ("verification-tool", "r"), "verification.lanes": ("verification-tool", "runs tests"),
              "verification.model": ("helper", "r")}
    released = m.release_checks(listed)
    assert released == {"verification.lanes": m.RELEASE_CHECKS["verification.lanes"] + ": runs tests"}
    manifest = {"estimators": [], "functions": [{"path": "verification.lanes", "module": "verification", "outputs": []},
                                                {"path": "verification.model", "module": "verification", "outputs": []}]}

    def rows(said=()):
        test = {"name": "t", "same_as": "", "judged": True, "twin": None, "unresolved": 0, "said": list(said)}
        return {row["name"]: row for row in m.table_rows(manifest, [test], {}, released) if row["kind"] == "function"}
    found = rows()
    assert found["verification.lanes"]["status"] == "release" and "runs tests" in found["verification.lanes"]["release_check"]
    assert found["verification.model"]["status"] == "none"
    assert "verification.lanes" not in m.owed_names(list(found.values()))
    assert m.owed_names(list(found.values())) == {"verification.model": "none"}
    # a verify test that states its answer is the stronger word, and one that only runs it is not
    lanes = ("function", "", "verification.lanes")
    assert rows([lanes + ("judged", "")])["verification.lanes"]["status"] == "judged"
    assert rows([lanes + ("executed", "")])["verification.lanes"]["status"] == "release"


def test_every_release_check_is_a_file_that_calls_its_command():
    import check_verify_coverage as c
    exempt, problems = c.read_exempt(c.EXEMPT)
    assert problems == [] and set(m.release_checks(exempt)) == set(m.RELEASE_CHECKS)
    assert not {n for n, (cls, _why) in exempt.items() if cls == "verification-tool"} - set(m.RELEASE_CHECKS)
    # cross_check compares nothing on the CPU library: its check runs on a GPU one, and the publish gate requires it there
    import verdict_table
    assert Path(m.RELEASE_CHECKS["verification.cross_check"]).stem in verdict_table.release_gate_checks(ROOT)
    for name, check in m.RELEASE_CHECKS.items():
        text = (ROOT / check).read_text()
        # (the two program commands are called by one loop over their first words)
        said = '"%s"' % name in text or (name.endswith("_program") and 'String("verification.") + whichs[w] + "_program"' in text)
        assert said, name


def test_an_estimator_tests_note_is_carried_when_it_states_an_answer():
    stated = {"lane": "t", "note": "worked by hand", "expect_attributes": [{"of": "labels_", "values": [0, 1]}]}
    assert gen._stated_note(stated) == "worked by hand"
    assert gen._stated_note({"note": "worked by hand"}) == ""  # (it states nothing)
    call = {"calls": [{"method": "get", "note": "1 + 1", "expect": [{"name": "n", "values": [2]}]}], "expect_source": "SciPy"}
    assert gen._stated_note(call) == "SciPy 1 + 1"
    # a rider's note is its own test's
    assert gen._stated_note(dict(stated, digests=[{"lane": "r", "note": "recorded"}])) == "worked by hand"
    # and it is what the reading credits the attributes by
    fitted = {"estimator": "KMeans", "fit_method": "fit", "expect_attributes": stated["expect_attributes"]}
    assert _status(dict(fitted, note=gen._stated_note(stated)))["KMeans.fit"] == "through"
    assert _status(fitted)["KMeans.fit"] != "through" and _status(dict(fitted, note="labels"))["KMeans.fit"] != "through"


def test_recorded_says_where_a_value_comes_from_and_nothing_else():
    origin = m._generator().expectation_origin
    for text in ("y = relu(x) and l = sum(y) are recorded; the gradient by hand", "by hand; its four outputs added",
                 "the recorded configuration, the leaves by hand", "a golden-section search, the optimum by hand"):
        assert origin(text) == "independent", text
    for text in ("the loss recorded from the CPU column, by hand", "by hand, the value is our output",
                 "a golden value, scikit-learn's call", "l = 3 by hand; the value is recorded from the core's run",
                 "by hand, l = sum(w) is recorded from this library",
                 # (audit w1035a) a value that is a recorded one, whatever sum stands beside it
                 "3 + 1 = 4 by hand; the value is the recorded reference", "by hand; the recorded rows of the first run",
                 "by hand; the reference is recorded on the CPU column", "by hand; the recorded sha"):
        assert origin(text) == "recorded", text
