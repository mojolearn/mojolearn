# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_method_words.py (lane w749, 2026-12-23): two words of a method-like parameter on one code fail
unless declared (an alias; a same-result group whose sentence stands in the doc; a body another parameter chooses); a
refused word and 'auto' never count; a parameter of type "ignored" fails unless its entry reads it; a served word no
test passes fails unless it is on the work list, and a row of the list whose word a test now passes fails."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_method_words as c  # noqa: E402


def _tree(tmp_path, functions, estimators=None, cases=None, lanes=None, same=(), owed=None):
    schema = tmp_path / "schema"
    (schema / "functions").mkdir(parents=True)
    (schema / "functions" / "optimize.json").write_text(json.dumps({"module": "optimize", "functions": functions}))
    (schema / "family.json").write_text(json.dumps({"family": "F", "estimators": estimators or []}))
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "function_conformance_x.json").write_text(json.dumps({"cases": cases or []}))
    (tests / "lanes.json").write_text(json.dumps({"lanes": lanes or []}))
    same_path = tmp_path / "same.tsv"
    same_path.write_text("# declared\n" + "".join("\t".join(row) + "\n" for row in same))
    owed_path = tmp_path / "owed.tsv"
    if owed is not None:
        owed_path.write_text("# owed\n" + "".join("\t".join(row) + "\n" for row in owed))
    return schema, [str(tests)], same_path, owed_path


def _check(tree, write_owed=False):
    schema, tests, same_path, owed_path = tree
    return c.check(str(schema), tests, str(same_path), str(owed_path), 1, write_owed)


def _linprog(spellings, doc="the solver", refused=None, default="highs"):
    p = {"name": "method", "type": "enum", "default": default, "spellings": spellings, "doc": doc}
    if refused:
        p["refused"] = refused
    return {"name": "linprog", "params": [p]}


def _case(word):
    return {"function": "optimize.linprog", "values": [{"key": "method", "kind": "str", "text": word}], "refusal": None}


def test_three_words_on_one_code_fail(tmp_path):
    tree = _tree(tmp_path, [_linprog({"highs": 0, "highs-ds": 0, "highs-ipm": 0})], cases=[_case("highs")], owed=[])
    code, _params, _groups, _served, _owed, problems = _check(tree)
    assert code == 1
    assert len(problems) == 1 and problems[0].startswith("SAME_BODY functions/optimize.json optimize.linprog method")
    assert "'highs', 'highs-ds', 'highs-ipm'" in problems[0]


def test_distinct_codes_and_refused_words_pass(tmp_path):
    f = _linprog({"highs": 0, "highs-ds": 1, "highs-ipm": 2}, refused={"interior-point": "NotImplementedError: no"})
    tree = _tree(tmp_path, [f], cases=[_case("highs-ds"), _case("highs-ipm")], owed=[])
    code, params, groups, served, _owed, problems = _check(tree)
    assert (code, problems) == (0, [])
    assert (params, groups, served) == (1, 0, 3)


def test_case_spellings_and_auto_are_one_word(tmp_path):
    f = _linprog({"auto": 0, "brute": 0, "L-BFGS-B": 1, "l-bfgs-b": 1}, default="auto")
    tree = _tree(tmp_path, [f], cases=[_case("auto"), _case("L-BFGS-B")], owed=[])
    assert _check(tree)[0] == 0


def test_alias_and_same_result_declarations(tmp_path):
    f = _linprog({"nm": 0, "nelder-mead": 0, "lloyd": 1, "elkan": 1}, doc="Both run the same exact Lloyd iterations.",
                 default="nm")
    same = [("functions/optimize.json", "method", "nelder-mead|nm", "alias", "one optimizer, two spellings"),
            ("functions/optimize.json", "method", "elkan|lloyd", "same-result", "both run the same exact Lloyd iterations")]
    tree = _tree(tmp_path, [f], cases=[_case("nm"), _case("lloyd")], same=same, owed=[])
    code, _params, groups, _served, _owed, problems = _check(tree)
    assert (code, problems, groups) == (0, [], 2)


def test_same_result_needs_its_sentence_in_the_doc(tmp_path):
    f = _linprog({"lloyd": 1, "elkan": 1}, doc="The algorithm.", default="lloyd")
    same = [("functions/optimize.json", "method", "elkan|lloyd", "same-result", "both run the same exact Lloyd iterations")]
    tree = _tree(tmp_path, [f], cases=[_case("lloyd")], same=same, owed=[])
    code, _params, _groups, _served, _owed, problems = _check(tree)
    assert code == 1 and problems[0].startswith("SAME_BODY_DOC ")


def test_a_refusing_union_form_is_not_served(tmp_path):
    p = {"name": "eigen_solver", "type": "union", "default": "auto", "doc": "the solver", "forms": [
        {"accept": "spelling", "spellings": {"auto": 1, "dense": 0}, "words": {"3": "code"}},
        {"accept": "spelling", "spellings": {"arpack": 0, "randomized": 0}, "text": "NotImplementedError: no"}]}
    e = {"name": "KernelPCA", "params": [p]}
    lanes = [{"lane": "x", "estimator": "KernelPCA", "construct": {"eigen_solver": "dense"}}]
    tree = _tree(tmp_path, [], estimators=[e], lanes=lanes, owed=[])
    code, _params, _groups, served, _owed, problems = _check(tree)
    assert (code, problems, served) == (0, [], 2)


def test_an_ignored_method_word_fails_unless_its_entry_reads_it(tmp_path):
    f = {"name": "simulate", "params": [{"name": "method", "type": "ignored", "default": "euler", "doc": "the scheme"}]}
    tree = _tree(tmp_path, [f], owed=[])
    code, _params, _groups, _served, _owed, problems = _check(tree)
    assert code == 1 and problems[0].startswith("WORD_UNREAD functions/optimize.json optimize.simulate method")
    same = [("functions/optimize.json", "method", "*", "read-by-entry", "the entry reads the scheme's word")]
    (tmp_path / "second").mkdir()
    assert _check(_tree(tmp_path / "second", [f], same=same, owed=[]))[0] == 0


def test_an_untested_word_fails_unless_owed_and_a_stale_row_fails(tmp_path):
    f = _linprog({"highs": 0, "highs-ds": 1, "highs-ipm": 2})
    tree = _tree(tmp_path, [f], cases=[_case("highs-ds")], owed=[])
    code, _params, _groups, _served, _owed, problems = _check(tree)
    assert code == 1 and problems == ["WORD_UNTESTED optimize.linprog method='highs-ipm': no verify test, conformance "
                                      "case or member case passes this word"]
    (tmp_path / "owed").mkdir()
    owed = [("optimize.linprog", "method", "highs-ipm")]
    assert _check(_tree(tmp_path / "owed", [f], cases=[_case("highs-ds")], owed=owed))[0] == 0
    (tmp_path / "stale").mkdir()
    tree = _tree(tmp_path / "stale", [f], cases=[_case("highs-ds"), _case("highs-ipm")], owed=owed)
    code, _params, _groups, _served, _owed, problems = _check(tree)
    assert code == 1 and problems[0].startswith("WORD_OWED_STALE optimize.linprog method='highs-ipm'")


def _neighbors(spellings):
    p = {"name": "algorithm", "type": "enum", "default": "brute", "spellings": spellings, "doc": "the search"}
    return {"name": "NearestNeighbors", "params": [p]}


def _member_case(calls, construct=()):
    return {"name": "c", "estimator": "NearestNeighbors",
            "construct": [{"param": k, "kind": "str", "value": w} for k, w in construct], "calls": calls}


def test_a_word_that_is_set_and_then_only_refused_is_not_executed(tmp_path):
    """Audit w749a: a refusal test of algorithm='kd_tree' is not the test that executes 'kd_tree'."""
    e = _neighbors({"brute": 0, "kd_tree": 1, "ball_tree": 2})
    refused = _member_case([
        {"set_params": [{"key": "algorithm", "kind": "str", "text": "kd_tree"}]},
        {"method": "fit", "arrays": [], "refusal": {"contains": "is not served"}},
        {"set_params": [{"key": "algorithm", "kind": "str", "text": "ball_tree"}]},
        {"method": "fit", "arrays": []},
        {"method": "kneighbors", "arrays": []}])
    owners, words = c.test_rows(_write(tmp_path, "member_cases_x.json", {"cases": [refused]}))
    assert owners == {"NearestNeighbors"}
    assert words == {("NearestNeighbors", "algorithm", "ball_tree")}
    tree = _tree(tmp_path, [], estimators=[e], owed=[])
    (Path(tree[1][0]) / "member_cases_x.json").write_text(json.dumps({"cases": [refused]}))
    code, _params, _groups, _served, _owed, problems = _check(tree)
    assert code == 1 and problems == ["WORD_UNTESTED NearestNeighbors algorithm='kd_tree': no verify test, "
                                      "conformance case or member case passes this word"]


def _write(tmp_path, name, doc):
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return path


def test_a_made_object_and_a_verify_test_execute_their_own_words(tmp_path):
    case = _member_case([
        {"method": "fit", "arrays": []},
        {"make": {"estimator": "NearestNeighbors", "construct": [{"param": "algorithm", "kind": "str",
                                                                   "value": "ball_tree"}]}, "as": "$other"},
        {"method": "fit", "on": "$other", "arrays": []}], construct=[("algorithm", "kd_tree")])
    _owners, words = c.test_rows(_write(tmp_path, "member_cases_x.json", {"cases": [case]}))
    assert words == {("NearestNeighbors", "algorithm", "kd_tree"), ("NearestNeighbors", "algorithm", "ball_tree")}
    lanes = {"lanes": [{"lane": "a", "estimator": "NearestNeighbors", "construct": {"algorithm": "kd_tree"}},
                       {"lane": "b", "estimator": "NearestNeighbors", "construct": {"algorithm": "ball_tree"},
                        "expect_refusal": "not valid"}]}
    owners, words = c.test_rows(_write(tmp_path, "lanes.json", lanes))
    assert owners == {"NearestNeighbors"} and words == {("NearestNeighbors", "algorithm", "kd_tree")}


def test_a_word_its_own_row_always_refuses_is_not_served(tmp_path):
    """Lane w768: PCA's power_iteration_normalizer 'LU' has a code and a refuse_when on itself alone; Ridge's 'lbfgs'
    is refused only without positive=True and stays served."""
    p = {"name": "solver", "type": "enum", "default": "auto", "doc": "the solver",
         "spellings": {"auto": 0, "QR": 1, "LU": 2, "lbfgs": 3},
         "refuse_when": [{"if": {"param": "@self", "in": ["LU"]}, "text": "NotImplementedError: no"},
                         {"if": {"all": [{"param": "@self", "in": ["lbfgs"]}, {"param": "positive", "truthy": False}]},
                          "text": "ValueError: only with positive=True"}]}
    assert c.served_spellings(p) == {"auto": 0, "QR": 1, "lbfgs": 3}


def test_a_function_rows_own_verify_case_executes_its_words(tmp_path):
    """Lane w768: "conformance": {"verify": ...} on a function's row is a core verify test."""
    f = _linprog({"highs": 0, "highs-ds": 1, "highs-ipm": 2})
    f["conformance"] = {"verify": {"values": [{"key": "method", "kind": "str", "text": "highs-ds"}]}}
    code, _params, _groups, _served, _owed, problems = _check(_tree(tmp_path, [f], owed=[]))
    assert code == 1 and len(problems) == 1
    assert problems[0].startswith("WORD_UNTESTED optimize.linprog method='highs-ipm'")


def _add_schema(tree, name, doc):
    (tree[0] / "functions" / name).write_text(json.dumps(doc))


def test_a_shared_parameter_is_scanned_in_every_function_that_names_it(tmp_path):
    center = {"type": "enum", "default": "median", "spellings": {"median": 0, "mean": 1, "trimmed": 2, "cut": 2}}
    doc = {"module": "stats", "shared": {"params": {"center": center}},
           "functions": [{"name": "levene", "params": ["center"]},
                         {"name": "fligner", "params": [{"like": "center", "default": "mean"}]}]}
    case = {"function": "stats.levene", "values": [{"key": "center", "kind": "str", "text": "mean"}], "refusal": None}
    tree = _tree(tmp_path, [], cases=[case], owed=[])
    _add_schema(tree, "stats_tests.json", doc)
    code, params, _groups, _served, _owed, problems = _check(tree)
    assert (code, params) == (1, 2)
    untested = {p.split(":")[0] for p in problems if p.startswith("WORD_UNTESTED")}
    assert untested == {"WORD_UNTESTED stats.levene center='trimmed'", "WORD_UNTESTED stats.levene center='cut'",
                        "WORD_UNTESTED stats.fligner center='median'", "WORD_UNTESTED stats.fligner center='mean'",
                        "WORD_UNTESTED stats.fligner center='trimmed'", "WORD_UNTESTED stats.fligner center='cut'"}
    assert sum(p.startswith("SAME_BODY functions/stats_tests.json") for p in problems) == 2


def test_a_templates_parameter_is_scanned_and_a_row_refuses_a_word_of_it(tmp_path):
    texts = {"MM": "ValueError: no moments", "mm": "ValueError: no moments"}
    row = {"code": 18, "shapes": [], "without_loc": "x", "without_scale": "x", "moments": "x", "estimate": "x"}
    tree = _tree(tmp_path, [], owed=[])
    _add_schema(tree, "stats_norm_fit.json", {
        "module": "stats.norm", "template": "stats_fit", "row": dict(row, name="norm", title="normal"),
        "functions": [{"name": "fit"}]})
    _add_schema(tree, "stats_cauchy_fit.json", {
        "module": "stats.cauchy", "template": "stats_fit", "row": dict(row, name="cauchy", title="Cauchy"),
        "functions": [{"name": "fit", "params": {"method": {"refused": texts}}}]})
    problems = _check(tree)[5]
    words = [p for p in problems if p.startswith("WORD_UNTESTED")]
    assert any("stats.norm.fit method='MM'" in p for p in words)
    assert not any("stats.cauchy.fit method='MM'" in p or "stats.cauchy.fit method='mm'" in p for p in words)
    assert any("stats.cauchy.fit method='MLE'" in p for p in words)


def test_a_row_of_a_conformance_files_calls_executes_its_words(tmp_path):
    """Lane w777: "calls": [[function, why, arrays, values, answers, tolerance], ..] are cases; a refused row (a text in
    place of the answers) executes nothing, and the file's own cases are read beside them."""
    rows = [["optimize.linprog", "by hand", {"c": [1, 2]}, {"method": "highs-ds", "k": 2}, {"fun": 1.0}, 1e-9],
            ["optimize.linprog", "refused", {"c": [1, 2]}, {"method": "highs-ipm"}, "ValueError: no"]]
    path = _write(tmp_path, "function_conformance_x.json", {"source": "s", "calls": rows, "cases": [_case("simplex")]})
    owners, words = c.test_rows(path)
    assert owners == {"optimize.linprog"}
    assert words == {("optimize.linprog", "method", "highs-ds"), ("optimize.linprog", "method", "simplex")}


def test_a_verify_tests_peer_executes_its_words(tmp_path):
    """Lane w777: a loopback test's peer runs its method beside the test's calls; a refused test's does not."""
    lane = {"lane": "a", "estimator": "Coordinator", "construct": {"port": 0}, "calls": [{"method": "run"}],
            "peer": {"estimator": "Worker", "method": "run", "construct": {"hash_scheme": "sliced", "shards": [0]}}}
    owners, words = c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]}))
    assert owners == {"Coordinator", "Worker"} and words == {("Worker", "hash_scheme", "sliced")}
    refused = {"lanes": [dict(lane, expect_refusal="no")]}
    assert c.test_rows(_write(tmp_path, "lanes.json", refused)) == (set(), set())
    # lane w782: beside calls that are all refused the peer ran nothing either
    alone = {"lanes": [dict(lane, calls=[{"method": "run", "refusal": {"contains": "no"}}])]}
    assert c.test_rows(_write(tmp_path, "lanes.json", alone)) == (set(), set())
    own = {"lanes": [dict(lane, calls=[{"method": "run", "on": "$self"}])]}
    assert c.test_rows(_write(tmp_path, "lanes.json", own))[1] == {("Worker", "hash_scheme", "sliced")}


def test_a_part_handed_to_the_construction_executes_its_words(tmp_path):
    """Audit w1054a: GEE's cov_struct, a Nested made beside it: its words run with the fit; a part no ref names, and the
    parts of a refused test, run nothing."""
    parts = [{"estimator": "Nested", "construct": {"cov_nearest_method": "nearest"}},
             {"estimator": "Nested", "construct": {"cov_nearest_method": "clipped"}}]
    lane = {"lane": "identity.x", "estimator": "GEE", "make": parts, "refs": {"cov_struct": 0}}
    assert c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]})) == (
        {"GEE", "Nested"}, {("Nested", "cov_nearest_method", "nearest")})
    refused = dict(lane, expect_refusal="no")
    assert c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [refused]})) == (set(), set())


def test_words_whose_body_another_parameter_chooses_are_each_passed(tmp_path):
    """Lane w782: a "chosen-elsewhere" group shares a code and not a body, so a run of 'lbfgs' (or of the default
    'auto') is no run of 'cholesky'; an alias group's still is."""
    p = {"name": "solver", "type": "enum", "default": "auto", "doc": "the solver",
         "spellings": {"auto": 0, "cholesky": 0, "lbfgs": 0}}
    e = {"name": "RidgeClassifier", "params": [p]}
    lanes = [{"lane": "x", "estimator": "RidgeClassifier", "construct": {"solver": "lbfgs"}},
             {"lane": "y", "estimator": "RidgeClassifier"}]
    row = ("family.json", "solver", "cholesky|lbfgs")
    same = [row + ("chosen-elsewhere", "`positive` chooses the body")]
    problems = _check(_tree(tmp_path / "a", [], estimators=[e], lanes=lanes, same=same, owed=[]))[5]
    assert problems == ["WORD_UNTESTED RidgeClassifier solver='cholesky': no verify test, conformance case or member case "
                        "passes this word"]
    lanes.append({"lane": "z", "estimator": "RidgeClassifier", "construct": {"solver": "cholesky"}})
    assert _check(_tree(tmp_path / "b", [], estimators=[e], lanes=lanes, same=same, owed=[]))[5] == []
    alias = [row + ("alias", "two names")]
    assert _check(_tree(tmp_path / "c", [], estimators=[e], lanes=lanes[:1], same=alias, owed=[]))[5] == []


def test_words_that_differ_by_case_alone_and_run_other_codes_are_two_words(tmp_path):
    """Lane w782: 'MD' passed is no run of 'md' when the schema gives them two codes."""
    f = _linprog({"MD": 0, "md": 1}, default="other")
    problems = _check(_tree(tmp_path, [f], cases=[_case("MD")], owed=[]))[5]
    assert problems == ["WORD_UNTESTED optimize.linprog method='md': no verify test, conformance case or member case "
                        "passes this word"]


def test_an_untested_word_of_a_shared_parameter_is_reported(tmp_path):
    """Lane w782: two functions name one shared parameter; a word passed to one is reported for the other, and on one
    code with a passed word it is not."""
    how = {"type": "enum", "default": "a", "spellings": {"a": 0, "b": 1, "c": 2}}
    doc = {"module": "stats", "shared": {"params": {"how": how}},
           "functions": [{"name": "one", "params": ["how"]}, {"name": "two", "params": ["how"]}]}
    calls = [["stats.one", "b", {}, {"how": "b"}, {"y": 1.0}, 0], ["stats.one", "c", {}, {"how": "c"}, {"y": 1.0}, 0],
             ["stats.two", "a", {}, {}, {"y": 1.0}, 0], ["stats.two", "b", {}, {"how": "b"}, {"y": 1.0}, 0],
             ["stats.two", "c refused", {}, {"how": "c"}, "ValueError: no"]]
    tree = _tree(tmp_path, [], owed=[])
    _add_schema(tree, "stats_x.json", doc)
    (Path(tree[1][0]) / "function_conformance_rows.json").write_text(json.dumps({"calls": calls}))
    assert _check(tree)[5] == ["WORD_UNTESTED stats.two how='c': no verify test, conformance case or member case passes "
                               "this word"]


def test_a_function_called_inside_an_estimator_case_executes_its_words(tmp_path):
    """Lane w768: the Session verify tests hand a captured program to a public function; its words ran."""
    call = {"function": "optimize.linprog", "values": [{"key": "fun", "ref": "$uo"},
                                                       {"key": "method", "kind": "str", "text": "highs-ds"}]}
    refused = {"function": "optimize.linprog", "refusal": "ValueError: no",
               "values": [{"key": "method", "kind": "str", "text": "highs-ipm"}]}
    lane = {"lane": "a", "estimator": "Session", "construct": {"record": False}, "calls": [
        {"method": "capture", "as": "$p"},
        {"make": "UserObjective", "values": [{"key": "engine", "kind": "str", "text": "tape"}], "as": "$uo"},
        {"make": "SGD", "values": [{"key": "decay_mode", "kind": "str", "text": "coupled"}], "as": "$unused"},
        {"make": "Model.load", "values": [{"key": "schedule", "kind": "str", "text": "offload"}], "as": "$m"},
        call, refused]}
    owners, words = c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]}))
    assert owners == {"Session", "UserObjective", "Model.load", "optimize.linprog"}
    assert words == {("optimize.linprog", "method", "highs-ds"), ("UserObjective", "engine", "tape"),
                     ("Model.load", "schedule", "offload")}


def test_a_function_that_a_session_runs_as_a_node_executes_its_words(tmp_path):
    """Lane w1221: Session.function's "arguments" are the call's named arguments as JSON; a refused node, an
    estimator's node and a node of an object that is no Session of the case execute nothing."""
    def node(path, arguments, **more):
        return dict({"method": "function", "values": [
            {"key": "function", "kind": "str", "text": path},
            {"key": "arguments", "kind": "str", "text": json.dumps(arguments)}, {"key": "inputs", "ref": "$y"}]}, **more)

    lane = {"lane": "a", "estimator": "Session", "construct": {"record": False}, "calls": [
        node("sde.sdeint", {"method": "heun", "f": {"@make": "UserObjective", "engine": "tape"}, "dt": 1.0}),
        node("sde.sdeint", {"method": "euler"}, refusal="ValueError: no"),
        node("sde.sdeint", {"method": "srk"}, on="$array"),
        node("Ridge", {"@new": {"solver": "svd"}}), node("Ridge.fit", {"@state": {"@input": 0}, "solver": "lsqr"})]}
    assert c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]})) == (
        {"Session", "sde.sdeint"}, {("sde.sdeint", "method", "heun")})
    refused = dict(lane, expect_refusal="no")
    assert c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [refused]})) == (set(), set())


def test_an_enum_under_any_name_is_scanned_unless_its_name_is_denied(tmp_path):
    """Audit w749a: the scan is by type. `engine` is no listed method name, yet two of its words on one code fail;
    `metric` is on the deny-list, so its alias spellings pass."""
    f = {"name": "search", "params": [
        {"name": "engine", "type": "enum", "default": "exact", "spellings": {"exact": 0, "tree": 0}, "doc": "how"},
        {"name": "metric", "type": "enum", "default": "l2", "spellings": {"l2": 0, "euclidean": 0}, "doc": "which"}]}
    cases = [{"function": "optimize.search", "values": [{"key": "engine", "kind": "str", "text": "exact"}]}]
    tree = _tree(tmp_path, [f], cases=cases, owed=[])
    deny = tmp_path / "deny.tsv"
    deny.write_text("# not algorithm words\nmetric\tthe distance that is computed\n")
    schema, tests, same_path, owed_path = tree
    code, params, _groups, _served, _owed, problems = c.check(str(schema), tests, str(same_path), str(owed_path), 1,
                                                              False, str(deny))
    assert code == 1 and params == 1
    assert len(problems) == 1 and problems[0].startswith("SAME_BODY functions/optimize.json optimize.search engine")
    # without the deny-list the metric's aliases are scanned too
    code, params, _groups, _served, _owed, problems = _check(tree)
    assert params == 2 and len(problems) == 2


def test_a_mention_is_not_a_run(tmp_path):
    """Lane w768a: an optimizer a Session only keeps, a call on a name the case never made, a loaded model, and a word
    inside one argument's own value execute nothing."""
    keep = {"method": "configure", "on": "$s", "values": [{"ref": "$opt"}]}
    opt = {"make": "SGD", "values": [{"key": "decay_mode", "kind": "str", "text": "coupled"}], "as": "$opt"}
    s = {"make": "Session", "values": [], "as": "$s"}
    lane = {"lane": "a", "estimator": "Trainer", "construct": {"schedule": "offload"}, "calls": [s, opt, keep]}
    assert c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]})) == (set(), set())
    lane["calls"] = [s, opt, keep, {"method": "step", "on": "$s"}]
    owners, words = c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]}))
    assert owners == {"Session", "SGD"} and words == {("SGD", "decay_mode", "coupled")}
    lane["calls"] = [{"method": "mul", "on": "$array"}, {"set_params": [{"key": "schedule", "text": "x"}], "on": "$array"},
                     {"load": "$file", "as": "$l"}, {"method": "predict", "on": "$l"},
                     {"clone": True, "as": "$c"}]
    assert c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]})) == ({"Trainer"}, set())
    lane["calls"].append({"method": "fit", "on": "$c"})
    assert c.test_rows(_write(tmp_path, "lanes.json", {"lanes": [lane]}))[1] == {("Trainer", "schedule", "offload")}
    loose = {"name": "c", "calls": [
        {"make": {"estimator": "Trainer", "construct": [{"param": "schedule", "kind": "str", "value": "pool"}]}, "as": "$t"},
        {"method": "fit", "on": "$t", "refusal": {"contains": "no"}}]}
    assert c.test_rows(_write(tmp_path, "member_cases_y.json", {"cases": [loose]})) == (set(), set())
    loose["calls"].append({"method": "fit", "on": "$t"})
    assert c.test_rows(_write(tmp_path, "member_cases_y.json", {"cases": [loose]}))[1] == {("Trainer", "schedule", "pool")}
    own = {"name": "c", "estimator": "Trainer", "construct": {"schedule": "pool"}, "calls": [{"method": "fit", "on": "$self"}]}
    assert c.test_rows(_write(tmp_path, "member_cases_y.json", {"cases": [own]}))[1] == {("Trainer", "schedule", "pool")}
    nested = {"function": "optimize.linprog", "refusal": None, "values": [
        {"key": "options", "kind": "dict", "items": [{"key": "method", "kind": "str", "text": "highs-ds"}]}]}
    assert c.test_rows(_write(tmp_path, "cases.json", {"cases": [nested]})) == ({"optimize.linprog"}, set())


def test_words_of_their_own_codes_on_one_body_are_declared_too(tmp_path):
    """Lane w768a: eigh's drivers keep a code each for SciPy's checks and share one body: the declaration's sentence must
    stand in the doc, and the row is not reported as stale."""
    same = [("functions/optimize.json", "method", "ev|evd", "same-result", "every driver word gives the same answer")]
    tests = [_case("ev"), _case("evd")]
    good = _linprog({"ev": 1, "evd": 2}, doc="Every driver word gives the same answer here.", default="ev")
    code, _params, groups, _served, _owed, problems = _check(_tree(tmp_path / "a", [good], cases=tests, same=same, owed=[]))
    assert (code, groups, problems) == (0, 1, [])
    bad = _linprog({"ev": 1, "evd": 2}, doc="The driver.", default="ev")
    code, _params, _groups, _served, _owed, problems = _check(_tree(tmp_path / "b", [bad], cases=tests, same=same, owed=[]))
    assert code == 1 and problems[0].startswith("SAME_BODY_DOC ")


def test_a_refused_case_executes_nothing_and_the_list_is_written_once(tmp_path):
    f = _linprog({"highs": 0, "highs-ds": 1})
    refused = dict(_case("highs-ds"), refusal="ValueError: no")
    tree = _tree(tmp_path, [f], cases=[_case("highs"), refused])
    assert _check(tree)[0] == 2  # no work list yet
    assert _check(tree, write_owed=True)[0] == 0
    assert c.read_owed(tree[3]) == {("optimize.linprog", "method", "highs-ds")}
    assert _check(tree)[0] == 0
