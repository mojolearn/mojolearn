# SPDX-License-Identifier: Apache-2.0
"""Lane w1035: THE RELATIONS a verify test states of an answer that has no single hand value (tools/ops/verify_relations.py):
what the reading admits and what it refuses, above all a form that any answer would pass; the statements both kinds of test
get (tools/ops/gen_verify_table.py), the estimator test's oracle (tools/ops/gen_member_schema.py), the names it is checked
by (tools/ops/check_verify_test_words.py) and which words count as a stated answer (tools/ops/verify_method_coverage.py).
How the runner holds each word: checks/native_tests/verify_commands_check.mojo. No build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_relations.py
"""
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(OPS))
import check_verify_test_words as CW  # noqa: E402
import gen_member_schema as gen  # noqa: E402
import gen_verify_table as T  # noqa: E402
import verify_method_coverage as MC  # noqa: E402
import verify_relations as VR  # noqa: E402

ONE_OF_EACH = [
    {"name": "0.1", "relation": "disjoint", "with": ["0.0"]}, {"name": "0.1", "relation": "size-is", "values": [2]},
    {"name": "0.1", "relation": "count-in", "values": [1, 0, 2]}, {"name": "a", "relation": "sorted"},
    {"name": "0.1", "relation": "union-is", "with": ["0.0"], "values": [0, 1, 2]},
    {"name": "a", "relation": "permutation-of", "values": [3, 1, 1]},
    {"name": "0.1", "relation": "whole-groups", "values": [5, 5, 6]},
    {"name": "a", "relation": "within", "of": "kendall", "values": [0.2, 0.8], "excludes": [0]},
    {"name": "a", "relation": "gram", "values": [1, 0, 0, 1], "cols": 8, "atol": 1e-3},
    {"name": "a", "relation": "partition", "values": [0, 1, 0]},
    {"name": "a", "relation": "column-signs", "values": [1, -1], "cols": 1, "atol": 0}]


def _changed(x, **more):
    return {key: value for key, value in dict(x, **more).items() if value is not None}


UNION, GROUPS, WITHIN, GRAM = ONE_OF_EACH[4], ONE_OF_EACH[6], ONE_OF_EACH[7], ONE_OF_EACH[8]


def test_every_word_is_read_and_stated_once():
    assert [x["relation"] for x in ONE_OF_EACH] == list(VR.RELATIONS)
    for x in ONE_OF_EACH:
        held = VR.read_relation(x)
        assert held is not None, x
        lines = T.expectation_lines([dict(x, note="by hand")], "t")
        assert T._entry_count(lines) == 1 and "    lane.expect_forms.append(%d)" % T.EXPECT_RELATION in lines
        assert '    lane.expect_names.append(String("%s"))' % x["name"] in lines
        # an estimator test's oracle is the same entry
        oracles = gen.lane_expect_oracles([x])
        assert oracles == [held] and T.stated_oracle_lines(oracles[0]) == lines
    assert VR.relation_text(VR.read_relation(UNION)) == "union-is|0.0"
    assert VR.relation_text(VR.read_relation(WITHIN)) == "within|kendall"
    assert VR.relation_text(VR.read_relation(GRAM)) == "gram|8"
    assert VR.relation_text(VR.read_relation(ONE_OF_EACH[10])) == "column-signs|1"
    for of in VR.STATISTICS:  # (the runner knows each)
        assert VR.read_relation(_changed(WITHIN, of=of)) is not None


@pytest.mark.parametrize("x", [
    _changed(UNION, relation="nearly"), _changed(UNION, values=None), _changed(UNION, values=[]),
    _changed(UNION, **{"with": None}), _changed(UNION, **{"with": []}), _changed(UNION, **{"with": ["0.1"]}),
    _changed(UNION, **{"with": ["0.0", "0.0"]}), _changed(UNION, **{"with": ["a|b"]}), _changed(UNION, values=["nan"]),
    _changed(UNION, atol=1), _changed(UNION, name=None), _changed(GRAM, name=""), _changed(GRAM, atol=-1),
    _changed(GRAM, values=[1, 0, 0]), _changed(GRAM, shape=[2, 2]),
    # what every answer, or an empty or a constant one, would meet
    _changed(GRAM, atol=1), _changed(GRAM, values=[0, 0, 0, 0]), _changed(GROUPS, values=[5, 5, 5]),
    _changed(GROUPS, values=[4, 5, 6]), _changed(ONE_OF_EACH[9], values=[1, 1, 1]), _changed(ONE_OF_EACH[10], atol=2),
    # (the rows' own numbers as a clustering, one column of two of zeros, a width not said)
    _changed(ONE_OF_EACH[9], values=[0, 1, 2]), _changed(ONE_OF_EACH[10], values=[1, 0, -1, 0], cols=2),
    _changed(ONE_OF_EACH[10], cols=3), _changed(GRAM, cols=None), _changed(GRAM, cols=0), _changed(GRAM, cols=2.0),
    _changed(ONE_OF_EACH[10], cols=None), _changed(UNION, cols=1),
    _changed(ONE_OF_EACH[1], values=[0]), _changed(ONE_OF_EACH[1], values=[1.5]), _changed(ONE_OF_EACH[2], values=[1]),
    # bounds that hold what a wrong answer gives, or do not say what that is
    _changed(WITHIN, excludes=None), _changed(WITHIN, excludes=[]), _changed(WITHIN, excludes=[0, 0.5]),
    _changed(WITHIN, values=[0.8, 0.2]), _changed(WITHIN, of="median"), _changed(WITHIN, of=None)])
def test_a_malformed_relation_and_one_any_answer_meets_are_refused(x):
    assert VR.read_relation(x) is None and gen.lane_expect_oracles([x]) is None
    with pytest.raises(T.TableError):
        T.expectation_lines([dict({"name": "a"}, **x)] if x.get("name") else [dict(x, name="a", junk=1)], "t")


def test_an_output_with_no_name_and_one_of_a_column():
    bare = _changed(GRAM, name=None)
    held = gen.lane_expect_oracles(bare)
    assert held is not None and "name" not in held[0]
    assert '    lane.expect_names.append(String(""))' in T.stated_oracle_lines(held[0])
    of_gpu = gen.lane_expect_oracles([dict(GRAM, column="gpu")])
    assert "    lane.expect_forms.append(%d)" % (T.EXPECT_RELATION | T.EXPECT_ON_GPU) in T.stated_oracle_lines(of_gpu[0])
    assert gen.lane_expect_oracles([dict(bare, column="gpu")]) is None  # (as any oracle of a column: it is named)
    # a call's own statements name their outputs
    session = {"name": "S", "params": [], "methods": [{"name": "m", "op": "PREDICT", "outputs": [{"name": "a", "kind": "data"}]}]}
    for stated, refused in ((GRAM, False), (bare, True)):
        del gen._PROBLEMS[:]
        gen._verify_calls(session, [{"method": "m", "digest": True, "expect": [stated]}], 0, "t", by_class={"S": session})
        assert bool(gen._PROBLEMS) is refused
        del gen._PROBLEMS[:]


def test_the_numbers_of_the_two_sides_are_the_same():
    types = (OPS.parents[1] / "src" / "core" / "verify_types.mojo").read_text()
    assert "comptime VERIFY_EXPECT_RELATION = %d\n" % T.EXPECT_RELATION in types
    runner = (OPS.parents[1] / "src" / "core" / "verify_run.mojo").read_text()
    body = runner.split("\ndef _relation_check(", 1)[1].split("\ndef ", 1)[0]
    assert all('word == "%s"' % word in body for word in VR.RELATIONS)
    statistic = runner.split("\ndef _relation_statistic(", 1)[1].split("\ndef ", 1)[0]
    assert all('word == "%s"' % word in statistic or 'word != "%s"' % word in statistic for word in VR.STATISTICS)


def test_the_other_outputs_a_relation_names_are_the_calls():
    split = {"name": "Splitter", "params": [], "attributes": [], "methods": [
        {"name": "split", "outputs": [{"name": "train", "kind": "data"}, {"name": "test", "kind": "data"}]},
        {"name": "embed", "outputs": [{"name": "rows", "kind": "data"}]}]}
    reader = CW.Reader(CW.tables({"functions": [], "estimators": [split]}))

    def checks(expect, **more):
        test = dict({"lane": "t", "estimator": "Splitter", "calls": [{"method": "split", "digest": True}], "expect": expect},
                    **more)
        return sorted({check for check, _why in CW.test_problems(test, reader)})
    assert checks([UNION]) == [] and checks([_changed(UNION, **{"with": ["rest"]})]) == ["output"]
    # its numbers are stated numbers: they need their derivation
    assert CW.states_numbers({"expect": [UNION]}) and not CW.derived({"expect": [UNION]})
    # two relations of one call without a name are no two lists of leading values: of a call of one output, for one of two
    # must name the output it is of
    signs = {"relation": "column-signs", "values": [1, 2], "cols": 1, "atol": 0}
    calls = [{"method": "embed", "digest": True}, {"method": "embed", "digest": True}]
    assert checks([_changed(GRAM, name=None), signs], calls=calls) == []
    assert checks([_changed(GRAM, name=None), signs]) == ["output"]
    assert checks([{"values": [1]}, {"values": [2]}], calls=calls) == ["judged"]


def test_only_a_relation_a_wrong_answer_breaks_counts_as_judged():
    manifest = {"estimators": [{"name": "Splitter", "family": "SPLIT", "methods": [
        {"name": "split", "output": {"form": "result"}, "outputs": [{"name": "train", "kind": "data"}]}]}], "functions": []}

    def status(expect, note="by hand"):
        src = {"estimator": "Splitter", "fit_method": "", "note": note, "calls": [{"method": "split", "digest": True}],
               "expect": [VR.read_relation(x) for x in expect]}
        lines = [line for x in src["expect"] for line in T.stated_oracle_lines(x)]
        lane = {"name": "t", "kind": 0, "src": src, "lines": lines, "estimator": "Splitter"}
        rows = MC.table_rows(manifest, [MC.lane_words(MC.Classes(manifest), lane)], {})
        return next(row["status"] for row in rows if row["name"] == "Splitter.split")
    for x in ONE_OF_EACH:
        assert status([x]) == ("judged" if x["relation"] in VR.JUDGES else "digest"), x
    assert status([UNION], note="a union") == "digest"  # (nothing says where its values come from)
    assert {"disjoint", "size-is", "sorted", "count-in"} == set(VR.RELATIONS) - set(VR.JUDGES)
