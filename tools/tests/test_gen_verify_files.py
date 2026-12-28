# SPDX-License-Identifier: Apache-2.0
"""Lane w1035: WHAT A VERIFY TEST STATES OF A FILE IT WROTE AND OF A DIGEST (tools/ops/verify_files.py): a scratch file's
text, an output that is a file's SHA-256, and the SHA-256 of bytes the test writes out. What is admitted and what is
refused, the statements both kinds of test get, the words check's own question (did a call of the test write that file) and
what each judges. How the runner holds them: checks/native_tests/verify_commands_check.mojo. No build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_files.py
"""
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "tools" / "ops"
sys.path.insert(0, str(OPS))
import check_verify_test_words as CW  # noqa: E402
import gen_member_schema as gen  # noqa: E402
import gen_verify_table as T  # noqa: E402
import verify_files as VF  # noqa: E402
import verify_method_coverage as MC  # noqa: E402

PATH = "{verify_dir}/a.svm"
TEXT, PART = {"name": PATH, "text": "1 0:1\n"}, {"name": PATH, "contains": "0:1"}
OF_FILE = {"name": "sha256", "sha256_of_file": "{verify_dir}/d/a.bin"}
#: FIPS 180-4's first worked example: SHA-256("abc")
ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
FRAMED = {"name": "value", "sha256_of": [{"text": "abc"}]}


def _form(lines):
    return [int(line.rsplit("(", 1)[1].rstrip(")")) for line in lines if "expect_forms" in line]


def test_the_three_statements_are_entries_of_both_kinds_of_test():
    for x, form, text in ((TEXT, T.EXPECT_FILE | T.EXPECT_TEXT, "1 0:1\\n"), (PART, T.EXPECT_FILE | T.EXPECT_CONTAINS, "0:1"),
                          (OF_FILE, T.EXPECT_FILE_SHA256, "{verify_dir}/d/a.bin"), (FRAMED, T.EXPECT_TEXT, ABC)):
        lines = T.expectation_lines([dict(x, note="by hand")], "t")
        assert _form(lines) == [form] and '    lane.expect_texts.append(String("%s"))' % text in lines, x
        assert T.stated_oracle_lines(gen.lane_expect_oracles([x])[0]) == lines
        assert _form(T.stated_oracle_lines(gen.lane_expect_oracles([dict(x, column="cpu")])[0])) == [form | T.EXPECT_ON_CPU]


def test_the_stated_bytes_are_hashed_by_their_parts():
    assert VF.read_file_or_digest(FRAMED) == {"name": "value", "text": ABC}
    assert VF.read_file_or_digest(dict(FRAMED, json=True))["text"] == '"%s"' % ABC
    # the same three bytes in two parts, and as hex
    assert VF.read_file_or_digest(dict(FRAMED, sha256_of=[{"text": "a"}, {"hex": "6263"}]))["text"] == ABC
    assert VF.framed([{"u64": 258}, {"f32": [1.0]}]) == bytes([2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x3f])
    assert VF.framed([{"sha256": [{"text": "abc"}]}]) == bytes.fromhex(ABC)


@pytest.mark.parametrize("x", [
    {"name": PATH, "values": [1.0]}, {"name": PATH, "shape": [1]}, {"name": PATH}, {"name": PATH, "contains": ""},
    {"name": PATH, "text": "a", "contains": "a"}, {"name": "{verify_dir}/../a", "text": "a"},
    {"name": "{verify_dir}/", "text": "a"}, {"name": PATH, "sha256_of_file": PATH},
    dict(OF_FILE, sha256_of_file="/tmp/a.bin"), dict(OF_FILE, text="a"), {"sha256_of_file": PATH},
    dict(FRAMED, sha256_of=[]), dict(FRAMED, sha256_of=ABC), dict(FRAMED, sha256_of=[{"hex": "abc"}]),
    dict(FRAMED, sha256_of=[{"u64": -1}]), dict(FRAMED, sha256_of=[{"text": "a", "hex": "61"}]),
    dict(FRAMED, sha256_of=[{"sha256": []}]), dict(FRAMED, json=False)])
def test_a_malformed_statement_is_refused(x):
    assert VF.read_file_or_digest(x) is None and gen.lane_expect_oracles([x]) is None
    if "name" in x:  # (a function test's list is asked for its names before: gen_member_schema.py `check_verify_lanes`)
        with pytest.raises(T.TableError):
            T.expectation_lines([x], "t")


def test_the_numbers_of_the_two_sides_are_the_same():
    types = (OPS.parents[1] / "src" / "core" / "verify_types.mojo").read_text()
    assert "comptime VERIFY_EXPECT_FILE_SHA256 = %d\n" % T.EXPECT_FILE_SHA256 in types
    assert "comptime VERIFY_EXPECT_FILE = %d\n" % T.EXPECT_FILE in types


WRITER = {"path": "datasets.dump_svmlight_file", "module": "datasets", "arrays": [], "params": [{"name": "f"}], "outputs": [],
          "signature": [{"name": "f"}]}
READER = {"path": "load", "module": "", "arrays": [], "params": [{"name": "f"}], "signature": [{"name": "f"}],
          "outputs": [{"name": "y", "kind": "data"}]}
HOLDER = {"name": "Holder", "family": "H", "params": [], "attributes": [], "methods": [
    {"name": "export", "params": [{"name": "path"}], "output": {"form": "result"},
     "outputs": [{"name": "sha256", "kind": "data", "dtype": "U8", "text": "utf8"}]}]}
MANIFEST = {"functions": [WRITER, READER], "estimators": [HOLDER]}


def _value(key, path):
    return {"key": key, "kind": "str", "text": path}


def test_a_file_is_one_a_call_of_the_test_names():
    reader = CW.Reader(CW.tables(MANIFEST))

    def checks(expect, path=PATH, **more):
        test = dict({"function": "datasets.dump_svmlight_file", "values": [_value("f", path)], "expect": [expect]}, **more)
        return sorted({check for check, _why in CW.test_problems(test, reader)})
    assert checks(TEXT) == [] and checks(TEXT, "{verify_dir}/b.svm") == ["output"]
    # a file the test itself was given is none a call wrote
    given = {"files": [{"name": "a.svm", "text": "1 0:1\n"}]}
    assert checks(TEXT, "{verify_dir}/b.svm", **given) == ["output"]
    calls = [{"method": "export", "values": [_value("path", "{verify_dir}/d")], "digest": True}]
    test = {"estimator": "Holder", "calls": calls, "expect": [OF_FILE]}  # (a directory given: the file in it)
    assert CW.test_problems(test, reader) == []
    assert [c for c, _w in CW.test_problems(dict(test, expect=[dict(OF_FILE, name="digest")]), reader)] == ["output"]


def test_a_files_text_judges_its_writer_and_no_answer():
    def status(calls, **more):
        src = dict({"estimator": "Holder", "fit_method": "", "note": "by hand", "calls": calls}, **more)
        lines = [line for x in src.get("expect") or [] for line in T.stated_oracle_lines(x)]
        lines += T.own_call_lines(calls, lines)
        lane = {"name": "t", "kind": 0, "src": src, "lines": lines, "estimator": "Holder"}
        rows = MC.table_rows(MANIFEST, [MC.lane_words(MC.Classes(MANIFEST), lane)], {})
        return {row["name"]: row["status"] for row in rows}
    write = {"function": "datasets.dump_svmlight_file", "values": [_value("f", PATH)], "expect": [TEXT]}
    read = {"function": "load", "values": [_value("f", "{verify_dir}/other")], "digest": True}
    found = status([write, read])
    assert found["datasets.dump_svmlight_file"] == "through" and found["load"] == "digest"
    assert status([write, read], note="a file")["datasets.dump_svmlight_file"] == "executed"
    assert status([dict(write, expect=[dict(TEXT, name="{verify_dir}/b.svm")]), read])[
        "datasets.dump_svmlight_file"] == "executed"
    # the file's text stated in the test's own list says nothing of the digested call's answer
    assert status([dict(write, expect=[]), read], expect=[TEXT])["load"] == "digest"
    # an answer that is the file's SHA-256 is a stated answer
    export = {"method": "export", "values": [_value("path", "{verify_dir}/d/a.bin")], "digest": True}
    assert status([export], expect=[OF_FILE])["Holder.export"] == "judged"
    assert status([export], expect=[])["Holder.export"] == "digest"


def test_a_published_example_is_an_outside_source():
    assert T.expectation_origin("FIPS 180-2 appendix B.2: SHA-256 of 56 bytes = 248d6a61...") == "independent"
    assert CW.DERIVED.search("FIPS 180-4's first worked message") and not CW.DERIVED.search("the bytes as they are")
