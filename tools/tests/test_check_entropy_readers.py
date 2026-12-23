# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_entropy_readers.py finds a new reader of entropy, of a clock and of the splitters' group, reads no
comment or docstring, and fails a listed file that no longer reads what it is listed for."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import check_entropy_readers as E  # noqa: E402


def _read(tmp_path, monkeypatch, body):
    monkeypatch.setattr(E, "ROOT", tmp_path)
    (tmp_path / "src" / "a").mkdir(parents=True)
    path = tmp_path / "src" / "a" / "b.mojo"
    path.write_text(body)
    return E.read(path)


@pytest.mark.parametrize("line, rule", [
    ('var s = external_call["getentropy", Int32](p, 8)', "entropy"),
    ("from std.random import random_ui64", "entropy"),
    ('var raw = os_entropy_bytes(8, "refused")', "entropy"),
    ('with open("/dev/urandom", "r") as f:', "entropy"),
    ("from std.time import perf_counter_ns", "clock"),
    ("var t = perf_counter_ns()", "clock"),
    ('_ = external_call["clock_gettime", c_int](c_int(0), p)', "clock"),
    ("seed = seed_of_none(SEED_NONE_SPLITTER, who)", "splitter"),
])
def test_an_unlisted_reader_fails(tmp_path, monkeypatch, line, rule):
    name, found = _read(tmp_path, monkeypatch, "def f() raises:\n    " + line + "\n")
    assert (name, found) == ("a/b.mojo", [(rule, 2)])
    assert "src/a/b.mojo:2 " + rule in list(E.problems([(name, found)]))


def test_comments_docstrings_and_fixed_groups_pass(tmp_path, monkeypatch):
    body = ('"""reads os.urandom(8), perf_counter_ns and SEED_NONE_SPLITTER"""\n'
            "def f() raises:\n    # perf_counter_ns() once stood here\n"
            '    var init = String("random")\n    seed = seed_of_none(SEED_NONE_SAMPLER, "f")\n'
            "    make_monotonic(ctx, labels)\n")
    assert _read(tmp_path, monkeypatch, body) == ("a/b.mojo", [])


def test_a_listed_file_that_reads_nothing_is_stale(monkeypatch):
    monkeypatch.setattr(E, "RULES", {"clock": ({"a/b.mojo": "a reason"}, E.RULES["clock"][1])})
    assert list(E.problems([("a/b.mojo", [])])) == ["stale clock line: a/b.mojo"]
    assert list(E.problems([("a/b.mojo", [("clock", 3)])])) == []


def test_every_listed_file_has_a_reason():
    for listed, _pattern in E.RULES.values():
        assert all(isinstance(reason, str) and reason for reason in listed.values())


def test_the_tree_is_clean():
    assert E.main() == 0
