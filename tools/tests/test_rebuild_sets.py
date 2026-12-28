# SPDX-License-Identifier: Apache-2.0
"""tools/ops/rebuild_sets.py (lane w976, 2026-12-28): what an edit rebuilds, from closures given by hand. No tree is
staged and nothing is compiled; the real closures are the orchestrator's run.

    python3 -m pytest -q tools/tests/test_rebuild_sets.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(ROOT / "tools"))
import check_tiers as CT  # noqa: E402
import rebuild_sets as RS  # noqa: E402

#: three libraries: `linear` and `trees` share core/cells.mojo, the front holds the seam's front form, and only a fast
#: build of `trees` holds the marked file
ADJ = {"capi/front.mojo": ("core/seam_x.mojo",), "capi/split/unit_linear.mojo": ("glm/member.mojo",),
       "glm/member.mojo": ("core/hub.mojo",), "core/hub.mojo": ("core/cells.mojo",),
       "capi/split/unit_trees.mojo": ("core/hub.mojo", "gbdt/fast_walk.mojo"), "core/cells.mojo": (),
       "gbdt/fast_walk.mojo": (), "core/seam_x.mojo": ()}
ROOTS = [("front", "capi/front.mojo"), ("linear", "capi/split/unit_linear.mojo"), ("trees", "capi/split/unit_trees.mojo")]
FRONT = {"capi/front.mojo", "core/seam_x.mojo"}
LINEAR = {"capi/split/unit_linear.mojo", "glm/member.mojo", "core/hub.mojo", "core/cells.mojo"}
TREES = {"capi/split/unit_trees.mojo", "core/hub.mojo", "core/cells.mojo"}
SETS = {"identical": {"front": FRONT, "linear": LINEAR, "trees": TREES},
        "fast": {"front": FRONT, "linear": LINEAR, "trees": TREES | {"gbdt/fast_walk.mojo"}}}
MAP = {"front": {"overlay": {"core/seam_x.mojo": "capi/split/front/core/seam_x.mojo"}}}


def _libraries(changed, columns, seconds=None):
    changed = RS.compiled_changes(changed, MAP)
    return RS.library_lines(columns, SETS, changed, {}, ("pixi.lock",), lambda t, m: (seconds or {}).get((t, m), {}))


def test_the_libraries_of_an_edit_per_column_with_their_seconds():
    columns = [("host", "identical"), ("sm_80", "fast")]
    lines, by_mode = _libraries(["src/core/cells.mojo"], columns, {("host", "identical"): {"linear": 100.0, "trees": 200.0}})
    assert by_mode == {"identical": ["linear", "trees"], "fast": ["linear", "trees"]}
    assert lines[0] == "LIBRARIES host identical: 2 of 3 (300 compiler seconds recorded for 2 of them): linear,trees"
    assert lines[1] == "LIBRARIES sm_80 fast: 2 of 3: linear,trees"
    # a fast-only file is in no identical key
    _lines, by_mode = _libraries(["src/gbdt/fast_walk.mojo"], columns)
    assert by_mode == {"identical": [], "fast": ["trees"]}
    # the front's form of a seam is staged under the seam's name; the single form it replaces is in no library
    assert _libraries(["src/capi/split/front/core/seam_x.mojo"], columns)[1]["identical"] == ["front"]
    assert _libraries(["src/core/seam_x.mojo"], columns)[1]["identical"] == []
    # what every key holds reaches every library; a document reaches none
    assert _libraries(["pixi.lock"], columns)[1]["identical"] == ["front", "linear", "trees"]
    assert _libraries(["docs/x.md"], columns)[1]["identical"] == []


def test_the_import_that_brings_a_file_in_is_named_the_widest_first():
    got = RS.via(ADJ, ROOTS, {"linear", "trees"}, {"core/cells.mojo", "gbdt/fast_walk.mojo", "capi/split/unit_trees.mojo"})
    assert sorted(got) == [("capi/split/unit_trees.mojo", "(root)"), ("core/cells.mojo", "core/hub.mojo"),
                           ("gbdt/fast_walk.mojo", "capi/split/unit_trees.mojo")]
    lines = RS.via_lines({k: v for k, v in got.items() if k[0] == "core/cells.mojo"}, chains=True)
    assert lines[0] == "VIA core/cells.mojo <- core/hub.mojo: 2: linear,trees"
    assert lines[1] == ("  CHAIN linear: core/cells.mojo <- core/hub.mojo <- glm/member.mojo <- "
                        "capi/split/unit_linear.mojo")
    # only the libraries asked about are walked
    assert RS.via(ADJ, ROOTS, set(), {"core/cells.mojo"}) == {}


def test_the_verify_rows_follow_the_front_the_unit_and_what_its_lanes_reach():
    reach = {"linear": set(), "trees": {"linear"}, "meta": {"trees"}}
    assert RS.rows_reached({"linear"}, reach) == ["linear", "trees"]      # (a row holds the reached units' own code)
    assert RS.rows_reached({"trees"}, reach) == ["meta", "trees"]
    assert RS.rows_reached({"front"}, reach) == ["linear", "meta", "trees"]
    assert RS.rows_reached(set(), reach) == []


def test_a_verify_row_goes_stale_with_what_its_lanes_opened_and_without_a_record_with_its_whole_reach():
    reach = {"linear": {"trees", "meta"}, "trees": {"linear", "meta"}, "meta": {"linear", "trees"}}
    opened = {"linear": "front,linear", "trees": "front,linear,trees"}
    assert RS.stale_rows({"meta"}, reach, lambda u: opened.get(u, "")) == (["meta"], ["meta"])
    assert RS.stale_rows({"linear"}, reach, lambda u: opened.get(u, "")) == (["linear", "meta", "trees"], ["meta"])
    assert RS.stale_rows({"front"}, reach, lambda u: opened.get(u, ""))[0] == ["linear", "meta", "trees"]
    assert RS.stale_rows(set(), reach, lambda u: "") == ([], [])


def test_a_check_runs_again_for_its_program_or_for_a_library_it_opened():
    why = {"own": "imports src/core/cells.mojo", "front_hit": "it runs part of its answer in the built units, and ...",
           "front_miss": "it runs part of its answer in the built units, and ...", "opens_none": "it runs part of its answer",
           "linked": "a linked check, and the library changed (src/core/cells.mojo)", "far": "imports src/core/cells.mojo",
           "never_ran": "a linked check, and the library changed", "data": "reads bench/x.json"}
    opened = {"own": "linear", "front_hit": "front,linear,nbr", "front_miss": "front,nbr", "opens_none": "none",
              "linked": "front,nbr", "far": "nbr", "data": "none"}
    assert RS.stale_checks(why, {"own"}, {"linear"}, lambda n: opened.get(n, "")) == (
        ["data", "front_hit", "never_ran", "own"], ["never_ran"])
    # the front library rebuilt: a linked check opened it; a unit-front check's own program stands in its place
    assert RS.stale_checks(why, {"own"}, {"front"}, lambda n: opened.get(n, ""))[0] == ["data", "linked", "never_ran", "own"]


def test_a_comment_is_in_no_set_and_a_code_edit_beside_it_is(monkeypatch, capsys, tmp_path):
    """lane w984: every key reads a Mojo file's code, so with --since a file whose code did not move rebuilds no library
    and no check program, and makes no check and no verify row stale."""
    import capi_split
    import native_testsuite_cache as ntc
    changed = ["src/core/cells.mojo", "src/gbdt/fast_walk.mojo"]
    comments = {"src/core/cells.mojo"}
    asked = []
    monkeypatch.setattr(capi_split, "load_map", lambda: MAP)
    monkeypatch.setattr(ntc, "generated_inputs", lambda: {})
    monkeypatch.setattr(CT, "changed_files", lambda repo, since, sha: list(changed))
    monkeypatch.setattr(RS, "library_reach", lambda m, workers: (SETS, ADJ, ROOTS, {"linear": {"trees"}, "trees": {"linear"}},
                                                                  {"linear": set(), "trees": set()}))
    monkeypatch.setattr(RS, "comment_only", lambda since, files: [p for p in files if p in comments])
    monkeypatch.setattr(RS, "recorded_seconds", lambda target, mode, more=(): {})
    monkeypatch.setattr(RS, "check_programs", lambda m, files, staged: asked.append((files, staged)) or list(files))
    monkeypatch.setattr(CT, "select_native", lambda repo, column, files, lib: ({p: "imports " + p for p in files},
                                                                             ["c%d" % i for i in range(9)], {}))

    def lines(*args):
        assert RS.main(["--since", "HEAD~1", "--target", "host", "--table", str(tmp_path), *args]) == 0
        return capsys.readouterr().out.splitlines()
    got = lines()
    assert "COMMENT src/core/cells.mojo: its code did not move: it rebuilds nothing and runs nothing again" in got
    assert asked.pop() == (["src/gbdt/fast_walk.mojo"], {"gbdt/fast_walk.mojo"})
    assert "LIBRARIES host identical: 0 of 3: none" in got and "VERIFY ROWS: 0 of 2: none" in got
    assert "CHECK PROGRAMS: 1 compile a changed file: src/gbdt/fast_walk.mojo" in got
    assert any(ln.startswith("CHECKS THAT RUN AGAIN: 1 of 9 ") for ln in got)
    comments.clear()
    got = lines()
    assert "LIBRARIES host identical: 2 of 3: linear,trees" in got
    assert ("VERIFY ROWS: 2 of 2; 2 of them only because the table does not say yet what they open: linear,trees") in got
    assert asked.pop()[0] == changed and any(ln.startswith("CHECKS THAT RUN AGAIN: 2 of 9 ") for ln in got)


def test_the_columns_are_the_releases():
    every = RS.columns_of()
    assert every[0] == ("host", "identical") and ("host", "fast") not in every
    import release_targets
    assert {t for t, _m in every} == {"host", *release_targets.targets()}
    assert RS.columns_of("sm_80") == [("sm_80", "identical"), ("sm_80", "fast")]
    assert all(m == "fast" for _t, m in RS.columns_of(mode="fast")) and RS.columns_of("nothing") == []


def test_the_staged_names_are_the_one_reading_of_a_changed_file():
    generated = {"src/core/table_generated.mojo": ("tools/gen", "x")}
    assert CT.staged_names(["src/core/cells.mojo", "src/capi/split/front/core/seam_x.mojo", "src/checks/a.mojo",
                            "tools/gen/a.py"], generated) == {"core/cells.mojo", "core/seam_x.mojo",
                                                              "core/table_generated.mojo"}


def test_the_command_refuses_in_words():
    tool = str(ROOT / "tools" / "ops" / "rebuild_sets.py")
    for args, words in (([], "name the changed files, or --since SHA"),
                        (["src/a.mojo", "--since", "HEAD"], "name the changed files, or --since SHA"),
                        (["src/no_such_file.mojo"], "not a file of this checkout"),
                        (["README.md", "--target", "nothing"], "no column nothing")):
        got = subprocess.run([sys.executable, tool, *args], capture_output=True, text=True, timeout=120)
        assert got.returncode == 2 and words in got.stderr, (args, got.stderr)
    # the laptop's round asks it what the one store lacks
    assert "tools/ops/rebuild_sets.py --target host --mode identical --since" in (
        ROOT / "tools" / "ops" / "local_round.sh").read_text()
