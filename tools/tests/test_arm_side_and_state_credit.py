# SPDX-License-Identifier: Apache-2.0
"""Lanes w908 and w921 (2026-12-25; audit w900a, needs items 1 and 4). tools/sabotage_patches_apply_check.py fails on an
arm whose side is no column and on a row without its six columns (a row that lost a TAB was read by nothing and never ran),
and tools/ops/gen_verify_table.py credits a function make's "state" class (lm_corpus.prepare answers a bare handle) when
the lane uses that state. No compiler, library or verify runs: a temp git repository and dicts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tests"))

from test_check_verify_coverage import _gen  # noqa: E402
from test_fault_runner_arms import SPA, _lanename_repo  # noqa: E402


def test_an_arm_whose_side_is_no_column_fails(tmp_path):
    repo = _lanename_repo(
        tmp_path, "",
        "a1\tp1.patch\tcapi\tcpu\tcore:KMeans\twhy\n"
        "a2\tp2.patch\tcapi\tgpu\tcore:KMeans\twhy\n"
        "a3\tp3.patch\tcapi\tcpu+gpu\tcore:KMeans\twhy\n"
        "a4\tp4.patch\tcapi\tcpu \tcore:KMeans\twhy\n")  # the runner compares the word as it stands: a space is no column
    problems, _counts = SPA.lane_name_problems(repo, "HEAD")
    assert problems == [f"SIDE a4 {SPA.ARM_TABLE}:5 side 'cpu ' is not cpu, gpu or cpu+gpu (a TAB missing?)"]


def test_a_row_without_its_six_columns_fails(tmp_path):
    repo = _lanename_repo(
        tmp_path, "",
        "\n"  # a blank line and a comment are no rows
        "# a comment\twith a TAB\n"
        "a1\tp1.patch\tcapi\tcpu\tcore:KMeans\twhy\n"
        "a2\tp2.patch\tcapi\tcpu+gpucore:KMeans\twhy\n"  # one TAB missing: the side is no column
        "a3\tp3.patch capi cpu\tcore:KMeans\twhy\n"  # more missing: the runner's reader skips the row
        "a4\tp4.patch\tcapi\tcpu\t\tcore:KMeans\twhy\n")  # one TAB doubled
    problems, counts = SPA.lane_name_problems(repo, "HEAD")
    table = SPA.ARM_TABLE
    assert problems[:3] == [
        f"COLUMNS {table}:5 'a2' has 5 filled columns of 5, not six (a TAB missing or doubled?)",
        f"COLUMNS {table}:6 'a3' has 4 filled columns of 4, not six (a TAB missing or doubled?)",
        f"COLUMNS {table}:7 'a4' has 6 filled columns of 7, not six (a TAB missing or doubled?)"]
    assert problems[3:] == [f"SIDE a2 {table}:5 side 'cpu+gpucore:KMeans' is not cpu, gpu or cpu+gpu (a TAB missing?)"]
    assert counts["arms"] == 3  # a1, a2 and a4: a3 reaches no reader but this check


def _credited(makes, calls):
    g = _gen()
    est_rows = {"StandardScaler": {"name": "StandardScaler", "methods": []},
                "TokenizedCorpus": {"name": "TokenizedCorpus", "methods": [
                    {"name": "batches", "outputs": [{"kind": "state", "kind_name": "TokenBatches"}]}]},
                "TokenBatches": {"name": "TokenBatches", "methods": []}}
    fn_rows = {"lm_corpus.prepare": {"path": "lm_corpus.prepare", "outputs": [{"kind": "handle_of"}]}}
    src = {"estimator": "StandardScaler", "fit_method": "", "call": None, "grid": [], "makes": makes, "calls": calls}
    lane = {"kind": 0, "own": "", "src": src, "lines": [], "gpu_only": False}
    return g.lane_executes(lane, est_rows, fn_rows)


_PREPARE = {"estimator": "", "function": "lm_corpus.prepare", "state": "TokenizedCorpus", "refs": []}
_PATHS = {"lm_corpus.prepare"}


def test_a_function_make_credits_the_class_of_the_state_the_lane_uses():
    both = {"TokenizedCorpus", "TokenBatches"}
    assert _credited([_PREPARE], [{"on": 0, "method": "batches", "digest": True}]) == (both, _PATHS)
    given = [{"on": 1, "method": "read", "values": [{"key": "corpus", "ref": "make:0"}]}]
    assert _credited([_PREPARE], given) == ({"TokenizedCorpus"}, _PATHS)
    reference = {"estimator": "StandardScaler", "refs": [{"param": "corpus", "list": False, "makes": [0], "names": []}]}
    assert _credited([_PREPARE, reference], []) == ({"TokenizedCorpus", "StandardScaler"}, _PATHS)


def test_a_state_no_call_reads_is_not_credited():
    # made, and no call runs on it or is given it: nothing judges it (the function that made it did run)
    assert _credited([_PREPARE], [{"method": "digest_", "digest": True}]) == ({"StandardScaler"}, _PATHS)
    # a call on another make
    other = {"estimator": "StandardScaler", "refs": []}
    assert _credited([_PREPARE, other], [{"on": 1, "method": "batches"}]) == ({"StandardScaler"}, _PATHS)
    # "state" beside no function names no class
    assert _credited([dict(_PREPARE, function="")], [{"on": 0, "method": "batches"}]) == (set(), set())
