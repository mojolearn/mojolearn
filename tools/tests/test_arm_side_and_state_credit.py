# SPDX-License-Identifier: Apache-2.0
"""Lane w908 (2026-12-25; audit w900a, needs items 1 and 4). tools/sabotage_patches_apply_check.py fails on an arm whose
side is no column (a row that lost the TAB between its side and its test was read by nothing and never ran), and
tools/ops/gen_verify_table.py credits a function make's "state" class (lm_corpus.prepare answers a bare handle). No
compiler, library or verify runs: a temp git repository and dicts."""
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
        "a4\tp4.patch\tcapi\tcpu+gpucore:KMeans\twhy\n")  # the TAB between the side and the test is missing
    problems, _counts = SPA.lane_name_problems(repo, "HEAD")
    assert problems == [f"SIDE a4 {SPA.ARM_TABLE}:5 side 'cpu+gpucore:KMeans' is not cpu, gpu or cpu+gpu "
                        f"(a TAB missing?)"]


def test_a_function_make_credits_the_class_of_its_state():
    g = _gen()
    est_rows = {"StandardScaler": {"name": "StandardScaler", "methods": []},
                "TokenizedCorpus": {"name": "TokenizedCorpus", "methods": [
                    {"name": "batches", "outputs": [{"kind": "state", "kind_name": "TokenBatches"}]}]},
                "TokenBatches": {"name": "TokenBatches", "methods": []}}
    fn_rows = {"lm_corpus.prepare": {"path": "lm_corpus.prepare", "outputs": [{"kind": "handle_of"}]}}
    src = {"estimator": "StandardScaler", "fit_method": "", "call": None, "grid": [],
           "makes": [{"estimator": "", "function": "lm_corpus.prepare", "state": "TokenizedCorpus"}],
           "calls": [{"on": 0, "method": "batches", "digest": True}]}
    lane = {"kind": 0, "own": "", "src": src, "lines": [], "gpu_only": False}
    est, fns = g.lane_executes(lane, est_rows, fn_rows)
    assert est == {"TokenizedCorpus", "TokenBatches"} and fns == {"lm_corpus.prepare"}
    # "state" beside no function names no class
    src["makes"] = [{"estimator": "", "function": "", "state": "TokenizedCorpus"}]
    assert g.lane_executes(lane, est_rows, fn_rows) == (set(), set())
