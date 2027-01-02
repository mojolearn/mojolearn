# SPDX-License-Identifier: Apache-2.0
"""tools/ops/integration_job.sh pushes only when every step passed (audit of lane w1462, 2027-01-02): the script it replaces
pushed with a failed generator. Each tool is a stand-in in a temporary tree and `git` only writes down what it was asked:
nothing is generated, committed or pushed."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ("gen_core_header", "gen_member_schema", "gen_function_schema", "gen_parameter_tests", "gen_residency_tests",
          "gen_gradient_checks", "gen_property_tests", "check_verify_test_words", "gen_verify_table", "gen_adapters", "core_reach",
          "check_verify_coverage")
#: a tool: it notes that it ran, and fails, or writes a refusal, when it is the one the case names
TOOL = """import os, sys
from pathlib import Path
name = Path(__file__).stem
with open(os.environ["RAN"], "a") as fh:
    fh.write(name + "\\n")
bad, how = os.environ["BAD"].split(":")
if "--list" in sys.argv:
    Path(sys.argv[sys.argv.index("--list") + 1]).write_text("a_test\\tform\\twhy\\n" if (bad, how) == (name, "list") else "")
if (bad, how) == (name, "rule"):
    print("RULE ZERO a.json: an unknown key")
print(name + ": done")
sys.exit(3 if (bad, how) == (name, "exit") else 0)
"""
GIT = """#!/bin/sh
echo "$*" >> "$RAN"
case "$1 $2" in
    "symbolic-ref --short") echo "${FAKE_BRANCH:-lane/join}" ;;
    "diff --cached") exit 1 ;;
    "log -1") echo 0123456789 ;;
esac
case "$BAD" in "git-$1:exit") exit 4 ;; esac
exit 0
"""


@pytest.fixture
def job(tmp_path):
    """job(bad) -> (exit status, output lines, what ran); `bad`: "<tool>:<exit | rule | list>"."""
    repo, bin_dir = tmp_path / "repo", tmp_path / "bin"
    (repo / "tools" / "ops").mkdir(parents=True)
    bin_dir.mkdir()
    shutil.copyfile(ROOT / "tools" / "ops" / "integration_job.sh", repo / "tools" / "ops" / "integration_job.sh")
    for name in PYTHON:
        (repo / "tools" / "ops" / (name + ".py")).write_text(TOOL)
    (repo / "tools" / "sabotage_patches_apply_check.py").write_text(TOOL)
    (repo / "tools" / "ops" / "merge_checks.sh").write_text(
        'echo merge_checks >> "$RAN"\n[ "$BAD" != merge_checks:exit ] || { echo "schema rc=1 count=2"; exit 1; }\n')
    (bin_dir / "git").write_text(GIT)
    (bin_dir / "git").chmod(0o755)

    def run(bad, branch="lane/join"):
        ran = tmp_path / "ran.txt"
        ran.write_text("")
        env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"], HOME=str(tmp_path), RAN=str(ran), BAD=bad,
                   INTEGRATION_LOGS=str(tmp_path / "logs"), FAKE_BRANCH=branch)
        got = subprocess.run(["bash", str(repo / "tools" / "ops" / "integration_job.sh"), "regen1", "a batch"], env=env,
                             capture_output=True, text=True, timeout=120)
        return got.returncode, got.stdout.splitlines(), ran.read_text().splitlines()
    return run


def _pushed(ran):
    return [line for line in ran if line.startswith("push")]


def test_a_round_with_every_step_green_is_pushed(job):
    rc, said, ran = job("none:exit")
    assert rc == 0 and said[-1].startswith("INTEGRATION JOB RESULT: PASS") and _pushed(ran) == ["push -q origin lane/join"]
    assert set(PYTHON) | {"sabotage_patches_apply_check", "merge_checks"} <= set(ran)
    assert any(line.startswith("commit -q -m regenerated: ") and line.endswith("with a batch") for line in ran)


@pytest.mark.parametrize("bad", [name + ":exit" for name in PYTHON + ("sabotage_patches_apply_check", "merge_checks")]
                         + ["check_verify_test_words:list", "gen_member_schema:rule", "gen_function_schema:rule",
                            "git-commit:exit"])
def test_one_failed_step_stops_the_push_is_named_and_the_checks_still_run(job, bad):
    rc, said, ran = job(bad)
    assert rc == 1 and _pushed(ran) == [] and "push SKIPPED" in said
    assert said[-1].startswith("INTEGRATION JOB RESULT: FAIL")
    words = {"check_verify_test_words": "words", "sabotage_patches_apply_check": "patches", "git-commit": "the commit",
             "check_verify_coverage": "method_coverage"}
    name, how = bad.split(":")
    named = [line for line in said if line.startswith("FAILED ")]
    assert any(("the schema generators (" if how == "rule" else words.get(name, name)) in line for line in named), named
    assert {"sabotage_patches_apply_check", "merge_checks", "check_verify_coverage"} <= set(ran)   # the evidence is whole


def test_a_refused_push_and_main_are_red(job):
    rc, said, ran = job("git-push:exit")
    assert rc == 1 and _pushed(ran) and any(line.startswith("FAILED the push") for line in said)
    rc, _said, ran = job("none:exit", branch="main")
    assert rc == 2 and ran == ["symbolic-ref --short HEAD"]
