# SPDX-License-Identifier: Apache-2.0
"""The paper's cross-language experiment (experiments/paper/cross_language/run_experiment.py) refuses to start without
Andrew's word, and --plan lists the 40 combinations; neither builds, runs or writes anything (no file in the evidence
directory docs/paper/cross_language/, the working directory or the temporary directory). No test runs the experiment:
it runs only on Andrew's express word."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments/paper/cross_language/run_experiment.py"
EVIDENCE = ROOT / "docs/paper/cross_language"
VAR = "MOJOLEARN_PAPER_EXPERIMENT_PERMISSION"
LANGUAGES = ("c", "cpp", "go", "rust", "julia", "python", "r", "matlab", "lean", "mojo")
ALGORITHMS = ("kmeans", "random_forest", "gradient_boosting", "mlp")


def snapshot():
    """The evidence directory as it is: every path, size and modification time (None when it does not exist)."""
    if not EVIDENCE.exists():
        return None
    return sorted((str(p.relative_to(EVIDENCE)), p.stat().st_size, p.stat().st_mtime_ns) for p in EVIDENCE.rglob("*"))


def run(tmp_path, args, permission=None):
    """The script with a scrubbed environment (no MOJOLEARN_ variable but the one given), its own working and temporary
    directories; asserts that it wrote nothing anywhere it could."""
    cwd, tmp = tmp_path / "cwd", tmp_path / "tmp"
    cwd.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOJOLEARN_")}
    env["TMPDIR"] = str(tmp)
    if permission is not None:
        env[VAR] = permission
    before = snapshot()
    p = subprocess.run([sys.executable, str(SCRIPT)] + args, cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=300)
    assert snapshot() == before, "the evidence directory changed"
    assert list(cwd.iterdir()) == [], "a file was written in the working directory"
    assert list(tmp.iterdir()) == [], "a file was written in the temporary directory"
    return p


def refused(p):
    lines = p.stdout.strip().splitlines()
    return p.returncode == 2 and len(lines) == 1 and lines[0].startswith("This paper experiment runs only on Andrew")


def test_no_flag_and_no_variable_is_refused(tmp_path):
    assert refused(run(tmp_path, []))


def test_flag_without_the_variable_is_refused(tmp_path):
    assert refused(run(tmp_path, ["--andrew-said-run", "2026-12-15"]))


def test_variable_without_the_flag_is_refused(tmp_path):
    assert refused(run(tmp_path, [], permission="express"))


def test_another_word_in_the_variable_is_refused(tmp_path):
    assert refused(run(tmp_path, ["--andrew-said-run", "2026-12-15"], permission="yes"))


def test_a_flag_that_is_no_date_is_refused(tmp_path):
    assert refused(run(tmp_path, ["--andrew-said-run", "today"], permission="express"))
    assert refused(run(tmp_path, ["--andrew-said-run", "2026-02-30"], permission="express"))


def test_a_date_after_today_is_refused(tmp_path):
    # the flag is the day he said it: a day that has not come is no permission
    assert refused(run(tmp_path, ["--andrew-said-run", "2999-01-01"], permission="express"))


def test_refusal_comes_before_anything_else(tmp_path):
    # a library that does not exist: without the permission the answer is the refusal, never a library error
    p = run(tmp_path, ["--andrew-said-run", "2026-12-15", "--library", str(tmp_path / "libmissing.dylib")])
    assert refused(p)


# (No test passes both the flag with a real date and the variable outside --plan: such a call is past the lock, and only
# Andrew's word starts it. --plan returns before the lock is read.)


def test_plan_lists_the_40_combinations_and_writes_nothing(tmp_path):
    p = run(tmp_path, ["--plan"])
    assert p.returncode == 0, p.stdout + p.stderr
    combos = re.findall(r"^PLAN (\d+)/40 (\w+) (\w+): \S", p.stdout, flags=re.M)
    assert len(combos) == 40
    assert [int(n) for n, _, _ in combos] == list(range(1, 41))
    assert {(lang, algo) for _, lang, algo in combos} == {(lang, algo) for lang in LANGUAGES for algo in ALGORITHMS}
    # one build line per language that builds something (python imports the checkout's adapter and builds nothing)
    built = set(re.findall(r"^PLAN build (\w+): ", p.stdout, flags=re.M))
    assert built == set(LANGUAGES) - {"python"}


def test_plan_needs_no_permission_and_ignores_it(tmp_path):
    a = run(tmp_path, ["--plan"])
    b = run(tmp_path, ["--plan", "--andrew-said-run", "2026-12-15"], permission="express")
    assert a.returncode == b.returncode == 0
    assert a.stdout == b.stdout
