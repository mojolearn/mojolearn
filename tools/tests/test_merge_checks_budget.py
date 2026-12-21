# SPDX-License-Identifier: Apache-2.0
"""Tool test for the `budget` row of tools/ops/merge_checks.sh (lane w58-sched, 2026-12-13): the script is read, not
run (running it starts every merge check on every core). What is asserted is the wiring a check of that script needs
in four places, and that each place says what tools/ops/core_reach.py really does: its option, its problem prefix and
its exit status."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import core_reach  # noqa: E402

SCRIPT = (ROOT / "tools" / "ops" / "merge_checks.sh").read_text()


def test_the_budget_check_is_wired_in_the_four_places_a_merge_check_needs():
    names = re.search(r"^names=\(([^)]*)\)$", SCRIPT, re.M).group(1).split()
    assert "budget" in names and len(names) == len(set(names))
    assert "        budget) echo tools/ops/core_reach.py ;;\n" in SCRIPT                      # script_of: absent or run
    assert "        budget) python3 tools/ops/capi_split.py check && python3 tools/ops/core_reach.py --budget check ;;\n" in SCRIPT    # run_one: the command
    assert "        budget) count=$(grep -c '^BUDGET ' \"$log\") ;;\n" in SCRIPT              # the count of its line
    assert (ROOT / "tools" / "ops" / "core_reach.py").is_file() and (ROOT / core_reach.BUDGET).is_file()
    # every name of the list has its script and its command (a name without them would print "absent" for ever)
    for name in names:
        assert re.search(r"^        %s\) echo \S+ ;;$" % name, SCRIPT, re.M), name
        assert re.search(r"^        %s\) \S" % name, SCRIPT[SCRIPT.index("run_one() {"):], re.M), name
    assert len(max(names, key=len)) <= 9                                                    # the line's %-9s column


def test_the_count_reads_the_prefix_the_budget_check_prints_and_its_status_is_the_verdict(tmp_path, monkeypatch, capsys):
    # one line per problem, each starting "BUDGET " (what the script counts), exit 1; none and exit 0 when it holds
    problems, _notes = core_reach.budget_problems({"front": (1100, 900, 200), "new": (5, 5, 0)},
                                                  {"front": (1000, 900, 100), "gone": (7, 7, 0)}, 2.0)
    assert len(problems) == 3 and all(line.startswith("BUDGET ") for line in problems)
    path = tmp_path / "budget.tsv"
    path.write_text(core_reach.budget_text({"front": (1000, 900, 100)}, 2.0, "a note"))
    monkeypatch.setattr(core_reach, "budget_measure", lambda m, workers: {"front": (1100, 900, 200)})
    assert core_reach.budget({}, "check", path, 1, None) == 1
    said = capsys.readouterr().out.splitlines()
    assert len([line for line in said if line.startswith("BUDGET ")]) == 1
    monkeypatch.setattr(core_reach, "budget_measure", lambda m, workers: {"front": (1000, 900, 100)})
    assert core_reach.budget({}, "check", path, 1, None) == 0
    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("BUDGET ")]
