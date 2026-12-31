# SPDX-License-Identifier: Apache-2.0
"""tools/ops/reference_inventory.py on a planted tree: a name that is served, one without a reason, one that is owed, a stale reason, a
baseline that only shrinks, a second reference; the repository's own tables; and its row in tools/ops/merge_checks.sh.

    python3 -m pytest -q tools/tests/test_reference_inventory.py
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import reference_inventory as R  # noqa: E402

SCRIPT = (ROOT / "tools" / "ops" / "merge_checks.sh").read_text()
MANIFEST = {
    "functions": [{"path": "sig.lfilter"}, {"path": "sig.waiting", "c_pending": "not written"}, {"path": "stats.norm.cdf"},
                  {"path": "sig.line_new", "objects": [{"module": "sig", "name": "Line"}]}],
    "estimators": [{"name": "Sobol", "modules": ["stats.qmc"]}, {"name": "Alone", "modules": []}],
    "constants": [{"module": "constants", "name": "pi"}],
}
NAMES = "# a list\nsig\tlfilter Line\tfunction\nsig\tSigError\texception\nstats\tnorm\tdistribution\nstats.qmc\tSobol\tclass\nconstants\tpi\tconstant\n"
REASONS = "# reasons\n"


@pytest.fixture
def tree(tmp_path):
    """put(names, reasons): a tree whose reference `ref` has these rows beside NAMES, all of which are served."""
    def put(names="", reasons="", reference="ref"):
        for name, text in {R.MANIFEST: json.dumps(MANIFEST),
                           R.STUBS + "/sig/__init__.pyi": "__all__ = [\n    'SigError',\n]\nclass SigError(Exception): ...\n",
                           R.STUBS + "/_runtime.pyi": "__all__ = ['Hidden']\n",
                           "tools/ops/.keep": "",
                           "%s/%s_names.tsv" % (R.TABLES, reference): NAMES + names,
                           "%s/%s_reasons.tsv" % (R.TABLES, reference): REASONS + reasons}.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        return tmp_path
    return put


def said(capsys, repo, *args):
    """(the exit status, the findings) of a run."""
    status = R.main(list(args), repo)
    return status, [line[len("REFINV "):] for line in capsys.readouterr().out.splitlines() if line.startswith("REFINV ")]


def test_functions_objects_estimators_constants_laws_and_pythons_own_classes_are_served(tree, capsys):
    assert said(capsys, tree(), "--check") == (0, [])


def test_what_is_not_offered_is_not_served(tree):
    served = R.served_names(tree())
    assert "sig.waiting" not in served and "Hidden" not in served and "_runtime.Hidden" not in served
    assert {"Alone", "stats.qmc", "stats.norm", "sig"} <= served


def test_an_unserved_name_without_a_row_reads_owed_and_fails(tree, capsys):
    repo = tree("sig\tnew_one\tfunction\n")
    assert said(capsys, repo, "--check") == (1, ["NOREASON ref sig.new_one", "OWED ref sig.new_one"])
    assert said(capsys, repo) == (0, [])
    assert "sig\tnew_one\tfunction\towed\tno reason is written\n" in (repo / R.REPORTS / "ref_inventory.tsv").read_text()
    # the baseline does not stand in for a reason
    R.main(["--write-baseline"], repo)
    assert said(capsys, repo, "--check") == (1, ["NOREASON ref sig.new_one"])


def test_a_reason_passes_and_the_whole_name_comes_before_a_pattern(tree, capsys):
    repo = tree("sig\tplot_a plot_b\tfunction\n", "sig.plot_*\tdisplay\tIt draws.\nsig.plot_b\tdeprecated\tIt is gone.\n")
    assert said(capsys, repo, "--check") == (0, [])
    R.main([], repo)
    rows = (repo / R.REPORTS / "ref_inventory.tsv").read_text()
    assert "plot_a\tfunction\tdisplay\tIt draws.\n" in rows and "plot_b\tfunction\tdeprecated\tIt is gone.\n" in rows


@pytest.mark.parametrize("row, finding", [
    ("sig.a\tbecause\tIt is so.\n", "WORD ref sig.a: because"),
    ("sig.a\tdisplay\t \n", "WORD ref sig.a: no sentence"),
    ("sig.a\telsewhere sig.b\tThe same.\n", "TARGET ref sig.a: sig.b is not served"),
    ("sig.a\telsewhere\tThe same.\n", "TARGET ref sig.a: (no path) is not served"),
    ("sig.a\tdisplay\tIt draws.\nsig.lfilter\tdisplay\tIt draws.\n", "REASON ref sig.lfilter: it is served, or the list has no such name"),
])
def test_a_wrong_row_fails(tree, capsys, row, finding):
    assert said(capsys, tree("sig\ta\tfunction\n", row), "--check") == (1, [finding])


def test_the_same_function_under_the_references_other_module(tree, capsys):
    repo = tree("sig.old\tlfilter\tfunction\n", "sig.old.lfilter\telsewhere sig.lfilter\tThe same function.\n")
    assert said(capsys, repo, "--check") == (0, [])
    R.main([], repo)
    assert "- `sig.old.lfilter` is `sig.lfilter`" in (repo / R.REPORTS / "ref_inventory.md").read_text()
    assert "ref: 7 names, 7 served, 0 not served, 0 of them owed" in capsys.readouterr().out


def test_the_baseline_only_shrinks_and_takes_the_owed_rows_with_it(tree, capsys):
    owed = "sig.a\towed\tA filter.\nsig.b\towed\tAnother.\n"
    repo = tree("sig\ta b\tfunction\n", owed)
    assert said(capsys, repo, "--check") == (1, ["OWED ref sig.a", "OWED ref sig.b"])
    R.main(["--write-baseline"], repo)
    assert said(capsys, repo, "--check") == (0, [])
    # a third owed name is not let in, whoever writes the baseline
    repo = tree("sig\ta b c\tfunction\n", owed + "sig.c\towed\tA third.\n")
    R.main(["--write-baseline"], repo)
    assert said(capsys, repo, "--check") == (1, ["OWED ref sig.c"])
    # sig.a is served: its line and its row are stale until --write-baseline deletes both
    repo = tree("sig\ta b\tfunction\n", owed)
    (repo / R.STUBS / "sig/__init__.pyi").write_text("__all__ = ['SigError', 'a']\n")
    assert said(capsys, repo, "--check") == (
        1, ["REASON ref sig.a: it is served, or the list has no such name", "BASELINE ref sig.a"])
    R.main(["--write-baseline"], repo)
    assert said(capsys, repo, "--check") == (0, [])
    assert (repo / R.TABLES / "ref_reasons.tsv").read_text() == REASONS + "sig.b\towed\tAnother.\n"


def test_a_name_twice_and_a_broken_row_fail(tree, capsys):
    assert said(capsys, tree("sig\tlfilter\tfunction\n"), "--check") == (1, ["TWICE ref sig.lfilter"])
    assert said(capsys, tree("sig\tlfilter\n"), "--check") == (1, ["TABLE ref_names.tsv:7 has 2 cells, not 3"])


def test_a_name_nobody_confirmed_is_listed(tree):
    repo = tree("sig\tmaybe\tunconfirmed\n", "sig.maybe\towed\tA name from memory.\n")
    R.main([], repo)
    text = (repo / R.REPORTS / "ref_inventory.md").read_text()
    assert text.endswith("## Names nobody has confirmed to exist\n\n`sig.maybe`\n")


def test_another_reference_is_two_files(tree, capsys):
    tree()
    repo = tree("sig\tother\tfunction\n", reference="second")
    assert said(capsys, repo, "--check", "ref") == (0, [])
    assert said(capsys, repo, "--check") == (1, ["NOREASON second sig.other", "OWED second sig.other"])
    assert said(capsys, repo, "third")[0] == 1


def test_the_report_adds_up_and_is_the_same_each_time(tree):
    repo = tree("-\ttop\tfunction\n", "top\tdisplay\tIt draws.\n")
    R.main([], repo)
    first = (repo / R.REPORTS / "ref_inventory.md").read_text()
    assert "7 names: 6 served (85.7%), 1 not." in first and "| a display | 1 |" in first and "| `sig` | 3 | 3 | 0 |" in first
    R.main([], repo)
    assert (repo / R.REPORTS / "ref_inventory.md").read_text() == first


def test_the_repositorys_list_of_scipy():
    names = R.names_of(ROOT / R.TABLES / "scipy_names.tsv")
    assert len({n.path for n in names}) == len(names) and len(names) > 1200
    assert sum(n.path.startswith("fftpack.") for n in names) == 35


def test_the_merge_check_is_wired():
    names = re.search(r"^names=\(([^)]*)\)$", SCRIPT, re.M).group(1).split()
    assert names.count("refinv") == 1
    assert "        refinv) echo tools/ops/reference_inventory.py ;;\n" in SCRIPT
    assert "        refinv) python3 tools/ops/reference_inventory.py --check ;;\n" in SCRIPT
    assert "        refinv) count=$(grep -c '^REFINV ' \"$log\") ;;\n" in SCRIPT
