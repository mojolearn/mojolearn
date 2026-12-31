# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_no_scipy.py finds a planted import of SciPy in a source and in a generator, reads no comment, docstring or
refusal as one, lets the listed study scripts pass, and is wired into tools/ops/merge_checks.sh."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import check_no_scipy as N  # noqa: E402

SCRIPT = (ROOT / "tools" / "ops" / "merge_checks.sh").read_text()
STUDY = "tools/ops/ab_copula_t.py"


def _tree(tmp_path, planted):
    """A tree with the study script and the planted files {name: text}."""
    for name, text in {STUDY: "from scipy.stats import t\n", "src/a/clean.mojo": "def f():\n    pass\n", **planted}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return ["--root", str(tmp_path)]


@pytest.mark.parametrize("name, text, line", [
    ("tools/ops/gen_x.py", '"""A table."""\nimport scipy.stats\n', 2),
    ("tools/ops/gen_x.py", "def f():\n    import numpy, scipy\n", 2),
    ("tools/ops/gen_x.py", "def f():\n    from scipy.stats import (\n        qmc)\n", 2),
    ("tools/ops/deep/gen_x.py", 'import importlib\nm = importlib.import_module("scipy." + "stats")\n', 2),
    ("tools/ops/gen_x.py", 'v = __import__("scipy").__version__\n', 1),
    ("tools/ops/job.sh", "set -e\npython3 -c 'import scipy; print(1)'\n", 2),
    ("tools/ops/job.sh", "python3 - <<'E'\n\nfrom scipy.stats import t\nE\n", 3),
    ("src/a/b.mojo", 'def f() raises:\n    var s = Python.import_module("scipy.special")\n', 2),
])
def test_a_planted_import_fails(tmp_path, capsys, name, text, line):
    assert N.main(_tree(tmp_path, {name: text})) == 1
    said = capsys.readouterr().out.splitlines()
    assert said == ["NOSCIPY FAIL %s:%d imports scipy" % (name, line), "check_no_scipy: 3 files, 1 problems"]


def test_a_mention_is_no_import(tmp_path, capsys):
    planted = {
        "tools/ops/gen_x.py": '"""As SciPy:\nimport scipy\nfrom scipy.stats import t\n"""\nNAME = "scipy.stats.t"  # import scipy\n'
                              "from .scipy_forms import a\nimport scipy_like\n",
        "tools/ops/job.sh": "  # import scipy\npip install scipy\n",
        "src/a/b.mojo": '"""The functions\nfrom scipy.ndimage in float64\nimport scipy\n"""\n# import scipy\n'
                        'def f() raises:\n    raise Error("ValueError: differs from scipy.signal")\n',
        "tools/tests/test_x.py": "import scipy\n",
        "tools/oracle/gen_y.py": "import scipy\n",
    }
    assert N.main(_tree(tmp_path, planted)) == 0
    assert capsys.readouterr().out == "check_no_scipy: 5 files, 0 problems\n"


def test_a_study_script_that_no_longer_imports_it_is_stale(tmp_path, capsys):
    assert N.main(_tree(tmp_path, {STUDY: "import math\n"})) == 1
    assert "NOSCIPY FAIL stale study line: %s imports no scipy" % STUDY in capsys.readouterr().out


def test_every_study_script_has_its_reason():
    assert all(isinstance(reason, str) and reason for reason in N.STUDY.values())


def test_the_tree_is_clean(capsys):
    assert N.main([]) == 0, capsys.readouterr().out


def test_the_merge_check_is_wired():
    names = re.search(r"^names=\(([^)]*)\)$", SCRIPT, re.M).group(1).split()
    assert names.count("noscipy") == 1
    assert "        noscipy) echo tools/ops/check_no_scipy.py ;;\n" in SCRIPT
    assert "        noscipy) python3 tools/ops/check_no_scipy.py ;;\n" in SCRIPT
    assert "        noscipy) count=$(grep -c '^NOSCIPY FAIL ' \"$log\") ;;\n" in SCRIPT
