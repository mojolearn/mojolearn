# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_python_only_in_adapter.py --rule src (was tools/ops/check_src_mojo_only.py; lane w520-c1): a Python file (or any other program) under src/ is a finding; Mojo sources and
the data they read are not; the C header and the C smoke pass only under src/capi/; a new untracked file is caught
before it is committed; and the repository's own src/ is clean (lane src-no-python, 2026-12-09)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import check_python_only_in_adapter as fence  # noqa: E402


def flagged(paths):
    return [rel for rel, _why in fence.src_problems(paths)]


def test_python_under_src_is_a_finding():
    old = "src/tokenizer/tools/gen_unicode_categories.py"
    assert flagged([old]) == [old]
    assert flagged(["src/x.pyi", "src/a/b.ipynb", "src/a/c.pyx"]) == ["src/x.pyi", "src/a/b.ipynb", "src/a/c.pyx"]
    (_rel, why), = fence.src_problems(["src/checks/oracle.py"])
    assert "Python" in why and "tools/oracle/" in why


def test_other_programs_under_src_are_findings():
    assert flagged(["src/extratrees/tools/check.sh", "src/ensemble/tools/x/oracle.cpp", "src/a/b.cc",
                    "src/a/b.hpp"]) == ["src/extratrees/tools/check.sh", "src/ensemble/tools/x/oracle.cpp",
                                        "src/a/b.cc", "src/a/b.hpp"]


def test_mojo_sources_and_data_pass():
    assert flagged(["src/core/x.mojo", "src/core/sabotage/a.patch", "src/checks/oracle_fixtures/t/A.oracle",
                    "src/checks/oracle_fixtures/t/INDEX", "src/core/schema/a.json",
                    "src/checks/native_tests/fixtures/a.tar", "src/a/b.tsv", "src/capi/VERSION.txt", "src/a/b.bin",
                    "src/a/b.f32", "src/a/b.q15", "src/a/README.md", "src/training/corpus/enwik8/.gitignore"]) == []


def test_c_only_under_capi():
    assert flagged(["src/capi/mojolearn_core.h", "src/capi/tests/conformance.h", "src/capi/tests/capi_smoke.c"]) == []
    assert flagged(["src/ensemble/tools/cuml_oracle/shims.h", "src/core/x.c", "src/capi/y.c"]) == [
        "src/ensemble/tools/cuml_oracle/shims.h", "src/core/x.c", "src/capi/y.c"]


def test_a_file_without_a_suffix_passes_only_by_name():
    assert flagged(["src/checks/oracle_fixtures/t/INDEX"]) == []
    assert flagged(["src/core/Makefile"]) == ["src/core/Makefile"]


def test_paths_outside_src_are_not_checked():
    assert flagged(["tools/oracle/gen_trees.py", "bench/ensemble/quiet_window.py", "srcx/a.py"]) == []


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_main_reads_tracked_and_new_untracked_files(tmp_path, capsys):
    _git(tmp_path, "init", "-q")
    (tmp_path / "src" / "core").mkdir(parents=True)
    (tmp_path / "src" / "core" / "a.mojo").write_text("def f():\n    pass\n")
    (tmp_path / ".gitignore").write_text("src/core/*_generated.mojo\nsrc/ignored.py\n")
    _git(tmp_path, "add", "-A")
    assert fence.main(["--rule", "src", "--root", str(tmp_path)]) == 0
    assert "check_python_only_in_adapter --rule src: 1 files under src/, 0 problems" in capsys.readouterr().out  # .gitignore is not in src/
    (tmp_path / "src" / "ignored.py").write_text("")          # ignored: not a file of the tree
    (tmp_path / "src" / "core" / "new_tool.py").write_text("")  # untracked and not ignored: caught
    assert fence.main(["--rule", "src", "--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "SRC_NOT_MOJO src/core/new_tool.py" in out and "ignored.py" not in out
    assert "check_python_only_in_adapter --rule src: 2 files under src/, 1 problems" in out


def test_the_repository_src_is_clean(capsys):
    assert fence.main(["--rule", "src", "--root", str(ROOT)]) == 0, capsys.readouterr().out


def test_one_fence_three_rules(monkeypatch):
    # lane w520-c1 (C7): the three source fences are rules of this one script; `all` hands each rule its options
    assert set(fence.RULES) == {"imports", "src", "pypi"}
    for gone in ("check_src_mojo_only.py", "check_pypi_in_adapter.py"):
        assert not (ROOT / "tools" / "ops" / gone).exists(), gone
    seen = []
    monkeypatch.setitem(fence.RULES, "imports", lambda argv: seen.append(("imports", argv)) or 0)
    assert fence.main(["--adapter-imports"]) == 0 and seen == [("imports", ["--adapter-imports"])]
    calls = []
    monkeypatch.setattr(fence, "imports_main", lambda argv: calls.append(("imports", argv)) or 0)
    monkeypatch.setattr(fence, "src_main", lambda argv: calls.append(("src", argv)) or 1)
    monkeypatch.setattr(fence, "pypi_main", lambda argv: calls.append(("pypi", argv)) or 0)
    assert fence.main(["--rule", "all", "--root", "/r", "--adapter-imports", "--list"]) == 1
    assert calls == [("imports", ["--root", "/r", "--adapter-imports"]), ("src", ["--root", "/r"]),
                     ("pypi", ["--root", "/r", "--list"])]


def test_the_pypi_rule_lists_the_fence_itself():
    assert fence.reason_for("tools/ops/check_python_only_in_adapter.py")[0] is not None
    assert fence.reason_for("tools/ops/verdict_table.py")[0] is not None
    assert fence.PUBLISH_RE.search("upload the wheel to PyPI") and not fence.PUBLISH_RE.search("pip install mojolearn")
