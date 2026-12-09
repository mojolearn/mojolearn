# SPDX-License-Identifier: Apache-2.0
"""tools/bincache.py explain: the legacy key's widening reason ("unresolved import <x> in <file> widened the
closure")."""
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bincache as bc  # noqa: E402
from test_bincache import make_repo  # noqa: E402


def explain(argv, env):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = bc.cmd_explain(argv, environ=env)
    return rc, buf.getvalue().strip().splitlines()


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOJOLEARN_")}
    env.update(MOJOLEARN_BINCACHE_MAP="/nonexistent/map.tsv", **extra)
    return env


def test_the_legacy_key_names_the_import_that_widened_it(tmp_path):
    repo = make_repo(tmp_path / "repo").resolve()
    (repo / "src/core/a.mojo").write_text("from nowhere.at_all import thing\n")
    rc, lines = explain([str(repo / "bindings/build_fake.sh")],
                        clean_env(MOJOLEARN_BINCACHE_KEY_RULE="v1", MOJOLEARN_BINCACHE_DIR=str(tmp_path / "c")))
    legacy = next(l for l in lines if l.startswith("legacy key:"))
    assert "scope=tree" in legacy and "unresolved import 'nowhere.at_all' in src/core/a.mojo widened the closure" in legacy
    assert rc == 3 and any("unkeyable" in l and "nowhere.at_all" in l for l in lines)   # closure-v2 fails loudly


def test_a_resolved_legacy_key_reports_its_closure_scope(tmp_path):
    repo = make_repo(tmp_path / "repo").resolve()
    rc, lines = explain([str(repo / "bindings/build_fake.sh")],
                        clean_env(MOJOLEARN_BINCACHE_KEY_RULE="v1", MOJOLEARN_BINCACHE_DIR=str(tmp_path / "c"),
                                  MOJOLEARN_BINCACHE_OUTPUTS="bindings/mojolearn/identical/_mojolearn_fake.so"))
    legacy = next(l for l in lines if l.startswith("legacy key:"))
    assert "scope=closure" in legacy and "widened" not in legacy


# (test_since_prints_the_groups_each_changed_file_invalidates: `explain --since` and invalidations, the merged groups
# a changed file invalidated, went with the merged groups, lane old-python-core r4 B 2026-12-08.)
# (lane old-python-core r3, 2026-12-08: test_invalidations_walk_the_group_closures patched tools/compile_closures.py,
# the merged binding groups' closure walker, deleted with them; recoverable at 59f6732427.)
