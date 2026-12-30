# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)
# ============================================================================================================
"""THE ONE-TIME TESTS' SHARED CHECKS (lane w620, 2026-12-21): what tools/tests/test_cross_vendor_once.py (the joint AMD +
NVIDIA test) and tools/tests/test_cross_language_once.py (the cross-language identity test) both prove, written once.
Both tests are ONE TIME, AD HOC, NEVER PART OF CI / CD, VERIFY, A RELEASE OR A TIER (Andrew, 2026-12-19 and
2026-12-23): `automatic_callers` finds any automatic caller that names one of their words, `gnu_only_forms` any form the
Mac's bash 3.2 and BSD tools do not have."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: everything that runs by itself: the release tool and its legs, every workflow, verify (its lanes, its run, its
#: column job), the box tiers and the GPU gates. A file named here that is gone fails the check (name the one that now
#: does its part). (src/core/verify_c.mojo is not one: it DEFINES the exported verify functions, the joint test's
#: internal entry mojolearn_verify_multi_gpu among them; what calls them is the list's.)
#: (audit w620a) also the merge check and its stages, the git hooks (pre-commit, pre-push), the pixi tasks and the
#: release build job (the install checks' one release caller): a test slipped into any of them by its command's, job's,
#: verdict's, case list's or record's name, or by INSTALL_PROGRAM=cross_language, is found
AUTOMATIC = ("tools/release_capi.py", "tools/release_changed.py", "tools/release_core_columns.py", "tools/release_tool",
             "tools/gha_release_box.sh", ".github/workflows", "src/core/schema/verify_lanes.d", "src/core/core_verify.mojo",
             "tools/ops/core_verify_column.sh", "tools/ops/patched_tree.sh", "tools/ops/check_tiers.py", "tools/ops/capi_gpu_gate_job.sh",
             "tools/ops/cpu_box_checks_job.sh", "tools/ops/native_checks_gpu_job.sh", "tools/ops/merge_checks.sh",
             "tools/ops/stage.py", "tools/hooks", "pixi.toml", "tools/ops/capi_release_build_job.sh")


#: the verify lanes' files (JSON), and the texts of them that only a reader reads: no word of these reaches a run
LANES = "src/core/schema/verify_lanes.d/"
PROSE = ("source", "note", "expect_source", "old_case")


def _without_prose(node):
    """A lane file's value without its PROSE texts, at any depth (a "note" or "source" that is no text stays)."""
    if isinstance(node, dict):
        return {k: _without_prose(v) for k, v in node.items() if not (k in PROSE and isinstance(v, str))}
    return [_without_prose(v) for v in node] if isinstance(node, list) else node


def runs_of(rel, text):
    """What of the automatic caller REL's TEXT can start something: a verify lane's file without its prose (a lane may say
    what it does NOT prove and which one-time test does), any other file whole."""
    return json.dumps(_without_prose(json.loads(text))) if rel.startswith(LANES) and rel.endswith(".json") else text


def automatic_callers(words, allowed=()):
    """[(file, word)] of every automatic caller (AUTOMATIC) that names one of `words` in what it runs (`runs_of`);
    `allowed` the test's own files. Raises AssertionError naming an AUTOMATIC entry that no longer exists."""
    found = []
    for base in AUTOMATIC:
        path = ROOT / base
        assert path.exists(), "%s is gone: name the file that now does its part in tools/tests/once_tests.py" % base
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for f in files:
            rel = str(f.relative_to(ROOT))
            if rel in allowed:
                continue
            text = runs_of(rel, f.read_text(errors="replace"))
            found += [(rel, w) for w in words if w in text]
    return found


#: GNU-only shell forms (bash 4+, GNU grep / sed / date / readlink) the Mac does not have
GNU_ONLY = ("\\b", "\\|", "sed -i", "date -d", "readlink -f", "wait -n", "declare -A", "mapfile", "${!", ",,}", "^^}")


def gnu_only_forms(paths):
    """[(file, line number, form, line)] of every GNU-only form in the code (not the comments) of `paths`."""
    found = []
    for path in paths:
        for n, line in enumerate(Path(path).read_text().splitlines(), 1):
            code = line.split("#", 1)[0] if not line.lstrip().startswith("#") else ""
            found += [(Path(path).name, n, bad, line.strip()) for bad in GNU_ONLY if bad in code]
    return found
