# SPDX-License-Identifier: Apache-2.0
"""THE EVIDENCE IS IN THE RELEASE ARCHIVE (lane w621, 2026-12-23; Andrew: "I want whatever is mentioned there [the MLSys
paper] to be in the commit and in the zenodo archive"; "the measurements NO they do NOT go. fixtures no they do not
go").

Zenodo archives the GitHub release's source archive, which leaves out every path `.gitattributes` marks export-ignore;
a git-ignored file is never committed at all. These tests fail when evidence can fall out of the archive silently:

  test_no_evidence_home_file_is_excluded
      every TRACKED file under an evidence home (EVIDENCE_HOMES) is neither export-ignored (`git check-attr`) nor
      matched by .gitignore (`git check-ignore --no-index`, which reads the rules even for a tracked file)
  test_export_ignore_rules_are_only_the_allowed_exclusions
      .gitattributes holds no export-ignore rule but ALLOWED_EXCLUSIONS (the measurement boards under bench/results/,
      the Mamba fixtures and one build-coverage file: Andrew's decision of 2026-12-23), so a new rule cannot take
      evidence out of the archive without this test changing with it
  test_the_paper_map_matches_the_tree
      docs/verification/paper_evidence.tsv, the map of every experiment and verification claim of the paper
      (docs/verification/PAPER_EVIDENCE.md): every test_ref path is tracked (and its :line inside the file); a
      `recorded` row's evidence paths are all tracked and in the archive, a `partly recorded` row's at least one; a
      `not recorded` or `outside repository` row's evidence path does NOT exist yet (else the map is stale) and is
      neither ignored nor export-ignored (so the record, once written, lands in the archive); an `excluded` row's
      evidence is export-ignored (the measurements). So the map cannot go stale silently.
  test_the_model_import_lanes_are_real_tests_with_fault_arms
      every lane of THE MODEL-IMPORT LANES the `main` tier's verify smoke runs (src/capi/tests/smoke_verify.h
      SMOKE_MODEL_IMPORT_LANES, read by tools/ops/verdict_table.py smoke_model_lanes) is a verify test of the index and
      is named by at least one fault arm of tools/identity_lanes/coverage_sabotage.tsv (through the one fault runner's
      readers, tools/ops/native_fault_runner.py), on both columns.

Reads the git index and files only: no build, no library, no verify. Run with the tool tests (tools/run_tool_tests.sh).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import native_fault_runner as NFR  # noqa: E402
import verdict_table as VT  # noqa: E402

#: THE EVIDENCE HOMES (lane w621; docs/plans/OPEN_WORK_0.9.2.md C3): where the repository keeps evidence the paper or a
#: release cites. Each is in the release archive whole.
EVIDENCE_HOMES = (
    "docs/verification/",
    "docs/tests/latest/",
    "src/core/verify_references/",
    "experiments/removed/",
    "experiments/tombstones/",
    "python_capi/mojolearn_capi/models/",
    "verification/",
    "tests/native/fixtures/release_references/",
    "docs/measurements/",
)

#: THE ONLY EXPORT-IGNORE RULES (Andrew, 2026-12-23: measurements and fixtures do not go into the archive). A rule
#: added to .gitattributes that is not here fails test_export_ignore_rules_are_only_the_allowed_exclusions.
ALLOWED_EXCLUSIONS = {
    "/bench/results/*": "the measurement boards (Andrew, 2026-12-23: measurements are not in the archive)",
    "/src/checks/native_tests/fixtures/mamba/**": "the Mamba test fixtures (60 MB; fixtures, not evidence)",
    "/experiments/six_lane_integration/build_coverage.json": "a build-coverage listing (no claim reads it)",
}

MAP = ROOT / "docs" / "verification" / "paper_evidence.tsv"
COLUMNS = ["id", "claim", "paper_ref", "release", "kind", "test", "test_ref", "evidence", "state", "todo"]
STATES = {"recorded", "partly recorded", "not recorded", "outside repository", "excluded"}
SMOKE_SOURCE = ROOT / "src" / "capi" / "tests" / "smoke_verify.h"
INDEX = ROOT / "python_capi" / "mojolearn_capi" / "models" / "verify_index.rows"
ARMS = ROOT / "tools" / "identity_lanes" / "coverage_sabotage.tsv"


def _git(*args: str, stdin: str | None = None) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), *args], input=stdin, capture_output=True, text=True)
    assert r.returncode in (0, 1), f"git {' '.join(args)}: {r.stderr.strip()}"
    return r.stdout


def tracked(paths=()) -> list[str]:
    return [p for p in _git("ls-files", "-z", "--", *paths).split("\0") if p]


def export_ignored(paths: list[str]) -> list[str]:
    """The PATHS (tracked or not) whose export-ignore attribute is set."""
    if not paths:
        return []
    out = _git("check-attr", "-z", "--stdin", "export-ignore", stdin="\0".join(paths) + "\0").split("\0")
    # -z: path NUL attribute NUL value NUL, repeated
    return [out[i] for i in range(0, len(out) - 2, 3) if out[i + 2] == "set"]


def git_ignored(paths: list[str]) -> list[str]:
    """The PATHS a .gitignore rule ignores, tracked or not (--no-index: the rules, not the index)."""
    if not paths:
        return []
    return [p for p in _git("check-ignore", "--no-index", "-z", "--stdin", stdin="\0".join(paths) + "\0").split("\0")
            if p]


def export_rules(text: str) -> list[str]:
    """The patterns of .gitattributes TEXT that SET export-ignore (a `-export-ignore` negation is not one)."""
    rules = []
    for line in text.splitlines():
        words = line.split("#", 1)[0].split()
        if len(words) >= 2 and "export-ignore" in words[1:]:
            rules.append(words[0])
    return rules


def map_rows(text: str) -> list[dict]:
    """The map's rows ({column: cell}) of TEXT: `#` lines are comments, the first other line is the header."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    assert lines and lines[0].split("\t") == COLUMNS, f"the map's header is not {COLUMNS}"
    rows = []
    for n, ln in enumerate(lines[1:], 2):
        cells = ln.split("\t")
        assert len(cells) == len(COLUMNS), f"map row {n} has {len(cells)} cells, not {len(COLUMNS)}: {ln[:80]}"
        rows.append(dict(zip(COLUMNS, cells)))
    return rows


def ref_paths(cell: str) -> list[tuple[str, int | None]]:
    """[(path, line or None)] of a test_ref or evidence cell: `; ` separated, `-` none, `#detail` dropped."""
    out = []
    for piece in cell.split(";"):
        piece = piece.strip().split("#", 1)[0].strip()
        if not piece or piece == "-":
            continue
        m = re.match(r"^(.*?):(\d+)$", piece)
        out.append((m.group(1), int(m.group(2))) if m else (piece, None))
    return out


def map_problems(rows: list[dict], tracked_set: set[str], exists, ignored, excluded) -> list[str]:
    """Every way the map ROWS disagree with the tree (test_the_paper_map_matches_the_tree): TRACKED_SET the tracked
    files; EXISTS(path) whether a path is on disk; IGNORED(paths) / EXCLUDED(paths) the paths git-ignored /
    export-ignored."""
    problems = []
    seen = set()

    def is_tracked(p):
        return p in tracked_set or any(t.startswith(p.rstrip("/") + "/") for t in tracked_set)

    for r in rows:
        rid, state = r["id"], r["state"]
        if rid in seen:
            problems.append(f"{rid}: id given twice")
        seen.add(rid)
        if state not in STATES:
            problems.append(f"{rid}: state {state!r} is not one of {sorted(STATES)}")
            continue
        for p, line in ref_paths(r["test_ref"]):
            if not is_tracked(p):
                problems.append(f"{rid}: test_ref {p} is not a tracked file")
            elif line is not None and line < 1:
                problems.append(f"{rid}: test_ref {p}:{line} is no line")
            elif line is not None and (ROOT / p).is_file():
                count = (ROOT / p).read_bytes().count(b"\n") + 1
                if line > count:
                    problems.append(f"{rid}: test_ref {p}:{line} is past its {count} lines")
        evidence = [p for p, _ in ref_paths(r["evidence"])]
        if not evidence and state != "excluded":
            problems.append(f"{rid}: names no evidence path")
        present = [p for p in evidence if is_tracked(p)]
        if state == "recorded" and len(present) != len(evidence):
            problems.append(f"{rid}: recorded, but not tracked: {sorted(set(evidence) - set(present))}")
        if state == "partly recorded" and not present:
            problems.append(f"{rid}: partly recorded, but none of its evidence is tracked")
        if state in ("not recorded", "outside repository"):
            stale = [p for p in evidence if exists(p) or is_tracked(p)]
            if stale:
                problems.append(f"{rid}: {state}, but {stale} exists: update the map's state")
        if state == "excluded":
            if [p for p in evidence if p not in excluded(evidence)]:
                problems.append(f"{rid}: excluded, but its evidence is in the archive: {evidence}")
            continue
        # the evidence that is, or will be, in the archive: never ignored, never export-ignored
        for p in ignored(evidence):
            problems.append(f"{rid}: evidence {p} is git-ignored: it can never be committed")
        for p in excluded(evidence):
            problems.append(f"{rid}: evidence {p} is export-ignored: the release archive (and Zenodo) leaves it out")
    return problems


def test_no_evidence_home_file_is_excluded():
    files = tracked(EVIDENCE_HOMES)
    assert len(files) > 1000, "the evidence homes hold fewer files than the tree has (a wrong checkout?)"
    assert export_ignored(files) == []
    assert git_ignored(files) == []


def test_export_ignore_rules_are_only_the_allowed_exclusions():
    rules = export_rules((ROOT / ".gitattributes").read_text())
    assert sorted(set(rules) - set(ALLOWED_EXCLUSIONS)) == []
    # every allowed exclusion is outside every evidence home
    assert [r for r in ALLOWED_EXCLUSIONS if any(r.lstrip("/").startswith(h) for h in EVIDENCE_HOMES)] == []


def test_the_paper_map_matches_the_tree():
    rows = map_rows(MAP.read_text())
    assert len(rows) >= 30
    files = set(tracked())

    def exists(p):
        return (ROOT / p).exists()

    def ignored(paths):
        return git_ignored(paths)

    def excluded(paths):
        # a directory's own rule (bench/results/*) is read on a file inside it
        probe = {p: (p.rstrip("/") + "/x" if p.endswith("/") else p) for p in paths}
        hit = set(export_ignored(list(probe.values())))
        return [p for p, q in probe.items() if q in hit]

    assert map_problems(rows, files, exists, ignored, excluded) == []


def test_the_model_import_lanes_are_real_tests_with_fault_arms():
    lanes = VT.smoke_model_lanes(SMOKE_SOURCE.read_text())
    assert len(lanes) >= 40 and len(set(lanes)) == len(lanes)
    names = {ln.strip() for ln in INDEX.read_text(errors="replace").splitlines() if ln.startswith("identity.")}
    assert sorted(set(lanes) - names) == []
    mapping = NFR.lane_map()
    armed = {"cpu": set(), "gpu": set()}
    for _n, _arm, _patch, side, words in NFR.arm_rows(ARMS.read_text()):
        for column in side.split("+"):
            if column in armed:
                armed[column].update(NFR.core_lanes_of(words, mapping))
    assert {c: sorted(set(lanes) - armed[c]) for c in armed if set(lanes) - armed[c]} == {}


# ---- planted cases: each rule fails on what it is for ------------------------------------------------------------

def test_planted_export_rules():
    text = ("/bench/results/* export-ignore\n/bench/results/keep -export-ignore\n# /x export-ignore\n"
            "/docs/tests/latest/** export-ignore\n/a.json linguist-generated=true\n")
    assert export_rules(text) == ["/bench/results/*", "/docs/tests/latest/**"]


def test_planted_map_problems():
    head = "\t".join(COLUMNS)
    def row(i, state, test_ref, evidence):
        return "\t".join([i, "c", "paper/p.tex:1", "0.9.1", "k", "t", test_ref, evidence, state, "-"])
    text = "\n".join(["# comment", head,
                      row("A", "recorded", "t.py:2", "e/one.json; e/two.json"),
                      row("B", "not recorded", "-", "e/one.json"),
                      row("C", "partly recorded", "missing.py", "e/none.json"),
                      row("D", "excluded", "-", "bench/results/"),
                      row("E", "recorded", "t.py:99", "e/ign.json"),
                      row("A", "bogus", "-", "e/one.json")])
    rows = map_rows(text)
    files = {"t.py", "e/one.json", "e/ign.json", "bench/results/x.json"}
    problems = map_problems(rows, files, exists=lambda p: p in files, ignored=lambda ps: [p for p in ps if "ign" in p],
                            excluded=lambda ps: [p for p in ps if p.startswith("bench/results")])
    text_of = "\n".join(problems)
    assert "A: recorded, but not tracked: ['e/two.json']" in text_of
    assert "B: not recorded, but ['e/one.json'] exists" in text_of
    assert "C: test_ref missing.py is not a tracked file" in text_of
    assert "C: partly recorded, but none of its evidence is tracked" in text_of
    assert "E: evidence e/ign.json is git-ignored" in text_of
    assert "A: id given twice" in text_of and "state 'bogus'" in text_of
    assert not any(p.startswith("D:") for p in problems)


def test_planted_smoke_lanes():
    src = 'x\nstatic const char SMOKE_MODEL_IMPORT_LANES[] =\n    "identity.a,"\n    "identity.b";\nint y;\n'
    assert VT.smoke_model_lanes(src) == ["identity.a", "identity.b"]
    assert VT.smoke_model_lanes("no list here") == []
