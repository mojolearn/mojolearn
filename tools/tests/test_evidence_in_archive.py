# SPDX-License-Identifier: Apache-2.0
"""THE EVIDENCE IS IN THE RELEASE ARCHIVE (lane w621, 2026-12-23; Andrew: "I want whatever is mentioned there [the MLSys
paper] to be in the commit and in the zenodo archive"; "the measurements NO they do NOT go. fixtures no they do not
go").

Zenodo archives the GitHub release's source archive (`git archive`), which leaves out every path whose export-ignore
attribute is set, AND everything under a DIRECTORY whose export-ignore is set (git archive checks each directory it
walks and skips the whole subtree: `/docs/tests/* export-ignore` drops docs/tests/latest/ while `git check-attr` on a
file inside it answers "unspecified", because an attribute pattern never matches the files below the directory it
names). A git-ignored file is never committed at all. These tests fail when evidence can fall out of the archive
silently:

  test_no_evidence_home_file_is_excluded
      every TRACKED file under an evidence home (EVIDENCE_HOMES) is in the archive (`archive_excluded`: neither the
      file nor any directory above it is export-ignored, `git check-attr`, the `-export-ignore` un-set form and pattern
      order as git reads them) and is not matched by .gitignore (`git check-ignore --no-index`, which reads the rules
      even for a tracked file, a parent directory's rule included)
  test_export_ignore_rules_are_only_the_allowed_exclusions
      the root .gitattributes holds no export-ignore rule but ALLOWED_EXCLUSIONS (the measurement boards under
      bench/results/, the Mamba fixtures and one build-coverage file: Andrew's decision of 2026-12-23), and no other
      tracked .gitattributes holds any, so a new rule cannot take evidence out of the archive without this test
      changing with it
  test_the_paper_map_matches_the_tree
      docs/verification/paper_evidence.tsv, the map of every experiment and verification claim of the paper
      (docs/verification/PAPER_EVIDENCE.md): every test_ref path is tracked (and its :line inside the file); a
      `recorded` row's evidence paths are all tracked and in the archive, a `partly recorded` row's at least one; a
      tracked evidence path's "#<detail>" is in the file (a verdict table row `<kind> <name>`, a reference
      `<key>` with a recorded digest); a `not recorded` or `outside repository` row's evidence path does NOT exist yet
      (else the map is stale) and is neither ignored nor out of the archive (so the record, once written, lands in the
      archive); an `excluded` row's evidence is out of the archive (the measurements). So the map cannot go stale
      silently.
  test_the_model_import_lanes_are_real_tests_with_fault_arms
      every lane of THE MODEL-IMPORT LANES the `main` tier's verify smoke runs (the data file
      src/capi/tests/verify_smoke_lanes.txt, read by the C runner and by tools/ops/verdict_table.py smoke_model_lanes)
      is a verify test of the index and is named by at least one fault arm of tools/identity_lanes/coverage_sabotage.tsv
      (through the one fault runner's readers, tools/ops/native_fault_runner.py), on both columns.
  test_planted_*
      each rule against what it is for, in a scratch git repository (a new export-ignore rule over an evidence home,
      a directory rule, a nested .gitattributes, a .gitignore rule and its negation, the `-export-ignore` un-set form,
      a map row whose file is gone, a stale `not recorded` row, a lane with no arm).

Reads the git index and files only (the planted cases make a scratch repository with `git init`): no build, no
library, no verify, no network. Run with the tool tests (tools/run_tool_tests.sh).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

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
)
# (audit w621a: docs/measurements/ is not an evidence home: it holds measurements, which Andrew decided on 2026-12-23
# are not archive evidence, and four of its tracked files, docs/measurements/latest/auto/*.json, match the .gitignore
# rule /docs/measurements/latest/auto/ (tools/retain_run_summary.py rebuilds them), so the lane's list made
# test_no_evidence_home_file_is_excluded fail at its own head. Whether docs/measurements/ leaves the archive is
# Andrew's: docs/verification/PAPER_EVIDENCE.md, "For Andrew".)

#: THE ONLY EXPORT-IGNORE RULES, all in the root .gitattributes (Andrew, 2026-12-23: measurements and fixtures do not
#: go into the archive). A rule added that is not here fails test_export_ignore_rules_are_only_the_allowed_exclusions.
ALLOWED_EXCLUSIONS = {
    "/bench/results/*": "the measurement boards (Andrew, 2026-12-23: measurements are not in the archive)",
    "/src/checks/native_tests/fixtures/mamba/**": "the Mamba test fixtures (60 MB; fixtures, not evidence)",
    "/experiments/six_lane_integration/build_coverage.json": "a build-coverage listing (no claim reads it)",
}

MAP = ROOT / "docs" / "verification" / "paper_evidence.tsv"
COLUMNS = ["id", "claim", "paper_ref", "release", "kind", "test", "test_ref", "evidence", "state", "todo"]
STATES = {"recorded", "partly recorded", "not recorded", "outside repository", "excluded"}
SMOKE_LANES = ROOT / VT.SMOKE_LANES_SOURCE
INDEX = ROOT / "python_capi" / "mojolearn_capi" / "models" / "verify_index.rows"
ARMS = ROOT / "tools" / "identity_lanes" / "coverage_sabotage.tsv"


def _git(*args: str, stdin: str | None = None, root: Path = ROOT) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True, text=True)
    assert r.returncode in (0, 1), f"git {' '.join(args)}: {r.stderr.strip()}"
    return r.stdout


def tracked(paths=(), root: Path = ROOT) -> list[str]:
    return [p for p in _git("ls-files", "-z", "--", *paths, root=root).split("\0") if p]


def export_ignored(paths: list[str], root: Path = ROOT) -> list[str]:
    """The PATHS (files or directories, tracked or not) whose OWN export-ignore attribute is set (`git check-attr`:
    pattern order, the `-export-ignore` un-set form and every .gitattributes of the tree as git reads them)."""
    if not paths:
        return []
    out = _git("check-attr", "-z", "--stdin", "export-ignore", stdin="\0".join(paths) + "\0", root=root).split("\0")
    # -z: path NUL attribute NUL value NUL, repeated
    return [out[i] for i in range(0, len(out) - 2, 3) if out[i + 2] == "set"]


def ancestors(path: str) -> list[str]:
    """The directories above PATH, outermost first (`a/b/c.json` -> a, a/b)."""
    parts = path.rstrip("/").split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def archive_excluded(paths: list[str], root: Path = ROOT) -> list[str]:
    """The PATHS `git archive` leaves out: the path itself or a directory above it has export-ignore set (git archive
    skips an export-ignored directory's whole subtree). A PATH ending in `/` is a directory: it is out when the files
    in it are (probed as `<dir>/x`, so a `<dir>/*` rule counts). One `git check-attr` for all of them."""
    probe = {p: (p.rstrip("/") + "/x" if p.endswith("/") else p) for p in paths}
    asked = sorted({q for q in probe.values()} | {a for q in probe.values() for a in ancestors(q)})
    hit = set(export_ignored(asked, root))
    return [p for p, q in probe.items() if q in hit or any(a in hit for a in ancestors(q))]


def git_ignored(paths: list[str], root: Path = ROOT) -> list[str]:
    """The PATHS a .gitignore rule ignores, tracked or not (--no-index: the rules, not the index; a rule ignoring a
    parent directory counts, a later `!` negation un-ignores as git reads it)."""
    if not paths:
        return []
    return [p for p in _git("check-ignore", "--no-index", "-z", "--stdin", stdin="\0".join(paths) + "\0",
                            root=root).split("\0") if p]


def export_rules(text: str) -> list[str]:
    """The patterns of .gitattributes TEXT that SET export-ignore (a `-export-ignore` un-set or `!export-ignore`
    unspecify is not one; `[attr]` macro lines are refused: they could set it by another name)."""
    rules = []
    for line in text.splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        assert not words[0].startswith("[attr]"), f"a .gitattributes macro ({line.strip()}): name its attributes"
        if len(words) >= 2 and "export-ignore" in words[1:]:
            rules.append(words[0])
    return rules


def attribute_rules(root: Path = ROOT) -> dict[str, list[str]]:
    """{tracked .gitattributes path: its export-ignore rules} of the tree at ROOT."""
    files = [p for p in tracked(root=root) if p == ".gitattributes" or p.endswith("/.gitattributes")]
    return {p: export_rules((root / p).read_text(errors="replace")) for p in files}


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


def ref_items(cell: str) -> list[tuple[str, int | None, str]]:
    """[(path, line or None, detail or "")] of a test_ref or evidence cell: `; ` separated, `-` none."""
    out = []
    for piece in cell.split(";"):
        path, _, detail = piece.strip().partition("#")
        path = path.strip()
        if not path or path == "-":
            continue
        m = re.match(r"^(.*?):(\d+)$", path)
        out.append((m.group(1), int(m.group(2)), detail.strip()) if m else (path, None, detail.strip()))
    return out


def ref_paths(cell: str) -> list[tuple[str, int | None]]:
    """[(path, line or None)] of a cell (ref_items without the details)."""
    return [(p, line) for p, line, _d in ref_items(cell)]


def detail_found(path: str, detail: str, read) -> bool:
    """Whether DETAIL is in the file PATH (READ(path) its text, None when unreadable or compressed): a verdict table's
    `<kind> <name>` is a row of it; a JSON reference file's `<key>` holds a recorded digest; any other text appears."""
    text = read(path)
    if text is None:
        return False
    if path.endswith(".tsv") and " " in detail:
        kind, name = detail.split(" ", 1)
        return any(ln.startswith(f"{kind}\t{name}\t") for ln in text.splitlines())
    if path.endswith(".json"):
        return re.search(r'"' + re.escape(detail) + r'"\s*:\s*"[0-9a-f]{16,}"', text) is not None
    return detail in text


def map_problems(rows: list[dict], tracked_set: set[str], exists, ignored, excluded, read=None) -> list[str]:
    """Every way the map ROWS disagree with the tree (test_the_paper_map_matches_the_tree): TRACKED_SET the tracked
    files; EXISTS(path) whether a path is on disk; IGNORED(paths) / EXCLUDED(paths) the paths git-ignored / out of the
    archive; READ(path) a tracked file's text (None: no detail is checked)."""
    problems = []
    seen = set()
    dirs = {a for t in tracked_set for a in ancestors(t)}

    def is_tracked(p):
        return p in tracked_set or p.rstrip("/") in dirs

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
        items = ref_items(r["evidence"])
        evidence = [p for p, _l, _d in items]
        if not evidence and state != "excluded":
            problems.append(f"{rid}: names no evidence path")
        present = [p for p in evidence if is_tracked(p)]
        if state == "recorded" and len(present) != len(evidence):
            problems.append(f"{rid}: recorded, but not tracked: {sorted(set(evidence) - set(present))}")
        if state == "partly recorded" and not present:
            problems.append(f"{rid}: partly recorded, but none of its evidence is tracked")
        if read is not None and state in ("recorded", "partly recorded"):
            for p, _l, d in items:
                if d and p in tracked_set and not detail_found(p, d, read):
                    problems.append(f"{rid}: evidence {p} holds no {d!r}")
        if state in ("not recorded", "outside repository"):
            stale = [p for p in evidence if exists(p) or is_tracked(p)]
            if stale:
                problems.append(f"{rid}: {state}, but {stale} exists: update the map's state")
        if state == "excluded":
            if [p for p in evidence if p not in excluded(evidence)]:
                problems.append(f"{rid}: excluded, but its evidence is in the archive: {evidence}")
            continue
        # the evidence that is, or will be, in the archive: never ignored, never out of the archive
        for p in ignored(evidence):
            problems.append(f"{rid}: evidence {p} is git-ignored: it can never be committed")
        for p in excluded(evidence):
            problems.append(f"{rid}: evidence {p} is export-ignored: the release archive (and Zenodo) leaves it out")
    return problems


def _read(p: str) -> str | None:
    if p.endswith(".gz"):
        return None
    try:
        return (ROOT / p).read_text(errors="replace")
    except OSError:
        return None


def test_no_evidence_home_file_is_excluded():
    files = tracked(EVIDENCE_HOMES)
    assert len(files) > 1000, "the evidence homes hold fewer files than the tree has (a wrong checkout?)"
    assert archive_excluded(files) == []
    assert git_ignored(files) == []


def test_export_ignore_rules_are_only_the_allowed_exclusions():
    rules = attribute_rules()
    assert sorted(set(rules.get(".gitattributes", [])) - set(ALLOWED_EXCLUSIONS)) == []
    assert {p: r for p, r in rules.items() if p != ".gitattributes" and r} == {}
    # every allowed exclusion is outside every evidence home, and no evidence home sits below one
    for r in ALLOWED_EXCLUSIONS:
        stem = r.lstrip("/").split("*", 1)[0]
        assert not [h for h in EVIDENCE_HOMES if stem.startswith(h) or h.startswith(stem)], r


def test_the_paper_map_matches_the_tree():
    rows = map_rows(MAP.read_text())
    assert len(rows) >= 30
    files = set(tracked())

    def exists(p):
        return (ROOT / p).exists()

    assert map_problems(rows, files, exists, git_ignored, archive_excluded, _read) == []


def test_the_model_import_lanes_are_real_tests_with_fault_arms():
    lanes = VT.smoke_model_lanes(SMOKE_LANES.read_text())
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

def _scratch(tmp_path: Path, files: dict) -> Path:
    """A scratch git repository at TMP_PATH holding FILES ({path: text}), every file tracked."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for p, text in files.items():
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text(text)
    subprocess.run(["git", "-C", str(repo), "add", "-f", "-A"], check=True)
    return repo


def test_planted_export_rules():
    text = ("/bench/results/* export-ignore\n/bench/results/keep -export-ignore\n# /x export-ignore\n"
            "/docs/tests/latest/** export-ignore\n/a.json linguist-generated=true\n/b !export-ignore\n")
    assert export_rules(text) == ["/bench/results/*", "/docs/tests/latest/**"]
    with pytest.raises(AssertionError, match="gitattributes macro"):
        export_rules("[attr]drop export-ignore\n")


def test_planted_archive_semantics(tmp_path):
    files = {"docs/tests/latest/verdicts.tsv": "x\n", "docs/verification/a.json": "{}\n",
             "bench/results/board/b.json": "{}\n", "bench/results/release089/c.json": "{}\n",
             "src/core/verify_references/d.json": "{}\n", "src/core/verify_references/keep.json": "{}\n",
             ".gitattributes": ("/bench/results/* export-ignore\n/bench/results/release089 -export-ignore\n"
                                "/docs/tests/* export-ignore\n"),
             "src/.gitattributes": "core/verify_references/d.json export-ignore\n",
             ".gitignore": "docs/verification/*\n!docs/verification/b.json\n/bench/\n"}
    repo = _scratch(tmp_path, files)
    # a DIRECTORY rule: check-attr on the file says nothing, the archive drops it all the same
    assert export_ignored(["docs/tests/latest/verdicts.tsv"], repo) == []
    out = archive_excluded(["docs/tests/latest/verdicts.tsv", "bench/results/board/b.json",
                            "bench/results/release089/c.json", "src/core/verify_references/d.json",
                            "src/core/verify_references/keep.json", "bench/results/", "docs/verification/a.json"],
                           repo)
    assert out == ["docs/tests/latest/verdicts.tsv", "bench/results/board/b.json",
                   "src/core/verify_references/d.json", "bench/results/"]   # release089 un-set: in the archive
    rules = attribute_rules(repo)
    assert rules["src/.gitattributes"] == ["core/verify_references/d.json"]     # a nested file's rule is seen
    # a .gitignore rule, its `!` negation, and a rule over a parent directory (a tracked file under it counts)
    assert git_ignored(["docs/verification/a.json", "docs/verification/b.json", "docs/tests/latest/verdicts.tsv",
                        "bench/results/board/b.json"], repo) == ["docs/verification/a.json", "bench/results/board/b.json"]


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
                      row("F", "recorded", "-", "v.tsv#native good; v.tsv#native gone; r.json#estimator:x; "
                                              "r.json#estimator:empty"),
                      row("A", "bogus", "-", "e/one.json")])
    rows = map_rows(text)
    files = {"t.py", "e/one.json", "e/ign.json", "bench/results/x.json", "v.tsv", "r.json"}
    texts = {"v.tsv": "kind\tname\nnative\tgood\tpassed\n", "r.json": '{"estimator:x": "' + "ab" * 32 + '", '
             '"estimator:empty": ""}'}
    problems = map_problems(rows, files, exists=lambda p: p in files, ignored=lambda ps: [p for p in ps if "ign" in p],
                            excluded=lambda ps: [p for p in ps if p.startswith("bench/results")], read=texts.get)
    text_of = "\n".join(problems)
    assert "A: recorded, but not tracked: ['e/two.json']" in text_of
    assert "B: not recorded, but ['e/one.json'] exists" in text_of
    assert "C: test_ref missing.py is not a tracked file" in text_of
    assert "C: partly recorded, but none of its evidence is tracked" in text_of
    assert "E: evidence e/ign.json is git-ignored" in text_of
    assert "A: id given twice" in text_of and "state 'bogus'" in text_of
    assert "F: evidence v.tsv holds no 'native gone'" in text_of and "'native good'" not in text_of
    assert "F: evidence r.json holds no 'estimator:empty'" in text_of and "'estimator:x'" not in text_of
    assert not any(p.startswith("D:") for p in problems)


def test_planted_smoke_lanes_and_arms():
    text = "# the list\nidentity.a\n\n  identity.b \n#identity.c\n"
    assert VT.smoke_model_lanes(text) == ["identity.a", "identity.b"]
    assert VT.smoke_model_lanes("") == []
    arms = "arm-1\tp.patch\tcapi\tcpu+gpu\tcore:identity.a\twhy\narm-2\tq.patch\tcapi\tcpu\tcore:identity.b\twhy\n"
    armed = {"cpu": set(), "gpu": set()}
    for _n, _arm, _patch, side, words in NFR.arm_rows(arms):
        for column in side.split("+"):
            armed[column].update(NFR.core_lanes_of(words, {}))
    lanes = VT.smoke_model_lanes(text)
    assert {c: sorted(set(lanes) - armed[c]) for c in armed if set(lanes) - armed[c]} == {"gpu": ["identity.b"]}
