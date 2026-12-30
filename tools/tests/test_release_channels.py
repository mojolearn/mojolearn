# SPDX-License-Identifier: Apache-2.0
"""Distribution is decoupled from verification (lane w506, 2026-12-19): the table of what each channel can refuse
(tools/ops/release_channels.py), the seal every channel publishes from (tools/ops/release_seal.py), the one readiness
gate and the channel ref (tools/release_tool/channels.py), and the proof that an unchanged release compiles and
verifies nothing (tools/release_tool/unchanged.py). Nothing runs and no index is asked: sizes, answers and plans are
written by hand."""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import release_capi as RC  # noqa: E402
import release_channels as RCH  # noqa: E402
import release_seal as SEAL  # noqa: E402
from release_tool import channels as CH  # noqa: E402
from release_tool import unchanged as UN  # noqa: E402

VERSION, COMMIT = "0.9.2", "d" * 40
MIB = 1024 * 1024
WHEELS = ["mojolearn_core-0.9.2-py3-none-manylinux_2_35_x86_64.whl",
          "mojolearn_nvidia-0.9.2-py3-none-manylinux_2_35_x86_64.whl",
          "mojolearn_amd-0.9.2-py3-none-manylinux_2_35_x86_64.whl",
          "mojolearn-0.9.2-py3-none-manylinux_2_35_x86_64.whl",
          "mojolearn-0.9.2-py3-none-macosx_15_0_arm64.whl"]
#: the sizes of 2026-12-19, in bytes: the two wheels TestPyPI refused
SIZES = dict(zip(WHEELS, (60 * MIB, 235 * MIB, 156 * MIB, 1 * MIB, 240 * MIB)))


def _free(req):
    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, None)


# ---------------------------------------------------------------- what a channel can refuse
def test_each_index_has_its_own_file_limit_and_says_what_to_ask_for():
    assert RCH.project_of(WHEELS[1]) == "mojolearn-nvidia" and RCH.version_of(WHEELS[1]) == "0.9.2"
    assert RCH.project_of("mojolearn-sys-0.9.2.crate") == "mojolearn-sys"
    assert RCH.version_of("mojolearn-sys-0.9.2.crate") == "0.9.2"
    # PyPI: the grants of packaging/pypi_limits.json; a project without one has the default
    assert RCH.limit("pypi", "mojolearn-nvidia")[0] == 250 * MIB and "12539" in RCH.limit("pypi", "mojolearn-nvidia")[1]
    assert RCH.limit("pypi", "mojolearn-core")[0] == 100 * MIB
    # TestPyPI: 100 MiB for every project, whatever PyPI granted; crates.io: 10 MiB
    assert RCH.limit("testpypi", "mojolearn-nvidia")[0] == 100 * MIB and RCH.limit("crates.io", "mojolearn")[0] == 10 * MIB
    assert RCH.size_problems("pypi", WHEELS, sizes=SIZES) == []
    late = RCH.size_problems("testpypi", WHEELS, sizes=SIZES)
    assert [ln.split(" is ")[0] for ln in late] == sorted(n for n in WHEELS if SIZES[n] > 100 * MIB)
    assert all("ask TestPyPI" in ln and "for a limit of" in ln for ln in late)
    grown = dict(SIZES, **{WHEELS[0]: 120 * MIB})
    assert RCH.size_problems("pypi", WHEELS, sizes=grown) == [
        "%s is 120 MiB, over 100 MiB for mojolearn-core (PyPI's default file limit, 100 MiB): ask PyPI (an issue at "
        "github.com/pypi/support, \"File limit request\") for a limit of 125 MiB for mojolearn-core" % WHEELS[0]]
    with pytest.raises(ValueError):
        RCH.limit("conda", "mojolearn")


def test_the_import_jobs_runners_come_from_the_wheels_platform_tags():
    """2026-12-19: the import jobs ran on macos-15 for a wheel tagged macosx_26_0: "No matching distribution"."""
    assert RCH.runners(WHEELS) == (["ubuntu-latest", "macos-15", "macos-26"], [])
    at26 = [WHEELS[0], "mojolearn-0.9.1-py3-none-macosx_26_0_arm64.whl"]
    assert RCH.runners(at26) == (["ubuntu-latest", "macos-26"], [])            # never a macos-15 runner
    assert RCH.macos_runners(["mojolearn-0.9.2-py3-none-macosx_11_0_arm64.whl"])[0] == ["macos-15", "macos-26"]
    labels, problems = RCH.macos_runners(["mojolearn-0.9.2-py3-none-macosx_27_0_arm64.whl"])
    assert labels == [] and "no import job can install it" in problems[0]
    text = (ROOT / ".github" / "workflows" / "release-provenance.yml").read_text()
    assert "os: ${{ fromJSON(needs.candidate.outputs.runners) }}" in text
    assert "python3 tools/ops/release_channels.py runners --dist dist" in text


def _macos_label_problems(texts):
    """What the workflows {name: text} say of GitHub's macOS runners that MACOS_RUNNERS does not: a label that is not
    in the list (one GitHub removed, a larger one that is billed, `macos-latest`), and a guard that takes a list of
    labels other than the whole one or macos-15 alone (matlab-toolbox.yml)."""
    out = []
    known = list(RCH.MACOS_RUNNERS.values())
    for name, text in sorted(texts.items()):
        # (a runner's label has at least a digit or `latest` after the dash; `cpu-arm64-macos` and `macos-libs` are none)
        for label in sorted(set(re.findall(r"(?<![\w-])macos-(?:\d|latest)[\w-]*", text)) - set(known)):
            out.append("%s names %s" % (name, label))
        for guard in re.findall(r"^ *(macos-[\w|-]+)\) ;;$", text, re.M):
            if guard.split("|") not in (known, ["macos-15"]):
                out.append("%s takes %s" % (name, guard))
    return out


def test_every_workflows_macos_labels_are_the_one_list():
    """2026-11-02: GitHub removed macOS 14's runners; a job that asks for a label it does not have waits for ever."""
    texts = {p.name: p.read_text() for p in (ROOT / ".github" / "workflows").glob("*.yml")}
    assert _macos_label_problems(texts) == []
    assert "\n            %s) ;;\n" % "|".join(RCH.MACOS_RUNNERS.values()) in texts["cpu-column.yml"]
    # PLANTED: the removed label in a guard, a billed one, the moving one
    assert _macos_label_problems({"a.yml": "  macos-14|macos-15|macos-26) ;;\n"}) == [
        "a.yml names macos-14", "a.yml takes macos-14|macos-15|macos-26"]
    assert _macos_label_problems({"b.yml": "runs-on: macos-15-xlarge\nos: [macos-latest, macos-26]\n"}) == [
        "b.yml names macos-15-xlarge", "b.yml names macos-latest"]


def test_testpypi_leaves_out_what_is_over_its_limit_and_a_taken_version_is_said(tmp_path):
    upload = tmp_path / "upload"
    upload.mkdir()
    (upload / WHEELS[0]).write_bytes(b"x" * 10)
    big = upload / WHEELS[1]
    with open(big, "wb") as fh:
        fh.truncate(101 * MIB)                                                # a sparse file: no megabytes written
    said = []
    assert RCH.fit("testpypi", upload, out=said.append) == 1
    assert not big.exists() and (tmp_path / "skipped" / WHEELS[1]).is_file() and (upload / WHEELS[0]).is_file()
    assert len(said) == 1 and said[0].startswith("left out of testpypi (it is a rehearsal")

    class Held:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    assert RCH.taken("pypi", "mojolearn", "0.9.1", opener=lambda req: Held()) is True
    assert RCH.taken("pypi", "mojolearn", "0.9.2", opener=_free) is False

    def down(req):
        raise OSError("no route")
    assert RCH.taken("crates.io", "mojolearn", "0.9.2", opener=down) is None
    problems, unknown = RCH.taken_problems("pypi", WHEELS, opener=lambda req: Held())
    assert len(problems) == 4 and all("is already on pypi" in p for p in problems) and unknown == []
    assert RCH.taken_problems("pypi", WHEELS, opener=down) == ([], sorted(
        "%s 0.9.2 on pypi" % p for p in {"mojolearn", "mojolearn-core", "mojolearn-nvidia", "mojolearn-amd"}))


# ---------------------------------------------------------------- the seal
def _sealed(tmp_path):
    d = tmp_path / "candidate"
    d.mkdir()
    (d / WHEELS[0]).write_bytes(b"core wheel")
    (d / "verdicts.tsv").write_text("# table\n")
    files = {WHEELS[0]: SEAL.sha256_file(d / WHEELS[0])}
    evidence = {"verdicts.tsv": SEAL.sha256_file(d / "verdicts.tsv")}
    doc = SEAL.make(VERSION, COMMIT, COMMIT, files, {}, evidence, {},
                    dict(release_gate="passed", admission="ADMITTED", columns=["cpu", "cuda"], at="2026-12-19T18:00:00Z"))
    return d, SEAL.write(d / SEAL.SEAL, doc), doc


def test_a_channel_publishes_only_the_sealed_bytes(tmp_path):
    d, digest, doc = _sealed(tmp_path)
    assert SEAL.problems(d, digest) == ([], json.loads((d / SEAL.SEAL).read_text()))
    assert SEAL.main(["check", "--dir", str(d), "--seal-sha256", digest]) == 0
    assert any("not the" in p for p in SEAL.problems(d, "0" * 64)[0])             # another seal than the recorded one
    (d / WHEELS[0]).write_bytes(b"another wheel")
    assert any(p.startswith("%s is " % WHEELS[0]) and "the seal's is" in p for p in SEAL.problems(d, digest)[0])
    (d / WHEELS[0]).write_bytes(b"core wheel")
    (d / "verdicts.tsv").write_text("# a table written after the seal\n")
    assert any(p.startswith("verdicts.tsv is ") for p in SEAL.problems(d, digest)[0])
    (d / "verdicts.tsv").write_text("# table\n")
    (d / WHEELS[1]).write_bytes(b"a wheel nobody sealed")
    assert "%s is not named by the seal" % WHEELS[1] in SEAL.problems(d, digest)[0]
    (d / WHEELS[1]).unlink()
    (d / WHEELS[0]).unlink()
    assert "%s is named by the seal and is not here" % WHEELS[0] in SEAL.problems(d, digest)[0]
    # a seal file edited by hand no longer holds its own digest; a seal of a gate that did not pass publishes nothing
    edited = dict(doc, version="9.9.9")
    (d / SEAL.SEAL).write_text(json.dumps(edited))
    assert any("changed after it was written" in p for p in SEAL.problems(d)[0])
    red = SEAL.make(VERSION, COMMIT, COMMIT, {}, {}, {}, {}, dict(release_gate="passed", admission="DISAGREE"))
    SEAL.write(d / SEAL.SEAL, red)
    assert any("does not say the release gate passed" in p for p in SEAL.problems(d)[0])
    assert SEAL.problems(tmp_path / "nowhere")[0][0].startswith("no release-seal.json")


def test_the_publishing_workflow_runs_from_the_channel_ref_and_runs_no_gate():
    text = (ROOT / ".github" / "workflows" / "release-provenance.yml").read_text()
    body = text[text.index("\njobs:\n"):]
    assert 'test "$GITHUB_REF"' not in body and "verdict_table.py gate" not in body
    assert 'python3 tools/ops/release_seal.py check --dir dist --seal-sha256 "$SEAL_SHA256"' in body
    assert body.index("release_seal.py check") < body.index("pypa/gh-action-pypi-publish")
    assert "needs: [candidate, imports]" in body                     # the import jobs before the first upload
    assert body.count("skip-existing: true") == 3 and "skip-existing: false" not in body
    assert body.count("release_channels.py fit --index testpypi") == 3
    assert "release/*-channels" in text                              # the environment rule Andrew sets, said in the file


# ---------------------------------------------------------------- the channel ref, the gate, the hold
def _release(tmp_path, monkeypatch, **args):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    base = dict(version=VERSION, modes="", macos_libs="", publish="pypi", only="", redo="", retry="", plan=False,
                status=False, refreeze=False, record_all=False, crates=False, fast_pass=False)
    base.update(args)
    r = RC.Release(argparse.Namespace(**base))
    r.state["commit"] = COMMIT
    return r


def test_the_channel_ref_is_the_current_tooling_pushed_forward_only(tmp_path, monkeypatch):
    r = _release(tmp_path, monkeypatch)
    assert r.channel_ref == "release/0.9.2-channels"
    calls = []

    def git(*a, check=True):
        calls.append(a)
        if a[0] == "rev-parse":
            return "e" * 40
        if a[0] == "ls-remote":
            return "%s\trefs/heads/release/0.9.2-channels" % ("e" * 40)
        return ""
    monkeypatch.setattr(RC, "git", git)
    assert r.push_channel_ref() == "release/0.9.2-channels" and not any(a[0] == "push" for a in calls)

    def behind(*a, check=True):
        calls.append(a)
        return {"rev-parse": "f" * 40, "ls-remote": "%s\trefs/heads/x" % ("e" * 40)}.get(a[0], "")
    monkeypatch.setattr(RC, "git", behind)
    r.push_channel_ref()
    assert ("push", "-q", "origin", "%s:refs/heads/release/0.9.2-channels" % ("f" * 40)) in calls
    seen = []
    monkeypatch.setattr(RC, "run", lambda cmd, log, **kw: seen.append([str(c) for c in cmd]) or 0)
    monkeypatch.setattr(RC.time, "sleep", lambda s: None)
    log = tmp_path / "logs" / "x.log"
    log.parent.mkdir(parents=True)
    log.with_suffix(".list.log").write_text('[{"databaseId": 7}]')
    assert r.gh_run("release-provenance.yml", {"publish": "pypi"}, log) == "7"
    assert seen[0][:8] == ["gh", "workflow", "run", "release-provenance.yml", "--repo", RC.REPO, "--ref",
                           "release/0.9.2-channels"]


def test_nothing_is_published_until_every_channel_is_ready_or_held_by_name(tmp_path, monkeypatch):
    """Andrew, 2026-12-19: "we should test for every language first.... before releasing for any language"."""
    r = _release(tmp_path, monkeypatch)
    r.rel.mkdir(parents=True)
    rows = [("pypi", "each wheel against PyPI's file limit for its project", CH.GREEN, "5 wheels fit"),
            ("crates", "the version is free on crates.io", CH.RED, "mojolearn-sys 0.9.2 is already on crates.io"),
            ("julia", "install and forms", CH.GREEN, "docs/tests/latest/verdicts-install.tsv")]
    monkeypatch.setattr(RC.Release, "readiness", lambda self, opener=None: [
        (c, w, CH.HELD if c in self.held() and s == CH.RED else s, e) for c, w, s, e in rows])
    with pytest.raises(RC.Failed, match=r"nothing is published to any channel: 1 readiness row\(s\) are red: crates"):
        r.readiness_gate()
    assert r.state["readiness"]["red"] == 1 and (r.rel / CH.READINESS_FILE).is_file()
    assert "| crates | the version is free on crates.io | RED |" in (r.rel / CH.READINESS_FILE).read_text()
    r.args.hold = "crates"
    line = r.readiness_gate()
    assert line == "every channel is ready (2 rows green; held back: crates)"
    assert list(r.state["held"]) == ["crates"] and r.state["held"]["crates"].startswith("held back by --hold on ")
    # a held channel is published by no step, and --status says it is held and why
    r.args.crates = True
    r.state["steps"]["published"] = dict(status="done", line="x", publish="pypi")
    assert r.step_crates().startswith("skipped (held back: held back by --hold on ")
    assert any("held back" in ln and "crates" in ln for ln in RC.STATUS.lines(r))
    r.args.hold = "npm"
    r.state["held"] = {}
    with pytest.raises(RC.Failed, match="no such channel"):
        r.held()
    assert CH.CHANNELS.index("pypi") < CH.CHANNELS.index("crates") < CH.CHANNELS.index("homebrew") < CH.CHANNELS.index("julia")


def test_the_rows_read_from_the_candidates_files_are_the_rehearsals_and_the_gates():
    rows = CH.artifact_rows(WHEELS, VERSION, crates_bytes={"mojolearn-sys": 2 * MIB, "mojolearn": 11 * MIB},
                            opener=_free, sizes=SIZES)
    by = {(c, w): (s, e) for c, w, s, e in rows}
    assert by[("pypi", "each wheel against PyPI's file limit for its project")][0] == CH.GREEN
    assert by[("pypi", "a hosted runner for every platform tag (the import jobs)")] == (
        CH.GREEN, "import jobs on ubuntu-latest, macos-15, macos-26")
    assert by[("pypi", "the version is free on PyPI")][0] == CH.GREEN
    assert by[("crates", "the version is free on crates.io")][0] == CH.GREEN
    state, words = by[("crates", "each crate against crates.io's size limit")]
    assert state == CH.RED and words.startswith("mojolearn: its files are 11 MiB before packing")
    # TestPyPI is a rehearsal: its row is never red, and it says what it will leave out
    state, words = by[("testpypi", "a rehearsal only: what it will leave out")]
    assert state == CH.GREEN and WHEELS[1] in words and WHEELS[2] in words


def test_the_records_commit_is_julias_and_the_tags_go_on_it(tmp_path, monkeypatch):
    """Andrew, 2026-12-19: at 0.9.1 Julia's Artifacts.toml was written by hand after the tag, so the tag did not carry
    it. The tool makes one commit of exactly the records files right after the seal; the tags go on it; the evidence
    commit and main stay on the verified source, without any release's addresses. The R package has no file in it:
    it pins no release (the next test)."""
    r = _release(tmp_path, monkeypatch)
    assert r.records_branch == "release/0.9.2-records-" + COMMIT[:10]
    assert r.release_ref_commit() == COMMIT                          # no records commit: the frozen commit, as before
    r.state["records"] = dict(candidate=r.candidate_tag, commit="a" * 40, branch=r.records_branch)
    assert r.release_ref_commit() == "a" * 40 and r.records_commit() == "a" * 40      # made once per candidate
    assert CH.RECORDS_FILES == ("julia/Mojolearn.jl/Artifacts.toml", "julia/Mojolearn.jl/README.md")
    assert '"native_archive.py", "r"' not in RC.source() and "records-r.log" not in RC.source()
    # the Julia README gains the install from the repository at the top of its Install section, once
    readme = (ROOT / "julia" / "Mojolearn.jl" / "README.md").read_text()
    once = CH.julia_readme(readme, "mojolearn/mojolearn")
    mark = 'Pkg.add(url = "https://github.com/mojolearn/mojolearn", subdir = "julia/Mojolearn.jl")'
    assert once.count(mark) == 1 and once.index("## Install") < once.index(mark) < once.index("| `MOJOLEARN_LIB_DIR`")
    assert CH.julia_readme(once, "mojolearn/mojolearn") == once
    with pytest.raises(ValueError):
        CH.julia_readme("# no install section\n", "mojolearn/mojolearn")
    # the tags go on the records commit; the evidence commit is never put on top of it
    source = RC.source()
    assert "target = self.release_ref_commit()" in source and "RECORDS_FILES for p in changed" not in source
    record = source[source.index("    def record_and_tag(self):"):source.index("    def evidence_context(self):")]
    assert 'self.repo_git("reset", "-q", records)' not in record
    tail = (ROOT / ".github" / "workflows" / "release-tail.yml").read_text()
    assert 'rev = "v" * ENV["VERSION"]' in tail and "os: [ubuntu-latest, macos-15]" in tail
    assert 'gh release create "cran-$VERSION"' in tail and "R CMD check --as-cran" in tail
    # R-universe's registry is never written by a release: it names the R package's one branch (the next tests)
    assert "mojolearn.r-universe.dev" not in tail.split("\njobs:\n")[1]


def test_the_r_package_pins_no_release_and_is_published_only_when_it_changed(tmp_path, monkeypatch):
    """Andrew, 2026-12-19 (the way the R package 'torch' does it): the R package carries no checksum of a release; each
    release publishes a manifest the package reads. So r/mojolearn is published (R-universe, the CRAN tarball) only
    when it changed since the last publication, and the two lines that repeat the version do not count."""
    import r_package as RP
    assert RP.last_published(["cran-0.9.1", "cran-0.9.2", "cran-0.10.0", "cran-0.9.3", "v0.9.2", "cran-x"], "0.9.3") \
        == "0.9.2"
    assert RP.last_published(["cran-0.9.3"], "0.9.3") == "" and RP.last_published([], "0.9.3") == ""
    assert RP.last_published(["cran-0.9.2"], "0.9.3rc1") == "0.9.2"
    version_only = (
        "diff --git a/r/mojolearn/DESCRIPTION b/r/mojolearn/DESCRIPTION\nindex 1..2 100644\n"
        "--- a/r/mojolearn/DESCRIPTION\n+++ b/r/mojolearn/DESCRIPTION\n@@ -3 +3 @@\n-Version: 0.9.2\n+Version: 0.9.3\n"
        "diff --git a/r/mojolearn/R/estimators_generated.R b/r/mojolearn/R/estimators_generated.R\nindex 3..4 100644\n"
        "--- a/r/mojolearn/R/estimators_generated.R\n+++ b/r/mojolearn/R/estimators_generated.R\n@@ -734 +734 @@\n"
        '-.ml_package_version <- "0.9.2"\n+.ml_package_version <- "0.9.3"\n')
    assert RP.interface_changes(version_only) == [] and RP.interface_changes("") == []
    schema = version_only + '@@ -718 +718 @@\n-.ml_schema_hash <- "1"\n+.ml_schema_hash <- "2"\n'
    assert RP.interface_changes(schema) == ["r/mojolearn/R/estimators_generated.R"]
    # a version line in another file, a new file and a removed one are all changes
    assert RP.interface_changes(
        "diff --git a/r/mojolearn/R/model.R b/r/mojolearn/R/model.R\nindex 1..2 100644\n--- a/r/mojolearn/R/model.R\n"
        "+++ b/r/mojolearn/R/model.R\n@@ -1 +1 @@\n-Version: 1\n+Version: 2\n"
        "diff --git a/r/mojolearn/R/new.R b/r/mojolearn/R/new.R\nnew file mode 100644\nindex 0..1\n"
        "diff --git a/r/mojolearn/R/old.R b/r/mojolearn/R/old.R\ndeleted file mode 100644\nindex 1..0\n") == [
            "r/mojolearn/R/model.R", "r/mojolearn/R/new.R", "r/mojolearn/R/old.R"]

    class Got:
        def __init__(self, rc=0, out="", err=""):
            self.returncode, self.stdout, self.stderr = rc, out, err

    def fake(answers):
        def git(root, *args):
            return answers[args[0]] if args[0] in answers else Got()
        return git
    tags = Got(out="%s\trefs/tags/cran-0.9.2\n%s\trefs/tags/cran-0.9.2^{}\n" % ("a" * 40, "b" * 40))
    monkeypatch.setattr(RP, "git", fake({"ls-remote": tags, "diff": Got(out=version_only)}))
    assert RP.decide("0.9.3", "HEAD") == (False, "0.9.2",
                                          "R package unchanged since the CRAN version 0.9.2: no submission needed")
    monkeypatch.setattr(RP, "git", fake({"ls-remote": tags, "diff": Got(out=schema)}))
    changed, since, why = RP.decide("0.9.3", "HEAD")
    assert changed and since == "0.9.2" and why.startswith("changed since the CRAN version 0.9.2: r/mojolearn/R/")
    # when in doubt it is changed, so the package is built and checked: no earlier publication, a remote that does
    # not answer, a comparison git refuses
    monkeypatch.setattr(RP, "git", fake({"ls-remote": Got(out="")}))
    assert RP.decide("0.9.3", "HEAD")[:2] == (True, "")
    monkeypatch.setattr(RP, "git", fake({"ls-remote": Got(rc=128, err="no network")}))
    assert RP.decide("0.9.3", "HEAD")[:2] == (True, "")
    monkeypatch.setattr(RP, "git", fake({"ls-remote": tags, "diff": Got(rc=128, err="bad revision")}))
    assert RP.decide("0.9.3", "HEAD")[:2] == (True, "0.9.2")
    # the tail runs the R jobs only when the package changed; the readiness gate says which it is
    tail = (ROOT / ".github" / "workflows" / "release-tail.yml").read_text()
    assert tail.count("needs.r_package.outputs.changed == 'true'") == 1          # the CRAN tarball's job
    assert 'python3 tools/ops/r_package.py changed --version "$VERSION" --to HEAD' in tail
    assert "RP.decide(self.version, self.commit" in RC.source()
    # the package: no record of a release, the manifest's name, the two arguments, no version-named directory
    library = (ROOT / "r" / "mojolearn" / "R" / "library.R").read_text()
    assert not (ROOT / "r" / "mojolearn" / "R" / "native_archives.R").exists()
    assert "version = NULL, sha256 = NULL, from = NULL" in library and '"NATIVE-ARCHIVES.txt"' in library
    assert "/latest/download" in library and "file.path(.ml_user_lib_root(), .ml_package_version)" not in library


def _calls(monkeypatch, answer=None):
    """RC.run and channels' subprocess.run recorded (every command as a list of words), nothing executed. ANSWER
    (cmd words) -> (rc, stdout) for a command that must answer something else than success with no output."""
    seen = []

    class Got:
        def __init__(self, rc, out):
            self.returncode, self.stdout, self.stderr = rc, out, ""

    def reply(cmd):
        words = [str(c) for c in cmd]
        seen.append(words)
        return (answer(words) if answer else None) or (0, "")

    monkeypatch.setattr(RC, "run", lambda cmd, *a, **k: reply(cmd)[0])
    monkeypatch.setattr(CH.subprocess, "run", lambda cmd, *a, **k: Got(*(
        reply(cmd) if not k.get("capture_output") or k.get("text") else
        (lambda rc, out: (rc, out.encode() if isinstance(out, str) else out))(*reply(cmd)))))
    monkeypatch.setattr(CH.time, "sleep", lambda s: seen.append(["sleep", str(s)]))
    return seen


def test_the_release_machine_pushes_the_tap_with_its_own_login_and_reads_it_back(tmp_path, monkeypatch):
    """Andrew, 2026-12-19: no channel may need a token he has to make. The Homebrew tap is another repository, so the
    release machine pushes it with its own GitHub login (git through gh's credential helper: no token is read or
    printed): clone, the sealed formula, commit, tag, one atomic push, tried again over a poor connection, and the
    pushed refs read back. Done once per candidate; never on a runner of the tail."""
    r = _release(tmp_path, monkeypatch)
    r.args.channels = "homebrew"
    formula = r.rel / "homebrew" / "Formula" / "mojolearn.rb"
    formula.parent.mkdir(parents=True)
    formula.write_text("class Mojolearn < Formula\nend\n")
    head = "c" * 40
    failures = {"push": 2}

    def answer(words):
        if "clone" in words:
            (Path(words[-1]) / "Formula").mkdir(parents=True)
            return 0, ""
        if "push" in words and failures["push"]:
            failures["push"] -= 1
            return 1, ""                                       # the connection dropped twice
        if "ls-remote" in words:
            return 0, "%s\trefs/heads/main\n%s\trefs/tags/v%s\n" % (head, head, r.version)
        if words[:1] == ["git"] and "show" in words:
            return 128, ""                                     # the tap has no tag of this version yet
        if "--verify" in words:
            return 1, ""
        if "diff" in words:
            return 1, ""                                       # the formula changed: commit it
        if "config" in words:
            return 0, "someone@example.invalid\n"
        return None
    seen = _calls(monkeypatch, answer)
    monkeypatch.setattr(RC, "git", lambda *a, **k: "main" if "--abbrev-ref" in a else head)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    line = r.machine_channels()
    assert line == "the tap mojolearn/homebrew-tap holds mojolearn %s (tag v%s, read back)" % (r.version, r.version)
    pushes = [w for w in seen if "push" in w]
    assert len(pushes) == 3 and seen.count(["sleep", str(CH.MACHINE_WAIT)]) == 2
    assert pushes[0][:5] == list(CH.GIT_AS_GH) and "--atomic" in pushes[0]
    assert pushes[0][-2:] == ["HEAD:refs/heads/main", "refs/tags/v" + r.version]
    assert (r.rel / "channels" / "homebrew" / "Formula" / "mojolearn.rb").read_text() == formula.read_text()
    # nothing reads a token: no `gh auth token`, no secret, no header with a credential
    assert not [w for w in seen if "token" in " ".join(w).lower() or "AUTHORIZATION" in " ".join(w)]
    # done once per candidate; a runner of the tail runs none of it
    before = len(seen)
    assert r.machine_channels() == line and len(seen) == before
    r.state["machine_channels"] = {}
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert r.machine_channels() == "" and len(seen) == before
    # a channel that was not asked for, or is held back, is not pushed
    monkeypatch.delenv("GITHUB_ACTIONS")
    r.state["held"] = {"homebrew": "held back by --hold"}
    assert r.machine_channels() == "" and len(seen) == before
    # a tag of this version with another formula is never moved
    r.state["held"] = {}

    def tagged(words):
        if "clone" in words:
            (Path(words[-1]) / "Formula").mkdir(parents=True)
        if words[:1] == ["git"] and "show" in words:
            return 0, "another formula\n"
        return None
    _calls(monkeypatch, tagged)
    with pytest.raises(RC.Failed, match="a tag is never moved"):
        r.machine_channels()


def test_r_universe_builds_one_branch_that_a_release_moves_only_when_the_r_package_changed(tmp_path, monkeypatch):
    """Andrew, 2026-12-19: R-universe's registry names ONE branch of this repository, once; a release whose R package
    changed fast-forwards that branch to the verified source and reads it back; no other repository is written, no
    secret is needed, and an unchanged R package moves nothing."""
    assert CH.universe_problem(ROOT) == ""                           # packaging/r-universe/packages.json as it stands
    registry = json.loads((ROOT / "packaging" / "r-universe" / "packages.json").read_text())
    assert registry == [{"package": "mojolearn", "url": "https://github.com/mojolearn/mojolearn",
                         "subdir": "r/mojolearn", "branch": CH.R_BRANCH}]
    r = _release(tmp_path, monkeypatch)
    target = "e" * 40
    seen = _calls(monkeypatch)
    monkeypatch.setattr(RC, "git", lambda *a, **k: target + ("\trefs/heads/" + CH.R_BRANCH if "ls-remote" in a else ""))
    serves = CH.r_universe_serves            # the real one, tested at the end (the release steps get a stand-in)
    monkeypatch.setattr(RC, "r_universe_serves", lambda opener=None: "R-universe serves mojolearn 0.9.1 now")
    assert r.publish_r_branch() == "" and not seen                    # the r channel was not asked for
    r.args.channels = "r"
    monkeypatch.setattr(CH.RP, "decide", lambda version, to, root=None, remote="origin": (
        True, "0.9.1", "changed since the CRAN version 0.9.1: r/mojolearn/R/library.R"))
    line = r.publish_r_branch()
    assert "the branch %s is at %s (read back)" % (CH.R_BRANCH, target[:12]) in line and "serves mojolearn 0.9.1" in line
    pushes = [w for w in seen if "push" in w]
    assert len(pushes) == 1 and pushes[0][-1] == "%s:refs/heads/%s" % (target, CH.R_BRANCH)
    assert "--force" not in pushes[0] and not [w for w in pushes[0] if w.startswith("+")]      # fast-forward only
    assert r.publish_r_branch() == line and len([w for w in seen if "push" in w]) == 1         # once per candidate
    r.state.pop("r_branch")
    monkeypatch.setattr(CH.RP, "decide", lambda version, to, root=None, remote="origin": (
        False, "0.9.1", "R package unchanged since the CRAN version 0.9.1: no submission needed"))
    line = r.publish_r_branch()
    assert line.startswith("R package unchanged since the CRAN version 0.9.1") and "stays where it is" in line
    assert len([w for w in seen if "push" in w]) == 1
    # what R-universe serves is a report line, never a failure

    class Page:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"Version": "0.9.2", "RemoteSha": "f" * 40}).encode()
    assert serves(lambda url, timeout=0: Page()) == \
        "R-universe serves mojolearn 0.9.2 now (built from %s)" % ("f" * 12)

    def offline(url, timeout=0):
        raise OSError("no network")
    assert serves(offline) == "R-universe did not say what it serves now (OSError)"


def test_the_published_manifest_is_checked_against_the_published_archives(tmp_path, monkeypatch):
    """The record step attaches the release's manifest to the release v<version> and then reads it back: every archive
    it names must be a file of the sealed candidate with the sha256 GitHub itself holds for it."""
    r = _release(tmp_path, monkeypatch)
    folder = tmp_path / "version-release"
    name = "mojolearn-%s-manylinux_2_34_x86_64.tar.gz" % r.version
    text = RC.NA.manifest_text(r.version, 15, 7, "https://example.invalid/c", {"linux-x86_64": (name, "a" * 64)})

    def download(cmd, *args, **kwargs):
        cmd = [str(c) for c in cmd]
        assert cmd[:4] == ["gh", "release", "download", "v" + r.version] and RC.NA.MANIFEST_NAME in cmd
        dest = Path(cmd[cmd.index("--dir") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / RC.NA.MANIFEST_NAME).write_text(text)
        return 0
    monkeypatch.setattr(RC, "run", download)
    monkeypatch.setattr(RC.Release, "release_assets", lambda self, tag: {name: "a" * 64})
    assert "names 1 archives of %s, each with the sha256 GitHub holds" % r.candidate_tag in r.manifest_published(folder)
    monkeypatch.setattr(RC.Release, "release_assets", lambda self, tag: {name: "b" * 64})
    with pytest.raises(RC.Failed, match="does not match the published archives: .*GitHub's sha256 is bbbb"):
        r.manifest_published(folder)
    monkeypatch.setattr(RC.Release, "release_assets", lambda self, tag: {})
    with pytest.raises(RC.Failed, match="not a file of %s" % r.candidate_tag):
        r.manifest_published(folder)
    text = text.replace("# release %s " % r.version, "# release 0.0.1 ")
    with pytest.raises(RC.Failed, match="is not this version's"):
        r.manifest_published(folder)


def test_cran_refuses_a_description_that_opens_with_the_package_name(tmp_path):
    """2026-12-19, CRAN's check of the R package: "The Description field should not start with the package name". A
    readiness row reads the field; the wording itself is Andrew's and is never changed by a tool."""
    def description(opening):
        d = tmp_path / "r" / "mojolearn"
        d.mkdir(parents=True, exist_ok=True)
        (d / "DESCRIPTION").write_text("Package: mojolearn\nType: Package\nTitle: A Title\nDescription: %s\n"
                                       "    and a second line.\nLicense: Apache License (>= 2)\n" % opening)
        return CH.cran_description_problem(tmp_path)
    assert description("By default, 'Mojolearn' produces bitwise-identical results") == ""
    assert "opens with the package name" in description("Mojolearn natively supports R")
    assert "opens with the package name" in description("'mojolearn' is a library")
    assert "opens with the package name" in description("The Mojolearn package fits models")
    assert "This package" in description("This package fits models")
    assert CH.cran_description_problem(ROOT) == ""                  # the R package as it stands in this checkout
    assert "cannot be read" in CH.cran_description_problem(tmp_path / "nowhere")


def test_the_install_checks_use_an_archive_that_is_already_here_and_a_cache_the_user_owns():
    """2026-12-19, on the Mac: the Julia check ended at `mkdir /root` (the toolchain cache's default), and on a slow
    line its deadline ran out while it waited for a 278 MB archive that was already on the machine."""
    checks = (ROOT / "tools" / "ops" / "install_checks.sh").read_text()
    assert "julia_assets_are_local" in checks and "julia_local_urls" in checks
    assert 'select(.name == \\"$name\\") | .digest' in checks       # GitHub's own digest of the published asset
    assert '[ "$u" != julia ] || secs=$(julia_download_seconds)' in checks
    assert "unit_mojo unit_c unit_brew julia_assets_are_local julia_local_urls" in checks
    cache = (ROOT / "tools" / "ops" / "adapter_toolchains.sh").read_text()
    assert "$HOME/Library/Caches/mojolearn-toolchains" in cache and '[ "$(id -u)" = 0 ]' in cache
    source = RC.source()
    assert '"gh", "release", "create", tag, "--repo", REPO, "--verify-tag", "--latest"' in source


def test_the_published_check_waits_for_the_index_to_list_a_file():
    """2026-12-19: the check ran seconds after the upload and read "sha256 None" for a package PyPI had not listed."""
    text = (ROOT / "tools" / "ops" / "capi_wheel.py").read_text()
    body = text[text.index("def published(args):"):text.index("def executable(name):")]
    assert "PUBLISHED_WAIT_TRIES" in body and "No matching distribution found" in body
    assert body.index("if got.is_file() or attempt == tries") < body.index("time.sleep(")
    flow = (ROOT / ".github" / "workflows" / "release-provenance.yml").read_text()
    assert flow.count("verbose: true") == 3                          # the index's own sentence for a refusal


# ---------------------------------------------------------------- an unchanged release, as a proof that can fail
def _all_carried():
    return dict(shipped_inputs=[], compared="none of 3 changed paths feeds a shipped file",
                linux_compiled=0, linux_from="6 libraries: 412 units fetched from the store, 0 compiled",
                macos_compiled=0, macos_from="140 units reused, 0 compiled", relinked=[],
                lanes={c: (0, "carried from the freeze at cccccccccccc") for c in ("cpu", "cuda", "hip", "metal")},
                fast={v: (0, "carried") for v in ("nvidia", "amd")}, devices={v: (0, "carried") for v in ("nvidia", "amd")},
                box_jobs=[], uploads=(0, "every file is on its release with its sha256"))


def test_an_unchanged_release_reads_zero_everywhere_and_each_count_can_make_it_fail():
    lines, code = UN.report(_all_carried())
    assert code == 0 and lines[-1].startswith("UNCHANGED: nothing was compiled, nothing was verified again")
    assert any(ln.startswith("verify lanes on cuda") and " 0 " in ln for ln in lines)
    index = {"linear": ["linear.ols", "linear.ridge"], "cluster": ["cluster.kmeans"], "stats": ["stats.ks"]}
    # (1) one library source file touched: exactly that unit compiles and exactly its lanes run, on every column
    moved = ["libmojolearn_unit_linear_sm_89_identical.so", "libmojolearn_unit_linear_sm_80_identical.so",
             "libmojolearn_unit_linear_gfx942_identical.so"]
    assert UN.lanes_to_run(moved, index, "_sm_89_identical.so") == (2, ["linear"])
    assert UN.lanes_to_run(moved, index, "_gfx942_identical.so") == (2, ["linear"])
    assert UN.lanes_to_run([], index, "_sm_89_identical.so") == (0, [])
    one = _all_carried()
    one.update(shipped_inputs=["src/linear/ols.mojo"], linux_compiled=4, macos_compiled=2)
    one["lanes"]["cuda"] = UN.lanes_to_run(moved, index, "_sm_89_identical.so")[0], "the units linear"
    one["box_jobs"] = ["gate-nvidia"]
    lines, code = UN.report(one)
    assert code == 1 and lines[-1] == ("NOT UNCHANGED: shipped inputs changed; units compiled on Linux; units compiled "
                                       "on the Mac; verify lanes on cuda; box jobs")
    assert any(ln.startswith("verify lanes on cuda") and " 2 " in ln for ln in lines)
    # a front that moved is in every lane's path: every lane of its column runs
    assert UN.lanes_to_run(["libmojolearn_core_sm_89_identical.so"], index, "_sm_89_identical.so") == (
        4, ["cluster", "linear", "stats"])
    # (2) a check program touched: exactly that check, nothing compiled in the library, no lane
    then = dict(schema=1, target="sm_80", mode="fast", form="front", names=["a", "b"], args=[], build_inputs="k",
                machine="m", checks={"a_check": "1", "b_check": "2"})
    now = dict(then, checks={"a_check": "1", "b_check": "3"})
    assert RC.VT.fast_programs_moved(then, now) == ["the program b_check"]
    two = _all_carried()
    two["fast"]["nvidia"] = (1, "the program b_check")
    two["box_jobs"] = ["gate-nvidia"]
    lines, code = UN.report(two)
    assert code == 1 and lines[-1] == "NOT UNCHANGED: fast checks on nvidia; box jobs"
    # (3) a README inside the wheel: a repack only; no unit, no lane, no check; the wheel itself is sent
    assert UN.shipped_inputs(["python_capi/README.md", "docs/a.md"]) == ["python_capi/README.md"]
    three = _all_carried()
    three.update(shipped_inputs=["python_capi/README.md"], uploads=(1, WHEELS[4]))
    lines, code = UN.report(three)
    assert code == 1 and lines[-1] == "NOT UNCHANGED: shipped inputs changed; files uploaded"
    assert not any("compiled" in ln and " 0 " not in ln for ln in lines if ln.startswith("units compiled"))
    # (4) a tooling file: nothing
    assert UN.shipped_inputs(["tools/release_tool/gates.py", "tests/native/x_check.mojo", ".github/workflows/a.yml",
                              "docs/RELEASE_CHECKLIST.md"]) == []
    # a count that is not known yet is never read as zero
    early = _all_carried()
    early.update(macos_compiled=None, macos_from="no builds.txt yet (build-macos)")
    lines, code = UN.report(early)
    assert code == 2 and lines[-1].startswith("NOT PROVEN YET: units compiled on the Mac")
    for part in ("relinked", "box_jobs"):
        late = _all_carried()
        late[part] = ["libmojolearn_core_metal_identical.dylib"] if part == "relinked" else ["gate-amd"]
        assert UN.report(late)[1] == 1


def test_the_counts_are_read_from_the_builds_own_lines_and_the_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      retry="", plan=True, status=False, refreeze=False, record_all=False,
                                      crates=False, fast_pass=False, expect_unchanged=True))
    r.state["commit"] = COMMIT
    assert r.linux_compiled()[0] is None and r.macos_compiled()[0] is None        # before the builds: not known
    logs = r.rel / "linux-build" / "logs"
    logs.mkdir(parents=True)
    (logs / "build.log").write_text(
        "unit_store: sm_89 identical: libraries 70: fetched 70 from r2, built 0 (keys 3s)\n"
        "unit_store: gfx942 fast: libraries 70: fetched 69 from r2, built 1 (keys 3s)\n")
    built, words = r.linux_compiled()
    assert built == 1 and "139 units fetched from the store, 1 compiled (gfx942 fast built 1)" in words
    (logs / "build.log").write_text("unit_store: sm_89 identical: libraries 70: fetched 70 from r2, built 0\n")
    assert r.linux_compiled()[0] == 0
    apple = r.rel / "apple"
    apple.mkdir()
    (apple / "builds.txt").write_text("mojolearn_core: units: 70 reused, 0 compiled\nmetal: units: 69 reused, 1 compiled\n")
    assert r.macos_compiled()[0] == 1
    (apple / "builds.txt").write_text("mojolearn_core: units: every unit compiled, the store was not used: no store\n")
    assert r.macos_compiled()[0] is None                                           # never read as zero
    plan = r.rel / "linux-build" / "core-verify" / "cpu"
    plan.mkdir(parents=True)
    (plan / "reuse-plan.json").write_text(json.dumps({"changed": ["linear"]}))
    assert r.cpu_lanes({"linear": ["a", "b"], "stats": ["c"]})[0] == 2
    # (lane w1114) a changed unit runs the tests of it that are not carried
    (plan / "reuse-plan.json").write_text(json.dumps({"changed": ["linear"], "units": {"linear": {"run": ["b"]}}}))
    assert r.cpu_lanes({"linear": ["a", "b"], "stats": ["c"]})[0] == 1
    # the libraries: what each loads, against the freeze before
    then = {"linux": {"libmojolearn_core_sm_89_identical.so": "v2:a", "libmojolearn_unit_linear_sm_89_identical.so": "v2:b"}}
    now = {"linux": {"libmojolearn_core_sm_89_identical.so": "v2:a", "libmojolearn_unit_linear_sm_89_identical.so": "v2:c"}}
    assert UN.changed_libraries(then, then) == {}
    assert UN.changed_libraries(then, now) == {"linux": ["libmojolearn_unit_linear_sm_89_identical.so"]}
    assert UN.unit_of("libmojolearn_unit_linear_sm_89_identical.so") == "linear"
    assert UN.unit_of("libmojolearn_core_sm_89_identical.so") is None
    # the uploads: every file of the manifest on its sealed release with its sha256
    r.state["freeze_manifest"] = dict(files={WHEELS[0]: "a" * 64, WHEELS[4]: "b" * 64})
    r.state["gate_assets"] = {"dist/linux/" + WHEELS[0]: "a" * 64}
    assert r.uploads_left()[0] == 1 and WHEELS[4] in r.uploads_left()[1]
    r.state["gate_assets"]["dist/macos/" + WHEELS[4]] = "b" * 64
    assert r.uploads_left()[0] == 0
