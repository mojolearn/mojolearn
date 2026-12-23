#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CHANNELS A RELEASE PUBLISHES TO, AND WHAT EACH CAN REFUSE (lane w506, 2026-12-19).

On 2026-12-19, after every verification of 0.9.1 was green, three things stopped the publication, none of them about
the product: TestPyPI refused mojolearn-amd (156 MB) and mojolearn-nvidia (235 MB) with a bare "400 Bad Request" (it
has its own file limit; PyPI's grants do not apply there); the import jobs ran on macos-15 while the wheel was tagged
macosx_26_0 ("No matching distribution"); and the publishing workflow could only run from the candidate's own tag.
Each was knowable from the candidate's file sizes and names before anything was frozen.

This file is the one table of what a channel can refuse, read by three callers: the rehearsal before a freeze
(tools/release_rehearsal.py: distribution-readiness), the publishing workflow (.github/workflows/
release-provenance.yml: the import jobs' runners from the wheels' tags, the files TestPyPI cannot take set aside),
and the release tool's preflight.

    release_channels.py sizes --index pypi|testpypi --dist DIR     exit 1 with one line per file over its limit
    release_channels.py fit --index testpypi --dir DIR            move the files over the limit to DIR/../skipped/,
                                                                  one plain line each; prints how many are left
    release_channels.py runners --dist DIR                        the JSON list of runner labels the import jobs use
    release_channels.py taken --index pypi --dist DIR             exit 1 when a project already holds this version

THE LIMITS, and where each number is from:
  PyPI      per project, packaging/pypi_limits.json (the values PyPI granted: mojolearn, mojolearn-nvidia and
            mojolearn-amd 250 MiB a file, pypi/support #12539, #12675, #12773; every other project PyPI's default,
            100 MiB a file)
  TestPyPI  100 MiB a file for every project (its default; a PyPI grant does not reach it; measured 2026-12-19: the
            156 MB and 235 MB wheels were refused with HTTP 400). TestPyPI is a rehearsal: a file over its limit is
            left out there with a plain line and nothing waits on it
  crates.io 10 MiB a .crate (crates.io's upload limit for a crate without a raised limit)
Network: only `taken` asks an index (the public JSON pages of the project names, with a generic client name).
Serial by nature: a few file sizes and at most a handful of small requests; `taken` asks its projects side by side.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIB = 1024 * 1024
#: an index's limit for every project it has granted nothing to: (bytes, where the number is from)
DEFAULTS = {
    "pypi": (100 * MIB, "PyPI's default file limit, 100 MiB"),
    "testpypi": (100 * MIB, "TestPyPI's file limit, 100 MiB for every project (PyPI's grants do not apply there)"),
    "crates.io": (10 * MIB, "crates.io's limit for one .crate, 10 MiB"),
}
#: where to ask for more, per index
ASK = {"pypi": "PyPI (an issue at github.com/pypi/support, \"File limit request\")",
       "testpypi": "TestPyPI (an issue at github.com/pypi/support naming test.pypi.org)",
       "crates.io": "crates.io (help@crates.io)"}
#: the page that says whether a project holds a version: {index: url with the project and the version}
VERSION_PAGE = {"pypi": "https://pypi.org/pypi/%s/%s/json", "testpypi": "https://test.pypi.org/pypi/%s/%s/json",
                "crates.io": "https://crates.io/api/v1/crates/%s/%s"}
CLIENT = "mojolearn-release-readiness"
#: THE ONE LIST of GitHub's free standard Apple-silicon runner labels by macOS major version (docs.github.com
#: "GitHub-hosted runners"; macOS 14's was removed on 2026-11-02). The release's import jobs run on the label of the
#: wheel's floor and on the newest one; the CPU columns on the floor's (tools/release_tool/base.py CPU_COLUMN_RUNNERS);
#: every macOS label a workflow names is one of these (tools/tests/test_release_channels.py)
MACOS_RUNNERS = {15: "macos-15", 26: "macos-26"}
LINUX_RUNNER = "ubuntu-latest"
_MACOS_TAG = re.compile(r"-macosx_(\d+)_(\d+)_(arm64|universal2|x86_64)\.whl$")


def project_of(name: str) -> str:
    """The index's project of a wheel or crate file: mojolearn_core-0.9.2-...whl -> mojolearn-core."""
    stem = Path(name).name
    return re.split(r"-\d", stem, 1)[0].replace("_", "-").lower()


def version_of(name: str) -> str:
    m = re.match(r"^[A-Za-z0-9_.-]+?-(\d[^-]*?)(?:-|\.crate$)", Path(name).name)
    return m.group(1) if m else ""


def limit(index: str, project: str, granted: dict | None = None) -> tuple[int, str]:
    """(bytes, where the number is from): INDEX's limit for one file of PROJECT. GRANTED: packaging/pypi_limits.json
    as read (None: read here); only PyPI has grants."""
    if index not in DEFAULTS:
        raise ValueError("no index %r (one of %s)" % (index, ", ".join(sorted(DEFAULTS))))
    if index == "pypi":
        if granted is None:
            granted = json.loads((ROOT / "packaging" / "pypi_limits.json").read_text())
        entry = (granted.get("projects") or {}).get(project) or {}
        if entry.get("file_bytes"):
            return int(entry["file_bytes"]), "PyPI's grant for %s (%s; packaging/pypi_limits.json)" % (
                project, ", ".join(entry.get("issues") or []) or "no issue recorded")
        default = (granted.get("defaults") or {}).get("file_bytes")
        if default:
            return int(default), DEFAULTS["pypi"][1]
    return DEFAULTS[index]


def mb(size: int) -> str:
    return "%.0f MiB" % (size / MIB) if size >= MIB else "%d bytes" % size


def size_problems(index: str, files, granted: dict | None = None, sizes: dict | None = None) -> list[str]:
    """One line per file of FILES that INDEX refuses for its size, saying what to ask for: [] when every file fits.
    SIZES: {file name: bytes} in place of the files' own sizes (a test, or sizes read from a release's asset list)."""
    out = []
    for f in sorted(Path(x) for x in files):
        size = (sizes or {}).get(f.name)
        size = f.stat().st_size if size is None else size
        project = project_of(f.name)
        most, source = limit(index, project, granted)
        if size > most:
            ask = (size // (25 * MIB) + 1) * 25
            out.append("%s is %s, over %s for %s (%s): ask %s for a limit of %d MiB for %s" % (
                f.name, mb(size), mb(most), project, source, ASK[index], ask, project))
    return out


def macos_floor(name: str):
    """(major, minor, arch) of a macOS wheel's platform tag, None for another wheel."""
    m = _MACOS_TAG.search(Path(name).name)
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else None


def macos_runners(names) -> tuple[list[str], list[str]]:
    """(runner labels, problems) for the import jobs of the macOS wheels among NAMES: the label of each wheel's floor
    (a wheel tagged macosx_15_0 installs on macos-15 and later; one tagged macosx_26_0 installs on no macos-15
    runner) and the newest label. A floor older than every label runs on the oldest label; a floor newer than every
    label is a problem (no hosted runner can install the wheel)."""
    labels, problems = set(), []
    newest = max(MACOS_RUNNERS)
    for n in names:
        floor = macos_floor(n)
        if floor is None:
            continue
        major, _minor, arch = floor
        if arch == "x86_64":
            problems.append("%s is an Intel macOS wheel: the hosted Apple-silicon runners do not install it" % Path(n).name)
            continue
        fit = [v for v in sorted(MACOS_RUNNERS) if v >= major]
        if not fit:
            problems.append("%s needs macOS %d or later and GitHub's newest hosted runner is %s: no import job can "
                            "install it" % (Path(n).name, major, MACOS_RUNNERS[newest]))
            continue
        labels.update((MACOS_RUNNERS[fit[0]], MACOS_RUNNERS[newest]))
    return sorted(labels, key=lambda s: int(s.split("-")[1])), problems


def runners(names) -> tuple[list[str], list[str]]:
    """(every runner label of the import jobs, problems): Linux when a manylinux wheel is there, and macos_runners."""
    mac, problems = macos_runners(names)
    linux = [LINUX_RUNNER] if any("manylinux" in Path(n).name for n in names) else []
    return linux + mac, problems


def taken(index: str, project: str, version: str, opener=None) -> bool | None:
    """True when INDEX already holds VERSION of PROJECT, False when it answers that it does not (HTTP 404), None when
    it could not be asked (said by the caller; never read as free)."""
    opener = opener or (lambda req: urllib.request.urlopen(req, timeout=30))
    req = urllib.request.Request(VERSION_PAGE[index] % (project, version), headers={"User-Agent": CLIENT})
    try:
        with opener(req) as resp:
            return getattr(resp, "status", 200) == 200
    except urllib.error.HTTPError as e:
        return False if e.code == 404 else None
    except (OSError, ValueError):
        return None


def taken_problems(index: str, files, opener=None) -> tuple[list[str], list[str]]:
    """(problems, unknown): the projects of FILES whose version INDEX already holds (an upload of that name is refused:
    a version is never replaced), and those INDEX could not be asked about."""
    wanted = sorted({(project_of(f), version_of(f)) for f in files if version_of(f)})
    if not wanted:
        return [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(wanted)) as pool:
        answers = list(pool.map(lambda pv: taken(index, pv[0], pv[1], opener), wanted))
    problems = ["%s %s is already on %s: a version is never replaced there" % (p, v, index)
                for (p, v), a in zip(wanted, answers) if a is True]
    unknown = ["%s %s on %s" % (p, v, index) for (p, v), a in zip(wanted, answers) if a is None]
    return problems, unknown


def fit(index: str, directory: Path, out=print) -> int:
    """Move every file of DIRECTORY that INDEX refuses for its size to DIRECTORY/../skipped/ with one plain line each;
    returns how many files are left to upload. For a rehearsal index only (TestPyPI): the real index's sizes are
    checked, never skipped (cmd sizes)."""
    directory = Path(directory)
    files = sorted(directory.glob("*.whl"))
    for line in size_problems(index, files):
        name = line.split(" is ", 1)[0]
        aside = directory.parent / "skipped"
        aside.mkdir(parents=True, exist_ok=True)
        shutil.move(str(directory / name), str(aside / name))
        out("left out of %s (it is a rehearsal; the release does not wait on it): %s" % (index, line))
    return len(list(directory.glob("*.whl")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sizes", "taken"):
        p = sub.add_parser(name)
        p.add_argument("--index", required=True, choices=sorted(DEFAULTS))
        p.add_argument("--dist", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--index", required=True, choices=("testpypi",))
    p.add_argument("--dir", required=True)
    p = sub.add_parser("runners")
    p.add_argument("--dist", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        left = fit(a.index, Path(a.dir))
        print("release_channels fit: %d file(s) to upload to %s" % (left, a.index))
        return 0
    files = sorted(p for p in Path(a.dist).iterdir() if p.suffix in (".whl", ".crate"))
    if a.cmd == "runners":
        labels, problems = runners([f.name for f in files])
        for line in problems:
            print("release_channels runners: %s" % line, file=sys.stderr)
        print(json.dumps(labels))
        return 1 if problems or not labels else 0
    if a.cmd == "sizes":
        problems = size_problems(a.index, files)
        for line in problems:
            print("release_channels sizes: %s" % line)
        print("release_channels sizes: %d file(s) for %s, %d over the limit" % (len(files), a.index, len(problems)))
        return 1 if problems else 0
    problems, unknown = taken_problems(a.index, [f.name for f in files])
    for line in problems:
        print("release_channels taken: %s" % line)
    for line in unknown:
        print("release_channels taken: not answered: %s" % line)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
