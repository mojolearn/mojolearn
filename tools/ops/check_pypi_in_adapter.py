#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PYPI LIVES IN THE PYTHON ADAPTER (lane RELSPLIT, 2026-12-05; Andrew: PyPI is a property of the Python adapter,
not of the core).

Read-only, source text only. rc 0 clean, rc 1 with one line per finding, rc 2 on a usage or git error.

A finding is a line of a TRACKED text file (`git ls-files` of the worktree this script lives in) outside

    python_capi/         the Python adapter's tree (the old package's tree bindings/, with bindings/pypi/, was
                         deleted by lane old-python-core on 2026-12-08)
    docs/  docs-site/    the documentation

that names the PACKAGE-INDEX PUBLICATION (PUBLISH_RE): twine, TestPyPI, upload.pypi.org, Trusted Publishing, the
pypi-publish action, the PyPI upload limits (pypi_limits, over_pypi_limit), the adapter's publication modules
(release_pypi, release_testpypi_rehearsal, release_published_install, release_linux_publish), or "publish/upload
... to/on PyPI". Reading an index to install a published wheel (`pip install`, a PyPI JSON lookup) is not
publication and is not matched.

THE REASONED LIST (REASONED below) is explicit: every file outside the adapter that still names the publication is
listed by path or glob with the reason it is there, and a file not on it fails. `--list` prints every listed file
with its reason and line count (the RESULT of lane RELSPLIT is that listing at its head). (The old driver
tools/release.py and its cap, DRIVER_CAP, went with the old release graph: lane leftovers-tools, 2026-12-09;
its last shim, which only ran tools/release_capi.py, was deleted by lane w520-c1, 2026-12-20: the command is
`pixi run release`.)

The files are split over every core (os.cpu_count() workers, chunks of files).

  python3 tools/ops/check_pypi_in_adapter.py [--root DIR] [--list]
"""
import argparse
import concurrent.futures
import fnmatch
import os
import re
import subprocess
import sys

#: the adapter's tree and the documentation
EXEMPT_PREFIXES = ("python_capi/", "docs/", "docs-site/")

PUBLISH_RE = re.compile(
    r"\btwine\b|testpypi|test\.pypi|upload\.pypi|trusted[ -]publish|pypi-publish|pypi_limits|over_pypi_limit"
    r"|\brelease_(?:pypi|testpypi_rehearsal|published_install|linux_publish)\b"
    r"|(?:upload|publish)\w*\s+(?:\S+\s+){0,4}?(?:to|on|into)\s+(?:the\s+)?(?:real\s+)?pypi\b"
    r"|\bpypi\s+(?:upload|publish)", re.I)

#: (glob, reason): every file outside the adapter that may still name the publication, and why
REASONED = (
    ("tools/test_*.py", "the release tool tests: tool-tests.yml discovers tests only under tools/ "
                        "(ls tools/test_*.py tools/tests/test_*.py); they drive tools/release_capi.py's Release "
                        "with fakes"),
    ("tools/tests/test_*.py", "the release tool tests (as tools/test_*.py)"),
    (".github/workflows/*.yml", "GitHub reads workflows only from .github/workflows/; release-provenance.yml is the "
                                "Trusted Publishing job itself"),
    ("pixi.toml", "the one environment manifest pixi reads (the pkg feature's twine; pixi's own pypi-dependencies key)"),
    ("pixi.lock", "generated from pixi.toml"),
    ("CHANGELOG.md", "release history prose"),
    ("AGENTS.md", "the rule file: part 4's release rules name the channels in prose (2026-12-19: 'TestPyPI is a "
                  "rehearsal, never a step of the path to PyPI'); rules, never code"),
    ("experiments/*", "removed code kept as patches; never built or run"),
    ("src/training/corpus/*", "third-party text corpus (a word, not the tool)"),
    ("tools/ops/check_pypi_in_adapter.py", "this check"),
    # the C library's release and wheel (the Python adapter's publication since the old package was deleted)
    ("tools/release_capi.py", "the C library's release driver: --publish testpypi|pypi dispatches "
                              "release-provenance.yml"),
    ("tools/release_tool/*.py", "the release driver's package (tools/release_capi.py is its command): the publish "
                                "step and its preflight"),
    ("tools/ops/release_channels.py", "the one table of what each channel can refuse (file limits per index and "
                                      "project, the import jobs' runners), read by the rehearsal and the workflow"),
    ("tools/ops/release_seal.py", "the seal of a release's files and evidence, which every channel checks before "
                                  "it uploads"),
    ("tools/ops/release_tail_restore.sh", "the tail's restore step (names the publishing stages)"),
    ("tools/ops/capi_wheel.py", "packs and audits the C library wheels against PyPI's per-file limits"),
    ("packaging/pypi_limits.json", "the per-file limits PyPI granted, read by tools/ops/capi_wheel.py"),
    # (the old measurement build path's rows, tools/release_candidate.py, release_reuse.py,
    # release_requirements.json, release_remote_pack.py, release_verdicts.py and release_native_checks.py, went with
    # the old release graph: lane leftovers-tools, 2026-12-09; the measurement build is tools/release_capi.py
    # candidate, listed above)
    # gate inputs (the old --gpu-smoke wheel smoke and its --from-index user-install checks are deleted with the old
    # release gate, lane verify-in-core round 3: the published check is .github/workflows/published-check.yml)
    ("tools/pypi_wheel_install.py", "installs a published or candidate wheel for the boards and gates"),
    # the record step's shared table that names the steps and their evidence
    ("tools/ops/verdict_table.py", "THE RELEASE RECORD (the record step): the evidence of every step, the adapter's "
                                   "included, by step "
                                   "name"),
    ("tools/release_rehearsal.py", "the release rehearsal: it names the publication to refuse it (no upload, no "
                                   "publishing dispatch) and to read the Trusted Publishers' environments"),
    ("tools/docs_facts.py", "the README facts generator (a published-on-PyPI sentence)"),
)


def reason_for(rel):
    for pattern, why in REASONED:
        if fnmatch.fnmatchcase(rel, pattern):
            return pattern, why
    return None, None


def scan_chunk(root, rels):
    out = []
    for rel in rels:
        try:
            with open(os.path.join(root, rel), encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        hits = [(k + 1, line.strip()) for k, line in enumerate(lines) if PUBLISH_RE.search(line)]
        if hits:
            out.append((rel, hits))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help="the worktree root (default: this script's checkout)")
    ap.add_argument("--list", action="store_true", help="print every listed file with its reason and line count")
    args = ap.parse_args()
    root = args.root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    try:
        root = subprocess.run(["git", "-C", root, "rev-parse", "--show-toplevel"], check=True,
                              capture_output=True, text=True).stdout.strip()
        files = subprocess.run(["git", "-C", root, "ls-files", "-z"], check=True,
                               capture_output=True, text=True).stdout.split("\0")
    except (OSError, subprocess.CalledProcessError) as e:
        print("check_pypi_in_adapter: git failed: %s" % e, file=sys.stderr)
        return 2
    files = sorted(f for f in files if f and not f.startswith(EXEMPT_PREFIXES))
    workers = max(1, os.cpu_count() or 1)
    size = max(1, (len(files) + workers - 1) // workers)
    chunks = [files[i:i + size] for i in range(0, len(files), size)]
    found = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(scan_chunk, [root] * len(chunks), chunks):
            found.extend(part)
    found.sort()
    bad, listed = [], []
    for rel, hits in found:
        pattern, why = reason_for(rel)
        if pattern is None:
            bad += [(rel, n, text) for n, text in hits]
        else:
            listed.append((rel, len(hits), why))
    if args.list:
        for rel, n, why in listed:
            print("%s\t%d\t%s" % (rel, n, why))
    if bad:
        names = sorted({b[0] for b in bad})
        print("check_pypi_in_adapter: %d lines in %d files outside python_capi/ (docs/, docs-site/ exempt) name the "
              "package-index publication and are not on the reasoned list:" % (len(bad), len(names)))
        for rel, n, text in bad:
            print("  %s:%d: %s" % (rel, n, text[:200]))
        return 1
    print("check_pypi_in_adapter: %d tracked files outside the adapter read; %d name the publication, every one on "
          "the reasoned list (%d lines)" % (len(files), len(listed), sum(n for _, n, _ in listed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
