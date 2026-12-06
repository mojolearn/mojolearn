#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PYPI LIVES IN THE PYTHON ADAPTER (lane RELSPLIT, 2026-12-05; Andrew: PyPI is a property of the Python adapter,
not of the core).

Read-only, source text only. rc 0 clean, rc 1 with one line per finding, rc 2 on a usage or git error.

A finding is a line of a TRACKED text file (`git ls-files` of the worktree this script lives in) outside

    bindings/            the Python adapter's one tree (bindings/pypi/: the publication steps, the TestPyPI
                         rehearsal, the publisher, the published check; bindings/pypi_limits.*)
    docs/  docs-site/    the documentation

that names the PACKAGE-INDEX PUBLICATION (PUBLISH_RE): twine, TestPyPI, upload.pypi.org, Trusted Publishing, the
pypi-publish action, the PyPI upload limits (pypi_limits, over_pypi_limit), the adapter's publication modules
(release_pypi, release_testpypi_rehearsal, release_published_install, release_linux_publish), or "publish/upload
... to/on PyPI". Reading an index to install a published wheel (`pip install`, a PyPI JSON lookup) is not
publication and is not matched.

THE REASONED LIST (REASONED below) is explicit: every file outside the adapter that still names the publication is
listed by path or glob with the reason it is there, and a file not on it fails. The driver, tools/release.py, keeps
the step registration of the adapter's steps, its --publish flag and its --help text; it is capped at DRIVER_CAP
matching lines, so publication code added back to the driver fails. `--list` prints every listed file with its
reason and line count (the RESULT of lane RELSPLIT is that listing at its head).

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
EXEMPT_PREFIXES = ("bindings/", "docs/", "docs-site/")

PUBLISH_RE = re.compile(
    r"\btwine\b|testpypi|test\.pypi|upload\.pypi|trusted[ -]publish|pypi-publish|pypi_limits|over_pypi_limit"
    r"|\brelease_(?:pypi|testpypi_rehearsal|published_install|linux_publish)\b"
    r"|(?:upload|publish)\w*\s+(?:\S+\s+){0,4}?(?:to|on|into)\s+(?:the\s+)?(?:real\s+)?pypi\b"
    r"|\bpypi\s+(?:upload|publish)", re.I)

#: the release driver: it registers the adapter's steps (STEP_TABLE rows, REHEARSAL_STEP, wire_rehearsal,
#: ADAPTER_RELEASE_STEPS), keeps --publish none|testpypi|pypi and its help, its docstring (the --help epilog), the
#: step_record / linux-pack log lines, all byte-identical. Its implementations of the publication are in bindings/pypi/.
DRIVER = "tools/release.py"
DRIVER_CAP = 41

#: (glob, reason): every file outside the adapter that may still name the publication, and why
REASONED = (
    (DRIVER, "the release driver: registration of the adapter's steps, the --publish flag and its --help text "
             "(byte-identical CLI); capped at DRIVER_CAP lines"),
    ("tools/test_*.py", "the release tool tests: tool-tests.yml discovers tests only under tools/ "
                        "(ls tools/test_*.py tools/tests/test_*.py); they drive Release, which inherits the "
                        "adapter's steps, with fakes"),
    ("tools/tests/test_*.py", "the release tool tests (as tools/test_*.py)"),
    (".github/workflows/*.yml", "GitHub reads workflows only from .github/workflows/; release-provenance.yml is the "
                                "Trusted Publishing job itself"),
    ("pixi.toml", "the one environment manifest pixi reads (the pkg feature's twine; pixi's own pypi-dependencies key)"),
    ("pixi.lock", "generated from pixi.toml"),
    ("CHANGELOG.md", "release history prose"),
    ("experiments/*", "removed code kept as patches; never built or run"),
    ("training/corpus/*", "third-party text corpus (a word, not the tool)"),
    ("tools/ops/move_python_adapter_files.py", "the packaging move tool's own rule (PUBLISH_RE, PUBLISH_SPLIT)"),
    ("tools/ops/check_pypi_in_adapter.py", "this check"),
    # the measurement build path (tools/release.py candidate) reads these; moving them changes that path
    ("tools/wheel_api_audit.py", "MEASUREMENT PATH: linux-pack's split_audit (the per-project size limits); also "
                                 "loaded by tools/prebuild_check.py from a commit's tools/ (older commits)"),
    ("tools/release_candidate.py", "MEASUREMENT PATH: the measurement build's driver; candidate.json records "
                                   "over_pypi_limit from linux-pack's split audit"),
    ("tools/release_reuse.py", "MEASUREMENT PATH: reuse-plan reads the previous release's bytes from the index it "
                               "was published to (CHANNELS testpypi / pypi)"),
    ("tools/release_requirements.json", "MEASUREMENT PATH: the build-tool inputs of the compile requirements list "
                                        "bindings/pypi_limits.*"),
    ("tools/release_remote_pack.py", "MEASUREMENT PATH: the GitHub pack runner (a comment naming the twine image)"),
    # gate inputs and the opt-in GPU route
    ("tools/pypi_wheel_install.py", "installs a published or candidate wheel for the boards and gates; one of "
                                    "release_publish_admission.POLICY_FILES (moving it changes the policy digest)"),
    ("tools/release_wheel_smoke.sh", "the --gpu-smoke wheel smoke and its --from-index user install; "
                                     "tools/qualify_verifier_wheel.py (a candidate-gate source input) names its "
                                     "index check by its tools/ path"),
    ("tools/index_release_check.py", "the --from-index check of tools/release_wheel_smoke.sh (as above)"),
    ("tools/index_install_check.sh", "the two-vendor --from-index wrapper of tools/release_wheel_smoke.sh"),
    ("tools/qualify_verifier_wheel.py", "a candidate-gate source input (tools/release_requirements.json): an edit "
                                        "re-keys the gate"),
    ("tools/gemm_remote_leg.sh", "a bench leg that installs the candidate from TestPyPI (an index read)"),
    ("tools/e2_remote_leg.sh", "a bench leg that installs the candidate from an index (an index read)"),
    ("tools/one_layout.py", "the Linux qualification route's layout check (check_linux_release_qualification.py "
                            "and linux_surface_qualification.sh, a refused overlay name, import it by its tools/ path)"),
    # the driver's shared tables that name the adapter's steps and evidence
    ("tools/release_evidence_set.py", "the record step: the evidence of every step, the adapter's included, by step "
                                      "name; reads the published check's failure kinds from bindings/pypi/"),
    ("tools/release_verdicts.py", "the one HARD/SOFT verdict table of every step (rehearsal/*)"),
    ("tools/release_native_checks.py", "a docstring naming the steps native-checks gates"),
    ("tools/docs_facts.py", "the README facts generator (a published-on-PyPI sentence)"),
    ("tools/apple_github_build.py", "an incident reference in a comment (TestPyPI 0.1.0a2)"),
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
        elif rel == DRIVER and len(hits) > DRIVER_CAP:
            bad += [(rel, n, "driver over its cap of %d lines (%d): %s" % (DRIVER_CAP, len(hits), text))
                    for n, text in hits]
        else:
            listed.append((rel, len(hits), why))
    if args.list:
        for rel, n, why in listed:
            print("%s\t%d\t%s" % (rel, n, why))
    if bad:
        names = sorted({b[0] for b in bad})
        print("check_pypi_in_adapter: %d lines in %d files outside bindings/ (docs/, docs-site/ exempt) name the "
              "package-index publication and are not on the reasoned list:" % (len(bad), len(names)))
        for rel, n, text in bad:
            print("  %s:%d: %s" % (rel, n, text[:200]))
        return 1
    print("check_pypi_in_adapter: %d tracked files outside the adapter read; %d name the publication, every one on "
          "the reasoned list (%d lines; the driver %d of its cap %d)"
          % (len(files), len(listed), sum(n for _, n, _ in listed),
             next((n for rel, n, _ in listed if rel == DRIVER), 0), DRIVER_CAP))
    return 0


if __name__ == "__main__":
    sys.exit(main())
