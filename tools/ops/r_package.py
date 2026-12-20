#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HAS THE R PACKAGE CHANGED SINCE IT WAS LAST PUBLISHED? (Andrew, 2026-12-19; docs/release/R.md "When the R package
is published").

The R package pins no library release (r/mojolearn/R/library.R: install_mojolearn() installs the newest release whose
C API version and estimator schema are the package's, from the release's own manifest). So a Mojolearn release that
leaves r/mojolearn as it was needs no new R package: the branch R-universe builds stays where it is, and nothing is
sent to CRAN. This file is the one place that decides it, for the readiness gate and the branch
(tools/release_tool/channels.py readiness, publish_r_branch) and for the tail's CRAN job
(.github/workflows/release-tail.yml r_package).

    r_package.py changed --version V --to REF [--remote origin]
        one line and, under GitHub Actions, the outputs `changed` (true / false) and `since` (the version last
        published, or empty)

THE RULE. The last publication is the newest tag cran-<x> on the remote with x below V (the tail puts the checked
tarball of every R publication on the release cran-<x>). The package is UNCHANGED when `git diff v<x> REF --
r/mojolearn` changes nothing but the two lines that only repeat the release's version (VERSION_LINES: DESCRIPTION's
`Version:` and the generated `.ml_package_version`). Anything else is CHANGED: another line, a file added, removed,
renamed or binary, no earlier cran-<x> tag, or a tag v<x> that cannot be fetched. When in doubt it is changed, so the
package is built, checked and published.

Serial by nature: two git commands over one directory.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "r/mojolearn"
#: the lines that change at every release and say nothing about the interface: {file: the line's pattern}
VERSION_LINES = {PACKAGE + "/DESCRIPTION": re.compile(r"^Version:\s*\S+\s*$"),
                 PACKAGE + "/R/estimators_generated.R": re.compile(r'^\.ml_package_version\s*<-\s*"[^"]*"\s*$')}
CRAN_TAG = re.compile(r"^cran-(\d+)\.(\d+)\.(\d+)$")
PLAIN = re.compile(r"^(\d+)\.(\d+)\.(\d+)")


def last_published(tags, version):
    """The version x of the newest tag cran-<x> among TAGS with x below VERSION (its number part), or "" when there
    is none."""
    m = PLAIN.match(version)
    if not m:
        return ""
    limit = tuple(int(g) for g in m.groups())
    found = sorted(tuple(int(g) for g in t.groups()) for t in (CRAN_TAG.match(tag) for tag in tags)
                   if t and tuple(int(g) for g in t.groups()) < limit)
    return "%d.%d.%d" % found[-1] if found else ""


def interface_changes(diff):
    """The files of a `git diff -U0` TEXT whose change is more than a version line: [file] (sorted, each once)."""
    changed, current, in_hunk = set(), None, False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"^diff --git a/(.+) b/(.+)$", line)
            current, in_hunk = (m.group(2) if m else line), False
            continue
        if current is None:
            continue
        if line.startswith("@@"):
            in_hunk = True
            continue
        if not in_hunk:
            # a file's header: only `index`, `---` and `+++` belong to a plain edit of its text
            if not line.startswith(("index ", "--- ", "+++ ")):
                changed.add(current)
            continue
        if line.startswith(("+", "-")):
            allowed = VERSION_LINES.get(current)
            if not (allowed and allowed.match(line[1:])):
                changed.add(current)
    return sorted(changed)


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def decide(version, to, root=ROOT, remote="origin"):
    """(changed, since, why): CHANGED True or False; SINCE the version last published ("" for none); WHY one plain
    sentence. Reads the remote's cran-* tags and fetches the tag v<since> when this checkout does not hold it."""
    listed = git(root, "ls-remote", "--tags", remote, "refs/tags/cran-*")
    if listed.returncode != 0:
        return True, "", "changed: the remote's cran-* tags could not be read (%s)" % listed.stderr.strip()[-160:]
    tags = [ln.split("refs/tags/", 1)[1] for ln in listed.stdout.splitlines()
            if "refs/tags/" in ln and not ln.endswith("^{}")]
    since = last_published(tags, version)
    if not since:
        return True, "", "changed: no R package was published before %s (no tag cran-<x> below it)" % version
    ref = "v" + since
    if git(root, "rev-parse", "--verify", "--quiet", "refs/tags/%s^{commit}" % ref).returncode != 0:
        git(root, "fetch", "--quiet", "--depth", "1", remote, "refs/tags/%s:refs/tags/%s" % (ref, ref))
    if git(root, "rev-parse", "--verify", "--quiet", "refs/tags/%s^{commit}" % ref).returncode != 0:
        return True, since, "changed: the tag %s of the last R publication could not be fetched" % ref
    diff = git(root, "diff", "-U0", "--no-color", "--no-ext-diff", "refs/tags/" + ref, to, "--", PACKAGE)
    if diff.returncode != 0:
        return True, since, "changed: git could not compare %s with %s (%s)" % (ref, to, diff.stderr.strip()[-160:])
    files = interface_changes(diff.stdout)
    if files:
        return True, since, "changed since the CRAN version %s: %s%s" % (
            since, ", ".join(files[:6]), " and %d more" % (len(files) - 6) if len(files) > 6 else "")
    return False, since, "R package unchanged since the CRAN version %s: no submission needed" % since


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("changed", help="has r/mojolearn changed since the last R publication?")
    c.add_argument("--version", required=True, help="the release's version")
    c.add_argument("--to", required=True, help="the release's commit or tag")
    c.add_argument("--remote", default="origin")
    args = ap.parse_args(argv)
    changed, since, why = decide(args.version, args.to, remote=args.remote)
    print("r_package: " + why)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write("changed=%s\nsince=%s\n" % ("true" if changed else "false", since))
    return 0


if __name__ == "__main__":
    sys.exit(main())
