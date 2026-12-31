#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE PACKAGE VERSION IN EVERY PLACE THAT STATES IT (lane leftovers-tools audit, 2026-12-09). The one source is
capi/VERSION.txt (one line; tools/ops/gen_member_schema.py and tools/release_capi.py read it). Every other place that
states the package version must say the same:

  GENERATED (written by the generators from capi/VERSION.txt; never edited by hand, fixed by running them):
    capi/mojolearn_api.json "package_version", core/package_version.mojo PACKAGE_VERSION
    (tools/ops/gen_member_schema.py); the adapters' constants (tools/ops/gen_adapters.py --lang all): Python
    __version__ (python_capi/pyproject.toml reads it), Mojo, Rust, Go, Julia, C++, R, Lean, MATLAB
  HAND (each language's own package manifest, which no generator writes; `--write` sets them):
    rust/Cargo.toml [workspace.package] version, rust/mojolearn/Cargo.toml's mojolearn-sys dependency version (`=`;
    both in Cargo's semver form, cargo_version: 0.9.2rc1 is 0.9.2-rc.1 there),
    julia/Mojolearn.jl/Project.toml version, r/mojolearn/DESCRIPTION Version, cpp/CMakeLists.txt project VERSION
    (between two releases capi/VERSION.txt is the next one's development build, 0.9.2.dev0, and each of these says so in its
    ecosystem's form, FORMS: Cargo 0.9.2-dev.0, Julia 0.9.2-DEV, R and CMake 0.9.1.9000)

    check_versions.py            every place against capi/VERSION.txt; one `VERSION <path> says X, capi/VERSION.txt Y` line
                                 per difference (or a missing place); exit 1 on any
    check_versions.py --write    set the HAND places to capi/VERSION.txt (tools/release_capi.py freeze-version runs it
                                 before the generators), then check everything

Runs in the light checks (.github/workflows/light-checks.yml, tools/ops/merge_checks.sh `versions`). Pure Python, a
dozen small files: serial by nature (no unit worth a core).
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# repository-relative paths: the sources are under src/ (2026-12-09, the move under src/)
SOURCE = "src/capi/VERSION.txt"
V = r"([0-9][0-9A-Za-z.+-]*)"
#: (path, regex whose group 1 is the version, kind): the first match in the file is the place
PLACES = (
    ("src/capi/mojolearn_api.json", r'"package_version":\s*"' + V + '"', "generated"),
    # audit changed-only (2026-12-10, D1): the C library's one literal of the version (was member_schema_hash.mojo's
    # SCHEMA_PACKAGE_VERSION, in every split unit's closure); imported by the C root only
    ("src/core/package_version.mojo", r'PACKAGE_VERSION:\s*StaticString\s*=\s*"' + V + '"', "generated"),
    ("python_capi/mojolearn_capi/_generated_constants.py", r"^__version__\s*=\s*['\"]" + V + "['\"]", "generated"),
    ("src/mojo_api/estimators_generated.mojo", r'MOJO_API_PACKAGE_VERSION\s*=\s*"' + V + '"', "generated"),
    ("rust/mojolearn/src/estimators.rs", r'PACKAGE_VERSION:\s*&str\s*=\s*"' + V + '"', "generated"),
    ("go/mojolearn/estimators_generated.go", r'const PackageVersion\s*=\s*"' + V + '"', "generated"),
    ("julia/Mojolearn.jl/src/constants_generated.jl", r'const _PACKAGE_VERSION\s*=\s*"' + V + '"', "generated"),
    ("cpp/include/mojolearn/estimators.hpp", r'package_version\s*=\s*"' + V + '"', "generated"),
    ("r/mojolearn/R/estimators_generated.R", r'\.ml_package_version\s*<-\s*"' + V + '"', "generated"),
    ("lean/Mojolearn/Generated/Constants.lean", r'def packageVersion\s*:\s*String\s*:=\s*"' + V + '"', "generated"),
    ("matlab/mojolearn/+mojolearn/+internal/ml_generated.m", r"c\.package_version\s*=\s*'" + V + "'", "generated"),
    ("rust/Cargo.toml", r'^\[workspace\.package\][^\[]*?^version\s*=\s*"' + V + '"', "hand"),
    # the exact requirement `=X.Y.Z` (the version after the `=`): mojolearn is generated against exactly its release's
    # mojolearn-sys
    ("rust/mojolearn/Cargo.toml", r'^mojolearn-sys\s*=\s*\{[^}\n]*version\s*=\s*"=?' + V + '"', "hand"),
    ("julia/Mojolearn.jl/Project.toml", r'^version\s*=\s*"' + V + '"', "hand"),
    ("r/mojolearn/DESCRIPTION", r"^Version:\s*" + V + r"\s*$", "hand"),
    ("cpp/CMakeLists.txt", r"^project\([^)]*?\bVERSION\s+" + V + r"\b", "hand"),
    # (2026-12-19) packaging/r-universe/packages.json is no place of the version any more: it names the R package's
    # one branch, set once (docs/release/R.md "R-universe"; tools/release_tool/channels.py R_BRANCH)
)


#: the places Cargo reads, which state the version in its semver form (cargo_version)
CARGO = ("rust/Cargo.toml", "rust/mojolearn/Cargo.toml")


def cargo_version(version):
    """VERSION (capi/VERSION.txt's form, X.Y.Z, X.Y.ZrcN or X.Y.Z.devN) as Cargo's semver: 0.9.1 -> 0.9.1, 0.9.2rc1 ->
    0.9.2-rc.1, 0.9.2.dev0 -> 0.9.2-dev.0 (dotted, so rc.10 sorts after rc.2, and dev before rc; the Go module's tag maps
    a candidate the same way, tools/release_capi.py go_module_tag). Cargo refuses 0.9.2rc1 in a manifest. ValueError for
    any other form, the alpha and beta forms (X.Y.ZaN, X.Y.ZbN) included: no version names a maturity stage (AGENTS.md
    part 7), so the check below refuses one in capi/VERSION.txt."""
    m = re.match(r"^(\d+\.\d+\.\d+)(?:(rc|\.dev)(\d+))?$", version)
    if not m:
        raise ValueError("%s is not a version Cargo can carry (X.Y.Z, X.Y.ZrcN or X.Y.Z.devN)" % version)
    return m.group(1) + ("-%s.%d" % (m.group(2).lstrip("."), int(m.group(3))) if m.group(2) else "")


# A DEVELOPMENT BUILD (capi/VERSION.txt X.Y.Z.devN between two releases; tools/ops/gen_member_schema.py says why) is said in
# every package manifest too, in its ecosystem's own form, so that no package of a tree that is no release says it is one. What
# a package answers at run time (its generated constant, mojolearn_core_version) is the line itself in every language
DEVELOPMENT = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.dev(\d+)$")


def release_of(version):
    """The release VERSION is, or that a development build leads to: 0.9.2.dev0 -> 0.9.2."""
    return re.sub(r"\.dev\d+$", "", version)


def julia_version(version):
    """Julia's form, as its own packages have it between releases: 0.9.2.dev0 -> 0.9.2-DEV, 0.9.2.dev1 -> 0.9.2-DEV.1."""
    m = DEVELOPMENT.match(version)
    return version if not m else "%s-DEV%s" % (release_of(version), "" if int(m.group(4)) == 0 else ".%d" % int(m.group(4)))


def numeric_version(version):
    """The form of a language whose versions are numbers alone (R's DESCRIPTION, CMake's project): R's convention, the version
    before and a last number of 9000 and more, which sorts after every release before X.Y.Z and before it: 0.9.2.dev0 ->
    0.9.1.9000, 0.9.2.dev1 -> 0.9.1.9001, 0.10.0.dev0 -> 0.9.9000, 1.0.0.dev0 -> 0.9000."""
    m = DEVELOPMENT.match(version)
    if not m:
        return version
    parts = [int(g) for g in m.groups()[:3]]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    if parts[-1] == 0:
        raise ValueError("%s leads to no release: nothing sorts before it" % version)
    parts[-1] -= 1
    return ".".join(str(n) for n in parts + [9000 + int(m.group(4))])


#: how a package manifest states the version; every other place states capi/VERSION.txt's line itself
FORMS = {"rust/Cargo.toml": cargo_version, "rust/mojolearn/Cargo.toml": cargo_version,
         "julia/Mojolearn.jl/Project.toml": julia_version, "r/mojolearn/DESCRIPTION": numeric_version,
         "cpp/CMakeLists.txt": numeric_version}


def stated(path, version):
    """The form in which PATH states VERSION (FORMS); a release is the same three numbers in all of them."""
    return FORMS[path](version) if path in FORMS else version


def source(root):
    return (Path(root) / SOURCE).read_text().strip()


def find(root, path, pattern):
    """(match or None, text) of PATTERN in ROOT/PATH (None text when the file is absent)."""
    f = Path(root) / path
    if not f.is_file():
        return None, None
    text = f.read_text()
    return re.search(pattern, text, re.M | re.S), text


def problems(root):
    want = source(root)
    out = []
    for path, pattern, kind in PLACES:
        m, text = find(root, path, pattern)
        try:
            form = stated(path, want)
        except ValueError as e:
            out.append("VERSION %s cannot state %s %s: %s" % (path, SOURCE, want, e))
            continue
        if text is None:
            out.append("VERSION %s is missing (%s place)" % (path, kind))
        elif m is None:
            out.append("VERSION %s states no package version this check can read (%s place)" % (path, kind))
        elif m.group(1) != form:
            out.append("VERSION %s says %s, %s %s%s (%s place%s)" % (
                path, m.group(1), SOURCE, want, "" if form == want else " (here %s)" % form, kind,
                ": run tools/ops/gen_member_schema.py, then tools/ops/gen_adapters.py --lang all" if kind == "generated"
                else ": tools/ops/check_versions.py --write"))
    return out


def write(root):
    """Set every HAND place to capi/VERSION.txt; the paths changed."""
    want = source(root)
    changed = []
    for path, pattern, kind in PLACES:
        if kind != "hand":
            continue
        m, text = find(root, path, pattern)
        try:
            form = stated(path, want)
        except ValueError:
            continue   # problems() names it
        if m is None or m.group(1) == form:
            continue
        (Path(root) / path).write_text(text[:m.start(1)] + form + text[m.end(1):])
        changed.append(path)
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="set the hand-written places to capi/VERSION.txt first")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    if args.write:
        for path in write(args.root):
            print("check_versions: wrote %s" % path)
    bad = problems(args.root)
    for line in bad:
        print(line)
    print("check_versions: %d place(s) differ from %s (%s)" % (len(bad), SOURCE, source(args.root)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
