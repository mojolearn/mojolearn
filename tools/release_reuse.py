#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Which bindings a release builds and which it takes, byte for byte, from the
last PUBLISHED release (2026-09-23).

    python3 tools/release_reuse.py plan [--commit HEAD] [--json <out>] [--full]

WHY. 0.8.16 was a Python-only patch: not one .mojo file, build script,
pixi.lock line or box image had moved since 0.8.15, and the release still
rented an H100, an L40S and an MI325X to rebuild all 183 Linux bindings, then
built the 61 macOS ones again on the Mac: about 40 minutes and most of the
cost of a release, for bytes that could only come out the same (NVIDIA, host)
or, on gfx942, DIFFERENT for no reason (the Mojo compiler's AMD output is not
reproducible run to run; taking the released bytes is what freezes them).

THE IDENTITY OF A BINDING is everything that can reach its bytes:
  * its source closure, `bincache.source_digest` over the Mojo import closure
    of the file its build script compiles, the shell scripts the script
    execs, pixi.toml (dependencies, not tasks) and pixi.lock, computed from
    `git archive` of the commit and never from a working tree (a generated
    file lying around would change the walk);
  * the generator inputs when the closure reaches tokenizer/ (tokenizer/tools
    writes the unicode table that is compiled in);
  * the Mojo/MAX packages pixi.lock pins for the TARGET platform (linux-64
    for the Linux sets, osx-arm64 for the macOS wheel), never the machine
    computing the table;
  * the build flags the release scripts export for that binding (numeric
    mode, accelerator target, kernel column, CPU baseline, compiler workers);
  * the builder scripts that drive the compile and stage the result
    (bindings/linux/build_sets.sh, stage_libs.py, tools/release061_remote_build.sh,
    tools/linux_surface_qualification.sh; on macOS build_release_wheel.sh,
    stage_dylibs.py and bindings/setup.py), each read through THIS binding's
    view (BUILDER_RULE below: the binding lists reduced to this binding's
    own membership, comments out where unambiguous, every other byte kept),
    so another binding joining a list does not rebuild this one;
  * the pinned box image (the RunPod NVIDIA image, the ROCm container digest)
    or, on macOS, the Xcode and Metal toolchain that built it, which the
    release records; a previous release without that record is not reused.
Equal identity digests mean REUSE: the published bytes, verified by sha256
against the previous release's record and its wheel's own payload, are packed
again. Anything else, a new binding, a changed closure, flag, image, toolchain
or an unreadable pin, means BUILD. "Probably unchanged" is not a decision this
file can make.

WHAT A PLAN DECIDES. Per binding REUSE or BUILD with the reason; per Linux set
whether a build leg runs (a set with one BUILD binding runs its leg and the
leg builds the whole set, as it always did; the pack then takes the published
bytes for the set's REUSE bindings and the leg's for the rest); when only a
host binding or the runtime closure needs a build and no set does, the sm_89
leg (the cheapest box) builds it. A Python-only release therefore rents
nothing for builds; its NVIDIA and AMD release columns still run from the
packed wheel as before.

The previous release is the release evidence set at bench/results/release_evidence/
(tools/release_evidence_set.py; each release replaces it, so it holds the newest
published release): its alpha manifests name the published wheels and their
sha256, its light-smoke receipts the source commit; its identities come from
binding-identities.json in the set when the release wrote one, otherwise from
`git archive` of its commit.

A PUBLISHED CANDIDATE (2026-10-15): a freeze tools/release.py published to
TestPyPI (or PyPI) under <evidence>/release/<version>/<commit12>/ records every
binding's identity in its reuse/plan.json and its wheels' sha256 in its
publish manifests (candidate_builds). make_plan plans against the PyPI record
and every newer candidate and keeps the source that reuses the most; its
bytes come from the candidate's own build directory, else its TestPyPI
wheels, verified the same way. Each REUSE row names its build (reuse_from).

AN OWED A/B ARM REUSES ITS BASE BUILD (lane arm-build-reuse, 2026-11-16). A measurement build with defines (the B
arm, tools/release.py candidate --owed-arm) plans against the BASE build: the measurement build of the same commit
and targets with no defines (base_build, the A set), never against PyPI, whose release is a different commit and so
reuses nothing (2026-11-15: every arm planned 0 REUSE / 211 BUILD and dispatched every shard of both sets). Every
binding's identity equals the base's (same commit, same facts), so every row is REUSE until apply_defines moves
the rows whose source closure names a define to BUILD (a guard module that only refuses the define reads it too).
unit_plan lifts that to the shard units of the GitHub build (a merged group builds when one member builds; a unit
whose members cannot be read builds); the legs skip the REUSE units (release_github_build.py run --skip-units)
and the assemble job takes their archives from the binding cache, whose content key is the base build's because
tools/bincache.py scope_build_defines drops a define no file of the closure names; the pack then places the base
wheel's bytes for REUSE rows (assemble_linux), an NVIDIA rebuild having to reproduce them.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bindings" / "linux"))
import bincache  # noqa: E402
import fast_only_modules  # noqa: E402
import stage_libs  # noqa: E402
from pack_wheel import HOST_NAMES, TIERS, tier_names  # noqa: E402
from ptx_reuse import normalized_set_identity, rebind_manifest  # noqa: E402
from release_modes import parse_modes, record_modes, release_modes  # noqa: E402

SCHEMA = "mojolearn.binding-identity.v2"
#: The identity every release up to 0.8.18 recorded: builder files by
#: whole-file sha256. A record in it is upgraded only by reproducing it
#: exactly from the release's own commit (previous_identities).
SCHEMA_V1 = "mojolearn.binding-identity.v1"
#: v4 includes the archive Unicode generator and its separate input digest.
#: Recompute old facts rather than reusing a cached missing-generator result.
#: v5 adds each closure's `identical_digest` (identical_view: proven fast-only modules left out).
FACTS_SCHEMA = "mojolearn.release-tree-facts.v5"
#: The tiers whose builds have FAST_BUILD False (checks/mode_policy.mojo): the identical set and the host bindings
#: (built under identical). Their identity reads the closure's identical view (identical_view).
IDENTICAL_VIEW_TIERS = frozenset({"identical", "host"})
#: The builder view of the runtime closure: every list kept whole.
RUNTIME_VIEW = ""
PLAN_SCHEMA = "mojolearn.release-reuse-plan.v1"
REUSE_SCHEMA = "mojolearn.linux.reused-bindings.v1"
LINUX = "linux-64"
MACOS = "osx-arm64"
#: The Linux release sets: native sm_89, the PTX slot sm_80 (Andrew 2026-10-10: PTX is a
#: normal target; no flag) and gfx942 (bindings/mojolearn/gpu_plugins.py; sm_90a out from 0.8.38: PyPI 100 MiB limit).
#: PTX ships in its own exactly pinned wheel, under the per-file upload limit.
LINUX_SETS = (("cuda", "sm_89"), ("cuda", "sm_80"), ("hip", "gfx942"))
#: THE PTX SET REUSES PER BINDING LIKE EVERY OTHER SET (lane ptx-reuse, 2026-11-01).
#: A PTX row whose identity equals the previous release's is REUSE. When some
#: PTX binding builds, the PTX leg runs and its own build proof and
#: PTX_BASELINE.json cover the set (a reused merged file must reproduce, as on
#: sm_89). When NO PTX binding builds, no leg runs and the set is the published
#: one, whose PTX_BASELINE.json binds the old source commit; it is rebound for
#: this release (bindings/linux/ptx_reuse.rebind_manifest) from the ORIGINAL
#: build proof, PTX_BASELINE.json and stage manifest of the leg that built the
#: published bytes. The plan reuses the set that way only when that proof is
#: retained (ptx_proof_source: the release record's ptx-proof/, written by every
#: release from 0.8.64 on, else the leg tree under the evidence root), it names
#: exactly the bytes the release shipped, its leg built today's device
#: identities, the runtime closure is unchanged and the host owner leg runs
#: (its host bindings replace the PTX leg's, HOST_OWNER_ADMISSION).
PTX_SET = ("cuda", "sm_80")
PTX_REASON = "the published PTX set is not taken"
#: The record directory that retains that proof (record_ptx_proof).
PTX_PROOF_DIR = "ptx-proof"
PTX_PROOF_SCHEMA = "mojolearn.ptx-set-proof.v1"
#: The original witnesses rebind_manifest needs, relative to a leg's release-build.
PTX_WITNESSES = {"proof": "build/build-provenance.json",
                 "baseline": "build/sets/cuda/sm_80/PTX_BASELINE.json",
                 "stage": "build/sets/cuda/sm_80/manifest.json"}
#: The leg that builds when only a host binding or the runtime needs one.
HOST_LEG = ("cuda", "sm_89")
#: Every Linux set a release builds; LINUX_SETS is this unless a measurement build scoped it (scope_linux_sets).
ALL_LINUX_SETS = LINUX_SETS
#: OPT-IN LINUX SETS (lane amd-gfx950-1, 2026-11-28): built only when a measurement build names them in --targets
#: (scope_linux_sets), never by default, never by a release (Release refuses a scoped LINUX_SETS). hip/gfx950 is
#: the MI350X/MI355X: a registered optional mojolearn-amd architecture (bindings/mojolearn/gpu_plugins.py), packed in
#: the same wheel beside gfx942 (whose slot it needs: a vendor is built whole). No gfx950 device has run a set yet,
#: so no default includes it; it becomes a default only after an installed run and the verify on an MI350.
OPTIONAL_LINUX_SETS = (("hip", "gfx950"),)
#: The vendor wheel each vendor's sets pack into (bindings/mojolearn/gpu_plugins.py PLUGINS).
SET_WHEELS = {"cuda": "nvidia", "hip": "amd"}


def scope_linux_sets(targets):
    """THE MEASUREMENT BUILD'S TARGETS (tools/release.py candidate --targets; AGENTS.md part 8: measure on the
    NVIDIA L40S only). Rebinds LINUX_SETS for this process to the sets of TARGETS (a comma list of arches, in
    ALL_LINUX_SETS order), so the plan, the legs, the assembly and the pack see only those sets and no wheel of
    another vendor is packed. Empty TARGETS keeps every set. Returns the scoped tuple.

    A vendor is built whole or not at all: the nvidia wheel refuses to import, on an sm_89 device too, without its
    PTX slot (bindings/mojolearn/_backend.py "is missing its PTX set" / "PTX slot metadata"), so sm_89,sm_80 is the
    smallest NVIDIA set. The host-owner leg (HOST_LEG) is always in: it builds the core's host bindings.
    An OPTIONAL_LINUX_SETS arch (gfx950) is accepted only by name and needs its vendor's whole required set
    (gfx942): `--targets sm_89,sm_80,gfx942,gfx950`; it is placed after the required sets.
    A release never calls this (Release refuses a scoped LINUX_SETS without a candidate version)."""
    global LINUX_SETS
    arches = [t.strip() for t in (targets or "").split(",") if t.strip()]
    if not arches:
        LINUX_SETS = ALL_LINUX_SETS
        return LINUX_SETS
    by_arch = {arch: (vendor, arch) for vendor, arch in ALL_LINUX_SETS + OPTIONAL_LINUX_SETS}
    unknown = [a for a in arches if a not in by_arch]
    if unknown or len(set(arches)) != len(arches):
        raise SystemExit(f"--targets is a comma list of {', '.join(by_arch)}, each once; not {targets!r}")
    chosen = {by_arch[a] for a in arches}
    for vendor in {v for v, _ in chosen}:
        whole = {s for s in ALL_LINUX_SETS if s[0] == vendor}
        if not whole <= chosen:
            raise SystemExit(
                f"--targets {targets}: the {SET_WHEELS[vendor]} wheel needs every {vendor} set "
                f"({','.join(a for _, a in sorted(whole))}); it refuses to import without its PTX slot "
                f"(bindings/mojolearn/_backend.py), so the smallest NVIDIA set is sm_89,sm_80")
    if HOST_LEG not in chosen:
        raise SystemExit(f"--targets {targets}: the host-owner set {HOST_LEG[1]} builds the core's host bindings "
                         "and must be in")
    LINUX_SETS = tuple(s for s in ALL_LINUX_SETS + OPTIONAL_LINUX_SETS if s in chosen)
    return LINUX_SETS


def scoped_wheels():
    """The vendor wheels ('nvidia', 'amd') the current LINUX_SETS pack."""
    return [w for v, w in SET_WHEELS.items() if any(s[0] == v for s in LINUX_SETS)]
LINUX_BUILDERS = ("bindings/native_library_sources.py", "bindings/linux/build_sets.sh", "bindings/linux/stage_libs.py",
                  "tools/release061_remote_build.sh", "tools/linux_surface_qualification.sh",
                  "bindings/linux/binding_timeout.sh", "bindings/linux/ptx_contract.py",
                  "bindings/linux/cubin_contract.py", "tools/release_modes.py")
MACOS_BUILDERS = ("bindings/native_library_sources.py", "bindings/macos/build_release_wheel.sh", "bindings/macos/stage_dylibs.py",
                  "bindings/setup.py", "tools/release_modes.py")
PORTABLE_MATH = "bindings/portable_math"
# Absent only in historical source trees; current staging imports this helper.
OPTIONAL_BUILD_HELPERS = ("bindings/native_library_sources.py",)
GENERATORS = "tokenizer/tools"
NVIDIA_IMAGE_RE = re.compile(r'LEG_IMAGE_NVIDIA="\$\{MOJOLEARN_GEMM_LEG_IMAGE_NVIDIA:-([^}]+)\}"')
AMD_IMAGE_RE = re.compile(r"^IMAGE=(\S+)", re.M)
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def digest_of(identity):
    return hashlib.sha256(canonical(identity).encode()).hexdigest()


def linux_compile_jobs():
    """The compiler threads of every Linux set's compile, as bindings/linux/build_sets.sh and
    tools/release061_remote_build.sh pick them: MOJOLEARN_COMPILE_JOBS, else 1 (one compiler thread per unit,
    Andrew 2026-12-06; it was 2 until then, so every Linux identity recorded at 2 is a new identity once and its
    bindings rebuild at 1 instead of reusing bytes built with two threads)."""
    return os.environ.get("MOJOLEARN_COMPILE_JOBS", "").strip() or "1"


def amd_compile_jobs(root=ROOT):
    """The gfx sets' compiler threads, as bindings/linux/build_sets.sh picks
    them: MOJOLEARN_AMD_COMPILE_JOBS, else the general MOJOLEARN_COMPILE_JOBS,
    else its AMD_COMPILE_JOBS_DEFAULT line (1 since 2026-12-06; 8 from
    lane/amd-compile-speed, 2026-10-20). Another value is a new identity, so a
    release rebuilds its AMD bindings once instead of reusing bytes built with
    another thread count."""
    env = os.environ.get("MOJOLEARN_AMD_COMPILE_JOBS", "").strip() or os.environ.get(
        "MOJOLEARN_COMPILE_JOBS", "").strip()
    if env:
        return env
    try:
        text = (Path(root) / "bindings/linux/build_sets.sh").read_text()
    except OSError:
        return "1"
    m = re.search(r"^AMD_COMPILE_JOBS_DEFAULT=([0-9]+)$", text, re.M)
    return m.group(1) if m else "1"


def git(*args, root=ROOT):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          check=True).stdout


# ---------------------------------------------------------------- builder views
# A builder file is shared by every binding, so its whole-file sha256 made any
# edit to it (one more name on EXT_NAMES, a reworded comment) a new identity
# for all 240 bindings. A binding's identity now reads the builder through a
# VIEW OF THAT BINDING: the file's bytes with exactly two things taken out,
# each only where the file format makes it unambiguous, and nothing else
# (every flag, compile line, function, heredoc and embedded script stays
# byte for byte):
#
#   1. binding lists. A shell line at column 0 of the exact form
#        VAR="tok tok ..."   or   VAR="${ENV:-tok tok ...}"
#      where VAR is SCRIPTS or ends in _NAMES / _SCRIPTS and EVERY token is a
#      binding name (_mojolearn, _mojolearn_x) or a build script (build.sh,
#      build_x.sh), read at the top level of the script (not inside a quote,
#      heredoc or continuation), is replaced by the same line keeping only
#      the tokens that name THIS binding (its name or its script). So the
#      view records whether the binding is in each list, which list (the
#      tier lists are separate variables) and every list's variable and
#      environment override; another binding joining or leaving a list does
#      not reach it. The runtime closure's view keeps every list whole (a new
#      binding can need another MAX library in .libs).
#   2. comments. Python (stage_libs.py, stage_dylibs.py, setup.py): every
#      COMMENT token the tokenizer reports, except a line-1 shebang and a
#      coding cookie; comment-only lines are dropped, a trailing comment is
#      cut with the whitespace before it. Shell: only FULL-LINE comments and
#      blank lines at the top level, with the leading indentation of top
#      level lines; the scan stops taking anything out (the rest of the file
#      is hashed verbatim) at the first construct it does not model: a
#      backtick, $'...', a heredoc marker it cannot parse, a ${...} inside
#      double quotes that does not close on its own line or holds a quote or
#      another expansion, a case statement inside $( ), a heredoc whose
#      marker line ends inside a quote or a continuation. Lines inside a
#      $( ) that spans lines, heredoc bodies, multi-line strings and
#      continuation lines are never touched. The shebang stays.
#
# A file that is not UTF-8 or that Python cannot tokenize is hashed whole.
# The rule has a name (BUILDER_RULE) that is part of every identity, so a
# change to it compares as changed, never silently equal.
BUILDER_RULE = "builder-view.v1: lists by this binding's membership; full-line shell comments; python comments"
_LIST_LINE = re.compile(
    r'^(?P<var>(?:[A-Z][A-Z0-9_]*_)?(?:NAMES|SCRIPTS))='
    r'"(?:\$\{(?P<env>[A-Z][A-Z0-9_]*):-(?P<dv>[^"$`\\{}]*)\}|(?P<v>[^"$`\\{}]*))"$')
_LIST_TOKEN = re.compile(r"^(?:_mojolearn(?:_[a-z0-9_]+)?|build(?:_[a-z0-9_]+)?\.sh)$")
_HEREDOC = re.compile(r"<<(-?)[ \t]*(?:'([A-Za-z_][A-Za-z0-9_]*)'|\"([A-Za-z_][A-Za-z0-9_]*)\"|([A-Za-z_][A-Za-z0-9_]*))")
_SEPARATORS = " \t;&|()<>"


class _Unmodeled(Exception):
    """A shell construct the view does not model: stop taking anything out."""


def _close_param(line, i):
    """Index just past the `}` closing the `${` at line[i] inside double
    quotes, on this line and holding no quote, backtick, backslash or nested
    expansion; else _Unmodeled."""
    j = i + 2
    while j < len(line):
        c = line[j]
        if c in "'\"`\\${":
            raise _Unmodeled
        if c == "}":
            return j + 1
        j += 1
    raise _Unmodeled


def _scan_shell_line(line, st):
    """Advance the lexer state `st` over one line that is not a heredoc body.
    st["stack"] is the nesting, innermost last: "TOP" (the script), "CMD"
    (inside $( ), with its open-paren depth in st["depth"]), "SQ", "DQ";
    st["continued"] is a trailing backslash at a command level; heredoc
    markers seen are queued in st["heredocs"]."""
    stack, depth = st["stack"], st["depth"]
    i, n, word_start = 0, len(line), True
    st["continued"] = False
    while i < n:
        c = line[i]
        mode = stack[-1]
        if mode == "SQ":
            if c == "'":
                stack.pop()
            i += 1
            continue
        if mode == "DQ":
            if c == "\\":
                if i == n - 1:
                    return
                i += 2
            elif c == '"':
                stack.pop()
                i += 1
            elif c == "`":
                raise _Unmodeled
            elif line.startswith("$(", i):
                stack.append("CMD")
                depth.append(0)
                i += 2
                word_start = True
            elif line.startswith("${", i):
                i = _close_param(line, i)
            else:
                i += 1
            continue
        # a command level: the script itself or a $( ) substitution
        if c == "\\":
            if i == n - 1:
                st["continued"] = True
                return
            i += 2
            word_start = False
        elif c == "'":
            stack.append("SQ")
            i += 1
            word_start = False
        elif c == '"':
            stack.append("DQ")
            i += 1
            word_start = False
        elif c == "`" or line.startswith("$'", i):
            raise _Unmodeled
        elif c == "#" and word_start:
            return
        elif mode == "CMD" and word_start and re.match(r"(case|esac)\b", line[i:]):
            raise _Unmodeled
        elif line.startswith("$(", i):
            stack.append("CMD")
            depth.append(0)
            i += 2
            word_start = True
        elif mode == "CMD" and c == "(":
            depth[-1] += 1
            i += 1
            word_start = True
        elif mode == "CMD" and c == ")":
            if depth[-1] == 0:
                stack.pop()
                depth.pop()
                word_start = False
            else:
                depth[-1] -= 1
                word_start = True
            i += 1
        elif line.startswith("<<<", i):
            i += 3
            word_start = True
        elif line.startswith("<<", i):
            m = _HEREDOC.match(line, i)
            if not m:
                raise _Unmodeled
            st["heredocs"].append((m.group(2) or m.group(3) or m.group(4), m.group(1) == "-"))
            i = m.end()
            word_start = False
        else:
            word_start = c in _SEPARATORS
            i += 1


def _list_line(line, members):
    """The view of a binding-list assignment, or None when `line` is not one."""
    m = _LIST_LINE.match(line)
    if not m:
        return None
    value = m.group("dv") if m.group("env") else m.group("v")
    tokens = value.split()
    if not tokens or not all(_LIST_TOKEN.match(t) for t in tokens):
        return None
    kept = " ".join(t for t in tokens if t in members)
    if m.group("env"):
        return '%s="${%s:-%s}"' % (m.group("var"), m.group("env"), kept)
    return '%s="%s"' % (m.group("var"), kept)


def shell_view(text, members):
    """The shell builder as binding `members` ({name, script}; None keeps every
    list whole) sees it. See the rule above."""
    out = []
    st = dict(stack=["TOP"], depth=[], continued=False, heredocs=[])
    body = None  # (word, dash) of the heredoc whose body is being read
    lines = text.split("\n")
    for k, line in enumerate(lines):
        if body is not None:
            out.append(line)
            if (line.lstrip("\t") if body[1] else line) == body[0]:
                body = st["heredocs"].pop(0) if st["heredocs"] else None
            continue
        top = st["stack"] == ["TOP"] and not st["continued"] and k > 0
        stripped = line.lstrip(" \t")
        if top and stripped == "":
            continue
        if top and stripped.startswith("#"):
            continue
        view = _list_line(line, members) if top and members is not None else None
        out.append(view if view is not None else (stripped if top else line))
        try:
            _scan_shell_line(line, st)
        except _Unmodeled:
            out.extend(lines[k + 1:])
            return "\n".join(out)
        if st["heredocs"]:
            if st["stack"][-1] in ("SQ", "DQ") or st["continued"]:
                out.extend(lines[k + 1:])
                return "\n".join(out)
            body = st["heredocs"].pop(0)
    return "\n".join(out)


def python_view(text):
    """The Python builder without its comments (tokenizer-reported only), or
    None when it does not tokenize."""
    import io
    import tokenize
    cuts = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type != tokenize.COMMENT:
                continue
            row, col = tok.start
            if row == 1 and col == 0 and tok.string.startswith("#!"):
                continue
            if row <= 2 and re.match(r"^[ \t\f]*#.*?coding[:=]", tok.line):
                continue
            cuts[row] = col
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    out = []
    for row, line in enumerate(text.split("\n"), 1):
        if row in cuts:
            code = line[:cuts[row]].rstrip(" \t")
            if code.strip(" \t\f") == "":
                continue
            line = code
        out.append(line)
    return "\n".join(out)


def builder_view(rel, data, members):
    """sha256 of builder `rel`'s bytes as seen by a binding with identifiers
    `members` (None: the runtime, every list kept)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return hashlib.sha256(data).hexdigest()
    if rel.endswith(".py"):
        view = python_view(text)
        if view is None:
            return hashlib.sha256(data).hexdigest()
    else:
        view = shell_view(text, members)
    return hashlib.sha256(("%s\0%s\0" % (BUILDER_RULE, rel) + view).encode()).hexdigest()


# The CUDA transform runs after Mojo, metadata readback, and runtime staging.
# Keep the original whole-builder identities; these separate views authorize
# only compilation reuse, never reuse of differently processed CUDA bytes.
CUDA_PHASE_START = '# ------------------------------------------- IDENTICAL PTX, ROUNDING PINNED\n'
CUDA_PHASE_END = '# ------------------------------------------------- CPU ISA BASELINE\n'
CUDA_PHASE_HELPERS = ('bindings/linux/ptx_contract.py', 'bindings/linux/cubin_contract.py')


def linux_phase_builders(tree, identities):
    tree = Path(tree)
    rel = 'bindings/linux/build_sets.sh'
    text = (tree / rel).read_text()
    if text.count(CUDA_PHASE_START) != 1 or text.count(CUDA_PHASE_END) != 1:
        raise ValueError('unrecognized CUDA post-compilation boundary')
    first, rest = text.split(CUDA_PHASE_START)
    phase, last = rest.split(CUDA_PHASE_END)
    if not phase.rstrip().endswith('fi') or 'if [[ "$VENDOR" = cuda ]]' not in phase:
        raise ValueError('unrecognized CUDA post-compilation guard')
    compile_bytes = (first + CUDA_PHASE_END + last).encode()
    if any(Path(name).name.encode() in compile_bytes for name in CUDA_PHASE_HELPERS):
        raise ValueError('CUDA helper now executes outside its post-compilation boundary')
    data = {name: (compile_bytes if name == rel else (tree / name).read_bytes())
            for name in LINUX_BUILDERS if name not in CUDA_PHASE_HELPERS
            and (name not in OPTIONAL_BUILD_HELPERS or (tree / name).is_file())}
    def view(members):
        return {name: builder_view(name, content, members) for name, content in data.items()}
    return dict(schema='mojolearn.linux.builder-phases.v1',
        bindings={key: view(binding_members(ident['name'])) for key, ident in identities.items()},
        runtime=view(None),
        cuda_postcompile=dict(block=hashlib.sha256(phase.encode()).hexdigest(),
            helpers={name: sha256(tree / name) for name in CUDA_PHASE_HELPERS}))


def binding_members(name):
    """The list tokens that name a binding: its name and its build script."""
    return frozenset((name, "build.sh" if name == "_mojolearn" else "build_" + name[len("_mojolearn_"):] + ".sh"))


# ---------------------------------------------------------------- the bindings
BUILD_ONLY = {s.strip() for s in os.environ["MOJOLEARN_RELEASE_BUILD_ONLY"].split(",") if s.strip()} \
    if os.environ.get("MOJOLEARN_RELEASE_BUILD_ONLY") else None


class Binding:
    """One shipped binary of one target: where it lands in the wheel, in a
    build set and in the package tree, and which script builds it."""

    def __init__(self, target, vendor, arch, tier, name):
        self.target, self.vendor, self.arch, self.tier, self.name = target, vendor, arch, tier, name
        self.script = "build.sh" if name == "_mojolearn" else "build_" + name[len("_mojolearn_"):] + ".sh"
        self.key = "/".join((target, vendor, arch or "-", tier, name))
        self.host = tier == "host"

    @property
    def set_rel(self):
        if self.host:
            return f"host/{self.name}.so"
        return f"{self.name}.so" if self.tier == "fast" else f"{self.tier}/{self.name}.so"

    @property
    def archive_path(self):
        if self.host:
            return f"mojolearn/host/{self.name}.so"
        if self.target == LINUX:
            return f"mojolearn/{self.vendor}/{self.arch}/{self.set_rel}"
        return f"mojolearn/{self.set_rel}"

    @property
    def package_rel(self):
        """Where the macOS build script writes it (repo-relative)."""
        return "bindings/" + self.archive_path

    @property
    def set_key(self):
        return f"{self.vendor}/{self.arch}" if self.target == LINUX and not self.host else self.tier

    def flags(self):
        """Exactly what tools/release061_remote_build.sh and
        bindings/linux/build_sets.sh (Linux) or build_release_wheel.sh
        (macOS) export around this binding's compile."""
        if self.target == LINUX:
            if self.host:
                return dict(numeric_mode="identical", target_column="cpu", gpu_archs=None,
                            linux_cpu="x86-64-v3", compile_jobs=linux_compile_jobs(), package_byte_lm="1")
            return dict(numeric_mode=self.tier, target_column="nvidia" if self.vendor == "cuda" else "amd",
                        gpu_archs=self.arch, linux_cpu="x86-64-v3",
                        compile_jobs=amd_compile_jobs() if self.arch.startswith("gfx") else linux_compile_jobs(),
                        package_byte_lm="1")
        if self.host:
            return dict(numeric_mode="identical", target_column="cpu", gpu_archs=None, compile_jobs="1",
                        package_byte_lm="1")
        return dict(numeric_mode=self.tier, gpu_archs=None, compile_jobs="1", package_byte_lm="1")

    def row(self):
        return dict(key=self.key, target=self.target, vendor=self.vendor, arch=self.arch, tier=self.tier,
                    name=self.name, script=self.script, archive_path=self.archive_path, set_rel=self.set_rel)


def bindings(target, modes=None):
    modes = TIERS if modes is None else parse_modes(modes)
    rows = []
    if target == LINUX:
        for vendor, arch in LINUX_SETS:
            for tier in modes:
                for name in tier_names(tier, True):
                    rows.append(Binding(target, vendor, arch, tier, name))
    else:
        for tier in modes:
            for name in tier_names(tier, True, vendor="metal"):
                rows.append(Binding(target, "metal", "apple", tier, name))
    for name in HOST_NAMES:
        rows.append(Binding(target, "host", "", "host", name))
    return rows


# ---------------------------------------------------------------- tree facts
def wanted(name):
    """The members of a commit's archive that any identity can read."""
    return (name.endswith((".mojo", ".mojopkg")) or name.startswith(("bindings/", "tokenizer/", "packaging/"))
            or (name.startswith("tools/") and name.endswith(".sh"))
            or name in LINUX_BUILDERS + MACOS_BUILDERS
            or name in ("pixi.toml", "pixi.lock", "bindings/setup.py",
                        "tools/gen_archive_unicode.py", "tools/generated_sources.py"))


def extract_tree(commit, dest, root=ROOT):
    """`git archive <commit>` filtered to `wanted` into dest; never a checkout,
    never the working tree."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["git", "-C", str(root), "archive", "--format=tar", commit],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        for member in tar:
            if member.isfile() and wanted(member.name) and ".." not in member.name.split("/"):
                tar.extract(member, dest, filter="data")
                n += 1
    err = proc.stderr.read().decode(errors="replace")
    proc.stdout.close()
    proc.stderr.close()
    if proc.wait() != 0:
        raise SystemExit(f"release_reuse: git archive {commit[:12]} failed: {err.strip()}")
    return n


def toolchain(tree, plat):
    """The Mojo/MAX packages pixi.lock pins for `plat` (bincache.toolchain's
    regex, with the platform chosen by the target, not by this machine)."""
    lock = Path(tree) / "pixi.lock"
    if not lock.is_file():
        return None
    text = lock.read_text(errors="replace")
    # Only the `default` environment's packages: since MAX 26.7 the lock pins one
    # `max-<v>-3.<py>release` per Python version across environments, and the
    # build box installs the default environment only (2026-11-12: every Linux
    # leg of the first 1.2.0 measurement build failed the pin check on the
    # 3.13 package of the other environment).
    env = re.search(r"^  default:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|^[A-Za-z]|\Z)", text, re.S | re.M)
    scope = env.group(1) if env else text
    pkgs = sorted(set(re.findall(
        r"conda\.modular\.com/max/%s/((?:mojo|mojo-compiler|max|max-core)-[^/\s]+)\.conda" % re.escape(plat), scope)))
    return dict(platform=plat, packages=pkgs, pixi_lock_sha256=sha256(lock))


def image_pins(tree):
    tree = Path(tree)
    pins = {}
    try:
        m = NVIDIA_IMAGE_RE.search((tree / "tools" / "gemm_remote_leg.sh").read_text(errors="replace"))
        pins["cuda"] = m.group(1) if m else None
    except OSError:
        pins["cuda"] = None
    try:
        m = AMD_IMAGE_RE.search((tree / "tools" / "release_ubuntu22_build.sh").read_text(errors="replace"))
        pins["hip"] = m.group(1) if m else None
    except OSError:
        pins["hip"] = None
    return pins


def dir_digest(tree, rel):
    base = Path(tree) / rel
    if not base.exists():
        return None
    h = hashlib.sha256()
    paths = [base] if base.is_file() else sorted(base.rglob("*"))
    for p in paths:
        if p.is_file():
            h.update(p.relative_to(tree).as_posix().encode() + b"\0" + sha256(p).encode() + b"\n")
    return h.hexdigest()


#: Per process: {(tree, rel): (view text or None)} and one module reader per tree (identical_view).
_VIEW_MEMO, _READERS = {}, {}


def identical_view(tree, script, rels, digest):
    """The closure digest an identical build reads (lane tier-sep-classical, 2026-12-03). The build script's Mojo
    roots are walked again over each file's identical view (tools/fast_only_modules.py identical_view: comptime
    branches and constants that are False when FAST_BUILD is False, and the imports only they used, are left
    out); each reached file is keyed by its view, the script's other inputs (shells, pixi) by bytes, as
    bincache.source_digest keys them. A module the views no longer import must be inert when unused
    (fast_only_modules.inert_text). FAIL CLOSED to `digest` (the full closure): another include layout, an
    import the walk cannot resolve, a reached file outside `rels`, or a non-inert module left behind."""
    tree = Path(tree)
    plan = bincache.script_plan(tree.resolve(), tree / "bindings" / script, [])
    if plan is None:
        return digest
    roots, incs, _ = plan
    root = tree.resolve()
    if [Path(i).resolve() for i in incs] != [root, root / "bindings"]:
        return digest

    def read(rel):
        try:
            return (root / rel).read_text(errors="replace")
        except OSError:
            return None
    reader = _READERS.get(str(root))
    if reader is None:
        reader = _READERS[str(root)] = fast_only_modules.dotted_text_reader(read)
    reached, todo, hiding, edges = {}, [Path(r).resolve() for r in roots], {}, []
    while todo:
        f = todo.pop()
        rel = os.path.relpath(f, root)
        if rel in reached:
            continue
        text = read(rel)
        if text is None:
            return digest
        key = (str(root), rel)
        if key not in _VIEW_MEMO:
            v = fast_only_modules.identical_view(text, fast_only_modules.false_names_for(text, reader),
                                                 drop_imports=not rel.endswith("__init__.mojo")) \
                if rel.endswith(".mojo") else None
            _VIEW_MEMO[key] = (v[0], [d[1] for d in v[2] if not d[2]]) if v else (None, [])
        view_text, hidden = _VIEW_MEMO[key]
        content = view_text if view_text is not None else text
        if hidden:
            hiding[rel] = set(hidden)
        reached[rel] = bincache.sha256_bytes(content.encode())
        for module, names in bincache.parse_imports(content):
            got = bincache.resolve(module, names, f, incs)
            if got is None:
                return digest
            edges.append(({os.path.relpath(g.resolve(), root) for g in got}, set(names), content))
            todo.extend(g.resolve() for g in got if os.path.relpath(g.resolve(), root) not in reached)
    rel_set = set(rels)
    if not set(reached) <= rel_set:
        return digest
    # A name a view stopped importing (not proven False) must not be re-exported through that file to another.
    for targets, names, content in edges:
        for rel in targets & set(hiding):
            stem = os.path.basename(rel)[:-len(".mojo")]
            if "*" in names or names & hiding[rel]:
                return digest
            # imported as a module (`import a.b` or `from a import b`): an attribute read of a hidden name
            if (not names or stem in names) and any(re.search(r"\.%s\b" % re.escape(n), content)
                                                    for n in hiding[rel]):
                return digest
    for rel in rel_set - set(reached):
        if rel.endswith(".mojo") and not fast_only_modules.inert_text(read(rel) or ""):
            return digest
    h = hashlib.sha256()
    for rel in sorted(rel_set):
        if rel.endswith(".mojo"):
            if rel in reached:
                h.update(b"view\0" + rel.encode() + b"\0" + reached[rel].encode() + b"\n")
            continue
        f = root / rel
        dig = bincache.sha256_bytes(bincache.pixi_toml_build_part(f.read_text(errors="replace")).encode()) \
            if rel == "pixi.toml" else bincache.sha256_file(f)
        h.update(rel.encode() + b"\0" + dig.encode() + b"\n")
    return h.hexdigest()


def _script_closure(tree, script):
    """(source_digest info, its rels, the identical view's digest) of one build script; one pool task."""
    info, rels = bincache.source_digest(tree, str(Path(tree) / "bindings" / script), [])
    return info, rels, identical_view(tree, script, rels, info["digest"])


def tree_facts(tree):
    """Everything the identities read from one commit's tree."""
    tree = Path(tree)
    closures = {}
    scripts = sorted({b.script for t in (LINUX, MACOS) for b in bindings(t)})
    # One source closure per build script, each independent (about 10 s apiece, 89 scripts: 15 minutes serial on
    # the Mac, the dry-run tests' timeouts): one process per script across the cores (MOJOLEARN_REUSE_WORKERS caps
    # it; a closure walk holds well under 200 MB).
    present = [s for s in scripts if (tree / "bindings" / s).is_file()]
    closures.update({s: None for s in scripts if s not in present})
    workers = max(1, min(len(present), int(os.environ.get("MOJOLEARN_REUSE_WORKERS") or os.cpu_count() or 1)))
    if workers == 1:
        results = [_script_closure(tree, s) for s in present]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_script_closure, [tree] * len(present), present))
    for script, (info, rels, identical) in zip(present, results):
        closures[script] = dict(info, sources=sorted(rels), identical_digest=identical)
    files, views = {}, {}
    names = sorted({b.name for t in (LINUX, MACOS) for b in bindings(t)})
    for rel in LINUX_BUILDERS + MACOS_BUILDERS:
        p = tree / rel
        files[rel] = sha256(p) if p.is_file() else None
        if not p.is_file():
            views[rel] = None
            continue
        data = p.read_bytes()
        views[rel] = {name: builder_view(rel, data, binding_members(name)) for name in names}
        views[rel][RUNTIME_VIEW] = builder_view(rel, data, None)
    return dict(closures=closures, builders=files, builder_views=views, image=image_pins(tree),
                toolchain={LINUX: toolchain(tree, LINUX), MACOS: toolchain(tree, MACOS)},
                generators=dir_digest(tree, GENERATORS), portable_math=dir_digest(tree, PORTABLE_MATH),
                generated_inputs={"core/archive_unicode_names_generated.mojo":
                                  dir_digest(tree, "tools/gen_archive_unicode.py")})


def facts_for_commit(commit, cache_dir, root=ROOT):
    """tree_facts of a commit, cached by its full sha (the tree is a pure
    function of it)."""
    commit = git("rev-parse", commit + "^{commit}", root=root).strip()
    cache = Path(cache_dir) / f"{commit}.json"
    if cache.is_file():
        try:
            d = json.loads(cache.read_text())
            if d.get("commit") == commit and d.get("schema") == FACTS_SCHEMA:
                return d["facts"]
        except (OSError, ValueError):
            pass
    import tempfile
    with tempfile.TemporaryDirectory(prefix="mojolearn-tree-") as d:
        extract_tree(commit, d, root)
        facts = tree_facts(d)
    atomic_write_text(cache, json.dumps(dict(schema=FACTS_SCHEMA, commit=commit, facts=facts), sort_keys=True) + "\n")
    return facts


def atomic_write_text(path, text):
    """Write TEXT to PATH through a temp file of this process and thread only, then one atomic rename. Ten
    `release.py candidate` controllers of one commit all wrote `identities/<sha40>.tmp` and renamed it; the
    losers' renames raised FileNotFoundError in reuse-plan (2026-11-12 22:50 ET, sgd1). The facts of one commit
    are the same bytes whoever writes them, so the last rename wins harmlessly and no lock is needed."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".tmp-%d-" % os.getpid(), dir=str(path.parent))
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def darwin_toolchain():
    """The Mac's own compilers, which the Metal half of a binding is built
    with (bincache.darwin_toolchain); None off macOS."""
    if sys.platform != "darwin":
        return None
    return bincache.darwin_toolchain()


# ---------------------------------------------------------------- identities
def builder_digests(facts, rels, view):
    """{builder: digest} for one view (a binding name, or RUNTIME_VIEW);
    None for a builder the tree does not have or a view it has no entry for
    (unreadable() then builds)."""
    views = facts.get("builder_views") or {}
    return {rel: (views.get(rel) or {}).get(view) for rel in rels
            if rel not in OPTIONAL_BUILD_HELPERS or facts.get("builders", {}).get(rel) is not None}


def identity(b, facts, host_toolchain=None, schema=SCHEMA):
    """The identity dict of binding `b` under `facts`, or None when that tree
    has no build script for it (a new binding). `schema=SCHEMA_V1` gives the
    identity 0.8.18 and earlier recorded (whole-file builder digests), used
    only to prove a recorded one reproduces before upgrading it."""
    closure = facts["closures"].get(b.script)
    if closure is None:
        return None
    closure_id = dict(scope=closure["scope"], digest=closure["digest"])
    if b.tier in IDENTICAL_VIEW_TIERS and closure.get("identical_digest") \
            and closure["identical_digest"] != closure["digest"]:
        # FAST-ONLY MODULES ARE NOT IN AN IDENTICAL BINDING'S IDENTITY (identical_view): a fast-only edit
        # reuses the published identical bytes. Candidate defines still build it (apply_defines).
        closure_id = dict(scope=closure["scope"], digest=closure["identical_digest"], view="identical")
    builders = LINUX_BUILDERS if b.target == LINUX else MACOS_BUILDERS
    if schema == SCHEMA_V1:
        builder_ids = {rel: facts["builders"].get(rel) for rel in builders
                       if rel not in OPTIONAL_BUILD_HELPERS or facts["builders"].get(rel) is not None}
    else:
        builder_ids = builder_digests(facts, builders, b.name)
    ident = dict(schema=schema, target=b.target, vendor=b.vendor, arch=b.arch, tier=b.tier, name=b.name,
                 script=b.script, closure=closure_id,
                 generators=facts["generators"] if any(s.startswith("tokenizer/") for s in closure["sources"]) else None,
                 toolchain=facts["toolchain"][b.target], flags=b.flags(),
                 builders=builder_ids)
    if ("core/native_archive_unicode_names.mojo" in closure["sources"]
            or "core/archive_unicode_names_generated.mojo" in closure["sources"]):
        ident["generated_inputs"] = {
            "core/archive_unicode_names_generated.mojo":
            facts.get("generated_inputs", {}).get("core/archive_unicode_names_generated.mojo")}
    if schema != SCHEMA_V1:
        ident["builder_rule"] = BUILDER_RULE
    if b.target == LINUX:
        ident["image"] = facts["image"].get("cuda" if b.host or b.vendor == "cuda" else "hip")
        if b.host:
            # every leg builds the host bindings, and the wheel ships one copy;
            # the pack refuses copies that differ, so both images are inputs
            ident["image"] = dict(facts["image"])
    else:
        ident["host_toolchain"] = host_toolchain
    return ident


def runtime_identity(facts, schema=SCHEMA):
    """The Linux runtime closure (.libs: the MAX runtime the toolchain ships
    plus the portable math helper cc builds on the box). Its builder view
    keeps every binding list whole: a binding joining a list can need one
    more MAX library in .libs."""
    ident = dict(schema=schema, target=LINUX, what="runtime", toolchain=facts["toolchain"][LINUX],
                 image=dict(facts["image"]), portable_math=facts["portable_math"])
    if schema == SCHEMA_V1:
        ident["builders"] = {rel: facts["builders"].get(rel) for rel in LINUX_BUILDERS
                             if rel not in OPTIONAL_BUILD_HELPERS or facts["builders"].get(rel) is not None}
    else:
        ident["builders"] = builder_digests(facts, LINUX_BUILDERS, RUNTIME_VIEW)
        ident["builder_rule"] = BUILDER_RULE
    return ident


def unreadable(ident):
    """A pin this identity could not read. Any doubt builds."""
    if ident is None:
        return "no build script"
    if ident.get("upgrade_refused"):
        return ident["upgrade_refused"]
    if ident.get("toolchain") is None or not ident["toolchain"].get("packages"):
        return "no Mojo/MAX packages for %s in pixi.lock" % ident.get("target")
    if any(v is None for v in ident["builders"].values()):
        return "builder script missing: " + ", ".join(k for k, v in ident["builders"].items() if v is None)
    img = ident.get("image")
    if ident.get("target") == LINUX and (img is None or (isinstance(img, dict) and any(v is None for v in img.values()))):
        return "box image pin unreadable"
    if ident.get("target") == MACOS and ident.get("host_toolchain") is None:
        return "no record of the Apple toolchain"
    return None


def compare(cur, prev):
    """(decision, reason) for a binding with current and previous identities."""
    if prev is None:
        return "BUILD", "new binding (no build script in the previous release)"
    why = unreadable(cur)
    if why:
        return "BUILD", "unreadable identity: " + why
    why = unreadable(prev)
    if why:
        return "BUILD", "previous release: " + why
    if prev.get("schema") != cur.get("schema"):
        return "BUILD", "previous release: identity recorded as %s, not %s" % (prev.get("schema"), cur.get("schema"))
    if digest_of(cur) == digest_of(prev):
        return "REUSE", "identity unchanged"
    changed = [k for k in sorted(set(cur) | set(prev)) if cur.get(k) != prev.get(k)]
    return "BUILD", "changed: " + ", ".join(changed)


# ---------------------------------------------------------------- the previous release
def previous_release(root=ROOT):
    """The newest published release record: version, commit, wheels (the release evidence set)."""
    import release_evidence_set
    d = release_evidence_set.current_dir(root)
    if d is None or not (d / "alpha-manifest-linux.json").is_file():
        return None
    try:
        linux = json.loads((d / "alpha-manifest-linux.json").read_text())
    except (OSError, ValueError):
        return None
    if not linux.get("version"):
        return None
    rec = dict(version=linux["version"], record_dir=str(d), source_commit=(linux.get("light_smoke", {}).get("source_commit")
                                                  or linux.get("qualification_reuse", {}).get("source_commit")))
    # "nvidia" and "amd": the split Linux plugins (bindings/mojolearn/gpu_plugins.py),
    # recorded beside the core's alpha-manifest-linux.json by a split release
    import runpy
    registry = runpy.run_path(str(ROOT / "bindings/mojolearn/gpu_plugins.py"))
    # "nvidia-ptx": the PTX wheel releases up to 0.8.65 published (read only; 2026-11-05 folded it into nvidia)
    for platform in ("linux", "macos", *(row["profile"] for row in registry["distribution_rows"]()), "nvidia-ptx"):
        try:
            doc = json.loads((d / f"alpha-manifest-{platform}.json").read_text())
        except (OSError, ValueError):
            rec[platform] = None
            continue
        files = [(n, s) for n, s in doc.get("files", {}).items() if n.endswith(".whl")]
        rec[platform] = dict(wheel=files[0][0], sha256=files[0][1]) if len(files) == 1 else None
        if platform == "macos" and not rec["source_commit"]:
            rec["source_commit"] = (doc.get("light_smoke", {}).get("source_commit")
                                    or doc.get("qualification_reuse", {}).get("source_commit"))
    idents = d / "binding-identities.json"
    rec["identities"] = str(idents) if idents.is_file() else None
    rec["channel"] = "pypi"
    return rec


# ---------------------------------------------------------------- published candidates
# A RELEASE AFTER A TESTED CANDIDATE (Andrew 2026-10-15): 0.8.48 rebuilt 124
# bindings against 0.8.46 although the 0.8.47 TestPyPI candidate had built 123
# of them from the same source. A candidate is any freeze under
# <evidence>/release/<version>/<commit12>/ that tools/release.py published
# (to TestPyPI or PyPI) and whose reuse/plan.json records the identity of every
# binding it shipped. make_plan weighs it beside the newest PyPI record and
# takes the source that reuses the most (ties to the newer build). Nothing else
# changes: the identity must match exactly, the wheel is verified by the
# sha256 the candidate's publish manifest recorded, and every member by the
# wheel's own payload/RECORD.
#: The release step that publishes each platform (tools/release.py STEP_TABLE).
PUBLISH_STEP = {"linux": "publish-core-linux", "macos": "publish-macos"}
CHANNELS = ("testpypi", "pypi")
INDEX_JSON = {"pypi": "https://pypi.org/pypi/{project}/{version}/json",
              "testpypi": "https://test.pypi.org/pypi/{project}/{version}/json"}


def version_tuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v or ""))


def _platforms():
    import runpy
    registry = runpy.run_path(str(ROOT / "bindings/mojolearn/gpu_plugins.py"))
    # "nvidia-ptx": read only, from candidates up to 0.8.65 that published the PTX wheel (2026-11-05)
    return ("linux", "macos", *(row["profile"] for row in registry["distribution_rows"]()), "nvidia-ptx")


def candidate_builds(evidence_root, platforms=None):
    """Every published freeze recorded under <evidence>/release, newest
    version first: [{version, source_commit, channel, record_dir, build_dir,
    identities (its reuse/plan.json), linux, macos, <plugins>}]. A freeze
    counts only when its state.json names it as the version's frozen commit,
    its plan is of that commit, and each platform it carries was published
    (the step done, its result naming testpypi or pypi) with a manifest of
    that version and commit listing exactly one wheel and its sha256."""
    base = Path(evidence_root) / "release"
    platforms = platforms or _platforms()
    out = []
    for state_path in sorted(base.glob("*/state.json")) if base.is_dir() else []:
        try:
            state = json.loads(state_path.read_text())
        except (OSError, ValueError):
            continue
        commit, version = state.get("commit") or "", state_path.parent.name
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or (state.get("version") or version) != version:
            continue
        d = state_path.parent / commit[:12]
        try:
            plan = json.loads((d / "reuse" / "plan.json").read_text())
        except (OSError, ValueError):
            continue
        if plan.get("schema") != PLAN_SCHEMA or plan.get("commit") != commit:
            continue
        rec = dict(version=version, source_commit=commit, record_dir=str(d), build_dir=str(d),
                   identities=str(d / "reuse" / "plan.json"), channel=None)
        channels = set()
        for platform in platforms:
            rec[platform] = None
            step = (state.get("steps") or {}).get(PUBLISH_STEP.get(platform, "publish-" + platform)) or {}
            channel = str(step.get("result") or "").split(" ")[0]
            if not step.get("done") or channel not in CHANNELS:
                continue
            try:
                doc = json.loads((d / f"publish-{platform}" / "artifact" / "alpha-manifest.json").read_text())
            except (OSError, ValueError):
                continue
            src = ((doc.get("light_smoke") or {}).get("source_commit")
                   or (doc.get("qualification_reuse") or {}).get("source_commit"))
            files = [(n, s) for n, s in (doc.get("files") or {}).items() if n.endswith(".whl")]
            if doc.get("version") != version or src != commit or len(files) != 1 or not SHA_RE.match(files[0][1] or ""):
                continue
            rec[platform] = dict(wheel=files[0][0], sha256=files[0][1])
            channels.add(channel)
        if not channels:
            continue
        # one channel names the build; a freeze published to both is the PyPI release
        rec["channel"] = "pypi" if "pypi" in channels else "testpypi"
        out.append(rec)
    out.sort(key=lambda r: version_tuple(r["version"]), reverse=True)
    return out


def reuse_sources(prev, candidates, commit):
    """The builds a plan of `commit` may take bytes from, newest first: the
    PyPI record `prev` and every candidate newer than it (not `commit` itself,
    not a version PyPI already has)."""
    floor = version_tuple((prev or {}).get("version"))
    newer = [c for c in candidates or [] if c.get("source_commit") != commit
             and version_tuple(c.get("version")) > floor]
    newer.sort(key=lambda r: version_tuple(r["version"]), reverse=True)
    return newer + ([prev] if prev else [])


def previous_identities(prev, cache_dir, root=ROOT):
    """{binding key: identity} and the runtime identity of the previous
    release: from its record when it wrote one, else from its commit's tree
    (then the Apple toolchain is unknown and no macOS binding is reused)."""
    if prev.get("identities"):
        doc = json.loads(Path(prev["identities"]).read_text())
        rows = {r["key"]: r.get("identity") for r in doc.get("rows", [])}
        # A row that build shipped by MOJOLEARN_RELEASE_BUILD_ONLY carries the
        # identity of ITS source, not of the older bytes it packed: never a
        # match for those bytes.
        for r in doc.get("rows", []):
            if r.get("identity") and str(r.get("reason") or "").startswith("release owner:"):
                rows[r["key"]] = dict(r["identity"], upgrade_refused="its bytes were reused by the release owner's "
                                      "MOJOLEARN_RELEASE_BUILD_ONLY, so its recorded identity is not theirs")
        runtime = doc.get("runtime", {}).get("identity")
        source = "record " + prev["identities"]
        commit = doc.get("commit") or prev.get("source_commit")
        olds = [v for v in list(rows.values()) + [runtime] if v]
        if commit and any(v.get("schema") == SCHEMA_V1 for v in olds):
            rows, runtime, n = upgrade_v1(rows, runtime, commit, cache_dir, root)
            source += " (%s identities upgraded after reproducing %d of them exactly from %s)" % (
                SCHEMA_V1, n, commit[:12])
        return rows, runtime, source
    if not prev.get("source_commit"):
        return {}, None, "no source commit recorded"
    facts = facts_for_commit(prev["source_commit"], cache_dir, root)
    rows = {b.key: identity(b, facts, None) for t in (LINUX, MACOS) for b in bindings(t)}
    return rows, runtime_identity(facts), "git archive " + prev["source_commit"][:12]


def upgrade_v1(rows, runtime, commit, cache_dir, root=ROOT):
    """Recorded v1 identities (whole-file builder digests) in today's schema.

    A v1 identity is upgraded ONLY when recomputing it in v1 from `commit`,
    the commit the record was made at (with the Apple toolchain the record
    names), gives exactly the recorded digest: that proves this code reads
    the same closure, toolchain, flags, image and builder bytes the release
    recorded, and the v2 identity is then computed from those same bytes.
    One that does not reproduce is marked refused, and compare() builds it.
    Returns (rows, runtime, number upgraded)."""
    facts = facts_for_commit(commit, cache_dir, root)
    by_key = {b.key: b for t in (LINUX, MACOS) for b in bindings(t)}
    refused = "its %s identity does not reproduce from %s" % (SCHEMA_V1, commit[:12])
    out, n = {}, 0
    for key, old in rows.items():
        b = by_key.get(key)
        if old is None or old.get("schema") != SCHEMA_V1 or b is None:
            out[key] = old
            continue
        again = identity(b, facts, old.get("host_toolchain"), schema=SCHEMA_V1)
        if again is not None and digest_of(again) == digest_of(old):
            out[key] = identity(b, facts, old.get("host_toolchain"))
            n += 1
        else:
            out[key] = dict(old, upgrade_refused=refused)
    if runtime and runtime.get("schema") == SCHEMA_V1:
        if digest_of(runtime_identity(facts, SCHEMA_V1)) == digest_of(runtime):
            runtime = runtime_identity(facts)
            n += 1
        else:
            runtime = dict(runtime, upgrade_refused=refused)
    return out, runtime, n


# ---------------------------------------------------------------- the PTX proof
def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def shipped_ptx(prev):
    """{canonical archive path: sha256} of the PTX device files the previous
    release shipped, from its record's binding-identities.json, or None when
    the record does not name them (a candidate's plan.json, an older record)."""
    doc = _read_json(prev.get("identities")) if prev.get("identities") else None
    prefix = "mojolearn/%s/%s/" % PTX_SET
    out = {}
    for r in (doc or {}).get("rows", []):
        path, digest = r.get("shipped_archive_path"), r.get("shipped_sha256")
        if not path or not digest:
            continue
        path = legacy_archive_path(path)
        if path.startswith(prefix) and "/host/" not in path[len(prefix) - 1:]:
            if out.setdefault(path, digest) != digest:
                return None
    return out or None


def _proof_complete(proof, built_from):
    """The leg-tree test of tools/release.py verify_leg_tree, on the proof alone."""
    from staged_native_admission import SCHEMA as STAGED_SCHEMA, complete_native_proof
    ok = (complete_native_proof(proof) if proof.get("schema") == STAGED_SCHEMA
          else proof.get("complete") is True and proof.get("build_exit") == 0)
    return ok and proof.get("source_commit") == built_from


def _check_ptx_proof(proof, built_from, identity, shipped):
    """Why a proof cannot prove the published PTX set, or None."""
    if not isinstance(proof, dict) or not _proof_complete(proof, built_from):
        return "its build proof is incomplete or not of " + str(built_from)[:12]
    if shipped is not None and proof.get("extensions") != shipped:
        return "its build proof names other PTX bytes than the release shipped"
    ident = normalized_set_identity(identity)
    if ident is None or ident["set"] != "%s/%s" % PTX_SET:
        return "its leg's set identity is missing or unreadable"
    return None


def _ptx_leg_docs(prev, evidence_root):
    """(where, built_from, release_build, set identity) of the leg whose PTX set
    the previous build shipped: the admission (a taken leg) or provenance (a
    built leg) in the freeze directory that published it."""
    dirs = []
    if prev.get("build_dir"):
        dirs.append(Path(prev["build_dir"]))
    if evidence_root and prev.get("version") and prev.get("source_commit"):
        dirs.append(Path(evidence_root) / "release" / prev["version"] / prev["source_commit"][:12])
    out, seen = [], set()
    for d in dirs:
        if d in seen:
            continue
        seen.add(d)
        name = "%s-%s" % PTX_SET
        taken = _read_json(d / "legs" / f"{name}.reused.json")
        if taken and taken.get("release_build"):
            out.append((str(d / "legs" / f"{name}.reused.json"), taken.get("built_from"), taken["release_build"],
                        taken.get("original_set_identity"), taken.get("tooling_digest")))
            continue
        built = _read_json(d / "legs" / f"{name}.provenance.json")
        if built and built.get("release_build") and built.get("source_commit") == prev.get("source_commit"):
            out.append((str(d / "legs" / f"{name}.provenance.json"), built["source_commit"], built["release_build"],
                        built.get("set_identity"), built.get("tooling_digest")))
    return out


def ptx_proof_source(prev, evidence_root=None):
    """(proof, None) or (None, what is missing): the original build proof,
    PTX_BASELINE.json and stage manifest of the leg that built the PTX set the
    previous build `prev` shipped, with that leg's set identity. Taken from the
    release record's ptx-proof/ (record_ptx_proof) when it has one, else from
    the leg tree retained under `evidence_root`. The proof must be complete for
    the commit its leg built and, when the record names the shipped PTX bytes,
    name exactly those bytes."""
    if not prev:
        return None, "no previous release"
    shipped = shipped_ptx(prev)
    recorded = None
    if prev.get("record_dir"):
        prov = _read_json(Path(prev["record_dir"]) / "release-provenance.json") or {}
        leg = (prov.get("legs") or {}).get("%s-%s" % PTX_SET) or {}
        recorded = leg.get("built_from") or leg.get("source_commit")
        index = Path(prev["record_dir"]) / PTX_PROOF_DIR / "ptx-proof.json"
        doc = _read_json(index)
        if doc:
            import gzip
            why = None
            witnesses = {}
            if doc.get("schema") != PTX_PROOF_SCHEMA:
                why = "its ptx-proof.json is not " + PTX_PROOF_SCHEMA
            for key in PTX_WITNESSES if why is None else ():
                row = (doc.get("witnesses") or {}).get(key) or {}
                path = index.parent / str(row.get("file", ""))
                try:
                    data = gzip.decompress(path.read_bytes())
                except (OSError, EOFError, ValueError):
                    why = f"its retained {key} witness {path.name} is missing or unreadable"
                    break
                if hashlib.sha256(data).hexdigest() != row.get("sha256"):
                    why = f"its retained {key} witness {path.name} is not the bytes ptx-proof.json names"
                    break
                witnesses[key] = dict(file=str(path), sha256=row["sha256"], data=data)
            if why is None:
                why = _check_ptx_proof(json.loads(witnesses["proof"]["data"]), doc.get("built_from"),
                                       doc.get("set_identity"), shipped)
            if why is None and recorded and recorded != doc.get("built_from"):
                why = "its ptx-proof.json names another leg than release-provenance.json"
            if why is None:
                return dict(source="record " + str(index), built_from=doc["built_from"], release_build=None,
                            proof_sha256=witnesses["proof"]["sha256"], original_set_identity=doc["set_identity"],
                            tooling_digest=doc.get("tooling_digest"), shipped=shipped,
                            witnesses={k: dict(file=w["file"], sha256=w["sha256"]) for k, w in witnesses.items()}), None
            return None, f"{prev.get('version')}'s retained PTX proof {index} cannot be used: {why}"
    why = []
    for where, built_from, release_build, ident, tooling in _ptx_leg_docs(prev, evidence_root):
        if recorded and built_from != recorded:
            why.append(f"{where}: names {str(built_from)[:12]}, the record {recorded[:12]}")
            continue
        rb = Path(release_build)
        missing = [rel for rel in PTX_WITNESSES.values() if not (rb / rel).is_file()]
        if missing:
            why.append(f"{where}: no {', '.join(missing)} under {rb}")
            continue
        reason = _check_ptx_proof(_read_json(rb / PTX_WITNESSES["proof"]), built_from, ident, shipped)
        if reason:
            why.append(f"{where}: {reason}")
            continue
        return dict(source="leg tree " + where, built_from=built_from, release_build=str(rb),
                    proof_sha256=sha256(rb / PTX_WITNESSES["proof"]), original_set_identity=ident,
                    tooling_digest=tooling, shipped=shipped,
                    witnesses={k: dict(file=str(rb / rel), sha256=sha256(rb / rel))
                               for k, rel in PTX_WITNESSES.items()}), None
    where = (f"no {PTX_PROOF_DIR}/ptx-proof.json in its record" if prev.get("record_dir") else "no release record")
    where += (" and no retained PTX leg tree under " + str(Path(evidence_root) / "release" / str(prev.get("version")))
              if evidence_root else " and no evidence root to look for its PTX leg tree")
    return None, f"{prev.get('version')}: " + ("; ".join(why) if why else where)


def record_ptx_proof(rec_dir, leg_name, built_from, release_build, set_identity, tooling_digest=None):
    """Retain, in the release record, the original witnesses of the leg whose
    PTX set this release shipped (gzip, sha256 of the raw bytes), so the next
    release can take the published PTX set without this machine's evidence
    root (ptx_proof_source). Returns the index path."""
    import gzip
    out = Path(rec_dir) / PTX_PROOF_DIR
    out.mkdir(parents=True, exist_ok=True)
    witnesses = {}
    for key, rel in PTX_WITNESSES.items():
        data = (Path(release_build) / rel).read_bytes()
        name = Path(rel).name + ".gz"
        # mtime=0: the same witness always writes the same bytes
        (out / name).write_bytes(gzip.compress(data, mtime=0))
        witnesses[key] = dict(file=name, sha256=hashlib.sha256(data).hexdigest())
    proof = json.loads((Path(release_build) / PTX_WITNESSES["proof"]).read_text())
    if not _proof_complete(proof, built_from):
        raise SystemExit(f"release_reuse: the PTX leg {leg_name}'s proof is incomplete or not of {built_from[:12]}")
    doc = dict(schema=PTX_PROOF_SCHEMA, leg=leg_name, built_from=built_from, set_identity=set_identity,
               tooling_digest=tooling_digest, witnesses=witnesses, extensions=proof.get("extensions"))
    (out / "ptx-proof.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return out / "ptx-proof.json"


def materialize_ptx_leg(proof, whl, dest):
    """A leg tree (dest/build/build-provenance.json and
    dest/build/sets/cuda/sm_80/) of the leg that built the published PTX set,
    from the retained witnesses and the published wheel's own bytes: every
    device file and index the proof names, the runtime closure the stage
    manifest lists and any adapters the proof names, each verified against the
    proof or the wheel's payload. A tree retained under the evidence root is
    returned as it is while every device file its proof names is on disk; a
    PRUNED tree (lane fb9-arm-builds, 2026-11-17: tools/release_candidate.py
    prune_set keeps a measurement build's .json records, the witnesses among
    them, and deletes its leg trees' .so files, so a B arm that rebuilds only
    the host leg found mojolearn/cuda/sm_80/identical/_mojolearn_native.so
    missing) is materialized like a record-only proof, from its retained raw
    witnesses and the wheel. Returns the release-build directory."""
    if proof.get("release_build"):
        rb = Path(proof["release_build"])
        named = (_read_json(rb / PTX_WITNESSES["proof"]) or {}).get("extensions") or {}
        sets = rb / "build" / "sets"
        if named and all((sets / Path(*Path(n).parts[1:])).is_file() for n in named):
            return rb
    import gzip
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    for key, rel in PTX_WITNESSES.items():
        w = proof["witnesses"][key]
        raw = Path(w["file"]).read_bytes()
        # a record's witnesses are gzip (record_ptx_proof); a retained leg tree's are the files themselves
        data = gzip.decompress(raw) if str(w["file"]).endswith(".gz") else raw
        if hashlib.sha256(data).hexdigest() != w["sha256"]:
            raise SystemExit(f"release_reuse: the retained PTX {key} witness changed")
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(data)
    doc = json.loads((dest / PTX_WITNESSES["proof"]).read_text())
    stage = json.loads((dest / PTX_WITNESSES["stage"]).read_text())
    sdir = dest / "build" / "sets" / PTX_SET[0] / PTX_SET[1]
    prefix = "mojolearn/%s/%s/" % PTX_SET
    payload = linux_payload(whl)
    with zipfile.ZipFile(whl) as z:
        members = set(z.namelist())
        for name, want in sorted((doc.get("extensions") or {}).items()):
            if name not in members or not name.startswith(prefix):
                raise SystemExit(f"release_reuse: the published wheel has no {name} the PTX proof names")
            extract_member(z, name, sdir / name[len(prefix):], want)
        for name, row in sorted((doc.get("merged_indexes") or {}).items()):
            if not name.startswith(prefix) or name[len(prefix):].startswith("host/"):
                continue
            if name not in members:
                raise SystemExit(f"release_reuse: the published wheel has no {name} the PTX proof names")
            extract_member(z, name, sdir / name[len(prefix):], row.get("sha256"))
        shared = payload.get("runtime_layout") == "shared"
        libs = "mojolearn/.libs/" if shared else f"mojolearn/{PTX_SET[0]}/.libs/"
        for rec in stage.get("staged_libs") or []:
            name = libs + str(rec.get("name"))
            if name not in members or "/" in str(rec.get("name")):
                raise SystemExit(f"release_reuse: the published wheel has no runtime library {name}")
            extract_member(z, name, sdir / ".libs" / rec["name"], rec.get("sha256"))
        for key, row in sorted((doc.get("adapters") or {}).items()):
            for fname, want in sorted((row.get("files") or {}).items()):
                name = key + "/" + fname
                if name not in members:
                    raise SystemExit(f"release_reuse: the published wheel has no adapter {name}")
                extract_member(z, name, sdir / name[len(prefix):], want)
    return dest


# ---------------------------------------------------------------- the plan
def _grep_files(commit, args, root):
    p = subprocess.run(["git", "-C", str(root), "grep", "-l"] + args + [commit, "--"], capture_output=True, text=True)
    if p.returncode not in (0, 1):
        raise SystemExit("release_reuse: git grep for the candidate defines failed: " + p.stderr.strip()[:300])
    prefix = commit + ":"
    return {line[len(prefix):] for line in p.stdout.splitlines() if line.startswith(prefix)}


def define_readers(commit, names, root=ROOT):
    """The files of COMMIT that read any of the define NAMES. A `.mojo` file reads a define when the QUOTED name
    ("NAME") stands on a line that is not a `#` comment line: that covers `is_defined["NAME"]`,
    `get_defined_int["NAME", default]` and the forms that put the name on its own line after `is_defined[`
    (the Mamba kernels do). A bare mention in a comment or a TOMBSTONE line compiles to the same bytes with or
    without `-D NAME`, so it is not a reader (lane owed-deletions, 2026-11-16: the guard modules' "refusal removed
    ... restored" comment lines made 14 and 19 binding scripts rebuild where 5 and 4 read the code). The rule errs
    towards BUILD: a quoted name in a docstring or a message counts as a read. Every other file (build scripts,
    JSON, docs) is matched by the whole word. The rule is bincache.reads_define, the one the cache key uses
    (bincache.scope_build_defines), so a unit planned REUSE is keyed define-free and hits the base's archive."""
    if not names:
        return set()
    words = []
    for n in names:
        words += ["-e", n]
    named = _grep_files(commit, ["-w", "-F"] + words, root)
    reads = set()
    if any(f.endswith(".mojo") for f in named):
        quoted = []
        for n in names:
            quoted += ["-e", '"' + n + '"']
        p = subprocess.run(["git", "-C", str(root), "grep", "-n", "-F"] + quoted + [commit, "--", "*.mojo"],
                           capture_output=True, text=True)
        for line in p.stdout.splitlines():
            parts = line.split(":", 3)          # <commit>:<path>:<lineno>:<text>
            if len(parts) == 4 and any(bincache.mojo_line_reads_define(parts[3], n) for n in names):
                reads.add(parts[1])
    return {f for f in named if not f.endswith(".mojo")} | (reads & named)


def apply_defines(rows, current, facts, readers, names, timed=None):
    """CANDIDATE DEFINES (tools/release.py candidate --defines): every Linux row decided REUSE whose closure
    (its script and the Mojo sources it reaches, the identity's own closure) names a define is BUILT, because
    the published bytes were compiled without it. Rows that read none keep their decision: their bytes are
    the define-free ones by construction (tools/bincache.py scope_build_defines builds them the same way).

    TIMED SETS (`timed`, a set of (vendor, arch); tools/release.py candidate --timed-on, lane fx-build-tools
    2026-11-18): a B arm timed on some sets only (the NVIDIA L40S loads the native sm_89 set and never the PTX
    slot sm_80, bindings/mojolearn/_backend.py "THE PTX SLOT") moves only the device rows of those sets; the device
    rows of every other set stay REUSE and ship the base's bytes, compiled without the define, so no leg runs
    for them (49 of the 112 d652a4b0a1 arm legs were sm_80 builds no A/B executed). Host rows always move: the
    host owner's host bindings ship in every set. The row's reason says it, and the plan records `timed_sets`.
    Returns the rows it moved."""
    moved = []
    for r, (b, _) in zip(rows, current):
        if r["target"] != LINUX or r["decision"] != "REUSE":
            continue
        closure = facts["closures"].get(b.script) or {}
        hits = sorted(({"bindings/" + b.script} | set(closure.get("sources", []))) & readers)
        if not hits:
            continue
        why = "candidate defines %s: read by %s" % (",".join(names), ", ".join(hits[:4]))
        if timed is not None and r["tier"] != "host" and (r["vendor"], r["arch"]) not in timed:
            r.update(reason="untimed set: the base's bytes, compiled without the define (" + why + ")")
            continue
        r.update(decision="BUILD", reuse_from=None, reason=why)
        moved.append(r)
    return moved


def launch_legs(rows, rt_decision, arm=False):
    """(legs, why) of a plan: the "<vendor>-<arch>" legs to launch, in LINUX_SETS order, and each one's reason.
    A set's leg runs when one of its device rows BUILDs; host rows or a runtime BUILD with no such leg run the host
    owner's leg (HOST_LEG, the cheapest). In a B ARM (a plan with a base, ARM) host rows BUILD beside other sets'
    legs also run the host owner's leg: the arm assembles every set from its base and its own legs, and a set's
    merged host file serving a BUILD row must be its own leg's. Without a base the PTX leg builds the host bindings
    and the host composition carries them to every set (unchanged)."""
    legs, why = [], {}
    for vendor, arch in LINUX_SETS:
        need = [r for r in rows if r["target"] == LINUX and not r["tier"] == "host"
                and (r["vendor"], r["arch"]) == (vendor, arch) and r["decision"] == "BUILD"]
        if need:
            legs.append(f"{vendor}-{arch}")
            why[f"{vendor}-{arch}"] = f"{len(need)} binding(s) to build"
    host_build = [r for r in rows if r["target"] == LINUX and r["tier"] == "host" and r["decision"] == "BUILD"]
    if not legs and (host_build or rt_decision == "BUILD"):
        name = "%s-%s" % HOST_LEG
        legs.append(name)
        why[name] = ("%d host binding(s)" % len(host_build) if host_build else "the runtime closure") + \
            " need a build box and no set does: the cheapest leg builds them"
    elif arm and host_build and HOST_LEG in LINUX_SETS and "%s-%s" % HOST_LEG not in legs:
        # Host rows BUILD and only other sets' legs run (a B arm timed on some sets whose PTX set was refused: its
        # sm_80 leg runs, the timed sm_89 set reads the define in host bindings only). The host owner's set is
        # assembled from its own leg (place_merged: a merged host file serving a binding to BUILD must be the
        # set's leg's), so its leg runs. 2026-11-19 arm fx-lc-test-reuse: legs cuda-sm_80 only, refused at assemble
        # ("cuda/sm_89 _mojolearn_native_orchestration_host.so serves ... to BUILD and no leg built it").
        name = "%s-%s" % HOST_LEG
        legs = [f"{v}-{a}" for v, a in LINUX_SETS if f"{v}-{a}" in legs or (v, a) == HOST_LEG]
        why[name] = "%d host binding(s) to build: the host owner's set is assembled from its own leg" % len(host_build)
    return legs, why


def timed_sets(arches):
    """The (vendor, arch) sets of a comma list of ARCHES (tools/release.py candidate --timed-on), or None for
    empty (every set is timed: the default)."""
    names = [a.strip() for a in (arches or "").split(",") if a.strip()] if isinstance(arches, str) else list(arches or [])
    if not names:
        return None
    by_arch = {arch: (vendor, arch) for vendor, arch in ALL_LINUX_SETS + OPTIONAL_LINUX_SETS}
    unknown = [a for a in names if a not in by_arch]
    if unknown:
        raise SystemExit(f"--timed-on is a comma list of {', '.join(by_arch)}; not {','.join(unknown)}")
    return {by_arch[a] for a in names}


def base_build(work, commit, targets, dry=False):
    """The BASE of a B arm: the measurement build at WORK (<work root>/<version without label>) of COMMIT with no
    defines, as a reuse source record (the shape of candidate_builds): its wheels from linux/final/candidate.json
    (sha256 verified again by published_wheel), its identities from its reuse/plan.json, its legs (the PTX proof)
    under its build dir. None when there is no such build, or it built other targets or other defines. Under DRY a
    base still building (its state.json names COMMIT) is returned as `pending`: planned from this commit's own
    identities, which the finished base will carry, so the dry run shows the arm's split before the A set lands;
    a real run never takes a pending base."""
    work = Path(work)
    state = _read_json(work / "state.json") or {}
    cand = state.get("candidate") or {}
    if state.get("commit") != commit or cand.get("defines"):
        return None
    had = cand.get("targets") or [s for _, s in ALL_LINUX_SETS]
    if [t for t in targets if t not in had]:
        return None
    d = work / commit[:12]
    doc = _read_json(d / "linux" / "final" / "candidate.json") or {}
    plan = _read_json(d / "reuse" / "plan.json") or {}
    rec = dict(version=cand.get("version") or work.name, source_commit=commit, build_dir=str(d), record_dir=None,
               channel="base", base=True)
    for platform in ("linux", *SET_WHEELS.values()):
        info = (doc.get("wheels") or {}).get(platform)
        rec[platform] = dict(wheel=info["file"], sha256=info["sha256"]) if info else None
    rec["macos"] = None
    complete = (doc.get("source_commit") == commit and not doc.get("defines") and rec["linux"]
                and plan.get("schema") == PLAN_SCHEMA and plan.get("commit") == commit)
    if complete:
        rec["identities"] = str(d / "reuse" / "plan.json")
        return rec
    if not dry:
        return None
    rec.update(identities=None, pending=True, linux=dict(wheel="<pending>", sha256=None))
    for platform in SET_WHEELS.values():
        rec[platform] = dict(wheel="<pending>", sha256=None)
    return rec


def unit_entry(tier, group=None, name=None):
    """The shard entry of release_github_build.plan_set that compiles a row: "<tier>:merged_build.sh:<group>" in
    the merged layout, else the binding's own "<numeric mode>:<script>" (host scripts build under identical)."""
    if group is not None:
        return f"{tier}:merged_build.sh:{group}"
    script = "build.sh" if name == "_mojolearn" else "build_" + name[len("_mojolearn_"):] + ".sh"
    return ("identical" if tier == "host" else tier) + ":" + script


def commit_groups(commit, tiers, root=ROOT):
    """{tier: {group: [members]}} of COMMIT's merged layout on Linux (its own tools/merged_bindings.py plan, as
    release_github_build.source_groups runs it on the box), or None for a per-binding commit. Read from `git
    archive` of bindings/ and that tool, never from a working tree."""
    import release_github_build
    import tempfile
    if not release_github_build.commit_merged(commit, root=root):
        return None
    with tempfile.TemporaryDirectory(prefix="mojolearn-groups-") as d:
        p = subprocess.Popen(["git", "-C", str(root), "archive", "--format=tar", commit, "--", "bindings",
                              "tools/merged_bindings.py"], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            tf.extractall(d, filter="data")
        if p.wait() != 0:
            raise SystemExit(f"release_reuse: git archive of {commit[:12]}'s merged layout failed")
        return {tier: release_github_build.source_groups(d, tier) for tier in tiers}


def unit_plan(plan, groups):
    """The plan's Linux rows lifted to the shard units each launched leg compiles: {"vendor/arch": [{unit,
    decision, members, reason}]}. A unit is BUILD when any row it compiles is BUILD (a merged file is one `mojo
    build`), or when a member it names has no row in the plan (its closure cannot be established here); REUSE
    otherwise. Host units are listed under every set (each leg's tree holds the host groups)."""
    rows = [r for r in plan["rows"] if r["target"] == LINUX]
    host = {r["name"]: r for r in rows if r["tier"] == "host"}
    out = {}
    for vendor, arch in LINUX_SETS:
        dev = {(r["tier"], r["name"]): r for r in rows if r["tier"] != "host" and (r["vendor"], r["arch"]) == (vendor, arch)}
        units = []
        if groups is None:
            members = [(unit_entry(t, name=n), [r]) for (t, n), r in dev.items()]
            members += [(unit_entry("host", name=n), [r]) for n, r in host.items()]
            for entry, rs in members:
                units.append(dict(unit=entry, members=[rs[0]["name"]], decision=rs[0]["decision"],
                                  reason=rs[0]["reason"] if rs[0]["decision"] == "BUILD" else ""))
        else:
            for tier, gs in sorted(groups.items()):
                for group, names in sorted(gs.items()):
                    rs = [host.get(n) if tier == "host" else dev.get((tier, n)) for n in names]
                    unknown = [n for n, r in zip(names, rs) if r is None]
                    build = [r for r in rs if r is not None and r["decision"] != "REUSE"]
                    if unknown:
                        why = "members without a plan row (closure not established): " + ", ".join(unknown[:4])
                    elif build:
                        why = "; ".join(f"{r['name']}: {r['reason']}" for r in build[:3]) + (
                            f"; and {len(build) - 3} more" if len(build) > 3 else "")
                    else:
                        why = ""
                    units.append(dict(unit=unit_entry(tier, group), members=list(names),
                                      decision="BUILD" if (unknown or build) else "REUSE", reason=why))
        out[f"{vendor}/{arch}"] = units
    return out


def skip_units(plan, vendor, arch):
    """The shard entries a leg of (vendor, arch) does not compile in shard jobs: the plan's REUSE units of a
    base-reusing plan (empty for any other plan, so a release dispatches exactly as before)."""
    units = (plan.get("units") or {}).get(f"{vendor}/{arch}") or []
    return [u["unit"] for u in units if u["decision"] == "REUSE"]


def make_plan(commit, cache_dir, root=ROOT, host_toolchain=None, prev=None, builders_override=None,
              evidence_root=None, candidates=None, modes=None, defines="", base=None, timed=None, rebuild_all=False,
              families=True):
    """The REUSE/BUILD plan of COMMIT. `builders_override` ({builder: sha256})
    replaces a builder's bytes in every identity: the release's route overlay
    runs the tooling checkout's copy of a builder on the box
    (tools/release_tooling.py), so the identity is the bytes that ran.

    THE SOURCE OF REUSED BYTES. `prev` (default: the newest PyPI record) and,
    when `candidates` is given or `evidence_root` holds published freezes
    (candidate_builds: a TestPyPI candidate, say), every one newer than it are
    each planned against; the plan takes the one that reuses the most
    bindings (runtime closure included), ties going to the newer build. With
    no candidate the plan is exactly the PyPI one. Every REUSE row names its
    build in `reuse_from`; `considered` lists every source weighed.

    `timed` (arches, a B arm with a `base` only; apply_defines TIMED SETS): the
    define's device rows build only in those sets; the others ship the base's.

    FAMILIES (tools/release_families.py apply; not for a B arm): the rows are then made whole per family and
    plan["families"] says, per family, REUSE or BUILD with the reason and whether its lanes record.
    `rebuild_all` (tools/release.py --rebuild-all) builds every family and the runtime."""
    modes = release_modes() if modes is None else parse_modes(modes)
    commit = git("rev-parse", commit + "^{commit}", root=root).strip()
    if prev is None:
        prev = previous_release(root)
    if candidates is None and evidence_root is not None:
        candidates = candidate_builds(evidence_root)
    facts = facts_for_commit(commit, cache_dir, root)
    if builders_override:
        unknown = set(builders_override) - set(facts["builders"])
        if unknown:
            raise SystemExit("release_reuse: the overlay names builders no identity reads: " + ", ".join(sorted(unknown)))
        # The v2 identities read per-binding builder views, not the whole-file
        # digest: an overridden builder's bytes are known only by their sha,
        # so every view of it (each binding's and the runtime's) becomes a
        # digest of that sha, and the overlay moves every identity that reads it.
        views = dict(facts.get("builder_views") or {})
        for rel, digest in builders_override.items():
            names = (views.get(rel) or {}).keys() or [b.name for t in (LINUX, MACOS) for b in bindings(t)] + [RUNTIME_VIEW]
            views[rel] = {name: hashlib.sha256(("%s\0%s\0override\0%s" % (BUILDER_RULE, rel, digest)).encode()).hexdigest()
                          for name in names}
        facts = dict(facts, builders=dict(facts["builders"], **builders_override), builder_views=views)
    if host_toolchain is None:
        host_toolchain = darwin_toolchain()
    current = [(b, identity(b, facts, host_toolchain)) for target in (LINUX, MACOS) for b in bindings(target, modes)]
    rt = runtime_identity(facts)
    # a B arm's base (the A set of this commit) is its only source: nothing else is this commit
    sources = [base] if base else (reuse_sources(prev, candidates, commit) or [None])
    plans = []
    for src in sources:
        try:
            plans.append(_decide(commit, root, cache_dir, facts, current, rt, src, evidence_root))
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            if src is prev or src is base:
                raise
            # an unreadable candidate record is passed over, never fatal: the PyPI record still plans
            plans.append(dict(source=src, unusable="%s: %s" % (type(exc).__name__, exc)))
    usable = [p for p in plans if "unusable" not in p]
    # newest first, so max() keeps the newer build on a tie
    best = max(usable, key=lambda p: p["score"]) if usable else None
    considered = [dict(version=(p["source"] or {}).get("version"), channel=(p["source"] or {}).get("channel"),
                       source_commit=(p["source"] or {}).get("source_commit"),
                       reuse=None if "unusable" in p else p["score"], unusable=p.get("unusable"),
                       chosen=p is best) for p in plans if p["source"] is not None]
    rows, runtime, prev, prev_source = best["rows"], best["runtime"], best["source"], best["prev_source"]
    rt_decision = runtime["decision"]
    ptx_proof = best.get("ptx_proof")
    names = [e.split("=", 1)[0] for e in (defines or "").split(",") if e]
    if names:
        moved = apply_defines(rows, current, facts, define_readers(commit, names, root), names,
                              timed=timed_sets(timed) if base else None)
        if ptx_proof and any((r["vendor"], r["arch"]) == PTX_SET for r in moved):
            # the published PTX set was compiled without the defines: it cannot be taken whole. Its leg runs
            # and proves its own set (_settle_ptx), so its other rows stay REUSE like any set's: refusing
            # every PTX row rebuilt all 33 sm_80 bindings for a define four of them read (lane arm-build-reuse)
            ptx_proof = None
    # A RELEASE REUSES WHOLE FAMILIES (AGENTS.md part 4, Andrew 2026-11-28; tools/release_families.py): a family with
    # one BUILD row, or one that shares a merged file with a BUILD family, builds every row on every target. A
    # measurement build (tools/release.py candidate: `families` False) and a B arm (base) record no identity, so they
    # keep the per-binding rows. --rebuild-all (rebuild_all) builds every row and the runtime.
    fam_plan = None
    if families and base is None:
        import release_families
        view = dict(rows=rows, runtime=runtime)
        fam_map = release_families.load_at(commit, root)
        # THE PYTHON GLUE IS IN A FAMILY'S IDENTITY (lane family-groups-1, 2026-11-28): no binding identity reads a
        # file under bindings/mojolearn, so a family whose glue changed since the source of the reused bytes keeps its
        # binaries and records its lanes (release_families.python_glue; two `git ls-tree`, no file is read).
        glue = release_families.python_glue(fam_map, commit, (prev or {}).get("source_commit"), root)
        fam_plan = release_families.apply(view, fam=fam_map, rebuild_all=rebuild_all, python=glue)
        rt_decision = runtime["decision"]
        if rebuild_all or (ptx_proof and any(r["decision"] == "BUILD" for r in _ptx_device_rows(rows))):
            # the published PTX set is taken only whole, with every PTX row REUSE; its leg runs and proves its set
            ptx_proof = None
    # A PUBLISHED PTX SET TAKEN WHOLE ships the host owner's host bindings
    # (ptx_reuse.HOST_OWNER_ADMISSION): the owner leg must run at this freeze
    # (a device binding of its set builds, or it is the cheapest leg for a host
    # or runtime build). Otherwise the PTX leg builds, as before.
    host_leg_runs = any(r["target"] == LINUX and r["tier"] != "host" and r["decision"] == "BUILD"
                        and (r["vendor"], r["arch"]) == HOST_LEG for r in rows) or (
        not any(r["target"] == LINUX and r["tier"] != "host" and r["decision"] == "BUILD"
                and (r["vendor"], r["arch"]) not in (HOST_LEG, PTX_SET) for r in rows)
        and any(r["target"] == LINUX and r["tier"] == "host" and r["decision"] == "BUILD" for r in rows))
    if ptx_proof and not host_leg_runs:
        _refuse_ptx(rows, "the published set is taken with the host owner's host bindings and no %s-%s leg runs "
                    "at this freeze" % HOST_LEG)
        ptx_proof = None
    legs, why = launch_legs(rows, rt_decision, arm=bool(base))
    plan = dict(schema=PLAN_SCHEMA, commit=commit, made=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                previous=prev, previous_identities_from=prev_source, considered=considered, rows=rows, runtime=runtime,
                legs=legs, leg_reasons=why, ptx_proof=ptx_proof, host_toolchain=host_toolchain,
                builders_override=dict(sorted((builders_override or {}).items())), release_modes=list(modes),
                **({"families": fam_plan} if fam_plan is not None else {}),
                **({"candidate_defines": defines} if defines else {}),
                **({"timed_sets": sorted(a for _, a in timed_sets(timed))} if defines and base and timed_sets(timed)
                   else {}))
    if base:
        # the shard units of the launched legs (unit_plan); only a base-reusing plan skips any
        plan["units"] = unit_plan(plan, commit_groups(commit, list(modes) + ["host"], root))
    return plan


def _decide(commit, root, cache_dir, facts, current, rt, prev, evidence_root=None):
    """Rows and runtime of a plan of `commit` against one source build `prev`
    (None: no published record), and its score (REUSE rows + runtime)."""
    if prev:
        prev_rows, prev_runtime, prev_source = previous_identities(prev, cache_dir, root)
        # changed_files only names the moved sources in a BUILD reason; a previous source commit missing
        # from this clone (a shallow CI checkout) leaves that detail out and decides nothing differently
        try:
            changed_files = set(git("diff", "--name-only", prev["source_commit"], commit, root=root).split()) \
                if prev.get("source_commit") else set()
        except subprocess.CalledProcessError:
            changed_files = set()
    else:
        prev_rows, prev_runtime, prev_source, changed_files = {}, None, "no published release record", set()
    origin = dict(version=prev.get("version"), channel=prev.get("channel") or "pypi",
                  source_commit=prev.get("source_commit")) if prev else None
    rows = []
    for b, cur in current:
        target = b.target
        old = prev_rows.get(b.key) if prev else None
        if prev is None:
            decision, reason = "BUILD", "no published release record"
        elif prev.get("linux" if target == LINUX else "macos") is None:
            decision, reason = "BUILD", "the previous release published no %s wheel" % target
        else:
            # the PTX set too (PTX_SET): what proves a whole published PTX set is
            # settled below, once every row and the runtime are decided
            decision, reason = compare(cur, old)
        if decision == "BUILD" and reason.startswith("changed: closure"):
            closure = facts["closures"].get(b.script) or {}
            moved = [s for s in closure.get("sources", []) if s in changed_files][:6]
            if moved:
                reason += " (" + ", ".join(moved) + ")"
        # RELEASE OWNER OVERRIDE (Andrew 2026-10-13): MOJOLEARN_RELEASE_BUILD_ONLY=gbdt,x_decomp,...
        # names the bindings whose output really changed; every other binding whose only
        # change is source (e.g. deleting a dead tier's code) ships the published bytes.
        if (decision == "BUILD" and reason.startswith("changed:") and BUILD_ONLY is not None
                and (b.vendor, b.arch) != PTX_SET):
            stem = b.name[len("_mojolearn_"):] if b.name != "_mojolearn" else "core"
            if stem not in BUILD_ONLY and stem.removesuffix("_host") not in BUILD_ONLY:
                decision, reason = "REUSE", "release owner: not in MOJOLEARN_RELEASE_BUILD_ONLY (" + reason + ")"
        rows.append(dict(b.row(), decision=decision, reason=reason,
                         identity=cur, identity_digest=digest_of(cur) if cur else None,
                         previous_digest=digest_of(old) if old else None,
                         reuse_from=dict(origin) if decision == "REUSE" else None))
    if prev is None or prev.get("linux") is None:
        rt_decision, rt_reason = "BUILD", "no published Linux wheel"
    elif prev_runtime is None:
        rt_decision, rt_reason = "BUILD", "previous release: no runtime identity"
    elif unreadable(prev_runtime) or prev_runtime.get("schema") != rt.get("schema"):
        rt_decision, rt_reason = "BUILD", "previous release: " + (
            unreadable(prev_runtime) or "identity recorded as %s" % prev_runtime.get("schema"))
    elif digest_of(rt) == digest_of(prev_runtime):
        rt_decision, rt_reason = "REUSE", "identity unchanged"
    else:
        rt_decision, rt_reason = "BUILD", "changed: " + ", ".join(
            k for k in sorted(set(rt) | set(prev_runtime)) if rt.get(k) != prev_runtime.get(k))
    runtime = dict(decision=rt_decision, reason=rt_reason, identity=rt, identity_digest=digest_of(rt),
                   previous_digest=digest_of(prev_runtime) if prev_runtime else None,
                   reuse_from=dict(origin) if rt_decision == "REUSE" else None)
    ptx_proof = _settle_ptx(rows, rt_decision, prev, evidence_root, origin)
    score = sum(r["decision"] == "REUSE" for r in rows) + (rt_decision == "REUSE")
    return dict(source=prev, rows=rows, runtime=runtime, prev_source=prev_source, score=score, ptx_proof=ptx_proof)


def _ptx_device_rows(rows):
    return [r for r in rows if r["target"] == LINUX and r["tier"] != "host" and (r["vendor"], r["arch"]) == PTX_SET]


def _refuse_ptx(rows, why):
    for r in _ptx_device_rows(rows):
        if r["decision"] == "REUSE":
            r.update(decision="BUILD", reason=PTX_REASON + ": " + why, reuse_from=None)


def _settle_ptx(rows, rt_decision, prev, evidence_root, origin):
    """The PTX rows of a plan against `prev`, after every row is decided.

    A PTX binding with an unchanged identity is REUSE, like any other. When
    some PTX binding builds, the PTX leg runs and proves its whole set: nothing
    more is needed. When none builds, the set is the published one, taken
    whole with its rebound PTX_BASELINE.json; that needs the leg's retained
    original proof (ptx_proof_source) whose set identity has today's device
    identities, and an unchanged runtime closure (the original stage manifest
    lists the runtime bytes). Without them every PTX row builds, with the
    missing input named. Returns the proof source (its summary) or None."""
    ptx = _ptx_device_rows(rows)
    if not ptx or any(r["decision"] != "REUSE" for r in ptx):
        return None
    if prev and prev.get("pending"):
        # a dry run against a base still building: its sm_80 leg will hold the proof (base_build)
        return dict(source="the pending base build %s (its sm_80 leg)" % prev.get("version"), pending=True)
    if rt_decision != "REUSE":
        _refuse_ptx(rows, "the runtime closure changes, so the published set's original stage inventory does not hold")
        return None
    proof, why = ptx_proof_source(prev, evidence_root)
    if proof is None:
        _refuse_ptx(rows, "no retained build proof of the leg that built it: " + why)
        return None
    original = normalized_set_identity(proof["original_set_identity"])["bindings"]
    moved = [r["name"] for r in ptx if original.get(r["key"]) != r["identity_digest"]]
    if moved:
        _refuse_ptx(rows, "the leg that built the published PTX set built other inputs for " + ", ".join(moved[:4]))
        return None
    return {k: v for k, v in proof.items() if k != "shipped"}


def set_identity(plan, vendor, arch):
    """What a Linux build leg of (vendor, arch) produces, as one digest: the
    identity of every binding of its set, of every host binding (every leg
    builds them) and of the runtime closure it stages. Two plans with the same
    digest ask the leg for the same bytes. A binding without a readable
    identity (a new one, an unreadable pin) makes the set unreusable: None."""
    rows = {}
    for r in plan_rows(plan, LINUX):
        if r["tier"] == "host" or (r["vendor"], r["arch"]) == (vendor, arch):
            if not r.get("identity_digest") or unreadable(r.get("identity")):
                return None
            rows[r["key"]] = r["identity_digest"]
    rt = plan["runtime"]
    if not rows or not rt.get("identity_digest") or unreadable_runtime(rt.get("identity")):
        return None
    doc = dict(set=f"{vendor}/{arch}", bindings=rows, runtime=rt["identity_digest"])
    # PTX_BASELINE.json binds the current core through a fresh release admission
    # of the original complete proof. Its metadata does not change binary inputs.
    return dict(doc, digest=digest_of(doc))


def unreadable_runtime(ident):
    if not ident or not (ident.get("toolchain") or {}).get("packages"):
        return "no Mojo/MAX packages"
    if any(v is None for v in (ident.get("builders") or {}).values()):
        return "builder script missing"
    if not ident.get("image") or any(v is None for v in ident["image"].values()):
        return "box image pin unreadable"
    return None


def plan_rows(plan, target=None, decision=None):
    return [r for r in plan["rows"] if (target is None or r["target"] == target)
            and (decision is None or r["decision"] == decision)]


def set_name(r):
    if r["tier"] == "host":
        return "host" if r["target"] == LINUX else "macos host"
    return f"{r['vendor']}/{r['arch']}" if r["target"] == LINUX else "macos " + r["tier"]


def render(plan, full=False):
    """The decision table. Every BUILD row with its reason; REUSE rows one per
    line under --full, counted otherwise."""
    prev = plan.get("previous") or {}
    out = ["== binding reuse plan for %s against %s" % (
        plan["commit"][:12], f"{prev.get('version')} {prev.get('channel') or 'pypi'} "
        f"({(prev.get('source_commit') or '?')[:12]})" if prev else "NO PUBLISHED RELEASE RECORD")]
    out.append("   previous identities from: " + plan["previous_identities_from"])
    for c in plan.get("considered") or []:
        out.append("   source %s %-8s %s: %s%s" % (
            "*" if c["chosen"] else " ", c.get("version"), c.get("channel"), (c.get("source_commit") or "?")[:12],
            f" unusable ({c['unusable']})" if c.get("unusable") else f" reuses {c['reuse']}"))
    groups = {}
    for r in plan["rows"]:
        groups.setdefault(set_name(r), []).append(r)
    out.append("   %-20s %5s %5s  %s" % ("set", "REUSE", "BUILD", "leg"))
    for name, rs in groups.items():
        n_r = sum(r["decision"] == "REUSE" for r in rs)
        n_b = len(rs) - n_r
        leg = ""
        if name in ("cuda/sm_90a", "cuda/sm_89", "cuda/sm_80", "hip/gfx942"):
            leg_name = name.replace("/", "-")
            leg = leg_name + ": " + plan["leg_reasons"][leg_name] if leg_name in plan["legs"] else "none"
            if name == "%s/%s" % PTX_SET and leg_name not in plan["legs"] and plan.get("ptx_proof"):
                leg = "none: the published set, rebound from " + plan["ptx_proof"]["source"]
        out.append("   %-20s %5d %5d  %s" % (name, n_r, n_b, leg))
    rt = plan["runtime"]
    out.append("   %-20s %5d %5d  %s" % ("runtime .libs", rt["decision"] == "REUSE", rt["decision"] == "BUILD", rt["reason"]))
    out.append("   legs to launch: " + (", ".join(plan["legs"]) or "none (nothing rented for builds)"))
    if plan.get("families"):
        import release_families
        out += ["   " + line for line in release_families.render(plan["families"])]
    builds = plan_rows(plan, decision="BUILD")
    if builds:
        out.append("   BUILD:")
        for r in builds:
            out.append("     %-5s %-20s %-44s %s" % ("BUILD", set_name(r), r["set_rel"], r["reason"]))
    reuses = plan_rows(plan, decision="REUSE")
    if reuses and full:
        out.append("   REUSE (from %s %s, identity digest):" % (prev.get("version"), prev.get("channel") or "pypi"))
        for r in reuses:
            out.append("     %-5s %-20s %-44s %s" % ("REUSE", set_name(r), r["set_rel"], r["identity_digest"][:16]))
    elif reuses:
        out.append("   REUSE: %d bindings from %s %s (--full lists them)" % (
            len(reuses), prev.get("version"), prev.get("channel") or "pypi"))
    out += render_units(plan)
    return "\n".join(out)


def unit_counts(plan):
    """{"vendor/arch": (BUILD units, REUSE units)} of a base-reusing plan, counted over the launched legs' sets
    and over the sets whose leg does not run (all REUSE)."""
    return {s: (sum(u["decision"] == "BUILD" for u in us), sum(u["decision"] == "REUSE" for u in us))
            for s, us in (plan.get("units") or {}).items()}


def render_units(plan):
    if not plan.get("units"):
        return []
    prev = plan.get("previous") or {}
    out = ["   SHARD UNITS against the base build %s%s (REUSE: no shard job; the assemble job takes the base's "
           "archive from the binding cache):" % (prev.get("version"), " (pending)" if prev.get("pending") else "")]
    total = sum(len(us) for us in plan["units"].values())
    built = 0
    for s, us in plan["units"].items():
        leg = s.replace("/", "-") in plan["legs"]
        b = [u for u in us if u["decision"] == "BUILD"]
        built += len(b) if leg else 0
        out.append("     %-12s BUILD %2d  REUSE %2d  %s" % (s, len(b), len(us) - len(b),
                                                         "leg runs" if leg else "no leg: the base's set"))
        for u in b if leg else []:
            out.append("       BUILD %-52s %s" % (u["unit"], u["reason"][:200]))
    if total and built == sum(len(us) for s, us in plan["units"].items() if s.replace("/", "-") in plan["legs"]) \
            and plan["legs"]:
        out.append("     FULL BUILD: every unit of every launched leg reads %s" % plan.get("candidate_defines"))
    return out


# ---------------------------------------------------------------- published bytes
def published_wheel(prev, platform, evidence_root, download=True):
    """The previous release's wheel for `platform`, verified by sha256 against
    the record: a local copy under the evidence root when one is there (a
    candidate's own build directory first), otherwise fetched from the index
    it was published to (PyPI, or TestPyPI for a candidate). Refuses anything
    whose digest differs."""
    info = prev.get(platform)
    if not info:
        raise SystemExit(f"release_reuse: the previous release published no {platform} wheel")
    name, want = info["wheel"], info["sha256"]
    ev = Path(evidence_root)
    store = ev / "release" / "published"
    candidates = []
    if prev.get("build_dir"):
        own = Path(prev["build_dir"])
        candidates += [own / "linux" / "final" / name, own / "macos" / name]
    candidates += [store / name]
    candidates += sorted((ev / "release" / prev["version"]).glob(f"*/linux/final/{name}"))
    candidates += sorted((ev / "release" / prev["version"]).glob(f"*/macos/{name}"))
    passed_over = []
    for c in candidates:
        if c.is_file():
            if sha256(c) == want:
                return c
            # a wheel of the same name from another freeze of that release (a
            # release refrozen before publication leaves one behind): not the
            # published bytes, so not this one, and no reason to stop looking
            passed_over.append(c)
    if not download:
        if passed_over:
            raise SystemExit(f"release_reuse: no local copy of the published {name} (sha256 {want[:12]}); "
                             f"passed over {len(passed_over)} of another freeze: {', '.join(str(c) for c in passed_over)}")
        return None
    project = name.split("-")[0].replace("_", "-")      # mojolearn, mojolearn-nvidia, mojolearn-amd
    channel = prev.get("channel") or "pypi"
    index = INDEX_JSON.get(channel)
    if index is None:
        raise SystemExit(f"release_reuse: no index for channel {channel!r}; refusing to reuse")
    with urllib.request.urlopen(index.format(project=project, version=prev["version"]), timeout=30) as r:
        files = json.load(r).get("urls", [])
    urls = [f["url"] for f in files if f.get("filename") == name and f.get("digests", {}).get("sha256") == want]
    if not urls:
        raise SystemExit(f"release_reuse: {channel} does not serve {name} with sha256 {want[:12]}; refusing to reuse")
    store.mkdir(parents=True, exist_ok=True)
    tmp = store / (name + ".part")
    with urllib.request.urlopen(urls[0], timeout=120) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh)
    if sha256(tmp) != want:
        tmp.unlink()
        raise SystemExit(f"release_reuse: the download of {name} does not match the recorded sha256; refusing")
    tmp.replace(store / name)
    return store / name


def linux_payload(whl):
    with zipfile.ZipFile(whl) as z:
        names = [n for n in z.namelist() if n.endswith(".dist-info/LINUX_PAYLOAD.json")]
        if len(names) != 1:
            raise SystemExit(f"release_reuse: {whl} carries no LINUX_PAYLOAD.json")
        return json.loads(z.read(names[0]))


def payload_runtime_mismatches(whl):
    """The runtime members of WHL whose bytes differ from its own LINUX_PAYLOAD runtime_sha256 (or are missing),
    as 'member: got X, payload Y' lines. The pack step refuses a final wheel with any: a B arm reuses the runtime
    closure from its base wheel against exactly these records (extract_member), so a base that disagrees with
    itself is refused at the base's pack instead of at every arm's assemble. A member the wheel does not carry is
    skipped (a split plugin's payload lists the shared closure that ships in the core wheel)."""
    with zipfile.ZipFile(whl) as z:
        names = [n for n in z.namelist() if n.endswith(".dist-info/LINUX_PAYLOAD.json")]
        if len(names) != 1:
            return []           # no payload, nothing a B arm could reuse against (linux_payload refuses it there)
        payload = json.loads(z.read(names[0]))
    out = []
    with zipfile.ZipFile(whl) as z:
        members = set(z.namelist())
        for member, want in sorted((payload.get("runtime_sha256") or {}).items()):
            if member not in members:
                continue
            got = hashlib.sha256(z.read(member)).hexdigest()
            if got != want:
                out.append(f"{member}: got {got[:12]}, payload {want[:12]}")
    return out


def extract_member(z, member, dest, want_sha=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = z.read(member)
    got = hashlib.sha256(data).hexdigest()
    if want_sha is not None and got != want_sha:
        raise SystemExit(f"release_reuse: {member} in the published wheel has sha256 {got[:12]}, "
                         f"its payload says {want_sha[:12]}; refusing to reuse")
    dest.write_bytes(data)
    os.chmod(dest, 0o755)
    return got


def elf_driver_libs(paths):
    """The vendor driver libraries the set's binaries NEED but do not ship
    (stage_libs.py's classes), read from the ELF headers of the published
    bytes; audit.sh excludes exactly these."""
    driver = set()
    for p in paths:
        needed, _, _ = stage_libs.elf_dynamic(p)
        for dep in needed:
            if any(dep.startswith(x) for x in stage_libs.DRIVER_PREFIXES):
                driver.add(dep)
    return sorted(driver)


def binding_files(set_dir, row):
    """Physical files supplying a binding, including a merged file's index."""
    target = Path(set_dir) / row["set_rel"]
    if target.is_file():
        return [target]
    index = target.parent / "_mojolearn_merged.json"
    if not index.is_file():
        return []
    doc = json.loads(index.read_text())
    files = doc.get("files")
    if doc.get("format") != 1 or not isinstance(files, dict):
        raise SystemExit(f"release_reuse: invalid merged index {index}")
    matches = [name for name, members in files.items() if row["name"] in members]
    if len(matches) != 1:
        raise SystemExit(f"release_reuse: merged index {index} must name {row['name']} exactly once")
    name = matches[0]
    binary = index.parent / name
    if Path(name).name != name or not name.endswith(".so") or not binary.is_file():
        raise SystemExit(f"release_reuse: missing or unsafe merged binary {name} in {index}")
    return [binary, index]


def _take_owner_host(sdir, key, host_from):
    """Replace set SDIR's host/ with the host owner's (HOST_LEG) and refuse
    unless its runtime closure is the owner's byte for byte."""
    owner_dir = Path(host_from["dir"])
    mine = {p.name: sha256(p) for p in sorted((sdir / ".libs").glob("*")) if p.is_file()}
    theirs = {p.name: sha256(p) for p in sorted((owner_dir / ".libs").glob("*")) if p.is_file()}
    if not mine or mine != theirs:
        raise SystemExit(f"release_reuse: {key} is taken with the host owner's bindings and its "
                         f"runtime closure differs from {host_from['name']}'s; it must be rebuilt")
    if not (owner_dir / "host").is_dir():
        raise SystemExit(f"release_reuse: the host owner {host_from['name']} has no host/ at {owner_dir}")
    shutil.rmtree(sdir / "host", ignore_errors=True)
    shutil.copytree(owner_dir / "host", sdir / "host", symlinks=False)


MERGED_INDEX = "_mojolearn_merged.json"


def published_group(z, members, payload, row):
    """(group archive path, its members, index archive path) of the merged
    file that ships a binding in a merged published wheel, or None when the
    wheel ships the binding as its own file. A merged wheel
    (MOJOLEARN_MERGED_BINDINGS, the Linux default since 2026-10-26) has no
    per-binding member: its unit of reuse is the merged file, taken only when
    every binding it serves is REUSE (place_merged)."""
    if row["archive_path"] in members:
        return None
    adir = row["archive_path"].rsplit("/", 1)[0]
    index = adir + "/" + MERGED_INDEX
    if index not in members:
        return None
    doc = json.loads(z.read(index))
    files = doc.get("files")
    if doc.get("format") != 1 or not isinstance(files, dict):
        raise SystemExit(f"release_reuse: invalid merged index {index} in the published wheel")
    found = [g for g, ms in files.items() if isinstance(ms, list) and row["name"] in ms]
    if len(found) != 1 or Path(found[0]).name != found[0] or not found[0].endswith(".so"):
        raise SystemExit(f"release_reuse: the published merged index {index} must name {row['name']} exactly once")
    return adir + "/" + found[0], list(files[found[0]]), index


def published_index_sha(payload, index):
    for name, rec in (payload.get("merged_indexes") or {}).items():
        if legacy_archive_path(name) == index:
            return (rec or {}).get("sha256")
    return None


def place_merged(z, members, payload, sdir, key, vendor, rows_here, group, reused, built, say):
    """Place one published merged file into set SDIR when EVERY binding it
    serves is REUSE in this plan (else the file is built: its bytes stay the
    leg's, and `built` says whether a leg built them). As for a per-binding
    file, an NVIDIA rebuild must reproduce the published bytes. The published
    index ships beside it unless the leg wrote one with the same file map."""
    garch, names, index = group
    by_name = {r["name"]: r for r in rows_here}
    member_rows = [by_name.get(n) for n in names]
    rel_dir = Path(next(r for r in member_rows if r is not None)["set_rel"]).parent
    target = sdir / rel_dir / Path(garch).name
    if any(r is None or r["decision"] != "REUSE" for r in member_rows):
        if not built or not target.is_file():
            missing = [n for n, r in zip(names, member_rows) if r is None or r["decision"] != "REUSE"]
            raise SystemExit(f"release_reuse: {key} {Path(garch).name} serves {', '.join(missing[:4])} to BUILD "
                             "and no leg built it")
        say(f"  {key} {(rel_dir / Path(garch).name).as_posix()}: built by the leg (it also serves a binding to BUILD)")
        return
    want = (payload.get("extensions") or {}).get(garch)
    if want is None:
        # a merged host file: every host binding it serves names it and its sha256
        hosts = {(h or {}).get("sha256") for h in (payload.get("host_native") or {}).values()
                 if legacy_archive_path((h or {}).get("archive_path") or "") == garch}
        want = hosts.pop() if len(hosts) == 1 else None
    if want is None:
        raise SystemExit(f"release_reuse: {garch} is not in the published wheel's payload")
    rebuilt = sha256(target) if target.is_file() else None
    rebuilt_bytes = target.read_bytes() if rebuilt is not None else None
    got = extract_member(z, garch, target, want)
    owner_only = all(str(r.get("reason", "")).startswith("release owner:") for r in member_rows)
    host_file = (payload.get("extensions") or {}).get(garch) is None
    if rebuilt is not None and rebuilt != got and vendor in ("cuda", "cpu") and not owner_only:
        # The leg built this file from the frozen source and its bytes differ from the published
        # file with the same recorded identity. 0.8.64: the published 0.8.63 sm_80 cluster file was built
        # at 6b2e4bc3208d, before a kmeans host change in its closure, and admitted under the rebound
        # 0.8.63 identity; the guard cannot tell that from build-CPU variance (docs/MODULAR_ASKS.md:207).
        # Either way the leg's build is the frozen source's: pack it, never the stale published copy. For a
        # host file this also keeps every set's host bytes equal to the host owner's build proof
        # (bindings/linux/ptx_reuse.py); 0.8.64's sm_89 and sm_80 legs both rebuilt neural_host as b02d72c83e8e.
        target.write_bytes(rebuilt_bytes)
        say(f"  NOTE {key} {target.name}: the leg's rebuild {rebuilt[:12]} differs from the published {got[:12]}; "
            "the leg's bytes (the frozen source) are packed")
        return
    if rebuilt is not None and rebuilt != got:
        # A merged HOST file's bytes depend on the build machine's CPU (docs/MODULAR_ASKS.md:207), so a
        # rebuild on another runner cannot be held to the published bytes; its bindings' identities are
        # unchanged, so the published (identity-verified) bytes are packed. Device files must reproduce.
        if vendor in ("cuda", "cpu") and not owner_only and not host_file:
            raise SystemExit(f"release_reuse: the {key} leg rebuilt {target.name} with different bytes "
                             f"({rebuilt[:12]} against the published {got[:12]}) although every binding it serves "
                             "has an unchanged identity; an NVIDIA rebuild must reproduce. Find the cause before reusing.")
        say(f"  NOTE {key} {target.name}: the leg's rebuild differs ({rebuilt[:12]}); the published bytes "
            f"{got[:12]} are packed")
    rel = (rel_dir / target.name).as_posix()
    reused[rel] = dict(sha256=got, archive_path=garch, rebuilt_sha256=rebuilt,
                       binding_identities={r["name"]: r["identity_digest"] for r in member_rows})
    published = json.loads(z.read(index))
    mine = sdir / rel_dir / MERGED_INDEX
    if mine.is_file():
        if (json.loads(mine.read_text()).get("files") or {}) != published.get("files"):
            raise SystemExit(f"release_reuse: the {key} leg's {(rel_dir / MERGED_INDEX).as_posix()} maps other "
                             "files than the published one; a published merged file cannot ship beside it")
    else:
        irel = (rel_dir / MERGED_INDEX).as_posix()
        reused[irel] = dict(sha256=extract_member(z, index, mine, published_index_sha(payload, index)),
                            archive_path=index)


def assemble_linux(plan, whl, legs, dest, say=print, leg_reuse=None, host_owner=None):
    """The set directories pack_wheel.py packs, one per (vendor, arch): a
    leg's set copied whole when the leg ran, the set of a completed leg of an
    earlier freeze when tools/release.py admitted it (`leg_reuse`: its set
    identity and build tooling equal this freeze's), else synthesized from
    the published wheel; then the plan's REUSE bindings, host bindings and
    the runtime closure written from the published bytes, each verified
    against the wheel's payload, with reuse.json naming every reused file and
    where it came from (`source` release or leg).

    `legs` maps "vendor-arch" to the sets/<vendor>/<arch> directory of a leg
    that built at this freeze; `leg_reuse` maps "vendor-arch" to
    {"dir": that directory of the earlier leg, "origin": {source_commit, leg,
    proof_sha256, admitted_for, set_identity_digest, tooling_digest, ...}}.
    `whl` (the published wheel) may be None when nothing is taken from it.
    A `leg_reuse` entry with "host_from" ({name, dir, origin} of the host
    owner) is a leg taken by its compile requirements: its host/ is the
    owner's. `host_owner` (the same shape) is given when the host owner itself
    was taken from an earlier freeze: every leg built at this freeze then
    ships the owner's host/ too, so one host set ships everywhere.
    Returns {"vendor/arch": set dir}."""
    prev = plan["previous"] or {}
    leg_reuse = leg_reuse or {}
    need_published = bool(plan_rows(plan, LINUX, "REUSE")) or plan["runtime"]["decision"] == "REUSE" or any(
        not legs.get(f"{v}-{a}") and not leg_reuse.get(f"{v}-{a}") for v, a in LINUX_SETS)
    if need_published and whl is None:
        raise SystemExit("release_reuse: the plan takes bytes from the published wheel and none was given")
    payload, origin, members = {}, None, set()
    if whl is not None:
        payload = linux_payload(whl)
        if payload.get("source_commit") != prev.get("source_commit"):
            raise SystemExit("release_reuse: the published wheel's payload names commit %s, the record %s" % (
                (payload.get("source_commit") or "?")[:12], (prev.get("source_commit") or "?")[:12]))
        origin = dict(version=prev["version"], source_commit=prev["source_commit"], wheel=Path(whl).name,
                      wheel_sha256=sha256(whl), channel=prev.get("channel") or "pypi")
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    rows = {r["archive_path"]: r for r in plan_rows(plan, LINUX)}
    host_rows = [r for r in rows.values() if r["tier"] == "host"]
    out = {}
    z = zipfile.ZipFile(whl) if whl is not None else None
    try:
        if z is not None:
            members = set(z.namelist())
        shared = payload.get("runtime_layout") == "shared"
        for vendor, arch in LINUX_SETS:
            key = f"{vendor}/{arch}"
            name = f"{vendor}-{arch}"
            leg = legs.get(name)
            old = leg_reuse.get(name)
            sdir = dest / vendor / arch
            reused, from_legs = {}, {}
            gpu = [r for r in rows.values() if r["tier"] != "host" and (r["vendor"], r["arch"]) == (vendor, arch)]
            if leg:
                shutil.copytree(leg, sdir, symlinks=False)
                say(f"  {key}: the leg's set copied from {leg}")
                if host_owner and name != host_owner["name"]:
                    _take_owner_host(sdir, key, host_owner)
                    from_legs[host_owner["name"]] = dict(host_owner["origin"])
                    for r in host_rows:
                        for p in binding_files(sdir, r):
                            rel = p.relative_to(sdir).as_posix()
                            rec = reused.setdefault(rel, dict(sha256=sha256(p), source="leg", leg=host_owner["name"]))
                            rec.setdefault("binding_identities", {})[r["name"]] = r["identity_digest"]
                    say(f"  {key}: host bindings of {host_owner['name']} (the host owner, taken whole)")
            elif old:
                # A COMPLETED LEG OF AN EARLIER FREEZE whose set identity and
                # build tooling equal this freeze's: every file it built is
                # taken whole, byte for byte, and named in reuse.json.
                shutil.copytree(old["dir"], sdir, symlinks=False)
                from_legs[name] = dict(old["origin"])
                host_from = old.get("host_from")
                if host_from:
                    # TAKEN BY ITS COMPILE REQUIREMENTS (tools/release.py
                    # find_requirement_leg): its device bytes are the earlier
                    # leg's, its host bindings the host owner's, and its
                    # runtime closure must already be the owner's, byte for
                    # byte, or nothing is assembled.
                    _take_owner_host(sdir, key, host_from)
                    from_legs[host_from["name"]] = dict(host_from["origin"])
                for r in gpu + host_rows:
                    source_leg = host_from["name"] if host_from and r in host_rows else name
                    for p in binding_files(sdir, r):
                        rel = p.relative_to(sdir).as_posix()
                        rec = reused.setdefault(rel, dict(sha256=sha256(p), source="leg", leg=source_leg))
                        rec.setdefault("binding_identities", {})[r["name"]] = r["identity_digest"]
                        if rel == r["set_rel"]:
                            rec["identity_digest"] = r["identity_digest"]
                for p in sorted((sdir / ".libs").glob("*")) if (sdir / ".libs").is_dir() else []:
                    if p.is_file():
                        reused[".libs/" + p.name] = dict(sha256=sha256(p), source="leg", leg=name)
                ptx = sdir / "PTX_BASELINE.json"
                if ptx.is_file() and (vendor, arch) != PTX_SET:
                    reused[ptx.name] = dict(sha256=sha256(ptx), source="leg", leg=name)
                say(f"  {key}: the set of leg {name} built at {old['origin']['source_commit'][:12]} taken "
                    + (f"with the host bindings of {host_from['name']} (its own compile requirements retained)"
                       if host_from else f"whole (set identity {old['origin']['set_identity_digest'][:12]} unchanged)"))
            else:
                sdir.mkdir(parents=True)
            if not leg and not old and any(r["decision"] != "REUSE" for r in gpu):
                raise SystemExit(f"release_reuse: {key} has bindings to BUILD and no leg ran")
            placed = set()
            for r in gpu:
                if r["decision"] != "REUSE":
                    continue
                group = published_group(z, members, payload, r)
                if group is not None:
                    if group[0] not in placed:
                        placed.add(group[0])
                        place_merged(z, members, payload, sdir, key, vendor, gpu, group, reused,
                                     bool(leg or old), say)
                    continue
                want = payload.get("extensions", {}).get(r["archive_path"])
                if want is None or r["archive_path"] not in members:
                    raise SystemExit(f"release_reuse: {r['archive_path']} is not in the published {prev['version']} wheel")
                target = sdir / r["set_rel"]
                rebuilt = sha256(target) if target.is_file() else None
                # the gfx rebuild's bytes, read before the published copy replaces them (canonical class below)
                rebuilt_gfx = target.read_bytes() if rebuilt is not None and vendor != "cuda" else None
                got = extract_member(z, r["archive_path"], target, want)
                if rebuilt is not None and rebuilt != got:
                    # RELEASE OWNER OVERRIDE (Andrew 2026-10-13): a row reused only because it is not in
                    # MOJOLEARN_RELEASE_BUILD_ONLY has a changed source closure by definition (for example the dead
                    # deterministic tier deleted in 0.8.44), so a leg's rebuild differs from the published bytes in
                    # embedded source line numbers. That is expected: the published bytes ship, with a note. A row
                    # whose identity is really unchanged still has to reproduce on NVIDIA.
                    if vendor == "cuda" and not str(r.get("reason", "")).startswith("release owner:"):
                        raise SystemExit(f"release_reuse: the {key} leg rebuilt {r['set_rel']} with different bytes "
                                         f"({rebuilt[:12]} against the published {got[:12]}) although its identity is "
                                         "unchanged; an NVIDIA rebuild must reproduce. Find the cause before reusing.")
                    why = ("reused by the release owner's MOJOLEARN_RELEASE_BUILD_ONLY; its source changed"
                           if vendor == "cuda" else "gfx942 codegen is not reproducible run to run")
                    if vendor != "cuda":
                        # WHAT KIND OF DIFFERENCE (lane/amd-compile-speed): the canonical class of
                        # tools/compare_gpu_builds.py, REORDERED or SAME-KERNELS (layout only) or
                        # CODE-DIFFERS (compiler output). Informational: the published bytes ship either way.
                        try:
                            import compare_gpu_builds as cgb
                            why += "; canonical class " + cgb.classify(cgb.manifest(rebuilt_gfx),
                                                                         cgb.manifest(target.read_bytes()))
                        except Exception as exc:  # glue: a note, never a gate
                            why += f"; canonical class not read ({type(exc).__name__})"
                    say(f"  NOTE {key} {r['set_rel']}: the leg's rebuild differs ({rebuilt[:12]}); the published "
                        f"bytes {got[:12]} are packed ({why})")
                reused[r["set_rel"]] = dict(sha256=got, archive_path=r["archive_path"], identity_digest=r["identity_digest"],
                                            rebuilt_sha256=rebuilt)
            # the host bindings: the published copy where the plan says so,
            # the leg's otherwise (a set without a leg takes a leg's copy)
            for r in host_rows:
                rec = payload.get("host_native", {}).get(r["name"], {})
                target = sdir / r["set_rel"]
                group = published_group(z, members, payload, r) if r["decision"] == "REUSE" else None
                if group is not None:
                    if group[0] not in placed:
                        placed.add(group[0])
                        place_merged(z, members, payload, sdir, key, "cpu", host_rows, group, reused,
                                     bool(binding_files(sdir, r)), say)
                    continue
                if r["decision"] == "REUSE":
                    want = rec.get("sha256")
                    if want is None or r["archive_path"] not in members:
                        raise SystemExit(f"release_reuse: {r['archive_path']} is not in the published {prev['version']} wheel")
                    rebuilt = sha256(target) if target.is_file() else None
                    got = extract_member(z, r["archive_path"], target, want)
                    if rebuilt is not None and rebuilt != got:
                        # RELEASE OWNER OVERRIDE (Andrew 2026-10-13): as for the GPU rows above, a host row reused only
                        # because it is not in MOJOLEARN_RELEASE_BUILD_ONLY has a changed source closure, so the leg's
                        # rebuild differs; the published bytes ship with a note. A truly unchanged host row must reproduce.
                        if not str(r.get("reason", "")).startswith("release owner:"):
                            raise SystemExit(f"release_reuse: the {key} leg built host binding {r['name']} with bytes "
                                             f"{rebuilt[:12]}, the published copy is {got[:12]}, and its identity is "
                                             "unchanged. A host build must reproduce; find the cause.")
                        say(f"  NOTE {key} host {r['name']}: the leg's build differs ({rebuilt[:12]}); the published "
                            f"bytes {got[:12]} are packed (reused by the release owner's MOJOLEARN_RELEASE_BUILD_ONLY; "
                            "its source changed)")
                    reused[r["set_rel"]] = dict(sha256=got, archive_path=r["archive_path"], identity_digest=r["identity_digest"],
                                                rebuilt_sha256=rebuilt)
                elif not binding_files(sdir, r):
                    built = [(n, d / r["set_rel"]) for n, d in legs.items() if (d / r["set_rel"]).is_file()]
                    taken = [(n, o) for n, o in leg_reuse.items() if (Path(o["dir"]) / r["set_rel"]).is_file()]
                    if built:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(built[0][1], target)
                    elif taken:
                        n, o = taken[0]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(Path(o["dir"]) / r["set_rel"], target)
                        from_legs[n] = dict(o["origin"])
                        reused[r["set_rel"]] = dict(sha256=sha256(target), source="leg", leg=n,
                                                    identity_digest=r["identity_digest"])
                    else:
                        raise SystemExit(f"release_reuse: host binding {r['name']} must be built and no leg built it")
            # the runtime closure
            libs = sdir / ".libs"
            if plan["runtime"]["decision"] == "REUSE":
                prefix = "mojolearn/.libs/" if shared else f"mojolearn/{vendor}/.libs/"
                if libs.exists():
                    shutil.rmtree(libs)
                for k in [k for k in reused if k.startswith(".libs/")]:
                    del reused[k]
                for member, want in sorted(payload.get("runtime_sha256", {}).items()):
                    if member.startswith(prefix):
                        got = extract_member(z, member, libs / member[len(prefix):], want)
                        reused[".libs/" + member[len(prefix):]] = dict(sha256=got, archive_path=member)
                if not libs.is_dir() or not any(libs.iterdir()):
                    raise SystemExit(f"release_reuse: no runtime closure under {prefix} in the published wheel")
            elif not libs.is_dir():
                built = [d / ".libs" for d in legs.values() if (d / ".libs").is_dir()]
                taken = [(n, Path(o["dir"]) / ".libs", o) for n, o in leg_reuse.items() if (Path(o["dir"]) / ".libs").is_dir()]
                if built:
                    shutil.copytree(built[0], libs)
                elif taken:
                    n, src, o = taken[0]
                    shutil.copytree(src, libs)
                    from_legs[n] = dict(o["origin"])
                    for p in sorted(libs.iterdir()):
                        reused[".libs/" + p.name] = dict(sha256=sha256(p), source="leg", leg=n)
                else:
                    raise SystemExit("release_reuse: the runtime closure must be built and no leg built it")
            if not leg and not old:
                # the physical files (a merged set ships one file per group)
                exts = sorted({f for r in gpu for f in binding_files(sdir, r) if f.suffix == ".so"})
                staged = [dict(name=p.name, sha256=sha256(p), bytes=p.stat().st_size) for p in sorted(libs.iterdir())]
                manifest = dict(schema="mojolearn.linux.reused-set-manifest.v1", set=str(sdir), reused_from=origin,
                                bytes_extensions=sum(p.stat().st_size for p in exts),
                                bytes_staged_libs=sum(s["bytes"] for s in staged), staged_libs=staged,
                                driver_libs_not_staged=elf_driver_libs(exts))
                (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            if old and not leg and (vendor, arch) == PTX_SET:
                # Only metadata is regenerated, after all byte replacements.
                # It is not falsely listed among byte-identical reused files.
                try:
                    rebind_manifest(sdir, old["dir"], old["origin"], plan.get("commit"),
                                    set_identity(plan, vendor, arch), host_owner=old.get("host_from"))
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    raise SystemExit(f"release_reuse: cannot admit completed PTX leg: {exc}") from exc
            if origin is not None or reused:
                doc = dict(schema=REUSE_SCHEMA, set=key, from_release=origin, files=reused)
                if from_legs:
                    doc["from_legs"] = from_legs
                (sdir / "reuse.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
            n_leg = sum(1 for r in reused.values() if r.get("source") == "leg")
            say(f"  {key}: {len(reused) - n_leg} file(s) taken from {origin['wheel'] if origin else 'no published wheel'}"
                + (f", {n_leg} from the earlier leg(s) {', '.join(sorted(from_legs))}" if n_leg else "")
                + ("" if leg or old else " (no leg; set synthesized)"))
            out[key] = sdir
    finally:
        if z is not None:
            z.close()
    return out


def assemble_macos(plan, whl, dest, say=print):
    """The reused macOS bindings extracted from the published wheel into
    dest/bindings/mojolearn/..., verified against the wheel's RECORD, and
    dest/macos-plan.json for build_release_wheel.sh: repo-relative output
    path -> {sha256, archive_path, release}."""
    prev = plan["previous"]
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    files = {}
    with zipfile.ZipFile(whl) as z:
        names = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")]
        record = {}
        for line in z.read(names[0]).decode().splitlines():
            parts = line.split(",")
            if len(parts) == 3 and parts[1].startswith("sha256="):
                import base64
                raw = base64.urlsafe_b64decode(parts[1][7:] + "=" * (-len(parts[1][7:]) % 4))
                record[parts[0]] = raw.hex()
        for r in plan_rows(plan, MACOS, "REUSE"):
            want = record.get(r["archive_path"])
            if want is None:
                # A merged wheel (MOJOLEARN_MERGED_BINDINGS=1) ships one file per
                # group, so no member has published bytes of its own to reuse.
                if any(n.endswith("/_mojolearn_merged.json") for n in record):
                    raise SystemExit(f"release_reuse: the published macOS wheel {Path(whl).name} ships merged "
                                     f"bindings, so {r['archive_path']} has no bytes of its own to reuse; build "
                                     "the macOS wheel in the merged layout (the default) or without a reuse plan")
                raise SystemExit(f"release_reuse: {r['archive_path']} is not in the published macOS wheel's RECORD")
            # a plan row carries archive_path, not package_rel (Binding.package_rel
            # is "bindings/" + archive_path, where build_release_wheel.sh writes it);
            # 0.8.19 was the first release to reuse a macOS binding and hit this
            package_rel = r.get("package_rel") or "bindings/" + r["archive_path"]
            got = extract_member(z, r["archive_path"], dest / package_rel, want)
            files[package_rel] = dict(sha256=got, archive_path=r["archive_path"], identity_digest=r.get("identity_digest"))
    doc = dict(schema="mojolearn.macos.reused-bindings.v1", from_release=dict(
        version=prev["version"], source_commit=prev["source_commit"], wheel=Path(whl).name, wheel_sha256=sha256(whl),
        channel=prev.get("channel") or "pypi"), files=files)
    (dest / "macos-plan.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    say(f"  macOS: {len(files)} binding(s) taken from {Path(whl).name}")
    return dest / "macos-plan.json"


def legacy_archive_path(name):
    """Canonical identity path across the file-ownership migration; bytes stay unchanged."""
    parts = name.split("/")
    if len(parts) > 2 and parts[0] == "mojolearn":
        parts[1] = {"cuda_native": "cuda", "hip_native": "hip", "cuda_ptx": "cuda"}.get(parts[1], parts[1])
    return "/".join(parts)


def record_identities(plan, linux_wheel, macos_wheel, out):
    """binding-identities.json for the release record: every row's identity,
    decision and the sha256 it shipped with, so the next release can decide
    from the record alone (the Apple toolchain included)."""
    shipped = {}
    # linux_wheel is one wheel, or the split set (core and plugins) as a list
    linux = list(linux_wheel) if isinstance(linux_wheel, (list, tuple)) else [linux_wheel]
    for target, whl in [*((LINUX, w) for w in linux), (MACOS, macos_wheel)]:
        if not whl or not Path(whl).is_file():
            continue
        with zipfile.ZipFile(whl) as z:
            names = set(z.namelist())
            hashes = {}

            def supplied(logical, physical, index=None):
                if physical not in names:
                    raise SystemExit(f"release_reuse: missing merged binary {physical} in {Path(whl).name}")
                if physical not in hashes:
                    hashes[physical] = hashlib.sha256(z.read(physical)).hexdigest()
                key = (target, legacy_archive_path(logical))
                value = dict(shipped_sha256=hashes[physical], shipped_archive_path=physical,
                             shipped_wheel=Path(whl).name)
                if index:
                    value["shipped_index"] = dict(archive_path=index,
                        sha256=hashlib.sha256(z.read(index)).hexdigest())
                if key in shipped and shipped[key] != value:
                    raise SystemExit(f"release_reuse: ambiguous shipped binding {target}/{logical}")
                shipped[key] = value

            for n in sorted(names):
                if n.endswith(".so") and n.startswith("mojolearn/"):
                    supplied(n, n)
            # A logical binding can live in a shared production group or a
            # separately compiled development group. Record its actual owner
            # and index bytes; a missing logical filename is not a missing
            # binding. Scope host paths by platform so Apple cannot overwrite
            # the Linux host's hash in a split release.
            for index in sorted(n for n in names if n.startswith("mojolearn/")
                                and n.endswith("/_mojolearn_merged.json")):
                doc = json.loads(z.read(index))
                files = doc.get("files")
                if doc.get("format") != 1 or not isinstance(files, dict):
                    raise SystemExit(f"release_reuse: invalid merged index {index}")
                folder = index.rsplit("/", 1)[0]
                for filename, members in files.items():
                    if (Path(filename).name != filename or not filename.endswith(".so")
                            or not isinstance(members, list)):
                        raise SystemExit(f"release_reuse: unsafe merged binary in {index}")
                    for member in members:
                        if not isinstance(member, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", member):
                            raise SystemExit(f"release_reuse: invalid merged member in {index}")
                        supplied(f"{folder}/{member}.so", f"{folder}/{filename}", index)
    rows = []
    for r in plan["rows"]:
        rows.append(dict(key=r["key"], target=r["target"], archive_path=r["archive_path"], decision=r["decision"],
                         reason=r["reason"], identity=r["identity"], identity_digest=r["identity_digest"],
                         **shipped.get((r["target"], r["archive_path"]), {"shipped_sha256": None}),
                         reuse_from=r.get("reuse_from")))
    prev = plan.get("previous") or {}
    doc = dict(schema="mojolearn.binding-identities.v1", commit=plan["commit"], rows=rows, runtime=plan["runtime"],
               previous=prev.get("version"), previous_channel=prev.get("channel") or ("pypi" if prev else None),
               considered=plan.get("considered"))
    Path(out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("plan",))
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--json", default="", help="write the plan here")
    ap.add_argument("--full", action="store_true", help="list every REUSE row")
    ap.add_argument("--cache", default="", help="identity cache directory (default <evidence>/release/identities)")
    a = ap.parse_args(argv)
    ev = Path(os.environ.get("MOJOLEARN_EVIDENCE_ROOT", os.path.expanduser("~/mojolearn-evidence")))
    cache = Path(a.cache) if a.cache else ev / "release" / "identities"
    plan = make_plan(a.commit, cache, evidence_root=ev)
    print(render(plan, a.full))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
