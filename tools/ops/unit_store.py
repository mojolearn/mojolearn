#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE UNIT STORE: built C library units kept by key, off the box, shared by every box and pod (lane w101-unit-store,
2026-12-14; Andrew: "how can we speed this up").

Why: every fresh NVIDIA pod rebuilt both split libraries (the sm_89 library, 25 units and the front, and the CPU library
beside it) before any device check ran, about 40 minutes on the pod's 14 cores, although most units had not changed
since the last pod built them and the 32-core CPU box builds the same sm_89 library in about 17 minutes (box job
cpc1-0012: 1,028 s). Pods are deleted after 60 idle minutes, so nothing built on one survived.

    unit_store.py build --target T --mode M --out-dir DIR [--split-args "..."]
        THE WRAPPER the library's callers use in place of `capi_build.sh --target T --mode M --split --out-dir DIR`
        (tools/ops/native_testsuite.sh link_build; tools/ops/check_tiers.py lib calls `assemble` itself): every library
        of the column (the front and each unit) whose store key a store holds is fetched, only the misses are built
        (capi_split.py build --units, the per-unit mode: the fetched units are kept rows beside them), and what was built
        is put. With no store configured it runs exactly the capi_build.sh line it replaced.
        --no-generate: the caller wrote the build's generated sources already. --audit-fetched (a directory that
        ships, tools/ops/capi_release_build_job.sh): every library placed from a store passes the build's audits again
        on the placed bytes (`assemble`), or the assembly is red.
    unit_store.py keys --target T --mode M [--json FILE]
        print each library's store key and fields (diagnostics: why a pod missed)
    unit_store.py held --target T --mode M
        print which libraries of this checkout's column the configured directory store holds and which would compile
        (nothing is fetched, compiled or written)

ONE KEY, ANY CHECKOUT, ANY COMMENT (lane w976a, 2026-12-28). A library is taken by every checkout and every store whose
key is equal, and the key names what decides its code and nothing of where or how it is written:
  * the closure by its CODE (core_reach.py BY THEIR CODE): a comment or docstring edit takes the library. The record's
    row then names the seam of the tree that built it, a digest over raw bytes; the equal key says the code on both
    sides of the seam is equal, so a fetched row is given this tree's (`record_problem`), and a kept one too (`reseam`);
  * not THE CHECKOUT'S PATH. Read in the built libraries (`grep` for an absolute path over the stored cluster unit and
    front of macOS): a library holds one path of its checkout, its run path, <checkout>/.pixi/envs/default/lib, and the
    front also names the staging directory, which is one fixed path per machine. (macOS: LC_UUID and the ad hoc signature
    are made from the file's bytes, so they follow the run path.) A fetch points the run path at the checkout it places
    into (check_tiers.py repoint_runtime, on both systems). The compiler's own MODULAR_HOME names the same environment:
    when it lies in this checkout it leaves the key, and what it stood for joins it, `toolchain`: the installed mojo and
    max packages with their versions and builds, read from the environment's conda-meta (`system_fields`).

THE KEY. A library's store key is bincache.key_of of its fields: schema, target, mode, library name and file, platform,
the column's flags, and its LIBRARY BUILD KEY (tools/ops/core_reach.py keys_from_tree: its own staged closure, a unit's
seam with the front, the flags, the build environment, the toolchain pin and the byte-changing build steps, which hold
capi_build.sh and capi_split.py read without their comments: a code edit of either moves every key, a comment edit
none, capi_split.py THE BUILD STEPS ARE KEYED WITHOUT THEIR COMMENTS), whose inputs are read the way the build reads
them, so the same bytes key the same on every box (MOJOLEARN_COMPILE_JOBS unset is "1", the build's default:
capi_split.KEY_ENV_DEFAULTS, which every library build key and verify key reads since 2026-12-15; the rule was this
module's, for the store key only, and the release job and check_tiers build with it set to 1, the GPU job with it unset),
and, beside the build key, THE BOX THE LIBRARY WAS LINKED ON (`system_fields`; audit w101a-unit-store, 2026-12-14): the
OS (os-release ID and VERSION_ID, glibc, machine), the first lines of `ld --version` and `cc --version`, the Mac's own
compilers (bincache.darwin_toolchain, empty off macOS) and the MOJO_ / MODULAR_ build environment the compiler reads
(native_testsuite_cache.ts_build_env, the program cache's own rule). AUDIT: the lane keyed none of it and also took the
C compiler OUT of the build key ("cc builds only libMojolearnMath and the selector"), but `mojo build --emit shared-lib`
LINKS every unit and the front with the box's system linker, its crt objects and its glibc's symbol versions, so a
unit's bytes are also the box's; the program cache keys exactly these fields for the same reason (native_testsuite_cache
THE KEY: "the OS, glibc, linker and C compiler"; bincache.py: the Sep 13 incident, DO 24.04 linked a different binary
than RunPod 22.04 from one source). The CPU box (runpod/base ubuntu2204) and the NVIDIA pods (runpod/pytorch ubuntu22.04)
hit each other when these read alike; when they do not, every library is a miss and is built, never a wrong reuse
(`unit_store.py keys --json` on both names the field). The pinned ptxas of the native-cubin pass is in the key through
tools/ops/cubin_contract.py (KEY_BUILD: the tools are pinned there by sha256); Mojo itself embeds PTX
(cubin_contract.py WHY), so the pod's /usr/local/cuda ptxas (MODULAR_NVPTX_COMPILER_PATH, left out as ts_build_env
leaves it out) decides no stored byte. The verify keys (the key RECORD of the assembled directory, which check_overlay.py
library_keys_problem compares) are untouched: they are written by capi_split.py keys in the caller's own environment,
as capi_build.sh writes them; the record proves the directory is whole, the store key and the sha256 stored with each
file prove what a fetched file is.

THE STORES (`stores_from_env`), tried in this order; a hit from a later one also fills an earlier one:
  1. a directory, MOJOLEARN_UNIT_STORE=<dir>: <dir>/<target>/<mode>/<library>/<key>/{<library file>, record.json,
     meta.json} (the laptop's metal libraries stay local through this one; a box may set it too). Never pruned (AGENTS.md
     "Keep caches"; the check job's disk report states its size, tools/ops/cpu_box_checks_job.sh FREE DISK). The one
     thing removed from it is an entry found damaged at a fetch (`DirStore._remove`): it could never be fetched.
  2. R2, the bucket and credentials path of the native-check program cache (tools/ops/native_testsuite_cache.py,
     tools/bincache.py namespace "lib", objects libstore/v1/split/linux-x86_64/<key>.tar.gz): the Mac lists the objects
     and mints short-lived presigned URLs at submit (tools/ops/unit_store_mint.sh, called by tools/nvidia_central.sh
     central_submit for the three jobs that build the library), staged as a 0600 file named by
     MOJOLEARN_UNIT_STORE_URLS. The box GETs objects that exist and PUTs only into its job's inbox slots, recording each
     upload in MOJOLEARN_UNIT_STORE_UPLOADS (default $MOJOLEARN_RESULTS_DIR/lib-uploads: uploads.tsv and keys/), and
     tools/box_persist.py fetch promotes them to their content address (bincache.py promote --namespace lib: the key is
     re-derived from the recorded fields; a key already holding OTHER bytes is refused loudly, BINCACHE CONFLICT, and the
     existing object kept). The R2 credentials never reach a box. So a unit put by one job is fetched by the jobs SUBMITTED
     AFTER its results were fetched.
  A build or environment naming a fault (bincache.SABOTAGE_RE) uses no store.

WHAT IS STORED AND WHEN. WHEN: as each library finishes, while the others compile (A FINISHED UNIT IS STORED AT ONCE,
lane w645, at EarlyPut below: a killed or capped build loses nothing that finished); what is left (an NVIDIA identical
build, a row put at once that the build then wrote otherwise) at the end of the build, as follows. WHAT: each library
BUILT by a build whose own compile and own checks passed (its audits, the PTX .rn
pin, the native cubin, the architecture read-back, the x86-64-v3 baseline, the hip / air audits and the owned host math,
which capi_split.py runs per library before units.json hashes it, then its exports and no Python link): its file as
built and record.json (the library name and, for a unit, its units.json row: sha256 of those bytes, its seam, families,
tables). capi_split.py build writes a unit's row, and the front's sha256 beside its seams, only for a library that
passed all of that, and `assemble` removes every library it is about to build from the directory first, so a library
in the directory with its recorded bytes after the build is one this build wrote and passed. A RED BUILD KEEPS WHAT
BUILT (2026-12-15; check cpc1-0027 failed on one unit and stored none of the 25 that built, so cpc1-0028 rebuilt all
26): after a failed build those libraries are put too, the failed and missing ones never. A stored library is valid by
its own key whatever another library of the build did: its key holds its whole staged closure, the flags, the toolchain
and the build steps, and a unit's key holds its SEAM with the front; a set is consistent when every unit's seam is the
front's, which is checked wherever units meet a front (`record_problem` at a fetch: the row's seam must be this tree's;
capi_split.py judge_kept_rows and its per-unit seam refusal at every build), never assumed from the store. A unit whose
file is not the bytes its row recorded is not stored. Same key
with other bytes: the directory store refuses and keeps what it has (a UNIT STORE CONFLICT line); in R2 a key the
map lists is not uploaded again (as the program cache), and two jobs that built one key at the same time meet at the Mac's
promote, which refuses the second. (A unit names the runtime directory of the worktree that built it, and the line
numbers of the sources it was compiled from in its bounds checks' messages, so two builders' bytes can differ there
under one key: the first one stored is the one every later build takes.)

ASSEMBLING A DIRECTORY FROM HITS (`assemble`): hits are fetched side by side (a thread pool sized from the cores: they are
I/O), each verified (the manifest's key and fields are the ones this checkout computed, every byte matches its sha256, a
unit's row names this unit, file, front and this checkout's seam with the front), then their RUNPATH is repointed at this
checkout's runtime (tools/ops/check_tiers.py repoint_runtime: a stored .so names the building job's worktree, box job
cpc1-0007 failed on exactly that; a library it could not repoint is a miss, built here), and only then placed into the
directory, each row's sha256 the placed bytes. units.json
keeps every other front's rows and gets the fetched rows and, when the front was fetched, the front's seams of THIS tree
(a unit's key holds its seam, so a fetched unit's seam is this tree's). The misses are built into the same directory by
capi_split.py build --units (judge_kept_rows checks every fetched unit's bytes and seam beside the front, as for any kept
unit); with every library a hit no compile runs and the steps capi_build.sh runs after the split build are run here
(finish_directory). Last, the directory's key record, <front stem>.unit-keys.json, is written by capi_split.py keys from
the units actually present (capi_build.sh writes none for a build of chosen units), so check_overlay.py
library_keys_problem judges it exactly as a fresh build's.

The job log gets one line per library fetched or put (bytes, seconds, where from) and one summary line `unit_store: ...`
(fetched, built, put, bytes and seconds).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import capi_split  # noqa: E402  (the stage, the unit map, the seams, the library file names: one source)
import bincache  # noqa: E402  (key_of, the archive format and its check, presigned GET/PUT, the inbox slots)
import compile_sched  # noqa: E402  (fold_failed_peaks: a failed compile's peak; in no key, as this file is not)
import compile_outcome  # noqa: E402  (units.json's "failed": the units that did not compile)

#: (v2, 2026-12-28: ONE KEY, ANY CHECKOUT, ANY COMMENT)
SCHEMA = "mojolearn.unit-store.v2"
RECORD_SCHEMA = "mojolearn.unit-store-record.v1"
RECORD = "record.json"
NAMESPACE = "lib"  # tools/bincache.py NAMESPACES
UNITS_SCHEMA = "mojolearn.capi-units-built.v1"  # tools/ops/capi_split.py build's units.json
#: build-stage variables that change a library's bytes and are NOT in capi_split.KEY_ENV (audit w101a-unit-store):
#: tools/ops/cubin_contract.py FATBIN_FLAGS (`--compress-all` unless set) decides every sm_89 identical unit's fatbins.
#: Keyed here; the library build key and the verify key miss it too (capi_split.py is a KEY_BUILD file: owed there)
STAGE_ENV = ("MOJOLEARN_FATBIN_FLAGS",)
#: the variables naming the stores (module note THE STORES)
URLS_VAR, UPLOADS_VAR, DIR_VAR = "MOJOLEARN_UNIT_STORE_URLS", "MOJOLEARN_UNIT_STORE_UPLOADS", "MOJOLEARN_UNIT_STORE"


def say(text: str) -> None:
    print("unit_store: " + text, flush=True)


def platform_name() -> str:
    return "%s-%s" % (sys.platform, platform.machine().lower())


def front_file(target: str, mode: str) -> str:
    return "libmojolearn_core" + capi_split.library_suffix(target, mode)


def library_file(name: str, target: str, mode: str) -> str:
    """The file of library `name` ("front" or a unit) of the column, as capi_split.py build names it."""
    if name == "front":
        return front_file(target, mode)
    return "libmojolearn_unit_" + name + capi_split.library_suffix(target, mode)


def workers_default() -> int:
    return max(1, capi_split.fanout.cores_allowed())


# ---------------------------------------------------------------- THE KEY

def system_fields(environ=None, repo: Path = REPO) -> dict:
    """The box a library is linked on (module note THE KEY, audit w101a-unit-store): bincache.os_fields (os-release,
    glibc, machine, `ld --version`, `cc --version`; the host CPU only where no --target-cpu is pinned), the Mac's own
    compilers, the installed mojo and max packages, and the MOJO_ / MODULAR_ build environment by the program cache's
    rule, less a MODULAR_HOME inside REPO's own environment (ONE KEY, ANY CHECKOUT: the packages say what it holds; with
    none of them readable the path stays). A few `--version` calls: once per Keys, before any thread."""
    import native_testsuite_cache
    environ = os.environ if environ is None else environ
    build_env = native_testsuite_cache.ts_build_env(environ)
    installed = bincache.installed_toolchain(repo) or []
    home = build_env.get("MODULAR_HOME", "")
    if installed and home and Path(home).resolve().is_relative_to((Path(repo) / ".pixi" / "envs" / "default").resolve()):
        del build_env["MODULAR_HOME"]
    return {"os": bincache.os_fields(), "apple": bincache.darwin_toolchain(), "toolchain": installed,
            "build_env": build_env, "stage_env": {k: environ.get(k, "-") for k in STAGE_ENV}}


def by_code(flags) -> bool:
    """Whether the build keys of a build with FLAGS hold each file's code (core_reach.raw_flags: else its raw bytes)."""
    import core_reach
    return not core_reach.raw_flags(flags)


def fields_of(target: str, mode: str, name: str, build_key: str, flags, system: dict) -> dict:
    out = {"schema": SCHEMA, "target": target, "mode": mode, "library": name,
           "file": library_file(name, target, mode), "platform": platform_name(), "args": list(flags),
           "build_key": build_key, "system": system}
    if target == "metal":
        # the macOS every kernel is compiled for, which tools/compile_slot.sh gives Apple's compiler as an environment
        # value (lane w943, 2026-12-26): it decides the bytes and is in no flag. A Metal library's key only: every
        # other library keeps the key it had
        out["metal_minimum_macos"] = capi_split.macos_floor.METAL_MINIMUM_MACOS
    return out


class Keys:
    """The store keys of one checkout's column: {library: fields} and {library: key}, and this tree's seam of every unit
    with the front (a fetched unit's row must carry it). `system`: system_fields() of this box when not given.
    `closures`: {library: the files its staged closure reads} of the same walk when the caller asked for them
    (checkout_keys; tools/ops/check_tiers.py THE SEAM REACH), else None. `code`: BUILD holds code keys (`by_code`), so an
    equal key says the code on both sides of a seam is equal; False: a row must carry this tree's seam."""

    def __init__(self, target: str, mode: str, build: dict, seams: dict, flags, system: dict | None = None,
                 closures: dict | None = None, code: bool = False):
        self.target, self.mode, self.flags = target, mode, list(flags)
        self.build, self.seams, self.code = dict(build), dict(seams), bool(code)
        self.closures = closures
        self.system = dict(system) if system is not None else system_fields()
        self.fields = {n: fields_of(target, mode, n, k, self.flags, self.system) for n, k in self.build.items()}
        self.key = {n: bincache.key_of(f) for n, f in self.fields.items()}

    @property
    def names(self) -> list[str]:
        """"front" first, then the units in name order."""
        return (["front"] if "front" in self.build else []) + sorted(n for n in self.build if n != "front")


def checkout_keys(target: str, mode: str, workers: int | None = None, m=None) -> Keys:
    """The store keys of this checkout (module note THE KEY), from ONE staging and ONE walk (as the build stages;
    core_reach.tree_facts): the library build keys over the staged closures, the seams and the closures themselves
    (Keys.closures), the walks across `workers` threads. Seconds to a minute. The sources a build writes must exist
    (tools/ops/write_build_sources.sh): the key stages them."""
    import core_reach
    m = m if m is not None else capi_split.load_map()
    workers = workers or workers_default()
    flags = capi_split.target_flags(target, mode)
    common = core_reach.build_common(target, mode, flags)
    tree = Path(tempfile.mkdtemp(prefix="unit_store_keys_")).resolve()
    try:
        roots = capi_split.stage(m, tree)
        keys, closures, seams = core_reach.tree_facts(tree, roots, common, workers,
                                                      skip=capi_split.identical_key_skip(tree, mode, flags),
                                                      raw=not by_code(flags))
    finally:
        shutil.rmtree(tree, ignore_errors=True)
    return Keys(target, mode, {n: v["key"] for n, v in keys.items()}, seams, flags, closures=closures,
                code=by_code(flags))


# ---------------------------------------------------------------- the stores

def _copy(src: Path, dst: Path) -> int:
    """A COPY (never a hard link: LIEF writes a repointed library in place, which would change the stored bytes)
    through a temporary name; returns the bytes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(".%s.%d.part" % (dst.name, os.getpid()))
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dst.stat().st_size


def entry_files(fields: dict) -> tuple[str, str]:
    return fields["file"], RECORD


#: THE ALARM's record in a directory store (DirStore.put): one line per library built again for a key the store held:
#: UTC time, key, target, mode, library, `same` or `differ`, the bytes that differ, the file's size, the machine that
#: stored it, the machine that built it again. Appended, never pruned; the release's --status prints its `differ` lines
REBUILT_LOG = "REBUILT.tsv"


def bytes_differing(a: Path, b: Path) -> tuple[int, int]:
    """(how many bytes differ between two files, the larger size): position by position, the length difference counted
    as differing. Read in 1 MiB blocks (a library is 2 to 40 MB)."""
    differing = 0
    sizes = (Path(a).stat().st_size, Path(b).stat().st_size)
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if not x and not y:
                break
            n = min(len(x), len(y))
            if x[:n] != y[:n]:
                differing += sum(1 for i in range(n) if x[i] != y[i])
            differing += max(len(x), len(y)) - n
    return differing, max(sizes)


def note_rebuilt(root: Path, key: str, fields: dict, differing: int, size: int, stored_by: str) -> None:
    """One line of THE ALARM's record (REBUILT_LOG) and, when the bytes differ, the loud line on stdout."""
    line = "\t".join([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), key, str(fields.get("target")),
                      str(fields.get("mode")), str(fields.get("library")), "differ" if differing else "same",
                      str(differing), str(size), stored_by, platform.node()])
    try:
        with open(Path(root) / REBUILT_LOG, "a") as fh:   # one short line per write: O_APPEND keeps writers whole
            fh.write(line + "\n")
    except OSError:
        pass
    if differing:
        print("UNIT STORE ALARM: %s %s %s (key %s) was built again on %s and %d of %d bytes differ from the library %s "
              "stored: the build of this library is NOT reproducible" % (
                  fields.get("target"), fields.get("mode"), fields.get("library"), key[:12], platform.node(), differing,
                  size, stored_by), flush=True)
    else:
        say("reproduced: %s %s %s (key %s) built again on %s is byte for byte the stored library" % (
            fields.get("target"), fields.get("mode"), fields.get("library"), key[:12], platform.node()))


class DirStore:
    """Level 1: a directory (module note THE STORES)."""
    where = "dir"

    def __init__(self, root):
        self.root = Path(root)

    def home(self, key: str, fields: dict) -> Path:
        if not bincache.KEY_RE.match(key or ""):
            raise ValueError("not a key: %r" % key)
        return self.root / fields["target"] / fields["mode"] / fields["library"] / key

    def _remove(self, home: Path, why: str) -> str:
        """AN ENTRY THAT IS NOT WHAT ITS RECORD SAYS IS REMOVED WHERE IT IS FOUND (audit of 2026-12-16). An entry is
        written whole (`put`: a temporary directory renamed into place) and never changed, so one whose file is
        missing, whose bytes are not its meta.json's sha256, or whose meta.json does not read is a damaged one (a pod
        killed before its writes reached the disk, a failing disk). It was refused at every fetch and never replaced:
        the library was compiled again by every job, and the new bytes were refused by `put` as a CONFLICT with the
        damaged entry's record (or read as the same, and the damaged bytes kept). The entry is moved aside under one
        rename and deleted; the caller builds the library and `put` stores it afresh. This is no pruning of a cache:
        the entry could never be fetched again. Returns the refusal text."""
        aside = home.with_name(".damaged.%s.%d" % (home.name[:16], os.getpid()))
        try:
            os.rename(home, aside)
        except OSError:
            return "refused: %s" % why  # (another fetch removed it first, or it cannot be moved: still a miss)
        shutil.rmtree(aside, ignore_errors=True)
        return "refused: %s (the stored entry is removed: the library is built and stored again)" % why

    def get(self, key: str, fields: dict, dest: Path) -> tuple[str, int]:
        """('hit', bytes) with the entry's files in `dest`; ('miss', 0); ('refused: why', 0). A damaged entry is
        refused and removed (`_remove`)."""
        home = self.home(key, fields)
        if not home.is_dir():
            return "miss", 0
        try:
            meta = json.loads((home / "meta.json").read_text())
        except (OSError, ValueError):
            return self._remove(home, "its meta.json is absent or does not read"), 0
        if not isinstance(meta, dict):
            return self._remove(home, "its meta.json is not a record"), 0
        if meta.get("key") != key or bincache.canonical(meta.get("fields")) != bincache.canonical(fields):
            return self._remove(home, "its meta.json names another key or other fields"), 0
        files = meta.get("files") or {}
        if set(files) != set(entry_files(fields)):
            return self._remove(home, "its meta.json lists other files"), 0
        missing = sorted(rel for rel in files if not (home / rel).is_file())
        if missing:
            return self._remove(home, "no %s in the entry" % missing[0]), 0
        dest.mkdir(parents=True, exist_ok=True)
        total = 0
        for rel, sha in sorted(files.items()):
            total += _copy(home / rel, dest / rel)
            if bincache.sha256_file(dest / rel) != sha:
                for r in files:
                    (dest / r).unlink(missing_ok=True)
                return self._remove(home, "sha256 mismatch " + rel), 0
        return "hit", total

    def put(self, key: str, fields: dict, entry: Path, extra: dict) -> str:
        """'stored', 'same' (the key holds these bytes), or 'conflict: <the loud line>' (it holds OTHER bytes: nothing
        written, the existing entry kept)."""
        home = self.home(key, fields)
        files = {rel: bincache.sha256_file(entry / rel) for rel in entry_files(fields)}
        if (home / "meta.json").is_file():
            try:
                old = json.loads((home / "meta.json").read_text()).get("files") or {}
            except (OSError, ValueError):
                old = {}
            diffs = bincache.content_conflict(old, files)
            # THE ALARM (lane w506; Andrew, 2026-12-18: an alarm, not an assumption): a library built AGAIN for a key
            # the store already holds is compared with the stored bytes and the outcome is kept in REBUILT_LOG, so we
            # learn from every such build whether the compile and the link are reproducible, without betting on it
            # (only for a library the caller says it compiled now, `built_here`: a kept library put again is no rebuild)
            if not extra.get("built_here"):
                return "same" if not diffs else "conflict: " + bincache.conflict_text(key, diffs, str(home))
            lib = entry_files(fields)[0]
            differing, size = (0, (entry / lib).stat().st_size) if not diffs else bytes_differing(home / lib, entry / lib)
            try:
                stored_by = json.loads((home / "meta.json").read_text()).get("host") or "?"
            except (OSError, ValueError):
                stored_by = "?"
            note_rebuilt(self.root, key, fields, differing, size, stored_by)
            if not diffs:
                return "same"
            return "conflict: %s | %s %s %s built again on %s: %d of %d bytes differ from the stored library (stored by " \
                   "%s); the stored one is kept and is the one every later build ships" % (
                       bincache.conflict_text(key, diffs, str(home)), fields["target"], fields["mode"],
                       fields["library"], platform.node(), differing, size, stored_by)
        home.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=home.parent, prefix=key[:8] + "."))
        try:
            for rel in files:
                _copy(entry / rel, tmp / rel)
            kept = {k: v for k, v in extra.items() if k != "built_here"}
            (tmp / "meta.json").write_text(json.dumps(dict(kept, schema=SCHEMA, key=key, fields=fields, files=files),
                                                      sort_keys=True, indent=1) + "\n")
            try:
                os.rename(tmp, home)
            except OSError:
                if not (home / "meta.json").is_file():
                    raise
                # another writer stored the same key first: judged against what it stored
                return self.put(key, fields, entry, extra)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return "stored"

    def retract(self, key: str, fields: dict) -> None:
        """Take back an entry THIS build stored at once and then recorded otherwise (A FINISHED UNIT IS STORED AT ONCE:
        EarlyPut.settle, only after its own put said `stored`): moved aside under one rename and deleted, so the
        build's own row is stored in its place. No pruning of a cache: the entry was written seconds to hours ago by
        this build and holds a record the build did not write."""
        home = self.home(key, fields)
        if not home.is_dir():
            return
        aside = home.with_name(".retracted.%s.%d" % (home.name[:16], os.getpid()))
        os.rename(home, aside)
        shutil.rmtree(aside, ignore_errors=True)


def _uploads_locked(uploads: Path):
    """The upload record's lock (uploads.tsv: the builds of one job append to one record, and a retract rewrites it)."""
    import fcntl
    uploads.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(uploads / ".lock"), os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


class R2Map:
    """Level 2: R2 through the job's URL map (module note THE STORES)."""
    where = "r2"

    def __init__(self, m: dict, uploads: Path | None):
        self.m, self.uploads = m, uploads

    @classmethod
    def from_env(cls, environ) -> "R2Map | None":
        path = environ.get(URLS_VAR, "")
        if not path or not os.path.isfile(path):
            return None
        m = bincache.read_map(path)
        if m["header"].get("namespace") != NAMESPACE or not bincache.SEG_RE.match(m["header"].get("leg", "")):
            return None
        m["path"] = path
        up = environ.get(UPLOADS_VAR) or (os.path.join(environ["MOJOLEARN_RESULTS_DIR"], "lib-uploads")
                                          if environ.get("MOJOLEARN_RESULTS_DIR") else "")
        return cls(m, Path(up) if up else None)

    def get(self, key: str, fields: dict, dest: Path) -> tuple[str, int]:
        if key not in self.m["get"]:
            return "miss", 0
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit-store-get-", dir=dest.parent) as td:
            arc = Path(td) / "a.tar.gz"
            code = bincache.http_get(self.m["get"][key], str(arc))
            if code != 200:
                return ("miss" if code == 404 else "refused: GET HTTP %s" % code), 0
            try:
                _, blobs = bincache.verify_archive(str(arc), key, fields)
            except bincache.Reject as exc:
                return "refused: %s" % exc, 0
            if set(blobs) != set(entry_files(fields)):
                return "refused: the archive holds other files than the library and its record", 0
            size = arc.stat().st_size
        for rel, data in blobs.items():
            tmp = dest / (".%s.part" % rel)
            tmp.write_bytes(data)
            os.replace(tmp, dest / rel)
        return "hit", size

    def put(self, key: str, fields: dict, entry: Path, extra: dict) -> str:
        """'uploaded <slot>', 'present' (the map lists the key: not uploaded again), or 'skipped: <why>'."""
        extra = {k: v for k, v in extra.items() if k != "built_here"}   # (the directory store's word: DirStore.put)
        if key in self.m["get"]:
            return "present"
        if self.uploads is None:
            return "skipped: no upload record (%s or MOJOLEARN_RESULTS_DIR): the Mac could not promote it" % UPLOADS_VAR
        slot, url = bincache.claim_slot(self.m["path"], self.m["put"])
        if slot is None:
            return "skipped: every inbox slot of this job is used"
        with tempfile.TemporaryDirectory(prefix="unit-store-put-") as td:
            arc = Path(td) / "a.tar.gz"
            bincache.pack(str(arc), key, fields, str(entry), list(entry_files(fields)), extra)
            code = bincache.http_put(url, str(arc))
            if code != 200:
                return "skipped: PUT HTTP %s" % code
        dest = "%s/%s/%s.tar.gz" % (bincache.NAMESPACES[NAMESPACE]["objects"], self.m["header"]["partition"], key)
        (self.uploads / "keys").mkdir(parents=True, exist_ok=True)
        (self.uploads / "keys" / ("%s.json" % key)).write_text(json.dumps(fields, sort_keys=True))
        held = _uploads_locked(self.uploads)   # (a retract rewrites the record: lane w645)
        try:
            with open(self.uploads / "uploads.tsv", "a") as fh:  # one short line per write: O_APPEND keeps writers whole
                fh.write("%s\t%s\t%s\t%s\tsabotage=0\n" % (self.m["header"]["leg"], slot, dest, key))
        finally:
            os.close(held)
        return "uploaded %s" % slot

    def retract(self, key: str, fields: dict) -> None:
        """Take back an upload THIS build made at once and then recorded otherwise (EarlyPut.settle): its line leaves
        the job's upload record, so the Mac's promote (tools/box_persist.py fetch) never takes its object; the
        build's own row is uploaded into another slot. The object in the inbox slot is left (the promote reads only
        the record)."""
        if self.uploads is None or not (self.uploads / "uploads.tsv").is_file():
            return
        held = _uploads_locked(self.uploads)
        try:
            path = self.uploads / "uploads.tsv"
            kept = [ln for ln in path.read_text().splitlines(True) if ln.split("\t")[3:4] != [key]]
            tmp = path.with_name(".uploads.tsv.%d.part" % os.getpid())
            tmp.write_text("".join(kept))
            os.replace(tmp, path)
        finally:
            os.close(held)


def refusal(environ, flags=()) -> str:
    """Why this build must use no store ('' when it may): a fault (sabotage) in its environment or flags."""
    for k, v in list(environ.items()) + [("flags", " ".join(flags))]:
        if bincache.SABOTAGE_RE.search(k) or (k.startswith(("MOJOLEARN_", "MOJO_", "MODULAR_")) or k == "flags") \
                and bincache.SABOTAGE_RE.search(str(v)):
            return "a fault build (%s)" % k
    return ""


def stores_from_env(environ) -> list:
    """The stores this environment configures, in the order they are tried (module note THE STORES); [] for a fault
    build or none configured."""
    if refusal(environ):
        return []
    out = []
    if environ.get(DIR_VAR):
        out.append(DirStore(environ[DIR_VAR]))
    r2 = R2Map.from_env(environ)
    if r2 is not None:
        out.append(r2)
    return out


# ---------------------------------------------------------------- units.json

def read_units(out_dir: Path) -> tuple[list[dict], dict]:
    path = Path(out_dir) / capi_split.UNITS_MANIFEST
    try:
        doc = json.loads(path.read_text()) if path.is_file() else {}
    except ValueError:
        doc = {}
    return [r for r in doc.get("units", []) if isinstance(r, dict)], dict(doc.get("fronts", {}))


def write_units(out_dir: Path, rows: list[dict], fronts: dict) -> None:
    """units.json in capi_split.py build's own form (one row a line, sorted), through a temporary name. The units the last
    build recorded as not compiled ("failed", tools/ops/compile_outcome.py) stay until a row of them is written."""
    lines = sorted(json.dumps(r, sort_keys=True) for r in rows)
    path = Path(out_dir) / capi_split.UNITS_MANIFEST
    try:
        failed = json.loads(path.read_text()).get("failed")
    except (OSError, ValueError, AttributeError):
        failed = None
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text('{"schema": "%s", "fronts": %s, %s"units": [\n%s\n]}\n'
                   % (UNITS_SCHEMA, json.dumps(fronts, sort_keys=True),
                      compile_outcome.still_failed(failed, rows, fronts), ",\n".join(" " + x for x in lines)))
    os.replace(tmp, path)


#: beside an assembled directory's libraries: {file: {"key", "sha256"}} of each library placed from a store (its bytes
#: after the RUNPATH was repointed). `put` never puts such a file back: it is the store's own library (its key is stored)
#: with another runtime directory, which a directory store would read as other bytes under the same key. A library
#: rebuilt in the directory later has other bytes than its line, so it is put.
FETCHED = "unit-store-fetched.json"


def read_fetched(out_dir: Path) -> dict:
    try:
        doc = json.loads((Path(out_dir) / FETCHED).read_text())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in doc.items() if isinstance(v, dict)} if isinstance(doc, dict) else {}


def write_fetched(out_dir: Path, placed: dict) -> None:
    path = Path(out_dir) / FETCHED
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text(json.dumps(placed, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, path)


def record_text(name: str, row: dict | None, code: str | None = None) -> str:
    """record.json: the library and its units.json row (None for the front). Only what the bytes decide (no time, no
    commit: two builds of one key store the same record). CODE: the front's built-bytes digest as its build recorded it
    (tools/ops/built_bytes.py; a unit's is in its row), so a fetched front keeps the digest the evidence rows are
    carried by; left out when the build recorded none."""
    doc = {"schema": RECORD_SCHEMA, "library": name, "row": row}
    if code:
        doc["code_sha256"] = code
    return json.dumps(doc, sort_keys=True, indent=1) + "\n"


def record_code(entry: Path) -> str:
    """The front's built-bytes digest a fetched entry's record carries, "" when none."""
    try:
        code = json.loads((Path(entry) / RECORD).read_text()).get("code_sha256")
    except (OSError, ValueError, AttributeError):
        return ""
    return code if isinstance(code, str) else ""


def record_problem(name: str, keys: Keys, entry: Path) -> tuple[str, dict | None]:
    """('', row) when a fetched entry's record fits this checkout, else (why, None)."""
    try:
        rec = json.loads((entry / RECORD).read_text())
    except (OSError, ValueError):
        return "its record.json is unreadable", None
    if rec.get("schema") != RECORD_SCHEMA or rec.get("library") != name:
        return "its record names another library", None
    row = rec.get("row")
    if name == "front":
        return ("", None) if row is None else ("the front's record holds a unit row", None)
    f = keys.fields[name]
    if not isinstance(row, dict):
        return "no units.json row in its record", None
    if row.get("unit") != name or row.get("file") != f["file"] or row.get("front") != front_file(keys.target, keys.mode):
        return "its row names another unit, file or front", None
    if row.get("sha256") != bincache.sha256_file(entry / f["file"]):
        return "its row's sha256 is not the stored file's", None
    if row.get("seam") != keys.seams.get(name):
        # (ONE KEY, ANY CHECKOUT, ANY COMMENT: with code keys the entry's key, which `get` compared, already holds the
        # seam by its code; the raw digest moved with a comment, and the row takes this tree's)
        if not keys.code or not row.get("seam") or not keys.seams.get(name):
            return "its seam with the front is not this tree's", None
    return "", dict(row, seam=keys.seams.get(name))


# ---------------------------------------------------------------- fetch, put

def _pool(n: int, workers: int | None):
    return concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(n or 1, workers or workers_default())))


def fetch(stores: list, keys: Keys, names: list[str], out_dir: Path, repo: Path = REPO, repoint=None,
          workers: int | None = None) -> dict[str, dict]:
    """Every library of `names` a store holds, verified, repointed and placed into `out_dir` (module note ASSEMBLING);
    returns {name: {"row", "bytes", "seconds", "from"}} of the hits. Downloads side by side."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".unit-store-", dir=out_dir))
    try:
        def one(name: str):
            t0 = time.time()
            f, key = keys.fields[name], keys.key[name]
            entry = work / name
            said = []
            for i, store in enumerate(stores):
                try:
                    verdict, size = store.get(key, f, entry)
                except OSError as exc:  # a full disk or an unreadable store entry: a miss, said
                    verdict, size = "refused: %s" % exc, 0
                if verdict != "hit":
                    said.append("%s %s" % (store.where, verdict))
                    continue
                why, row = record_problem(name, keys, entry)
                if why:
                    said.append("%s refused: %s" % (store.where, why))
                    shutil.rmtree(entry, ignore_errors=True)
                    continue
                for earlier in stores[:i]:  # fill the levels before the one that answered (a failure costs a refill)
                    if isinstance(earlier, DirStore):
                        try:
                            earlier.put(key, f, entry, {"filled_from": store.where})
                        except OSError as exc:
                            said.append("%s not filled: %s" % (earlier.where, exc))
                return name, {"row": row, "bytes": size, "seconds": time.time() - t0, "from": store.where,
                              "code_sha256": record_code(entry) if name == "front" else ""}, said
            return name, None, said

        hits = {}
        with _pool(len(names), workers) as pool:
            for name, hit, said in pool.map(one, names):
                if hit is None:
                    say("miss %s %s (%s)" % (name, keys.key[name][:12], "; ".join(said) or "no store"))
                    continue
                hits[name] = hit
                say("fetched %s %s from %s: %.1f MB in %.1f s" % (name, keys.key[name][:12], hit["from"],
                                                                  hit["bytes"] / 1e6, hit["seconds"]))
        if not hits:
            return {}
        # THE RUNPATH (module note ASSEMBLING), in one directory holding the fetched files only, before placing them
        lib = work / "_lib"
        lib.mkdir()
        for name in hits:
            os.replace(work / name / keys.fields[name]["file"], lib / keys.fields[name]["file"])
        # a library whose runtime directory could not be repointed (no LIEF Python, no runtime directory in this
        # checkout, LIEF failed on it) is a MISS and is built here, never placed naming the builder's worktree (audit
        # w101a-unit-store: the lane placed it anyway, after check_tiers' WARNING line)
        unpointed = set((repoint or _repoint_runtime)(lib, repo) or ())
        for name in [n for n in hits if keys.fields[n]["file"] in unpointed]:
            say("miss %s %s (fetched from %s, but its runtime directory was not repointed: built here)"
                % (name, keys.key[name][:12], hits[name]["from"]))
            (lib / keys.fields[name]["file"]).unlink(missing_ok=True)
            del hits[name]
        if not hits:
            return {}
        placed = read_fetched(out_dir)
        for name, hit in hits.items():
            fname = keys.fields[name]["file"]
            sha = bincache.sha256_file(lib / fname)
            if hit["row"] is not None:
                hit["row"]["sha256"] = sha  # the bytes placed (judge_kept_rows reads it)
            os.replace(lib / fname, out_dir / fname)
            placed[fname] = {"key": keys.key[name], "sha256": sha}
        write_fetched(out_dir, placed)
        return hits
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _repoint_runtime(directory: Path, repo: Path) -> list[str]:
    """check_tiers.repoint_runtime: the file names it could NOT repoint (each a miss in `fetch`)."""
    import check_tiers
    return check_tiers.repoint_runtime(directory, repo)


def place_rows(out_dir: Path, keys: Keys, hits: dict[str, dict]) -> None:
    """units.json with the fetched rows of this front (its other rows and every other front's kept) and, when the front
    was fetched, this tree's seams as the front's (module note ASSEMBLING)."""
    front_name = front_file(keys.target, keys.mode)
    rows, fronts = read_units(out_dir)
    got = {n: h["row"] for n, h in hits.items() if n != "front"}
    rows = [r for r in rows if not (r.get("front") == front_name and r.get("unit") in got)] + list(got.values())
    if "front" in hits:
        # the front's placed bytes beside its seams, as capi_split.py build records a front that passed its checks
        fronts[front_name] = {"seams": dict(keys.seams), "sha256": bincache.sha256_file(Path(out_dir) / front_name)}
        if hits["front"].get("code_sha256"):   # its built-bytes digest, as the build that stored it recorded it
            fronts[front_name]["code_sha256"] = hits["front"]["code_sha256"]
    write_units(out_dir, rows, fronts)


def reseam(out_dir: Path, keys: Keys, names) -> int:
    """The units.json rows of the libraries NAMES that a directory KEEPS on an equal build key, given this tree's seams
    (the front's record: all of them), and how many moved. A comment edit of a file both sides hold moves the raw
    digest a row records and no key; the build judges a kept row by that digest (capi_split.py judge_kept_rows). The
    caller vouches that the keys are equal. Nothing with raw keys: there the seam is in the key."""
    if not keys.code:
        return 0
    front_name, names = front_file(keys.target, keys.mode), set(names)
    rows, fronts = read_units(out_dir)
    moved = 0
    for row in rows:
        unit = row.get("unit")
        if row.get("front") == front_name and unit in names and row.get("seam") and keys.seams.get(unit) \
                and row["seam"] != keys.seams[unit]:
            row["seam"] = keys.seams[unit]
            moved += 1
    front = fronts.get(front_name)
    if "front" in names and front and front.get("seams") and front["seams"] != keys.seams:
        fronts[front_name] = dict(front, seams=dict(keys.seams))
        moved += 1
    if moved:
        write_units(out_dir, rows, fronts)
    return moved


def present_libraries(out_dir: Path, keys: Keys, names: list[str],
                      front_recorded: bool = False) -> tuple[dict[str, dict | None], list[str]]:
    """({name: its row (None for the front)} of the libraries of `names` in `out_dir` that hold the bytes their row
    recorded, [why not, per library left out]). The front has no row: it counts when its file is there, and, with
    `front_recorded` (after a failed build: module note WHAT IS STORED), only when units.json records its sha256 and
    the file holds those bytes (capi_split.py build records it for a front that passed its checks, `place_rows` for a
    fetched one)."""
    front_name = front_file(keys.target, keys.mode)
    rows, fronts = read_units(out_dir)
    mine = {r.get("unit"): r for r in rows if r.get("front") == front_name}
    ok, why = {}, []
    for name in names:
        path = Path(out_dir) / keys.fields[name]["file"]
        if not path.is_file():
            why.append("%s: no %s" % (name, path.name))
        elif name == "front":
            sha = (fronts.get(front_name) or {}).get("sha256")
            if front_recorded and sha != bincache.sha256_file(path):
                why.append("front: %s is not bytes a passing build recorded" % path.name)
            else:
                ok[name] = None
        elif name not in mine:
            why.append("%s: no units.json row beside %s" % (name, front_name))
        elif mine[name].get("sha256") != bincache.sha256_file(path):
            why.append("%s: %s is not the bytes its row recorded" % (name, path.name))
        else:
            ok[name] = dict(mine[name])
    return ok, why


def put(stores: list, keys: Keys, out_dir: Path, names: list[str], workers: int | None = None,
        extra: dict | None = None, front_recorded: bool = False) -> dict[str, list[str]]:
    """Put the libraries of `names` that `out_dir` holds with their rows' bytes into every store, side by side;
    returns {name: [verdict per store]}. The caller built them and they passed (module note WHAT IS STORED: after a
    failed build `front_recorded`, present_libraries)."""
    if not stores:
        return {}
    ok, why = present_libraries(out_dir, keys, names, front_recorded)
    for w in why:
        say("not put: " + w)
    out = {}
    fetched = read_fetched(out_dir)
    for name in sorted(ok):
        line = fetched.get(keys.fields[name]["file"]) or {}
        if line.get("key") == keys.key[name] and line.get("sha256") == bincache.sha256_file(
                Path(out_dir) / keys.fields[name]["file"]):
            out[name] = ["fetched"]  # placed from a store under this key (FETCHED): not put back
            del ok[name]
    # `built_here` (assemble: the libraries this call's build compiled): for those a key the directory store already
    # holds is THE ALARM's case (DirStore.put: the bytes compared, the outcome recorded)
    built_here = set((extra or {}).get("built_here") or ())
    extra = dict({k: v for k, v in (extra or {}).items() if k != "built_here"},
                 stored=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), host=platform.node())
    # the front's built-bytes digest beside its recorded sha256 (capi_split.py build), stored only with those bytes
    front_rec = read_units(out_dir)[1].get(front_file(keys.target, keys.mode)) or {}
    work = Path(tempfile.mkdtemp(prefix="unit-store-put-"))
    try:
        def one(name: str):
            f = keys.fields[name]
            code = None
            if name == "front" and front_rec.get("code_sha256") \
                    and front_rec.get("sha256") == bincache.sha256_file(Path(out_dir) / f["file"]):
                code = front_rec["code_sha256"]
            said, size, secs = store_entry(stores, keys, name, Path(out_dir) / f["file"], ok[name], code, extra,
                                           name in built_here, work)
            return name, said, size, secs

        with _pool(len(ok), workers) as pool:
            for name, said, size, secs in pool.map(one, sorted(ok)):
                out[name] = said
                say("put %s %s: %s (%.1f MB, %.1f s)" % (name, keys.key[name][:12], "; ".join(said), size / 1e6, secs))
                conflict_lines(said)
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def store_entry(stores: list, keys: Keys, name: str, library: Path, row: dict | None, code: str | None, extra: dict,
                built_here: bool, work: Path) -> tuple[list[str], int, float]:
    """One library into every store (`put`, and A FINISHED UNIT IS STORED AT ONCE below: one body for both): its file
    copied into an entry under `work` with its record.json (`record_text` of its row, the front's `code`), then each
    store's put. Returns ([verdict per store], bytes, seconds). `built_here`: this build compiled it (THE ALARM's case
    in the directory store)."""
    t0 = time.time()
    f = keys.fields[name]
    entry = Path(work) / name
    entry.mkdir(parents=True)
    size = _copy(Path(library), entry / f["file"])
    (entry / RECORD).write_text(record_text(name, row, code))
    said = []
    for store in stores:
        try:
            said.append("%s %s" % (store.where, store.put(
                keys.key[name], f, entry, dict(extra, built_here=True) if built_here else extra)))
        except OSError as exc:
            said.append("%s skipped: %s" % (store.where, exc))
    return said, size, time.time() - t0


def conflict_lines(said: list[str]) -> None:
    """The loud line of each store that holds other bytes under the key (DirStore.put's `conflict:`)."""
    for s in said:
        if " conflict: " in s:
            print("UNIT STORE CONFLICT " + s.split(" conflict: ", 1)[1], flush=True)


def put_summary(said: dict[str, list[str]]) -> str:
    words = [v.split(":")[0].split(" ")[1] if " " in v else v for vs in said.values() for v in vs]
    counts = {w: words.count(w) for w in sorted(set(words))}
    return ", ".join("%s %d" % kv for kv in counts.items()) or "nothing"


# ---------------------------------------------------------------- A FINISHED UNIT IS STORED AT ONCE

#: (lane w645, 2026-12-23; round 5 on the rented CPU box, job cpc1 of 391799c79c). The store put what a build compiled
#: only after the whole build returned (`assemble`: `put` after the build), so the job's cap, which killed the build
#: after 180 minutes, lost the 7 sm_80 libraries that had finished (formats after 1,831 s ... linalg after 6,118 s)
#: and the next run would have compiled them again. Now each library is put into every store (the box's directory
#: store and R2's inbox) as soon as its compile line says it passed, while the others compile: a build that is killed,
#: fails on another unit or reaches its cap loses nothing that finished, and the next run fetches it.
#: HOW IT IS SEEN. capi_split.py build prints one line per library (`capi_split: <unit> rc=N ...`,
#: compile_sched._UNIT_LINE) in that library's own worker AFTER every gate of its own (the PTX pin, the architecture
#: read-back and the x86-64-v3 baseline, the native cubin, the AIR and AMD audits, the owned host math): from that line
#: on nothing rewrites its file. capi_split.py is in every library's build key (KEY_BUILD), so it gets no hook: this
#: module watches the build's output (`EarlyPut.line`, fed by the build's own runner through sys.stdout: `run_build`
#: here and tools/ops/check_tiers.py run_claiming both pass every line through it) and puts the library with a pool
#: of EARLY_WORKERS threads, I/O bound (a copy, a sha256, `nm` and `ldd` once, an HTTP PUT), beside the compiles.
#: THE ROW. The record a store keeps is the library's units.json row, which capi_split.py writes only at the end, after
#: the checks it runs over the whole build. `describe_library` makes the same row from the same sources, in the same
#: worker-independent way: the bytes' sha256 and their code digest (tools/ops/built_bytes.py, over the paths this build
#: writes: its fixed staging directory, the checkout and the toolchain environment the build's `pixi run` activates,
#: read once per build), the unit's families and tables from the map, its exports (capi_split.export_problems: the
#: entry, no mojolearn_* symbol, no Python link, the front's header functions), and the seam of THIS tree
#: (Keys.seams, the walk the keys came from). The build's own row is compared with it at the end (`EarlyPut.settle`):
#: one that differs is said loudly (UNIT STORE EARLY ROW DIFFERS), the early entry is taken back and the build's row
#: put as before. The checks capi_split.py runs over the WHOLE build are honoured before a put: a unit built beside a
#: front this build does not rebuild must carry the seam that front's record names (else capi_split refuses it); and a
#: whole GPU or Metal build stores nothing until some finished library of it carries device code for its target (the
#: build's whole-split read-back, `whole_ok`; held ones are put then).
#: HOW IT IS KEYED, AND WHY A LATER FETCH IS SAFE. A library is stored under its own store key, `fields_of`: the
#: schema, target, mode, library and file name, platform, flags, the box's system fields and its LIBRARY BUILD KEY
#: (tools/ops/core_reach.py: its own staged closure, a unit's seam with the front, the flags, the build environment,
#: the toolchain pin and the build steps). Nothing in it names the build it came from or the other libraries of that
#: build, so a unit stored before the front (or any other unit) has finished is keyed exactly as one stored after.
#: A fetch takes it only for the same key and checks it again (`record_problem`: the row names this unit, file and
#: front, the bytes are the row's sha256 and the seam is THIS tree's), and wherever units meet a front their seams are
#: checked against it (capi_split.py judge_kept_rows at every build, `place_rows`). WHEN THE FRONT ITSELF FAILS: the
#: units stored at once stay; each is valid by its own key, its seam included. The front is not stored (its record
#: needs its compile, its audits and its header exports to pass: the front_recorded rule, `present_libraries`); the
#: next run fetches the units, builds the front, and the build checks every fetched unit's seam beside it.
#: NOT EARLY: an NVIDIA `identical` build (ptx_contract.pinned): its rows carry THE DEVICE PROGRAM, read inside
#: capi_split's worker before the native cubin stage writes machine code over the PTX, which no reader after the line
#: can see again; and a build that staged in a random directory (capi_split.py NOT REPRODUCIBLE: its code digests
#: name a path this module cannot know). Those put at the end, as before; the line says why.
EARLY_WORKERS = 2


def describe_library(keys: Keys, name: str, path: Path, paths: dict, m: dict | None = None) -> tuple[dict | None, str, list]:
    """(its units.json row (None for the front), its code digest, [the refusals of its own exports]) of one library a
    build finished (module note THE ROW): the row capi_split.py build writes for it, field for field."""
    import built_bytes
    path = Path(path)
    syms, links = capi_split.exported(path), capi_split.linked(path)
    problems = capi_split.export_problems(path, keys.target, keys.mode, symbols=syms, links=links)
    code = built_bytes.file_code_digest(path, paths)
    if name == "front":
        return None, code, problems
    m = m if m is not None else capi_split.load_map()
    u = next(x for x in m["units"] if x["unit"] == name)
    names = capi_split.family_names() if u["families"] else {}
    entry = "mjunit_%s_v1" % name
    row = {"unit": name, "file": path.name, "front": front_file(keys.target, keys.mode),
           "sha256": bincache.sha256_file(path), "code_sha256": code,
           "families": u["families"], "family_names": [names.get(f, "?") for f in u["families"]],
           "tables": [t for rel in u["function_rows"] for t in capi_split.rows_tables(rel)],
           "other_exports": len([s for s in syms if s != entry]),
           "seam": keys.seams.get(name, "")}
    return row, code, problems


def build_paths_of(keys: Keys, repo: Path, env: dict, prefix=()) -> tuple[dict | None, str]:
    """(the paths the build writes into its libraries, as capi_split.py build reads them for the code digest:
    built_bytes.build_paths of its fixed staging directory, the checkout and the toolchain environment its `pixi run`
    activates; or None, why not). The toolchain is asked once, the way capi_build.sh --split starts capi_split.py
    (`pixi run --manifest-path "$PWD/pixi.toml"`, under the caller's prefix), so it is the same path."""
    import built_bytes
    if (env.get("TMPDIR") or "") != (os.environ.get("TMPDIR") or ""):
        return None, "the build's TMPDIR is not this process's: its staging directory is not known here"
    tree = Path(env.get("MOJOLEARN_STAGE_HOME") or tempfile.gettempdir()) / "mojolearn-capi-split" / (
        "%s_%s" % (keys.target, keys.mode))
    try:
        got = subprocess.run([*prefix, "bash", "-c", 'pixi run --manifest-path "$PWD/pixi.toml" bash -c "command -v mojo"'],
                             cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                             timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "the build's toolchain could not be asked (%s)" % exc
    mojo = (got.stdout.strip().splitlines() or [""])[-1].strip()
    if got.returncode != 0 or not mojo:
        return None, "the build's toolchain could not be asked (`pixi run ... command -v mojo` rc %d)" % got.returncode
    return built_bytes.build_paths(tree, Path(repo).resolve(), mojo), ""


class EarlyPut:
    """A FINISHED UNIT IS STORED AT ONCE (module note above) for one build of `names` into `out_dir`.
    `line(text)`: one line of the build's output. `settle()`: after the build, the early puts finished and checked
    against the build's own rows; returns the libraries stored at once whose row the build wrote alike (the caller's
    end put leaves them out). `status(why)`: the lines a stopped build ends with. `describe` / `paths` / `m`: the tests'
    (describe_library, build_paths_of's paths, the unit map)."""

    def __init__(self, stores: list, keys: Keys, out_dir: Path, names, *, whole: bool, repo: Path = REPO,
                 env: dict | None = None, prefix=(), describe=None, paths=None, m=None, slots_dir: str = ""):
        import threading
        self.stores, self.keys, self.out_dir = list(stores), keys, Path(out_dir)
        self.names, self.whole, self.repo = set(names), whole, Path(repo)
        self.env, self.prefix = dict(os.environ if env is None else env), tuple(prefix)
        self.describe = describe or (lambda k, n, p, paths_: describe_library(k, n, p, paths_, self.m))
        self._paths, self._m = paths, m
        self.slots_dir = slots_dir
        # (re-entrant: `status` runs in a signal handler of the thread that may hold it, in `line`)
        self.lock, self.paths_lock = threading.RLock(), threading.Lock()
        self.began = time.time()
        self.finished, self.failed, self.held = [], [], []
        self.stored = {}     # name -> (row, code) put at once into every store
        self.said = {}       # name -> [verdict per store]
        self.futures = []
        gpu = keys.target.startswith(("sm_", "gfx")) or keys.target == "metal"
        self.device_seen = not (whole and gpu)
        self.reason = ""
        if not self.stores:
            self.reason = "no store"
        elif capi_split.ptx_contract.pinned(keys.target, keys.mode):
            self.reason = ("an NVIDIA identical build: its rows carry the device program its worker reads before the "
                           "native cubin stage (capi_split.py THE DEVICE PROGRAM)")
        self.pool = None if self.reason else concurrent.futures.ThreadPoolExecutor(max_workers=EARLY_WORKERS)

    @property
    def m(self):
        if self._m is None:
            self._m = capi_split.load_map()
        return self._m

    def paths(self):
        # (its own lock: the toolchain is asked once, seconds, while `line` goes on taking the build's output)
        with self.paths_lock:
            if self._paths is None and not self.reason:
                got, why = build_paths_of(self.keys, self.repo, self.env, self.prefix)
                with self.lock:
                    self._paths = got
                    if got is None:
                        self.reason = self.reason or why
            return self._paths

    def line(self, text: str) -> None:
        text = text.rstrip("\n")
        if text.startswith("capi_split: NOT REPRODUCIBLE"):
            with self.lock:
                self.reason = self.reason or "the build staged in a random directory (capi_split.py NOT REPRODUCIBLE)"
            return
        got = compile_sched._UNIT_LINE.match(text)
        if got is None:
            return
        name, rc = got.group(1), int(got.group(2))
        with self.lock:
            (self.finished if rc == 0 else self.failed).append(name)
        note = log_note(self.out_dir / "logs" / (name + ".log"), rc)
        if note:
            say("%s: %s" % (name, note))
        with self.lock:
            go = rc == 0 and name in self.names and not self.reason and self.pool is not None
        if go:
            self.futures.append(self.pool.submit(self._one, name))

    def _one(self, name: str) -> None:
        try:
            self._put(name)
        except Exception as exc:  # noqa: BLE001  (an early put never fails the build: the end puts what is left)
            say("not put at once: %s (%r); the end of the build puts it" % (name, exc))

    def _put(self, name: str) -> None:
        paths = self.paths()
        if paths is None or self.reason:
            return
        path = self.out_dir / self.keys.fields[name]["file"]
        if not path.is_file():
            say("not put at once: %s: no %s" % (name, path.name))
            return
        row, code, problems = self.describe(self.keys, name, path, paths)
        if problems:
            say("not put at once: %s: %s (the build refuses it too)" % (name, "; ".join(problems)))
            return
        if name != "front" and "front" not in self.names:
            # a unit beside a front this build does not rebuild: capi_split.py build refuses it unless its seam is the
            # one that front's record names
            fronts = read_units(self.out_dir)[1]
            recorded = ((fronts.get(front_file(self.keys.target, self.keys.mode)) or {}).get("seams") or {}).get(name)
            if recorded != self.keys.seams.get(name):
                say("not put at once: %s: its seam is not the one the front's record names (the build refuses it)"
                    % name)
                return
        now = [(name, path, row, code)]
        if not self.device_seen:
            carries = self._carries_device(path)
            with self.lock:
                if not self.device_seen and not carries:
                    self.held.append(now[0])
                    say("held: %s (no library of this %s build has shown device code yet)" % (name, self.keys.target))
                    return
                self.device_seen = True
                now += self.held
                self.held = []
        for item in now:
            self._store(*item)

    def _carries_device(self, path: Path) -> bool:
        """capi_split.py build's whole-split read-back, for one library: device code for the build's own target."""
        data = Path(path).read_bytes()
        if self.keys.target == "metal":
            return bool(capi_split.air_contract.modules(data))
        return self.keys.target in {(a or b).decode() for a, b in capi_split._ARCH.findall(data)}

    def _store(self, name: str, path: Path, row: dict | None, code: str) -> None:
        work = Path(tempfile.mkdtemp(prefix="unit-store-early-"))
        try:
            if row is not None and bincache.sha256_file(path) != row["sha256"]:
                say("not put at once: %s: its bytes changed after its line" % name)
                return
            extra = {"stored": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node()}
            said, size, secs = store_entry(self.stores, self.keys, name, path, row, code or None, extra, True, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        with self.lock:
            self.stored[name] = (row, code or None)
            self.said[name] = said
        say("put at once %s %s: %s (%.1f MB, %.1f s; %d s into the build)" % (
            name, self.keys.key[name][:12], "; ".join(said), size / 1e6, secs, time.time() - self.began))
        conflict_lines(said)

    def wait(self) -> None:
        """Every early put of the build ended (none is started after the build's last line)."""
        if self.pool is None:
            return
        for f in list(self.futures):
            f.result()
        self.pool.shutdown(wait=True)

    def settle(self) -> set[str]:
        """After the build: the libraries stored at once whose row the build wrote alike (module note THE ROW). One
        the build wrote otherwise is said, taken back from the stores and left to the end put; one the build did not
        record (its whole-build checks refused it, or the build stopped) stays stored, valid by its own key, and is
        said."""
        self.wait()
        if self.reason and not self.stored:
            if self.finished:
                say("%s %s: nothing put at once (%s): the end of the build puts what it compiled" % (
                    self.keys.target, self.keys.mode, self.reason))
            return set()
        ok, why = present_libraries(self.out_dir, self.keys, sorted(self.stored), front_recorded=True)
        front_rec = read_units(self.out_dir)[1].get(front_file(self.keys.target, self.keys.mode)) or {}
        alike = set()
        for name, (row, code) in sorted(self.stored.items()):
            if name not in ok:
                say("put at once and not recorded by the build: %s (%s); its entry stays, valid by its own key" % (
                    name, "; ".join(w for w in why if w.startswith(name + ":")) or "no row"))
                alike.add(name)
                continue
            theirs = ok[name] if name != "front" else None
            their_code = front_rec.get("code_sha256") if name == "front" else (theirs or {}).get("code_sha256")
            if (name != "front" and theirs != row) or (code or None) != (their_code or None):
                diff = sorted(k for k in set(row or {}) | set(theirs or {}) if (row or {}).get(k) != (theirs or {}).get(k))
                print("UNIT STORE EARLY ROW DIFFERS: %s %s %s: the row put at once differs from the build's in %s; "
                      "taken back, the build's row is put" % (self.keys.target, self.keys.mode, name,
                                                             ",".join(diff) or "code_sha256"), flush=True)
                for store, verdict in zip(self.stores, self.said.get(name, [])):
                    # only what this put wrote (`stored`, `uploaded`): an entry another build had stored is not ours
                    if verdict.split(" ")[1:2] not in (["stored"], ["uploaded"]):
                        continue
                    try:
                        store.retract(self.keys.key[name], self.keys.fields[name])
                    except (OSError, AttributeError) as exc:
                        say("could not take back %s from %s: %s" % (name, store.where, exc))
                continue
            alike.add(name)
        for name in sorted(alike):
            self._retry_skipped(name)
        if alike:
            say("%s %s: put at once as each finished: %d (%s)" % (self.keys.target, self.keys.mode, len(alike),
                                                                 ",".join(sorted(alike))))
        return alike

    def _retry_skipped(self, name: str) -> None:
        """AN EARLY PUT A STORE SKIPPED IS TRIED AGAIN AT THE END (audit w645a): a store whose put at once said
        `skipped` (an HTTP PUT that failed, no free inbox slot, an OSError) gets the library once more here, with the
        same entry; the caller's end put leaves every library of `settle`'s answer out, so without this an R2 upload that
        failed once was never made and the next job built the library again. Fails soft, as every put: said, never a
        red build. The stores that took it are not asked again."""
        said = self.said.get(name) or []
        again = [store for store, verdict in zip(self.stores, said) if verdict.split(" ")[1:2] == ["skipped:"]]
        if not again:
            return
        row, code = self.stored[name]
        path = self.out_dir / self.keys.fields[name]["file"]
        if not path.is_file() or (row is not None and bincache.sha256_file(path) != row["sha256"]):
            say("not put again: %s: its file is not the bytes put at once" % name)
            return
        work = Path(tempfile.mkdtemp(prefix="unit-store-retry-"))
        try:
            extra = {"stored": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node()}
            retried, _size, _secs = store_entry(again, self.keys, name, path, row, code, extra, True, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        by_store = dict(zip([id(s) for s in again], retried))
        self.said[name] = [by_store.get(id(s), v) for s, v in zip(self.stores, said)]
        say("put again at the end %s %s: %s" % (name, self.keys.key[name][:12], "; ".join(retried)))
        conflict_lines(retried)

    def status(self, why: str) -> list[str]:
        """The lines a stopped build ends with: what finished and is stored, what finished and is not, what compiles
        now, what never started (THE BOX'S COMPILE CORES' run entries, when the job names them)."""
        with self.lock:
            stored, finished, failed = sorted(self.stored), list(self.finished), list(self.failed)
        not_stored = sorted(n for n in finished if n in self.names and n not in self.stored)
        rest = sorted(self.names - set(finished) - set(failed))
        running = []
        if self.slots_dir:
            for _pid, (unit, _t, _m, out) in compile_sched.running_units(self.slots_dir).items():
                if out != "-" and Path(out).parent == self.out_dir and unit in rest:
                    running.append(unit)
        running = sorted(set(running))
        never = [n for n in rest if n not in running]
        return ["%s %s: STOPPED (%s) after %d s" % (self.keys.target, self.keys.mode, why, time.time() - self.began),
                "  finished and stored in every store at once: %d: %s" % (len(stored), ",".join(stored) or "none"),
                "  finished, not stored: %d: %s%s" % (len(not_stored), ",".join(not_stored) or "none",
                                                     " (%s)" % self.reason if self.reason and not_stored else ""),
                "  failed: %d: %s" % (len(failed), ",".join(sorted(failed)) or "none"),
                ("  compiling when stopped: %d: %s" % (len(running), ",".join(running) or "none")) if self.slots_dir
                else "  compiling or not started (no slots record): %d: %s" % (len(rest), ",".join(rest) or "none"),
                ("  never started: %d: %s" % (len(never), ",".join(never) or "none")) if self.slots_dir else
                "  (the next run fetches what is stored and builds only the rest)"]


class _Lines:
    """sys.stdout while a build runs (`assemble`): every write passes through as before, and each whole line also goes
    to `on_line` (A FINISHED UNIT IS STORED AT ONCE: the build's runner writes the build's output through it).
    ONE PARTIAL LINE PER THREAD (audit w645a): `print` writes its text and its newline in two calls, and the early puts'
    threads `say` while the runner writes the build's lines, so one shared buffer could join a put's text to the front
    of a `capi_split: <unit> rc=0` line, which then matched nothing and that library waited for the end put. Each
    thread's text is joined only with its own; a partial line is never handed on (only text up to a newline is)."""

    def __init__(self, inner, on_line):
        import threading
        self.inner, self.on_line, self.bufs, self.lock = inner, on_line, {}, threading.Lock()
        self._ident = threading.get_ident

    def write(self, text):
        n = self.inner.write(text)
        me = self._ident()
        with self.lock:
            buf = self.bufs.get(me, "") + text
            parts = buf.split("\n")
            rest = parts.pop()
            if rest:
                self.bufs[me] = rest
            else:
                self.bufs.pop(me, None)
        for line in parts:
            self.on_line(line)
        return n

    def flush(self):
        self.inner.flush()

    def __getattr__(self, name):
        return getattr(self.inner, name)


# ---------------------------------------------------------------- the directory's own steps

def finish_directory(out_dir: Path, target: str, mode: str, repo: Path, env: dict) -> int:
    """What tools/ops/capi_build.sh --split does after capi_split.py build (its lines from `sel_flags=` to `capi_wheel.py
    columns`), and the owned host math capi_split.py build writes beside every identical library, for a directory every
    library of which came from a store: libMojolearnMath (identical, the owned host math on), the selector library and
    program, the selector's OWNED HOST MATH audit and columns.json. The three small C compiles run side by side, the
    audit is skipped for bytes it passed before (below), the rest is two reads of the directory. Keep it in step with
    capi_build.sh (tools/tests/test_unit_store.py reads both)."""
    import host_math
    import hashlib
    ext = "dylib" if sys.platform == "darwin" else "so"
    out_dir = Path(out_dir)
    cc = env.get("CC") or "cc"
    # (macOS: capi_build.sh's own flags. Without the minimum, cc takes the build machine's macOS and the selector, the
    # first library every language opens, does not load on an older Mac)
    least = ["-mmacosx-version-min=11.0"] if ext == "dylib" else []
    sel = (["-dynamiclib", *least, "-Wl,-install_name,@rpath/libmojolearn_select.dylib",
            "-Wl,-headerpad_max_install_names"] if ext == "dylib" else ["-shared", "-fPIC"])
    source = "adapters/select/mojolearn_select.c"
    steps = [[cc, "-O2", *sel, "-o", str(out_dir / ("libmojolearn_select." + ext)), source, "-ldl"],
             [cc, "-O2", *least, "-DMOJOLEARN_SELECT_MAIN", "-o", str(out_dir / "mojolearn_select"), source, "-ldl"]]
    # THE THREE C COMPILES SIDE BY SIDE (lane w679): the owned host math helper and the selector's library and program
    # are independent compiles of the box's C compiler (each writes its own file); they ran one after the other, about
    # 22 s of round 6's library step with every library fetched (the unit_store summary's `built 0 (22 s)`). Three
    # threads, each waiting on its own compiler process (the helper's build_helper runs its compiles the same way)
    helper = host_math.staged(target, mode) and env.get(host_math.OWNED_SWITCH, "1") != "0"

    def build_one(which):
        if which == "helper":
            try:
                return which, host_math.build_helper(out_dir, env.get("CC") or None), ""
            except (OSError, subprocess.SubprocessError) as exc:
                return which, None, str(exc)
        rc = subprocess.run(steps[which], cwd=repo, env=env).returncode
        return which, None, "" if rc == 0 else " ".join(steps[which])
    jobs = (["helper"] if helper else []) + [0, 1]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        done = list(pool.map(build_one, jobs))
    for which, receipt, failed in done:
        if which == "helper":
            if failed:
                say("REFUSING: libMojolearnMath did not build (tools/ops/host_math.py helper): %s" % failed)
                return 1
            (out_dir / "logs").mkdir(exist_ok=True)
            (out_dir / "logs" / ("libMojolearnMath.%s_%s.json" % (target, mode))).write_text(
                json.dumps(receipt, sort_keys=True) + "\n")
        elif failed:
            say("the selector beside the library did not build: %s" % failed)
            return 1
    # THE SELECTOR'S AUDIT, ONCE PER BYTES (lane w679): the verdict of tools/ops/host_math.py audit is kept beside the
    # report as the sha256 of the bytes it passed and of the audit's own script (logs/select-audit-passed.txt: under
    # logs/, never beside the libraries, where tools/ops/built_bytes.py HELPER_PREFIXES would count a file named
    # libmojolearn_select.* as a helper library of every row's bytes key), and a selector of the same bytes under the
    # same audit (the box's store directory keeps both across jobs) is not audited again; other bytes or another audit are
    selector = out_dir / ("libmojolearn_select." + ext)
    report, passed = out_dir / "libmojolearn_select.hostmath.json", out_dir / "logs" / "select-audit-passed.txt"
    tool = Path(repo) / "tools" / "ops" / "host_math.py"
    digest = (hashlib.sha256(selector.read_bytes()).hexdigest() + " " + hashlib.sha256(tool.read_bytes()).hexdigest()
              if selector.is_file() and tool.is_file() else "")
    try:
        same = bool(digest) and report.is_file() and passed.read_text().strip() == digest
    except OSError:
        same = False
    if same:
        say("the selector's host math audit: passed for these bytes before (%s), not run again" % digest[:12])
    else:
        passed.unlink(missing_ok=True)
        with open(report, "w") as sink:
            rc = subprocess.run([sys.executable, "tools/ops/host_math.py", "audit", str(selector)], cwd=repo, env=env,
                                stdout=sink).returncode
        if rc != 0:
            say("the selector imports the platform's math (tools/ops/host_math.py audit)")
            return 1
        if digest:
            passed.parent.mkdir(exist_ok=True)
            passed.write_text(digest + "\n")
    if subprocess.run([sys.executable, "tools/ops/capi_wheel.py", "columns", str(out_dir)], cwd=repo, env=env).returncode:
        say("columns.json beside the library was not written (tools/ops/capi_wheel.py columns)")
        return 1
    return 0


def write_unit_keys(out_dir: Path, keys: Keys, repo: Path, env: dict, units: dict | None = None) -> int:
    """<front stem>.unit-keys.json from the units actually present (module note ASSEMBLING): capi_split.py keys in the
    caller's environment, as capi_build.sh write_unit_keys runs it, written only when every unit of the column is
    present with its row's bytes; else no record (the checks then refuse the directory, as for a partial build).
    UNITS (THE VERIFY KEYS ONCE PER JOB, lane w679): capi_split.verify_keys's rows for this checkout, column and key
    environment, computed by the caller's own staging (tools/ops/check_tiers.py lib reads them from the keys step's
    library facts, which it accepts only for this tree and this key environment): the document is then written here by
    capi_split.keys_document, the same function `capi_split.py keys` ends in, and no second staging and walk runs.
    Round 6 (box-r6-4d2f5ce6fa, logs/lib-cpu.log): with all 30 libraries fetched in 27 s, this record's `capi_split.py
    keys` was about 630 of the step's 688 s (the unit_store summary line's total less its fetch, finish and put)."""
    out_dir = Path(out_dir)
    front = out_dir / front_file(keys.target, keys.mode)
    record = out_dir / (front.name.split(".")[0] + ".unit-keys.json")
    record.unlink(missing_ok=True)
    _ok, why = present_libraries(out_dir, keys, keys.names)
    if why:
        say("no key record (%s): %s" % (record.name, "; ".join(why[:6])))
        return 1
    libs = ["--library", str(front), "--library", str(out_dir / capi_split.UNITS_MANIFEST)]
    helper = out_dir / capi_split.host_math.HELPER["macho" if sys.platform == "darwin" else "elf"]
    if helper.is_file():
        libs += ["--library", str(helper)]
    tmp = record.with_name(record.name + ".tmp")
    if units:
        import copy
        try:
            doc = capi_split.keys_document(copy.deepcopy(units), keys.target, keys.mode, libs[1::2])
            tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            tmp.unlink(missing_ok=True)
            say("WARNING: no verify reuse keys written from the given unit facts (%s); this library is not reusable"
                % exc)
            return 1
        os.replace(tmp, record)
        say("verify reuse keys -> %s (the keys step's verify keys of this tree: no second staging)" % record)
        return 0
    rc = subprocess.run([sys.executable, "tools/ops/capi_split.py", "keys", "--target", keys.target, "--mode", keys.mode,
                         *libs, "--json", str(tmp)], cwd=repo, env=env, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL).returncode
    if rc != 0:
        tmp.unlink(missing_ok=True)
        say("WARNING: no verify reuse keys written (tools/ops/capi_split.py keys); this library is not reusable")
        return 1
    os.replace(tmp, record)
    say("verify reuse keys -> %s" % record)
    return 0


def column_names(m=None) -> list[str]:
    """"front" and every unit of the map (tools/ops/capi_units.json): the libraries of a whole build."""
    m = m if m is not None else capi_split.load_map()
    return ["front"] + sorted(u["unit"] for u in m["units"])


def drop_libraries(out_dir: Path, target: str, mode: str, names) -> None:
    """Remove the files of the libraries `names` of the column from `out_dir` before they are built, and their records
    in units.json (a unit's row; the front's sha256, its seams kept: capi_split.py build judges units built beside a
    front it did not rebuild by them) (module note WHAT IS STORED: after the build, a library there with its recorded
    bytes is one this build wrote and passed; a build that stops early, or a library whose compile or checks fail,
    leaves neither old bytes nor an old record to be taken for new ones, also when a new compile wrote the old bytes
    again before the build stopped)."""
    names = list(names)
    for name in names:
        (Path(out_dir) / library_file(name, target, mode)).unlink(missing_ok=True)
    if not names or not (Path(out_dir) / capi_split.UNITS_MANIFEST).is_file():
        return
    front_name = front_file(target, mode)
    rows, fronts = read_units(out_dir)
    kept = [r for r in rows if not (r.get("front") == front_name and r.get("unit") in names)]
    if "front" in names and "sha256" in (fronts.get(front_name) or {}):
        # ("program": the removed front's device program, capi_split.py build; a fetched front gets none, place_rows)
        fronts[front_name] = {k: v for k, v in fronts[front_name].items()
                              if k not in ("sha256", "code_sha256", "program")}
    elif len(kept) == len(rows):
        return
    write_units(out_dir, kept, fronts)


def run_audit(out_dir, target: str, mode: str, files, flags, repo: Path = REPO, env: dict | None = None,
              prefix=()) -> int:
    """tools/ops/capi_split.py audit over `files` of `out_dir` (assemble `audit_fetched`), its lines passed through."""
    cmd = [*prefix, "python3", "tools/ops/capi_split.py", "audit", "--target", target, "--mode", mode,
           "--out-dir", str(out_dir), "--flags=" + " ".join(flags), "--files", ",".join(files)]
    say("auditing the %d libraries placed from a store (tools/ops/capi_split.py audit --target %s --mode %s)"
        % (len(files), target, mode))
    return subprocess.run(cmd, cwd=repo, env=env).returncode


#: what a failed compile says when it is not a source error with a file and a line (": error:"): the Metal verifier names
#: the function and the instruction it refuses and ends in an LLVM ERROR; the linker says "ld: "
_FAILURE_WORDS = (": error:", "constraint failed", "LLVM ERROR", "Metal-unsupported", "unsupported type",
                  "Undefined symbols", "ld: error", "ld: symbol(s) not found")


def log_note(log: Path, rc: int, most: int = 8) -> str:
    """One line about a finished unit's compile log: how many warnings it holds, by kind, with the log's path, and, for
    a failed unit, the lines that say why (2026-12-26: logs of 20,000 to 57,000 lines, and two units that failed in the
    Metal verifier with no `: error:` line). The log itself stays whole on disk. "" when there is none or nothing to
    say. One read of the unit's log, once per unit, after its compile."""
    total = getitem = deprecated = 0
    why: list[str] = []
    try:
        with open(log, errors="replace") as fh:
            for line in fh:
                if ": warning: " in line:
                    total += 1
                    if "positional `__getitem__` is deprecated" in line:
                        getitem += 1
                    elif " is deprecated" in line:
                        deprecated += 1
                elif rc != 0 and len(why) < most and any(w in line for w in _FAILURE_WORDS):
                    words = line.strip()[:300]
                    if words not in why:
                        why.append(words)
    except OSError:
        return ""
    parts = []
    if why:
        parts.append("FAILED: " + " | ".join(why))
    if total:
        parts.append("%d warnings (%d positional `__getitem__`, %d other deprecations, %d others)" % (
            total, getitem, deprecated, total - getitem - deprecated))
    return "; ".join(parts) + " in %s" % log if parts else ""


def boot_time() -> float:
    """The epoch second this Mac started, 0.0 where `sysctl kern.boottime` does not say (every other system)."""
    if sys.platform != "darwin":
        return 0.0
    try:
        text = subprocess.run(["/usr/sbin/sysctl", "-n", "kern.boottime"], capture_output=True, text=True).stdout
    except OSError:
        return 0.0
    got = re.match(r"\{ sec = ([0-9]+),", text)
    return float(got.group(1)) if got else 0.0


def command_of(pid: str) -> str:
    """The command line of process PID ("" when there is none)."""
    if not pid.isdigit():
        return ""
    return subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout.strip()


def drop_dead_stage_lock(target: str, mode: str, env: dict, booted=None, command=command_of) -> bool:
    """Remove the lock of the build's fixed staging directory (capi_split.py stage_directory) when it was written before
    this machine started: a crash leaves it, and once its process number belongs to another program capi_split.py reads
    it as held, stages in a random directory, and nothing is stored as it finishes (EarlyPut `reason`), so the next
    crash would lose every unit (lane w943, 2026-12-26). The time alone does not decide: macOS moves its start time when
    the clock is set, so a lock whose process is a capi_split.py is never removed (two builds would empty each other's
    staging directory). Once per build. Returns whether one was removed."""
    lock = Path(env.get("MOJOLEARN_STAGE_HOME") or env.get("TMPDIR") or tempfile.gettempdir()) / \
        "mojolearn-capi-split" / ("%s_%s.pid" % (target, mode))
    booted = boot_time() if booted is None else booted
    try:
        if lock.stat().st_mtime >= booted or "capi_split" in command(lock.read_text().strip()):
            return False
        lock.unlink()
    except OSError:
        return False
    say("the staging lock %s was left by a build that ended with the machine's last run: removed" % lock)
    return True


#: EVERY kernel of a library compiled for another macOS than the stated one (tools/ops/macos_floor.py target_problems,
#: printed by capi_split.py build) is no fault of that unit: the build's setting or the toolchain is wrong and every
#: unit after it will be refused the same way. The 2026-12-26 build compiled six units into that refusal.
_WRONG_MACOS = re.compile(r"^capi_split: REFUSING: \S+: ([0-9]+) of its \1 Metal libraries compiled for ")


def _tree_of(pid: int) -> list[int]:
    """`pid` and every process below it, parents first (`ps`: a build is a shell, pixi, capi_split.py, the slot script
    and the compiler)."""
    got = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    below: dict[int, list[int]] = {}
    for line in got.splitlines():
        words = line.split()
        if len(words) == 2:
            below.setdefault(int(words[1]), []).append(int(words[0]))
    out = [pid]
    for p in out:
        out.extend(below.get(p, ()))
    return out


def run_build(cmd: list[str], env: dict, plan: str, repo: Path = REPO) -> int:
    """The library build, its output passed through line by line (the caller's log), through sys.stdout so that
    `assemble`'s watcher sees each library's line as it is printed (A FINISHED UNIT IS STORED AT ONCE; check_tiers.py
    run_claiming passes it the same way); its error stream as before. A build whose Metal target is wrong as a whole
    (`_WRONG_MACOS`) is ended at its first refused unit, exit 5; what had passed stays stored."""
    import signal
    say("building %s: %s" % (plan, " ".join(cmd)))
    proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE, text=True, errors="replace")
    ended = False
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if not ended and _WRONG_MACOS.match(line):
            ended = True
            say("ending the build: every kernel of that unit was compiled for the wrong macOS, so every other unit's "
                "would be (tools/compile_slot.sh THE METAL KERNELS' MINIMUM MACOS; the Metal build needs --slot)")
            for pid in _tree_of(proc.pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
    rc = proc.wait()
    return 5 if ended else rc


# ---------------------------------------------------------------- assemble

#: capi_split.py build arguments that decide only WHEN and HOW MANY compiles run, never what a compile writes (lane
#: w504, 2026-12-18; the laptop's Apple build, tools/ops/apple_release_build.sh, passes `--slot --workers 1`, the
#: laptop rule): --slot runs each compile through tools/compile_slot.sh (a semaphore; on macOS it sets
#: MOJOLEARN_COMPILE_JOBS=1 when unset, which is the value the key reads when unset: capi_split.KEY_ENV_DEFAULTS, so the
#: compile and its key agree), --workers N is how many units compile at once. Each unit is still one compile of its
#: own staged closure with the column's flags. Any other argument keeps the refusal above.
SCHEDULE_ONLY_FLAGS = {"--slot": False, "--workers": True}


def schedule_only(split_args: str) -> bool:
    """Whether SPLIT_ARGS holds only SCHEDULE_ONLY_FLAGS (with a positive integer after --workers)."""
    import shlex
    try:
        words = shlex.split(split_args)
    except ValueError:
        return False
    i = 0
    while i < len(words):
        w = words[i]
        name, eq, val = w.partition("=")
        if name not in SCHEDULE_ONLY_FLAGS:
            return False
        if SCHEDULE_ONLY_FLAGS[name]:
            if not eq:
                i += 1
                val = words[i] if i < len(words) else ""
            if not val.isdigit() or int(val) < 1:
                return False
        elif eq:
            return False
        i += 1
    return bool(words)


def shapes_for_build(env: dict, keys, out_dir) -> dict:
    """ENV with the units' shapes named (compile_sched SHAPES_ENV): as it is when its file reads (the keys step's);
    else with <out_dir>/logs/unit-shapes.json written from the closures of KEYS' own walk (the compile tier, whose job
    has no keys step); as it is when neither knows them (the history is then matched without shapes)."""
    closures = getattr(keys, "closures", None)
    if compile_sched.read_shapes(env.get(compile_sched.SHAPES_ENV, "")) or not closures:
        return env
    import check_tiers
    m = capi_split.load_map()
    path = Path(out_dir) / "logs" / "unit-shapes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compile_sched.unit_shapes(m, closures, check_tiers.seam_callees(m)), sort_keys=True))
    return dict(env, **{compile_sched.SHAPES_ENV: str(path)})


def assemble(target: str, mode: str, out_dir, *, repo: Path = REPO, env: dict | None = None, wanted=None,
             split_args: str = "", stores: list | None = None, keys: Keys | None = None, run=None, finish=None,
             record=None, repoint=None, prefix=(), put_all: bool = False, workers: int | None = None,
             generated: bool = False, audit_fetched: bool = False, audit=None, early_hooks: dict | None = None) -> int:
    """The column's split library in `out_dir`: the libraries of `wanted` (None: every library) fetched where a store
    holds their key, the rest built (module note ASSEMBLING); what was built put (`put_all`: every library of the column
    the directory holds, tools/ops/check_tiers.py lib, whose directory is the box's own store; after a failed build
    only what this build wrote and passed: module note WHAT IS STORED). `run(cmd, env, plan)` runs a build (plan "all"
    or the comma list), `finish` / `record` / `repoint` are finish_directory / write_unit_keys /
    check_tiers.repoint_runtime (the tests give their own). `generated`: the caller ran tools/ops/write_build_sources.sh
    for this checkout (tools/ops/check_tiers.py lib, before its one key computation), so no generator runs again (the
    build gets --no-generate). With no store: `[prefix] bash tools/ops/capi_build.sh --target T --mode M --split
    --out-dir DIR [--no-generate] [--split-args "--units <wanted>"]`, the libraries it builds removed first
    (`drop_libraries`). `audit_fetched` (a directory that SHIPS: tools/ops/capi_release_build_job.sh): every library
    placed from a store is audited again once the directory is whole (`audit(out_dir, target, mode, files, flags)`,
    default `run_audit`: tools/ops/capi_split.py audit, the build's own gates in the form that rewrites nothing). A
    stored library passed them when it was built and the store's sha256 says the stored bytes are those, but its
    runtime directory was repointed since (other bytes), so its verdict is not reused: an audit verdict is reused only
    by the same bytes. A refusal ends the assembly red (exit 6) and nothing more is put. THE SAME BYTES SHIP WHETHER A
    LIBRARY WAS COMPILED HERE OR FETCHED (lane w506, 2026-12-18): a fetched library's runtime directory is written in
    place over the builder's, which has the same length (tools/ops/check_tiers.py repoint_in_place), so it is the
    compiled file but for the characters of that one path, and the wheel pack writes `$ORIGIN` over exactly that
    string in both. Nothing is rewritten here for it.
    Returns the build's exit code (0 when every library is there)."""
    repo = Path(repo)
    env = dict(os.environ if env is None else env)
    out_dir = Path(out_dir).resolve()
    stores = stores_from_env(env) if stores is None else stores
    if stores and split_args.strip() and not schedule_only(split_args):
        # audit w101a-unit-store: more capi_split.py build arguments (--flags, a --define arm through them) can change
        # what is built and are in no store key: such a build neither fetches nor puts
        say("--split-args %r: no store (its arguments are not in the store key): building as before" % split_args)
        stores = []
    build_run = run or (lambda cmd, e, plan: run_build(cmd, e, plan, repo))

    def run(cmd, e, plan):
        # A FAILED COMPILE'S PEAK IS NEVER PLANNED BELOW ITS RESERVATION (compile_sched.fold_failed_peaks; audit
        # w590a): before the build reads this directory's peaks.tsv (a row an earlier build left) and after it wrote
        # its own. One small file read twice per build, outside every loop; no key reads it
        compile_sched.fold_failed_peaks(out_dir / "peaks.tsv")
        # THE CARRIED MEASUREMENT AND THE UNIT'S SHAPE (compile_sched; lane w873): a box job's unit reserves each
        # library by the box's carried history at the unit's present shape, else by the stated default, and says so.
        # The shapes are the keys step's (MOJOLEARN_UNIT_SHAPES), else of this call's own walk. In no key; once a build
        if e.get("SCHED_LEDGER_ENTRY"):
            e = shapes_for_build(e, keys, out_dir)
            units = column_names() if plan == "all" else [u for u in plan.split(",") if u]
            say(compile_sched.write_planned_peaks(out_dir, units, target, mode, repo, e))
        try:
            return build_run(cmd, e, plan)
        finally:
            compile_sched.fold_failed_peaks(out_dir / "peaks.tsv")
    cmd = [*prefix, "bash", "tools/ops/capi_build.sh", "--target", target, "--mode", mode, "--split",
           "--out-dir", str(out_dir)]
    if not stores:
        args = " ".join(x for x in (("--units " + ",".join(wanted)) if wanted else "", split_args) if x)
        # (a caller's own --units in split_args names what it builds: nothing else is removed)
        drop_libraries(out_dir, target, mode, wanted or ([] if "--units" in split_args else column_names()))
        return run(cmd + (["--no-generate"] if generated else []) + (["--split-args", args] if args else []), env,
                   ",".join(wanted) if wanted else "all")
    began = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if keys is None:
        # the generated sources first (capi_build.sh writes them before it stages; the keys stage the same tree), then
        # the build runs with --no-generate. Under the caller's `prefix`, as capi_build.sh ran them (audit
        # w101a-unit-store: check_tiers.py lib builds under `pixi run`, so its generators ran with pixi's python3; the
        # lane ran them with the box's, whose unicodedata can write other tables). Not again when the caller ran them
        if not generated and subprocess.run([*prefix, "bash", "tools/ops/write_build_sources.sh", "unit_store"],
                                            cwd=repo, env=env).returncode:
            return 1
        try:
            keys = checkout_keys(target, mode, workers)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            # never a wrong reuse: without keys nothing is fetched or put, and the build is the one of before
            say("WARNING: no store keys (%s): building as before, nothing fetched or put" % exc)
            args = " ".join(x for x in (("--units " + ",".join(wanted)) if wanted else "", split_args) if x)
            drop_libraries(out_dir, target, mode, wanted or column_names())
            return run(cmd + ["--no-generate"] + (["--split-args", args] if args else []), env,
                       ",".join(wanted) if wanted else "all")
    t_keys = time.time() - began
    # THE STORE KEYS RECORD (decide, lane w679): where the caller asks (the box job's fast library units)
    if env.get("MOJOLEARN_UNIT_STORE_KEYS_OUT"):
        try:
            write_store_keys(env["MOJOLEARN_UNIT_STORE_KEYS_OUT"], keys, repo)
        except OSError as exc:
            say("WARNING: no store keys record (%s)" % exc)
    names = keys.names if wanted is None else [n for n in keys.names if n in set(wanted)]
    hits = fetch(stores, keys, names, out_dir, repo, repoint, workers)
    t_fetch = time.time() - began - t_keys
    if hits:
        place_rows(out_dir, keys, hits)
    misses = [n for n in names if n not in hits]
    if misses and env.get("MOJOLEARN_UNIT_STORE_FETCH_ONLY") == "1":
        # a GPU box compiles no library: the CPU box builds it (tools/cpu_central.sh build), the store carries it
        say("%s %s: REFUSING to compile (MOJOLEARN_UNIT_STORE_FETCH_ONLY=1): fetched %d, not in a store: %s" % (
            target, mode, len(hits), ",".join(misses)))
        return 7
    whole = not hits and set(names) == set(keys.names)
    t0 = time.time()
    early_ok = set()   # A FINISHED UNIT IS STORED AT ONCE: the libraries put as they finished (EarlyPut.settle)
    if misses:
        units = "" if whole else "--units " + ",".join(misses)
        args = " ".join(x for x in (units, split_args) if x)
        drop_libraries(out_dir, target, mode, misses)  # module note WHAT IS STORED: no old bytes taken for new ones
        drop_dead_stage_lock(target, mode, env)
        # A FINISHED UNIT IS STORED AT ONCE (above EarlyPut): each library is put as its compile line passes
        early = EarlyPut(stores, keys, out_dir, misses, whole=whole, repo=repo, env=env, prefix=prefix,
                         slots_dir=env.get(compile_sched.SLOTS_DIR_ENV, ""), **(early_hooks or {}))
        rc = run_watched(early, lambda: run(cmd + ["--no-generate"] + (["--split-args", args] if args else []), env,
                                            "all" if whole else ",".join(misses)))
        early_ok = early.settle()
        if rc != 0:
            # A RED BUILD KEEPS WHAT BUILT (module note WHAT IS STORED): the misses this build wrote and passed are
            # put, each valid by its own key; a failed or missing one is never put (those put at once are not again)
            said = put(stores, keys, out_dir, [n for n in misses if n not in early_ok], workers,
                       extra={"built_here": misses}, front_recorded=True)
            say("%s %s: fetched %d, the build of %s failed (rc %d); put at once as they finished: %d; put now what "
                "built and passed: %s" % (target, mode, len(hits), "every library" if whole else ",".join(misses), rc,
                                          len(early_ok), put_summary(said)))
            return rc
    else:
        rc = (finish or finish_directory)(out_dir, target, mode, repo, env)
        if rc != 0:
            return rc
    t_build = time.time() - t0
    if audit_fetched and hits:
        # THE AUDITS OF WHAT WAS NOT COMPILED HERE (docstring), after the build or the directory's own steps: the owned
        # host math's audit reads the helper they leave beside the libraries
        files = [keys.fields[n]["file"] for n in sorted(hits)]
        arc = (audit or (lambda d, t, m, f, fl: run_audit(d, t, m, f, fl, repo, env, prefix)))(
            out_dir, target, mode, files, keys.flags)
        if arc != 0:
            say("%s %s: REFUSING: %d libraries placed from a store do not pass the build's audits on the bytes that "
                "would ship (tools/ops/capi_split.py audit, printed above): nothing more is put" % (target, mode, len(files)))
            return 6
        say("%s %s: the %d libraries placed from a store pass the build's audits (rewriting nothing)" % (
            target, mode, len(files)))
    t0 = time.time()
    if not whole:
        # (capi_build.sh writes no key record for a build of chosen units, and none ran when every library was a hit)
        (record or write_unit_keys)(out_dir, keys, repo, env)
    t_record = time.time() - t0
    t0 = time.time()
    said = put(stores, keys, out_dir, [n for n in (keys.names if put_all else misses) if n not in early_ok], workers,
               extra={"built_here": misses})
    # THE SUB-STEPS' SECONDS (lane w679): every part of the total is named, so a step that takes the time is seen
    # (round 6: 630 of 688 s were the key record's second staging, which this line did not name)
    say("%s %s: libraries %d: fetched %d (%.1f MB, %.0f s), built %d (%.0f s%s), put at once %d, put: %s (%.0f s); "
        "keys %.0f s; key record %.0f s; total %.0f s" % (
            target, mode, len(keys.names), len(hits), sum(h["bytes"] for h in hits.values()) / 1e6, t_fetch,
            len(misses), t_build, ": " + ",".join(misses) if misses else "", len(early_ok), put_summary(said),
            time.time() - t0, t_keys, t_record, time.time() - began))
    return 0


def run_watched(early: EarlyPut, build) -> int:
    """`build()` with its output watched (A FINISHED UNIT IS STORED AT ONCE): sys.stdout passes every line to
    `early.line` while it runs, and a TERM or INT (the job's cap: tools/gpu_queue_box.sh sends TERM to every process of
    the job) ends this process with the build's last lines: what finished and is stored, what compiled, what never
    started (`EarlyPut.status`), after the early puts in flight had UNIT_STORE_TERM_WAIT seconds (default 5; the
    persist wrapper kills the job 10 s after its TERM) to land."""
    import signal
    import threading
    previous_out = sys.stdout
    sys.stdout = _Lines(previous_out, early.line)
    handlers = {}

    def stopped(signum, _frame):
        if early.futures:
            concurrent.futures.wait(list(early.futures), timeout=float(os.environ.get("UNIT_STORE_TERM_WAIT") or 5))
        # (straight to the stream under the watcher: the signal may have come inside one of its writes)
        for line in early.status("signal %s" % signal.Signals(signum).name):
            previous_out.write("unit_store: %s\n" % line)
        previous_out.flush()
        os._exit(128 + signum)

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            handlers[sig] = signal.signal(sig, stopped)
    try:
        return build()
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)
        sys.stdout.flush()
        sys.stdout = previous_out


# ---------------------------------------------------------------- the commands

# (Removed 2026-12-16: the `put` command, a green directory put into the stores as one step. Its one caller was
# tools/ops/capi_release_build_job.sh after its builds; every build step now puts what it compiled itself (`assemble`),
# and tools/ops/check_tiers.py lib calls `put` the function. No job and no document named the command any more.)

# ---------------------------------------------------------------- decide (lane w679)
# THE PLAN BEFORE A BOX IS RENTED (tools/ops/compile_sched.py plan --explain, tools/ops/round_explain.sh). The laptop
# cannot compute a box's store key: it holds the box's flags (the host column's target CPU is the platform's), C
# compiler, linker, glibc and platform (THE KEY above). What it can know: which libraries' staged closures hold a file
# changed since the commit of the last box job (tools/ops/check_tiers.py units_since, the one reading of a change; a
# library whose closure, seam and build steps did not change has the build key it had there, on a box of the same kind),
# and whether R2 still lists the store key that job recorded for it (THE STORE KEYS RECORD, write_store_keys: every
# library step of a box job writes one into its results). So, per library: `compile` when the change reaches it, or when
# R2 lacks the key the last job had; `fetch` otherwise; every library `compile` with no record. A prediction for the
# orchestrator: on the box every library is still decided by its own key (a wrong guess here costs a compile, never a
# stale library). Compiles and fetches nothing.
STORE_KEYS_SCHEMA = "mojolearn.store-keys.v1"


def write_store_keys(path, keys: Keys, repo: Path = REPO) -> None:
    """THE STORE KEYS RECORD of one column on this box (module note above): the commit, the system fields, each
    library's build key and store key."""
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    doc = {"schema": STORE_KEYS_SCHEMA, "target": keys.target, "mode": keys.mode, "commit": commit,
           "system": keys.system, "build": dict(keys.build), "keys": dict(keys.key)}
    Path(path).write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n")


def decide(names, reached, why_reached: str, recorded: dict | None, listed: set | None, since: str
           ) -> list[tuple[str, str, str]]:
    """[(library, "fetch" | "compile", why)] (module note above). NAMES: the column's libraries; REACHED: those whose
    staged closure holds a change since SINCE (the last job's commit); RECORDED: {library: the store key the last job
    had}; LISTED: the store keys R2 lists (None: no listing)."""
    out = []
    for name in names:
        if recorded is None:
            out.append((name, "compile", "no record of the last box job's store keys: not known to be stored"))
        elif name in reached:
            out.append((name, "compile", "the change since %s reaches it (%s)" % (since[:10], why_reached)))
        elif name not in recorded:
            out.append((name, "compile", "the last job (%s) had no such library" % since[:10]))
        elif listed is None:
            out.append((name, "compile", "unchanged since %s, but no R2 listing to say its store key %s is held" % (
                since[:10], recorded[name][:12])))
        elif recorded[name] in listed:
            out.append((name, "fetch", "unchanged since %s and R2 holds the store key it had there (%s)" % (
                since[:10], recorded[name][:12])))
        else:
            out.append((name, "compile", "unchanged since %s, but R2 lacks the store key it had there (%s)" % (
                since[:10], recorded[name][:12])))
    return out


def cmd_decide(a) -> int:
    import check_tiers
    try:
        doc = json.loads(Path(a.record).read_text()) if a.record else None
    except (OSError, ValueError):
        doc = None
    ok = isinstance(doc, dict) and doc.get("schema") == STORE_KEYS_SCHEMA and (doc.get("target"), doc.get("mode")) == (
        a.target, a.mode) and isinstance(doc.get("keys"), dict) and bool(doc.get("commit"))
    names = column_names()
    listed = set(bincache.read_map(a.map)["get"]) if a.map and Path(a.map).is_file() else None
    if ok:
        since = doc["commit"]
        reached, why = check_tiers.units_since(REPO, since, a.sha, a.target, a.mode)
        rows = decide(names, set(reached), why, dict(doc["keys"]), listed, since)
    else:
        print("unit_store decide: no store keys record of %s %s (%s): every library counted as compiled"
              % (a.target, a.mode, a.record or "no --record"))
        rows = decide(names, set(), "", None, listed, "")
    Path(a.out).write_text("".join("%s\t%s\t%s\n" % r for r in rows))
    n_fetch = sum(1 for _n, act, _w in rows if act == "fetch")
    # (audit w679a: a PREDICTION, said so; no R2 listing, said so: every library then counts as compiled)
    print("unit_store decide: %s %s: %d libraries, %d to fetch, %d to compile -> %s (a prediction: the box decides "
          "every library by its own key%s)" % (a.target, a.mode, len(rows), n_fetch, len(rows) - n_fetch, a.out,
                                               "" if listed is not None else "; no R2 listing (no credentials or no "
                                               "--map): nothing is known to be held, every library counts as compiled"))
    return 0


def held(stores: list, keys: Keys) -> tuple[list[str], list[str]]:
    """(the libraries of the column a directory store of STORES holds under this checkout's key, the ones it does not).
    By the entry's own record alone: a damaged entry is found at the fetch (`DirStore.get`)."""
    dirs = [s for s in stores if isinstance(s, DirStore)]
    has = [n for n in keys.names if any((s.home(keys.key[n], keys.fields[n]) / "meta.json").is_file() for s in dirs)]
    return has, [n for n in keys.names if n not in has]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide", help="each library of a column: fetch or compile on a box, and why (compiles nothing)")
    d.add_argument("--target", default="host")
    d.add_argument("--mode", default="identical")
    d.add_argument("--sha", default="HEAD", help="the commit the box would build (default HEAD)")
    d.add_argument("--record", default="", help="the last box job's store keys record of this column "
                   "(verdict-table/store-keys-<target>-<mode>.json, write_store_keys)")
    d.add_argument("--map", default="", help="an R2 listing of namespace lib (tools/bincache_leg.sh plan's map)")
    d.add_argument("--out", required=True, help="the decide file: <library>\\t<fetch|compile>\\t<why> a line")
    for name in ("build", "keys", "held"):
        s = sub.add_parser(name)
        s.add_argument("--target", default="host")
        s.add_argument("--mode", default="identical")
        if name == "build":
            s.add_argument("--out-dir", required=True)
            s.add_argument("--split-args", default="", help="more capi_split.py build arguments (capi_build.sh's)")
            s.add_argument("--no-generate", action="store_true",
                           help="the caller wrote the build's generated sources for this checkout already")
            s.add_argument("--audit-fetched", action="store_true",
                           help="audit again every library placed from a store (a directory that ships)")
        if name == "keys":
            s.add_argument("--json", default="")
    a = p.parse_args(argv)
    if a.cmd == "decide":
        return cmd_decide(a)
    if a.cmd == "build":
        return assemble(a.target, a.mode, a.out_dir, split_args=a.split_args, generated=a.no_generate,
                        audit_fetched=a.audit_fetched)
    keys = checkout_keys(a.target, a.mode)
    if a.cmd == "held":
        has, lacks = held(stores_from_env(os.environ), keys)
        say("HELD %s %s: %d of %d libraries are in the store; %d would compile: %s" % (
            a.target, a.mode, len(has), len(keys.names), len(lacks), ",".join(lacks) or "none"))
        return 0
    doc = {n: {"key": keys.key[n], "fields": keys.fields[n]} for n in keys.names}
    if a.json:
        Path(a.json).write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n")
    for n in keys.names:
        print(n, keys.key[n])
    return 0


if __name__ == "__main__":
    sys.exit(main())
