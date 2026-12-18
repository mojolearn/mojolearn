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

WHAT IS STORED AND WHEN. Each library BUILT by a build whose own compile and own checks passed (its audits, the PTX .rn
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
promote, which refuses the second. (A unit names the runtime directory of the worktree that built it, DT_RUNPATH, so
two builders' bytes differ there: see the report's open doubt.)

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

SCHEMA = "mojolearn.unit-store.v1"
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

def system_fields(environ=None) -> dict:
    """The box a library is linked on (module note THE KEY, audit w101a-unit-store): bincache.os_fields (os-release,
    glibc, machine, `ld --version`, `cc --version`; the host CPU only where no --target-cpu is pinned), the Mac's own
    compilers, and the MOJO_ / MODULAR_ build environment by the program cache's rule. A few `--version` calls: once
    per Keys, before any thread."""
    import native_testsuite_cache
    environ = os.environ if environ is None else environ
    return {"os": bincache.os_fields(), "apple": bincache.darwin_toolchain(),
            "build_env": native_testsuite_cache.ts_build_env(environ),
            "stage_env": {k: environ.get(k, "-") for k in STAGE_ENV}}


def fields_of(target: str, mode: str, name: str, build_key: str, flags, system: dict) -> dict:
    return {"schema": SCHEMA, "target": target, "mode": mode, "library": name,
            "file": library_file(name, target, mode), "platform": platform_name(), "args": list(flags),
            "build_key": build_key, "system": system}


class Keys:
    """The store keys of one checkout's column: {library: fields} and {library: key}, and this tree's seam of every unit
    with the front (a fetched unit's row must carry it). `system`: system_fields() of this box when not given.
    `closures`: {library: the files its staged closure reads} of the same walk when the caller asked for them
    (checkout_keys; tools/ops/check_tiers.py THE SEAM REACH), else None."""

    def __init__(self, target: str, mode: str, build: dict, seams: dict, flags, system: dict | None = None,
                 closures: dict | None = None):
        self.target, self.mode, self.flags = target, mode, list(flags)
        self.build, self.seams = dict(build), dict(seams)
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
                                                      skip=capi_split.identical_key_skip(tree, mode, flags))
    finally:
        shutil.rmtree(tree, ignore_errors=True)
    return Keys(target, mode, {n: v["key"] for n, v in keys.items()}, seams, flags, closures=closures)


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
#: stored it, the machine that built it again. Appended, never pruned; tools/release_status.py prints its `differ` lines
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
        with open(self.uploads / "uploads.tsv", "a") as fh:  # one short line per write: O_APPEND keeps writers whole
            fh.write("%s\t%s\t%s\t%s\tsabotage=0\n" % (self.m["header"]["leg"], slot, dest, key))
        return "uploaded %s" % slot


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
    """units.json in capi_split.py build's own form (one row a line, sorted), through a temporary name."""
    lines = sorted(json.dumps(r, sort_keys=True) for r in rows)
    path = Path(out_dir) / capi_split.UNITS_MANIFEST
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text('{"schema": "%s", "fronts": %s, "units": [\n%s\n]}\n'
                   % (UNITS_SCHEMA, json.dumps(fronts, sort_keys=True), ",\n".join(" " + x for x in lines)))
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
        return "its seam with the front is not this tree's", None
    return "", dict(row)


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


def _rewrite_runtime(directory: Path, repo: Path) -> list[str]:
    """check_tiers.repoint_runtime with force (`same_bytes`): the file names it could NOT rewrite."""
    import check_tiers
    return check_tiers.repoint_runtime(directory, repo, force=True)


def same_bytes(out_dir: Path, keys: Keys, names: list[str], repo: Path = REPO, rewrite=None) -> list[str]:
    """THE SAME BYTES WHETHER COMPILED OR FETCHED (lane w506, 2026-12-18), for a directory that SHIPS. A library this
    job compiled was shipped as the compiler wrote it, and the same stored library, fetched by a later job, was shipped
    after `fetch` rewrote its runtime directory with LIEF, which writes the whole file again in another layout: one
    stored artifact per key, two shipped forms (measured on the 0.9.1 builds of 52e3809cde and a0bed0ba0e: 17 libraries
    of unchanged keys shipped other bytes, so every content key over the shipped bytes moved with no source change;
    tools/ops/check_tiers.py, the note above `_REPOINT`). Here each library of `names` that this build wrote and that
    passed (present with its row's bytes, AFTER it was put into the stores as compiled: the stored bytes are never
    these) gets the rewrite a fetch gives it (`rewrite(directory, repo)`: the names it could not rewrite; default
    check_tiers.repoint_runtime with force), in a directory holding these files only, and its record names the placed
    bytes (a unit's row, the front's sha256: as `fetch` and `place_rows` write them; its code digest stays the build's).
    It is listed in FETCHED under its key, so nothing puts the placed bytes back into a store. A library that could not
    be rewritten stays as compiled and is said: a later build that fetches it ships other bytes, the content keys then
    differ and the parts that read it run again (never a wrong carry). Off Linux nothing is rewritten (a Mach-O library
    is placed as stored). Returns the file names whose bytes changed: the caller audits them again on the bytes that
    ship, writes the directory's key record again and its columns.json. Parallel: one LIEF process a library, side by
    side over the cores (repoint_runtime)."""
    out_dir = Path(out_dir)
    ok, _why = present_libraries(out_dir, keys, names, front_recorded=True)
    if not ok:
        return []
    work = Path(tempfile.mkdtemp(prefix=".unit-store-same-", dir=out_dir))
    try:
        lib = work / "_lib"
        lib.mkdir()
        before = {}
        for name in sorted(ok):
            fname = keys.fields[name]["file"]
            before[name] = bincache.sha256_file(out_dir / fname)
            _copy(out_dir / fname, lib / fname)   # (a copy: a rewrite that fails leaves the compiled file in place)
        failed = set((rewrite or _rewrite_runtime)(lib, repo) or ())
        rows, fronts = read_units(out_dir)
        front_name = front_file(keys.target, keys.mode)
        placed = read_fetched(out_dir)
        changed = []
        for name in sorted(ok):
            fname = keys.fields[name]["file"]
            if fname in failed:
                say("%s %s ships as compiled (its runtime directory could not be rewritten): a later build that fetches "
                    "it ships other bytes, and what read these runs again then" % (name, keys.key[name][:12]))
                continue
            sha = bincache.sha256_file(lib / fname)
            if sha == before[name]:
                continue
            os.replace(lib / fname, out_dir / fname)
            changed.append(fname)
            if name == "front":
                fronts[front_name] = dict(fronts.get(front_name) or {}, sha256=sha)
            else:
                for r in rows:
                    if r.get("front") == front_name and r.get("unit") == name:
                        r["sha256"] = sha
            placed[fname] = {"key": keys.key[name], "sha256": sha}
        if changed:
            write_units(out_dir, rows, fronts)
            write_fetched(out_dir, placed)
            say("%s %s: %d libraries compiled here placed as a fetch places them (the same bytes ship whether a library "
                "was compiled or fetched): %s" % (keys.target, keys.mode, len(changed), ",".join(sorted(changed))))
        return sorted(changed)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def write_columns(out_dir: Path, repo: Path, env: dict) -> int:
    """columns.json beside the libraries, written again from the files there (tools/ops/capi_wheel.py columns)."""
    return subprocess.run([sys.executable, "tools/ops/capi_wheel.py", "columns", str(out_dir)], cwd=repo,
                          env=env).returncode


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
            t0 = time.time()
            f = keys.fields[name]
            entry = work / name
            entry.mkdir()
            size = _copy(Path(out_dir) / f["file"], entry / f["file"])
            code = None
            if name == "front" and front_rec.get("code_sha256") \
                    and front_rec.get("sha256") == bincache.sha256_file(entry / f["file"]):
                code = front_rec["code_sha256"]
            (entry / RECORD).write_text(record_text(name, ok[name], code))
            said = []
            for store in stores:
                try:
                    said.append("%s %s" % (store.where, store.put(
                        keys.key[name], f, entry, dict(extra, built_here=True) if name in built_here else extra)))
                except OSError as exc:
                    said.append("%s skipped: %s" % (store.where, exc))
            return name, said, size, time.time() - t0

        with _pool(len(ok), workers) as pool:
            for name, said, size, secs in pool.map(one, sorted(ok)):
                out[name] = said
                say("put %s %s: %s (%.1f MB, %.1f s)" % (name, keys.key[name][:12], "; ".join(said), size / 1e6, secs))
                for s in said:
                    if " conflict: " in s:
                        print("UNIT STORE CONFLICT " + s.split(" conflict: ", 1)[1], flush=True)
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def put_summary(said: dict[str, list[str]]) -> str:
    words = [v.split(":")[0].split(" ")[1] if " " in v else v for vs in said.values() for v in vs]
    counts = {w: words.count(w) for w in sorted(set(words))}
    return ", ".join("%s %d" % kv for kv in counts.items()) or "nothing"


# ---------------------------------------------------------------- the directory's own steps

def finish_directory(out_dir: Path, target: str, mode: str, repo: Path, env: dict) -> int:
    """What tools/ops/capi_build.sh --split does after capi_split.py build (its lines from `sel_flags=` to `capi_wheel.py
    columns`), and the owned host math capi_split.py build writes beside every identical library, for a directory every
    library of which came from a store: libMojolearnMath (identical, the owned host math on), the selector library and
    program, the selector's OWNED HOST MATH audit and columns.json. Serial by nature (three small C compiles and two
    reads of the directory, seconds). Keep it in step with capi_build.sh (tools/tests/test_unit_store.py reads both)."""
    import host_math
    ext = "dylib" if sys.platform == "darwin" else "so"
    out_dir = Path(out_dir)
    if host_math.staged(target, mode) and env.get(host_math.OWNED_SWITCH, "1") != "0":
        try:
            receipt = host_math.build_helper(out_dir, env.get("CC") or None)
        except (OSError, subprocess.SubprocessError) as exc:
            say("REFUSING: libMojolearnMath did not build (tools/ops/host_math.py helper): %s" % exc)
            return 1
        (out_dir / "logs").mkdir(exist_ok=True)
        (out_dir / "logs" / ("libMojolearnMath.%s_%s.json" % (target, mode))).write_text(
            json.dumps(receipt, sort_keys=True) + "\n")
    cc = env.get("CC") or "cc"
    sel = ["-dynamiclib"] if ext == "dylib" else ["-shared", "-fPIC"]
    source = "adapters/select/mojolearn_select.c"
    steps = [[cc, "-O2", *sel, "-o", str(out_dir / ("libmojolearn_select." + ext)), source, "-ldl"],
             [cc, "-O2", "-DMOJOLEARN_SELECT_MAIN", "-o", str(out_dir / "mojolearn_select"), source, "-ldl"]]
    for cmd in steps:
        if subprocess.run(cmd, cwd=repo, env=env).returncode != 0:
            say("the selector beside the library did not build: %s" % " ".join(cmd))
            return 1
    with open(out_dir / "libmojolearn_select.hostmath.json", "w") as sink:
        rc = subprocess.run([sys.executable, "tools/ops/host_math.py", "audit",
                             str(out_dir / ("libmojolearn_select." + ext))], cwd=repo, env=env, stdout=sink).returncode
    if rc != 0:
        say("the selector imports the platform's math (tools/ops/host_math.py audit)")
        return 1
    if subprocess.run([sys.executable, "tools/ops/capi_wheel.py", "columns", str(out_dir)], cwd=repo, env=env).returncode:
        say("columns.json beside the library was not written (tools/ops/capi_wheel.py columns)")
        return 1
    return 0


def write_unit_keys(out_dir: Path, keys: Keys, repo: Path, env: dict) -> int:
    """<front stem>.unit-keys.json from the units actually present (module note ASSEMBLING): capi_split.py keys in the
    caller's environment, as capi_build.sh write_unit_keys runs it, written only when every unit of the column is
    present with its row's bytes; else no record (the checks then refuse the directory, as for a partial build)."""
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
        fronts[front_name] = {k: v for k, v in fronts[front_name].items() if k not in ("sha256", "code_sha256")}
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


def run_build(cmd: list[str], env: dict, plan: str, repo: Path = REPO) -> int:
    """The library build, its output passed through (the caller's log)."""
    say("building %s: %s" % (plan, " ".join(cmd)))
    return subprocess.run(cmd, cwd=repo, env=env).returncode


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


def assemble(target: str, mode: str, out_dir, *, repo: Path = REPO, env: dict | None = None, wanted=None,
             split_args: str = "", stores: list | None = None, keys: Keys | None = None, run=None, finish=None,
             record=None, repoint=None, prefix=(), put_all: bool = False, workers: int | None = None,
             generated: bool = False, audit_fetched: bool = False, audit=None, canonical=None,
             columns=None) -> int:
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
    by the same bytes. A refusal ends the assembly red (exit 6) and nothing more is put. In such a directory every
    library this job COMPILED is, after it was put as compiled, placed as a later job's fetch will place it
    (`same_bytes`; `canonical(directory, repo)` is the rewrite, `columns(out_dir, repo, env)` writes columns.json again;
    the tests give their own), audited again on those bytes and recorded with them: the same bytes ship whether a
    library was compiled here or fetched.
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
    run = run or (lambda cmd, e, plan: run_build(cmd, e, plan, repo))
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
    names = keys.names if wanted is None else [n for n in keys.names if n in set(wanted)]
    hits = fetch(stores, keys, names, out_dir, repo, repoint, workers)
    t_fetch = time.time() - began - t_keys
    if hits:
        place_rows(out_dir, keys, hits)
    misses = [n for n in names if n not in hits]
    whole = not hits and set(names) == set(keys.names)
    t0 = time.time()
    if misses:
        units = "" if whole else "--units " + ",".join(misses)
        args = " ".join(x for x in (units, split_args) if x)
        drop_libraries(out_dir, target, mode, misses)  # module note WHAT IS STORED: no old bytes taken for new ones
        rc = run(cmd + ["--no-generate"] + (["--split-args", args] if args else []), env,
                 "all" if whole else ",".join(misses))
        if rc != 0:
            # A RED BUILD KEEPS WHAT BUILT (module note WHAT IS STORED): the misses this build wrote and passed are
            # put, each valid by its own key; a failed or missing one is never put
            said = put(stores, keys, out_dir, misses, workers, extra={"built_here": misses}, front_recorded=True)
            say("%s %s: fetched %d, the build of %s failed (rc %d); put what built and passed: %s"
                % (target, mode, len(hits), "every library" if whole else ",".join(misses), rc, put_summary(said)))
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
    if not whole:
        # (capi_build.sh writes no key record for a build of chosen units, and none ran when every library was a hit)
        (record or write_unit_keys)(out_dir, keys, repo, env)
    t0 = time.time()
    said = put(stores, keys, out_dir, keys.names if put_all else misses, workers,
               extra={"built_here": misses})
    if audit_fetched and misses:
        # THE SAME BYTES WHETHER COMPILED OR FETCHED (same_bytes; lane w506), after the put (the stores hold the
        # libraries as compiled) and only for a directory that ships: what this job compiled is placed as a later
        # job's fetch will place it, audited again on those bytes, and the directory's records name them
        rewritten = same_bytes(out_dir, keys, misses, repo, canonical)
        if rewritten:
            arc = (audit or (lambda d, t, m, f, fl: run_audit(d, t, m, f, fl, repo, env, prefix)))(
                out_dir, target, mode, rewritten, keys.flags)
            if arc != 0:
                say("%s %s: REFUSING: %d libraries compiled here do not pass the build's audits on the bytes that would "
                    "ship (tools/ops/capi_split.py audit, printed above)" % (target, mode, len(rewritten)))
                return 6
            # (the key record is removed before it is written again: when it cannot be written the directory has none,
            # which only makes it not reusable, as before)
            (record or write_unit_keys)(out_dir, keys, repo, env)
            if (columns or write_columns)(out_dir, repo, env) != 0:
                say("%s %s: REFUSING: columns.json could not be written for the placed bytes (tools/ops/capi_wheel.py "
                    "columns)" % (target, mode))
                return 1
    say("%s %s: libraries %d: fetched %d (%.1f MB, %.0f s), built %d (%.0f s%s), put: %s (%.0f s); keys %.0f s; "
        "total %.0f s" % (target, mode, len(keys.names), len(hits), sum(h["bytes"] for h in hits.values()) / 1e6,
                          t_fetch, len(misses), t_build, ": " + ",".join(misses) if misses else "", put_summary(said),
                          time.time() - t0, t_keys, time.time() - began))
    return 0


# ---------------------------------------------------------------- the commands

# (Removed 2026-12-16: the `put` command, a green directory put into the stores as one step. Its one caller was
# tools/ops/capi_release_build_job.sh after its builds; every build step now puts what it compiled itself (`assemble`),
# and tools/ops/check_tiers.py lib calls `put` the function. No job and no document named the command any more.)

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("build", "keys"):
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
    if a.cmd == "build":
        return assemble(a.target, a.mode, a.out_dir, split_args=a.split_args, generated=a.no_generate,
                        audit_fetched=a.audit_fetched)
    keys = checkout_keys(a.target, a.mode)
    doc = {n: {"key": keys.key[n], "fields": keys.fields[n]} for n in keys.names}
    if a.json:
        Path(a.json).write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n")
    for n in keys.names:
        print(n, keys.key[n])
    return 0


if __name__ == "__main__":
    sys.exit(main())
