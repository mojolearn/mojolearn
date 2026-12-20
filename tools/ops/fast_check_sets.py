#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE FAST CHECK SETS: the packed programs of THE FAST CHECKS of one fast GPU target, kept on the CPU box by the
CONTENT of what they compile from, so that a program set is compiled ONCE per content, whatever commit asks for it
(lane w503, 2026-12-18; audit w503a: keyed by content, not by commit; tools/ops/fast_checks_build.sh).

WHY. At 0.9.1 the CPU `release` tier was green at a commit whose fast check program gbdt_ordered_ctr_host_check did not
compile for sm_80 or gfx942 (`len(String)` in a function only a fast build compiles). The programs were first compiled
one step later, by the release's Linux build (tools/ops/capi_release_build_job.sh CAPI_FAST_CHECKS), after the freeze.
Now the CPU check tiers that run BEFORE a freeze compile them (tools/ops/cpu_box_checks_job.sh THE FAST CHECKS'
PROGRAMS: `release` always, `affected` and `main` when the change reaches one), and the release's build takes the set
a tier packed instead of compiling it again. 0.9.1 froze five times in one day, three of them over tooling or text
only: a set keyed by the commit would have been compiled again at every one of them (audit w503a); keyed by content
it is taken at each.

    fast_check_sets.py key --target T --list FILE --flags "..." [--repo .] [--fields FILE]
        prints the set's key; exit 2, with the reason on stderr, when no key can be made (no compiler in the checkout, a
        fault named in the build's environment or flags, a name of the cover that is no check: such a build never reads
        or fills the store, its programs compile)
    fast_check_sets.py get --store DIR --key K --sha SHA --dest FILE
        exit 0 with the set at FILE when the store holds K whole (its bytes are the sha256 stored with it); the set's
        `commit` member is SHA (restamped when the set was packed at another commit of the same content: what the gates
        and tools/ops/fast_pass.sh compare is the commit the programs are taken FOR). Exit 1 (a miss, the reason on
        stdout) otherwise. A damaged entry is removed (it could never be taken)
    fast_check_sets.py put --store DIR --key K --sha SHA --src FILE [--job TAG] [--fields FILE]
        keeps FILE under K (a temporary name, then one rename: a reader never meets half a set); an entry already there
        is kept (the first set of a key stands)

THE KEY is sha256 over the canonical JSON of what decides the programs' bytes, and no commit:
  - `checks`: for each check of the cover, in order, the key of its program's inputs on the device column
    (tools/ops/native_testsuite_cache.py check_fields, column gpu: its own source closure in the CHECKOUT, a superset of
    what the unit front compiles, generated files by their inputs; the member copy the group planner compiles for it;
    the run-time data its literals name; the flags; the toolchain; the compiler's MOJO_/MODULAR_ environment; the build
    machine; NC_TS_FORM=front). The library and units fields are a fixed placeholder: a fast program is compiled with
    NC_TS_LIB_LATER=1 and links no library (it opens the built units at run time, beside whatever library the GPU job
    places: that library is keyed by the GPU job's verdict keys, verdict_table.py device_library_keys, never here)
  - `build_inputs`: the sha256 of every file of tools/ops/check_tiers.py FAST_BUILD_INPUTS (the library's build steps
    and flags, the toolchain pin, the check tree's staging, the group planner's driver and member copies, the generated
    sources, this build's own script): the machinery that turns the sources into programs. The verdict keys hold no
    machinery (a red row reruns), but a SET is reused bytes, so any change of how programs are made compiles them again
  - the target, the mode (fast), the program form (the unit front), the cover's names in order, the compile flags
    exactly as the build passes them (tools/ops/native_testsuite.sh flags gpu with NC_MODE=fast and the target)
Two commits with equal keys compile the same programs: the program cache (NC_TS_CACHE, native_testsuite_cache THE KEY:
"the commit is not in the key: two commits with the same inputs build the same program") and the unit store
(tools/ops/unit_store.py THE KEY) rely on the same fact, and a key that ever stored other bytes is refused there
(UNIT STORE CONFLICT, BINCACHE CONFLICT). The packed `commit` member is therefore stamped at `get` with the commit the
set is taken for; the programs inside are unchanged bytes (sha256 checked before the stamp).

THE STORE: <store>/<key[:2]>/<key>/{set.tar.gz, meta.json} on the box (default $CPU_CHECKS_HOME/fast-check-sets, set by
the two jobs). meta.json holds the sha256 of set.tar.gz, the commit it was packed at, the key's fields and the job that
put it. Nothing is pruned (AGENTS.md "Keep caches"); a set is tens of megabytes.

PARALLEL PLAN: the per-check keys are split over the allocation's cores (native_testsuite_cache.fork_map inside
check_fields). The store's get and put are serial by nature: one key, one copy (seconds); the programs a set stands for
were compiled across every core by tools/ops/native_testsuite.sh build.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import bincache  # noqa: E402  (tools/ on the path above)

SCHEMA = "mojolearn.fast-check-set.v2"   # v2 (audit w503a): keyed by content, not by commit
SET_NAME = "set.tar.gz"
META_NAME = "meta.json"
#: the program form the fast checks are compiled in (tools/ops/fast_checks_build.sh: NC_TS_FORM=front)
FORM = "front"
#: the library and units fields of every check's key: a fast program links no library (module note THE KEY)
NO_LIBRARY = "not-linked: NC_TS_LIB_LATER"
#: the member of a packed set that names the commit its programs are taken for (fast_checks_build.sh writes it)
COMMIT_MEMBER = "commit"


def fast_targets() -> tuple[str, ...]:
    """The fast GPU targets the fast checks run for, each rented vendor's one (tools/ops/check_tiers.py FAST_TARGETS;
    read there, never listed twice)."""
    import check_tiers
    return tuple(check_tiers.FAST_TARGETS)


def build_inputs(repo: Path) -> dict[str, str]:
    """{path: sha256 or "absent"} of tools/ops/check_tiers.py FAST_BUILD_INPUTS in REPO (module note THE KEY)."""
    import check_tiers
    out = {}
    for rel in check_tiers.FAST_BUILD_INPUTS:
        p = Path(repo) / rel
        out[rel] = bincache.sha256_file(p) if p.is_file() else "absent"
    return out


def read_list(path: Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def key_fields(repo: Path, target: str, names: list[str], flags: list[str], environ=None) -> dict:
    """The fields of a set's key (module note THE KEY). Raises ValueError with the reason when no key may be made."""
    import native_testsuite_cache as ntc
    environ = dict(os.environ if environ is None else environ)
    if target not in fast_targets():
        raise ValueError(f"the target is one of {', '.join(fast_targets())}, not {target!r}")
    if not names:
        raise ValueError("the cover names no check: there is no set to key")
    if not flags:
        raise ValueError("no compile flags: a key over no flags would match a build with other flags")
    if bincache.is_sabotage({"build_env": bincache.build_env(environ), "args": flags}):
        raise ValueError("a fault is named in the build's environment or flags: a fault build keeps no set")
    if ntc.toolchain_fields(Path(repo), flags) is None:
        raise ValueError("the checkout has no compiler (tools/ops/check_sources.py toolchain_facts)")
    # the form the build compiles in (fast_checks_build.sh: NC_TS_FORM=front), whatever the caller's environment says
    environ["NC_TS_FORM"] = FORM
    rows = dict(ntc.check_fields(Path(repo), "gpu", list(names), list(flags), environ=environ, library=NO_LIBRARY,
                                 units=NO_LIBRARY))
    unkeyed = [n for n in names if n not in rows]
    if unkeyed:
        raise ValueError(f"no program key for {', '.join(unkeyed[:5])} (not a check of the tree, or not keyable): "
                         "the programs compile")
    return {"schema": SCHEMA, "target": target, "mode": "fast", "form": FORM, "names": list(names),
            "args": list(flags), "checks": {n: ntc.key_of(rows[n]) for n in names},
            "build_inputs": build_inputs(Path(repo)), "machine": platform.machine().lower()}


def entry(store: Path, key: str) -> Path:
    return Path(store) / key[:2] / key


def restamp(src: Path, dst: Path, sha: str) -> None:
    """DST: the set SRC with its `commit` member replaced by SHA; every other member as it is (same bytes, modes,
    links). Raises ValueError when SRC has no `commit` member."""
    found = False
    with tarfile.open(src, "r:gz") as tin, tarfile.open(dst, "w:gz") as tout:
        for m in tin.getmembers():
            if m.name.lstrip("./") == COMMIT_MEMBER and m.isreg():
                data = (sha + "\n").encode()
                info = tarfile.TarInfo(m.name)
                info.size, info.mode, info.mtime = len(data), m.mode, m.mtime
                tout.addfile(info, io.BytesIO(data))
                found = True
            else:
                tout.addfile(m, tin.extractfile(m) if m.isreg() else None)
    if not found:
        raise ValueError(f"{src} has no `{COMMIT_MEMBER}` member")


def get(store: Path, key: str, sha: str, dest: Path) -> tuple[bool, str]:
    """(taken, why): the set of KEY at DEST, whole, its `commit` member SHA (module note: get)."""
    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        return False, f"the commit to take the set for is a 40-hex sha, not {sha!r}"
    where = entry(store, key)
    try:
        meta = json.loads((where / META_NAME).read_text())
    except (OSError, ValueError):
        return False, f"no set of key {key[:12]} in {store}"
    have = where / SET_NAME
    problem = ""
    if meta.get("key") != key:
        problem = f"its record names key {str(meta.get('key'))[:12]}"
    elif not have.is_file() or bincache.sha256_file(have) != meta.get("sha256"):
        problem = "its bytes are not the sha256 stored with it"
    if problem:
        shutil.rmtree(where, ignore_errors=True)
        return False, f"the stored set of key {key[:12]} was removed: {problem}"
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    shutil.copyfile(have, tmp)
    if bincache.sha256_file(tmp) != meta["sha256"]:
        tmp.unlink(missing_ok=True)
        return False, f"the copy of key {key[:12]} did not keep its bytes"
    packed_at = str(meta.get("sha") or "")
    stamp = ""
    if packed_at != sha:
        stamped = dest.with_name(dest.name + ".stamp")
        try:
            restamp(tmp, stamped, sha)
        except (OSError, ValueError, tarfile.TarError) as exc:
            stamped.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            return False, f"the set of key {key[:12]} could not be stamped for {sha[:12]} ({exc})"
        tmp.unlink(missing_ok=True)
        tmp = stamped
        stamp = f"; packed at {packed_at[:12]}, the same program inputs, stamped for {sha[:12]}"
    os.replace(tmp, dest)
    return True, (f"put by {meta.get('job') or 'an earlier job'} at {meta.get('at', '?')}, sha256 "
                  f"{meta['sha256'][:12]}{stamp}")


def put(store: Path, key: str, sha: str, src: Path, job: str = "", fields: dict | None = None) -> tuple[bool, str]:
    """(stored, why): SRC kept under KEY; an entry already there is kept (the first set of a key stands)."""
    where = entry(store, key)
    if (where / META_NAME).is_file():
        return False, f"key {key[:12]} is stored already: kept"
    where.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".put-", dir=where.parent))
    try:
        shutil.copyfile(src, tmp / SET_NAME)
        digest = bincache.sha256_file(tmp / SET_NAME)
        if digest != bincache.sha256_file(src):
            return False, f"the copy of {src} did not keep its bytes: not stored"
        meta = {"key": key, "sha": sha, "sha256": digest, "job": job,
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "fields": fields or {}}
        (tmp / META_NAME).write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")
        try:
            os.rename(tmp, where)
        except OSError:
            return False, f"key {key[:12]} was stored by another job meanwhile: kept"
        tmp = None
        return True, f"stored as key {key[:12]} ({digest[:12]})"
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def cmd_key(a) -> int:
    try:
        fields = key_fields(Path(a.repo).resolve(), a.target, read_list(Path(a.list)), a.flags.split())
    except (OSError, ValueError) as exc:
        print(f"fast_check_sets key: no key: {exc}", file=sys.stderr)
        return 2
    if a.fields:
        Path(a.fields).write_text(json.dumps(fields, sort_keys=True, indent=1) + "\n")
    print(bincache.key_of(fields))
    return 0


def cmd_get(a) -> int:
    taken, why = get(Path(a.store), a.key, a.sha, Path(a.dest))
    print(f"fast_check_sets get: {'taken' if taken else 'miss'}: {why}")
    return 0 if taken else 1


def cmd_put(a) -> int:
    fields = {}
    if a.fields:
        try:
            fields = json.loads(Path(a.fields).read_text())
        except (OSError, ValueError):
            fields = {}
    stored, why = put(Path(a.store), a.key, a.sha, Path(a.src), a.job, fields)
    print(f"fast_check_sets put: {why}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("key")
    s.add_argument("--target", required=True)
    s.add_argument("--list", required=True, help="the cover (tools/ops/check_tiers.py fast: fast-run.txt)")
    s.add_argument("--flags", required=True, help="tools/ops/native_testsuite.sh flags gpu, NC_MODE=fast")
    s.add_argument("--fields", default="", help="also write the key's fields to this file")
    s = sub.add_parser("get")
    s.add_argument("--store", required=True)
    s.add_argument("--key", required=True)
    s.add_argument("--sha", required=True, help="the commit the set is taken for (its `commit` member)")
    s.add_argument("--dest", required=True)
    s = sub.add_parser("put")
    s.add_argument("--store", required=True)
    s.add_argument("--key", required=True)
    s.add_argument("--sha", required=True)
    s.add_argument("--src", required=True)
    s.add_argument("--job", default="")
    s.add_argument("--fields", default="")
    a = p.parse_args(argv)
    return {"key": cmd_key, "get": cmd_get, "put": cmd_put}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
