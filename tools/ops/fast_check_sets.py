#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE FAST CHECK SETS: the packed programs of THE FAST CHECKS of one commit and one fast GPU target, kept on the CPU box
by key so that they are compiled ONCE per commit (lane w503, 2026-12-18; tools/ops/fast_checks_build.sh).

WHY. At 0.9.1 the CPU `release` tier was green at a commit whose fast check program gbdt_ordered_ctr_host_check did not
compile for sm_80 or gfx942 (`len(String)` in a function only a fast build compiles). The programs were first compiled
one step later, by the release's Linux build (tools/ops/capi_release_build_job.sh CAPI_FAST_CHECKS), after the freeze.
Now the CPU check tiers that run BEFORE a freeze compile them (tools/ops/cpu_box_checks_job.sh THE FAST CHECKS'
PROGRAMS: `release` always, `affected` and `main` when the change reaches one), and the release's build takes the set
the release tier packed for the same commit instead of compiling it again.

    fast_check_sets.py key --sha SHA --target T --list FILE --flags "..." [--repo .]
        prints the set's key; exit 2, with the reason on stderr, when no key can be made (no compiler in the checkout, or
        a fault named in the build's environment or flags: such a build never reads or fills the store)
    fast_check_sets.py get --store DIR --key K --sha SHA --dest FILE
        exit 0 with the set at FILE when the store holds K and its bytes are the sha256 stored with it; exit 1 (a miss,
        the reason on stdout) otherwise. A damaged entry is removed (it could never be taken)
    fast_check_sets.py put --store DIR --key K --sha SHA --src FILE [--job TAG] [--fields FILE]
        keeps FILE under K (a temporary name, then one rename: a reader never meets half a set); an entry already there
        is kept

THE KEY is sha256 over the canonical JSON of: the commit (every source, generated input, fixture and build step the
programs compile from is in it, and the packed set records it: the gates refuse a set of another commit), the target,
the mode (fast), the program form (the unit front), the cover's names in order, the compile flags exactly as the build
passes them (tools/ops/native_testsuite.sh flags gpu with NC_MODE=fast and the target), the compiler as the program
cache keys it (tools/ops/native_testsuite_cache.py toolchain_fields: its bytes, version, installed packages, the
precompiled standard library, the OS, glibc, linker and C compiler) and the compiler's MOJO_ / MODULAR_ environment
(ts_build_env). The commit is in this key on purpose: a set is reused between the CPU release tier and the Linux build of
the SAME frozen commit. Across commits each program is still reused by its own content key, the program cache's
(NC_TS_CACHE; native_testsuite_cache.py), which this store does not replace.

THE STORE: <store>/<key[:2]>/<key>/{set.tar.gz, meta.json} on the box (default $CPU_CHECKS_HOME/fast-check-sets, set by
the two jobs). meta.json holds the sha256 of set.tar.gz, the commit, the key's fields and the job that put it. Nothing is
pruned (AGENTS.md "Keep caches"); a set is tens of megabytes.

Serial by nature: one key, one copy (seconds); the programs it stands for were compiled across every core by
tools/ops/native_testsuite.sh build.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import bincache  # noqa: E402  (tools/ on the path above)

SCHEMA = "mojolearn.fast-check-set.v1"
SET_NAME = "set.tar.gz"
META_NAME = "meta.json"
#: the program form the fast checks are compiled in (tools/ops/fast_checks_build.sh: NC_TS_FORM=front)
FORM = "front"


def fast_targets() -> tuple[str, ...]:
    """The fast GPU targets a release ships (tools/ops/check_tiers.py FAST_TARGETS; read there, never listed twice)."""
    import check_tiers
    return tuple(check_tiers.FAST_TARGETS)


def read_list(path: Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def key_fields(repo: Path, sha: str, target: str, names: list[str], flags: list[str], environ=None) -> dict:
    """The fields of a set's key (module note THE KEY). Raises ValueError with the reason when no key may be made."""
    import native_testsuite_cache as ntc
    environ = os.environ if environ is None else environ
    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"the commit is a 40-hex sha, not {sha!r}")
    if target not in fast_targets():
        raise ValueError(f"the target is one of {', '.join(fast_targets())}, not {target!r}")
    if not names:
        raise ValueError("the cover names no check: there is no set to key")
    if not flags:
        raise ValueError("no compile flags: a key over no flags would match a build with other flags")
    if bincache.is_sabotage({"build_env": bincache.build_env(environ), "args": flags}):
        raise ValueError("a fault is named in the build's environment or flags: a fault build keeps no set")
    toolchain = ntc.toolchain_fields(Path(repo), flags)
    if toolchain is None:
        raise ValueError("the checkout has no compiler (tools/ops/check_sources.py toolchain_facts)")
    return {"schema": SCHEMA, "sha": sha, "target": target, "mode": "fast", "form": FORM, "names": list(names),
            "args": list(flags), "toolchain": toolchain, "build_env": ntc.ts_build_env(environ),
            "machine": platform.machine().lower()}


def entry(store: Path, key: str) -> Path:
    return Path(store) / key[:2] / key


def get(store: Path, key: str, sha: str, dest: Path) -> tuple[bool, str]:
    """(taken, why): the set of KEY copied to DEST when the store holds it whole, of the commit SHA."""
    where = entry(store, key)
    try:
        meta = json.loads((where / META_NAME).read_text())
    except (OSError, ValueError):
        return False, f"no set of key {key[:12]} in {store}"
    have = where / SET_NAME
    problem = ""
    if meta.get("key") != key or meta.get("sha") != sha:
        problem = f"its record names key {str(meta.get('key'))[:12]} and commit {str(meta.get('sha'))[:12]}"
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
    os.replace(tmp, dest)
    return True, f"put by {meta.get('job') or 'an earlier job'} at {meta.get('at', '?')}, sha256 {meta['sha256'][:12]}"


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
        fields = key_fields(Path(a.repo).resolve(), a.sha, a.target, read_list(Path(a.list)), a.flags.split())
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
    s.add_argument("--sha", required=True)
    s.add_argument("--target", required=True)
    s.add_argument("--list", required=True, help="the cover (tools/ops/check_tiers.py fast: fast-run.txt)")
    s.add_argument("--flags", required=True, help="tools/ops/native_testsuite.sh flags gpu, NC_MODE=fast")
    s.add_argument("--fields", default="", help="also write the key's fields to this file")
    s = sub.add_parser("get")
    s.add_argument("--store", required=True)
    s.add_argument("--key", required=True)
    s.add_argument("--sha", required=True)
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
