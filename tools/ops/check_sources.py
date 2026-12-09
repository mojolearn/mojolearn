#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The source closure and toolchain facts of a native-check program's cache key (tools/ops/native_testsuite_cache.py).

Moved on 2026-12-08 from tools/development_build.py, which was deleted with the old binding build (926415f6e6;
recoverable at 926415f6e6^): its import graph (SourceGraph: parse_all, nodes, hash_files, hashes) and its toolchain
facts, the only parts the check-program cache read. What they produce for a check file is unchanged: the same import
parser and resolver (tools/bincache.py parse_imports / resolve), the same per-file sha256, the same toolchain fields.
The old graph also resolved imports under bindings/; that directory no longer exists, so one directory is the
one import root (a check never resolved anything there: checks/ imports nothing from bindings/, lane SPLIT 2026-12-05):
the caller passes it, the checkout's src/ since the move under src/ (2026-12-09).

Parallel: the import frontier is parsed in chunks across worker processes and files are hashed across threads, the
worker count taken from the allocation's cores (planner_workers).
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parent.parent)
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import bincache  # noqa: E402  (tools/ on the path above)

# Files per parse task of SourceGraph.parse_all; a smaller frontier is parsed in the controller.
PARSE_CHUNK = 32
# The version line of `mojo --version` on stdout; stderr noise (a tcmalloc mbind warning carrying a PID once became the
# version field and changed every key) never enters a key.
VERSION_LINE = re.compile(r"^\s*(mojo|pixi)\s+\S", re.I)


def planner_workers() -> int:
    """Planner workers: the allocation's cores (affinity lowered to the cgroup quota on Linux), never the host's visible
    CPU count."""
    if sys.platform == "linux":
        from build_sizing import cgroup_cpu_limit
        cores = len(os.sched_getaffinity(0))
        quota = cgroup_cpu_limit()
        return max(1, int(min(cores, quota) if quota is not None else cores))
    return max(1, os.cpu_count() or 1)


def parallel_map(function, items, workers):
    """[function(item) for item in items] across WORKERS threads, in order (sha256 and file reads release the GIL)."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(function, items))


def parse_node(repo, path, dir_names, also=()):
    """(project imports of PATH as resolved paths, unresolved imports)."""
    dependencies, unresolved = set(), []
    for module, names in bincache.parse_imports(path.read_text(errors="replace")):
        got = bincache.resolve(module, names, path, [repo, *also], dir_names)
        if got is None:
            unresolved.append({"file": str(path.relative_to(repo) if path.is_relative_to(repo) else path), "import": module})
        else:
            dependencies.update(p.resolve() for p in got)
    return dependencies, unresolved


def parse_nodes(repo, paths, also=()):
    """parse_node over one chunk in a worker process (its own listing cache)."""
    dir_names = {}
    return [(path, parse_node(repo, path, dir_names, also)) for path in paths]


class SourceGraph:
    """File-level import graph of the files reachable from some roots: each file parsed once and hashed once.

    `nodes` maps a resolved path to (its resolved project imports, its unresolved imports); `hashes` maps a resolved
    path to its sha256 (bincache.sha256_file), filled by hash_files."""

    def __init__(self, repo, workers=None, also=()):
        self.repo = Path(repo).resolve()
        # further import roots after `repo` (a later -I: the repository root, for bench/, beside the import root src/)
        self.also = tuple(Path(p).resolve() for p in also)
        self.workers = workers or planner_workers()
        self.nodes = {}
        self.hashes = {}
        # Directory entry names read by bincache.exact_source_file, listed once per graph.
        self.dir_names = {}
        self.lock = threading.Lock()

    def hash_files(self, paths):
        """Fill the per-file digest cache for PATHS across the planner threads."""
        missing = sorted({p for p in paths if p not in self.hashes})
        for path, value in zip(missing, parallel_map(bincache.sha256_file, missing, self.workers)):
            self.hashes[path] = value

    def parse_all(self, roots):
        """Parse every file reachable from ROOTS once, one import frontier at a time, in chunks across worker processes
        (the parse and the import probes are pure Python: threads measured 2.6x slower than one thread, 2026-11-24). A
        frontier too small to pay for a chunk is parsed here."""
        seen, frontier = set(), {Path(p).resolve() for p in roots}
        pool = None
        try:
            while frontier:
                frontier = sorted(p for p in frontier - seen
                                  if p.is_file() and any(p.is_relative_to(r) for r in (self.repo,) + self.also)
                                  and p not in self.nodes)
                seen.update(frontier)
                if self.workers > 1 and len(frontier) >= 2 * PARSE_CHUNK:
                    if pool is None:
                        pool = ProcessPoolExecutor(max_workers=self.workers)
                    size = max(PARSE_CHUNK, math.ceil(len(frontier) / (4 * self.workers)))
                    chunks = [frontier[i:i + size] for i in range(0, len(frontier), size)]
                    parsed = [row for rows in pool.map(parse_nodes, [self.repo] * len(chunks), chunks, [self.also] * len(chunks))
                              for row in rows]
                else:
                    parsed = [(path, parse_node(self.repo, path, self.dir_names, self.also)) for path in frontier]
                following = set()
                for path, (dependencies, unresolved) in parsed:
                    with self.lock:
                        self.nodes.setdefault(path, (dependencies, unresolved))
                    following |= dependencies
                frontier = following
        finally:
            if pool is not None:
                pool.shutdown()


def version_banner(argv):
    """The tool's version line from stdout; stderr noise never enters a key."""
    try:
        run = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = run.stdout.decode(errors="replace").splitlines()
    return next((line.strip() for line in lines if VERSION_LINE.match(line)), None)


def toolchain_facts(repo):
    """What the checkout's Mojo toolchain contributes to a program's bytes: `available` (a compiler is installed),
    the compiler's sha256 and version line, the locked and installed toolchain, the precompiled standard-library
    packages' sha256, the OS fields and the Mac's own compilers. No path."""
    repo = Path(repo)
    compiler = repo / ".pixi/envs/default/bin/mojo"
    available = compiler.is_file()
    package_dir = repo / ".pixi/envs/default/lib/mojo"
    listed = [p for p in sorted(package_dir.iterdir())
              if p.is_file() and p.suffix in (".mojoc", ".mojopkg")] if package_dir.is_dir() else []
    packages = {p.name: value for p, value in
                zip(listed, parallel_map(bincache.sha256_file, listed, planner_workers()))}
    return {"available": available,
            "compiler_sha256": bincache.sha256_file(compiler) if available else None,
            "version": version_banner([str(compiler), "--version"]) if available else None,
            "locked": bincache.toolchain(repo), "installed": bincache.installed_toolchain(repo),
            "precompiled_packages": packages, "os": bincache.os_fields(), "apple": bincache.darwin_toolchain()}
