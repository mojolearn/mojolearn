# SPDX-License-Identifier: Apache-2.0
"""ONE FUNCTION OVER INDEPENDENT ITEMS IN FORKED PROCESSES (`fork_map`; lane of 2026-12-16, out of
tools/ops/native_testsuite_cache.py by audit w984a). A module of its own because a pool sends the worker's function by
the name of its module: when a caller had loaded native_testsuite_cache.py a second time under its own name (a tool test
does), the name led to the other copy and the pool refused it (`_fork_part: it's not the same object`), on every start
method. Nothing loads this file but by its name."""
from __future__ import annotations

import check_sources  # tools/ops (on the path of whoever imports this)

#: items per worker below which `fork_map` does not fork: a pool costs more than a few checks
FORK_MIN_PER_WORKER = 8
#: (function, items) of the running fork_map, read by its forked workers (set only while the pool runs)
_FORK_WORK = None


def _fork_part(bounds):
    fn, items = _FORK_WORK
    lo, hi = bounds
    return [fn(items[i]) for i in range(lo, hi)]


def fork_map(fn, items, workers=None):
    """[fn(item) for item in items], in order, split over WORKERS forked processes (default: the allocation's cores,
    check_sources.planner_workers, at most one per FORK_MIN_PER_WORKER items). A forked worker starts with this
    process's memory, so FN and ITEMS are never sent (FN may be a closure; the parsed import graphs, the hashes and every
    memo of the caller are there already); only the answers come back, merged in the items' order, so the result is the
    serial one whatever the worker count. An exception in a worker is raised here as it was raised there (its type and
    words). The fork method is asked for by name, whatever the platform's default is (spawn on macOS, forkserver on
    Linux: neither could carry a closure). Serial for one worker, or where the platform cannot fork."""
    global _FORK_WORK
    import multiprocessing
    items = list(items)
    if workers is None:
        workers = min(check_sources.planner_workers(), len(items) // FORK_MIN_PER_WORKER)
    workers = max(1, min(int(workers), len(items)))
    if workers <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        return [fn(item) for item in items]
    from concurrent.futures import ProcessPoolExecutor
    size = -(-len(items) // (4 * workers))   # four parts a worker: a slow part does not hold the others
    bounds = [(lo, min(lo + size, len(items))) for lo in range(0, len(items), size)]
    _FORK_WORK = (fn, items)
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            return [answer for part in pool.map(_fork_part, bounds) for answer in part]
    finally:
        _FORK_WORK = None
