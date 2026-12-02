#!/usr/bin/env python3
"""Serial vs parallel lane map: the same answer (lane tooling-tests-f, 2026-12-02).

tools/lane_select.py `_lane_map_parallel` splits the per-lane derivation of `lane_sources` across the cores. This
probe derives the map for a SUBSET of the registered lanes twice in one process, once with one worker and once with
WORKERS, every memo dropped between the runs and the disk map off, and compares everything
`tools/release_families.py check --loads` reads from it: lane_loads, lane_shared_loads, and the map's own globals
(sources, why, seed calls, precision paths, device calls, CPU-route-only files, operations) plus the `_read` cache
key set. Read-only over the tree; imports nothing of the package.

    python3 tools/ops/lane_map_parallel_equal.py [--lanes N] [--workers W]

Exit 0 and `LANE-MAP-PARALLEL equal` when every compared value is identical; 1 with the first differences otherwise.
"""
import argparse
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ["MOJOLEARN_LANE_SELECT_CACHE"] = "off"

import lane_select as LS  # noqa: E402
import release_families as RF  # noqa: E402


def _subset(n):
    ib = LS.identity_break()
    names = list(ib.LANES)
    # spread over the registry, so the subset spans families (and their different walks)
    step = max(1, len(names) // n)
    return names[::step][:n]


def _run(lanes, workers):
    LS.reset_caches()
    LS._LS_MEMO = None          # the in-process memo would hand the first run's map back: derive again
    ib = LS.identity_break()
    ib.LANES = {k: ib.LANES[k] for k in lanes} if set(lanes) <= set(ib.LANES) else ib.LANES
    os.environ[LS.LANE_MAP_WORKERS_ENV] = str(workers)
    t = time.time()
    fam = RF.load()
    loads = RF.lane_loads(set(lanes))
    shared = RF.lane_shared_loads(fam, set(lanes))
    sources, why = LS.lane_sources()
    calls = LS._lane_map_parallel.calls
    out = dict(lane_loads=loads, lane_shared_loads=shared, sources=sources, why=why,
               seed_calls=LS._LANE_SEED_CALLS, precision=LS._LANE_PRECISION_PATHS,
               device_calls=LS._LANE_DEVICE_CALLS, cpu_route_only=LS._LANE_CPU_ROUTE_ONLY,
               operations={k: sorted(getattr(v, "names", ()) or ()) for k, v in LS.LANE_OPERATIONS.items()},
               reads=sorted(LS._read.cache))
    return out, time.time() - t, calls


def _counted(fn):
    """`_lane_map_parallel` that also records, per call, the workers it used (the probe proves the parallel run
    forked; a remembered map would derive nothing)."""
    def wrapped(job, lanes):
        lanes = list(lanes)
        wrapped.calls.append(min(LS.lane_map_workers(), len(lanes)))
        return fn(job, lanes)
    wrapped.calls = []
    return wrapped


def _canon(value, ordered=True):
    """A deterministic form for comparison: sets sorted. ORDERED keeps dict and list order; unordered also sorts
    them (a list built by iterating a set, `binding_use` keyed in set order, follows the set's insertion history,
    which no consumer reads: lane_called_bindings and release_families take them as sets)."""
    if isinstance(value, dict):
        items = [(k, _canon(v, ordered)) for k, v in value.items()]
        return items if ordered else sorted(items, key=repr)
    if isinstance(value, (set, frozenset)):
        return sorted((_canon(v, ordered) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        items = [_canon(v, ordered) for v in value]
        return items if ordered else sorted(items, key=repr)
    if hasattr(value, "names") and hasattr(value, "stems"):
        return sorted(value.names)
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lanes", type=int, default=12)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--dump", default="", help="write both maps to this pickle")
    a = ap.parse_args(argv)
    full = LS.identity_break().LANES.copy()
    lanes = _subset(a.lanes)
    LS._lane_map_parallel = _counted(LS._lane_map_parallel)
    serial, ts, _ = _run(lanes, 1)
    LS.identity_break().LANES = full
    LS._lane_map_parallel.calls.clear()
    parallel, tp, calls = _run(lanes, max(2, a.workers))
    if [n for n in calls if n > 1] != calls or len(calls) != 2:
        print("LANE-MAP-PARALLEL REFUSED: the parallel run did not derive both passes across workers: %s" % calls)
        return 1
    bad, order_only = [], []
    for key in serial:
        s, p = _canon(serial[key], False), _canon(parallel[key], False)
        if s != p:
            bad.append(key)
            for lane in serial[key] if isinstance(serial[key], dict) else ():
                if _canon(serial[key].get(lane), False) != _canon(parallel[key].get(lane), False):
                    print("LANE-MAP-DIFF %s %s" % (key, lane))
                    break
        elif _canon(serial[key]) != _canon(parallel[key]):
            order_only.append(key)
        print("LANE-MAP %-18s %s" % (key, "DIFFERENT" if key in bad else
                                     "same (order of set-built lists differs)" if key in order_only else "same"))
    if a.dump:
        with open(a.dump, "wb") as fh:
            pickle.dump(dict(serial=serial, parallel=parallel), fh)
    print("LANE-MAP-PARALLEL %s: %d lane(s) [%s], serial %.1f s, parallel (%d workers) %.1f s%s" % (
        "equal" if not bad else "DIFFERENT", len(lanes), ",".join(lanes), ts, max(2, a.workers), tp,
        "" if not bad else "; differ: " + ", ".join(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
