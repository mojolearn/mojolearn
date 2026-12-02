#!/usr/bin/env python3
"""Lane-level fault-arm coverage: every identity lane has an arm on every side it records (lane arms-e, 2026-12-02).

The inventory-091 check (Q2), written down: a lane is covered on a side when a row of
`tools/identity_lanes/coverage_sabotage.tsv` names it with side `cpu`, `gpu` or `cpu+gpu` covering that side. The
lanes and their sides come from a TSV (lane, family, cpu_side, gpu_side, ...: the inventory's `lanes_four.tsv`
layout, `yes` where the lane records that side). Static only: it reads two text files, imports nothing of the
package and runs nothing; whether an arm really moves its lanes is the release verification's sabotage run.

Serial by nature: one pass over two small text files (well under a second); there are no independent units worth a
worker.

    python3 tools/ops/lane_arm_coverage.py --lanes ~/mojolearn-evidence/briefs-20261202/inventory-091/lanes_four.tsv \
        [--only 'generic-|check-generic-'] [--registered]

--registered (lane verify-ships, 2026-12-02) checks only the TSV's lanes the harness still registers
(tools/lane_select.py all_lanes: the harness IMPORTED, its LANES registry, never a grep): a lane deleted from the
harness since the TSV was written is printed `GONE <lane>` and not counted (the 27 lanes that could carry no arm were
deleted, Andrew 2026-12-02 "Delete them"). Without it every TSV row is checked, as before.

Prints one line per lane missing a side (`MISSING <lane> <side>`) and a summary line; exit 1 when any is missing.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ROOT / "tools" / "identity_lanes" / "coverage_sabotage.tsv"


def arm_sides(path):
    """{lane: set of sides an arm names it on}."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 5:
            continue
        sides = {"cpu", "gpu"} if cols[3] == "cpu+gpu" else {cols[3]}
        for lane in cols[4].split(","):
            lane = lane.strip()
            if lane:
                out.setdefault(lane, set()).update(sides)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lanes", required=True, help="TSV: lane, family, cpu_side, gpu_side (header row first)")
    ap.add_argument("--only", default=None, help="regex: check only the lanes it matches")
    ap.add_argument("--arms", default=str(ARMS))
    ap.add_argument("--registered", action="store_true", help="skip (and name) TSV lanes the harness no longer registers")
    args = ap.parse_args()
    covered = arm_sides(Path(args.arms))
    registered = None
    if args.registered:
        sys.path.insert(0, str(ROOT / "tools"))
        import lane_select
        registered = set(lane_select.all_lanes())
    gone = []
    only = re.compile(args.only) if args.only else None
    missing, checked = [], 0
    for n, line in enumerate(Path(args.lanes).expanduser().read_text(encoding="utf-8").splitlines()):
        cols = line.split("\t")
        if n == 0 or len(cols) < 4 or (only and not only.search(cols[0])):
            continue
        if registered is not None and cols[0] not in registered:
            gone.append(cols[0])
            continue
        checked += 1
        need = [side for side, flag in (("cpu", cols[2]), ("gpu", cols[3])) if flag == "yes"]
        for side in need:
            if side not in covered.get(cols[0], ()):
                missing.append((cols[0], side))
    for lane in gone:
        print(f"GONE {lane}")
    for lane, side in missing:
        print(f"MISSING {lane} {side}")
    lanes = len({lane for lane, _ in missing})
    print(f"LANE-ARMS checked={checked} lanes_without_arm={lanes} sides_without_arm={len(missing)}"
          + (f" gone_from_harness={len(gone)}" if registered is not None else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
