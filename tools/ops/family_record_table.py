#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""How many verify lanes ONE family's change records, per family, from the family map (lane untangle-lanes, 2026-12-02).

    python3 tools/ops/family_record_table.py [--commit C] [--before B] [--json OUT]

For every family F of bindings/release_families.json (plus bindings/lane_tests/*.json) at COMMIT (the working tree
when omitted): the lanes `tools/release_families.py lanes_to_record` names for a plan in which only F records
(`plan_of_tokens([F])`), and how many of them are F's own lanes (their set is F alone). With --before, the same at B
and a `before -> after` column. Reads the map only: nothing builds, imports the package, or records.
The lanes are the map's own (`lanes` and the declarations), so run `release_families.py derive --write` first.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import release_families as RF  # noqa: E402


def table(fam):
    """{family: (recorded lanes, own lanes, multi-family lanes among the recorded)} and the lane count."""
    lanes = sorted(set(fam.lanes) | set(fam.lane_tests))
    out = {}
    for f in fam.names():
        if f == RF.SHARED:
            continue
        rec = RF.lanes_to_record(RF.plan_of_tokens([f], fam), lanes, fam)
        own = [lane for lane in rec if fam.lane_families(lane) == (f,)]
        multi = [lane for lane in rec if len(fam.lane_families(lane) or ()) > 1]
        out[f] = (len(rec), len(own), len(multi))
    return out, len(lanes)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--commit", default="")
    ap.add_argument("--before", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    after, n_after = table(RF.load_at(a.commit) if a.commit else RF.load())
    before, n_before = table(RF.load_at(a.before)) if a.before else ({}, 0)
    print("FAMILY-RECORD lanes: before %d, after %d" % (n_before, n_after) if a.before else
          "FAMILY-RECORD lanes: %d" % n_after)
    print("%-12s %18s %18s %18s" % ("family", "recorded", "own (one family)", "multi-family"))
    for f in sorted(set(after) | set(before)):
        def cell(i):
            b = before.get(f, (None,) * 3)[i]
            x = after.get(f, (None,) * 3)[i]
            return ("%s -> %s" % (b, x)) if a.before else str(x)
        print("%-12s %18s %18s %18s" % (f, cell(0), cell(1), cell(2)))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(before=before, after=after, lanes_before=n_before,
                                                lanes_after=n_after), indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
