#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the causal family (lane oracle-G4b, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_causal.py [--write]

Without --write it reports which files differ from what it would write (exit 1 when any does). causalml (its version
on each file's `reference` line) is called here, offline, ONCE per regeneration; nothing here is imported by a test or
by the product. Checked by checks/native_tests/oracle_causal.mojo.

NearestNeighborMatch: causalml's `NearestNeighborMatch(caliper, replace=True, ratio, shuffle=False)` on one score
column. Words: N, RATIO, float CALIPER; inputs (float64): the score (slot 0), the 0/1 treatment (slot 1). Output: the
matched (treated row, control row) pairs as treated * N + control, sorted. Only matching WITH replacement is pinned
here: without replacement causalml visits the treated rows greedily and Mojolearn runs its documented proposal rounds
(causal/matching.mojo THE ROUNDS), a deliberate difference whose pairs can differ.
"""
import importlib.metadata
import pathlib
import sys

import numpy as np
import pandas as pd
from causalml.match import NearestNeighborMatch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "causal"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_causal.py --write"
CAUSALML = f"causalml {importlib.metadata.version('causalml')}"


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def gen_match():
    fix = Fixture(FAMILY, "mojolearn.NearestNeighborMatch", f"{CAUSALML} causalml.match.NearestNeighborMatch(caliper,"
                  " replace=True, ratio, shuffle=False).match(data, 'treatment', ['score'])",
                  "mojolearn.NearestNeighborMatch(caliper, replace=True, ratio, shuffle=False)", REGEN)
    for name, n, ratio, caliper in (("ratio1_caliper02", 80, 1, 0.2), ("ratio2_caliper05", 80, 2, 0.5),
                                    ("ratio3_wide", 60, 3, 50.0), ("ratio1_tight", 100, 1, 0.01)):
        r = rng("match" + name)
        score = r.random(n)
        t = (r.random(n) < 0.4).astype(float)
        data = pd.DataFrame({"score": score, "treatment": t.astype(int)})
        m = NearestNeighborMatch(caliper=caliper, replace=True, ratio=ratio, shuffle=False, random_state=0)
        m.match(data, "treatment", ["score"])
        # every matched (treated, control) pair, before causalml deduplicates the treated side of its frame
        pairs = np.sort([int(a) * n + int(b) for a, b in m.matched_indexes_[["from", "to"]].to_numpy()]).astype(float)
        c = fix.case(name).op("NN_MATCH").word("N", n).word("RATIO", ratio).float("CALIPER", caliper)
        c.input64(score, 0).input64(t, 0)
        c.output([float(len(pairs))] + list(pairs), 1, 0.0, 0.0)
        c.why("float64 score distances, no ties in the random scores and none at the caliper: the pair count, then the"
              " sorted pairs (treated * N + control), exact")
    return fix


def main():
    write = main_args(sys.argv[1:])
    differ = write_family(FAMILY, [gen_match()], write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
