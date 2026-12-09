#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Invariant check of `mojolearn.resample`'s name tables (lane oracle-G5c, 2026-12-04): each table maps exactly the
names the native entry accepts to the codes the native statistics and intervals use. The tables are the public
spelling of the native constants (`bootstrap(statistic='bca')` reaches the kernel as the code), so a table entry
whose code is another constant's, a missing name or an extra one is a wrong statistic or a refusal everywhere. Read
statically (the `resample` rows of core/schema/constants/constants.json, a regular expression over the Mojo `comptime`
lines; nothing is imported); exit 1 on a mismatch.

    python3 -I tools/oracle/check_resample_tables.py

The native constants (the codes the kernels switch on):
  STATISTICS    resample/resample_statistics.mojo STAT_<NAME> (STAT_COUNT names)
  METHODS       resample/resample_intervals.mojo METHOD_<NAME>
  ALTERNATIVES  resample/resample_intervals.mojo ALT_<NAME> ('two-sided' is ALT_TWO_SIDED)
  INTEGRANDS    resample/resample_statistics.mojo MC_F_<NAME> (MC_F_COUNT names)

The markers below name the endpoints this file checks (tools/oracle/build_endpoint_map.py reads them):
# oracle-invariant: mojolearn.resample.STATISTICS
# oracle-invariant: mojolearn.resample.METHODS
# oracle-invariant: mojolearn.resample.ALTERNATIVES
# oracle-invariant: mojolearn.resample.INTEGRANDS
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"  # the Mojo import root (2026-12-09): the paths below are relative to it
TABLES = {
    "STATISTICS": ("resample/resample_statistics.mojo", "STAT_", "STAT_COUNT"),
    "METHODS": ("resample/resample_intervals.mojo", "METHOD_", None),
    "ALTERNATIVES": ("resample/resample_intervals.mojo", "ALT_", None),
    "INTEGRANDS": ("resample/resample_statistics.mojo", "MC_F_", "MC_F_COUNT"),
}


#: the public tables' one definition (old-python-tools, 2026-12-08: the core's schema, which every adapter's
#: `resample` constants are generated from; the old package's resample.py copy is no longer read)
CONSTANTS_JSON = "core/schema/constants/constants.json"


def python_tables():
    """{table: {name: code}} of `resample` in CONSTANTS_JSON (the public spelling every adapter writes)."""
    out = {}
    for row in json.loads((SRC / CONSTANTS_JSON).read_text())["constants"]:
        if row.get("module") == "resample" and row.get("name") in TABLES:
            out[row["name"]] = row["value"]
    return out


def mojo_constants(path, prefix):
    pat = re.compile(r"^comptime (" + re.escape(prefix) + r"[A-Z0-9_]+) = (\d+)\s*(#.*)?$")
    out = {}
    for line in (SRC / path).read_text().splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def main():
    tables = python_tables()
    bad = []
    for name, (path, prefix, count_name) in TABLES.items():
        if name not in tables:
            bad.append(f"{name}: no `resample` row of that name in {CONSTANTS_JSON}")
            continue
        consts = mojo_constants(path, prefix)
        count = consts.pop(count_name, None) if count_name else None
        want = {k[len(prefix):].lower().replace("_", "-" if name == "ALTERNATIVES" else "_"): v
                for k, v in consts.items()}
        got = tables[name]
        if got != want:
            bad.append(f"{name}: {got} != the native {prefix}* constants {want} ({path})")
        if count is not None and count != len(got):
            bad.append(f"{name}: {len(got)} names, the native {count_name} is {count}")
        if sorted(got.values()) != list(range(len(got))):
            bad.append(f"{name}: the codes {sorted(got.values())} are not 0 .. {len(got) - 1}")
    for line in bad:
        print("RESAMPLE TABLE MISMATCH " + line)
    print(f"RESAMPLE TABLES checked={len(TABLES)} mismatches={len(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
