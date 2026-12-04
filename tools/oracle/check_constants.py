#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Invariant checks of the public constants that carry behaviour (lane oracle-G6, 2026-12-04): each equals the
standard value its comment cites. The constants are defaults of public calls (astro's `mu`, `j2`, `r_eq`, `omega`), so
a wrong digit is a wrong answer everywhere it is not overridden. Read statically (`ast`, the package is never
imported); exit 1 on a mismatch.

    python3 -I tools/oracle/check_constants.py

The standards (exact published values):
  GM_EARTH    3.986004418e14 m^3/s^2   WGS-84 (NIMA TR8350.2, 3rd ed., table 3.1) and EGM96
  J2_EARTH    1.08262668e-3            EGM96 unnormalised (-C20 sqrt(5), C20 = -4.84165371736e-4)
  R_EARTH     6378137.0 m              WGS-84 semi-major axis (TR8350.2 table 3.1)
  OMEGA_EARTH 7.292115e-5 rad/s        WGS-84 nominal mean angular velocity (TR8350.2 table 3.1)

The markers below name the endpoints this file checks (tools/oracle/build_endpoint_map.py reads them):
# oracle-invariant: mojolearn.astro.GM_EARTH
# oracle-invariant: mojolearn.astro.J2_EARTH
# oracle-invariant: mojolearn.astro.R_EARTH
# oracle-invariant: mojolearn.astro.OMEGA_EARTH
"""
import ast
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

STANDARDS = {
    "python/mojolearn/astro.py": {
        "GM_EARTH": (3.986004418e14, "WGS-84 / EGM96 GM"),
        "J2_EARTH": (-(-4.84165371736e-4) * math.sqrt(5.0), "EGM96 J2 = -C20 sqrt(5)"),
        "R_EARTH": (6378137.0, "WGS-84 a"),
        "OMEGA_EARTH": (7.292115e-5, "WGS-84 omega"),
    },
}
#: relative tolerance per constant: exact for the defined values; J2 is the cited 9-digit rounding of -C20 sqrt(5)
RTOL = {"J2_EARTH": 5e-9}


def module_constants(path):
    out = {}
    for node in ast.parse((ROOT / path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def main():
    bad = 0
    checked = 0
    for path, names in STANDARDS.items():
        have = module_constants(path)
        for name, (want, cite) in names.items():
            checked += 1
            got = have.get(name)
            rtol = RTOL.get(name, 0.0)
            if got is None or abs(float(got) - want) > rtol * abs(want):
                bad += 1
                print(f"MISMATCH {path} {name} = {got!r}, the standard ({cite}) is {want!r}")
    print(f"CONSTANTS checked={checked} mismatched={bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
