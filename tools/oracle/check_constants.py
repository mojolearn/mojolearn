#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Invariant checks of the public constants and option tables that carry behaviour (lane oracle-G6, 2026-12-04): each
constant equals the standard value its comment cites; each option table lists values of the library it follows and
values the native fit names. The constants are defaults of public calls (astro's `mu`, `j2`, `r_eq`, `omega`), so
a wrong digit is a wrong answer everywhere it is not overridden. Read statically (`ast`, the package is never
imported); exit 1 on a mismatch.

    python3 -I tools/oracle/check_constants.py

The standards (exact published values):
  GM_EARTH    3.986004418e14 m^3/s^2   WGS-84 (NIMA TR8350.2, 3rd ed., table 3.1) and EGM96
  J2_EARTH    1.08262668e-3            EGM96 unnormalised (-C20 sqrt(5), C20 = -4.84165371736e-4)
  R_EARTH     6378137.0 m              WGS-84 semi-major axis (TR8350.2 table 3.1)
  OMEGA_EARTH 7.292115e-5 rad/s        WGS-84 nominal mean angular velocity (TR8350.2 table 3.1)

The boosting codes (`mojolearn.ensemble`): LEAF_ESTIMATION_* are CatBoost's ELeavesEstimation (Gradient, Newton,
Exact, Simple) and SCORE_FUNCTION_* its EScoreFunction (SolarL2, Cosine, NewtonL2, NewtonCosine, LOOL2, SatL2, L2), in
the enums' order, and each equals the native constant of the same name (gbdt/options/catboost_options.mojo). The
option tables: every name is a documented CatBoost value (LightGBM's for its two ranking objectives; OD_TYPES' "None"
is ours, the detector off) and appears as a string the native fit reads (gbdt/, bindings/*gbdt*, bindings/trees_*);
MULTI_OUTPUT_LOSSES and MULTI_REGRESSION_LOSSES are inside LOSSES; SCORE_FUNCTIONS name only codes above.

The markers below name the endpoints this file checks (tools/oracle/build_endpoint_map.py reads them):
# oracle-invariant: mojolearn.astro.GM_EARTH
# oracle-invariant: mojolearn.astro.J2_EARTH
# oracle-invariant: mojolearn.astro.R_EARTH
# oracle-invariant: mojolearn.astro.OMEGA_EARTH
# oracle-invariant: mojolearn.ensemble.LEAF_ESTIMATION_GRADIENT
# oracle-invariant: mojolearn.ensemble.LEAF_ESTIMATION_NEWTON
# oracle-invariant: mojolearn.ensemble.LEAF_ESTIMATION_EXACT
# oracle-invariant: mojolearn.ensemble.LEAF_ESTIMATION_SIMPLE
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTION_SOLAR_L2
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTION_COSINE
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTION_NEWTON_L2
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTION_NEWTON_COSINE
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTION_LOO_L2
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTION_SAT_L2
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTION_L2
# oracle-invariant: mojolearn.ensemble.LOSSES
# oracle-invariant: mojolearn.ensemble.MULTI_OUTPUT_LOSSES
# oracle-invariant: mojolearn.ensemble.MULTI_REGRESSION_LOSSES
# oracle-invariant: mojolearn.ensemble.BORDER_TYPES
# oracle-invariant: mojolearn.ensemble.BOOTSTRAP_TYPES
# oracle-invariant: mojolearn.ensemble.BOOSTING_TYPES
# oracle-invariant: mojolearn.ensemble.SCORE_FUNCTIONS
# oracle-invariant: mojolearn.ensemble.GROW_POLICIES
# oracle-invariant: mojolearn.ensemble.NAN_MODES
# oracle-invariant: mojolearn.ensemble.OD_TYPES
"""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"  # the Mojo import root (2026-12-09): the paths below are relative to it

#: the public constants' one definition (old-python-tools, 2026-12-08: read from the core's schema, which every
#: adapter's constants are generated from; the old package's astro.py / ensemble.py copies are no longer read)
CONSTANTS_JSON = "core/schema/constants/constants.json"

STANDARDS = {
    "astro": {
        "GM_EARTH": (3.986004418e14, "WGS-84 / EGM96 GM"),
        "J2_EARTH": (-(-4.84165371736e-4) * math.sqrt(5.0), "EGM96 J2 = -C20 sqrt(5)"),
        "R_EARTH": (6378137.0, "WGS-84 a"),
        "OMEGA_EARTH": (7.292115e-5, "WGS-84 omega"),
    },
}
#: relative tolerance per constant: exact for the defined values; J2 is the cited 9-digit rounding of -C20 sqrt(5)
RTOL = {"J2_EARTH": 5e-9}


def module_constants(module):
    """{name: value} of the public module `module`'s constants in CONSTANTS_JSON (a JSON list is a tuple, as the
    adapters write it)."""
    out = {}
    for row in json.loads((SRC / CONSTANTS_JSON).read_text())["constants"]:
        if row.get("module") == module:
            v = row.get("value")
            out[row["name"]] = tuple(v) if isinstance(v, list) else v
    return out

ENSEMBLE = "ensemble"
CATBOOST_OPTIONS = "gbdt/options/catboost_options.mojo"
ENUMS = {
    "LEAF_ESTIMATION": ["GRADIENT", "NEWTON", "EXACT", "SIMPLE"],
    "SCORE_FUNCTION": ["SOLAR_L2", "COSINE", "NEWTON_L2", "NEWTON_COSINE", "LOO_L2", "SAT_L2", "L2"],
}
DOCUMENTED = {
    "LOSSES": {"RMSE", "Logloss", "CrossEntropy", "Quantile", "MAE", "LogLinQuantile", "MAPE", "Poisson", "Lq",
               "Expectile", "Tweedie", "Huber", "QueryRMSE", "PairLogit", "YetiRank", "MultiRMSE", "MultiClass",
               "MultiClassOneVsAll", "QuerySoftMax", "lambdarank", "rank_xendcg"},
    "BORDER_TYPES": {"Median", "GreedyLogSum", "UniformAndQuantiles", "MinEntropy", "MaxLogSum", "Uniform",
                     "GreedyMinEntropy"},
    "BOOTSTRAP_TYPES": {"Bayesian", "Bernoulli", "MVS", "Poisson", "No"},
    "BOOSTING_TYPES": {"Ordered", "Plain"},
    "GROW_POLICIES": {"SymmetricTree", "Depthwise", "Lossguide"},
    "NAN_MODES": {"Min", "Max", "Forbidden"},
    "OD_TYPES": {"IncToDec", "Iter", "None"},
    "SCORE_FUNCTIONS": {"Cosine", "L2", "NewtonCosine", "NewtonL2"},
}


def mojo_constants(path):
    out = {}
    for line in (SRC / path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "comptime" and parts[2] == "=" and parts[3].lstrip("-").isdigit():
            out[parts[1]] = int(parts[3])
    return out


def native_strings():
    text = []
    # the core's option readers only (old-python-tools, 2026-12-08: the old package's doors bindings/*gbdt*.mojo and
    # bindings/trees_*.mojo are no longer read; a name only a door spelled is a name the core does not read)
    for pattern in ("gbdt/**/*.mojo", "core/**/*.mojo"):
        for path in SRC.glob(pattern):
            text.append(path.read_text())
    return "\n".join(text)


def check_ensemble():
    bad = 0
    checked = 0
    have = module_constants(ENSEMBLE)
    native = mojo_constants(CATBOOST_OPTIONS)
    for prefix, members in ENUMS.items():
        for code, member in enumerate(members):
            name = f"{prefix}_{member}"
            checked += 1
            if have.get(name) != code or native.get(name) != code:
                bad += 1
                print(f"MISMATCH {name}: python {have.get(name)!r}, native {native.get(name)!r}, "
                      f"CatBoost's enum {code}")
    strings = native_strings()
    for table, allowed in DOCUMENTED.items():
        checked += 1
        values = have.get(table)
        if not isinstance(values, tuple) or not values:
            bad += 1
            print(f"MISMATCH ensemble.{table} is not a tuple of names")
            continue
        for v in values:
            if v not in allowed:
                bad += 1
                print(f"MISMATCH ensemble.{table} lists {v!r}, not a documented value")
            if f'"{v}"' not in strings:
                bad += 1
                print(f"MISMATCH ensemble.{table} lists {v!r}, which no native option code names")
    for sub in ("MULTI_OUTPUT_LOSSES", "MULTI_REGRESSION_LOSSES"):
        checked += 1
        if not set(have.get(sub, ())) <= set(have.get("LOSSES", ())):
            bad += 1
            print(f"MISMATCH ensemble.{sub} is not inside LOSSES")
    return checked, bad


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
    more, wrong = check_ensemble()
    checked += more
    bad += wrong
    print(f"CONSTANTS checked={checked} mismatched={bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
