#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CONSTANTS OF mojolearn.constants, taken once from the CODATA text and written as data.

NIST's table of the 2022 CODATA recommended values (https://physics.nist.gov/constants, a work of the United States
government, in the public domain) reaches us as the text the installed SciPy holds (scipy/constants/_codata.py, `txt2022`;
SciPy is BSD 3-clause). This tool parses that text itself, checks what it read against SciPy's own table and writes

    src/core/schema/codata/codata_2022.json         the table: a row a constant (name, value, unit, uncertainty)
    src/core/schema/constants/scipy_constants.json  the named constants (c, h, inch, ..) and physical_constants, whose rows
                                                    are the table's
    src/constants/codata_table.mojo                 the table as the library reads it (constants/lookup.mojo): a line a
                                                    constant, "name|value|unit|uncertainty", the numbers as the 16
                                                    hexadecimal digits of their float64 bits, by name in code point order

    python3 tools/ops/gen_constants.py            write the three
    python3 tools/ops/gen_constants.py --check    rc 1 when one differs from what it would write

It needs an interpreter with SciPy 1.15 or later (the pixi `test` environment); gen_member_schema.py and gen_function_schema.py run
after it. No number is typed here or in a file it writes.

THE VALUES. A value that is exact but printed cut short ("1.054 571 817... e-34") is computed from the exact ones, as SciPy
computes it (its `exact2022`); every other value is the text's. NAMES is every constant of scipy.constants.__all__ and
nothing else: a name it lacks, or one more, stops the tool (rc 2).

360 short lines, well under a second: one core."""
import argparse
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = "src/core/schema/codata/codata_2022.json"
CONSTANTS = "src/core/schema/constants/scipy_constants.json"
MODULE = "src/constants/codata_table.mojo"
YEAR = 2022
FUNCTIONS = {"convert_temperature", "lambda2nu", "nu2lambda"}

#: the names, one line each: the name, its other names, what it is
NAMES = """\
pi||The ratio of a circle's circumference to its diameter.
golden|golden_ratio|The golden ratio, (1 + sqrt(5)) / 2.
quetta||The SI prefix 10^30.
ronna||The SI prefix 10^27.
yotta||The SI prefix 10^24.
zetta||The SI prefix 10^21.
exa||The SI prefix 10^18.
peta||The SI prefix 10^15.
tera||The SI prefix 10^12.
giga||The SI prefix 10^9.
mega||The SI prefix 10^6.
kilo||The SI prefix 10^3.
hecto||The SI prefix 10^2.
deka||The SI prefix 10.
deci||The SI prefix 10^-1.
centi||The SI prefix 10^-2.
milli||The SI prefix 10^-3.
micro||The SI prefix 10^-6.
nano||The SI prefix 10^-9.
pico||The SI prefix 10^-12.
femto||The SI prefix 10^-15.
atto||The SI prefix 10^-18.
zepto||The SI prefix 10^-21.
yocto||The SI prefix 10^-24.
ronto||The SI prefix 10^-27.
quecto||The SI prefix 10^-30.
kibi||The binary prefix 2^10.
mebi||The binary prefix 2^20.
gibi||The binary prefix 2^30.
tebi||The binary prefix 2^40.
pebi||The binary prefix 2^50.
exbi||The binary prefix 2^60.
zebi||The binary prefix 2^70, as a float64 (exact).
yobi||The binary prefix 2^80, as a float64 (exact).
c|speed_of_light|The speed of light in vacuum (m / s).
mu_0||The vacuum magnetic permeability (N / A^2).
epsilon_0||The vacuum electric permittivity (F / m).
h|Planck|The Planck constant (J s).
hbar||The reduced Planck constant, h / (2 pi) (J s).
G|gravitational_constant|The Newtonian constant of gravitation (m^3 / (kg s^2)).
g||The standard acceleration of gravity (m / s^2).
e|elementary_charge|The elementary charge (C).
R|gas_constant|The molar gas constant (J / (mol K)).
alpha|fine_structure|The fine-structure constant.
N_A|Avogadro|The Avogadro constant (1 / mol).
k|Boltzmann|The Boltzmann constant (J / K).
sigma|Stefan_Boltzmann|The Stefan-Boltzmann constant (W / (m^2 K^4)).
Wien||The Wien wavelength displacement law constant (m K).
Rydberg||The Rydberg constant (1 / m).
gram||A gram in kilograms.
metric_ton||A metric ton in kilograms.
grain||A grain in kilograms.
lb|pound|An avoirdupois pound in kilograms.
blob|slinch|An inch version of a slug, one lbf s^2 / in, in kilograms.
slug||A slug, one lbf s^2 / ft, in kilograms.
oz|ounce|An avoirdupois ounce in kilograms.
stone||A stone, 14 pounds, in kilograms.
long_ton||A long ton, 2240 pounds, in kilograms.
short_ton||A short ton, 2000 pounds, in kilograms.
troy_ounce||A troy ounce in kilograms.
troy_pound||A troy pound in kilograms.
carat||A carat in kilograms.
m_e|electron_mass|The electron's mass (kg).
m_p|proton_mass|The proton's mass (kg).
m_n|neutron_mass|The neutron's mass (kg).
m_u|u atomic_mass|The atomic mass constant (kg).
degree||A degree in radians.
arcmin|arcminute|An arc minute in radians.
arcsec|arcsecond|An arc second in radians.
minute||A minute in seconds.
hour||An hour in seconds.
day||A day in seconds.
week||A week in seconds.
year||A year of 365 days in seconds.
Julian_year||A Julian year, 365.25 days, in seconds.
inch||An inch in metres.
foot||A foot in metres.
yard||A yard in metres.
mile||A mile in metres.
mil||A thousandth of an inch in metres.
pt|point|A typographic point, 1 / 72 inch, in metres.
survey_foot||A United States survey foot in metres.
survey_mile||A United States survey mile in metres.
nautical_mile||A nautical mile in metres.
fermi||A fermi in metres.
angstrom||An angstrom in metres.
micron||A micron in metres.
au|astronomical_unit|The astronomical unit in metres.
light_year||A light year, of a Julian year, in metres.
parsec||A parsec in metres.
atm|atmosphere|The standard atmosphere in pascals.
bar||A bar in pascals.
torr|mmHg|A torr, 1 / 760 atmosphere, in pascals.
psi||A pound-force per square inch in pascals.
hectare||A hectare in square metres.
acre||An acre in square metres.
litre|liter|A litre in cubic metres.
gallon|gallon_US|A United States gallon in cubic metres.
fluid_ounce|fluid_ounce_US|A United States fluid ounce in cubic metres.
bbl|barrel|A barrel of oil, 42 United States gallons, in cubic metres.
gallon_imp||An imperial gallon in cubic metres.
fluid_ounce_imp||An imperial fluid ounce in cubic metres.
kmh||A kilometre per hour in metres per second.
mph||A mile per hour in metres per second.
mach|speed_of_sound|About the speed of sound in air at 15 degrees Celsius and one atmosphere, in metres per second.
knot||A knot, a nautical mile per hour, in metres per second.
zero_Celsius||Zero degrees Celsius in kelvins.
degree_Fahrenheit||One degree Fahrenheit in kelvins, for differences of temperature alone.
eV|electron_volt|An electron volt in joules.
calorie|calorie_th|A thermochemical calorie in joules.
calorie_IT||An International Steam Table calorie in joules.
erg||An erg in joules.
Btu_th||A thermochemical British thermal unit in joules.
Btu|Btu_IT|An International Steam Table British thermal unit in joules.
ton_TNT||A ton of TNT in joules.
hp|horsepower|A horsepower, 550 foot pounds-force per second, in watts.
dyn|dyne|A dyne in newtons.
lbf|pound_force|A pound-force in newtons.
kgf|kilogram_force|A kilogram-force in newtons.
"""

MODULE_HEAD = '''\
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# GENERATED by tools/ops/gen_constants.py from core/schema/codata/codata_2022.json's text; do not edit.
"""The CODATA %d recommended values, a line a constant: "name|value|unit|uncertainty", the two numbers as the 16 hexadecimal
digits of their float64 bits, by name in code point order (constants/lookup.mojo reads them). NIST's table, in the public
domain."""

comptime CODATA_YEAR = %d
comptime CODATA_COUNT = %d
comptime CODATA_LINES: StaticString = """%s"""
'''


class Wrong(Exception):
    pass


def bits(x):
    return struct.pack(">d", x).hex()


def parsed(text, exact):
    """The rows of a table in NIST's 2018-and-later layout: columns at 0, 60, 85 and 110."""
    rows, known, cut = [], {}, []
    for line in text.split("\n"):
        name, value, spread, unit = line[:60].rstrip(), line[60:85], line[85:110], line[110:].rstrip()
        number = float(value.replace(" ", "").replace("...", ""))
        is_exact = "(exact)" in spread
        if "..." in value:
            if not is_exact:
                raise Wrong("%s is cut short and not exact" % name)
            cut.append(name)
        elif is_exact:
            known[name] = number
        rows.append([name, number, unit, 0.0 if is_exact else float(spread.replace(" ", ""))])
    whole = exact(known)
    for row in rows:
        if row[0] in cut:
            if abs(whole[row[0]] / row[1] - 1.0) > 1e-9:
                raise Wrong("%s: %r is not %r" % (row[0], whole[row[0]], row[1]))
            row[1] = whole[row[0]]
    return sorted(rows)


def table_rows():
    from scipy.constants import _codata
    rows = parsed(_codata.txt2022, _codata.exact2022)
    theirs = _codata._physical_constants_2022
    if {r[0]: (r[1], r[2], r[3]) for r in rows} != theirs:
        raise Wrong("the rows read differ from SciPy's own")
    for name, value, unit, spread in rows:
        if "|" in name + unit or not (name + unit).isascii() or '"' in name + unit or "\\" in name + unit:
            raise Wrong("%s: a character the table's line cannot hold" % name)
        if not math.isfinite(value) or not math.isfinite(spread) or spread < 0.0:
            raise Wrong("%s: %r with uncertainty %r" % (name, value, spread))
    return rows


def named_constants():
    import scipy.constants as sc
    out = []
    for line in NAMES.splitlines():
        first, others, doc = line.split("|")
        value = getattr(sc, first)
        if isinstance(value, int) and value >= 2 ** 63:
            value = float(value)
        if not isinstance(value, (int, float)):
            raise Wrong("%s is no number" % first)
        out.append({"module": "constants", "name": first, "doc": doc, "value": value})
        for other in others.split():
            if getattr(sc, other) != getattr(sc, first):
                raise Wrong("%s is not %s" % (other, first))
            out.append({"module": "constants", "name": other, "doc": doc, "value": value})
    mine = {c["name"] for c in out}
    theirs = {n for n in sc.__all__ if isinstance(getattr(sc, n), (int, float))} - FUNCTIONS
    if mine != theirs or len(mine) != len(out):
        raise Wrong("names here and not in SciPy: %s; there and not here: %s" % (sorted(mine - theirs), sorted(theirs - mine)))
    return out


def files():
    rows = table_rows()
    table = {"source": "NIST, the %d CODATA recommended values of the fundamental physical constants "
                       "(https://physics.nist.gov/constants), in the public domain; written by tools/ops/gen_constants.py" % YEAR,
             "year": YEAR,
             "rows": [dict(zip(("name", "value", "unit", "uncertainty"), r)) for r in rows]}
    named = named_constants()
    named.append({"module": "constants", "name": "physical_constants",
                  "doc": "The %d CODATA recommended values: of each constant by its name the value, the unit and the standard "
                         "uncertainty (0 where the value is exact)." % YEAR,
                  "rows": {"file": "codata/codata_2022.json", "list": "rows", "key": "name",
                           "fields": ["value", "unit", "uncertainty"]}})
    constants = {"source": "scipy.constants' names, written by tools/ops/gen_constants.py (docs/families/constants.md)",
                 "constants": named}

    def text(doc, key):
        head = {k: v for k, v in doc.items() if k != key}
        lines = ",\n".join("  " + json.dumps(row) for row in doc[key])
        return json.dumps(head)[:-1] + ', "%s": [\n%s\n]}\n' % (key, lines)

    lines = "".join("%s|%s|%s|%s\n" % (name, bits(value), unit, bits(spread)) for name, value, unit, spread in rows)
    return {TABLE: text(table, "rows"), CONSTANTS: text(constants, "constants"),
            MODULE: MODULE_HEAD % (YEAR, YEAR, len(rows), lines)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    try:
        made = files()
    except Wrong as why:
        print("gen_constants: %s" % why, file=sys.stderr)
        return 2
    stale = [name for name, text in made.items()
             if not (ROOT / name).exists() or (ROOT / name).read_text() != text]
    if args.check:
        for name in stale:
            print("gen_constants: stale %s" % name)
        return 1 if stale else 0
    for name in stale:
        (ROOT / name).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / name).write_text(made[name])
    print("gen_constants: %d of %d files written" % (len(stale), len(made)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
