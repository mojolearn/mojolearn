#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CONSTANTS OF mojolearn.constants, made from NIST's own text and written as data.

THE ONE SOURCE is src/constants/data/codata_2022_allascii.txt: NIST's complete listing of the 2022 CODATA recommended values
(its README.md says where it is from). This tool parses that table and nothing else, works out the named constants from the
definitions written below, and writes

    src/core/schema/codata/codata_2022.json         the table: a row a constant (name, value, unit, uncertainty)
    src/core/schema/constants/scipy_constants.json  the named constants (c, h, inch, ..) and physical_constants, whose rows
                                                    are the table's
    src/constants/codata_table.mojo                 the table as the library reads it (constants/lookup.mojo): a line a
                                                    constant, "name|value|unit|uncertainty", the numbers as the 16
                                                    hexadecimal digits of their float64 bits, by name in code point order

    python3 tools/ops/gen_constants.py            write the three
    python3 tools/ops/gen_constants.py --check    rc 1 when one differs from what it would write

It needs Python's standard library alone; gen_member_schema.py and gen_function_schema.py run after it.

THE VALUES. All arithmetic is decimal, with 60 digits, and each number is rounded once, to the float64 nearest to it. A
value NIST prints cut short ("1.054 571 817... e-34") is exact: `cut_short` states its formula in the constants the SI fixes,
and the digits NIST prints must be the first digits of the result. `named_values` states the formula of every named
constant. A name of the table without a formula where one is due, or a formula too many, stops the tool (rc 2).

360 short lines, well under a second: one core."""
import argparse
import json
import math
import struct
import sys
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "src/constants/data/codata_2022_allascii.txt"
TABLE = "src/core/schema/codata/codata_2022.json"
CONSTANTS = "src/core/schema/constants/scipy_constants.json"
MODULE = "src/constants/codata_table.mojo"
YEAR = 2022
DIGITS = 60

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

#: a name that another differs from by letter case alone: what a language that writes its constants in one case calls it
#: (the schema key "one_case": tools/ops/gen_member_schema.py)
ONE_CASE = {"g": "standard_gravity"}

#: the binary prefixes are whole numbers; the two above an int64 are float64's
WHOLE = ("kibi", "mebi", "gibi", "tebi", "pebi", "exbi")

MODULE_HEAD = '''\
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# GENERATED by tools/ops/gen_constants.py from constants/data/codata_2022_allascii.txt; do not edit.
"""The CODATA %d recommended values, a line a constant: "name|value|unit|uncertainty", the two numbers as the 16 hexadecimal
digits of their float64 bits, by name in code point order (constants/lookup.mojo reads them). NIST's table, a work of the
United States government."""

comptime CODATA_YEAR = %d
comptime CODATA_COUNT = %d
comptime CODATA_LINES: StaticString = """%s"""
'''


class Wrong(Exception):
    pass


def bits(x):
    return struct.pack(">d", x).hex()


# ---------------------------------------------------------------- the mathematics the definitions need


def circle_ratio():
    """pi by Machin's formula, 16 arctan(1/5) - 4 arctan(1/239), in the context's digits."""
    def arctan_of_inverse(n):
        total = term = Decimal(1) / n
        k = 1
        while True:
            term = -term / (n * n)
            k += 2
            more = total + term / k
            if more == total:
                return total
            total = more
    return 16 * arctan_of_inverse(5) - 4 * arctan_of_inverse(239)


def displacement(n):
    """The x > 0 at which x^n / (e^x - 1) is greatest: x = n (1 - e^-x), by iteration (a step divides the error by
    e^x / n: 5.6 for n = 3, 28 for n = 5)."""
    x = Decimal(n)
    for _ in range(400):
        nearer = n * (1 - (-x).exp())
        if abs(nearer - x) < Decimal(10) ** (5 - DIGITS):
            return nearer
        x = nearer
    raise Wrong("the displacement law's x of %d was not found" % n)


# ---------------------------------------------------------------- the table


def read_table(text):
    """NIST's fixed columns: the name at 0, the value at 60, the uncertainty or (exact) at 85, the unit at 110, below the line
    of dashes. The rows as (name, printed value, whether it is cut short, printed uncertainty or None, unit)."""
    lines = text.split("\n")
    if not any("%d CODATA adjustment" % YEAR in line for line in lines[:10]):
        raise Wrong("the text does not say it is the %d adjustment" % YEAR)
    rules = [k for k, line in enumerate(lines) if len(line) > 100 and set(line.rstrip()) == {"-"}]
    if len(rules) != 1:
        raise Wrong("the text has %d lines of dashes, not one" % len(rules))
    rows, seen = [], set()
    for line in lines[rules[0] + 1:]:
        if not line.strip():
            continue
        name, value, spread, unit = (part.strip() for part in (line[:60], line[60:85], line[85:110], line[110:]))
        if not name or name in seen:
            raise Wrong("a row has no name of its own: %r" % line)
        seen.add(name)
        cut = "..." in value
        try:
            number = Decimal(value.replace("...", "").replace(" ", ""))
            uncertainty = None if spread == "(exact)" else Decimal(spread.replace(" ", ""))
        except ArithmeticError:
            raise Wrong("%s: %r with the uncertainty %r is no number" % (name, value, spread))
        if cut and uncertainty is not None:
            raise Wrong("%s is cut short and not exact" % name)
        if uncertainty is not None and not uncertainty > 0:
            raise Wrong("%s has the uncertainty %s" % (name, uncertainty))
        if "|" in name + unit or not (name + unit).isascii() or '"' in name + unit or "\\" in name + unit:
            raise Wrong("%s: a character the table's line cannot hold" % name)
        rows.append((name, number, cut, uncertainty, unit))
    return rows


def cut_short(given):
    """The exact values NIST prints cut short, each from the constants the SI fixes (c, h, e, k, N_A), the standard
    atmosphere, and the two conventional values of 1990. `given`: name -> the exact values printed whole."""
    pi = circle_ratio()
    c = given["speed of light in vacuum"]
    h = given["Planck constant"]
    e = given["elementary charge"]
    k = given["Boltzmann constant"]
    n_a = given["Avogadro constant"]
    hbar = h / (2 * pi)
    ice = Decimal("273.15")
    bar, atm = given["standard-state pressure"], given["standard atmosphere"]
    josephson, klitzing = 2 * e / h, h / e ** 2
    volt = given["conventional value of Josephson constant"] / josephson  # V_90 / V: K_J-90 V_90 = K_J V
    ohm = klitzing / given["conventional value of von Klitzing constant"]  # ohm_90 / ohm: R_K-90 ohm_90 = R_K ohm
    made = {
        "atomic unit of action": hbar,
        "natural unit of action": hbar,
        "reduced Planck constant": hbar,
        "natural unit of action in eV s": hbar / e,
        "reduced Planck constant in eV s": hbar / e,
        "reduced Planck constant times c in MeV fm": hbar * c / e * Decimal("1e9"),  # (1e-6 MeV an eV, 1e15 fm a metre)
        "Planck constant in eV/Hz": h / e,
        "molar Planck constant": n_a * h,
        "elementary charge over h-bar": e / hbar,
        "Faraday constant": n_a * e,
        "molar gas constant": n_a * k,
        "conductance quantum": 2 * e ** 2 / h,
        "inverse of conductance quantum": h / (2 * e ** 2),
        "Josephson constant": josephson,
        "von Klitzing constant": klitzing,
        "mag. flux quantum": h / (2 * e),
        "conventional value of volt-90": volt,
        "conventional value of ohm-90": ohm,
        "conventional value of henry-90": ohm,
        "conventional value of farad-90": 1 / ohm,
        "conventional value of ampere-90": volt / ohm,
        "conventional value of coulomb-90": volt / ohm,
        "conventional value of watt-90": volt ** 2 / ohm,
        "Boltzmann constant in eV/K": k / e,
        "Boltzmann constant in Hz/K": k / h,
        "Boltzmann constant in inverse meter per kelvin": k / (h * c),
        "Stefan-Boltzmann constant": 2 * pi ** 5 * k ** 4 / (15 * h ** 3 * c ** 2),
        "first radiation constant": 2 * pi * h * c ** 2,
        "first radiation constant for spectral radiance": 2 * h * c ** 2,
        "second radiation constant": h * c / k,
        "Wien wavelength displacement law constant": h * c / (k * displacement(5)),
        "Wien frequency displacement law constant": displacement(3) * k / h,
        "Loschmidt constant (273.15 K, 100 kPa)": bar / (k * ice),
        "Loschmidt constant (273.15 K, 101.325 kPa)": atm / (k * ice),
        "molar volume of ideal gas (273.15 K, 100 kPa)": n_a * k * ice / bar,
        "molar volume of ideal gas (273.15 K, 101.325 kPa)": n_a * k * ice / atm,
    }
    # the relationships of energies: each quantity's worth in joules, E = h nu = h c / lambda = k T = m c^2
    joules = {"electron volt": e, "hertz": h, "inverse meter": h * c, "joule": Decimal(1), "kelvin": k, "kilogram": c ** 2}
    for one, worth in joules.items():
        for other, unit in joules.items():
            if one != other:
                made["%s-%s relationship" % (one, other)] = worth / unit
    return made


def table_rows(text):
    """(rows, exact): the table's rows [name, value, unit, uncertainty] as float64 by name in code point order, and each
    constant's value as a decimal."""
    rows = read_table(text)
    try:
        made = cut_short({name: value for name, value, cut, uncertainty, _ in rows if uncertainty is None and not cut})
    except KeyError as name:
        raise Wrong("the table lacks %s, exact and printed whole" % name)
    exact = {}
    for name, value, cut, uncertainty, _ in rows:
        if cut and name not in made:
            raise Wrong("%s is cut short and cut_short() has no formula for it" % name)
        if name in made:
            # NIST cuts a number, never rounds it: what it prints is the first digits (all of them for one printed whole)
            step = Decimal(1).scaleb(value.as_tuple().exponent)
            if not 0 <= made[name] - value < step or (not cut and made[name] != value):
                raise Wrong("%s: the formula gives %s, the table %s" % (name, made[name], value))
        exact[name] = made.get(name, value)
    over = sorted(set(made) - {row[0] for row in rows})
    if over:
        raise Wrong("formulas of names the table has not: %s" % over)
    out = [[name, float(exact[name]), unit, float(uncertainty or 0)] for name, _, _, uncertainty, unit in rows]
    return sorted(out), exact


# ---------------------------------------------------------------- the named constants


def named_values(codata):
    """The value of each first name of NAMES, by its definition; `codata`: the table's values as decimals."""
    d = Decimal
    pi = circle_ratio()
    v = {"pi": pi, "golden": (1 + d(5).sqrt()) / 2}
    for name, power in (("quetta", 30), ("ronna", 27), ("yotta", 24), ("zetta", 21), ("exa", 18), ("peta", 15), ("tera", 12),
                        ("giga", 9), ("mega", 6), ("kilo", 3), ("hecto", 2), ("deka", 1), ("deci", -1), ("centi", -2),
                        ("milli", -3), ("micro", -6), ("nano", -9), ("pico", -12), ("femto", -15), ("atto", -18),
                        ("zepto", -21), ("yocto", -24), ("ronto", -27), ("quecto", -30)):
        v[name] = d(1).scaleb(power)
    for k, name in enumerate(WHOLE + ("zebi", "yobi"), 1):
        v[name] = d(2) ** (10 * k)
    # CODATA's own
    for name, row in (("c", "speed of light in vacuum"), ("mu_0", "vacuum mag. permeability"),
                      ("epsilon_0", "vacuum electric permittivity"), ("h", "Planck constant"),
                      ("hbar", "reduced Planck constant"), ("G", "Newtonian constant of gravitation"),
                      ("g", "standard acceleration of gravity"), ("e", "elementary charge"), ("R", "molar gas constant"),
                      ("alpha", "fine-structure constant"), ("N_A", "Avogadro constant"), ("k", "Boltzmann constant"),
                      ("sigma", "Stefan-Boltzmann constant"), ("Wien", "Wien wavelength displacement law constant"),
                      ("Rydberg", "Rydberg constant"), ("m_e", "electron mass"), ("m_p", "proton mass"),
                      ("m_n", "neutron mass"), ("m_u", "atomic mass constant"), ("atm", "standard atmosphere"),
                      ("eV", "electron volt")):
        v[name] = codata[row]
    g = v["g"]
    # time (s) and angle (rad)
    v["minute"] = d(60)
    v["hour"] = 60 * v["minute"]
    v["day"] = 24 * v["hour"]
    v["week"] = 7 * v["day"]
    v["year"] = 365 * v["day"]
    v["Julian_year"] = d("365.25") * v["day"]
    v["degree"] = pi / 180
    v["arcmin"] = v["degree"] / 60
    v["arcsec"] = v["arcmin"] / 60
    # length (m): the inch is 25.4 mm (1959); a survey foot 1200 / 3937 m; the astronomical unit by the IAU (2012)
    v["inch"] = d("0.0254")
    v["foot"] = 12 * v["inch"]
    v["yard"] = 3 * v["foot"]
    v["mile"] = 1760 * v["yard"]
    v["mil"] = v["inch"] / 1000
    v["pt"] = v["inch"] / 72
    v["survey_foot"] = d(1200) / 3937
    v["survey_mile"] = 5280 * v["survey_foot"]
    v["nautical_mile"] = d(1852)
    v["fermi"] = d("1e-15")
    v["angstrom"] = d("1e-10")
    v["micron"] = d("1e-6")
    v["au"] = d(149597870700)
    v["light_year"] = v["Julian_year"] * v["c"]
    v["parsec"] = v["au"] / v["arcsec"]
    # mass (kg): the grain is 64.79891 mg, the pound 7000 of them; a slug is a pound-force s^2 / ft, a blob one / in
    v["gram"] = d("1e-3")
    v["metric_ton"] = d(1000)
    v["grain"] = d("64.79891e-6")
    v["lb"] = 7000 * v["grain"]
    v["blob"] = v["lb"] * g / v["inch"]
    v["slug"] = v["blob"] / 12
    v["oz"] = v["lb"] / 16
    v["stone"] = 14 * v["lb"]
    v["long_ton"] = 2240 * v["lb"]
    v["short_ton"] = 2000 * v["lb"]
    v["troy_ounce"] = 480 * v["grain"]
    v["troy_pound"] = 12 * v["troy_ounce"]
    v["carat"] = d("200e-6")
    # force (N) and pressure (Pa)
    v["dyn"] = d("1e-5")
    v["lbf"] = v["lb"] * g
    v["kgf"] = g
    v["bar"] = d("1e5")
    v["torr"] = v["atm"] / 760
    v["psi"] = v["lbf"] / v["inch"] ** 2
    # area (m^2) and volume (m^3): the gallon is 231 cubic inches, the imperial one 4.54609 litres
    v["hectare"] = d(10000)
    v["acre"] = 43560 * v["foot"] ** 2
    v["litre"] = d("1e-3")
    v["gallon"] = 231 * v["inch"] ** 3
    v["fluid_ounce"] = v["gallon"] / 128
    v["bbl"] = 42 * v["gallon"]
    v["gallon_imp"] = d("4.54609e-3")
    v["fluid_ounce_imp"] = v["gallon_imp"] / 160
    # speed (m / s)
    v["kmh"] = 1000 / v["hour"]
    v["mph"] = v["mile"] / v["hour"]
    v["mach"] = d("340.5")
    v["knot"] = v["nautical_mile"] / v["hour"]
    # temperature (K), energy (J) and power (W): a Btu warms a pound of water by a degree Fahrenheit, a calorie a gram by one
    # of Celsius
    v["zero_Celsius"] = d("273.15")
    v["degree_Fahrenheit"] = d(5) / 9
    v["calorie"] = d("4.184")
    v["calorie_IT"] = d("4.1868")
    v["erg"] = d("1e-7")
    v["Btu_th"] = v["lb"] * v["degree_Fahrenheit"] * v["calorie"] / v["gram"]
    v["Btu"] = v["lb"] * v["degree_Fahrenheit"] * v["calorie_IT"] / v["gram"]
    v["ton_TNT"] = d("1e9") * v["calorie"]
    v["hp"] = 550 * v["foot"] * v["lbf"]
    return v


def named_constants(codata):
    values = named_values(codata)
    out = []
    for line in NAMES.splitlines():
        first, others, doc = line.split("|")
        if first not in values:
            raise Wrong("%s has no definition" % first)
        exact = values.pop(first)
        value = int(exact) if first in WHOLE else float(exact)
        for name in [first] + others.split():
            row = {"module": "constants", "name": name, "doc": doc, "value": value}
            if name in ONE_CASE:
                row["one_case"] = ONE_CASE[name]
            out.append(row)
    if values:
        raise Wrong("definitions of names NAMES has not: %s" % sorted(values))
    if len({c["name"] for c in out}) != len(out):
        raise Wrong("NAMES gives a name twice")
    return out


def files(text):
    """{path: text} of the three files, from NIST's `text`."""
    with localcontext() as context:
        context.prec = DIGITS
        rows, exact = table_rows(text)
        named = named_constants(exact)
    for name, value, _, spread in rows:
        if not math.isfinite(value) or not math.isfinite(spread):
            raise Wrong("%s: %r with uncertainty %r" % (name, value, spread))
    table = {"source": "NIST, the %d CODATA recommended values of the fundamental physical constants, a work of the United States "
                       "government; written by tools/ops/gen_constants.py from %s" % (YEAR, SOURCE),
             "year": YEAR,
             "rows": [dict(zip(("name", "value", "unit", "uncertainty"), r)) for r in rows]}
    named.append({"module": "constants", "name": "physical_constants",
                  "doc": "The %d CODATA recommended values: of each constant by its name the value, the unit and the standard "
                         "uncertainty (0 where the value is exact)." % YEAR,
                  "rows": {"file": "codata/codata_2022.json", "list": "rows", "key": "name",
                           "fields": ["value", "unit", "uncertainty"]}})
    constants = {"source": "the names of scipy.constants, each worked out from its definition by tools/ops/gen_constants.py "
                           "(docs/families/constants.md)",
                 "constants": named}

    def laid(doc, key):
        head = {k: v for k, v in doc.items() if k != key}
        lines = ",\n".join("  " + json.dumps(row) for row in doc[key])
        return json.dumps(head)[:-1] + ', "%s": [\n%s\n]}\n' % (key, lines)

    lines = "".join("%s|%s|%s|%s\n" % (name, bits(value), unit, bits(spread)) for name, value, unit, spread in rows)
    return {TABLE: laid(table, "rows"), CONSTANTS: laid(constants, "constants"),
            MODULE: MODULE_HEAD % (YEAR, YEAR, len(rows), lines)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    try:
        made = files((ROOT / SOURCE).read_text(encoding="ascii"))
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
