# SPDX-License-Identifier: Apache-2.0
"""Tests of tools/ops/gen_constants.py: NIST's table read row by row against rows worked by hand, the values it prints cut
short, the named constants against numbers worked from their definitions, what the tool refuses, and the names that differ by
letter case alone in the languages that write constants in one case.

    python3 -m pytest -q tools/tests/test_gen_constants.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
from adapter_templates import mojo_template, plan  # noqa: E402

_spec = importlib.util.spec_from_file_location("gen_constants", ROOT / "tools" / "ops" / "gen_constants.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

HEAD = "\n   2022 CODATA adjustment\n\n" + "-" * 125 + "\n"


def _row(name, value, spread, unit=""):
    return "%-60s%-25s%-25s%s\n" % (name, value, spread, unit)


def _text():
    return (ROOT / gen.SOURCE).read_text(encoding="ascii")


@pytest.fixture(scope="module")
def made():
    return gen.files(_text())


def test_rows_worked_by_hand():
    rows = gen.read_table(HEAD + _row("Boltzmann constant", "1.380 649 e-23", "(exact)", "J K^-1")
                          + _row("tau-electron mass ratio", "3477.23", "0.23")
                          + _row("electron g factor", "-2.002 319 304 360 92", "0.000 000 000 000 36")
                          + _row("Newtonian constant of gravitation", "6.674 30 e-11", "0.000 15 e-11", "m^3 kg^-1 s^-2")
                          + _row("molar gas constant", "8.314 462 618...", "(exact)", "J mol^-1 K^-1"))
    assert rows == [
        ("Boltzmann constant", Decimal("1.380649e-23"), False, None, "J K^-1"),
        ("tau-electron mass ratio", Decimal("3477.23"), False, Decimal("0.23"), ""),
        ("electron g factor", Decimal("-2.00231930436092"), False, Decimal("0.00000000000036"), ""),
        ("Newtonian constant of gravitation", Decimal("6.67430e-11"), False, Decimal("0.00015e-11"), "m^3 kg^-1 s^-2"),
        ("molar gas constant", Decimal("8.314462618"), True, None, "J mol^-1 K^-1")]


def test_the_whole_table(made):
    rows = {r["name"]: (r["value"], r["unit"], r["uncertainty"]) for r in json.loads(made[gen.TABLE])["rows"]}
    assert len(rows) == 355 and list(rows) == sorted(rows)
    assert rows["Planck constant"] == (6.62607015e-34, "J Hz^-1", 0.0)
    assert rows["Newtonian constant of gravitation"] == (6.6743e-11, "m^3 kg^-1 s^-2", 1.5e-15)
    assert rows["W to Z mass ratio"] == (0.88145, "", 0.00013)
    # cut short by NIST: k N_A = 1.380649 x 0.602214076 x 10 = 8.31446261815324 exactly; c^2 = 89875517873681764
    assert rows["molar gas constant"] == (8.31446261815324, "J mol^-1 K^-1", 0.0)
    assert rows["kilogram-joule relationship"] == (89875517873681764.0, "J", 0.0)
    # the module's line: name, value's bits, unit, uncertainty's bits
    assert "\nspeed of light in vacuum|41b1de784a000000|m s^-1|0000000000000000\n" in made[gen.MODULE]


def test_the_named_constants_by_their_definitions(made):
    named = {c["name"]: c for c in json.loads(made[gen.CONSTANTS])["constants"]}
    value = {name: c.get("value") for name, c in named.items()}
    assert value["pi"] == math.pi and value["c"] == value["speed_of_light"] == 299792458.0
    assert value["lb"] == 0.45359237          # 7000 grains of 64.79891 mg
    assert value["mile"] == 1609.344          # 5280 feet of 0.3048 m
    assert value["troy_pound"] == 0.3732417216  # 5760 grains
    assert value["acre"] == 4046.8564224      # 43560 square feet
    assert value["gallon"] == 0.003785411784  # 231 cubic inches
    assert value["lbf"] == 4.4482216152605    # 0.45359237 x 9.80665
    assert value["light_year"] == 9460730472580800.0  # 31557600 s x 299792458 m / s
    assert value["Btu"] == 1055.05585262      # 453.59237 g x 5/9 x 4.1868 J
    assert value["exbi"] == 2 ** 60 and isinstance(value["exbi"], int) and value["yobi"] == 2.0 ** 80
    assert math.isclose(value["hbar"], 6.62607015e-34 / (2 * math.pi), rel_tol=1e-15)
    assert math.isclose(value["parsec"], 149597870700 * 648000 / math.pi, rel_tol=1e-15)
    assert "value" not in named["physical_constants"] and named["g"]["one_case"] == "standard_gravity"


@pytest.mark.parametrize("old, new, why", [
    ("atomic unit of action" + " " * 39 + "1.054 571 817", "atomic unit of action" + " " * 39 + "1.054 571 818", "the formula gives"),
    ("2022 CODATA adjustment", "2018 CODATA adjustment", "does not say it is the 2022"),
    ("molar Planck constant    ", "molar Planck constant x  ", "no formula"),
    ("Avogadro constant    ", "Avogadro's number    ", "lacks 'Avogadro constant'"),
    ("960.920 48               0.000 23\n", "960.920 48               ...\n", "is no number")])
def test_a_table_that_is_not_right_is_refused(old, new, why):
    text = _text()
    assert text.count(old) == 1
    with pytest.raises(gen.Wrong, match=why):
        gen.files(text.replace(old, new))


def test_two_names_that_differ_by_case_alone_are_two_in_mojo():
    plans = [plan.constant_plan({"module": "constants", "name": n, "value": 1.0, "doc": "", **more})
             for n, more in (("g", {"one_case": "standard_gravity"}), ("G", {}))]
    assert [mojo_template.constant_name(c) for c in plans] == ["CONSTANTS_STANDARD_GRAVITY", "CONSTANTS_G"]
    assert mojo_template.constant_renamed(plans[0]) and not mojo_template.constant_renamed(plans[1])
