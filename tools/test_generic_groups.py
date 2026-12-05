# SPDX-License-Identifier: Apache-2.0
"""The generic lanes' groups are the release families (lane untangle-lanes, 2026-12-02).

tools/identity_lanes/generic.py `_generic_DOOR_GROUP` names, per door, the group (and so the lanes) of every public
class; checks_generic.py reads the same table. Static checks only: nothing imports the package.
"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERIC = ROOT / "tools" / "identity_lanes" / "generic.py"
CHECKS = ROOT / "tools" / "identity_lanes" / "checks_generic.py"
INIT = ROOT / "bindings" / "mojolearn" / "__init__.py"
DECLARED = ROOT / "bindings" / "lane_tests" / "generic.json"
MECHANISMS = ("params", "attrs", "pickle", "digest")
LANE = re.compile(r'''(?:^@lane|\blane)\(\s*["']([a-z0-9][a-z0-9-]*)["']\s*\)''', re.M)


def _assigned(path, name):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return node.value
    raise AssertionError(f"{path.name} assigns no {name}")


def _table():
    node = _assigned(GENERIC, "_generic_DOOR_GROUP")
    return eval(compile(ast.Expression(node), str(GENERIC), "eval"), {"__builtins__": {}, "dict": dict})  # noqa: S307


def _groups():
    return sorted(set(_table().values()) | {"other"})


def _no_lane():
    """The mechanism x group lanes deleted because no fault arm could move them (generic.py `_generic_NO_LANE`)."""
    return set(ast.literal_eval(_assigned(GENERIC, "_generic_NO_LANE")))


def test_every_public_class_door_has_a_group():
    lazy = ast.literal_eval(_assigned(INIT, "_LAZY_NAMES"))
    table = _table()
    missing = sorted({door.lstrip(".") for name, door in lazy.items()
                      if door and name[:1].isupper() and door.lstrip(".").rpartition(".")[2] not in table})
    assert not missing, f"doors of public classes with no generic group (add them to _generic_DOOR_GROUP): {missing}"


def test_every_group_has_its_five_lanes_and_nothing_else():
    generic = set(LANE.findall(GENERIC.read_text()))
    checks = set(LANE.findall(CHECKS.read_text())) - {"check-function"}
    gone = _no_lane()
    want = {f"generic-{m}-{g}" for m in MECHANISMS for g in _groups()} - gone
    assert generic == want, (sorted(want - generic), sorted(generic - want))
    assert checks == {f"check-generic-{g}" for g in _groups()} - gone
    assert not (generic | checks) & gone


def test_checks_generic_reads_the_one_table():
    text = CHECKS.read_text()
    assert "_checks_generic_GROUPS" not in text
    assert re.search(r"def _checks_generic_module_group\(module\):[\s\S]*?return _generic_module_group\(module\)", text)


def test_each_group_but_the_catch_all_is_declared():
    declared = {k: v for k, v in json.loads(DECLARED.read_text()).items() if not k.startswith("_")}
    gone = _no_lane()
    lanes = ({f"generic-{m}-{g}" for m in MECHANISMS for g in _groups() if g != "other"} | {
        f"check-generic-{g}" for g in _groups() if g != "other"}) - gone
    assert set(declared) == lanes
    for g in _groups():
        if g == "other":
            continue
        group = [f"generic-{m}-{g}" for m in MECHANISMS] + [f"check-generic-{g}"]
        kept = [lane for lane in group if lane not in gone]
        if not kept:
            continue        # every lane of the group is deleted (verify-ships, 2026-12-02: nlme); nothing is declared
        sets = {json.dumps(declared[lane]) for lane in kept}
        assert len(sets) == 1, f"group {g}: its five lanes declare different sets {sets}"
