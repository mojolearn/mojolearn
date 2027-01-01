# SPDX-License-Identifier: Apache-2.0
"""lane w1371 (2026-12-31): the resident store's operation numbers are leaves, and core/transport_abi.mojo, which every
library compiles, is frozen (its note "A NEW OPERATION IS A LEAF"). Static pins over the tree, so that the hub fails here
first when it comes back: a number appended to the frozen file, a number given twice or skipped, a leaf that imports, an
operation with no shape in its store's schema, a caller that still takes a leaf's number from the frozen file.
tools/ops/check_hand_numbers.py (TABLES XP_DEV_OPERATION_END) holds the count and the distinct values in the merge check;
tools/ops/untangle_demo.py scenario device_op measures what a new operation rebuilds. Reads source text only.

    python3 -m pytest -q tools/tests/test_xp_dev_numbers.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "src" / "core"
FROZEN = CORE / "transport_abi.mojo"
COUNT = CORE / "xp_dev_count.mojo"
SCHEMA = ROOT / "src" / "x_prep" / "store_transport_schema.mojo"
DISPATCH = ROOT / "src" / "x_prep" / "store_transport_device.mojo"

#: an operation's definition: `comptime XP_<NAME> = <n>` (XP_OP_COUNT, the frozen word, and the count leaf's name are none)
OP_RE = re.compile(r"^comptime (XP_(?:RUN(?:_[A-Z]+)?|MAXABS_FIT_DIRECT|DEV_(?!OPERATION_END\b)[A-Z0-9_]+))\s*=\s*(\d+)\b", re.M)
#: the transport's own operations, frozen: what core/transport_abi.mojo defines, and nothing is added to it
OWN = {"XP_RUN": 0, "XP_RUN_SCRATCH": 1, "XP_RUN_OUT": 2, "XP_RUN_RANGES": 3, "XP_DEV_PUT": 4, "XP_DEV_FREE": 5,
       "XP_DEV_TAKE_ROWS": 6, "XP_DEV_LIVE": 7, "XP_DEV_READ": 8, "XP_MAXABS_FIT_DIRECT": 9, "XP_DEV_CREATE": 10,
       "XP_DEV_WRITE": 11, "XP_DEV_FINITE": 12, "XP_DEV_COLUMNS": 13, "XP_DEV_ADOPT": 20}
#: the word a store and its callers agree on (core/entry_table.mojo `entry_ref_word`): frozen with the file
FROZEN_WORD = 47
#: the one operation whose dispatch row the switch adds (tools/ops/abi_split_apply.py; core/xp_dev_door.mojo's note)
DOOR = "XP_DEV_DOOR"


def _leaves():
    return sorted(p for p in CORE.glob("xp_dev_*.mojo") if p != COUNT)


def _code(text):
    """TEXT without its module docstring and its comments (an import or a number said in a note is no code)."""
    parts = text.split('"""')
    body = "".join(parts[2:]) if len(parts) >= 3 else text
    return "\n".join(line.split("#", 1)[0] for line in body.split("\n"))


def _ops(path):
    return {name: int(n) for name, n in OP_RE.findall(_code(path.read_text()))}


def _all():
    found = {}
    for path in [FROZEN] + _leaves():
        for name, n in _ops(path).items():
            assert name not in found, "%s is defined twice (%s)" % (name, path.name)
            found[name] = (n, path.name)
    return found


def test_the_frozen_file_holds_the_transports_own_operations_and_no_other():
    assert _ops(FROZEN) == OWN, "core/transport_abi.mojo is frozen: a new operation is a leaf, core/xp_dev_<topic>.mojo"
    text = _code(FROZEN.read_text())
    assert re.search(r"^comptime XP_OP_COUNT = %d$" % FROZEN_WORD, text, re.M), "XP_OP_COUNT is frozen at %d" % FROZEN_WORD
    assert "import" not in text, "core/transport_abi.mojo imports nothing (no leaf: every library would compile it)"


def test_every_number_is_given_once_and_none_is_skipped():
    found = _all()
    by_number = {}
    for name, (n, where) in found.items():
        assert n not in by_number, "number %d is %s and %s" % (n, by_number.get(n), name)
        by_number[n] = name
    end = int(re.search(r"^comptime XP_DEV_OPERATION_END = (\d+)$", COUNT.read_text(), re.M).group(1))
    assert sorted(by_number) == list(range(end)), "the numbers 0 .. %d, each once: missing %s, beyond %s" % (
        end - 1, sorted(set(range(end)) - set(by_number)), sorted(n for n in by_number if n >= end))


def test_a_leaf_imports_nothing_and_no_library_imports_the_count():
    for path in _leaves() + [COUNT]:
        assert not re.search(r"^\s*(from|import)\s", _code(path.read_text()), re.M), "%s imports: a leaf imports nothing" % path.name
    users = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.mojo")
             if "core.xp_dev_count" in p.read_text(errors="replace")]
    assert users == [], "core/xp_dev_count.mojo is imported (raising it would rebuild the importer): %s" % users


def test_every_operation_has_its_shape_and_its_dispatch_row():
    found = _all()
    frozen, schema, dispatch = FROZEN.read_text(), SCHEMA.read_text(), DISPATCH.read_text()
    for name in OWN:
        assert "    if op == %s:\n        return (" % name in frozen, "%s has no row in xp_schema" % name
    for name in sorted(set(found) - set(OWN)):
        assert "    if op == %s:\n        return (" % name in schema, "%s has no row in xp_dev_schema" % name
        assert ("    if op == %s:\n        return (" % name) not in frozen, "%s has a row in the frozen file" % name
        if name != DOOR or "device_door(" in dispatch:
            assert "    if op == %s:\n" % name in dispatch, "%s has no row in the store's dispatch" % name
    # the store's entries validate with the store's schema (the transport's own validation passes a leaf's number on)
    for rel in ("store_transport_device.mojo", "transport_device.mojo"):
        text = (ROOT / "src" / "x_prep" / rel).read_text()
        assert "xp_dev_validate_call(operation, na, np, nf, result)" in text and "xp_validate_call(" not in _code(text), rel


def test_no_file_takes_a_leafs_number_from_the_frozen_file():
    own = set(OWN) | {"XP_OP_COUNT", "XP_TRANSPORT_ABI", "xp_schema", "xp_takes", "xp_validate_call", "xp_vendor_word"}
    bad = []
    for path in (ROOT / "src").rglob("*.mojo"):
        text = path.read_text(errors="replace")
        if "core.transport_abi import" not in text:
            continue
        for listed in re.findall(r"^[ \t]*from core\.transport_abi import\s*(\([^)]*\)|[^\n]*)", text, re.M):
            names = re.findall(r"[A-Za-z_]\w*", re.sub(r"#[^\n]*", "", listed))
            bad += ["%s: %s" % (path.relative_to(ROOT).as_posix(), n) for n in names if n not in own and n != "as"]
    assert bad == [], "taken from core/transport_abi.mojo, which does not define it: %s" % bad
