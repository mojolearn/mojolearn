#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE VERIFY'S DATA FILES (lane w591-verify-untangle, 2026-12-21; AGENTS.md part 5 "Compilation and verification are
untangled"): the verify's index and its tables are DATA the front reads at run time, never code compiled into a
product library. Before, every family unit compiled its generated table (core/verify_table_<unit>.mojo) and the front
the index (core/verify_table.mojo) and the fixtures (core/verify_fixtures.mojo), so adding one verify test rebuilt
the unit and the front and made every native check of both stale.

This module is the ONE Python reader and writer of the format; core/verify_data.mojo is the one Mojo reader.
tools/ops/gen_verify_table.py writes the files, tools/ops/capi_split.py `verify_keys` (the verify row keys),
tools/ops/verdict_table.py, tools/release_changed.py, tools/ops/core_verify_merge.py and tools/ops/core_verify_column.sh
read them through here. Stdlib only, nothing compiled.

WHERE. The package's models directory (python_capi/mojolearn_capi/models/ in the checkout, mojolearn/models in the
wheel, models/ beside lib/ in the native archive and the MATLAB toolbox): the core finds it as it finds the packaged
models (core/verify_scratch.mojo `verify_models_path`), and tools/ops/capi_wheel.py PACKAGE_DATA ships every file
`packaged_names` lists, so `python -m mojolearn verify` and every language's verify read them from the INSTALLED
package.
    verify_index.rows          the index: the lanes in lane order (names, each lane's table and number there, its
                               reference, family, rider owner, quick word, and the lane its digest is compared with:
                               "twins", which the keys read and the core does not), the units, the coverage listing, the
                               conformance fixtures and every table file's sha256
    verify_table_<unit>.rows   one per unit that holds lanes: the decoder layout, the lane count, the names its lanes
                               reach (the verify row key's reach), the pools and the packed rows

THE FORMAT (version 3; version 1 had no schema word, version 2 two digits for a lane's table: `place_word`). One ASCII header
line, then the body:
    MOJOLEARN-VERIFY-DATA 3 <kind> <name> <schema> <sha256 of the body, 64 lowercase hex>\\n
    body: entries, each "<tag> <byte count>\\n" then that many bytes then "\\n"
<kind> is "index" or "table", <name> "index" or the unit, <schema> the schema hash the file was generated for (the
library's SCHEMA_HASH: core/member_schema_hash.mojo). Tags are lower-case words; a tag may repeat ("pool", "row",
"fixture": in order). The reader refuses, in words, a file whose header, sha256 or entries do not read; the core also
refuses, naming both sides, a file of another format version or another schema, a table under another unit's name,
a table whose sha256 is not the one the index lists, a layout that is not its decoder's, and in a SEALED release an
index whose sha256 is not the one the release compiled in (core/verify_seal.mojo VERIFY_DATA_SEAL; module note THE
SEAL in core/verify_data.mojo).
"""
from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "python_capi" / "mojolearn_capi" / "models"
MAGIC = b"MOJOLEARN-VERIFY-DATA"
VERSION = 3
#: the index's "places" entry, per lane: the digits of its table and of its number in that table (`place_word`, `index_of`;
#: core/verify_data.mojo _PLACE_TABLE, _PLACE_AT)
TABLE_DIGITS = 4
AT_DIGITS = 5
PLACE_WIDTH = TABLE_DIGITS + AT_DIGITS
INDEX_NAME = "verify_index.rows"
TABLE_NAME = "verify_table_%s.rows"
#: the package-data path of a file (tools/ops/capi_wheel.py PACKAGE_DATA: relative to the package's directory)
PACKAGE_DIR = "models/"
_TAG = re.compile(rb"[a-z_]+")


class DataError(Exception):
    """A verify data file that does not read (its words name the file and what is wrong)."""


def table_name(unit: str) -> str:
    return TABLE_NAME % unit


def place_word(table: int, at: int) -> str:
    """One lane's word of the index's "places" entry: its table and its number there, each in its own digits; refused when
    either does not fit (a word one digit longer would move every later lane's)."""
    for value, digits, what in ((table, TABLE_DIGITS, "table"), (at, AT_DIGITS, "number in its table")):
        if not 0 <= value < 10 ** digits:
            raise DataError("verify data: a lane's %s is %d; the index holds %d digits of it" % (what, value, digits))
    return "%0*d%0*d" % (TABLE_DIGITS, table, AT_DIGITS, at)


def encode(kind: str, name: str, entries, schema: int = 0) -> bytes:
    """A file's bytes from [(tag, bytes or str)] in order, generated for SCHEMA (the schema hash)."""
    body = bytearray()
    for tag, value in entries:
        if not _TAG.fullmatch(tag.encode()):
            raise DataError("verify data: the tag %r is not a lower-case word" % tag)
        raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
        body += b"%s %d\n" % (tag.encode(), len(raw)) + raw + b"\n"
    head = b"%s %d %s %s %d %s\n" % (MAGIC, VERSION, kind.encode(), name.encode(), int(schema),
                                     hashlib.sha256(bytes(body)).hexdigest().encode())
    return head + bytes(body)


def body_sha(data: bytes) -> str:
    """The sha256 a file's header states for its body (what the index lists for a table)."""
    return decode(data, "-")[2]


def header_schema(data: bytes) -> int:
    """The schema hash a file's header says it was generated for (after `decode` accepted it)."""
    return int(data[:data.find(b"\n")].split(b" ")[4])


def decode(data: bytes, where: str):
    """(kind, name, sha256, [(tag, bytes)]) of a file's bytes; DataError in words when it does not read."""
    end = data.find(b"\n")
    if end < 0:
        raise DataError("verify data %s: no header line" % where)
    words = data[:end].split(b" ")
    if len(words) < 2 or words[0] != MAGIC:
        raise DataError("verify data %s: the header is not '%s %d <kind> <name> <schema> <sha256>'" % (
            where, MAGIC.decode(), VERSION))
    if words[1] != str(VERSION).encode():
        raise DataError("verify data %s: of format version %s; these tools read version %d" % (
            where, words[1].decode(errors="replace"), VERSION))
    if len(words) != 6 or not words[4].isdigit():
        raise DataError("verify data %s: the header is not '%s %d <kind> <name> <schema> <sha256>'" % (
            where, MAGIC.decode(), VERSION))
    body = data[end + 1:]
    sha = words[5].decode()
    if hashlib.sha256(body).hexdigest() != sha:
        raise DataError("verify data %s: its body's sha256 is not the one its header states (the file was altered "
                        "or cut short)" % where)
    entries, at = [], 0
    while at < len(body):
        nl = body.find(b"\n", at)
        head = body[at:nl].split(b" ") if nl >= 0 else []
        if len(head) != 2 or not _TAG.fullmatch(head[0]) or not head[1].isdigit():
            raise DataError("verify data %s: an entry header at byte %d does not read" % (where, at))
        n = int(head[1])
        start = nl + 1
        if start + n + 1 > len(body) or body[start + n:start + n + 1] != b"\n":
            raise DataError("verify data %s: the entry '%s' at byte %d runs past the file" % (
                where, head[0].decode(), at))
        entries.append((head[0].decode(), body[start:start + n]))
        at = start + n + 1
    return words[2].decode(), words[3].decode(), sha, entries


def read(path: Path):
    """decode() of the file at PATH."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise DataError("verify data %s: %s" % (path, e))
    return decode(data, str(path))


def one(entries, tag: str, where: str) -> bytes:
    found = [v for t, v in entries if t == tag]
    if len(found) != 1:
        raise DataError("verify data %s: %d '%s' entries (one expected)" % (where, len(found), tag))
    return found[0]


def lines(raw: bytes) -> list[str]:
    text = raw.decode("utf-8")
    return text.split("\n") if text else []


# ---- the index and the tables as the tools read them

def index(models: Path = MODELS) -> dict:
    """The index's fields as Python values: schema, layout, lanes, estimators, names, tables (units in table order),
    library, places [(table, at)], references [str or ""], families [int or -1], owners [int or -1], twins [int or -1]
    (None in an index without the entry), shared_calls [int or -1] (the same), quick [bool], table_sha {unit: sha256},
    fixtures [bytes] and models (the directory read, where `fixture_reads` finds the tables)."""
    path = Path(models) / INDEX_NAME
    try:
        data = path.read_bytes()
    except OSError as e:
        raise DataError("verify data %s: %s" % (path, e))
    return dict(index_of(data, str(path)), models=Path(models))


def index_of(data: bytes, where: str) -> dict:
    """`index` of the index file's BYTES (read from a commit by tools/ops/verdict_table.py `verify_part`)."""
    kind, _name, sha, entries = decode(data, where)
    path = where
    if kind != "index":
        raise DataError("verify data %s: kind %s, not index" % (path, kind))
    n = int(one(entries, "lanes", where))
    places = one(entries, "places", where).decode()
    refs = one(entries, "references", where).decode()
    fams = one(entries, "families", where).decode()
    owners = one(entries, "owners", where).decode()
    quick = one(entries, "quick", where).decode()
    if len(places) != PLACE_WIDTH * n:
        raise DataError("verify data %s: 'places' holds %d bytes, not %d for each of %d lanes" % (
            path, len(places), PLACE_WIDTH, n))

    twins = [v.decode() for t, v in entries if t == "twins"]  # (an index written before the entry has none)
    shared = [v.decode() for t, v in entries if t == "shared_calls"]  # (lane w1429; nor of this one)

    def digits(text, k, w):
        word = text[k * w:(k + 1) * w]
        return int(word) if word.isdigit() else -1
    out = {
        "sha": sha,
        "schema": int(one(entries, "schema", where)), "layout": int(one(entries, "layout", where)),
        "lanes": n, "estimators": int(one(entries, "estimators", where)),
        "names": lines(one(entries, "names", where)), "tables": lines(one(entries, "tables", where)),
        "library": lines(one(entries, "library", where)),
        "places": [(int(places[p:p + TABLE_DIGITS]), int(places[p + TABLE_DIGITS:p + PLACE_WIDTH]))
                   for p in range(0, PLACE_WIDTH * n, PLACE_WIDTH)],
        "references": [("" if refs[64 * k] == "-" else refs[64 * k:64 * k + 64]) for k in range(n)],
        "families": [digits(fams, k, 3) for k in range(n)],
        "owners": [digits(owners, k, 5) for k in range(n)],
        "twins": [digits(twins[0], k, 5) for k in range(n)] if len(twins) == 1 and len(twins[0]) == 5 * n else None,
        "shared_calls": [digits(shared[0], k, 5) for k in range(n)] if len(shared) == 1 and len(shared[0]) == 5 * n
        else None,
        "quick": [quick[k:k + 1] == "1" for k in range(n)],
        "table_sha": dict(line.split(" ", 1) for line in lines(one(entries, "table_sha", where))),
        "fixtures": [v for t, v in entries if t == "fixture"],
    }
    if len(out["names"]) != n:
        raise DataError("verify data %s: %d names for %d lanes" % (path, len(out["names"]), n))
    return out


def table(unit: str, models: Path = MODELS) -> dict:
    """A unit's table: sha (its body's), layout, lanes (its count), reach [names], pools, rows [(group, bytes)]."""
    path = Path(models) / table_name(unit)
    try:
        data = path.read_bytes()
    except OSError as e:
        raise DataError("verify data %s: %s" % (path, e))
    return table_of(data, unit, str(path))


def table_of(data: bytes, unit: str, where: str) -> dict:
    """`table` of a table file's BYTES (read from a commit by tools/ops/verdict_table.py `verify_part`)."""
    kind, name, sha, entries = decode(data, where)
    path = where
    if kind != "table" or name != unit:
        raise DataError("verify data %s: kind %s of %s, not the table of %s" % (path, kind, name, unit))
    rows = []
    for t, v in entries:
        if t == "row":
            nl = v.find(b"\n")
            rows.append((int(v[:nl]), v[nl + 1:]))
    return {"sha": sha, "layout": int(one(entries, "layout", where)), "lanes": int(one(entries, "lanes", where)),
            "reach": lines(one(entries, "reach", where)), "pools": [v for t, v in entries if t == "pool"],
            "rows": rows}


def unit_lanes(models: Path = MODELS) -> dict[str, list[str]]:
    """{unit: its lanes' names, in lane order} from the index (every lane in exactly one table)."""
    ix = index(models)
    out = {u: [] for u in ix["tables"]}
    for k, (t, _at) in enumerate(ix["places"]):
        out[ix["tables"][t]].append(ix["names"][k])
    return out


def _owner_words(ix: dict, k: int) -> str:
    """Lane K's rider owner by name, "-" none; for a rider of a shared prefix of calls "<owner>@<how many calls>" (lane
    w1429: the index's "shared_calls", which says what of the owner's run the rider's verdict was made on)."""
    owner, shared = ix["owners"][k], ix.get("shared_calls")
    if owner < 0:
        return "-"
    return ix["names"][owner] + ("@%d" % shared[k] if shared is not None and shared[k] >= 0 else "")


def unit_slice(ix: dict, unit: str) -> bytes:
    """THE INDEX'S PART OF ONE UNIT (the verify row key, tools/ops/capi_split.py `verify_keys`): per lane of the unit's
    table, in its table order, its name, number there, kind (estimator or function), family, rider owner (by NAME:
    a lane number moves when a lane is added before it), quick word and reference (the word the run compares with, which
    for a test held to another test's reference is in that test's file, not in the unit's own); then the tests of other
    units its tests are compared with (`twins_elsewhere`), each by its row; then the fixtures its tests read, each by its
    number and the sha256 of its values (`fixture_reads`: THE FIXTURES PER UNIT below; the number too, because the rows
    say numbers: two fixtures that change places are another input). A test added to another unit moves none of it, nor
    does a fixture no test of this unit names. The unit's references file is keyed beside this, and what every unit
    could read by `fixtures_sha`."""
    if unit not in ix["tables"]:
        return b"-"
    t = ix["tables"].index(unit)
    out = []
    for k, (tk, at) in enumerate(ix["places"]):
        if tk != t:
            continue
        out.append("%d\t%s\t%d\t%d\t%s\t%d\t%s" % (at, ix["names"][k], 0 if k < ix["estimators"] else 1,
                                                    ix["families"][k], _owner_words(ix, k),
                                                    1 if ix["quick"][k] else 0, ix["references"][k] or "-"))
    out.sort()
    beside = twins_elsewhere(ix, unit)
    if beside is None:  # not known: every table, and the index's words of every test
        out += ["table\t%s\t%s" % row for row in sorted(ix["table_sha"].items())] + [_index_line(ix)]
    for k in sorted(beside or (), key=lambda k: ix["names"][k]):
        # (lane w1429: its row with the pool's references written out, as `test_parts` holds one: a table has one pool, so the
        # pool's own sha256 would move with every test added beside the twin)
        held = _held_row(ix, k)
        cells = row_cells(*held) if held else None
        theirs = ix["tables"][ix["places"][k][0]]
        out.append("twin\t%s\t%s\t%s" % (theirs, ix["names"][k], hashlib.sha256(cells[0]).hexdigest() if cells else
                                         "table " + ix["table_sha"].get(theirs, "-")))
    out += ["fixture\t%d\t%s" % (which, hashlib.sha256(ix["fixtures"][which]).hexdigest())
            for which in sorted(fixture_reads(ix).get(unit, ()))]
    return "\n".join([KEY_FORM] + out).encode()


# ---- THE FIXTURES PER UNIT (lane w1111, 2026-12-29; docs/ARCHITECTURE.md: "Change one fixture: only the groups that
# read it invalidated"). Until then one hash over every conformance fixture was in every unit's row key.
#
# WHAT A TEST READS. The core reads a fixture at one place, `verify_fixture(lane.fixture)` (core/verify_run.mojo: the
# lane's own fit, a make's, a make call's), and `lane.fixture` is a word of the lane's packed row: the last but one of
# VerifyLane's constructor words (LANE_WORDS; tools/ops/gen_verify_table.py LANE_CTORS, core/verify_lane_decode.mojo
# `_lane`). So the fixture a test names is READ FROM ITS ROW, the bytes the run decodes, never from a list kept by hand.
# A function lane's row says 0 whether or not its calls read a fixture: it is taken at its word (one more, not one
# fewer). A rider runs on its owner's fit, so it also reads its owner's.
#
# A TEST COMPARED WITH ANOTHER (audit w1111a). A row's `same_as` names a test whose digest this one must give, and the
# core runs that one for the comparison when it is outside the selection (core/core_verify.mojo `_same_as_pass`): the
# verdict then depends on the other test's row and fixture too, and the other test may lie in another unit's table. The
# index's "twins" entry says each test's (tools/ops/gen_verify_table.py `index_data`), a unit's slice holds the rows of
# the ones of other units, and the names such a test reaches are in the table's own reach entry (`twins_of_tables`
# there), so the product code it runs is in the key as well.
#
# A TEST THAT RUNS OTHER TESTS (audit w1114a). The verify's own functions (`verification.*`, `conformance_*`) are tested too,
# and a call of one can run tests of any unit: identity.w1076a.cross-check-two-tests names two scaler tests of another unit
# and its verdict is theirs, on two libraries. The names stand in the row, as one text or a comma list, so they are READ
# FROM THE ROW (`_runs_tests`) and held like a twin: their rows, their fits, their own twins, their fixtures. A call of the
# verify that names none runs or reads an unknown lot of them: every table, every fixture and the index's words, unless
# the function is one that runs no test (RUNS_NO_TEST).
#
# WHAT ELSE A TEST READS, and where the key holds it: a file the test carries, the seed and shape of an array made at run
# time, a fixture's column laid out as a call's array: in the packed row, so in the table's sha256; the code that makes
# the array: in the front's closure; a fixture written from another fixture (tools/ops/gen_member_schema.py `fixtures`):
# by its own values, which the generator wrote out; a scratch file: written by the test itself.
#
# WHEN IN DOUBT, IN MORE KEYS. A fixture no row names is in EVERY unit's key (`fixtures_sha`), and so is every other
# file of the models directory (`shared_files`: the packaged models and the Sobol' numbers, opened by code). A unit with
# one row that does not read (no table file, another layout, a name that is not the index's, an owner or a twin that is
# no test) holds every fixture; so does every unit of an index without the "twins" entry. An index read from bytes alone,
# with no tables beside it, puts every fixture in every key.

#: the form of the two parts below, first in each: raised with any change of what they hold, so that a key of an older
#: form is never equal to one of this (audit w1111a). Form 1 (no word) held every fixture in every unit's key; form 2 held a
#: twin's row and the whole of its pool (lane w1429)
KEY_FORM = "mojolearn.verify-unit-data.v3"

#: the cells of a packed VerifyLane row after its layout stamp: name, kind, expected, gpu_only, fixture, fit form (s
#: text, i int, b flag). tools/ops/gen_verify_table.py LANE_CTORS["VerifyLane"], held equal by the tool test
LANE_WORDS = "sisbii"


def _row_fixture(row: bytes, pool: bytes, layout: int, name: str):
    """The fixture number the packed row ROW of the lane NAME says, None when the row does not read as that lane's."""
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import packed_rows  # tools/ops (the format's one Python reader; stdlib only)
    r = packed_rows.Reader(row, pool)
    try:
        if r.next_int() != layout or r.next_text() != name:
            return None
        r.next_int()   # kind
        r.next_text()  # expected
        r.next_flag()  # gpu_only
        return r.next_int()
    except (packed_rows.PackedError, UnicodeDecodeError):
        return None


def _tables(ix: dict) -> dict | None:
    """{unit: `table`'s value, None for one that does not read} of the tables beside the index IX, read once and kept in
    it as "table_data", or those a caller put there (tools/ops/verdict_table.py `verify_part`: a commit's); None for an
    index with neither."""
    if ix.get("table_data") is None and ix.get("models") is not None:
        ix["table_data"] = {}
        for u in ix["tables"]:
            try:
                ix["table_data"][u] = table(u, ix["models"])
            except DataError:
                ix["table_data"][u] = None
    return ix.get("table_data")


def _held_row(ix: dict, k: int) -> tuple[bytes, bytes] | None:
    """(the packed row, its pool) of lane K, None when its table is not at hand or holds no such row."""
    t, at = ix["places"][k]
    held = (_tables(ix) or {}).get(ix["tables"][t]) if t < len(ix["tables"]) else None
    if held is None or at >= len(held["rows"]) or held["rows"][at][0] >= len(held["pools"]):
        return None
    group, row = held["rows"][at]
    return row, held["pools"][group]


#: a text that names a function of the verify itself, and the same as a packed text cell (section note A TEST THAT RUNS OTHER
#: TESTS); the schema's functions that run a test are all of this form (tools/tests/test_verify_parts.py)
_ASKS = re.compile(r"(?:verification\.|conformance_)\w+")
_ASKS_CELL = re.compile(rb"s\d+:(?:verification\.|conformance_)")
#: those that run no test: they read documents or a model file they are given, or say what the library and its tables are
#: (core/verify_documents.mojo, core/verify_conformance.mojo, recipe/check_model_entry.mojo; the tool test holds each body
#: to it), or run a saved model file and none of the verify's tests (`verification.model`, autograd/model_verify_entry.mojo).
#: `verification.show_paths` is one when it is given a document ("from_doc")
#: (lane w1415) nor do a recipe's run and the language model captures: they fit or generate by their own bodies
RUNS_NO_TEST = frozenset((
    "verification.compare", "verification.commitment", "verification.install_reference", "verification.report",
    "verification.env", "verification.check_model", "verification.model", "verification.recipe", "verification.generation",
    "verification.causal_lm", "conformance_diff", "conformance_validate"))
#: (lane w1415) {a command of one family: the prefix of the tests it runs, the classes whose own tests it runs beside them}
#: (core/verify_profiles.mojo `verify_graph`, `verify_program_profile`; the tool test reads both there)
PROFILES = {"verification.graph": ("graph.", ("Session", "Program")),
            "verification.distributed_program": ("distributed.", ("DistributedProgram",)),
            "verification.partitioned_program": ("partitioned.", ("PartitionedProgram",))}
#: (lane w1415) those that read every test's input bytes and run none. What a test states of such a call is of the tests that
#: the document it hands over names, in quotes: theirs are the inputs its verdict is of
READS_INPUTS = frozenset(("verification.check_fixture", "conformance_export"))
_QUOTED = re.compile(r'"([^"\n]+)"')


def _runs_tests(ix: dict, k: int) -> list[int] | None:
    """The other lanes that lane K's calls of the verify's own functions name (section note A TEST THAT RUNS OTHER TESTS);
    [] for a lane that calls none; None when they could run any."""
    words = _lane_words(ix, k)
    asked = {x for x in words[1] if _ASKS.fullmatch(x)} if words is not None else set()
    if not asked:   # (a row that does not read is in doubt by itself: `test_parts`, `fixture_reads`)
        return []
    if "lane_at" not in ix:
        ix["lane_at"] = {name: j for j, name in enumerate(ix["names"])}
    at, named = ix["lane_at"], set()
    for text in set(words[1]) - asked:   # (a function's own lane is named by its path)
        items = [x.strip() for x in text.split(",")]
        if all(x in at for x in items):
            named |= {at[x] for x in items}
    for path in asked & set(PROFILES):
        prefix, own = PROFILES[path]
        named |= {j for j, name in enumerate(ix["names"]) if name.startswith(prefix) or name in own}
    if "verification.lanes" in asked and "profile" in words[1]:   # (the tests of a prefix: a text with a dot that begins some)
        begins = tuple(x for x in set(words[1]) - asked if "." in x)
        named |= {j for j, name in enumerate(ix["names"]) if begins and name.startswith(begins)}
    if asked & READS_INPUTS:
        named |= {at[x] for text in words[1] for x in _QUOTED.findall(text) if x in at}
    named.discard(k)   # (its own name)
    if named:
        return sorted(named)
    quiet = RUNS_NO_TEST | ({"verification.show_paths"} if "from_doc" in words[1] else set())
    return [] if asked <= quiet else None


def _runs_elsewhere(ix: dict, unit: str) -> frozenset | None:
    """The lanes UNIT's tests run through the verify's own functions, each with its fit and its twins; None when they could
    be any. A unit whose table names no such function (one search of its bytes) has none. Kept in the index."""
    kept = ix.setdefault("runs", {})
    if unit not in kept:
        held, out = (_tables(ix) or {}).get(unit), set()
        if held is not None and any(_ASKS_CELL.search(x) for x in held["pools"] + [row for _group, row in held["rows"]]):
            t = ix["tables"].index(unit)
            for k in [k for k, (tk, _at) in enumerate(ix["places"]) if tk == t]:
                named = _runs_tests(ix, k)
                closed = [_compared(ix, j) for j in named] if named is not None else [None]
                if any(of_it is None for of_it in closed):
                    out = None
                    break
                out.update(j for of_it in closed for j in of_it)
        kept[unit] = None if out is None else frozenset(out)
    return kept[unit]


def _index_line(ix: dict) -> str:
    """The index's words of every test: its name, its reference, its owner (`_owner_words`)."""
    if "index_line" not in ix:
        ix["index_line"] = "index\t" + hashlib.sha256("\n".join("%s %s %s" % (
            name, ix["references"][k], _owner_words(ix, k)) for k, name in enumerate(ix["names"])).encode()).hexdigest()
    return ix["index_line"]


def twins_elsewhere(ix: dict, unit: str) -> frozenset | None:
    """The lanes of other units that UNIT's tests are compared with or run (section notes A TEST COMPARED WITH ANOTHER, A TEST
    THAT RUNS OTHER TESTS); None when the index does not say, or names a lane it does not hold."""
    twins = ix.get("twins")
    if twins is None:
        return None
    runs = _runs_elsewhere(ix, unit)
    if runs is None:
        return None
    out = {k for k in runs if ix["places"][k][0] >= len(ix["tables"]) or ix["tables"][ix["places"][k][0]] != unit}
    if any(ix["places"][k][0] >= len(ix["tables"]) for k in out):
        return None
    for k, (t, _at) in enumerate(ix["places"]):
        if t < len(ix["tables"]) and ix["tables"][t] == unit and twins[k] >= 0:
            if twins[k] >= len(ix["places"]) or ix["places"][twins[k]][0] >= len(ix["tables"]):
                return None
            if ix["places"][twins[k]][0] != t:
                out.add(twins[k])
    return frozenset(out)


def fixture_reads(ix: dict) -> dict[str, frozenset]:
    """{unit: the numbers of the fixtures its tests read} (section note), from the rows of the tables beside the index
    IX (`_tables`; kept in it, with "named", the fixtures any row names). {} for an index with no table at hand."""
    if "reads" in ix:
        return ix["reads"]
    if _tables(ix) is None:
        ix["reads"], ix["named"] = {}, frozenset()
        return ix["reads"]
    every = frozenset(range(len(ix["fixtures"])))
    said = []
    for k, name in enumerate(ix["names"]):
        held = _held_row(ix, k)
        which = _row_fixture(*held, ix["layout"], name) if held else None
        said.append(which if which in every else None)
    twins = ix.get("twins")
    reads = {u: set() for u in ix["tables"]}
    for k, (t, _at) in enumerate(ix["places"]):
        if t >= len(ix["tables"]):
            continue
        for lane in (k, ix["owners"][k], twins[k] if twins is not None else len(said)):
            if lane >= 0:  # (-1: no owner, no twin)
                which = said[lane] if lane < len(said) else None
                reads[ix["tables"][t]] |= every if which is None else {which}
    for u in reads:   # (audit w1114a: A TEST THAT RUNS OTHER TESTS)
        runs = _runs_elsewhere(ix, u)
        for lane in runs if runs is not None else [None]:
            which = said[lane] if lane is not None else None
            reads[u] |= every if which is None else {which}
    ix["reads"] = {u: frozenset(v) for u, v in reads.items()}
    # the fixtures a row really named: a unit whose rows do not read holds every fixture, and names none for the others
    ix["named"] = frozenset(which for which in said if which is not None)
    return ix["reads"]


# ---- THE DATA PER TEST (lane w1114, 2026-12-29; docs/ARCHITECTURE.md: "a change is reverified only where its result could
# have been affected"). A unit's slice above says whether ANY of its tests reads something that moved; `test_parts` says it
# for each test alone, so that the tests of a changed unit whose own data did not move can keep their verdicts
# (tools/release_changed.py THE TESTS OF A CHANGED UNIT).
#
# WHAT A TEST'S PART HOLDS: for the test and every test that runs on its fit (its owner and the owner's riders: one run
# answers them all, core/verify_run.mojo THE RIDERS, so they key on each other), for the one its digest is compared with
# (its twin, with that one's own fit) and for those it runs by name (A TEST THAT RUNS OTHER TESTS above): the name, unit, kind,
# family, owner, quick word, the reference in the index, the packed row, and the fixture the row names, by number and values;
# its own reference in its unit's references file; then what every test holds (`fixtures_sha`). What the RUN reads and is no
# test's data (the code that judges, that makes an array) is the front's.
#
# NOT ITS PLACE. A test's number in the table and the offsets of its row's texts in the group's pool move when a test is
# added before it, and nothing of the run reads either: the row is read with every pool reference written out (`row_cells`).
#
# WHY A TEST'S VERDICT DOES NOT DEPEND ON THE OTHERS IT RAN BESIDE, so that a run of some of a unit's tests answers what a run
# of all would. What a verify process keeps between two tests, each with where it is reset or why no answer reads it (the
# tool test holds each to its source):
#   the default random sequence   a test that may draw is given a new one, the caller's put back (core/verify_run.mojo
#                                 `_lane_digest_run`; core/default_stream.mojo VERIFY)
#   the default numeric profile   put back after a test that sets it (`_settings_put_back`); the training default has one
#                                 value a caller may set. set_numeric_mode and set_config answer and keep nothing
#   the thread's resident scope   put back, and a test that leaves one open is refused (`_settings_put_back`)
#   the two-rank word             cleared on every path of the multi-driver check (`_multi_driver_check`)
#   the record of device plans    its one test asks twice and judges the second answer, which the first has cleared
#   the activity record           begun and ended around one test, and only in a run that asks for it (no column's)
#   the last refusal's text       a thread's; a refusal is read right after the call that made it
#   the packaged models read      kept only when the file's digest is the pinned one, and handed over as those bytes
#   the verify's index, tables    read once, never written
#   caches (schema words, plans, native entries, contexts, pools of device and staging memory, resident copies of
#   weights and inputs)           a hit is keyed by all that decides the answer; a pool hands out memory whose bytes no
#                                 answer may read. A fault here is an answer that differs between two runs of one library,
#                                 which no key of any form can hold
#   environment words             read once; no test sets one, and the column hands its tests none of the caller's
#                                 (tools/ops/core_verify_column.sh THE TESTS' ENVIRONMENT)
#   libraries loaded              the process's trace names them all, for every test of it (release_changed.py WHAT THE LANES
#                                 OPENED), whichever test asked first
#   THE SCRATCH DIRECTORY         NOT RESET WHOLE: a test removes the files it names, and a directory (a checkpoint's, a cache's)
#                                 stays, with whatever a call wrote there under a name of its own. Two tests of a unit that
#                                 name one entry of it therefore KEY ON EACH OTHER (`_companies`)
# The dependences that exist, a shared fit, a twin, a test run by name and a shared scratch entry, are in the part.
#
# WHEN IN DOUBT, MORE: a test whose row, owner or twin does not read holds every table's sha256, every fixture and the
# index's names, references and owners; so does every test of an index without the "twins" entry.

#: the form of a test's part: raised with any change of what it holds
TEST_FORM = "mojolearn.verify-test-data.v1"
#: the digits of a part that are kept (80 bits: it is compared with one earlier value of the same test, 16,000 of them in a
#: keys file and in every column's record)
TEST_DIGITS = 20
#: an entry of the process's scratch directory that a row's text names, the first word of its path
#: (core/verify_scratch.mojo VERIFY_DIR_MARK, VERIFY_BYTES_MARK)
_SCRATCH = re.compile(r"\{verify_(?:dir|bytes)\}/([^/\"\\\s,{}]+)")


def _cell_end(data: bytes, at: int) -> int:
    """Where the packed cell at AT ends (tools/ops/packed_rows.py THE FORMAT); ValueError when it does not read."""
    tag = data[at:at + 1]
    if tag == b".":
        return at + 1
    if tag == b"x":
        end = at + 17
    elif tag in (b"i", b"d", b"t"):
        end = data.index(b";", at) + 1
    elif tag in (b"s", b"h"):
        colon = data.index(b":", at)
        end = colon + 1 + int(data[at + 1:colon]) * (2 if tag == b"h" else 1)
    else:
        raise ValueError("no cell at byte %d" % at)
    if end > len(data) or end <= at:
        raise ValueError("the cell at byte %d runs past the end" % at)
    return end


def row_cells(row: bytes, pool: bytes) -> tuple[bytes, list[str]] | None:
    """(the packed ROW with each reference into POOL replaced by the cell it names, the row's texts); None when a cell does
    not read, or a reference names anything but one text or one bytes cell (what the verify's rows refer to:
    tools/ops/gen_verify_table.py LanePacking)."""
    out, texts, at = [], [], 0
    try:
        while at < len(row):
            end = _cell_end(row, at)
            cell = row[at:end]
            if cell[:1] == b"t":
                start = int(cell[1:-1])
                if not 0 <= start < len(pool):
                    return None
                cell = pool[start:_cell_end(pool, start)]
                if cell[:1] not in (b"s", b"h"):
                    return None
            if cell[:1] == b"s":
                texts.append(cell[cell.index(b":") + 1:].decode("utf-8"))
            out.append(cell)
            at = end
    except ValueError:  # (a UnicodeDecodeError is one)
        return None
    return b"".join(out), texts


def _fits(ix: dict) -> dict[int, list[int]] | None:
    """{owner or lone lane: the lanes that run on its fit, itself among them, in lane order}, kept in the index; None when an
    owner is no lane, or is itself a rider."""
    if "fits" not in ix:
        owners, fits = ix["owners"], {}
        for k, o in enumerate(owners):
            fits.setdefault(o if o >= 0 else k, []).append(k)
        sound = all(head < len(owners) and owners[head] < 0 for head in fits)
        ix["fits"] = fits if sound else None
    return ix["fits"]


def _lane_words(ix: dict, k: int) -> tuple[str, list[str], int] | None:
    """(lane K's own line of a part, its row's texts, the fixture it names), read once per lane and kept in the index; None
    when its row or its fixture does not read."""
    kept = ix.setdefault("lane_words", {})
    if k not in kept:
        held = _held_row(ix, k)
        cells = row_cells(*held) if held else None
        which = _row_fixture(*held, ix["layout"], ix["names"][k]) if held else None
        if cells is None or which is None or not 0 <= which < len(ix["fixtures"]):
            kept[k] = None
        else:
            kept[k] = ("\t".join((
                ix["names"][k], ix["tables"][ix["places"][k][0]], "0" if k < ix["estimators"] else "1",
                str(ix["families"][k]), _owner_words(ix, k), "1" if ix["quick"][k] else "0",
                ix["references"][k] or "-", hashlib.sha256(cells[0]).hexdigest(), str(which),
                hashlib.sha256(ix["fixtures"][which]).hexdigest())), cells[1], which)
    return kept[k]


def lane_texts(ix: dict, k: int) -> list[str] | None:
    """The texts of lane K's row; None when it does not read."""
    words = _lane_words(ix, k)
    return words[1] if words is not None else None


def _companies(ix: dict) -> dict[int, list[int]] | None:
    """{lane: the lanes it is never told apart from, itself among them, in lane order}, kept in the index: those on its fit
    and, in its own unit, those that name the same entry of the process's scratch directory (section note WHY A TEST'S
    VERDICT ...), theirs with their fits; None when `_fits` is."""
    if "companies" not in ix:
        fits, owners = _fits(ix), ix["owners"]
        if fits is None:
            ix["companies"] = None
            return None
        lead = {head: head for head in fits}   # (each fit's company, by the first fit in it)

        def of(head):
            while lead[head] != head:
                head = lead[head]
            return head
        first: dict[tuple[int, str], int] = {}
        for k in range(len(ix["names"])):
            words = _lane_words(ix, k)
            for entry in {x for text in words[1] for x in _SCRATCH.findall(text)} if words is not None else ():
                mine = of(owners[k] if owners[k] >= 0 else k)
                theirs = of(first.setdefault((ix["places"][k][0], entry), mine))
                lead[max(mine, theirs)] = min(mine, theirs)
        together: dict[int, list[int]] = {}
        for k, o in enumerate(owners):
            together.setdefault(of(o if o >= 0 else k), []).append(k)
        ix["companies"] = {k: lanes for lanes in together.values() for k in lanes}
    return ix["companies"]


def _compared(ix: dict, k: int) -> list[int] | None:
    """Lane K's company, then the lanes their digests are compared with, each with its own; None when the index does not say
    or names a lane it does not hold."""
    twins, companies = ix.get("twins"), _companies(ix)
    if twins is None or companies is None:
        return None
    out = list(companies[k])
    for t in [twins[j] for j in out if twins[j] >= 0]:
        if t >= len(ix["names"]):
            return None
        out += companies[t]
    return list(dict.fromkeys(out))


def _answered_with(ix: dict, k: int) -> list[int] | None:
    """The lanes whose data decide lane K's verdict (section note WHAT A TEST'S PART HOLDS): `_compared`, then those that one
    of its company runs by name, each `_compared` too; None when it is not known."""
    out = _compared(ix, k)
    for j in _companies(ix)[k] if out is not None else ():
        named = _runs_tests(ix, j)
        for of_it in [_compared(ix, n) for n in named] if named is not None else [None]:
            if of_it is None:
                return None
            out += of_it
    return list(dict.fromkeys(out)) if out is not None else None


def tests_reading(ix: dict, which: int) -> set[tuple[str, str]]:
    """{(unit, test)} whose verdict depends on fixture WHICH; a test whose data do not all read depends on every one."""
    out = set()
    for k, name in enumerate(ix["names"]):
        lanes = _answered_with(ix, k)
        words = [_lane_words(ix, j) for j in lanes] if lanes is not None else [None]
        if any(w is None or w[2] == which for w in words):
            out.add((ix["tables"][ix["places"][k][0]], name))
    return out


def reference_key(ix: dict, k: int) -> str:
    """Lane K's name in a references file (core/verify_references/<unit>.json "lanes")."""
    return ("estimator:" if k < ix["estimators"] else "function:") + ix["names"][k]


def test_parts(ix: dict, unit: str, recorded: dict | None) -> dict[str, tuple[str, frozenset | None]]:
    """{test of UNIT: (the digest of everything of the verify's data its verdict depends on, the texts of the rows that
    digest holds, None when they do not all read)} (section note), in the table's order. RECORDED: the unit's references
    file's "lanes" (None: no file that reads)."""
    if unit not in ix["tables"]:
        return {}
    t = ix["tables"].index(unit)
    mine = sorted((at, k) for k, (tk, at) in enumerate(ix["places"]) if tk == t)
    if "every" not in ix:   # (once per index: it reads the packaged models)
        ix["every"] = fixtures_sha(ix)
    head = [TEST_FORM, KEY_FORM, "layout %d" % ix["layout"], "every " + ix["every"]]
    out: dict[str, tuple[str, frozenset | None]] = {}
    in_doubt = None
    for _at, k in mine:
        lanes = _answered_with(ix, k)
        words = [_lane_words(ix, j) for j in lanes] if lanes is not None else [None]
        lines = head + ["recorded\t" + str((recorded or {}).get(reference_key(ix, k), "-") if recorded is not None else "?")]
        if any(w is None for w in words):
            if in_doubt is None:
                in_doubt = (["table\t%s\t%s" % row for row in sorted(ix["table_sha"].items())]
                            + ["fixture\t%d\t%s" % (which, hashlib.sha256(raw).hexdigest())
                               for which, raw in enumerate(ix["fixtures"])] + [_index_line(ix)])
            lines += ["in doubt\t" + ix["names"][k]] + in_doubt
        else:
            lines += [w[0] for w in words]
        out[ix["names"][k]] = (hashlib.sha256("\n".join(lines).encode()).hexdigest()[:TEST_DIGITS],
                               None if any(w is None for w in words) else frozenset(x for w in words for x in w[1]))
    return out


def references_of(models: Path) -> Path:
    """The directory of the units' references files (core/verify_references) of the tree that the models directory MODELS
    lies in; of this checkout for an installed package's."""
    refs = Path("src") / "core" / "verify_references"
    above = Path(models).resolve().parents   # (<tree>/python_capi/mojolearn_capi/models)
    return above[2] / refs if len(above) > 2 and (above[2] / refs).is_dir() else REPO / refs


def recorded_in(path: Path) -> dict | None:
    """The "lanes" of the references file at PATH; None for no file that reads."""
    import json
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    lanes = doc.get("lanes") if isinstance(doc, dict) else None
    return lanes if isinstance(lanes, dict) else None


def unit_part(ix: dict | None, unit: str, models: Path, refs: Path):
    """THE VERIFY PART of UNIT's row key, as a sha256 object: its references file under REFS, its table's body, its slice of
    the index IX and what every unit could read ("-" each for what is not there). The one body of it: the keys a build
    writes (tools/ops/capi_split.py `verify_keys`) and the check that they are of the data under test
    (tools/release_changed.py `data_now`)."""
    file = Path(refs) / (unit + ".json")
    try:
        body = table(unit, models)["sha"].encode()
    except DataError:
        body = b"-"
    if ix is not None and "every" not in ix:   # (once per index: it reads the packaged models)
        ix["every"] = fixtures_sha(ix)
    h = hashlib.sha256()
    h.update(b"refs\0" + (hashlib.sha256(file.read_bytes()).digest() if file.is_file() else b"-"))
    h.update(b"table\0" + body)
    h.update(b"index\0" + (hashlib.sha256(unit_slice(ix, unit)).digest() if ix is not None else b"-"))
    h.update(b"fixtures\0" + (ix["every"].encode() if ix is not None else b"-"))
    return h


def is_shared(name: str) -> bool:
    """Whether NAME, a file of the models directory (its path below it), is one the code opens itself (section note):
    every file but the verify's own data, which has its own parts of a key, the licence notices beside the models and a
    file whose name begins with a dot (the system's, never packaged)."""
    last = name.rsplit("/", 1)[-1]
    prefix, suffix = TABLE_NAME.split("%s")
    return not (name == INDEX_NAME or name.startswith(prefix) and name.endswith(suffix)
                or last.endswith("-NOTICE.txt") or last.startswith("."))


def shared_files(models: Path = MODELS) -> list[tuple[str, str]]:
    """[(path below the models directory, git's blob id of its bytes)] of its shared files (`is_shared`), in path order."""
    models, out = Path(models), []
    for p in sorted(models.rglob("*")):
        name = p.relative_to(models).as_posix()
        if p.is_file() and is_shared(name):
            data = p.read_bytes()
            out.append((name, hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()))
    return out


def fixtures_sha(ix: dict) -> str:
    """sha256 over what EVERY unit's row key holds of the inputs beside its own tests' (section note): the conformance
    fixtures no test names (all of them when no table was read) and the shared files beside the index."""
    fixture_reads(ix)
    named = ix["named"]
    h = hashlib.sha256(KEY_FORM.encode() + b"\n")
    for which, raw in enumerate(ix["fixtures"]):
        if which not in named:
            h.update(b"%d %d\n" % (which, len(raw)) + raw)
    for name, blob in shared_files(ix["models"]) if ix.get("models") is not None else ():
        h.update(b"file\0" + name.encode() + b"\0" + blob.encode() + b"\0")
    return h.hexdigest()


def packaged_names(models: Path = MODELS) -> tuple[str, ...]:
    """The package-data paths of the verify's files (tools/ops/capi_wheel.py PACKAGE_DATA): the index and every table
    it lists. Only the index when it cannot be read (the packing then refuses the missing or unreadable file)."""
    try:
        tables = index(models)["tables"]
    except DataError:
        tables = []
    return (PACKAGE_DIR + INDEX_NAME,) + tuple(PACKAGE_DIR + table_name(u) for u in tables)


# ---- the fixtures (the index's "fixture" entries; core/verify_data.mojo `verify_fixture` reads the same text)

def fixture_entry(name: str, rows: int, cols: int, classes: int, x, y, codes) -> str:
    """One fixture: its name, rows, cols, classes, then X and y as float32 bit words (8 hex digits each: the value the
    compiler made of the double, struct's round to nearest) and the class codes, one line each."""
    if "\n" in name or " " in name:
        raise DataError("verify data: the fixture name %r holds a space or a newline" % name)

    def bits(values):
        return " ".join("%08x" % struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in values)
    return "%s\n%d %d %d\n%s\n%s\n%s" % (name, rows, cols, classes, bits(x), bits(y),
                                         " ".join(str(int(v)) for v in codes))


# ---- THE EQUIVALENCE LISTING (audit w591a, 2026-12-21; Andrew: "all 4,087 existing verify lanes survive with their
# inputs, expected results and checks"): one canonical line per lane, per table's reach, per fixture and per coverage
# row, from the data files (`listing`) or from the retired compiled Mojo form at a commit (`listing_mojo`), so that
#     python3 tools/ops/verify_data.py listing --mojo-at ae821a5aa3 > retired.txt
#     python3 tools/ops/verify_data.py listing > data.txt
#     diff retired.txt data.txt
# is empty exactly when every lane kept its name, unit, number, kind, family, rider owner, quick word, expected digest
# (its reference) and its whole statement (the packed row: its construction, inputs, calls and every check it states)
# with its group's pool byte for byte, every table its reach, every fixture its values (float32 bit words) and the
# coverage listing its rows. Both sides are generated from the same inputs when the commits' schema and conformance
# files agree (the lane w591 diff changed none).

def _lane_line(name, unit, at, kind, family, owner, quick, reference, row, pool):
    return "lane\t%s\t%s\t%d\t%s\t%d\t%s\t%d\t%s\trow:%s:%d\tpool:%s" % (
        name, unit, at, kind, family, owner, 1 if quick else 0, reference or "OWED",
        hashlib.sha256(row).hexdigest(), len(row), hashlib.sha256(pool).hexdigest())


def _f32_word(text: str) -> str:
    return "%08x" % struct.unpack("<I", struct.pack("<f", float(text)))[0]


def _fixture_line(name, rows, cols, classes, x_words, y_words, codes):
    return "fixture\t%s\t%d %d %d\tx:%s\ty:%s\tcodes:%s" % (name, rows, cols, classes, " ".join(x_words),
                                                            " ".join(y_words), " ".join(str(c) for c in codes))


def _coverage_lines(names, flags, why, by):
    return ["coverage\t%s\t%s\t%s\t%s" % (n, flags[5 * k:5 * k + 5], why[k], by[k]) for k, n in enumerate(names)]


def listing(models: Path = MODELS) -> list[str]:
    """THE EQUIVALENCE LISTING of the data files (module section above)."""
    ix = index(models)
    tables = {u: table(u, models) for u in ix["tables"]}
    out = ["schema\t%d" % ix["schema"], "layout\t%d" % ix["layout"], "lanes\t%d" % ix["lanes"],
           "estimators\t%d" % ix["estimators"]]
    for k, name in enumerate(ix["names"]):
        t, at = ix["places"][k]
        unit = ix["tables"][t]
        group, row = tables[unit]["rows"][at]
        owner = ix["owners"][k]
        out.append(_lane_line(name, unit, at, "estimator" if k < ix["estimators"] else "function",
                              ix["families"][k], ix["names"][owner] if owner >= 0 else "-", ix["quick"][k],
                              ix["references"][k], row, tables[unit]["pools"][group]))
    for u in ix["tables"]:
        out.append("reach\t%s\t%s" % (u, ",".join(sorted(tables[u]["reach"]))))
    for raw in ix["fixtures"]:
        parts = raw.decode().split("\n")
        rows, cols, classes = (int(w) for w in parts[1].split(" "))
        out.append(_fixture_line(parts[0], rows, cols, classes, parts[2].split() if parts[2] else [],
                                 parts[3].split() if parts[3] else [], [int(w) for w in parts[4].split()]))
    _k, _n, _s, entries = decode(Path(models, INDEX_NAME).read_bytes(), INDEX_NAME)
    text = {t: v.decode() for t, v in entries if t.startswith("coverage_")}
    out += _coverage_lines(lines(text["coverage_names"].encode()), text["coverage_flags"],
                           text["coverage_why"].split("\n"), text["coverage_by"].split("\n"))
    return out


_MOJO_ESCAPE = re.compile(r'\\(x[0-9a-fA-F]{2}|.)')


def _unescape(literal: str) -> str:
    """The value of a Mojo string literal's body (tools/ops/packed_rows.py `_escaped`, gen_verify_table.py
    `mojo_string`: backslash, quote, newline, tab, return, \\xNN)."""
    def one(m):
        c = m.group(1)
        if c.startswith("x") and len(c) == 3:
            return chr(int(c[1:], 16))
        return {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"'}[c]
    return _MOJO_ESCAPE.sub(one, literal)


def _git_show(commit: str, rel: str) -> str:
    import subprocess
    r = subprocess.run(["git", "-C", str(REPO), "show", "%s:%s" % (commit, rel)], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise DataError("verify data: %s is not at %s (%s)" % (rel, commit, r.stderr.decode(errors="replace").strip()))
    return r.stdout.decode("utf-8")


def _consts(text: str) -> dict:
    out = {}
    for m in re.finditer(r'^comptime (\w+)(?:: StaticString)? = (?:"((?:[^"\\]|\\.)*)"|(-?\d+))\s*$', text, re.M):
        out[m.group(1)] = _unescape(m.group(2)) if m.group(2) is not None else int(m.group(3))
    return out


def listing_mojo(commit: str) -> list[str]:
    """THE EQUIVALENCE LISTING of the retired compiled form at COMMIT: src/core/verify_table.mojo (the index),
    src/core/verify_table_<unit>.mojo (each unit's packed rows `_R<k>` with their pools `_P<g>`, joined by its
    `packed_text(_R<k>, _P<g>)` returns, and its reach lines) and src/core/verify_fixtures.mojo."""
    c = _consts(_git_show(commit, "src/core/verify_table.mojo"))
    names = c["VERIFY_LANE_NAMES"].split("\n")
    units = c["VERIFY_TABLE_UNITS"].split("\n")
    n, est = c["VERIFY_LANE_COUNT"], c["VERIFY_ESTIMATOR_LANES"]
    places, refs = c["VERIFY_LANE_PLACES"], c["VERIFY_LANE_REFERENCES"]
    fams, owners, quick = c["VERIFY_LANE_FAMILIES"], c["VERIFY_LANE_OWNERS"], c["VERIFY_LANE_QUICK"]
    tables, layouts = {}, {}
    for u in units:
        text = _git_show(commit, "src/core/verify_table_%s.mojo" % u)
        tc = _consts(text)
        rows = {int(k[2:]): v for k, v in tc.items() if re.fullmatch(r"_R\d+", k)}
        pools = {int(k[2:]): v for k, v in tc.items() if re.fullmatch(r"_P\d+", k)}
        pool_of = {int(r): int(p) for r, p in re.findall(r"return packed_text\(_R(\d+), _P(\d+)\)", text)}
        reach = sorted(set(re.findall(r'String\("([A-Za-z_][A-Za-z0-9_.]*)"\)',
                                      "\n".join(l for l in text.splitlines() if l.startswith("# reach:")))))
        tables[u] = (rows, pools, pool_of, reach)
        layouts[u] = tc["VERIFY_%s_LANE_LAYOUT" % u.upper()]

    def digits(text, k, w):
        word = text[k * w:(k + 1) * w]
        return int(word) if word.isdigit() else -1
    if len(set(layouts.values())) != 1:
        raise DataError("verify data: the tables at %s are of %d layouts" % (commit, len(set(layouts.values()))))
    out = ["schema\t%d" % c["VERIFY_TABLE_SCHEMA_HASH"], "layout\t%d" % layouts[units[0]], "lanes\t%d" % n,
           "estimators\t%d" % est]
    for k in range(n):
        t, at = int(places[7 * k:7 * k + 2]), int(places[7 * k + 2:7 * k + 7])  # (the retired form's own widths: 2 and 5)
        rows, pools, pool_of, _reach = tables[units[t]]
        owner = digits(owners, k, 5)
        ref = refs[64 * k:64 * k + 64]
        out.append(_lane_line(names[k], units[t], at, "estimator" if k < est else "function", digits(fams, k, 3),
                              names[owner] if owner >= 0 else "-", quick[k:k + 1] == "1",
                              "" if ref.startswith("-") else ref, rows[at].encode("utf-8"),
                              pools[pool_of[at]].encode("utf-8")))
    for u in units:
        out.append("reach\t%s\t%s" % (u, ",".join(tables[u][3])))
    fx = _git_show(commit, "src/core/verify_fixtures.mojo")
    for block in re.split(r"\n    if which == \d+:\n", fx)[1:]:
        def values(var):
            m = re.search(r"var %s: List\[\w+\] = \[([^\]]*)\]" % var, block)
            return [w.strip() for w in m.group(1).split(",")] if m else []
        m = re.search(r'return VerifyFixture\(String\("((?:[^"\\]|\\.)*)"\), (\d+), (\d+), x\^, y\^, codes\^, (\d+)\)',
                      block)
        out.append(_fixture_line(_unescape(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)),
                                 [_f32_word(v) for v in values("x")], [_f32_word(v) for v in values("y")],
                                 [int(v) for v in values("codes")]))
    out += _coverage_lines(c["VERIFY_COVERAGE_NAMES"].split("\n") if c["VERIFY_COVERAGE_NAMES"] else [],
                           c["VERIFY_COVERAGE_FLAGS"], c["VERIFY_COVERAGE_WHY"].split("\n"),
                           c["VERIFY_COVERAGE_BY"].split("\n"))
    return out


def main(argv=None) -> int:
    """`verify_data.py units`: the units holding lanes, one a line; `verify_data.py lanes <unit>`: its lane count
    (tools/ops/core_verify_column.sh); `verify_data.py listing [--mojo-at COMMIT]`: THE EQUIVALENCE LISTING of the data
    files, or of the retired compiled Mojo form at COMMIT. Exit 2 with the reason when the index does not read."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args == ["units"]:
            print("\n".join(index()["tables"]))
            return 0
        if len(args) == 2 and args[0] == "lanes":
            print(len(unit_lanes().get(args[1], [])))
            return 0
        if args == ["listing"]:
            print("\n".join(listing()))
            return 0
        if len(args) == 3 and args[:2] == ["listing", "--mojo-at"]:
            print("\n".join(listing_mojo(args[2])))
            return 0
    except DataError as e:
        print("verify_data: %s (run python3 tools/ops/gen_verify_table.py)" % e, file=sys.stderr)
        return 2
    print("usage: verify_data.py units | lanes <unit> | listing [--mojo-at COMMIT]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
