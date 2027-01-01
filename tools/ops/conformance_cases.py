# SPDX-License-Identifier: Apache-2.0
"""THE ONE SET OF CONFORMANCE CASES (lane adapters-thin, 2026-12-09; adapters-dedup-PLAN.md Layer 3), the directory
capi/tests/conformance.d: replayed by the C program (capi/tests/member_cases_run.h and conformance_reader.h: the one
replay of the cases against the real library since 2026-12-14, AGENTS.md "All testing is in verify"; the language
runners that once read it with one small parser each are deleted), instead of nine generated copies of the same cases
as language code. Written by
tools/ops/gen_function_schema.py from two documents it builds in memory: gen_member_schema.py's member conformance
(`conformance_text`) and its own function conformance (`conformance_text`). The tools read it back with
`read_cases_file` (`read_cases` is the exact inverse of the writer) and `documents`. (lane cases-one, 2026-12-10: the
documents' JSON copies, capi/tests/conformance.json and function_conformance.json, were removed; these cases are the
one source for tools too.)

ONE PART A UNIT (lane w1285, 2026-12-31). The cases were one file, 52.6 MB when the residency tests joined it: over
the 50 MiB tools/hooks/pre-commit refuses. They are now one file a unit of the split C library, as the verify's tables
are (tools/ops/verify_data.py), so an edit of one family rewrites that family's part and the index:
  conformance.d/<unit>.cases           the records of the unit (`record_part` says which: the unit of tools/ops/
                                       capi_units.json that serves the record's estimator or function), "front" those of
                                       no unit's, "shared_fixtures" the F record; a comment line, then the records
  conformance.d/case_index.cases       THE INDEX: the header (the schema hashes, `# count <kind> <n>` of the whole),
                                         # part <name> <records> <bytes> <sha256>     one a part, by name
                                         # run <name> <n>                             the order: the next <n> records of
                                                                                      that part, run after run
THE ORDER every consumer sees, C and Python alike, is the one the single file had (F, E, S, V, X, M; each kind in the
schema's order): the index's runs state it, and a part holds its records in that order. So the split renumbers no
verify test and moves nothing that is generated from the cases. (By part alone, every verify test's number, the first
test of a family that `verify --quick` runs, and every table would have moved: AGENTS.md "Where a body lives",
"identifiers and file order never renumber existing operations".)
ONE WRITER (`case_files`), ONE READER (`read_cases_text`; in C conformance_reader.h cr_open / cr_next): no consumer
opens a part by itself. The reader refuses a part whose bytes are not the ones the index lists (its size and sha256)
and names it; C, which has no sha256, refuses a part with fewer or more records than the runs take. A case file with no
`# part` line is a whole one: a scoped copy (tools/ops/check_tiers.py `scoped_text`; $MOJOLEARN_CASES), read as it is.
THE CASES STAY IN THE REPOSITORY. The commit hook's advice for a large file (the evidence store, with a sha256 here)
is not for these: they are inputs of the conformance replay and of the verify's tables, so a checkout without them can
neither test nor generate. What keeps them committable is the split, and a part over PART_BYTES_MAX fails the generator
by name, long before the hook would.

    python3 tools/ops/conformance_cases.py [--cases INDEX]     the index against its parts; a line of counts, rc 1 on a
                                                               part that is missing, altered or not listed
    python3 tools/ops/conformance_cases.py --text              the whole, one text, on stdout (tools/ops/capi_smoke_each.sh)

FORMAT. UTF-8, one RECORD per line ending "\\n", its TOKENS separated by one TAB. Token 1 is the record kind:
  F  the member conformance's "fixtures" (one line)
  E  one entry of "estimators"
  S  one entry of "split_outputs"
  V  one entry of "verify_lanes"
  X  one entry of the function conformance's "functions"
  M  one MEMBER CASE (lane cases-m, 2026-12-09; docs/plans/CONFORMANCE_MEMBER_CASES.md): a case of a hand-written
     capi/tests/member_cases_<lane>.json, validated against the manifest capi/mojolearn_api.json and NORMALIZED
     (`member_records`: every key present, every array's shape and place stated) so that each language's runner
     replays it with one fixed interpreter (make, call, read, compare) and no per-case code; after them the
     default-settings cases (lane "defaults", `default_records`: one per public function and method, made from the
     schema, 2026-12-15)
then the record's VALUE as a pre-order token stream of the JSON value:
  n            null
  t / f        true / false
  i<decimal>   an integer (a JSON number with no '.', 'e' or 'E')
  d<repr>      any other number: Python's repr of the float (shortest round trip; "nan", "inf", "-inf")
  s<text>      a string
  a<n>         an array of n values (its n values follow)
  o<n>         an object of n entries, each a `k<text>` token then the value's tokens, in the JSON's order
<text> escapes: "\\\\" a backslash, "\\t" a TAB, "\\n" a newline, "\\r" a CR, "\\xNN" any other byte below 0x20.
Lines starting "#" are comments; the header gives the source hashes and `# count <kind> <n>` per kind (and, in the
index, the parts and the runs: above).

A STATE A CALL RETURNS (lane w632, 2026-12-23; docs/plans/CONFORMANCE_MEMBER_CASES.md 8.3). A member case binds a state
that a function (read_h5ad's `adata`, import_model's `program`, importers.onnx.read's `graph`) or a method returns in
ONE form, `"states": [{"of": <output>, "at": <index, default 0>, "as": "$name"}]` on the call, never by the call's own
`as`: the call's `as` names its ANSWER (its fields, read by `ref` / `from` / `same_as`), `states` names each state taken
out of it, by output name (a function of several state outputs takes each by its name; an output of several states,
cross_validate's `estimator`, each by `at`). The state is the case's from then on (`on` / `ref`), freed once at the
case's end, also when a later call of the case fails (member_cases_run.h mc_take_states / mc_case_free: the one runner
of the member cases, AGENTS.md "All testing is in verify"). The reader refuses, in words: `on` naming a call's answer
(it says to take the state with `states`); `as` on a function every output of which is a state (it answers nothing
else to name); `states` naming an output the function's manifest marks as no state (`_state_output`); and a served
function call that leaves one of its new states (kind "state") untaken, which the replay would never free. A value text
"{case_dir}" is the case directory wherever a text is read (mc_text: values, construct values, files, expectations).

Serial by nature: one pass over two JSON documents and the member case files, once per generator run (no product code),
and one pass over the index's runs, which are one order; the parts read and hashed are some 50 MB in all.
"""
import argparse
import copy
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

try:
    from adapter_templates.plan import LABEL_SETS_RAGGED
except ImportError:  # loaded by path (gen_function_schema.py's spec loader): its sibling package by path too
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adapter_templates.plan import LABEL_SETS_RAGGED

KINDS = ("F", "E", "S", "V", "X", "M")

#: where the hand-written member case files live and the manifest they are checked against (the repository's own,
#: when `cases_from_texts` is not given them)
TESTS_DIR = Path(__file__).resolve().parents[2] / "src" / "capi" / "tests"
MANIFEST = Path(__file__).resolve().parents[2] / "src" / "capi" / "mojolearn_api.json"
MEMBER_CASE_RE = re.compile(r"^member_cases_([a-z0-9_]+)\.json$")


def _text(s):
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif o < 0x20:
            out.append("\\x%02x" % o)
        else:
            out.append(ch)
    return "".join(out)


def tokens(value, out):
    """The pre-order tokens of one JSON value appended to `out` (FORMAT above)."""
    if value is None:
        out.append("n")
    elif value is True:
        out.append("t")
    elif value is False:
        out.append("f")
    elif isinstance(value, int):
        out.append("i%d" % value)
    elif isinstance(value, float):
        out.append("d" + ("nan" if math.isnan(value) else ("inf" if value == math.inf else
                                                            ("-inf" if value == -math.inf else repr(value)))))
    elif isinstance(value, str):
        out.append("s" + _text(value))
    elif isinstance(value, list):
        out.append("a%d" % len(value))
        for v in value:
            tokens(v, out)
    elif isinstance(value, dict):
        out.append("o%d" % len(value))
        for k, v in value.items():
            out.append("k" + _text(str(k)))
            tokens(v, out)
    else:
        raise ValueError("conformance_cases: a value of type %s is no JSON value" % type(value).__name__)
    return out


def case_records(member_doc, function_doc, member_cases=()):
    """[(kind, value)] of every record, in THE ORDER (module note)."""
    records = [("F", member_doc.get("fixtures") or {})]
    records += [("E", e) for e in member_doc.get("estimators") or []]
    records += [("S", s) for s in member_doc.get("split_outputs") or []]
    records += [("V", v) for v in member_doc.get("verify_lanes") or []]
    records += [("X", x) for x in function_doc.get("functions") or []]
    records += [("M", m) for m in member_cases]
    return records


def cases_text(member_doc, function_doc, member_cases=()):
    """The cases as ONE text, from the two parsed JSON documents and the normalized member cases (`member_records`):
    what `read_cases_text` gives back, and what `split_text` cuts into the files of capi/tests/conformance.d."""
    records = case_records(member_doc, function_doc, member_cases)
    lines = ["# capi/tests/conformance.d: GENERATED by tools/ops/gen_function_schema.py (tools/ops/conformance_cases.py)"
             " from core/schema (the member and function conformance, built in memory) and member_cases_*.json;"
             " do not edit",
             "# schema_hash %s function_schema_hash %s" % (member_doc.get("schema_hash"),
                                                           function_doc.get("schema_hash"))]
    for kind in KINDS:
        lines.append("# count %s %d" % (kind, sum(1 for k, _ in records if k == kind)))
    for kind, value in records:
        lines.append("\t".join(tokens(value, [kind])))
    return "\n".join(lines) + "\n"


def cases_from_texts(member_json_text, function_json_text, member_case_docs=None, manifest=None, defaults=None,
                     listed=None, owners=None):
    """`cases_text` over the two texts and the member case files (with `owners`: the files of `case_files`, the same
    records cut into parts): `member_case_docs` a list of (lane, parsed document), else every
    capi/tests/member_cases_<lane>.json of the repository (`member_case_files`); `manifest` the parsed
    capi/mojolearn_api.json, else the repository's (read only when there is a member case to check).
    `defaults` (gen_function_schema.py `call_presence` of every function at its defaults, by path): the default-settings cases
    (`default_records`, the lane "defaults") follow the hand-written ones, with `listed` (`read_listed`, the
    repository's capi/tests/default_cases_listed.json by default); DEFAULT_REPORT holds their problems and summary."""
    if member_case_docs is None:
        member_case_docs = member_case_files(TESTS_DIR)
    if (defaults is not None or any(isinstance(doc, dict) and doc.get("cases") for _, doc in member_case_docs)) \
            and manifest is None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    member_doc, function_doc = json.loads(member_json_text), json.loads(function_json_text)
    records = member_records(member_case_docs, manifest or {})
    if defaults is not None:
        records += default_records(manifest or {}, member_doc, function_doc, member_case_docs, defaults,
                                   listed if listed is not None else read_listed())
    if owners is None:
        return cases_text(member_doc, function_doc, records)
    return split_text(cases_text(member_doc, function_doc, records),
                      [record_part(kind, value, owners) for kind, value in case_records(member_doc, function_doc, records)])


def case_files(member_json_text, function_json_text, owners, **given):
    """THE ONE WRITER: {file name: text} of capi/tests/conformance.d (module note), the index last. OWNERS:
    {"estimators": {class: unit}, "functions": {path: unit}} (gen_member_schema.py `schema_owners`,
    gen_function_schema.py `function_owners`); the rest as `cases_from_texts` takes it."""
    return cases_from_texts(member_json_text, function_json_text, owners=owners, **given)


# ---- THE PARTS (lane w1285, 2026-12-31; module note ONE PART A UNIT)

#: the committed cases: their directory, and its index, the one path a consumer names
PARTS_DIR = TESTS_DIR / "conformance.d"
#: (a unit's name is lower-case letters and digits, and one is named `index`: the two names below hold a "_", so they are
#: never a unit's)
INDEX_NAME = "case_index.cases"
SHARED_PART = "shared_fixtures"
#: gen_member_schema.py's and gen_function_schema.py's FRONT_OWNER: what no unit serves
FRONT_PART = "front"
PART_SUFFIX = ".cases"
CASES = PARTS_DIR / INDEX_NAME
#: the same, relative to the repository's root
PARTS_REL = "src/capi/tests/conformance.d/"
INDEX_REL = PARTS_REL + INDEX_NAME
#: the one file the parts replaced (removed by lane w1285): read only from a commit that still holds it (`cases_text_at`),
#: and removed from a tree by gen_function_schema.py
OLD_REL = "src/capi/tests/conformance.cases"
#: the most bytes a part may have: a part over it fails the generator, which is well before tools/hooks/pre-commit's
#: 50 MiB. The way out is a finer `record_part` or a further cut of the unit, never a larger number
PART_BYTES_MAX = 32 * 1024 * 1024
PART_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
#: the class whose calls run the functions they NAME (a session's test is of the operation it records)
SESSION = "Session"


def _class_unit(name, owners):
    """The unit of the class NAME, or of the class a dotted name (`SCVI.load`, `Ridge.fit`) starts with; None: no class."""
    found = owners["estimators"]
    return found.get(name) or found.get(str(name or "").rsplit(".", 1)[0])


def _session_units(calls, owners):
    """The units of the operations a session's CALLS name: a call's "function", or its value "function" (a function's path,
    a class, or a class's method)."""
    named = [c.get("function") for c in calls]
    named += [v.get("text") for c in calls for v in c.get("values") or () if v.get("key") == "function"]
    return {u for u in (owners["functions"].get(n) or _class_unit(n, owners) for n in named if n) if u}


def _case_unit(calls, owners):
    """The unit of a member case that makes no estimator of its own: the last operation its normalized CALLS run (a
    function's unit, a made class's, or the unit of what answered the state a method is called on)."""
    of, last = {}, None
    for c in calls:
        if c["op"] == "function":
            unit = owners["functions"].get(c["name"])
        elif c["op"] == "make":
            unit = _class_unit(c["name"], owners)
        else:
            unit = of.get(c.get("on"))
        for name in [c.get("as")] + [s["as"] for s in c.get("states") or ()]:
            if name:
                of[name] = unit
        last = unit or last
    return last


def record_part(kind, value, owners):
    """The part a record lies in: THE KEY OF THE SPLIT. The unit that serves the record's estimator or function; a verify
    test made on a `Session` whose calls name the functions of one unit alone lies with that unit (an edit of a family's
    tests then rewrites that family's part); a member case with no estimator of its own, with the last operation it runs
    (`_case_unit`). No unit: FRONT_PART. The fixtures: SHARED_PART. A part is a PLACE only: which units a record's replay
    reaches is tools/ops/check_tiers.py `case_index`'s reading of every name in it, opt-in units included."""
    if kind == "F":
        return SHARED_PART
    if kind == "X" or (kind == "V" and "function" in value):
        return owners["functions"].get(value.get("function")) or FRONT_PART
    if kind == "V":
        lane = value.get("verify") or {}
        made = lane.get("estimator") or value.get("name")
        if made == SESSION:
            units = _session_units(lane.get("calls") or [], owners)
            if len(units) == 1:
                return units.pop()
        return _class_unit(made, owners) or FRONT_PART
    if kind == "M" and not value.get("estimator"):
        return _case_unit(value.get("calls") or [], owners) or FRONT_PART
    return _class_unit(value.get("name" if kind == "E" else "estimator"), owners) or FRONT_PART


def split_text(text, parts, budget=PART_BYTES_MAX):
    """{file name: text} of the whole TEXT (`cases_text`) cut into parts, the index last; PARTS names the part of each
    record, in order. ValueError, naming the part, when one has more than BUDGET bytes. `join_text` is the inverse."""
    lines = [line for line in text.split("\n") if line]
    index = [line for line in lines if line.startswith("#")]
    records = [line for line in lines if not line.startswith("#")]
    if len(records) != len(parts):
        raise ValueError("conformance_cases: %d records and the parts of %d" % (len(records), len(parts)))
    held, runs = {}, []
    for line, part in zip(records, parts):
        held.setdefault(part, []).append(line)
        if runs and runs[-1][0] == part:
            runs[-1][1] += 1
        else:
            runs.append([part, 1])
    files = {}
    for part in sorted(held):
        name = part + PART_SUFFIX
        if not PART_NAME_RE.match(part) or name == INDEX_NAME:
            raise ValueError("conformance_cases: %r cannot name a part" % part)
        body = "\n".join(["# capi/tests/conformance.d/%s: GENERATED by tools/ops/gen_function_schema.py (tools/ops/"
                          "conformance_cases.py; the index is %s); do not edit" % (name, INDEX_NAME)] + held[part]) + "\n"
        data = body.encode("utf-8")
        if len(data) > budget:
            raise ValueError("conformance_cases: the part %s%s is %d bytes, over the budget of %d a part (the commit hook "
                             "refuses 50 MiB): cut it further (tools/ops/conformance_cases.py `record_part`)"
                             % (PARTS_REL, name, len(data), budget))
        files[name] = body
        index.append("# part %s %d %d %s" % (part, len(held[part]), len(data), hashlib.sha256(data).hexdigest()))
    index += ["# run %s %d" % (part, n) for part, n in runs]
    files[INDEX_NAME] = "\n".join(index) + "\n"
    return files


def index_of(text):
    """(the header's lines, {part: (records, bytes, sha256)}, [(part, records of the run)]) of an index's text."""
    head, parts, runs = [], {}, []
    for line in text.split("\n"):
        words = line.split(" ")
        if line.startswith("# part "):
            parts[words[2]] = (int(words[3]), int(words[4]), words[5])
        elif line.startswith("# run "):
            runs.append((words[2], int(words[3])))
        elif line:
            head.append(line)
    return head, parts, runs


def join_text(index_text, read):
    """The whole text of the cases whose index is INDEX_TEXT, `read(file name)` giving a part's bytes; a text that lists no
    part is a whole one and is given back. ValueError names the part that is missing, is not the bytes the index lists, or
    has not the records its runs take."""
    head, parts, runs = index_of(index_text)
    if not parts:
        return index_text
    again = "run python3 tools/ops/gen_function_schema.py"
    held = {}
    for part, (records, size, sha) in parts.items():
        data = read(part + PART_SUFFIX)
        if data is None:
            raise ValueError("conformance_cases: the part %s is missing: %s" % (part + PART_SUFFIX, again))
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("conformance_cases: the part %s is not the one %s lists (%d bytes, listed %d): %s"
                             % (part + PART_SUFFIX, INDEX_NAME, len(data), size, again))
        held[part] = [line for line in data.decode("utf-8").split("\n") if line and not line.startswith("#")]
        if len(held[part]) != records:
            raise ValueError("conformance_cases: the part %s has %d records, listed %d: %s"
                             % (part + PART_SUFFIX, len(held[part]), records, again))
    out, at = head, dict.fromkeys(parts, 0)
    for part, n in runs:
        if part not in held or at[part] + n > len(held[part]):
            raise ValueError("conformance_cases: a run of %d records of %s, which has not that many left: %s"
                             % (n, part, again))
        out.extend(held[part][at[part]:at[part] + n])
        at[part] += n
    short = sorted(part for part in parts if at[part] != len(held[part]))
    if short:
        raise ValueError("conformance_cases: the runs leave records over in %s: %s" % (", ".join(short), again))
    return "\n".join(out) + "\n"


def read_cases_text(path=None):
    """THE ONE READER: the whole text of the cases at PATH, an index (the repository's by default) with its parts beside
    it, or a whole file (a scoped copy)."""
    path = Path(path or CASES)

    def part(name):
        beside = path.parent / name
        return beside.read_bytes() if beside.is_file() else None
    return join_text(path.read_bytes().decode("utf-8"), part)


def cases_text_at(show):
    """`read_cases_text` of another commit: SHOW gives a repository path's bytes there, None when it has none. A commit
    before the split gives its one file; None: it has neither."""
    index = show(INDEX_REL)
    if index is None:
        index = show(OLD_REL)
    return None if index is None else join_text(index.decode("utf-8"), lambda name: show(PARTS_REL + name))


# ---- THE READER (lane cases-one, 2026-12-10; json-compact-PLAN-B step 1): the exact inverse of `cases_text`, so that
# the tools read the one committed set of cases instead of the two JSON documents it was written from. A number comes
# back as the type and value JSON gave it (i -> int of any size, d -> float: repr round-trips, "-0.0", "nan", "inf",
# "-inf"); a string's escapes are undone; an object keeps its entries' order. Lines split on "\n" only (str.splitlines
# would also cut at U+0085, U+2028 and U+2029, which `_text` leaves raw), and the files are decoded from their bytes (no
# newline translation).

_UNESCAPE = {"\\": "\\", "t": "\t", "n": "\n", "r": "\r"}


def _untext(s):
    """The inverse of `_text`."""
    if "\\" not in s:
        return s
    out, i, n = [], 0, len(s)
    while i < n:
        ch = s[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = s[i + 1] if i + 1 < n else ""
        if nxt and nxt in _UNESCAPE:
            out.append(_UNESCAPE[nxt])
            i += 2
        elif nxt == "x" and i + 4 <= n:
            out.append(chr(int(s[i + 2:i + 4], 16)))
            i += 4
        else:
            raise ValueError("conformance_cases: a bad escape at %d of %r" % (i, s[:80]))
    return "".join(out)


def _value(toks, i):
    """The JSON value whose tokens start at toks[i] (FORMAT above), and the index after them."""
    t = toks[i]
    head, rest = t[:1], t[1:]
    if head == "n" and not rest:
        return None, i + 1
    if head == "t" and not rest:
        return True, i + 1
    if head == "f" and not rest:
        return False, i + 1
    if head == "i":
        return int(rest), i + 1
    if head == "d":
        return float(rest), i + 1
    if head == "s":
        return _untext(rest), i + 1
    if head == "a":
        count = int(rest)
        out = []
        i += 1
        for _ in range(count):
            v, i = _value(toks, i)
            out.append(v)
        return out, i
    if head == "o":
        count = int(rest)
        out = {}
        i += 1
        for _ in range(count):
            key = toks[i]
            if key[:1] != "k":
                raise ValueError("conformance_cases: an object entry starts %r, not a k token" % key[:80])
            v, i = _value(toks, i + 1)
            out[_untext(key[1:])] = v
        return out, i
    raise ValueError("conformance_cases: an unknown token %r" % t[:80])


def _hash_word(word):
    """A header hash as `cases_text` wrote it with %s: an integer, None, or a text."""
    if word == "None":
        return None
    try:
        return int(word)
    except ValueError:
        return word


def read_cases(text):
    """The parsed case file: {"F": the fixtures object, "E" / "S" / "V" / "X" / "M": the lists of records in file
    order, "schema_hash", "function_schema_hash": the header's}. Raises ValueError on a malformed line, a record that
    leaves tokens over, or a kind count that differs from the header's `# count` line."""
    out = {kind: [] for kind in KINDS}
    out["F"] = None
    out["schema_hash"] = out["function_schema_hash"] = None
    counts = {}
    for number, line in enumerate(text.split("\n"), 1):
        if not line:
            continue
        if line.startswith("#"):
            words = line[1:].split()
            if len(words) == 4 and words[0] == "schema_hash" and words[2] == "function_schema_hash":
                out["schema_hash"], out["function_schema_hash"] = _hash_word(words[1]), _hash_word(words[3])
            elif len(words) == 3 and words[0] == "count" and words[1] in KINDS:
                counts[words[1]] = int(words[2])
            continue
        toks = line.split("\t")
        kind = toks[0]
        if kind not in KINDS or len(toks) < 2:
            raise ValueError("conformance_cases: line %d is no record (kind %r)" % (number, kind[:8]))
        value, end = _value(toks, 1)
        if end != len(toks):
            raise ValueError("conformance_cases: line %d leaves %d tokens over" % (number, len(toks) - end))
        if kind == "F":
            out["F"] = value
        else:
            out[kind].append(value)
    for kind, n in counts.items():
        got = (0 if out["F"] is None else 1) if kind == "F" else len(out[kind])
        if got != n:
            raise ValueError("conformance_cases: the header counts %d %s records, the file has %d" % (n, kind, got))
    return out


def read_cases_file(path=None):
    """`read_cases` of the cases at `path` (`read_cases_text`: the repository's by default)."""
    return read_cases(read_cases_text(path))


def documents(cases):
    """The two documents the case file was written from, as the tools read them: (member, function) with the member
    document's "schema_hash", "fixtures", "fixture" (fixtures["shared"]), "estimators", "split_outputs",
    "verify_lanes" and the function document's "schema_hash", "functions". `cases` is `read_cases`' result."""
    fixtures = cases["F"] if cases["F"] is not None else {}
    member = {"schema_hash": cases["schema_hash"], "fixture": fixtures.get("shared"), "fixtures": fixtures,
              "estimators": cases["E"], "verify_lanes": cases["V"], "split_outputs": cases["S"]}
    function = {"schema_hash": cases["function_schema_hash"], "functions": cases["X"]}
    return member, function


# ---- MEMBER CASES (lane cases-m, 2026-12-09; the specification: docs/plans/CONFORMANCE_MEMBER_CASES.md) ----------
#
# One vocabulary with the forms that already exist: the construct values are the E records' / the estimator
# cases' {param, kind, value, cols}; the call values and arrays are the function cases' {key, kind, number | integer |
# text | tuple | texts | integers} and {key, dtype, rows, cols, shape, data} (gen_function_schema.py CASE_VALUE_KEYS,
# CASE_ARRAY_KEYS), with the verify lanes' {"key", "ref": "$k"} for a state made earlier (core/schema/verify_lanes.json
# "calls": on / method / values / arrays / as); the expectation words widen the function cases' {name, values,
# tolerance, text, dtype, shape}; the refusal words widen their exact "refusal"; the column words are CASE_COLUMNS'
# with the device and mode words added.


class MemberCaseError(ValueError):
    """A member case the generator refuses; the message names the file (lane), the case and the call."""


#: the column words: CASE_COLUMNS of gen_function_schema.py, plus cpu / gpu-agnostic mode words (an expectation or
#: refusal that holds on one column only)
#: ("gpu_cuda" / "gpu_hip": a GPU library of that vendor, either mode: a member case whose expectation names the
#: vendor's own words, member_cases_run.h mc_column_matches)
COLUMNS = ("any", "cpu", "gpu", "identical", "fast", "gpu_identical", "gpu_fast", "gpu_fast_cuda_hip", "gpu_cuda",
           "gpu_hip")
#: conformance_reader.h `cr_construct_values`' kinds (the E records' construct form); version 2 (lane cases2) adds the
#: exact lists and a dict (an estimator construct value is `{param, ref}` / `{param, refs}`, normalized to the kinds
#: "estimator" / "estimators")
#: "object": MOJOLEARN_VALUE_OBJECT with its text, as a call value's (a value no parameter's kind takes: what a
#: language hands for an object it cannot lay out, refused by the core in the parameter's words at construction)
CONSTRUCT_KINDS = ("int", "float", "bool", "str", "None", "numbers", "array", "integers", "texts", "dict", "tree",
                   "object")
#: gen_function_schema.py CASE_KINDS (a call value's kind); version 2 adds "dict" and "array" (a float64 vector or
#: matrix value: a classes= / exog= / W= keyword); "estimator" / "estimators" are a ref's / refs' normalized kinds
#: "tree": a nested value laid out as MOJOLEARN_VALUE_TREE from its "nodes" (V2 word "tree"); "object":
#: MOJOLEARN_VALUE_OBJECT with its "text" (a value no parameter's kind takes; R's NA is the OBJECT "NA"), a call value
#: only (member_cases_run.h `mc_values_h`)
VALUE_KINDS = ("int", "float", "bool", "str", "None", "numbers", "integers", "texts", "dict", "array", "tree",
               "object")
#: version 2 (lane cases2; docs/plans/CONFORMANCE_MEMBER_CASES.md section 8): every token a runner implements beyond
#: version 1. A record lists the ones its case uses in "words"; a runner fails a case naming a word it lacks.
V2_WORDS = ("ref", "refs", "dict", "array_value", "vector", "construct_lists", "from",
            "bits", "fill", "reshape",
            "function", "result", "states", "training_digest", "get_param", "framework", "ctor", "make_only",
            "at", "row", "col", "apply", "nan", "absent", "count", "partition", "distinct", "not_in", "less_than",
            "at_most", "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift",
            "ref_plus", "ref_minus", "case_dir_expect",
            # task T17 (2026-12-22): a product or quotient of two outputs on a relation's other side
            # (member_cases_run.h `mc_other_side`)
            "ref_times", "ref_over",
            "or_served", "contains_all", "hex",
            # lane core-forms: the core's whole answers (B1 present, B4 get_params, B8b closed, R13 items_refuse, R15
            # state_save / state_load, B6 attribute_cm); member_cases_run.h implements each, every other runner when it
            # adopts them
            "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm",
            "named_fit",
            # generic input and output forms (Andrew, 2026-12-14: generic case-runner support, no product logic):
            # a sparse array ("sparse": its parts and counts, wrong ones included, laid into the C descriptor), a
            # nested value (kind "tree": its nodes laid out as MOJOLEARN_VALUE_TREE), a block of output arrays
            # ("dsts": the call writes one dst per output, read back as the field "dsts")
            "sparse", "tree", "dsts",
            # an expectation that the call answers the output at all (no dtype or rank to state: an output whose dtype
            # or rank the call decides); member_cases_run.h's read of the field is the whole check
            "answered",
            # EVERY FIELD OF AN EARLIER ANSWER (Andrew, 2026-12-15; the verify form's field "*", core/verify_run.mojo
            # `_resolved_arrays`): an array {"key": K, "ref": "$k.*"} is every numeric field of $k's RESULT (TEXT fields
            # and the "@" form words left out), in order, each one block array under its own name ("<K><name>" when K
            # ends with "."), in its own dtype and shape; an expectation {"of": "*", "same_as": "$k.*"} holds when the
            # call's answer and $k's hold the same field names and each field the same bits (a round trip: what was got
            # is what is set and got again)
            "every_field",
            # A TABLE X (generic input form, as "sparse"): an array {"key": K, "table": [[cells of column 0], ..]} is
            # one mojolearn_table of one MOJOLEARN_COLUMN_CELLS piece per column, each cell's exact kind as given
            # (`_table`; member_cases_run.h mc_table_of): mixed numbers and UTF-8 texts reach the core as a caller's
            # data frame does
            "table",
            # A STRIDED ARRAY (generic input form): an array of dtype / shape / data (or bits / fill) with "strides", one
            # ELEMENT stride per axis (0: a broadcast axis), is its elements laid at those strides in a buffer of their
            # own and passed as a mojolearn_strided descriptor, dtype word MOJOLEARN_LAYOUT_STRIDED (`_strides`;
            # member_cases_run.h mc_strided_word): a caller's strided view, column-major or zero-stride array
            "strides",
            # A NONE ARRAY (generic input form): an array {"key": K, "none": true} is an entry with NULL data, as an
            # adapter passes a None item of an ARRAY LIST (the core refuses it in the list's words)
            "none",
            # TEXT GIVEN AS BYTES (generic input form): a TEXT array {"key": K, "dtype": "TEXT", "shape": [n],
            # "text_hex": [n hex texts]} is its n values, each the bytes its hex text spells (no NUL among them), laid
            # NUL-ended back to back as a caller's texts are: the only way a case holds bytes that are not UTF-8 (a
            # record's own texts are UTF-8); member_cases_run.h mc_text_hex
            "text_hex",
            # MISSING VALUES INSIDE AN INTEGER ARRAY (generic input form): an I32 or I64 array of rank 1 .. 8 with
            # "int_na": true is passed as a mojolearn_strided descriptor carrying MOJOLEARN_STRIDED_INT_NA, as R lends
            # an integer or integer64 array: an element holding the dtype's lowest value (-2147483648,
            # -9223372036854775808) is the missing value; with "strides" at those strides, else contiguous
            # (`_int_na`; member_cases_run.h mc_strided_word)
            "int_na",
            # A SHAPED CALL VALUE (lane w560-array-params): an array / integers value with "shape" (and "dtype") is one
            # mojolearn_strided descriptor of that shape (any rank) and element type, MOJOLEARN_VALUE_STRIDED in its
            # kind (`_shaped`; member_cases_run.h mc_shaped_value)
            "shaped_value",
            # DAMAGED BYTES (a call form): {"damage": "$blob", "truncate": n | "flip": k, "as": "$bad"} is a copy of the
            # saved bytes $blob (a save's or a state_save's) cut to its first n bytes, or with the byte at offset k
            # changed, for a later load / state_load, which must refuse it in words (`_damage`; member_cases_run.h
            # mc_damage)
            "damage",
            # A STATE'S SAVED PARTS (a call form, lane w784): {"import_parts": true, "on": "$s", "arrays": [..]} hands the
            # state its parts in order (core/saved_parts.mojo), as the load of a state blob does, through
            # mojolearn_member_import: what a state holds only after a run a case cannot make (a Coordinator's events: a
            # worker on the network) is given, then read, saved and loaded (member_cases_run.h mc_import_parts)
            "import_parts",
            # SAVED BYTES AS A CONSTRUCT VALUE (lane w777): {"param": "encoded", "saved": "$blob"} gives a named
            # constructor the bytes a save (or a damage) of the case answered, an array of byte values
            # (LanguageModelTrainer.from_checkpoint_bytes; `_construct`; member_cases_run.h mc_construct)
            "saved_bytes")
#: the field word of EVERY_FIELD ("$k.*")
EVERY_FIELD = "*"
EVERY_FIELD_RE = re.compile(r"^(\$[A-Za-z0-9_]+)\.\*$")
#: a sparse array's layout words (capi/mojolearn_core.h MOJOLEARN_SPARSE_CSR / _CSC / _COO)
SPARSE_LAYOUTS = {"csr": 1, "csc": 2, "coo": 3}
SPARSE_KEYS = {"layout", "rows", "cols", "nnz", "indptr", "indices", "data", "counts", "canonical"}
SPARSE_PART_KEYS = {"dtype", "data"}
#: a tree node's kinds: the leaves and containers of MOJOLEARN_VALUE_TREE (capi/mojolearn_core.h MOJOLEARN_TREE_* and
#: the value kinds of its leaves); a container states its child count ("count": a dict's ENTRIES, a record's fields)
TREE_NODE_KINDS = ("int", "float", "bool", "str", "None", "list", "tuple", "dict", "record", "other")
TREE_CONTAINERS = ("list", "tuple", "dict", "record")
TREE_NODE_KEYS = {"kind", "count", "integer", "number", "text"}
DSTS_KEYS = {"dtype", "count", "shape", "shapes"}
#: the fill rules (section 8.2) and the keys each takes
FILL_RULES = {"arange": ("start", "step"), "linspace": ("start", "stop"), "lcg": ("seed", "lo", "hi"),
              "tile": ("values",), "repeat": ("values", "times")}
FILL_KEYS = ("rule", "start", "step", "stop", "seed", "lo", "hi", "values", "times")
#: MINSTD's modulus: an lcg seed is 1 .. LCG_M - 1
LCG_M = 2147483647
#: generated elements a case may carry (fill rules), beside its CASE_ELEMENTS_MAX inline ones
FILL_ELEMENTS_MAX = 1 << 20
#: the selection's transformations (section 8.4)
APPLY_WORDS = ("exp", "log", "sqrt", "neg", "abs", "sum", "sum_rows", "mean", "count", "count_nonzero", "argmax_rows",
               "sort_rows", "transpose")
#: the relation checks: each names the other side ("$k.field"), which ref_* keys select and transform
RELATIONS = ("same_as", "differs_from", "less_than", "at_most", "ratio_to")
#: (audit w530-t17a) in the ONE order the C runner applies them (member_cases_run.h `mc_other_side`;
#: docs/plans/CONFORMANCE_MEMBER_CASES.md 8.4): the selection, ref_apply, ref_scale / ref_shift, ref_plus / ref_minus,
#: ref_times / ref_over (the fields these last four name are read whole)
REF_KEYS = ("ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift", "ref_plus", "ref_minus",
            "ref_times", "ref_over")
#: a state's value kinds a `from` value takes (an earlier output read as a value: a tensor id, a count)
FROM_KINDS = ("int", "float", "integers", "tensors")
#: ESTIMATOR_LIST's words for MOJOLEARN_HANDLE_DROP / _PASSTHROUGH
HANDLE_WORDS = ("drop", "passthrough")
#: a split's pairs form: fields "<j>.0" (train) and "<j>.1" (test) (core/member_result.mojo member_result_pairs)
PAIRS_RE = re.compile(r"^[0-9]+\.[01]$")
HEX_RE = re.compile(r"^[0-9a-fA-F]*$")
#: gen_function_schema.py CASE_C_TYPES' words (THE ONE dtype table)
#: (lane w10-glcm: F16, a float16 array written as its VALUES, as F32 is ("inf" / "-inf" / "nan" for those); each
#: runner encodes the IEEE half bits once and passes MOJOLEARN_DTYPE_F16: models.safetensors.widen_f16's verify-lane case)
DTYPES = ("F32", "F64", "I32", "I64", "U8", "BF16", "U32", "I8", "C64", "C128", "TEXT", "BOOL", "DATETIME_NS", "F16")
DTYPE_PARTS = {"C64": 2, "C128": 2}
INT_DTYPES = ("I32", "I64", "U8", "U32", "I8", "BF16", "BOOL", "DATETIME_NS")
#: a case's array elements plus expected values, at most (gen_function_schema.py CASE_ELEMENTS_MAX: the cases travel
#: inline in the one case file every runner reads)
CASE_ELEMENTS_MAX = 4096
CASE_KEYS = {"name", "fixture", "estimator", "construct", "column", "files", "refusal", "calls", "note"}
FILE_KEYS = {"source", "note", "cases"}
CALL_FORMS = ("method", "attribute", "save", "load", "make", "clone", "set_params", "digest",
              # version 2 (lane cases2)
              "function", "result", "training_digest", "get_param",
              # lane core-forms (V2_WORDS above)
              "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm",
              # changed saved bytes, a state's saved parts (V2_WORDS above)
              "damage", "import_parts")
#: a damage call's own keys: one of the two changes, then the flip's mask and the text its offset counts from (its
#: last occurrence with "last")
DAMAGE_KEYS = ("truncate", "flip", "mask", "after", "last")
CALL_KEYS = set(CALL_FORMS) | set(DAMAGE_KEYS) | {
                               "on", "as", "values", "arrays", "expect", "refusal", "classes", "estimator", "note",
                               "states",
                               # lane core-forms (B2): a plain fit made through mojolearn_member_call_named with a
                               # RESULT (its result object answered there)
                               "named_fit",
                               # a block of output arrays the call writes (DSTS_KEYS)
                               "dsts"}
EXPECT_KEYS = {"of", "column", "values", "tolerance", "rtol", "abs", "text", "contains", "not_contains", "dtype",
               "shape", "same_as", "differs_from", "finite", "range", "rows_sum", "monotone", "in_set", "note",
               # version 2
               "at", "row", "col", "apply", "bits", "nan", "absent", "count", "partition", "distinct", "not_in",
               "less_than", "at_most", "ratio_to", "ratio", "answered"} | set(REF_KEYS)
EXPECT_CHECKS = ("values", "text", "contains", "not_contains", "dtype", "shape", "same_as", "differs_from", "finite",
                 "range", "rows_sum", "monotone", "in_set",
                 "bits", "nan", "absent", "count", "partition", "distinct", "not_in", "less_than", "at_most",
                 "ratio_to", "answered")
#: a refusal's match: the exact text, its prefix, a substring, any refusal at all, or a refusal whose text LACKS a
#: substring (csmoke-b M2's five)
REFUSAL_KEYS = {"text", "prefix", "contains", "not_contains", "any", "column", "or_served"}
REFUSAL_MATCHES = ("text", "prefix", "contains", "not_contains", "any")
VALUE_KEYS = {"key", "kind", "number", "integer", "text", "tuple", "texts", "integers", "ref",
              "refs", "names", "dict", "numeric_keys", "cols", "from", "nodes", "flags",
              # lane w560-array-params: an array / integers value's own shape and element type (`_shaped`)
              "shape", "dtype"}
#: the element types a shaped call value is given in (capi/tests/member_cases_run.h `mc_shaped_value`)
SHAPED_DTYPES = ("F32", "F64", "F16", "I8", "U8", "I16", "U16", "I32", "U32", "I64", "BOOL")
ARRAY_KEYS = {"key", "dtype", "rows", "cols", "shape", "data", "ref", "bits", "fill", "sparse", "table", "strides",
              "none", "text_hex", "int_na"}
#: "dict" (with "numeric_keys"): a dict construct value's items, as a call value gives them (section 8.1:
#: `{"key" | "param", "kind": "dict", "dict": {...}}`; lane cases-fix, 2026-12-09: the construct side lacked the word)
CONSTRUCT_KEYS = {"param", "kind", "value", "cols", "ref", "refs", "names", "dict", "numeric_keys", "nodes", "saved"}
FILE_ENTRY_KEYS = {"name", "text", "hex"}
NAME_RE = re.compile(r"^[a-z0-9_]+$")
STATE_RE = re.compile(r"^\$[A-Za-z0-9_]+$")
OUT_REF_RE = re.compile(r"^(\$[A-Za-z0-9_]+)(?:\.([A-Za-z0-9_.@:]+))?$")
FILE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
#: an array of these names is the call's X / y / sample_weight descriptor (mojolearn_member_fit / _call_named's x, y,
#: weights); an array the method declares in its manifest "arrays" goes into the array block
DIRECT = {"X": "x", "y": "y", "sample_weight": "weights"}
#: the core's RESERVED TEXTS keywords every method call takes beside X (capi/mojolearn_core.h, mojolearn_member_call_named
#: ABI 14: "feature_names_in", the caller's column names in Python's convention; "feature_names_by_name", R's, matched by
#: name): no method declares them, so a case's call may give them whatever the manifest says
RESERVED_KEYWORDS = {"feature_names_in", "feature_names_by_name"}
#: the reserved INT keyword of a fit through mojolearn_member_call_named: the count of classes its y's int32 codes are of
#: (capi/mojolearn_core_capi.mojo `_take_classes`); no method declares it
CLASSES_KEYWORD = "__classes__"
#: MOJOLEARN_CLASSES_LABELS: a fit's y of class codes given as the caller's labels, encoded by the core
CLASSES_LABELS = -1
#: MOJOLEARN_CLASSES_GIVEN: a fit's y as the caller holds it, its role decided by the core
CLASSES_GIVEN = -2


def member_case_files(tests_dir):
    """Every capi/tests/member_cases_<lane>.json under `tests_dir` as (lane, parsed document), in name order."""
    out = []
    for path in sorted(Path(tests_dir).glob("member_cases_*.json")):
        match = MEMBER_CASE_RE.match(path.name)
        if match is None:
            raise MemberCaseError("%s: a member case file is named member_cases_<lane>.json, <lane> of [a-z0-9_]"
                                  % path.name)
        try:
            out.append((match.group(1), json.loads(path.read_text(encoding="utf-8"))))
        except json.JSONDecodeError as err:
            raise MemberCaseError("%s: not JSON: %s" % (path.name, err))
    return out


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number_word(x):
    """A number, or one of the words "inf" / "-inf" / "nan" (the function cases' words for what JSON cannot hold)."""
    return _is_num(x) or x in ("inf", "-inf", "nan")


def _number(x):
    """A number word as a float ("inf" / "-inf" / "nan" read as Python reads them)."""
    return float(x)


def _names(items):
    return {i.get("name") for i in items or [] if isinstance(i, dict)}


def _constructor_names(e):
    """The names a construction or a set_params takes: the parameters' own and their aliases (the manifest's "aliases")."""
    return _names(e.get("params")) | {a for p in e.get("params") or [] for a in p.get("aliases") or ()}


#: the attributes every member state answers whatever its class lists (src/core/admission_feature_names.mojo: the
#: attribute "feature_names_in_" answers the names a fit kept from the reserved "feature_names_in" keyword)
STATE_ATTRIBUTES = frozenset({"feature_names_in_"})


class _Manifest:
    """The manifest's estimators by name (estimators of the same name: the first)."""

    def __init__(self, manifest):
        self.estimators = {}
        for e in manifest.get("estimators") or []:
            self.estimators.setdefault(e.get("name"), e)
        # version 2 (lane cases2): the public functions by path ("fft.fft"; a top-level function its name)
        self.functions = {}
        for f in manifest.get("functions") or []:
            if isinstance(f, dict):
                self.functions.setdefault(f.get("path") or f.get("name"), f)

    def estimator(self, name):
        return self.estimators.get(name)

    def function(self, path):
        return self.functions.get(path)

    def made_class(self, name):
        """The class a make of `name` answers: the manifest's "constructs" of a named constructor ("SCVI.load" ->
        "SCVI"), else the name itself."""
        e = self.estimators.get(name)
        return (e or {}).get("constructs") or name

    @staticmethod
    def method(e, name):
        for m in (e or {}).get("methods") or []:
            if m.get("name") == name:
                return m
        return None


class _Case:
    """One case being checked: where it is (for the error words), the states, blobs and outputs named so far."""

    def __init__(self, lane, index, raw):
        self.lane = lane
        self.where = "member_cases_%s.json case %d (%s)" % (lane, index, raw.get("name") if isinstance(raw, dict) else "?")
        self.states = {}   # "$k" -> the class name of the state (None: not known to the generator)
        self.blobs = {}    # "$k" -> the class name of the saved state
        self.outputs = {}  # "$k" -> the output names it holds (None: any name)
        self.elements = 0
        self.generated = 0  # elements made by fill rules (version 2)
        self.words = set()  # the version-2 words the case uses (the record's "words")
        self.member_names = set()  # the names of the case's estimator lists' members (keys of set_params / get_param)
        self.targets = set()  # the states whose last step is a regressor, so whose y is targets (`_reads_targets`)
        self.nested = {}  # "$k" -> {param: [(step name or "", "$state")]}, the states its construction was given

    def fail(self, words, call=None):
        raise MemberCaseError("%s%s: %s" % (self.where, "" if call is None else " call %d" % call, words))


def _reads_targets(case, construct, man):
    """Does the state made with the normalized construct values `construct` end in a regressor (a Pipeline's last step,
    itself a Pipeline or not)? Its fit's and score's y is then the targets, whatever its own schema role says (lane
    w933a: the default cases of Pipeline.predict and .score over a regressor sent y as labels and were refused "a
    Pipeline member reads y as dense host float32 targets")."""
    steps = next((c["refs"] for c in construct if c["param"] == "steps" and c.get("refs")), None)
    if not steps:
        return False
    return steps[-1] in case.targets \
        or (man.estimator(case.states.get(steps[-1])) or {}).get("role") == "regressor"


def _nested(construct):
    """The states a normalized construction names, by its parameter: [(the step's name, "" for one estimator, "$k")]."""
    out = {}
    for c in construct:
        if c.get("ref"):
            out[c["param"]] = [("", c["ref"])]
        elif c.get("refs"):
            out[c["param"]] = list(zip(c.get("names") or [""] * len(c["refs"]), c["refs"]))
    return out


def _array_keywords(m):
    """The fit keywords of the method `m` whose value travels in the call's array block (the manifest's "array_block":
    GradientBoosting's eval_set, group_id, pairs)."""
    return {p.get("name") for p in (m or {}).get("params") or [] if isinstance(p, dict) and p.get("array_block")}


def tuple_keywords(m):
    """{keyword: its items} of the fit keywords of `m` whose value is a tuple of arrays (GradientBoosting's
    eval_set=(X_eval, y_eval)): given as one array an item, one behind the other under the one key, at most so many. The
    one rule, of the schema's rows and the manifest's (gen_member_schema.py, check_verify_test_words.py)."""
    return {p["name"]: p["tuple_items"] for p in (m or {}).get("params") or []
            if isinstance(p, dict) and p.get("array_block") and _is_int(p.get("tuple_items"))}


def _forwarded(case, on, m, man):
    """(value keywords, array keywords) that the method `m` of the state `on` hands on to the estimators it holds, for
    a method whose manifest row says so ("fit_keywords_of": RFE.fit(X, y, group_id=...) over a ranking booster), each
    under the name the caller writes: the fit's own keyword over one estimator, <step>__<keyword> over named steps."""
    values, arrays = set(), set()
    for step, ref in case.nested.get(on, {}).get((m or {}).get("fit_keywords_of"), ()):
        fit = man.method(man.estimator(case.states.get(ref)), "fit")
        if fit is None:
            continue
        inner_values, inner_arrays = _forwarded(case, ref, fit, man)
        inner_arrays |= _array_keywords(fit) | _names(fit.get("arrays")) | (_names(fit.get("inputs")) & {"sample_weight"})
        inner_values |= _names(fit.get("params")) - _array_keywords(fit)
        at = step + "__" if step else ""
        values |= {at + k for k in inner_values}
        arrays |= {at + k for k in inner_arrays}
    return values, arrays


def _check_keys(case, given, allowed, what, call=None):
    if not isinstance(given, dict):
        case.fail("%s is an object" % what, call)
    unknown = sorted(set(given) - allowed)
    if unknown:
        case.fail("%s has the unknown key(s) %s (it takes %s)" % (what, ", ".join(unknown), ", ".join(sorted(allowed))),
                  call)


def _refs(case, refs, names, what, call):
    """An estimator list's refs (states made earlier, or "drop" / "passthrough") and its names ([]: a plain list)."""
    if not isinstance(refs, list) or not refs or not all(
            isinstance(r, str) and (r in case.states or r in HANDLE_WORDS) for r in refs):
        case.fail("%s's refs name states made earlier (or drop / passthrough)" % what, call)
    names = [] if names is None else names
    if not isinstance(names, list) or (names and len(names) != len(refs)) or not all(isinstance(n, str) for n in names):
        case.fail("%s's names are one text per ref (or absent: a plain list)" % what, call)
    case.words.add("refs")
    case.member_names.update(names)  # a named member is a set_params / get_param key (scikit-learn's get_params)
    return list(refs), list(names)


def _dict(case, given, numeric, what, call):
    """A dict value, normalized: dict_keys (texts), dict_numbers ("nan" for a text item), dict_texts ("" for a number),
    numeric_keys (the keys are numbers: MOJOLEARN_VALUE_DICT with texts NULL)."""
    if not isinstance(given, dict) or not given:
        case.fail("%s's dict is a non-empty object" % what, call)
    if not isinstance(numeric, bool):
        case.fail("%s's numeric_keys is true or false" % what, call)
    keys, numbers, texts = [], [], []
    for k, v in given.items():
        if numeric:
            try:
                float(k)
            except ValueError:
                case.fail("%s: numeric_keys, but the key %r is no number" % (what, k), call)
        if isinstance(v, bool):
            numbers.append(1.0 if v else 0.0)
            texts.append("")
        elif _is_number_word(v):
            numbers.append(_number(v))
            texts.append("")
        elif isinstance(v, str) and not numeric:
            numbers.append("nan")
            texts.append(v)
        else:
            case.fail("%s: a dict value is a number, true / false or a text (text keys only)" % what, call)
        keys.append(k)
    case.words.add("dict")
    case.elements += 2 * len(keys)
    return {"dict_keys": keys, "dict_numbers": numbers, "dict_texts": texts, "numeric_keys": numeric}


def _tree(case, nodes, what, call):
    """A nested value's nodes (kind "tree"), pre-order, each {kind (TREE_NODE_KINDS), count (a container's children:
    a dict's or a record's ENTRIES, each a key node then its value node), integer, number, text}, normalized with
    every key present. Layout only: the root's subtree must be exactly the nodes given (the C runner lays them into
    MOJOLEARN_VALUE_TREE's buffers as given; what the nodes MEAN is the library's to accept or refuse)."""
    if not isinstance(nodes, list) or not nodes:
        case.fail("%s's nodes are a non-empty list" % what, call)
    out, owed = [], 1
    for node in nodes:
        if not isinstance(node, dict) or set(node) - TREE_NODE_KEYS or node.get("kind") not in TREE_NODE_KINDS:
            case.fail("%s's node is {kind (%s), count, integer, number, text}" % (what, " / ".join(TREE_NODE_KINDS)),
                      call)
        kind = node["kind"]
        count = node.get("count", 0)
        if not _is_int(count) or count < 0 or (count and kind not in TREE_CONTAINERS):
            case.fail("%s: a node's count is a container's child count (%s)" % (what, " / ".join(TREE_CONTAINERS)),
                      call)
        if owed <= 0:
            case.fail("%s: more nodes than the root's subtree holds" % what, call)
        owed += (2 * count if kind in ("dict", "record") else count) - 1
        integer, number, text = node.get("integer", 0), node.get("number", 0.0), node.get("text", "")
        if not _is_int(integer) or not _is_number_word(number) or not isinstance(text, str):
            case.fail("%s: a node's integer is an integer, its number a number, its text a text" % what, call)
        out.append({"kind": kind, "count": count, "integer": integer, "number": _number(number), "text": text})
    if owed != 0:
        case.fail("%s: the root's subtree needs %d more node(s)" % (what, owed), call)
    case.elements += len(out)
    case.words.add("tree")
    return out


def _construct(case, items, params, lenient, call=None):
    """The construct values ({param, kind, value, cols}), each param one of the estimator's (unless the case expects
    the construction refused: `lenient`), normalized with cols always given. Version 2 (lane cases2): `{param, ref}`
    (kind "estimator"), `{param, refs, names}` (kind "estimators"), kinds integers / texts / dict, and a 1-D array
    (cols 0 or absent: `value` a flat list)."""
    if not isinstance(items, list):
        case.fail("construct is a list", call)
    out = []
    for c in items:
        _check_keys(case, c, CONSTRUCT_KEYS, "a construct value", call)
        if not isinstance(c.get("param"), str):
            case.fail("a construct value names its param", call)
        if params is not None and c["param"] not in params and not lenient:
            case.fail("%s is no parameter of the estimator (a case of an unknown parameter expects its refusal)"
                      % c["param"], call)
        if "ref" in c or "refs" in c:
            if set(c) - {"param", "ref", "refs", "names"} or ("ref" in c) == ("refs" in c):
                case.fail("construct %s is {param, ref} or {param, refs, names}" % c["param"], call)
            n = {"param": c["param"], "kind": "estimator", "value": None, "cols": 0, "ref": "", "refs": [], "names": []}
            if "ref" in c:
                if not isinstance(c["ref"], str) or c["ref"] not in case.states:
                    case.fail("construct %s's ref names a state made earlier ($self, a make / load / clone's as)"
                              % c["param"], call)
                n["ref"] = c["ref"]
                case.words.add("ref")
            else:
                n["kind"] = "estimators"
                n["refs"], n["names"] = _refs(case, c["refs"], c.get("names"), "construct " + c["param"], call)
            out.append(n)
            continue
        if "saved" in c:
            if set(c) != {"param", "saved"} or not isinstance(c["saved"], str) or c["saved"] not in case.blobs:
                case.fail("construct %s is {param, saved}, naming an earlier save's (or damage's) as" % c["param"], call)
            out.append({"param": c["param"], "kind": "saved", "value": None, "cols": 0, "saved": c["saved"]})
            case.words.add("saved_bytes")
            continue
        kind, value = c.get("kind"), c.get("value")
        if kind not in CONSTRUCT_KINDS:
            case.fail("a construct value is {param, kind (%s), value, cols}" % " / ".join(CONSTRUCT_KINDS), call)
        if kind == "tree":
            # a nested value (MOJOLEARN_VALUE_TREE) by its nodes (`_tree`); never under "value"
            if set(c) - {"param", "kind", "nodes"}:
                case.fail("construct %s is {param, kind: tree, nodes}" % c["param"], call)
            out.append({"param": c["param"], "kind": "tree", "value": None, "cols": 0,
                        "nodes": _tree(case, c.get("nodes"), "construct " + c["param"], call)})
            continue
        if kind == "dict":
            # section 8.1: the items under "dict", as a call value's (never under "value")
            if set(c) - {"param", "kind", "dict", "numeric_keys"}:
                case.fail("construct %s is {param, kind: dict, dict, numeric_keys}" % c["param"], call)
            n = {"param": c["param"], "kind": "dict", "value": None, "cols": 0}
            n.update(_dict(case, c.get("dict"), c.get("numeric_keys", False), "construct " + c["param"], call))
            out.append(n)
            continue
        if ("names" in c or "numeric_keys" in c or "dict" in c) and kind != "dict":
            case.fail("construct %s: names / dict / numeric_keys belong to refs / a dict" % c["param"], call)
        cols = c.get("cols", 0)
        if kind == "array" and (cols == 0 or "cols" not in c):
            # version 2: a 1-D construct array (cols 0): `value` the flat list (cr_construct_values' vector form)
            if not isinstance(value, list) or not all(_is_number_word(x) for x in value):
                case.fail("vector value %s is a flat list of numbers (cols 0)" % c["param"], call)
            case.elements += len(value)
            case.words.add("vector")
            cols = 0
        elif kind == "array":
            if not _is_int(cols) or cols < 1 or not isinstance(value, list) or not all(
                    isinstance(row, list) and len(row) == cols and all(_is_number_word(x) for x in row) for row in value):
                case.fail("array value %s is a list of rows of `cols` numbers each" % c["param"], call)
            case.elements += cols * len(value)
        elif kind == "integers":
            if not isinstance(value, list) or not all(_is_int(x) for x in value):
                case.fail("integers value %s is a list of integers" % c["param"], call)
            case.elements += len(value)
            case.words.add("construct_lists")
        elif kind == "texts":
            if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                case.fail("texts value %s is a list of texts" % c["param"], call)
            case.words.add("construct_lists")
        elif kind == "numbers":
            if not isinstance(value, list) or not all(_is_number_word(x) for x in value):
                case.fail("numbers value %s is a list of numbers" % c["param"], call)
            case.elements += len(value)
        elif kind == "int" and not _is_int(value):
            case.fail("int value %s is an integer" % c["param"], call)
        elif kind == "float" and not _is_number_word(value):
            case.fail("float value %s is a number" % c["param"], call)
        elif kind == "bool" and not isinstance(value, bool):
            case.fail("bool value %s is true or false" % c["param"], call)
        elif kind in ("str", "object") and not isinstance(value, str):
            case.fail("%s value %s is a text" % (kind, c["param"]), call)
        out.append({"param": c["param"], "kind": kind, "value": None if kind == "None" else value,
                    "cols": cols if kind == "array" else 0})
    return out


def _shaped(case, v, n, count, default_dtype, key, call):
    """lane w560-array-params: an array / integers value's "shape" (1 .. 8 non-negative extents holding its `count`
    elements) and "dtype" (SHAPED_DTYPES), copied into the normalized value `n`; the C runner then passes the value as
    one strided descriptor of that shape and element type (capi/tests/member_cases_run.h `mc_shaped_value`), as an
    adapter passes a caller's array. Neither given: nothing (the value travels as before); a dtype needs a shape."""
    if "shape" not in v and "dtype" not in v:
        return
    shape, dtype = v.get("shape"), v.get("dtype", default_dtype)
    if (not isinstance(shape, list) or not 1 <= len(shape) <= 8 or not all(_is_int(e) and e >= 0 for e in shape)
            or math.prod(shape) != count or dtype not in SHAPED_DTYPES):
        case.fail("value %s: shape is 1 .. 8 extents holding its %d elements and dtype one of %s" % (
            key, count, " / ".join(SHAPED_DTYPES)), call)
    n["shape"], n["dtype"] = list(shape), dtype
    case.words.add("shaped_value")


def _values(case, items, allowed, lenient, call=None):
    """A call's (or set_params') values in the function cases' form, or {key, ref} naming a state made earlier (passed
    as MOJOLEARN_VALUE_ESTIMATOR). Normalized: key, kind ("estimator" for a ref), number, integer, text, tuple, texts,
    integers, ref, each present."""
    if not isinstance(items, list):
        case.fail("values is a list", call)
    out = []
    for v in items:
        _check_keys(case, v, VALUE_KEYS, "a value", call)
        key = v.get("key")
        if not isinstance(key, str):
            case.fail("a value has a key", call)
        if allowed is not None and key not in allowed and not lenient:
            case.fail("%s is not a keyword of this call (%s); a case of an unknown keyword expects its refusal"
                      % (key, ", ".join(sorted(allowed)) or "none"), call)
        n = {"key": key, "kind": v.get("kind"), "number": 0.0, "integer": 0, "text": None, "tuple": [], "texts": [],
             "integers": [], "ref": ""}
        if "refs" in v:
            # version 2: an ESTIMATOR_LIST value
            if set(v) - {"key", "refs", "names"}:
                case.fail("value %s is {key, refs, names}" % key, call)
            n["kind"] = "estimators"
            n["refs"], n["names"] = _refs(case, v["refs"], v.get("names"), "value " + key, call)
            n["integer"] = len(n["refs"])
            out.append(n)
            continue
        if "from" in v:
            # version 2: a value read from an earlier output (a session's tensor id, a count)
            if set(v) - {"key", "from", "kind"} or v.get("kind") not in FROM_KINDS:
                case.fail("value %s is {key, from: \"$k.field\", kind (%s)}" % (key, " / ".join(FROM_KINDS)), call)
            _out_ref(case, v["from"], "value %s's from" % key, call)
            n["from"] = v["from"]
            case.words.add("from")
            out.append(n)
            continue
        if v.get("kind") == "tree":
            # a nested value (MOJOLEARN_VALUE_TREE) by its nodes (`_tree`)
            if set(v) - {"key", "kind", "nodes"}:
                case.fail("value %s is {key, kind: tree, nodes}" % key, call)
            n["nodes"] = _tree(case, v.get("nodes"), "value " + key, call)
            n["integer"] = len(n["nodes"])
            out.append(n)
            continue
        if v.get("kind") == "dict":
            if set(v) - {"key", "kind", "dict", "numeric_keys"}:
                case.fail("value %s is {key, kind: dict, dict, numeric_keys}" % key, call)
            n.update(_dict(case, v.get("dict"), v.get("numeric_keys", False), "value " + key, call))
            n["integer"] = len(n["dict_keys"])
            out.append(n)
            continue
        if v.get("kind") == "array":
            # version 2: MOJOLEARN_VALUE_ARRAY (integer: the count, number: cols, tuple: the elements row-major)
            cols = v.get("cols", 0)
            if set(v) - {"key", "kind", "tuple", "cols", "shape", "dtype"} or not isinstance(v.get("tuple"), list) or not all(
                    _is_number_word(x) for x in v["tuple"]) or not _is_int(cols) or cols < 0 or (
                    cols and len(v["tuple"]) % cols):
                case.fail("array value %s is {key, kind: array, tuple (its elements), cols (0: a vector), shape, "
                          "dtype}" % key, call)
            n["tuple"], n["integer"], n["number"], n["cols"] = v["tuple"], len(v["tuple"]), float(cols), cols
            _shaped(case, v, n, len(v["tuple"]), "F64", key, call)
            case.elements += len(v["tuple"])
            case.words.add("array_value")
            out.append(n)
            continue
        if set(v) & {"names", "dict", "numeric_keys", "cols"}:
            case.fail("value %s: names / dict / numeric_keys / cols belong to refs / a dict / an array" % key, call)
        if "ref" in v:
            if set(v) - {"key", "ref"} or not isinstance(v["ref"], str) or v["ref"] not in case.states:
                case.fail("value %s's ref names a state made earlier in the case ($self, a make / load / clone's as)"
                          % key, call)
            n["kind"], n["ref"] = "estimator", v["ref"]
            out.append(n)
            continue
        kind = v.get("kind")
        if kind not in VALUE_KINDS:
            case.fail("value %s's kind is one of %s (or a ref)" % (key, " / ".join(VALUE_KINDS)), call)
        if "number" in v:
            if not _is_number_word(v["number"]):
                case.fail("value %s's number is a number" % key, call)
            n["number"] = _number(v["number"])
        if "integer" in v:
            if not (_is_int(v["integer"]) or isinstance(v["integer"], bool)):
                case.fail("value %s's integer is an integer" % key, call)
            n["integer"] = int(v["integer"])
            if "number" not in v:
                n["number"] = float(n["integer"])
        if "flags" in v:
            # the header's MOJOLEARN_VALUE_* flag bits or-ed into the kind (MOJOLEARN_VALUE_UNTYPED 1024: an int with its
            # decimal spelling in "text", the one form of an integer outside int64), passed as given
            if not _is_int(v["flags"]) or v["flags"] < 0:
                case.fail("value %s's flags is a non-negative integer" % key, call)
            n["flags"] = int(v["flags"])
            if kind == "int" and isinstance(v.get("text"), str):
                n["text"] = v["text"]
        if kind == "str" or kind == "object":
            if not isinstance(v.get("text"), str):
                case.fail("%s value %s gives its text" % (kind, key), call)
            n["text"] = v["text"]
        elif kind == "numbers":
            if not isinstance(v.get("tuple"), list) or not all(_is_number_word(x) for x in v["tuple"]):
                case.fail("numbers value %s gives its tuple" % key, call)
            n["tuple"], n["integer"] = v["tuple"], len(v["tuple"])
            case.elements += len(v["tuple"])
        elif kind == "integers":
            if not isinstance(v.get("integers"), list) or not all(_is_int(x) for x in v["integers"]):
                case.fail("integers value %s gives its integers" % key, call)
            n["integers"], n["integer"] = v["integers"], len(v["integers"])
            _shaped(case, v, n, len(v["integers"]), "I64", key, call)
            case.elements += len(v["integers"])
        elif kind == "texts":
            if not isinstance(v.get("texts"), list) or not all(isinstance(x, str) for x in v["texts"]):
                case.fail("texts value %s gives its texts" % key, call)
            n["texts"], n["integer"] = v["texts"], len(v["texts"])
        elif kind == "bool" and "integer" not in v and "number" not in v:
            case.fail("bool value %s gives its integer (1 / 0)" % key, call)
        out.append(n)
    if not lenient:
        # lane w933a: a key given again JOINS the list it already holds, for tensors of earlier answers alone
        # (member_cases_run.h `mc_values_h`, as core/verify_run.mojo `_append_product`); any other value is given once
        # (the library refuses it, "got multiple values for keyword argument", on the machine that replays the case)
        met = {}
        for n in out:
            joins = n["kind"] == "tensors" and "from" in n
            if n["key"] in met and not (joins and met[n["key"]]):
                case.fail("value %s is given twice: only tensors of earlier answers ({key, from, kind: tensors}) join "
                          "into one list" % n["key"], call)
            met[n["key"]] = joins
    return out


def _fill(case, rule, dtype, count, key, call):
    """A fill rule (section 8.2), normalized with every FILL_KEYS key present."""
    if not isinstance(rule, dict) or rule.get("rule") not in FILL_RULES or set(rule) - {"rule"} != set(
            FILL_RULES[rule["rule"]]):
        case.fail("array %s's fill is {rule (%s) and exactly its keys}" % (key, " / ".join(FILL_RULES)), call)
    n = {"rule": rule["rule"], "start": 0.0, "step": 0.0, "stop": 0.0, "seed": 0, "lo": 0.0, "hi": 0.0, "values": [],
         "times": 0}
    for k in ("start", "step", "stop", "lo", "hi"):
        if k in rule:
            if not _is_num(rule[k]):
                case.fail("array %s's fill %s is a number" % (key, k), call)
            n[k] = rule[k]
    if "seed" in rule:
        if not _is_int(rule["seed"]) or not 1 <= rule["seed"] < LCG_M:
            case.fail("array %s's lcg seed is an integer in 1 .. %d" % (key, LCG_M - 1), call)
        n["seed"] = rule["seed"]
        # (F16 is real as F32 / F64: member_cases_run.h `mc_fill_bytes` writes its values as half bits)
        if dtype not in ("F32", "F64", "F16") and not (_is_int(rule["lo"]) and _is_int(rule["hi"]) and rule["lo"] <= rule["hi"]):
            case.fail("array %s's lcg of an integer dtype has integer lo <= hi" % key, call)
    if "values" in rule:
        if not isinstance(rule["values"], list) or not rule["values"] or not all(
                _is_number_word(x) for x in rule["values"]):
            case.fail("array %s's fill values are a non-empty list of numbers" % key, call)
        n["values"] = rule["values"]
        case.elements += len(rule["values"])
    if "times" in rule:
        if not _is_int(rule["times"]) or rule["times"] < 1:
            case.fail("array %s's repeat times is a positive integer" % key, call)
        n["times"] = rule["times"]
    if dtype in ("TEXT", "C64", "C128"):
        case.fail("array %s: a fill makes real or integer elements (not %s)" % (key, dtype), call)
    case.generated += count
    case.words.add("fill")
    return n


def _bits_words(case, words, size, what, call):
    """Hex words, each 2 x `size` digits (section 8.2)."""
    if not isinstance(words, list) or not all(
            isinstance(w, str) and len(w) == 2 * size and HEX_RE.match(w) for w in words):
        case.fail("%s's bits are hex words of %d digits each" % (what, 2 * size), call)
    case.words.add("bits")
    case.elements += len(words)
    return [w.lower() for w in words]


#: the bytes of one stored element of a case dtype (a complex element's PART: its words are its parts)
DTYPE_BYTES = {"F32": 4, "F64": 8, "I32": 4, "I64": 8, "U8": 1, "BF16": 2, "U32": 4, "I8": 1, "C64": 4, "C128": 8,
               "BOOL": 1, "DATETIME_NS": 8, "F16": 2}


def _table(case, given, key, call):
    """A TABLE X (capi/mojolearn_core.h mojolearn_table, MOJOLEARN_X_TABLE): its columns, each the list of its rows'
    cells as the case gives them, laid by the runner as one MOJOLEARN_COLUMN_CELLS piece per column with each cell's
    exact kind: an integer or a boolean (MOJOLEARN_CELL_INTEGER), a float (MOJOLEARN_CELL_REAL), a text
    (MOJOLEARN_CELL_TEXT, its UTF-8 bytes), null (MOJOLEARN_CELL_NONE). Every column holds the same number of rows (at
    least one). Nothing about what the cells mean is checked (that is the library's)."""
    if not isinstance(given, list) or not given or not all(isinstance(col, list) for col in given) or \
            len({len(col) for col in given}) != 1 or not given[0]:
        case.fail("table array %s is a list of columns, each a list of the same number (at least one) of cells" % key,
                  call)
    for col in given:
        if not all(cell is None or isinstance(cell, (bool, int, float, str)) for cell in col):
            case.fail("table array %s's cells are numbers, booleans, texts or null" % key, call)
    case.elements += sum(len(col) for col in given)
    case.words.add("table")
    return given


def _sparse(case, given, key, call):
    """A sparse array (the C descriptor's parts, laid as given): {layout (csr / csc / coo), rows, cols, nnz, indptr,
    indices, data (each {dtype, data}: a CSR / CSC's pointers, its indices, its values; COO: row, col, values),
    counts (the three counts the descriptor carries with MOJOLEARN_SPARSE_COUNTED; default the parts' lengths; a case
    may state SMALLER ones to test the library's refusal, never larger: the library would read past a part), canonical}.
    `data` absent: the pattern form (a NULL values array). Normalized with every key present; nothing is checked about
    what the parts mean (that is the library's)."""
    if not isinstance(given, dict) or set(given) - SPARSE_KEYS or given.get("layout") not in SPARSE_LAYOUTS:
        case.fail("sparse array %s is {layout (%s), rows, cols, nnz, indptr, indices, data, counts, canonical}"
                  % (key, " / ".join(SPARSE_LAYOUTS)), call)
    for k in ("rows", "cols", "nnz"):
        if not _is_int(given.get(k)):
            case.fail("sparse array %s's %s is an integer (a negative one is the library's to refuse)" % (key, k), call)
    parts = []
    for name in ("indptr", "indices", "data"):
        part = given.get(name)
        if part is None and name == "data":
            parts.append({"dtype": "", "data": []})
            continue
        if not isinstance(part, dict) or set(part) != SPARSE_PART_KEYS or part["dtype"] not in DTYPES or \
                part["dtype"] in ("TEXT", "C64", "C128") or not isinstance(part["data"], list) or \
                not all(_is_number_word(x) for x in part["data"]):
            case.fail("sparse array %s's %s is {dtype, data} of numbers" % (key, name), call)
        case.elements += len(part["data"])
        parts.append({"dtype": part["dtype"], "data": part["data"]})
    lengths = [len(p["data"]) for p in parts]
    counts = given.get("counts", lengths)
    if not isinstance(counts, list) or len(counts) != 3 or not all(_is_int(x) and 0 <= x for x in counts) or any(
            counts[k] > lengths[k] for k in range(3)):
        case.fail("sparse array %s's counts are three integers, none past its part's length %s" % (key, lengths),
                  call)
    canonical = given.get("canonical", False)
    if not isinstance(canonical, bool):
        case.fail("sparse array %s's canonical is true or false" % key, call)
    case.words.add("sparse")
    return {"layout": SPARSE_LAYOUTS[given["layout"]], "rows": given["rows"], "cols": given["cols"],
            "nnz": given["nnz"], "indptr": parts[0], "indices": parts[1], "data": parts[2], "counts": counts,
            "canonical": canonical}


def _dsts(case, given, call):
    """A block of output arrays a method call writes in place: {dtype, count and shape (count arrays of one shape) |
    shapes (one shape each)}, normalized to {dtype, shapes}. The runner hands them to mojolearn_member_call_named as
    zeroed host arrays and answers their elements, dst after dst, as the call's one field "dsts" (rank 1)."""
    if not isinstance(given, dict) or set(given) - DSTS_KEYS or given.get("dtype") not in DTYPES or \
            given["dtype"] in ("TEXT", "C64", "C128") or ("shapes" in given) == ("count" in given or "shape" in given):
        case.fail("dsts is {dtype, count, shape} or {dtype, shapes}", call)
    if "shapes" in given:
        shapes = given["shapes"]
    else:
        if not _is_int(given.get("count")) or given["count"] < 1:
            case.fail("dsts' count is a positive integer", call)
        shapes = [given.get("shape")] * given["count"]
    if not isinstance(shapes, list) or not shapes or not all(
            isinstance(s, list) and 1 <= len(s) <= 8 and all(_is_int(e) and e >= 0 for e in s) for s in shapes):
        case.fail("each dst's shape is a list of 1 .. 8 extents", call)
    case.words.add("dsts")
    return {"dtype": given["dtype"], "shapes": [list(s) for s in shapes]}


def _arrays(case, items, method, call, lenient=False, function=None, forwarded=frozenset()):
    """A call's arrays: literal ({key, dtype, rows, cols | shape, data}) or {key, ref: "$k.field"} (an earlier
    output, passed in its own dtype and shape). Normalized: key, to ("x" / "y" / "weights" / "block"), dtype, shape,
    data, ref, each present. `to`: an array the method declares in its manifest "arrays" goes to the array block; X,
    y and sample_weight of its "inputs" to the descriptors (a method the manifest does not list: the names alone).
    Version 2: `bits` or `fill` for data, a ref's `shape` (reshape); a function call's arrays all go to the block; an
    undeclared array is admitted (to the block) in a call that expects a refusal (`lenient`)."""
    if not isinstance(items, list):
        case.fail("arrays is a list", call)
    declared = _names((method or {}).get("arrays"))
    # a keyword the manifest types as an array (HistGradientBoosting.fit's X_val, y_val, sample_weight_val) may be
    # given as a named array of the block as well as a keyword value; the core's fit-array admission reads both
    declared |= {p.get("name") for p in (method or {}).get("params") or []
                 if isinstance(p, dict) and "array" in str(p.get("value") or "").split("|")}
    # a keyword the manifest marks "array_block" (eval_set, a tuple of arrays: one entry an item under the one key),
    # and the array keywords the method forwards to the estimator it holds (`_forwarded`)
    declared |= _array_keywords(method) | (forwarded - set(DIRECT))
    inputs = _names((method or {}).get("inputs"))
    if method is not None and method.get("python_ragged") == LABEL_SETS_RAGGED:
        # a label-set method (MultiLabelBinarizer's fit / transform / fit_transform): no inputs, one variadic block
        # array "y", each sample's labels one entry keyed "y" (adapter_templates/plan.py `method_plan`: the plan every
        # adapter is generated from; the manifest's raw inputs still list X / y). Lane cases-fix (mlb-fix FOR cases2).
        declared, inputs = {"y"}, set()
    out = []
    for a in items:
        _check_keys(case, a, ARRAY_KEYS, "an array", call)
        key = a.get("key")
        if not isinstance(key, str):
            case.fail("an array has a key", call)
        every = EVERY_FIELD_RE.match(a["ref"]) if isinstance(a.get("ref"), str) else None
        if every is not None:
            # (EVERY_FIELD: every field of an earlier answer, each under its own name, into the block of a method whose
            # arrays the caller names (a state_dict-like load); never X / y / sample_weight, never reshaped; a function's
            # arrays are named by the function, so never there)
            if set(a) - {"key", "ref"} or every.group(1) not in case.outputs or function is not None or (
                    method is not None and not lenient and not (method.get("arrays_named") or method.get("named"))):
                case.fail("array %s's ref \"$k.*\" (every field of $k, $k an earlier call's as) is {key, ref}, given to "
                          "a method whose arrays the caller names" % key, call)
            case.words.add("every_field")
            out.append({"key": key, "to": "block", "dtype": "", "shape": [], "data": [], "ref": a["ref"]})
            continue
        if function is not None:
            to = "block"
            # (an item of an ARRAY LIST is keyed "<list>.<name or i>": function_smoke.c passes it so)
            lists = {a.get("name") for a in function.get("arrays") or [] if isinstance(a, dict) and a.get("list")}
            if function and key not in _names(function.get("arrays")) and key.split(".")[0] not in lists \
                    and not lenient:
                case.fail("array %s is no array of the function (%s)" % (
                    key, ", ".join(sorted(_names(function.get("arrays")))) or "none"), call)
        elif key in declared:
            to = "block"
        elif key in DIRECT and (method is None or key in inputs):
            to = DIRECT[key]
        elif method is not None and (method.get("arrays_named") or method.get("named") is True):
            # the caller names this method's arrays (Sequential.load_state_dict's "0.weight": a mapping's tensors, one
            # variadic declared array holding them all): the key is the caller's, the core's own names judge it
            to = "block"
        elif lenient or method is None:
            # method None: a state whose class is the core's answer (taken by `states`), whose calls are not checked
            # by name (lane cases-fix, 2026-12-09: Program.run's `arrays`, DistributedProgram.fit's `targets`); every
            # array but X / y / sample_weight is a block array, as the manifest would declare it
            to = "block"
        else:
            case.fail("array %s is neither an array the method declares (%s) nor one of its inputs X / y / "
                      "sample_weight (%s)" % (key, ", ".join(sorted(declared)) or "none",
                                              ", ".join(sorted(inputs & set(DIRECT))) or "none"), call)
        if "none" in a:
            if set(a) - {"key", "none"} or a["none"] is not True:
                case.fail("none array %s is {key, none: true}" % key, call)
            case.words.add("none")
            out.append({"key": key, "to": to, "dtype": "", "shape": [], "data": [], "ref": "", "none": True})
            continue
        if "sparse" in a:
            if set(a) - {"key", "sparse"}:
                case.fail("sparse array %s is {key, sparse}" % key, call)
            out.append({"key": key, "to": to, "dtype": "", "shape": [], "data": [], "ref": "",
                        "sparse": _sparse(case, a["sparse"], key, call)})
            continue
        if "table" in a:
            if set(a) - {"key", "table"} or function is not None:
                case.fail("table array %s is {key, table}, an input of a method (function_smoke.c reads no table)"
                          % key, call)
            out.append({"key": key, "to": to, "dtype": "", "shape": [], "data": [], "ref": "",
                        "table": _table(case, a["table"], key, call)})
            continue
        if "ref" in a:
            match = OUT_REF_RE.match(a["ref"]) if isinstance(a["ref"], str) else None
            if set(a) - {"key", "ref", "shape"} or match is None or match.group(1) not in case.outputs:
                case.fail("array %s's ref is \"$k.field\", $k an earlier call's as" % key, call)
            shape = []
            if "shape" in a:
                shape = a["shape"]
                if not isinstance(shape, list) or not shape or len(shape) > 8 or not all(
                        _is_int(e) and e >= 0 for e in shape):
                    case.fail("array %s's reshape is a list of 1 .. 8 extents" % key, call)
                case.words.add("reshape")
            out.append({"key": key, "to": to, "dtype": "", "shape": shape, "data": [], "ref": a["ref"]})
            continue
        dtype = a.get("dtype")
        if "text_hex" in a:
            # TEXT GIVEN AS BYTES (V2_WORDS "text_hex"): a method's TEXT vector, each value's bytes spelled in hex
            hexes = a["text_hex"]
            shape = a.get("shape")
            if function is not None or dtype != "TEXT" or set(a) - {"key", "dtype", "shape", "text_hex"} or \
                    not isinstance(hexes, list) or not isinstance(shape, list) or len(shape) != 1 or \
                    shape[0] != len(hexes) or not all(
                        isinstance(h, str) and h and len(h) % 2 == 0 and HEX_RE.match(h)
                        and "00" not in [h[i:i + 2] for i in range(0, len(h), 2)] for h in hexes):
                case.fail("array %s given by text_hex is {key, dtype TEXT, shape [n], text_hex: n texts of hex digit "
                          "pairs, none of them 00}, an input of a method" % key, call)
            case.words.add("text_hex")
            case.elements += len(hexes)
            out.append({"key": key, "to": to, "dtype": dtype, "shape": shape, "data": [], "ref": "",
                        "text_hex": [h.lower() for h in hexes]})
            continue
        if dtype not in DTYPES or sum(1 for k in ("data", "bits", "fill") if k in a) != 1 or (
                "data" in a and not isinstance(a["data"], list)):
            case.fail("array %s is {key, dtype (%s), rows, cols | shape, and one of data / bits / fill}"
                      % (key, " / ".join(DTYPES)), call)
        if "bits" in a or "fill" in a:
            if "shape" not in a or not isinstance(a["shape"], list) or len(a["shape"]) > 8 or not all(
                    _is_int(e) and e >= 0 for e in a["shape"]):
                case.fail("array %s given by bits / fill states its shape (at most 8 extents)" % key, call)
            if dtype == "TEXT":
                case.fail("a TEXT array %s gives its texts as data" % key, call)
            shape = a["shape"]
            count = DTYPE_PARTS.get(dtype, 1)
            for e in shape:
                count *= e
            n = {"key": key, "to": to, "dtype": dtype, "shape": shape, "data": [], "ref": ""}
            if "bits" in a:
                n["bits"] = _bits_words(case, a["bits"], DTYPE_BYTES[dtype], "array " + key, call)
                if len(n["bits"]) != count:
                    case.fail("array %s holds %d words, its shape %s needs %d" % (key, len(n["bits"]), shape, count),
                              call)
            else:
                n["fill"] = _fill(case, a["fill"], dtype, count, key, call)
            if "strides" in a:
                n["strides"] = _strides(case, a["strides"], shape, dtype, key, call)
            if "int_na" in a:
                n["int_na"] = _int_na(case, a["int_na"], shape, dtype, key, call, function)
            out.append(n)
            continue
        if "shape" in a:
            shape = a["shape"]
            if not isinstance(shape, list) or len(shape) > 8 or not all(_is_int(e) and e >= 0 for e in shape):
                case.fail("array %s's shape is a list of at most 8 extents" % key, call)
        else:
            rows, cols = a.get("rows"), a.get("cols", 0)
            if not _is_int(rows) or not _is_int(cols) or rows < 0 or cols < 0:
                case.fail("array %s gives rows and cols (0: a vector), or its shape" % key, call)
            shape = [rows] if cols == 0 else [rows, cols]
        data = a["data"]
        if dtype == "TEXT":
            matrix = to == "y" and len(shape) == 2  # labels of several outputs, or one a step: row by row
            if not (len(shape) == 1 or matrix) or len(data) != shape[0] * (shape[1] if matrix else 1) or not all(
                    isinstance(s, str) for s in data):
                case.fail("TEXT array %s is a vector of texts (shape [n], n texts), or a y of n x k (shape [n, k], "
                          "n * k texts)" % key, call)
        else:
            count = DTYPE_PARTS.get(dtype, 1)
            for e in shape:
                count *= e
            if len(data) != count:
                case.fail("array %s holds %d elements, its shape %s needs %d" % (key, len(data), shape, count), call)
            if not all(_is_number_word(x) for x in data):
                case.fail("array %s's data are numbers (\"inf\" / \"-inf\" / \"nan\" for those)" % key, call)
            if dtype in INT_DTYPES and not all(_is_int(x) for x in data):
                case.fail("array %s's data are integers (dtype %s)" % (key, dtype), call)
        case.elements += len(data)
        n = {"key": key, "to": to, "dtype": dtype, "shape": shape, "data": data, "ref": ""}
        if "strides" in a:
            n["strides"] = _strides(case, a["strides"], shape, dtype, key, call)
        if "int_na" in a:
            n["int_na"] = _int_na(case, a["int_na"], shape, dtype, key, call, function)
        out.append(n)
    return out


def _int_na(case, given, shape, dtype, key, call, function):
    """MISSING VALUES INSIDE AN INTEGER ARRAY (V2_WORDS "int_na"): true on an I32 or I64 array of rank 1 .. 8 that a
    method takes. Layout only: the runner passes the array as a strided descriptor with MOJOLEARN_STRIDED_INT_NA
    (member_cases_run.h mc_strided_word); what a missing value is to the call is the library's."""
    if given is not True or dtype not in ("I32", "I64") or not 1 <= len(shape) <= 8 or function is not None:
        case.fail("array %s's int_na is true, on an I32 or I64 array of rank 1 .. 8 that a method takes" % key, call)
    case.words.add("int_na")
    return True


def _strides(case, given, shape, dtype, key, call):
    """A STRIDED ARRAY's element strides (V2_WORDS "strides"): one non-negative integer per axis of a numeric array of
    rank 1 .. 8. Layout only: the runner lays the C-order elements at them (member_cases_run.h mc_strided_word)."""
    if dtype == "TEXT" or not isinstance(given, list) or len(given) != len(shape) or not 1 <= len(shape) <= 8 or \
            not all(_is_int(s) and s >= 0 for s in given):
        case.fail("array %s's strides are one element stride (an integer >= 0) per axis of a numeric array" % key,
                  call)
    case.words.add("strides")
    return list(given)


def _out_ref(case, ref, what, call):
    match = OUT_REF_RE.match(ref) if isinstance(ref, str) else None
    if match is None or match.group(1) not in case.outputs:
        case.fail("%s is \"$k\" or \"$k.field\", $k an earlier call's as" % what, call)
    names = case.outputs[match.group(1)]
    if match.group(2) is not None and not _has_output(names, match.group(2)):
        case.fail("%s: %s holds no output %s (it holds %s)" % (what, match.group(1), match.group(2),
                                                               _outputs_said(names)), call)


#: an outputs set holding this marks a split method: its pairs fields "<j>.0" / "<j>.1" are outputs too
PAIRS = "<pairs>"
#: an outputs set holding this is a function's (`_function_outputs`): the parts of an output are outputs too
#: ("graph.indptr", "train.0", "branch_weights_0"), the part before the dot or the number the schema's name
PARTS = "<parts>"
PART_NUMBER_RE = re.compile(r"_[0-9]+$")


def _outputs_said(names):
    """The output names of a refusal's words (the two marks are no names)."""
    return ", ".join(sorted(n for n in names or () if n not in (PAIRS, PARTS)))


def _function_outputs(f):
    """The names a call of manifest function `f` can answer: its declared outputs and the arrays it writes in place, with
    their parts (PARTS); None, any name, where the schema does not say them (no manifest row, no outputs, or fields named
    by the data's own keys: "named", "per_output"). Lane w933a: it was None for every function, so a case that read
    "$one.result" of linalg.inv, whose output is ainv, reached a rented machine to be refused there (13 case files)."""
    outputs = [o for o in (f or {}).get("outputs") or [] if isinstance(o, dict) and o.get("name")]
    if not outputs or any(o.get("named") or o.get("per_output") for o in outputs):
        return None
    return {o["name"] for o in outputs} | {a.get("name") for a in f.get("arrays") or []
                                           if isinstance(a, dict) and a.get("inplace")} | {PARTS}


#: a field of a NESTED answer: a tuple's or list's item by its number, then its own fields ("0", "1.seed", "2.0"):
#: the core nests a method's tuple / list answer (core10 K1-K5; the first run's RESULT of Generator.dropout held the
#: fields 0, 1.seed, 1.stream, ...), which the manifest's flat output names do not spell. The runner finds the field
#: at run time or fails the case; the validator cannot know the nesting, so it takes the path's form.
# (2026-12-22) a named field may carry a caller's prefix before its index ("net.0.weight": Sequential.named_parameters(
# prefix="net"), lane w600): one optional leading word; the field is still looked up by its whole name
NESTED_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*\.)?[0-9]+(\.[A-Za-z0-9_]+)*$")


def _has_output(names, name):
    if names is None or name in names or (PAIRS in names and PAIRS_RE.match(name) is not None) \
            or NESTED_RE.match(name) is not None:
        return True
    # a scorer's own column: cross_validate with several scorers answers test_<scorer> / train_<scorer> in the place
    # of test_score / train_score (model_selection_cv.json's doc; scikit-learn's keys), names known at the call only
    stem = name.split("_", 1)[0]
    if stem in ("test", "train") and "_" in name and stem + "_score" in names:
        return True
    if PARTS not in names:
        return False
    whole = name.split(".", 1)[0]
    return whole in names or PART_NUMBER_RE.sub("", whole) in names or whole.startswith("@")  # ("@": a form field)


def _selection(case, x, prefix, call):
    """at / row / col (and apply) of one side of an expectation (prefix "" its own output, "ref_" the other side),
    checked; the normalized keys present only when given."""
    out = {}
    if prefix + "at" in x:
        at = x[prefix + "at"]
        if not isinstance(at, list) or not at or not all(_is_int(i) for i in at):
            case.fail("an expectation's %sat is a non-empty list of flat element indices" % prefix, call)
        if prefix + "row" in x or prefix + "col" in x:
            case.fail("an expectation's %sat is not given with %srow / %scol" % (prefix, prefix, prefix), call)
        out[prefix + "at"] = at
        case.elements += len(at)
    for k in ("row", "col"):
        if prefix + k in x:
            if not _is_int(x[prefix + k]):
                case.fail("an expectation's %s%s is an integer" % (prefix, k), call)
            out[prefix + k] = x[prefix + k]
    if prefix + "apply" in x:
        if x[prefix + "apply"] not in APPLY_WORDS:
            case.fail("an expectation's %sapply is one of %s" % (prefix, " / ".join(APPLY_WORDS)), call)
        out[prefix + "apply"] = x[prefix + "apply"]
    for k in out:
        case.words.add(k)
    return out


def _positions_of(items):
    """The names among a method's outputs or an estimator's attributes that the manifest marks `"positions": true`
    (values that index an array, presented in the state's index base). Lane core8 (mrun-g2): read from the manifest,
    never written by a case author."""
    return {i.get("name") for i in items or [] if isinstance(i, dict) and i.get("positions") is True}


#: the reserved RESULT field a call's warnings ride on (core/result_array.mojo RESULT_NOTICES, one TEXT value per
#: warning): any method's or function's answer may hold it, no manifest row declares it as an output, and every adapter
#: reads it through mojolearn_result_notice
NOTICES = "notices"
#: the reserved RESULT field of the warnings' categories (core/result_array.mojo RESULT_NOTICE_CATEGORIES; lane w939)
NOTICE_CATEGORIES = "notice_categories"


def _expect(case, items, outputs, call, positions=frozenset(), noticed=False):
    """A call's expectations, normalized: of, column, tolerance, rtol, abs and the given checks; `"positions": true`
    added to an expectation whose output the manifest marks as positions (`positions`: those names; an expectation of
    "" when the call's one output is one), so a runner of a 1-based language compares its values + 1 (lane core8,
    mrun-g2). The C runner ignores the key. `noticed`: the call answers a RESULT, so an expectation may name its
    warnings (NOTICES) beside its declared outputs (lane w878)."""
    if not isinstance(items, list):
        case.fail("expect is a list", call)
    out = []
    for x in items:
        _check_keys(case, x, EXPECT_KEYS, "an expectation", call)
        if not any(k in x for k in EXPECT_CHECKS):
            case.fail("an expectation states at least one of %s" % ", ".join(EXPECT_CHECKS), call)
        n = {"of": x.get("of", ""), "column": x.get("column", "any"), "tolerance": 0.0, "rtol": 0.0,
             "abs": bool(x.get("abs", False))}
        if "absent" in x:
            # version 2: the call answers no such output (alone: nothing else to check)
            if x["absent"] is not True or set(x) - {"of", "column", "absent", "note"} or not isinstance(n["of"], str) \
                    or not n["of"]:
                case.fail("an expectation's absent is true, alone, with the output's name (of)", call)
            if outputs is not None and PARTS in outputs and not _has_output(outputs, n["of"]) and n["of"] not in (NOTICES, NOTICE_CATEGORIES):
                # (lane w933a: a function never answers a name its schema does not have, so the check could not fail)
                case.fail("expectation of %r absent: the function has no such output (it has %s)" % (
                    n["of"], _outputs_said(outputs)), call)
            n["absent"] = True
            case.words.add("absent")
            out.append(n)
            continue
        if n["of"] == EVERY_FIELD:
            # (EVERY_FIELD: same_as, every field of the call's answer the same bits as the field of the same name of an
            # earlier answer, the two holding the same names; differs_from, the two answers NOT so (a name or a field's
            # bits differ: a round trip's set is observable, the state does not already hold what is set); one of the
            # two, alone: nothing else to check)
            relation = [k for k in ("same_as", "differs_from") if k in x]
            other = x.get(relation[0]) if len(relation) == 1 else None
            every = EVERY_FIELD_RE.match(other) if isinstance(other, str) else None
            if every is None or every.group(1) not in case.outputs \
                    or set(x) - {"of", "column", "same_as", "differs_from", "note"} \
                    or x.get("column", "any") not in COLUMNS:
                case.fail("an expectation of \"*\" is {of: \"*\", same_as or differs_from: \"$k.*\"}, $k an earlier "
                          "call's as", call)
            n[relation[0]] = other
            case.words.add("every_field")
            out.append(n)
            continue
        if not isinstance(n["of"], str) or (n["of"] and outputs is not None and not _has_output(outputs, n["of"])
                                            and not (noticed and n["of"] in (NOTICES, NOTICE_CATEGORIES))):
            case.fail("expectation of %r: the call answers %s" % (
                n["of"], _outputs_said(outputs) or "one output"), call)
        if n["column"] not in COLUMNS:
            case.fail("an expectation's column is %s" % " / ".join(COLUMNS), call)
        for k in ("tolerance", "rtol"):
            if k in x:
                if not _is_num(x[k]) or x[k] < 0:
                    case.fail("an expectation's %s is a number >= 0" % k, call)
                n[k] = float(x[k])
        if "abs" in x and not isinstance(x["abs"], bool):
            case.fail("an expectation's abs is true or false", call)
        if "values" in x:
            if not isinstance(x["values"], list) or not all(_is_number_word(v) for v in x["values"]):
                case.fail("an expectation's values are numbers (\"inf\" / \"-inf\" / \"nan\" for those)", call)
            n["values"] = x["values"]
            case.elements += len(x["values"])
        if "text" in x:
            if not isinstance(x["text"], str):
                case.fail("an expectation's text is the output's exact text", call)
            n["text"] = x["text"]
            if "{case_dir}" in x["text"]:
                case.words.add("case_dir_expect")
        for k in ("contains", "not_contains"):
            if k in x:
                words = [x[k]] if isinstance(x[k], str) else x[k]
                if not isinstance(words, list) or not words or not all(isinstance(w, str) and w for w in words):
                    case.fail("an expectation's %s is a text or a list of texts" % k, call)
                n[k] = words
                if any("{case_dir}" in w for w in words):
                    case.words.add("case_dir_expect")
        if "dtype" in x:
            # (lane w698c: "NONE", a read or field that is the language's None: MOJOLEARN_DTYPE_NONE, no element)
            if x["dtype"] not in DTYPES + ("NONE",):
                case.fail("an expectation's dtype is one of %s / NONE" % " / ".join(DTYPES), call)
            n["dtype"] = x["dtype"]
        if "shape" in x:
            if not isinstance(x["shape"], list) or len(x["shape"]) > 8 or not all(
                    _is_int(e) and e >= -1 for e in x["shape"]):
                case.fail("an expectation's shape is a list of at most 8 extents (-1: any extent)", call)
            n["shape"] = x["shape"]
            if -1 in x["shape"]:
                case.words.add("shape_any")
        # version 2 (lane cases2): the own side's selection, the relations and the other side's selection
        n.update(_selection(case, x, "", call))
        relations = [k for k in RELATIONS if k in x]
        for k in relations:
            _out_ref(case, x[k], "an expectation's " + k, call)
            n[k] = x[k]
            if k in ("less_than", "at_most", "ratio_to"):
                case.words.add(k)
        if ("ratio" in x) != ("ratio_to" in x) or ("ratio" in x and not _is_number_word(x["ratio"])):
            case.fail("an expectation's ratio_to names the other side and ratio the number", call)
        if "ratio" in x:
            n["ratio"] = x["ratio"]
        if any(k in x for k in REF_KEYS):
            if len(relations) != 1:
                case.fail("ref_* keys select the other side of ONE relation (%s)" % " / ".join(RELATIONS), call)
            n.update(_selection(case, x, "ref_", call))
            for k in ("ref_scale", "ref_shift"):
                if k in x:
                    if not _is_number_word(x[k]):
                        case.fail("an expectation's %s is a number" % k, call)
                    n[k] = x[k]
                    case.words.add(k)
            for k in ("ref_plus", "ref_minus", "ref_times", "ref_over"):
                if k in x:
                    _out_ref(case, x[k], "an expectation's " + k, call)
                    n[k] = x[k]
                    case.words.add(k)
        if "bits" in x:
            if "apply" in x:
                case.fail("an expectation's bits compare stored words: no apply beside them", call)
            if not isinstance(x["bits"], list) or not x["bits"] or len({len(w) for w in x["bits"]
                                                                       if isinstance(w, str)}) != 1:
                case.fail("an expectation's bits are hex words of one length", call)
            size = len(x["bits"][0]) // 2
            if size not in (1, 2, 4, 8):
                case.fail("an expectation's bits words are 2, 4, 8 or 16 digits", call)
            n["bits"] = _bits_words(case, x["bits"], size, "an expectation", call)
        for k in ("nan", "distinct"):
            if k in x:
                if x[k] is not True:
                    case.fail("an expectation's %s is true" % k, call)
                n[k] = True
                case.words.add(k)
        if "count" in x:
            if not _is_int(x["count"]) or x["count"] < 0:
                case.fail("an expectation's count is an integer >= 0", call)
            n["count"] = x["count"]
            case.words.add("count")
        for k in ("partition", "not_in"):
            if k in x:
                if not isinstance(x[k], list) or not x[k] or not all(_is_number_word(v) for v in x[k]):
                    case.fail("an expectation's %s is a list of numbers" % k, call)
                n[k] = x[k]
                case.elements += len(x[k])
                case.words.add(k)
        if "finite" in x:
            if x["finite"] is not True:
                case.fail("an expectation's finite is true", call)
            n["finite"] = True
        if "answered" in x:
            # the output is answered (read by name; nothing else is stated about it)
            if x["answered"] is not True:
                case.fail("an expectation's answered is true", call)
            n["answered"] = True
            case.words.add("answered")
        if "range" in x:
            if not isinstance(x["range"], list) or len(x["range"]) != 2 or not all(_is_number_word(v) for v in x["range"]):
                case.fail("an expectation's range is [lo, hi] (closed)", call)
            n["range"] = x["range"]
        if "rows_sum" in x:
            if not _is_number_word(x["rows_sum"]):
                case.fail("an expectation's rows_sum is a number", call)
            n["rows_sum"] = x["rows_sum"]
        if "monotone" in x:
            if x["monotone"] not in ("up", "down"):
                case.fail("an expectation's monotone is up or down", call)
            n["monotone"] = x["monotone"]
        if "in_set" in x:
            if not isinstance(x["in_set"], list) or not x["in_set"] or not all(_is_number_word(v) for v in x["in_set"]):
                case.fail("an expectation's in_set is a list of numbers", call)
            n["in_set"] = x["in_set"]
            case.elements += len(x["in_set"])
        if positions and (n["of"] in positions or (n["of"] == "" and len(positions) == 1 and outputs is not None
                                                   and set(outputs) - {"value"} <= set(positions))):
            n["positions"] = True
        out.append(n)
    return out


_CLASSED = []


def _classed(text):
    """tools/ops/gen_member_schema.py `classed` (THE one rule of the default class word), loaded once."""
    if not _CLASSED:
        try:
            from gen_member_schema import classed
        except ImportError:  # loaded by path: its sibling by path too
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from gen_member_schema import classed
        _CLASSED.append(classed)
    return _CLASSED[0](text)


CLASS_WORD_ALONE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]{0,63}):? ?$")


def _class_word_prefix(text):
    """A refusal prefix that is one class word alone ("ValueError", "TypeError:", "IndexError: "), as
    gen_member_schema.CLASS_WORDS lists them."""
    found = CLASS_WORD_ALONE_RE.match(text)
    if found is None:
        return False
    _classed("")  # loads gen_member_schema once
    return found.group(1) in sys.modules[_CLASSED[0].__module__].CLASS_WORDS


def _refusal(case, given, call=None):
    """A refusal (one object, or a list of them for several columns), normalized: [{match, text, column}]."""
    if given is None:
        return []
    items = given if isinstance(given, list) else [given]
    out = []
    for r in items:
        _check_keys(case, r, REFUSAL_KEYS, "a refusal", call)
        matches = [m for m in REFUSAL_MATCHES if m in r]
        if len(matches) != 1:
            case.fail("a refusal states one of text (exact) / prefix / contains / not_contains / any", call)
        match = matches[0]
        also = []
        if match == "any":
            if r["any"] is not True:
                case.fail("a refusal's any is true", call)
            text = ""
        elif match == "contains" and isinstance(r[match], list):
            # version 2: every phrase of the list is in the words
            if len(r[match]) < 2 or not all(isinstance(w, str) and w for w in r[match]):
                case.fail("a refusal's contains list holds two or more texts", call)
            text, also = r[match][0], list(r[match][1:])
            case.words.add("contains_all")
        else:
            text = r[match]
            if not isinstance(text, str) or not text:
                case.fail("a refusal's %s is a text" % match, call)
            if match == "text" or (match == "prefix" and not _class_word_prefix(text)):
                # lane core9 (FOR cases2): the C library records a refusal without a class word under the default
                # one ("ValueError: "); an exact text or a prefix is compared with what it records (a prefix that is
                # a class word alone, "ValueError" / "TypeError:", already names the class)
                text = _classed(text)
        column = r.get("column", "any")
        if column not in COLUMNS:
            case.fail("a refusal's column is %s" % " / ".join(COLUMNS), call)
        n = {"match": match, "text": text, "column": column}
        if also:
            n["also"] = also
        if "or_served" in r:
            if r["or_served"] is not True:
                case.fail("a refusal's or_served is true", call)
            n["or_served"] = True
            case.words.add("or_served")
        out.append(n)
    return out


def _refused_everywhere(refusal):
    """A refusal that applies on every column and never lets the call be served."""
    return any(r["column"] == "any" and not r.get("or_served") for r in refusal)


def _state(case, ref, call):
    if not isinstance(ref, str) or ref not in case.states:
        if isinstance(ref, str) and ref in case.outputs:
            # (lane w632: the held read-back calls of lane w631 named read_h5ad's answer with `as` and called `get` on
            # it: the answer is a call's fields, the state in it is taken with `states` (module note))
            case.fail("on %r: no such state: %s is a call's answer (its as); a state a call returns is taken with "
                      "\"states\": [{\"of\": <the output>, \"as\": %s}] on that call" % (ref, ref, json.dumps(ref)),
                      call)
        case.fail("on %r: no such state (the case's $self, a make / load / clone's as, or a call's states)" % (ref,),
                  call)
    return case.states[ref]


def _state_output(o):
    """True for a manifest output that answers states, the outputs a call's `states` takes (module note): kind "state"
    (one state as its [family, handle] words: read_h5ad's adata), "state_family" (n (family, handle) rows:
    cross_validate's estimator), "handle_family" (one handle of a known family: lm_corpus.prepare's corpus) or dtype
    ESTIMATOR (handles alone: from_nmtran)."""
    return o.get("kind") == "state" or "state_family" in o or "handle_family" in o \
        or str(o.get("dtype", "")).upper() == "ESTIMATOR"


def _as(case, c, call, required=False):
    name = c.get("as", "")
    if required and not name:
        case.fail("this call names its result with as", call)
    if name and (not isinstance(name, str) or not STATE_RE.match(name) or name == "$self"
                 or name in case.states or name in case.outputs or name in case.blobs):
        case.fail("as %r is a new \"$name\"" % (name,), call)
    return name


def _damage(case, c, index):
    """A damage call as (the saved bytes it copies, {"kind", "at", "after", "last", "mask"}): "truncate" keeps the bytes
    before the offset, "flip" exclusive-ors the byte at it with "mask" (1 .. 255, default 255: every bit), or the bytes
    from it on with a list of masks, one a byte (a word: a ZIP member's checksum). The offset counts from the first byte;
    a negative one from the end; with "after" from the end of that text's first occurrence in the bytes, with "last" too
    of its last one (either sign; a ZIP member's name stands last in the archive's directory). That it lies inside the
    bytes is checked by the runner, which has them."""
    blob = c["damage"]
    if not isinstance(blob, str) or blob not in case.blobs:
        case.fail("damage names an earlier save's or state_save's as", index)
    kinds = [k for k in ("truncate", "flip") if k in c]
    if len(kinds) != 1 or not _is_int(c[kinds[0]]):
        case.fail("damage is one of truncate / flip, an integer offset", index)
    mask = c.get("mask", 255)
    masks = mask if isinstance(mask, list) else [mask]
    if ("mask" in c and kinds[0] != "flip") or not masks or not all(_is_int(m) and 1 <= m <= 255 for m in masks):
        case.fail("mask is flip's: the bits changed, 1 .. 255, or a list of them, one a byte", index)
    after = c.get("after", "")
    if not isinstance(after, str) or ("after" in c and not after):
        case.fail("after is a text of the saved bytes", index)
    if "last" in c and (c["last"] is not True or not after):
        case.fail("last is true, beside after: the text's last occurrence", index)
    return blob, {"kind": kinds[0], "at": c[kinds[0]], "after": after, "last": "last" in c, "mask": masks}


def _call(case, c, index, man):
    """One call of the case, checked and normalized (module note; the specification lists every form)."""
    _check_keys(case, c, CALL_KEYS, "a call", index)
    forms = [f for f in CALL_FORMS if f in c]
    if len(forms) != 1:
        case.fail("a call is one of %s" % " / ".join(CALL_FORMS), index)
    op = forms[0]
    refusal = _refusal(case, c.get("refusal"), index)
    lenient = bool(refusal)
    n = {"op": op, "on": "", "name": "", "construct": [], "values": [], "arrays": [], "as": "", "classes": 0,
         "expect": [], "refusal": refusal}
    outputs = None
    positions = frozenset()  # lane core8 (mrun-g2): the outputs the manifest marks as positions
    fn_outputs = None  # lane w632: a function call's manifest outputs (its state outputs: `_state_output`)
    cls = None
    if op in ("method", "attribute", "save", "clone", "set_params", "digest", "result", "training_digest",
              "get_param", "present", "get_params", "closed", "items_refuse", "state_save", "attribute_cm",
              "import_parts"):
        n["on"] = c.get("on", "$self")
        cls = _state(case, n["on"], index)
        e = man.estimator(cls) if cls else None
    if op in ("function", "result", "training_digest", "get_param", "present", "get_params", "closed", "items_refuse",
              "state_save", "state_load", "attribute_cm", "damage", "import_parts"):
        case.words.add(op)
    if op in ("present", "items_refuse", "attribute_cm"):
        # lane core-forms (B1, R13): an attribute of the state, by name (mojolearn_estimator_present /
        # mojolearn_estimator_attribute_items with MOJOLEARN_ITEMS_REFUSE); the RESULT's fields are the core's paths
        name = c[op]
        if not isinstance(name, str) or not name:
            case.fail("%s names the attribute" % op, index)
        if e is not None and name not in _names(e.get("attributes")) and not lenient:
            case.fail("%s has no attribute %s" % (cls, name), index)
        n["name"] = name
        outputs = {"items"} if op == "items_refuse" else ({name} if op == "attribute_cm" else None)
    elif op == "get_params":
        # lane core-forms (B4): true (deep=False) or "deep"; one field per key (dotted paths for nested values)
        if c["get_params"] not in (True, "deep"):
            case.fail("get_params is true or \"deep\"", index)
        n["name"] = "deep" if c["get_params"] == "deep" else ""
    elif op == "closed":
        # lane core-forms (B8b): the class's closed words as the thread's refusal, read as its RESULT
        if c["closed"] is not True:
            case.fail("closed is true", index)
        outputs = {"kind", "message", "text"}
    elif op == "state_save":
        # lane core-forms (R15): the state blob and the class it holds (mojolearn_state_class)
        if c["state_save"] is not True:
            case.fail("state_save is true", index)
        outputs = {"class", "length"}
    elif op == "state_load":
        # lane core-forms (R15): a state from an earlier state_save's blob, no class expected
        blob = c["state_load"]
        if not isinstance(blob, str) or blob not in case.blobs:
            case.fail("state_load names an earlier state_save's as", index)
        n["on"] = blob
        cls = case.blobs.get(blob) if isinstance(blob, str) else None
    elif op == "damage":
        n["on"], n["damage"] = _damage(case, c, index)
        cls = case.blobs[n["on"]]
        outputs = {"length"}
    elif op == "import_parts":
        # the state's saved parts (core/saved_parts.mojo), each array the next part, as its load hands them over
        if c["import_parts"] is not True or not c.get("arrays"):
            case.fail("import_parts is true, beside the parts as arrays", index)
        n["arrays"] = _arrays(case, c["arrays"], None, index, True)
        if any(a["to"] != "block" or a["ref"] or a.get("none") or "sparse" in a for a in n["arrays"]):
            case.fail("a saved part is a literal array under a key of its own (not X, y or sample_weight)", index)
    if op != "damage" and set(DAMAGE_KEYS) & set(c):
        case.fail("%s are a damage call's" % " / ".join(DAMAGE_KEYS), index)
    if op == "function":
        # version 2 (lane cases2): a public function by path (mojolearn_function_find / _call; no dst, a RESULT)
        path = c["function"]
        if not isinstance(path, str) or not path:
            case.fail("function names the function's public path", index)
        f = man.function(path)
        if f is None and man.functions and not lenient:
            case.fail("function %s is not in the manifest's functions" % path, index)
        n["name"] = path
        allowed = (_names(f.get("params")) | _names(f.get("signature"))) - _names(f.get("arrays")) if f else None
        n["values"] = _values(case, c.get("values", []), allowed, lenient, index)
        n["arrays"] = _arrays(case, c.get("arrays", []), None, index, lenient, function=f or {})
        outputs = _function_outputs(f)
        # (wave 23, box job cpc1-0095: a function's outputs marked positions were not marked on its expectations, so
        # Julia and MATLAB, which answer them from 1, failed fn444 resample_indices' range [0, 4999] on 5000 and py107
        # fingerprint_kneighbors' not_in [29] on 30; the function's manifest outputs mark them as a method's do)
        positions = _positions_of(f.get("outputs")) if f else frozenset()
        fn_outputs = list(f.get("outputs") or []) if f else None
    elif op == "result":
        name = c["result"]
        if not isinstance(name, str) or not name:
            case.fail("result names the attribute whose RESULT is read", index)
        if e is not None and name not in _names(e.get("attributes")) and not lenient:
            case.fail("%s has no attribute %s" % (cls, name), index)
        n["name"] = name
    elif op == "training_digest":
        if c["training_digest"] is not True:
            case.fail("training_digest is true", index)
        outputs = {"digest"}
    elif op == "get_param":
        name = c["get_param"]
        if not isinstance(name, str) or not name:
            case.fail("get_param names the parameter", index)
        if e is not None and "__" not in name and name not in _names(e.get("params")) | case.member_names \
                and not lenient:
            case.fail("%s has no parameter %s" % (cls, name), index)
        n["name"] = name
        outputs = {"kind", "number", "integer", "handle", "text"}
    if op == "method":
        name = c["method"]
        if not isinstance(name, str) or not name:
            case.fail("method names the method", index)
        m = _Manifest.method(e, name) if e else None
        if e is not None and m is None and not lenient:
            case.fail("%s has no method %s" % (cls, name), index)
        n["name"] = name
        # a call value's key is a method param or (version 2) one of its inputs given as a method keyword (classes=,
        # exog=, lengths=: ABI 11's keywords)
        allowed = (_names(m.get("params")) | (_names(m.get("inputs")) - set(DIRECT)) | RESERVED_KEYWORDS) \
            if m is not None else None
        forwarded_values, forwarded_arrays = _forwarded(case, n["on"], m, man)
        if allowed is not None:
            allowed |= forwarded_values | forwarded_arrays
        n["values"] = _values(case, c.get("values", []), allowed, lenient, index)
        n["arrays"] = _arrays(case, c.get("arrays", []), m, index, lenient, forwarded=forwarded_arrays)
        if "named_fit" in c:
            # lane core-forms (B2): the fit through mojolearn_member_call_named, a RESULT asked
            if c["named_fit"] is not True or (m is not None and m.get("op") != "FIT"):
                case.fail("named_fit is true, on a FIT method", index)
            n["named_fit"] = True
            case.words.add("named_fit")
            outputs = None  # (its RESULT: the result object's attributes and "@result_class")
        if "dsts" in c:
            # a block of output arrays the call writes in place (mojolearn_member_call_named's dsts: one per output,
            # any count), read back as ONE field "dsts" (`_dsts`)
            n["dsts"] = _dsts(case, c["dsts"], index)
        if "classes" in c:
            if not _is_int(c["classes"]):
                case.fail("classes is the fit's classes word (an integer)", index)
            n["classes"] = c["classes"]
        elif m is not None and any(i.get("name") == "y" and i.get("class_codes") for i in m.get("inputs") or []):
            # (lane w696b: a META whose role its base decides (GridSearchCV, RandomizedSearchCV, RFE: schema role
            # "regressor", its fit's y listed as labels) takes y as the caller holds it, as every adapter and the
            # verify send it: labels over a classifier, targets over a regressor; the labels word over Ridge was
            # refused "a BaseSearchCV member reads y as one dense host column of float32 targets". A Pipeline's schema
            # role is "transformer", so its y is sent as labels: a case of one that ends in a regressor writes
            # "classes": 0, lane w790, or states none: its last step says it, `_reads_targets`, lane w933a)
            n["classes"] = CLASSES_GIVEN if (e is not None and e.get("role") == "regressor") or n["on"] in case.targets \
                else CLASSES_LABELS
        elif m is not None and m.get("op") in ("FIT", "PARTIAL_FIT") and (e or {}).get("family") == "ENSEMBLE" \
                and any(a["to"] == "y" for a in n["arrays"]):
            # (lane w1138: a META whose schema y is plain targets (RFE, SelectFromModel) over a classifier holds the
            # caller's labels; the core reads them as labels only from a y given as held, as every adapter and the
            # verify give it (core/member_state_ops.mojo `member_state_route_y`). With no word said the C call sent 0,
            # targets, and RFE over LogisticRegressionCV was refused "a RFE member reads y as one dense host column of
            # int32 class codes")
            n["classes"] = CLASSES_GIVEN
        if m is not None and m.get("outputs"):
            outputs = _names(m["outputs"]) | {"value"}
            if _fits_to_csr(e, m):
                outputs |= CSR_FIELDS  # (which of the two forms it answers, the state's sparse_output decides)
            positions = _positions_of(m["outputs"])
            if {"train", "test"} <= outputs:
                outputs |= {PAIRS}  # a split's pairs fields "<j>.0" / "<j>.1"
            if m.get("python_ragged_output"):
                # (fix wave 2026-12-10: a ragged output is answered CUT by its counts, one field per row named by the
                # row's number, "0", "1", ... (core/member_result.mojo `member_result_cut_by`; the first run's RESULT
                # of MultiLabelBinarizer.inverse_transform held the fields 0, 1): an expectation names a row)
                outputs = None
        if "dsts" in n:
            outputs = {"dsts"}  # (the dsts' elements, the one field such a call answers)
    elif op == "attribute":
        name = c["attribute"]
        if not isinstance(name, str) or not name:
            case.fail("attribute names the attribute", index)
        if e is not None and "." not in name and name not in _names(e.get("attributes")) | STATE_ATTRIBUTES \
                and not lenient:
            case.fail("%s has no attribute %s" % (cls, name), index)
        n["name"] = name
        outputs = {name}
        positions = _positions_of(e.get("attributes")) & {name} if e is not None else frozenset()
    elif op == "save":
        if c["save"] is not True:
            case.fail("save is true", index)
        outputs = {"format", "length"}
    elif op == "load":
        blob = c["load"]
        if not isinstance(blob, str) or blob not in case.blobs:
            case.fail("load names an earlier save's as", index)
        n["on"] = blob
        cls = c.get("estimator", case.blobs[blob])
        if cls is not None and man.estimator(cls) is None and man.estimators:
            case.fail("load's estimator %s is not in the manifest" % cls, index)
    elif op == "make":
        made = c["make"]
        if not isinstance(made, dict) or set(made) - {"estimator", "construct", "framework", "model", "mode"}:
            case.fail("make is {estimator, construct} or {framework, model, mode, construct}", index)
        if "framework" in made:
            # version 2: mojolearn_estimator_new_framework (the class is the core's answer)
            if "estimator" in made or not all(isinstance(made.get(k), str) for k in ("framework", "model", "mode")):
                case.fail("a framework make is {framework, model, mode (texts), construct}", index)
            n["framework"] = {"framework": made["framework"], "model": made["model"], "mode": made["mode"]}
            n["construct"] = _construct(case, made.get("construct", []), None, True, index)
            case.words.add("framework")
        else:
            cls = made.get("estimator")
            e = man.estimator(cls)
            if e is None and man.estimators:
                case.fail("make's estimator %r is not in the manifest" % (cls,), index)
            n["name"] = cls
            n["construct"] = _construct(case, made.get("construct", []), _constructor_names(e) if e else None,
                                        lenient, index)
            if man.made_class(cls) != cls:
                case.words.add("ctor")  # a named constructor: the state's class is the core's answer
            cls = man.made_class(cls)
    elif op == "clone":
        if c["clone"] is not True:
            case.fail("clone is true", index)
    elif op == "set_params":
        # a nested key ("lr__C") or a named member ("nb") is scikit-learn's set_params too
        nested = {v.get("key") for v in c["set_params"] if isinstance(v, dict) and "__" in str(v.get("key"))} \
            if isinstance(c["set_params"], list) else set()
        allowed = (_constructor_names(e) | case.member_names | nested) if e else None
        n["values"] = _values(case, c["set_params"], allowed, lenient, index)
    elif op == "digest":
        if c["digest"] is not True:
            case.fail("digest is true", index)
        outputs = {"digest"}
    if "estimator" in c and op != "load":
        case.fail("estimator is load's (the class the bytes are expected to hold)", index)
    if op not in ("method", "function") and (("arrays" in c and op != "import_parts") or "classes" in c
                                             or ("values" in c and op != "set_params")):
        case.fail("values / arrays / classes are a method call's (values / arrays also a function call's)", index)
    if op == "function" and "classes" in c:
        case.fail("classes is a method call's", index)
    if op == "damage" and refusal:
        case.fail("a damage call asks the library nothing: the refusal is the later load's", index)
    n["as"] = _as(case, c, index, required=op in ("load", "make", "clone", "state_save", "state_load", "damage"))
    if n["as"] and fn_outputs and all(_state_output(o) for o in fn_outputs):
        # lane w632 (module note): such a function answers its states and nothing else to name; the state is taken by
        # `states`, so a later `on` finds it (lane w631's held read_h5ad call named its answer and called get on that)
        case.fail("as %s: %s answers only states (%s): take each with \"states\": [{\"of\": <the output>, \"as\": "
                  "<a new $name>}]" % (n["as"], n["name"], ", ".join(o.get("name", "?") for o in fn_outputs)), index)
    n["expect"] = _expect(case, c.get("expect", []), outputs, index, positions,
                          noticed=op in ("method", "function") and "dsts" not in n)
    if n["expect"] and _refused_everywhere(refusal):
        case.fail("a call refused on every column expects no outputs", index)
    if n["expect"] and op in ("load", "make", "clone", "set_params", "state_load", "import_parts"):
        case.fail("%s answers a state, no outputs: read it with a later call" % op, index)
    if n["as"]:
        if op in ("load", "make", "clone", "state_load"):
            case.states[n["as"]] = cls
            if op in ("make", "clone"):
                case.nested[n["as"]] = _nested(n["construct"]) if op == "make" else case.nested.get(n["on"], {})
            if (op == "make" and _reads_targets(case, n["construct"], man)) or (op == "clone" and n["on"] in case.targets):
                case.targets.add(n["as"])
        elif op in ("save", "state_save", "damage"):
            case.blobs[n["as"]] = cls
            case.outputs[n["as"]] = outputs
        else:
            case.outputs[n["as"]] = outputs
    if "states" in c:
        # version 2: state outputs taken as states of the case (section 8.3)
        # (get_params: an estimator parameter's state, as the RESULT names it)
        if (op not in ("method", "function", "result", "get_params") or not isinstance(c["states"], list)
                or not c["states"]):
            case.fail("states is a non-empty list on a method / function / result / get_params call", index)
        if _refused_everywhere(refusal):
            case.fail("a call refused on every column answers no states", index)
        taken = []
        for s in c["states"]:
            _check_keys(case, s, {"of", "at", "as"}, "a state taken", index)
            at = s.get("at", 0)
            if not isinstance(s.get("of"), str) or not s["of"] or not _is_int(at) or at < 0:
                case.fail("a state taken is {of (the output), at (its index, default 0), as}", index)
            if outputs is not None and not _has_output(outputs, s["of"]):
                case.fail("states: the call answers no output %s" % s["of"], index)
            if fn_outputs and not lenient and not any(o.get("name") == s["of"] and _state_output(o)
                                                      for o in fn_outputs):
                # lane w632: a function's states are its state outputs only (`_state_output`; its entry-made RESULT
                # fields beside them are no states)
                case.fail("states: %s has no state output %s (its state outputs: %s)" % (
                    n["name"], s["of"], ", ".join(o.get("name", "?") for o in fn_outputs if _state_output(o))
                    or "none"), index)
            name = _as(case, s, index, required=True)
            case.states[name] = None  # its class is the core's answer: later calls are not checked by name
            taken.append({"of": s["of"], "at": at, "as": name})
        n["states"] = taken
        case.words.add("states")
    if op == "function" and fn_outputs and not lenient:
        # audit w632a: a served function's NEW state (kind "state": read_h5ad's adata, import_model's program) is the
        # caller's to free; the C replay frees a state at the case's end only when `states` took it (member_cases_run.h
        # mc_take_states / mc_case_free), so one left untaken was never freed. Every such output is taken
        untaken = [o.get("name", "?") for o in fn_outputs if o.get("kind") == "state"
                   and o.get("name") not in {s["of"] for s in n.get("states") or []}]
        if untaken:
            case.fail("%s answers the new state%s %s: take %s with \"states\": [{\"of\": <the output>, \"as\": <a new "
                      "$name>}] (a state left untaken is never freed)" % (
                          n["name"], "s" if len(untaken) > 1 else "", ", ".join(untaken),
                          "each" if len(untaken) > 1 else "it"), index)
    return n


def _member_case(lane, index, raw, man, files_seen):
    case = _Case(lane, index, raw)
    _check_keys(case, raw, CASE_KEYS, "a case")
    name = raw.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        case.fail("name is [a-z0-9_]+ (the record is <lane>.<name>)")
    if not isinstance(raw.get("fixture"), str) or not raw["fixture"]:
        case.fail("fixture names where the expectations come from (the source file:line, an oracle, a docstring)")
    column = raw.get("column", "any")
    if column not in COLUMNS:
        case.fail("column is %s" % " / ".join(COLUMNS))
    refusal = _refusal(case, raw.get("refusal"))
    estimator = raw.get("estimator")
    construct = []
    if estimator is not None:
        e = man.estimator(estimator)
        if e is None and man.estimators:
            case.fail("estimator %r is not in the manifest (capi/mojolearn_api.json)" % (estimator,))
        construct = _construct(case, raw.get("construct", []), _constructor_names(e) if e else None, bool(refusal))
        if not _refused_everywhere(refusal):
            case.states["$self"] = man.made_class(estimator)
            case.nested["$self"] = _nested(construct)
            if _reads_targets(case, construct, man):
                case.targets.add("$self")
            if man.made_class(estimator) != estimator:
                case.words.add("ctor")
    elif "construct" in raw or refusal:
        case.fail("construct and refusal are the case estimator's: name it")
    files = []
    for f in raw.get("files", []):
        _check_keys(case, f, FILE_ENTRY_KEYS, "a file")
        if not isinstance(f.get("name"), str) or not FILE_NAME_RE.match(f["name"]) or ("text" in f) == ("hex" in f) \
                or not isinstance(f.get("text", f.get("hex")), str):
            case.fail("a file is {name ([A-Za-z0-9_.-]+), text | hex}")
        if f["name"] in files_seen:
            case.fail("file %s is also %s's: every case's files share {case_dir}, so each name is unique"
                      % (f["name"], files_seen[f["name"]]))
        files_seen[f["name"]] = "%s.%s" % (lane, name)
        if "hex" in f:
            # version 2: the file's bytes as hexadecimal digits (a binary file: safetensors, a model file)
            if len(f["hex"]) % 2 or not HEX_RE.match(f["hex"]):
                case.fail("file %s's hex is an even count of hexadecimal digits" % f["name"])
            files.append({"name": f["name"], "text": "", "hex": f["hex"].lower()})
            case.words.add("hex")
        else:
            files.append({"name": f["name"], "text": f["text"]})
    calls = raw.get("calls", [])
    if not isinstance(calls, list) or (not calls and not refusal and estimator is None):
        case.fail("calls is a list of calls (empty only for a case that makes its estimator: the make is the check)")
    if not calls and not refusal:
        case.words.add("make_only")
    if calls and _refused_everywhere(refusal):
        case.fail("a case whose construction is refused on every column makes no calls")
    normalized = [_call(case, c, k, man) for k, c in enumerate(calls)]
    if case.elements > CASE_ELEMENTS_MAX:
        case.fail("a member case carries its arrays and expectations inline: at most %d elements, this one %d"
                  % (CASE_ELEMENTS_MAX, case.elements))
    if case.generated > FILL_ELEMENTS_MAX:
        case.fail("a member case generates at most %d elements by its fill rules, this one %d"
                  % (FILL_ELEMENTS_MAX, case.generated))
    return {"lane": lane, "name": name, "fixture": raw["fixture"], "estimator": estimator, "construct": construct,
            "column": column, "files": files, "refusal": refusal, "calls": normalized, "words": sorted(case.words)}


def member_records(member_case_docs, manifest):
    """The M records: every case of every (lane, document), checked against the manifest and normalized, in lane
    order then case order. Raises MemberCaseError naming the lane, the case and the call of the first problem (an
    unknown estimator, method, parameter, keyword, array or output is an error, unless the call expects a refusal)."""
    man = _Manifest(manifest)
    out, names, files_seen = [], set(), {}
    for lane, doc in member_case_docs:
        if not isinstance(doc, dict) or set(doc) - FILE_KEYS or not isinstance(doc.get("cases", []), list):
            raise MemberCaseError("member_cases_%s.json: the file is {source, note, cases}" % lane)
        if not isinstance(doc.get("source"), str) or not doc["source"]:
            raise MemberCaseError("member_cases_%s.json: source says where its cases come from" % lane)
        for k, raw in enumerate(doc.get("cases", [])):
            record = _member_case(lane, k, raw, man, files_seen)
            key = (lane, record["name"])
            if key in names:
                raise MemberCaseError("member_cases_%s.json case %d: the name %s is used twice" % (lane, k, record["name"]))
            names.add(key)
            out.append(record)
    return out


# ---- DEFAULT-SETTINGS CASES (Andrew, 2026-12-15: "Generate the default-setting cases from the schema wherever
# possible"). On 2026-12-14 cross_validate with every setting at its default was broken for every caller, with seven
# other calls, because the only cases of each passed a non-default setting. These are M records of the lane "defaults":
# ONE case per public function and per public method of every estimator, made here from what the schema states, never
# from the library's answers:
#
#   inputs       the minimum the operation requires: its required values and its required arrays (an optional array
#                whose role is the data itself, x or y, is kept when the source gives it: it is data, not a setting);
#                every optional setting omitted. The inputs come from, in order: a succeeding case that already calls
#                the operation (the function's X cases, its estimator cases, a member case, the schema's own verify
#                form), stripped to those inputs; for a function with none of these, a verify test's own call of it at its
#                default settings, with the function calls before it that make what it takes (`_from_test_calls`), and where
#                what it takes is always another function's answer (a fitted model, a record: `_made_arrays`) nothing is
#                made up: it then has no case, and says so; for a method, the estimator's conformance construction and its
#                generic fit on its conformance fixture (the E record), then the method on the fixture's X; else
#                small arrays of the declared dtype, rank and shape (SYNTH_EXTENTS) and required values of a plain
#                kind (SYNTH_VALUES).
#   expectations the call is not refused; each declared output present or absent as its `when` says at the defaults
#                (a function's: gen_function_schema.py `call_presence`; a method's: its output's "when" on a param's
#                default), never checked where only the entry decides (entry_omits) or where the output is answered
#                nested under other names; a present output's dtype and rank, and its extents where the inputs bind
#                its shape symbols; a floating output finite unless its schema's docs say it may hold NaN or an
#                infinity. Numerical expectations only from an independent source (DEFAULT_NUMERIC): the source case's
#                own hand-written expectations when every setting it passed is the declared default, and the
#                properties the schema declares for the kind of output: probabilities (a method's "answer_kind")
#                whose rows sum to one and lie in [0, 1], class codes among the labels the state was fitted on,
#                cluster labels from -1, an int32 output (its "int_range") within int32.
#                THE SAME READING (`function_call_expects`, `method_call_expects`, `call_presence`) gives every verify
#                test the structure its own call implies (tools/ops/gen_verify_table.py `schema_expectations`).
#   not made     an operation no case form can carry is listed with its reason in capi/tests/default_cases_listed.json
#                (read here, so the list is checked): `default_records` reports every operation with neither a case nor
#                a listed reason, and every listed name that is no public operation, and gen_function_schema.py fails.
#
# Serial by nature: one pass over the manifest's operations, building small dicts (a few thousand, well under a second).

DEFAULT_LANE = "defaults"
DEFAULT_LISTED = TESTS_DIR / "default_cases_listed.json"
DEFAULT_LISTED_KEYS = {"source", "note", "functions", "methods", "refused", "recipe", "examples", "default_estimator"}
#: the last default-settings generation: {"problems": [texts], "lines": [the summary], "verify_joined": [names]}
DEFAULT_REPORT = {}
#: the extent of a synthesized array's shape symbol (the same symbol, the same extent: "[n,n]" is square)
SYNTH_EXTENTS = {"n": 6, "m": 4, "d": 3, "k": 2, "c": 2, "t": 2, "p": 3, "q": 2}
SYNTH_EXTENT_OTHER = 3
#: the value a required parameter of a plain kind is given (the first kind its "value" names; a text only from its
#: declared choices)
SYNTH_VALUES = {"int": {"kind": "int", "integer": 2}, "float": {"kind": "float", "number": 0.5},
                "bool": {"kind": "bool", "integer": 0}}
#: an optional array of these roles is data, not a setting: kept when the source case gives it
DATA_ROLES = ("x", "y", "data")  # (w313: "data", a record's parts: chem's molecule arrays, "the request layout differs")
#: the dtypes a synthesized array may take (an integer dtype holds 0 / 1, a float one positive binary fractions)
SYNTH_DTYPES = ("F32", "F64", "I32", "I64", "U8", "U32", "I8", "BOOL", "C64", "C128", "TEXT", "DATETIME_NS")
#: a manifest output that is answered under other names (its parts, its items, a container) or is another's layout:
#: its presence is not checked by its own name
NESTED_OUTPUT_KEYS = ("list", "per_item", "core_nested", "split_by", "split_lengths", "layout_of",
                      "container", "sparse", "python_nested")
#: the kinds of a numerical expectation and their source (counted in the summary)
DEFAULT_NUMERIC = {"carried": "the source case's own hand-written expectations (every setting it passed is the default)",
                   "rows_sum": "the rows of a method declared to answer probabilities sum to one",
                   "in_set": "class codes are among the labels the state was fitted on",
                   "range": "a declared range: probabilities in [0, 1], cluster labels from -1, an int32 output within "
                            "int32"}
#: the dtypes whose outputs are judged finite (every element neither NaN nor an infinity) unless the schema's docs say
#: the output may hold such a value (`states_nonfinite`)
FINITE_DTYPES = ("F32", "F64")
#: the words by which a schema doc states that a value may be NaN or an infinity
NONFINITE_RE = re.compile(r"\bnan\b|\binf\b|infinit", re.I)
#: the range of an output whose "int_range" is int32 (core/schema/int_ranges/int_ranges.json: outside it is the core's
#: defect) and the lowest cluster label (-1: noise, scikit-learn's word)
INT32_RANGE = [-2147483648, 2147483647]
CLUSTER_LABEL_RANGE = [-1, 2147483647]
#: what a method declared to answer probabilities ("answer_kind": "probabilities") answers: each row sums to one within
#: this tolerance (float32 rows of a few classes) and every element lies in [0, 1]
PROBABILITY_ROW_TOLERANCE = 1e-5
#: the E skips whose estimator the generic fit cannot run (gen_member_schema.py WHOLE_SKIPS)
WHOLE_SKIPS = ("c_pending", "unrouted", "spec", "nested", "own_smoke")
SHAPE_SYMBOLS_RE = re.compile(r"^\[([a-z0-9_]+(?:,[a-z0-9_]+)*)?\]$")
SHAPE_OR_RE = re.compile(r"^\[([a-z0-9_]+)\] or \[")


def read_listed(path=None):
    """capi/tests/default_cases_listed.json: {"functions": {path: reason}, "methods": {"Class.method": reason},
    "refused": {path or "Class.method": a phrase of the refusal}} (each a nonempty text); "examples": {path,
    "Class.method" or "Class": {"values": {key: a call value} (an array: a case array), "construct": {param: a
    construct value}}}: the smallest valid value of a required input the schema states no plain form for, given once;
    "default_estimator": the class an estimator value with no declared kinds is made of. "refused": an operation its
    defaults refuse by design (scikit-learn's rule: SVC's predict_proba without probability=True): its case expects
    that refusal; {"contains": phrase, "column": word}: refused on that column only, served and judged elsewhere (a
    device op on a CPU-only install). "recipe": {class: why its default construction does not fit the conformance
    fixture}: its method cases keep the recipe's construction (a default call on a recipe-made model); a
    "Class.method" key: that method's case only. An example's value may be {"tensor": a case array} (a session op's
    tensor operand, made first) or {"arrays": [case arrays]} (a variadic block), and an example may name "before":
    [methods of the state called first at their defaults]. Raises MemberCaseError on another form."""
    path = Path(path or DEFAULT_LISTED)
    out = {"functions": {}, "methods": {}, "refused": {}, "recipe": {}, "examples": {}, "default_estimator": None}
    if not path.exists():
        return out
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise MemberCaseError("%s: not JSON: %s" % (path.name, err))
    if not isinstance(doc, dict) or set(doc) - DEFAULT_LISTED_KEYS:
        raise MemberCaseError("%s is {%s}" % (path.name, ", ".join(sorted(DEFAULT_LISTED_KEYS))))
    def on_column(v):
        # (a refusal on one column only: {"contains": a phrase, "column": a COLUMNS word other than "any"})
        return isinstance(v, dict) and set(v) == {"contains", "column"} and isinstance(v["contains"], str) and \
            v["contains"].strip() and v["column"] in COLUMNS and v["column"] != "any"

    for key in ("functions", "methods", "refused", "recipe"):
        items = doc.get(key, {})
        if not isinstance(items, dict) or not all(isinstance(k, str) and ((isinstance(v, str) and v.strip()) or (
                key == "refused" and on_column(v))) for k, v in items.items()):
            raise MemberCaseError("%s: %s is {name: the reason, a nonempty text}%s" % (
                path.name, key, " (refused: or {contains, column})" if key == "refused" else ""))
        out[key] = dict(items)
    examples = doc.get("examples", {})
    if not isinstance(examples, dict) or not all(
            isinstance(v, dict) and set(v) <= {"values", "construct", "note", "before", "first"} and
            isinstance(v.get("first", False), bool) and all(
                isinstance(v.get(k, {}), dict) and all(isinstance(x, dict) for x in v.get(k, {}).values())
                for k in ("values", "construct")) and isinstance(v.get("before", []), list) and all(
                isinstance(b, str) and b for b in v.get("before", [])) for v in examples.values()):
        raise MemberCaseError("%s: examples is {operation or class: {values: {key: value}, construct: {param: "
                              "value}, before: [methods called first], note}}" % path.name)
    out["examples"] = examples
    if doc.get("default_estimator") is not None and not isinstance(doc["default_estimator"], str):
        raise MemberCaseError("%s: default_estimator is a class name" % path.name)
    out["default_estimator"] = doc.get("default_estimator")
    return out


def _case_name(prefix, *parts):
    """A case name [a-z0-9_]+ of an operation ("fn", "model_selection.cross_validate" -> fn__model_selection__cross_
    validate; "m", "Ridge", "predict" -> m__ridge__predict)."""
    words = [re.sub(r"[^a-z0-9_]", "_", p.lower().replace(".", "__")) for p in parts]
    return "__".join([prefix] + words)


def _first_kind(value):
    """The first kind a manifest "value" names ("int|None" -> "int")."""
    return str(value or "").split("|")[0]


def _synth_value(p):
    """A required parameter's value in the call form, when its kind is a plain one (SYNTH_VALUES; a text only from
    its declared choices); None when no plain value states it."""
    kind = _first_kind(p.get("value"))
    if kind in SYNTH_VALUES:
        return dict(SYNTH_VALUES[kind], key=p["name"])
    if kind == "str" and isinstance(p.get("choices"), list) and p["choices"] and isinstance(p["choices"][0], str):
        return {"key": p["name"], "kind": "str", "text": p["choices"][0]}
    return None


def _is_default(v, p):
    """Does the call value `v` (the case form) state the parameter `p`'s declared default (manifest "default")?"""
    if not isinstance(p, dict) or "default" not in p or p.get("required") or not isinstance(v, dict):
        return False
    d, kind = p["default"], v.get("kind")
    if kind == "None":
        return d is None
    if d is None or "ref" in v or "refs" in v or "from" in v:
        return False
    if kind == "bool":
        return isinstance(d, bool) and int(v.get("integer", 0)) == int(d)
    if isinstance(d, bool):
        return False
    if kind == "int":
        return _is_int(d) and v.get("integer") == d
    if kind == "float":
        return _is_num(d) and _is_num(v.get("number")) and float(v["number"]) == float(d)
    if kind == "str":
        return isinstance(d, str) and v.get("text") == d
    if kind in ("numbers", "integers", "texts"):
        items = v.get("tuple" if kind == "numbers" else kind)
        return isinstance(d, list) and isinstance(items, list) and list(items) == list(d)
    return False


#: the optional values that say WHERE an operation writes, never what it answers: a default call keeps the source case's
#: own place (lane w696b: lm_corpus.prepare's cache_dir under build/; dropped, the replay wrote into the caller's
#: ~/.cache/mojolearn, whatever that is on the machine: a test never writes in a home directory)
PLACE_PARAMS = ("cache_dir",)
#: the optional values that say how a call's arrays lie in the C form, which has no nested list: a default call keeps
#: them, being part of the data (lane w1138: sparse.block_array's and bmat's block_counts, how many of `blocks` each row
#: of blocks holds; dropped, the blocks were no table: "blocks must be 2-D")
LAYOUT_PARAMS = ("block_counts",)


def _strip(values, arrays, params, required, array_specs):
    """A call's values and arrays reduced to the minimum the operation requires: the values of `required`, every
    array but an optional one that is no data (DATA_ROLES). Also whether every dropped value is its declared default
    and no array was dropped (then the call means what the stripped call means)."""
    kept_values, defaulted = [], True
    for v in values or []:
        key = v.get("key") if isinstance(v, dict) else None
        if key in required or key in PLACE_PARAMS or key in LAYOUT_PARAMS:
            kept_values.append(v)
        elif not _is_default(v, params.get(key)):
            defaulted = False
    kept_arrays = []
    for a in arrays or []:
        spec = array_specs.get(a.get("key")) if isinstance(a, dict) else None
        if spec is None or not spec.get("optional") or spec.get("role") in DATA_ROLES:
            kept_arrays.append(a)
        else:
            defaulted = False
    return kept_values, kept_arrays, defaulted


def _member_array(a):
    """A function case's array ({key, dtype, rows, cols, data, shape}) in the member case form."""
    if a.get("dtype") == "TEXT":
        return {"key": a["key"], "dtype": "TEXT", "shape": [a.get("rows", len(a.get("data") or []))],
                "data": list(a.get("data") or [])}
    if a.get("shape") is not None:
        return {"key": a["key"], "dtype": a["dtype"], "shape": list(a["shape"]), "data": list(a.get("data") or [])}
    return {"key": a["key"], "dtype": a["dtype"], "rows": a.get("rows", 0), "cols": a.get("cols", 0),
            "data": list(a.get("data") or [])}


def _member_expect(x, bf16_outputs=()):
    """A function case's expectation ({name, values, tolerance, text, dtype, shape, contains}) in the member form. A
    bfloat16 output's values, given in the function case as its bit words (function_smoke.c compares bits), are the
    floats those words encode, as the member case runner reads a BF16 answer (w313: linalg.to_bf16's 16256 is 1.0;
    "bits[0] = 1, expected 16256")."""
    out = {"of": x.get("name", "")}
    for k in ("values", "tolerance", "text", "dtype", "shape", "contains"):
        if k in x:
            out[k] = x[k]
    if out["of"] in bf16_outputs and isinstance(out.get("values"), list) and all(_is_int(v) for v in out["values"]):
        out["values"] = [struct.unpack(">f", struct.pack(">I", (int(v) & 0xFFFF) << 16))[0] for v in out["values"]]
    return out


def _given_shape(a):
    """The extents of a case array as given (None: a ref, a fill without shape, a sparse array)."""
    if not isinstance(a, dict) or "ref" in a or "sparse" in a:
        return None
    if isinstance(a.get("shape"), list):
        return list(a["shape"])
    rows, cols = a.get("rows"), a.get("cols", 0)
    if not _is_int(rows) or not _is_int(cols):
        return None
    return [rows] if cols == 0 else [rows, cols]


def _shape_symbols(shape):
    """A declared shape's symbols ("[n,d]" -> ["n", "d"], "[]" -> [], "[3]" -> ["3"]); None for any other form."""
    if not isinstance(shape, str):
        return None
    found = SHAPE_SYMBOLS_RE.match(shape.replace(" ", ""))
    if found is None:
        return None
    return found.group(1).split(",") if found.group(1) else []


def _bind(specs, arrays):
    """The shape symbols the given arrays bind: {symbol: extent} from each array whose declared shape is plain and of
    its rank (a symbol two arrays bind differently is left unbound)."""
    dims, bad = {}, set()
    for a in arrays or []:
        spec = specs.get(a.get("key")) if isinstance(a, dict) else None
        syms = _shape_symbols((spec or {}).get("shape"))
        shape = _given_shape(a)
        if syms is None or shape is None or len(syms) != len(shape):
            continue
        for s, e in zip(syms, shape):
            if s.isdigit():
                continue
            if s in dims and dims[s] != e:
                bad.add(s)
            dims.setdefault(s, e)
    return {k: v for k, v in dims.items() if k not in bad}


def _expected_shape(shape, dims):
    """The expected extents of a declared plain shape: a bound symbol its extent, a number itself, any other -1."""
    syms = _shape_symbols(shape)
    if syms is None:
        return None
    return [int(s) if s.isdigit() else dims.get(s, -1) for s in syms]


def states_nonfinite(*texts):
    """Whether one of the schema doc `texts` states that a value may be NaN or an infinity (NONFINITE_RE)."""
    return any(isinstance(t, str) and NONFINITE_RE.search(t) for t in texts)


#: an output's manifest "nonfinite" mark (`nonfinite_mark`) when its doc states NaN only for a constant feature (a
#: tested column of the call's X holding one value: spatial_autocorr's statistic, p-values and variances "NaN for a
#: constant feature ... as squidpy's"; f_regression's p_values "NaN for a constant feature or target", the target its
#: y): judged finite on a call whose X (and y, where the call has one) shows its values and holds no constant tested
#: column and no constant target (`constant_feature`), else not judged finite. 2026-12-15: read as "never finite", the
#: mark had taken the finite checks of the verify tests whose tested columns are not constant
#: (identity.x-neighbors-spatial-autocorr.raw, function test spatial_autocorr)
NONFINITE_CONSTANT = "constant_feature"
#: the doc's statement of that condition, with the parenthesis that explains it ("(zero variance)", "(its statistic is
#: NaN)", "(its kurtosis is 0 / 0)"); "or target" when a constant y gives NaN too (x_prep/stats.mojo
#: `f_regression_unit`: NaN when either sum of squares is 0, force_finite off)
NONFINITE_CONSTANT_RE = re.compile(r"\bnan for a constant feature(?: or target)?\b(?:\s*\([^()]*\))?", re.I)
#: a doc's "NaN where <output> is" (a corrected p-value keeps its source's NaN): that output's condition
NONFINITE_WHERE_RE = re.compile(r"\bnan where (\w+) is\b", re.I)


def nonfinite_mark(doc, siblings=None):
    """An output's manifest "nonfinite" mark from its doc: None when it states no NaN or infinity; NONFINITE_CONSTANT
    when every such statement is "NaN for a constant feature", or "NaN where <output> is" for an output of `siblings`
    ({name: doc}, the same call's outputs) whose own mark is NONFINITE_CONSTANT; else True (never judged finite)."""
    if not states_nonfinite(doc):
        return None
    rest = NONFINITE_CONSTANT_RE.sub("", doc)
    for name in NONFINITE_WHERE_RE.findall(rest):
        if nonfinite_mark((siblings or {}).get(name)) != NONFINITE_CONSTANT:
            return True
    return True if states_nonfinite(NONFINITE_WHERE_RE.sub("", rest)) else NONFINITE_CONSTANT


def _float32_words(data):
    """`data` as the float32 values a function reads (its "cast": "F32"), or None when a value is no number, not
    finite or out of float32's range (not judged)."""
    if not isinstance(data, list) or not all(_is_num(v) and math.isfinite(v) for v in data):
        return None
    try:
        return [struct.unpack("<f", struct.pack("<f", float(v)))[0] for v in data]
    except (OverflowError, struct.error):
        return None


def constant_feature(specs, arrays):
    """Whether a tested feature of a call's X is constant (one value in every row), or its target y is (the given
    array of role "y", where the call declares one): True, False, or None when the call does not show those values (a
    fill, a reference, a fixture by name). X is the declared array of role "x" (`specs`: the manifest's arrays); the
    tested features its columns the given array of role "columns" names (spatial_autocorr's genes, "Columns of X to
    test"), else every column."""
    roles = {s.get("role"): s.get("name") for s in specs or [] if isinstance(s, dict) and s.get("role")}
    given = {a.get("key"): a for a in arrays or [] if isinstance(a, dict)}
    x = given.get(roles.get("x")) if roles.get("x") else None
    shape = _given_shape(x) if x is not None else None
    # (2026-12-15 audit: compared as the function reads them, float32 ("cast": "F32", spatial_autocorr's and
    # f_regression's X and y): two values that differ only below float32 precision are one value there, and the column
    # is constant. Rounding can only make more columns constant, so a finite check is never asserted where the call
    # sees a constant column)
    words = _float32_words(x.get("data")) if x is not None else None
    if shape is None or len(shape) not in (1, 2) or words is None:
        return None
    rows, cols = shape[0], (shape[1] if len(shape) == 2 else 1)
    if rows < 1 or rows * cols != len(words):
        return None
    picked = given.get(roles["columns"]) if roles.get("columns") else None
    if picked is not None:
        tested = picked.get("data")
        if not isinstance(tested, list) or not all(_is_int(j) and 0 <= j < cols for j in tested):
            return None
    else:
        tested = range(cols)
    if any(len({words[i * cols + j] for i in range(rows)}) == 1 for j in tested):
        return True
    if roles.get("y"):
        # (2026-12-15 audit: a constant target gives NaN too, f_regression's with force_finite off (x_prep/stats.mojo
        # `f_regression_unit`: NaN when either sum of squares is 0); a y the call does not show: not judged)
        target = _float32_words((given.get(roles["y"]) or {}).get("data"))
        if target is None or not target:
            return None
        return len(set(target)) == 1
    return False


def function_nonfinite(f):
    """Whether manifest function `f`'s docs (its own, its params') state that a value may be NaN or an infinity: then
    none of its outputs is judged finite (an output's own doc saying so is its manifest "nonfinite" mark)."""
    return states_nonfinite(f.get("doc"), *[p.get("doc") for p in f.get("params") or [] if isinstance(p, dict)])


def estimator_nonfinite(e, m):
    """Whether manifest estimator `e`'s docs (its own, its params', method `m`'s) state that a value may be NaN or an
    infinity: then none of `m`'s outputs is judged finite."""
    return states_nonfinite(e.get("doc"), (m or {}).get("doc"),
                            *[p.get("doc") for p in e.get("params") or [] if isinstance(p, dict)])


#: an output's "bound" (tools/ops/gen_function_schema.py BOUND_RE): a count, or "<symbol>[ * <count or symbol>][ //
#: <count>][ + <count>]"
_BOUND_RE = re.compile(r"^(?:(\d+)|([a-z][a-z0-9_]*)(?: \* (\d+|[a-z][a-z0-9_]*))?(?: // (\d+))?(?: \+ (\d+))?)$")


def _bound_rows(bound, dims):
    """The rows a "bound" gives for the bound shape symbols `dims` (`function_output_shape`'s rule); -1 (any extent)
    when a symbol it reads is unbound or the form is another."""
    found = _BOUND_RE.match(bound)
    if found is None:
        return -1
    if found.group(1):
        return int(found.group(1))
    base = dims.get(found.group(2), -1)
    mul = found.group(3)
    factor = 1 if mul is None else (int(mul) if mul.isdigit() else dims.get(mul, -1))
    if base < 0 or factor < 0:
        return -1
    rows = base * factor
    if found.group(4):
        rows //= int(found.group(4))
    return rows + (int(found.group(5)) if found.group(5) else 0)


def _output_expect(o, dims, function=True, nonfinite=False, constant=None):
    """The structure expectation of one present output `o` (a manifest function output or method output): its dtype
    where the schema fixes it, its extents where its shape is plain, else that it is answered; a floating output
    (FINITE_DTYPES) finite unless `nonfinite` (its call's docs state NaN or an infinity) or its own "nonfinite" mark
    says so (a NONFINITE_CONSTANT mark: unless `constant` is False, the call's X shown with no constant tested
    feature, `constant_feature`); an int32 output's range; None for an output answered under other names: a
    function's split parts, list items or container items as its first part "<name>.0" (core/function_call.mojo
    `_nest_outputs` / `_contain_outputs`, the names nested_expect gives); fields named by the data's keys, a sparse
    output's parts, or a method's nested output: the UNDECIDED word."""
    if o.get("named") or o.get("per_output"):
        # (2026-12-15: "per_output", one field per program output, "parameters_0", "parameters_1": named by the data
        # too; the fourth replay read "no output parameters_" on DistributedProgram.state / PartitionedProgram.state)
        # (a "named" output, a state_dict's or parameters' arrays, is answered as one field per name, "weight",
        # "bias", "lin.weight": never a field of its own name (25 cases: "no output parameters / state / params"))
        return "keys"
    if not function and (o.get("positions") or str(o.get("name", "")).endswith("_ends")):
        # (w313: a splitter's folds: KFold names them train / test, PredefinedSplit, StratifiedShuffleSplit and
        # LeavePOut.split_window answer them nested by fold, "0.0", "0.1", ...: the layout is the class's, its schema
        # declares one; open for its own task)
        return "form"
    if o.get("sparse"):
        return "sparse"
    if o.get("may_be_none"):
        # (2026-12-15, the fifth replay: an output the schema says may be None, a schedule's total_steps
        # "none_negative" and its device "None when not given", answered as None at the defaults: "total_steps: dtype
        # 14, expected I64" (3), "device: dtype N, expected TEXT" (3); answered, its dtype unstated)
        return {"of": o["name"], "answered": True}
    if any(o.get(k) for k in NESTED_OUTPUT_KEYS):
        # (w313: not "<name>.0" for a function either: trim_propensity answers "band" whole, lowbit.pack "w" and
        # "b", cross_val_predict "predictions", deeponet_backward "branch_weights_0", npde "npde_tests.n": the nesting
        # names are the entry's, 8 cases failed "no output <name>.0")
        return "form"
    x = {"of": o["name"]}
    kind = o.get("kind")
    mark = o.get("nonfinite")
    finite = o.get("dtype") in FINITE_DTYPES and "text" not in o and not nonfinite and (
        not mark or (mark == NONFINITE_CONSTANT and constant is False))
    if kind == "scalar" and function:
        x["shape"] = []  # (a function's scalar output: the values buffer's number, rank 0, member_cases_run.h)
        if finite:
            x["finite"] = True
        return x
    if kind in ("scalar", "state") or "text" in o:
        # (a method's scalar, a state handle, a text form of bytes: how the RESULT holds it is the core's)
        if kind == "scalar" and finite:
            x["finite"] = True  # (by name, whatever its rank: its elements as float64)
        else:
            x["answered"] = True
        return x
    if finite and kind in ("array", "data", None):
        x["finite"] = True
    if o.get("int_range") == "int32" and o.get("dtype") == "I64":
        x["range"] = list(INT32_RANGE)
    dtype = o.get("dtype")
    # (w313: an "entry" / "as_item" output's dtype is the entry's to decide (mcrisk.value_at_risk answers its
    # input's float64), as the section note says: no dtype then)
    if kind in ("array", "data", None) and "text" not in o and "dtype_follows" not in o and dtype in DTYPES \
            and not o.get("entry") and not o.get("as_item"):
        x["dtype"] = dtype
    rank = o.get("rank")
    if isinstance(rank, list) and len(rank) == 2 and rank[0] == rank[1]:
        rank = rank[0]
    shape = _expected_shape(o.get("shape"), dims) if dtype != "TEXT" else None
    if shape and kind == "array" and isinstance(o.get("bound"), str):
        # an ARRAY output's rows are its "bound" over its shape's first symbol (core/function_call.mojo
        # `function_output_shape`: dims[dim0] * mul // div + add; rfft "[m]" bound "m // 2 + 1", read_smiles'
        # atom_ptr "[m]" bound "m + 1"): the symbol's extent alone is not its rows (the first strict verify read
        # "atom_ptr has extent 3, its case states 2" for two molecules)
        shape[0] = _bound_rows(o["bound"], dims)
    if shape is not None and (not _is_int(rank) or rank == len(shape)) and kind != "state":
        x["shape"] = shape
    elif _is_int(rank) and kind in ("array", "data") and dtype != "TEXT" and "text" not in o:
        x["shape"] = [-1] * rank
    if len(x) == 1:
        x["answered"] = True
    return x


def without_stated_nonfinite(expects, stated):
    """The structure expectations `expects` ("of") less "finite" on each output whose own hand-written values among
    `stated` (a source case's or a verify test's expectations, keyed "of" or "name") hold a NaN or an infinity: the
    schema's docs name no such value there, the reference's answer has one, and those values judge it. (Run r35, lane
    w825: stats.arcsine.pdf at its ends, a law's infinite support, censored rows: "is not finite" beside the "inf" the
    same case expects.)"""
    def nonfinite(v):
        return v in ("inf", "-inf", "nan") if isinstance(v, str) else isinstance(v, float) and not math.isfinite(v)

    held = {x.get("of", x.get("name")) for x in stated or [] if isinstance(x, dict) and isinstance(x.get("values"), list)
            and any(nonfinite(v) for v in x["values"])}
    out = []
    for x in expects:
        if x.get("finite") and x.get("of") in held:
            x = {k: v for k, v in x.items() if k != "finite"}
            if len(x) == 1:
                x["answered"] = True
        out.append(x)
    return out


class _Tally:
    """The counts of the summary, taken from the cases chosen (`count`)."""

    def __init__(self):
        self.ops = {"functions": {}, "methods": {}}  # kind -> {op: ("case", source) | ("listed", reason)}
        self.expect = {"absent": 0, "present": 0, "dtype": 0, "shape": 0, "finite": 0, "answered": 0}
        self.undecided = {w: 0 for w in UNDECIDED}  # outputs not checked, by why (UNDECIDED)
        self.numeric = {k: 0 for k in DEFAULT_NUMERIC}
        self.problems = []
        self.verify_joined = []
        # (not made: a required value of no plain kind, or refused by name; made by a method case: a method case of
        # the class makes it by its default construction, so it has no case of its own)
        self.constructions = {"made": 0, "made by a method case": 0, "not made": 0}
        self.not_made = []  # "Class: why" of each construction not made

    def count(self, raw, meta):
        """The expectations of the chosen case's own call (its last, or the last before a round trip's getter call,
        meta "after"), its undecided outputs and its numerical kinds."""
        for x in raw["calls"][-1 - meta.get("after", 0)].get("expect") or []:
            if x.get("absent"):
                self.expect["absent"] += 1
                continue
            if any(k in x for k in ("dtype", "shape", "finite", "answered")):
                self.expect["present"] += 1
            for k in ("dtype", "shape", "finite", "answered"):
                if k in x:
                    self.expect[k] += 1
        for w in meta.get("undecided") or ():
            self.undecided[w if w in self.undecided else "unknown"] += 1
        for k in meta.get("numeric", ()):
            self.numeric[k] += 1
        if meta.get("verify"):
            self.verify_joined.append("%s.%s: %s" % (DEFAULT_LANE, raw["name"], meta["verify"]))


def function_presence(marks, given=()):
    """{output name: True / False / an UNDECIDED word} of a function call from its presence marks (gen_function_schema.py
    `call_presence`: at the defaults, or for the values a verify test passes); "given" also where the `when` reads a
    param named in `given` that the marks were not read for (the default-settings cases' required values)."""
    out = {}
    for name, mark in (marks or {}).items():
        present = mark.get("present") if isinstance(mark, dict) else None
        if present is None:
            present = (mark.get("why") if isinstance(mark, dict) else None) or "unknown"
        if isinstance(mark, dict) and mark.get("param") is not None and mark.get("param") in given:
            present = "given"
        out[name] = present
    return out


#: why an output is not checked (the summary counts each)
UNDECIDED = {"entry": "the entry decides it (entry_omits)",
             "given": "its `when` reads a value the call gives in a form this reading does not take (a reference, a "
                      "list, a text)",
             "unknown": "its `when` reads an int no default of the schema states (a shape symbol's, a param's whose "
                        "default this reading does not know)",
             "keys": "its fields are named by the data's keys (a named or per_output output)",
             "sparse": "a sparse output, answered as its parts",
             "form": "a method answer named by the data (a dict of outputs, nodes, steps)"}


def _outputs_expects(outputs, presence, dims, function, nonfinite=False, constant=None):
    """The structure expectations of a call's declared `outputs` (`presence` {name: True / False / None, or the
    UNDECIDED word why not known}), and the UNDECIDED words of the outputs not checked. A layout output (another
    output's lengths or families: split_lengths, layout_of) is no output of its own and is neither. `nonfinite`: the
    call's docs state NaN or an infinity; `constant`: whether a tested feature of its X is constant (`_output_expect`)."""
    out, undecided = [], []
    for o in outputs or []:
        name = o.get("name")
        if o.get("split_lengths") or o.get("layout_of") or o.get("kind") in ("self", "none"):
            # (w315: an output of kind "self" or "none", an optimizer step's or apply_gradients' answer, is the state
            # itself or nothing: the call answers no field of that name, as `_method_expects` reads a "self" / "none"
            # form; 83 verify tests read WRONG "no output named 'none'" / "'self'" at the first strict verify)
            continue
        if o.get("kind") == "tensor" and "when" not in o and any(
                p.get("kind") in ("data", "array", None) for p in outputs if isinstance(p, dict)):
            # (w315: a "tensor" output beside a data output is the same answer's device form, answered instead of the
            # data when the call works on a session's tensors (Embedding.forward's tensor with device=True, backward's
            # with a device dy: core/schema/nn_graph_layers.json notes); which one the call answers its entry decides.
            # 5 verify tests read WRONG "no output named 'tensor'")
            undecided.append("entry")
            continue
        present = presence.get(name, "entry" if o.get("conditional") else True)
        if present is False:
            out.append({"of": name, "absent": True})
        elif present is True:
            x = _output_expect(o, dims, function, nonfinite, constant)
            if isinstance(x, str):
                undecided.append(x)
            else:
                out.append(x)
        else:
            undecided.append(present if present in UNDECIDED else "unknown")
    return out, undecided


def _function_specs(f):
    params = {p.get("name"): p for p in f.get("params") or [] if isinstance(p, dict)}
    required = {n for n, p in params.items() if p.get("required") or "adapter_filled" in p}
    arrays = {a.get("name"): a for a in f.get("arrays") or [] if isinstance(a, dict)}
    return params, required, arrays


def function_call_expects(f, presence, arrays):
    """WHAT THE SCHEMA IMPLIES FOR ONE FUNCTION CALL (the default-settings cases and every verify test: the section
    note): the structure expectations of manifest function `f` called with the case arrays `arrays` (their extents
    bind its shape symbols), each output present or absent as `presence` says (`function_presence`), and the UNDECIDED
    words of the outputs not checked. Reads the schema only: no answer of the library."""
    dims = _bind({a.get("name"): a for a in f.get("arrays") or [] if isinstance(a, dict)}, arrays)
    # a "tail_of" output (bayes.rhat / ess / mcse) is in the shape of its fold_tail array's axes past the second, a
    # number for a (chain, draw) array (ArviZ's): its declared "[k]" is the folded axis, never its rank. The tail of
    # the array the call gives; unstated when the call does not show that array's shape. (The first strict verify
    # read 15 WRONG "has rank 0, its case states 1" from the "[k]")
    given = {a.get("key"): _given_shape(a) for a in arrays or [] if isinstance(a, dict)}
    outputs = []
    for o in f.get("outputs") or []:
        if isinstance(o, dict) and o.get("tail_of"):
            tail = given.get(o["tail_of"])
            if tail is not None and len(tail) >= 2:
                # (the manifest's "rank" is the declared "[k]"'s: the tail's own rank replaces it)
                o = dict(o, shape="[" + ",".join(str(x) for x in tail[2:]) + "]", rank=len(tail) - 2)
            else:
                o = dict(o, shape=None, rank="any")
        elif isinstance(o, dict) and o.get("lead_of"):
            # (lane w695) a "lead_of" output (linalg.matmul's product, lane w649): NumPy's broadcast of its inputs'
            # leading axes goes in front of the declared "[m,n]", and a 1-D input's added axis is removed again, so
            # the declared rank 2 holds only when every lead input the call shows is of rank 2; otherwise its shape is
            # unstated here (the test's own expectation states it). The first verify run (local-units-r9) read 5
            # WRONG "has rank 3 (1, 0), its case states 2" from the "[m,n]" (identity.fn-linalg-matmul-stack, ...)
            leads = [given.get(k) for k in o["lead_of"]]
            if any(s is None or len(s) != 2 for s in leads):
                o = dict(o, shape=None, rank="any")
        outputs.append(o)
    if any(isinstance(a, dict) and a.get("inplace") and a.get("optional") and a.get("name") in given
           for a in f.get("arrays") or []):
        # lane w701b: a call given `out` (an optional array the entry writes) answers no RESULT: its values are in the
        # caller's array, so every output is absent by name. Lane w876 (run r44, identity.fn-ndimage-label-output): of a
        # function whose schema marks which outputs the entry leaves out ("entry_omits"), the others are answered all
        # the same, as SciPy's: label(x, output=a) returns num_features
        marked = any(isinstance(o, dict) and o.get("entry_omits") for o in outputs)
        presence = {o.get("name"): presence.get(o.get("name"), True) if marked and not o.get("entry_omits") else False
                    for o in outputs if isinstance(o, dict)}
    return _outputs_expects(outputs, presence, dims, True, function_nonfinite(f),
                            constant_feature(f.get("arrays"), arrays))


#: the schema dtype word of a dtype an encoder is asked for by its plain name (its aliases leave the dtype unstated)
_ASKED_DTYPES = {"float32": "F32", "float64": "F64", "int32": "I32", "int64": "I64"}


def asked_dtype(e, m, construct):
    """Lane w876 (run r44, identity.params.ordinal-encoder-dtype: "has dtype 3, its case states 0"): the dtype the
    state's construction asks its transform to answer in (scikit-learn's `dtype` of KBinsDiscretizer, OrdinalEncoder and
    OneHotEncoder: a "type_as_name" param read at the fit; core/member_present.mojo `member_present_asked_dtype`), ""
    for an alias's, None when none is asked: the method's declared dtype holds. `construct`: {name: value} or the checked
    list of {"param", "value"}."""
    if m.get("op") != "TRANSFORM" and m.get("fit_output") != "TRANSFORM":
        return None
    if not any(p.get("name") == "dtype" and p.get("type_as_name") and p.get("stage") == "fit"
               for p in (e or {}).get("params") or [] if isinstance(p, dict)):
        return None
    if isinstance(construct, list):
        construct = {c.get("param"): c.get("value") for c in construct if isinstance(c, dict)}
    asked = (construct or {}).get("dtype")
    return None if asked is None else _ASKED_DTYPES.get(asked, "")


#: the fields of a CSR matrix answered as a RESULT (core/sparse_result.mojo)
CSR_FIELDS = frozenset(("data", "indices", "indptr", "shape"))


def _fits_to_csr(e, m):
    """Is manifest method `m` of `e` a fit_transform that answers its class's transform, a CSR matrix where the settings
    say so, but declares the dense answer as its one named output (RandomTreesEmbedding's "embedding")? At the default
    sparse_output=True the core answers data, indices, indptr and shape there, no `embedding`; with sparse_output=False
    the one `embedding` (lane w1138)."""
    return bool(m) and m.get("op") == "FIT" and m.get("fit_output") == "TRANSFORM" \
        and len(m.get("outputs") or []) == 1 and any(
            x.get("op") == "TRANSFORM" and x.get("csr_answer") for x in (e or {}).get("methods") or []
            if isinstance(x, dict))


def method_call_expects(e, m, call, labels=None, states_csr=False, construct=None):
    """WHAT THE SCHEMA IMPLIES FOR ONE METHOD CALL (the default-settings cases and every verify test): the
    expectations of manifest method `m` of estimator `e` for case call `call` (its values, its arrays: their extents
    bind the method's shape symbols), `labels` the labels its state was fitted on (class codes are among them):
    (expectations, outputs left undecided, numerical kinds) as `_method_expects` gives them. `states_csr`: the test
    itself states the parts of a CSR answer (tools/ops/gen_verify_table.py `states_csr_answer`)."""
    _params, _required, specs = _method_specs(m)
    dims = _bind(specs, call.get("arrays"))
    expects, undecided, numeric = _method_expects(m, call, dims, labels, estimator_nonfinite(e, m))
    asked = asked_dtype(e, m, construct)
    if asked is not None:
        for x in expects:
            if x.get("of") == "" and "dtype" in x:
                if asked:
                    x["dtype"] = asked
                else:
                    del x["dtype"]
                    if len(x) == 1:
                        x["answered"] = True
    fit_y = next((i for x in (e or {}).get("methods") or [] if isinstance(x, dict) and x.get("op") == "FIT"
                  for i in x.get("inputs") or [] if isinstance(i, dict) and i.get("name") == "y"), None)
    if m.get("split_by_attribute") and (m.get("output") or {}).get("form") == "rows" and fit_y is not None \
            and len(_shape_symbols(fit_y.get("shape")) or []) >= 2:
        # (the fifth replay: an answer split by an attribute of the state into one part per output
        # (split_by_attribute n_classes_per_output_) of a class fitted on a y with a target axis, MultiOutputClassifier
        # ("y:I32[n,t]"): the call answers one output per target, which an expectation of the whole answer cannot
        # name, "the call answers 2 outputs: the expectation names one"; named by the data. A one-target class, a
        # tree's or a forest's "[n]", answers the one array and stays judged)
        expects = [x for x in expects if x.get("of") != ""]
        undecided = list(undecided) + ["form"]
        numeric = [k for k in numeric if k not in ("rows_sum", "range", "in_set")]
    # (lane w849: "csr_answer": the model's settings say whether the rows are a CSR matrix or a dense array)
    # (lane w875, run r44: those settings answer a DENSE X with a CSR matrix too, OneHotEncoder(sparse_output=True) or a
    # Pipeline that ends in one, and the "" entry read five such answers WRONG, "no output named ''". The test says so
    # by stating the row starts itself; one that states none keeps the "" entry, and a CSR answer to it stays WRONG)
    sparse_x = any(isinstance(a, dict) and a.get("key") == "X" and ("csr" in a or "sparse" in a)
                   for a in call.get("arrays") or [])
    if (m.get("csr_answer") and (sparse_x or states_csr)) or (
            sparse_x and (m.get("sparse") or {}).get("output") in ("csr", "same")):
        # (lane w719, run r18: HighlyVariableGenes.transform of a CSR X, "no output named ''") a sparse X's answer is
        # its parts, data / indices / indptr, never one array: left to the case's own expectations
        return [x for x in expects if x.get("of") != ""], list(undecided) + ["sparse"], []
    fitted_csr = _fits_to_csr(e, m)
    dense = _names(m.get("outputs"))
    if (m.get("csr_answer") or fitted_csr) and construct is None and any(
            p.get("name") == "sparse_output" and p.get("default") is True for p in (e or {}).get("params") or []
            if isinstance(p, dict)):
        # (audit w1104a) the class at its default settings answers a CSR matrix (OneHotEncoder, RandomTreesEmbedding: as
        # scikit-learn's): its row starts are there, and no "" entry
        return [x for x in expects if x.get("of") != "" and not (fitted_csr and x.get("of") in dense)] \
            + [{"of": "indptr", "answered": True}], \
            list(undecided) + ["sparse"], []
    x_shape = next((a.get("shape") for a in call.get("arrays") or []
                    if isinstance(a, dict) and a.get("key") == "X"), None)
    x_rank = len(x_shape) if isinstance(x_shape, list) else None
    if (m.get("output") or {}).get("form") == "rows" and (
            any(m.get(k) for k in X_TERMS) or (any(m.get(k) for k in X_TERMS_OFF_RANK_2) and x_rank != 2)):
        # (w315: an answer laid out in X's terms, its leading axes then one field's extents (x_field_axes: the
        # spherical transforms answer (n, nlat, nlon), rank 3 or 4, where "F32[n,c]" says rank 2), X's shape
        # (x_any_rank): the declared rows x cols is no statement of its shape. 2026-12-15: an answer in X's rank
        # (x_vector_*) or X's leading axes (x_lead_rows) is rows x cols for a rank-2 X, so its shape stays judged
        # there; only an X of another rank, or one the call does not show, leaves it unstated)
        expects = [x if set(x) - {"of"} else dict(x, answered=True)
                   for x in ({k: v for k, v in x.items() if not (k == "shape" and x.get("of") == "")} for x in expects)]
    return expects, undecided, numeric


def _case_reading(m, expects, undecided):
    """A default-settings case's reading of method `m`'s answer where the case runner reads it otherwise than the core
    verify, which answers both by name (so `method_call_expects`, shared with gen_verify_table, keeps them):
    (expectations, undecided). 2026-12-15, the third replay: an admit method's (the manifest's "call": "admit") first
    SCALAR output is the call's value word (core/verify_run.mojo `_value_scalars`), read by the case as "value", the
    call's *value
    (member_cases_run.h mc_read_quiet): Sequential.train_step / evaluate / loss_and_grads read "no output loss" by
    name; an "absent_is_none" output (an optimizer step's total_norm, answered only with max_norm given) is stated
    absent where its "when" says so (a default call: "no output total_norm") and left to the entry where present."""
    outputs = [o for o in m.get("outputs") or [] if isinstance(o, dict)]
    scalar = next((o.get("name") for o in outputs if o.get("kind") == "scalar"), None)
    if scalar is None and len(outputs) == 1 and outputs[0].get("kind") == "int":
        # (the fifth replay: an admit method whose one output is an int, HFConfig.contains' found (Python's
        # __contains__ bool), answers it as the call's value word too: "no output found")
        scalar = outputs[0].get("name")
    absent_none = {o.get("name") for o in m.get("outputs") or [] if isinstance(o, dict) and o.get("absent_is_none")}
    out, undecided = [], list(undecided)
    for x in expects:
        if x.get("of") in absent_none and not x.get("absent"):
            # present by its "when" (max_norm given): a GradScaler step skipped for an inf / NaN gradient answers None
            # all the same, which the entry decides. Absent by its "when" (a default call: max_norm None) is checked
            undecided.append("entry")
            continue
        # (an absent output of the scalar's name is its other form, SCVI.get_elbo's per-cell elbo at return_mean=True:
        # absent from the RESULT under its own name, never the value word; the fourth replay read "value: answered,
        # expected absent")
        out.append(dict(x, of="value") if m.get("call") == "admit" and scalar is not None and x.get("of") == scalar
                   and not x.get("absent") else x)
    return out, undecided


#: the method marks of an answer laid out in X's terms whatever X's rank (core/member_schema_types.mojo
#: METHOD_X_FIELD*, capi `_x_answer_result`)
X_TERMS = ("x_field_axes", "x_any_rank")
#: the marks of an answer in X's rank or X's leading axes: rows x cols for a rank-2 X
X_TERMS_OFF_RANK_2 = ("x_lead_rows", "x_vector_row", "x_vector_column")


def _construct_list(construct):
    """A verify form's construct {param: value} as construct values ({param, kind, value, cols}); None when a value
    is of no plain kind."""
    out = []
    for param, value in (construct or {}).items():
        if value is None:
            out.append({"param": param, "kind": "None", "value": None})
        elif isinstance(value, bool):
            out.append({"param": param, "kind": "bool", "value": value})
        elif _is_int(value):
            out.append({"param": param, "kind": "int", "value": value})
        elif _is_num(value):
            out.append({"param": param, "kind": "float", "value": value})
        elif isinstance(value, str):
            out.append({"param": param, "kind": "str", "value": value})
        elif isinstance(value, list) and value and all(_is_num(x) for x in value):
            out.append({"param": param, "kind": "numbers", "value": list(value)})
        else:
            return None
    return out


def _e_construct(construct):
    """An E record's construct values in the member case form (an INTEGERS value its list, a dict under "dict");
    None when one is of a kind no member case states (bytes)."""
    out = []
    for c in construct or []:
        kind, value = c.get("kind"), c.get("value")
        if kind == "dict" and isinstance(value, dict):
            out.append({"param": c["param"], "kind": "dict", "dict": value})
        elif kind == "integers" and isinstance(value, dict):
            out.append({"param": c["param"], "kind": "integers", "value": list(value.get("integers") or [])})
        elif kind in CONSTRUCT_KINDS and kind not in ("dict", "tree"):
            if kind in ("array", "numbers") and isinstance(value, dict) and set(value) == {"zeros"} \
                    and _is_int(value["zeros"]):
                # (2026-12-15: a verify make's {"zeros": n}, a state made from zero buffers given flat (Mamba2State's
                # conv_window): carried whole as its n zeros, never an empty vector)
                value = [0.0] * value["zeros"]
            n = {"param": c["param"], "kind": kind, "value": value}
            if kind == "array":
                n["cols"] = c.get("cols", 0)
            out.append(n)
        else:
            return None
    return out


def _construct_as_value(c):
    """A construct-form value ({param, kind, value, cols}: an E record's fit keyword) in the call form."""
    kind, value, key = c.get("kind"), c.get("value"), c.get("param")
    if kind == "int":
        return {"key": key, "kind": "int", "integer": value}
    if kind == "float":
        return {"key": key, "kind": "float", "number": value}
    if kind == "bool":
        return {"key": key, "kind": "bool", "integer": 1 if value else 0}
    if kind == "str":
        return {"key": key, "kind": "str", "text": value}
    if kind == "None":
        return {"key": key, "kind": "None"}
    if kind == "numbers":
        return {"key": key, "kind": "numbers", "tuple": list(value)}
    if kind == "texts":
        return {"key": key, "kind": "texts", "texts": list(value)}
    if kind == "integers":
        return {"key": key, "kind": "integers",
                "integers": list(value.get("integers") if isinstance(value, dict) else value)}
    if kind == "array":
        cols = c.get("cols", 0)
        flat = [x for row in value for x in row] if cols else list(value)
        return {"key": key, "kind": "array", "tuple": flat, "cols": cols}
    return None


def _from_x_cases(entry, f):
    """The succeeding function cases of the X record (its lanes' cases, a core verify lane's call), stripped, as
    candidates (calls, carried expectations, source, verify, column): a case that is already a default call first (its
    expectations carry), then the others in file order."""
    params, required, specs = _function_specs(f)
    bf16_outputs = {o.get("name") for o in f.get("outputs") or [] if o.get("dtype") == "BF16"}
    # (the fifth replay: an output whose items take each item's own dtype ("as_item": lowbit.pack's per-key fields, a
    # BF16Weight's bits or an Int8Weight's codes) holds words the function case states as function_smoke compares
    # them (raw words: 0x3F80 for bfloat16 1.0), which the member runner reads in the item's dtype ("w[0] = 1,
    # expected 16256"); which dtype, the entry decides. The items are named by the call's own keys ("w", "b"), no
    # declared output's name. Their values stay judged by the function case itself; the default case keeps the
    # structure expectations only for them)
    declared = {o.get("name") for o in f.get("outputs") or []}
    as_item = any(o.get("dtype") == "as_item" for o in f.get("outputs") or [])
    first, out = [], []
    for c in entry.get("cases") or []:
        if c.get("refusal") or c.get("column", "any") not in ("any", "gpu"):
            continue
        values, arrays, defaulted = _strip(c.get("values"), c.get("arrays"), params, required, specs)
        if any(a.get("dtype") not in DTYPES for a in arrays):
            continue
        call = {"function": entry["function"], "values": list(values), "arrays": [_member_array(a) for a in arrays]}
        carried = [_member_expect(x, bf16_outputs) for x in c.get("expect") or []
                   if not (as_item and x.get("name") not in declared)] if defaulted else []
        source = str(c.get("source") or "a function case")
        verify = source if source.startswith("the core verify lane") else None
        candidate = ([call], carried, "the function case: %s" % source[:160], verify, c.get("column", "any"))
        (first if defaulted else out).append(candidate)
    return first + out


def _from_estimator_cases(world, entry, f):
    """The function's estimator cases (make a state, fit it, pass it as the estimator value), stripped, as
    candidates."""
    params, required, specs = _function_specs(f)
    out = []
    for c in entry.get("estimator_cases") or []:
        if c.get("column", "any") not in ("any", "gpu") or not isinstance(c.get("make"), dict):
            continue
        values, arrays, _ = _strip(c.get("values"), c.get("arrays"), params, required, specs)
        calls = [{"make": {"estimator": c["make"]["estimator"], "construct": list(c["make"].get("construct") or [])},
                  "as": "$e"}]
        borrowed = (params.get(c.get("estimator_key")) or {}).get("fitted") in ("borrow", "prefit")
        if c.get("prefit"):
            calls.append({"method": "fit", "on": "$e", "arrays": [_member_array(a) for a in c["prefit"]]})
        elif borrowed and _e_fit(world, c["make"]["estimator"]) is not None:
            # (the fifth replay: a function whose estimator value is declared fitted (parallel_forecasting's
            # predict / forecast_exponential_smoothing: "A fitted ExponentialSmoothing") takes the make fitted by its
            # class's generic fit at the fit's defaults when the case gives no prefit; unfitted it was refused "fit the
            # model before prediction" (src/parallel/parallel_fn_entry.mojo:1231 par_fitted_admit))
            fitted = _e_fit(world, c["make"]["estimator"])
            calls.append({"method": fitted[2]["name"], "on": "$e", "arrays": copy.deepcopy(fitted[3]),
                          "values": _required_values(fitted[2], fitted[4])[0]})
        calls.append({"function": entry["function"],
                      "values": [{"key": c["estimator_key"], "ref": "$e"}] +
                                [v for v in values if v.get("key") != c["estimator_key"]],
                      "arrays": [_member_array(a) for a in arrays]})
        out.append((calls, [], "the function estimator case: %s" % str(c.get("source"))[:160], None,
                    c.get("column", "any")))
    return out


def _from_verify_form(entry, f):
    """The schema's own verify form of the function (core/schema/functions "conformance" "verify": its makes, values
    and arrays), stripped: the inputs a verify test calls it with."""
    v = entry.get("verify")
    # (a placeholder the verify fills, "{verify_dir}", is no case value. The fifth replay: the test was any "{" of the
    # JSON text, so every verify form was refused as a source (the text of a dict starts with one) and the neuralops
    # functions took synthesized vectors, "x must have 2 axes, got shape (6,)", beside their verify forms' inputs)
    if not isinstance(v, dict) or "calls" in v or re.search(r"\{[A-Za-z_][A-Za-z0-9_]*\}", json.dumps(v)):
        return None
    params, required, specs = _function_specs(f)
    calls = []
    for i, make in enumerate(v.get("makes") or []):
        if not isinstance(make, dict) or set(make) - {"estimator", "construct"}:
            return None
        construct = _construct_list(make.get("construct"))
        if construct is None:
            return None
        calls.append({"make": {"estimator": make["estimator"], "construct": construct}, "as": "$v%d" % i})
    values = []
    for value in v.get("values") or []:
        if isinstance(value, dict) and isinstance(value.get("ref"), str) and value["ref"].startswith("make:"):
            values.append({"key": value["key"], "ref": "$v%s" % value["ref"][5:]})
        elif isinstance(value, dict) and "ref" not in value:
            values.append(value)
        else:
            return None
    arrays = v.get("arrays") or []
    if not all(isinstance(a, dict) and a.get("dtype") in DTYPES and isinstance(a.get("data"), list) for a in arrays):
        return None
    values, arrays, _ = _strip(values, arrays, params, required, specs)
    calls.append({"function": entry["function"], "values": values, "arrays": [_member_array(a) for a in arrays]})
    return calls, [], "the schema's verify form of the function", "verify form of %s" % entry["function"], \
        v.get("column", "any") if v.get("column") in ("any", "gpu") else "any"


def _member_sources(member_case_docs, man, limit=None):
    """Every succeeding call of a hand-written member case that can be taken with the calls before it: {("fn", path) |
    ("m", class, method): [(lane, case, index of the call)]}, the first MEMBER_SOURCES_MAX in file order. A case with
    files (their names are unique to it), a refusal of its own, or a column other than any / cpu is not taken."""
    out = {}
    for lane, doc in member_case_docs:
        for raw in (doc.get("cases") or []) if isinstance(doc, dict) else []:
            if not isinstance(raw, dict) or raw.get("files") or raw.get("refusal") or \
                    raw.get("column", "any") not in ("any", "cpu"):
                continue
            states = {}
            if raw.get("estimator"):
                states["$self"] = man.made_class(raw["estimator"])
            for i, c in enumerate(raw.get("calls") or []):
                if not isinstance(c, dict):
                    break
                if isinstance(c.get("make"), dict) and c.get("as"):
                    states[c["as"]] = man.made_class(c["make"].get("estimator")) if "estimator" in c["make"] else None
                elif c.get("clone") and c.get("as"):
                    states[c["as"]] = states.get(c.get("on", "$self"))
                elif c.get("as") and ("load" in c or "state_load" in c):
                    states[c["as"]] = c.get("estimator")
                for s in c.get("states") or []:
                    if isinstance(s, dict) and s.get("as"):
                        states[s["as"]] = None
                if c.get("refusal"):
                    continue
                key = None
                if isinstance(c.get("function"), str):
                    key = ("fn", c["function"])
                elif isinstance(c.get("method"), str) and states.get(c.get("on", "$self")):
                    key = ("m", states[c.get("on", "$self")], c["method"])
                if key is not None and len(out.setdefault(key, [])) < (limit or MEMBER_SOURCES_MAX):
                    out[key].append((lane, raw, i))
    return out


#: the member cases of one operation tried as its source, at most (the first that the case rules admit is taken)
MEMBER_SOURCES_MAX = 3


def _from_member_case(found, required, params, specs):
    """The calls of a member case up to and including its call `found[2]`, that call stripped (its expectations carry
    when every dropped setting is the default and no array was dropped), the calls before it without their
    expectations: (case base {estimator, construct}, calls, carried, where)."""
    lane, raw, index = found
    calls = []
    for c in raw["calls"][:index]:
        if c.get("refusal"):
            # (w313: a call the source expects refused is no input of the state: with the settings stripped it may no
            # longer refuse, ProphetForecaster's "was not refused")
            continue
        calls.append({k: v for k, v in c.items() if k != "expect"})
    c = raw["calls"][index]
    values, arrays, defaulted = _strip(c.get("values"), c.get("arrays"), params, required, specs)
    call = {k: v for k, v in c.items() if k not in ("expect", "values", "arrays", "states", "note")}
    call["values"], call["arrays"] = list(values), list(arrays)
    calls.append(call)
    base = {"column": raw["column"]} if raw.get("column", "any") != "any" else {}
    if raw.get("estimator"):
        base["estimator"] = raw["estimator"]
        if raw.get("construct"):
            base["construct"] = raw["construct"]
    carried = [x for x in c.get("expect") or [] if isinstance(x, dict)] if defaulted else []
    return base, calls, carried, "member case %s.%s" % (lane, raw.get("name"))


def _synth_array(a, extents):
    """A required array of the declared dtype and shape at small extents (SYNTH_EXTENTS); None when its form is one no
    plain array states (shards, parts of a record, an adapter's, bytes). An array that also takes a sparse form is
    given dense; an array list is its caller's (`_synthesized_function`)."""
    if any(a.get(k) for k in ("python_shards", "part_of", "from_result", "adapter_filled", "as_bytes",
                               "as_bytes_text")):
        return None
    dtypes = [d for d in a.get("dtypes") or []]
    dtype, labels = None, False
    for d in dtypes:
        word = {"labels": "F32", "text": "TEXT"}.get(d, d)
        if word in SYNTH_DTYPES:
            dtype, labels = word, d == "labels"
            break
    if dtype is None:
        return None
    shape = a.get("shape")
    syms = _shape_symbols(shape)
    if syms is None:
        lead = SHAPE_OR_RE.match(shape or "")
        if lead is not None:
            syms = [lead.group(1)]  # "[n] or [n,k]": the vector form
        elif shape in ("[...]",) or (isinstance(shape, str) and shape.endswith(",...]")):
            syms = [shape[1:].split(",")[0]] if shape != "[...]" else ["n"]
        else:
            return None
        rank = a.get("rank")
        least = rank[0] if isinstance(rank, list) and rank else rank
        if _is_int(least) and least > len(syms):
            # (w313: the declared least rank: neuralops' x of rank 2 to 4 was given as a vector, "x must have 4 axes,
            # got shape (6,)")
            syms = syms + ["d", "p", "q", "k", "t", "c", "m"][:least - len(syms)]
    extents_of = []
    for s in syms:
        if s.isdigit():
            extents_of.append(int(s))
        else:
            extents_of.append(extents.setdefault(s, SYNTH_EXTENTS.get(s, SYNTH_EXTENT_OTHER)))
    count = 1
    for e in extents_of:
        count *= e
    if dtype == "TEXT":
        if len(extents_of) != 1:
            return None
        return {"key": a["name"], "dtype": "TEXT", "shape": extents_of, "data": ["w%d" % (i % 3) for i in range(count)]}
    count *= DTYPE_PARTS.get(dtype, 1)
    square = len(syms) == 2 and syms[0] == syms[1] and not syms[0].isdigit()
    if labels:
        # (class labels: two classes, alternating, as a classifier's or a clustering metric's labels are)
        data = [float(i % 2) for i in range(count)]
    elif dtype in ("F32", "F64") and square:
        # (a square matrix, "[n,n]": symmetric and strictly diagonally dominant with a positive diagonal, so positive
        # definite (Gershgorin): a covariance, a Gram or affinity matrix, a linear system, any square input is valid)
        n = extents_of[0]
        data = [(float(n) if i == j else 0.0) + (((i + j) * 7) % 11 + 1) / 16.0 for i in range(n) for j in range(n)]
    elif dtype in ("F32", "F64", "C64", "C128"):
        data = [((i * 7) % 11 + 1) / 8.0 for i in range(count)]
    elif dtype == "DATETIME_NS":
        data = [i * 1000000000 for i in range(count)]
    else:
        data = [i % 2 for i in range(count)]
    return {"key": a["name"], "dtype": dtype, "shape": extents_of, "data": data}


#: the array roles of a function's sample axis (`_synthesized_function`)
PAIRED_ROLES = ("x", "y", "labels", "y_true", "y_pred", "weights")


def _lead_symbol(shape):
    """The leading symbol of a declared array shape ("[n,d]" -> "n", "[m] or [m,t]" -> "m"), or None."""
    syms = _shape_symbols(shape)
    if syms:
        return syms[0]
    lead = SHAPE_OR_RE.match(shape or "") if isinstance(shape, str) else None
    return lead.group(1) if lead is not None else None


def _synthesized_function(world, f):
    """The call of function `f` from its schema: its required arrays at small extents (an unnamed array list one item
    "<list>.0"; an estimator function's optional y too: the data its estimator fits), its required values of a plain
    kind or the listed example, a required estimator value a state made by its default construction (`_made_state`,
    fitted when the function borrows a fitted one), the calls that make them first. _NoCase when one has no form."""
    params, required, specs = _function_specs(f)
    examples = _example_values(world, f["path"])
    calls, values = [], []
    # (a listed example of a value that the schema calls optional is given too: fem.tabulate's cell_type, whose None names
    # no cell where there are points alone; as a method's is, `_method_call`)
    for name in sorted(required | (set(examples) & set(params))):
        p = params[name]
        if name in examples:
            values.append(examples[name])
        elif p.get("path"):
            raise _NoCase("file", "%s %ss the file at its required %s" % (f["path"], p["path"], name))
        elif _takes_state(p):
            values.append(_made_state(world, p, calls, f["path"]))
        else:
            v = _synth_value(p)
            if v is None:
                raise _NoCase(_reason_kind_of(p), "%s's required %s (%s) has no example" % (f["path"], name,
                                                                                           p.get("value")))
            values.append(v)
    # (an estimator's function: ten rows, so a five-fold default split tests two rows a fold)
    extents, arrays = ({"n": 10} if calls else {}), []
    rows_symbol = None
    for a in f.get("arrays") or []:
        if a.get("optional") and a["name"] not in examples and not (calls and a.get("role") == "y"):
            continue  # (an optional array a listed example gives is given: d2_log_loss_score's y_proba)
        if a["name"] in examples:
            arrays.append(dict(examples[a["name"]], key=a["name"]))
            continue
        lead = _lead_symbol(a.get("shape"))
        if a.get("role") in PAIRED_ROLES and lead is not None and not lead.isdigit():
            # (2026-12-15: the arrays of one sample axis (X and y, y_true and y_pred) share its extent whatever
            # symbol each declares ("[n,d]" and "[m] or [m,t]"): mutual_info_* refused "X and y have different
            # numbers of rows", regression_report "y_true and y_pred have different shapes (6, 1) and (3, 1)")
            if rows_symbol is None:
                rows_symbol = lead
            elif lead != rows_symbol and lead not in extents:
                extents[lead] = extents.setdefault(rows_symbol, SYNTH_EXTENTS.get(rows_symbol, SYNTH_EXTENT_OTHER))
        if a.get("list") and a.get("named"):
            raise _NoCase("state" if a.get("role") in ("parameter", "graph") else "other",
                          "%s's required %s is a named list of arrays (a model's parameters, a record's columns) the "
                          "schema states no names for" % (f["path"], a["name"]))
        made = _synth_array(a, extents)
        if made is None:
            raise _NoCase("other", "%s's required array %s takes no plain form" % (f["path"], a["name"]))
        if a.get("list"):
            made["key"] = a["name"] + ".0"  # (one item of the unnamed list)
        arrays.append(made)
    return calls + [{"function": f["path"], "values": values, "arrays": arrays}], [], \
        "inputs synthesized from the schema: each required array at the extents %s of its declared shape, each " \
        "required value of a plain kind or its listed example%s" % (
            ", ".join("%s=%d" % kv for kv in sorted(extents.items())) or "of its shape",
            ", each estimator value made by its default construction" if calls else ""), None, "any"


#: the beginning of a source whose calls a verify test states (`_from_test_calls`)
TEST_CALLS_SOURCE = "the calls of a verify test"
#: what a schema's verify_none says of a function whose input another function makes (bayesopt: "where a model is made first")
MADE_FIRST = " made first"
#: the tests of one function tried as its source, at most
TEST_CALLS_MAX = 3


def _function_tests(lanes):
    """{a function's path: [(the verify test's name, its verify form, the place of a call of the function among the form's
    calls)]} of the verify tests whose calls include functions. A call that is refused there is none, nor one of a test
    that is itself made from a default-settings case (tools/ops/gen_gradient_checks.py NAME)."""
    out = {}
    for lane in lanes or []:
        if str(lane.get("name")).startswith("identity.gradient."):
            continue
        v = lane.get("verify") if isinstance(lane, dict) and "function" not in lane else None
        if not isinstance(v, dict) or not isinstance(v.get("calls"), list) or v.get("peer"):
            continue
        for at, c in enumerate(v["calls"]):
            if isinstance(c, dict) and isinstance(c.get("function"), str) and not c.get("refusal") \
                    and not (v.get("expect_refusal") and at + 1 == len(v["calls"])):
                out.setdefault(c["function"], []).append((lane.get("name"), v, at))
    return out


def _array_base(key, specs):
    """The declared array that a call's array `key` belongs to: itself, or the list it is an item of ("libraries.0")."""
    return key if key in specs else str(key).split(".")[0]


def _always_given(world, f):
    """What every verify test of function `f` gives it though the schema calls it optional, None when left out: a program
    (solve_dae's fun), a number (an improvement's best_f), a second sample. Whether a call without it is admitted no test
    says, and most often it is not ("no function: give fun"), so a default-settings call gives it too. Of a function that
    no test calls, nothing."""
    params, required, specs = _function_specs(f)
    common = None
    for _name, v, at in world.fn_tests.get(f["path"], ()):
        c = v["calls"][at]
        given = {x.get("key") for x in c.get("values") or [] if x.get("kind") not in ("None", "none")}
        given |= set(c.get("keywords") or {})
        given |= {_array_base(a.get("key") or a.get("name"), specs) for a in c.get("arrays") or [] if "absent" not in a}
        common = given if common is None else common & given
    return {n for n in common or () if (n in params and n not in required and params[n].get("default") is None
                                        and n not in ("device", "numeric_mode") + SEED_PARAMS)
            or (specs.get(n) or {}).get("optional")}


def _made_arrays(world, f, entry, always):
    """The required arrays of function `f`, and those that every test gives it (`always`), that another function makes (a
    fitted model, a record, a manifold): those that its verify tests give as an earlier call's answer and never as
    numbers; and, where its schema says that what it takes is made first (MADE_FIRST), the required ones that no test
    shows. Numbers made up in their place are no such record: the library refuses them (lane w1402: 23 residency tests
    of bayesopt on a model of shape (6,), which tested nothing)."""
    _, _, specs = _function_specs(f)
    how = {n: set() for n, a in specs.items() if not a.get("optional") or n in always}
    for _name, v, at in world.fn_tests.get(f["path"], ()):
        for a in v["calls"][at].get("arrays") or []:
            base = _array_base(a.get("key") or a.get("name"), specs)
            if base in how:
                how[base].add("ref" in a)
    says = MADE_FIRST in str((entry or {}).get("verify_none") or "")
    return sorted(n for n, seen in how.items() if seen == {True} or (says and not seen))


def _calls_read(calls, at):
    """The places of the calls whose answers call `at` of a verify form reads, through any number of calls, and its own,
    in order; None where one is no plain function call (a state the test makes, a tensor of its session, a file)."""
    made = {c["as"]: k for k, c in enumerate(calls[:at]) if isinstance(c, dict) and isinstance(c.get("as"), str)}
    wanted, todo = set(), [at]
    while todo:
        k = todo.pop()
        if k in wanted:
            continue
        wanted.add(k)
        c = calls[k]
        if not isinstance(c.get("function"), str) or c.get("refusal") or c.get("inout") or any(
                set(v) & {"ref", "refs", "saved", "json_dict", "text_of"} for v in c.get("values") or []):
            return None
        for a in c.get("arrays") or []:
            if "ref" in a:
                if a["ref"] not in made:
                    return None
                todo.append(made[a["ref"]])
    return sorted(wanted)


def _from_test_calls(world, f, made, always):
    """The calls of function `f` that verify tests make at its default settings, each with the function calls that make what
    it reads, as candidates (`_from_x_cases`' form), the shortest first. Only a call that leaves every setting at its
    default but those of `always` (`_always_given`): another's arrays may be shaped for the setting that the default call
    omits. `made`: whether an array of it is another function's answer; of a function that takes numbers alone only a test
    that gives it those."""
    params, required, specs = _function_specs(f)
    required = required | always
    specs = {n: dict(a, optional=False) if n in always else a for n, a in specs.items()}
    found = []
    for order, (name, v, at) in enumerate(world.fn_tests.get(f["path"], ())):
        places = _calls_read(v["calls"], at)
        if places is None or (len(places) > 1 and not made):
            continue
        cut = []
        for k in places:
            c = {key: x for key, x in v["calls"][k].items() if key in ("function", "values", "arrays", "keywords", "as")}
            if c.get("arrays"):  # (an array stated absent is one the call leaves out)
                c["arrays"] = [a for a in c["arrays"] if "absent" not in a]
            if c.get("values"):  # (a verify call may spell the kind of None as a construction's, "none")
                c["values"] = [dict(x, kind="None") if x.get("kind") == "none" else x for x in c["values"]]
            cut.append(c)
        cut[-1].pop("as", None)
        text = json.dumps(cut)
        if VERIFY_DIR_WORD in text:
            continue
        found.append((bool(v.get("gpu_only")), len(places), len(text), order, name, v, cut))
    out = []
    for gpu, _, _, _, name, v, cut in sorted(found, key=lambda x: x[:4]):
        try:
            calls, _ = _verify_calls_m(world, copy.deepcopy(cut), [], [], None, None,
                                       world.fixtures.get(v.get("fixture", "shared")) or {})
        except _NoCase:
            continue
        last = calls[-1]
        by_key = dict(specs, **{a["key"]: specs[_array_base(a["key"], specs)] for a in last["arrays"]
                                if _array_base(a["key"], specs) in specs})
        last["values"], last["arrays"], defaulted = _strip(last["values"], last["arrays"], params, required, by_key)
        if not defaulted:
            continue
        out.append((calls, [], "%s: %s" % (TEST_CALLS_SOURCE, name), None, "gpu" if gpu else "any"))
        if len(out) == TEST_CALLS_MAX:
            break
    return out


def _function_candidates(world, f, entry, member_found, defaults):
    """The default-settings cases of function `f` (its manifest entry; `entry` its X record) from each source in
    order (the section note), each as (raw case, meta {source, undecided, numeric, verify}), the first that the case
    rules admit being the function's case; and the _NoCase of the synthesis when it could make none."""
    params, required, specs = _function_specs(f)
    sources, reasons = [], []
    if entry is not None:
        sources += [({}, c) for c in _from_x_cases(entry, f)]
        sources += [({}, c) for c in _from_estimator_cases(world, entry, f)]
    # audit w632a: the function's NEW states (kind "state": read_h5ad's adata, import_model's program), which every
    # setting answers; the stripped call still takes them (`states`: not a setting), so the replay frees them at the
    # case's end (`_call`: a served function call leaves none untaken)
    new_states = {o.get("name") for o in f.get("outputs") or [] if o.get("kind") == "state"}
    for found in member_found or ():
        base, calls, carried, where = _from_member_case(found, required, params, specs)
        taken = [s for s in found[1]["calls"][found[2]].get("states") or []
                 if isinstance(s, dict) and s.get("of") in new_states]
        if taken:
            calls[-1]["states"] = copy.deepcopy(taken)
        sources.append((base, (calls, carried, "the inputs of %s" % where, None, "any")))
    if entry is not None:
        verify_form = _from_verify_form(entry, f)
        if verify_form is not None:
            sources.append(({}, verify_form))
    examples = _example_values(world, f["path"])
    made, always, shown = [], set(), False
    if not sources and not examples and f["path"] not in world.refused:
        # (a function with a listed example or a listed refusal is stated by a person: its call is synthesized from that)
        always = _always_given(world, f)
        made = _made_arrays(world, f, entry, always)
        shown = bool(world.fn_tests.get(f["path"])) and any(not a.get("optional") for a in specs.values())
        sources += [({}, c) for c in _from_test_calls(world, f, bool(made), always)]
    try:
        if made:
            raise _NoCase("state", "%s's %s is what another function answers, and no verify test calls it at its default "
                                   "settings in a form that a case states" % (f["path"], ", ".join(made)))
        if always:
            raise _NoCase("verify run", "every verify test gives %s its %s, which the schema lets a call leave out: whether a "
                                        "call without is served no test says, and none of theirs is at its default settings "
                                        "in a form that a case states" % (f["path"], ", ".join(sorted(always))))
        if shown:
            # (its tests show what its arrays hold, a distribution, a mesh, sorted times, which numbers made up do not)
            raise _NoCase("verify run", "the verify tests of %s give its arrays values of a meaning, none of them in a call at "
                                        "its default settings that a case states" % f["path"])
        synthesized = ({}, _synthesized_function(world, f))
        if any(isinstance(v, dict) and "dtype" in v for v in examples.values()) or (
                (world.examples.get(f["path"]) or {}).get("first")):
            # (2026-12-15: a listed example that states the data states the smallest valid call of the function, so
            # its call goes first: a stripped source too small for the defaults (knn_graph's 6 rows for the default
            # 15 neighbours) or of a form the defaults refuse (precision_score's multiclass labels at
            # average='binary') came first before; an example of a value alone goes first when it says "first":
            # signal.cheby2's Wn, where another source's call came first and was refused "Must specify a single
            # critical frequency Wn" at the fourth replay)
            sources.insert(0, synthesized)
        else:
            sources.append(synthesized)
    except _NoCase as err:
        reasons.append(err)
    out = []
    for base, (calls, carried, source, verify, column) in sources:
        calls = copy.deepcopy(calls)
        last = calls[-1]
        given = {v.get("key") for v in last.get("values") or [] if isinstance(v, dict)}
        presence = function_presence(defaults.get(f["path"]), given)
        expects, undecided = function_call_expects(f, presence, last.get("arrays"))
        last["expect"] = without_stated_nonfinite(expects, carried) + copy.deepcopy(list(carried))
        if "cpu" not in (f.get("devices") or ()):
            column = "gpu"
        case = {"name": _case_name("fn", f["path"]), "column": column if column in COLUMNS else "any",
                "fixture": "default settings of %s: %s; every optional setting omitted; expectations: the schema's "
                           "outputs at the defaults (present or absent, dtype, rank, extents)%s" % (
                               f["path"], source, "; the source case's own expectations" if carried else ""),
                "calls": calls}
        case.update(copy.deepcopy(base))
        if verify:
            case["note"] = "the same inputs as %s" % verify
        out.append((case, {"source": source.split(":")[0], "undecided": undecided,
                           "numeric": ["carried"] if carried else [], "verify": verify}))
    return out, reasons


# ---- a method's case from its estimator's E record: the conformance construction, the generic fit, the method


def _fit_arrays(fit_form, fixture_name, fixture, fit):
    """The generic fit's arrays (capi/tests/capi_smoke.c `case_fit_of`, every form it has): X the fixture's rows x
    cols (rank 3: rows x cols x 1; "epochs": rows x 1 x cols, one channel of cols samples), y the fixture's codes (a
    class-codes y, given as labels) or its targets; "y_pairs" y rows x 2 (each row's code, its target); a fit with no X
    takes y alone (a series: 1 x rows); "series_times" X the rows' times and y one series of rows; a fit with no inputs
    none. None for a form a member case cannot state (label counts: a ragged label input)."""
    form = fit_form or "xy"
    if form not in ("xy", "y_only", "y_column", "y_pairs", "epochs"):
        return None
    inputs = {i.get("name"): i for i in fit.get("inputs") or []}
    rows, cols = fixture.get("rows"), fixture.get("cols")
    if not _is_int(rows) or not _is_int(cols) or not isinstance(fixture.get("x"), list):
        return None
    out = []
    if form in ("xy", "y_pairs", "epochs") and "X" in inputs:
        x = _fixture_x(inputs["X"], fixture, epochs=form == "epochs")
        if x is None:
            return None
        out.append(x)
    codes_y = [float(v) for v in fixture["y_codes"]]
    if form == "y_column":
        out.append({"key": "y", "dtype": "F32", "rows": rows, "cols": 0, "data": list(fixture["y"])})
    elif form == "y_pairs":
        pairs = [v for i in range(rows) for v in (codes_y[i], float(fixture["y"][i]))]
        out.append({"key": "y", "dtype": "F32", "rows": rows, "cols": 2, "data": pairs})
    elif "y" in inputs:
        y = inputs["y"]
        codes = y.get("class_codes") or form == "y_only"
        data = codes_y if codes else list(fixture["y"])
        if (form == "xy" and "X" not in inputs and not codes) or fixture_name == "series_times":
            out.append({"key": "y", "dtype": "F32", "shape": [1, rows], "data": data})  # one series of rows values
        else:
            out.append({"key": "y", "dtype": "F32", "rows": rows, "cols": 0, "data": data})
    return out


def _fixture_x(spec, fixture, epochs=False):
    """X of an input `spec` from the fixture: rank 2 rows x cols, rank 3 rows x cols x 1 (`epochs`: rows x 1 x cols);
    an X taken in its "given" dtype is given as float32. None for texts, complex or another rank."""
    syms = _shape_symbols(spec.get("shape"))
    dtype = {"given": "F32"}.get(spec.get("dtype"), spec.get("dtype"))
    if dtype not in ("F32", "F64"):
        return None
    if syms is None or len(syms) == 2:
        return {"key": "X", "dtype": dtype, "rows": fixture["rows"], "cols": fixture["cols"], "data": list(fixture["x"])}
    if len(syms) == 3:
        shape = [fixture["rows"], 1, fixture["cols"]] if epochs else [fixture["rows"], fixture["cols"], 1]
        return {"key": "X", "dtype": dtype, "shape": shape, "data": list(fixture["x"])}
    return None


def _query_column(rows):
    """A query column of `rows` values in (0, 1) (times, probabilities, positions along a fitted range):
    (i * 7 mod 11 + 1) / 16."""
    return [((i * 7) % 11 + 1) / 16.0 for i in range(rows)]


def _synth_block_array(a, rows, cols, fixture=None):
    """A method's required block array, stated by dtypes and rank only: rank 1 [rows], 2 [rows, cols], 3 [rows, cols,
    1], 4 [2, 2, 4, 4], 0 a scalar; its first plain dtype (a float one first); floats in (0, 1), integers 0 / 1. None
    for a list or a dtype no case states."""
    if a.get("list") or a.get("python_shards"):
        return None
    dtypes = a.get("dtypes") or []
    # (w319: ids are integers: the byte models' ids were refused as floats, "ids must be an integer array", "Byte-LM
    # ids must be a int32 array"; Embedding's "ids must be integers")
    order = ("I32", "I64", "U8", "F32", "F64") if a.get("name") in ID_ARRAYS else ("F32", "F64", "I32", "I64", "U8")
    dtype = next((d for d in order if d in dtypes), None)
    rank = a.get("rank")
    rank = rank[0] if isinstance(rank, list) and rank else (1 if rank in (None, "any") else rank)
    if dtype is None or not _is_int(rank) or not 0 <= rank <= 4:
        return None
    # (rank 4: an image batch, two images of two channels of 4 x 4: a 2 x 2 pooling window or a 3 x 3 kernel fits)
    shape = [2, 2, 4, 4] if rank == 4 else [rows, cols, 1][:rank]
    if rank == 3 and fixture is not None and dtype in ("F32", "F64") and isinstance(fixture.get("x"), list) \
            and len(fixture["x"]) == rows * cols:
        # (w316: one sequence of `rows` steps of `cols` features, the fixture's own x, as the core verify reads a
        # block's input: a block's d_model is its fixture's cols (sequence_d8, sequence_d32); [rows, cols, 1] was
        # refused "x must be (B, L, d_model) ... the weights' d_model 8")
        return {"key": a["name"], "dtype": dtype, "shape": [1, rows, cols], "data": list(fixture["x"])}
    count = 1
    for e in shape:
        count *= e
    data = _query_column(count) if dtype in ("F32", "F64") else [i % 2 for i in range(count)]
    return {"key": a["name"], "dtype": dtype, "shape": shape, "data": data}


class _NoCase(Exception):
    """Why a call's required inputs cannot be stated: `kind` one of REASON_KINDS, `words` the reason."""

    def __init__(self, kind, words):
        Exception.__init__(self, words)
        self.kind, self.words = kind, words


#: the kinds of a real reason (the summary counts listed operations by them)
REASON_KINDS = ("file", "gpu", "processes", "callback", "state", "verify run", "alias", "case word", "other")


def _method_specs(m):
    """A method's parameters, the names it requires (required params, required non-descriptor inputs, required block
    arrays) and its arrays' specs (inputs X / y data, other inputs and block arrays by role)."""
    params = {p.get("name"): p for p in m.get("params") or [] if isinstance(p, dict)}
    # (the fifth replay: a C-only keyword every adapter derives from the state itself, "c_added": "self" (the session
    # of LayerNorm / Embedding / MoEBlock to_device), is always passed through C: required in a C call; LayerNorm's
    # to_device without it was refused "requires session=, a mojolearn.ops.Session")
    required = {n for n, p in params.items() if p.get("required") or p.get("c_added") == "self"}
    required |= {i.get("name") for i in m.get("inputs") or [] if not i.get("optional") and i.get("name") not in DIRECT}
    specs = {}
    for i in m.get("inputs") or []:
        role = {"X": "x", "y": "y"}.get(i.get("name"), "weights" if i.get("name") == "sample_weight" else "data")
        specs[i.get("name")] = {"optional": bool(i.get("optional")), "role": role, "shape": i.get("shape")}
    for a in m.get("arrays") or []:
        specs[a.get("name")] = {"optional": bool(a.get("optional")), "role": a.get("role"), "shape": a.get("shape")}
    return params, required, specs


def _value_truth(v):
    """The truth of case value `v` (the call form: a bool, an int, a float or None), or None when its form has no
    plain truth here (a text, a list, a reference)."""
    if not isinstance(v, dict) or any(k in v for k in ("ref", "refs", "from", "saved")):
        return None
    kind = v.get("kind")
    if kind in ("bool", "int"):
        return v.get("integer") not in (0, None, False)
    if kind == "float":
        return v.get("number") not in (0, 0.0, None)
    if kind == "None":
        return False
    return None


def _method_presence(m, given, arrays_given=()):
    """{output name: True / False / an UNDECIDED word} of a method's outputs for a call that gives the values `given`
    ({key: its truth, or None when its form has none: `_value_truth`}) and leaves every other setting at its default:
    an output with "when" {param, truthy} is present when the param's value (given, else its default) is (or is not)
    truthy; "given" when the call gives that param in a form of no plain truth; "unknown" for a condition of another
    form. `arrays_given`: the keys of the arrays the call passes (the y half of a two-block answer exists only when
    the optional y is given)."""
    params = {p.get("name"): p for p in m.get("params") or [] if isinstance(p, dict)}
    optional_y = any(i.get("name") == "y" and i.get("optional") for i in m.get("inputs") or [])
    out = {}
    for o in m.get("outputs") or []:
        when = o.get("when")
        if optional_y and str(o.get("name", "")).startswith("y_") and not isinstance(when, dict):
            # (w313: the y half of a two-block answer, PLS's y_scores and y_reconstructed, exists only when the
            # optional y is given ("only when y is given", pls.json:69); the schema has no `when` form for an input,
            # so this reads the input: present when the call gives y. The verify answer check found a joined case
            # stating y_scores of transform(X) with no y)
            # (w316: absent is not stated: the core answers no "@present" mark for it, "y_reconstructed: absent from the
            # RESULT, but the core does not mark it absent": the entry decides, undecided)
            out[o.get("name")] = True if "y" in arrays_given else "entry"
            continue
        if o.get("absent_when_empty"):
            # (w316: left out of the RESULT when its block is empty, a GRU's or RNN's c_n: the member decides)
            out[o.get("name")] = "entry"
            continue
        if not isinstance(when, dict):
            out[o.get("name")] = True
            continue
        p = params.get(when.get("param"))
        if "truthy" not in when:
            out[o.get("name")] = "unknown"
        elif when.get("param") in given:
            truth = given[when["param"]]
            out[o.get("name")] = "given" if truth is None else bool(truth) == bool(when["truthy"])
        elif p is None or "default" not in p:
            out[o.get("name")] = "unknown"
        else:
            out[o.get("name")] = bool(p["default"]) == bool(when["truthy"])
    return out


def _method_expects(m, call, dims, labels=None, nonfinite=False):
    """The structure (and independent numerical) expectations of method `m`'s call: (expectations, outputs left
    undecided, numerical kinds). `labels`: the labels its state was fitted on (class codes answer among them).
    `nonfinite`: its estimator's docs state NaN or an infinity (no output judged finite). The properties are the ones
    the schema declares for the kind of output (never read from an estimator's or a method's name): a method
    "answer_kind" "probabilities" (each row sums to one, every element in [0, 1]) or "probability_parts" (every
    element in [0, 1]); an output role "class_codes" (among the fitted labels) or "cluster_labels" (from -1)."""
    output = m.get("output") or {}
    form = output.get("form")
    out, undecided, numeric = [], [], []
    if "dsts" in call:
        return [{"of": "dsts", "answered": True}], undecided, numeric  # (the call answers its dsts block only)
    if m.get("outputs"):
        # (its outputs by name, whatever its form: kneighbors' rows are its distances and indices)
        truths = {v.get("key"): _value_truth(v) for v in call.get("values") or [] if isinstance(v, dict)}
        keys = {a.get("key") for a in call.get("arrays") or [] if isinstance(a, dict)}
        names = [o.get("name") for o in m["outputs"] if isinstance(o, dict)]
        shared = {n for n in names if names.count(n) > 1}
        if shared:
            # (the fifth replay: two forms of one output under one name, chosen by a "when" (SCVI.get_elbo's mean
            # scalar at return_mean=True, each cell's array otherwise): the form whose own "when" does not hold is no
            # output of this call, and the name is the other form's; read by name, the last form's absence was stated
            # for both, "elbo: absent from the RESULT, but the core does not mark it absent")
            m = dict(m, outputs=[o for o in m["outputs"] if not (
                isinstance(o, dict) and o.get("name") in shared
                and _method_presence(dict(m, outputs=[o]), truths, keys).get(o.get("name")) is False)])
        presence = _method_presence(m, truths, keys)
        ragged = m.get("python_ragged_output")
        if isinstance(ragged, dict) and ragged.get("values") and ragged.get("counts"):
            # (the fifth replay: a ragged answer, its values cut by its per-row counts, is answered as the list of one
            # tuple per row, "0", "1", ... (core/member_result.mojo `member_result_cut_by`), never under the two
            # outputs' names: MultiLabelBinarizer.inverse_transform read "no output labels"; named by the data)
            presence = {name: ("form" if name in (ragged["values"], ragged["counts"]) else truth)
                        for name, truth in presence.items()}
        if m.get("nested_result"):
            # (the fifth replay: a "nested_result" method's outputs, MCMC.summary's "<site>__<column>", are answered
            # under dotted names, "x.mean" (core/member_host_door.mojo: the RESULT's one nesting grammar), and only for
            # the sites its target has (bayes.json summary note: "a site ... the target has not, is absent"): which
            # sites, the entry decides; 84 expectations read "no output x__mean", "no output coef__mean", ...)
            presence = {name: "entry" for name in presence}
        out, undecided = _outputs_expects(m["outputs"], presence, dims, False, nonfinite)
        pair = m.get("answer_pair")
        if isinstance(pair, dict):
            # (the fifth replay: an "answer_pair" method's answer is the pair (first, {name: value}) the core lays out
            # (core/member_host_door.mojo `member_result_pair_dict`): its first output answered as "0", the others as
            # "1.<name>"; Generator.dropout read "no output values" / "seed" / "stream" / "p" / "scale" / "offset")
            names = {n: "1." + n for n in pair.get("dict") or []}
            names[pair.get("first")] = "0"
            out = [dict(x, of=names[x["of"]]) if x.get("of") in names else x for x in out]
        if any("range" in x for x in out):
            numeric.append("range")
    elif form == "rows":
        x = {"of": ""}
        role = output.get("role")
        if (output.get("dtype") in DTYPES and role != "class_codes" and not output.get("dtype_from_block")
                and not m.get("member_dtype")):
            # (class codes come back as the caller's labels, in the labels' dtype: no dtype then; an output in a loaded
            # model's own dtype, "dtype_from_block", has none the schema fixes; nor a member's own answer passed on,
            # "member_dtype": a search's, a pipeline's, a stack's, RFE's (2026-12-15: the first strict verify read
            # "has dtype N" on 20 such answers; a composite that computes its own answer, a vote, a bagging average,
            # a boost, keeps its declared dtype judged)
            x["dtype"] = output["dtype"]
            if output["dtype"] == "C64" and any(isinstance(v, dict) and v.get("key") == "pairs" and _value_truth(v)
                                                for v in call.get("values") or []):
                # (lane w719, run r18: RealSHT and RealVectorSHT with pairs=True, "has dtype 0, its case states 11")
                # a complex answer asked as (re, im) pairs is float32
                x["dtype"] = "F32"
        shape = _expected_shape(output.get("shape"), dims)
        if shape is not None and -1 not in shape:
            # (a symbol the inputs do not bind, a target axis "t", may be absent from the answer: no extents then)
            x["shape"] = shape
        if output.get("dtype") in FINITE_DTYPES and role not in ("class_codes", "cluster_labels") and not nonfinite:
            x["finite"] = True
        if m.get("answer_kind") == "probabilities":
            x["rows_sum"] = 1.0
            x["tolerance"] = PROBABILITY_ROW_TOLERANCE
            numeric.append("rows_sum")
        if len(x) == 1:
            x["answered"] = True
        out.append(x)
        if m.get("answer_kind") in ("probabilities", "probability_parts"):
            # (parts: one per output or label, each summing to one, which the call's answer does not delimit: the
            # range only)
            out.append({"of": "", "range": [0.0, 1.0]})
            numeric.append("range")
        if role == "class_codes" and labels:
            out.append({"of": "", "in_set": sorted({float(v) for v in labels})})
            numeric.append("in_set")
        if role == "cluster_labels":
            out.append({"of": "", "range": list(CLUSTER_LABEL_RANGE)})
            numeric.append("range")
    elif form == "scalar":
        if output.get("dtype") in FINITE_DTYPES and not nonfinite:
            out.append({"of": "", "finite": True})
        else:
            out.append({"of": "", "answered": True})
    elif form == "tuple":
        out.append({"of": "0", "answered": True})  # (the core nests a tuple answer: its items "0", "1", ...)
    elif form == "pairs":
        out.append({"of": "0.0", "answered": True})  # (a split's pairs: the first pair's train part)
    elif form not in ("self", "none"):
        undecided.append("form")  # (a dict of outputs, nodes, steps: answered under names the data gives)
    return out, undecided, numeric


class _State:
    """A state of a case under construction: its name, class, manifest entry, the fixture its fit read and that
    fit (its arrays, its keyword values, whether y was class codes), the arrays of its construction (a
    constructor-held series)."""

    def __init__(self, name, cls, entry, fixture=None, fixture_name="shared", fit=None, fit_arrays=None,
                 fit_values=(), codes=False, construct=()):
        self.name, self.cls, self.entry = name, cls, entry
        self.fixture, self.fixture_name = fixture, fixture_name
        self.fit, self.fit_arrays, self.fit_values, self.codes = fit, fit_arrays, list(fit_values), codes
        self.construct_arrays = [c for c in construct if c.get("kind") == "array" and c.get("cols")]
        self.verify_call = None  # (the verify form's own call of the tested method, `_verify_state`)
        self.sample_x = None  # (the verify form's own input of rank 3 or more, `_verify_state`)
        self.recipe_arrays = {}  # (the verify form's own arrays by key, the first call passing each, `_verify_state`)
        self.gpu_only = False  # (its verify form runs on a GPU column only, `_verify_state`)
        self.batch = None  # (the batch_size its verify form allocates a decode state with, `_verify_state`)


class _World:
    """What every case of one generation reads: the manifest, the E records and fixtures, the listed examples."""

    def __init__(self, man, e_records, fixtures, listed, v_lanes=None, fn_tests=None):
        self.man, self.e_records, self.fixtures = man, e_records, fixtures
        self.fn_tests = fn_tests or {}  # (the verify tests that call each function: `_function_tests`)
        # (the core verify's own estimator lanes, core/schema/verify_lanes.json and verify_lanes.d: {class: [resolved
        # verify forms]}, `_verify_lane_state`)
        self.v_lanes = v_lanes or {}
        self.examples = listed.get("examples", {})
        self.recipe = listed.get("recipe", {})
        self.refused = listed.get("refused", {})
        self.default_estimator = listed.get("default_estimator")
        self.counter = 0
        self.depth = 0  # (states made for states: `_made_state`)

    def fresh(self, prefix):
        self.counter += 1
        return "$%s%d" % (prefix, self.counter)


def _example_values(world, op):
    """The listed examples of operation `op`: {key: a call value (key set) or an array}."""
    ex = world.examples.get(op) or {}
    return {k: dict(v, key=k) for k, v in (ex.get("values") or {}).items()}


def _e_fit(world, cls, fit_method=None):
    """(fixture name, fixture, fit method, fit arrays, fit values, codes) of class `cls`'s generic fit from its E
    record, or None when it has none a member case states."""
    e = world.man.estimator(cls)
    rec = world.e_records.get(cls) or {}
    fit = _Manifest.method(e, fit_method or "fit") if e else None
    if fit is None or fit.get("op") != "FIT" or fit.get("python_ragged"):
        return None
    name = rec.get("fixture", "shared")
    fixture = world.fixtures.get(name)
    if fixture is None:
        return None
    arrays = _fit_arrays(rec.get("fit_form"), name, fixture, fit)
    values = [_construct_as_value(c) for c in rec.get("fit_keywords") or []]
    if arrays is None or any(v is None for v in values):
        return None
    codes = any(i.get("name") == "y" and i.get("class_codes") for i in fit.get("inputs") or []) \
        or rec.get("fit_form") == "y_only"
    return name, fixture, fit, arrays, values, codes


def _required_construct(world, cls, given=()):
    """The construct values of class `cls` with its required values only: each from `given` (a construction that
    holds it: its conformance or verify construction), else a listed example, else a plain one; an estimator value
    a made state (`_made_state`, its calls appended to the returned list). (construct, calls before) or _NoCase."""
    e = world.man.estimator(cls)
    if e is None:
        raise _NoCase("other", "%s is no estimator of the manifest" % cls)
    by_param = {c.get("param"): c for c in given or [] if isinstance(c, dict)}
    examples = (world.examples.get(cls) or {}).get("construct") or {}
    construct, calls = [], []
    for p in e.get("params") or []:
        if not isinstance(p, dict) or not p.get("required"):
            continue
        name = p.get("name")
        if name in by_param:
            construct.append(by_param[name])
        elif name in examples:
            construct.append(dict(examples[name], param=name))
        elif _takes_state(p):
            v = _made_state(world, p, calls, "%s(%s)" % (cls, name))
            construct.append({"param": name, "ref": v["ref"]} if "ref" in v else
                             {"param": name, "refs": v["refs"], "names": []})
        else:
            v = _synth_value(p)
            if v is None:
                raise _NoCase(_reason_kind_of(p), "%s's required %s (%s) has no example" % (cls, name, p.get("value")))
            value = {"int": "integer", "float": "number", "bool": "integer", "str": "text"}[v["kind"]]
            construct.append({"param": name, "kind": v["kind"],
                              "value": bool(v[value]) if v["kind"] == "bool" else v[value]})
    return construct, calls


def _data_param(p):
    """Is construction param `p` data the model is made of, not a setting: required, or the file it reads its
    vocabulary or table from (a path param: a tokenizer's ranks_file)?"""
    name = str(p.get("name", "")) if isinstance(p, dict) else ""
    # (w313: input_shape is the layout of the rows the layer reads, (C, H, W), not a setting: without it the pooling
    # and batch-norm layers refused the fixture's rows, "row input needs input_shape=(C, H, W)")
    return isinstance(p, dict) and bool(p.get("required") or p.get("path") or name.endswith(("_file", "_path"))
                                        or name in DATA_CONSTRUCT_PARAMS)


#: construction params that describe the data, not a setting (w313)
DATA_CONSTRUCT_PARAMS = ("input_shape",
                         # (the fifth replay: an imported model's text, ImportedTreeModel's model_str (exactly one of
                         # model_file or model_str, its doc): the model it is made of, as a file param is; without it
                         # the make was refused "the model is neither an XGBoost JSON model nor a LightGBM text model")
                         "model_str")


def _non_default(world, cls, construct):
    """The params of class `cls` that the construct values `construct` set to something other than their declared
    default (a data param is never one: it is an input, not a setting, `_data_param`); a ref, a nested value or a
    dict of an optional param always counts (no plain default states it)."""
    e = world.man.estimator(cls) or {}
    params = {p.get("name"): p for p in e.get("params") or [] if isinstance(p, dict)}
    out = []
    for c in construct or []:
        name = c.get("param") if isinstance(c, dict) else None
        p = params.get(name)
        if _data_param(p):
            continue
        value = None if ("ref" in c or "refs" in c or c.get("kind") in ("tree", "dict")) else _construct_as_value(c)
        if value is None or not _is_default(value, p):
            out.append(name)
    return out


def _default_construct(world, cls, construct, fill_words=()):
    """A recipe's construction of class `cls` (`construct`: the schema's conformance or verify construction) reduced
    to the class's required values (`_required_construct`, each taken from the recipe where it holds it): (construct,
    calls that make its estimator values first, the recipe's params dropped that were not at their default). _NoCase
    when a required value has no form, or when the recipe's weights fill reads a dropped param (`fill_words`: its
    extents are the recipe's sizes)."""
    dropped = _non_default(world, cls, construct)
    clash = sorted(set(dropped) & set(fill_words or ()))
    if clash:
        raise _NoCase("other", "%s's weights fill is sized by the recipe's %s" % (cls, ", ".join(clash)))
    kept, before = _required_construct(world, cls, construct)
    e = world.man.estimator(cls) or {}
    params = {p.get("name"): p for p in e.get("params") or [] if isinstance(p, dict)}
    held = {c.get("param") for c in kept}
    kept += [c for c in construct or [] if isinstance(c, dict) and c.get("param") not in held
             and _data_param(params.get(c.get("param")))]  # (an optional data param the recipe gives: its file)
    return kept, before, dropped


def _required_values(m, values):
    """A method call's keyword values (an E record's fit keywords) reduced to the method's required ones: (kept, the
    names of the dropped ones that were not at their default)."""
    params, required, _ = _method_specs(m or {})
    kept, dropped = [], []
    for v in values or []:
        if v.get("key") in required:
            kept.append(v)
        elif not _is_default(v, params.get(v.get("key"))):
            dropped.append(v.get("key"))
    return kept, dropped


def _made_by_call(world, cls):
    """Is class `cls` made only by another call (Session.capture makes a Program, import_model an ImportedProgram,
    importers.onnx.read a GraphIR), so a make by name is refused ("is not made by its constructor")? Its verify form's
    lane is of another class, or its schema's verify_none sentence says what makes it. w313: 13 cases made a Program,
    an ImportedProgram or a GraphIR by name."""
    rec = world.e_records.get(cls) or {}
    v = rec.get("verify") if isinstance(rec.get("verify"), dict) else None
    if v is not None and world.man.made_class(v.get("estimator") or cls) != cls and not any(
            isinstance(mk, dict) and mk.get("estimator") and world.man.made_class(mk["estimator"]) == cls
            for mk in v.get("makes") or []):
        return True  # (neither the lane nor a make by name is of the class: a call of the form makes it)
    words = str(rec.get("verify_none") or "")
    return " is made by " in words or " makes it" in words or words.startswith("Made by ")


def _takes_state(p):
    return _first_kind(p.get("value")) in ("estimator", "estimator_list") or p.get("reading") == "estimator"


def _reason_kind_of(p):
    """The real reason kind of a required value no case form gives: a path is a file; a callback; else other."""
    if p.get("path") or "path" in str(p.get("name", "")).lower():
        return "file"
    if "callable" in str(p.get("value", "")):
        return "callback"
    name = str(p.get("name", "")).lower()
    if _first_kind(p.get("value")) == "tensors":
        return "state"  # (a session's tensor ids: tensors another call of the session made)
    if name in ("address", "host", "port", "peers", "init_method"):
        return "processes"  # (a peer group's network address: another process)
    if name in ("state", "sd", "state_dict", "checkpoint") or (name == "key" and _first_kind(p.get("value")) == "dict"):
        return "state"  # (what another call's state_dict / get_state / forward answered)
    return "other"


def _made_state(world, p, calls, where):
    """A state for required estimator param `p`: the first of its declared kinds (or, with no kinds and no family,
    the listed default estimator) made with its required values only and, when `p` borrows a fitted state, fitted by
    its generic fit; the calls appended to `calls`; the call value {"key", "ref"}. _NoCase "state" when no such state
    can be made by name (a state only another call makes)."""
    kinds = p.get("kinds") or []
    # (w313: the default estimator, a regressor, only for a param that holds a model to fit (estimator, regressor,
    # ...): a block's `state` given Ridge was refused "state must be a spec, got Ridge")
    cls = kinds[0] if kinds else (world.default_estimator if not p.get("family") and p.get("name") in WRAPPER_PARAMS
                                  else None)
    if cls is None and p.get("family"):
        # (a param that names its family only, NN_SCHEDULE, NN_OPTIM, NN_SEQUENTIAL: the family's first class made by
        # name, in the manifest's order)
        cls = next((n for n, x in world.man.estimators.items() if x.get("family") == p["family"]
                    and not x.get("constructs") and not x.get("c_pending")
                    and (world.e_records.get(n) or {}).get("skip") not in ("c_pending", "unrouted")), None)
    if cls is None or world.man.estimator(cls) is None:
        raise _NoCase("state", "%s needs a state made by another call (%s)" % (where, ", ".join(kinds) or
                                                                              p.get("family") or "an estimator"))
    rec = world.e_records.get(cls) or {}
    if rec.get("skip") in ("c_pending", "unrouted") or world.man.estimator(cls).get("constructs") \
            or _made_by_call(world, cls):
        raise _NoCase("state", "%s needs a %s state made by another call" % (where, cls))
    if world.depth >= 3:
        raise _NoCase("state", "%s needs a %s state made of states three deep" % (where, cls))
    world.depth += 1
    try:
        construct, before = _required_construct(world, cls, _e_construct(rec.get("construct")) or [])
    except _NoCase as err:
        raise _NoCase("state", "%s needs a %s state: %s" % (where, cls, err.words))
    finally:
        world.depth -= 1
    name = world.fresh("m")
    calls += before
    calls.append({"make": {"estimator": cls, "construct": construct}, "as": name})
    if p.get("family") and not kinds:
        # (2026-12-15: a value named by its family only is a sub-model to build from (Sequential.gated's gate,
        # residual_block's body, transformer_encoder's layer): built by its own verify form's layer calls, as the
        # verify builds it (calls_first), never fitted; the empty Sequential was refused "body must hold at least one
        # layer", "the layer must hold at least one layer")
        calls += _build_calls(world, cls, name)
    has_fit = any(x.get("op") == "FIT" for x in world.man.estimator(cls).get("methods") or [])
    if p.get("fitted") in ("borrow", "prefit") and has_fit and not (p.get("family") and not kinds):
        # (a class with no fit, a schedule or an optimizer, is borrowed as made; w316: so is a value named by its
        # family only, a sub-model Sequential.gated / residual_block / transformer_encoder take to build from: fitting
        # the empty Sequential was refused, "add at least one layer before fit")
        fitted = _e_fit(world, cls)
        if fitted is None:
            raise _NoCase("state", "%s needs a fitted %s state, which no generic fit gives" % (where, cls))
        # (its fit with the fit's required keywords only: a default-made state, fitted at the fit's defaults)
        calls.append({"method": fitted[2]["name"], "on": name, "arrays": copy.deepcopy(fitted[3]),
                      "values": _required_values(fitted[2], fitted[4])[0]})
    if _first_kind(p.get("value")) == "estimator_list":
        return {"key": p["name"], "refs": [name]}  # (a list of one made state)
    return {"key": p["name"], "ref": name}


#: the calls that end a build of layer calls (`_build_calls`): the model is then configured for a fit (lane w690:
#: Sequential.compile was renamed configure by lane w640; the configure objects' make calls end the build too)
BUILD_END = ("configure",)


def _build_calls(world, cls, name):
    """The layer calls that build a state `name` of class `cls` as its verify form builds it (calls_first): its calls
    on the lane up to the first BUILD_END call, as member case calls on `name`; [] when its form builds nothing."""
    rec = world.e_records.get(cls) or {}
    v = rec.get("verify") if isinstance(rec.get("verify"), dict) else {}
    if not v.get("calls_first") or not isinstance(v.get("calls"), list):
        return []
    raw = []
    for c in v["calls"]:
        if not isinstance(c, dict) or c.get("method") in BUILD_END or "make" in c or "function" in c \
                or c.get("on", -1) not in (-1, "lane"):
            break
        raw.append(c)
    fixture = world.fixtures.get(v.get("fixture", "shared")) or world.fixtures.get("shared") or {}
    return _verify_calls_m(world, raw, [], [], name, world.man.made_class(cls), fixture)[0]


def _required_arrays(m):
    """The block arrays method `m` requires (neither optional nor variadic)."""
    return [a for a in m.get("arrays") or [] if isinstance(a, dict) and not a.get("optional") and not a.get("variadic")]


def _fitted_array_of(state, a):
    """The state's own fit array of block array `a`'s name (its X), when its rank is within `a`'s declared ranks: a
    fitted model's method reads data of the fit's features. The fifth replay: Sequential.check's X synthesized as a
    12-row vector was refused "X has a different feature count from the fitted model"."""
    fitted = next((x for x in state.fit_arrays or [] if isinstance(x, dict) and x.get("key") == a.get("name")), None)
    if fitted is None or "data" not in fitted or (a.get("dtypes") and fitted.get("dtype", "F32") not in a["dtypes"]):
        return None
    rank = len(fitted["shape"]) if isinstance(fitted.get("shape"), list) else (2 if fitted.get("cols") else 1)
    ranks = a.get("rank")
    lo, hi = (ranks[0], ranks[-1]) if isinstance(ranks, list) and ranks else (rank, rank)
    if not (_is_int(lo) and _is_int(hi) and lo <= rank <= hi):
        return None
    return dict(copy.deepcopy(fitted), key=a["name"])


def _method_call(world, state, m, calls, given=None):
    """The call of method `m` on `state` with its required inputs only (the calls it needs first appended to
    `calls`: a state a value needs, the transform an inverse reads): {"method", "on", "values", "arrays"}, or
    _NoCase. `given`: values the schema's verify form calls the method with ({key: value}), taken for a required one
    the listed examples do not give."""
    op = "%s.%s" % (state.cls, m.get("name"))
    params, required, specs = _method_specs(m)
    # (the fifth replay: also where every array it declares is optional, Sequential.load_state_dict's variadic state
    # block: called with none it was refused "the source has no tensor '0.weight'; it holds []")
    if (m.get("arrays_named") or m.get("named") is True or m.get("dict_keywords")) and not _required_arrays(m) \
            and op not in world.examples:
        # (2026-12-15: a method whose arrays the caller names, a dict of them (load_state_dict, set_state: the
        # manifest's "arrays_named", the schema's "named", "dict_keywords"), takes the names its state's own
        # state_dict / state answers; the empty dict was refused "no entry 'weight'", "KeyError: 'weight_ih_l0'",
        # "state slot count changed". Now a ROUND TRIP (the case word every_field): the getter's answer first, every
        # field of it given back by its own name, then the getter again, whose every field must hold the same bits
        # (`_method_candidates` appends that call): the expectation is the round trip's own, never a number of ours)
        return _round_trip_call(world, state, m, calls, op)
    # (a listed example wins over the verify form's own value: the fifth replay's LearningRateTable.call took the verify
    # call's step 11 of a table made with start_step 10, which the default construction does not keep, "step falls
    # outside its retained schedule")
    listed_values = _example_values(world, op)
    examples = dict(given or {}, **listed_values)
    # (lane w720: a listed example of an OPTIONAL param is the call's value all the same, as an optional array's is: a
    # param required under one of two names (torch's dim or NumPy's axis), which the schema marks required under
    # neither. Session.cumprod's listed value was dropped and the call refused "missing the argument dim")
    required = set(required) | {n for n, x in listed_values.items() if n in params and not _is_default(x, params[n])}
    for b in (world.examples.get(op) or {}).get("before") or []:
        # (2026-12-15: a listed call order the schema does not state, "before": the state's methods called first at
        # their defaults, step_device and param_device after params_to_device ("call params_to_device() first"),
        # execution_profile_end after execution_profile_begin; a listed refusal of one on a column is its own)
        bm = _Manifest.method(state.entry, b)
        if bm is None:
            raise _NoCase("other", "%s's listed call first, %s, is no method of %s" % (op, b, state.cls))
        bcall = _method_call(world, state, bm, calls)
        refused = world.refused.get("%s.%s" % (state.cls, b))
        if isinstance(refused, dict):
            bcall["refusal"] = {"contains": refused["contains"], "column": refused["column"]}
        calls.append(bcall)
    # (2026-12-15: a tensor method of a class that is no session, the layers' forward_tensor / backward_tensor and
    # Generator's dropout tensors: its session made first and its tensor made on it, or its forward first
    # (`_tensor_operands`); the old cases passed the integer 2 where a live tensor id was needed and never passed)
    tensor, pair = _tensor_operands(world, state, m, calls, op)
    fixture = state.fixture or world.fixtures.get("shared") or {}
    rows, cols = fixture.get("rows", 6), fixture.get("cols", 3)
    values, arrays = [], []
    inputs = {i.get("name"): i for i in m.get("inputs") or []}
    for name in sorted(required):
        p = params.get(name)
        if tensor is not None and name in tensor:
            values.append(tensor.pop(name))
            continue
        if name in inputs and p is None:
            continue  # (a required input array: below, a listed example's or the fixture's)
        if (m.get("name"), name) in TENSOR_TUPLE_PARAMS and name not in examples:
            raise _NoCase("case word", "%s's required %s is a tuple of several tensor ids, which the member case form "
                                       "has no word for" % (op, name))
        if name in examples and "tensor" in examples[name]:
            # (2026-12-15: a listed example of a session op's tensor operand, {"tensor": a case array}: the tensor is
            # made first on the same session of that array and passed by its handle, as the op's form needs it,
            # conv's (N, C, H, W), a complex (..., 2) fft input; where no verify lane calls the op)
            values.append(_session_tensor(world, state, name, calls, op, p, examples[name]["tensor"]))
        elif name in examples:
            values.append(examples[name])
        elif p is None:
            raise _NoCase("other", "%s's required input %s takes no fixture form" % (op, name))
        elif _takes_state(p):
            values.append(_made_state(world, p, calls, op))
        elif _made_by_method(state, m, name) is not None:
            # (2026-12-15: a session's optimizer id is what Session.optimizer answers, made first at its defaults (the
            # int 2 synthesized before was refused "ops: 2 is not an optimizer of this session"); a step's block the
            # int64 words its block op answers ("the int64 words mamba_block returned"), that op called first)
            values.append(_answer_of(world, state, _made_by_method(state, m, name), name, calls))
        elif (m.get("name"), name) in MADE_BY_METHOD or ("*", name) in MADE_BY_METHOD:
            # (the fifth replay: a value another method answers on ANOTHER state, an optimizer id of the session a
            # captured Program came from (Program.fit / partition / distribute): no call of this state makes it; the
            # synthesized 2 was refused "ops: 2 is not an optimizer of this session")
            maker = (MADE_BY_METHOD.get((m.get("name"), name)) or MADE_BY_METHOD.get(("*", name)))[0]
            raise _NoCase("state", "%s's required %s is what %s answers on the state that made this one (another "
                                   "call's)" % (op, name, maker))
        elif p.get("reading") == "tensor" or p.get("type") == "tensor" or (
                name in INDEX_TENSORS and _first_kind(p.get("value")) == "int"
                and _Manifest.method(state.entry, "ids") is not None):
            # (2026-12-15: a session op's index param declared a plain int (segment_sum's segment_ids, gather's index)
            # is a tensor id all the same: "segment_ids must be an integer tensor made with Session.ids")
            values.append(_session_tensor(world, state, name, calls, op, p))
        else:
            v = _synth_value(p)
            if v is None and _first_kind(p.get("value")) in ("array", "list"):
                v = {"key": name, "kind": "array", "tuple": [float(i % 2) for i in range(rows)], "cols": 0}
            if v is None:
                raise _NoCase(_reason_kind_of(p), "%s's required %s (%s) has no example" % (op, name, p.get("value")))
            values.append(v)
    getters = _setter_getters(state, m)
    calls_forward = [False]  # (a backward's forward is called once)
    holds = any(isinstance(p, dict) and "held_arrays" in (p.get("type"), p.get("reading"))
                for p in (state.entry or {}).get("params") or [])
    for a in m.get("arrays") or []:
        if a["name"] not in examples and _made_by_method(state, m, a["name"]) is not None:
            arrays.append(_answer_of(world, state, _made_by_method(state, m, a["name"]), a["name"], calls))
            continue
        listed_arrays = (examples.get(a["name"]) or {}).get("arrays")
        if isinstance(listed_arrays, list):
            # (2026-12-15: a listed example of a variadic block, {"arrays": [case arrays]}: each under the block's
            # name, in order; Session.mamba_block's weights refused zero arrays, "block weights must hold the block's
            # weight arrays")
            arrays += [dict(copy.deepcopy(x), key=a["name"]) for x in listed_arrays]
            continue
        given_arrays = _recipe_arrays_of(state, a) if holds and not a.get("optional") and (
            a.get("held") or a.get("variadic")) and a["name"] not in examples else None
        if given_arrays is not None:
            # (2026-12-15: a state that holds its arrays (an optimizer's params, bound once by bind_params) reads its
            # registry on every such call: the held params are the recipe's bound ones again and a gradient block the
            # recipe's own gradients (one list of one per parameter for a nested one: replica_grads,
            # microbatch_grads); zero arrays were refused "params does not match the optimizer's registry (1
            # tensors, 6 floats)", "-1 microbatch gradient lists", "the replica gradient lists must each hold one
            # gradient per parameter")
            arrays += given_arrays
            continue
        last = next((c for c in reversed(calls) if a.get("variadic") and a["name"] not in examples
                     and isinstance(c, dict) and c.get("on") == state.name
                     and any(isinstance(x, dict) and x.get("key") == a["name"] for x in c.get("arrays") or [])), None)
        if last is not None:
            # (the fifth replay: a variadic input block the state's earlier call filled (a captured Program's
            # run(arrays)) takes the same arrays, the last such call's: the program's own inputs; with none, profile,
            # run_dynamic and decode were refused "this program takes 1 input arrays, got 0")
            arrays += [copy.deepcopy(x) for x in last.get("arrays") or []
                       if isinstance(x, dict) and x.get("key") == a["name"]]
            continue
        if (a.get("optional") or a.get("variadic")) and isinstance(examples.get(a["name"]), dict) \
                and "dtype" in examples[a["name"]]:
            # (2026-12-15, job 0008: a listed example of an OPTIONAL array is the call's array all the same: Session.take's
            # listed indices [1, 0] were never passed, the take read its absent indices_tensor and refused "handle must
            # be an integer")
            arrays.append(dict(copy.deepcopy(examples[a["name"]]), key=a["name"]))
            continue
        if a.get("optional") or a.get("variadic"):
            continue  # (a variadic block takes zero arrays)
        forward = _Manifest.method(state.entry, "forward") if m.get("name") == "backward" else None
        if forward is not None and a["name"] in GRAD_ARRAYS and a["name"] not in examples and not calls_forward[0]:
            # (w319: a backward's output gradient is shaped as its forward's answer: the forward first, its answer
            # passed back by reference; a synthesized dy was refused "grad_out shape differs from the pool / the
            # convolution output", "graph grad_out shape differs from forward output", 10 cases)
            named = [o.get("name") for o in forward.get("outputs") or [] if o.get("kind") in ("data", None)
                     and o.get("name")]
            fcall = _earlier_call(calls, state, forward.get("name")) if named else None
            if named and fcall is None:
                try:
                    fcall = _method_call(world, state, forward, calls)
                except _NoCase:
                    fcall = None  # (a forward the case cannot state: the gradient is synthesized, as before)
            if fcall is not None:
                f = world.fresh("f")
                fcall["as"] = f
                calls.append(fcall)
                calls_forward[0] = True
                arrays.append({"key": a["name"], "ref": "%s.%s" % (f, named[0])})
                continue
        if a["name"] in getters and a["name"] not in examples:
            # (w319: a setter's array is its getter's answer, read first by reference: a round trip, a valid
            # default call with no invented values; set_exp_avg's value was refused "exp_avg does not match the
            # optimizer registry", set_indices' "pool indices must be contiguous native int32")
            g = world.fresh("g")
            calls.append({"attribute": getters[a["name"]], "on": state.name, "as": g})
            arrays.append({"key": a["name"], "ref": "%s.%s" % (g, getters[a["name"]])})
            continue
        made = examples.get(a["name"]) or (dict(copy.deepcopy(state.sample_x), key=a["name"])
                                           if state.sample_x is not None and a["name"] in ("x", "X") else None) \
            or _stacked_fit_array(state, a) or _fitted_array_of(state, a) or _synth_block_array(a, rows, cols, fixture)
        if made is None:
            raise _NoCase("other", "%s's required array %s is a list or of a dtype no case states" % (op, a["name"]))
        arrays.append(made)
    if m.get("op") in ("FIT", "PARTIAL_FIT") and state.fit_arrays is not None:
        # (the fifth replay: a listed example of a fit input states it, as for any other input: TargetEncoder's
        # fit_transform took the fixture's integral targets 0 .. 11, twelve classes of one row each to scikit-learn,
        # whose default cv=5 stratified split is refused "n_splits=5 cannot be greater than the number of members in
        # each class")
        arrays += [dict(examples[a["key"]], key=a["key"]) if a["key"] in examples and "dtype" in examples[a["key"]]
                   else copy.deepcopy(a) for a in state.fit_arrays if a["key"] in inputs]
        if state.fit is not None and m.get("name") == state.fit.get("name"):
            # (w313: a required fit value the record's fit already gives, the meta-learners' T, once: twice was
            # refused "got multiple values for keyword argument 'T'")
            fitted_keys = {v.get("key") for v in state.fit_values}
            values = list(state.fit_values) + [v for v in values if v.get("key") not in fitted_keys]
        return {"method": m["name"], "on": state.name, "values": values, "arrays": arrays}
    fit_x = {i.get("name"): i for i in (state.fit or {}).get("inputs") or []}.get("X")
    for name, spec in inputs.items():
        if spec.get("optional"):
            # (w313: an optional X or y is the data, not a setting, as a function's x / y role is (DATA_ROLES): a
            # splitter's split(X, y) refused "model selection requires an ordinary sample container" without it; a
            # data input the fixture cannot give is left out)
            if name not in ("X", "y") or (name == "y" and m.get("op") == "INVERSE_TRANSFORM"):
                continue  # (an inverse's optional y is in the transform's space, not the fixture's targets)
            try:
                arrays.append(_method_x(world, state, m, spec, fit_x, fixture, calls) if name == "X" else
                              _method_y(state, spec, fixture, rows))
            except _NoCase:
                pass
            continue
        if name in examples:
            arrays.append(dict(examples[name], key=name))  # (a listed example of the input: its form, given once)
        elif name == "X":
            arrays.append(_method_x(world, state, m, spec, fit_x, fixture, calls))
        elif name == "y" and (m.get("input_names") or {}).get("y") in GRAD_ARRAYS and \
                _Manifest.method(state.entry, "forward") not in (None, m):
            # (2026-12-15: a y the method names its output gradient (the blocks' backward(x, grad_output)) is the
            # forward's answer on the same x, by reference; the fixture's targets were refused "grad_output must be a
            # float32 (B, L, d_model) buffer of x's shape", four blocks at the fourth replay)
            fcall = _method_call(world, state, _Manifest.method(state.entry, "forward"), calls)
            fcall["as"] = world.fresh("f")
            calls.append(fcall)
            arrays.append({"key": "y", "ref": fcall["as"]})
        elif name == "y":
            arrays.append(_method_y(state, spec, fixture, rows))
        else:
            raise _NoCase("other", "%s's required input %s takes no fixture form" % (op, name))
    for p in params.values():
        # (w313: a splitter's groups is data, not a setting: GroupKFold, LeaveOneGroupOut, GroupShuffleSplit refuse a
        # split without it, as scikit-learn does; the verify call's groups when it gives them, else six groups of two)
        # (w316: a splitter's method only: Session.convNd's `groups` is the convolution's group count, which the six
        # groups refused, "groups must be an integer >= 1")
        if m.get("name") in SPLIT_METHODS and p.get("name") in DATA_PARAMS and p.get("name") not in required and \
                p.get("name") not in {v.get("key") for v in values}:
            values.append(examples.get(p["name"]) or {"key": p["name"], "kind": "numbers",
                                                      "tuple": [float(i // 2) for i in range(rows)]})
    answer = {"method": m["name"], "on": state.name, "values": values, "arrays": arrays}
    if tensor is not None:
        answer["values"] += list(tensor.values())  # (its session, and an optional gradient tensor a backward takes)
        answer[TENSOR_PAIR] = pair
    return answer


def _stacked_fit_array(state, a):
    """A block array X or y whose least rank is one above the fit's own (Sequential.train_steps' stacked batches,
    "(steps, batch_size, ...)"): the fit's own array as a stack of one step; None otherwise. 2026-12-15, the fourth
    replay: "Sequential.train_steps: X has rank 2; it takes rank 3 .. 8"."""
    rank = a.get("rank")
    least = rank[0] if isinstance(rank, list) and rank else rank
    fitted = next((x for x in state.fit_arrays or [] if isinstance(x, dict) and x.get("key") == a.get("name")), None)
    if fitted is None or not _is_int(least) or "data" not in fitted:
        return None
    shape = fitted.get("shape") or ([fitted["rows"], fitted["cols"]] if fitted.get("cols") else [fitted.get("rows")])
    if not all(_is_int(e) for e in shape) or least != len(shape) + 1:
        return None
    return {"key": a["name"], "dtype": fitted.get("dtype", "F32"), "shape": [1] + list(shape),
            "data": list(fitted["data"])}


def _recipe_arrays_of(state, a):
    """The recipe's own arrays (`_State.recipe_arrays`) for method array `a`, each keyed by `a`'s name: those of its
    own name; for a nested gradient block (python_nested: replica_grads, microbatch_grads, a list of lists of one
    gradient per parameter) the recipe's "grads", one list. None when the recipe passes none."""
    given = state.recipe_arrays.get(a["name"]) or (state.recipe_arrays.get("grads") if a.get("python_nested") else None)
    if not given:
        return None
    return [dict(copy.deepcopy(x), key=a["name"]) for x in given]


def _round_trip_getter(state, m):
    """The method of `state`'s class whose answer names the arrays method `m` reads by name (a round trip): for
    load_<x> / set_<x>, the first of <x>, get_<x>, <x>_items (Adafactor's per-parameter factors, what its state
    setter reads) and state_dict that the class has (a state_dict-like load reads what state_dict answers; a sequence
    optimizer's state setter its "state.<i>" slots); None when it has none."""
    name = str(m.get("name", ""))
    stem = name[len("load_"):] if name.startswith("load_") else name[len("set_"):] if name.startswith("set_") else None
    if not stem:
        return None
    for g in (stem, "get_" + stem, stem + "_items", "state_dict"):
        getter = _Manifest.method(state.entry, g)
        if getter is not None and getter is not m:
            return getter
    return None


def _round_trip_call(world, state, m, calls, op):
    """The call of named-array method `m` (`_method_call`) as a ROUND TRIP (the case word every_field): its getter
    (`_round_trip_getter`) called first at its defaults, its answer given back field by field under each field's own
    name ({"key": "", "ref": "$r.*"}); the call carries "_round_trip" (the getter's call again and the first answer's
    name), from which `_method_candidates` appends the getter called again, whose every field must hold the same bits
    as the first answer's. A method refused by design at its defaults (default_cases_listed.json "refused": the byte
    language models' load_parameters, "given once, at construction", refused before any array is read) is its call
    alone. _NoCase "case word" for a method with a required value (its dict, not arrays) or no getter."""
    params, required, _ = _method_specs(m)
    inputs = {i.get("name") for i in m.get("inputs") or []}
    if isinstance(world.refused.get(op), str):
        return {"method": m["name"], "on": state.name, "values": [], "arrays": []}
    if [r for r in required if r not in inputs]:
        raise _NoCase("case word", "%s takes a required %s beside its named arrays: a dict value the round trip does "
                                   "not give" % (op, ", ".join(sorted(r for r in required if r not in inputs))))
    getter = _round_trip_getter(state, m)
    if getter is None:
        raise _NoCase("case word", "%s takes its arrays by the names an earlier answer gives, and no method of %s "
                                   "answers them (load_<x> / set_<x>: <x>, get_<x>, <x>_items, state_dict)"
                      % (op, state.cls))
    gcall = _method_call(world, state, getter, calls)
    again = {k: copy.deepcopy(v) for k, v in gcall.items()}
    before = {k: copy.deepcopy(v) for k, v in gcall.items()}
    # (2026-12-15 audit: a set of what the state already holds proves nothing: a setter that ignored its arrays passed
    # the round trip. The state is changed between the first answer and the set (`_round_trip_change`), and the getter
    # called on the changed state must answer something else (differs_from) before the set is made)
    change = _round_trip_change(world, state, m, calls)
    first = world.fresh("r")
    gcall["as"] = first
    calls.append(gcall)
    calls.extend(change)
    before["as"] = world.fresh("r")
    before["expect"] = [{"of": EVERY_FIELD, "differs_from": first + "." + EVERY_FIELD}]
    calls.append(before)
    return {"method": m["name"], "on": state.name, "values": [], "arrays": [{"key": "", "ref": first + ".*"}],
            "_round_trip": (again, first)}


#: the constructor parameters a re-fit draws its initial state from (a round trip's state change, `_round_trip_change`)
SEED_PARAMS = ("random_state", "seed", "random_seed")
#: methods that move a state from where it is without a re-initialization (an optimizer's step, a partial fit)
STATE_STEPS = ("step", "partial_fit")


def _round_trip_change(world, state, m, calls):
    """The calls that change `state` between a round trip's first answer and its set (`_round_trip_call`): the last
    call on the state that moves it (a FIT / PARTIAL_FIT method, or step / partial_fit; never the tested method `m`)
    made again, as it was made; before a fit (op FIT: it starts again from the state's seed) a set_params moving the
    class's seed (SEED_PARAMS) to another value, so the fit lands elsewhere, or, for a class whose seed is the fit's own
    keyword, the fit made with another value of it; a step or a partial fit moves on from where
    the state is and needs none. Without such a call the class's generic fit (`state.fit`, its fixture's arrays) is
    the change. _NoCase "case word" when nothing changes the state: the round trip would set what it holds.
    The getter after the change must answer something else (`_round_trip_call`'s differs_from), so a change that
    lands on the same state fails the case in words, never passes it."""
    moved = None
    for c in reversed(calls):
        if not isinstance(c, dict) or not isinstance(c.get("method"), str) or c.get("on", "$self") != state.name \
                or c["method"] == m.get("name"):
            continue
        cm = _Manifest.method(state.entry, c["method"])
        if cm is not None and (cm.get("op") in ("FIT", "PARTIAL_FIT") or c["method"] in STATE_STEPS):
            moved = {k: copy.deepcopy(v) for k, v in c.items() if k not in ("as", "expect", "refusal")}
            break
    if moved is None and state.fit is not None and state.fit_arrays is not None:
        moved = {"method": state.fit["name"], "on": state.name, "arrays": copy.deepcopy(state.fit_arrays),
                 "values": copy.deepcopy(state.fit_values)}
    if moved is None:
        raise _NoCase("case word", "%s.%s: no call of %s changes its state between the round trip's first answer and "
                                   "the set (no fit, partial fit or step): the set would be of what it already holds"
                      % (state.cls, m.get("name"), state.cls))
    out = []
    cm = _Manifest.method(state.entry, moved["method"])
    if (cm or {}).get("op") == "FIT" and moved["method"] not in STATE_STEPS:
        params = {p.get("name"): p for p in (state.entry or {}).get("params") or [] if isinstance(p, dict)}
        seed = next((p for p in SEED_PARAMS if p in params), None)
        if seed is not None:
            default = params[seed].get("default")
            # (another seed than the default; a construction that gave this one explicitly is caught by the
            # differs_from after the change)
            value = default + 1 if _is_int(default) else 1
            out.append({"set_params": [{"key": seed, "kind": "int", "integer": value}], "on": state.name})
        else:
            # (2026-12-15, job cpc1-0001: a class whose seed is the FIT's own keyword (Sequential.fit(seed=0): "the seed
            # of the initial weights, the shuffles and dropout", nn_sequential.json) has no constructor seed: the fit
            # made again at the same seed starts from the same initial weights and lands on the same state, and the
            # round trip's guard fired, "the state already holds what the round trip sets". The fit is made again
            # with another value of its own seed keyword: a fresh model of the same construction with another seed)
            fparams = {p.get("name"): p for p in (cm or {}).get("params") or [] if isinstance(p, dict)}
            fseed = next((p for p in SEED_PARAMS if p in fparams), None)
            if fseed is not None:
                default = fparams[fseed].get("default")
                given = next((v.get("integer") for v in moved.get("values") or []
                              if isinstance(v, dict) and v.get("key") == fseed and _is_int(v.get("integer"))), None)
                was = given if given is not None else default
                value = was + 1 if _is_int(was) else 1
                moved["values"] = [v for v in moved.get("values") or [] if not (isinstance(v, dict)
                                                                                 and v.get("key") == fseed)]
                moved["values"].append({"key": fseed, "kind": "int", "integer": value})
    out.append(moved)
    return out


def _setter_getters(state, m):
    """{array name: the attribute that answers it} of a setter method `m`: its python_property_setter attribute for
    its one required array, or each python_attribute_setters attribute for the array of the same name, where the
    state's class declares that attribute. Empty for any other method."""
    attrs = {x.get("name") for x in (state.entry or {}).get("attributes") or [] if isinstance(x, dict)}
    required = [a["name"] for a in m.get("arrays") or [] if not a.get("optional") and not a.get("variadic")]
    out = {}
    prop = m.get("python_property_setter")
    if isinstance(prop, str) and prop in attrs and len(required) == 1:
        out[required[0]] = prop
    for name in m.get("python_attribute_setters") or []:
        if name in attrs and name in required:
            out[name] = name
    if str(m.get("name", "")).startswith("set_"):
        # (the fifth replay: a set_ method's array whose fitted attribute is the state's "<name>_" (Conv1d / Conv2d
        # set_weights(weight) and weight_): a round trip of the state's own value, as for a declared setter; the
        # synthesized one-element weight was refused "weight shape differs from the configured convolution shape")
        for name in required:
            if name not in out and name + "_" in attrs:
                out[name] = name + "_"
    return out


#: a backward's arrays that are its forward's answer's gradient (`_method_call`)
GRAD_ARRAYS = ("dy", "grad_out", "grad_output", "dout")
#: the arrays that hold token or class ids (integers first, `_synth_block_array`)
ID_ARRAYS = ("ids", "input_ids", "token_ids", "tokens", "targets_ids", "indices")
#: a method's params that are data, not settings, given like X and y (w313)
DATA_PARAMS = ("groups",)
#: the methods whose `groups` is a splitter's data (DATA_PARAMS)
SPLIT_METHODS = ("split", "get_n_splits", "split_window")
#: the tensor params a session op reads as integers (indices, ids, lengths, graph edges)
INDEX_TENSORS = ("ids", "index", "indices", "lengths", "input_lengths", "target_lengths", "key_lengths", "codes",
                 "rows", "batch", "src", "dst", "rev", "segment_ids")
#: the session ops whose target is class ids (`_session_tensor`)
CLASS_ID_OPS = ("nll_loss", "cross_entropy", "ctc_loss")
#: a method's param or array that another method of the same state answers: {(method, or "*" for any, param or
#: array): (that method, its output, the `from` kind; "array": an array by reference)}; that method is called first at
#: its defaults (`_method_call`)
MADE_BY_METHOD = {("*", "optimizer"): ("optimizer", "optimizer", "int"),
                  ("mamba_step", "block"): ("mamba_block", "block", "integers"),
                  ("attention_step", "block"): ("attention_block", "block", "integers"),
                  # (the rows state of a generation, Session.lm_rows's, which lm_pick and lm_alive read and write:
                  # autograd/ops_block_frontend.mojo session_lm_rows)
                  ("lm_pick", "rows"): ("lm_rows", "rows", "int"),
                  ("lm_alive", "rows"): ("lm_rows", "rows", "int"),
                  # (Sequential.apply_gradients takes one value per parameter in params_ order, what loss_and_grads
                  # answers: "apply_gradients takes a vector of 21 gradient values")
                  ("apply_gradients", "grads"): ("loss_and_grads", "grads", "array"),
                  # (the fifth replay: a custom op's id is what Session.custom_op answers; its forward and backward are
                  # Programs Session.capture makes, so no case states it: "2 is not a custom operation")
                  ("custom", "op"): ("custom_op", "op", "int")}
#: a session op's operand that is a tuple of several tensor ids (core/schema/nn_session.json mesh_block: "the
#: (features, src, dst) id triple"), which the member case form has no word for (a `from` names one answer; the C
#: runner would need a list of several): the op has no case (`_method_call`). The fifth replay's synthesized list of
#: floats was refused "mesh_block: grid2mesh must be a (features, src, dst) triple"
TENSOR_TUPLE_PARAMS = {("mesh_block", "grid2mesh"), ("mesh_block", "mesh"), ("mesh_block", "mesh2grid")}


def _made_by_method(state, m, name):
    """(the method of `state`'s class that answers param or array `name` of method `m`, its output, the `from` kind)
    when MADE_BY_METHOD names one and the class has it, else None."""
    made = MADE_BY_METHOD.get((m.get("name"), name)) or MADE_BY_METHOD.get(("*", name))
    getter = _Manifest.method(state.entry, "get_state") if m.get("name") == "set_state" else None
    optional = any(a.get("name") == name and a.get("optional") for a in m.get("arrays") or [] if isinstance(a, dict))
    if made is None and getter is not None and not optional:
        # (the fifth replay: a set_state whose state is given field by field (SCVI.set_state's params, loss_curve,
        # n_genes, ...) takes each from the state's own get_state answer, a round trip: the synthesized 12 params were
        # refused "params must hold 6170 float32 values for these settings")
        out = next((o for o in getter.get("outputs") or [] if isinstance(o, dict) and o.get("name") == name), None)
        if out is not None:
            ranked = out.get("rank") not in (0, [0, 0]) or out.get("kind") == "array"
            return getter, name, "array" if ranked else ("float" if out.get("dtype") in FINITE_DTYPES else "int")
    if made is None:
        return None
    maker = _Manifest.method(state.entry, made[0])
    return None if maker is None or maker is m else (maker, made[1], made[2])


def _answer_of(world, state, made, key, calls):
    """The value (or, kind "array", the array) `key` read from the answer of the method `made` names (`_made_by_method`:
    (method, output, kind)), that method called first on `state` at its defaults (its call appended to `calls`)."""
    maker, field, kind = made
    mcall = _method_call(world, state, maker, calls)
    mcall["as"] = world.fresh("o")
    calls.append(mcall)
    if kind == "array":
        return {"key": key, "ref": "%s.%s" % (mcall["as"], field)}
    return {"key": key, "from": "%s.%s" % (mcall["as"], field), "kind": kind}


#: the dtypes of a tensor made with Session.ids (`_session_tensor`)
ID_DTYPES = ("I8", "I32", "I64", "U8", "U32")


def _takes_tensor_list(p):
    """Does session op param `p` take a LIST of tensor ids (the manifest's "list": stack's tensors, einsum's operands)?
    Its synthesized `from` value is then of kind "tensors" (MOJOLEARN_VALUE_TENSORS, a list of one id); 2026-12-15:
    an int was refused "object of type 'int' has no len()" where the param takes no scalar as a list."""
    return _first_kind(p.get("value")) == "tensors" or bool(p.get("list"))


def _session_tensor(world, state, name, calls, op, p=None, array=None):
    """A required tensor param of a session op (reading "tensor"): a tensor the case makes first on the same session
    (`Session.tensor` of a 2 x 3 array: floats in (0, 1), or 0 / 1 integers for an index tensor; `array`: a listed
    example's case array instead, made with Session.ids when its dtype is an integer one), passed as its handle
    (`from` its answer; a list of one for a param taking a list, `_takes_tensor_list`). w313: the int 2 synthesized
    before named no live tensor ("handle 2 is not a live tensor of this session", ~200 Session cases). _NoCase
    "state" when the state is no session."""
    if _Manifest.method(state.entry, "tensor") is None:
        raise _NoCase("state", "%s's required %s is a tensor of a session another call makes" % (op, name))
    t = world.fresh("t")
    if array is not None:
        ints = array.get("dtype") in ID_DTYPES
        made = dict(copy.deepcopy(array), key="x")
    else:
        # (2026-12-15: a scatter's src is the data scattered, floats: "scatter: src must be a floating-point tensor",
        # "scatter_add: x and src must be floating-point tensors"; src is an edge index of the graph ops only)
        ints = (name in INDEX_TENSORS and not (name == "src" and "scatter" in op)) or (
            name in ("target", "targets") and any(w in op for w in CLASS_ID_OPS)) or (
            name == "input" and op == "embedding_bag")  # (lane w1088: torch's name for the ids)
        # (w319: an integer tensor is made with Session.ids, as the ops require: "index must be an integer tensor
        # made with Session.ids" (scatter*, segment_*, nn_conv's src, nll_loss's target); Session.tensor of int64 was
        # refused)
        made = {"key": "x", "dtype": "I64" if ints else "F32", "shape": [2, 3],
                "data": [i % 2 for i in range(6)] if ints else _query_column(6)}
    calls.append({"method": "ids" if ints else "tensor", "on": state.name, "values": [], "as": t, "arrays": [made]})
    return {"key": name, "from": "%s.result" % t, "kind": "tensors" if _takes_tensor_list(p or {}) else "int"}


#: the private key on a method call `_method_call` made through `_tensor_operands`: what `_tensor_pair_calls` reads
#: to state the pair check after the case's call; popped before the case is written
TENSOR_PAIR = "_tensor_pair"
#: the suffix of a method that differentiates a tensor method of the same session (`_tensor_forward_of`)
BACKWARD_TENSOR = "backward_tensor"


def _tensor_session_param(state, m):
    """The param of method `m` that names the ops.Session holding its tensor operand (a param of kind Session whose
    "c_added" is a REQUIRED param read as a tensor id: the layers' forward_tensor(x, session=) and
    backward_tensor(grad_out, session=), Generator.dropout_tensor(x, ...)), when `state` is no session itself; else
    None. A method whose tensor operand is optional (LayerNorm.backward_tensor's dy_tensor) is not one: its host form
    is its default call."""
    if state.entry is None or _Manifest.method(state.entry, "tensor") is not None:
        return None
    params = {p.get("name"): p for p in m.get("params") or [] if isinstance(p, dict)}
    for p in params.values():
        held = params.get(p.get("c_added"))
        if "Session" in (p.get("kinds") or []) and isinstance(held, dict) and held.get("reading") == "tensor" \
                and held.get("required"):
            return p
    return None


def _tensor_forward_of(state, m):
    """The tensor method whose answer method `m` differentiates (`<a>backward_tensor` takes the output of
    `<a>forward_tensor`, else of `<a>_tensor`: backward_tensor's forward_tensor, Generator.dropout_backward_tensor's
    dropout_tensor), when `m` is such a backward; else None."""
    name = str(m.get("name") or "")
    if not name.endswith(BACKWARD_TENSOR):
        return None
    prefix = name[:-len(BACKWARD_TENSOR)]
    for cand in (prefix + "forward_tensor", (prefix.rstrip("_") + "_tensor") if prefix.rstrip("_") else None):
        f = _Manifest.method(state.entry, cand) if cand else None
        if f is not None and f is not m and _tensor_session_param(state, f) is not None:
            return f
    return None


def _first_output(m, kinds):
    """The name of method `m`'s first output of one of `kinds`, or None."""
    return next((o.get("name") for o in m.get("outputs") or [] if isinstance(o, dict) and o.get("kind") in kinds
                 and o.get("name")), None)


def _plain_input(world, state, m):
    """The input array of the host form of tensor method `m` (its "python_name", the method Python calls with a host
    array: forward_tensor's forward): the x or X that form's default call takes on `state` (`_method_call`: the
    verify form's own input of the layer, or the fixture's rows), or None when `m` has no host form. _NoCase when the
    host form takes no input this case can state."""
    plain = _Manifest.method(state.entry, m.get("python_name")) if m.get("python_name") else None
    if plain is None or plain is m:
        return None
    scratch = []
    pcall = _method_call(world, state, plain, scratch)
    x = next((a for a in pcall.get("arrays") or [] if isinstance(a, dict) and a.get("key") in ("x", "X")
              and "ref" not in a), None)
    if scratch or x is None:
        raise _NoCase("other", "%s.%s's host form %s takes no input of its own (%s)" % (
            state.cls, m.get("name"), plain.get("name"), "it needs calls first" if scratch else "no x"))
    return copy.deepcopy(x)


def _tensor_operands(world, state, m, calls, op):
    """The tensor operands of a tensor method of a class that is no session (`_tensor_session_param`): ({param: call
    value}, the pair record for `_tensor_pair_calls`), or (None, None) for any other method.

    A forward: an ops.Session made at its defaults (Session()), the input made on it with Session.tensor (the host
    form's own input, `_plain_input`; a 2 x 3 float tensor when there is no host form), its id passed with the session.
    A backward (`_tensor_forward_of`): its forward first (made this way, as `$f`), then the backward on the forward's
    session: its gradient operand (a GRAD_ARRAYS name, or a param that is the tensor form of one, "form_of") the
    forward's output tensor, of the output's shape by construction; a tensor operand the forward took (MoEBlock's x) the
    same id; a required value the forward answers by name (dropout's seed, stream, p, scale) that answer. The old
    cases passed the integer 2 where a live tensor id was needed (refused "not a live tensor")."""
    session_p = _tensor_session_param(state, m)
    if session_p is None:
        return None, None
    params = {p.get("name"): p for p in m.get("params") or [] if isinstance(p, dict)}
    forward = _tensor_forward_of(state, m)
    out = {}
    if forward is None:
        if m.get("name", "").endswith(BACKWARD_TENSOR):
            raise _NoCase("state", "%s's gradient is the output of a forward on the same session, and %s has no "
                                   "tensor forward" % (op, state.cls))
        mark = len(calls)
        x = _plain_input(world, state, m)
        made = _made_state(world, session_p, calls, op)
        holder = _State(made["ref"], "Session", world.man.estimator("Session"))
        out[session_p["name"]] = made
        for name, p in params.items():
            if p.get("reading") == "tensor" and p.get("required"):
                out[name] = _session_tensor(world, holder, name, calls, op, p, x)
        return out, {"mark": mark, "x": x, "session": holder.name, "plain": m.get("python_name"), "forward": None}
    refused = world.refused.get("%s.%s" % (state.cls, forward.get("name")))
    if refused is not None:
        # (2026-12-15 audit: a forward listed refused in capi/tests/default_cases_listed.json, on one column or every
        # one, answers no tensor there, so the backward's gradient, the forward's output, cannot be stated; the case
        # read `from $f.y` of a refused call. MoEBlock.forward_tensor is no such forward: it runs on every column)
        column = refused.get("column") if isinstance(refused, dict) else None
        raise _NoCase("gpu" if column == "cpu" else "state",
                      "%s's gradient is the output of %s on the same session, which is refused by design%s "
                      "(capi/tests/default_cases_listed.json \"refused\")" % (
                          op, forward.get("name"), " on the %s column" % column if column else ""))
    fcall = _method_call(world, state, forward, calls)
    fpair = fcall.pop(TENSOR_PAIR, None)
    y = _first_output(forward, ("tensor",))
    if fpair is None or y is None:
        raise _NoCase("other", "%s's forward %s answers no tensor of its session" % (op, forward.get("name")))
    fcall["as"] = world.fresh("f")
    calls.append(fcall)
    given = {v.get("key"): v for v in fcall.get("values") or [] if isinstance(v, dict)}
    answers = {o.get("name"): o for o in forward.get("outputs") or [] if isinstance(o, dict)}
    out[session_p["name"]] = {"key": session_p["name"], "ref": fpair["session"]}
    for name, p in params.items():
        if name == session_p["name"]:
            continue
        if p.get("reading") == "tensor":
            if name in GRAD_ARRAYS or p.get("form_of") in GRAD_ARRAYS:
                out[name] = {"key": name, "from": "%s.%s" % (fcall["as"], y), "kind": "int"}
            elif p.get("required") and "from" in (given.get(name) or {}):
                out[name] = dict(copy.deepcopy(given[name]), key=name)  # (the forward's own input tensor)
            elif p.get("required"):
                raise _NoCase("other", "%s's required tensor %s is neither the forward's input nor a gradient" % (
                    op, name))
        elif p.get("required") and answers.get(name, {}).get("kind") not in (None, "tensor"):
            out[name] = {"key": name, "from": "%s.%s" % (fcall["as"], name),
                         "kind": "float" if answers[name].get("dtype") in FINITE_DTYPES else "int"}
    return out, dict(fpair, forward=fcall["as"])


def _plain_call(m, on, x, grad):
    """The host form `m`'s call on state `on`: its x / X the pair's input `x`, its gradient (a GRAD_ARRAYS array, or an
    input the method names so) the reference `grad`; None when it takes another required operand (no pair then)."""
    params, required, _ = _method_specs(m)
    arrays, keys = [], set()
    names = m.get("input_names") or {}
    for a in list(m.get("inputs") or []) + list(m.get("arrays") or []):
        if not isinstance(a, dict) or a.get("optional") or a.get("variadic"):
            continue
        name = a.get("name")
        role = names.get(name, name)
        if role in GRAD_ARRAYS or name in GRAD_ARRAYS:
            if grad is None:
                return None
            arrays.append({"key": name, "ref": grad})
        elif name in ("x", "X") or role in ("x", "X"):
            arrays.append(dict(copy.deepcopy(x), key=name))
        else:
            return None
        keys.add(name)
    if any(n not in keys for n in required) or not arrays:
        return None
    return {"method": m["name"], "on": on, "values": [], "arrays": arrays}


def _renamed(value, names):
    """`value` (a copied call) with every text that names a state or an answer of `names` ("$k" or "$k.field")
    renamed to its new name."""
    if isinstance(value, dict):
        return {k: _renamed(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [_renamed(v, names) for v in value]
    if isinstance(value, str) and value.startswith("$"):
        head, dot, rest = value.partition(".")
        if head in names:
            return names[head] + dot + rest
    return value


#: the call forms a twin replays (`_twin_calls`): the make and the calls that change the state
TWIN_FORMS = ("make", "method", "set_params")
#: the call forms that only read a state: a twin does not replay them
READ_FORMS = ("attribute", "result", "get_params", "get_param", "present", "digest")


#: the name of the case's own state, made by the case's "estimator" and "construct" (`_member_case`), not by a make
CASE_STATE = "$self"


def _on_state(c, name):
    """Is call `c` a call on state `name`? A call without "on" is on the case's own state (CASE_STATE), unless it is a
    make or a function call, which is on none."""
    on = c.get("on")
    if on is None and name == CASE_STATE and "make" not in c and "function" not in c:
        return True
    return on == name


#: the seed a state and its twin are both made with (`_seed_stated`)
TWIN_SEED = 0


def _seed_stated(entry, construct):
    """`construct` (a make's construct values, a new list) with the class's seed (a SEED_PARAMS param whose default is
    None) stated as TWIN_SEED; a seed the construction states stays, and a class without such a param keeps its
    construction. (lane w721, run r23: two layers made with random_state None are two draws of the process's default
    sequence by design (core/seed_none.mojo SEED_NONE_MODEL, core/default_stream.mojo; the verify test
    default.layers.cnn judges that they differ), so a twin of an unseeded Conv1d, Conv2d, BasicBlock, Dropout2d or
    MoEBlock held other weights or masks than the state: ten cases "array differs".)"""
    out = list(construct or [])
    name = next((p.get("name") for p in (entry or {}).get("params") or [] if isinstance(p, dict)
                 and p.get("name") in SEED_PARAMS and p.get("default") is None), None)
    if name is None or any(c.get("param") == name and c.get("kind") != "None" for c in out if isinstance(c, dict)):
        return out
    return [c for c in out if not (isinstance(c, dict) and c.get("param") == name)] + [
        {"param": name, "kind": "int", "value": TWIN_SEED}]


def _twin_calls(world, state, before, base=None):
    """A second state of `state`'s class made by the same calls (`before`: the case's calls before its tensor operands
    were made): the make of `state` and every later call on it, copied in order, each answer renamed. (twin name,
    calls), or (None, []) when `state` is not made by a make among them (nor is the case's own state, `base` its
    {"estimator", "construct"}) or a call on it is of another form, refused or takes states. Its history is `state`'s
    own: the same construction, weights and call count, so a forward that draws from a counter-based stream
    (Dropout2d's mask of (random_state, calls)) draws the same on both. A class with a seed that defaults to None is
    made with TWIN_SEED on BOTH, the case's own make included (`_seed_stated`)."""
    names = {state.name: world.fresh("w")}
    out = []
    if state.name == CASE_STATE:
        # (2026-12-15 audit: the case's own state, made by the case's estimator and construct (the estimator-record
        # source, `_e_state`): its twin is a make of the same class and construction; before, no make named "$self"
        # was found and the pair check was dropped without a word)
        if not isinstance(base, dict) or not isinstance(base.get("estimator"), str):
            return None, []
        base["construct"] = _seed_stated(state.entry, base.get("construct"))
        out.append({"make": {"estimator": base["estimator"], "construct": copy.deepcopy(base.get("construct") or [])},
                    "as": names[state.name]})
        made, start = None, 0
    else:
        made = next((k for k, c in enumerate(before) if isinstance(c, dict) and isinstance(c.get("make"), dict)
                     and c.get("as") == state.name), None)
        if made is None:
            return None, []
        before[made]["make"]["construct"] = _seed_stated(state.entry, before[made]["make"].get("construct"))
        start = made
    for k in range(start, len(before)):
        c = before[k]
        if not isinstance(c, dict) or not (k == made or _on_state(c, state.name)) or any(f in c for f in READ_FORMS):
            continue  # (another state's call, or a read of this one, which changes nothing)
        if "refusal" in c or "states" in c or not any(f in c for f in TWIN_FORMS):
            return None, []
        t = _renamed({k2: copy.deepcopy(v) for k2, v in c.items() if k2 not in ("expect", "note", "as")}, names)
        if k == made:
            t["as"] = names[state.name]
            out.append(t)
            continue
        t["on"] = names[state.name]  # (a call on the case's own state may state no "on")
        if c.get("as"):
            names[c["as"]] = world.fresh("w")
            t["as"] = names[c["as"]]
        out.append(t)
    return names[state.name], out


def _tensor_pair_calls(world, state, m, call, calls, pair, base=None):
    """The pair check after tensor method `m`'s call (`call`, its answer `call["as"]`): where the product offers the
    host form too (its "python_name": forward_tensor's forward, backward_tensor's backward), a twin of the state
    (`_twin_calls`; `base` the case's {"estimator", "construct"} when the state is the case's own) runs the host form
    on the same input (a backward: the host forward, then the host backward of the forward's own answer), and the
    tensor the call answered, read back with Session.numpy, holds the same values, element for element, as the host
    form's answer: the same kernel on the same column, an answer check independent of stored numbers. [] when there is
    no host form or no twin can be made (the case keeps its schema expectations)."""
    plain_fwd = _Manifest.method(state.entry, pair.get("plain")) if pair.get("plain") else None
    plain_bwd = None
    if pair.get("forward") is not None:
        plain_bwd = _Manifest.method(state.entry, m.get("python_name")) if m.get("python_name") else None
        if plain_bwd is None or plain_bwd is m:
            return []
    held = _first_output(m, ("tensor",))
    if plain_fwd is None or pair.get("x") is None or held is None or not call.get("as"):
        return []
    twin, out = _twin_calls(world, state, calls[:pair["mark"]], base)
    if twin is None:
        return []
    pcall = _plain_call(plain_fwd, twin, pair["x"], None)
    if pcall is None:
        return []
    pcall["as"] = world.fresh("p")
    out.append(pcall)
    named = _first_output(plain_fwd, ("data", None))
    answer = pcall["as"] + ("." + named if named else "")
    if plain_bwd is not None:
        qcall = _plain_call(plain_bwd, twin, pair["x"], answer)
        if qcall is None:
            return []
        qcall["as"] = world.fresh("q")
        out.append(qcall)
        named = _first_output(plain_bwd, ("data", None))
        answer = qcall["as"] + ("." + named if named else "")
    out.append({"method": "numpy", "on": pair["session"], "as": world.fresh("n"), "arrays": [],
                "values": [{"key": "h", "from": "%s.%s" % (call["as"], held), "kind": "int"}],
                "expect": [{"of": "array", "same_as": answer}]})
    return out


def _method_y(state, spec, fixture, rows):
    """A method's y from the fixture: its class codes for a classifier's y (class_codes / labels) and for a state with
    no fit (a splitter: codes split every way a target does, and stratify), else its targets."""
    fitted_y = next((a for a in state.fit_arrays or [] if isinstance(a, dict) and a.get("key") == "y"), None)
    if fitted_y is not None and (fitted_y.get("cols") or len(fitted_y.get("shape") or []) == 2):
        # (2026-12-15: a state fitted on a y of several outputs, MultiOutputClassifier's: the method's y is the fit's
        # own; the fixture's one column was refused "fitted on 2 outputs, score takes y of 1 columns")
        return dict(copy.deepcopy(fitted_y), key="y")
    codes = spec.get("class_codes") or spec.get("labels") or state.fit is None
    data = [float(v) for v in fixture["y_codes"]] if codes else list(fixture["y"])
    return {"key": "y", "dtype": "F32", "rows": rows, "cols": 0, "data": data}


def _method_x(world, state, m, spec, fit_x, fixture, calls):
    """A method's X: the fixture's when it has the fit's rank and feature axes (or the state has no fit); a query
    column ("[n,1]": times, probabilities) when the fit took no X; the construction's series when the fit took its
    data from the construction; an inverse's X the state's transform of the fixture; a layer's or a block's X its
    recipe's own input of rank 3 or more (`_State.sample_x`, w316)."""
    forward = _Manifest.method(state.entry, "forward")
    if (m.get("input_names") or {}).get("X") in GRAD_ARRAYS and forward is not None and forward is not m \
            and not any(c.get("method") == "forward" and c.get("on") == state.name for c in calls):
        # (2026-12-15: an X the method names its output gradient (LayerNorm.backward's dy) is its forward's answer:
        # the forward first, its answer by reference, as a backward's dy array is (w319); "LayerNorm.backward: call
        # forward first" at the third replay)
        fcall = _method_call(world, state, forward, calls)
        fcall["as"] = world.fresh("f")
        calls.append(fcall)
        return {"key": "X", "ref": fcall["as"]}
    if state.sample_x is not None and m.get("op") != "INVERSE_TRANSFORM":
        return dict(copy.deepcopy(state.sample_x), key="X")
    if (m.get("input_names") or {}).get("X") in ID_ARRAYS:
        # (w319: an X the method names ids (the byte models' train_step / logits / next_bytes, "[b,l]"): int32 ids,
        # small byte values, rows x cols of the fixture; floats were refused "ids must be an integer array")
        sizes = _construct_sizes(calls)
        if all(_is_int(sizes.get(k)) and sizes[k] > 0 for k in ("batch", "length", "vocab_size")):
            # (2026-12-15: the model's own sizes, its configuration's batch, length and vocab_size (the recipe's
            # LanguageModelConfig): a step's ids are (batch, length + 1), its inputs and their next-token targets,
            # a stack of one step for train_steps; the other methods' (batch, length); every id inside [0, vocab).
            # The fourth replay read "Byte-LM ids requires finite shape (1, 5)", "train_steps ids requires shape
            # (n_steps, 1, 5)", "token id outside [0, vocab)")
            b, length, vocab = sizes["batch"], sizes["length"], sizes["vocab_size"]
            width = length + 1 if m.get("name") in TARGET_IDS_METHODS else length
            shape = [1, b, width] if len(_shape_symbols(spec.get("shape")) or []) == 3 else [b, width]
            count = 1
            for e in shape:
                count *= e
            return {"key": "X", "dtype": "I32", "shape": shape, "data": [(i * 3) % vocab for i in range(count)]}
        rows, cols = fixture["rows"], fixture["cols"]
        return {"key": "X", "dtype": "I32", "rows": rows, "cols": cols, "data": [(i * 7) % 11 for i in range(rows * cols)]}
    mine, fits = _shape_symbols(spec.get("shape")), _shape_symbols((fit_x or {}).get("shape"))
    if mine is not None and len(mine) == 3 and str(state.fixture_name).startswith("sequence") and \
            spec.get("dtype", "F32") in ("F32", "F64", "given"):
        # (w319: a sequence fixture is ONE sequence of `rows` steps of `cols` features, (1, L, d_model), as the core
        # verify reads it for a block; the generic rows x cols x 1 was refused "x must be (B, L, d_model) ... got shape
        # (12, 8, 1)", the Mamba and Transformer blocks and their decode sessions, 17 cases)
        # (2026-12-15: B the rows of the decode state the recipe allocates (allocate_state's batch_size, the sequence
        # tiled), else 1; a step takes one token per row, (B, 1, d_model): the fourth replay read "the session holds 2
        # rows, x has B = 1", "a decode step takes exactly one token per row, got L = 12")
        batch = state.batch or 1
        if m.get("name") == "step":
            return {"key": "X", "dtype": "F32", "shape": [batch, 1, fixture["cols"]],
                    "data": list(fixture["x"])[:fixture["cols"]] * batch}
        return {"key": "X", "dtype": "F32", "shape": [batch, fixture["rows"], fixture["cols"]],
                "data": list(fixture["x"]) * batch}
    if fit_x is None and mine is not None and len(mine) == 2 and mine[1] == "1":
        return {"key": "X", "dtype": "F32", "rows": fixture["rows"], "cols": 1, "data": _query_column(fixture["rows"])}
    if fit_x is None and state.construct_arrays and mine is not None and len(mine) == 2:
        c = state.construct_arrays[0]
        flat = [x for row in c["value"] for x in row]
        return {"key": "X", "dtype": "F32", "rows": len(c["value"]), "cols": c["cols"], "data": flat}
    square = _square_attribute(state, mine, fits)
    if square is not None:
        # (2026-12-15: a features x features input, "[d,d]" where the fit's X is "[n,d]": the covariance estimators'
        # error_norm(comp_cov), scikit-learn's (n_features, n_features) matrix. The state's own fitted matrix of that
        # shape (covariance_), read first and passed by reference: a valid operand, no invented one; the fixture's
        # 12 x 3 rows were refused "operands could not be broadcast together with shapes (12,3) (3,3)")
        g = world.fresh("g")
        calls.append({"attribute": square, "on": state.name, "as": g})
        return {"key": "X", "ref": "%s.%s" % (g, square)}
    same = fit_x is None or mine == fits or (mine is not None and fits is not None and len(mine) == len(fits)
                                             and mine[1:] == fits[1:])
    fitted_x = next((copy.deepcopy(a) for a in state.fit_arrays or [] if a.get("key") == "X"), None)
    x = fitted_x if fitted_x is not None and fit_x is not None and len(mine or fits or []) == len(fits or []) \
        else _fixture_x(spec, fixture)  # (the fit's own X when the method's has its form: its epochs layout too)
    transform = _Manifest.method(state.entry, "transform")
    # (2026-12-15: an inverse always takes the transform's answer, also when its declared X has the fit's form: the
    # fixture's rows are no transform's output, refused "rows [6..11] hold codes that name no category" (OrdinalEncoder),
    # "Y has 3 columns, expected 1" (LabelBinarizer), "X must be 2D with X[1]=4" (CSP, SPoC))
    inverts = m.get("op") == "INVERSE_TRANSFORM" and transform is not None and fit_x is not None
    fitted_y = next((copy.deepcopy(a) for a in state.fit_arrays or [] if a.get("key") == "y"), None)
    if m.get("op") == "INVERSE_TRANSFORM" and transform is not None and fit_x is None and fitted_y is not None \
            and any(i.get("name") == "y" for i in transform.get("inputs") or []) \
            and "%s.transform" % state.cls not in world.refused:
        # (the fifth replay: a state fitted on y alone whose transform takes y (LabelBinarizer: fit(y), transform(y),
        # inverse_transform(Y)): the inverse takes the transform of the fit's own y; the fixture's rows were refused
        # "Y has 3 columns, expected 1")
        name = world.fresh("t")
        calls.append({"method": "transform", "on": state.name, "arrays": [fitted_y], "as": name})
        return {"key": "X", "ref": name}
    if same and x is not None and not inverts:
        return x
    if m.get("op") == "INVERSE_TRANSFORM" and "%s.transform" % state.cls in world.refused:
        if "%s.%s" % (state.cls, m.get("name")) in world.refused and x is not None:
            # (2026-12-15: the inverse itself refused by design at the defaults too (a Pipeline over a classifier has
            # no inverse_transform, scikit-learn's available_if): the fit's own rows, its listed refusal expected)
            return x
        # (w316: the transform an inverse reads is refused by design at the defaults, Pipeline's over a classifier:
        # no answer exists to invert)
        raise _NoCase("state", "%s.%s inverts %s.transform's answer, which its defaults refuse by design (%s)" % (
            state.cls, m.get("name"), state.cls, world.refused["%s.transform" % state.cls]))
    if m.get("op") == "INVERSE_TRANSFORM" and transform is not None and fit_x is not None:
        source = fitted_x if fitted_x is not None else _fixture_x(fit_x, fixture)
        if source is not None:
            # (an inverse takes what the transform answers: the fitted state's transform of the fixture)
            name = world.fresh("t")
            calls.append({"method": "transform", "on": state.name, "arrays": [source], "as": name})
            return {"key": "X", "ref": name}
    raise _NoCase("other", "%s.%s's X (%s) takes no fixture form" % (state.cls, m.get("name"), spec.get("shape")))


#: the byte models' methods whose ids carry their next-token targets, (batch, length + 1) (`_method_x`)
TARGET_IDS_METHODS = ("train_step", "train_steps", "evaluate", "loss_bits")


def _construct_sizes(calls):
    """{param: int value} of the int construct values of the case's make calls so far (a model's configuration)."""
    out = {}
    for c in calls or []:
        mk = c.get("make") if isinstance(c, dict) else None
        for v in (mk or {}).get("construct") or []:
            if isinstance(v, dict) and v.get("kind") == "int" and _is_int(v.get("value")):
                out.setdefault(v.get("param"), v["value"])
    return out


def _square_attribute(state, mine, fits):
    """The attribute of `state`'s class declared "[d,d]" (its first in the schema's order) when a method's X `mine` is
    that square of the fit's feature axis (`fits` [n, d]), else None."""
    if not (mine and fits and len(mine) == 2 and mine[0] == mine[1] == fits[-1] and len(fits) == 2
            and fits[0] != fits[-1]):
        return None
    want = "[%s,%s]" % (mine[0], mine[0])
    return next((x.get("name") for x in (state.entry or {}).get("attributes") or []
                 if isinstance(x, dict) and str(x.get("shape", "")).replace(" ", "") == want), None)


def _e_state(world, e, recipe=False):
    """The state of estimator `e` from its E record, fitted by its generic fit on its conformance fixture (the calls
    that fit it, its X-less stage first): made with its required values only and fitted with the fit's required
    keywords only (the default construction), or, `recipe`, with the record's conformance construction and fit
    keywords as they are. (case base {estimator, construct}, calls, state, the recipe's settings the case keeps), or
    _NoCase (a whole skip: the verify form is tried instead)."""
    rec = world.e_records.get(e["name"])
    if rec is None or rec.get("skip") in WHOLE_SKIPS:
        raise _NoCase("other", "no generic case")
    construct = _e_construct(rec.get("construct"))
    fitted = _e_fit(world, e["name"])
    if construct is None or fitted is None:
        raise _NoCase("other", "%s's generic fit takes a form no member case states" % e["name"])
    fixture_name, fixture, fit, arrays, values, codes = fitted
    kept = _non_default(world, e["name"], construct) + _required_values(fit, values)[1]
    if not recipe:
        construct, before, _ = _default_construct(world, e["name"], construct)
        if before:
            raise _NoCase("other", "%s's required values are estimators made first" % e["name"])
        values = _required_values(fit, values)[0]
        kept = []
    calls = [{"method": rec["before_fit_method"]}] if rec.get("before_fit_method") else []
    calls.append({"method": fit["name"], "arrays": copy.deepcopy(arrays), "values": copy.deepcopy(values)})
    state = _State("$self", world.man.made_class(e["name"]), e, fixture, fixture_name, fit, arrays, values, codes,
                   construct)
    return {"estimator": e["name"], "construct": construct}, calls, state, kept


#: the grid params of a search or a grid specification (core/member_param_tree.mojo `tree_grid_entries`)
GRID_PARAMS = ("param_grid", "param_distributions")


def _tree_leaf(value):
    """A tree node of one plain value (MOJOLEARN_VALUE_TREE's leaves), or None."""
    if value is None:
        return {"kind": "None"}
    if isinstance(value, bool):
        return {"kind": "bool", "integer": 1 if value else 0}
    if _is_int(value):
        return {"kind": "int", "integer": value}
    if _is_num(value):
        return {"kind": "float", "number": value}
    if isinstance(value, str):
        return {"kind": "str", "text": value}
    return None


def _grid_tree(grid):
    """A verify form's grid ([{dict, key, values: [construct values]}]) as one TREE value's nodes: a dict of candidate
    lists, or a list of such dicts (several dict indexes), as the core reads a param_grid (`tree_grid_entries`)."""
    groups = {}
    for g in grid or []:
        groups.setdefault(g.get("dict", 0), []).append(g)
    dicts = []
    for k in sorted(groups):
        nodes = [{"kind": "dict", "count": len(groups[k])}]
        for g in groups[k]:
            leaves = [_tree_leaf(c.get("value")) for c in g.get("values") or []]
            if not leaves or any(x is None for x in leaves):
                raise _NoCase("other", "a grid candidate is no plain value")
            nodes += [{"kind": "str", "text": g["key"]}, {"kind": "list", "count": len(leaves)}] + leaves
        dicts.append(nodes)
    if len(dicts) == 1:
        return dicts[0]
    return [{"kind": "list", "count": len(dicts)}] + [n for d in dicts for n in d]


def _grid_construct(world, lane, grid):
    """The construct value giving a lane's grid to its grid param, or []."""
    if not grid:
        return []
    entry = world.man.estimator(lane) or {}
    names = {p.get("name") for p in entry.get("params") or []}
    param = next((p for p in GRID_PARAMS if p in names), None)
    if param is None:
        raise _NoCase("other", "%s takes a grid by no param this generator knows" % lane)
    return [{"param": param, "kind": "tree", "nodes": _grid_tree(grid)}]


_EXTENT_TOKEN = re.compile(r"\s*(\d+|[A-Za-z_][A-Za-z0-9_]*|//|[-+*()])")


def _extent(text, words):
    """An array extent the schema states as an expression of the fill's words ("2*d_inner", "dt_rank+32"): + - * //
    and parentheses over integers and words. _NoCase for a word the fill does not give."""
    toks, pos, s = [], 0, str(text)
    while pos < len(s):
        found = _EXTENT_TOKEN.match(s, pos)
        if found is None:
            raise _NoCase("other", "extent %r is no expression of the fill's words" % s)
        toks.append(found.group(1))
        pos = found.end()
    at = [0]

    def atom():
        t = toks[at[0]]
        at[0] += 1
        if t == "(":
            v = expr()
            at[0] += 1
            return v
        if t.isdigit():
            return int(t)
        if t not in words:
            raise _NoCase("other", "extent %r names %s, which the fill does not give" % (s, t))
        return int(words[t])

    def term():
        v = atom()
        while at[0] < len(toks) and toks[at[0]] in ("*", "//"):
            op = toks[at[0]]
            at[0] += 1
            w = atom()
            v = v * w if op == "*" else v // w
        return v

    def expr():
        v = term()
        while at[0] < len(toks) and toks[at[0]] in ("+", "-"):
            op = toks[at[0]]
            at[0] += 1
            w = term()
            v = v + w if op == "+" else v - w
        return v

    try:
        return expr()
    except IndexError:
        raise _NoCase("other", "extent %r is no whole expression" % s)


def _fill_call(world, lane, fill, state_name):
    """A verify form's fill ({method, fill: nn3_ramp, words}) as the call of that method with every declared array
    filled (core/verify_run.mojo `_fill`: each array of the method's block at its schema extents over the words, an
    optional one only when the words name it): the member case's lcg fill over the same extents (the values differ
    from the ramp's: any finite weights are a valid state for a default-settings call)."""
    m = _Manifest.method(world.man.estimator(lane), fill.get("method"))
    if m is None:
        raise _NoCase("other", "%s has no fill method %s" % (lane, fill.get("method")))
    words = fill.get("words") or {}
    arrays = []
    for a in m.get("arrays") or []:
        if a.get("optional") and not words.get(a.get("name")):
            continue
        extents = [_extent(x, words) for x in a.get("extents") or []]
        if not extents:
            raise _NoCase("other", "%s.%s's array %s states no extents" % (lane, m["name"], a.get("name")))
        dtype = next((d for d in ("F32", "F64") if d in (a.get("dtypes") or [])), None)
        if dtype is None:
            raise _NoCase("other", "%s.%s's array %s is no float array" % (lane, m["name"], a.get("name")))
        arrays.append({"key": a["name"], "dtype": dtype, "shape": extents,
                       "fill": {"rule": "lcg", "seed": 7, "lo": -0.1, "hi": 0.1}})
    return {"method": m["name"], "on": state_name, "arrays": arrays, "values": []}


#: a multi-call's keys a member case states (the rest: a load, a saved file, a JSON remap, an in-out array read back by
#: a later call; an "inout" call with no "as" is stated, `_verify_calls_m`)
VERIFY_CALL_STATED = {"on", "method", "values", "arrays", "as", "digest", "note", "make", "keywords", "fit", "function",
                      "tamper"}


def _verify_array(a, fixture, outputs):
    """One array of a verify call in the member case form: by "key" or "name" (the resolved recipes name it so),
    given as data ("data" or "values"), by a fill word ("ramp": a linear ramp in [0, 1]), from the fixture ("from": x
    / y / codes), or an earlier answer's field ("ref", "field"). _NoCase in words for any other form."""
    if not isinstance(a, dict):
        raise _NoCase("other", "a verify call's array is no object")
    key = a.get("key") or a.get("name")
    if not isinstance(key, str) or not key:
        raise _NoCase("other", "a verify call's array has no key or name")
    rows, cols = fixture.get("rows", 6), fixture.get("cols", 3)
    if "from" in a:
        kind = a.get("from")
        shape = a.get("shape")
        count = 1
        for e in shape if isinstance(shape, list) else []:
            count = count * e if _is_int(e) else -1
        # (the fixture column laid out as the verify call states it, (steps, batch, features) or (B, L, d_model), and
        # repeated along the leading axis when the shape holds k times its values, as the verify's own table reads it
        # (tools/ops/gen_verify_table.py `fixture_array`: Sequential.train_steps' [3, 12, 3] is the 12 x 3 rows three
        # times); the fifth replay read "X has rank 2; it takes rank 3 .. 8" where only a count equal to the column's
        # kept the shape)
        if kind == "x" and isinstance(shape, list) and count > 0 and count % (rows * cols) == 0:
            return {"key": key, "dtype": "F32", "shape": list(shape),
                    "data": list(fixture["x"]) * (count // (rows * cols))}
        if kind == "x":
            return {"key": key, "dtype": "F32", "rows": rows, "cols": cols, "data": list(fixture["x"])}
        if kind == "y" and isinstance(shape, list) and count > 0 and count % rows == 0:
            return {"key": key, "dtype": "F32", "shape": list(shape), "data": list(fixture["y"]) * (count // rows)}
        if kind == "y":
            return {"key": key, "dtype": "F32", "rows": rows, "cols": 0, "data": list(fixture["y"])}
        if kind == "codes":
            return {"key": key, "dtype": "I32", "rows": rows, "cols": 0, "data": [int(v) for v in fixture["y_codes"]]}
        raise _NoCase("other", "a verify call's array %s comes from %r, no fixture part" % (key, kind))
    if "ref" in a:
        made = outputs.get(a.get("ref"))
        if a.get("field") == "*" or key.endswith("."):
            # (every field of an earlier answer under a key prefix, lowbit.unpack's "weights." of "$p.*": the member
            # case form has no word for it)
            raise _NoCase("case word", "a verify call's array %s passes every field of %s, which the member case "
                                       "form has no word for" % (key, a.get("ref")))
        if made is None or not isinstance(a.get("field"), str):
            raise _NoCase("other", "a verify call's array %s reads %s, no earlier answer's field" % (key, a.get("ref")))
        return {"key": key, "ref": "%s.%s" % (made[0], a["field"])}
    dtype = a.get("dtype", "F32")
    if dtype not in DTYPES:
        raise _NoCase("other", "a verify call's array %s is of dtype %r" % (key, dtype))
    shape = a.get("shape")
    if a.get("fill") == "ramp" and isinstance(shape, list):
        return {"key": key, "dtype": dtype, "shape": list(shape), "fill": {"rule": "linspace", "start": 0.0,
                                                                          "stop": 1.0}}
    data = a.get("data", a.get("values"))
    if not isinstance(data, list):
        raise _NoCase("other", "a verify call's array %s gives no data a member case states" % key)
    if isinstance(shape, list):
        return {"key": key, "dtype": dtype, "shape": list(shape), "data": list(data)}
    return _member_array(dict(a, key=key, data=data))


#: the keyword that carries scikit-learn's partial_fit(classes=) in the C form (core/member_partial_classes.mojo
#: MEMBER_PARTIAL_CLASSES_KEY)
PARTIAL_CLASSES = "classes"


def _verify_calls_m(world, calls, names, classes, lane_name, lane_cls, fixture):
    """A verify form's multi-call form (nn1 W9; the E record's resolved form) as member case calls: method calls on
    the lane's state, a make or a state an earlier call answered; make calls; function calls. A value naming an
    earlier answer is its "from" (a tensor id: kind "tensors" for a param taking tensors, else "int"); a call whose
    answer is a state (Session.capture's program) takes it (version 2 `states`). Every "$name" renamed fresh.
    (calls, {state name: class}); _NoCase in words for a form no member case states (a load from a file, a saved
    model's path, a JSON remap)."""
    states = {"lane": lane_name}
    kinds = {lane_name: lane_cls}
    for k, n in enumerate(names):
        kinds[n] = classes[k] if k < len(classes) else None
    outputs, out = {}, []

    def state_of(ref):
        if ref == -1 or ref == "lane":
            return lane_name
        if _is_int(ref) and 0 <= ref < len(names):
            return names[ref]
        if isinstance(ref, str) and ref.startswith("make:") and ref[5:].isdigit() and int(ref[5:]) < len(names):
            return names[int(ref[5:])]
        if ref in states:
            return states[ref]
        raise _NoCase("other", "a verify call reads %r, no state of the case" % (ref,))

    for c in calls or []:
        if not isinstance(c, dict):
            raise _NoCase("other", "a verify call is no object")
        # (2026-12-15, job cpc1-0001: "inout" is the verify's own mark that it digests the call's INOUT arrays as the
        # call left them (core/verify_run.mojo keep_inout); the call itself, its arrays passed as given, is the same,
        # so a member case states it when no later call reads those arrays back (no "as"). Refused, the plain
        # identity.optim-step-accumulated.SGD lane was passed over and SGD.step_accumulated's case was taken from the
        # grouped lane whose own outcome is the refusal)
        extra = sorted(set(c) - VERIFY_CALL_STATED - (set() if c.get("as") else {"inout"}))
        if extra:
            kind = "file" if "load" in c or "saved" in json.dumps(c) else "other"
            raise _NoCase(kind, "a verify call of a form no member case states (%s)" % ", ".join(extra))
        on = None if ("make" in c or "function" in c) else state_of(c.get("on", -1))
        target = None
        if "function" in c:
            target = world.man.function(c["function"])
        elif "method" in c:
            target = _Manifest.method(world.man.estimator(kinds.get(on)), c["method"]) if kinds.get(on) else None
        params = {p.get("name"): p for p in (target or {}).get("params") or [] if isinstance(p, dict)}
        values = []
        keywords = c.get("keywords") or {}
        if not isinstance(keywords, dict):
            raise _NoCase("other", "a verify call's keywords are no mapping")
        given = _construct_list(keywords)
        if given is None:
            raise _NoCase("other", "a verify call's keyword is of no plain kind")
        for item in given:
            values.append(_construct_as_value(item))
        for v in c.get("values") or []:
            if not isinstance(v, dict) or not isinstance(v.get("key"), str):
                raise _NoCase("other", "a verify call's value has no key")
            if set(v) & {"saved", "json_dict"}:
                raise _NoCase("file", "a verify call's value is a saved model file or an earlier answer's JSON")
            if "text_of" in v:
                raise _NoCase("file", "a verify call's value is the text an earlier call answered")
            if "ref" in v and v["ref"] in outputs:
                # (a single tensor id as the verify itself passes it, an INT the C library takes as a list of one for a
                # list param, repeated keys joined into one list: core/verify_run.mojo `_append_product`)
                taking = _takes_tensor_list(params.get(v["key"]) or {})
                values.append({"key": v["key"], "from": "%s.%s" % outputs[v["ref"]],
                               "kind": "tensors" if taking else "int"})
            elif "ref" in v:
                values.append({"key": v["key"], "ref": state_of(v["ref"])})
            elif "refs" in v:
                values.append({"key": v["key"], "refs": [state_of(r) for r in v.get("refs") or []]})
            else:
                values.append(v)
        for v in values:
            # (several earlier answers under one key are ONE list of tensors, which the case's runner joins as the verify
            # does (member_cases_run.h `mc_values_h`, core/verify_run.mojo `_append_product`): concat's xs, capture's
            # inputs, checkpoint's params. Before lane w933a no case stated such a call: "no word for")
            if "from" in v and sum(1 for x in values if x.get("key") == v["key"]) > 1:
                v["kind"] = "tensors"
        arrays = [_verify_array(a, fixture, outputs) for a in c.get("arrays") or []]
        if (target or {}).get("op") == "PARTIAL_FIT":
            # (lane w696b: partial_fit's classes= is the call's KEYWORD in the C form (core/member_partial_classes.mojo
            # THE C FORM OF `classes=`), as the verify itself sends it (core/verify_run.mojo `_run_fit_call`); given in
            # the array block it was refused "partial_fit() got an unexpected keyword argument 'classes'")
            for a in [a for a in arrays if a.get("key") == PARTIAL_CLASSES and isinstance(a.get("data"), list)]:
                arrays.remove(a)
                whole = a.get("dtype") in ("I32", "I64")
                values.append({"key": PARTIAL_CLASSES, "kind": "integers", "integers": [int(x) for x in a["data"]]}
                              if whole else {"key": PARTIAL_CLASSES, "kind": "numbers",
                                             "tuple": [float(x) for x in a["data"]]})
        if "make" in c:
            construct = []
            for v in values:
                if "ref" in v:
                    construct.append({"param": v["key"], "ref": v["ref"]})
                elif "refs" in v:
                    construct.append({"param": v["key"], "refs": v["refs"], "names": []})
                else:
                    item = _value_as_construct(v)
                    if item is None:
                        raise _NoCase("other", "a verify make's value %s is of no construct kind" % v.get("key"))
                    construct.append(item)
            name = world.fresh("v")
            out.append({"make": {"estimator": c["make"], "construct": construct}, "as": name})
            kinds[name] = world.man.made_class(c["make"])
            if c.get("fit"):
                fitted = _e_fit(world, c["make"], c["fit"])
                if fitted is None:
                    raise _NoCase("other", "a verify make's fit takes a form no member case states")
                out.append({"method": c["fit"], "on": name, "arrays": copy.deepcopy(fitted[3]),
                            "values": list(fitted[4])})
            if c.get("as"):
                states[c["as"]] = name
            continue
        call = {"values": values, "arrays": arrays}
        if "function" in c:
            call["function"] = c["function"]
        else:
            if not isinstance(c.get("method"), str):
                raise _NoCase("other", "a verify call names no method")
            call["method"] = c["method"]
            call["on"] = on
        if c.get("as"):
            answers = [o for o in (target or {}).get("outputs") or [] if isinstance(o, dict)]
            state_out = next((o for o in answers if o.get("kind") == "state"), None)
            name = world.fresh("v")
            if state_out is not None:
                call["states"] = [{"of": state_out["name"], "at": 0, "as": name}]
                states[c["as"]] = name
                kinds[name] = state_out.get("kind_name")
            else:
                call["as"] = name
                outputs[c["as"]] = (name, answers[0]["name"] if answers else "result")
        out.append(call)
    made = {n: cls for n, cls in kinds.items() if n not in (lane_name,) and n not in names}
    return out, made


def _value_as_construct(v):
    """A call value ({key, kind, number | integer | text | tuple | texts | integers}) as a construct value."""
    kind = v.get("kind")
    field = {"int": "integer", "float": "number", "bool": "integer", "str": "text", "numbers": "tuple",
             "texts": "texts", "integers": "integers"}.get(kind)
    if kind == "None":
        return {"param": v["key"], "kind": "None", "value": None}
    if field is None or field not in v:
        return None
    value = v[field]
    return {"param": v["key"], "kind": kind, "value": bool(value) if kind == "bool" else value}


def _state_call(world, mk, names, classes, where):
    """A make of a verify form that is a state another call answers, as that call with its state taken
    (`states`): {"call_make": {on: an earlier make, method, keywords}} or {"function": path, construct, refs}.
    (call, the state's class); _NoCase in words when the call answers no state output."""
    if mk.get("call_make"):
        cm = mk["call_make"]
        on = cm.get("on")
        if not _is_int(on) or not 0 <= on < len(names):
            raise _NoCase("other", "%s calls on make %r, not made" % (where, on))
        target = _Manifest.method(world.man.estimator(classes[on]), cm.get("method")) if classes[on] else None
        given = _construct_list(cm.get("keywords"))
        if given is None:
            raise _NoCase("other", "%s's keyword is of no plain kind" % where)
        call = {"method": cm.get("method"), "on": names[on], "values": [_construct_as_value(c) for c in given],
                "arrays": []}
    else:
        target = world.man.function(mk["function"])
        given = _e_construct(mk.get("construct"))
        if given is None:
            raise _NoCase("case word", "%s holds a BYTES value, which the member case form has no word for" % where)
        values = [_construct_as_value(c) for c in given]
        for r in _verify_refs_construct(mk.get("refs"), names):
            values.append({"key": r["param"], "ref": r["ref"]} if "ref" in r else {"key": r["param"],
                                                                                   "refs": r["refs"]})
        call = {"function": mk["function"], "values": values, "arrays": []}
    if any(x is None for x in call["values"]):
        raise _NoCase("other", "%s's value is of no plain kind" % where)
    state_out = next((o for o in (target or {}).get("outputs") or [] if isinstance(o, dict)
                      and o.get("kind") == "state"), None)
    if state_out is None:
        raise _NoCase("other", "%s answers no state output the manifest names" % where)
    call["states"] = [{"of": state_out["name"], "at": 0, "as": world.fresh("q")}]
    return call, state_out.get("kind_name")


def _verify_state(world, e, rec, builder_for=None, with_calls=True, recipe=False, method=None):
    """The state of class `e` built from its E record's verify form (core/schema conformance_verify: the makes and
    their fills, the lane's construction with its grid, its fill, its build calls, its fit on the lane's fixture, its
    other calls): (case base {}, calls, state of `e`'s class: the lane's state or a make of that class, the recipe's
    settings the case keeps), or _NoCase. The construction of the state of `e`'s class keeps its required values only
    and its fit the fit's required keywords only (the default construction; `_default_construct`), or, `recipe`, the
    recipe's construction as it is; the other makes are the inputs the recipe gives it (an estimator value, a peer
    layer) and keep theirs. `builder_for`: a builder method (no inputs, answers self) of a lane built by calls first:
    its state is the build before it."""
    v = rec.get("verify") if isinstance(rec, dict) else None
    if not isinstance(v, dict):
        raise _NoCase("other", "no verify form")
    unstated = {"peer": ("processes", "a peer process on the network"), "files": ("file", "files in its directory"),
                "fit_source": ("state", "a batch source made by another call"),
                "fit_output": ("other", "a fit of its own output"), "shards": ("file", "its batch shards on disk"),
                "resident": ("processes", "a resident scope held on the calling thread")}
    for key, (kind, words) in unstated.items():
        if v.get(key):
            raise _NoCase(kind, "%s's verify form needs %s" % (e["name"], words))
    if v.get("before_fit"):
        raise _NoCase("other", "%s's verify fit needs its X-less stage first" % e["name"])
    cls = world.man.made_class(e["name"])
    calls, names, classes, found, kept = [], [], [], None, []
    lane = v.get("estimator") or e["name"]
    # (the state of the class: the lane's when the lane is of it, else the first make of it)
    strip_lane = world.man.made_class(lane) == cls

    def fill_words(fill):
        return (fill.get("words") or {}) if isinstance(fill, dict) else {}

    for k, mk in enumerate(v.get("makes") or []):
        if not isinstance(mk, dict):
            raise _NoCase("other", "%s's verify make %d is no object" % (e["name"], k))
        if mk.get("call_make") or mk.get("function"):
            # (a state another call of the case answers: a call on an earlier make, or a function's state output,
            # taken by the version-2 word `states`)
            call, made_cls = _state_call(world, mk, names, classes, "%s's verify make %d" % (e["name"], k))
            name = call["states"][0]["as"]
            names.append(name)
            classes.append(made_cls)
            calls.append(call)
            if made_cls == cls and found is None:
                found = _State(name, cls, e, world.fixtures.get(v.get("fixture", "shared")),
                               v.get("fixture", "shared"))
            continue
        if not mk.get("estimator"):
            raise _NoCase("other", "%s's verify make %d is no construction by name" % (e["name"], k))
        construct = _e_construct(mk.get("construct"))
        if construct is None:
            raise _NoCase("case word", "%s's verify make %d holds a BYTES value (token byte strings), which the "
                                       "member case form has no word for (MOJOLEARN_VALUE_BYTES)" % (e["name"], k))
        if mk.get("folds"):
            raise _NoCase("case word", "%s's verify make %d is given explicit folds one by one, which the member case "
                                       "form has no word for (mojolearn_estimator_folds)" % (e["name"], k))
        construct += _verify_refs_construct(mk.get("refs"), names) + _grid_construct(world, mk["estimator"], mk.get("grid"))
        if not strip_lane and found is None and world.man.made_class(mk["estimator"]) == cls:
            if recipe:
                kept += _non_default(world, mk["estimator"], construct)
            else:
                construct, before, _ = _default_construct(world, mk["estimator"], construct,
                                                          fill_words(mk.get("arrays")))
                calls += before
        name = world.fresh("k")
        names.append(name)
        classes.append(world.man.made_class(mk["estimator"]))
        calls.append({"make": {"estimator": mk["estimator"], "construct": construct}, "as": name})
        if mk.get("arrays"):
            calls.append(_fill_call(world, mk["estimator"], mk["arrays"], name))
        if mk.get("fit"):
            fit_arrays = mk.get("fit_arrays") or (_e_fit(world, mk["estimator"]) or [None] * 4)[3]
            if fit_arrays is None:
                raise _NoCase("other", "%s's verify make %d is fitted on a form no member case states" % (e["name"], k))
            calls.append({"method": "fit", "on": name, "arrays": [_member_array(a) for a in fit_arrays]})
        if world.man.made_class(mk["estimator"]) == cls and found is None:
            found = _State(name, cls, e, world.fixtures.get(v.get("fixture", "shared")), v.get("fixture", "shared"),
                           construct=construct)
    construct = _e_construct(v.get("construct"))
    if construct is None:
        raise _NoCase("case word", "%s's verify construction holds a BYTES value (token byte strings), which the "
                                   "member case form has no word for (MOJOLEARN_VALUE_BYTES)" % e["name"])
    construct += _verify_refs_construct(v.get("refs"), names) + _grid_construct(world, lane, v.get("grid"))
    for param, rc in (v.get("refs_call") or {}).items():
        # (the lane's param given the state a call on a make answers: that call first, its state taken)
        call, made_cls = _state_call(world, rc, names, classes, "%s's verify refs_call %s" % (e["name"], param))
        calls.append(call)
        taken = call["states"][0]["as"]
        if param in {p.get("name") for p in (world.man.estimator(lane) or {}).get("params") or []}:
            construct.append({"param": param, "ref": taken})
        # (else the param is the lane's call method's: the state is made all the same, a state of the case; the
        # TransformerState allocate_state answers is the one TransformerState's own methods run on)
        if made_cls == cls and found is None:
            found = _State(taken, cls, e, world.fixtures.get(v.get("fixture", "shared")), v.get("fixture", "shared"))
    if strip_lane:
        if recipe:
            kept += _non_default(world, lane, construct)
        else:
            construct, before, _ = _default_construct(world, lane, construct, fill_words(v.get("arrays")))
            calls += before
    name = world.fresh("s")
    calls.append({"make": {"estimator": lane, "construct": construct}, "as": name})
    fill_call = None
    if v.get("arrays"):
        fill_call = _fill_call(world, lane, v["arrays"], name)  # (its weights, right after NEW)
        if not (method is not None and strip_lane and fill_call.get("method") == method):
            calls.append(fill_call)
            fill_call = None
        # (else, 2026-12-15: the tested method IS the fill method, the blocks' load_state_dict: the fill is the case's
        # own call, the verify form's own weights; the call synthesized after it was refused "in_proj.weight has the
        # wrong shape", "Mamba2 d_model must be a multiple of 32", "weight dict mismatch")
    fixture_name = v.get("fixture", "shared")
    fixture = world.fixtures.get(fixture_name) or world.fixtures.get("shared") or {}
    lane_state = _State(name, world.man.made_class(lane), world.man.estimator(lane), fixture, fixture_name,
                        construct=construct)
    lane_calls, made = [], {}
    if v.get("calls") and (v.get("calls_first") or with_calls):
        # (the build calls are needed; the other calls only where a state the method needs is made by them: the
        # candidate without them is tried too, `_method_candidates`)
        lane_calls, made = _verify_calls_m(world, v.get("calls"), names, classes, name, lane_state.cls, fixture)
    # (2026-12-15: the recipe's own arrays on the lane's state, by key, from the first call that passes each (all of
    # that call's arrays of the key: a variadic block's several): an optimizer's bound params and its step's grads,
    # which a method that reads the registry takes again (`_method_call`, `_recipe_arrays_of`))
    recipe_arrays = {}
    for c in lane_calls:
        if c.get("on") != name:
            continue
        given = {}
        for a in c.get("arrays") or []:
            if isinstance(a, dict) and "ref" not in a and isinstance(a.get("key"), str):
                given.setdefault(a["key"], []).append(a)
        for key, items in given.items():
            recipe_arrays.setdefault(key, copy.deepcopy(items))
    verify_call = None
    # (w316: the recipe's own input of rank 3 or more, a layer's (N, C, H, W) or a block's (B, L, d_model): the input
    # every method of the state that reads an x takes, where the fixture's rows or a synthesized block were refused
    # ("row input needs input_shape=(C, H, W)", "x must be (B, L, d_model)")
    sample_x = next((copy.deepcopy(a) for c in lane_calls for a in c.get("arrays") or []
                     if isinstance(a, dict) and a.get("key") in ("x", "X") and isinstance(a.get("shape"), list)
                     and len(a["shape"]) >= 3 and "ref" not in a), None)
    if lane_calls and method is not None and not v.get("calls_first"):
        # (w313: the lane's calls up to the method's own first verify call, which is then the case's call: a bound
        # optimizer's step after its bind_params, bind_params with the arrays the recipe binds; a method the calls do
        # not make: every call but a closing one; before, the state without its calls refused "the parameters were not
        # handed over" and bind_params got no params)
        at = next((i for i, c in enumerate(lane_calls) if c.get("method") == method and c.get("on") == name), None)
        if at is not None:
            verify_call = lane_calls[at]
            lane_calls = lane_calls[:at]
        elif strip_lane:
            # (w316: only the lane's first call, its setup (an optimizer's bind_params, a layer's first forward): the
            # later recipe calls are the recipe's own steps, and one of them refused at the defaults stopped every
            # method after it: the ten optimizers' set_lr / set_t / step_device behind step_all_reduce's refusal)
            lane_calls = [c for c in lane_calls[:1] if c.get("method") not in CLOSING_METHODS]
        else:
            # (a state another call of the lane makes, a Program Session.capture answers: every call but a closing one)
            while lane_calls and lane_calls[-1].get("method") in CLOSING_METHODS:
                lane_calls.pop()
    if verify_call is None and fill_call is not None:
        verify_call = fill_call  # (the tested method is the fill method: the fill is its call)
    if verify_call is not None and strip_lane and method == "inverse_transform":
        # (lane w696: at the defaults the lane's construction is dropped, so the operand of its inverse_transform, sized
        # for the lane's own kept columns (RFE(n_features_to_select=2)'s two), is no answer of this state: refused "X has
        # a different shape than during fitting" (scikit-learn's SelectorMixin words). The inverse takes this state's own
        # transform answer, as `_method_x` hands an inverse its transform's answer)
        at_t = next((i for i in range(len(lane_calls) - 1, -1, -1) if lane_calls[i].get("on") == name
                     and lane_calls[i].get("method") in ("fit_transform", "transform")), None)
        if at_t is not None:
            t_name = lane_calls[at_t].get("as") or world.fresh("t")
            lane_calls[at_t]["as"] = t_name
            verify_call = copy.deepcopy(verify_call)
            verify_call["arrays"] = [{"key": "X", "ref": t_name} if isinstance(a, dict) and a.get("key") == "X" else a
                                     for a in verify_call.get("arrays") or []]
    if not recipe and strip_lane and _recording_construct(v.get("construct")):
        # (2026-12-15: a recording lane at the defaults: its session is Session() as made by default (record dropped
        # with every other setting), so its tensors are made at their default requires_grad=False too, which a
        # non-recording session takes; requires_grad=True was refused there "ops: requires_grad needs a recording
        # session". Its op's operands stay the verify's own (shapes, dtypes, values). The fourth replay: ~45 Session
        # ops whose only lanes record took the synthesized 2 x 3 operands instead. An op whose own operands need the
        # recording (vjp, step) is listed under "recipe")
        for c in calls + lane_calls + ([verify_call] if verify_call is not None else []):
            if isinstance(c.get("values"), list):
                c["values"] = [x for x in c["values"] if not (isinstance(x, dict) and x.get("key") in RECORDING_VALUES)]
        # (lane w933a: a call before the method that only a recording session takes (an optimizer's step after a backward)
        # makes no state at the defaults: such a test is not cut here, the next one or the schema's own form states the
        # case; on the recipe's model its construction is kept whole. Cut, defaults.m__session__optimizer_state was
        # refused "ops: backward needs a recording session (Session(record=True))")
        needs = next((c["method"] for c in calls + lane_calls if c.get("on") == name
                      and c.get("method") in RECORDING_METHODS), None)
        if needs is not None:
            raise _NoCase("other", "a verify test of %s calls %s before the method, which needs its recording session"
                          % (e["name"], needs))
    if v.get("calls_first"):
        # (the calls build the state before its fit: Sequential's layer methods and compile; a builder method's
        # case is the build up to its own first call, else the build less its last call, no fit)
        if builder_for is not None and lane_state.cls == cls:
            at = next((i for i, c in enumerate(lane_calls) if c.get("method") == builder_for),
                      max(len(lane_calls) - 1, 0))
            if at < len(lane_calls) and lane_calls[at].get("method") == builder_for and \
                    lane_calls[at].get("on") == name:
                # (the fifth replay: the build's own call of the method is the case's call, its operands the lane's:
                # Sequential.train_steps' stacked (3, 12, 3) batches, residual_block's made body and shortcut)
                lane_state.verify_call = lane_calls[at]
            return {}, calls + lane_calls[:at], lane_state, kept
        calls += lane_calls
        lane_calls = []
    if v.get("fit_method"):
        lane_entry = world.man.estimator(lane)
        fit = _Manifest.method(lane_entry, v["fit_method"]) if lane_entry else None
        arrays = _fit_arrays(v.get("fit_form"), fixture_name, fixture, fit) if fit and fixture else None
        values = [_construct_as_value(c) for c in v.get("fit_keywords") or []]
        if arrays is None or any(x is None for x in values):
            raise _NoCase("other", "%s's verify fit takes a form no member case states" % e["name"])
        if strip_lane and recipe:
            kept += _required_values(fit, values)[1]
        elif strip_lane:
            values = _required_values(fit, values)[0]  # (the default construction fitted at the fit's defaults)
        calls.append({"method": v["fit_method"], "on": name, "arrays": copy.deepcopy(arrays), "values": values})
        codes = any(i.get("name") == "y" and i.get("class_codes") for i in fit.get("inputs") or [])
        lane_state = _State(name, lane_state.cls, lane_state.entry, fixture, fixture_name, fit, arrays, values, codes,
                            construct)
    calls += lane_calls
    if lane_state.cls == cls:
        found = lane_state
    for state_name, made_cls in made.items():
        if found is None and made_cls == cls:
            found = _State(state_name, cls, e, fixture, fixture_name)
    if found is None:
        raise _NoCase("other", "%s's verify form %s no state of %s" % (
            e["name"], "makes" if with_calls or not v.get("calls") else "(without its calls) makes", cls))
    if found.fixture is None:
        found.fixture = world.fixtures.get("shared")
    other_call = None
    if method is not None and found is not lane_state:
        # (the fifth replay: a state another call of the form makes (the Program Session.capture answers, the
        # DistributedProgram distribute answers): the form's own first call of the method on it is the case's call,
        # its operands the form's (fit's targets, run's inputs); before, the form's calls ran it and a synthesized call
        # followed, "targets is required", "input count differs from captured program")
        k = next((i for i, c in enumerate(calls) if isinstance(c, dict) and c.get("method") == method
                  and c.get("on") == found.name), None)
        if k is not None:
            other_call = calls[k]
            calls = calls[:k]
    found.verify_call = verify_call if found is lane_state else other_call
    found.sample_x = sample_x if found is lane_state else None
    found.recipe_arrays = recipe_arrays if found is lane_state else {}
    found.gpu_only = bool(v.get("gpu_only"))
    for mk in list(v.get("makes") or []) + list((v.get("refs_call") or {}).values()):
        # (the batch a decode state is allocated with, allocate_state's batch_size: the rows its x takes)
        kw = ((mk.get("call_make") or {}).get("keywords") if isinstance(mk, dict) else None) or {}
        if isinstance(kw, dict) and _is_int(kw.get("batch_size")) and found.batch is None:
            found.batch = kw["batch_size"]
    return {}, calls, found, kept


#: the verify's scratch directory in a verify call's path value (core/verify_scratch.mojo VERIFY_DIR_MARK)
VERIFY_DIR_WORD = "{verify_dir}"
#: the calls that end a state (a verify form's last calls, dropped before a method that is not among them)
CLOSING_METHODS = ("close", "free", "leave", "shutdown", "reset_state")
#: a call value that needs a recording session (Session(record=True)): `_verify_state`
RECORDING_VALUES = ("requires_grad",)
#: the Session methods only a recording session takes, or that read what one recorded (autograd/ops_api.mojo "needs a
#: recording session", "tensor does not require a gradient")
RECORDING_METHODS = ("backward", "step", "zero_grad", "grad", "grad_tensor", "vjp", "jvp", "hvp")
#: a construction's own way to split the rows of its fit: rows made for it do not fit the default five folds
FOLD_PARAMS = ("cv",)
#: a construction's own way to divide its weights' extents: weights given for it do not fit the default one group
WEIGHT_GROUP_PARAMS = ("groups",)
#: the methods that give a state its weights
WEIGHT_METHODS = ("set_weights", "load_state_dict")


def _fitted_on_its_folds(world, v, at):
    """Does verify form `v` fit its state, before its call `at`, on rows of its own made for a split its construction
    states (FOLD_PARAMS, not the default)? Its default construction splits those rows five ways: lane w933a,
    defaults.m__stackingclassifier__transform, cut from a test of cv='prefit' on four rows, was refused "n_splits=5
    cannot be greater than the number of members in each class" (lane w720 met it for a fit's own case)."""
    if not isinstance(v.get("estimator"), str) or not any(
            isinstance(c, dict) and str(c.get("method", "")).startswith("fit") and c.get("on", -1) in (-1, "lane")
            and c.get("arrays") for c in (v.get("calls") or [])[:at]):
        return False
    return bool(set(FOLD_PARAMS) & set(_non_default(world, v["estimator"], _e_construct(v.get("construct")) or [])))


def _weights_given_for_groups(world, v, at):
    """Does verify form `v`, by its call `at`, give its state weights whose extents its construction divides
    (WEIGHT_GROUP_PARAMS, not the default)? A convolution's weight is (out, in / groups, ..): lane w1154,
    defaults.m__conv2d__set_weights, forward_tensor and backward_tensor, cut from a test of Conv2d(2, 2, 1, groups=2),
    gave the default groups=1 a weight of (2, 1, 1, 1) and was refused "weight shape differs from the configured
    convolution shape"."""
    if not isinstance(v.get("estimator"), str) or not any(
            isinstance(c, dict) and c.get("method") in WEIGHT_METHODS and c.get("on", -1) in (-1, "lane")
            and c.get("arrays") for c in (v.get("calls") or [])[:at + 1]):
        return False
    return bool(set(WEIGHT_GROUP_PARAMS) & set(_non_default(world, v["estimator"],
                                                            _e_construct(v.get("construct")) or [])))


def _recording_construct(construct):
    """Does a verify form's construction (construct values) make a recording session (record=True)?"""
    return any(isinstance(c, dict) and c.get("param") == "record" and c.get("value") is True for c in construct or [])


def _lane_call_at(v, method):
    """The index of the first call of `method` on the lane's own state among verify form `v`'s calls (no "on", -1 or
    "lane"; never a make, a function call or a call on another state), or None."""
    if not isinstance(v, dict):
        return None
    for k, c in enumerate(v.get("calls") or []):
        if isinstance(c, dict) and c.get("method") == method and "make" not in c and "function" not in c \
                and c.get("on", -1) in (-1, "lane"):
            return k
    return None


#: the case directory word of a path value (member_cases_run.h `mc_text`)
CASE_DIR_WORD = "{case_dir}/"


def _own_case_dir(raw, name):
    """A default-settings case's files under {case_dir} get the case's own names ("{case_dir}/<case>__<file>", its
    "files" entries likewise): a default case taken from a hand-written one wrote that case's own path, which the
    hand-written case (overwrite=True) had written first in the same replay. 2026-12-15, job 0008: SCVI.save of
    {case_dir}/conv_b_nnscvi_model was refused "already exists; pass overwrite=True or another directory" (the
    default call omits overwrite, as it must). In place; the fixture's words are left as written."""
    prefix = CASE_DIR_WORD + name + "__"
    for key in ("calls", "construct"):
        if key in raw:
            raw[key] = json.loads(json.dumps(raw[key]).replace(CASE_DIR_WORD, prefix))
    for f in raw.get("files") or []:
        if isinstance(f, dict) and isinstance(f.get("name"), str):
            f["name"] = name + "__" + f["name"]


def _rotate_labels(change):
    """The labels of the fit in `change` (`_round_trip_change`'s calls; the fit is the last) rotated in place: each
    row's label becomes the next of the sorted distinct labels (the last the first), so the classes are the same and
    every row's class changes. True when its y was a data list of two or more labels, else False (nothing touched)."""
    fit = change[-1] if change and isinstance(change[-1], dict) else {}
    for a in fit.get("arrays") or []:
        if isinstance(a, dict) and a.get("key") == "y" and isinstance(a.get("data"), list):
            labels = sorted(set(a["data"]))
            if len(labels) < 2:
                return False
            following = {v: labels[(i + 1) % len(labels)] for i, v in enumerate(labels)}
            a["data"] = [following[v] for v in a["data"]]
            return True
    return False


def _own_member_refs(world, e, base, state, m, call, calls):
    """`estimators_ = value` of a bag (python_property_setter "estimators_"): one fitted estimator per member, of the
    member's own kind, as scikit-learn's estimators_ holds n_estimators of them (ensemble/ensemble_member.mojo
    `_set_bag_estimators` refuses another count; `_set_bag_batched` refuses a tree that is not of the bag's base kind
    in the RF layout, "is not a decision tree of its member's kind (splitter='best')", or fitted on another feature,
    class or output count). The value is the bag's OWN
    estimators_ read back (the RESULT's new tree states, taken as states of the case), then the bag is changed by a
    second fit with another seed (`_round_trip_change`: a set_params of random_state, the fit again), and the set gives
    the first fit's trees back: the bag's prediction after the set must be the first fit's, bit for bit, which a set
    that ignored its trees does not give (the second fit's trees answer). The prediction after the change must differ
    from the first (the guard: the set is observable). A regressor's continuous answer moves with the draw. A
    classifier's probabilities over the fixture's two separated groups are 0 / 1 for any draw (every tree splits the
    groups apart), so its second fit is also given its labels rotated (`_rotate_labels`: each class's rows labelled
    with the next class; the same classes, so the set's class count check holds): its trees answer the other class on
    every row, and the first fit's trees set back answer the first probabilities again.
    2026-12-15 audit of the change below: without the rotation the classifier's same_as passed whether or not the set
    took its trees.
    2026-12-15, job cpc1-0001: the verify lane's three fitted trees (identity.api.BaggingClassifier.set_estimators, its
    estimator a DecisionTreeClassifier(max_depth=2) the default construction drops) given cyclically to the default bag
    of ten were refused "estimators_[0] is not a decision tree of its member's kind (splitter='best')". Job cpc1-0003
    refused the bag's own trees the same way: the setter read the layout word from the tree's plan words, which are
    empty for a state made by name (fixed: it reads the state's construction words). The lane's trees no longer
    referenced are not made. Appends
    the calls before the set to `calls`, rewrites the call's refs in place, and answers the calls after it ([] for any
    other method)."""
    if m.get("python_property_setter") != "estimators_":
        return []
    params = {p.get("name"): p for p in e.get("params") or [] if isinstance(p, dict)}
    if "n_estimators" not in params:
        return []
    count = params["n_estimators"].get("default")
    for c in base.get("construct") or []:
        if isinstance(c, dict) and c.get("param") == "n_estimators" and _is_int(c.get("value")):
            count = c["value"]
    for c in calls:
        made = c.get("make") if isinstance(c, dict) else None
        if isinstance(made, dict) and c.get("as") == state.name:
            for x in made.get("construct") or []:
                if isinstance(x, dict) and x.get("param") == "n_estimators" and _is_int(x.get("value")):
                    count = x["value"]
    if not _is_int(count) or count < 1:
        return []
    value = next((v for v in call.get("values") or [] if isinstance(v, dict) and isinstance(v.get("refs"), list)
                  and not v.get("names")), None)
    if value is None:
        return []
    predictor = _Manifest.method(state.entry, "predict_proba") or _Manifest.method(state.entry, "predict")
    if predictor is None:
        raise _NoCase("other", "%s.%s: the bag answers no prediction to observe the set by" % (e["name"], m["name"]))
    old = [r for r in value["refs"] if isinstance(r, str)]
    trees = [world.fresh("t") for _ in range(count)]
    calls.append({"result": "estimators_", "on": state.name, "expect": [{"of": "estimators_", "count": count}],
                  "states": [{"of": "estimators_", "at": u, "as": t} for u, t in enumerate(trees)]})
    first = _method_call(world, state, predictor, calls)
    first["as"] = world.fresh("p")
    calls.append(first)
    change = _round_trip_change(world, state, m, calls)
    if predictor.get("name") == "predict_proba" and not _rotate_labels(change):
        raise _NoCase("other", "%s.%s: the second fit gives no labels to move (its y is no data list of two or more "
                               "classes): the set would not be observable" % (e["name"], m["name"]))
    calls.extend(change)
    # (2026-12-15 audit: the guard on every bag, the classifier's included: the prediction after the change differs
    # from the first fit's, so the same_as after the set holds only when the set took the first fit's trees)
    guard = {k: copy.deepcopy(v) for k, v in first.items() if k not in ("as", "expect")}
    guard["as"] = world.fresh("p")
    guard["expect"] = [{"differs_from": first["as"]}]
    calls.append(guard)
    value["refs"] = trees
    # (the lane's trees the set no longer names, and the calls on them, are not made)
    for ref in set(old):
        rest = [c for c in calls if not (isinstance(c, dict) and (c.get("as") == ref or c.get("on") == ref))]
        if ref not in json.dumps([base, rest, call]):
            calls[:] = rest
    again = {k: copy.deepcopy(v) for k, v in first.items() if k not in ("as", "expect")}
    again["as"] = world.fresh("p")
    again["expect"] = [{"same_as": first["as"]}]
    return [again]


def _answered_classes(world, c, made, lane_cls):
    """The classes a verify call's answer is a state of ({"as": "$x"}): a make's class; a method's or a function's
    outputs of kind "state" ("kind_name" / "kinds": Session.capture answers a Program); else none."""
    if isinstance(c.get("make"), str):
        return {world.man.made_class(c["make"])}
    target = None
    if isinstance(c.get("function"), str):
        target = world.man.function(c["function"])
    elif isinstance(c.get("method"), str):
        on = c.get("on")
        owners = made.get(on, set()) if isinstance(on, str) else {lane_cls}
        if len(owners) == 1:
            target = _Manifest.method(world.man.estimator(next(iter(owners))), c["method"])
    out = set()
    for o in (target or {}).get("outputs") or []:
        if isinstance(o, dict) and o.get("kind") == "state":
            if isinstance(o.get("kind_name"), str):
                out.add(o["kind_name"])
            out.update(k for k in o.get("kinds") or [] if isinstance(k, str))
    return out


def _made_state_call_at(world, v, method, cls):
    """The index of the first call of `method` on a state of class `cls` an earlier call of verify form `v` made
    ({"on": "$x"}, "$x" an earlier call's "as" whose answer is a `cls` state, `_answered_classes`), or None. 2026-12-15
    audit: the made state's class is checked (a lane's other made states, a tensor or another class's state, never
    stand for `cls`)."""
    if not isinstance(v, dict):
        return None
    made = {}
    lane_cls = world.man.made_class(v.get("estimator")) if isinstance(v.get("estimator"), str) else None
    for k, c in enumerate(v.get("calls") or []):
        if not isinstance(c, dict):
            continue
        on = c.get("on")
        if c.get("method") == method and isinstance(on, str) and cls in made.get(on, set()) and "make" not in c \
                and "function" not in c:
            return k
        if isinstance(c.get("as"), str):
            made[c["as"]] = _answered_classes(world, c, made, lane_cls)
    return None


def _refused_lane_call(v, method):
    """Is verify form `v` a refusal lane ("expect_refusal": its run must be refused, core/verify_run.mojo
    `_refusal_digest`) whose last call, where its run is refused, is a call of `method`?"""
    calls = v.get("calls") if isinstance(v, dict) and v.get("expect_refusal") else None
    return bool(calls) and isinstance(calls[-1], dict) and calls[-1].get("method") == method


def _drops_settings(c, m):
    """Does verify call `c` of method `m` pass a setting its default-settings call drops (`_verify_call_at_defaults`
    keeps a required value, a data param and a state or an earlier answer; every other value and keyword goes)?"""
    _, required, _ = _method_specs(m)
    if not isinstance(c, dict):
        return False
    if c.get("keywords"):
        return True
    return any(isinstance(v, dict) and not (v.get("key") in required or v.get("key") in DATA_PARAMS
                                            or "ref" in v or "refs" in v or "from" in v)
               for v in c.get("values") or [])


def _state_made_for_a_setting(c, m):
    """Does verify call `c` of method `m` give it a state another call made (a captured Program) beside a setting that is
    not at its default? The default call omits the setting, and the state was made for it: Session.custom_op's backward
    Program reads the tensors its `saved` names (lane w933a)."""
    params, required, _ = _method_specs(m)
    values = [x for x in c.get("values") or [] if isinstance(x, dict)]
    return any("ref" in x and _takes_state(params.get(x.get("key")) or {}) for x in values) and any(
        "ref" not in x and "refs" not in x and x.get("key") not in required
        and not _is_default(x, params.get(x.get("key"))) for x in values)


def _verify_lane_state(world, e, m, builder, recipe):
    """The state of class `e` for method `m` from a core verify lane of the class that calls `m` (core/schema/
    verify_lanes.json and verify_lanes.d, `_World.v_lanes`): the lane's calls up to its first call of `m`, which is the
    case's call (`_verify_state` method=): the verify's own operands of the op, never invented ones. Only for a method
    the class's own verify form does not call (that form states it); the lanes in order: a lane on every column
    first, then the fewest calls before the method. _NoCase "no verify form" when no lane calls it."""
    name = m.get("name")
    if "%s.%s" % (e["name"], name) in world.examples:
        # (a listed example states the op's default-call operands on purpose: Sequential.afno2d's hidden_size 8 for
        # the default num_blocks 8, where its lane's hidden_size 4 was refused at the defaults)
        raise _NoCase("other", "no verify form")
    if (m.get("arrays_named") or m.get("dict_keywords")) and not _required_arrays(m):
        # (a named-array method as `_method_call` reads it: Sequential.load_state_dict's lane passed its earlier
        # answer as one value, "the source has no tensor '0.weight'; it holds []")
        raise _NoCase("case word", "%s.%s takes its arrays by the names an earlier answer gives, which the member case "
                                   "form has no word for" % (e["name"], name))
    own = (world.e_records.get(e["name"]) or {}).get("verify")
    own = own if isinstance(own, dict) else {}
    if _lane_call_at(own, name) is not None or (own.get("call") or {}).get("method") == name \
            or (own.get("arrays") or {}).get("method") == name:
        # (the class's own verify form calls it: among its calls, as its one call, or as its fill (the blocks'
        # load_state_dict, forward): that form states it. 2026-12-15, the first generation: the Mamba blocks' lanes of
        # lowbit-packed weights (a "*" field ref) and of a state made from {"zeros": n} were taken instead and broke
        # the case rules)
        raise _NoCase("other", "no verify form")
    found = []
    for k, v in enumerate(world.v_lanes.get(e["name"]) or []):
        if _refused_lane_call(v, name):
            # (2026-12-15, job cpc1-0001: a lane whose own outcome is the refusal of this method
            # (identity.training-param-groups.SGD-groups-step-accumulated-refused: two ParamGroups, "an optimizer with
            # parameter groups takes step(grads, max_norm) only") builds a state the method is refused on by design;
            # never a default call's state. That refusal stays the verify test's)
            continue
        at = _lane_call_at(v, name)
        if at is not None:
            found.append((bool(v.get("gpu_only")), _drops_settings(v["calls"][at], m), at, k, v))
    if not found and _made_by_call(world, e["name"]):
        # (2026-12-15, job 0008: a class only another call makes (a Program Session.capture answers) is the state of no
        # lane of its own; a lane of another class that makes one and calls the method on it states the op's real
        # operands: identity.nn-pg-program-decode's captured step whose next ids keep its input's shape. The Program's
        # own form's step (relu of a matmul, 2 x 3 in, 2 x 2 out) was refused by decode, "a token record needs a body
        # that keeps state 0's shape". `_verify_state` takes the made state and the lane's own call of the method on it)
        for lane_cls, lanes in sorted(world.v_lanes.items()):
            for k, v in enumerate(lanes):
                at = None if _refused_lane_call(v, name) else _made_state_call_at(world, v, name, e["name"])
                if at is not None:
                    found.append((bool(v.get("gpu_only")), _drops_settings(v["calls"][at], m), at, k, v))
    if not found:
        raise _NoCase("other", "no verify form")
    errors = []
    # (2026-12-15, job cpc1-0001: a lane whose own call of the method is at its defaults comes before one whose call
    # passes a setting the default call drops: the lane's operands may be shaped for that setting. graph.dynamic_shapes
    # runs its (2, 4, 3) capture on a (3, 2, 3) input with dynamic_shapes=True; its default call, the setting dropped,
    # was refused "input 0 must keep its captured shape (2, 4, 3); got (3, 2, 3)", where a lane that runs a program
    # on its captured shape at the defaults states the op's real operands)
    for _gpu, _drops, at, _k, v in sorted(found, key=lambda x: x[:4]):
        cut = dict(v, calls=copy.deepcopy(v["calls"][:at + 1]))
        if _state_made_for_a_setting(v["calls"][at], m):
            errors.append(_NoCase("other", "a verify test of %s.%s gives it a state made for a setting the default call "
                                           "omits" % (e["name"], name)))
            continue
        if not recipe and _fitted_on_its_folds(world, v, at):
            errors.append(_NoCase("other", "a verify test of %s fits it on rows made for its own cv" % e["name"]))
            continue
        if not recipe and _weights_given_for_groups(world, v, at):
            errors.append(_NoCase("other", "a verify test of %s gives it weights made for its own groups" % e["name"]))
            continue
        try:
            # (the fifth replay: on a lane that builds its state by calls first (Sequential's layer calls, then
            # compile), the method is one step of the build: the case is the build before it and the method, never
            # the lane's fit after a build cut short of its compile, "call compile before fit" (residual_block))
            return _verify_state(world, e, {"verify": cut}, name if v.get("calls_first") else builder, True, recipe,
                                 name)
        except _NoCase as err:
            errors.append(err)
    raise errors[0]


def _verify_refs_construct(refs, names):
    """A verify form's refs ([{param, list, makes, names}]) as construct values naming the makes' states."""
    out = []
    for r in refs or []:
        states = [names[k] for k in r.get("makes") or [] if _is_int(k) and k < len(names)]
        if not states or len(states) != len(r.get("makes") or []):
            raise _NoCase("other", "a verify ref names a make not made")
        if r.get("list"):
            out.append({"param": r["param"], "refs": states, "names": list(r.get("names") or [])})
        else:
            out.append({"param": r["param"], "ref": states[0]})
    return out


def _method_candidates(world, e, m, found):
    """The default-settings cases of method `m` of estimator `e`, each (raw case, meta): from its E record's
    generic state, from its verify form's state, from hand-written member cases that call it; and the first
    _NoCase met (its reason when none is made)."""
    out, reasons = [], []
    builder = m.get("name") if ((m.get("output") or {}).get("form") == "self" and not m.get("inputs")
                                and m.get("op") != "FIT") else None
    # (every source with the state made by its class's default construction first; then, only where that cannot be
    # made or default_cases_listed.json "recipe" says the class's defaults do not fit the fixture, with the recipe's
    # own construction: a default call on a recipe-made model, named and counted as such)
    # (2026-12-15: a recipe entry is a class, every method of which needs the recipe, or one "Class.method" whose case
    # alone does: Session's methods among its recipe's own calls after its requires_grad tensor, where every other
    # method of Session runs on Session() as made by default)
    listed_recipe = world.recipe.get("%s.%s" % (e["name"], m.get("name"))) or world.recipe.get(e["name"])
    why_recipe = [listed_recipe] if listed_recipe else []
    # (2026-12-15: leave() of a state that never joined a peer group is a default call all the same: its refusal,
    # "leave() without join()", is listed by design in default_cases_listed.json "refused" (as torch.distributed refuses
    # to tear down a group never made) and its case expects it. w313 had dropped the case of every class with a join,
    # so the refusal was never replayed)
    sources = ((_e_state, "estimator record"),
               # (2026-12-15: a core verify lane's own calls of the method, for a method the class's verify form does
               # not call: Session's ops (conv2d's (N, C, H, W) x and weight, pad's counts, an optimizer id made by
               # Session.optimizer), SGD.step_all_reduce's replica lists, where the operands synthesized from the
               # schema alone were refused (~110 cases of the third replay))
               (lambda w, x, r: _verify_lane_state(w, x, m, builder, r), "verify lane"),
               # (w313: the verify form's state with the lane's calls up to the method's own first verify call first,
               # `_verify_state` method=; then without them)
               (lambda w, x, r: _verify_state(w, x, w.e_records.get(x["name"]), builder, True, r, m.get("name")),
                "verify form"),
               (lambda w, x, r: _verify_state(w, x, w.e_records.get(x["name"]), builder, False, r), "verify form"))
    own_form = (world.e_records.get(e["name"]) or {}).get("verify")
    if m.get("op") == "FIT" and isinstance(own_form, dict) and own_form.get("fit_method") == m.get("name") \
            and not own_form.get("calls_first"):
        # (lane w720: a class whose own verify form fits it on the conformance fixture states its default fit; a
        # lane's own fit, on data sized for the settings the default call drops, comes after it. r18: the lane of
        # RandomizedSearchCV(cv=2) on four rows was refused at the default cv=5, "Cannot have number of splits
        # n_splits=5 greater than the number of samples", and the Pipeline over MissingIndicator(features="all") at
        # its default "missing-only", "Found array with 0 feature(s)")
        sources = (sources[0], sources[3], sources[2], sources[1])
    elif isinstance(own_form, dict) and "%s.%s" % (e["name"], m.get("name")) in world.refused \
            and any(r.get("param") in WRAPPER_PARAMS for r in own_form.get("refs") or [] if isinstance(r, dict)):
        # (lane w857: a wrapper's method listed refused is refused for the estimators its own verify form holds, so
        # that form comes before a lane's. r38: the lane of a Pipeline that ends in OneHotEncoder calls transform and
        # is answered, where the listed refusal is that of the form's Pipeline ending in LogisticRegression)
        sources = (sources[0], sources[2], sources[3], sources[1])
    # (2026-12-15, the first generation: a verify lane whose calls record requires_grad tensors is never taken at the
    # defaults (`_verify_state`), and it does not by itself move a method to the recipe's model: relu or mul read from
    # a gradient lane run on Session() as made by default all the same (the first generation had moved ~50 Session
    # methods so). A method whose own operands need the recording (vjp, jvp, hvp, grad_tensor: "every input of vjp
    # must require a gradient") is listed in default_cases_listed.json "recipe" with that reason)
    for recipe, (build, source) in [(r, s) for r in ((True,) if listed_recipe else (False, True)) for s in sources]:
        if source == "estimator record" and m.get("name") != "fit" and "%s.fit" % e["name"] in world.refused:
            # (w319: the generic fit is refused by design at the defaults (SplitConformal*'s prefit=True: "call
            # conformalize directly"): the other methods take the verify form's state, not a state behind that fit)
            reasons.append(_NoCase("other", "%s.fit is refused by design at its defaults" % e["name"]))
            continue
        try:
            base, calls, state, kept = build(world, e, recipe)
            if recipe and not kept and not listed_recipe and out:
                # (the recipe passes no setting: it is the default construction, whose candidate is made already)
                continue
            # (a recipe that passes no setting and whose default candidate could not be made, the Mamba and
            # Transformer blocks: their required weights are given by the recipe's fill right after NEW, which
            # `_required_construct` cannot see; nothing optional is passed, so it is a default construction)
            if m.get("op") == "FIT" and calls and calls[-1].get("method") == (state.fit or {}).get("name") \
                    and calls[-1].get("on", "$self") == state.name:
                calls = calls[:-1]  # (a fit method is the call itself: the state is not fitted first)
            v = (world.e_records.get(e["name"]) or {}).get("verify") or {}
            vcall = v.get("call") if isinstance(v.get("call"), dict) else {}
            given = {}
            if source == "verify form" and vcall.get("method") == m.get("name"):
                vkw = vcall.get("keywords") or []
                # (w313: the schema's form is a mapping {keyword: value}; the resolved form a list of construct values)
                for c in (_construct_list(vkw) or [] if isinstance(vkw, dict) else vkw):
                    value = _construct_as_value(c)
                    if value is not None:
                        given[value["key"]] = value
            if state.verify_call is not None:
                call = _verify_call_at_defaults(state.verify_call, m)
                _gradient_of_forward(world, state, m, call, calls)
            else:
                call = _method_call(world, state, m, calls, given)
            pair = call.pop(TENSOR_PAIR, None)
            pair_after = []
            if pair is not None and "%s.%s" % (e["name"], m.get("name")) not in world.refused:
                # (2026-12-15: a tensor method's answer read back and compared with its host form's on a twin of the
                # state, `_tensor_pair_calls`. 2026-12-15 audit: not after a call listed refused, on one column or
                # every one: there its answer does not exist and the pair's read of it broke the case, as a listed
                # CPU refusal of a tensor forward failed the CPU replay; MoEBlock's tensor methods run on every column)
                call["as"] = call.get("as") or world.fresh("y")
                pair_after = _tensor_pair_calls(world, state, m, call, calls, pair, base)
            for c in calls:
                c.pop(TENSOR_PAIR, None)  # (a tensor method called first by another rule: its pair is not stated)
            member_after = _own_member_refs(world, e, base, state, m, call, calls)
            if VERIFY_DIR_WORD in json.dumps(calls + [call]):
                # (the fifth replay: a verify call's path under the verify's own scratch directory, "{verify_dir}"
                # (core/verify_scratch.mojo VERIFY_DIR_MARK), which only the verify fills: the byte models'
                # export_checkpoint wrote to "{verify_dir}/cover2-byte-lm.json" literally, "No such file or directory")
                raise _NoCase("file", "%s.%s writes a file under the verify's scratch directory (%s), which no case "
                                      "directory replaces" % (e["name"], m.get("name"), VERIFY_DIR_WORD))
        except _NoCase as err:
            reasons.append(err)
            if not recipe and err.words not in ("no generic case", "no verify form"):
                why_recipe.append(err.words)
            continue
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as err:
            # (a recipe of a form this reading does not expect: that candidate is not made, in words; never a raise)
            reasons.append(_NoCase("other", "%s's %s is of a form the generator does not read (%s: %s)" % (
                e["name"], source, type(err).__name__, err)))
            continue
        labels = state.fixture["y_codes"] if state.codes and state.fixture else None
        trip = call.pop("_round_trip", None)
        call["expect"], undecided, numeric = method_call_expects(e, m, call, labels)
        call["expect"], undecided = _case_reading(m, call["expect"], undecided)
        after = list(member_after) + pair_after
        if trip is not None:
            # (the round trip's last call, `_round_trip_call`: the getter again, every field the same bits as its first
            # answer's; the tested call stays the case's call (meta "after" counts the calls after it))
            again, first = trip
            again["as"] = world.fresh("r")
            again["expect"] = [{"of": EVERY_FIELD, "same_as": first + "." + EVERY_FIELD}]
            after.append(again)
        for c in [call] + after:
            if c.get("on") == "$self":
                c.pop("on")
        raw = dict(base, calls=calls + [call] + after, column="gpu" if (world.e_records.get(e["name"]) or {}).get(
            "gpu_only") or ((world.e_records.get(e["name"]) or {}).get("verify") or {}).get("gpu_only")
            or state.gpu_only else "any")
        recipe_words = {"estimator record": "the schema's conformance construction and generic fit",
                        "verify lane": "a core verify lane's own calls up to its call of the method"}.get(
            source, "the schema's conformance_verify makes, construction and fit")
        if kept:
            made = ("made with the recipe's own settings %s kept (%s) and fitted from %s: a default call on a "
                    "recipe-made model" % (", ".join(sorted({str(k) for k in kept})), (why_recipe or ["no default "
                                           "construction could be made"])[0], recipe_words))
        else:
            made = ("made with its required values only (every other setting at its default) and fitted at the fit's "
                    "defaults, from %s" % recipe_words)
        raw["fixture"] = ("default settings of %s.%s: the state %s; the method called with its required inputs only; "
                          "expectations: its outputs at the defaults (present or absent, dtype, extents)%s" % (
                              e["name"], m["name"], made, _numeric_note(call["expect"])))
        if trip is not None:
            raw["fixture"] += ("; a round trip: the arrays are every field of the state's own %s answer, each under its "
                               "own name, and %s called again answers every field with the same bits"
                               % (after[-1]["method"], after[-1]["method"]))
        if pair is not None:
            raw["fixture"] += ("; its tensor operand made on an ops.Session first (a backward: the forward first on "
                               "that session, its output tensor the gradient)")
        if pair_after:
            raw["fixture"] += ("; the answered tensor read back with Session.numpy equals, element for element, the "
                               "host form %s on a twin of the state made by the same calls, on the same input"
                               % ("forward then backward" if pair.get("forward") else m.get("python_name")))
            # (the twin's make comes first, `_twin_calls`)
            if any(c.get("param") in SEED_PARAMS for c in pair_after[0]["make"]["construct"]):
                raw["fixture"] += ("; both made with one stated seed (made without one, two objects take two draws of "
                                   "the default sequence)")
        if member_after:
            raw["fixture"] += ("; the value is the bag's own estimators_ read back, the bag then fitted again with "
                               "another random_state%s, %s then answering otherwise, and %s after the set answers "
                               "the first fit's bits"
                               % ("" if member_after[0]["method"] != "predict_proba" else
                                  " on its labels rotated (each class's rows given the next class)",
                                  member_after[0]["method"], member_after[0]["method"]))
        meta = {"source": source + (RECIPE_SOURCE if kept else ""), "undecided": undecided, "numeric": numeric,
                "verify": None, "after": len(after)}
        if kept:
            meta["suffix"] = RECIPE_SUFFIX
        out.append((raw, meta))
    for one in found:
        try:
            out.append(_method_from_member(world, e, m, one))
        except _NoCase as err:
            reasons.append(err)
    # (2026-12-15 audit: a candidate every column replays comes before a GPU-only one, whatever its source; the source
    # order holds otherwise. Once inout verify calls were stated, AdamW.params_to_host took the GPU-only lane
    # identity.optim-io-capability.gpu-round-trip ahead of its every-column verify form, and the CPU column lost the
    # case it had passed (SGD's params_to_device / params_to_host had the same form already; Adam's run everywhere))
    out.sort(key=lambda c: (c[0] or {}).get("column") == "gpu")
    return out, [r for r in reasons if r.words not in ("no generic case", "no verify form")]


#: the params that hold a wrapper's inner models (beside a param of estimator kind)
WRAPPER_PARAMS = ("estimator", "estimators", "base_estimator", "steps", "transformer_list", "regressor",
                  "classifier", "final_estimator", "model")


# (2026-12-15: `_is_wrapper` / `_without_dtype`, which dropped every dtype of every answer of any class holding another
# model, are gone: a member's own answer passed on is marked "member_dtype" in the schema and `_method_expects` states
# no dtype for it, while a vote's, a bagging average's or a boost's own answer keeps its declared dtype judged)


def _gradient_of_forward(world, state, m, call, calls):
    """A backward's output gradient in the verify's own call (an array of GRAD_ARRAYS given as data) is shaped for the
    recipe's construction; the default construction's forward answers another shape. 2026-12-15, the fourth replay:
    "grad_out shape differs from the convolution output shape" (Conv1d / Conv2d, the pools), "grad_output must be a
    float32 (B, L, d_model) buffer of x's shape" (the blocks), "ReLU gradient shape differs" (BasicBlock). The forward
    is called first on the same state at its defaults (its x the backward's own x when the call gives one) and its
    first data answer is passed by reference, as `_method_call` does for a synthesized backward (w319)."""
    forward = _Manifest.method(state.entry, "forward")
    if forward is None or forward is m or not str(m.get("name", "")).startswith("backward"):
        return
    grads = [a for a in call.get("arrays") or [] if isinstance(a, dict) and a.get("key") in GRAD_ARRAYS
             and "ref" not in a]
    named = [o.get("name") for o in forward.get("outputs") or [] if o.get("kind") in ("data", None) and o.get("name")]
    if not grads or not named:
        return
    # (the backward's own forward inputs, x or another the forward reads (Embedding's ids): the forward takes them; the
    # fifth replay's Embedding.backward took a forward of the fixture's 12 ids beside its own 5, "dy has an
    # unexpected shape")
    fwd_keys = {"x", "X"} | {a.get("name") for a in forward.get("arrays") or [] if isinstance(a, dict)} | \
        {i.get("name") for i in forward.get("inputs") or [] if isinstance(i, dict)}
    own = {a["key"]: a for a in call.get("arrays") or [] if isinstance(a, dict) and a.get("key") in fwd_keys
           and a.get("key") not in GRAD_ARRAYS}
    fcall = _earlier_call(calls, state, forward.get("name")) if not own else None
    if fcall is None:
        try:
            fcall = _method_call(world, state, forward, calls)
        except _NoCase:
            return
    if own:
        fcall["arrays"] = [copy.deepcopy(own[a.get("key")]) if a.get("key") in own else a for a in fcall["arrays"]]
    fcall["as"] = world.fresh("f")
    calls.append(fcall)
    for a in grads:
        for k in [k for k in a if k != "key"]:
            del a[k]
        a["ref"] = "%s.%s" % (fcall["as"], named[0])


def _earlier_call(calls, state, method):
    """The last call of `method` on `state` among the case's calls so far (a verify lane's own forward), as a new call
    with the same operands, or None. The fifth replay: a backward that takes no x (GCNConv / SAGEConv
    backward(grad_out)) after its lane's own forward had its forward synthesized again from the fixture, whose rows went
    in as edge_index ("edge_index must be (2, E)"); its operands are the earlier call's, never invented ones."""
    earlier = next((c for c in reversed(calls) if isinstance(c, dict) and c.get("method") == method
                    and c.get("on") == state.name and "refusal" not in c), None)
    if earlier is None:
        return None
    return {k: copy.deepcopy(v) for k, v in earlier.items() if k not in ("as", "states", "expect", "note")}


def _verify_call_at_defaults(vc, m):
    """The verify form's own call of method `m` as the default-settings call: its arrays (data) and its values that
    are inputs (a required value, a data param, partial_fit's classes, a state or an earlier answer), every other
    keyword omitted."""
    params, required, _ = _method_specs(m)
    if m.get("op") == "PARTIAL_FIT":
        required = set(required) | {PARTIAL_CLASSES}  # (data of the first call, never a setting: lane w696b)
    call = {k: copy.deepcopy(v) for k, v in vc.items() if k not in ("as", "states", "expect", "note")}
    call["values"] = [copy.deepcopy(v) for v in vc.get("values") or [] if isinstance(v, dict) and (
        v.get("key") in required or v.get("key") in DATA_PARAMS or "ref" in v or "refs" in v or "from" in v)]
    call["arrays"] = copy.deepcopy(vc.get("arrays") or [])
    return call


#: a method case on a recipe-made model (its class's default construction cannot be made, or does not fit the
#: fixture): its source's words and its name's suffix
RECIPE_SOURCE = " on the recipe's model"
RECIPE_SUFFIX = "__on_recipe_model"


def _numeric_note(expects):
    words = []
    if any("rows_sum" in x for x in expects):
        words.append("each row of probabilities sums to one")
    if any("in_set" in x for x in expects):
        words.append("each prediction is one of the fitted labels")
    if any("range" in x for x in expects):
        words.append("each element in its declared range")
    return ("; " + ", ".join(words)) if words else ""


def _method_from_member(world, e, m, found):
    """The default-settings case of method `m` of estimator `e` from a hand-written member case that calls it, as
    (raw case, meta): the state the method runs on made with its required values only (the case's construction of it
    stripped as the call is); the source's own expectations carry only when every setting dropped, of the
    construction and of the call, was its default and no earlier call on that state passed a value its method does
    not require."""
    params, required, specs = _method_specs(m)
    base, calls, carried, where = _from_member_case(found, required, params, specs)
    calls = copy.deepcopy(calls)
    base = copy.deepcopy(base)
    call = calls[-1]
    on = call.get("on", "$self")
    holder = base if on == "$self" and base.get("estimator") else next(
        (c["make"] for c in calls[:-1] if isinstance(c.get("make"), dict) and c.get("as") == on), None)
    if holder is not None and holder.get("estimator"):
        kept, before, dropped = _default_construct(world, holder["estimator"], holder.get("construct") or [])
        if before:
            raise _NoCase("other", "%s's construction in %s needs estimators made first" % (e["name"], where))
        if dropped:
            carried = []
        holder["construct"] = kept
    listed = {k: v for k, v in _example_values(world, "%s.%s" % (e["name"], m.get("name"))).items()
              if "kind" in v}
    if listed:
        # (the fifth replay: a listed example of the call's value states the default call where the source's value
        # read a setting its stripped construction no longer has: BatchFeed.call's step 6 of a feed made with
        # start_step 5, "BatchFeed step or shard falls outside its retained data"; the source's expectations were
        # of its own value)
        call["values"] = [dict(listed[v["key"]]) if isinstance(v, dict) and v.get("key") in listed else v
                          for v in call.get("values") or []]
        carried = []
    entry = world.man.estimator(holder["estimator"]) if holder and holder.get("estimator") else None
    for c in calls[:-1]:
        if c.get("on", "$self") != on or not isinstance(c.get("method"), str):
            continue
        earlier = _Manifest.method(entry, c["method"]) if entry else None
        if earlier is None or _required_values(earlier, c.get("values"))[1]:
            carried = []  # (an earlier call on the state passed a setting, or is of no method this reading knows)
            break
    expects, undecided, numeric = method_call_expects(e, m, call)
    expects, undecided = _case_reading(m, expects, undecided)
    call["expect"] = expects + copy.deepcopy(carried)
    raw = {"calls": calls, "column": "any",
           "fixture": "default settings of %s.%s: the inputs of %s up to the call, the state made with its required "
                      "values only and the call with its settings omitted; expectations: the method's outputs at the "
                      "defaults%s" % (
                          e["name"], m["name"], where, "; the source case's own expectations" if carried else "")}
    raw.update(copy.deepcopy(base))
    return raw, {"source": "member case", "undecided": undecided, "numeric": numeric + (["carried"] if carried else []),
                 "verify": None}


def _existing_default_calls(manifest, member_doc, function_doc, member_case_docs, man):
    """The operations an existing case already calls with every setting at its default (the 2026-12-14 audit's count,
    exact): a function whose succeeding X case, estimator case or member case call passes no value but its required
    ones and no optional array but data; a method whose succeeding member case call passes no value but its required
    ones, or the fit of an estimator whose generic E case runs. ({paths}, {"Class.method"})."""
    functions = {f.get("path"): f for f in manifest.get("functions") or []}
    by_class = {}
    for e in manifest.get("estimators") or []:
        by_class.setdefault(man.made_class(e.get("name")), e)
    fns, methods = set(), set()

    def plain(values, arrays, params, required, specs):
        kept_values, kept_arrays, _ = _strip(values, arrays, params, required, specs)
        return len(kept_values) == len(values or []) and len(kept_arrays) == len(arrays or [])

    for x in function_doc.get("functions") or []:
        f = functions.get(x.get("function"))
        if f is None:
            continue
        params, required, specs = _function_specs(f)
        if any(not c.get("refusal") and plain(c.get("values"), c.get("arrays"), params, required, specs)
               for c in x.get("cases") or []) or any(
                plain([v for v in c.get("values") or [] if v.get("key") != c.get("estimator_key")], c.get("arrays"),
                      params, required, specs) for c in x.get("estimator_cases") or []):
            fns.add(x["function"])
    for key, found in _member_sources(member_case_docs, man, limit=1 << 30).items():
        for _lane, raw, index in found:
            c = raw["calls"][index]
            if key[0] == "fn" and key[1] in functions:
                params, required, specs = _function_specs(functions[key[1]])
                if plain(c.get("values"), c.get("arrays"), params, required, specs):
                    fns.add(key[1])
            elif key[0] == "m" and key[1] in by_class:
                m = _Manifest.method(by_class[key[1]], key[2])
                if m is not None:
                    params, required, specs = _method_specs(m)
                    if plain(c.get("values"), c.get("arrays"), params, required, specs):
                        methods.add("%s.%s" % (by_class[key[1]]["name"], key[2]))
    for e in member_doc.get("estimators") or []:
        if isinstance(e, dict) and e.get("skip") not in WHOLE_SKIPS:
            methods.add("%s.fit" % e.get("name"))
    return fns, methods


def _construction_case(world, e):
    """The estimator made with its required values only (every other parameter at its default), nothing called: the
    make is the check (version 2 `make_only`). A required value is its conformance or verify construction's (the
    schema's own valid example), else a listed example, else a plain one; a required estimator a state made by its
    default construction (then the makes are calls: the estimator's own make the last). _NoCase when one has no form
    or the library refuses the class by name (c_pending, unrouted, a named constructor's)."""
    rec = world.e_records.get(e["name"]) or {}
    if rec.get("skip") in ("c_pending", "unrouted") or e.get("constructs") or _made_by_call(world, e["name"]):
        raise _NoCase("other", "made by name only through another constructor or another call, or refused by name")
    given = _e_construct(rec.get("construct")) or []
    v = rec.get("verify") if isinstance(rec.get("verify"), dict) else {}
    if (v.get("estimator") or e["name"]) == e["name"]:
        given = given + (_e_construct(v.get("construct")) or [])
    for mk in v.get("makes") or []:
        if isinstance(mk, dict) and mk.get("estimator") == e["name"]:
            given = given + (_e_construct(mk.get("construct")) or [])
    construct, calls = _required_construct(world, e["name"], [c for c in given if "ref" not in c])
    from_recipe = {c.get("param") for c in given if isinstance(c, dict)} & {c.get("param") for c in construct}
    others = [c for c in given if isinstance(c, dict) and "ref" not in c and c.get("param") not in from_recipe]
    if e["name"] in world.recipe and from_recipe and (_non_default(world, e["name"], others) or v.get("refs")):
        # (2026-12-15: a class listed under "recipe" whose required value is the recipe's own, sized by the recipe's
        # other settings, which a default construction drops: the byte models' parameters laid out at their
        # configuration ("Byte-LM parameters has an unexpected shape"), STL's endog without its period ("period is
        # required"); its default construction alone is the listed reason, its method cases are on the recipe's model)
        raise _NoCase("other", "%s's required %s are the recipe's, sized by its other settings: %s" % (
            e["name"], ", ".join(sorted(from_recipe)), world.recipe[e["name"]]))
    by_ref = {r.get("param") for r in v.get("refs") or [] if isinstance(r, dict)}
    required_states = {p.get("name") for p in e.get("params") or [] if isinstance(p, dict) and p.get("required")
                       and _takes_state(p)}
    if e["name"] in world.recipe and by_ref & required_states:
        # (the fifth replay: a class listed under "recipe" whose required model is the recipe's own state, given by
        # reference (TreeExplainer's fitted forest): a default estimator made in its place is no such model,
        # "TreeExplainer requires a fitted built-in flat forest, decision tree or DART model" for a Ridge; its method
        # cases are on the recipe's model)
        raise _NoCase("state", "%s's required %s is the recipe's own fitted state: %s" % (
            e["name"], ", ".join(sorted(by_ref & required_states)), world.recipe[e["name"]]))
    words = ", ".join(c["param"] for c in construct) or "none"
    fixture = ("%s made with every parameter at its default (its required values: %s), nothing called: the "
               "construction is not refused" % (e["name"], words))
    if not calls:
        return {"estimator": e["name"], "construct": construct, "calls": [], "column": "any", "fixture": fixture}
    calls.append({"make": {"estimator": e["name"], "construct": construct}, "as": world.fresh("c")})
    return {"calls": calls, "column": "any", "fixture": fixture + " (its estimator values made first)"}


def _first_admitted(candidates, name, man, index):
    """The first candidate (raw case, meta) that the case rules admit (`_member_case`), named `name`, with its
    normalized record: (raw, meta, record), or (None, None, the first refusal's words) when none is admitted."""
    first = None
    for raw, meta in candidates:
        raw["name"] = name + (meta or {}).get("suffix", "")
        try:
            return raw, meta, _member_case(DEFAULT_LANE, index, raw, man, {})
        except (MemberCaseError, KeyError, TypeError, AttributeError) as err:
            # (a candidate built from a source of a form the checks do not expect is refused the same way: the next
            # one is tried, and the words are the problem when none is admitted)
            first = first or "%s: %s" % (type(err).__name__, err)
    return None, None, first


def _listed_has_case(build, op, man, index):
    """For an operation listed with a reason: the source of a default-settings case the generator now makes for it
    from a real source (a hand-written or verify-lane case's inputs, its class's recipe or default construction; never
    inputs synthesized from the schema alone, which a verify run or a file reader also takes; nor the calls of a verify
    test, which a listed function may well have), or None. Such an entry is a problem, so the list cannot rot. `build`
    returns (candidates, reasons) as `default_records`' builders do."""
    try:
        candidates, _ = build()
    except (_NoCase, KeyError, TypeError, AttributeError, ValueError, IndexError):
        return None
    real = [(raw, meta) for raw, meta in candidates
            if not str((meta or {}).get("source", "")).startswith(("inputs synthesized", TEST_CALLS_SOURCE))]
    raw, meta, _ = _first_admitted(real, _case_name("listed", op), man, index)
    return None if raw is None else meta["source"]


def default_records(manifest, member_doc, function_doc, member_case_docs, defaults, listed):
    """The M records of the lane "defaults" (the section note above): one per public function and method, normalized
    as every member case; DEFAULT_REPORT gets the problems (an operation with neither a case nor a listed reason, a
    listed name that is no operation, a generated case that breaks a case rule) and the summary lines."""
    man = _Manifest(manifest)
    tally = _Tally()
    entries = {x.get("function"): x for x in function_doc.get("functions") or [] if isinstance(x, dict)}
    e_records = {e.get("name"): e for e in member_doc.get("estimators") or [] if isinstance(e, dict)}
    fixtures = member_doc.get("fixtures") or {}
    found = _member_sources(member_case_docs, man)
    records, names = [], set()

    v_lanes = {}
    for lane in member_doc.get("verify_lanes") or []:
        # (an estimator lane of the core verify's own lanes: its resolved verify form, by the class that builds it; a
        # FUNCTION lane, "function", is no state's; nor, lane w1031, a lane whose calls join a listening peer: no case has
        # one, and a call made without it is another call: SGD.leave's default case is refused "leave() without join()")
        v = lane.get("verify") if isinstance(lane, dict) and "function" not in lane else None
        if isinstance(v, dict) and isinstance(v.get("estimator"), str) and isinstance(v.get("calls"), list) \
                and not (v.get("peer") or {}).get("listens"):
            v_lanes.setdefault(v["estimator"], []).append(v)
    world = _World(man, e_records, fixtures, listed, v_lanes, _function_tests(member_doc.get("verify_lanes")))
    # (the operations an existing case already calls at their defaults: the summary's first line, and a listed one of
    # them is a problem)
    before_fns, before_methods = _existing_default_calls(manifest, member_doc, function_doc, member_case_docs, man)

    def add(build, kind, op, name):
        """The first admitted candidate of operation `op` as its record: (the problem's words when every candidate
        breaks a case rule or building them fails, else None; the _NoCase reasons met). `build`: a function
        returning (candidates, reasons)."""
        try:
            candidates, reasons = build()
            candidates = list(candidates)
        except (KeyError, TypeError, AttributeError, ValueError, IndexError) as err:
            return ("DEFAULT-CASE %s %s: building its case failed (a source of a form the generator does not read): "
                    "%s: %s" % (kind[:-1], op, type(err).__name__, err)), []
        if not candidates:
            return None, reasons
        refused = listed.get("refused", {}).get(op)
        if isinstance(refused, dict):
            # (2026-12-15: refused on one column only, {"contains", "column"}: a device op a CPU-only install refuses
            # in its own words ("this build has no device-resident parameter entries (a CPU-only install)"); served,
            # and its answer judged, on every other column)
            for raw, meta in candidates:
                # (the case's own call: the last, or the last before a round trip's getter call, meta "after")
                raw["calls"][-1 - meta.get("after", 0)]["refusal"] = {"contains": refused["contains"],
                                                                      "column": refused["column"]}
                meta["source"] += " (refused by design on %s)" % refused["column"]
                raw["fixture"] += "; refused by design on the %s column: the refusal is expected there" % (
                    refused["column"])
        elif refused is not None:
            # (its defaults refuse it by design, as listed: the call expects that refusal, no answer)
            for raw, meta in candidates:
                # (a round trip's getter call after it has nothing to compare: dropped, meta "after" 0)
                if meta.get("after"):
                    del raw["calls"][-meta["after"]:]
                    meta["after"] = 0
                raw["calls"][-1]["refusal"] = {"contains": refused}
                raw["calls"][-1]["expect"] = []
                meta["numeric"], meta["undecided"], meta["source"] = [], [], meta["source"] + " (refused by design)"
                raw["fixture"] += "; its defaults refuse it by design: the refusal is expected"
        if name in names:
            name = "%s_%d" % (name, len(records))
        names.add(name)
        for raw, _meta in candidates:
            _own_case_dir(raw, name)
        raw, meta, record = _first_admitted(candidates, name, man, len(records))
        if raw is None:
            return ("DEFAULT-CASE %s %s: every generated case (%d) breaks a case rule; the first: %s" % (
                kind[:-1], op, len(candidates), record)), reasons
        records.append(record)
        tally.ops[kind][op] = ("case", meta["source"])
        tally.count(raw, meta)
        return None, reasons

    def no_case(kind, op, problem, reasons, stated=None):
        """An operation with no case: listed with a real reason (`stated`: the schema's own sentence why, its
        verify_none; else the first reason of a real kind met building it: a file, a state made by another call, a
        callback), else a problem."""
        real = [r for r in reasons if r.kind != "other"]
        if stated:
            tally.ops[kind][op] = ("listed", stated)
        elif real:
            tally.ops[kind][op] = ("listed", real[0].words, real[0].kind)  # (its kind as met, not read from words)
        else:
            text = problem or ("DEFAULT-CASE %s %s: no default-settings case could be made (%s) and "
                               "capi/tests/default_cases_listed.json gives no reason" % (
                                   kind[:-1], op, reasons[0].words if reasons else "no source and no schema form"))
            tally.problems.append(text)
            tally.ops[kind][op] = ("problem", text)

    for f in manifest.get("functions") or []:
        path = f.get("path")
        entry = entries.get(path)
        if path in listed["functions"]:
            tally.ops["functions"][path] = ("listed", listed["functions"][path])
            stale = _listed_has_case(lambda: _function_candidates(world, f, entry, found.get(("fn", path)), defaults),
                                     path, man, len(records))
            if stale or path in before_fns:
                tally.problems.append("DEFAULT-CASE listed function %s now has a default-settings case (%s): delete "
                                      "its entry" % (path, stale or "a hand-written case calls it at its defaults"))
            continue
        if f.get("c_pending") or (entry is not None and entry.get("skip") == "c_pending"):
            tally.ops["functions"][path] = ("listed", "c_pending: the library refuses it by name")
            continue
        if entry is not None and entry.get("twice") is False:
            tally.ops["functions"][path] = ("listed", "process state (the schema's process_state): a default call "
                                                      "changes the process for every later case")
            continue
        problem, reasons = add(lambda: _function_candidates(world, f, entry, found.get(("fn", path)), defaults),
                               "functions", path, _case_name("fn", path))
        if path not in tally.ops["functions"]:
            no_case("functions", path, problem, reasons)
    seen = set()
    for e in manifest.get("estimators") or []:
        name = e.get("name")
        if name in seen:
            continue
        seen.add(name)
        e_rec = e_records.get(name)
        for m in e.get("methods") or []:
            op = "%s.%s" % (name, m.get("name"))
            if op in listed["methods"]:
                tally.ops["methods"][op] = ("listed", listed["methods"][op])
                stale = _listed_has_case(lambda: _method_candidates(
                    world, e, m, found.get(("m", man.made_class(name), m.get("name")), ())), op, man, len(records))
                if stale or op in before_methods:
                    tally.problems.append("DEFAULT-CASE listed method %s now has a default-settings case (%s): delete "
                                          "its entry" % (op, stale or "a hand-written case calls it at its defaults"))
                continue
            if e.get("constructs") and e.get("constructs") != name:
                tally.ops["methods"][op] = ("listed", "a named constructor of %s: its methods are %s's"
                                            % (e["constructs"], e["constructs"]))
                continue
            if m.get("c_pending") or e.get("c_pending"):
                tally.ops["methods"][op] = ("listed", "c_pending: the library refuses it by name")
                continue
            problem, reasons = add(
                lambda: _method_candidates(world, e, m, found.get(("m", man.made_class(name), m.get("name")), ())),
                "methods", op, _case_name("m", name, m.get("name") or ""))
            if op not in tally.ops["methods"]:
                # (no case: the schema's own sentence why its class has no verify lane, when it gives one, is the
                # reason; else a real reason met building it; else a problem)
                no_case("methods", op, problem, reasons, (e_rec or {}).get("verify_none"))
        # the construction at its defaults, on its own, only for a class no method case above makes by its default
        # construction (that case makes it the same way and calls it too)
        if any(v[0] == "case" and RECIPE_SOURCE not in v[1] and v[1] != "member case"
               for op, v in tally.ops["methods"].items() if op.startswith(name + ".")):
            tally.constructions["made by a method case"] += 1
            continue
        try:
            made = _construction_case(world, e)
        except _NoCase as err:
            made = None
            tally.constructions["not made"] += 1
            tally.not_made.append("%s: %s" % (name, err.words))
        refused_make = listed.get("refused", {}).get(name)
        if made is not None and refused_make is not None:
            # (w316: a class whose default construction is refused by design, as the mirrored API refuses it: Upsample
            # with neither size nor scale_factor, as torch's nn.Upsample. Its case expects that refusal of the make:
            # the case-level refusal, which member_cases_run.h `mc_run_case` checks for the case's estimator)
            # (lane w720: a class whose estimator values are made first, LambdaLR over its optimizer: its own make is the
            # case's last call, `_construction_case`, and carries the refusal)
            (made if made.get("estimator") is not None else made["calls"][-1])["refusal"] = {"contains": refused_make}
            made["fixture"] += "; its default construction is refused by design: the refusal is expected"
        if made is not None:
            cname = _case_name("e", name)
            raw, _, record = _first_admitted([(made, {})], cname if cname not in names else cname + "_e", man,
                                             len(records))
            names.add(raw["name"] if raw is not None else cname)
            if raw is None:
                tally.problems.append("DEFAULT-CASE construction %s: the generated case breaks a case rule: %s"
                                      % (name, record))
            else:
                records.append(record)
                tally.constructions["made"] += 1
    # every operation has a case or a listed reason; every listed name is an operation
    functions = {f.get("path") for f in manifest.get("functions") or []}
    methods = {"%s.%s" % (e.get("name"), m.get("name")) for e in manifest.get("estimators") or []
               for m in e.get("methods") or []}
    for path in sorted(functions - set(tally.ops["functions"])):
        tally.problems.append("DEFAULT-CASE function %s: no default-settings case could be made and "
                              "capi/tests/default_cases_listed.json gives no reason" % path)
    for op in sorted(methods - set(tally.ops["methods"])):
        tally.problems.append("DEFAULT-CASE method %s: no default-settings case could be made and "
                              "capi/tests/default_cases_listed.json gives no reason" % op)
    for path in sorted(set(listed["functions"]) - functions):
        tally.problems.append("DEFAULT-CASE listed function %s is no public function: delete its entry" % path)
    for op in sorted(set(listed["methods"]) - methods):
        tally.problems.append("DEFAULT-CASE listed method %s is no public method: delete its entry" % op)
    for op in sorted(set(listed.get("refused", {})) - functions - methods - {e.get("name") for e in
                                                                              manifest.get("estimators") or []}):
        tally.problems.append("DEFAULT-CASE listed refusal %s is no public operation: delete its entry" % op)
    classes = {e.get("name") for e in manifest.get("estimators") or []}
    for op in sorted(set(listed.get("examples", {})) - functions - methods - classes):
        tally.problems.append("DEFAULT-CASE listed example %s is no public operation or class: delete its entry" % op)
    for cls in sorted(listed.get("recipe", {})):
        # (a class listed for its recipe must have a method case on the recipe's model: else the entry is stale; a
        # "Class.method" entry, that method's case)
        if cls not in classes and cls not in methods:
            tally.problems.append("DEFAULT-CASE listed recipe %s is no public class or method: delete its entry" % cls)
        elif not any(v[0] == "case" and RECIPE_SOURCE in v[1] for op, v in tally.ops["methods"].items()
                     if op == cls or op.startswith(cls + ".")):
            tally.problems.append("DEFAULT-CASE listed recipe %s: no method case keeps a recipe setting (its recipe "
                                  "is its default construction, or no case is made): delete its entry" % cls)
    lines = []
    lines.append("before these cases (the hand-written and verify-lane cases): functions %d of %d and methods %d of "
                 "%d are called with every setting at its default; without one: functions %d, methods %d" % (
                     len(before_fns & functions), len(functions), len(before_methods & methods), len(methods),
                     len(functions - before_fns), len(methods - before_methods)))
    for kind, total in (("functions", functions), ("methods", methods)):
        ops = tally.ops[kind]
        cases = [v for v in ops.values() if v[0] == "case"]
        by_source = {}
        for _, source in cases:
            by_source[source] = by_source.get(source, 0) + 1
        by_reason = {k: 0 for k in REASON_KINDS}
        for v in ops.values():
            if v[0] == "listed":
                by_reason[v[2] if len(v) > 2 and v[2] in by_reason else _reason_kind(v[1])] += 1
        lines.append("default-settings cases: %s %d with a case (%s); %d listed with a reason (%s); %d of %d without "
                     "either" % (kind, len(cases), ", ".join("%s %d" % kv for kv in sorted(by_source.items())) or "none",
                                 sum(by_reason.values()), ", ".join("%s %d" % kv for kv in by_reason.items()),
                                 sum(1 for v in ops.values() if v[0] == "problem") + len(total - set(ops)), len(total)))
    method_cases = [(op, v[1]) for op, v in tally.ops["methods"].items() if v[0] == "case"]
    on_recipe = [op for op, source in method_cases if RECIPE_SOURCE in source]
    by_design = [op for op, source in method_cases if "(refused by design)" in source]
    lines.append("default-settings method cases by construction: default construction and default call %d; default "
                 "call on a recipe-made model %d (classes: %s; named *%s); refused by design %d" % (
                     len(method_cases) - len(on_recipe) - len([op for op in by_design if op not in on_recipe]),
                     len(on_recipe), ", ".join(sorted({op.rsplit(".", 1)[0] for op in on_recipe})) or "none",
                     RECIPE_SUFFIX, len(by_design)))
    lines.append("default-settings constructions (an estimator made with its required values only): %s" % ", ".join(
        "%s %d" % kv for kv in tally.constructions.items()))
    lines.append("default-settings expectations: %s" % ", ".join("%s %d" % kv for kv in tally.expect.items()))
    lines.append("default-settings outputs not checked: %s" % "; ".join(
        "%d: %s" % (n, UNDECIDED[w]) for w, n in tally.undecided.items()))
    lines.append("default-settings numerical expectations: %s" % ", ".join(
        "%s %d (%s)" % (k, tally.numeric[k], DEFAULT_NUMERIC[k]) for k in DEFAULT_NUMERIC))
    lines.append("default-settings cases with a verify test of the same inputs: %d" % len(tally.verify_joined))
    DEFAULT_REPORT.clear()
    DEFAULT_REPORT.update({"problems": tally.problems, "lines": lines, "verify_joined": tally.verify_joined,
                           "ops": tally.ops, "not_made": tally.not_made})
    return records


#: the words that tell a listed reason's kind (REASON_KINDS), in this order
REASON_WORDS = (("alias", ("its methods are",)),  # (a named constructor's methods: its class's, each with its case)
                # (a value the member case form has no word for: the C runner would gain the word first)
                ("case word", ("has no word for",)),
                ("verify run", ("verify run", "verify lanes", "verify's", "a verify lane")),
                ("file", ("file", "path", "on disk", "checkpoint", "directory", "reads the", "writes ")),
                ("processes", ("process", "network", "peer", "worker", "thread")),
                ("gpu", ("gpu", "device")),
                ("callback", ("callback", "callable")),
                ("state", ("state", "made by", "handle", "fitted", "a model", "named constructor", "is made from",
                           "specification", "read only by")))


def _reason_kind(text):
    """The kind of a listed reason (REASON_KINDS) by its words."""
    t = (text or "").lower()
    for kind, words in REASON_WORDS:
        if any(w in t for w in words):
            return kind
    return "other"


def main(argv=None):
    """The check of the index against its parts, or the whole text (module note)."""
    ap = argparse.ArgumentParser(description="the conformance cases: the index against its parts")
    ap.add_argument("--cases", type=Path, default=CASES, help="another index, or a whole case file")
    ap.add_argument("--text", action="store_true", help="write the whole, one text, to stdout")
    args = ap.parse_args(argv)
    try:
        text = read_cases_text(args.cases)
        if args.text:
            sys.stdout.buffer.write(text.encode("utf-8"))
            return 0
        cases = read_cases(text)
        _head, parts, runs = index_of(args.cases.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as e:
        print("conformance_cases: %s" % e)
        return 1
    stray = sorted(p.name for p in args.cases.parent.glob("*" + PART_SUFFIX)
                   if parts and p.name != args.cases.name and p.name[:-len(PART_SUFFIX)] not in parts)
    for name in stray:
        print("conformance_cases: %s is in no line of the index: run python3 tools/ops/gen_function_schema.py" % name)
    largest = max(parts, key=lambda part: parts[part][1], default="none")
    print("conformance_cases: %d parts, %d runs, %s; the largest part %s, %d of %d bytes; %d not in the index"
          % (len(parts), len(runs), ", ".join("%s %d" % (k, (cases[k] is not None) if k == "F" else len(cases[k]))
                                              for k in KINDS),
             largest, parts.get(largest, (0, 0))[1], PART_BYTES_MAX, len(stray)))
    return 1 if stray else 0


if __name__ == "__main__":
    sys.exit(main())
