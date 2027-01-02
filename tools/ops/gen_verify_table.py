#!/usr/bin/env python3
"""THE CORE VERIFY'S TABLE (lane CORE-VERIFY, 2026-12-06): the verify's index and unit tables (data files beside the
packaged models since lane w591, 2026-12-21; below, TABLES) from the conformance cases and the recorded references.

The core verify (core/core_verify.mojo) runs one LANE per served estimator and one per public function with a
succeeding conformance case, on the library's own column, takes each lane's digest by the core's digest and compares
it with the lane's ONE recorded reference (in `identical` mode the same digest on every column). This generator writes
everything the core needs for that, as data the core reads at run time (never compiled into a library: lane w591):

  lanes       from capi/tests/conformance.d' member records (E, V, F; tools/ops/gen_member_schema.py: each
              estimator's conformance case, its fixture, construct values, fit form, fit keywords; lane VERIFY-COVER:
              an estimator the generic case cannot run has its own lane in the entry's "verify", from its schema's
              `conformance_verify`: earlier makes and references, the estimator that reads a specification, a grid,
              a fit or none, one call, or in "verify_none" the one sentence why it has no lane) and its function
              records (X; tools/ops/gen_function_schema.py: each function's first succeeding case, its values and
              arrays as data)
  references  core/verify_references/<unit>.json: one digest per lane ("estimator:<Class>" / "function:<path>"), ONE
              FILE PER UNIT of the tables (lane verify-parts, 2026-12-09: a record of unit A rewrites A's file only,
              so a changed family never makes another unit's references stale); core/verify_references.json is their
              merged view, written here (the release tools read its "lanes" and "recorded"; never a source, never
              edited by hand); a lane without a reference is OWED in the verify, never a pass. The first plain run
              on a tree with only the merged file writes the unit files from it (--check refuses that tree)
  coverage    one row per estimator and function of the manifest capi/mojolearn_api.json: whether it has a lane, a
              fixture, a digest and a recorded reference, and why not; and (lane verify-cover2) the lanes that EXECUTE
              it, read from each lane's source (its makes, calls, named constructors and the states they answer), in
              the index (VERIFY_COVERAGE_BY) and in core/verify_coverage.tsv (tools/ops/check_verify_coverage.py)

    python3 tools/ops/gen_verify_table.py                       write the verify's tables (below, TABLES)
    python3 tools/ops/gen_verify_table.py --check               rc 1 when the file differs from what the inputs give
    python3 tools/ops/gen_verify_table.py --record REPORT...    record the references from verify reports (below;
                                                                one per unit of a column run in parts, or the merged
                                                                core-verify.json), then write the table: only the
                                                                reference files of the units the reports cover change
    python3 tools/ops/gen_verify_table.py --record REPORT --new-version --explained FILE
                                                                the same, also over lanes whose digest DIFFERS (a new
                                                                version whose bits changed: every column together);
                                                                FILE names every differing lane whose change is
                                                                explained (one lane name a line, '#' comments): a
                                                                differing lane it does not name refuses the record

THE REPORT is the core verify's evidence document (lane verify-in-core: `verify --json-out` of any adapter, written by
tools/ops/core_verify_column.sh as core-verify.json; format mojolearn.core-verify-evidence.v1, its provenance's
device_code / vendor / mode_code / schema_hash and its cells), or the C smoke's output (capi/tests/smoke_verify.h,
part `verify` of capi/tests/capi_smoke.c), saved to a file: its lines

    capi_smoke: verify column device <d> vendor <v> mode <m> schema <hash>
    capi_smoke: verify lane <name> kind <k> outcome <word> digest <hex|-> expected <hex|->

RECORDING RULES (AGENTS.md "Identity and bits"; "The CPU column is required"): a reference is recorded only from an
`identical` library (mode 1) of the CPU column (device 1: the CPU column is recorded first and every GPU column is then
checked against it), only from a report of this schema, and never from a failing column to make it pass: a lane that
reports DIFFERS refuses the whole record unless --new-version says the version's bits changed on purpose (then the CPU
column's digests are the new references, and every GPU column must match them in the release's one verification).
A report in which a lane's ANSWER is WRONG (2026-12-14: its outputs against its case's stated expectations, judged in
the same fit) refuses the whole record, with no override: a wrong answer's digest is never a reference.
--new-version takes --explained FILE (audit fix-verify, 2026-12-10): the differing lanes whose change is EXPLAINED (a
named commit that changed the lane's inputs, its digest definition or its algorithm on purpose); a differing lane the
file does not name is a suspected regression and refuses the whole record, so an unexplained difference is never
recorded as a reference.
TWO CPU ARCHITECTURES (audit w525a; AGENTS.md "Two CPU architectures at the release"): the CPU column the references
come from is the x86-64 Linux one (tools/ops/release_targets.py REFERENCE_COLUMN). A report that says it ran on another
machine (the column tool's document's `machine`) is refused: the Arm CPU column records no references, and a lane whose
Arm digest differs from the x86 reference is a bug to fix in code.
A lane that was REFUSED or NOT_ON_COLUMN records nothing (it stays OWED; listed). Never edit
core/verify_references.json by hand.
GPU-ONLY LANES (2026-12-18, the 0.9.1 release: 58 lanes whose kernels exist on a GPU only are NOT_ON_COLUMN on the CPU
column, so no CPU report can ever record them; every GPU column then ended NO REFERENCE and `python -m mojolearn
verify` on a GPU said so to a user): --record-gpu-only REPORT REPORT [...] records the references of the `gpu_only`
lanes, and of no other lane, from the `identical` GPU columns of AT LEAST TWO VENDORS that report the same digest for
every such lane. A lane two columns disagree on, a lane answered WRONG, DIFFERS, REFUSED or UNSTABLE on any column,
or any other lane of those reports that is not MATCHED refuses the whole record: a cross-vendor disagreement is a bug
to fix in code, never a reference. The CPU column is still recorded first, from the CPU report, for every lane it runs.

TABLES (sub-lane split-verify, 2026-12-08: the verify untangled by unit of the split C library; lane w591, 2026-12-21:
the index and the tables are DATA read at run time, AGENTS.md part 5 "Compilation and verification are untangled"):
  python_capi/mojolearn_capi/models/verify_index.rows
                                 the INDEX (tools/ops/verify_data.py, read by core/verify_data.mojo in the front at the
                                 first verify call): names, kinds, each lane's table and number in it, its reference,
                                 an estimator lane's family, rider owner and quick word, the coverage listing, the
                                 conformance fixtures and each table file's sha256 (no lane, no family)
  python_capi/mojolearn_capi/models/verify_table_<unit>.rows
                                 ONE TABLE PER UNIT of tools/ops/capi_units.json that holds families or function
                                 tables: the lanes of that unit's families and entry tables (a lane no unit names goes
                                 to FALLBACK_UNIT), without references, PACKED (lane w55-fn-verify-tables, 2026-12-13:
                                 one packed row a lane, tools/ops/packed_rows.py, made of the lane's statements
                                 `lane_lines`), and the names its lanes reach (the verify row key's reach). Shipped in
                                 every package beside the packaged models (tools/ops/capi_wheel.py PACKAGE_DATA); never
                                 compiled: a test added, edited or recorded rebuilds no library and makes no native
                                 check stale. (Were core/verify_table.mojo, core/verify_table_<unit>.mojo,
                                 core/verify_fixtures.mojo, core/verify_lanes.mojo and its split form, compiled into
                                 the front and every family unit: RETIRED_MOJO, removed when found.)
  core/verify_lane_decode.mojo   the ONE decoder of a lane's row (front only), generated from the same record layout
                                 as the rows (core/verify_types.mojo through packed_rows.Layout): code, which changes
                                 with the verify's record layout only, never with a test
  core/verify_coverage.tsv       lane verify-cover2: per estimator and function, the lanes that execute it and their
                                 arms (read by tools/ops/check_verify_coverage.py; data, not compiled)
  core/verify_expectations.tsv   (2026-12-14) per lane, what its run judges beside its digest: its case's stated
                                 values, structure or refusal words, (2026-12-15) the structure and declared
                                 properties the schema implies for its own call (`schema_expectations`), or none and
                                 why, and whether its expectations are independent of this library
                                 (`expectations_tsv_text`; data, not compiled)
  core/verify_inherited.tsv      (lane w1473) per test of a function whose answer is a program (the schema's "composed"),
                                 whether its bits on a GPU column follow from other tests', and from which, or what is
                                 missing (`inherited_tsv_text`; data of the release's tools, not compiled)
--check compares every one of them, and refuses a table file of a unit the map no longer has and a retired .mojo
table still in the tree.

THE TESTS' OWN WORDS FIRST (lane w939, 2026-12-26): before anything is written, every verify test file is read for what the
product would refuse or nobody derived (tools/ops/check_verify_test_words.py: its CHECKS; a pool of one process a core, a
file a unit), and a refused test stops the generation with its name and what is wrong.

The rest is serial by nature: three JSON files and the unit map read once and a few dozen text files written, about a second in
all; a worker process would pay more in start-up and in reading the same JSON than the one table it writes.
"""
import argparse
import datetime
import hashlib
import subprocess
import importlib.util
import json
import math
import re
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"  # the Mojo import root (2026-12-09): every source, reference and generated table is under it
# lane cases-one (2026-12-10; json-compact-PLAN-B step 3b): the one case file, whose F, E, S, V records are the member
# conformance document and whose X records the function one (tools/ops/conformance_cases.py `read_cases` and
# `documents`: the exact inverse of its writer, so the same records and values as the two JSON files it replaced,
# capi/tests/conformance.json and function_conformance.json; the tables come out byte for byte the same)
CASES = SRC / "capi" / "tests" / "conformance.d" / "case_index.cases"  # (the index; `read_cases_file` reads the parts)
MANIFEST = SRC / "capi" / "mojolearn_api.json"
#: audit w513a: the internal estimators' manifest entries (tools/ops/gen_member_schema.py `internal_text`; `table_text`)
INTERNAL = SRC / "capi" / "tests" / "internal_estimators.json"
RUNTIME_FUNCTIONS = SRC / "core" / "schema" / "functions" / "runtime.json"
DIAGNOSTICS_FUNCTIONS = SRC / "core" / "schema" / "functions" / "diagnostics.json"  # lane w513 (`function_lanes`)
REFERENCES = SRC / "core" / "verify_references.json"  # the merged view (derived; lane verify-parts)
REFERENCES_DIR = SRC / "core" / "verify_references"  # one file per unit: the references themselves
# sub-lane split-verify (2026-12-08): THE VERIFY BY UNIT; lane w591 (2026-12-21): AS DATA. INDEX_DATA is the index
# (names, kinds, each lane's table and number in it, its reference, its estimator family, the coverage listing, the
# fixtures: no lane); the lanes are written ONE TABLE PER UNIT of the split C library's map (UNITS: the lanes of that
# unit's families and function tables), each a data file the front reads at run time (core/verify_data.mojo). No unit
# answers a verify ask any more and nothing of the verify's tables is compiled.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import function_schema_file  # noqa: E402  (tools/ops: a function schema file's "shared" words)
import opt_in_units  # noqa: E402  (tools/ops: the units a test enters only by a parameter's value)
import program_compositions as PC  # noqa: E402  (tools/ops, lane w1473: which tests of a composed function follow from others)
import verify_data as VD  # noqa: E402  (tools/ops: the one reader and writer of the format)
import check_verify_test_words as TW  # noqa: E402  (tools/ops, lane w939: what a test's own words show to be wrong)
import verify_files as VF  # noqa: E402  (tools/ops, lane w1035: what a test may state of a file it wrote and of a digest)
import verify_relations as VR  # noqa: E402  (tools/ops, lane w1035: the relations a test may state of a drawn answer)
INDEX_DATA = VD.MODELS / VD.INDEX_NAME
UNITS = REPO / "tools" / "ops" / "capi_units.json"
#: the generated .mojo forms the data files replaced (lane w591): removed by the plain run when found, refused by --check
RETIRED_MOJO = (SRC / "core" / "verify_table.mojo", SRC / "core" / "verify_fixtures.mojo",
                SRC / "core" / "verify_lanes.mojo", SRC / "capi" / "split" / "front" / "core" / "verify_lanes.mojo")
RETIRED_TABLE_GLOB = "verify_table_*.mojo"  # under SRC / "core"
#: THE SEAL (audit w591a, 2026-12-21; Andrew: "a person who rewrites a table and its header checksum cannot also
#: rewrite [it] without changing the sealed release"): core/verify_seal.mojo, one comptime word compiled into the
#: FRONT (imported by core/verify_data.mojo only): "unsealed" in development, the sha256 of the index's body in a
#: release. The index lists every table's sha256, so the one word anchors every data file. Written with the index's
#: sha256 by `--seal` (tools/release_tool/freeze.py step_freeze_version, at the freeze only); every other run keeps a
#: seal that still equals the index's sha256 and writes "unsealed" otherwise (the first verify edit after a release),
#: so a verify edit in development never needs a release step. tools/ops/capi_split.py keys the front without this
#: module (KEY_SEAL_MODULE, with the version literal's proof): the word changes no unit's key and no verify row's.
SEAL_MODULE = SRC / "core" / "verify_seal.mojo"
SEAL_UNSEALED = "unsealed"
_SEAL_LINE = re.compile(r'^comptime VERIFY_DATA_SEAL: StaticString = "([0-9a-f]{64}|unsealed)"$', re.M)


def seal_text(index_sha, seal):
    """core/verify_seal.mojo for the index whose body's sha256 is INDEX_SHA (SEAL_MODULE note)."""
    current = None
    if SEAL_MODULE.is_file():
        m = _SEAL_LINE.search(SEAL_MODULE.read_text())
        current = m.group(1) if m else None
    word = index_sha if seal or current == index_sha else SEAL_UNSEALED
    return "\n".join([
        "# SPDX-License-Identifier: Apache-2.0",
        "# GENERATED by tools/ops/gen_verify_table.py (with --seal at a release's freeze only); do not edit.",
        '"""THE SEAL OF THE VERIFY\'S DATA FILES (audit w591a; tools/ops/gen_verify_table.py SEAL_MODULE): "unsealed"',
        "in development, in a release the sha256 of the body of the index it ships (python_capi/mojolearn_capi/models/",
        "verify_index.rows), which lists every table's sha256. Imported by core/verify_data.mojo ONLY (the front's verify",
        "reader): verify refuses, in words naming both, an index that is not the sealed one; unsealed tables are",
        'reported as development tables. One word, no state."""',
        "",
        'comptime VERIFY_DATA_SEAL: StaticString = "%s"' % word,
        ""])


FUNCTION_SCHEMA_DIR = SRC / "core" / "schema" / "functions"
#: a function rows file's tables (tools/ops/capi_split.py TABLES_RE)
ROUTE_TABLES_RE = re.compile(r'^comptime FN_\w+_ROUTE_TABLES\s*=\s*"([^"]*)"', re.M)
#: the unit that runs a lane no unit's families or tables name (the front's own function tables, an estimator of no
#: routed family): any unit can run any lane (its nested states and calls route to their own units), so this only
#: decides which unit compiles the lane's statements
FALLBACK_UNIT = "evidence"
#: index words: a lane's table and its number in that table (tools/ops/verify_data.py `place_word`, TABLE_DIGITS and
#: AT_DIGITS); its reference (64 characters, all '-' when OWED); an estimator lane's family (3 digits, '---' none or a
#: function lane)
REFERENCE_WIDTH = 64
FAMILY_WIDTH = 3
#: lane w520-v1 (B3): a rider's owner, the lane number (5 digits) of the lane whose fit its call reads, '-----' none
OWNER_WIDTH = 5

#: the core's dtype codes of a function case array (capi/mojolearn_core.h MOJOLEARN_DTYPE_*; core/member_abi.mojo)
DTYPE_CODES = {"F32": 0, "F64": 1, "I32": 2, "I64": 3, "U8": 4, "TEXT": 5, "BF16": 7, "U32": 9, "I8": 10, "C64": 11,
               "C128": 12, "F16": 6,
               "BOOL": 16,  # (audit doors-data J: MOJOLEARN_DTYPE_BOOL, one byte 0 / 1)
               # lane w484: MOJOLEARN_DTYPE_I16 / _U16 (a function lane's narrow integer labels, widened by the core)
               "I16": 17, "U16": 18,
               # audit w653a: MOJOLEARN_DTYPE_U64 (core/member_dtypes.mojo MEMBER_U64), a uint64 array or answer (cumsum /
               # cumprod of an unsigned array answer uint64, numpy's rule): judged by its values read as float64
               "U64": 19}
#: struct formats of one element (a complex array's data is its (re, im) parts: one part each)
DTYPE_PACK = {"F32": "<f", "F64": "<d", "I32": "<i", "I64": "<q", "U8": "<B", "BF16": "<H", "U32": "<I", "I8": "<b",
              "C64": "<f", "C128": "<d", "F16": "<e", "BOOL": "<B", "I16": "<h", "U16": "<H", "U64": "<Q"}
DTYPE_PARTS = {"C64": 2, "C128": 2}

#: the runtime functions whose answer DESCRIBES THE LIBRARY (its column, mode, vendor, host, profile or this process's
#: activity record) rather than computing on their inputs: their bits differ by column by design, so the verify has no
#: lane for them (every other function of core/schema/functions/runtime.json, check_verdict, computes on its inputs)
#: (lane wire-gen, misc-b W6: digest computes the same bits on every column from its input array, so it has a lane;
#: check and recipe are process_state and get none, the reason recorded)
#: (lane w520-d1a, plan NO_DUPLICATES T7: numeric_mode has the lane linalg.numeric_mode had, its second name, deleted:
#: an identical library answers 'identical' on every column, so its bits are the same on every device; vendor, gpu_arch
#: and the rest still describe the column and get none)
#: (lane w863: set_numeric_mode answers the previous default, which is a C library's one mode, and
#: numeric_profile_measured rows of a table compiled into every library: the same bits on every identical library, so
#: each has the lane of its first case. linalg.profile was listed here as well, as naming the library's column: its
#: fields name the build's mode only, and has_bf16 is 1 in the fast Apple GPU library alone, so it has a lane too. The
#: rest are run by core/schema/verify_lanes.d/coverage_w863.json, which judges what does not depend on the column)
RUNTIME_COMPUTES = {"check_verdict", "digest", "numeric_mode", "set_numeric_mode", "numeric_profile_measured"}

#: the estimator conformance skip kinds that are whole skips (tools/ops/gen_member_schema.py WHOLE_SKIPS), and why each
#: has no verify lane
SKIP_WHY = {"c_pending": "the C path does not serve it yet (c_pending): refused by name",
            "unrouted": "its family has no route in the core yet (unrouted): refused by name",
            "spec": "a specification value with no fit (a scorer, a splitter, a kernel object)",
            "nested": "a meta-estimator made from nested estimator handles: no generic fixture fit (its own smoke)",
            "own_smoke": "no generic fixture fit (no fit method, or a required value the conformance case cannot give)"}


def member_schema():
    """tools/ops/gen_member_schema.py (its FIXTURES and FIT_FORMS codes), loaded once as tools/ops/gen_function_schema.py
    loads it."""
    found = sys.modules.get("gen_member_schema")
    if found is not None:
        return found
    spec = importlib.util.spec_from_file_location("gen_member_schema",
                                                  Path(__file__).resolve().parent / "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen_member_schema"] = module
    spec.loader.exec_module(module)
    return module


def load_conformance(path=None):
    """(member conformance document, function conformance document) from the case file (CASES by default), as
    tools/ops/conformance_cases.py `documents` gives them: the member one's "schema_hash", "fixtures", "estimators",
    "verify_lanes", "split_outputs", the function one's "schema_hash", "functions" (lane cases-one, 2026-12-10). The
    module is loaded once, by path, as tools/ops/gen_function_schema.py loads it."""
    found = sys.modules.get("conformance_cases")
    if found is None:
        spec = importlib.util.spec_from_file_location("conformance_cases",
                                                      Path(__file__).resolve().parent / "conformance_cases.py")
        found = importlib.util.module_from_spec(spec)
        sys.modules["conformance_cases"] = found
        spec.loader.exec_module(found)
    cases = found.read_cases_file(path or CASES)
    member, function = found.documents(cases)
    # 2026-12-15: the M records (the member cases, normalized), the source of the estimator lanes' expected answers
    # (`join_member_cases`); `documents` keeps the two documents the case file was written from
    member["member_cases"] = cases["M"]
    return member, function


class TableError(Exception):
    pass


def _tool(name):
    """A tool module of this directory, loaded once by path (as `member_schema`)."""
    found = sys.modules.get(name)
    if found is not None:
        return found
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def packed_tools():
    """(tools/ops/packed_rows.py, tools/ops/packed_statements.py): the shared packing pair's writer (lane
    w55-schema-tables) and the feeder of this generator's statements into its statement packer."""
    statements = _tool("packed_statements")
    return statements.packed_rows, statements


# ---- Mojo literals


def mojo_string(text):
    """A Mojo string literal of `text` (UTF-8 kept; backslash, quote and control characters escaped), as
    tools/ops/adapter_templates/mojo_template.py writes one."""
    out = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 32:
            out.append("\\x%02x" % ord(ch))
        else:
            out.append(ch)
    return '"%s"' % "".join(out)


def mojo_f64(x):
    """A float64 Mojo expression of a JSON number (or "inf" / "-inf" / "nan"): repr() for a finite value (the shortest
    text that reads back to the same double), the IEEE word for the others."""
    if isinstance(x, str):
        x = float(x)
    x = float(x)
    if math.isfinite(x):
        return repr(x)
    return "_bits64(UInt64(%d))" % struct.unpack("<Q", struct.pack("<d", x))[0]


def mojo_f32_literal(x):
    """A float32 list element (the compiler rounds the double text once, as the C header's "%rf" literal is)."""
    x = float(x)
    if not math.isfinite(x):
        raise TableError("a fixture element %r is not finite (the fixture list takes literals)" % x)
    return repr(x)


# ---- estimator lanes


# ---- lane verify-compact (2026-12-10): THE PAIR FORM. A named value is ONE line, a call of a pair helper (a word of
# the STATEMENT FORM only since lane w55-fn-verify-tables, 2026-12-13: the tables are packed rows, a helper call is
# packed as the two appends it stands for, `LanePacking._helpers`) that appends the key to the owner's key list and the value to its value list, in that
# order, exactly as the two `.append(` lines it replaces did: `_ki` an INT from its integer, `_kf` a FLOAT from its
# float64, `_kb` a BOOL, `_kt` a TEXT from its String, `_kn` a NONE, `_kv` any other SchemaValue expression, and `_kc`
# a key with an Int word (ref_keys / ref_calls, fill_keys / fill_values, saved_keys / saved_makes). Every key and text
# stays a `String("...")` literal at the call (capi_split.py `TABLE_NAME_RE` reads the class names a table names from
# those: a unit's reuse key reads the same names). Verify only: a lane is built when the verify asks for it, never on
# a product call path. Proof: tools/tests/test_gen_verify_table_compact.py expands every helper call back to the two
# old lines, independently of this generator.

#: the SchemaValue each typed pair helper builds from its argument `%s` (the helper bodies in core/verify_types.mojo say the
#: same; "b" takes "True" / "False" and builds 1.0 / 0.0; "v" is the value expression itself). A grid candidate (a value
#: without a key) is written with this expression in one `.values.append(` line, as before.
PAIR_VALUES = {"i": 'SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(%s), String(""))',
               "f": 'SchemaValue(SCHEMA_VALUE_FLOAT, %s, String(""))',
               "t": "SchemaValue(SCHEMA_VALUE_TEXT, 0.0, %s)",
               "n": 'SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))',
               "v": "%s"}


def value_expr(form, arg):
    """The SchemaValue expression of a (form, argument) of `construct_value` / `function_value`."""
    if form == "b":
        return 'SchemaValue(SCHEMA_VALUE_BOOL, %s, String(""))' % ("1.0" if arg == "True" else "0.0")
    if form == "n":
        return PAIR_VALUES["n"]
    return PAIR_VALUES[form] % arg


def pair_line(owner, var, key, form, arg):
    """The one Mojo line appending key `key` and the value (form, argument) to `<owner>.<var>keys` /
    `<owner>.<var>values` (lane verify-compact: the pair helper `_k<form>`)."""
    return "    _k%s(%s.%skeys, %s.%svalues, String(%s)%s)" % (
        form, owner, var, owner, var, mojo_string(key), "" if form == "n" else ", " + arg)


def word_pair_line(owner, keys, words, key, word):
    """The one Mojo line appending text key `key` to `<owner>.<keys>` and Int `word` to `<owner>.<words>` (`_kc`)."""
    return "    _kc(%s.%s, %s.%s, String(%s), %d)" % (owner, keys, owner, words, mojo_string(key), int(word))


def construct_value_lines(var, c, where, owner="lane"):
    """The Mojo line that appends one construct value / fit keyword `c` ({"param", "kind", "value", "cols"}) to
    `<owner>.<var>keys` / `<owner>.<var>values` (one pair-helper call, lane verify-compact), decoded as
    capi/mojolearn_core_capi.mojo `_c_named` decodes the C smoke's arrays (capi/tests/conformance_reader.h
    `cr_construct_values`). `owner` (lane VERIFY-COVER): "lane", or a make's variable."""
    form, arg = construct_value(c, where)
    return [pair_line(owner, var, c["param"], form, arg)]


def construct_value(c, where):
    """(form, argument) of one construct value `c`: a pair helper's letter (`PAIR_VALUES`) and its Mojo argument."""
    kind, v = c["kind"], c.get("value")
    if kind == "int":
        return "i", "%d" % int(v)
    elif kind == "float":
        return "f", mojo_f64(v)
    elif kind == "bool":
        return "b", "True" if v else "False"
    elif kind == "str":
        return "t", "String(%s)" % mojo_string(str(v))
    elif kind == "None":
        return "n", ""
    elif kind == "bytes":
        # lane integ2 (lm1b W-V1): a BYTES value (byte strings with NUL) from its hex texts
        hexes = v["bytes"] if isinstance(v, dict) else v
        value = "schema_bytes_value_hex(%s)" % ("_texts([%s])" % ", ".join(
            "String(%s)" % mojo_string(h) for h in hexes) if hexes else "List[String]()")
    elif kind == "texts":
        # genfix (round 3): a TEXTS value (BatchSource inputs=('steps', 'lengths')), as function lanes build it
        value = "_texts_value(%s)" % ("_texts([%s])" % ", ".join("String(%s)" % mojo_string(str(x)) for x in v)
                                      if v else "List[String]()")
    elif kind == "dict":
        # genfix (round 3): a DICT of text keys: keys, numbers (NaN for a None or a text), texts per key ("" for a
        # number)
        keys = list(v)
        nums = [float("nan") if (v[k] is None or isinstance(v[k], str)) else float(v[k]) for k in keys]
        texts = [v[k] if isinstance(v[k], str) else "" for k in keys]
        value = "_dict_value(_texts([%s]), _f64([%s]), _texts([%s]))" % (
            ", ".join("String(%s)" % mojo_string(k) for k in keys), ", ".join(mojo_f64(x) for x in nums),
            ", ".join("String(%s)" % mojo_string(t) for t in texts))
    elif kind == "numeric_dict":
        # lane nested-meta (2026-12-09): a DICT of numeric keys (tools/ops/gen_member_schema.py `_construct_kind`):
        # no text keys, the numbers the keys then the values, as the C library decodes a numeric-key
        # MOJOLEARN_VALUE_DICT (core/member_host_door.mojo `_cw_match` reads that form)
        pairs = v["numeric_dict"]
        flat = [float(kv[0]) for kv in pairs] + [float(kv[1]) for kv in pairs]
        value = "_dict_value(List[String](), _f64([%s]), List[String]())" % ", ".join(mojo_f64(x) for x in flat)
    elif kind == "integers":
        # WIRING fix-neural W5 (applied by audit verify-parts): an INTEGERS tuple (Sequential input_shape, UNet size):
        # exact int64 elements, as a call's integers value; a float NUMBERS tuple is refused by those hooks
        # (autograd/sequential_admit.mojo _items)
        items = v["integers"] if isinstance(v, dict) else list(v)
        value = "_integers_value(%s)" % ("_i64([%s])" % ", ".join("Int64(%d)" % int(x) for x in items) if items
                                         else "List[Int64]()")
    elif kind == "shaped":
        # lane w560-array-params: an array of a stated shape and element type (`shaped_value`): its float64 views,
        # its exact integers (an integer dtype), its extents and its dtype word
        flat, shape, dtype = shaped_value(v, where)
        ints = dtype in [DTYPE_CODES[w] for w in SHAPED_INT_DTYPES]
        value = "_shaped_value(%s, %s, %s, %d)" % (
            "_f64([%s])" % ", ".join(mojo_f64(float(x)) for x in flat) if flat else "List[Float64]()",
            "_i64([%s])" % ", ".join("Int64(%d)" % int(x) for x in flat) if (ints and flat) else "List[Int64]()",
            "_shape([%s])" % ", ".join(str(e) for e in shape), dtype)
    elif kind in ("numbers", "array") and isinstance(v, dict) and set(v) == {"zeros"}:
        # lane fault-arms (2026-12-09): a zero vector {"zeros": n} (tools/ops/gen_member_schema.py `_verify_values`),
        # built when the lane is built: one count in the table, not n literal words
        n = int(v["zeros"])
        if n <= 0:
            raise TableError("%s: a {\"zeros\": n} value needs n > 0" % where)
        items = "List[Float64](length=%d, fill=0.0)" % n
        if kind == "numbers":
            value = "SchemaValue(%s)" % items
        else:
            value = "SchemaValue(SCHEMA_VALUE_ARRAY, %s, 0, List[String]())" % items
    elif kind == "tree":
        # lane trees-multi2: a nested value (a list of dicts; lane w509b: or of entry lists, ColumnTransformer's
        # transformers), as the C library decodes MOJOLEARN_VALUE_TREE
        exact, numbers, texts = tree_value_nodes(v, where)
        value = "_tree_value(%s, %s, %s)" % (
            "_i64([%s])" % ", ".join("Int64(%d)" % x for x in exact),
            "_f64([%s])" % ", ".join(mojo_f64(x) for x in numbers),
            "_texts([%s])" % ", ".join("String(%s)" % mojo_string(t) for t in texts))
    elif kind in ("numbers", "array"):
        flat = [x for row in v for x in row] if kind == "array" and c.get("cols") else list(v)
        items = "_f64([%s])" % ", ".join(mojo_f64(x) for x in flat) if flat else "List[Float64]()"
        if kind == "numbers":
            value = "SchemaValue(%s)" % items
        else:
            value = "SchemaValue(SCHEMA_VALUE_ARRAY, %s, %d, List[String]())" % (items, int(c.get("cols") or 0))
    else:
        raise TableError("%s: a construct value of kind %r has no decoding here" % (where, kind))
    return "v", value


def ref_lines(owner, r):
    """The Mojo line that appends one reference to earlier makes (lane VERIFY-COVER; core/verify_types.mojo
    VerifyRef) to `<owner>.refs`."""
    makes = "_ints([%s])" % ", ".join(str(int(k)) for k in r["makes"])
    names = "_texts([%s])" % ", ".join("String(%s)" % mojo_string(n) for n in r["names"]) if r["names"] else \
        "List[String]()"
    return ["    %s.refs.append(VerifyRef(String(%s), %s, %s, %s))" % (
        owner, mojo_string(r["param"]), "True" if r["list"] else "False", makes, names)]


def grid_lines(owner, grid, prefix, where):
    """The Mojo lines giving `owner` (a lane, or a make) its param_grid entries (core VerifyGrid)."""
    lines = []
    for k, g in enumerate(grid):
        var = "%s_%d" % (prefix, k)
        lines.append("    var %s = VerifyGrid(%d, String(%s))" % (var, int(g["dict"]), mojo_string(g["key"])))
        for c in g["values"]:
            # a candidate is a value without a name: only its value line (the key line is the grid's)
            lines.append("    %s.values.append(%s)" % (var, value_expr(*construct_value(c, "%s grid %d" % (where, k)))))
        lines.append("    %s.grid.append(%s^)" % (owner, var))
    return lines


def verify_lane_lines(v, name):
    """The Mojo lines of a lane's own construction (lane VERIFY-COVER: the conformance entry's "verify", written by
    tools/ops/gen_member_schema.py `check_conformance_verify`): its earlier makes, its estimator, values, references,
    grid, fit and call."""
    lines = []
    makes = list(v["makes"])
    refs = list(v["refs"])
    # lane wire-gen (nn3): "refs_call" {param: {"call_make": {on, method, keywords}}}: a state made by a call on an
    # earlier make, passed as that param: lowered to one more make and a reference to it
    for param, spec in sorted((v.get("refs_call") or {}).items()):
        makes.append({"estimator": "", "construct": [], "refs": [], "call_make": spec["call_make"]})
        refs.append({"param": param, "list": False, "makes": [len(makes) - 1], "names": []})
    for k, mk in enumerate(makes):
        var = "make_%d" % k
        w = "%s make %d" % (name, k)
        lines.append("    var %s = VerifyMake(String(%s))" % (var, mojo_string(mk["estimator"])))
        if mk.get("function"):
            # genfix2 (leftovers2 W-LO6): the make is the STATE this function answers, called with the make's values
            # and references (core VerifyMake.on_function, core/core_verify.mojo `_function_state`)
            lines.append("    %s.on_function = String(%s)" % (var, mojo_string(mk["function"])))
        for c in mk["construct"]:
            lines += construct_value_lines("", c, w, owner=var)
        for r in mk["refs"]:
            lines += ref_lines(var, r)
        if mk.get("arrays"):
            lines += fill_lines(var, mk["arrays"], w)  # nn3: the make's arrays filled, its method called
        if mk.get("call_make"):
            lines += call_make_lines(var, mk["call_make"], w)  # nn3: the state output of a call on make `on`
        lines += grid_lines(var, mk.get("grid") or [], "%s_grid" % var, w)  # audit w1073a: a nested search's grid
        for s, rows in enumerate([side for fold in mk.get("folds") or [] for side in fold]):
            # and its cv's explicit folds: each fold's training rows, then its test rows, a side a record (core
            # VerifyMake.folds, VerifySide)
            lines += ["    var %s_side_%d = VerifySide()" % (var, s),
                      "    %s_side_%d.rows = _i64([%s])" % (var, s, ", ".join("Int64(%d)" % r for r in rows)),
                      "    %s.folds.append(%s_side_%d^)" % (var, var, s)]
        if mk.get("fit"):
            # p1b V1 (lane wire-gen): the make is fitted on the lane's fixture before it is passed on
            lines.append("    %s.fit = True" % var)
            # lane coverage (2026-12-08): fitted on its own case arrays instead of the fixture (core `_makes`)
            for a in mk.get("fit_arrays") or []:
                lines.append(array_line(var, "fit_arrays", a, w))
        lines.append("    lane.makes.append(%s^)" % var)
    if v["estimator"] != name:
        lines.append("    lane.estimator = String(%s)" % mojo_string(v["estimator"]))
    if v["fit_method"] != "fit":
        lines.append("    lane.fit_method = String(%s)" % mojo_string(v["fit_method"]))
    for c in v["construct"]:
        lines += construct_value_lines("", c, name)
    for r in refs:
        lines += ref_lines("lane", r)
    if v.get("arrays"):
        lines += fill_lines("lane", v["arrays"], name)  # nn3: the lane's own state's arrays filled
    lines += grid_lines("lane", v["grid"], "grid", name)
    for c in v["fit_keywords"]:
        lines += construct_value_lines("fit_", c, name)
    call = v.get("call")
    if call:
        lines.append("    lane.call_method = String(%s)" % mojo_string(call["method"]))
        lines.append("    lane.call_input = %d" % CALL_INPUTS[call["input"]])
        if BATCH_CALLS and call["input"] == "x" and v.get("batch", True) is not False:
            # lane verify-in-core: the old verify's batch part (VerifyLane.batch, core `_batch_check`)
            lines.append("    lane.batch = True")
        for c in call["keywords"]:
            lines += construct_value_lines("call_", c, name)
        if call.get("then_digest"):
            # nn3: after the call, the digest is the state passed as that param (its make), not the call's outputs
            made = [r["makes"][0] for r in refs if r["param"] == call["then_digest"] and not r["list"]]
            if not made:
                raise TableError("%s: then_digest %r names no param given a made state" % (name, call["then_digest"]))
            lines.append("    lane.digest_make = %d" % made[0])
    if v.get("calls"):
        # nn1 W9 (lane wire-gen): the multi-call form, after the lane's state is made (and fitted when it fits)
        call_lines, digest, _named = calls_lines(v["calls"], v["fixture"], name, len(makes))
        lines += call_lines
        if v.get("calls_first"):
            # lane wire-gen2 (nn2a W8): the calls build the state (Sequential's layer methods, compile) BEFORE its
            # fit; the lane's digest is the fitted state's (core/verify_types.mojo VerifyLane.calls_first, wire-core)
            if digest >= 0:
                raise TableError("%s: calls run before the fit digest nothing" % name)
            lines.append("    lane.calls_first = True")
        else:
            if digest < 0:
                raise TableError("%s: a multi-call lane digests one call (\"digest\": true)" % name)
            lines.append("    lane.digest_call = %d" % digest)
    if v.get("shards"):
        # lane integ2 (nn1b W3): the core verify writes its light batch-shard fixture as the lane's path
        # (core/verify_types.mojo VerifyLane.shards, core/verify_batch_shards.mojo)
        lines.append("    lane.shards = True")
    if v.get("resident"):
        # lane doors-device (P1): the whole lane runs inside a caller-held resident scope of its thread, floor 0
        # (core/verify_types.mojo VerifyLane.resident, core/verify_run.mojo `_lane_digest`)
        lines.append("    lane.resident = True")
    if v.get("fit_source"):
        # lane core-asks: the fit reads a BatchSource of the fixture's rows (core/verify_types.mojo
        # VerifyLane.source_batch, core/core_verify.mojo `_fixture_fit_source`)
        lines.append("    lane.source_batch = %d" % int(v["fit_source"]))
    fo = v.get("fit_output")
    if fo:
        # lane verify-forms (2026-12-08): the lane fitted through its fit_method (fit_transform) on its own arrays, the
        # fit output digested (core/verify_types.mojo VerifyLane.fit_arrays / fit_dst_shape / fit_dst_dtype,
        # core/core_verify.mojo `_own_fit_digest`); nothing written for any other lane
        for a in fo["arrays"]:
            lines.append(array_line("lane", "fit_arrays", a, name))
        if isinstance(fo.get("dst"), dict):  # (lane w484a: "result" writes none: the call asks with no dst)
            lines.append("    lane.fit_dst_dtype = %d" % DTYPE_CODES[fo["dst"]["dtype"]])
            lines.append("    lane.fit_dst_shape = _shape([%s])" % ", ".join(
                "Int64(%d)" % int(e) for e in fo["dst"]["shape"]))
    if not v.get("expect_refusal") and (v.get("roundtrip") or (
            ROUNDTRIP_GENERIC and not v.get("calls") and not v.get("fit_output") and v.get("fit_method") == "fit"
            and not v.get("makes") and not v.get("make"))):
        # lane verify-in-core: the model file's save and load answer the fitted state's digest (VerifyLane.roundtrip),
        # on every single-state verify lane too, as the old harness's per-lane model part
        lines.append("    lane.roundtrip = True")
    if v.get("params"):
        # lane fault-arms (2026-12-09): get_params reads joined to the digest (VerifyLane.param_reads, core
        # `_params_digest`); nothing written for any other lane
        lines.append("    lane.param_reads = [%s]" % ", ".join("String(%s)" % mojo_string(p) for p in v["params"]))
    if v.get("fit_partial"):
        # lane verify-in-core round 2: one partial_fit on the fixture (VerifyLane.fit_partial, core `_fixture_fit`)
        lines.append("    lane.fit_partial = True")
    if v.get("sample_weight"):
        # lane verify-in-core: the fit's sample weights (VerifyLane.fit_weights, core `_fixture_fit`)
        lines.append("    lane.fit_weights = [%s]" % ", ".join("Float32(%s)" % mojo_f32_literal(w)
                                                           for w in v["sample_weight"]))
    if v.get("expect_refusal"):
        # lane verify-in-core: the old verify's refusal checks (VerifyLane.expect_refusal, core `_refusal_digest`)
        lines.append("    lane.expect_refusal = String(%s)" % mojo_string(v["expect_refusal"]))
    # lane verify-in-core round 2 (sub-lane P): the fit's keyword arrays (VerifyLane.fit_block, core
    # `_fixture_fit_block`), more partial fits (VerifyLane.partial_fits), set_params (VerifyLane.set_keys / set_values /
    # set_after_fit, core `_set_params`) and a CPU-only refusal (VerifyLane.refusal_cpu_only); nothing written for any
    # other lane
    for a in v.get("fit_block") or []:
        lines.append(array_line("lane", "fit_block", fixture_array(a, v["fixture"], name) if "from" in a else a, name))
    if v.get("partial_fits"):
        lines.append("    lane.partial_fits = %d" % int(v["partial_fits"]))
    for c in v.get("set_params") or []:
        lines += construct_value_lines("set_", c, name)
    if v.get("set_params_after_fit"):
        lines.append("    lane.set_after_fit = True")
    if v.get("refusal_column") == "cpu":
        lines.append("    lane.refusal_cpu_only = True")
    lines += lane_extra_lines(v, name)
    return lines


def lane_extra_lines(v, name):
    """lane wire5-gen (leftovers3 W-LO10): an estimator lane's skip_fields, its own files and its loopback peer
    (core/verify_types.mojo VerifyLane.skip_fields / file_names / file_texts / peer / peer_method)."""
    lines = []
    for field in v.get("skip_fields", []):
        lines.append("    lane.skip_fields.append(String(%s))" % mojo_string(field))
    lines += files_lines(v.get("files", []))
    peer = v.get("peer")
    if peer:
        w = "%s peer" % name
        lines.append("    var peer_0 = VerifyMake(String(%s))" % mojo_string(peer["estimator"]))
        for c in peer["construct"]:
            lines += construct_value_lines("", c, w, owner="peer_0")
        for r in peer["refs"]:
            lines += ref_lines("peer_0", r)
        lines.append("    lane.peer.append(peer_0^)")
        lines.append("    lane.peer_method = String(%s)" % mojo_string(peer["method"]))
        if peer.get("listens"):
            # lane w1031: the peer listens and the lane's own calls join it (core VerifyLane.peer_listens)
            lines.append("    lane.peer_listens = True")
    return lines


def files_lines(files):
    """A lane's own files ([{"name", "text"}]), written into its scratch directory before its makes (W-LO10)."""
    lines = []
    # lane w526 (2026-12-21): a PACKAGED model ("catalog": its catalog name) is never embedded: its file name and the
    # SHA-256 its catalog entry pins (core VerifyLane.package_files / package_sha256; core/verify_run.mojo
    # `_package_check` reads the file where the package keeps it). The ONE copy of its bytes is the package's
    packaged = [f for f in (files or []) if "catalog" in f]
    for f in packaged:
        pkg = member_schema().catalog_package(f["catalog"]) or {}
        if pkg.get("file") != f["name"] or not re.fullmatch(r"[0-9a-f]{64}", str(pkg.get("sha256") or "")):
            raise TableError("packaged model %s: catalog entry %r pins no file of that name with a SHA-256 (run "
                             "tools/ops/prepare_verify_models.py)" % (f["name"], f["catalog"]))
        lines.append("    lane.package_files.append(String(%s))" % mojo_string(f["name"]))
        lines.append("    lane.package_sha256.append(String(%s))" % mojo_string(pkg["sha256"]))
    files = [f for f in (files or []) if "catalog" not in f]
    # lane verify-in-core round 2 (sub-lane P): BINARY files (hex, a repository file, a generated safetensors checkpoint
    # or ONNX model): their bytes as hex, with core VerifyLane.file_binary / file_tamper; a lane of text files only is
    # written as before (no binary lines)
    binary = any("text" not in f or "tamper_at" in f for f in files)
    for f in files:
        lines.append("    lane.file_names.append(String(%s))" % mojo_string(f["name"]))
        if "text" in f:
            lines.append("    lane.file_texts.append(String(%s))" % mojo_string(f["text"]))
            if binary:
                # a text file's tamper byte ("tamper_at": a digit of a control stream, so it still parses)
                lines.append("    lane.file_binary.append(False)")
                lines.append("    lane.file_tamper.append(%d)" % int(f.get("tamper_at", -1)))
            continue
        raw, at = file_bytes(f)
        lines.append("    lane.file_texts.append(String(%s))" % mojo_string(raw.hex()))
        lines.append("    lane.file_binary.append(True)")
        lines.append("    lane.file_tamper.append(%d)" % int(f.get("tamper_at", at)))
    return lines


def _pb_varint(n):
    """A protobuf varint (onnx.proto3's wire format)."""
    out = bytearray()
    n = int(n)
    if n < 0:
        n += 1 << 64
    while True:
        b = n & 127
        n >>= 7
        if n:
            out.append(b | 128)
        else:
            out.append(b)
            return bytes(out)


def _pb(field, wire, payload):
    """One protobuf field: wire 0 a varint, 2 bytes or text, 5 a float32."""
    key = _pb_varint((field << 3) | wire)
    if wire == 0:
        return key + _pb_varint(payload)
    if wire == 5:
        return key + struct.pack("<f", float(payload))
    data = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    return key + _pb_varint(len(data)) + data


def onnx_bytes(g):
    """lane verify-in-core round 2 (sub-lane P): an ONNX model from a lane's "onnx" description (gen_member_schema.py
    `_verify_file_ok`; onnx.proto3 field numbers, as the old coverage lane's writer: ModelProto ir_version 1, producer 2,
    graph 7, opset_import 8; GraphProto node 1, name 2, initializer 5, input 11, output 12; NodeProto input 1, output 2,
    name 3, op_type 4, attribute 5; AttributeProto name 1, f 2, i 3, s 4, floats 7, ints 8, type 20; TensorProto dims 1,
    data_type 2, name 8, raw_data 9; ValueInfoProto name 1, type 2; TypeProto tensor_type 1; Tensor elem_type 1, shape
    2; TensorShapeProto dim 1; Dimension dim_value 1, dim_param 2). An initializer's values "ramp" are lane NN3's ramp.
    Returns (bytes, the offset of the first initializer's first data byte or -1)."""
    types = {"F32": (1, "<f"), "I64": (7, "<q"), "I32": (6, "<i"), "U8": (2, "<B"), "BOOL": (9, "<B"), "F64": (11, "<d")}

    def value_info(name, t, dims):
        shape = b"".join(_pb(1, 2, _pb(2, 2, d) if isinstance(d, str) else _pb(1, 0, d)) for d in dims)
        return _pb(1, 2, name) + _pb(2, 2, _pb(1, 2, _pb(1, 0, types[t][0]) + _pb(2, 2, shape)))

    def attribute(name, v):
        out = _pb(1, 2, name)
        if isinstance(v, bool) or isinstance(v, int):
            return out + _pb(3, 0, int(v)) + _pb(20, 0, 2)
        if isinstance(v, float):
            return out + _pb(2, 5, v) + _pb(20, 0, 1)
        if isinstance(v, str):
            return out + _pb(4, 2, v) + _pb(20, 0, 3)
        if isinstance(v, list) and all(isinstance(x, int) for x in v):
            return out + b"".join(_pb(8, 0, x) for x in v) + _pb(20, 0, 7)
        if isinstance(v, list):
            return out + b"".join(_pb(7, 5, x) for x in v) + _pb(20, 0, 6)
        raise TableError("onnx attribute %s: %r has no form" % (name, v))

    graph = b""
    for k, n in enumerate(g["nodes"]):
        op, ins, outs = n[0], n[1], n[2]
        body = b"".join(_pb(1, 2, i) for i in ins) + b"".join(_pb(2, 2, o) for o in outs)
        body += _pb(3, 2, "n%d" % k) + _pb(4, 2, op)
        for name, v in sorted((n[3] if len(n) > 3 else {}).items()):
            body += _pb(5, 2, attribute(name, v))
        graph += _pb(1, 2, body)
    graph += _pb(2, 2, "verify")
    first_data = -1
    inits = []
    for name, t, dims, values in g.get("initializers", []):
        count = 1
        for d in dims:
            count *= int(d)
        if values == "ramp":
            values = [float(((i * 37) % 17) - 8) / 256.0 for i in range(count)]
        if len(values) != count:
            raise TableError("onnx initializer %s holds %d values, its dims %s need %d" % (name, len(values), dims, count))
        fmt = types[t][1]
        raw = b"".join(struct.pack(fmt, float(x) if fmt in ("<f", "<d") else int(x)) for x in values)
        inits.append((name, t, dims, raw))
    for name, t, dims, raw in inits:
        dims_b = _pb(1, 2, b"".join(_pb_varint(d) for d in dims)) if dims else b""
        head = dims_b + _pb(2, 0, types[t][0]) + _pb(8, 2, name)
        graph += _pb(5, 2, head + _pb(9, 2, raw))
    for name, t, dims in g["inputs"]:
        graph += _pb(11, 2, value_info(name, t, dims))
    for name, t, dims in g["outputs"]:
        graph += _pb(12, 2, value_info(name, t, dims))
    model = _pb(1, 0, 8) + _pb(2, 2, "mojolearn-verify") + _pb(8, 2, _pb(1, 2, "") + _pb(2, 0, int(g.get("opset", 17))))
    model += _pb(7, 2, graph)
    if inits and inits[0][1] in ("F32", "F64") and inits[0][3]:
        first_data = model.find(inits[0][3])
    return model, first_data


def safetensors_bytes(spec):
    """lane verify-in-core round 2 (sub-lane P): a safetensors file of float32 tensors from a lane's "safetensors"
    description (gen_member_schema.py VERIFY_SAFETENSORS_RULES): the 8-byte little-endian header length, the JSON
    header (data_offsets in order), then each tensor's values by the rule. Returns (bytes, the offset of the first data
    byte of the first tensor of rank 2 or more: one float32 ULP of a weight, the tamper's byte)."""
    header, data, at, first = [], b"", 0, -1
    for t, (name, shape, *stated) in enumerate(spec["tensors"]):
        count = 1
        for e in shape:
            count *= int(e)
        if stated:
            values = [float(v) for v in stated[0]]  # (audit w1088a: the tensor's own values, row by row)
        elif spec["rule"] == "p3lm3":
            values = [1.0 if len(shape) == 1 else float((k * 7 + t * 3) % 13 - 6) / 16.0 for k in range(count)]
        elif spec["rule"] == "zero":
            # lane w692 (2026-12-23): every weight +0.0, the norms' too: a model whose every hidden state and logit is
            # +0 (verify_lanes.d/judged_lmcausal.json), so its answers are worked by hand without its forward
            values = [0.0] * count
        else:
            values = [float(((k * 37 + t * 11) % 17) - 8) / 256.0 + (1.0 if len(shape) == 1 else 0.0)
                      for k in range(count)]
        raw = b"".join(struct.pack("<f", v) for v in values)
        header.append('"%s":{"dtype":"F32","shape":[%s],"data_offsets":[%d,%d]}' % (
            name, ",".join(str(int(e)) for e in shape), at, at + len(raw)))
        if first < 0 and len(shape) >= 2:
            # the first weight whose value is not 0: its low byte moves one ULP. Audit w692a: a tensor of zeros only
            # (rule "zero") has none (+1 on a zero word is a subnormal a flush-to-zero device reads as 0), so the
            # next tensor's is taken; a file of zeros only has no tamper byte (-1: the lane's marked call takes it)
            nonzero = next((k for k, v in enumerate(values) if v != 0.0), -1)
            if nonzero >= 0:
                first = at + 4 * nonzero
        at += len(raw)
        data += raw
    text = ("{" + ",".join(header) + "}").encode("utf-8")
    out = struct.pack("<Q", len(text)) + text + data
    return out, (8 + len(text) + first) if first >= 0 else -1


def file_bytes(f):
    """A binary file of a lane's "files": (its bytes, the byte the tamper moves by default, -1 none)."""
    if "hex" in f:
        return bytes.fromhex(f["hex"]), -1
    if "source" in f:
        # import-root-relative, or a repository-relative file outside src/ (python_capi/..., 2026-12-09)
        p = SRC / f["source"]
        return (p if p.exists() else REPO / f["source"]).read_bytes(), -1
    if "safetensors" in f:
        return safetensors_bytes(f["safetensors"])
    if "onnx" in f:
        return onnx_bytes(f["onnx"])
    raise TableError("file %s has no form" % f.get("name"))


#: what a lane's call reads of its fixture (core/verify_types.mojo VERIFY_INPUT_*; tools/ops/gen_member_schema.py
#: VERIFY_CALL_INPUTS)
CALL_INPUTS = {"none": 0, "x": 1, "xy": 2}


#: lane verify-in-core (2026-12-08): THE OLD VERIFY'S PER-CLASS MODEL ROUND TRIP (tools/identity_lanes/generic.py's
#: generic-pickle-<group> lanes: every class pickled, loaded and compared) in the core: every generic estimator lane
#: also saves its fitted state's model file, loads it and requires the same member digest (VerifyLane.roundtrip,
#: core/core_verify.mojo `_roundtrip_check`; a class with no model file is passed over). The digest itself is
#: unchanged, so no reference moves. If the first run shows a class whose member digest carries state its model file
#: does not (a fit-time field), fix the save/load or the digest; this switch exists only for that first look.
ROUNDTRIP_GENERIC = True
#: lane verify-in-core: THE OLD VERIFY'S BATCH PART (its `_batch_decl(_rows_calls(...))` cells, 65+ lanes) in the core:
#: every lane whose one call reads X alone also calls it on the two halves of the fixture's rows and requires the
#: same bytes row for row (VerifyLane.batch, core/core_verify.mojo `_batch_check`); a lane whose method is not row-wise
#: by definition says "batch": false in its verify form. Digests unchanged. A switch only for the first run's look.
BATCH_CALLS = True


def estimator_lanes(conformance, fixture_codes, fit_forms, references):
    """(lanes, why): the estimator lanes in schema order, and per estimator without one the reason."""
    lanes, why = [], {}
    for entry in conformance["estimators"]:
        name = entry["name"]
        skip = entry.get("skip")
        v = entry.get("verify")
        if v is not None:
            # lane VERIFY-COVER: the estimator's own verify lane (a specification, a nested meta-estimator, a fit the
            # generic case cannot give)
            if v["fixture"] not in fixture_codes:
                why[name] = "its verify fixture %r is not one of the conformance fixtures" % v["fixture"]
                continue
            refuse_repository_texts(v, name)
            lines = verify_lane_lines(v, name)
            lines += own_call_lines(v.get("calls"), lines)
            lanes.append({"name": name, "kind": 0, "key": "estimator:" + name,
                          "expected": references.get("estimator:" + name, ""), "gpu_only": bool(v.get("gpu_only")),
                          "fixture": fixture_codes[v["fixture"]], "fit_form": fit_forms[v.get("fit_form", "xy")],
                          "before_fit": bool(v.get("before_fit")), "lines": lines,
                          "estimator": v["estimator"], "src": v, "own": name})
            continue
        if skip in SKIP_WHY:
            why[name] = entry.get("verify_none") or SKIP_WHY[skip]
            continue
        if not entry.get("digest"):
            why[name] = "the conformance case says it has no digest"
            continue
        fixture = entry.get("fixture", "shared")
        if fixture not in fixture_codes:
            why[name] = "its fixture %r is not one of the conformance fixtures" % fixture
            continue
        lines = []
        for c in entry.get("construct", []):
            lines += construct_value_lines("", c, name)
        for c in entry.get("fit_keywords", []):
            lines += construct_value_lines("fit_", c, name)
        if ROUNDTRIP_GENERIC:
            lines.append("    lane.roundtrip = True")
        lanes.append({"name": name, "kind": 0, "key": "estimator:" + name,
                      "expected": references.get("estimator:" + name, ""),
                      "gpu_only": bool(entry.get("gpu_only")), "fixture": fixture_codes[fixture],
                      "fit_form": fit_forms[entry.get("fit_form", "xy")], "before_fit": bool(entry.get("before_fit")),
                      "lines": lines, "estimator": name, "src": entry, "own": name})
    # genfix3 (lane core-verify-commands W-VC2): core/schema/verify_lanes.json's lanes (the V records, "verify_lanes",
    # tools/ops/gen_member_schema.py `check_verify_lanes`), ESTIMATOR lanes after the schema's (before every function
    # lane: VERIFY_ESTIMATOR_LANES counts them), reference key "estimator:<lane>". They have no manifest row, so the
    # coverage listing is unchanged. Their extra keys: same_as (checked against the whole table in `table_text`),
    # expect ([{"values", "atol"}]: the analytic oracles).
    for entry in conformance.get("verify_lanes", []):
        if "function" in entry:
            continue  # lane verify-in-core: a function lane (`verify_function_lanes`)
        name, v = entry["name"], entry["verify"]
        refuse_repository_texts(v, name)
        if v["fixture"] not in fixture_codes:
            raise TableError("verify lane %s: its fixture %r is not one of the conformance fixtures" % (
                name, v["fixture"]))
        lines = verify_lane_lines(v, name)
        if v.get("same_as"):
            lines.append("    lane.same_as = String(%s)" % mojo_string(v["same_as"]))
        # lane w520-v1 (B3): a RIDER's owner ("fit_of" below) is named by the index only (VERIFY_LANE_OWNERS,
        # `index_text`; `check_riders`): audit w520-v1a removed the second copy each row carried in a VerifyLane field
        lines += cpu_rerun_lines(v.get("cpu_rerun"), name)
        for oracle in v.get("expect") or []:
            # the analytic oracles, each ONE expectation of the old form (2026-12-14: VERIFY_EXPECT_LEADING, name "":
            # the digested call's first numeric field, its leading values within the oracle's atol;
            # core/verify_run.mojo `_leading_check`), judged beside the digest; 2026-12-15: a list, each its own atol
            # (audit w692a: an oracle with a "name" judges that RESULT field of the digested call whole, `oracle_lines`)
            lines += stated_oracle_lines(oracle)
        lines += own_call_lines(v.get("calls"), lines)
        expected = references.get("estimator:" + name, "")
        if lends_program_device(v.get("calls")):
            # lane w1043: a test of a Program's run on device arrays must give the digest of the same program's run on host
            # arrays, on every column that runs it; neither the CPU nor the Apple column does, so the reference it is held to
            # is its twin's, recorded from the CPU column: no record of its own, and none from GPU columns alone
            if not v.get("same_as") or v.get("gpu_only"):
                raise TableError("%s: a test of a Program's run on device arrays names the host run it must equal "
                                 "(\"same_as\") and is not gpu_only (its reference is that run's)" % name)
            expected = references.get("estimator:" + v["same_as"], "")
        lanes.append({"name": name, "kind": 0, "key": "estimator:" + name,
                      "expected": expected, "gpu_only": bool(v.get("gpu_only")),
                      "fixture": fixture_codes[v["fixture"]], "fit_form": fit_forms[v.get("fit_form", "xy")],
                      "before_fit": bool(v.get("before_fit")), "lines": lines, "same_as": v.get("same_as", ""),
                      "estimator": v["estimator"], "src": v, "own": "", "fit_of": v.get("fit_of", ""),
                      # lane w526: run by `verify --quick` besides the first lane of each family (VERIFY_LANE_QUICK)
                      "quick": v.get("quick") is True})
    return lanes, why


def cpu_rerun_lines(rerun, where):
    """Lane w520-v1 (B2): THE CPU ROUTE RERUN of a lane (core VerifyLane.cpu_rerun_keys / _values / _call; written by
    tools/ops/gen_member_schema.py `check_verify_lanes` from a lane's "cpu_rerun": {"values": [case values, device='cpu'
    first], "call": the MAKE call that takes them, -1 the lane's own construction}). None: no line."""
    if not rerun:
        return []
    out = []
    for v in rerun["values"]:
        form, arg = function_value(v, where)
        out.append(pair_line("lane", "cpu_rerun_", v["key"], form, arg))
    if int(rerun.get("call", -1)) >= 0:
        out.append("    lane.cpu_rerun_call = %d" % int(rerun["call"]))
    return out


#: lane w520-v1 (B3): the words of a lane's source a rider may hold apart from its owner's (its own name, description,
#: digested call or digested make, its own expectations and batch part); every other word is the owner's fit
RIDER_OWN_WORDS = ("lane", "name", "note", "old_case", "profile", "call", "expect", "expect_source", "batch", "fit_of",
                   "digest", "same_as", "cpu_rerun")


def check_riders(lanes, by_class=None):
    """Lane w520-v1 (B3; the index's VERIFY_LANE_OWNERS): every rider names an owner that is a lane of the table, of
    the same kind, itself no rider and carrying no multi-call form, refusal, resident scope or fit output of its own;
    and the rider's source equals its owner's but for RIDER_OWN_WORDS (one fit, so the owner's run IS the rider's
    fit). An estimator rider digests one call (`call`), a function rider one make (`digest` "make:<k>"). Lane w1429: a
    DERIVED rider's source equals its owner's in the canonical form (`canonical_fit`, which reads the class rows
    `by_class`), and a rider of a shared prefix is proved by `_check_prefix_rider`. Raises TableError."""
    by_name = {l["name"]: l for l in lanes}
    for lane in lanes:
        owner_name = lane.get("fit_of")
        if not owner_name:
            continue
        owner = by_name.get(owner_name)
        where = "lane %s: fit_of %r" % (lane["name"], owner_name)
        if owner is None or owner is lane:
            raise TableError("%s names no other lane of the table" % where)
        if owner.get("fit_of"):
            raise TableError("%s names a rider (an owner is no rider)" % where)
        if owner["kind"] != lane["kind"]:
            raise TableError("%s names a lane of the other kind" % where)
        mine, theirs = lane.get("src") or {}, owner.get("src") or {}
        if lane.get("shared_calls") is not None:
            _check_prefix_rider(lane, owner, by_class or {}, where)
            continue
        if lane["kind"] == 0 and theirs.get("calls"):
            # lane w520-d2a: a MULTI-CALL owner (its sized or generated arrays are in its calls: the plain-fit rule
            # below exists only because a plain rider's call runs on the owner's FIXTURE fit, which a multi-call owner
            # does not make). Its rider is the owner's run with ONE OTHER call digested: the same calls on the same
            # arrays in the same order (so the same fit, and the same tamper), only the "digest" marks differ, and the
            # rider marks exactly one call, which is not the owner's digested call (core/verify_run.mojo
            # `_calls_digest` takes the rider's digest from that call of the owner's one run)
            for word in ("call", "fit_output", "resident", "expect_refusal", "same_as", "params", "cpu_rerun", "peer"):
                if mine.get(word) or (word in ("fit_output", "resident", "expect_refusal", "params", "peer") and
                                      theirs.get(word)):
                    raise TableError("%s: a multi-call rider or its owner carries %r (the rider digests one call of "
                                     "the owner's run)" % (where, word))
            mc, tc = mine.get("calls") or [], theirs["calls"]

            def unmarked(calls):
                # (nor a call's own "expect", which the owner alone states: lane w1031)
                return [{k: x for k, x in c.items() if k not in ("digest", "expect")} if isinstance(c, dict) else c
                        for c in calls]
            if unmarked(mc) != unmarked(tc):
                raise TableError("%s: the rider's calls differ from its owner's (only the digest marks may)" % where)
            marked = [i for i, c in enumerate(mc) if isinstance(c, dict) and c.get("digest")]
            owner_marked = [i for i, c in enumerate(tc) if isinstance(c, dict) and c.get("digest")]
            if len(marked) != 1 or marked[0] in owner_marked:
                raise TableError("%s: a multi-call rider digests exactly one call, not the owner's digested call (it "
                                 "marks %s, the owner %s)" % (where, marked, owner_marked))
            mine = {k: x for k, x in mine.items() if k != "calls"}
            theirs = {k: x for k, x in theirs.items() if k != "calls"}
        elif lane["kind"] == 0:
            # (a round trip is the owner's and the rider's alike: compared below; a get_params read joins the
            # owner's digest, so a lane with one has no riders: a ridden call would not carry it)
            for word in ("calls", "fit_output", "resident", "expect_refusal", "same_as", "params", "cpu_rerun"):
                if mine.get(word) or (word in ("calls", "fit_output", "resident", "expect_refusal", "params") and
                                      theirs.get(word)):
                    raise TableError("%s: a rider or its owner carries %r (a rider digests one call on the owner's "
                                     "plain fit)" % (where, word))
            if not mine.get("call"):
                raise TableError("%s: an estimator rider digests one call" % where)
        else:
            mv, tv = mine.get("verify") or {}, theirs.get("verify") or {}
            if not str(mv.get("digest", "")).startswith("make:") or not tv.get("makes"):
                raise TableError("%s: a function rider digests one make of an owner that makes states" % where)
            if mine.get("expect") or mine.get("same_as") or mine.get("resident") or mine.get("expect_refusal"):
                raise TableError("%s: a function rider states no expectation, same_as, scope or refusal" % where)
            mine = dict(mine, verify={k: x for k, x in mv.items() if k != "digest"})
            theirs = dict(theirs, verify={k: x for k, x in tv.items() if k != "digest"})
        if lane.get("derived_rider"):
            same = fit_text(mine, by_class or {}) == fit_text(theirs, by_class or {})
        else:
            same = ({k: x for k, x in mine.items() if k not in RIDER_OWN_WORDS}
                    == {k: x for k, x in theirs.items() if k not in RIDER_OWN_WORDS})
        if not same:
            raise TableError("%s: the rider's construction, makes, fixture or fit differ from its owner's" % where)


# ---- THE DERIVED RIDERS (lane w1352, 2026-12-31; Andrew's reviewer: "Shared-fit reuse across verification tests: avoid
# repeated training ... investigate their remaining gaps before introducing another implementation"). The riders above
# exist only where a schema author wrote an owner's "digests" list. Two tests written apart, with the same class, the
# same construction, fixture and fit, and each its own digested call, both fitted. `derive_riders` finds them from the
# tests' own sources and marks one the rider of the other: the SAME mechanism (the index's owner, core/verify_run.mojo
# THE RIDERS, `check_riders`' proof run on every derived pair), no second one. Nothing of a test's row, name, reference
# or expectations changes: a rider's run on its owner's fit gives the digest its own run gives (core/verify_types.mojo:
# "the same digest by construction"), each is still compared with ITS reference and judged on ITS expectations, a fault
# arm changes the library so the one fit is the faulted one and every test on it sees it, and a rider selected without
# its owner still runs whole.
#
# WHAT IS DERIVED, and no more (each condition read from the test's source; a doubt leaves the test alone, which only
# costs its fit):
#   the plain form only    a test file's test (never a class's own conformance form: it hands y over by another rule,
#                          core/verify_run.mojo THE Y OF A GENERIC CASE) fitted on its fixture by its fit method, whose
#                          source holds only the words of DERIVED_PLAIN_WORDS beside the rider's own (no calls, fit
#                          output, set_params, files, resident scope, refusal, peer, rerun, twin, before_fit or quick
#                          word), and that no other test names as its twin
#   the same fit           the sources are equal but for RIDER_OWN_WORDS: what `check_riders` proves of a written rider, here
#                          in the canonical form (lane w1429, `canonical_fit`: a default written out, the order of the
#                          construction's names, 1 or 1.0 for a float parameter make no other fit), compared as TEXT
#                          (audit w1438, `fit_text`): Python holds 0.0 equal to -0.0 and 1 to 1.0 and to True, the run does
#                          not (a keyword 1 is an int value and 1.0 a float one: one row a leaf, or all of them)
#   calls that only read   the rider's digested call, and its owner's when it has one, is one of DERIVED_RIDER_CALLS and
#                          the schema's row of that method neither fits nor answers its estimator or a new state. A test
#                          that changes its fitted state (partial_fit, set_params, a training step) never shares: it is
#                          not of the plain form, or its call is not of the list. (warm_start=True in both
#                          constructions shares: each test fits its new state once, so nothing is continued.)
#   what a call leaves     (audit w1438) a call that changes no fitted word may still keep its last answer where an attribute
#                          shows it: GaussianProcessRegressor.clamped_ and n_clamped_, NearestNeighbors.used_query_tile_,
#                          ProphetForecaster.trend_. So no derived rider joins an owner that has a written rider reading
#                          an attribute (`_sharing_facts`), nor one whose later calls read the state as it stands
#                          (`_sees_what_is_left`)
#   nothing else is moved  (audit w1372, `_shares_nothing`) what one test's call could move and the other's read beside the
#                          fitted state: the process's default random sequence (core/default_stream.mojo: a neural layer
#                          made with no seed takes the next number of it; the sequence is given anew to an owner's run and
#                          its riders run inside that one run), a stream or another made state that its own methods
#                          change, a draw the call makes itself, the caller's array (copy=False and its like), the device
#                          the state lies on
#   the owner's own riders (audit w1372) a test with WRITTEN riders owns derived ones only when each written rider's call
#                          leaves the state as it was: they run on the one fit, in the table's order
# THE OWNER of a group: a test that already owns written riders (it stays an owner: an owner is no rider), else the
# first test that digests its fitted state (it has no call to ride with), else the first test. A test that owns written
# riders, or has no call, is never made a rider.
#
# A SHARED PREFIX OF CALLS (lane w1429; lane w1352's task T4). A test of the multi-call form makes its fit in its calls, on
# arrays of its own. Two such tests of one construction whose calls are the same through the fit and differ only in what
# they READ afterwards fitted twice. The one is now the other's rider with a number (`shared_calls`, the index's entry of
# that name): how many of the rider's leading calls are its owner's, call for call. The owner's run makes them once; when it has
# made the last of them, and before its own next call, the rider's remaining calls run on that state
# (core/verify_run.mojo THE RIDERS OF A SHARED PREFIX). What is derived (`prefix_shared`), each condition read from the two
# sources and proved again by `_check_prefix_rider`:
#   the calls before the branch   equal in every word but the digest mark and the call's own expectations, which are each
#                                 test's (both are judged, each on its own), and a fit is among them
#   the rider's calls after it    only read the one fitted state: the methods of DERIVED_RIDER_CALLS under the conditions
#                                 above, on arrays and values of their own, naming no earlier call's answer. THE OWNER'S may do
#                                 anything (a partial_fit): they run after the rider's. But until they fit again none of them may
#                                 read what a call left (an attribute, the state saved or handed over) nor ask a function,
#                                 which may count what the process did (`_sees_what_is_left`)
#   the tamper                    the input word a tamper run moves lies in the shared calls, the same one for both, so the moved
#                                 word reaches both tests as their own runs move it
#   the rest of the source        the plain words of above and "calls", no fixture fit before the calls
# A test rides on the first owner of its group that takes it; the tests whose calls change the state latest are asked to own first.

#: the words a derived rider's source, and its owner's, may hold beside RIDER_OWN_WORDS (section note)
DERIVED_PLAIN_WORDS = frozenset(("estimator", "fixture", "fit_method", "fit_form", "before_fit", "gpu_only", "construct",
                                 "refs", "makes", "grid", "fit_keywords"))
#: the methods a derived rider's call, and its owner's, may be: the ones that read a fitted state and leave it as it was
#: in the libraries the names come from (section note "calls that only read")
#: (lane w1429: and the readings of the survival fitters (lifelines), the trees and boosters, the covariances, exponential
#: smoothing's components, and the recurrent estimators' weights and hidden states. A name here is asked of its class's row
#: all the same: `_call_reads_only`)
#: (audit w1438: and the hidden Markov models' decode, the causal learners' effects, the mixed models' intervals, the
#: boosters' leaf values, HDBSCAN's questions about a fit, a diffusion map's pseudotime, a control stream written out. Each
#: name was read in the member of every class that has it: no fitted word, count, seed or stream is written.)
#: NOT HERE, each read and found to change what a later call answers: KDTree / BallTree query (execution_); GaussianProcess
#: log_marginal_likelihood (clone_kernel=False moves kernel_, a warm start's search leaves its mode); WaveletPacket
#: reconstruct (update=True, its default, makes the answer the tree's data); BernoulliRBM gibbs (the next step's draws);
#: MinCovDet correct_covariance and reweight_covariance, densify and sparsify (the coefficients' form);
#: NearestNeighborMatch match and estimate_att (they are its fit); a sample (its own seed)
DERIVED_RIDER_CALLS = frozenset((
    "predict", "predict_proba", "predict_log_proba", "decision_function", "transform", "inverse_transform", "score",
    "score_samples", "apply",
    "predict_survival_function", "predict_cumulative_hazard", "predict_cumulative_hazard_function", "predict_median",
    "predict_percentile", "predict_expectation", "predict_partial_hazard", "predict_log_partial_hazard",
    "survival_function_at_times", "cumulative_hazard_at_times", "cumulative_density_at_times",
    "staged_predict", "staged_predict_proba", "staged_decision_function", "staged_score", "decision_path",
    "get_precision", "get_covariance", "mahalanobis", "get_support", "get_feature_names_out", "state_dict",
    "hidden_sequence", "get_level", "get_trend", "get_season",
    "decode", "effect", "ate", "effect_interval", "ate_interval", "att_interval", "conf_int", "cov_params",
    "get_leaf_values", "approximate_predict", "membership_vector", "all_points_membership_vectors", "dbscan_clustering",
    "pseudotime", "to_nmtran"))
#: the reading methods of ONE family whose name does something else elsewhere (audit w1438): ARIMA's forecast reads the fit,
#: where Croston's fits and GARCH's, asked a horizon longer than the fit's, fits again; a recurrent estimator's step carries
#: the state it is handed and answers the next, where an optimizer's or a schedule's advances
DERIVED_RIDER_CALLS_OF = {"FORECAST": frozenset(("forecast",)), "SEQUENCE": frozenset(("step",))}


#: the keywords by which a call draws (its own seed, or a generator it advances) or moves the state to a device: a call
#: that gives one, or a method that takes one of the drawing ones, is never derived
DRAWING_KEYWORDS = frozenset(("random_state", "seed", "rng", "generator", "qrng"))
DEVICE_KEYWORDS = frozenset(("device", "devices"))
#: the values by which a construction, a fit or a call may write the caller's array: {name: the value that does}
WRITES_INPUT = {"copy": False, "copy_X": False, "copy_x": False, "copy_X_train": False, "inplace": True}


def _method_row(e, method):
    """Method `method` of class row `e` (the manifest's), or None."""
    return next((m for m in (e or {}).get("methods") or [] if isinstance(m, dict) and m.get("name") == method), None)


def _row_changes_state(row, gen):
    """Whether a method's manifest row says it changes its estimator. The manifest holds the schema's answer
    (tools/ops/gen_member_schema.py `method_changes_state`: a fit, an answer that is the estimator, the method's or its
    file's "changes_state") as one bit of "inputs_word" and nowhere else; a row without the word is not known, so it
    may change it. (Audit w1372: the schema's own words "changes_state" and "output": "self" were asked of this row,
    which has neither, so no method was ever found to change anything.)"""
    word = row.get("inputs_word")
    return not isinstance(word, int) or bool(word & gen.INPUT_BITS["changes_state"])


def _row_known_to_read(call, e, gen):
    """Whether the method of a WRITTEN rider's digested `call` has a row of class row `e` that says it changes nothing."""
    row = _method_row(e, str(call.get("method") or ""))
    return row is not None and not _row_changes_state(row, gen)


def _call_reads_only(call, e, gen):
    """Whether a test's digested `call` only reads the fitted state of class row `e` (the manifest's; None: not known):
    its method is of DERIVED_RIDER_CALLS (or of its family's: DERIVED_RIDER_CALLS_OF), its row neither changes the state
    (`_row_changes_state`), nor answers a new one, nor takes a seed or a generator, and the call names no device and
    digests no other state ("then_digest")."""
    method = call.get("method") if isinstance(call, dict) else None
    listed = method in DERIVED_RIDER_CALLS or method in DERIVED_RIDER_CALLS_OF.get((e or {}).get("family"), ())
    row = _method_row(e, method) if listed else None
    if row is None or _row_changes_state(row, gen) or call.get("then_digest"):
        return False
    if any(isinstance(o, dict) and o.get("kind") in ("state", "self") for o in row.get("outputs") or []):
        return False
    given = {c.get("param") for c in call.get("keywords") or [] if isinstance(c, dict)}
    takes = {p.get("name") for p in row.get("params") or [] if isinstance(p, dict)}
    return not (given & DEVICE_KEYWORDS or (given | takes) & DRAWING_KEYWORDS)


def _setting_changes_state(e, construct):
    """Whether class row `e`, constructed with `construct`, has a method that changes it under that setting (the schema's
    "changes_state_when", tools/ops/gen_member_schema.py `check_changes_state`: IterativeImputer(sample_posterior=True), whose
    every transform takes the next draws, x_prep/meta_iterimp_owner.mojo `rng`, `post_step`). A value left out is the
    parameter's default."""
    given = {c.get("param"): c.get("value") for c in construct or [] if isinstance(c, dict)}
    defaults = {p.get("name"): p.get("default") for p in e.get("params") or [] if isinstance(p, dict)}
    for m in e.get("methods") or []:
        when = m.get("changes_state_when") if isinstance(m, dict) else None
        if when and exact_text(given.get(when["param"], defaults.get(when["param"]))) not in map(exact_text, when["not_in"]):
            return True
    return False


def _shares_nothing(src, by_class, gen):
    """Whether what a plain test makes and is given holds nothing its call could move for another test on the same fit
    (section note "nothing else is moved"): its class and its makes are no neural layer (one made with no seed draws
    from the default sequence), every make is of a known class none of whose methods but its fits changes it (a stream
    its draws advance does), no value lets the library write the caller's array and no setting makes a later call change
    the state (`_setting_changes_state`)."""
    own = {"estimator": src.get("estimator"), "construct": src.get("construct")}
    for k, made in enumerate([own] + list(src.get("makes") or [])):
        e = by_class.get(made.get("estimator") or "")
        if (e is None or e.get("family") == "NN_LAYER" or made.get("call_make")
                or _setting_changes_state(e, made.get("construct"))):
            return False
        if k > 0 and any(_row_changes_state(m, gen) and m.get("op") not in ("FIT", "PARTIAL_FIT")
                         for m in e.get("methods") or [] if isinstance(m, dict)):
            return False
    values = list(src.get("construct") or []) + list(src.get("fit_keywords") or [])
    values += (src.get("call") or {}).get("keywords") or []
    for made in src.get("makes") or []:
        values += made.get("construct") or []
    return not _writes_input(values)


def _writes_input(values):
    """Whether one of the named `values` ([{"param", "value"}]) lets the library write the caller's array."""
    return any(isinstance(c, dict) and (
        (c.get("param") in WRITES_INPUT and c.get("value") is WRITES_INPUT[c["param"]])
        or (str(c.get("param")).startswith("overwrite_") and c.get("value") is True)) for c in values)


#: the kinds of a construct value a default is compared in, with the one type of a default that can equal it
DEFAULT_TYPES = {"bool": bool, "int": int, "float": float, "str": str}


# A DEFAULT WRITTEN OUT (lane w1429; audit w1438, which read what the run does with one). The reader gives every hook, packer
# and refusal a parameter's FINAL value: the given one, else a copy of the schema's default (core/member_schema.mojo
# `_finals`), so a value of the default's own kind and bits is the same construction. What still tells the two apart is not
# taken for the same:
#   None                a None left out is marked (core/member_schema_types.mojo SCHEMA_NONE_UNSET), and a None default is where
#                       a parameter is resolved from the others or from the data (GradientBoosting's boosting_type, a
#                       bandwidth): never equal. That was why family GBDT stood apart as a whole; its other defaults are
#                       finals like any class's
#   another kind        1.0 for the default 1, or 1 for 1.0: a count is not a share (min_samples_leaf, max_features)
#   -0.0 for 0.0        another word in the packed settings, which the state's digest holds
#   an attribute of the parameter's name   it may answer the value "as given" (core/member_schema_run.mojo
#                       `schema_attribute_given_text`)
#   a made state        the class that takes it may read the names it was given (xtrees/explain_member.mojo: a
#                       VotingClassifier's "voting"): its construction is compared as it is written


def _is_default(c, p):
    """Whether construct entry `c` ({"param", "kind", "value"}) writes out the default of the manifest's parameter `p`: the
    same kind and the same bits (section note A DEFAULT WRITTEN OUT); a default the manifest states in another form than its
    value is never taken for it."""
    if (not set(c) <= {"param", "kind", "value"} or "default" not in p or p.get("required")
            or any(k in p for k in ("default_python", "default_number", "default_estimator"))):
        return False
    value, default, kind = c.get("value"), p["default"], DEFAULT_TYPES.get(c.get("kind"))
    return kind is not None and type(default) is kind and type(value) is kind and repr(default) == repr(value)


def canonical_construct(items, e):
    """A construction's entries of class row `e` in the one form equal constructions share: a float parameter's value a
    float, its defaults left out, in the order of the names. Left as it is written where a name is given twice or is none of
    the class's own (an alias), or the class is not known."""
    items = [dict(c, value=float(c["value"])) if isinstance(c, dict) and c.get("kind") == "float"
             and type(c.get("value")) is int else c for c in items or []]
    params = {p.get("name"): p for p in (e or {}).get("params") or [] if isinstance(p, dict)}
    names = [c.get("param") if isinstance(c, dict) else None for c in items]
    if not items or len(set(names)) != len(names) or any(n not in params for n in names):
        return items
    shown = {a.get("name") for a in e.get("attributes") or [] if isinstance(a, dict)}
    return sorted((c for c in items if c["param"] in shown or not _is_default(c, params[c["param"]])),
                  key=lambda c: c["param"])


def canonical_fit(src, by_class):
    """Everything of a test's source but its own words (RIDER_OWN_WORDS) and its calls, in the form in which two sources
    that make one fit are equal (section note "the same fit"): a word left out is its empty form, the test's own
    construction is `canonical_construct`'s. Makes, arrays, references, grids and fit keywords are compared as they are
    written."""
    out = {k: x for k, x in src.items() if k not in RIDER_OWN_WORDS and k != "calls" and x not in (None, False, [], {})}
    out["construct"] = canonical_construct(src.get("construct"), by_class.get(src.get("estimator") or ""))
    return out


def _array_numbers(x):
    """A value with the numbers of each float array it holds ({"dtype": "F32" | "F64", "data" | "values"}) as floats, which is
    how its bytes are written (`array_bytes`); every other number as it stands."""
    if isinstance(x, dict):
        floats = x.get("dtype") in ("F32", "F64")
        return {k: [float(v) if type(v) is int else v for v in y] if floats and k in ("data", "values") and isinstance(y, list)
                else _array_numbers(y) for k, y in x.items()}
    return [_array_numbers(v) for v in x] if isinstance(x, list) else x


def exact_text(x):
    """A value of a test's source as one text, equal for two values only where the run is given the same: 1, 1.0, True, 0.0 and
    -0.0 are five (section note "the same fit"); a float array's numbers are floats however they are written."""
    return json.dumps(_array_numbers(x), sort_keys=True, default=str)


def fit_text(src, by_class):
    """`canonical_fit` as its `exact_text`: what two tests of one fit have in common, and no others."""
    return exact_text(canonical_fit(src, by_class))


#: a call that fits the state it runs on (a prefix without one shares nothing worth sharing)
FITS = re.compile(r"(?:fit|fit_\w+|partial_fit)")
#: the words a call after the branch of a shared prefix may hold (where the tamper's word lies is asked apart)
TAIL_CALL_WORDS = frozenset(("method", "arrays", "values", "keywords", "digest", "expect", "note", "on", "tamper"))


def _tail_reads_only(call, e, gen):
    """Whether a call after the branch of a shared prefix only reads the fitted state of class row `e` (section note A
    SHARED PREFIX OF CALLS): on the test's own state, its values and arrays its own, `_call_reads_only` of its method and
    names, and nothing that writes the caller's array."""
    if not isinstance(call, dict) or any(x for k, x in call.items() if k not in TAIL_CALL_WORDS) or call.get("on", -1) != -1:
        return False
    given = call.get("keywords") or []
    if isinstance(given, dict):
        given = [{"param": k, "value": x} for k, x in given.items()]
    values = list(call.get("values") or []) + list(call.get("arrays") or [])
    if any(not isinstance(v, dict) or any(str(k).startswith("ref") for k in v) for v in values):
        return False  # (an earlier call's answer, a make, the state itself)
    given = list(given) + [{"param": v.get("key"), "value": bool(v.get("integer")) if v.get("kind") == "bool" else None}
                           for v in call.get("values") or []]
    return _call_reads_only(dict(call, keywords=given), e, gen) and not _writes_input(given)


def _sees_what_is_left(calls):
    """Whether one of an owner's `calls` after the branch could read what a rider's call left in the state or the process
    (section note "what a call leaves"): an attribute read, the state saved, loaded back or handed over, a make, or a
    function (the transfers, launches and answers the process counted). Up to the next fit of the state, which drops what
    was left."""
    for call in calls:
        if not isinstance(call, dict) or not call.get("method") or call.get("function") or call.get("make") or call.get("load"):
            return True
        if call["method"] == "fit" and call.get("on", -1) == -1:
            return False
        if str(call["method"]).startswith(member_schema().VERIFY_ATTRIBUTE_CALL):
            return True
        given = list(call.get("values") or []) + list(call.get("arrays") or [])
        if any(not isinstance(v, dict) or "saved" in v or v.get("ref") == "lane" for v in given):
            return True
    return False


def _unmarked_call(call):
    """A call as its `exact_text`, without the words that are each test's own: its digest mark, its expectations, its note."""
    return exact_text({k: x for k, x in call.items() if k not in ("digest", "expect", "note")}
                      if isinstance(call, dict) else call)


def _tamper_call(calls):
    """The call whose input a tamper run moves (core/verify_run.mojo `_calls_digest`): the marked one, else the first that
    gives a float32 array; -1 none is known."""
    for k, c in enumerate(calls):
        if c.get("tamper"):
            return k
    for k, c in enumerate(calls):
        if any(isinstance(a, dict) and (a.get("dtype") == "F32" or a.get("from") == "x") and "ref" not in a
               and not a.get("absent") for a in c.get("arrays") or []):
            return k
    return -1


def prefix_shared(theirs, mine, e, gen):
    """How many leading calls of the source `mine` its owner's source `theirs` makes for it (section note A SHARED PREFIX OF
    CALLS; both of one `canonical_fit`, of class row `e`); 0 when it may not ride on that run."""
    a, b = theirs.get("calls") or [], mine.get("calls") or []
    n = 0
    while n < min(len(a), len(b)) and _unmarked_call(a[n]) == _unmarked_call(b[n]):
        n += 1
    tamper = _tamper_call(b)
    if (not any(FITS.fullmatch(str(c.get("method") or "")) for c in b[:n]) or not 0 <= tamper < n
            or _tamper_call(a) != tamper or not any(c.get("digest") for c in b)
            or not all(_tail_reads_only(c, e, gen) for c in b[n:]) or (b[n:] and _sees_what_is_left(a[n:]))):
        return 0
    return n


def _check_prefix_rider(lane, owner, by_class, where):
    """The proof of a rider of a shared prefix (section note), from the two sources and the number alone. Raises
    TableError."""
    gen = member_schema()
    mine, theirs, n = lane.get("src") or {}, owner.get("src") or {}, lane["shared_calls"]
    for held in (mine, theirs):
        words = _words_beyond(held, True)
        if words or held.get("call") or held.get("fit_method") or lane["kind"] != 0:
            raise TableError("%s: a test of a shared prefix is of the multi-call form alone (it holds %s)" % (
                where, ", ".join(words) or "a call, a fixture fit or a function"))
    if fit_text(mine, by_class) != fit_text(theirs, by_class):
        raise TableError("%s: the rider's construction, makes, fixture or fit differ from its owner's" % where)
    a, b = theirs.get("calls") or [], mine.get("calls") or []
    if not 0 < n <= min(len(a), len(b)) or [_unmarked_call(c) for c in a[:n]] != [_unmarked_call(c) for c in b[:n]]:
        raise TableError("%s: the rider's first %s calls are not its owner's" % (where, n))
    if not any(FITS.fullmatch(str(c.get("method") or "")) for c in b[:n]):
        raise TableError("%s: no call of the shared prefix fits" % where)
    e = by_class.get(mine.get("estimator") or "")
    for c in b[n:]:
        if not _tail_reads_only(c, e, gen):
            raise TableError("%s: the rider's call %r after the shared ones may change what its owner reads" % (
                where, c.get("method") if isinstance(c, dict) else c))
    if b[n:] and _sees_what_is_left(a[n:]):
        raise TableError("%s: a call of its owner after the shared ones reads what the rider's calls may leave" % where)
    if not 0 <= _tamper_call(b) < n or _tamper_call(a) != _tamper_call(b):
        raise TableError("%s: the tamper's word is not one of the shared calls'" % where)
    if not any(c.get("digest") for c in b):
        raise TableError("%s: the rider digests no call" % where)


#: the words of a source that only describe or judge the test (never why it may not share a fit)
DESCRIBING_WORDS = frozenset(("call", "expect", "expect_source", "note", "name", "lane", "old_case", "profile"))


def _words_beyond(src, calls):
    """The words of a source beyond the plain form (DERIVED_PLAIN_WORDS, and "calls" for a test of calls), sorted."""
    plain = DERIVED_PLAIN_WORDS | DESCRIBING_WORDS | (frozenset(("calls",)) if calls else frozenset())
    return sorted(k for k, x in src.items() if x and k not in plain)


def _alone_why(lane, twins, moved, by_class, gen):
    """Why a test may share no fit by derivation, in words (the listing's "reason": `fit_repeats`); "" when it may."""
    src = lane.get("src") or {}
    if lane["kind"] != 0:
        return "a function's test: its states are made and read inside one function's run"
    if lane.get("own"):
        return "a class's own conformance form: it hands y over by another rule"
    calls = bool(src.get("calls"))
    if not calls and not src.get("fit_method"):
        return "fits nothing"
    if calls and not any(isinstance(c, dict) and FITS.fullmatch(str(c.get("method") or "")) for c in src["calls"]):
        return "fits nothing"
    if lane["name"] in twins:
        return "another test is compared with it by name"
    words = _words_beyond(src, calls)
    if words or src.get("before_fit"):
        return "holds " + ", ".join(words or ["before_fit"])
    if calls and (src.get("fit_method") or src.get("call")):
        return "fits its fixture before its calls"
    if not calls and lane["name"] in moved:
        return "a written rider of it may change the fitted state, or reads what a call leaves in it"
    if not calls and src.get("call") and not _call_reads_only(src["call"], by_class.get(src.get("estimator")), gen):
        return "its call is not known to only read: " + str(src["call"].get("method"))
    if not _shares_nothing(src, by_class, gen):
        return "a neural layer, a stream or an unknown class is made, an input may be written, or a later call draws"
    return ""


def _sharing_facts(lanes, by_class, gen):
    """(the tests that own written riders, those another names as its twin, and (audit w1372) the owners with a written rider
    whose call may change the one fitted state, or (audit w1438) reads an attribute, which a derived rider's call before it
    may have set: no derived rider joins them)."""
    written = [lane for lane in lanes if lane.get("fit_of") and not lane.get("derived_rider")]

    def apart(src):
        call = src.get("call") or {}
        return (str(call.get("method") or "").startswith(gen.VERIFY_ATTRIBUTE_CALL)
                or not _row_known_to_read(call, by_class.get(src.get("estimator")), gen))
    return ({lane["fit_of"] for lane in written}, {lane["same_as"] for lane in lanes if lane.get("same_as")},
            {lane["fit_of"] for lane in written if lane["kind"] == 0 and apart(lane.get("src") or {})})


def _derive_prefix_riders(group, owners, by_class, gen):
    """A SHARED PREFIX OF CALLS (section note) among the tests `group` of one `canonical_fit`: marks each that may ride on an
    earlier one's run, with `lane["shared_calls"]`; returns how many."""
    def last_moving(lane):
        calls, e = lane["src"]["calls"], by_class.get(lane["src"].get("estimator") or "")
        return max((k for k, c in enumerate(calls) if not _tail_reads_only(c, e, gen)), default=-1)
    heads, derived = [], 0
    for lane in sorted(group, key=lambda l: (l["name"] not in owners, -last_moving(l))):  # (stable: the table's order)
        e = by_class.get(lane["src"].get("estimator") or "")
        for head in heads if lane["name"] not in owners else ():
            n = prefix_shared(head["src"], lane["src"], e, gen)
            if n:
                lane["fit_of"], lane["derived_rider"], lane["shared_calls"] = head["name"], True, n
                derived += 1
                break
        else:
            heads.append(lane)
    return derived


def derive_riders(lanes, by_class):
    """THE DERIVED RIDERS (section note): marks `lane["fit_of"]` (and `lane["derived_rider"]`, and for a shared prefix
    `lane["shared_calls"]`) on every test that may ride on another's fit and is not written as a rider; returns how many.
    Before `check_riders`, which proves each."""
    gen = member_schema()
    owners, twins, moved = _sharing_facts(lanes, by_class, gen)
    groups, prefixes = {}, {}
    for lane in lanes:
        if lane.get("fit_of") or _alone_why(lane, twins, moved, by_class, gen):
            continue
        key = fit_text(lane["src"], by_class)
        (prefixes if lane["src"].get("calls") else groups).setdefault(key, []).append(lane)
    derived = sum(_derive_prefix_riders(group, owners, by_class, gen) for group in prefixes.values() if len(group) > 1)
    for group in groups.values():
        if len(group) < 2:
            continue
        head = (next((l for l in group if l["name"] in owners), None)
                or next((l for l in group if not (l.get("src") or {}).get("call")), None) or group[0])
        for lane in group:
            if lane is head or lane["name"] in owners or not lane["src"].get("call"):
                continue
            lane["fit_of"] = head["name"]
            lane["derived_rider"] = True
            derived += 1
    return derived


def _fit_signature(lane, by_class):
    """What a test's fit depends on, as a value equal for two tests that fit the same thing: its `canonical_fit` and its
    calls through the last that fits, or a function's test's made states; None for a test that fits nothing, and for a
    class's own form (one a class)."""
    src = lane.get("src") or {}
    if lane["kind"] != 0:
        makes = (src.get("verify") or {}).get("makes") if isinstance(src.get("verify"), dict) else None
        return {"makes": makes} if any(isinstance(m, dict) and m.get("fit_arrays") for m in makes or []) else None
    calls = src.get("calls") or []
    last = max((k for k, c in enumerate(calls)
                if isinstance(c, dict) and FITS.fullmatch(str(c.get("method") or ""))), default=-1)
    if lane.get("own") or (not src.get("fit_method") and last < 0):
        return None
    return dict(canonical_fit(src, by_class), calls=[_unmarked_call(c) for c in calls[:last + 1]])


def fit_repeats(lanes, by_class, units):
    """THE REPEATED FITS of a table whose riders are marked (lane w1429; `--repeats FILE`): (the listing's text, its
    summary line). One row per fit that several tests make: the unit of the first, its class and a digest of the
    fit (`_fit_signature`), the tests, how many ride on it as written, how many by derivation, how many of these on a
    shared prefix of calls, the fits still run, and why the tests beyond the first owner run their own."""
    gen = member_schema()
    _owners, twins, moved = _sharing_facts(lanes, by_class, gen)
    groups = {}
    for lane in lanes:
        signature = _fit_signature(lane, by_class)
        if signature is not None:
            text = exact_text([lane["kind"], signature])
            groups.setdefault(hashlib.sha256(text.encode()).hexdigest()[:12], []).append(lane)
    rows, totals = [], [0, 0, 0, 0, 0]
    for digest, group in groups.items():
        riders = [lane for lane in group if lane.get("fit_of")]
        derived = [lane for lane in riders if lane.get("derived_rider")]
        prefix = [lane for lane in derived if lane.get("shared_calls") is not None]
        counts = (len(group), len(riders) - len(derived), len(derived), len(prefix), len(group) - len(riders))
        totals = [a + b for a, b in zip(totals, counts)]
        if len(group) < 2:
            continue
        # (the first test that rides on nothing is the one fit the group needs)
        alone = [lane for lane in group if not lane.get("fit_of")][1:]
        why = sorted({_alone_why(lane, twins, moved, by_class, gen) or (
            "its calls after the fit change the state or name an earlier answer, or the tamper's word is given after it"
            if (lane.get("src") or {}).get("calls") else "it digests the fitted state, as its group's owner does, or owns riders")
            for lane in alone})
        src = group[0].get("src") or {}
        rows.append("\t".join((units[group[0]["table"]], "%s %s" % (src.get("estimator") or src.get("function") or "-", digest))
                              + tuple(str(n) for n in counts) + ("; ".join(why) or "-", group[0]["name"])))
    text = "\n".join(["# WRITTEN BY tools/ops/gen_verify_table.py --repeats; the fits that several verify tests make",
                      "unit\tfit\ttests\twritten_riders\tderived_riders\tof_them_on_a_shared_prefix\tfits_run\t"
                      "why_the_others_fit\tfirst_test"] + sorted(rows)) + "\n"
    return text, ("%d tests of %d fits: %d ride as written, %d by derivation (%d of them on a shared prefix of calls); %d fits "
                  "run, %d of them repeat another" % (totals[0], len(groups), totals[1], totals[2], totals[3], totals[4],
                                                     totals[4] - len(groups)))


# ---- THE EXPECTED ANSWER (2026-12-14; docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md "Expected values in the same
# fit"). A lane whose source is a conformance case carries that case's `expect` list (the same case, the same inputs:
# the lane IS the case's call), so the core verify judges the outputs of its one fit by the rule the C runner
# capi/tests/function_smoke.c replays the case with (core/verify_run.mojo `_answer_check`). ONE source of expectations:
# capi/tests/conformance.d (written from the case files by tools/ops/gen_function_schema.py); nothing here states a
# value of its own. A lane with no such case is digest only and LISTED (`expectations_tsv_text`).

#: an expectation's form bits (core/verify_types.mojo VERIFY_EXPECT_*: the same numbers)
EXPECT_VALUES = 1
EXPECT_LEADING = 2
EXPECT_TEXT = 4
EXPECT_CONTAINS = 8
EXPECT_DTYPE = 16
EXPECT_SHAPE = 32
#: a case expectation's dtype name -> its MOJOLEARN_DTYPE_* code (the arrays' codes, and the time word the C runner's
#: loader knows: capi/tests/function_cases_load.h `fcl_dtype`, capi/mojolearn_core.h MOJOLEARN_DTYPE_DATETIME_NS 15)
EXPECT_DTYPE_CODES = dict(DTYPE_CODES, DATETIME_NS=15)


def expectation_lines(expect, where):
    """The statements of a conformance case's `expect` list (tools/ops/gen_function_schema.py CASE_EXPECT_KEYS: name,
    values, tolerance, text, contains, dtype, shape) as the lane's expectation entries (core/verify_types.mojo
    VerifyLane expect_*), one entry per expectation with every per-entry list appended once, in the case's order. The
    form follows the C runner: a stated dtype is judged; a text (exact) or a contained text is judged INSTEAD of
    values (function_smoke.c `replay_case` continues past the values); else the values within the tolerance (0: the
    same float64 bits); a stated shape is judged too (the C runner does not read it). A verify test's own expectation
    (core/schema/verify_lanes.d) may state a property INSTEAD of values where the method's rule fixes no value (lane
    w701b, nn.init.sparse_: which rows are zeroed is a random stream's): "range" [lo, hi], every element in it,
    "column_zeros" k, exactly k zeros in each column, or "in_set" [v, ..], every element one of the values (lane w801,
    a sketch's rows, whose signs are a random stream's), or "eigenvectors_of" the matrix A with its "eigenvalues" w: the
    columns V satisfy A V = V diag(w) and V^H V = I within the tolerance (a repeated eigenvalue fixes no basis), or (lane
    w1035) a "relation" of tools/ops/verify_relations.py (a random split's sides are every row once). A malformed
    expectation refuses the table (TableError): a case the C runner can read is one this generator can."""
    lines = []
    for x in expect:
        if not isinstance(x, dict) or not isinstance(x.get("name"), str):
            raise TableError("%s: an expectation is {name, values | text | contains, tolerance, dtype, shape}" % where)
        form, values, text = 0, [], ""
        # audit w749a: an expectation of ONE COLUMN ("column": "cpu" | "gpu"; core/verify_types.mojo
        # VERIFY_EXPECT_ON_CPU / _ON_GPU) and an output the call must NOT answer on it ("absent": true), so a
        # function's verify test can state its "notices" present on a GPU library and absent on the CPU one
        # (core/host_ran.mojo). The column is a bit of the entry's form; an entry of both columns has neither.
        column = x.get("column", "any")
        if column not in EXPECT_COLUMN_BITS:
            raise TableError("%s: expectation %s states column %r, which is none of %s" % (
                where, x["name"], column, ", ".join(EXPECT_COLUMN_BITS)))
        if column != "any" or x.get("absent"):
            rest = {k: v for k, v in x.items() if k not in ("column", "absent")}
            if x.get("absent"):
                if set(rest) - {"name", "note"}:
                    raise TableError("%s: an absence is one expectation of its own: {name, absent: true, column}"
                                     % where)
                lines += entry_lines(x["name"], EXPECT_ABSENT | EXPECT_COLUMN_BITS[column], [], 0, "", -1, None)
                continue
            marked = "    lane.expect_forms.append("
            for line in expectation_lines([rest], where):
                if line.startswith(marked):
                    line = "%s%d)" % (marked, int(line[len(marked):-1]) | EXPECT_COLUMN_BITS[column])
                lines.append(line)
            continue
        if "eigenvectors_of" in x:
            w, a = x.get("eigenvalues") or [], x["eigenvectors_of"]
            if (set(x) != {"name", "eigenvectors_of", "eigenvalues", "tolerance"} or not w
                    or len(a) not in (len(w) ** 2, 2 * len(w) ** 2) or not x["tolerance"] > 0):
                raise TableError("%s: eigenvectors are one expectation of their own: {name, eigenvectors_of: the n x n "
                                 "matrix, eigenvalues: [n], tolerance above 0}" % where)
            lines += entry_lines(x["name"], EXPECT_EIGENVECTORS, list(w) + list(a), x["tolerance"], "", -1, None)
            continue
        if VF.is_file_or_digest(x):
            held = VF.read_file_or_digest(x)
            if held is None:
                raise TableError("%s: expectation %s is no statement of a file or a digest (tools/ops/verify_files.py)"
                                 % (where, x["name"]))
            lines += file_lines(held)
            continue
        if "relation" in x:
            held = VR.read_relation(x)
            if held is None:
                raise TableError("%s: expectation %s states no relation of tools/ops/verify_relations.py (its word, that "
                                 "word's keys, and values not every answer meets)" % (where, x["name"]))
            lines += relation_lines(held)
            continue
        if "text_in" in x:
            # lane w863: a TEXT that is one of a closed set (one that ends in '*' a beginning): what is judged of an
            # answer naming the library's own column, with "column" beside it
            listed = x["text_in"]
            if (set(x) - {"note"} != {"name", "text_in"} or not isinstance(listed, list) or not listed
                    or not all(isinstance(t, str) and t and "|" not in t for t in listed)):
                raise TableError("%s: a closed set of texts is one expectation of its own: {name, text_in: [texts "
                                 "without '|']}" % where)
            lines += entry_lines(x["name"], EXPECT_TEXT_IN, [], 0, "|".join(listed), -1, None)
            continue
        stated = [k for k in ("range", "column_zeros", "in_set") if k in x]
        if stated:
            if (len(x) != 2 or (stated[0] == "range" and len(x["range"]) != 2)
                    or (stated[0] == "in_set" and not x["in_set"])):
                raise TableError("%s: a property is one expectation of its own: {name, range: [lo, hi]}, {name, "
                                 "column_zeros: k} or {name, in_set: [v, ..]}" % where)
            forms = {"range": EXPECT_RANGE, "column_zeros": EXPECT_COLUMN_ZEROS, "in_set": EXPECT_IN_SET}
            given = x[stated[0]]
            lines += entry_lines(x["name"], forms[stated[0]], [given] if stated[0] == "column_zeros" else list(given), 0,
                                 "", -1, None)
            continue
        if "dtype" in x:
            if x["dtype"] not in EXPECT_DTYPE_CODES:
                raise TableError("%s: expectation %s states dtype %r, which is no MOJOLEARN_DTYPE_ name here" % (
                    where, x["name"], x["dtype"]))
            form |= EXPECT_DTYPE
        shape = x.get("shape")
        if shape is not None:
            form |= EXPECT_SHAPE
        if "text" in x:
            form |= EXPECT_TEXT
            text = x["text"]
        elif "contains" in x:
            form |= EXPECT_CONTAINS
            text = x["contains"]
        else:
            form |= EXPECT_VALUES
            values = list(x.get("values") or [])
        lines += entry_lines(x["name"], form, values, x.get("tolerance", 0) or 0, text,
                             EXPECT_DTYPE_CODES[x["dtype"]] if "dtype" in x else -1, shape)
    return lines


def file_lines(held, bit=0):
    """Lane w1035: one statement of a file or a digest (tools/ops/verify_files.py `read_file_or_digest`'s form) as an
    entry: a file's text (its name the file: core/verify_run.mojo `_file_check`), the output that is a file's SHA-256, or
    a plain text. `bit`: the entry's column."""
    name = held["name"]
    if "sha256_of_file" in held:
        return entry_lines(name, EXPECT_FILE_SHA256 | bit, [], 0.0, held["sha256_of_file"], -1, None)
    form = EXPECT_TEXT if "text" in held else EXPECT_CONTAINS
    return entry_lines(name, form | (EXPECT_FILE if VF.file_named(name) else 0) | bit, [], 0.0,
                       held["text"] if "text" in held else held["contains"], -1, None)


def relation_lines(held, bit=0):
    """Lane w1035: one relation (tools/ops/verify_relations.py `read_relation`'s form) as an entry: its word and the
    outputs or the statistic it names are the entry's text, its numbers the entry's values (core/verify_run.mojo
    `_relation_check`). `bit`: the entry's column."""
    return entry_lines(held.get("name", ""), EXPECT_RELATION | bit, held["values"], held["atol"], VR.relation_text(held),
                       -1, None)


def entry_lines(name, form, values, tolerance, text, dtype, shape):
    """One expectation entry's statements (core/verify_types.mojo VerifyLane expect_*: every per-entry list appended
    once; its values and its extents the next ones of their lists). `shape` None: none stated (rank -1)."""
    lines = ["    lane.expect_names.append(String(%s))" % mojo_string(name),
             "    lane.expect_forms.append(%d)" % form,
             "    lane.expect_counts.append(%d)" % len(values)]
    for value in values:
        lines.append("    lane.expect_values.append(Float64(%s))" % mojo_f64(value))
    lines += ["    lane.expect_tolerances.append(Float64(%s))" % mojo_f64(tolerance),
              "    lane.expect_texts.append(String(%s))" % mojo_string(text),
              "    lane.expect_dtypes.append(%d)" % dtype,
              "    lane.expect_ranks.append(%d)" % (len(shape) if shape is not None else -1)]
    for extent in shape or []:
        lines.append("    lane.expect_extents.append(%d)" % int(extent))
    return lines


def oracle_lines(values, atol, name="", text=None, shape=None, contains=None, absent=None, column="any"):
    """One of the old verify commands' analytic oracles (an entry of a verify_lanes.json lane's "expect") as ONE
    expectation of the leading form (EXPECT_LEADING, name ""): the digested call's first numeric field's leading
    values within `atol` (core/verify_run.mojo `_leading_check`). Audit w692a (2026-12-23): an oracle that names a
    RESULT field of the digested call (`name`, a conformal estimator's y_pred_intervals beside its y_pred) is one
    values entry of that field, judged WHOLE by name (EXPECT_VALUES: its element count is the stated count;
    core/verify_run.mojo `_answer_check` -> `_expectation_check`, the form a function lane's entries take). Lane
    w695b: a named oracle with `text` is the TEXT field's exact text (EXPECT_TEXT, no values: tools/ops/
    gen_member_schema.py `lane_expect_oracles`). Lane w719: a named oracle with `shape` is the field's extents alone
    (EXPECT_SHAPE); one with `contains` a TEXT field's values, a newline after each (EXPECT_CONTAINS). Lane w749b: a
    named oracle with `absent` is a field the digested call must NOT answer (EXPECT_ABSENT, both columns: a
    function's `notices`; tools/ops/gen_member_schema.py `lane_expect_oracles`). Lane w930a: a named oracle of one
    `column` (EXPECT_COLUMN_BITS) is an entry the other columns pass over."""
    bit = EXPECT_COLUMN_BITS[column]
    if absent:
        return entry_lines(name, EXPECT_ABSENT | bit, [], 0.0, "", -1, None)
    if shape is not None:
        return entry_lines(name, EXPECT_SHAPE | bit, [], 0.0, "", -1, shape)
    if contains is not None:
        return entry_lines(name, EXPECT_CONTAINS | bit, [], 0.0, contains, -1, None)
    if text is not None:
        return entry_lines(name, EXPECT_TEXT | bit, [], 0.0, text, -1, None)
    if name:
        return entry_lines(name, EXPECT_VALUES | bit, values, atol or 0.0, "", -1, None)
    return entry_lines("", EXPECT_LEADING, values, atol or 0.0, "", -1, None)


def stated_oracle_lines(oracle):
    """`oracle_lines` of one oracle as tools/ops/gen_member_schema.py `lane_expect_oracles` hands it on."""
    if VF.is_file_or_digest(oracle):
        return file_lines(oracle, EXPECT_COLUMN_BITS[oracle.get("column", "any")])
    if "relation" in oracle:
        return relation_lines(oracle, EXPECT_COLUMN_BITS[oracle.get("column", "any")])
    return oracle_lines(oracle.get("values") or [], oracle.get("atol", 0.0), oracle.get("name", ""),
                        oracle.get("text"), oracle.get("shape"), oracle.get("contains"),
                        oracle.get("absent"), oracle.get("column", "any"))


def _entry_count(lines):
    """The expectation entries a lane's statements append."""
    return sum(1 for line in lines if line.startswith("    lane.expect_forms.append("))


def own_call_lines(calls, lines):
    """Lane w1031: A CALL'S OWN STATED OUTPUTS (a multi-call lane's call with an "expect", tools/ops/gen_member_schema.py
    VERIFY_CALLS_KEYS): each oracle an entry of the call's index in VerifyLane.expect_calls, judged on that call's RESULT
    fields in the lane's one run (core/verify_run.mojo `_calls_digest`), beside a state the call makes too. `lines`: the
    lane's statements so far, whose entries (the first digested call's) take the word -1. Nothing for any other lane."""
    out, tags = [], []
    for k, call in enumerate(calls or []):
        for oracle in call.get("expect") or []:
            out += stated_oracle_lines(oracle)
            tags.append(k)
    if tags:
        out += ["    lane.expect_calls.append(%d)" % c for c in [-1] * _entry_count(lines) + tags]
    return out


def own_expect(src):
    """Whether a lane's source states an answer of its own: its "expect", or (lane w1031) one of its calls'."""
    return bool(src.get("expect")) or any(isinstance(c, dict) and c.get("expect") for c in src.get("calls") or [])


# ---- AN ESTIMATOR LANE'S EXPECTED ANSWER (2026-12-15): the member cases (capi/tests/member_cases_*.json, the M records
# of capi/tests/conformance.d, replayed by capi/tests/member_cases_run.h) that make the lane's estimator with the
# lane's construction, fit it on the lane's fixture with the lane's fit keywords and call the lane's method on the same
# inputs ARE the lane's call: their expectations of that call are the lane's, judged in its one fit
# (core/verify_run.mojo `_call_digest`) by the C member runner's rule (`mc_expect`). The same single source: nothing
# here states a value of its own, and a case written later (the default-settings cases of lane/w311-default-cases,
# lane "defaults") joins the same way with no further code. A lane no case matches stays digest only and its row in
# EXPECTATIONS_TSV says why (`member_join`'s reason): a case that differs from the lane ONLY in the data the lane
# generates itself (its fixture) is counted apart: its expectation must be re-derived for the fixture independently,
# never copied from this library's output.

#: the member checks a lane carries (core/verify_types.mojo VERIFY_EXPECT_FINITE ...: the same numbers)
EXPECT_FINITE = 64
EXPECT_RANGE = 128
EXPECT_ROWS_SUM = 256
EXPECT_IN_SET = 512
#: the dtype words of the C member runner (capi/tests/member_cases_run.h `mc_dtype_code`; any other word fails there)
MEMBER_DTYPE_CODES = {w: DTYPE_CODES[w] for w in ("F32", "F64", "I32", "I64", "U8", "BF16", "U32", "I8", "C64", "C128",
                                                   "TEXT", "BOOL")}
#: an output the call answers under no name (core/verify_types.mojo VERIFY_EXPECT_ABSENT: the same number)
EXPECT_ABSENT = 1024
#: audit w749a: an entry of one column (core/verify_types.mojo VERIFY_EXPECT_ON_CPU / _ON_GPU: the same numbers), by
#: an expectation's "column" word
EXPECT_ON_CPU = 4096
EXPECT_ON_GPU = 8192
#: lane w930a: an entry of the Apple GPU library, or of every library but it (core/verify_types.mojo
#: VERIFY_EXPECT_ON_METAL / _OFF_METAL: the same numbers): a Session's record of its transfers, which a Metal context
#: makes where NVIDIA and AMD lend. A test that states one leaves the record out of its digest ("skip_fields")
EXPECT_ON_METAL = 65536
EXPECT_OFF_METAL = 131072
EXPECT_COLUMN_BITS = {"any": 0, "cpu": EXPECT_ON_CPU, "gpu": EXPECT_ON_GPU, "metal": EXPECT_ON_METAL,
                      "not_metal": EXPECT_OFF_METAL}
#: lane w701b: each column's count of zeros (core/verify_types.mojo VERIFY_EXPECT_COLUMN_ZEROS: the same number)
EXPECT_COLUMN_ZEROS = 2048
#: lane w801: the eigenvectors of a stated matrix (core/verify_types.mojo VERIFY_EXPECT_EIGENVECTORS: the same number)
EXPECT_EIGENVECTORS = 16384
#: lane w863: a text of a stated closed set (core/verify_types.mojo VERIFY_EXPECT_TEXT_IN: the same number)
EXPECT_TEXT_IN = 32768
#: lane w1035: a relation of tools/ops/verify_relations.py (core/verify_types.mojo VERIFY_EXPECT_RELATION: the same number)
EXPECT_RELATION = 262144
#: lane w1035: a TEXT output that is a scratch file's SHA-256, and a scratch file's own text (core/verify_types.mojo
#: VERIFY_EXPECT_FILE_SHA256 / VERIFY_EXPECT_FILE: the same numbers)
EXPECT_FILE_SHA256 = 524288
EXPECT_FILE = 1048576
#: VerifyLane.expect_calls' word of a fitted attribute's entry (core/verify_types.mojo VERIFY_CALL_ATTRIBUTES)
VERIFY_CALL_ATTRIBUTES = -2
#: audit w684a: VerifyLane.expect_calls' word of an entry of a function lane's AFTER call k is VERIFY_CALL_AFTER - k
#: (core/verify_types.mojo VERIFY_CALL_AFTER: the same number; `function_verify_lines`)
VERIFY_CALL_AFTER = -16
#: a member expectation's keys the core judges; an expectation with any other check (a selection, an apply, a
#: relation, bits, nan, count, distinct, partition, not_in, not_contains, monotone) stays the C runner's alone
#: ("positions" is a 1-based runner's word: the C runner ignores it)
MEMBER_CARRIED_KEYS = {"of", "column", "tolerance", "rtol", "abs", "note", "positions", "values", "text", "contains",
                       "dtype", "shape", "finite", "range", "rows_sum", "in_set", "answered", "absent"}
#: the lane forms a join reads: one fit of the lane's own state on its fixture, then its one call (anything else is
#: the lane's own setup, which no member case states)
JOIN_SETUP_KEYS = ("makes", "refs", "refs_call", "grid", "calls", "calls_first", "peer", "files", "fit_block",
                   "partial_fits", "fit_partial", "sample_weight", "set_params", "fit_source", "fit_output", "shards",
                   "resident", "expect_refusal", "skip_fields", "before_fit", "params", "arrays")
#: a fixture a join reads: its X (rows x cols float32), y and class codes; any other key (a text fixture's bytes, a
#: sequence's steps) is a form no member case states here
JOIN_FIXTURE_KEYS = {"rows", "cols", "x", "y", "y_codes", "classes"}


def member_entries(x):
    """(entries, why) of one normalized member expectation `x` (tools/ops/conformance_cases.py `_expect`): the lane
    entries (name, form, values, tolerance, text, dtype, shape) that judge it by mc_expect's rule, or ([], the reason
    it stays the C runner's alone). One member expectation is one entry for its values (or text) with its dtype and
    shape, and one more entry per other check (each contained phrase, finite, range, rows_sum, in_set)."""
    extra = sorted(k for k in x if k not in MEMBER_CARRIED_KEYS)
    if extra:
        return [], "checks %s" % ", ".join(extra)
    # audit w749a: an expectation of ONE COLUMN ("column": "cpu" | "gpu") is carried too, as a bit of every entry's
    # form (core/verify_types.mojo VERIFY_EXPECT_ON_CPU / _ON_GPU: the other column's library skips the entry). It
    # stayed the C runner's alone before, so no verify test could state "this notice is present on a GPU and absent
    # on the CPU"
    if x.get("column", "any") not in EXPECT_COLUMN_BITS:
        return [], "column %s" % x["column"]
    if x.get("column", "any") != "any":
        entries, why = member_entries({k: v for k, v in x.items() if k != "column"})
        bit = EXPECT_COLUMN_BITS[x["column"]]
        return [(n, f | bit, v, t, s, d, sh) for n, f, v, t, s, d, sh in entries], why
    if x.get("rtol") or x.get("abs"):
        return [], "rtol / abs"
    texts = [x.get("text", "")] + list(x.get("contains") or [])
    if any("{case_dir}" in t for t in texts):
        return [], "a text naming the case directory"
    if "dtype" in x and x["dtype"] not in MEMBER_DTYPE_CODES:
        return [], "dtype %s" % x["dtype"]
    name, tol = x.get("of", ""), float(x.get("tolerance") or 0.0)
    if x.get("absent"):
        if not name or any(k in x for k in ("values", "text", "contains", "dtype", "shape", "finite", "range",
                                            "rows_sum", "in_set")):
            return [], "an absence of no name or with a check of a present output"
        return [(name, EXPECT_ABSENT, [], 0.0, "", -1, None)], ""
    base, dtype = 0, -1
    if "dtype" in x:
        base, dtype = base | EXPECT_DTYPE, MEMBER_DTYPE_CODES[x["dtype"]]
    shape = list(x["shape"]) if "shape" in x else None
    if shape is not None:
        base |= EXPECT_SHAPE
    entries = []
    if "values" in x:
        entries.append((name, base | EXPECT_VALUES, [float(v) for v in x["values"]], tol, "", dtype, shape))
        base = 0
    if "text" in x:
        entries.append((name, base | EXPECT_TEXT, [], tol, x["text"], dtype if base else -1,
                        shape if base else None))
        base = 0
    for phrase in x.get("contains") or []:
        entries.append((name, base | EXPECT_CONTAINS, [], tol, phrase, dtype if base else -1, shape if base else None))
        base = 0
    if base or x.get("answered"):
        entries.append((name, base, [], tol, "", dtype if base else -1, shape if base else None))
    if x.get("finite"):
        entries.append((name, EXPECT_FINITE, [], tol, "", -1, None))
    if "range" in x:
        entries.append((name, EXPECT_RANGE, [float(v) for v in x["range"]], tol, "", -1, None))
    if "rows_sum" in x:
        entries.append((name, EXPECT_ROWS_SUM, [float(x["rows_sum"])], tol, "", -1, None))
    if "in_set" in x:
        entries.append((name, EXPECT_IN_SET, [float(v) for v in x["in_set"]], tol, "", -1, None))
    return entries, ""


def _number_list(values):
    return [float(v) for v in values]


def _construct_key(c):
    """A construct value ({param, kind, value, cols}) as a comparable word, None for a kind a join does not compare
    (a state, a list of states, a dict, a tree)."""
    kind, value = c.get("kind"), c.get("value")
    if isinstance(value, dict) or c.get("ref") or c.get("refs"):
        return None  # ({"zeros": n}, {"integers": ...}, a state: forms no member case writes)
    try:
        if kind == "float":
            return (c["param"], "float", float(value))
        if kind == "int" and not isinstance(value, bool):
            return (c["param"], "int", int(value))
        if kind == "bool":
            return (c["param"], "bool", bool(value))
        if kind == "str" and isinstance(value, str):
            return (c["param"], "str", value)
        if kind == "None":
            return (c["param"], "None", None)
        if kind in ("numbers", "array"):
            rows = value if kind == "numbers" or not c.get("cols") else [v for row in value for v in row]
            return (c["param"], kind, int(c.get("cols") or 0), tuple(_number_list(rows)))
        if kind in ("integers", "texts"):
            return (c["param"], kind, tuple(value))
    except (TypeError, ValueError):
        return None
    return None


def _value_key(v):
    """A call value (normalized: key, kind, number, integer, text, tuple, ...) as the word `_construct_key` gives the
    construct value of that key, None for a kind a join does not compare."""
    kind = v.get("kind")
    if v.get("from") or v.get("ref") or v.get("refs") or v.get("flags"):
        return None
    try:
        return _value_word(v, kind)
    except (TypeError, ValueError):
        return None


def _value_word(v, kind):
    if kind == "float":
        return (v["key"], "float", float(v.get("number", 0.0)))
    if kind == "int":
        return (v["key"], "int", int(v.get("integer", 0)))
    if kind == "bool":
        return (v["key"], "bool", bool(v.get("integer", 0)))
    if kind == "str":
        return (v["key"], "str", v.get("text"))
    if kind == "None":
        return (v["key"], "None", None)
    if kind == "numbers":
        return (v["key"], "numbers", 0, tuple(_number_list(v.get("tuple") or [])))
    if kind == "integers":
        return (v["key"], "integers", tuple(v.get("integers") or []))
    if kind == "texts":
        return (v["key"], "texts", tuple(v.get("texts") or []))
    return None


def _keys_of(items, of):
    """The sorted words of construct values (`of` _construct_key) or call values (_value_key); None when one is a
    kind a join does not compare."""
    keys = [of(i) for i in items or []]
    return None if any(k is None for k in keys) else sorted(keys, key=repr)


def _array_is(a, key, dtypes, shapes, data):
    """Whether normalized case array `a` is the literal array `key` of one of `dtypes`, one of `shapes`, holding
    `data` (compared as float64 values, in order)."""
    return (a.get("key") == key and a.get("dtype") in dtypes and list(a.get("shape") or []) in shapes
            and not a.get("ref") and "fill" not in a and "bits" not in a and "sparse" not in a
            and len(a.get("data") or []) == len(data) and _number_list(a.get("data") or []) == _number_list(data))


def _inputs_of(method):
    return {i.get("name"): i for i in (method or {}).get("inputs") or []}


def _lane_join_form(lane, fixtures, by_class):
    """(form, why): what a lane's run hands its estimator, in the member cases' words, or (None, the reason no case
    can be the lane's call). form: construct (`_keys_of`), fit_keywords, the fit's X / y arrays as the core gives
    them (core/verify_run.mojo `_fixture_fit`: y by `_y_as_codes`), the call's method, input and keywords. A lane of
    the estimator's own name (its conformance case's form, `_case_y`) gives y as codes where the fit's schema says
    codes; any other (a core/schema/verify_lanes.json lane, `_fixture_y_codes`) also where the estimator is a
    classifier, and never for a non-classifier ensemble."""
    src = lane.get("src") or {}
    call = src.get("call")
    if lane["kind"] != 0:
        return None, "a function lane"
    if not call:
        return None, "its digest is the fitted state: no call output to judge"
    if call.get("then_digest"):
        return None, "its digest is a make's state after the call"
    setup = [k for k in JOIN_SETUP_KEYS if src.get(k)]
    if setup:
        return None, "its own setup (%s)" % ", ".join(setup)
    fits = src.get("fit_method", "fit")
    estimator = src.get("estimator", lane["name"])
    case_y = estimator == lane["name"]  # (`_case_y`: no lane.estimator, and no makes, refs or grid: excluded above)
    if fits not in ("fit", "") or src.get("fit_form", "xy") != "xy":
        return None, "its own fit form (fit method or fit form)"
    name = src.get("fixture", "shared")
    fx = fixtures.get(name) or {}
    if name == "series_times" or set(fx) - JOIN_FIXTURE_KEYS or not isinstance(fx.get("x"), list):
        return None, "its fixture %s is a form no member case states here" % name
    e = by_class.get(estimator) or {}
    methods = {m.get("name"): m for m in e.get("methods") or []}
    # (fit_method "": a state the lane calls unfitted, a layer's forward: the case's first call is the lane's call)
    fit = _inputs_of(methods.get("fit")) if fits else {}
    x = fit.get("X")
    if fits and (x is None or x.get("optional") or str(x.get("shape", "")).count(",") != 1):
        return None, "its fit takes no plain rows x features X"
    if any(o.get("kind") == "state" for o in (methods.get(call["method"]) or {}).get("outputs") or []):
        # (core/verify_run.mojo `_call_digest` digests the state such a call makes, and judges no RESULT field)
        return None, "its call answers a state: its digest is that state's"
    construct = _keys_of(src.get("construct"), _construct_key)
    fit_keywords = _keys_of(src.get("fit_keywords"), _construct_key)
    keywords = _keys_of(call.get("keywords"), _construct_key)
    if construct is None or fit_keywords is None or keywords is None:
        return None, "a construct value or keyword of a kind no join compares (a state, a dict, a tree)"
    rows, cols = fx["rows"], fx["cols"]
    form = {"construct": construct, "fit_keywords": fit_keywords, "method": call["method"], "input": call["input"],
            "keywords": keywords, "rows": rows, "cols": cols, "x": fx["x"], "y": None, "codes": False,
            "classes": fx.get("classes"), "fits": bool(fits)}
    if "y" in fit:
        form["codes"] = bool(fit["y"].get("class_codes"))
        if not case_y:
            # (`_fixture_y_codes`: a classifier takes the codes; a non-classifier ensemble the float y)
            classifier = e.get("role") == "classifier"
            form["codes"] = (form["codes"] or classifier) and (classifier or e.get("family") != "ENSEMBLE")
        form["y"] = fx.get("y_codes") if form["codes"] else fx.get("y")
        if not isinstance(form["y"], list):
            return None, "its fixture has no y for its fit"
    # the call's y (an xy call: `_call_digest` hands the fixture's float y unless the fit took codes)
    form["call_y"] = fx.get("y") if not form["codes"] else None
    if call["input"] == "xy" and (form["codes"] or not isinstance(form["call_y"], list)):
        return None, "its call scores class codes, which the C caller hands without their count"
    return form, ""


def _plain_call(c, method):
    """Whether normalized case call `c` (tools/ops/conformance_cases.py `_call`: op, on, name, values, arrays,
    classes, expect, refusal) is method `method` on the case's own state, served, with no named fit, dsts or states."""
    return (c.get("op") == "method" and c.get("name") == method and c.get("on") == "$self" and not c.get("refusal")
            and not c.get("named_fit") and not c.get("dsts") and not c.get("states"))


def _case_fit_is(c, form):
    """Whether case call `c` is the lane's fit (module note above): its keywords, X the fixture's (float32 rows x
    cols), y the fixture's codes with their count (a class-codes fit) or its targets (the C caller's role word 0)."""
    if not _plain_call(c, "fit") or _keys_of(c.get("values"), _value_key) != form["fit_keywords"]:
        return False
    arrays = c.get("arrays") or []
    want = 2 if form["y"] is not None else 1
    if len(arrays) != want or not _array_is(arrays[0], "X", ("F32",), [[form["rows"], form["cols"]]], form["x"]):
        return False
    if form["y"] is None:
        return c.get("classes", 0) == 0
    y_shapes = [[form["rows"]], [form["rows"], 1]]
    if form["codes"]:
        # the codes with their count, or the same numbers given as labels (MOJOLEARN_CLASSES_LABELS, -1: a
        # default-settings case's form) when they are every code 0 .. classes - 1: the fit sees the same classes
        labels_are_codes = sorted({int(v) for v in form["y"]}) == list(range(int(form["classes"] or 0)))
        return (_array_is(arrays[1], "y", ("I32", "F32"), y_shapes, form["y"])
                and (c.get("classes") == form["classes"] or (c.get("classes") == -1 and labels_are_codes)))
    return _array_is(arrays[1], "y", ("F32",), y_shapes, form["y"]) and c.get("classes", 0) == 0


def _case_call_is(c, form):
    """Whether case call `c` is the lane's call on the fitted state (its method, its inputs, its keywords)."""
    if not _plain_call(c, form["method"]) or _keys_of(c.get("values"), _value_key) != form["keywords"]:
        return False
    arrays = c.get("arrays") or []
    if form["input"] == "none":
        return not arrays
    if not arrays or not _array_is(arrays[0], "X", ("F32",), [[form["rows"], form["cols"]]], form["x"]):
        return False
    if form["input"] == "x":
        return len(arrays) == 1
    return len(arrays) == 2 and _array_is(arrays[1], "y", ("F32",), [[form["rows"]], [form["rows"], 1]],
                                          form["call_y"])


def member_join(lane, cases, fixtures, by_class):
    """(lines, joined, carried, left, why): the expectation statements a lane takes from the member cases `cases` of
    its estimator (module note above), the cases joined ("<lane>.<name>"), the entries carried, the member
    expectations of the joined call left to the C runner (with why), and, when none joined, why: the furthest a case
    came (`member_join_why`)."""
    form, why = _lane_join_form(lane, fixtures, by_class)
    if form is None:
        return [], [], 0, [], why
    stage, data_only, uncarried = 0, 0, 0
    lines, joined, carried, left = [], [], 0, []
    for case in cases:
        calls = case.get("calls") or []
        if case.get("refusal") or case.get("files") or case.get("column", "any") != "any":
            continue
        if _keys_of(case.get("construct"), _construct_key) != form["construct"]:
            continue
        stage = max(stage, 1)
        k = 1 if form["fits"] else 0  # the lane's call: after its fit, or first (a lane that fits nothing)
        if len(calls) <= k:
            continue
        fit_ok = not form["fits"] or _case_fit_is(calls[0], form)
        call_ok = _case_call_is(calls[k], form)
        same_method = _plain_call(calls[k], form["method"]) and \
            _keys_of(calls[k].get("values"), _value_key) == form["keywords"] and (not form["fits"] or (
                _plain_call(calls[0], "fit") and _keys_of(calls[0].get("values"), _value_key) == form["fit_keywords"]))
        if same_method:
            stage = max(stage, 2)
        if same_method and not (fit_ok and call_ok):
            data_only += 1  # the same construction, method and keywords: only the data differs
            continue
        if not (fit_ok and call_ok):
            continue
        entries = []
        for x in calls[k].get("expect") or []:
            got, reason = member_entries(x)
            entries += got
            if reason:
                left.append(reason)
        if not entries:
            uncarried += 1
            continue
        joined.append("%s.%s" % (case.get("lane"), case.get("name")))
        carried += len(entries)
        for entry in entries:
            lines += entry_lines(*entry)
    if joined:
        return lines, joined, carried, left, ""
    if uncarried:
        return [], [], 0, left, ("%d member cases are its call, and state only checks the core does not judge (%s)"
                                 % (uncarried, "; ".join(sorted(set(left))) or "none"))
    if not cases:
        return [], [], 0, [], "no member case of %s" % ((lane.get("src") or {}).get("estimator") or lane["name"])
    if data_only:
        return [], [], 0, [], ("%d member cases call %s as it does on other data: the expectation must be re-derived "
                               "for its fixture (data only)" % (data_only, form["method"]))
    if stage >= 1:
        return [], [], 0, left, "its member cases call other methods or keywords"
    return [], [], 0, [], "its member cases make it with other settings"


def join_member_cases(lanes, conformance, manifest):
    """THE ESTIMATOR LANES' EXPECTATIONS (module note above): each estimator lane's statements extended with the
    expectations of the member cases that are its call, the lane dict keeping what was joined (`joined`, `carried`,
    `left`, `join_why`, `expect_source`: the joined cases' `fixture`, where their expectations come from). Once per
    table."""
    by_class = {e["name"]: e for e in manifest.get("estimators") or []}
    by_estimator = {}
    for case in conformance.get("member_cases") or []:
        if case.get("estimator"):
            by_estimator.setdefault(case["estimator"], []).append(case)
    fixtures = conformance.get("fixtures") or {}
    for lane in lanes:
        if lane["kind"] != 0:
            continue
        estimator = (lane.get("src") or {}).get("estimator") or lane["name"]
        cases = by_estimator.get(estimator, [])
        lines, joined, carried, left, why = member_join(lane, cases, fixtures, by_class)
        lane["joined"], lane["carried"], lane["left"], lane["join_why"] = joined, carried, left, why
        if lines:
            lane["lines"] = lane["lines"] + lines
            lane["expect_source"] = "; ".join(c.get("fixture", "") for c in cases
                                              if "%s.%s" % (c.get("lane"), c.get("name")) in joined)


# ---- WHAT THE SCHEMA IMPLIES FOR EVERY VERIFY TEST'S OWN CALL (2026-12-15; Andrew: "One execution establishes two
# independent properties: is the answer correct? is the answer identical across devices?"). A verify test fits on its
# own fixture, so few cases share its inputs (`member_join`); what holds on ANY valid input is stated by the schema,
# and that is judged on every test whose call answers outputs, with no execution of this library: each declared output
# present or absent as its `when` says for the settings the test passes, a present output's dtype and rank, its extents
# from the test's input sizes where the schema states its shape, every floating output finite unless the schema's docs
# say it may hold NaN or an infinity, and the properties the schema declares for the kind of output (a method's
# "answer_kind", an output's role or int_range). THE ONE READING is tools/ops/conformance_cases.py's
# (`function_call_expects`, `method_call_expects`) and tools/ops/gen_function_schema.py's (`call_presence`), the same
# that writes the default-settings cases' expectations; nothing here states an expectation of its own, and nothing is
# filled from a recorded reference, a digest or an earlier execution.
#
# Cost in the run (core/verify_run.mojo `_answer_check`, beside the digest, on the RESULT the call already holds, read
# in place before it is freed): presence and absence read the outputs' NAMES; a dtype and a shape read the field's
# descriptor (dtype, rank, extents), never its bytes; finite, a range, a row sum and a set read the field's elements
# once as float64 (`_field_f64`), the host bytes the digest reads next (a RESULT's fields are host bytes on every
# column: core/result_store.mojo), so no extra download on a GPU column and no second call.

#: the source words of a schema expectation (`lane_expectations`: its origin "schema")
SCHEMA_SOURCE = ("the schema's declared outputs for the test's own call (tools/ops/conformance_cases.py "
                 "function_call_expects / method_call_expects, gen_function_schema.py call_presence)")
#: why a lane carries no schema expectation, by its reason's first words (the listing counts them)
_SCHEMA_KINDS = (("fit only", "fit only"), ("a refusal", "refusal"), ("multi-call", "multi-call"),
                 ("its digest is a make", "a make's digest"), ("its call answers a state", "state output"),
                 ("a loopback peer", "peer"),
                 ("no schema", "no schema entry"), ("no outputs", "no outputs"),
                 ("every output", "outputs undecided"))


_SCHEMA_FUNCTIONS = {}  # {directory: `schema_functions`' answer}


def schema_functions():
    """{public path: schema function} of core/schema/functions/*.json as written (the form gen_function_schema.py
    `call_presence` reads: params with their packs, outputs with their `when`). Read once per run (the tests' words are
    checked against it before the table reads it: `main`); no reader changes it."""
    if FUNCTION_SCHEMA_DIR in _SCHEMA_FUNCTIONS:
        return _SCHEMA_FUNCTIONS[FUNCTION_SCHEMA_DIR]
    out = _SCHEMA_FUNCTIONS[FUNCTION_SCHEMA_DIR] = {}
    for path in sorted(FUNCTION_SCHEMA_DIR.glob("*.json")):
        # (lane w705b: a file's "shared" words written out)
        doc = function_schema_file.expand(json.loads(path.read_text(encoding="utf-8")))
        module = doc.get("module") or ""
        for f in doc.get("functions") or []:
            if isinstance(f, dict) and isinstance(f.get("name"), str):
                out[(module + "." if module else "") + f["name"]] = f
    return out


def _function_call_inputs(lane):
    """(values, arrays) a function lane's call passes, in the case form: a case's or a verify form's values and
    arrays, an estimator case's with its estimator value (a reference: read as no plain value), a verify_lanes.json
    lane's own and its multi-call form's."""
    src = lane.get("src") or {}
    values, arrays = list(src.get("values") or []), list(src.get("arrays") or [])
    if src.get("estimator_key"):
        values.append({"key": src["estimator_key"], "ref": True})
    if isinstance(src.get("verify"), dict):
        values += list(src["verify"].get("values") or [])
        arrays += list(src["verify"].get("arrays") or [])
    return values, arrays


def _estimator_call_case(lane, e, m, fixtures):
    """(call, labels) of an estimator lane's one call in the case form (its keywords as values; X, and y for an xy
    call, as `_call_digest` hands them: the fixture's float32 rows x cols, its float y), and the labels its state was
    fitted on when its fit took the fixture's class codes (`_fixture_fit`: `_case_y` for a lane of the estimator's own
    name, `_fixture_y_codes`' classifier rule for a verify_lanes.json lane), else None. A fixture of another form (a
    text's bytes, a sequence's steps) binds no extent."""
    src = lane.get("src") or {}
    call = src["call"]
    cc = _tool("conformance_cases")
    values = []
    for c in call.get("keywords") or []:
        v = cc._construct_as_value(c) if not (c.get("ref") or c.get("refs")) else None
        values.append(v if v is not None else {"key": c.get("param"), "ref": True})
    fx = _plain_fixture(src, fixtures)
    arrays = []
    if fx is not None and call.get("input") in ("x", "xy"):
        arrays.append({"key": "X", "dtype": "F32", "shape": [fx["rows"], fx["cols"]]})
        if call["input"] == "xy":
            arrays.append({"key": "y", "dtype": "F32", "shape": [fx["rows"]]})
    return {"values": values, "arrays": arrays}, _fitted_labels(lane, src, e, fx)


def _plain_fixture(src, fixtures):
    """The lane's fixture when it is a plain one (X float32 rows x cols, its y and codes: JOIN_FIXTURE_KEYS), else
    None (a text's bytes, a sequence's steps: no extent is bound from it)."""
    fx = fixtures.get(src.get("fixture", "shared")) or {}
    return fx if not (set(fx) - JOIN_FIXTURE_KEYS) and isinstance(fx.get("x"), list) else None


def _method_of(e, name):
    return next((x for x in (e or {}).get("methods") or [] if x.get("name") == name), None)


def _fitted_labels(lane, src, e, fx):
    """The labels the lane's state was fitted on when its fit took the fixture's class codes (`_fixture_fit`:
    `_case_y` for a lane of the estimator's own name, `_fixture_y_codes`' classifier rule for a verify_lanes.json
    lane), else None."""
    fit = {i.get("name"): i for i in ((_method_of(e, "fit") or {}).get("inputs") or [])}
    if (fx is None or src.get("fit_method", "fit") != "fit" or src.get("fit_form", "xy") != "xy" or "y" not in fit
            or not isinstance(fx.get("y_codes"), list)):
        return None
    codes = bool(fit["y"].get("class_codes"))
    if (src.get("estimator") or lane["name"]) != lane["name"]:
        classifier = e.get("role") == "classifier"
        codes = (codes or classifier) and (classifier or e.get("family") != "ENSEMBLE")
    return list(fx["y_codes"]) if codes else None


def _fit_dims(e, src, fx):
    """The shape symbols the lane's fit binds: its fit method's X ("[n,d]") and y ("[n]") from the plain fixture's rows
    and columns (`_fixture_fit`, fit form xy or a y-only fit's y), {} for any other fit."""
    if fx is None or src.get("fit_method", "fit") != "fit" or src.get("fit_form", "xy") not in ("xy", "y_only"):
        return {}
    fit = _method_of(e, "fit")
    if fit is None:
        return {}
    cc = _tool("conformance_cases")
    _params, _required, specs = cc._method_specs(fit)
    arrays = [{"key": "y", "dtype": "F32", "shape": [fx["rows"]]}]
    if src.get("fit_form", "xy") == "xy":
        arrays.insert(0, {"key": "X", "dtype": "F32", "shape": [fx["rows"], fx["cols"]]})
    return cc._bind(specs, arrays)


#: a manifest attribute of one of these marks is not judged by its shape: its presence or its form the state or a
#: setting decides (a when_word, a None, a sentinel, a state-decided rank), or it is read in another form (a list, a
#: RESULT, a state, a container, a text, an adapter's own object)
_ATTRIBUTE_UNJUDGED = ("when_word", "none", "none_sentinel", "none_negative", "result", "state", "list", "list_of",
                       "c_pending", "self", "python_method", "compose", "container", "shape_by_state", "ragged_lengths",
                       "text", "class_value", "param", "refuse_unless_zero",
                       "shape_by_targets")  # lane w708b: the fit's target count and settings decide the rank
#: an attribute whose DOC declares that a setting, the fit's inputs or an earlier call decide whether it exists or
#: holds anything (Python's None, "present when", "only with", "empty when", "(with `compute_distances`)", "set by
#: `search`", "of the last backward", "a DecisionTree has none"): its shape is
#: not judged ("attribute conditional"), as a `when` the schema states only in words. RandomForestClassifier's
#: feature_importances_ ("present when `fit` was called with feature_importances=True") and oob_score_ are refused
#: with an AttributeError by the member at the default settings (ensemble/forest_member_run.mojo `_export`: "fitted
#: without feature importances" / "without out-of-bag outputs"), StandardScaler's scale_ is None with with_std=False,
#: a layer's grads are None before a backward: the digest's walk skips such an attribute, a shape stated for it would
#: be false. Read from the schema's words only, as `states_nonfinite` reads NaN (tools/ops/conformance_cases.py)
#: (2026-12-15, the first strict verify with these checks, 30 WRONG answers whose attribute's doc states its condition
#: in words this reading missed: "(cross_entropy, nll, bce_with_logits and multi_margin only)" Sequential.classes_,
#: sequence/sequential_member.mojo `_export` _BLOCK_CLASSES refuses it with no class count; "(the option route only)"
#: GaussianMixture.log_constants_; "Set by predict(X, return_std=True)" GaussianProcessRegressor.clamped_; "the last
#: `kneighbors` call" / "the last query" the neighbors' used_query_tile_; "the last predict call"
#: ProphetForecaster.trend_; "(store_cv_results=True)" RidgeCV.cv_results_: a parenthesis of several words ending in
#: "only", a "set by <method>(", "the last <query or call>", a parenthesis stating a setting "name=value")
#: (2026-12-15, the audit of those words: the setting parenthesis is ONE setting, "(store_cv_results=True)",
#: "(prediction_data=True)", never a parenthesis that only names a setting's value, as SVC's and the kernel models'
#: _gamma "(gamma='scale' and 'auto' resolved)", always present after a fit, whose shape was judged before and is
#: again; "the last `<call>`" is never the last `fit` or `partial_fit`, after which a fitted attribute is present)
_ATTRIBUTE_CONDITIONAL_RE = re.compile(
    r"\bNone\b|(?i:\bpresent (?:only )?(?:when|with|after|if|for|once)\b|\bonly (?:when|if|after|with|for|once)\b"
    r"|\bempty (?:when|with|for|unless|if|before|after|without|while|otherwise)\b|\babsent\b|\bset by `"
    r"|\bset by (?!fit\b)\w+\(|\((?:with|without) `"
    r"|\bthe last (?:backward|forward|search|step|query|predict\w*|transform\w*|`(?!(?:partial_)?fit`))"
    r"|\b(?:does|do) not (?:compute|keep|store|set|hold)\b|\([^()]* only\)|\(\w+=(?:\w+|'[^']*')\)|\bwhen ``"
    r"|\braises \w*Error\b|\b\w+ only\.?\s*$)|^(?:With|Without) |\ban? [A-Z][A-Za-z]* has none\b")
#: the one condition of that kind the lane itself decides: a composite's attribute present only over a classifier
#: member ("(a search over a classifier only)": the searches' classes_, core/member_schema_run.mojo refuses it over a
#: regressor). On a lane whose "estimator" reference is a make of role classifier it is present and its shape judged
#: (2026-12-15: the condition had made it unjudged on every search, seven classifier searches included)
_ATTRIBUTE_OVER_CLASSIFIER_RE = re.compile(r"\(an? \w+ over a classifier only\)")


def _member_role(src, by_class):
    """The manifest role ("classifier", "regressor", ...) of the make the lane's single "estimator" reference names, or
    None (no such reference, a list, or a make the manifest does not hold)."""
    makes = src.get("makes") or []
    for r in src.get("refs") or []:
        if not isinstance(r, dict) or r.get("param") != "estimator" or r.get("list"):
            continue
        at = (r.get("makes") or [None])[0]
        if isinstance(at, int) and not isinstance(at, bool) and 0 <= at < len(makes):
            return ((by_class or {}).get(makes[at].get("estimator") or "") or {}).get("role")
    return None


def _attribute_expects(lane, src, e, fixtures, by_class=None):
    """A FIT-ONLY lane (its digest is the fitted state): the shape of each fitted attribute the schema declares
    plainly (a "scalar" rank 0, or "[a,b,...]" of its declared rank), its extents from the fit's input sizes
    (`_fit_dims`; any other symbol any extent), judged in the run through the attribute's run-time shape
    (core/verify_run.mojo `_attributes_judge`: mojolearn_estimator_attribute_shape_n, the export view the digest's walk
    already read; no element is judged). Each tagged
    VERIFY_CALL_ATTRIBUTES (-2). dtype and finite are not stated: only the digest's own walk reads the elements."""
    if not src.get("fit_method", "fit"):
        return [], [], "fit only, unfitted: its digest is the state as made (no fitted attribute)"
    cc = _tool("conformance_cases")
    dims = _fit_dims(e, src, _plain_fixture(src, fixtures))
    out, undecided = [], []
    member_role = _member_role(src, by_class)
    # lane w876: an attribute the lane states absent (coef_path_ of Lars(fit_path=False)) has no shape to judge
    without = {x["of"] for x in src.get("expect_attributes") or [] if x.get("absent")}
    for a in e.get("attributes") or []:
        if a.get("name") in without:
            continue
        if any(a.get(k) for k in _ATTRIBUTE_UNJUDGED):
            undecided.append("attribute form")
            continue
        doc = a.get("doc") or ""
        over_classifier = bool(_ATTRIBUTE_OVER_CLASSIFIER_RE.search(doc)) and member_role == "classifier"
        if _ATTRIBUTE_CONDITIONAL_RE.search(_ATTRIBUTE_OVER_CLASSIFIER_RE.sub("", doc) if over_classifier else doc):
            undecided.append("attribute conditional")
            continue
        shape = a.get("shape")
        rank = a.get("rank")
        if shape == "scalar":
            extents = []
        else:
            extents = cc._expected_shape(shape, dims)
        if extents is None or not isinstance(rank, int) or isinstance(rank, bool) or rank != len(extents):
            undecided.append("attribute shape")
            continue
        if a.get("dtype") in ("text", "labels") and extents:
            # a TEXT attribute's run-time extent is its BYTE count (core/member_schema_run.mojo
            # `schema_attribute_shape`: a TEXT read is 1 x its bytes, rank 1 their product), and classes_ of a fit
            # on text labels is too: its rank is judged, its extents any
            extents = [-1] * len(extents)
        out.append({"of": a["name"], "shape": extents, "_call": VERIFY_CALL_ATTRIBUTES})
    # audit w530-t16a: the lane's own "expect_attributes" (tools/ops/gen_member_schema.py `_expect_attributes`): the
    # values of its fitted attributes worked by hand on its fixture, judged on the attribute's elements read through
    # mojolearn_estimator_attribute (core/verify_run.mojo `_attributes_judge`), after the schema's shape entries
    out += _stated_attribute_expects(src)
    return out, undecided, "" if out else "fit only: no attribute the schema declares plainly"


def _stated_attribute_expects(src):
    """The entries of a lane's own "expect_attributes" (tools/ops/gen_member_schema.py `_expect_attributes`), each
    tagged VERIFY_CALL_ATTRIBUTES: a fit-only lane's (`_attribute_expects`) and, since audit w748a, a multi-call
    lane's (`_lane_schema_expects`: read from the lane's own state after its last call)."""
    out = []
    for x in src.get("expect_attributes") or []:
        if "contains" in x or x.get("absent"):
            # (lane w732) phrases a TEXT attribute holds. Audit w749a: or an attribute the state must NOT answer
            # ("absent": true), and either for one column only ("column": "cpu" | "gpu"). The attribute "notices" is
            # the state's fit notices (core/verify_run.mojo `_attributes_judge`): {"of": "notices", "contains": [...],
            # "column": "gpu"} beside {"of": "notices", "absent": true, "column": "cpu"} states that a GPU library
            # says a part ran on the CPU (core/host_ran.mojo) and the CPU library says nothing
            worded = {"of": x["of"], "_call": VERIFY_CALL_ATTRIBUTES}
            if x.get("absent"):
                worded["absent"] = True
            else:
                worded["contains"] = list(x["contains"])
            if "column" in x:
                worded["column"] = x["column"]
            out.append(worded)
            continue
        stated = {"of": x["of"], "values": list(x["values"]), "tolerance": x.get("tolerance", 0.0),
                  "_call": VERIFY_CALL_ATTRIBUTES}
        if "column" in x:
            stated["column"] = x["column"]  # audit w749a: an attribute's values on one column (execution_'s words)
        for key in ("dtype", "shape"):
            if key in x:
                stated[key] = x[key]
        out.append(stated)
    return out


def states_csr_answer(src):
    """Whether the lane's own "expect" states the answer as a CSR matrix's parts: it names the row starts, "indptr" (lane
    w875; a method whose settings decide between a CSR and a dense answer, the manifest's "csr_answer", is then judged by
    those parts and by no "" entry: tools/ops/conformance_cases.py `method_call_expects`)."""
    return any(isinstance(x, dict) and x.get("name") == "indptr" for x in src.get("expect") or [])


def _fit_output_expects(lane, src, e):
    """A FIT-OUTPUT lane (`_own_fit_digest`): its fit through `fit_method` on its own arrays. A method with a fit
    output: that output judged as any call's (the RESULT, or the dst the call wrote, field "output"); a fit with
    none: its fitted attributes' shapes (no extent bound: its own arrays are no fixture)."""
    m = _method_of(e, src.get("fit_method"))
    if m is None:
        return [], [], "no schema entry for %s.%s in the manifest" % (e.get("name"), src.get("fit_method"))
    if not m.get("fit_output"):
        return _attribute_expects(lane, dict(src, fixture=None, fit_method=src.get("fit_method") or "fit"), e, {})
    cc = _tool("conformance_cases")
    values = []
    for c in src.get("fit_keywords") or []:
        v = cc._construct_as_value(c) if not (c.get("ref") or c.get("refs")) else None
        values.append(v if v is not None else {"key": c.get("param"), "ref": True})
    arrays = [a for a in (src["fit_output"].get("arrays") or []) if isinstance(a, dict)]
    expects, undecided, _numeric = cc.method_call_expects(e, m, {"values": values, "arrays": arrays},
                                                          states_csr=states_csr_answer(src),
                                                          construct=src.get("construct"))
    if isinstance(src["fit_output"].get("dst"), dict):
        # (lane w484a: a "result" dst is the core's RESULT, judged whole, dtype and shape included)
        # (the call writes the lane's own dst, of the dtype and shape the lane gives it, `_own_fit_digest`: those are
        # the caller's, so only what the dst's elements show is judged: finite and the declared properties)
        expects = [x for x in ({k: v for k, v in x.items() if k not in ("dtype", "shape")} for x in expects)
                   if set(x) - {"of", "tolerance"}]
    return expects, undecided, "" if expects else "every output undecided (%s)" % (
        ", ".join(sorted(set(undecided))) or "its answer is the state itself")


def _less_stated_nonfinite(expects, src):
    """The schema's expectations of the call an estimator test's own "expect" judges, less "finite" on the output that list
    states a NaN or an infinity of (`without_stated_nonfinite`, as a function test's; lane w939, w935's C2:
    identity.w893.gradient-edges and identity.w903a.place-poles read WRONG "is not finite" beside the "inf" they state). An
    oracle with no name is of the call's first numeric output (core/verify_run.mojo `_leading_check`)."""
    stated = src.get("expect") or []
    first = next((x.get("of") for x in expects if not x.get("absent") and str(x.get("dtype")).upper() != "TEXT"), None)
    return _tool("conformance_cases").without_stated_nonfinite(
        expects, [dict(o, name=o.get("name", first)) for o in (stated if isinstance(stated, list) else [stated])
                  if isinstance(o, dict)])


def _calls_expects(lane, src, e, by_class, fixtures):
    """A MULTI-CALL lane (`_calls_digest`): each method call on the lane's state or a make (not a function, make or
    load call, not a call on a state an earlier call made, not one that makes a state) gets what the schema implies
    for that call and its inputs, tagged with its index (VerifyLane.expect_calls: judged on that call's kept fields in
    the same run)."""
    cc = _tool("conformance_cases")
    fixture = src.get("fixture", "shared")
    fx = _plain_fixture(src, fixtures)
    makes = src.get("makes") or []
    out, undecided, skipped = [], [], 0
    judged = -1  # the call the test's own "expect" judges: the first digested one that makes no state
    for k, call in enumerate(src.get("calls") or []):
        on = call.get("on", -1)
        if call.get("digest") and judged < 0 and (call.get("function") or isinstance(on, str)):
            judged = k  # (its own outputs are not read here)
        if (call.get("function") or call.get("make") or call.get("load") or not call.get("method")
                or call.get("refusal")  # (lane w703e: a refused call answers nothing)
                or isinstance(on, str)
                or any(str(p).startswith("made:") for p in (call.get("also") or {}).values())):
            skipped += 1
            continue
        cls = e if on == -1 else _constructed(
            by_class.get((makes[on] if 0 <= on < len(makes) else {}).get("estimator") or ""), by_class)
        m = _method_of(cls, call["method"])
        if m is None or any(o.get("kind") == "state" for o in m.get("outputs") or []):
            skipped += 1
            continue
        values = []
        for v in call.get("values") or []:
            values.append(v if isinstance(v, dict) and "key" in v else {"key": "", "ref": True})
        for c in keyword_values(call.get("keywords"), lane["name"]):
            v = cc._construct_as_value(c)
            values.append(v if v is not None else {"key": c.get("param"), "ref": True})
        arrays = []
        for a in call.get("arrays") or []:
            if not isinstance(a, dict) or "ref" in a or a.get("absent"):
                continue
            if "from" in a:
                try:
                    arrays.append(fixture_array(a, fixture, lane["name"]))
                except TableError:
                    continue
            elif "name" in a and "key" not in a:
                arrays.append({"key": a["name"], "dtype": a.get("dtype"), "shape": list(a.get("shape") or [])})
            else:
                arrays.append(a)
        labels = _fitted_labels(lane, src, e, fx) if on == -1 else None
        expects, und, _numeric = cc.method_call_expects(cls, m, {"values": values, "arrays": arrays}, labels,
                                                        states_csr_answer(src),
                                                        (src if on == -1 else makes[on]).get("construct"))
        outputs = _fit_outputs(src.get("calls") or [], k) if on == -1 else 1
        if outputs > 1 and m.get("split_by_attribute") and not m.get("outputs"):
            # (w315: a fit of several outputs answers one field per output, never one field "": 13 trees-multi verify
            # tests read WRONG "no output named ''". 2026-12-15: the fields are "<method>.<j>", j < the fit's output
            # count (core/member_host_door.mojo THE LIST-OF-ARRAYS RESULT FORM: `member_result_list_by` cuts the
            # rows field, named for the method when it declares no "outputs"; core/member_result.mojo "<name>.<j>"),
            # so each part keeps what the "" entries stated but the extents (its columns are its output's class
            # count), the range [0, 1] included; and probability PARTS, each one output's probabilities, sum to one
            # in every row once the cut delimits them)
            parts = []
            for j in range(outputs):
                for x in expects:
                    if x.get("of") != "":
                        continue
                    part = {key: v for key, v in x.items() if key != "shape"}
                    part["of"] = "%s.%d" % (call["method"], j)
                    if m.get("answer_kind") == "probability_parts" and "range" not in part:
                        part["rows_sum"] = 1.0
                        part["tolerance"] = cc.PROBABILITY_ROW_TOLERANCE
                        part.pop("answered", None)
                    if len(part) == 1:
                        part["answered"] = True
                    parts.append(part)
            expects = [x for x in expects if x.get("of") != ""] + parts
        elif outputs > 1 and m.get("squeeze_single_output"):
            # (w315: a single-output fit's answer is (n,), a fit of several outputs' (n, outputs): 3 trees-multi verify
            # tests read WRONG "'predict' has rank 2, its case states 1")
            expects = [dict(x, shape=[x["shape"][0], outputs]) if x.get("of") == "" and len(x.get("shape") or []) == 1
                       else x for x in expects]
        elif outputs > 1 and m["name"] in _flag_methods(cls):
            # (w723, run r23: identity.gpr-two-targets read WRONG "'std' has rank 2, its case states 1") the forms of
            # such a predict that its flags select (return_std: predict_std, return_cov: predict_cov) answer one target
            # after the other on a last axis, as scikit-learn's _gpr.py predict: std and mean (n, targets), cov
            # (n, n, targets)
            expects = [dict(x, shape=list(x["shape"]) + [outputs]) if x.get("shape") else x for x in expects]
        if on == -1 and _prior_targets(src, src.get("calls") or [], k) > 1:
            # lane w708: a Gaussian process never fitted answers its prior for n_targets targets, a rank more than the
            # schema's shapes, which are the fitted model's: the shape is left to the lane's own expectation
            expects = [x for x in ({key: v for key, v in x.items() if key != "shape"} for x in expects) if len(x) > 1]
        undecided += und
        if call.get("digest") and judged < 0:
            judged = k
            expects = _less_stated_nonfinite(expects, src)
        if call.get("expect"):
            # (audit w1031a: a call that states an infinity or a NaN of its own answer is judged by it, as the test's is)
            expects = cc.without_stated_nonfinite(expects, call["expect"])
        for x in expects:
            out.append(dict(x, _call=k))
    return out, undecided, "" if out else "multi-call: no call answers an output the schema states (%d calls not " \
                                         "judged: a function, make or load call, a call making a state)" % skipped


def _flag_methods(cls):
    """The methods of manifest estimator `cls` that a flag of its one-column-per-output predict selects
    ("squeeze_single_output" with "python_flags": GaussianProcessRegressor's return_std, return_cov)."""
    return {flag.get("method") for m in cls.get("methods") or [] if m.get("squeeze_single_output")
            for flag in (m.get("python_flags") or {}).get("flags") or []}


def _fit_outputs(calls, k):
    """The output count of the lane's own state's latest fit before call `k` of its calls: the columns of a rank-2 y the
    fit is given (a multi-output fit), 1 for any other y or none."""
    outputs = 1
    for call in calls[:k]:
        if call.get("method") != "fit" or call.get("on", -1) != -1:
            continue
        outputs = 1
        for a in call.get("arrays") or []:
            shape = a.get("shape") if isinstance(a, dict) and a.get("key") == "y" else None
            if isinstance(shape, list) and len(shape) == 2 and isinstance(shape[1], int) and shape[1] > 1:
                outputs = shape[1]
    return outputs


def _prior_targets(src, calls, k):
    """The n_targets a lane constructs its state with when no fit runs before call `k` of its calls (lane w708), else 1:
    the construct is the schema fragment's {name: value} or the checked list of {"param", "value"}."""
    if src.get("fit_method", "fit") or any(c.get("method") == "fit" and c.get("on", -1) == -1 for c in calls[:k]):
        return 1
    construct = src.get("construct") or {}
    if isinstance(construct, list):
        construct = {c.get("param"): c.get("value", c.get("integer")) for c in construct if isinstance(c, dict)}
    targets = construct.get("n_targets")
    return targets if isinstance(targets, int) and not isinstance(targets, bool) else 1


def _constructed(e, by_class):
    """Manifest estimator `e`, or for a CONSTRUCTOR entry ("BpeTokenizer.from_token_bytes", "HFConfig.from_json",
    "the retired distributed IVF holder.from_index": no methods or attributes of its own, "constructs" naming its class) the class it
    makes, whose methods and attributes the made state has (core/schema/*.json "constructs"). None stays None."""
    if e is not None and e.get("constructs") and not e.get("methods"):
        return by_class.get(e["constructs"]) or e
    return e


def _lane_schema_expects(lane, by_path, by_class, schema_fns, fixtures):
    """(expects, undecided, why) of one lane: the member-form expectations the schema implies for its own call
    (section note), the UNDECIDED words of its outputs not checked, and, when it carries none, why."""
    src = lane.get("src") or {}
    cc = _tool("conformance_cases")
    if lane_refuses(lane):
        return [], [], "a refusal: its answer is the refusal's words"
    if lane["kind"]:
        path = lane.get("function") or lane["name"]
        f = by_path.get(path)
        if f is None:
            return [], [], "no schema entry for %s in the manifest" % path
        if not f.get("outputs"):
            return [], [], "no outputs: the function answers none (its digest is the state it changes)"
        values, arrays = _function_call_inputs(lane)
        schema_f = schema_fns.get(path)
        bound = cc._bind({a.get("name"): a for a in f.get("arrays") or [] if isinstance(a, dict)}, arrays)
        marks = _tool("gen_function_schema").call_presence(schema_f, values, bound) if schema_f is not None else {}
        expects, undecided = cc.function_call_expects(f, cc.function_presence(marks), arrays)
        stated = list(src.get("expect") or [])
        if isinstance(src.get("verify"), dict):
            stated += list(src["verify"].get("expect") or [])
        expects = cc.without_stated_nonfinite(expects, stated)
        return expects, undecided, "" if expects else "every output undecided (%s)" % ", ".join(sorted(set(undecided)))
    call = src.get("call")
    estimator = src.get("estimator") or lane["name"]
    e = _constructed(by_class.get(estimator), by_class)
    if e is None:
        return [], [], "no schema entry for %s in the manifest" % estimator
    if src.get("peer") and not src["peer"].get("listens"):  # (beside a listening peer the calls are the lane's own)
        return [], [], "a loopback peer runs the call: its outputs are the peer's"
    if src.get("fit_output"):
        return _fit_output_expects(lane, src, e)
    if src.get("calls") and not src.get("calls_first"):
        expects, undecided, why = _calls_expects(lane, src, e, by_class, fixtures)
        # audit w748a, AN ATTRIBUTE AFTER A METHOD CALL: a multi-call lane's own "expect_attributes" (the values it
        # works by hand), read from the lane's own state after its last call (core/verify_run.mojo `_calls_digest`)
        stated = _stated_attribute_expects(src)
        return expects + stated, undecided, "" if stated else why
    if not call:
        return _attribute_expects(lane, src, e, fixtures, by_class)
    if call.get("then_digest"):
        return [], [], "its digest is a make's state after the call"
    if str(call.get("method") or "").startswith("attribute:"):
        # audit w530-t17a: an attribute read (tools/ops/gen_member_schema.py VERIFY_ATTRIBUTE_CALL); its values are
        # judged by the member cases, or by the lane's own "expect" (core/verify_run.mojo `_attribute_digest`), its
        # digest against the reference
        return [], [], "its digest is a fitted attribute's words, read through mojolearn_estimator_attribute"
    m = _method_of(e, call.get("method"))
    if m is None:
        return [], [], "no schema entry for %s.%s in the manifest" % (estimator, call.get("method"))
    if any(o.get("kind") == "state" for o in m.get("outputs") or []):
        return [], [], "its call answers a state: its digest is that state's"
    case, labels = _estimator_call_case(lane, e, m, fixtures)
    expects, undecided, _numeric = cc.method_call_expects(e, m, case, labels, states_csr_answer(src),
                                                          src.get("construct"))
    expects = _less_stated_nonfinite(expects, src)
    return expects, undecided, "" if expects else "every output undecided (%s)" % (
        ", ".join(sorted(set(undecided))) or "its answer is the state itself")


def schema_expectations(lanes, conformance, manifest):
    """THE STRUCTURE AND DECLARED PROPERTIES OF EVERY VERIFY TEST (section note): each lane's statements extended with
    the expectation entries of what the schema implies for its own call (after its case's or its joined member
    cases' own), the lane keeping `schema_entries` (how many), `schema_left` (the member checks the core does not
    judge), `schema_undecided` (its outputs not checked, by why) and `schema_why` (why none). Once per table."""
    by_path = {f["path"]: f for f in manifest.get("functions") or []}
    by_class = {e["name"]: e for e in manifest.get("estimators") or []}
    schema_fns = schema_functions()
    fixtures = conformance.get("fixtures") or {}
    for lane in lanes:
        expects, undecided, why = _lane_schema_expects(lane, by_path, by_class, schema_fns, fixtures)
        lines, left, calls = [], [], []
        for x in expects:
            x = dict(x)
            call = x.pop("_call", -1)
            entries, reason = member_entries(x)
            if reason:
                left.append(reason)
            for entry in entries:
                lines += entry_lines(*entry)
                calls.append(call)
        n = sum(1 for line in lines if line.startswith("    lane.expect_forms.append("))
        if any(c != -1 for c in calls):
            # VerifyLane.expect_calls: one word per entry, the lane's own entries the one judged call's (-1)
            # (lane w1031: less the entries whose word `own_call_lines` wrote already)
            before = _entry_count(lane["lines"]) - sum(
                1 for line in lane["lines"] if line.startswith("    lane.expect_calls.append("))
            lines += ["    lane.expect_calls.append(%d)" % c for c in [-1] * before + calls]
        lane["schema_attributes"] = sum(1 for c in calls if c == VERIFY_CALL_ATTRIBUTES)
        lane["lines"] = lane["lines"] + lines
        lane["schema_entries"], lane["schema_left"], lane["schema_undecided"] = n, left, undecided
        lane["schema_why"] = why if not n else ""
        if expects and not n:
            lane["schema_why"] = "its outputs' checks are of forms the core does not judge (%s)" % "; ".join(
                sorted(set(left)))


def schema_kind(why):
    """The listing's word for a lane's reason to carry no schema expectation (`_SCHEMA_KINDS`)."""
    for words, kind in _SCHEMA_KINDS:
        if why.startswith(words):
            return kind
    return "other"


# ---- function lanes

def function_value_lines(v, where, owner="lane"):
    """The Mojo line that appends one function case value to `<owner>.keys` / `<owner>.values` (one pair-helper call,
    lane verify-compact), as the C library decodes the case's C arrays (capi/tests/function_cases_load.h `fcl_values`
    and capi `_c_named`). A BOOL is its stated value ({"integer"}: the C case writer's number since lane fnfix).
    `owner` (lane wire-gen): "lane", a make or a call."""
    if not isinstance(v, dict) or "key" not in v or "kind" not in v or (v["kind"] == "tree" and "value" not in v):
        raise TableError("%s: a case value is {\"key\", \"kind\", its value}, not %r" % (where, v))
    form, arg = function_value(v, where)
    return [pair_line(owner, "", v["key"], form, arg)]


def function_value(v, where):
    """(form, argument) of one function case value `v` (`PAIR_VALUES`)."""
    kind = v["kind"]
    if kind == "int":
        return "i", "%d" % int(v.get("integer", 0))
    elif kind == "float":
        return "f", mojo_f64(v.get("number", 0.0))
    elif kind == "bool":
        stated = v.get("integer", v.get("number", 0))
        return "b", "True" if stated else "False"
    elif kind == "str":
        return "t", "String(%s)" % mojo_string(str(v.get("text", "")))
    elif kind in ("None", "none"):
        # (lane verify-in-core round 2: the construct form's spelling "none" too, as a lane's call values write it)
        return "n", ""
    elif kind == "dict":
        # (first generation of a FUNCTION lane with a dict value, 2026-12-23: optimize.minimize's options: the case
        # form the reader hands over names the mapping "dict" (tools/ops/conformance_cases.py, as the C case
        # writer does); a construct value names it "value": both are read, one mapping)
        mapping = v.get("dict", v.get("value"))
        if not isinstance(mapping, dict) or not all(isinstance(x, (str, int, float)) or x is None
                                                    for x in mapping.values()):
            raise TableError("%s: a dict value holds named scalar values" % where)
        return construct_value({"kind": "dict", "value": mapping}, where)
    elif kind == "numeric_dict":
        # lane w1031: a mapping whose keys are numbers (class_weight={0: 0.0, 1: 1.0}), {"key", "kind": "numeric_dict",
        # "numeric_dict": [[key, number], ...]}: the pairs a construct value of that kind holds, one form of both
        pairs = v.get("numeric_dict")
        if not isinstance(pairs, list) or not pairs or not all(
                isinstance(kv, list) and len(kv) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                              for x in kv) for kv in pairs) \
                or len({float(kv[0]) for kv in pairs}) != len(pairs):
            raise TableError("%s: a numeric_dict value is a nonempty list of [key, number], each key once" % where)
        return construct_value({"kind": "numeric_dict", "value": {"numeric_dict": pairs}}, where)
    elif kind in ("numbers", "integers") and "shape" in v:
        # lane w560-array-params: a case value of a stated shape and element type, passed as the strided descriptor
        # (`shaped_value`; the C runner's capi/tests/function_cases_load.h `fcl_shaped` passes the same)
        items = v.get("tuple", []) if kind == "numbers" else v.get("integers", [])
        nested = items
        for extent in reversed(list(v["shape"])[1:]):  # small-loop(the axes of one case value)
            nested = [nested[k:k + extent] for k in range(0, len(nested), extent)] if extent > 0 else []
        return construct_value({"param": v["key"], "kind": "shaped", "value": {
            "array": nested, "dtype": v.get("dtype", "F64" if kind == "numbers" else "I64")}}, where)
    elif kind == "numbers":
        items = v.get("tuple", [])
        value = "SchemaValue(%s)" % ("_f64([%s])" % ", ".join(mojo_f64(x) for x in items) if items
                                     else "List[Float64]()")
    elif kind == "integers":
        items = v.get("integers", [])
        value = "_integers_value(%s)" % ("_i64([%s])" % ", ".join("Int64(%d)" % int(x) for x in items) if items
                                         else "List[Int64]()")
    elif kind == "array":
        # (2026-12-22, identity.judged.kalman-filter-update: the first FUNCTION-form call with an ARRAY value) a case
        # value {"kind": "array", "tuple": row-major elements, "cols"}: the same SchemaValue the construct form
        # writes for an array (`construct_value`), so the one reader takes it
        items = v.get("tuple", [])
        value = "SchemaValue(SCHEMA_VALUE_ARRAY, %s, %d, List[String]())" % (
            "_f64([%s])" % ", ".join(mojo_f64(x) for x in items) if items else "List[Float64]()",
            int(v.get("cols") or 0))
    elif kind == "texts":
        items = v.get("texts", [])
        value = "_texts_value(%s)" % ("_texts([%s])" % ", ".join("String(%s)" % mojo_string(str(x)) for x in items)
                                      if items else "List[String]()")
    elif kind == "tree":
        # lane w783: a nested value as the adapters lay it out (a window's ('general_cosine', [1.0, 2.0])): its "value"
        return construct_value({"param": v["key"], "kind": "tree", "value": v["value"]}, where)
    elif kind == "bytes":
        # lane integ2 (lm1b W-V1): a BYTES value (byte strings with NUL) from its hex texts
        items = v.get("bytes", [])
        value = "schema_bytes_value_hex(%s)" % ("_texts([%s])" % ", ".join(
            "String(%s)" % mojo_string(str(x)) for x in items) if items else "List[String]()")
    else:
        raise TableError("%s: a case value of kind %r has no decoding here" % (where, kind))
    return "v", value


def _hash_unit(i, j):
    """A pseudo-random value of cell (i, j) in [-1, 1), a multiple of 1/512 (integer arithmetic: the same on every
    machine)."""
    return float(((i + 1) * 2654435761 + (j + 7) * 40503 + (i * 31 + j) * (j + 3)) % 1024 - 512) / 512.0


def generated_values(rule, shape, k, where):
    """lane verify-in-core round 2 (sub-lane P; tools/ops/gen_member_schema.py VERIFY_GEN_RULES): the row-major values
    of a generated array. Rational arithmetic in doubles with no transcendental function, so the table's bytes are the
    same wherever this runs. Serial by nature: one array of a few thousand values."""
    rows = shape[0]
    cols = 1
    for e in shape[1:]:
        cols *= e
    if rule in ("spectrum", "repeated"):
        if len(shape) != 2 or shape[0] != shape[1]:
            raise TableError("%s: a %s array is square (n x n), got %s" % (where, rule, shape))
        n = rows
        v = [1.0 + (i % 5) / 4.0 for i in range(n)]
        vv = sum(x * x for x in v)
        q = [[(1.0 if i == j else 0.0) - 2.0 * v[i] * v[j] / vv for j in range(n)] for i in range(n)]
        lam = [1.0 + (i // 4 if rule == "repeated" else i) for i in range(n)]
        return [sum(q[i][m] * lam[m] * q[m][j] for m in range(n)) for i in range(n) for j in range(n)]
    out = []
    for i in range(rows):
        for j in range(cols):
            h = _hash_unit(i, j)
            if rule == "hash":
                x = h
            elif rule == "ramp":
                x = float(((i * cols + j) * 37) % 17 - 8) / 256.0
            elif rule == "coupled":
                x = _hash_unit(i, j // 2) + 0.25 * h
            elif rule == "twins":
                x = _hash_unit(i, j // 2)
            elif rule == "breaker":
                # (audit w483a, AGENTS.md "Verification has light fixtures"; the old lane's `_decomp_mcd_breaker`,
                # lane verify-strength-1 2026-11-28) the hash grid whose LAST column is a copy of the first (one exact
                # null direction), except row 0, the BREAKER: zero everywhere but 0.5 in the last column. A subset of
                # rows without row 0 has a singular covariance (log determinant -inf: no C-step); one with it has full
                # rank, so a MinCovDet search on it reaches the wide non-singular C-step with few solves
                if i == 0:
                    x = 0.5 if j == cols - 1 else 0.0
                else:
                    x = _hash_unit(i, 0 if j == cols - 1 else j)
            elif rule == "ties":
                x = float((i * 7 + j * 3) % 4) / 4.0
            elif rule == "dupes":
                x = _hash_unit(i // 2, j)
            elif rule == "negative":
                x = -1.0 - abs(h)
            elif rule == "denormal":
                x = math.ldexp(h, -131)
            elif rule == "mod":
                x = float((i * cols + j) % int(k))
            elif rule == "superdiag":
                # lane w649: k on the first superdiagonal of the (rows, cols) matrix, 0 elsewhere
                x = float(k) if j == i + 1 else 0.0
            elif rule == "impulse":
                # lane w1088a: k - 1 at every k-th value, -1 between: a season of k that sums to 0
                x = float(k) - 1.0 if (i * cols + j) % int(k) == 0 else -1.0
            elif rule == "constant":
                x = float(k)
            elif rule == "flat":
                # lane w942: the hash grid whose last column is 0: every covariance of its rows has one exact null
                # direction (its last row and column are 0), and the others stay apart
                x = 0.0 if j == cols - 1 else h
            elif rule == "loading":
                # lane w942: 2 m rows of m columns: 16 + j / 4 at column j of row j over an eighth of the hash grid,
                # then the same m rows with their signs turned (so every column's mean is 0). X^T X / 2 m is near a
                # diagonal matrix of separated values, 4 to 16 at m = 64: each factor loads mostly on one column, and
                # a rotation of its loadings settles in a few steps
                r = i % cols
                x = (16.0 + j / 4.0 if r == j else 0.0) + _hash_unit(r, j) / 8.0
                if i >= cols:
                    x = -x
            else:
                raise TableError("%s: no generated-array rule %r" % (where, rule))
            out.append(x)
    return out


def array_bytes(a, where):
    """A case array's little-endian row-major bytes (TEXT: each value's UTF-8 then a NUL) and its extents as the C
    function smoke passes them (an array with "shape": those extents; else [rows] or [rows, cols] by cols)."""
    dtype = a.get("dtype")
    if dtype not in DTYPE_CODES:
        raise TableError("%s: array %s of dtype %r" % (where, a.get("key"), dtype))
    if "csr" in a:
        # lane verify-in-core round 3 (sub-lane P3): a SPARSE CSR array (core/verify_types.mojo VERIFY_ARRAY_CSR): three
        # int64 header words [nnz, the values' dtype code, the indices' dtype code], the values, the column indices and
        # the row pointers, little-endian; its extents [rows, cols]
        s = a["csr"]
        index = a.get("index", "I64")
        if dtype not in ("F32", "F64") or index not in ("I32", "I64"):
            raise TableError("%s: CSR array %s is F32 / F64 with I32 / I64 indices" % (where, a.get("key")))
        rows, cols = int(s["rows"]), int(s["cols"])
        data, idx, ptr = list(s["data"]), list(s["indices"]), list(s["indptr"])
        if len(ptr) != rows + 1 or ptr[0] != 0 or ptr[-1] != len(data) or len(idx) != len(data) \
                or any(ptr[i] > ptr[i + 1] for i in range(rows)) or any(not 0 <= int(j) < cols for j in idx):
            raise TableError("%s: CSR array %s's indptr / indices / data do not agree with %d x %d" % (
                where, a.get("key"), rows, cols))
        vfmt, ifmt = DTYPE_PACK[dtype], DTYPE_PACK[index]
        raw = struct.pack("<qqq", len(data), DTYPE_CODES[dtype], DTYPE_CODES[index])
        raw += b"".join(struct.pack(vfmt, float(x)) for x in data)
        raw += b"".join(struct.pack(ifmt, int(j)) for j in idx)
        raw += b"".join(struct.pack(ifmt, int(p)) for p in ptr)
        return raw, [rows, cols]
    if "gen" in a or "bits" in a:
        # lane verify-in-core round 2 (sub-lane P): a GENERATED array (wide and boundary fixtures) or a RAW-WORD one
        # (NaN / infinity payloads), its bytes written here once
        shape = [int(e) for e in a["shape"]]
        count = 1
        for e in shape:
            count *= e
        if "bits" in a:
            fmt = "<I" if dtype == "F32" else "<Q"
            if dtype not in ("F32", "F64") or len(a["bits"]) != count:
                raise TableError("%s: raw-word array %s holds %d words, its shape %s needs %d (F32 / F64)" % (
                    where, a.get("key"), len(a["bits"]), shape, count))
            return b"".join(struct.pack(fmt, int(w)) for w in a["bits"]), shape
        values = generated_values(a["gen"], shape, a.get("k"), where)
        fmt = DTYPE_PACK[dtype]
        if fmt in ("<f", "<d", "<e"):
            return b"".join(struct.pack(fmt, float(x)) for x in values), shape
        return b"".join(struct.pack(fmt, int(x)) for x in values), shape
    if dtype == "TEXT":
        raw = b"".join(str(s).encode("utf-8") + b"\x00" for s in a.get("data", []))
    else:
        fmt = DTYPE_PACK[dtype]
        parts = []
        data = a.get("data", [])
        # a bfloat16 array is stated by its raw 16-bit words (16256 is 1.0), as a case's is: 1.0 would be the word 1
        if dtype == "BF16" and not all(type(x) is int for x in data):
            raise TableError("%s: BF16 array %s is given by its raw 16-bit words, whole numbers (1.0 is 16256)" % (
                where, a.get("key")))
        try:
            for x in data:
                if fmt in ("<f", "<d", "<e"):
                    parts.append(struct.pack(fmt, float(x)))
                else:
                    parts.append(struct.pack(fmt, int(x)))
        except (struct.error, OverflowError, TypeError, ValueError) as e:
            raise TableError("%s: array %s holds a number that is no %s: %s" % (where, a.get("key"), dtype, e))
        raw = b"".join(parts)
    if "shape" in a:
        shape = [int(e) for e in a["shape"]]
    else:
        shape = [int(a["rows"])] + ([int(a["cols"])] if a.get("cols") else [])
    if dtype != "TEXT":
        count = 1
        for e in shape:
            count *= e
        width = struct.calcsize(DTYPE_PACK[dtype]) * DTYPE_PARTS.get(dtype, 1)
        if len(raw) != count * width:
            raise TableError("%s: array %s holds %d bytes, its shape %s needs %d" % (where, a.get("key"), len(raw),
                                                                                   shape, count * width))
    return raw, shape


# ---- lane wire-gen (wave 1): makes with a fit, makes made by a call, the multi-call form, array fills, states first

#: the conformance fixtures by name (the F record, "fixtures"; set by `table_text`): a call array {"key", "from":
#: "x" | "y" | "codes"} is the lane fixture's column of that name
_FIXTURES = {}
#: core/verify_types.mojo VERIFY_FILL_* (WIRE_WAVE1_CONTRACT.md G4): how the core fills a method's declared arrays
FILL_RULES = {"nn3_ramp": 1}
#: audit w683a: the element types a "dlpack": true array may hold (core/verify_run.mojo `_dlpack_in`'s DLPack codes)
DLPACK_DTYPES = {"F32", "F64", "F16", "I32", "I64", "I8", "U8", "U32"}
#: lane w1043: AN ARRAY OF A PROGRAM'S RUN ON THE DEVICE, by its "device" word (core/verify_types.mojo
#: VERIFY_ARRAY_PROGRAM_*): how the lent array comes to hold its words, or the caller's own output array
PROGRAM_DEVICE = {"input": -13, "kernel": -14, "stream": -15, "output": -16}
#: lane w1452: "device": "in_place", a caller's device array the call must read where it lies, by its element type
#: (core/verify_types.mojo VERIFY_ARRAY_IN_PLACE, _I32): of a fit, a method or a function call
IN_PLACE = {"F32": -17, "I32": -18}


def lends_program_device(calls):
    """Whether a call of CALLS runs a Program on arrays lent on the device (PROGRAM_DEVICE)."""
    return any(isinstance(a, dict) and isinstance(a.get("device"), str) and a["device"] in PROGRAM_DEVICE
               for c in calls or [] for a in c.get("arrays", []))


def check_program_device(call, where):
    """Lane w1043: a call given one array on the device as a Program's run takes it gives all of them so: a "run", the
    inputs and then the caller's outputs, at most one input written on a second stream (the run waits for one stream, and
    its handle is the runner's to give). Raises TableError; nothing for any other call."""
    words = [a.get("device") for a in call.get("arrays", []) if isinstance(a, dict)]
    if not lends_program_device([call]):
        return
    outputs = words[words.index("output"):] if "output" in words else []
    if (call.get("method") not in ("run", "run_torch") or any(w not in PROGRAM_DEVICE for w in words) or words[0] == "output"
            or set(outputs) - {"output"} or words.count("stream") > 1 or call.get("inout") or call.get("named_arrays")
            or ("stream" in words and "stream" in {v.get("key") for v in call.get("values", [])} | set(
                call.get("keywords") or {}))):
        raise TableError("%s: a Program's run on device arrays is a \"run\" (or \"run_torch\") whose arrays all say \"device\": its inputs "
                         "(\"input\", \"kernel\", or one \"stream\", whose handle the runner gives), then its outputs "
                         "(\"output\"); no \"inout\", no \"named_arrays\"" % where)


def array_line(owner, attr, a, where):
    """The Mojo line appending one case array (the data form) to `<owner>.<attr>`."""
    raw, shape = array_bytes(a, where)
    word = (-10 if a.get("parts") else -9) if "csr" in a else DTYPE_CODES[a["dtype"]]
    if "dlpack" in a:
        # audit w683a: "dlpack": true, core VERIFY_ARRAY_DLPACK -11: a dense numeric array handed through DLPack, as a
        # framework's host tensor arrives (core/verify_run.mojo `_dlpack_in`); its bytes are one little-endian int64
        # header word, the elements' dtype code, then the elements (the tensor's byte_offset skips the header). Lane w701:
        # "dlpack": "read_only", a tensor its producer marked READ_ONLY (core VERIFY_DLPACK_READ_ONLY 256 in that word)
        if (a["dlpack"] is not True and a["dlpack"] != "read_only") or "csr" in a or "strides" in a or (
                a["dtype"] not in DLPACK_DTYPES):
            raise TableError("%s: array %s: \"dlpack\": true (or \"read_only\") takes a dense array of %s" % (
                where, a.get("key"), ", ".join(sorted(DLPACK_DTYPES))))
        raw = struct.pack("<q", DTYPE_CODES[a["dtype"]] + (256 if a["dlpack"] == "read_only" else 0)) + raw
        word = -11
    elif a.get("device") == "in_place":
        if ("csr" in a or "strides" in a or a.get("dtype") not in IN_PLACE or len(shape) not in (1, 2) or not raw
                or attr != "arrays" or owner == "lane"):
            raise TableError("%s: array %s: \"device\": \"in_place\" takes a dense vector or matrix of %s, of a fit, a method "
                             "or a function call" % (where, a.get("key"), " or ".join(sorted(IN_PLACE))))
        word = IN_PLACE[a["dtype"]]
    elif "device" in a:
        # lane w703a: "device": true, core VERIFY_ARRAY_DEVICE -12: a method call's float32 array (one axis or more) handed
        # as a DLPack tensor on the library's GPU, as a framework's gradient arrives (core/verify_run.mojo `_lend_in`)
        # (lane w1043: or a word of PROGRAM_DEVICE, an array of a Program's run, whose call `check_program_device` reads)
        program = PROGRAM_DEVICE.get(a["device"]) if isinstance(a["device"], str) else None
        if ((a["device"] is not True and program is None) or a.get("dtype") != "F32" or "strides" in a or len(shape) < 1
                or not raw or attr != "arrays" or owner == "lane"):
            raise TableError("%s: array %s: \"device\": true (or, of a Program's run, %s) takes a dense float32 array of a "
                             "method call" % (where, a.get("key"), ", ".join('"%s"' % w for w in PROGRAM_DEVICE)))
        word = -12 if program is None else program
    return "    %s.%s.append(VerifyArray(String(%s), %d, %s, verify_hex_bytes(String(%s))))" % (
        # lane verify-in-core round 3 (sub-lane P3): a CSR array's dtype word is core VERIFY_ARRAY_CSR (-9)
        owner, attr, mojo_string(a["key"]),
        # (lane w484a: "parts": true, core VERIFY_ARRAY_CSR_PARTS -10, handed in the form Python and Julia send)
        word,
        "_shape([%s])" % ", ".join("Int64(%d)" % e for e in shape) if shape else "List[Int64]()",
        mojo_string(raw.hex()))


def fixture_array(a, fixture, where):
    """A call array {"key", "from": "x" | "y" | "codes"} as the data form, from the lane fixture `fixture`."""
    fx = _FIXTURES.get(fixture)
    if fx is None:
        raise TableError("%s: no conformance fixture %r" % (where, fixture))
    which = a["from"]
    if which == "x":
        out = {"key": a["key"], "dtype": "F32", "rows": fx["rows"], "cols": fx["cols"], "data": fx["x"]}
    elif which == "y":
        out = {"key": a["key"], "dtype": "F32", "rows": len(fx["y"]), "cols": 0, "data": fx["y"]}
    elif which == "codes":
        out = {"key": a["key"], "dtype": "I32", "rows": len(fx["y_codes"]), "cols": 0, "data": fx["y_codes"]}
    else:
        raise TableError("%s: a call array's \"from\" is x / y / codes" % where)
    if "shape" in a:
        # genfix6 (lane driver-gaps W-DG7): {"from", "shape"}: the fixture column laid out in this shape, the whole
        # column repeated along the leading axis when the shape holds k times its values (Sequential.train_steps' stacked
        # batches: shape [2, 12, 3] is the shared fixture's 12 x 3 rows twice, the two batches of fit(epochs=2,
        # batch_size=12, shuffle=False)). Not leniency: the count must be a whole multiple of the column's, row-major
        # order is kept, and array_bytes checks the bytes against the shape.
        shape = a["shape"]
        if not isinstance(shape, list) or not shape or not all(isinstance(e, int) and e > 0 for e in shape):
            raise TableError("%s: array %s's shape is a list of positive extents" % (where, a["key"]))
        count = 1
        for e in shape:
            count *= e
        data = list(out["data"])
        if not data or count % len(data):
            raise TableError("%s: array %s's shape %s holds %d values, not a whole multiple of the fixture's %d"
                             % (where, a["key"], shape, count, len(data)))
        out = {"key": out["key"], "dtype": out["dtype"], "shape": list(shape), "data": data * (count // len(data))}
    return out


#: the element types a shaped verify value is given in (lane w560-array-params; DTYPE_CODES' numbers): the integer and
#: bool ones carry exact integers, the float ones float64 numbers
SHAPED_INT_DTYPES = ("I8", "U8", "I16", "U16", "I32", "U32", "I64", "BOOL")
SHAPED_FLOAT_DTYPES = ("F32", "F64")


def _nested_rank(v):
    """The rank of a nested list of numbers (0 a number; -1 a list that is not rectangular or holds anything else)."""
    if isinstance(v, bool):
        return -1
    if isinstance(v, (int, float)):
        return 0
    if not isinstance(v, list) or not v:
        return 1 if isinstance(v, list) else -1
    ranks = {_nested_rank(x) for x in v}
    if len(ranks) != 1 or -1 in ranks:
        return -1
    if isinstance(v[0], list) and len({len(x) for x in v}) != 1:
        return -1
    return ranks.pop() + 1


def _nested_shape(v):
    """The extents of a rectangular nested list, axis 0 first."""
    shape = []
    while isinstance(v, list):
        shape.append(len(v))
        v = v[0] if v else None
    return shape


def _nested_flat(v):
    """The numbers of a nested list in C order."""
    if isinstance(v, list):
        return [x for e in v for x in _nested_flat(e)]
    return [v]


def shaped_value(value, where):
    """(flat numbers, shape, dtype word) of a {"array": nested, "dtype": name} verify value (lane w560-array-params),
    or TableError: rank 1 .. 8, rectangular, numbers only, whole numbers for an integer dtype."""
    rank = _nested_rank(value["array"])
    dtype = value.get("dtype", "F64")
    if not 1 <= rank <= 8:
        raise TableError("%s: {\"array\": ...} holds a rectangular nested list of numbers of rank 1 .. 8" % where)
    if dtype not in SHAPED_INT_DTYPES + SHAPED_FLOAT_DTYPES:
        raise TableError("%s: dtype %r (%s)" % (where, dtype, " | ".join(SHAPED_INT_DTYPES + SHAPED_FLOAT_DTYPES)))
    flat = _nested_flat(value["array"])
    if dtype in SHAPED_INT_DTYPES and not all(isinstance(x, int) or float(x).is_integer() for x in flat):
        raise TableError("%s: a %s array holds whole numbers" % (where, dtype))
    return flat, _nested_shape(value["array"]), DTYPE_CODES[dtype]


#: the keys that make a JSON object of a keyword a FORM of a value (an array, a zero vector, ..), never a dict of its own
KEYWORD_FORM_WORDS = {"array", "dtype", "bytes", "float", "zeros", "integers", "texts", "numeric_dict"}


def keyword_values(keywords, where):
    """{name: JSON value} (a raw verify form's keywords) as construct values {"param", "kind", "value", "cols"}."""
    out = []
    for name, value in (keywords or {}).items():
        if isinstance(value, bool):
            kind = "bool"
        elif isinstance(value, int):
            kind = "int"
        elif isinstance(value, float):
            kind = "float"
        elif isinstance(value, str):
            kind = "str"
        elif value is None:
            kind = "None"
        elif isinstance(value, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            kind = "numbers"
        elif isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
            kind = "tree"  # lane trees-multi2: a list of dicts (a multi-output classifier's class_weight)
        elif isinstance(value, dict) and set(value) == {"bytes"}:
            kind = "bytes"  # lane integ2 (lm1b W-V1): {"bytes": [hex texts]}
        elif isinstance(value, dict) and set(value) == {"float"} and value["float"] in ("nan", "inf", "-inf"):
            kind, value = "float", float(value["float"])  # audit w1073a: a number JSON has not (zero_division=np.nan)
        elif ((isinstance(value, dict) and set(value) == {"array", "dtype"} and isinstance(value["array"], list))
              or (isinstance(value, list) and value and isinstance(value[0], list) and value[0]
                  and isinstance(value[0][0], list))):
            # lane w560-array-params (ONE form with tools/ops/gen_member_schema.py `_verify_values`, its audit): an
            # array of rank 3 .. 8 is its plain nested list (float64), an array of another element type than float64
            # {"array": nested, "dtype": "I32" | "F32" | ...} (never "F64": the plain list is that form); either is
            # a SHAPED value, passed as the C library's strided descriptor, as an adapter passes a caller's array
            # (core/verify_c.mojo `add`)
            shaped = dict(value) if isinstance(value, dict) else {"array": value}
            if shaped.get("dtype") == "F64":
                raise TableError("%s: keyword %s: a float64 array is its plain nested list (no dtype)" % (where, name))
            shaped_value(shaped, "%s: keyword %s" % (where, name))  # (refuses a form it cannot pass, here)
            out.append({"param": name, "kind": "shaped", "value": shaped})
            continue
        elif (isinstance(value, dict) and set(value) == {"array"} and isinstance(value["array"], list)) \
                or (_nested_rank(value) == 2 and value[0]):
            # lane coverage round 2: {"array": [[...], ...]} an ARRAY construct value (an estimator's conformance
            # construct form, ExponentialSmoothing's endog), for a function lane's make. Lane w715: the plain list of
            # equal rows too, as an estimator lane's own construct writes a matrix (tools/ops/gen_member_schema.py
            # `_verify_values`, `_construct_kind` "array": TrainedBpeVocabulary's merges, rows of three ids), which a
            # make's "construct_of" copies here: the same ARRAY value with its columns, read by the one `_makes` of
            # core/verify_run.mojo
            rows = value["array"] if isinstance(value, dict) else value
            if not rows or not all(isinstance(r, list) and len(r) == len(rows[0]) for r in rows) \
                    or _nested_rank(rows) != 2:
                # (audit w560a: a matrix of numbers only; an array of rank 3 .. 8 is its plain nested list, above,
                # never read here as a matrix of lists)
                raise TableError("%s: keyword %s's array is a list of equal rows of numbers" % (where, name))
            out.append({"param": name, "kind": "array", "value": rows, "cols": len(rows[0])})
            continue
        elif (isinstance(value, dict) and value and not set(value) & KEYWORD_FORM_WORDS
              and all(x is None or (isinstance(x, (int, float, str)) and not isinstance(x, bool)) for x in value.values())):
            # lane w1373: a dict of text keys to numbers, texts or None, as an estimator lane's own construct writes one
            # (tools/ops/gen_member_schema.py `_construct_kind`): metric_params={'p': 1.0} of a call's "make"
            kind = "dict"
        else:
            raise TableError("%s: keyword %s's value %r has no construct form" % (where, name, value))
        out.append({"param": name, "kind": kind, "value": value})
    return out


def fill_lines(owner, fill, where):
    """nn3's array fill ({"method", "fill": "nn3_ramp", "words": {name: int}}): the core fills each declared array of
    `method` (its C54 shapes over `words`) by the rule, and calls the method after the state's construction."""
    if not isinstance(fill, dict) or fill.get("fill") not in FILL_RULES or not isinstance(fill.get("method"), str):
        raise TableError("%s: arrays is {\"method\", \"fill\": %s, \"words\"}" % (where, " | ".join(FILL_RULES)))
    out = ["    %s.fill_method = String(%s)" % (owner, mojo_string(fill["method"])),
           "    %s.fill_rule = %d" % (owner, FILL_RULES[fill["fill"]])]
    for name, value in sorted((fill.get("words") or {}).items()):
        out.append(word_pair_line(owner, "fill_keys", "fill_values", name, value))  # lane verify-compact: one line
    return out


def call_make_lines(var, cm, where):
    """A make that is the state output of a call on an earlier make (nn3 "call_make": {"on", "method", "keywords"})."""
    out = ["    %s.on_make = %d" % (var, int(cm["on"])),
           "    %s.on_method = String(%s)" % (var, mojo_string(cm["method"]))]
    for c in keyword_values(cm.get("keywords"), where):
        out += construct_value_lines("", c, where, owner=var)
    return out


def calls_lines(calls, fixture, where, makes_count, target="lane.calls", prefix="call_"):
    """nn1 W9's multi-call form: each call {"on": -1 the lane's state / k make k, "method", "values": [case values or
    {"key", "ref": an earlier call's "as" or "make:<k>"}], "arrays": [case arrays or {"key", "from"}], "as", "digest"}
    as VerifyCall lines; (lines, the index of the digested call or -1). `target` / `prefix` (lane wire5-gen,
    leftovers3 W-LO10): a function lane's "after" calls append to lane.after as after_k ("on" -1 is then the
    function's state output)."""
    out, named, digest, tampered, product = [], {}, -1, False, 0
    array_refusal = member_schema().call_array_refusal
    # lane verify-in-core round 2 (sub-lane P): the "$name"s a later call's ref ARRAY reads: their calls keep their
    # RESULT (core VerifyCall.keep_result)
    read_back = {a["ref"] for call in calls or [] for a in call.get("arrays", []) if isinstance(a, dict) and "ref" in a}
    # lane fault-arms (2026-12-09): a JSON dict value reads its source call's kept RESULT too
    read_back |= {v["json_dict"] for call in calls or [] for v in call.get("values", [])
                  if isinstance(v, dict) and "json_dict" in v}
    # lane w1031: and so does a text value
    read_back |= {v["text_of"] for call in calls or [] for v in call.get("values", [])
                  if isinstance(v, dict) and "text_of" in v}
    for k, call in enumerate(calls or []):
        var = "%s%d" % (prefix, k)
        w = "%s call %d" % (where, k)
        if call.get("load") == "lane":
            # audit w1012a: THE LANE'S OWN STATE SAVED, THEN LOADED: the load call's "{verify_dir}" file is the one a saved
            # value names, which core/verify_run.mojo `_run_lane_call` writes before the load
            held = re.sub(r"[^A-Za-z0-9.-]", "-", "%s-call%d-%s.model" % (where, k, "model"))
            call = dict(call, load="{verify_dir}/" + held, values=[{"key": "model", "saved": "lane"}])
        out.append("    var %s = VerifyCall(String(%s))" % (var, mojo_string(call.get("method", ""))))
        if call.get("function"):
            # lane verify-in-core round 3 (sub-lane P3): a public FUNCTION call inside the calls form (core
            # VerifyCall.function: its values, arrays and refs as a method call's; no "on")
            out.append("    %s.function = String(%s)" % (var, mojo_string(call["function"])))
        elif call.get("make"):
            # lane verify-in-core round 3: a MAKE call (core VerifyCall.make: a construction after the calls before it)
            out.append("    %s.make = String(%s)" % (var, mojo_string(call["make"])))
            if call.get("fit"):
                # its FIT method on the lane's fixture right after the construction (core VerifyCall.make_fit)
                out.append("    %s.make_fit = String(%s)" % (var, mojo_string(call["fit"])))
        elif call.get("load"):
            # lane onnx-ext (2026-12-11): a LOAD call (core VerifyCall.load_path / load_as, core/verify_run.mojo
            # `_load_call`): the C library's model load of a scratch file an earlier call wrote, as class "class"
            out.append("    %s.load_path = String(%s)" % (var, mojo_string(call["load"])))
            out.append("    %s.load_as = String(%s)" % (var, mojo_string(call.get("class", ""))))
        elif not call.get("method"):
            raise TableError("%s: a call names a \"method\", a \"function\", a \"make\" or a \"load\"" % w)
        if call.get("refusal"):
            # lane w703e: THE REFUSED CALL (core VerifyCall.refusal, core/verify_run.mojo `_lane_call`): refused in
            # words holding this text, the lane goes on; it makes nothing, is not digested and takes no tamper
            if any(call.get(k2) for k2 in ("as", "also", "digest", "tamper", "inout")):
                raise TableError("%s: a refused call takes no \"as\", \"also\", \"digest\", \"tamper\" or \"inout\"" % w)
            out.append("    %s.refusal = String(%s)" % (var, mojo_string(call["refusal"])))
        if call.get("as") in read_back:
            out.append("    %s.keep_result = True" % var)
        if call.get("inout"):
            out.append("    %s.keep_inout = True" % var)
        if call.get("named_arrays"):
            # audit deleted-doors-audit (2026-12-09): the call's array keys travel as the caller's names to a method
            # whose arrays the caller names (core VerifyCall.named_arrays; ImportedProgram.run by name)
            out.append("    %s.named_arrays = True" % var)
        on = call.get("on", -1)
        if isinstance(on, str):
            # lane integ2 (nn1b W2): "$name", the state an earlier call (its "as") made (core VerifyCall.on_call)
            if on.lstrip("$") not in named:
                raise TableError("%s: on %r names no earlier call's \"as\"" % (w, on))
            out.append("    %s.on_call = %d" % (var, named[on.lstrip("$")]))
        elif not isinstance(on, int) or not -1 <= on < makes_count:
            raise TableError("%s: on is -1 (the lane's state), a make's index or \"$name\"" % w)
        elif on != -1:
            out.append("    %s.on = %d" % (var, on))
        # (lane wire5-gen, leftovers3 W-LO10: genfix2's before_make is GONE with core VerifyCall.before_make; the
        # lane's own "files" are the one mechanism)
        json_dicts = 0
        plain = 0  # lane verify-cover2: the call's plain values so far (a saved value's index in VerifyCall.values)
        for v in call.get("values", []):
            if "saved" in v:
                # lane verify-cover2: {"key", "saved": "lane" | "make:<k>"}: a "{verify_dir}" text value naming a scratch
                # file the core writes first with that state saved by the C library's save body (core
                # VerifyCall.saved_values / saved_of, core/verify_run.mojo `_run_lane_call`)
                src = str(v["saved"])
                if src == "lane":
                    of = "-1"  # core VERIFY_ON_LANE (the lane's own state)
                elif re.fullmatch(r"make:\d+", src) and int(src[5:]) < makes_count:
                    of = src[5:]
                else:
                    raise TableError("%s: saved %r is \"lane\" or \"make:<k>\" of a make" % (w, src))
                file_name = re.sub(r"[^A-Za-z0-9.-]", "-", "%s-call%d-%s.model" % (where, k, v["key"]))
                out += function_value_lines({"key": v["key"], "kind": "str", "text": "{verify_dir}/" + file_name}, w,
                                            owner=var)
                out.append("    %s.saved_values.append(%d)" % (var, plain))
                out.append("    %s.saved_of.append(%s)" % (var, of))
                plain += 1
            elif "json_dict" in v:
                # lane fault-arms (2026-12-09): a DICT from the JSON object in an earlier call's kept TEXT field, its
                # number members as float64, the "remap" members the products of the calls they name (core
                # VerifyCall.json_dict_keys, core/verify_run.mojo `_json_dict_values`)
                src = v["json_dict"].lstrip("$")
                if src not in named:
                    raise TableError("%s: json_dict %r names no earlier call's \"as\"" % (w, v["json_dict"]))
                out.append("    %s.json_dict_keys.append(String(%s))" % (var, mojo_string(v["key"])))
                out.append("    %s.json_dict_calls.append(%d)" % (var, named[src]))
                out.append("    %s.json_dict_fields.append(String(%s))" % (var, mojo_string(v["field"])))
                # audit fault-arms: `source`, never `target` (this function's parameter, which line
                # `%s.append(%s^)` below writes: a lane's later calls were appended to "$v2")
                for member, source in sorted((v.get("remap") or {}).items()):
                    if source.lstrip("$") not in named:
                        raise TableError("%s: remap %s -> %r names no earlier call's \"as\"" % (w, member, source))
                    out.append("    %s.json_remap_of.append(%d)" % (var, json_dicts))
                    out.append("    %s.json_remap_names.append(String(%s))" % (var, mojo_string(member)))
                    out.append("    %s.json_remap_calls.append(%d)" % (var, named[source.lstrip("$")]))
                json_dicts += 1
            elif "text_of" in v:
                # lane w1031: the text of an earlier call's TEXT field (core VerifyCall.text_keys, core/verify_run.mojo
                # `_text_values`): BatchSource.state_dict's answer to load_state_dict
                src = v["text_of"].lstrip("$")
                if src not in named:
                    raise TableError("%s: text_of %r names no earlier call's \"as\"" % (w, v["text_of"]))
                out.append("    %s.text_keys.append(String(%s))" % (var, mojo_string(v["key"])))
                out.append("    %s.text_calls.append(%d)" % (var, named[src]))
                out.append("    %s.text_fields.append(String(%s))" % (var, mojo_string(v["field"])))
            elif "ref" in v:
                out += ref_to_lines(var, v["key"], v["ref"], named, makes_count, w)
            elif "refs" in v:
                # lane verify-in-core round 2 (sub-lane P): a LIST of made states (Sequential.parallel's branches): one
                # ESTIMATOR_LIST reference to those makes (core VerifyRef is_list)
                ks = [int(str(r).split(":", 1)[1]) for r in v["refs"]]
                if not ks or not all(str(r).startswith("make:") and 0 <= k2 < makes_count for r, k2 in zip(v["refs"], ks)):
                    raise TableError("%s: refs %r names no makes" % (w, v["refs"]))
                out.append("    %s.refs.append(VerifyRef(String(%s), True, _ints([%s]), List[String]()))" % (
                    var, mojo_string(v["key"]), ", ".join(str(k2) for k2 in ks)))
            else:
                out += function_value_lines(v, w, owner=var)
                plain += 1
        # (lane wire-gen2: {name: JSON value} keywords, the raw verify form nn2a2 / nn-cnn write, as construct values)
        for c in keyword_values(call.get("keywords"), w):
            out += construct_value_lines("", c, w, owner=var)
        check_program_device(call, w)
        for a in call.get("arrays", []):
            refused = array_refusal(a)
            if refused is not None:
                raise TableError("%s: %s" % (w, refused))
            if "ref" in a:
                # lane verify-in-core round 2 (sub-lane P): an earlier call's RESULT field as this array (dtype -8,
                # core VERIFY_ARRAY_REF; "*" every field of it, in order)
                name = a["ref"].lstrip("$")
                if name not in named:
                    raise TableError("%s: array %s's ref %r names no earlier call's \"as\"" % (w, a.get("key"), a["ref"]))
                out.append("    %s.arrays.append(VerifyArray(String(%s), -8, List[Int64](), verify_hex_bytes(String(\"\"))))"
                           % (var, mojo_string(a["key"])))
                out.append("    %s.array_ref_calls.append(%d)" % (var, named[name]))
                out.append("    %s.array_ref_fields.append(String(%s))" % (var, mojo_string(a["field"])))
                continue
            if a.get("absent") is True:
                # genfix6 (lane driver-gaps W-DG7): an optional array the call does not give, in its declared place
                # (DistributedProgram.fit's targets with loss='output'): dtype -1, address 0, as core/core_verify.mojo
                # `_run_method` reads an absent one. Only {"key", "absent": true}: no shape, no data
                if set(a) != {"key", "absent"}:
                    raise TableError("%s: an absent array is {\"key\", \"absent\": true}" % w)
                out.append("    %s.arrays.append(VerifyArray(String(%s), -1, List[Int64](), verify_hex_bytes(String(\"\"))))"
                           % (var, mojo_string(a["key"])))
                continue
            if a.get("fill") == "ramp":
                # lane wire-gen2 (nn-cnn W5): an array the core fills by nn3's ramp over its shape (VERIFY_FILL_RAMP -7,
                # core/core_verify.mojo): no data in the table
                shape = [int(x) for x in a.get("shape") or []]
                out.append("    %s.arrays.append(VerifyArray(String(%s), -7, %s, verify_hex_bytes(String(\"\"))))" % (
                    var, mojo_string(a.get("name", a.get("key", ""))),
                    "_shape([%s])" % ", ".join("Int64(%d)" % s for s in shape) if shape else "List[Int64]()"))
                continue
            if "from" not in a and "name" in a and "key" not in a:
                # lane wire-gen2 (nn-graph W4): an explicit light array {"name", "dtype", "shape", "values"} in the
                # method's declared order: the case array's data form (exactly these keys: `call_array_refusal`)
                a = {"key": a["name"], "dtype": a["dtype"], "shape": a["shape"], "data": a["values"]}
            out.append(array_line(var, "arrays", fixture_array(a, fixture, w) if "from" in a else a, w))
        if call.get("digest"):
            # lane verify-in-core round 3 (sub-lane P3): several digested calls are chained in call order (core
            # `_calls_digest`); `digest` stays the FIRST one's index (VerifyLane.digest_call)
            if digest < 0:
                digest = k
            out.append("    %s.digest = True" % var)
        if call.get("tamper"):
            # genfix3 (lane core-verify-commands W-VC2): the call whose first float32 word the tamper moves (core
            # VerifyCall.tamper)
            if tampered:
                raise TableError("%s: two calls of the lane say \"tamper\": true" % w)
            tampered = True
            out.append("    %s.tamper = True" % var)
        # lane coverage round 3 (parity-large-c WIRING W2): "also" {"$name": "made:<k>" | "field:<name>"}: extra
        # products the call keeps after its own (core/verify_types.mojo VerifyCall.keep_picks; core/core_verify.mojo
        # `_keep_picks`). Products are counted apart from calls: with no "also" anywhere, product == k, so every
        # existing lane's lines are unchanged. "digest" stays the call's index.
        also = call.get("also") or {}
        if not isinstance(also, dict):
            raise TableError("%s: also is {\"$name\": \"made:<k>\" | \"field:<name>\"}" % w)
        for pick in also.values():
            # lane verify-in-core round 3: "field:<name>#<i>" the field's i-th integer word (core `_keep_picks`)
            # wave3: "json:<field>:<key>" the integer member <key> of the JSON object in TEXT field <field>
            # (Session.optimizer_state's "state": its buffers' tensor ids, digested through numpy, never as numbers)
            json_parts = pick[5:].split(":") if isinstance(pick, str) and pick.startswith("json:") else []
            if not isinstance(pick, str) or not (
                    (pick.startswith("made:") and pick[5:].isdigit()) or (pick.startswith("field:") and pick[6:]
                                                                          and (pick.rfind("#") <= 6
                                                                               or pick[pick.rfind("#") + 1:].isdigit()))
                    or (len(json_parts) == 2 and all(json_parts))):
                raise TableError("%s: an also pick is \"made:<k>\", \"field:<name>\", \"field:<name>#<i>\" or "
                                 "\"json:<field>:<key>\", got %r" % (w, pick))
            out.append("    %s.keep_picks.append(String(%s))" % (var, mojo_string(pick)))
        out.append("    %s.append(%s^)" % (target, var))
        if call.get("as"):
            named[call["as"].lstrip("$")] = product
        product += 1
        for name in also:
            named[name.lstrip("$")] = product
            product += 1
    return out, digest, named


def ref_to_lines(owner, key, ref, named, makes_count, where):
    """A value that is an earlier call's output (`<owner>.ref_keys` / `ref_calls`) or a made state (a VerifyRef)."""
    name = ref.lstrip("$")
    if ref == "lane":
        # lane fault-arms (2026-12-09): the lane's OWN state as an ESTIMATOR value of a call (core VERIFY_REF_LANE = -1:
        # a BatchSource lane's source handed to a make's Program.fit / save_training / Session.load_training)
        return ["    %s.refs.append(VerifyRef(String(%s), False, _ints([-1]), List[String]()))" % (
            owner, mojo_string(key))]
    if name.startswith("make:"):
        k = int(name.split(":", 1)[1])
        if not 0 <= k < makes_count:
            raise TableError("%s: %s names no make" % (where, ref))
        return ["    %s.refs.append(VerifyRef(String(%s), False, _ints([%d]), List[String]()))" % (
            owner, mojo_string(key), k)]
    if name not in named:
        raise TableError("%s: %s names no earlier call's \"as\"" % (where, ref))
    return [word_pair_line(owner, "ref_keys", "ref_calls", key, named[name])]  # lane verify-compact: one line


def estimator_case_lines(c, where):
    """A function lane from an estimator case (p1a W3): make 0 its estimator (fitted on the prefit arrays when given),
    the function's estimator value the made state, the call's values and arrays; the digest the made state's (a fit
    function) or the RESULT's (a prediction)."""
    lines = ["    var make_0 = VerifyMake(String(%s))" % mojo_string(c["make"]["estimator"])]
    for v in c["make"]["construct"]:
        lines += construct_value_lines("", v, where, owner="make_0")
    if c.get("prefit") is not None:
        lines.append("    make_0.fit = True")
        for a in c["prefit"]:
            lines.append(array_line("make_0", "fit_arrays", a, where))
    lines.append("    lane.makes.append(make_0^)")
    lines.append("    lane.refs.append(VerifyRef(String(%s), False, _ints([0]), List[String]()))" % mojo_string(
        c["estimator_key"]))
    for v in c.get("values", []):
        lines += function_value_lines(v, where)
    for a in c.get("arrays", []):
        lines.append(array_line("lane", "arrays", a, where))
    if c.get("compare") == "digest":
        lines.append("    lane.digest_make = 0")
    return lines


def function_verify_lines(v, where):
    """A function lane from its `conformance.verify` (nn1 W9, misc-a W-VERIFY-1): its makes, its calls, its values
    (references to a call's output or a make), its arrays and its digest."""
    lines = []
    makes = v.get("makes", [])
    for k, mk in enumerate(makes):
        var = "make_%d" % k
        if mk.get("grid") or mk.get("folds"):
            # (follow-up w1073b) an estimator lane's make has these words (`verify_lane_lines`), whose schema check
            # resolves them; here they would be left out without a word
            raise TableError("%s make %d: a function lane's make takes no grid and no folds" % (where, k))
        lines.append("    var %s = VerifyMake(String(%s))" % (var, mojo_string(mk["estimator"])))
        for c in keyword_values(mk.get("construct"), where):
            lines += construct_value_lines("", c, where, owner=var)
        for r in mk.get("refs", []):
            # lane w833: a make that holds earlier makes (a meta-estimator), resolved by gen_member_schema.py
            lines += ref_lines(var, r)
        if mk.get("fit"):
            # lane integ2 (misc-a2 W-VERIFY-SAVE): fitted on its own light arrays first (estimator_case_lines' form)
            lines.append("    %s.fit = True" % var)
            for a in mk.get("fit_arrays", []):
                lines.append(array_line(var, "fit_arrays", a, where))
        lines.append("    lane.makes.append(%s^)" % var)
    call_lines, _digest, named = calls_lines(v.get("calls", []), None, where, len(makes))
    lines += call_lines
    for val in v.get("values", []):
        if "ref" in val:
            lines += ref_to_lines("lane", val["key"], val["ref"], named, len(makes), where)
        elif "saved" in val:
            # lane integ2 (misc-a2 W-VERIFY-SAVE): the path of make k saved by the core's own save body
            k = int(str(val["saved"]).split(":", 1)[1])
            if not 0 <= k < len(makes):
                raise TableError("%s: saved %s names no make" % (where, val["saved"]))
            lines.append(word_pair_line("lane", "saved_keys", "saved_makes", val["key"], k))  # lane verify-compact
        else:
            lines += function_value_lines(val, where)
    for name in v.get("skip_fields", []):
        # lane integ2 (misc-a2 W-VERIFY-SKIP): a RESULT field left out of the digest
        lines.append("    lane.skip_fields.append(String(%s))" % mojo_string(name))
    for a in v.get("arrays", []):
        lines.append(array_line("lane", "arrays", a, where))
    digest = v.get("digest", "result")
    if digest != "result":
        lines.append("    lane.digest_make = %d" % int(digest.split(":", 1)[1]))
    # lane wire5-gen (leftovers3 W-LO10): the lane's own files, the result-object fields that are STATES, and the
    # multi-call form run on that state after the call (its digested call is the lane's digest)
    lines += files_lines(v.get("files", []))
    for name in v.get("state_fields", []):
        lines.append("    lane.state_fields.append(String(%s))" % mojo_string(name))
    if v.get("after"):
        after, digest_k, _named = calls_lines(v["after"], None, where + " after", len(makes), target="lane.after",
                                              prefix="after_")
        if digest_k < 0:
            raise TableError("%s: after digests one call (\"digest\": true)" % where)
        lines += after
        # audit w684a (2026-12-23): THE AFTER CALLS' ANSWER. An after call's "expect" (a conformance case's expectation
        # list, `expectation_lines`) judges that call's kept RESULT fields (core/verify_run.mojo `_after_expectations`:
        # check_cv's splitter split, whose folds no other read reaches). Each entry is tagged VERIFY_CALL_AFTER - k in
        # VerifyLane.expect_calls; they are the lane's FIRST entries (this form's lines come before the lane's own
        # `expect` and the schema's entries, every one of which stays the function call's: -1 past the list's end)
        tags = []
        earlier = any(line.startswith("    lane.expect_forms.append(") for line in lines)
        for k, call in enumerate(v["after"]):
            if "expect" not in call:
                continue
            expect = call["expect"]
            if not isinstance(expect, list) or not expect:
                raise TableError("%s after call %d: expect is a nonempty list of expectations" % (where, k))
            if earlier:
                raise TableError("%s after call %d: an after call's entries are the lane's first" % (where, k))
            lines += expectation_lines(expect, "%s after call %d" % (where, k))
            tags += [VERIFY_CALL_AFTER - k] * len(expect)
        lines += ["    lane.expect_calls.append(%d)" % c for c in tags]
    return lines


#: parity-api (2026-12-09): the first path components of a REPOSITORY-relative text a lane may not name. The verify runs
#: from an installed wheel (`python -m mojolearn verify`), where no checkout stands beside it: a lane's input file is
#: its own "files" bytes written into the verify's scratch directory and named "{verify_dir}/<name>" (was: the
#: lm_corpus.prepare lane read src/checks/oracle_fixtures/tokenizer_lm1/ and wrote build/capi/lm1-cache, so it could
#: not run outside a checkout).
REPOSITORY_TOPS = ("src/", "build/", "bench/", "tools/", "tests/", "docs/", "python_capi/", "verification/",
                   "checks/", "core/", "capi/")


def repository_texts(form):
    """The TEXT values of a lane's source (`form`: a case, a conformance.verify or an estimator case; its values, its
    makes' and calls' values, recursively) that name a repository path, in order. A file's "source" (bytes the
    generator embeds) is not a run-time path and is not read here. parity-api audit (2026-12-09): a "construct" object's
    values are run-time values whatever their parameter's name (import_model's "source", BpeTokenizer.from_files'
    "encoder_json"), so every text in one is read; before, only a value's "text" was, and a construct naming a
    repository file passed the refusal."""
    found = []

    def walk(node, key, construct):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "files" or (not construct and k in ("source", "fixture", "note", "old_case", "refusal")):
                    continue  # provenance words, refusal texts and embedded file bytes: never a run-time path
                walk(v, k, construct or k == "construct")
        elif isinstance(node, list):
            for v in node:
                walk(v, key, construct)
        elif isinstance(node, str) and (construct or key == "text") and node.startswith(REPOSITORY_TOPS):
            found.append(node)

    walk(form, None, False)
    return found


def refuse_repository_texts(form, where):
    """A lane's own verify form that names a repository path is an authoring error: refused here, so no lane can need a
    checkout (parity-api)."""
    texts = repository_texts(form)
    if texts:
        raise TableError("%s: its verify lane names a repository path (%s): an installed wheel has none; carry the "
                         "file as the lane's \"files\" and name it \"{verify_dir}/<name>\"" % (where, texts[0]))


def function_lanes(function_conformance, manifest, references):
    """(lanes, fixture, why): the function lanes in the file's order, the functions with a succeeding case, and per
    function without a lane the reason."""
    describes = set()
    # lane w513: the module diagnostics (activity_begin / _end, mode_policy_mask, moved out of runtime.json) describes
    # the library as the runtime functions do; each file's public paths are its module's
    for path in (RUNTIME_FUNCTIONS, DIAGNOSTICS_FUNCTIONS):
        doc = json.loads(path.read_text())
        prefix = doc["module"] + "." if doc.get("module") else ""
        describes |= {prefix + f["name"] for f in doc.get("functions", []) if f["name"] not in RUNTIME_COMPUTES}
    # lane fnfix's schema word: a function that reads or writes PROCESS STATE ("process_state": true; two equal calls
    # may differ by design: set_numeric_profile, activity_begin / activity_end) has no fixed reference either
    process_state = set()
    for path in sorted(RUNTIME_FUNCTIONS.parent.glob("*.json")):
        doc = json.loads(path.read_text())
        for f in doc.get("functions", []):
            if f.get("process_state"):
                process_state.add((doc["module"] + "." if doc.get("module") else "") + f["name"])
    by_path = {f["path"]: f for f in manifest.get("functions", [])}
    lanes, fixture, why = [], set(), {}
    for fc in function_conformance.get("functions", []):
        path = fc["function"]
        m = by_path.get(path)
        if fc.get("skip"):
            why[path] = fc.get("verify_none") or "its conformance entry is skipped (%s)" % fc["skip"]
            continue
        if m is None:
            why[path] = "not in the manifest"
            continue
        if m.get("c_pending"):
            why[path] = "the C path does not serve it yet (c_pending)"
            continue
        # lane wire-gen: the lane's source, in this order: a plain succeeding case every column replays, the function's
        # own conformance.verify (makes and calls first, nn1 W9 / misc-a W-VERIFY-1), an estimator case (a state made
        # and prefitted first, p1a W3 / p1b V1), then the same three replayed by a GPU library only (p1a W4: the lane
        # is gpu_only, NOT_ON_COLUMN on the CPU column)
        candidates = []
        # lane wire6: a case of a FAST library only ("gpu_fast", "gpu_fast_cuda_hip") is never a lane's source (the
        # verify runs identical libraries); a GPU column's identical-only case ("gpu_identical") is a GPU lane's
        fast_only = ("gpu_fast", "gpu_fast_cuda_hip")
        on_gpu = ("gpu", "gpu_identical")
        for gpu in (False, True):
            for c in fc.get("cases", []):
                col = c.get("column", "any")
                # w5-glcm: a case the case writer took FROM a core verify lane (gen_function_schema.py
                # verify_lane_case, its source "the core verify lane <lane>: ...") is that lane already, never a second
                # lane of the same call
                if str(c.get("source") or "").startswith("the core verify lane "):
                    continue
                if not c.get("refusal") and col not in fast_only and (col in on_gpu) == gpu:
                    candidates.append(("case", c, gpu))
            if fc.get("verify") and (fc["verify"].get("column", "any") in on_gpu) == gpu:
                candidates.append(("verify", fc["verify"], gpu))
            for c in fc.get("estimator_cases", []):
                col = c.get("column", "any")
                if col not in fast_only and (col in on_gpu) == gpu:
                    candidates.append(("estimator", c, gpu))
        chosen, last, chosen_gpu, chosen_form, chosen_src = None, None, False, "", None
        for form, c, gpu in candidates:
            fixture.add(path)
            if form == "case" and not m.get("outputs"):
                # lane w863: a function with no outputs is a lane only by its own conformance.verify (below), so a
                # plain case is never its source: linalg.require_identical has both, its case was chosen first, and the
                # lane the fault arms name was not written
                last = "it has no outputs to digest"
                continue
            if form == "case" and any(v.get("key") == "device" for v in c.get("values", [])):
                last = "its succeeding cases name device= (a column's own value)"
                continue
            repo_texts = repository_texts(c)
            if repo_texts:
                if form == "case":
                    # parity-api: a plain case read from the repository (the conformance runners stand at its root) is
                    # never a verify lane's source; the function's own conformance.verify (its files in "{verify_dir}")
                    # is the next candidate
                    last = "its succeeding case names a repository path (%s); the verify runs from a wheel" % (
                        repo_texts[0])
                    continue
                raise TableError("%s: its verify lane names a repository path (%s): an installed wheel has none; "
                                 "carry the file as the lane's \"files\" and name it \"{verify_dir}/<name>\"" % (
                                     path, repo_texts[0]))
            try:
                if form == "case":
                    lines = []
                    for v in c.get("values", []):
                        lines += function_value_lines(v, path)
                    for a in c.get("arrays", []):
                        lines.append(array_line("lane", "arrays", a, path))
                elif form == "verify":
                    lines = function_verify_lines(c, path)
                else:
                    lines = estimator_case_lines(c, path)
            except (TableError, KeyError, ValueError, TypeError, struct.error) as e:
                last = "its case cannot be stated here: %s" % e
                continue
            chosen, chosen_gpu, chosen_form, chosen_src = lines, gpu, form, c
            break
        if path in process_state and not (chosen is not None and chosen_form == "verify"):
            # (audit w1260a: a function that may read a file or write one keeps the lane its own conformance.verify states,
            # as a function with no outputs does below: read_nmtran of a TEXT, a corpus the lane itself writes)
            why[path] = "reads or writes process state (two equal calls may differ by design): no fixed reference"
            continue
        if path in describes:
            why[path] = "describes the library (its column, mode, vendor, host or activity): differs by column by design"
            continue
        if not m.get("outputs") and not (chosen is not None and chosen_form == "verify"):
            # lane coverage (round 2, 2026-12-08): a function with no outputs is verified only by its own
            # conformance.verify, whose digest is the state the call changes ("digest": "make:<k>", an in-place fit
            # of parallel_classical) or, with no state, its acceptance (the empty RESULT's digest; a refusal reads
            # REFUSED: linalg.require_identical). Every other no-output function keeps this reason, and every lane of
            # a function WITH outputs is written as before (the table's existing lanes are byte-identical).
            why[path] = "it has no outputs to digest"
            continue
        if chosen is None:
            # lane VERIFY-COVER: the schema's one sentence why it can have no lane (conformance.verify_none) first
            why[path] = fc.get("verify_none") or last or (
                "no succeeding conformance case (owes a case)" if fc.get("owes_case")
                else "every conformance case is a refusal")
            continue
        if chosen_form == "case" and chosen_src.get("expect"):
            # THE EXPECTED ANSWER (2026-12-14): the lane is this case's call, so it carries this case's expectations
            # (outside the try above: an expectation the table cannot state refuses the table, never drops the lane)
            chosen = chosen + expectation_lines(chosen_src["expect"], path)
        lanes.append({"name": path, "kind": 1, "key": "function:" + path,
                      "expected": references.get("function:" + path, ""),
                      "gpu_only": chosen_gpu or "cpu" not in m.get("devices", ["cpu"]), "fixture": 0, "fit_form": 0,
                      "before_fit": False, "lines": chosen, "function": path, "src": chosen_src, "own": path,
                      "source_form": chosen_form})
    return lanes, fixture, why


def verify_function_lanes(conformance, manifest, references):
    """lane verify-in-core (2026-12-08): the FUNCTION lanes of core/schema/verify_lanes.json and verify_lanes.d/
    (the "verify_lanes" entries (V records) with "function"; tools/ops/gen_member_schema.py `check_verify_lanes`): the
    old Python verify's function cases, each a lane of its own name calling the public function `function`
    (VerifyLane.function_path) with the lane's values and arrays, reference key "function:<lane>". After every function
    lane of the conformance cases; no manifest row (the coverage listing is unchanged)."""
    by_path = {f["path"]: f for f in manifest.get("functions", [])}
    lanes = []
    for entry in conformance.get("verify_lanes", []):
        if "function" not in entry:
            continue
        name, path = entry["name"], entry["function"]
        m = by_path.get(path)
        if m is None or m.get("c_pending"):
            raise TableError("verify lane %s: function %s is not served by the C path" % (name, path))
        lines = ["    lane.function_path = String(%s)" % mojo_string(path)]
        if entry.get("expect_refusal"):
            lines.append("    lane.expect_refusal = String(%s)" % mojo_string(entry["expect_refusal"]))
        if entry.get("tamper_value"):
            # lane verify-in-core round 2 (sub-lane P): the value the tamper moves (core VerifyLane.tamper_value)
            lines.append("    lane.tamper_value = String(%s)" % mojo_string(entry["tamper_value"]))
        if entry.get("same_as"):
            # doors-device-audit: a function lane equal to another lane of the same run (core VerifyLane.same_as)
            lines.append("    lane.same_as = String(%s)" % mojo_string(entry["same_as"]))
        if entry.get("resident"):
            # doors-device-audit (B): the function lane runs inside a caller-held resident scope of its thread
            # (core/verify_types.mojo VerifyLane.resident, core/verify_run.mojo `_lane_digest`)
            lines.append("    lane.resident = True")
        # (lane w520-v1, B3/B5: a function RIDER's digest is one make of its owner's run, its owner named by the index
        # only: `index_text` VERIFY_LANE_OWNERS from the lane's "fit_of" below; `check_riders`)
        if entry.get("verify"):
            # the multi-call form of a function's conformance.verify (makes fitted first, refs, calls, digest), as
            # capi/tests/conformance.d' X records hold it: a function lane that needs an estimator state
            lines += function_verify_lines(entry["verify"], name)
        for v in entry.get("values", []):
            lines += function_value_lines(v, name)
        for a in entry.get("arrays", []):
            lines.append(array_line("lane", "arrays", a, name))
            # lane w682c (THE WRITE-BACK; core VerifyLane.strided_keys / strided_steps): an array lent in another
            # layout, its element stride per axis, one pair line per axis in axis order
            for step in a.get("strides", []):
                lines.append(word_pair_line("lane", "strided_keys", "strided_steps", a["key"], step))
        for key in entry.get("written", []):
            # lane w682c (core VerifyLane.written_arrays): an array the call writes in place, read back after it
            lines.append("    lane.written_arrays.append(String(%s))" % mojo_string(key))
        if entry.get("expect"):
            # 2026-12-15: THE EXPECTED ANSWER of a function lane of these files (tools/ops/gen_member_schema.py
            # VERIFY_FUNCTION_LANE_KEYS "expect"): a conformance case's expectation list, written by the statements a
            # case-sourced function lane carries (`expectation_lines` above), judged in the lane's one call
            lines += expectation_lines(entry["expect"], name)
        lanes.append({"name": name, "kind": 1, "key": "function:" + name,
                      "expected": references.get("function:" + name, ""),
                      "gpu_only": "cpu" not in m.get("devices", ["cpu"]), "fixture": 0, "fit_form": 0,
                      "before_fit": False, "lines": lines, "function": path, "same_as": entry.get("same_as", ""),
                      "src": entry, "own": path, "expect_source": entry.get("expect_source", ""),
                      "fit_of": entry.get("fit_of", "")})
    return lanes


# ---- the table


def lane_statements(lane):
    """A lane's statements after its constructor line, in order: the ones `lane_lines` writes between the constructor
    and the return, and the ones the packed row holds (`LanePacking.row`)."""
    out = []
    if lane["kind"] == 0:
        if lane["before_fit"]:
            out.append("    lane.before_fit = True")
    if lane.get("cpu_route"):
        # the CPU route: a state made with device='cpu', or of a class served on the CPU only (core
        # VerifyLane.cpu_route; `coverage_lanes`)
        out.append("    lane.cpu_route = %d" % lane["cpu_route"])
    return out + lane["lines"]


def lane_lines(k, lane):
    """A lane as the Mojo statements that build it: THE STATEMENT FORM. Lane w55-fn-verify-tables (2026-12-13): no
    table compiles these any more (a unit's table is packed rows: `LanePacking`); they remain the form the lane
    writers produce, the coverage reads (`lane_arms`) and the tool tests check, and what the packed row is made of."""
    # lane verify-compact: an estimator lane's fixture and fit form are the constructor's last two arguments
    # (core/verify_types.mojo VerifyLane's six-argument overload) instead of two lines; a function lane keeps the four
    out = ["def _lane_%d() raises -> VerifyLane:" % k,
           "    var lane = VerifyLane(String(%s), %s, String(%s), %s%s)" % (
               mojo_string(lane["name"]), "VERIFY_KIND_FUNCTION" if lane["kind"] else "VERIFY_KIND_ESTIMATOR",
               mojo_string(lane["expected"]), "True" if lane["gpu_only"] else "False",
               ", %d, %d" % (lane["fixture"], lane["fit_form"]) if lane["kind"] == 0 else "")]
    out += lane_statements(lane)
    out += ["    return lane^", "", ""]
    return out


# ---- THE PACKED TABLES (lane w55-fn-verify-tables, 2026-12-13)
#
# A unit's table was CODE: one `_lane_<k>` function of statements a lane (`lane_lines`), about 52,000 lines in 21
# tables, each compiled into its unit. It is DATA now: one packed row a lane (tools/ops/packed_rows.py, the shared
# packing pair of lane w55-schema-tables: cells, a pool per group of rows, the statement packer and the layout whose
# decoder it writes) beside the group's pool, and ONE decoder, core/verify_lane_decode.mojo, GENERATED here from the
# same layout as the rows (`Layout.decoder_lines` over core/verify_types.mojo: a field's number is its position in its
# struct, so the rows and the decoder cannot drift, and a row of another layout is refused by its stamp). The decoder is
# compiled into the front only, where every lane runs; a unit compiles its constants and one answer function.
#
# A lane's row is made of the SAME statements `lane_lines` writes (`lane_statements`), fed to the statement packer by
# tools/ops/packed_statements.py (which turns this generator's wider statement form into the packer's). Three records
# are packed and read by hand, form for form (the layout's CUSTOM structs; their readers are core/verify_decode.mojo):
# a VALUE (`LanePacking.value`), an ARRAY (`.array`) and a REFERENCE to earlier makes (`.ref`).

VERIFY_TYPES = SRC / "core" / "verify_types.mojo"
LANE_DECODER = SRC / "core" / "verify_lane_decode.mojo"
#: the packed records and their constructors' arguments (s text, i int, b flag): core/verify_types.mojo's
LANE_CTORS = {"VerifyLane": "sisbii", "VerifyCall": "s", "VerifyMake": "s", "VerifyGrid": "is", "VerifySide": ""}
LANE_CUSTOM = ("SchemaValue", "VerifyArray", "VerifyRef")
#: VerifyLane.fit_weights is a List[Float32], which the layout's scalar types do not hold: one special op an element.
#: "@plain_entry" (audit w1438): an expectation entry of a name and a form alone (`entry_lines` with no value, tolerance, text,
#: dtype or shape: the output is answered, it is finite). Two thirds of the entries of the session's table are such, and five
#: of an entry's seven words said so each time. The decoder writes the same seven words, from one op in place of seven
LANE_SPECIALS = {"VerifyLane": ["@fit_weight", "@plain_entry"]}
LANE_SPECIAL_LINES = {("VerifyLane", "@fit_weight"): ["v.fit_weights.append(Float32(r.next_float()))"],
                      ("VerifyLane", "@plain_entry"): [
                          "v.expect_names.append(r.next_text())", "v.expect_forms.append(r.next_int())",
                          "v.expect_counts.append(0)", "v.expect_tolerances.append(0.0)",
                          'v.expect_texts.append(String(""))', "v.expect_dtypes.append(-1)", "v.expect_ranks.append(-1)"]}
#: the five statements after the name's and the form's that make an entry a plain one, and what they set
PLAIN_ENTRY_REST = entry_lines("", 0, [], 0.0, "", -1, None)[2:]
PLAIN_ENTRY_SETS = [("expect_counts", 0), ("expect_tolerances", 0.0), ("expect_texts", ""), ("expect_dtypes", -1),
                    ("expect_ranks", -1)]
_ENTRY_NAME = re.compile(r"^    lane\.expect_names\.append\((.*)\)$")
_ENTRY_FORM = re.compile(r"^    lane\.expect_forms\.append\((\d+)\)$")


def plain_entry_at(lines, k):
    """(the name's expression, the form) of the plain expectation entry whose statements begin at line K, else None."""
    if lines[k + 2:k + 7] != PLAIN_ENTRY_REST:
        return None
    name, form = _ENTRY_NAME.match(lines[k]), _ENTRY_FORM.match(lines[k + 1])
    return (name.group(1), int(form.group(1))) if name and form else None


#: the decoder functions: the generated ones of the packed records, the hand-written ones of the custom records
DECODER_NAMES = {"VerifyLane": "_lane", "VerifyCall": "_call", "VerifyMake": "_make", "VerifyGrid": "_grid",
                 "VerifySide": "_side",
                 "SchemaValue": "verify_value_decode", "VerifyArray": "verify_array_decode",
                 "VerifyRef": "verify_ref_decode"}
#: THE VALUE FORMS (core/verify_decode.mojo VERIFY_VALUE_*: the same numbers)
VALUE_FORMS = {"int": 0, "float": 1, "bool": 2, "text": 3, "none": 4, "numbers": 5, "array": 6, "integers": 7,
               "texts": 8, "dict": 9, "tree": 10, "bytes": 11, "zeros": 12, "zero_array": 13,
               # lane w560-array-params: an array of a stated shape (any rank) and element type, passed as the C
               # library's strided descriptor (core/verify_c.mojo `add`)
               "shaped": 14}
#: the functions that build a SchemaValue in a lane's statements (`construct_value`, `function_value`)
VALUE_BUILDERS = ("_integers_value", "_texts_value", "_dict_value", "_tree_value", "schema_bytes_value_hex",
                  "_shaped_value")
#: the functions whose one argument is the list they return (`_helper_lines`, the old tables' own)
LIST_HELPERS = ("_f64", "_i64", "_ints", "_shape", "_texts")
#: an array's bytes are written in parts of at most this many bytes (65,536 hex digits a part): one string constant
#: of the tree holds at most packed_rows.LITERAL_LIMIT characters, and the largest lane array is 98,363 bytes
BYTES_PART = 32768
#: a bytes cell of at most this many characters is written in its row; a longer one goes to the table's one pool, always
#: (lane w1429): an array that many tests hold (a block's weights, a fixture's columns) is written once a table. Before, a
#: group's pool took bytes only while it had room, so the same array was written again in every later row of the group, and
#: where an array stood (in the row or the pool) moved with the tests before it, and with it those tests' own keys
#: (tools/ops/verify_data.py `row_cells` writes a reference out, not the flag beside it)
BYTES_INLINE = 24
HEX_ARGUMENT = re.compile(r'verify_hex_bytes\(String\("([0-9a-f]*)"\)\)')


class LanePacking:
    """The verify lanes' packed form: the layout (core/verify_types.mojo's records), its stamp, the row of a lane
    and the decoder module. One per generator run."""

    def __init__(self):
        self.pr, self.ps = packed_tools()
        self.layout = self.pr.Layout(self.pr.parse_structs(VERIFY_TYPES.read_text()), LANE_CTORS, custom=LANE_CUSTOM,
                                     specials=LANE_SPECIALS)
        self.stamp = self.layout.stamp()
        self.ex = self.ps.Expressions(lists=LIST_HELPERS)
        customs = {"SchemaValue": ("SchemaValue", None), "VerifyArray": ("VerifyArray", None),
                   "VerifyRef": ("VerifyRef", None)}
        customs.update({name: ("SchemaValue", name) for name in VALUE_BUILDERS})
        self.customs = customs

    # ---- the custom records (core/verify_decode.mojo reads each, cell for cell)

    def value(self, packer, args):
        """A SchemaValue of a lane's statements as (cells, what the tool tests see): `SchemaValue(...)` in the forms
        `PAIR_VALUES` / `construct_value` / `function_value` write, a builder's call given as `SchemaValue(<builder>,
        its arguments)` (tools/ops/packed_statements.py `Statements`)."""
        pr, ex, pool = self.pr, self.ex, packer.pool

        def form(name):
            return pr.cell_int(VALUE_FORMS[name])

        head = args[0].strip() if args else ""
        empty = 'String("")'
        if len(args) == 1:
            items = ex.value(head)
            if isinstance(items, self.ps.Zeros):
                return form("zeros") + pr.cell_int(items.count), ("zeros", items.count)
            numbers = ex.numbers(head)
            return form("numbers") + pr.cells_floats(numbers), ("numbers", numbers)
        if head == "SCHEMA_VALUE_INT" and len(args) == 4 and args[1] == "0.0" and args[3] == empty:
            n = ex.integer(args[2])
            return form("int") + pr.cell_int(n), ("int", n)
        if head == "SCHEMA_VALUE_FLOAT" and len(args) == 3 and args[2] == empty:
            x = ex.number(args[1])
            return form("float") + pr.cell_float(x), ("float", x)
        if head == "SCHEMA_VALUE_BOOL" and len(args) == 3 and args[1] in ("1.0", "0.0") and args[2] == empty:
            flag = args[1] == "1.0"
            return form("bool") + pr.cell_flag(flag), ("bool", flag)
        if head == "SCHEMA_VALUE_TEXT" and len(args) == 3 and args[1] == "0.0":
            text = ex.text(args[2])
            return form("text") + pool.text(text), ("text", text)
        if head == "SCHEMA_VALUE_NONE" and len(args) == 3 and args[1] == "0.0" and args[2] == empty:
            return form("none"), ("none",)
        if head == "SCHEMA_VALUE_ARRAY" and len(args) == 4 and args[3] == "List[String]()":
            cols = ex.integer(args[2])
            items = ex.value(args[1])
            if isinstance(items, self.ps.Zeros) and cols == 0:
                return form("zero_array") + pr.cell_int(items.count), ("zero_array", items.count)
            numbers = ex.numbers(args[1])
            return form("array") + pr.cells_floats(numbers) + pr.cell_int(cols), ("array", numbers, cols)
        if head == "_integers_value" and len(args) == 2:
            exact = ex.integers(args[1])
            return form("integers") + pr.cells_ints(exact), ("integers", exact)
        if head == "_texts_value" and len(args) == 2:
            items = ex.texts(args[1])
            return form("texts") + pr.cells_texts(items, pool), ("texts", items)
        if head == "_dict_value" and len(args) == 4:
            keys, numbers, texts = ex.texts(args[1]), ex.numbers(args[2]), ex.texts(args[3])
            return (form("dict") + pr.cells_texts(keys, pool) + pr.cells_floats(numbers)
                    + pr.cells_texts(texts, pool)), ("dict", keys, numbers, texts)
        if head == "_tree_value" and len(args) == 4:
            exact, numbers, texts = ex.integers(args[1]), ex.numbers(args[2]), ex.texts(args[3])
            return (form("tree") + pr.cells_ints(exact) + pr.cells_floats(numbers)
                    + pr.cells_texts(texts, pool)), ("tree", exact, numbers, texts)
        if head == "schema_bytes_value_hex" and len(args) == 2:
            items = ex.texts(args[1])
            return form("bytes") + pr.cells_texts(items, pool), ("bytes", items)
        if head == "_shaped_value" and len(args) == 5:
            # lane w560-array-params: the elements (float64 views; the exact integers of an integer dtype), the shape
            # and the element type (MOJOLEARN_DTYPE_*)
            numbers, exact = ex.numbers(args[1]), ex.integers(args[2])
            shape, dtype = ex.integers(args[3]), ex.integer(args[4])
            return (form("shaped") + pr.cells_floats(numbers) + pr.cells_ints(exact) + pr.cells_ints(shape)
                    + pr.cell_int(dtype)), ("shaped", numbers, exact, shape, dtype)
        raise self.pr.PackedError("a SchemaValue of no packed form: SchemaValue(%s)" % ", ".join(args)[:160])

    def bytes_parts(self, pool, raw):
        """An array's bytes as cells: the count of its parts, then per part a flag and the bytes cell (0, in the
        row) or its pool reference (1)."""
        pr = self.pr
        parts = [raw[k:k + BYTES_PART] for k in range(0, len(raw), BYTES_PART)] or [b""]
        out = [pr.cell_int(len(parts))]
        for part in parts:
            cell = pr.cell_bytes(part)
            if len(cell) > BYTES_INLINE:
                out.append(pr.cell_flag(True) + pool.ref(cell))
            else:
                out.append(pr.cell_flag(False) + cell)
        return "".join(out)

    def array(self, packer, args):
        """`VerifyArray(String(key), dtype, shape, verify_hex_bytes(String(hex)))` (`array_line`) as cells."""
        pr, ex, pool = self.pr, self.ex, packer.pool
        hexed = HEX_ARGUMENT.fullmatch(args[3].strip()) if len(args) == 4 else None
        if hexed is None:
            raise pr.PackedError("a VerifyArray of no packed form: VerifyArray(%s)" % ", ".join(args)[:160])
        key, dtype, shape = ex.text(args[0]), ex.integer(args[1]), ex.integers(args[2])
        raw = bytes.fromhex(hexed.group(1))
        return (pool.text(key) + pr.cell_int(dtype) + pr.cells_ints(shape) + self.bytes_parts(pool, raw),
                ("array", key, dtype, shape, raw))

    def ref(self, packer, args):
        """`VerifyRef(String(param), True | False, makes, names)` (`ref_lines`, `ref_to_lines`) as cells."""
        pr, ex, pool = self.pr, self.ex, packer.pool
        if len(args) != 4:
            raise pr.PackedError("a VerifyRef of no packed form: VerifyRef(%s)" % ", ".join(args)[:160])
        param, is_list, makes, names = ex.text(args[0]), ex.flag(args[1]), ex.integers(args[2]), ex.texts(args[3])
        return (pool.text(param) + pr.cell_flag(is_list) + pr.cells_ints(makes) + pr.cells_texts(names, pool),
                ("ref", param, is_list, makes, names))

    def _fit_weight(self, packer, args):
        """One element of VerifyLane.fit_weights (`LANE_SPECIALS`): `_fit_weight(lane, <float>)`."""
        packer.add_special(args[0], "@fit_weight", self.pr.cell_float(float(args[1])))

    def _no_named_text(self, name):
        raise self.pr.PackedError("a lane's statements name no text constant (%s)" % name)

    @staticmethod
    def _helpers():
        """The pair helpers of a lane's statements as the two appends each stands for (`pair_line`,
        `word_pair_line`; core/verify_types.mojo's `_kv` .. `_kc` say the same)."""
        def pair(letter):
            def expand(args):
                if len(args) != (3 if letter == "n" else 4):
                    raise TableError("pair helper _k%s takes %d arguments: %r" % (letter, 3 if letter == "n" else 4,
                                                                                    args[:3]))
                return ["%s.append(%s)" % (args[0], args[2]),
                        "%s.append(%s)" % (args[1], value_expr(letter, "" if letter == "n" else args[3]))]
            return expand

        def words(args):
            if len(args) != 4:
                raise TableError("pair helper _kc takes 4 arguments: %r" % (args[:3],))
            return ["%s.append(%s)" % (args[0], args[2]), "%s.append(%s)" % (args[1], args[3])]

        out = {"_k" + letter: pair(letter) for letter in "vifbtn"}
        out["_kc"] = words
        return out

    # ---- a lane

    def row(self, lane, pool):
        """Lane `lane`'s packed row in the group whose pool is `pool`: the layout's stamp, then the lane's record
        (its constructor's six words: the reference is the front's, so "" here; then its statements' ops)."""
        pr, ps = self.pr, self.ps
        packer = pr.StatementPacker(self.layout, {}, self._no_named_text, pool,
                                    custom={"SchemaValue": self.value, "VerifyArray": self.array,
                                            "VerifyRef": self.ref},
                                    calls={"_fit_weight": self._fit_weight})
        feeder = ps.Statements(packer, self.ex, records=("VerifyCall", "VerifyMake", "VerifyGrid", "VerifySide"),
                               customs=self.customs, helpers=self._helpers(),
                               list_calls={"fit_weights": "_fit_weight"})
        packer.feed("var lane = VerifyLane(%s, %d, %s, %s, %d, %d)" % (
            ps.shown_text(lane["name"]), 1 if lane["kind"] else 0, ps.shown_text(""),
            "True" if lane["gpu_only"] else "False", lane["fixture"] if lane["kind"] == 0 else 0,
            lane["fit_form"] if lane["kind"] == 0 else 0))
        lines, k = lane_statements(lane), 0
        while k < len(lines):
            entry = plain_entry_at(lines, k)
            if entry is None:
                feeder.feed(lines[k])
                k += 1
                continue
            packer.add_special("lane", "@plain_entry", pool.text(self.ex.text(entry[0])) + pr.cell_int(entry[1]))
            k += 2 + len(PLAIN_ENTRY_REST)
        return pr.cell_int(self.stamp) + packer.record("lane")

    def groups(self, lanes, table):
        """[(pool text, [row text])] of a table's lanes in order: ONE group with one pool (lane w1429: a table is a data
        file, so its pool is no string literal and needs no limit; the reader holds a pool by address and copies nothing of
        it per test, core/verify_data.mojo `verify_table_row`). A row over packed_rows.LITERAL_LIMIT is still refused: that
        test's fixture is to be made smaller."""
        try:
            packed = self.ps.packed_groups(lanes, lambda lane, pool: [self.row(lane, pool)],
                                           lambda lane: "lane %s (the %s table)" % (lane["name"], table), pool_limit=None)
        except self.pr.PackedError as problem:
            # (a lane too large for one row: shrink its fixture, AGENTS.md "Verification has light fixtures")
            raise TableError(str(problem))
        groups = [(pool_text, [rows[0] for rows in held]) for pool_text, held in packed]
        for pool_text, group_rows in groups:
            pool_bytes = pool_text.encode("utf-8")  # (once: the reader keeps bytes as they are, and copies a text)
            for row in group_rows:
                self.unpacked(row, pool_bytes)  # every row reads back to its end, by the reader's mirror
        return groups

    # ---- the Python mirror of core/verify_decode.mojo (the generator's own read-back, and the tool tests')

    def _read_value(self, r):
        names = {number: name for name, number in VALUE_FORMS.items()}
        name = names.get(r.next_int())
        if name == "int":
            return ("int", r.next_int())
        if name == "float":
            return ("float", r.next_float())
        if name == "bool":
            return ("bool", r.next_flag())
        if name == "text":
            return ("text", r.next_text())
        if name == "none":
            return ("none",)
        if name == "numbers":
            return ("numbers", r.next_floats())
        if name == "array":
            numbers = r.next_floats()
            return ("array", numbers, r.next_int())
        if name == "integers":
            return ("integers", r.next_ints())
        if name == "texts":
            return ("texts", r.next_texts())
        if name == "dict":
            keys = r.next_texts()
            numbers = r.next_floats()
            return ("dict", keys, numbers, r.next_texts())
        if name == "tree":
            exact = r.next_ints()
            numbers = r.next_floats()
            return ("tree", exact, numbers, r.next_texts())
        if name == "bytes":
            return ("bytes", r.next_texts())
        if name == "shaped":
            numbers = r.next_floats()
            exact = r.next_ints()
            shape = r.next_ints()
            return ("shaped", numbers, exact, shape, r.next_int())
        if name == "zeros":
            return ("zeros", r.next_int())
        if name == "zero_array":
            return ("zero_array", r.next_int())
        raise self.pr.PackedError("a packed lane holds a value of no form")

    @staticmethod
    def _read_array(r):
        key = r.next_text()
        dtype = r.next_int()
        shape = r.next_ints()
        raw = b""
        for _part in range(r.next_int()):
            raw += r.next_pooled().next_bytes() if r.next_flag() else r.next_bytes()
        return ("array", key, dtype, shape, raw)

    @staticmethod
    def _read_ref(r):
        param = r.next_text()
        is_list = r.next_flag()
        makes = r.next_ints()
        return ("ref", param, is_list, makes, r.next_texts())

    def unpacked(self, row, pool_text):
        """The record tree of a packed row (packed_rows.Layout.unpack: (struct, constructor values, [(field, value)]),
        the custom records as `value` / `array` / `ref` show them, a plain entry as the seven words it sets), read with the
        Python mirror of the Mojo reader; refused when the stamp is another layout's or cells are left after the lane's end
        mark."""
        pr = self.pr
        r = pr.Reader(row, pool_text)
        if r.next_int() != self.stamp:
            raise TableError("a packed lane row does not start with the layout's stamp %d" % self.stamp)
        struct_name, head, packed = self.layout.unpack(
            r, "VerifyLane", custom_readers={"SchemaValue": self._read_value, "VerifyArray": self._read_array,
                                             "VerifyRef": self._read_ref},
            special_readers={("VerifyLane", "@fit_weight"): lambda reader: reader.next_float(),
                             ("VerifyLane", "@plain_entry"): lambda reader: (reader.next_text(), reader.next_int())})
        if r.at != len(r.data):
            raise TableError("a packed lane row holds %d bytes after its end mark" % (len(r.data) - r.at))
        ops = []
        for key, value in packed:
            ops += ([("expect_names", value[0]), ("expect_forms", value[1])] + PLAIN_ENTRY_SETS if key == "@plain_entry"
                    else [(key, value)])
        return struct_name, head, ops

    # ---- the decoder module

    def decoder_text(self):
        """core/verify_lane_decode.mojo: the decoder of this layout (packed_rows.Layout.decoder_lines) and
        `verify_lane_decode`, which checks a row's stamp and reads its lane."""
        out = [
            "# SPDX-License-Identifier: Apache-2.0",
            "# GENERATED by tools/ops/gen_verify_table.py from core/verify_types.mojo (the records' fields, in their",
            "# declaration order) through tools/ops/packed_rows.py `Layout`; do not edit (rerun the generator).",
            '"""THE CORE VERIFY\'S LANE DECODER (lane w55-fn-verify-tables, 2026-12-13): a lane\'s PACKED ROW (a unit\'s',
            "verify_table_<unit>.rows, run-time data since lane w591; core/packed_rows.mojo's cells) read into the `VerifyLane` the run reads, field",
            "for field what the table's generated statements built before. A record is its constructor's cells, then",
            "(field number, value) pairs to its end mark; a field's number is its position among its struct's packed",
            "fields in core/verify_types.mojo, so a new field there changes this file and every row together (the stamp",
            "below is the layout's hash: a row of another layout is refused in words, never misread). The values, arrays",
            "and references of a lane are read by hand (core/verify_decode.mojo).",
            "",
            "Compiled into the front only (core/core_verify.mojo `_built`), where every lane runs. Once per lane per",
            "verify run; nothing here is on a product call path. Serial by nature: one row is one stream. No state.",
            '"""',
            "from core.packed_rows import PackedReader, PackedText",
            "from core.verify_types import VerifyLane, VerifyCall, VerifyMake, VerifyGrid, VerifySide",
            "from core.verify_decode import verify_value_decode, verify_array_decode, verify_ref_decode",
            "",
            "#: the layout's stamp (tools/ops/packed_rows.py `Layout.stamp`): first in every lane's row",
            "comptime VERIFY_LANE_LAYOUT = %d" % self.stamp]
        out += self.layout.decoder_lines(lambda name: DECODER_NAMES[name], LANE_SPECIAL_LINES)
        out += [
            "", "",
            "def verify_lane_decode(row: PackedText) raises -> VerifyLane:",
            '    """The lane of one packed row, built fresh (its own lists), without a reference (the front\'s index holds',
            '    them: core/core_verify.mojo sets `expected`). Once per lane per verify run."""',
            "    var r = PackedReader(row)",
            "    var stamp = r.next_int()",
            "    if stamp != VERIFY_LANE_LAYOUT:",
            '        raise Error("RuntimeError: mojolearn core verify: a lane\'s packed row is of layout " + String(stamp)',
            '            + " and this library\'s decoder of layout " + String(VERIFY_LANE_LAYOUT)',
            '            + " (an internal error: the parts of this library are of different builds; please report it)")',
            '    return _lane(r, String(""))',
            ""]
        return "\n".join(out) + "\n"


def coverage_rows(manifest, lanes, est_why, fn_fixture, fn_why, conformance):
    """One row per estimator and function of the manifest: (name, kind, lane, fixture, digest, reference, why)."""
    by_key = {l["key"]: l for l in lanes}
    entries = {e["name"]: e for e in conformance["estimators"]}
    rows = []
    for e in manifest.get("estimators", []):
        name = e["name"]
        lane = by_key.get("estimator:" + name)
        entry = entries.get(name, {})
        # lane VERIFY-COVER: an estimator with its own verify lane ("verify") has its fixture and its digest (its
        # fitted state's, or its one call's outputs')
        has_fixture = bool(entry) and (entry.get("skip") not in SKIP_WHY or "verify" in entry)
        served = not e.get("c_pending") and e.get("routed", True)
        why = "" if lane else est_why.get(name, "no conformance case")
        if not lane and e.get("c_pending") and not entry.get("verify_none"):
            # the manifest's own words for an estimator the C path does not make (its first sentence)
            why = "the C path does not serve it yet: " + str(e["c_pending"]).split(" (", 1)[0]
        rows.append((name, 0, 1 if lane else 0, 1 if has_fixture else 0,
                     1 if served and (entry.get("digest") or "verify" in entry) else 0,
                     1 if lane and lane["expected"] else 0, why))
    for f in manifest.get("functions", []):
        path = f["path"]
        lane = by_key.get("function:" + path)
        why = "" if lane else fn_why.get(path, "no conformance case")
        rows.append((path, 1, 1 if lane else 0, 1 if path in fn_fixture else 0,
                     # (lane coverage round 2: a no-output function's own verify lane digests the state it changes)
                     1 if (f.get("outputs") or lane) and not f.get("c_pending") else 0,
                     1 if lane and lane["expected"] else 0,
                     why))
    return rows


# ---- lane verify-cover2 (2026-12-10): WHICH LANES EXECUTE EACH PUBLIC NAME, from the lanes' own data
#
# The coverage listing above says whether a row has a lane OF ITS OWN NAME. A public name is also executed by lanes of
# other names: a make, a make call, a function call (a Session's node of it too, `session_node`, where the lane digests or
# states what the node answered) or a named constructor inside another lane's spec, a state a called
# function or method answers (import_model -> ImportedProgram, CausalLM.stream -> GenerationStream), the class a named
# constructor builds (Checkpoint.open -> Checkpoint). These are read from each lane's SOURCE (the conformance entry,
# verify form or function case the generator wrote the lane's statements from) and the manifest, never matched by name.
# The answer is emitted twice from one computation: VERIFY_COVERAGE_BY in the index (core/core_verify.mojo
# `verify_coverage_report` answers it at run time as "covered" / "covered_by") and COVERAGE_TSV, the file
# tools/ops/check_verify_coverage.py reads. A lane that expects a refusal (`lane.expect_refusal`) runs the name's
# admission only: it is listed apart ("refused_by") and never counts as executing it.

COVERAGE_TSV = SRC / "core" / "verify_coverage.tsv"
#: the keys of a lane's source whose text value names a schema class or named constructor ("estimator", "make") or a
#: public function path ("function"), and the key naming a method a call runs on a state
_EXEC_CLASS_KEYS = ("estimator", "make")
_EXEC_FUNCTION_KEY = "function"
_METHOD_KEY = "method"
#: the lane's arms, read from the statements the generator wrote for it (what the core runs), in this order
_ARM_LINES = (("lane.fit_partial = True", "partial_fit"), ("lane.partial_fits = ", "partial_fits"),
              ("lane.fit_weights = ", "sample_weight"), ("lane.fit_block.append", "fit_block"),
              ("lane.source_batch = ", "batch_source"), ("lane.roundtrip = True", "roundtrip"),
              # (lane verify-compact: a set_params value is one pair-helper call naming `lane.set_keys`)
              ("lane.batch = True", "batch"), ("(lane.set_keys, ", "set_params"),
              ("lane.param_reads = ", "get_params"), ("lane.grid.append", "grid"), ("lane.resident = True", "resident"),
              ("lane.shards = True", "shards"), ("lane.peer.append", "peer"), ("lane.file_names.append", "files"),
              ("lane.package_files.append", "packaged_model"),  # lane w526: a model file the package ships
              (".tamper = True", "tamper"), ("lane.same_as = ", "same_as"),
              # 2026-12-14: the old oracle is the one expectation of the leading form (`oracle_lines`; 2026-12-15: by
              # its form, since a joined member case's expectation of "" names the call's one output too)
              ("    lane.expect_forms.append(%d)" % EXPECT_LEADING, "oracle"),
              ("lane.expect_refusal = ", "refusal"))
_CALL_RE = re.compile(r'^    lane\.call_method = String\("([^"]*)"\)|^    var (?:call|after)_\d+ = VerifyCall\(String\("([^"]+)"\)\)')


#: audit verify-cover2 (2026-12-10): the keys of a source whose subtree the verify never RUNS: a comparison target the
#: C smoke checks (a function case's "same_as" method, "same_as_function"), so a name only there is not executed
_NOT_RUN_KEYS = ("same_as", "same_as_function")


def session_node(call):
    """The path of the public function that a call of a Session runs as a node ("" for any other call, and for one the test
    expects refused): Session.function's value "function" is the path. A function whose equations are saved programs and
    whose arrays are tensors (sde.sdeint) may be called by its tests in this form alone. An estimator's node ("PCA.fit") has
    a path too; the reader's own table of functions leaves it out."""
    if call.get("method") != "function" or call.get("refusal"):
        return ""
    for v in call.get("values") or []:
        if isinstance(v, dict) and v.get("key") == "function" and isinstance(v.get("text"), str):
            return v["text"]
    return ""


def _source_names(src, top_estimator=True):
    """(class names, function paths, method names) a lane's source names anywhere in it (`_EXEC_*_KEYS`), except under
    `_NOT_RUN_KEYS`. `top_estimator` False: the source's own top-level "estimator" (a verify form's lane state) is left
    to the caller (`lane_executes`: counted only when the lane runs something on it). One walk with an explicit stack
    (no recursion limit on a deep spec)."""
    classes, functions, methods = set(), set(), set()
    stack = [(src, True)]
    while stack:
        x, top = stack.pop()
        if isinstance(x, dict):
            for key, value in x.items():
                if key in _NOT_RUN_KEYS:
                    continue
                if isinstance(value, str) and value:
                    if key in _EXEC_CLASS_KEYS:
                        if top_estimator or not top or key != "estimator":
                            classes.add(value)
                    elif key == _EXEC_FUNCTION_KEY:
                        functions.add(value)
                    elif key == _METHOD_KEY:
                        methods.add(value)
                elif isinstance(value, (dict, list)):
                    stack.append((value, False))
        elif isinstance(x, list):
            stack.extend((item, False) for item in x)
    return classes, functions, methods


def _lane_state_used(v):
    """audit verify-cover2 (2026-12-10): whether a verify form RUNS something on the lane's own state, so that its
    class reaches the digest: its fit (fit_method), its one call, calls that build it before the fit, a grid, a fit
    output, a call on it (no "on": core VERIFY_ON_LANE), or a call value naming it ("ref" / "saved": "lane"). A form
    whose calls all run on its makes (identity.sequence-onnx-import-*: a Generator that only holds the test, never
    called) does not execute its own class. Lane w1372: the test is still filed under that class's library
    (`verify_units`), so a holder is a class of the library the calls run in, never of an unrelated family."""
    if v.get("fit_method", "fit") or v.get("call") or v.get("calls_first") or v.get("grid") or v.get("fit_output"):
        return True
    for call in v.get("calls") or []:
        if not isinstance(call, dict):
            continue
        if (not call.get("function") and not call.get("make") and not call.get("load")
                and call.get("on", -1) == -1):
            return True
        if call.get("load") == "lane":
            return True
        for value in call.get("values") or []:
            if isinstance(value, dict) and "lane" in (value.get("ref"), value.get("saved")):
                return True
    return False


def _made_states_used(src):
    """The classes of the states a lane's FUNCTION MAKES answer ("state" beside "function": lm_corpus.prepare's output is a
    bare handle, so its row does not name TokenizedCorpus; audit w900a), of those makes the lane USES: a call or a make
    runs on it ("on": k), or one is given it (a REF's "makes": [k], a value's "ref" / "refs": "make:k"). A state that is
    made and read by nothing is judged by nothing, so its class is not credited (audit w921). One walk of the source,
    only for a lane with such a make."""
    made = {k: m["state"] for k, m in enumerate(src.get("makes") or [])
            if isinstance(m, dict) and m.get(_EXEC_FUNCTION_KEY) and isinstance(m.get("state"), str) and m["state"]}
    if not made:
        return set()
    used, stack = set(), [src]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            named = [x.get("on"), x.get("ref")]
            for key in ("makes", "refs"):
                if isinstance(x.get(key), list):
                    named.extend(x[key])
            for word in named:
                if isinstance(word, str) and re.match(r"^make:\d+$", word):
                    word = int(word[len("make:"):])
                if isinstance(word, int) and not isinstance(word, bool):
                    used.add(word)
            stack.extend(value for key, value in x.items() if key not in _NOT_RUN_KEYS)
        elif isinstance(x, list):
            stack.extend(x)
    return {state for k, state in made.items() if k in used}


def _state_kinds(outputs, est_rows):
    """The schema classes among an output list's state outputs (C55 kind_name)."""
    return {o.get("kind_name") for o in outputs or []
            if isinstance(o, dict) and o.get("kind") == "state" and o.get("kind_name") in est_rows}


def lane_executes(lane, est_rows, fn_rows):
    """(estimator rows, function rows) lane `lane` executes: its own row, every class, named constructor and function
    its source names that is a manifest row, the class each named constructor builds ("constructs"), the state classes
    the functions it calls answer, the class of a function make's state that it uses (`_made_states_used`), and (to a
    fixed point) the state classes the methods it calls answer on a class it holds. A verify form's own top-level
    estimator (the lane's state) counts only when the lane runs something on it (`_lane_state_used`; audit
    verify-cover2). A function that a Session runs as a node counts only when the node's own answer reaches a call the
    lane digests or states (verify_method_coverage.py `nodes_compared`): one whose answer is thrown away is no test of it."""
    src = lane.get("src") or {}
    form = lane["kind"] == 0 and isinstance(src.get("fit_method"), str)  # a verify form (it always names fit_method)
    classes, functions, methods = _source_names(src, top_estimator=not form)
    classes |= _made_states_used(src)
    if form and isinstance(src.get("estimator"), str) and src["estimator"] and _lane_state_used(src):
        classes.add(src["estimator"])
    if lane["kind"] == 1:
        functions.add(lane["function"])
    elif lane.get("own"):
        classes.add(lane["own"])
    if "function" in methods:  # (Session.function, the only method of that name)
        import verify_method_coverage as MC  # (tools/ops: a sibling, which imports this module when it runs)
        functions |= MC.nodes_compared(MC.Classes.of(est_rows, fn_rows), lane)
    est = {c for c in classes if c in est_rows}
    fns = {f for f in functions if f in fn_rows}
    held = set(est)
    for c in est:
        built = est_rows[c].get("constructs")
        if built in est_rows:
            held.add(built)
    for f in fns:
        held |= _state_kinds(fn_rows[f].get("outputs"), est_rows)
    grown = True
    while grown:  # a fixed point over the few classes one lane holds
        grown = False
        for c in list(held):
            for m in est_rows[c].get("methods") or []:
                if isinstance(m, dict) and m.get("name") in methods:
                    more = _state_kinds(m.get("outputs"), est_rows) - held
                    if more:
                        held |= more
                        grown = True
    return held, fns


def lane_arms(lane):
    """The arms lane `lane` runs, from its source's fit method and its generated statements: fit (an estimator lane
    fitted, "fit:<method>" through another method), each
    method it calls ("call:<method>"), each function a call of it runs ("fn:<path>"), the flags of `_ARM_LINES`, and
    "gpu" for a lane only a GPU column runs."""
    arms = []
    if lane["kind"] == 0:
        # a verify form's fit_method ("" no fit: a named constructor's state, a specification); the generic case fits
        fit_method = (lane.get("src") or {}).get("fit_method", "fit")
        if fit_method:
            arms.append("fit" if fit_method == "fit" else "fit:" + fit_method)
    seen = set()
    for line in lane["lines"]:
        m = _CALL_RE.match(line)
        if m:
            word = "call:" + (m.group(1) or m.group(2))
            if word not in seen:
                seen.add(word)
                arms.append(word)
        elif re.match(r"^    (?:call|after)_\d+\.(?:function|make|load_as) = String\(", line):
            # a public function call, or a make call (a construction after the calls before it), inside the calls;
            # lane onnx-ext: a load call as "load:<class>" (the model load of a file an earlier call wrote)
            word = ("fn:" if ".function = " in line else ("load:" if ".load_as = " in line else "make:")) + \
                line.split('String("', 1)[1].rsplit('")', 1)[0]
            if word not in seen:
                seen.add(word)
                arms.append(word)
    for needle, word in _ARM_LINES:
        if word not in seen and any(needle in line for line in lane["lines"]):
            seen.add(word)
            arms.append(word)
    if any(line.startswith("    lane.expect_forms.append(") and line != "    lane.expect_forms.append(%d)" % (
            EXPECT_LEADING) for line in lane["lines"]):
        arms.append("answer")  # 2026-12-14: its case's stated outputs, judged in its fit (`expectation_lines`)
    if lane["gpu_only"]:
        arms.append("gpu")
    if lane.get("cpu_route"):
        arms.append("cpu-forward")  # the CPU route, forwarded by a GPU library's C functions (`coverage_lanes`)
        if lane["cpu_route"] == CPU_ROUTE_REPEAT:
            arms.append("gpu")  # (the CPU column would only repeat its twin)
    return arms


def lane_refuses(lane):
    """True when the lane expects a refusal (it runs the name's admission, not its computation)."""
    return any(line.startswith("    lane.expect_refusal = ") for line in lane["lines"])


def _cpu_route_lane(src):
    """2026-12-17: True when the lane's source makes a state with device 'cpu': its construct, a make's construct,
    or a MAKE call's value {"key": "device", "kind": "str", "text": "cpu"} (the device='cpu' twins of the lanes of
    the names that replaced HostForest, HostGBDT and LanguageModelInference). A walk over the lane's few keys."""
    def says_cpu(construct):
        return isinstance(construct, dict) and construct.get("device") == "cpu"
    if says_cpu(src.get("construct")):
        return True
    for made in src.get("make") or []:
        if isinstance(made, dict) and says_cpu(made.get("construct")):
            return True
    for call in src.get("calls") or []:
        for v in (call.get("values") or []) if isinstance(call, dict) else []:
            if isinstance(v, dict) and v.get("key") == "device" and v.get("text") == "cpu":
                return True
    return False


#: THE CPU ROUTE of a lane (core/verify_types.mojo VERIFY_CPU_ROUTE_*: the same numbers; `coverage_lanes`)
CPU_ROUTE_FORWARD = 1
CPU_ROUTE_REPEAT = 2
#: a lane source's words that describe it and change nothing it runs (`_repeats_twin` leaves them out)
_TWIN_WORDS = ("lane", "name", "note", "old_case", "profile", "same_as")


def _without_device(value):
    """A lane source with every device setting taken out: a dict's "device" key and a named value whose "key" is
    "device", at any depth (a construct, a make's construct, a call's values). A walk over the source's few keys."""
    if isinstance(value, dict):
        return {k: _without_device(v) for k, v in value.items() if k != "device"}
    if isinstance(value, list):
        return [_without_device(v) for v in value
                if not (isinstance(v, dict) and v.get("key") == "device")]
    return value


def _repeats_twin(lane, by_name):
    """2026-12-17: True when the lane names a same_as twin whose source is the lane's own but for device='cpu' (and
    the words of `_TWIN_WORDS`): on the CPU column, where device='cpu' is the library's own, the lane would run its
    twin's exact calls again. A lane that also changes another setting (threaded=False, threads, a file path) is not
    a repeat: it runs on every column."""
    twin = by_name.get(lane.get("same_as") or "")
    if twin is None:
        return False
    mine = {k: v for k, v in (lane.get("src") or {}).items() if k not in _TWIN_WORDS}
    theirs = {k: v for k, v in (twin.get("src") or {}).items() if k not in _TWIN_WORDS}
    return _without_device(mine) == _without_device(theirs) and mine != theirs


def coverage_lanes(manifest, lanes):
    """Per coverage row (manifest order: estimators, then functions, as `coverage_rows`): (the lanes that execute it,
    the lanes that only expect its refusal), as lane numbers in lane order.

    THE CPU ROUTE (2026-12-17, replaces lane["cpu_column"]): from the same read, each lane that runs a class the
    manifest serves on the CPU only ("devices" without "gpu"; none today) or makes a state with device='cpu'
    (`_cpu_route_lane`: the device='cpu' lanes, identity.*.cpu) is marked lane["cpu_route"] (core
    VerifyLane.cpu_route). The verify makes every state through the C functions (core/verify_c.mojo), and a GPU
    library's C functions forward such a
    construction to the CPU column's library beside it (core/column_forward.mojo), so the lane RUNS ON EVERY GPU COLUMN
    and proves that forward: CPU_ROUTE_FORWARD. Its digest is held to its reference and, by same_as, to its twin run on
    the GPU in the same run; the core refuses it when the state was not made by the CPU column's library
    (core/verify_run.mojo `_made`: device= recorded and not obeyed) or when no CPU library is beside the GPU one. A lane
    whose source is its same_as twin's but for device='cpu' (`_repeats_twin`) would only repeat that twin on the CPU
    column, where device='cpu' is the library's own: CPU_ROUTE_REPEAT, NOT_ON_COLUMN there. A lane that is also gpu_only
    (its kernels exist on a GPU only) contradicts its own CPU route: refused here."""
    est_rows = {e["name"]: e for e in manifest.get("estimators", [])}
    fn_rows = {f["path"]: f for f in manifest.get("functions", [])}
    by_name = {lane["name"]: lane for lane in lanes}
    by_row = {}
    for k, lane in enumerate(lanes):
        lane.pop("cpu_route", None)  # (decided here, from the lane's source, every run)
        est, fns = lane_executes(lane, est_rows, fn_rows)
        host_only = sorted(c for c in est if "gpu" not in (est_rows[c].get("devices") or ["cpu", "gpu"]))
        if host_only:
            # a class served on the CPU only: a GPU library's C functions forward its construction by name to the CPU
            # column's library (capi `_host_only_class`), so the lane runs there through the forward
            if lane["gpu_only"]:
                raise TableError("lane %s runs %s (served on the CPU only) and is gpu_only: no column runs it" % (
                    lane["name"], ", ".join(host_only)))
            lane["cpu_route"] = CPU_ROUTE_FORWARD
        elif _cpu_route_lane(lane.get("src") or {}):
            # a construction with device='cpu': on a GPU column the verify's construction through the C functions is
            # forwarded to the CPU column's library beside it; on the CPU column a pure twin only repeats its same_as
            if lane["gpu_only"]:
                raise TableError("lane %s makes a state with device='cpu' and is gpu_only: no column runs it" % (
                    lane["name"],))
            lane["cpu_route"] = CPU_ROUTE_REPEAT if _repeats_twin(lane, by_name) else CPU_ROUTE_FORWARD
        slot = 1 if lane_refuses(lane) else 0
        for name in est:
            by_row.setdefault((0, name), ([], []))[slot].append(k)
        for path in fns:
            by_row.setdefault((1, path), ([], []))[slot].append(k)
    keys = [(0, e["name"]) for e in manifest.get("estimators", [])] + [
        (1, f["path"]) for f in manifest.get("functions", [])]
    return [by_row.get(key, ([], [])) for key in keys]


COVERAGE_TSV_HEAD = ("# GENERATED by tools/ops/gen_verify_table.py (lane verify-cover2): one row per estimator and function "
                     "of capi/mojolearn_api.json and the verify lanes that execute it; do not edit.\n"
                     "# own: 1 when a lane has the row's own name. covered: how many lanes execute it (a refusal lane "
                     "never counts). lanes: each executing lane as name[arms]. refused_by: lanes that only expect its "
                     "refusal. why: why it has no lane of its own name.\n"
                     "# tools/ops/check_verify_coverage.py fails on a row with covered 0 that "
                     "tools/ops/verify_coverage_exempt.tsv does not list.\n")


def coverage_tsv_text(rows, cover, lanes):
    """COVERAGE_TSV: name, kind (estimator / function), own, covered, lanes, refused_by, why."""
    def clean(text):
        return text.replace("\t", " ").replace("\n", " ")

    out = [COVERAGE_TSV_HEAD, "name\tkind\town\tcovered\tlanes\trefused_by\twhy\n"]
    arms = {}
    for r, (runs, refusals) in zip(rows, cover):
        words = []
        for k in runs:
            if k not in arms:
                arms[k] = ",".join(lane_arms(lanes[k]))
            words.append("%s[%s]" % (lanes[k]["name"], arms[k]))
        out.append("%s\t%s\t%d\t%d\t%s\t%s\t%s\n" % (
            clean(r[0]), "function" if r[1] else "estimator", r[2], len(runs), clean("; ".join(words)),
            clean("; ".join(lanes[k]["name"] for k in refusals)), clean(r[6] or "-")))
    return "".join(out)


#: THE EXPECTED ANSWER'S LISTING (2026-12-14): one row per verify lane, what its run judges beside its digest (values,
#: structure, refusal words) or "none" (digest only: the work list of the default-settings cases), and where its
#: expectations come from. Data for people and the release gate's report; nothing compiles or reads it at run time.
EXPECTATIONS_TSV = SRC / "core" / "verify_expectations.tsv"
#: the words of a case's `source` that say its expected values were RECORDED from this library (never independent),
#: and the words that name an outside source (a reference implementation's number, its docstring, a definition or
#: formula evaluated by hand, an analytic answer). A source with neither is "unstated": not counted independent.
_RECORDED_WORDS = ("recorded", "our output", "our own output", "mojolearn's output", "this library's output",
                   "the core answers", "as the core answers", "the core verify lane", "golden", "snapshot",
                   "from the core's", "the library's answer")
#: lane w1035: the same words where they say something else (an estimator test's note is read since then): an operation a
#: tape records, the configuration a note names as recorded, a rule, a golden-section search, "four outputs". Never "the
#: recorded reference" or "the recorded rows" (audit w1035a): a value said to be one of those is this library's own, and an
#: operation beside it in the note would have made it a derived one
_NOT_RECORDED = re.compile(r"\bl = [^;]{0,80}? (?:is|are) recorded\b(?! from)|\bputs the recorded rows in the states' order\b"
                           r"|\brecorded (?:configuration|rule|obstacle)\b|\bgolden[- ]section\b"
                           r"|\bfour outputs?\b|\bits snapshot\b|\bso its recorded reference holds\b"
                           r"|\bbacked by a recorded reference\b")
_INDEPENDENT_WORDS = TW.OUTSIDE_WORDS  # (one list: the generation refuses a new stated number without a derivation by it)
# (2026-12-15: "exact" is no longer an outside source's word: "an exact match", "the exact bits", "exact text" name a
# comparison, not where the expected value came from)
#: an entry's forms that state a value (numbers or a text) and those that state a property of the method's definition
#: (a range, rows summing to a value, the members of a set: independent of this library's output by construction)
_VALUE_FORMS = EXPECT_VALUES | EXPECT_LEADING | EXPECT_TEXT | EXPECT_CONTAINS | EXPECT_FILE_SHA256
_PROPERTY_FORMS = (EXPECT_RANGE | EXPECT_ROWS_SUM | EXPECT_IN_SET | EXPECT_COLUMN_ZEROS | EXPECT_EIGENVECTORS
                   | EXPECT_TEXT_IN | EXPECT_RELATION)
#: the reasons an estimator lane carries no member case's expectation (`member_join`), by their first words, as the
#: listing counts them
_JOIN_KINDS = (("its digest is the fitted state", "fitted-state digest"),
               ("its digest is a make", "a make's digest"), ("its own setup", "own setup"),
               ("its own fit form", "own fit form"), ("its fixture", "fixture form"),
               ("its fit takes no plain", "fit form"), ("a construct value or keyword", "value kinds"),
               ("its call scores class codes", "code scores"), ("its call answers a state", "state output"),
               ("no member case", "no member case"),
               ("its member cases make it with other settings", "other settings"),
               ("its member cases call other methods", "other method"),
               ("member cases call", "data only"), ("member cases are its call", "checks not judged"))


def entry_origin(form, origin):
    """Where one expectation entry of form `form` comes from, its lane's source being of `origin`
    (`expectation_origin`): "structure" (a dtype, a shape, the output's presence, finite: independent by
    construction), "independent" (a value its source names an outside source for, or a property of the method's
    definition), "recorded" (its source says it was recorded from this library) or "unknown" (a value whose source
    states neither)."""
    if form & _VALUE_FORMS:
        return {"independent": "independent", "recorded": "recorded"}.get(origin, "unknown")
    if form & _PROPERTY_FORMS:
        return "recorded" if origin == "recorded" else "independent"
    return "structure"


def join_kind(why):
    """The listing's word for an estimator lane's reason to carry no member case (`_JOIN_KINDS`)."""
    for words, kind in _JOIN_KINDS:
        if why.startswith(words) or (words in ("member cases call", "member cases are its call") and words in why):
            return kind
    return "other"


def expectation_origin(text):
    """'recorded', 'independent' or 'unstated' for a case's `source` text (the words above; recorded wins)."""
    t = (text or "").lower()
    said = _NOT_RECORDED.sub(" ", t)
    if any(w in said for w in _RECORDED_WORDS):
        return "recorded"
    if any(w in t for w in _INDEPENDENT_WORDS):
        return "independent"
    return "unstated"


def lane_expectations(lane):
    """(kinds, entries, origin, source, tally) of lane `lane`, read from its statements (what the core judges): kinds
    of "values" (numbers or a text), "structure" (a dtype, extents, the output's presence or absence, finite),
    "property" (a range, a row sum, a set) and "refusal" (its refusal's words); entries the count of its expectations
    (a refusal one); origin as `expectation_origin` ("own-words" for a refusal: the library's own words stated by the
    lane; "schema" when every expectation is the schema's for its call, `schema_expectations`; "-" none); source the
    text its origin is read from (a joined estimator lane's: its member cases' `fixture`); tally its entries by
    `entry_origin` (and "own-words" for a refusal), the schema's last `schema_entries` by the origin "schema"."""
    forms = [int(line.rsplit("(", 1)[1].rstrip(")")) for line in lane["lines"]
             if line.startswith("    lane.expect_forms.append(")]
    refusal = lane_refuses(lane)
    kinds = []
    if any(f & _VALUE_FORMS for f in forms):
        kinds.append("values")
    if any(f & (EXPECT_DTYPE | EXPECT_SHAPE) or not f & (_VALUE_FORMS | _PROPERTY_FORMS) for f in forms):
        kinds.append("structure")
    if any(f & _PROPERTY_FORMS for f in forms):
        kinds.append("property")
    if refusal:
        kinds.append("refusal")
    src = lane.get("src") or {}
    n_schema = min(int(lane.get("schema_entries") or 0), len(forms))
    own = forms[:len(forms) - n_schema]
    # (audit w692a: an estimator lane's named oracle is a values entry, its origin the lane's note as the leading one's)
    if any(f & EXPECT_LEADING for f in own) or (lane.get("kind") == 0 and own and own_expect(src)):
        source = src.get("note") or ("the old verify commands' analytic oracle (core/schema/verify_lanes.json "
                                     "expect)")
        origin = expectation_origin(source)
    elif own:
        source = lane.get("expect_source") or src.get("source") or ""
        origin = expectation_origin(source)
    elif forms:
        source, origin = SCHEMA_SOURCE, "schema"
    elif refusal:
        source, origin = "the library's own refusal words, stated by the lane", "own-words"
    else:
        source, origin = "", "-"
    tally = {}
    for k, f in enumerate(forms):
        word = entry_origin(f, origin if k < len(own) else "schema")
        tally[word] = tally.get(word, 0) + 1
    if refusal:
        tally["own-words"] = tally.get("own-words", 0) + 1
    return kinds, len(forms) + (1 if refusal else 0), origin, source, tally


#: the listing's words of a schema entry's form (`expectations_tsv_text`: what the schema expectations judge)
_SCHEMA_FORM_WORDS = ((EXPECT_ABSENT, "absent"), (EXPECT_DTYPE, "dtype"), (EXPECT_SHAPE, "shape"),
                      (EXPECT_FINITE, "finite"), (EXPECT_RANGE, "range"), (EXPECT_ROWS_SUM, "rows_sum"),
                      (EXPECT_IN_SET, "in_set"))


def expectations_tsv_text(lanes):
    """EXPECTATIONS_TSV: its counts (comment lines), then lane, kind, answer (the kinds joined, or "none"),
    expectations, origin, source, one row per lane in lane order."""
    def clean(text):
        return text.replace("\t", " ").replace("\n", " ")

    rows, counts, entries = [], {"values": 0, "structure": 0, "property": 0, "refusal": 0, "none": 0}, {}
    judged = {"function": 0, "estimator": 0}
    not_joined, none_why, schema_forms, undecided, left = {}, {}, {}, {}, {}
    schema_lanes = 0
    for lane in lanes:
        kinds, n, origin, source, tally = lane_expectations(lane)
        kind = "function" if lane["kind"] else "estimator"
        for k in kinds:
            counts[k] += 1
        if kinds:
            judged[kind] += 1
        else:
            counts["none"] += 1
            word = schema_kind(lane.get("schema_why") or "")
            none_why[word] = none_why.get(word, 0) + 1
        for word, count in tally.items():
            entries[word] = entries.get(word, 0) + count
        n_schema = int(lane.get("schema_entries") or 0)
        if n_schema:
            schema_lanes += 1
            forms = [int(line.rsplit("(", 1)[1].rstrip(")")) for line in lane["lines"]
                     if line.startswith("    lane.expect_forms.append(")][-n_schema:]
            for f in forms:
                words = [w for bit, w in _SCHEMA_FORM_WORDS if f & bit] or ["answered"]
                for w in words:
                    schema_forms[w] = schema_forms.get(w, 0) + 1
        for w in lane.get("schema_undecided") or ():
            undecided[w] = undecided.get(w, 0) + 1
        for w in lane.get("schema_left") or ():
            left[w] = left.get(w, 0) + 1
        if lane["kind"]:
            join = "-"
        elif lane.get("joined"):
            join = "joined %s" % ", ".join(lane["joined"])
        else:
            join = lane.get("join_why") or "-"
            if not kinds and lane.get("join_why"):
                word = join_kind(lane["join_why"])
                not_joined[word] = not_joined.get(word, 0) + 1
        schema = str(n_schema) if n_schema else (lane.get("schema_why") or "-")
        rows.append("%s\t%s\t%s\t%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\n" % (
            clean(lane["name"]), kind, ",".join(kinds) or "none", n, tally.get("independent", 0),
            tally.get("structure", 0), tally.get("unknown", 0), origin, clean(join)[:300], clean(schema)[:300],
            clean(source)[:300]))
    stated = judged["function"] + judged["estimator"]

    def listed(d):
        return ", ".join("%s %d" % (k, d[k]) for k in sorted(d)) or "none"

    head = ("# GENERATED by tools/ops/gen_verify_table.py (2026-12-14): per verify lane, what its run judges beside its "
            "digest (core/verify_run.mojo `_answer_check`); do not edit.\n"
            "# answer: values (numbers or a text), structure (a dtype, extents, the output's presence or absence, "
            "finite), property (a range, a row sum, a set), refusal (its words), or none (digest only). independent / "
            "structure / unknown: the lane's expectations whose value comes from an outside source or a property the "
            "schema declares, that state structure only (independent by construction), and whose value's source "
            "states neither (recorded: recorded from this library; own-words: a refusal's). origin: the lane's source "
            "as read (independent, recorded, unstated, own-words; schema: every expectation is the schema's for its "
            "call). join: an estimator lane's member cases joined (`member_join`), or why none is its call. schema: "
            "the expectations the schema implies for the lane's own call (`schema_expectations`), or why none.\n"
            "# lanes %d: with an expectation %d (function lanes %d, estimator lanes %d; values %d, structure %d, "
            "property %d, refusal %d), none %d. expectations: %s. none, by why: %s. estimator lanes not joined to a "
            "member case, by why: %s.\n"
            "# schema expectations: lanes %d; entries by check: %s; fitted-attribute shapes %d on %d fit-only lanes "
            "(one shape read each); multi-call lanes judging their calls %d; outputs not checked, by why: %s; "
            "member checks not judged: %s.\n" % (
                len(lanes), stated, judged["function"], judged["estimator"], counts["values"], counts["structure"],
                counts["property"], counts["refusal"], counts["none"], listed(entries), listed(none_why),
                listed(not_joined), schema_lanes, listed(schema_forms),
                sum(int(l.get("schema_attributes") or 0) for l in lanes),
                sum(1 for l in lanes if l.get("schema_attributes")),
                sum(1 for l in lanes if any(line.startswith("    lane.expect_calls.append(") and
                                            not line.endswith("(-1)") and not line.endswith("(-2)")
                                            for line in l["lines"])),
                listed(undecided), listed(left)))
    return head + ("lane\tkind\tanswer\texpectations\tindependent\tstructure\tunknown\torigin\tjoin\tschema\tsource\n"
                   + "".join(rows))


#: lane w1473: the tests of the functions whose answer is a program (a schema row's "composed"), and of each whether its bits on a GPU column
#: follow from the composition tests' (tools/ops/program_compositions.py THE MARK). Data of the release's tools (tools/ops/verify_inherited.py);
#: nothing of it is in the verify's own tables, and a user's verify runs every test
INHERITED_TSV = SRC / "core" / "verify_inherited.tsv"


def inherited_tsv_text(by_name):
    """INHERITED_TSV. A test that follows from one this table does not hold refuses the table."""
    try:
        rows = PC.inheritance(SRC, schema_functions())
    except PC.Refused as why:
        raise TableError("the tests of composed functions: %s" % why)
    out = ["# GENERATED by tools/ops/gen_verify_table.py (lane w1473); do not edit. A test of a function whose answer is a program (\"composed\" in its "
           "schema row): \"inherited\" where its bits on a GPU column follow from the tests in `evidence`, run on that column, as far as "
           "tools/ops/program_compositions.py derives it; \"runs\" where they do not, with what is missing. The CPU columns run every one of them. "
           "A release's GPU column may leave an inherited test out (core_verify_column.sh --inherit): its record then says inherited and never that it ran.\n"
           "test\tstands\tfunctions\tclasses\tdepth\tevidence\n"]
    for name, follows, functions, classes, depth, said in rows:
        if name not in by_name:
            raise TableError("the test %s of a composed function is in no table" % name)
        # (one that runs on a GPU alone is evidence there as any other: tools/ops/verify_inherited.py `judged` asks for its match on that very column)
        lacks = [t for t in said if t not in by_name] if follows else []
        if lacks:
            raise TableError("the test %s follows from %s, which the table does not hold" % (name, ", ".join(lacks[:4])))
        out.append("\t".join((name, "inherited" if follows else "runs", ",".join(functions), ",".join(classes) or "-", str(depth),
                              ",".join(said) if follows else said.replace("\t", " ").replace("\n", " "))) + "\n")
    return "".join(out)


def _digest_name(lane, by_class):
    """Lane w876: "<class>.<method>", the name core/verify_run.mojo `_call_part` hashes the lane's digest under, when the
    lane digests exactly one method call on its own state and that call makes no state; None for every other form (a
    fitted state, a function's RESULT, a call on another state, a chain of digests: not decided here)."""
    src = lane.get("src") or {}
    digested = [c for c in src.get("calls") or [] if c.get("digest")]
    if lane.get("kind") != 0 or src.get("calls_first") or len(digested) != 1:
        return None
    c, e = digested[0], by_class.get(src.get("estimator") or "") or {}
    if not c.get("method") or c["method"] == "fit" or c.get("on", -1) != -1 or e.get("constructs"):
        return None
    m = _method_of(e, c["method"])
    if m is None or any(o.get("kind") == "state" for o in m.get("outputs") or []):
        return None
    return "%s.%s" % (e["name"], c["method"])


def check_same_as(lanes, by_class):
    """Every "same_as" names another lane of the table (genfix3 W-VC2; doors-device-audit: function lanes too), and one
    whose digest can be equal: a call's digest names its class and method, so two lanes that digest a method call of two
    classes differ on every run whatever their answers (lane w876: run r44's three twins of cd_selection_random.json,
    DIFFERS with no reference recorded). Such a pair is one lane that makes both and states that their answers agree."""
    by_name = {l["name"]: l for l in lanes}
    for lane in lanes:
        other = lane.get("same_as")
        if not other:
            continue
        if other not in by_name or other == lane["name"]:
            raise TableError("lane %s: same_as %r names no other lane of the table" % (lane["name"], other))
        mine, theirs = _digest_name(lane, by_class), _digest_name(by_name[other], by_class)
        if mine and theirs and mine != theirs:
            raise TableError("lane %s: same_as %r can never hold: its digest is a RESULT of %s and the other's of %s, and "
                             "a digest names its call" % (lane["name"], other, mine, theirs))


def table_text(conformance, function_conformance, manifest, references, internal=()):
    """The verify table's files, lanes, coverage rows and units. `internal`: the manifest entries of the estimators the
    schema marks internal (capi/tests/internal_estimators.json, audit w513a): the LANE side (an estimator lane's member
    join, its schema expectations, its unit by family) reads them with the manifest's, so a lane of an internal class
    (`_IterableCV`) keeps its class, its unit and its reference; the coverage rows stay the manifest's (public names)."""
    gen = member_schema()
    lane_manifest = dict(manifest)
    lane_manifest["estimators"] = list(manifest.get("estimators") or []) + list(internal)
    _FIXTURES.clear()
    _FIXTURES.update(conformance.get("fixtures", {}))
    fixture_codes = dict(gen.FIXTURES)
    fit_forms = dict(gen.FIT_FORMS)
    for name in fixture_codes:
        if name not in conformance.get("fixtures", {}):
            raise TableError("fixture %r of tools/ops/gen_member_schema.py FIXTURES is not in %s" % (
                name, CASES.relative_to(SRC)))
    est, est_why = estimator_lanes(conformance, fixture_codes, fit_forms, references)
    join_member_cases(est, conformance, lane_manifest)  # 2026-12-15: an estimator lane's expected answer, its member cases'
    fns, fn_fixture, fn_why = function_lanes(function_conformance, manifest, references)
    fns += verify_function_lanes(conformance, lane_manifest, references)  # lane verify-in-core
    lanes = est + fns
    schema_expectations(lanes, conformance, lane_manifest)  # 2026-12-15: what the schema implies for each test's own call
    names = [l["name"] for l in lanes]
    if len(set(names)) != len(names):
        raise TableError("two lanes share a name: %s" % sorted({n for n in names if names.count(n) > 1}))
    if any("\n" in n for n in names):
        raise TableError("a lane name holds a newline")
    by_class = {e["name"]: e for e in lane_manifest["estimators"]}
    check_same_as(lanes, by_class)
    derive_riders(lanes, by_class)  # lane w1352: the tests that repeat another's fit ride on it (THE DERIVED RIDERS)
    check_riders(lanes, by_class)  # lane w520-v1 (B3): every rider's owner, and one fit for both
    rows = coverage_rows(manifest, lanes, est_why, fn_fixture, fn_why, conformance)
    # lane verify-cover2: the lanes that execute each row (the same rows, the same order)
    cover = coverage_lanes(manifest, lanes)
    if len(cover) != len(rows):
        raise TableError("the coverage of %d rows has %d entries" % (len(rows), len(cover)))
    # sub-lane split-verify: each lane's table (its unit) and its number in it, and its estimator family
    units = verify_units(lane_manifest, lanes)
    files = {}
    files[COVERAGE_TSV] = coverage_tsv_text(rows, cover, lanes)
    files[EXPECTATIONS_TSV] = expectations_tsv_text(lanes)  # 2026-12-14: what each lane judges beside its digest
    files[INHERITED_TSV] = inherited_tsv_text({l["name"]: l for l in lanes})  # lane w1473
    # lane w55-fn-verify-tables: the unit tables are packed rows, read by the one generated decoder; lane w591: as
    # DATA files beside the packaged models (bytes), the index last (it lists each table's sha256)
    packing = LanePacking()
    table_sha = []
    beside = twins_of_tables(lanes, units)
    for t, u in enumerate(units):
        data = unit_table_data(u, [l for l in lanes if l["table"] == t], packing, conformance["schema_hash"],
                               beside.get(t, ()))
        files[VD.MODELS / VD.table_name(u)] = data
        table_sha.append((u, VD.body_sha(data)))
    files[LANE_DECODER] = packing.decoder_text()
    files[INDEX_DATA] = index_data(conformance, lanes, est, rows, units, cover, fixture_codes, packing.stamp, table_sha)
    return files, lanes, rows, units


def unit_word(unit):
    """A unit's name as a Mojo identifier part (capi_split.py allows lower-case letters only)."""
    if not re.fullmatch(r"[a-z]+", unit):
        raise TableError("unit name %r: lower-case letters only (tools/ops/capi_split.py)" % unit)
    return unit


def functions_named(source, paths):
    """The function paths of PATHS that a lane's parsed SOURCE names, each as one whole text (a session call's
    "function" value). A path inside a longer text (a note, a JSON text) is not one."""
    found, stack = set(), [source]
    while stack:
        x = stack.pop()
        if isinstance(x, str):
            if x in paths:
                found.add(x)
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
    return found


def verify_units(manifest, lanes):
    """The tables, in tools/ops/capi_units.json's unit order (the units that hold families or function tables, and the
    OPT-IN units; the other stack units hold none of these and get none), and each lane's "table" (index into them),
    "at" (its number in its table) and "family" (an estimator lane's: the MEMBER_FAMILY number of the schema estimator
    it makes, -1 none). A lane whose parsed source gives an opt-in unit's parameter its value (tools/ops/
    opt_in_units.py: operand_format='fp8'; or a load_parameters given a tensor as codes and scales, which unit lmunpack
    unpacks, lane w969) goes to that unit, whatever it makes or calls; an estimator lane all of whose
    named functions (`functions_named`: a session's calls) are of one unit marked "session_tests" in the map goes to
    that unit, so the marked unit's edit re-records no other session lane (the class the lane makes is in its table's
    reach: it runs again when that class's unit changes); any other to the unit of its estimator's family or of its
    function's entry table; else to FALLBACK_UNIT."""
    gen = member_schema()
    doc = json.loads(UNITS.read_text())
    try:
        opt_in = opt_in_units.entries(doc)
        wrong = opt_in_units.param_problems(doc, manifest.get("estimators") or [])
    except opt_in_units.OptInError as e:
        raise TableError("tools/ops/capi_units.json %s" % e)
    if wrong:
        raise TableError("tools/ops/capi_units.json %s" % "; ".join(wrong))
    units = [u for u in doc["units"] if u.get("families") or u.get("function_rows") or u.get("opt_in")]
    names = [unit_word(u["unit"]) for u in units]
    if len(names) > 10 ** VD.TABLE_DIGITS:
        raise TableError("%d verify tables: the index holds %d digits of a lane's table" % (len(names), VD.TABLE_DIGITS))
    by_family, by_table = {}, {}
    for t, u in enumerate(units):
        for f in u.get("families", []):
            by_family[int(f)] = t
        for rel in u.get("function_rows", []):
            if not (SRC / rel).is_file():
                raise TableError("tools/ops/capi_units.json unit %s: its function rows file %s is missing" % (
                    u["unit"], rel))
            found = ROUTE_TABLES_RE.search((SRC / rel).read_text())
            for table in (found.group(1).split(",") if found else []):
                if table.strip():
                    by_table[table.strip()] = t
    fallback = names.index(FALLBACK_UNIT) if FALLBACK_UNIT in names else 0
    family_name = {e["name"]: e.get("family") for e in manifest.get("estimators", []) if isinstance(e, dict)}
    # through `schema_functions`, which writes out a file's "shared" words and its template: read raw, a function whose
    # entry table is stated once for its file names no table, and its lanes would fall to FALLBACK_UNIT
    table_of = {}
    for name, f in schema_functions().items():
        entry = f.get("entry")
        if isinstance(entry, dict) and entry.get("table"):
            table_of[name] = entry["table"]
    marked = {t for t, u in enumerate(units) if u.get("session_tests")}
    for t in marked:
        if units[t]["session_tests"] is not True or not units[t].get("function_rows"):
            raise TableError("tools/ops/capi_units.json unit %s: session_tests is true, on a unit with function rows"
                             % names[t])
    counts = [0] * len(units)
    for lane in lanes:
        family = -1
        if lane["kind"] == 0:
            word = family_name.get(lane.get("estimator") or lane["name"])
            if word:
                try:
                    family = int(gen.family_of(word))
                except Exception:  # a family name of no core/member_families.mojo number: no unit by family
                    family = -1
            t = by_family.get(family, fallback)
            if marked:
                called = {by_table.get(table_of[path], fallback) for path in functions_named(lane.get("src"), table_of)}
                if len(called) == 1 and called <= marked:
                    t = called.pop()
        else:
            t = by_table.get(table_of.get(lane.get("function") or lane["name"], ""), fallback)
        asked = opt_in_units.units_asked(opt_in, lane.get("src"))
        if len(asked) > 1:  # one table holds a lane, and an opt-in unit is reached by no other unit's lanes
            raise TableError("lane %s asks for the code of %s: a test asks for one opt-in unit" % (
                lane["name"], " and ".join(asked)))
        if asked:
            t = names.index(asked[0])
        if family > 999:
            raise TableError("lane %s: family %d does not fit the index's three digits" % (lane["name"], family))
        lane["family"] = family
        lane["table"] = t
        lane["at"] = counts[t]
        counts[t] += 1
        if lane["at"] >= 10 ** VD.AT_DIGITS:
            raise TableError("table %s: more than %d lanes" % (names[t], 10 ** VD.AT_DIGITS))
    return names


def library_units():
    """Every unit of tools/ops/capi_units.json, in its order (lane w60-verify-units, 2026-12-13): the names a verify
    `units` selection may give. The stack units (nnrt, linalg, prep, nbr, nnseq, nnkern, nntrain) hold no family and
    no function table, so no verify table and no lane (but an opt-in one: `verify_units`): the core answers them with
    no lane, never "no unit named" (box job cpc1-0003: the C smoke and the Lean adapter pass the job's rebuilt library
    units, stack units included, and were refused). A name that is no unit of the library is still refused in words."""
    doc = json.loads(UNITS.read_text())
    return [unit_word(u["unit"]) for u in doc["units"]]


def index_data(conformance, lanes, est, rows, units, cover, fixture_codes, layout, table_sha):
    """THE INDEX (lane w591: python_capi/mojolearn_capi/models/verify_index.rows, read at run time by
    core/verify_data.mojo; was core/verify_table.mojo, compiled into the front): the lanes in lane order (names, each
    lane's table and number there, reference, estimator family, rider owner, quick word), the tables and the library's
    units, the coverage listing, the conformance fixtures and each table file's sha256 (TABLE_SHA [(unit, sha256)]).
    The same words as the old constants, one entry each (tools/ops/verify_data.py THE FORMAT)."""
    library = library_units()
    for u in units:
        if u not in library:
            raise TableError("verify table %s is of no unit of tools/ops/capi_units.json" % u)
    names = [l["name"] for l in lanes]
    places = "".join(VD.place_word(l["table"], l["at"]) for l in lanes)
    references = ""
    for l in lanes:
        ref = l["expected"] or ""
        if ref and not re.fullmatch(r"[0-9a-f]{64}", ref):
            raise TableError("lane %s: its reference %r is not 64 lowercase hex digits" % (l["name"], ref))
        references += ref if ref else "-" * REFERENCE_WIDTH
    families = "".join(("%03d" % l["family"]) if l["kind"] == 0 and l["family"] >= 0 else "---" for l in lanes)
    # lane w520-v1 (B3): each rider's owner by lane number (`check_riders` proved every owner is a lane of the table)
    number = {n: k for k, n in enumerate(names)}
    owners = "".join(("%05d" % number[l["fit_of"]]) if l.get("fit_of") else "-" * OWNER_WIDTH for l in lanes)
    # lane w526 (2026-12-21): the lanes `verify --quick` runs besides the first of each family (a verify lane's
    # "quick": true; MNIST-12, the models' one quick test), one character a lane
    quick = "".join("1" if l.get("quick") else "0" for l in lanes)
    entries = [
        ("schema", str(conformance["schema_hash"])),  # core/member_schema_hash.mojo SCHEMA_HASH must equal it
        ("layout", str(layout)),  # core/verify_lane_decode.mojo VERIFY_LANE_LAYOUT must equal it
        ("lanes", str(len(lanes))),
        ("estimators", str(len(est))),  # lanes 0 .. estimators - 1 are estimator lanes, the rest function lanes
        ("names", "\n".join(names)),
        ("tables", "\n".join(units)),  # the tables in table order
        ("library", "\n".join(library)),  # every unit of the map: a `units` selection may name any
        ("places", places),  # per lane VD.PLACE_WIDTH digits: its table and its number in that table
        ("references", references),  # per lane REFERENCE_WIDTH characters, all '-' when OWED
        ("families", families),  # per lane FAMILY_WIDTH digits, '---' none
        ("owners", owners),  # per lane OWNER_WIDTH digits: a rider's owner (core/verify_run.mojo THE RIDERS)
        # lane w1429: per lane OWNER_WIDTH digits, how many of a rider's leading calls its owner's run makes for it
        # (core/verify_run.mojo THE RIDERS OF A SHARED PREFIX); all '-' for every other lane
        ("shared_calls", "".join(("%05d" % l["shared_calls"]) if l.get("shared_calls") is not None else "-" * OWNER_WIDTH
                                 for l in lanes)),
        # audit w1111a: per lane OWNER_WIDTH digits, the lane its "same_as" names (the word the row holds too). Read by the
        # verify row keys only (tools/ops/verify_data.py A TEST COMPARED WITH ANOTHER); the core asks for no such entry
        ("twins", "".join(("%05d" % number[l["same_as"]]) if l.get("same_as") else "-" * OWNER_WIDTH for l in lanes)),
        ("quick", quick),
        # the coverage listing: one row per estimator and function of the manifest; FLAGS five digits a row (kind,
        # lane, fixture, digest, reference); WHY "-" when the row has a lane; BY (lane verify-cover2) the lanes that
        # EXECUTE the row, joined by ',', "-" none (tools/ops/verify_coverage_exempt.tsv says why)
        ("coverage_count", str(len(rows))),
        ("coverage_names", "\n".join(r[0] for r in rows)),
        ("coverage_flags", "".join("%d%d%d%d%d" % r[1:6] for r in rows)),
        ("coverage_why", "\n".join((r[6] or "-").replace("\n", " ") for r in rows)),
        ("coverage_by", "\n".join(",".join(str(k) for k in runs) or "-" for runs, _refusals in cover)),
        ("table_sha", "\n".join("%s %s" % (u, sha) for u, sha in table_sha)),
        ("fixture_count", str(len(fixture_codes))),
    ]
    entries += fixture_entries(conformance, fixture_codes)
    return VD.encode("index", "index", entries, conformance["schema_hash"])


# (lane w55-fn-verify-tables, 2026-12-13: `_helper_lines`, the value builders each table carried (`_f64`, `_shape`,
# `_integers_value`, `_texts_value`, `_dict_value`, `_tree_value` ...), and PAIR_HELPER_IMPORT, the tables' import of
# core/verify_types.mojo's pair helpers, are deleted with the statement tables: the builders are
# core/verify_decode.mojo's, once; the list helpers and the pair helpers are words of the statement form only
# (`LIST_HELPERS`, `LanePacking._helpers`).)


#: lane trees-multi2: the TREE node kinds of core/member_param_tree.mojo a "tree" case value uses
_TREE_INT, _TREE_FLOAT, _TREE_BOOL, _TREE_TEXT, _TREE_NONE, _TREE_LIST, _TREE_DICT, _TREE_ARRAY = 0, 1, 2, 3, 4, 20, 22, 23


def tree_value_nodes(v, where):
    """A JSON list of dicts (or a nested scalar) as TREE nodes pre-order: (exact words, numbers, texts). Lane
    trees-multi2: a multi-output classifier's class_weight [{label: weight, ...}, ...] (labels int or str). Lane w509b:
    ColumnTransformer's transformers [[name, 'passthrough', [column, ...]], ...], each list a TREE_LIST node. Lane w1415:
    {"@place": k} is array k of the call's own block (TREE_ARRAY: Session.function's `arrays`)."""
    exact, numbers, texts = [], [], []

    def node(kind, children=0, word=0, number=0.0, text=""):
        exact.extend([kind | (children << 8), int(word)])
        numbers.append(float(number))
        texts.append(text)

    def walk(x):
        if isinstance(x, bool):  # lane w783: ('taylor', nbar, sll, norm)
            node(_TREE_BOOL, number=1.0 if x else 0.0)
        elif x is None:
            node(_TREE_NONE)
        elif isinstance(x, int):
            node(_TREE_INT, word=x)
        elif isinstance(x, float):
            node(_TREE_FLOAT, number=x)
        elif isinstance(x, str):
            node(_TREE_TEXT, text=x)
        elif isinstance(x, list):
            node(_TREE_LIST, children=len(x))
            for item in x:
                walk(item)
        elif isinstance(x, dict) and set(x) == {"@place"}:
            node(_TREE_ARRAY, word=x["@place"])
        elif isinstance(x, dict):
            node(_TREE_DICT, children=len(x))
            for key, value in x.items():
                # JSON object keys are text: a key that spells an integer is the integer label
                walk(int(key) if isinstance(key, str) and key.lstrip("-").isdigit() else key)
                walk(value)
        else:
            raise TableError("%s: a tree case value holds %r" % (where, x))

    walk(v)
    return exact, numbers, texts


def fixture_entries(conformance, fixture_codes):
    """The conformance fixtures the lanes fit on, one "fixture" entry each in code order (codes 0 .. n - 1:
    tools/ops/gen_member_schema.py FIXTURES), read by core/verify_data.mojo `verify_fixture` (was
    core/verify_fixtures.mojo, compiled into the front). Lane w591."""
    codes = sorted(fixture_codes.items(), key=lambda kv: kv[1])
    if [c for _n, c in codes] != list(range(len(codes))):
        raise TableError("the fixture codes of tools/ops/gen_member_schema.py FIXTURES are not 0 .. %d" % (len(codes) - 1))
    out = []
    for name, _code in codes:
        f = conformance["fixtures"][name]
        for v in list(f["x"]) + list(f["y"]):
            if not math.isfinite(float(v)):
                raise TableError("fixture %s: an element %r is not finite" % (name, v))
        out.append(("fixture", VD.fixture_entry(name, f["rows"], f["cols"], f["classes"], f["x"], f["y"],
                                                f["y_codes"])))
    return out


#: the class names and function paths a table's lanes name in their statement form (`lane_lines`): the table's "reach"
#: entry, which tools/ops/capi_split.py `verify_keys` reads to find the units a unit's lanes reach (lane w591: was the
#: REACH LINES, comment lines of the compiled table read by capi_split.py TABLE_NAME_RE)
REACH_NAME_RE = re.compile(r'String\("([A-Za-z_][A-Za-z0-9_.]*)"\)')


_FUNCTION_RUNS = {}


def function_runs():
    """{function path: the schema estimators its entry makes by name} from core/schema/functions/*.json "runs" (lane
    w520-s5a; tools/ops/gen_function_schema.py checks the names), read once per process. A path is the file's module
    then the function's name, as the manifest's. Through `schema_functions`, so "runs" stated once for a file
    is read too."""
    if not _FUNCTION_RUNS:
        _FUNCTION_RUNS[""] = ()
        _FUNCTION_RUNS.update((path, tuple(f["runs"])) for path, f in schema_functions().items() if f.get("runs"))
    return _FUNCTION_RUNS


def twins_of_tables(lanes, units):
    """{table number: the lanes of OTHER tables that its lanes are compared with ("same_as")} (audit w1111a). The core runs
    such a lane for the comparison when it is outside the selection (core/core_verify.mojo `_same_as_pass`), so a
    table's reach names what it reaches too. One in an opt-in unit's table is refused: no class or function leads to that
    unit's code (tools/ops/opt_in_units.py), so no key of the table that names it could hold the code it runs."""
    by_name = {l["name"]: l for l in lanes}
    opt_in = {u["unit"] for u in json.loads(UNITS.read_text())["units"] if u.get("opt_in")}
    out = {}
    for lane in lanes:
        other = by_name.get(lane.get("same_as") or "")
        if other is None or other["table"] == lane["table"]:
            continue
        if units[other["table"]] in opt_in:
            raise TableError("lane %s of unit %s: same_as names %s, a lane of the opt-in unit %s: state the comparison in "
                             "that unit's lane, naming this one" % (lane["name"], units[lane["table"]], other["name"],
                                                                    units[other["table"]]))
        out.setdefault(lane["table"], {})[other["name"]] = other
    return {t: list(named.values()) for t, named in out.items()}


def unit_table_data(unit, lanes, packing, schema=0, beside=()):
    """A unit's table (lane w591: python_capi/mojolearn_capi/models/verify_table_<unit>.rows, read at run time by
    core/verify_data.mojo; was core/verify_table_<unit>.mojo, compiled into the unit): the lanes of one unit as PACKED
    ROWS, numbered 0 .. n - 1 in the order of the whole table, each with its group's pool, and the names its lanes
    reach, those of the lanes they are compared with included (BESIDE: `twins_of_tables`). A lane's reference is the
    index's: the table holds none, so recording references never changes a table."""
    word = unit_word(unit)
    run = list(lanes) + list(beside)
    reach = {name for k, lane in enumerate(run)
             for name in REACH_NAME_RE.findall("\n".join(lane_lines(k, dict(lane, expected=""))))}
    # lane w520-s5a: a function lane also reaches the classes its function's entry makes by name ("runs":
    # preprocessing.scale runs StandardScaler), which no statement of the lane names
    runs = function_runs()
    reach |= {c for lane in run for c in runs.get(lane.get("function") or "", ())}
    groups = packing.groups(lanes, word)
    entries = [("unit", word), ("layout", str(packing.stamp)), ("lanes", str(len(lanes))),
               ("reach", "\n".join(sorted(reach)))]
    entries += [("pool", pool_text) for pool_text, _rows in groups]
    for g, (_pool_text, group_rows) in enumerate(groups):
        entries += [("row", "%d\n%s" % (g, row)) for row in group_rows]
    if sum(len(r) for _p, r in groups) != len(lanes):
        raise TableError("table %s: %d rows for %d lanes" % (word, sum(len(r) for _p, r in groups), len(lanes)))
    return VD.encode("table", word, entries, schema)


# ---- recording


LINE_COLUMN = re.compile(r"capi_smoke: verify column device (\S+) vendor (\S+) mode (\S+) schema (\S+)")
#: (2026-12-14: and the lane's answer, capi/tests/smoke_verify.h's " answer <WORD>" last, after the reference and its
#: time; "" in a report of a library before it)
LINE_LANE = re.compile(r"capi_smoke: verify lane (\S+) kind (\d+) outcome (\w+) digest (\S+) expected (\S+)"
                       r"(?: ms \S+)?(?: answer (\w+))?")


#: lane verify-in-core: the core verify's evidence document (core/verify_documents.mojo EVIDENCE_FORMAT), written by
#: `verify --json-out` of any adapter (tools/ops/core_verify_column.sh): a REPORT --record takes as well as the smoke's
EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"


def report_column(report_path):
    """(device, vendor, mode, schema, [(name, kind, outcome, digest, expected, answer)]) of a verify report: the C
    smoke's lines, or the core verify's evidence document (lane verify-in-core: its provenance's device_code, vendor,
    mode_code, schema_hash; its cells, kind 1 a function), all as the smoke's words (strings; the answer lower case,
    "" when the report has none)."""
    text = Path(report_path).read_text(errors="replace")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
        except ValueError as e:
            raise TableError("%s is not a JSON evidence document: %s" % (report_path, e))
        if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
            raise TableError("%s is not the core verify's evidence document (format %s)" % (report_path,
                                                                                          EVIDENCE_FORMAT))
        prov = doc.get("provenance") or {}
        if (doc.get("selection") or {}).get("tamper"):
            raise TableError("%s is a TAMPERED run: never a record" % report_path)
        lanes = []
        for cell in doc.get("cells") or []:
            lanes.append((str(cell.get("lane", "")), str(cell.get("kind", 0)), str(cell.get("outcome", "")).lower(),
                          str(cell.get("digest") or "-"), str(cell.get("expected") or "-"),
                          str(cell.get("answer") or "").lower()))
        return (str(prov.get("device_code", "")), str(prov.get("vendor", "")), str(prov.get("mode_code", "")),
                str(prov.get("schema_hash", "")), lanes)
    column = LINE_COLUMN.search(text)
    if column is None:
        raise TableError("%s has no 'capi_smoke: verify column ...' line (the smoke part `verify`'s output) and is "
                         "no evidence document" % report_path)
    device, vendor, mode, schema = column.groups()
    return device, vendor, mode, schema, [m[:5] + (m[5].lower(),) for m in LINE_LANE.findall(text)]


def read_explained(path):
    """The lane names of an --explained FILE (module note, RECORDING RULES): the first word of each line, blank lines
    and '#' comments skipped."""
    names = set()
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(line.split()[0])
    return names


def report_machine_refusal(report_path):
    """"" unless the evidence document REPORT_PATH says (its `machine`, written by tools/ops/core_verify_merge.py)
    that it ran on a machine other than the reference CPU column's (release_targets.CPU_COLUMNS[REFERENCE_COLUMN]:
    Linux x86_64); then why it is never recorded, in words (audit w525a). A report that says no machine (the smoke's
    lines, one `verify --json-out` process) is judged by the rest of the rules, as before."""
    try:
        doc = json.loads(Path(report_path).read_text(errors="replace").lstrip() or "null")
    except ValueError:
        return ""
    machine = doc.get("machine") if isinstance(doc, dict) and isinstance(doc.get("machine"), dict) else None
    if machine is None:
        return ""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import release_targets as RT   # tools/ops (THE ONE LIST: which CPU column records the references)
    row = RT.CPU_COLUMNS[RT.REFERENCE_COLUMN]
    want = ({"linux": "Linux", "macos": "Darwin"}.get(row["platform"], row["platform"]), row["arch"])
    have = (machine.get("system"), machine.get("arch"))
    if have == want:
        return ""
    return ("%s ran on %s %s: references are recorded only from the %s CPU column on %s (%s %s), never from another "
            "machine; a CPU whose digest differs from the x86 reference is a bug to fix in code (AGENTS.md \"Two CPU "
            "architectures at the release\"). The GPU-only lanes are recorded with --record-gpu-only from two GPU "
            "vendors that agree" % (report_path, have[0], have[1], RT.REFERENCE_COLUMN,
                                    RT.column_machine(RT.REFERENCE_COLUMN), want[0], want[1]))


def record(report_path, references, schema_hash, new_version, explained=None):
    """The references recorded from a report (module note, RECORDING RULES): the updated mapping, or TableError.
    `explained`: with `new_version`, the set of differing lanes whose change is explained (--explained FILE)."""
    device, vendor, mode, schema, lanes = report_column(report_path)
    if mode != "1":
        raise TableError("%s is of a library of mode %s: references are recorded from an identical library (mode 1)" %
                         (report_path, mode))
    if device != "1":
        raise TableError("%s is of device %s: references are recorded from the CPU column first (device 1); a GPU "
                         "column is checked against them" % (report_path, device))
    if int(schema) != int(schema_hash):
        raise TableError("%s is of schema %s, the conformance cases of %s: rebuild and rerun the smoke" % (
            report_path, schema, schema_hash))
    if not lanes:
        raise TableError("%s has no 'capi_smoke: verify lane ...' line" % report_path)
    # 2026-12-14: a lane whose ANSWER is wrong fails whatever its digest; a column with one is never recorded (its
    # digest would be the reference of a wrong answer): fix the code, or the case whose expectation is wrong
    # (audit w525a) THE REFERENCES ARE THE x86-64 LINUX CPU COLUMN'S (AGENTS.md "Two CPU architectures at the release":
    # the Arm run records no references): a document that says it ran on another machine (the column tool's merged
    # document says where, tools/ops/core_verify_merge.py "machine") is refused, naming the machine
    elsewhere = report_machine_refusal(report_path)
    if elsewhere:
        raise TableError(elsewhere)
    wrong = [lane[0] for lane in lanes if lane[5] == "wrong"]
    if wrong:
        raise TableError("%d lanes answer WRONG against the expectations their cases state (%s%s): a column with a "
                         "wrong answer is never recorded" % (len(wrong), ", ".join(wrong[:8]),
                                                              " ..." if len(wrong) > 8 else ""))
    differs = [lane[0] for lane in lanes if lane[2] == "differs"]
    if differs and not new_version:
        raise TableError("%d lanes DIFFER from their references (%s%s): a failing column is never recorded to make "
                         "it pass; fix the code, or pass --new-version when this version changes the bits on purpose "
                         "(every column together)" % (len(differs), ", ".join(differs[:8]),
                                                      " ..." if len(differs) > 8 else ""))
    if differs and new_version:
        # audit fix-verify (2026-12-10): --new-version records a DIFFERING lane only when the operator's --explained
        # file names it (its change traced to a commit); any other differing lane is a suspected regression
        if explained is None:
            raise TableError("%d lanes DIFFER (%s%s): --new-version records a differing lane only with --explained "
                             "FILE naming every differing lane whose change is explained" % (
                                 len(differs), ", ".join(differs[:8]), " ..." if len(differs) > 8 else ""))
        unexplained = [name for name in differs if name not in explained]
        if unexplained:
            raise TableError("%d differing lanes are not in the --explained file (%s%s): an unexplained difference is "
                             "a suspected regression, never a reference; trace it, fix the code or add the lane with "
                             "its cause" % (len(unexplained), ", ".join(unexplained[:8]),
                                            " ..." if len(unexplained) > 8 else ""))
    updated = dict(references)
    recorded, seen, left = set(), set(), []
    for name, kind, outcome, digest, expected, _answer in lanes:
        key = ("function:" if kind == "1" else "estimator:") + name
        seen.add(key)
        if outcome in ("owed", "matched") or (outcome == "differs" and new_version):
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise TableError("lane %s reports digest %r (not 64 lowercase hex digits)" % (name, digest))
            updated[key] = digest
            recorded.add(key)
        else:
            left.append("%s (%s)" % (name, outcome))
    # lane verify-parts: the keys recorded and every key the report holds (the units it covers: their files only)
    return updated, recorded, left, seen


def record_gpu_only(report_paths, references, schema_hash, gpu_only_keys):
    """The references of the gpu_only lanes from the GPU columns of at least two vendors (module note, GPU-ONLY LANES):
    (the updated mapping, the keys recorded, the vendors), or TableError."""
    columns = []
    for report_path in report_paths:
        device, vendor, mode, schema, lanes = report_column(report_path)
        if mode != "1":
            raise TableError("%s is of a library of mode %s: references are recorded from an identical library "
                             "(mode 1)" % (report_path, mode))
        if device == "1":
            raise TableError("%s is the CPU column: its lanes are recorded with --record; --record-gpu-only takes "
                             "GPU columns" % report_path)
        if int(schema) != int(schema_hash):
            raise TableError("%s is of schema %s, the conformance cases of %s: rebuild and rerun" % (
                report_path, schema, schema_hash))
        cells = {}
        for name, kind, outcome, digest, _expected, answer in lanes:
            key = ("function:" if kind == "1" else "estimator:") + name
            outcome = outcome.lower()
            if key in gpu_only_keys:
                if outcome not in ("owed", "matched") or answer == "wrong":
                    raise TableError("%s: gpu_only lane %s is %s (answer %s): nothing is recorded from a column with "
                                     "a failing gpu_only lane" % (report_path, name, outcome.upper(), answer))
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise TableError("%s: lane %s reports digest %r (not 64 lowercase hex digits)" % (
                        report_path, name, digest))
                cells[key] = digest
            elif outcome not in ("matched", "not_on_column", "not-on-column", "not on this column"):
                raise TableError("%s: lane %s is %s: nothing is recorded from a column that does not otherwise match "
                                 "its references" % (report_path, name, outcome.upper()))
            elif answer == "wrong":
                # (lane w492: the module note refuses a lane answered WRONG on any column; a MATCHED digest with a
                # wrong answer was let through here, so a column with a wrong answer could record the gpu_only lanes)
                raise TableError("%s: lane %s answers WRONG against the expectation its case states: nothing is "
                                 "recorded from a column with a wrong answer" % (report_path, name))
        columns.append((str(report_path), vendor, cells))
    vendors = sorted({v for _p, v, _c in columns})
    if len(vendors) < 2:
        raise TableError("--record-gpu-only needs the GPU columns of at least two vendors (given: %s)" % (
            ", ".join(vendors) or "none"))
    updated, recorded = dict(references), set()
    for key in sorted(gpu_only_keys):
        seen = {c[key] for _p, _v, c in columns if key in c}
        missing = [p for p, _v, c in columns if key not in c]
        if missing:
            raise TableError("gpu_only lane %s is not in %s: every given column must have run it" % (
                key, ", ".join(missing)))
        if len(seen) != 1:
            raise TableError("gpu_only lane %s has %d digests across the given columns (%s): a cross-vendor "
                             "disagreement is a bug to fix in code, never a reference" % (
                                 key, len(seen), "; ".join("%s %s" % (v, c[key][:12]) for _p, v, c in columns)))
        digest = seen.pop()
        if key in references and references[key] and references[key] != digest:
            raise TableError("gpu_only lane %s already has the reference %s and the columns report %s: a changed "
                             "version's bits are recorded with --new-version from the CPU column, or this lane's "
                             "entry is removed first with its reason" % (key, references[key][:12], digest[:12]))
        updated[key] = digest
        recorded.add(key)
    return updated, recorded, vendors


def load_references():
    """THE REFERENCES (lane verify-parts, 2026-12-09): ONE FILE PER UNIT, core/verify_references/<unit>.json (the
    unit's lanes' digests and how they were last recorded), so a record of one unit rewrites that unit's file only and
    a changed family never makes another unit's references stale. core/verify_references.json is their MERGED VIEW,
    derived here (its "lanes" and "recorded" are what the release tools read; never edited by hand, never a source).
    Returns (key -> digest over every unit, unit -> its file's document, legacy, the merged view's document): `legacy`
    True when only the merged file exists (the tree before the split: it is then the source once, and the plain run
    writes the unit files from it; --check refuses it)."""
    merged = json.loads(REFERENCES.read_text()) if REFERENCES.exists() else {}
    refs, docs = {}, {}
    if REFERENCES_DIR.is_dir():
        for path in sorted(REFERENCES_DIR.glob("*.json")):
            doc = json.loads(path.read_text())
            for key, digest in (doc.get("lanes") or {}).items():
                if key in refs and refs[key] != digest:
                    raise TableError("reference %s is in two unit files with two digests (the second: %s)" % (
                        key, path.relative_to(SRC)))
                refs[key] = digest
            docs[path.stem] = doc
        return refs, docs, False, merged
    return dict(merged.get("lanes") or {}), {}, bool(merged), merged


def reference_files(lanes, units, references, docs, merged, stamp, latest, only=None):
    """path -> text of every reference file: one per unit of the tables (the references of its lanes, its own
    `recorded` stamp; `stamp` (unit -> a new stamp) replaces it for the units a record wrote), and the merged view.
    A lane moved to another unit (tools/ops/capi_units.json changed) moves its reference with it; a reference of no
    lane (its lane gone or renamed) stays in the file that holds it (a unit gone: the fallback unit's), never
    dropped by a plain run."""
    unit_of = {l["key"]: units[l["table"]] for l in lanes}
    fallback = FALLBACK_UNIT if FALLBACK_UNIT in units else units[0]
    held_by = {}
    for u, doc in docs.items():
        for key in doc.get("lanes") or {}:
            held_by.setdefault(key, u)
    placed = {u: {} for u in units}
    for key, digest in references.items():
        u = unit_of.get(key) or held_by.get(key)
        placed[u if u in placed else fallback][key] = digest
    if only is not None:
        # audit verify-parts (2026-12-09): a RECORD rewrites the files of the units in `only` and no other; every other
        # unit keeps its file's lanes exactly, and the merged view is built from the files as they will stand (was: from
        # the record's whole placement, so a moved lane or a stale key could make the view disagree with the files)
        for u in units:
            if u not in only:
                placed[u] = dict((docs.get(u) or {}).get("lanes") or {})
    files = {}
    for u in units:
        old = docs.get(u) or {}
        doc = {"unit": u,
               "note": ("THE CORE VERIFY'S REFERENCES OF UNIT %s (one file per unit, lane verify-parts): one digest per "
                        "lane of the unit's table, recorded by tools/ops/gen_verify_table.py --record from the CPU "
                        "column's identical report; never edited by hand" % u),
               "recorded": stamp.get(u) or old.get("recorded") or {},
               "lanes": dict(sorted(placed[u].items()))}
        files[REFERENCES_DIR / (u + ".json")] = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    every = {}
    for u in units:
        every.update(placed[u])
    latest = latest or merged.get("recorded") or {}
    view = {"note": ("THE CORE VERIFY'S REFERENCES, MERGED VIEW: derived by tools/ops/gen_verify_table.py from "
                     "core/verify_references/<unit>.json (one file per unit, lane verify-parts); never edited by "
                     "hand, never a source. `recorded`: the last record run's stamp"),
            "recorded": latest,
            "units": {u: (stamp.get(u) or (docs.get(u) or {}).get("recorded") or {}) for u in units},
            "lanes": dict(sorted(every.items()))}
    files[REFERENCES] = json.dumps(view, indent=2, ensure_ascii=False) + "\n"
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--record", metavar="REPORT", nargs="+", default=[],
                    help="one or more reports (lane verify-parts: a column run in parts writes one per unit; each "
                         "rewrites the reference files of the units its lanes are in, and only those)")
    ap.add_argument("--new-version", action="store_true")
    ap.add_argument("--explained", metavar="FILE", default="",
                    help="with --new-version: the differing lanes whose change is explained, one name a line; a "
                         "differing lane it does not name refuses the record")
    ap.add_argument("--record-gpu-only", nargs="+", default=[], metavar="REPORT",
                    help="the identical GPU columns' reports of at least two vendors: records the gpu_only lanes' "
                         "references, and only those, when every column reports the same digest")
    ap.add_argument("--repeats", metavar="FILE", default="",
                    help="write the fits that several tests make, how many of these tests ride on another's and why the "
                         "others do not, to FILE (`fit_repeats`), print the totals, and write no table")
    ap.add_argument("--commit", default="", help="the commit the report's library was built from (default: HEAD)")
    ap.add_argument("--seal", action="store_true",
                    help="THE RELEASE'S SEAL (tools/release_tool/freeze.py, at the freeze only): write the index's sha256 into "
                         "core/verify_seal.mojo; without it the file keeps a seal equal to the index's sha256 and is "
                         "otherwise unsealed")
    args = ap.parse_args()
    try:
        conformance, function_conformance = load_conformance()
        manifest = json.loads(MANIFEST.read_text())
        internal = json.loads(INTERNAL.read_text())
    except (OSError, ValueError) as e:
        print("gen_verify_table: %s (run python3 tools/ops/gen_member_schema.py and tools/ops/gen_function_schema.py "
              "first)" % e)
        return 1
    hashes = {conformance.get("schema_hash"), function_conformance.get("schema_hash"), manifest.get("schema_hash"),
              internal.get("schema_hash")}
    if len(hashes) != 1:
        print("gen_verify_table: capi/tests/conformance.d (its schema_hash and function_schema_hash) and "
              "capi/mojolearn_api.json (with capi/tests/internal_estimators.json) are of different schemas (%s): "
              "run the two schema generators" % sorted(
                  str(h) for h in hashes))
        return 1
    # lane w939: a test the product would refuse, or whose stated number nobody derived, stops here and not on a rented
    # machine (every test file on its own core; tools/ops/check_verify_test_words.py THE CHECKS)
    leads = []
    refused = TW.tree_problems(dict(manifest, estimators=list(manifest.get("estimators") or [])
                                    + list(internal.get("estimators") or ())), schema_functions(), leads)
    for line in TW.lead_lines(leads):  # (for a human reading; stops nothing)
        print(line)
    if refused:
        for name, check, why in refused:
            print("gen_verify_table: verify test %s: [%s] %s" % (name, check, why))
        print("gen_verify_table: %d refused by the verify tests' own words (tools/ops/check_verify_test_words.py --list FILE "
              "writes them); no table was written" % len(refused))
        return 1
    stamp, latest = {}, {}
    try:
        references, ref_docs, legacy, merged = load_references()
        if args.record and args.check:
            print("gen_verify_table: --record and --check are separate runs")
            return 2
        if args.record and legacy:
            print("gen_verify_table: the references are still the one file core/verify_references.json: run python3 "
                  "tools/ops/gen_verify_table.py once (it writes core/verify_references/<unit>.json), then record")
            return 1
        reported, recorded_keys, left = set(), set(), []
        explained = read_explained(args.explained) if args.explained else None
        for report in args.record:
            references, keys, not_recorded, seen = record(report, references, conformance["schema_hash"],
                                                          args.new_version, explained)
            recorded_keys |= keys
            reported |= seen
            left += not_recorded
        gpu_vendors = []
        if args.record_gpu_only:
            if args.record or args.check or args.new_version:
                print("gen_verify_table: --record-gpu-only is a run of its own (no --record, --check, --new-version)")
                return 2
            _f, table_lanes, _r, _u = table_text(conformance, function_conformance, manifest, references,
                                                  internal.get("estimators") or ())
            gpu_only_keys = {l["key"] for l in table_lanes if l.get("gpu_only")}
            references, recorded_keys, gpu_vendors = record_gpu_only(args.record_gpu_only, references,
                                                                    conformance["schema_hash"], gpu_only_keys)
            reported = set(recorded_keys)
            args.record = list(args.record_gpu_only)   # the stamps and the files written, as a record's
        files, lanes, rows, units = table_text(conformance, function_conformance, manifest, references,
                                                  internal.get("estimators") or ())
        if args.repeats:
            text, line = fit_repeats(lanes, {e["name"]: e for e in list(manifest["estimators"])
                                             + list(internal.get("estimators") or ())}, units)
            Path(args.repeats).write_text(text)
            print("gen_verify_table: %s; %s" % (line, args.repeats))
            return 0
        if args.record:
            # ONE STAMP PER RECORD RUN (Andrew, 2026-12-07: the file says what its references were last recorded from),
            # written to the units this run's reports cover, and only those (lane verify-parts)
            unit_of = {l["key"]: units[l["table"]] for l in lanes}
            # audit verify-parts: a report lane of no table of this tree is refused (its reference would land in a
            # file this record does not write)
            strays = sorted(k for k in reported if k not in unit_of)
            if strays:
                raise TableError("the report(s) hold %d lane(s) of no verify table of this tree (%s): record from a "
                                 "report of this tree's library" % (len(strays), ", ".join(strays[:8])))
            touched = sorted({unit_of[k] for k in reported if k in unit_of})
            base = {
                "date": datetime.date.today().isoformat(), "reports": [Path(r).name for r in args.record],
                "commit": args.commit or subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                                        capture_output=True, text=True).stdout.strip(),
                "library_version": manifest.get("package_version"),
                "column": ("gpu identical (%s), the gpu_only lanes" % ", ".join(gpu_vendors)) if gpu_vendors
                          else "cpu identical",
                "schema_hash": conformance["schema_hash"], "new_version": bool(args.new_version),
                "explained": Path(args.explained).name if args.explained else ""}
            for u in touched:
                stamp[u] = dict(base, unit=u, lanes=sum(1 for k in recorded_keys if unit_of.get(k) == u))
            latest = dict(base, units=touched, lanes=len(recorded_keys))
            print("gen_verify_table: recorded %d references of %d unit(s): %s" % (
                len(recorded_keys), len(touched), ", ".join(touched)))
            for item in left:
                print("gen_verify_table: not recorded (stays OWED): %s" % item)
        ref_files = reference_files(lanes, units, references, ref_docs, merged, stamp, latest,
                                    only=set(stamp) if args.record else None)
        if args.record:
            # a record rewrites the files of the units it covers and the merged view; every other unit's file is left
            # exactly as it is (a placement the plain run would make is the plain run's)
            keep = {REFERENCES_DIR / (u + ".json") for u in stamp} | {REFERENCES}
            ref_files = {p: t for p, t in ref_files.items() if p in keep}
    except TableError as e:
        print("gen_verify_table: %s" % e)
        return 1
    except Exception as e:
        # a value or a statement the packed form does not hold (tools/ops/packed_rows.py PackedError, loaded by path:
        # named here by its class name), reported as this generator's refusal; anything else is a defect, raised
        if type(e).__name__ != "PackedError":
            raise
        print("gen_verify_table: the packed tables: %s" % e)
        return 1
    est = sum(1 for l in lanes if l["kind"] == 0)
    owed = sum(1 for l in lanes if not l["expected"])
    tables = sorted({l["table"] for l in lanes})
    # lane verify-cover2: and how many rows some lane executes (COVERAGE_TSV's "covered" > 0)
    executed = sum(1 for line in files[COVERAGE_TSV].splitlines()
                   if not line.startswith(("#", "name\t")) and line.split("\t")[3] != "0")
    answered = sum(1 for l in lanes if lane_expectations(l)[0])  # 2026-12-14: lanes that judge an answer
    answered_est = sum(1 for l in lanes if l["kind"] == 0 and lane_expectations(l)[0])
    joined = sum(1 for l in lanes if l.get("joined"))  # 2026-12-15: estimator lanes joined to their member cases
    by_schema = sum(1 for l in lanes if l.get("schema_entries"))  # 2026-12-15: the schema's for each test's own call
    summary = ("%d lanes (%d estimators, %d functions), %d OWED, in %d unit tables; coverage %d rows: %d with a lane "
               "of their own name, %d executed by a lane; %d lanes judge an answer (%d function, %d estimator: %d of "
               "them by a joined member case; %d with the schema's structure or properties for their call), %d digest "
               "only (%s)" % (
                   len(lanes), est, len(lanes) - est, owed, len(tables), len(rows), sum(r[2] for r in rows),
                   executed, answered, answered - answered_est, answered_est, joined, by_schema,
                   len(lanes) - answered, EXPECTATIONS_TSV.relative_to(SRC)))
    # sub-lane split-verify: every generated file, and no stale unit table (a unit the map no longer has); lane
    # verify-parts: every unit's reference file and the merged view, and no reference file of a unit the map no
    # longer has (its references are placed in the units' files first)
    files.update(ref_files)
    # audit w591a: THE SEAL (`seal_text`): the release's anchor of the data files, compiled into the front
    files[SEAL_MODULE] = seal_text(VD.body_sha(files[INDEX_DATA]), args.seal)
    # lane w591: the data tables of a unit the map no longer has, and the .mojo forms they replaced (RETIRED_MOJO)
    stale = [p for p in sorted(VD.MODELS.glob(VD.TABLE_NAME % "*")) if p not in files]
    stale += [p for p in sorted((SRC / "core").glob(RETIRED_TABLE_GLOB))] + [p for p in RETIRED_MOJO if p.exists()]
    if not args.record:
        stale += [p for p in sorted(REFERENCES_DIR.glob("*.json")) if p not in files]

    def on_disk(p, want):
        if not p.exists():
            return None
        return p.read_bytes() if isinstance(want, bytes) else p.read_text()
    differs = [p for p, text in files.items() if on_disk(p, text) != text]
    if args.check:
        if legacy:
            print("VERIFY REFERENCES core/verify_references.json is the one-file form: run python3 "
                  "tools/ops/gen_verify_table.py once to write core/verify_references/<unit>.json")
            return 1
        if differs or stale:
            for p in differs:
                print("VERIFY TABLE %s differs from its inputs: run python3 tools/ops/gen_verify_table.py" %
                      p.relative_to(REPO))
            for p in stale:
                print("VERIFY TABLE %s is of no unit of tools/ops/capi_units.json, or a retired compiled form: run "
                      "python3 tools/ops/gen_verify_table.py" % p.relative_to(REPO))
            return 1
        print("gen_verify_table: %s; up to date" % summary)
        return 0
    for p in differs:
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(files[p], bytes):
            p.write_bytes(files[p])
        else:
            p.write_text(files[p])
        print("gen_verify_table: wrote %s" % p.relative_to(REPO))
    for p in stale:
        p.unlink()
        print("gen_verify_table: removed %s (no unit of tools/ops/capi_units.json, or a retired compiled form)"
              % p.relative_to(REPO))
    print("gen_verify_table: %s" % summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
