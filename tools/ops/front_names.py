#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE FUNCTION DIRECTORY IS KEYED, FOR EACH VERIFY GROUP, BY THE NAMES ITS TESTS CAN ASK FOR (lane w1435, 2027-01-01;
AGENTS.md "Where a body lives": "Verification keys follow what a group actually reads ... A key is never weakened to
raise reuse"; the reviewer's first objective: "Narrow conservative dependencies safely").

WHY. The front runs and judges every verify test, so its whole staged closure is in every group's key
(tools/ops/capi_split.py `verify_keys` "common"). Two generated modules of that closure hold one entry for EVERY function
of the library: core/function_schema_table.mojo (the count, each function's index and public path) and the split form
of core/function_schema_rows.mojo (each function's owner and its number among that owner's rows). A function added to
any family moved both, so the front's key, so every verify test on every device (lane w1427's cause.md, component F).
The unit whose library owns the function is the only one whose code or rows changed.

WHAT A GROUP'S KEY HOLDS OF THE TWO MODULES (`names_digests`): their code with the entries cut out (`read_directory`:
the readers, the decoders, the owners' dispatch, the imports), and the entries of THE NAMES THE GROUP'S TESTS CAN ASK
FOR: index, index word, path, owner, row number. Nothing else of them. Every other file of the front's closure stays in
every key whole, as before: the C root, the verify runner, the host door, the stores, the route doors.

WHY NO ANSWER CAN MOVE BEHIND IT (the whole argument, with what each step rests on: ~/mojolearn-evidence/w1435/sound.md).
  1. THE READERS ARE BY NAME. core/function_route.mojo is the one importer of the table, the table the one importer of
     the rows' index; the table's count and a name at a given index are read on the listed lines of the route and by
     the C root's two exported functions mojolearn_function_count and mojolearn_function_name, which no code of the
     library calls (`proved`, checked on the staged tree each time: ROUTE_LINES, ROOT_LINES). Every other reading starts
     at `function_find(name)`, an exact compare over unique paths, and goes on by the index that find gave.
  2. THE COUNT IS NOT READ BY A FIND. The refusal of an unknown name no longer says how many functions there are
     (core/function_route.mojo, this lane); the ranges that do are of an index no find gives.
  3. A NAME A GROUP ASKS IS IN ITS KEY, whether the table holds it or not: `group_names` takes every word of the
     group's tests' data that IS a path of the table now. A name asked and not there is refused; when a function of
     that name is added the word becomes a path, its entry enters the group's key, the key moves.
  4. WHERE A NAME CAN COME FROM. (a) the data of the group's tests (their rows' texts and their own names, those of the
     tests they are answered with: tools/ops/verify_data.py `test_parts`); (b) the code: every word of every module of
     any library (`_file_words`; a module one of the two schema generators wrote is rows made from (c), and gives the
     literal names its code asks a finder for); (c) the schema files: those of the estimators whole, and, for each name
     already held, the function schema file that states it, whole, and so on (`close`); (d) the packaged files and
     fixtures every test may read. Each is read for every run of letters, digits, `_` and `.`, and every dotted part
     of it. (e) a name PUT TOGETHER at run time is in none of these: every call of a finder whose argument is not a
     literal must be a row of tools/ops/front_names_facts.tsv saying that the name it is handed is a whole word of
     (a) to (d) ("whole"), or which names it can make ("names:"), or that it can make any ("every": then no group is
     narrowed). A call with no row is a doubt: every group keeps the whole modules, and
     tools/tests/test_front_names.py fails on the checkout until the row is written by someone who read the call.
  5. THE INDEX IS IN THE ENTRY. An index is handed to callers and kept in handles; whether a test can see its value is
     not proved, so a function whose index moved moves the key of every group that can ask for it. The table is in
     schema-file order, so a function added in the middle still moves the keys of the groups that name a later one
     (tasks.txt T1: the append-only order that ends this).
ANY DOUBT IS THE WHOLE FILE: a module that is not the generator's form, a reader this proof does not list, a finder
call without a fact, a fact that says "every", data that do not read. `project` then answers {} and says why; the
caller keys as before. A flag that keys every file raw (tools/ops/core_reach.py `raw_flags`) is not narrowed either.

AND THE LIBRARIES THAT COMPILE THE DIRECTORY BESIDE THE FRONT (the evidence unit: core/multi_gpu_evidence.mojo compiles
the verify runner). Their bytes move with every function added, and a column compares an opened library by its bytes.
`verify_keys` gives each group the key of such a library AS THAT GROUP READS IT ("held": the library's closure with the
two modules by the group's names), and tools/release_changed.py takes a moved library for the same when that key is
(`_held`). The argument is the one above: the library's copy of the directory is read the same way.

    python3 tools/ops/front_names.py [--target host] [--mode identical]    what the keys read, per group (stages once)
    python3 -m pytest -q tools/tests/test_front_names.py

PARALLEL PLAN: the staged files are independent units, read for their words across a pool of processes sized by the
caller's workers (the scan is Python); the per-group part is set arithmetic. The orchestrator's (AGENTS.md "Lanes")."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mojo_code  # noqa: E402  (a Mojo file's code)

#: first in every digest of this form, so a module read by names never gives the digest of one read whole. RAISED WITH
#: ANY CHANGE of what an entry or a skeleton holds, of where a name may come from (module note 4) or of what the readers'
#: proof admits: a key of one reading is then never equal to a key of another
FORM = b"mojolearn.front-names.v1\0"
DIRECTORY = "core/function_schema_table.mojo"
ROWS = "core/function_schema_rows.mojo"
ROUTE = "core/function_route.mojo"
ROOT = "capi/mojolearn_core_capi.mojo"
FACTS = HERE / "front_names_facts.tsv"
#: tools/ops/gen_function_schema.py GENERATED_LINE's first words, OWNER_WIDTH, ROW_NUMBER_WIDTH and PATH_PLACE_WIDTH's parts
GENERATED = "# GENERATED by tools/ops/gen_function_schema.py"
OWNER_WIDTH, ROW_WIDTH = 3, 4
#: the modules the two schema generators write: their words are rows made from the schema files (module note 4b and 4c:
#: a function's own row, in the rows module of the unit that owns it, and an estimator's). Every other module, written
#: by hand or by another generator (the framework tables, a language's tables), is read for every word it holds
SCHEMA_GENERATED = (GENERATED, "# GENERATED by tools/ops/gen_member_schema.py")
#: fewer files than this are read in this process (tools/ops/core_reach.py CODE_POOL_FROM's reason)
POOL_FROM = 64
#: a packaged file larger than this is not read for names: a doubt
FILE_BYTES = 256 << 20


class Doubt(Exception):
    """Why the directory is keyed whole (module note ANY DOUBT IS THE WHOLE FILE)."""


# ---------------------------------------------------------------------------------------- the two modules, read
_COUNT = re.compile(r"^comptime FUNCTION_SCHEMA_COUNT = (\d+)$", re.M)
_INDEX = re.compile(r"^comptime FUNCTION_INDEX_([A-Z0-9_]+) = (\d+)$", re.M)
_PATHS = re.compile(r'^comptime _PATHS: StaticString = "([^"\n]*)"$', re.M)
_PLACES = re.compile(r'^comptime _PATH_PLACES: StaticString = "(\d*)"$', re.M)
_OWNERS = re.compile(r'^comptime _OWNERS: StaticString = "(\d*)"$', re.M)
_ROWS_AT = re.compile(r'^comptime _ROWS_AT: StaticString = "(\d*)"$', re.M)
_RANGE = re.compile(r"^    if index < 0 or index >= (\d+):$", re.M)
#: the paths' literal as tools/ops/packed_rows.py `mojo_literal` writes plain paths: no escape but the line ends between
_PATH_TEXT = re.compile(r"[A-Za-z0-9_.]+(?:\\n[A-Za-z0-9_.]+)*")


def _one(regex, text, what):
    found = regex.findall(text)
    if len(found) != 1:
        raise Doubt("%s: %d statements of %s, not one" % (what, len(found), regex.pattern[:40]))
    return found[0]


def _skeleton(text, cuts, what):
    for regex, word in cuts:
        text = regex.sub(word, text)
    code = mojo_code.code_text(text)
    if code is None:
        raise Doubt("%s: its code does not read without a doubt" % what)
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def read_directory(table: str, rows: str) -> dict:
    """{"paths": [each function's public path, in table order], "entries": {path: the bytes a key holds for it},
    "skeletons": {DIRECTORY, ROWS: the sha256 of the module's code with every entry cut out}} of the two modules'
    texts. Doubt when either is not the form tools/ops/gen_function_schema.py writes (`mojo_text`, `rows_split_text`,
    `rows_single_text`) or the two do not describe one table."""
    for text, what in ((table, DIRECTORY), (rows, ROWS)):
        if GENERATED not in text[:400]:
            raise Doubt("%s is not the generator's" % what)
    count = int(_one(_COUNT, table, DIRECTORY))
    indexes = _INDEX.findall(table)
    if [int(value) for _name, value in indexes] != list(range(count)):
        raise Doubt("%s: its index words are not 0 .. %d in order" % (DIRECTORY, count - 1))
    raw = _one(_PATHS, table, DIRECTORY)
    if raw and not _PATH_TEXT.fullmatch(raw):
        raise Doubt("%s: a path holds a character this reader does not take" % DIRECTORY)
    paths = raw.split("\\n") if raw else []
    if len(paths) != count or len(set(paths)) != count:
        raise Doubt("%s: %d paths (%d distinct) for %d functions" % (DIRECTORY, len(paths), len(set(paths)), count))
    want, at = [], 0
    for path in paths:
        want.append("%06d%03d" % (at, len(path)))
        at += len(path) + 1
    if _one(_PLACES, table, DIRECTORY) != "".join(want):
        raise Doubt("%s: the paths' places are not the paths'" % DIRECTORY)
    owners, rows_at = _one(_OWNERS, rows, ROWS), _one(_ROWS_AT, rows, ROWS)
    if len(owners) != OWNER_WIDTH * count or len(rows_at) != ROW_WIDTH * count or int(_one(_RANGE, rows, ROWS)) != count:
        raise Doubt("%s is not of the table's %d functions" % (ROWS, count))
    entries = {}
    for i, path in enumerate(paths):
        entries[path] = "\t".join((str(i), indexes[i][0], path, owners[OWNER_WIDTH * i:OWNER_WIDTH * (i + 1)],
                                   rows_at[ROW_WIDTH * i:ROW_WIDTH * (i + 1)])).encode()
    skeletons = {
        DIRECTORY: _skeleton(table, ((_COUNT, "comptime FUNCTION_SCHEMA_COUNT = 0"), (_INDEX, ""),
                                     (_PATHS, 'comptime _PATHS: StaticString = ""'),
                                     (_PLACES, 'comptime _PATH_PLACES: StaticString = ""')), DIRECTORY),
        ROWS: _skeleton(rows, ((_OWNERS, 'comptime _OWNERS: StaticString = ""'),
                               (_ROWS_AT, 'comptime _ROWS_AT: StaticString = ""'),
                               (_RANGE, "    if index < 0 or index >= 0:")), ROWS)}
    return {"paths": paths, "entries": entries, "skeletons": skeletons}


def names_digests(directory: dict, names) -> dict[str, str]:
    """{DIRECTORY, ROWS: the hex digest a key holds for the module} for a group that can ask for NAMES: the module's
    code without its entries, and the entries of those names that the table holds, in path order."""
    entries = directory["entries"]
    held = hashlib.sha256(FORM)
    for path in sorted(set(names) & set(entries)):
        held.update(entries[path] + b"\n")
    word = held.hexdigest().encode()
    return {rel: hashlib.sha256(FORM + rel.encode() + b"\0" + skeleton.encode() + b"\0" + word).hexdigest()
            for rel, skeleton in directory["skeletons"].items()}


# ---------------------------------------------------------------------------------------- the readers, proved
#: the lines of core/function_route.mojo's code that may name the table's count and its four readers (module note 1).
#: A line listed here is changed in the source: read what the new line does with the count or the index, then list it.
ROUTE_LINES = frozenset((
    "from core.function_schema_table import (",
    "FUNCTION_SCHEMA_COUNT, function_schema_path, function_schema_find, function_schema_params, function_schema_layout,",
    # the plans of the process: one slot a function and a section a library, sized by the count and never read by it
    "self.count = FUNCTION_SCHEMA_COUNT",
    "self.plans = List[Int64](length=max(FUNCTION_SCHEMA_COUNT, 1) * _PLANS_SECTIONS, fill=Int64(0))",
    "if table[].count != FUNCTION_SCHEMA_COUNT:",
    'raise Error("RuntimeError: mojolearn core: this library describes " + String(FUNCTION_SCHEMA_COUNT)',
    "var word = rebind[_WordPtr](table[].plans.unsafe_ptr()).unsafe_offset(_PLANS_SECTION * max(FUNCTION_SCHEMA_COUNT, 1) + id)",
    # the count and the name at an index: the C root's two exported functions alone call these (ROOT_LINES)
    "def function_count() -> Int:",
    "return FUNCTION_SCHEMA_COUNT",
    "def function_name(id: Int) raises -> String:",
    "return function_schema_path(id)",
    # the refusals of an index that is none: no find gives one
    "if id < 0 or id >= FUNCTION_SCHEMA_COUNT:",
    'raise Error("ValueError: mojolearn core C API: function " + String(id) + " is not in 0 .. "',
    "+ String(FUNCTION_SCHEMA_COUNT - 1))",
    '+ String(FUNCTION_SCHEMA_COUNT - 1) + " (mojolearn_function_find gives the id of a name)")',
    # by name, and then by the index the name gave
    "var found = function_schema_find(name)",
    "var layout = function_schema_layout(id)",
    "return function_plan_make(id, function_schema_params(id), layout^, route^)",
))
_ROUTE_WORD = re.compile(r"\bFUNCTION_SCHEMA_COUNT\b|\bfunction_schema_(?:path|find|params|layout)\b|\bfunction_schema_table\b"
                         r"|\bfunction_count\b|\bfunction_name\b")
#: the lines of the C root's code that may name the two readers of the count and of a name at an index, and their C names
ROOT_LINES = frozenset((
    'def mojolearn_function_count() abi("C") -> Int:',
    "return function_count()",
    'def mojolearn_function_name(index: Int, buf: Int, cap: Int, length: Int) abi("C") -> Int:',
    "var name = function_name(index)",
))
_COUNT_WORD = re.compile(r"\bfunction_count\b|\bfunction_name\b|\bmojolearn_function_count\b|\bmojolearn_function_name\b")
#: an import's list of names, on a line of its own: names and commas, nothing called, set or renamed
_NAME_LIST = re.compile(r"(?:from\s+[\w.]+\s+import\s*\(?\s*)?[\w\s,]*\)?")
_TABLE_WORD = re.compile(r"\bfunction_schema_table\b|\bFUNCTION_SCHEMA_COUNT\b|\bFUNCTION_INDEX_[A-Z0-9_]+\b"
                         r"|\bfunction_schema_(?:path|find|params|layout)\b")
_ROWS_WORD = re.compile(r"\bfunction_schema_rows\b|\bfunction_schema_row\b")
#: a finder called with an argument that is not one literal (a line that ends at the bracket counts: wider)
FINDERS = ("function_find", "verify_c_function_find", "function_schema_find")
_ASKED = re.compile(r'\b(?:%s)\(\s*(?!(?:String\(\s*)?"[^"\\\n]*"\s*\)?\s*\))' % "|".join(FINDERS))
_GIVEN = re.compile(r'\b(?:%s)\(\s*(?:String\(\s*)?"([^"\\\n]+)"' % "|".join(FINDERS))
_FINDER_WORD = re.compile(r"\b(?:%s)\b" % "|".join(FINDERS))
REACHES = ("whole", "every")


def read_facts(path=FACTS) -> dict[tuple[str, str], str]:
    """{(staged module, the call's line of code, stripped): its reach} of the facts table (module note 4e): `whole`,
    `names:<a,b>` or `every`. Doubt for a row that is not of that form."""
    out = {}
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as problem:
        raise Doubt("the facts table does not read: %s" % problem)
    for n, line in enumerate(lines, 1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != 4 or not (cells[2] in REACHES or cells[2].startswith("names:")) or not cells[3].strip():
            raise Doubt("%s line %d is no row of module, line, reach, why" % (Path(path).name, n))
        out[(cells[0], cells[1].strip())] = cells[2]
    return out


def code_lines(text: str) -> list[str]:
    """The lines of a module's code, stripped; of a file the code reader has a doubt about, every line that is no
    whole-line comment (tools/ops/capi_split.py `schema_word_lines`' reading)."""
    code = mojo_code.code_text(text)
    if code is None:
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return [line.strip() for line in code.splitlines() if line.strip()]


def file_doubts(rel: str, text: str) -> tuple[list[str], list[str], list[str]]:
    """(why the readers' proof fails in the staged module REL, its finder calls that need a fact, the literal names its
    code hands a finder): module note 1 and 4. Each list is empty for a module that names none of the words."""
    doubts, asked = [], []
    if "function_" not in text and "FUNCTION_" not in text:   # (every word below holds one of the two)
        return doubts, asked, []
    names = _GIVEN.findall(text) if _FINDER_WORD.search(text) else []
    if rel in (DIRECTORY, ROWS):
        return doubts, asked, names
    if not (_TABLE_WORD.search(text) or _ROWS_WORD.search(text) or _COUNT_WORD.search(text) or _FINDER_WORD.search(text)):
        return doubts, asked, names
    in_import = False
    for line in code_lines(text):
        # an import statement, to its closing bracket: it gives a name and reads nothing (a name it gives under
        # another name is a doubt: the lines below would not see its reader)
        if in_import:
            imports, in_import = True, ")" not in line
        elif line.startswith(("from ", "import ")):
            imports, in_import = True, line.count("(") > line.count(")")
        else:
            imports = False
        if line.startswith("def "):
            if rel not in (ROUTE, ROOT) or not (_ROUTE_WORD.search(line) or _COUNT_WORD.search(line)):
                continue   # (a definition's own line asks nothing; the route's and the root's are listed)
        if rel == ROUTE:
            if _ROUTE_WORD.search(line) and line not in ROUTE_LINES:
                doubts.append("%s: a line that names the table and is not listed: %s" % (rel, line[:120]))
        else:
            if _TABLE_WORD.search(line):
                doubts.append("%s reads the function table beside the route: %s" % (rel, line[:120]))
            if _COUNT_WORD.search(line) and not (rel == ROOT and line in ROOT_LINES) and not (
                    imports and _NAME_LIST.fullmatch(line) and " as " not in line):
                doubts.append("%s reads the count or a name at an index: %s" % (rel, line[:120]))
        if _ROWS_WORD.search(line) and rel != ROUTE:
            doubts.append("%s reads the rows' index beside the table: %s" % (rel, line[:120]))
        if _ASKED.search(line) and not line.startswith("def "):
            asked.append(line)
    return doubts, asked, names


# ---------------------------------------------------------------------------------------- the names
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def tokens_in(text: str, paths) -> set[str]:
    """The function paths that TEXT holds as a run of letters, digits, `_` and `.`, or as a dotted part of one."""
    out = set()
    for token in set(_TOKEN.findall(text)):
        if "." not in token:
            if token in paths:
                out.add(token)
            continue
        parts = token.split(".")
        for a in range(len(parts)):
            for b in range(a + 1, len(parts) + 1):
                sub = ".".join(parts[a:b])
                if sub in paths:
                    out.add(sub)
    return out


#: a worker process's own (`_init_paths`); set before each reading in this process too
_PATHS_HERE: frozenset = frozenset()


def _init_paths(paths):
    global _PATHS_HERE
    _PATHS_HERE = frozenset(paths)


def _file_words(item):
    """(REL, (its doubts, its finder calls without a literal, the paths it names)) for (REL, TREE): one unit of a
    worker pool. A hand-written module names every path its text holds; a generated one, and the two modules
    themselves, the literals its code hands a finder (module note 4b). None for a file that does not read."""
    rel, tree = item
    try:
        text = (Path(tree) / rel).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rel, None
    doubts, asked, given = file_doubts(rel, text)
    if rel in (DIRECTORY, ROWS) or any(word in text[:400] for word in SCHEMA_GENERATED):
        names = set(given) & _PATHS_HERE
    else:
        names = tokens_in(text, _PATHS_HERE)
    return rel, (doubts, asked, sorted(names))


def _mapped(fn, items, workers, paths):
    workers = max(1, min(int(workers or 1), len(items) or 1))
    if workers == 1 or len(items) < POOL_FROM:
        _init_paths(paths)
        return list(map(fn, items))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_paths,
                                                initargs=(frozenset(paths),)) as pool:
        return list(pool.map(fn, items, chunksize=max(1, len(items) // (workers * 8))))


def _schema_words(item):
    """(the file's name, the function paths it states, None when it does not read as JSON; the paths its text names; the
    template it takes its functions' rows from, or None) for (PATH, whether it is a function schema file): one unit
    of a worker pool."""
    path, functions = item
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    stated, template = [], None
    if functions:
        try:
            doc = json.loads(text)
        except ValueError:
            return Path(path).name, None, (), None
        module = doc.get("module") if isinstance(doc, dict) else None
        if isinstance(module, str) and isinstance(doc.get("functions"), list):
            stated = [(module + "." if module else "") + f["name"] for f in doc["functions"]
                      if isinstance(f, dict) and isinstance(f.get("name"), str)]
        if isinstance(doc, dict) and isinstance(doc.get("template"), str):
            template = doc["template"]
    return Path(path).name, stated, tuple(sorted(tokens_in(text, _PATHS_HERE))), template


def schema_files(src, paths, workers=1) -> tuple[dict[str, str], dict[str, set[str]], set[str]]:
    """({function path: the schema file that states it}, {schema file: the paths its text names}, the paths the
    estimators' schema files name) under SRC/core/schema. Doubt when a function schema file does not read or a path of
    the table is stated by none (module note 4c). The files are read across WORKERS processes (module note PARALLEL
    PLAN)."""
    root = Path(src) / "core" / "schema"
    items = ([(str(file), True) for file in sorted((root / "functions").glob("*.json"))]
             + [(str(file), False) for file in sorted(root.glob("*.json"))])
    stated, named, classes, templates = {}, {}, set(), {}
    for (path, functions), (name, states, names, template) in zip(items, _mapped(_schema_words, items, workers, paths)):
        if not functions:
            classes.update(names)
            continue
        if states is None:
            raise Doubt("the schema file %s does not read" % name)
        stated.update(dict.fromkeys(states, name))
        named[name] = set(names)
        if template is not None:
            templates.setdefault(template, []).append(name)
    # (tools/ops/function_schema_file.py: a file of a template states its functions' names and takes their rows from
    # core/schema/function_templates/<template>.json, whose words are then the file's)
    for template, files in sorted(templates.items()):
        body = root / "function_templates" / (template + ".json")
        if not body.is_file():
            raise Doubt("the schema file %s names a template that is not there" % files[0])
        words = tokens_in(body.read_text(encoding="utf-8", errors="replace"), paths)
        for name in files:
            named[name] |= words
    missing = sorted(set(paths) - set(stated))
    if missing:
        raise Doubt("%d functions of the table are in no schema file (%s)" % (len(missing), ", ".join(missing[:3])))
    return stated, named, classes


def close(names, stated: dict, named: dict) -> set[str]:
    """NAMES with the paths the schema file of each of them names, and so on (module note 4c)."""
    seen, files, todo = set(), set(), list(names)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        file = stated.get(name)
        if file is not None and file not in files:
            files.add(file)
            todo += named.get(file, ())
    return seen


def data_names(index: dict, paths) -> set[str]:
    """The paths that what EVERY test may read names: the fixtures and the shared files beside the index (module note
    4d; tools/ops/verify_data.py `fixtures_sha` is their digest). Doubt for a file that is too large to read."""
    import verify_data as VD
    out = set()
    for raw in index["fixtures"]:
        out |= tokens_in(raw.split(b"\n", 1)[0].decode("latin-1"), paths)
    models = index.get("models")
    for name, _blob in VD.shared_files(models) if models is not None else ():
        file = Path(models) / name
        if file.stat().st_size > FILE_BYTES:
            raise Doubt("the packaged file %s is larger than this reader takes" % name)
        out |= tokens_in(file.read_bytes().decode("latin-1"), paths)
    return out


def group_names(index: dict, unit: str, paths) -> set[str]:
    """The paths the data of UNIT's tests name (module note 4a): every text of the rows each test's verdict depends on,
    and the names of those tests. Doubt when a test's data do not all read (its unit then keeps the whole modules)."""
    import verify_data as VD
    out = set()
    for test, (_part, texts) in VD.test_parts(index, unit, None).items():
        if texts is None:
            raise Doubt("the data of test %s of %s do not all read" % (test, unit))
        out |= tokens_in("\n".join(sorted(texts)), paths) | tokens_in(test, paths)
    # the tests these are answered with (their fit's, their twin's, those run by name): their names too
    mine = [k for k, (t, _at) in enumerate(index["places"])
            if t < len(index["tables"]) and index["tables"][t] == unit]
    for k in mine:
        lanes = VD._answered_with(index, k)
        if lanes is None:
            raise Doubt("the tests that answer %s of %s are not known" % (index["names"][k], unit))
        out |= tokens_in("\n".join(index["names"][j] for j in lanes), paths)
    return out


def project(tree, files_of: dict, index, src, workers=1, facts=None) -> tuple[dict, str]:
    """({verify group: {DIRECTORY, ROWS: the hex digest its key holds for the module}}, "") over the staged TREE for
    FILES_OF {library: the tree-relative files its key holds} and the verify INDEX (tools/ops/verify_data.py `index`);
    or ({}, why) on any doubt (module note): the caller keys the two modules whole, as before. A group whose own data
    give a doubt is left out alone. FACTS: the facts table's path (default the checkout's)."""
    tree = Path(tree)
    try:
        if index is None:
            raise Doubt("no verify index: no test's data read")
        if not any(DIRECTORY in rels for rels in files_of.values()):
            raise Doubt("no library's closure holds %s" % DIRECTORY)
        try:
            directory = read_directory((tree / DIRECTORY).read_text(encoding="utf-8"),
                                       (tree / ROWS).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as problem:
            raise Doubt("the directory does not read: %s" % problem)
        paths = frozenset(directory["paths"])
        known = read_facts(FACTS if facts is None else facts)
        every = sorted({rel for rels in files_of.values() for rel in rels if rel.endswith(".mojo")})
        static, unlisted = set(), []
        for rel, row in _mapped(_file_words, [(rel, str(tree)) for rel in every], workers, paths):
            if row is None:
                raise Doubt("the staged module %s does not read" % rel)
            doubts, asked, names = row
            if doubts:
                raise Doubt(doubts[0])
            static.update(names)
            for line in asked:
                reach = known.get((rel, line))
                if reach is None:
                    unlisted.append("%s: %s" % (rel, line[:120]))
                elif reach == "every":
                    raise Doubt("%s can ask for any name: %s" % (rel, line[:120]))
                elif reach.startswith("names:"):
                    static.update(n for n in reach[len("names:"):].split(",") if n)
        if unlisted:
            raise Doubt("%d calls of a finder have no fact in %s (the first: %s)" % (
                len(unlisted), FACTS.name, unlisted[0]))
        stated, named, classes = schema_files(src, paths, workers)
        static |= classes | data_names(index, paths)
    except Doubt as doubt:
        return {}, str(doubt)
    out = {}
    for unit in index["tables"]:
        try:
            names = close(static | group_names(index, unit, paths), stated, named)
        except Doubt:
            continue   # (this group keeps the whole modules)
        out[unit] = names_digests(directory, names)
    return out, ""


def unproved(tree, files) -> list[str]:
    """The finder calls of the staged FILES that have no row in the facts table, as "module<TAB>line": what
    tools/tests/test_front_names.py holds empty on the checkout (module note 4e)."""
    known = read_facts()
    out = []
    for rel in sorted(files):
        try:
            text = (Path(tree) / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out += ["%s\t%s" % (rel, line) for line in file_doubts(rel, text)[1] if (rel, line) not in known]
    return out


def main(argv=None) -> int:
    """`python3 tools/ops/front_names.py [--target host] [--mode identical]`: whether the function directory is keyed by
    names in this checkout and, per verify group, how many of the table's functions its key holds; or the doubt that
    keeps the modules whole. Stages once, compiles nothing; the orchestrator's."""
    import argparse
    import shutil
    import tempfile
    import capi_split  # tools/ops (the stage's and the closures' owner)
    import verify_data as VD
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", default="host")
    ap.add_argument("--mode", default="identical")
    a = ap.parse_args(argv)
    flags = capi_split.target_flags(a.target, a.mode)
    workers = max(1, capi_split.fanout.cores_allowed())
    tree = Path(tempfile.mkdtemp(prefix="front_names_")).resolve()
    try:
        roots = capi_split.stage(capi_split.load_map(), tree)
        skip = capi_split.identical_key_skip(tree, a.mode, flags)
        files_of = {name: sorted(rel for rel in (p.relative_to(tree).as_posix() for p in order) if rel not in skip)
                    for name, (order, _missing) in capi_split.closures(tree, roots, workers, skip).items()}
        try:
            index = VD.index(capi_split.verify_models())
        except VD.DataError:
            index = None
        got, why = project(tree, files_of, index, capi_split.SRC, workers)
        holders = sorted(name for name, rels in files_of.items() if DIRECTORY in rels)
        print("front_names: the libraries that compile the function directory: %s" % (", ".join(holders) or "none"))
        if why:
            print("front_names: KEYED WHOLE: %s" % why)
            for line in unproved(tree, {rel for rels in files_of.values() for rel in rels})[:40]:
                print("front_names: no fact: %s" % line.replace("\t", ": "))
            return 1
        directory = read_directory((tree / DIRECTORY).read_text(), (tree / ROWS).read_text())
        paths = frozenset(directory["paths"])
        stated, named, classes = schema_files(capi_split.SRC, paths, workers)
        static = set(classes) | data_names(index, paths)
        for rel, row in _mapped(_file_words, [(rel, str(tree)) for rel in sorted(
                {r for rels in files_of.values() for r in rels if r.endswith(".mojo")})], workers, paths):
            static.update(row[2])
        print("front_names: %d functions; %d of them named by the code, the schema's classes and the shared data "
              "(in every group's key); %d of %d groups keyed by name" % (
                  len(paths), len(close(static, stated, named)), len(got), len(index["tables"])))
        for unit in index["tables"]:
            if unit in got:
                n = len(close(static | group_names(index, unit, paths), stated, named))
                print("%-18s %5d of %d functions in its key" % (unit, n, len(paths)))
            else:
                print("%-18s whole (its tests' data do not all read)" % unit)
        return 0
    finally:
        shutil.rmtree(tree, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
