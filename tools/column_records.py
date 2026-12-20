#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE COLUMN RECORDS OFF THE BOX (lane w504, 2026-12-18; audit w504a, 2026-12-18). 0.9.1: every GPU gate found
"0 priors" because its box was new (boxes are deleted between waves), and reran all 3,730 lanes.

A column's record (tools/release_changed.py `pack`/`store`: the passed units' documents with the keys their build bound
to their bytes) is kept on the machine that ran it, as before, and ALSO put in R2 under a stable prefix by version and
column, so the next box of the SAME version reuses from it:

    column-records/v1/<version>/<column>/<utc>-<random>-<library sha16 | unbuilt>.record.json.gz

    python3 tools/column_records.py r2-map --version V --column C [--column C2] [--library-sha C=SHA256] --out FILE
        ON THE MAC (its R2 credentials, tools/box_persist.py Signer; they never reach a box): writes FILE (mode 0600,
        created new) with presigned GETs of the newest records of V per column and, per column, one presigned PUT of a
        new object name and a presigned GET of that same name (checked absent before the put). The submit tools stage
        FILE on the box as a 0600 file beside the job (tools/nvidia_central.sh submit --records-r2 FILE, so also
        tools/cpu_central.sh build --records-r2 FILE; tools/do_amd_steward.sh run --records-r2 FILE) and hand the job
        its PATH as CORE_RECORDS_R2. No URL is ever in an argument, an environment value, a job line, a log or the
        persisted results (box_persist_run.sh keeps records-urls.tsv out of them, like the unit store's lib-urls.tsv).
    python3 tools/column_records.py priors --column C
        the prior records of column C, one path a line: this machine's store (newest first), the R2 records of the map
        (fetched into <store>/<C>/r2/ side by side), the tree's last recorded release. The count line
        `<C> column priors N (box M, R2 K, tree T)` on stderr.
    python3 tools/column_records.py store OUT --column C --rc RC
        tools/release_changed.py store (this machine's record store, unchanged), then, only when the column's own
        verdict RC is 0, the PUT of that record to R2.

WHY A SEPARATE MODULE (audit w504a): tools/release_changed.py and tools/ops/core_verify_column.sh are verify-harness
files (release_changed.HARNESS_FILES: their bytes are in every record's library-form line, invariant 6), so any edit of
them makes the first column run after the merge take no prior at all. Nothing here is in the harness: the decision, the
store and the record format are release_changed's, byte for byte, and merging this keeps the evidence of the release
it is merged after.

THE DECISION IS NOT LOOSENED. An R2 record is a prior like a record of this box: its path goes into the same
--reuse-unchanged list, `load_record` reads it and `decide` checks every unit against it whole (release_changed.py THE
SEVEN INVARIANTS: keys of KEYS_FORMAT from the build; the library form and harness digest; target and mode; the library
name; the version (or the version probe's fact); the unit's key or its built bytes; the bytes of its own library, the
units it reaches, libMojolearnMath and the runtime, compared with the keys `bind` bound to the files ON THIS BOX; a
passed whole record of exactly the lanes its table holds now). Before that, an R2 record must also be whole (its listed
size, a gzip that decompresses, the record format), hold keys of KEYS_FORMAT, be of the map's version and of this
column's target and mode; anything else is REFUSED with a sentence and takes no part (the column then runs what no other
prior covers: with no prior at all, every unit). A record of another version is refused here even though `decide` can
take a unit across a version on the probe's fact: across a version the tree's record is the prior, as before.

WHAT IS PUT, AND WHEN. Only after the column's own verdict, and only a GREEN column (rc 0): a red or interrupted run is
never put (a killed job never reaches `store`). Inside a record only passed units are kept (`pack`), and `decide` takes
no unit whose record did not pass (invariant 4), so a red unit is never taken from any record. The PUT URL is write
access to ONE new object name under the job's version and column (the name is chosen on the Mac: time, a random word,
the library sha16 when the Mac knows it); before putting, the box GETs that same name: absent is put, the same bytes
already there is left, OTHER bytes there are never overwritten (refused). A record whose keys name other library bytes
than the object's name is not put. The map is version-bound: a record of another version is not put either.

NEWEST. The Mac hands the newest R2_NEWEST records of a column: those named by the library sha the job verifies first
(the exact bytes), then by time; the others still take part (each unit is decided against each prior).

EXPIRY. The records are not expired: tools/box_persist.py expire deletes only its EXPIRE_PREFIXES (box-job results and
box archives), never column-records/. A version's records serve the boxes of that version only, so old versions' records
are dead weight of a few MB each and may be deleted by hand; deleting them costs a full run of that version's columns,
never a wrong take.

PARALLEL PLAN: the Mac lists the columns' prefixes side by side (one thread a column: I/O); a box fetches its column's
records side by side (one thread a record, at most the cores) and checks each on the same pool. The PUT is one object.
Nothing else is worth a pool.
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import stat
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import release_changed as RC  # noqa: E402  (THE ONE DECISION, the record format and this machine's store)
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import release_targets as RT  # noqa: E402  (THE ONE LIST of GPU targets: the ONE verified library of each vendor)

#: the job's environment value: the PATH of the staged 0600 map file on the box (never the map, never a URL)
R2_VAR = "CORE_RECORDS_R2"
#: the map file's name beside the job (tools/box_persist_run.sh bundle_kind keeps it out of the results: secret)
MAP_NAME = "records-urls.tsv"
MAP_FORMAT = "mojolearn.column-records-map.v1"
R2_ROOT = "column-records/v1"
R2_CACHE = "r2"                 # <store>/<column>/r2/: the records fetched from R2 (a cache; never pruned)
R2_NEWEST = 4                   # the newest records of a column a map hands a job
R2_EXPIRES = 2 * 24 * 3600      # the URLs' lifetime (a gate may queue; the SigV4 limit is 7 days)
#: the column word -> (target, mode) of its library (tools/release_core_columns.py COLUMNS: the same words and targets;
#: tools/tests/test_release_changed.py holds the two equal)
#: (lane w521, 2026-12-20: read from THE ONE LIST, tools/ops/release_targets.py VERIFY: `cpu` and one column per vendor)
COLUMN_TARGETS = {word: (target, "identical") for word, (target, _library) in RT.verify_columns().items()}
_VERSION_RE = re.compile(r"^[0-9A-Za-z.+-]+$")
_NAME_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}-([0-9a-f]{16}|unbuilt)\.record\.json\.gz$")


def say(line):
    print("column_records: %s" % line, file=sys.stderr)


def r2_prefix(version, column):
    return "%s/%s/%s/" % (R2_ROOT, version, column)


def object_name(now, sha):
    """A new record's object name: the time, a random word, the library sha16 (or `unbuilt`)."""
    import secrets
    sha = str(sha or "")
    sha16 = sha[:16] if re.fullmatch(r"[0-9a-f]{64}", sha) else "unbuilt"
    return "%s-%s-%s.record.json.gz" % (now.strftime("%Y%m%dT%H%M%SZ"), secrets.token_hex(3), sha16)


# ---------------------------------------------------------------------------------------- the map (on the Mac)
def map_text(version, columns, library_sha=None, newest=R2_NEWEST, put=True, signer=None, lister=None, now=None):
    """The map file's text for a job of VERSION over COLUMNS: presigned GETs of the NEWEST records under each column's
    prefix (those whose name holds LIBRARY_SHA[column]'s sha16 first, then newest first; each with its listed size)
    and, with PUT, per column a presigned PUT of a new object name and a presigned GET of the same name. The prefixes
    are listed side by side. Raises ValueError for a version or column the map cannot carry; a listing that fails
    raises OSError (the caller then hands no map: the job runs with its box's priors only)."""
    import datetime
    if not _VERSION_RE.match(str(version or "")):
        raise ValueError("the version %r cannot name an R2 prefix" % version)
    columns = list(dict.fromkeys(columns))
    for c in columns:
        if c not in COLUMN_TARGETS:
            raise ValueError("unknown column %r (one of %s)" % (c, ", ".join(COLUMN_TARGETS)))
    if signer is None or lister is None:
        import box_persist as BP
        signer = signer or BP.Signer()
        lister = lister or (lambda prefix: BP.list_prefix(signer, prefix))
    now = now or datetime.datetime.now(datetime.timezone.utc)
    shas = {c: str((library_sha or {}).get(c) or "") for c in columns}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(columns))) as pool:
        listed = dict(zip(columns, pool.map(lambda c: lister(r2_prefix(version, c)), columns)))
    lines = ["#format\t%s" % MAP_FORMAT, "version\t%s" % version]
    for c in columns:
        prefix = r2_prefix(version, c)
        objs = [o for o in listed[c] if str(o[0]).startswith(prefix) and _NAME_RE.match(str(o[0])[len(prefix):])]
        exact = "-%s.record.json.gz" % shas[c][:16] if re.fullmatch(r"[0-9a-f]{64}", shas[c]) else None

        def rank(o, exact=exact):
            return (bool(exact) and str(o[0]).endswith(exact), o[1], o[0])
        for key, _when, size in sorted(objs, key=rank, reverse=True)[:max(0, int(newest))]:
            lines.append("get\t%s\t%d\t%s" % (c, int(size), signer.url("GET", key, R2_EXPIRES)))
    if put:
        for c in columns:
            key = r2_prefix(version, c) + object_name(now, shas[c])
            lines.append("put\t%s\t%s" % (c, signer.url("PUT", key, R2_EXPIRES)))
            lines.append("chk\t%s\t%s" % (c, signer.url("GET", key, R2_EXPIRES)))
    for line in lines:
        if any(ch in line for ch in "\n\r") or len(line.split("\t")) > 4:
            raise ValueError("a URL of the map holds a tab or a line break")
    return "\n".join(lines) + "\n"


def write_map(path, text):
    """TEXT into PATH, created new with mode 0600 (never over an existing file: a link is never left readable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    return path


# ---------------------------------------------------------------------------------------- the map (on the box)
def parse_map(text):
    """{"version", "get": {column: [(bytes, url, object name)]}, "put": {column: url}, "chk": {column: url}} of a map
    file's TEXT, and [problem] for each line that could not be read (it takes no part; the others still do). The
    problems never quote a URL."""
    got = {"version": None, "get": {}, "put": {}, "chk": {}}
    problems = []
    lines = [ln for ln in str(text or "").splitlines() if ln.strip()]
    if not lines or lines[0] != "#format\t%s" % MAP_FORMAT:
        return got, ["the map is not %s: none of its records is used" % MAP_FORMAT]
    for n, line in enumerate(lines[1:], 2):
        parts = line.split("\t")
        if parts[0] == "version" and len(parts) == 2 and _VERSION_RE.match(parts[1]):
            got["version"] = parts[1]
        elif parts[0] == "get" and len(parts) == 4 and parts[1] in COLUMN_TARGETS and parts[2].isdigit():
            name = urllib.parse.unquote(urllib.parse.urlparse(parts[3]).path.rsplit("/", 1)[-1])
            got["get"].setdefault(parts[1], []).append((int(parts[2]), parts[3], name))
        elif parts[0] in ("put", "chk") and len(parts) == 3 and parts[1] in COLUMN_TARGETS:
            got[parts[0]][parts[1]] = parts[2]
        else:
            problems.append("line %d of the map is not a version, get, put or chk line (%s)" % (n, parts[0][:12]))
    if got["version"] is None:
        problems.append("the map names no version: none of its records is used")
        got["get"], got["put"], got["chk"] = {}, {}, {}
    return got, problems


def read_map(environ=None):
    """(the parsed map, [problem]) from the file CORE_RECORDS_R2 names; ({}, []) without one. The value must be the
    absolute path of a regular file only its owner can read (the way the unit store's map reaches a box); a value that
    is anything else (a map or a URL in the environment, the way a link leaks into process lists) is refused."""
    environ = os.environ if environ is None else environ
    value = environ.get(R2_VAR, "")
    if not value:
        return {}, []
    p = Path(value)
    if not value.startswith("/") or "://" in value:
        return {}, ["%s is not the path of a map file (a map or a link is never handed in the environment): no R2 "
                    "record is used" % R2_VAR]
    try:
        st = p.stat()
        if not stat.S_ISREG(st.st_mode):
            return {}, ["%s names no regular file: no R2 record is used" % R2_VAR]
        if st.st_mode & 0o077:
            return {}, ["the map file %s is readable by others (mode %o, not 0600): no R2 record is used" % (
                p.name, stat.S_IMODE(st.st_mode))]
        text = p.read_text()
    except OSError as e:
        return {}, ["the map file %s cannot be read (%s): no R2 record is used" % (p.name, type(e).__name__)]
    return parse_map(text)


def record_problem(data, size, column, version):
    """'' when DATA (the fetched bytes of an R2 record listed at SIZE bytes) is a whole record of COLUMN at VERSION,
    else the sentence that refuses it."""
    if size is not None and len(data) != size:
        return "it is truncated or damaged: %d bytes fetched, %d listed" % (len(data), size)
    try:
        doc = json.loads(gzip.decompress(data))
    except (OSError, EOFError, ValueError) as e:
        return "it is not a readable gzip of a JSON record (%s)" % (str(e)[:120] or type(e).__name__)
    if not isinstance(doc, dict) or doc.get("format") != RC.RECORD_FORMAT:
        return "it is not %s" % RC.RECORD_FORMAT
    keys = doc.get("keys")
    if not isinstance(keys, dict) or keys.get("schema") != RC.KEYS_FORMAT:
        return "it holds no keys bound by its build (%s)" % RC.KEYS_FORMAT
    if str(keys.get("version")) != str(version):
        return "it is a record of version %s, not %s (the map's)" % (keys.get("version"), version)
    want = COLUMN_TARGETS.get(column)
    if want is None or (keys.get("target"), keys.get("mode")) != want:
        return "it is a record of %s %s, not the %s column's %s %s" % (
            keys.get("target"), keys.get("mode"), column, *(want or ("?", "?")))
    if not isinstance(doc.get("units"), dict):
        return "it holds no units"
    return ""


def _http_get(url):
    """(status, body bytes or None) of a presigned GET; never raises, never says the URL."""
    import box_persist as BP
    code, body = BP.http_get(url, None, 300)
    return code, (body if isinstance(body, bytes) else None)


def r2_priors(column, store=RC.STORE, environ=None, getter=None, local=()):
    """The records of COLUMN that the job's map hands it, fetched into <store>/<column>/r2/ side by side (each checked by
    `record_problem`; a refused one is deleted, said on stderr and takes no part; one already fetched and whole is not
    fetched again; one byte-equal to a record of LOCAL, this machine's own, is left out: it is already a prior). Newest
    first, as the map lists them. [] without a map."""
    got, problems = read_map(environ)
    for p in problems:
        say(p)
    entries = (got.get("get") or {}).get(column) or []
    if not entries:
        return []
    cache = Path(store) / column / R2_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    getter = getter or _http_get
    have = set()
    for p in local:
        try:
            have.add(hashlib.sha256(Path(p).read_bytes()).hexdigest())
        except OSError:
            pass

    def one(entry):
        size, url, name = entry
        if not _NAME_RE.match(name or ""):
            return None, "an R2 object of the map is not a record file name: it takes no part"
        dest = cache / name
        if dest.is_file() and dest.stat().st_size == size:
            data = dest.read_bytes()
        else:
            try:
                code, data = getter(url)
            except Exception as e:   # noqa: BLE001 (an http.client error is not an OSError; never the URL)
                code, data = type(e).__name__, None
            if code != 200 or data is None:
                return None, "the R2 record %s could not be fetched (http %s): it takes no part" % (name, code)
        why = record_problem(data, size, column, got["version"])
        if why:
            dest.unlink(missing_ok=True)
            return None, "the R2 record %s is refused: %s; it takes no part" % (name, why)
        if not dest.is_file() or dest.read_bytes() != data:
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        if hashlib.sha256(data).hexdigest() in have:
            return None, ""   # this machine's own record, already a prior
        return dest, ""
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(entries), RC.workers()))) as pool:
        results = list(pool.map(one, entries))
    for _p, why in results:
        if why:
            say(why)
    return [p for p, _why in results if p is not None]


def priors(column, store=RC.STORE, root=RC.ROOT, environ=None, getter=None):
    """The records a run of COLUMN may reuse from: this machine's store (newest first: release_changed.prior_records),
    then the R2 records of this version (`r2_priors`, with a map), then the tree's last recorded release. Order only
    decides which prior a unit is taken from when several qualify; each is checked whole by release_changed.decide."""
    local = RC.prior_records(column, store, root)
    tree = RC.tree_record(column, root)
    mine = [p for p in local if tree is None or Path(p) != Path(tree)]
    return mine + r2_priors(column, store, environ, getter, local=mine) + ([tree] if tree else [])


def prior_counts(paths, store=RC.STORE, root=RC.ROOT):
    """(box, r2, tree) counts of prior PATHS: a file under the store's r2/ cache came from R2, the tree's record from
    the tree, every other one (a record or a run directory) from this machine."""
    box = r2 = tree = 0
    tree_dir = (Path(root) / RC.TREE_RECORDS).resolve()
    store = Path(store).resolve()
    for p in paths:
        p = Path(p).resolve()
        if p.parent.name == R2_CACHE and p.parent.parent.parent == store:
            r2 += 1
        elif p.parent == tree_dir:
            tree += 1
        else:
            box += 1
    return box, r2, tree


def priors_line(paths, store=RC.STORE, root=RC.ROOT):
    """`priors N (box M, R2 K, tree T)` of prior PATHS."""
    paths = list(paths)
    box, r2, tree = prior_counts(paths, store, root)
    return "priors %d (box %d, R2 %d, tree %d)" % (len(paths), box, r2, tree)


# ---------------------------------------------------------------------------------------- the put
def _http_put(url, path):
    import box_persist as BP
    return BP.http_put(url, str(path), 600)


def r2_put(record, column, environ=None, putter=None, getter=None):
    """PUT RECORD (a `pack` file of COLUMN, of a green run) to the map's PUT URL of COLUMN, never over other bytes.
    Returns the line to print; never raises: a record that is not put only is not reused by a later box."""
    got, _problems = read_map(environ)
    url, chk = (got.get("put") or {}).get(column), (got.get("chk") or {}).get(column)
    if not url or record is None:
        return ""
    if not chk:
        return "the %s record was not put in R2: the map holds no check of its object name" % column
    name = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
    m = _NAME_RE.match(name)
    if not m or urllib.parse.urlparse(chk).path.rsplit("/", 1)[-1] != urllib.parse.urlparse(url).path.rsplit("/", 1)[-1]:
        return "the %s record was not put in R2: the map's put and check name no one record object" % column
    try:
        data = Path(record).read_bytes()
    except OSError as e:
        return "the %s record was not put in R2: %s" % (column, type(e).__name__)
    why = record_problem(data, None, column, got["version"])
    if why:
        return "the %s record was not put in R2: %s" % (column, why)
    keys = json.loads(gzip.decompress(data))["keys"]
    sha = str((keys.get("libraries") or {}).get(keys.get("library")) or "")
    if m.group(1) != "unbuilt" and sha[:16] != m.group(1):
        return "the %s record was not put in R2: its object name names library %s, the record's keys %s" % (
            column, m.group(1), sha[:16] or "none")
    try:
        code, there = (getter or _http_get)(chk)
    except Exception as e:   # noqa: BLE001 (never raises, never says the URL)
        code, there = type(e).__name__, None
    if code == 200:
        if there == data:
            return "the %s record is already in R2 as %s (the same bytes)" % (column, name)
        return "the %s record was not put in R2: %s already holds other bytes (never overwritten)" % (column, name)
    if code != 404:
        return "the %s record was not put in R2: the check of %s answered http %s (absence not proven)" % (
            column, name, code)
    try:
        code = (putter or _http_put)(url, record)
    except Exception as e:   # noqa: BLE001
        code = type(e).__name__
    if code not in (200, 201, 204):
        return "the %s record was not put in R2 (http %s): a later box of %s does not reuse from it" % (
            column, code, got["version"])
    return "the %s record put in R2 as %s%s (%d bytes)" % (column, r2_prefix(got["version"], column), name, len(data))


def store(out_dir, column, rc, store_dir=RC.STORE, environ=None, putter=None, getter=None):
    """release_changed.store (this machine's record store, as before), then, only when the column's verdict RC is 0
    and the job holds a map, the PUT of the record to R2 (`r2_put`). Returns the stored path or None."""
    dest = RC.store(out_dir, column, store_dir)
    if dest is None:
        return None
    if rc != 0:
        if read_map(environ)[0].get("put"):
            say("the %s record was not put in R2: the column is not green (rc %s)" % (column, rc))
        return dest
    said = r2_put(dest, column, environ, putter, getter)
    if said:
        say(said)
    return dest


# ---------------------------------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("priors")
    p.add_argument("--column", required=True)
    p = sub.add_parser("store")
    p.add_argument("out")
    p.add_argument("--column", required=True)
    p.add_argument("--rc", required=True, help="the column's own exit: only 0 is put in R2")
    p = sub.add_parser("r2-map", help="ON THE MAC: the 0600 map file of a job of --version over --column")
    p.add_argument("--version", required=True)
    p.add_argument("--column", action="append", default=[], required=True)
    p.add_argument("--library-sha", action="append", default=[], metavar="COLUMN=SHA256")
    p.add_argument("--newest", type=int, default=R2_NEWEST)
    p.add_argument("--no-put", action="store_true", help="hand GETs only (a job whose record must not be kept)")
    p.add_argument("--out", required=True, help="the map file, created new with mode 0600")
    args = ap.parse_args(argv)
    if args.cmd == "priors":
        found = priors(args.column)
        for f in found:
            print(f)
        say("%s column %s" % (args.column, priors_line(found)))
        return 0
    if args.cmd == "store":
        rc = int(args.rc) if re.fullmatch(r"-?\d+", args.rc) else -1
        dest = store(args.out, args.column, rc)
        print(dest if dest else "column_records: %s had no bound keys: not stored" % args.out)
        return 0
    shas = dict(s.split("=", 1) for s in args.library_sha if "=" in s)
    try:
        text = map_text(args.version, args.column, shas, newest=args.newest, put=not args.no_put)
        write_map(args.out, text)
    except (OSError, ValueError, SystemExit) as e:
        # no map: the job runs with its box's priors and the tree's, as before (never an error that blocks a job)
        say("no map (%s)" % e)
        return 1
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
