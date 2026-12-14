#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RELEASE EVIDENCE SET: one committed copy, overwritten by every release (Andrew 2026-11-06).

The verdict-bearing records of a release are kept as evidence in git, as ONE set at ONE fixed path, EVIDENCE_DIR.
Each release's `record` step (tools/release_capi.py step_record; tools/release.py's step_record while its old graph
exists) deletes the previous set and writes its own, then commits it; the release tag v<version> points at that
commit, so an older release's evidence is `git show v<version>:bench/results/release_evidence/manifest.json` (or any
file of the set). No dated directory per release: the dated records releases up to 0.8.65 wrote under
bench/results/release_verification/ stay in git history, and provenance_history() reads them through git.

WHAT GOES IN (lane verify-in-core, sub-lane R3, 2026-12-08; Andrew: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ...
DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only code is not used", "Verify once, before the
release"): the CORE RECORDS of the release's one verification and nothing of the old gates:

  core-verify/<column>.json.gz   each column's core verify evidence document (format
                                 mojolearn.core-verify-evidence.v1: tools/ops/core_verify_column.sh's core-verify.json;
                                 the CPU column's from the release build's core-verify/cpu/), gzipped
                                 byte for byte; its manifest row keeps the sha256 of the original bytes, the one the
                                 admission recorded. Columns: cpu, metal, cuda, ptx, hip.
  core-verify/<column>.record.json.gz   (optional; lane changed-only) the column's record (tools/release_changed.py
                                 pack: its passed units' documents and its keys when they were bound to the bytes that
                                 ran): the next release's column takes a unit unchanged against it
  core-verify/admit.json         the admission (tools/ops/core_verify_admit.py, mojolearn.core-verify-admit.v1)
  core-verify/ledger.json        the ledger over those records (tools/release_core_columns.py ledger)
  core-verify/references.json    a summary of the references the frozen source compiled into every library
                                 (core/verify_references.json: its lanes, how they were recorded, its sha256)
  core-verify/admitted.json      tools/release.py identity-admit's admitted record, when there is one (optional)
  steps.json                     every step of this release and its recorded result
  audit.json, SHA256SUMS         tools/ops/capi_wheel.py audit and the candidate's wheel sums (optional)
  publish/published-check.json   tools/ops/capi_wheel.py published's report, when it is here (optional)
  release-provenance.json, alpha-manifest-<platform>.json, file-admission-<platform>.json   staged by the record
                                 step that writes them (optional)

REMOVED (sub-lane R3, 2026-12-08; recoverable at this lane's parent of the change): the old gates' items
(gates/<vendor>/runtime-report.json, gate-smoke.json, check-units.json, shardcheck.json, measuresmoke.json,
autograd-smoke.json, adapter-smoke.json, job-status.json, box-facts.json, gates/apple/*, gates/cpu/checks.json), the
old identity table's items (identity/at-freeze.json, table-summary.json, <vendor>/apple/cpu-identity-wheels.json),
the old package's records (binding-identities.json, ptx-proof/*, self-test-*, light-smoke-*), the old rehearsal and
compile summaries (checks/rehearsal.json, compile/*), the TestPyPI rehearsal, the finish line, soft-failures.json and
the published check of the old package's checker (bindings/pypi/release_published_install.py). The core verify is the
release's one verification; every one of those was a record of the old package.

FAIL CLOSED: a missing required item fails with the item's name; the core records must still pass the ledger now
(release_core_columns.ledger over the very files: every column complete, of this version, identical, exit 0; the
admission ADMITTED with each column's bytes); a copied report that names another version or source commit is stale
and fails; a file over FILE_CAP or a set over TOTAL_CAP fails; nothing is taken from the previous set. SCRUBBED:
tokens, signed URLs, IP addresses and e-mail addresses are redacted from text items; in a VERBATIM item (one another
record names by sha256: the column documents and the admission) a hit fails instead.

Serial by nature: a handful of small documents read and written once (no independent units worth a pool).

Tests: tools/test_release_evidence_set.py (no network, no box).
"""
import dataclasses
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform as _platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_core_columns as CC  # noqa: E402  (the columns and the ledger over the core records)

#: THE fixed directory (relative to the repository root); each release replaces its whole content
EVIDENCE_DIR = "bench/results/release_evidence"
#: the dated per-release records written up to 0.8.65; removed from the tree 2026-11-06, read through git only
LEGACY_DIR = "bench/results/release_verification"
#: where the three that documents still point at lived from 2026-11-25 (lane verify-home) until 2026-12-13 (lane
#: w61-evidence-latest removed them from the tree); read through git only, like LEGACY_DIR
MOVED_DIR = "verification/records/release_verification"
SCHEMA = "mojolearn.release-evidence.v2"
#: the release tag the record step puts on the commit holding the set
TAG_FORMAT = "v{version}"
#: Size caps. A column's evidence document is about 0.8 MB for ~3,000 lanes (a digest, its reference and a wall time
#: each), under 0.4 MB gzipped; five columns, the admission and the ledger make a set of about 2 MB. A single file over
#: 2 MiB or a set over 6 MiB is something large that belongs in R2.
FILE_CAP = 2 * 1024 * 1024
TOTAL_CAP = 6 * 1024 * 1024
#: the columns in the order the set lists them (tools/ops/core_verify_admit.py's words)
COLUMN_ORDER = tuple(CC.COLUMNS)


class EvidenceError(RuntimeError):
    """The evidence set cannot be written (a missing required item, a cap, a secret in a verbatim item)."""


# ------------------------------------------------------------------------------------------- the context
@dataclasses.dataclass
class Context:
    """Everything the collector reads, from the release driver (tools/release_capi.py Release.evidence_context;
    tools/release.py Release.evidence_set_context). Nothing is run."""
    version: str
    commit: str                       # the frozen source commit
    tooling_commit: str
    date: str                         # the CHANGELOG publication date (or the record's day)
    rel: Path                         # the release evidence directory of this freeze
    columns: dict = dataclasses.field(default_factory=dict)    # column (admit word or release.py name) -> evidence
    # lane changed-only: column -> its record file (tools/release_changed.py pack), what the next release reuses from
    records: dict = dataclasses.field(default_factory=dict)
    admit: Path = None                # the admission document (core_verify_admit.py --out)
    ledger: Path = None               # the ledger rows written over those records (ledger.json)
    references: Path = None           # the frozen source's core/verify_references.json (a file)
    references_ref: str = ""          # where it is committed (commit:path)
    identity_admitted: dict = None    # tools/release.py's admitted record (optional)
    staged: Path = None               # record files a record step wrote for this release (optional)
    publish: str = "pypi"
    published: list = dataclasses.field(default_factory=list)   # what was published (platforms or packages)
    wheels: dict = dataclasses.field(default_factory=dict)      # label -> wheel Path (the bytes the columns verified)
    steps: dict = dataclasses.field(default_factory=dict)       # step -> recorded {done/status, at, result/line, ...}
    audit: Path = None                # tools/ops/capi_wheel.py audit --json
    sums: Path = None                 # the candidate's SHA256SUMS
    # audit changed-only (2026-12-10): the candidate's keys bundle (release_core_columns.KEYS_BUNDLE), kept whole so its
    # sha256 (the manifest row's) is in the set: the gates took no keys whose bytes were not this file's
    keys_bundle: Path = None
    published_check: Path = None      # tools/ops/capi_wheel.py published's published-report.json
    logs: list = dataclasses.field(default_factory=list)        # log files or directories, referenced not copied
    box_tags: list = dataclasses.field(default_factory=list)
    tools: dict = dataclasses.field(default_factory=dict)


def column_paths(ctx):
    """{admit word: Path or None} of ctx.columns, in COLUMN_ORDER."""
    given = {CC.word(c): (Path(p) if p else None) for c, p in (ctx.columns or {}).items()}
    return {w: given[w] for w in COLUMN_ORDER if w in given}


# ------------------------------------------------------------------------------------------- THE ITEM TABLE
#: (dest in the set, producer step, when it is required, source).
#: dest may hold {column} (each column of ctx.columns) or {platform} (each of ctx.published).
#: when:  always    every release
#:        optional  kept when present, listed as absent otherwise
#: source: column:{column}  the column's evidence document (gzipped into the set, byte for byte)
#:         ctx:<field>      the file the context names (admit, ledger, audit, sums, published_check)
#:         staged:<name>    written by the record step itself
#:         derived:<name>   computed here from the context (see DERIVED)
ITEMS = (
    ("core-verify/{column}.json.gz", "verify-{column}", "always", "column:{column}"),
    # lane changed-only (2026-12-10): each column's record (its passed units' documents, its keys when they were bound
    # to the bytes that ran): the next release's columns take a unit unchanged against it (tools/release_changed.py
    # prior_records reads it here, at TREE_RECORDS). Optional: a column without one only makes the next release record
    # every unit of that column
    ("core-verify/{column}.record.json.gz", "verify-{column}", "optional", "record:{column}"),
    ("core-verify/admit.json", "admit", "always", "ctx:admit"),
    ("core-verify/ledger.json", "admit", "always", "ctx:ledger"),
    ("core-verify/references.json", "freeze", "always", "derived:references"),
    ("core-verify/admitted.json", "admit", "optional", "derived:admitted"),
    ("steps.json", "record", "always", "derived:steps"),
    ("audit.json", "audit", "optional", "ctx:audit"),
    ("SHA256SUMS", "candidate", "optional", "ctx:sums"),
    # audit changed-only: the candidate's keys bundle (no wheel, no SHA256SUMS line): its own sha256 is the manifest
    # row's, the one tools/release_capi.py gave the gates (CORE_KEYS_SHA256). Optional: no bundle, every unit recorded
    ("core-verify/unit-keys.json", "candidate", "optional", "ctx:keys_bundle"),
    ("publish/published-check.json", "published", "optional", "ctx:published_check"),
    ("release-provenance.json", "record", "optional", "staged:release-provenance.json"),
    ("alpha-manifest-{platform}.json", "publish-{platform}", "optional", "staged:alpha-manifest-{platform}.json"),
    ("file-admission-{platform}.json", "publish-{platform}", "optional", "staged:file-admission-{platform}.json"),
)
#: Items another record names by sha256: a secret in one fails the set, it is never edited
VERBATIM_PREFIXES = ("core-verify/admit.json", "core-verify/cpu.", "core-verify/metal.", "core-verify/cuda.",
                     "core-verify/ptx.", "core-verify/hip.", "alpha-manifest-", "file-admission-",
                     "release-provenance.json")


def expand(ctx):
    """[(dest, producer, required, source, against)] of ITEMS for this release."""
    rows = []
    for dest, producer, when, source in ITEMS:
        if source.startswith("staged:") and not ctx.staged:
            continue   # this release's record step stages nothing (tools/release_capi.py)
        if "{column}" in dest:
            keys = [("column", c) for c in column_paths(ctx)]
        elif "{platform}" in dest:
            keys = [("platform", p) for p in ctx.published]
        else:
            keys = [(None, None)]
        for key, value in keys:
            fmt = {key: value} if key else {}
            d, p, s = dest.format(**fmt), producer.format(**fmt), source.format(**fmt)
            rows.append((d, p, when == "always", s, sorted(ctx.wheels)))
    return rows


# ------------------------------------------------------------------------------------------- scrubbing
#: (kind, pattern, group to redact or 0 for the whole match)
SECRET_PATTERNS = (
    ("token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), 0),
    ("token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), 0),
    ("token", re.compile(r"\bpypi-[A-Za-z0-9_-]{30,}"), 0),
    ("token", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    ("token", re.compile(r"\brpa_[A-Za-z0-9]{20,}"), 0),
    ("token", re.compile(r"\bdop_v1_[A-Fa-f0-9]{40,}"), 0),
    ("token", re.compile(r"\bhf_[A-Za-z0-9]{30,}"), 0),
    ("token", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), 0),
    ("token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), 0),
    ("token", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), 0),
    ("token", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"), 0),
    ("token", re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{16,})"), 1),
    ("token", re.compile(r"(?i)\b[a-z_]*(?:token|secret|password|passwd|api[_-]?key|access[_-]?key)\\?[\"']?"
                         r"\s*[:=]\s*\\?[\"']?(?!\[REDACTED)([^\"'\\\s,}\]]{8,})"), 1),
    ("signed-url", re.compile(r"(?i)\bhttps?://[^\s\"'<>]+?(\?[^\s\"'<>]*?\b(?:x-amz-signature|x-amz-credential|"
                              r"x-amz-security-token|signature|sig|token|access_token|expires|se|sv|sp)=[^\s\"'<>]*)"), 1),
    ("email", re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), 0),
    ("ip", re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
                      r"(?!\.?\d)(?!\.[A-Za-z])"), 0),
    ("ip", re.compile(r"(?i)(?<![\w:])(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}(?![\w:])"), 0),
)
#: addresses that name no machine of ours: loopback and the unspecified address
HARMLESS_IP = re.compile(r"^(?:127\.\d+\.\d+\.\d+|0\.0\.0\.0)$")
#: role addresses that name no person (commit trailers that older records embed)
HARMLESS_EMAIL = frozenset({"noreply@anthropic.com", "noreply@github.com"})


def scrub_text(text):
    """(text with every secret redacted, [kinds found])."""
    found = []
    for kind, pattern, group in SECRET_PATTERNS:
        def repl(m, kind=kind, group=group):
            if kind == "ip" and HARMLESS_IP.match(m.group(0)):
                return m.group(0)
            if kind == "email" and m.group(0).lower() in HARMLESS_EMAIL:
                return m.group(0)
            found.append(kind)
            if group:
                start, end = m.span(group)
                return m.string[m.start():start] + "[REDACTED:%s]" % kind + m.string[end:m.end()]
            return "[REDACTED:%s]" % kind
        text = pattern.sub(repl, text)
    return text, found


def scan_bytes(name, data):
    """[kinds] of the secrets in DATA (a .gz is scanned decompressed)."""
    if name.endswith(".gz"):
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError):
            return ["unreadable-gzip"]
    return scrub_text(data.decode("utf-8", errors="replace"))[1]


# ------------------------------------------------------------------------------------------- reading
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return None


def home_label(path):
    """PATH with the home directory written as ~ (no user name in committed evidence)."""
    text = str(path)
    home = os.path.expanduser("~")
    return "~" + text[len(home):] if home and home != "~" and text.startswith(home) else text


def tree_digest(path):
    """(sha256 over the sorted (relative name, sha256) of every file under PATH, file count, bytes)."""
    h, count, size = hashlib.sha256(), 0, 0
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file() and not p.is_symlink()):
        h.update(("%s\0%s\n" % (f.relative_to(path).as_posix(), sha256_file(f))).encode())
        count += 1
        size += f.stat().st_size
    return h.hexdigest(), count, size


# ------------------------------------------------------------------------------------------- the core records
def core_problems(ctx):
    """[why] the core records of CTX do not pass the ledger now (release_core_columns.ledger over the very files the
    set takes: every column's document and the admission), or []. The set records a release whose one verification
    passed, never another."""
    cols = column_paths(ctx)
    if not cols:
        return ["no core verify column is given: the set records the core verify of every column"]
    if "cpu" not in cols:
        return ["the CPU column is required: every GPU column is checked against it"]
    rows = CC.ledger(ctx.version, {w: p for w, p in cols.items()}, ctx.admit, required=tuple(cols))
    ok, reasons = CC.ready(rows)
    return [] if ok else ["the core records do not pass the ledger: " + r for r in reasons]


# ------------------------------------------------------------------------------------------- derived items
def step_done(rec):
    """A recorded step that finished: tools/release.py's {done: True} or tools/release_capi.py's {status: done}."""
    return isinstance(rec, dict) and (rec.get("done") is True or rec.get("status") == "done")


def derived_steps(ctx):
    rows = {}
    for step, rec in sorted((ctx.steps or {}).items()):
        if not step_done(rec) or rec.get("commit") not in (None, ctx.commit):
            continue
        rows[step] = {k: rec.get(k) for k in ("at", "seconds", "result", "line", "tooling_commit", "platforms",
                                               "job", "tag") if k in rec}
    if not rows:
        return None
    return dict(schema="mojolearn.release-steps.v1", version=ctx.version, source_commit=ctx.commit, steps=rows)


def derived_admitted(ctx):
    doc = ctx.identity_admitted
    if not isinstance(doc, dict) or doc.get("source_commit") not in (None, ctx.commit):
        return None
    keep = ("source_commit", "commit", "recorded", "table_sha256", "at", "admission", "ledger")
    out = {k: doc.get(k) for k in keep if k in doc}
    out["columns"] = {c: {k: (r or {}).get(k) for k in ("label", "rc", "admissible", "where")}
                      for c, r in sorted((doc.get("columns") or {}).items())}
    if isinstance(out.get("admission"), dict) and out["admission"].get("path"):
        out["admission"] = dict(out["admission"], path=home_label(out["admission"]["path"]))
    return dict(schema="mojolearn.release-core-admitted.v1", version=ctx.version, **out)


def derived_references(ctx):
    """The references the frozen source compiled into every library (core/verify_references.json): how many lanes,
    how they were recorded, the file's sha256 and where it is committed. The file itself is referenced, not copied."""
    if not ctx.references or not Path(ctx.references).is_file():
        return None
    doc = read_json(ctx.references)
    if not isinstance(doc, dict) or not isinstance(doc.get("lanes"), dict):
        return None
    kinds = {}
    for lane in doc["lanes"]:
        kind = str(lane).partition(":")[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    return dict(schema="mojolearn.release-core-references.v1", version=ctx.version, source_commit=ctx.commit,
                references=dict(ref=ctx.references_ref, sha256=sha256_file(ctx.references),
                                bytes=Path(ctx.references).stat().st_size),
                lanes=len(doc["lanes"]), lanes_by_kind=kinds, recorded=doc.get("recorded"))


DERIVED = {"steps": derived_steps, "admitted": derived_admitted, "references": derived_references}


# ------------------------------------------------------------------------------------------- collecting
def resolve(ctx, dest, source):
    """(kind, value): ('file', Path) | ('doc', dict) | ('missing', where)."""
    kind, _, name = source.partition(":")
    if kind == "derived":
        doc = DERIVED[name](ctx)
        return ("doc", doc) if doc is not None else ("missing", "derived " + name)
    if kind == "column":
        path = column_paths(ctx).get(name)
        if not path:
            return "missing", "no evidence document of the %s column" % name
    elif kind == "record":
        path = {CC.word(c): p for c, p in (ctx.records or {}).items() if p}.get(name)
        if not path:
            return "missing", "no record of the %s column" % name
        path = Path(path)
    elif kind == "ctx":
        path = getattr(ctx, name, None)
        if not path:
            return "missing", "no %s given" % name
        path = Path(path)
    elif kind == "staged":
        if not ctx.staged:
            return "missing", "nothing staged"
        path = Path(ctx.staged) / name
    else:
        raise ValueError("unknown source " + source)
    return ("file", path) if path.is_file() else ("missing", home_label(path))


def stale(ctx, doc):
    """Why a copied report names another release, or None."""
    if not isinstance(doc, dict):
        return None
    v = doc.get("version")
    if v is None:
        v = (doc.get("provenance") or {}).get("version") if isinstance(doc.get("provenance"), dict) else None
    if isinstance(v, str) and re.fullmatch(r"\d+(\.\d+)+", v) and v != ctx.version:
        return "it is for version %s, not %s" % (v, ctx.version)
    for key in ("source_commit", "commit"):
        c = doc.get(key)
        if isinstance(c, str) and re.fullmatch(r"[0-9a-f]{40}", c) and c != ctx.commit:
            return "its %s is %s, not the frozen %s" % (key, c[:12], ctx.commit[:12])
    return None


def collect(ctx, root=ROOT):
    """(entries, missing_required, missing_optional, problems). An entry is
    dict(dest, producer, required, against, data (bytes), source, source_sha256, redactions)."""
    fixed = (Path(root) / EVIDENCE_DIR).resolve()
    entries, missing, absent, problems = [], [], [], list(core_problems(ctx))
    for dest, producer, required, source, wheels in expand(ctx):
        kind, value = resolve(ctx, dest, source)
        if kind == "missing":
            (missing if required else absent).append(dict(path=dest, producer=producer, looked_for=value))
            continue
        verbatim = dest.startswith(VERBATIM_PREFIXES)
        if kind == "file":
            path = value.resolve()
            if path == fixed or fixed in path.parents:
                problems.append("%s: its source %s is inside the previous evidence set; nothing is carried over"
                                % (dest, value))
                continue
            data = path.read_bytes()
            doc_for_stale = None
            if source.startswith("record:"):
                # a record file is gzipped already: its JSON is the item (gzipped again below, mtime 0); it is of this
                # release when its keys' version is this version
                try:
                    data = gzip.decompress(data)
                    doc_for_stale = {"version": ((json.loads(data) or {}).get("keys") or {}).get("version")}
                except (OSError, EOFError, ValueError) as e:
                    problems.append("%s (from %s) is not a readable record: %s" % (dest, home_label(value), e))
                    continue
            src, src_sha = home_label(value), sha256_bytes(data)
            if not source.startswith("staged:") and (dest.endswith(".json") or dest.endswith(".json.gz")):
                why = stale(ctx, doc_for_stale if source.startswith("record:") else read_json(path))
                if why:
                    problems.append("%s (from %s) is stale: %s" % (dest, src, why))
                    continue
        else:
            data = (json.dumps(value, indent=1, sort_keys=True, default=str) + "\n").encode()
            src, src_sha = "derived", None
        redactions = []
        if dest.endswith(".gz"):
            # a column's evidence document, gzipped byte for byte (mtime 0: the same document, the same bytes)
            found = scan_bytes(dest[:-3], data)
            if found:
                problems.append("%s holds %s; a verbatim item is never edited" % (dest, ", ".join(sorted(set(found)))))
                continue
            data = gzip.compress(data, mtime=0)
        else:
            text, redactions = scrub_text(data.decode("utf-8", errors="replace"))
            if redactions and verbatim:
                problems.append("%s holds %s; a verbatim item is never edited" % (dest, ", ".join(sorted(set(redactions)))))
                continue
            if redactions:
                data = text.encode()
        if len(data) > FILE_CAP:
            problems.append("%s is %d bytes, over the %d-byte cap per file: keep it in R2 or ~/mojolearn-evidence and "
                            "reference it" % (dest, len(data), FILE_CAP))
            continue
        entries.append(dict(dest=dest, producer=producer, required=required, against=wheels, data=data,
                            source=src, source_sha256=src_sha, redactions=len(redactions)))
    return entries, missing, absent, problems


def references(ctx):
    """What stays out of git, named by path (or R2 tag) and sha256."""
    refs = []

    def add_file(what, path):
        p = Path(path)
        if p.is_file():
            refs.append(dict(what=what, path=home_label(p), sha256=sha256_file(p), bytes=p.stat().st_size))

    def add_tree(what, path):
        p = Path(path)
        if p.is_dir():
            digest, count, size = tree_digest(p)
            refs.append(dict(what=what, path=home_label(p), tree_sha256=digest, files=count, bytes=size))

    for label, wheel in sorted(ctx.wheels.items()):
        if wheel:
            add_file("wheel " + label, wheel)
    if ctx.references and Path(ctx.references).is_file():
        p = Path(ctx.references)
        refs.append(dict(what="core verify references", ref=ctx.references_ref, sha256=sha256_file(p),
                         bytes=p.stat().st_size))
    for log in ctx.logs or []:
        p = Path(log)
        (add_tree if p.is_dir() else add_file)("log " + p.name, p)
    for tag in ctx.box_tags or []:
        refs.append(dict(what="box job results in R2", r2_tag=tag, r2_key_root="measurements/box-jobs",
                         fetch="python3 tools/box_persist.py fetch --tag " + tag))
    return refs


README = """# Release evidence

This directory holds the evidence of one Mojolearn release: the release named in `manifest.json`. Each release
replaces the whole directory, so it only ever holds one release's evidence.

It holds the machine records of the release's one verification, the core verify on every device, and no written
verdicts: a check's result is what `python -m mojolearn verify` prints when you run it.

What is here:

- `manifest.json`: the release version, the source commit the libraries and wheels were built from, every wheel's
  file name and sha256, the tools used, and for every file below its sha256 (for a gzipped document, the sha256 of
  the original bytes too), the release step that produced it and the wheels it was checked against. It also lists
  what was not copied here (logs, the wheels, the references file, box job results) by path or storage tag plus
  sha256.
- `core-verify/`: each device column's core verify evidence document (`cpu`, `metal`, `cuda`, `ptx`, `hip`; one cell
  per lane with its outcome, digest, reference and wall time, and the provenance of the library and device it ran
  on), the admission that every lane has one digest across the columns that ran it, the ledger over those records,
  and a summary of the references compiled into every library.
- `steps.json`: every step of the release and its recorded result.
- `audit.json`, `SHA256SUMS`, `publish/`: the wheel audit, the candidate's sums and the byte check of what PyPI
  serves after publishing, when they are here.

To see an earlier release's evidence, read it from that release's tag:

    git show v0.9.2:bench/results/release_evidence/manifest.json
    git ls-tree -r --name-only v0.9.2 -- bench/results/release_evidence/

Releases up to 0.8.65 kept one dated directory each under `bench/results/release_verification/`; those are in git
history.
"""


def write_set(ctx, root=ROOT):
    """Delete the previous set and write this release's. Returns the manifest. Raises EvidenceError naming every
    missing required item, every failing core record, every cap or secret problem, before anything is deleted."""
    entries, missing, absent, problems = collect(ctx, root)
    errors = ["missing required evidence %s (step %s; looked for %s)" % (m["path"], m["producer"], m["looked_for"])
              for m in missing] + problems
    total = sum(len(e["data"]) for e in entries)
    if total > TOTAL_CAP:
        errors.append("the set is %d bytes, over the %d-byte cap" % (total, TOTAL_CAP))
    if errors:
        raise EvidenceError("release evidence for %s not written: %s" % (ctx.version, "; ".join(errors)))
    wheels = []
    for label, wheel in sorted(ctx.wheels.items()):
        if wheel and Path(wheel).is_file():
            wheels.append(dict(platform=label, file=Path(wheel).name, sha256=sha256_file(wheel),
                               published=label in ctx.published))
    by_label = {w["platform"]: w for w in wheels}
    readme = README.encode()
    refs = references(ctx)
    items = [dict(path="README.md", sha256=sha256_bytes(readme), bytes=len(readme), producer="record",
                  required=True, source="tools/release_evidence_set.py", against=[])]
    for e in entries:
        items.append(dict(path=e["dest"], sha256=sha256_bytes(e["data"]), bytes=len(e["data"]), producer=e["producer"],
                          required=e["required"], source=e["source"], source_sha256=e["source_sha256"],
                          redactions=e["redactions"],
                          against=[dict(platform=p, file=by_label[p]["file"], sha256=by_label[p]["sha256"])
                                   for p in e["against"] if p in by_label]))
    tools = dict(python=_platform.python_version(), system=_platform.system(), machine=_platform.machine(),
                 release_evidence_py_sha256=sha256_file(__file__), **(ctx.tools or {}))
    manifest = dict(schema=SCHEMA, release=dict(version=ctx.version, source_commit=ctx.commit,
                                                tooling_commit=ctx.tooling_commit, date=ctx.date,
                                                written_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                tag=TAG_FORMAT.format(version=ctx.version)),
                    columns=list(column_paths(ctx)), wheels=wheels, tools=tools,
                    caps=dict(file_bytes=FILE_CAP, total_bytes=TOTAL_CAP), items=items, absent_optional=absent,
                    references=refs)
    mdata = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
    mtext, found = scrub_text(mdata.decode())
    if found:
        mdata = mtext.encode()
    if len(mdata) > FILE_CAP or total + len(mdata) + len(readme) > TOTAL_CAP:
        raise EvidenceError("release evidence for %s not written: the manifest takes the set over its caps" % ctx.version)
    fixed = Path(root) / EVIDENCE_DIR
    tmp = fixed.parent / (".release_evidence.new-%d" % os.getpid())
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        (tmp / "README.md").write_bytes(readme)
        for e in entries:
            out = tmp / e["dest"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(e["data"])
        (tmp / "manifest.json").write_bytes(mdata)
        leaks = audit(tmp)
        if leaks:
            raise EvidenceError("release evidence for %s not written: %s" % (ctx.version, "; ".join(leaks)))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    # THE REPLACEMENT: the previous set goes as a whole, then this one takes its place
    if fixed.exists():
        shutil.rmtree(fixed)
    tmp.rename(fixed)
    for stray in fixed.parent.glob(".release_evidence.new-*"):
        shutil.rmtree(stray, ignore_errors=True)
    return manifest


def audit(directory):
    """[problems] of a written set: a secret anywhere outside a redaction mark, a file over the cap, the total over
    the cap, a file the manifest does not list or whose sha256 differs, a gzipped column document whose original
    bytes are not the sha256 the manifest records."""
    d = Path(directory)
    problems, total = [], 0
    manifest = read_json(d / "manifest.json")
    items = {i["path"]: i for i in (manifest or {}).get("items", [])} if isinstance(manifest, dict) else None
    if items is None:
        problems.append("no manifest.json")
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        name = f.relative_to(d).as_posix()
        data = f.read_bytes()
        total += len(data)
        if len(data) > FILE_CAP:
            problems.append("%s is over the per-file cap" % name)
        found = scan_bytes(name, data)
        if found:
            problems.append("%s holds %s" % (name, ", ".join(sorted(set(found)))))
        if items is not None and name != "manifest.json":
            if name not in items:
                problems.append("%s is not in the manifest" % name)
            elif items[name]["sha256"] != sha256_bytes(data):
                problems.append("%s does not match its manifest sha256" % name)
            elif name.endswith(".gz") and items[name].get("source_sha256"):
                try:
                    if sha256_bytes(gzip.decompress(data)) != items[name]["source_sha256"]:
                        problems.append("%s does not hold the bytes its manifest names" % name)
                except (OSError, EOFError):
                    problems.append("%s is not a readable gzip" % name)
    if items is not None:
        for name in sorted(set(items) - {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()}):
            problems.append("%s is in the manifest but not in the set" % name)
    if total > TOTAL_CAP:
        problems.append("the set is over the total cap")
    return problems


# ------------------------------------------------------------------------------------------- readers
def current_dir(root=ROOT):
    """The current set's directory in the working tree, or None when it holds no release record yet."""
    fixed = Path(root) / EVIDENCE_DIR
    return fixed if (fixed / "release-provenance.json").is_file() or (fixed / "manifest.json").is_file() else None


def provenance_history(root, revision, limit=200):
    """[(version, source_commit)] of every release-provenance.json reachable at REVISION, read THROUGH GIT (never
    the working tree): the current set at REVISION and its earlier versions (each release overwrote it), then the
    dated records releases up to 0.8.65 committed under LEGACY_DIR (removed from the tree 2026-11-06; read from
    the last commit that held them; three were under MOVED_DIR from 2026-11-25 until they too were removed from the
    tree on 2026-12-13, lane w61-evidence-latest; each removal reads as a deletion under its directory, so the
    deleting commit's parent is read)."""
    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout if p.returncode == 0 else ""

    path = EVIDENCE_DIR + "/release-provenance.json"
    seen, out = set(), []

    def take(text):
        try:
            doc = json.loads(text)
        except ValueError:
            return
        if (isinstance(doc, dict) and doc.get("schema") == "mojolearn.release-provenance.v1"
                and isinstance(doc.get("version"), str) and isinstance(doc.get("source_commit"), str)):
            key = (doc["version"], doc["source_commit"])
            if key not in seen:
                seen.add(key)
                out.append(key)

    for commit in git("log", "--format=%H", "-n", str(limit), revision, "--", path).split():
        take(git("show", "%s:%s" % (commit, path)))
    points = [revision] + [c + "^" for c in git("log", "--diff-filter=D", "--format=%H", revision, "--",
                                                 LEGACY_DIR + "/", MOVED_DIR + "/").split()]
    for at in points:
        for p in git("ls-tree", "-r", "--name-only", at, LEGACY_DIR + "/", MOVED_DIR + "/").splitlines():
            if p.endswith("/release-provenance.json"):
                take(git("show", "%s:%s" % (at, p)))
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="check a written set: manifest hashes, caps, no secrets")
    a.add_argument("dir", nargs="?", default=str(ROOT / EVIDENCE_DIR))
    sub.add_parser("items", help="print the item table (required vs optional)")
    args = ap.parse_args(argv)
    if args.cmd == "audit":
        problems = audit(args.dir)
        for p in problems:
            print("PROBLEM " + p)
        print("release-evidence audit: %s" % ("OK" if not problems else "%d problem(s)" % len(problems)))
        return 1 if problems else 0
    for dest, producer, when, source in ITEMS:
        print("%-42s %-20s %-9s %s" % (dest, producer, when, source))
    return 0


if __name__ == "__main__":
    sys.exit(main())
