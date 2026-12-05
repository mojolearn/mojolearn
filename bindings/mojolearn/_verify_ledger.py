"""The identity ledger shipped beside the reference table: which admitted records the table's cells come from.

`mojolearn/verify_reference/ledger.json` is written by the release at identity-admit (tools/identity_ledger.py), in
the same commit as the admitted table, and repacked into the wheels with it. One compact row per record of the
table: the column (the device label it was recorded on), the device class, the commit it was made at, its file,
its sha256, the lanes whose cells it backs and how the release admitted it (`run`: recorded by this release's one
identity run; `content-key`: taken by its content key from a record of the same bytes; `kept`: a row an earlier
admission made, kept because its lanes did not change). The full records and the identity-run logs are too large for
the wheel; the ledger says where they are (the admission branch and R2).

`verify` reads it before it compares anything against the shipped table: every record a cell points at must be in
the ledger with the same sha256, and the table must be the one the ledger was written for. Anything else refuses
(exit 5, NO REFERENCE): a table the ledger does not cover is a table nobody admitted. `verify --report` prints it.
Pure standard library; no binding is loaded.
"""
import hashlib
import json
import os

FORMAT = "mojolearn.identity-ledger.v1"
LEDGER_NAME = "ledger.json"
ADMITTED_BY = ("run", "content-key", "kept")
_MAX_ERRORS = 10


class LedgerError(Exception):
    """The ledger is missing, unreadable or does not cover the table. Maps to exit 5."""


def ledger_path(pkg_dir=None):
    pkg_dir = pkg_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(pkg_dir, "verify_reference", LEDGER_NAME)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path=None):
    path = path or ledger_path()
    if not os.path.isfile(path):
        raise LedgerError(f"no identity ledger at {path}: this install cannot show which records its reference "
                          "table was admitted from")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        raise LedgerError(f"the identity ledger at {path} is unreadable: {exc}")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("records"), list):
        raise LedgerError(f"the identity ledger at {path} is not {FORMAT}")
    return doc


def record_key(rec):
    return f"{rec['dir']}/{rec['file']}"


def _col_index(ref):
    return ref if isinstance(ref, int) else ref[0]


def lanes_by_record(table):
    """{record index: sorted lanes whose cells point at it}."""
    out = {}
    for key, cell in table.get("cells", {}).items():
        lane = key.split("/", 1)[0]
        for ent in cell.values():
            if not isinstance(ent, dict):
                continue
            for ref in (ent.get("cols") or {}).values():
                out.setdefault(_col_index(ref), set()).add(lane)
    return {i: sorted(v) for i, v in out.items()}


def ledger_records(table, admitted_by=None):
    """The ledger's record rows for TABLE. ADMITTED_BY: {sha256: 'run' | 'content-key'}; any other record is 'kept'."""
    admitted_by = admitted_by or {}
    lanes = lanes_by_record(table)
    rows = []
    for i, rec in enumerate(table["records"]):
        rows.append(dict(column=rec.get("vendor"), **{"class": rec.get("class")}, commit=rec.get("commit"),
                         file=record_key(rec), sha256=rec.get("sha256"), lanes=lanes.get(i, []),
                         admitted_by=admitted_by.get(rec.get("sha256"), "kept")))
    return rows


def check(table_file, table, ledger):
    """The reasons the ledger does not cover TABLE (read from TABLE_FILE); [] when it does. Fail closed: a cell that
    points at a record the ledger does not name, or names with another sha256, is a reason."""
    errors = []
    want = ledger.get("table_sha256")
    got = _sha256_file(table_file)
    if want != got:
        errors.append(f"the reference table is not the one the ledger was written for (table sha256 {got[:16]}, "
                      f"ledger names {str(want)[:16]})")
    named = {}
    for row in ledger.get("records", []):
        if not isinstance(row, dict) or row.get("admitted_by") not in ADMITTED_BY:
            errors.append(f"ledger row is not a record row: {str(row)[:120]}")
            continue
        named[row.get("file")] = row.get("sha256")
    records = table.get("records", [])
    seen = set()
    for key, cell in table.get("cells", {}).items():
        for part, ent in cell.items():
            if not isinstance(ent, dict):
                continue
            for cls, ref in (ent.get("cols") or {}).items():
                idx = _col_index(ref)
                if idx in seen:
                    continue
                seen.add(idx)
                if not isinstance(idx, int) or not 0 <= idx < len(records):
                    errors.append(f"{key} {part} {cls}: points at record {idx!r}, which the table does not hold")
                    continue
                rec = records[idx]
                name = record_key(rec)
                if name not in named:
                    errors.append(f"{key} {part} {cls}: record {name} is not in the ledger")
                elif named[name] != rec.get("sha256"):
                    errors.append(f"{key} {part} {cls}: record {name} sha256 {str(rec.get('sha256'))[:16]} differs "
                                  f"from the ledger's {str(named[name])[:16]}")
                if len(errors) >= _MAX_ERRORS:
                    return errors
    return errors


def require(table_file, table, path=None):
    """Raise LedgerError unless the shipped ledger covers TABLE (the shipped table only: an explicit
    --reference-table is a maintainer's table, judged by its own admission)."""
    errors = check(table_file, table, load(path))
    if errors:
        raise LedgerError("the identity ledger does not cover the reference table: " + "; ".join(errors))


def records_by_lane(ledger):
    out = {}
    for row in ledger.get("records", []):
        brief = {k: row.get(k) for k in ("column", "class", "commit", "file", "sha256", "admitted_by")}
        for lane in row.get("lanes", []):
            out.setdefault(lane, []).append(brief)
    return out


def summary(ledger):
    return dict(release=ledger.get("release"), source_commit=ledger.get("source_commit"),
                records=len(ledger.get("records", [])), table_sha256=ledger.get("table_sha256"),
                admission=ledger.get("admission"), where=ledger.get("where"))


def format_report(ledger):
    s = summary(ledger)
    lines = [f"# identity ledger of release {s['release']} (source {s['source_commit']})",
             f"# reference table sha256 {s['table_sha256']}", f"# {s['records']} admitted records"]
    adm = ledger.get("admission") or {}
    for name, digest in sorted((adm.get("files") or {}).items()):
        lines.append(f"# admission receipt {name} sha256 {digest}")
    for platform, row in sorted((ledger.get("repack") or {}).items()):
        lines.append(f"# repack {platform}: input wheel sha256 {row.get('input_sha256')}")
    for cls, row in sorted((ledger.get("training_columns") or {}).items()):
        lines.append(f"# training column {cls}: {row.get('file')} sha256 {row.get('sha256')}")
    if s.get("where"):
        lines.append(f"# full records and logs: {s['where']}")
    lines.append("column | class | commit | admitted by | lanes | sha256 | file")
    for row in ledger.get("records", []):
        lines.append(f"{row.get('column')} | {row.get('class')} | {str(row.get('commit'))[:12]} | "
                     f"{row.get('admitted_by')} | {len(row.get('lanes', []))} | {str(row.get('sha256'))[:16]} | "
                     f"{row.get('file')}")
    return "\n".join(lines)


def cmd_report(args):
    """`python -m mojolearn verify --report`: print the shipped ledger (with --json, the document); exit 5 when this
    install ships none or it does not cover the shipped table."""
    from . import _verify_reference as vref
    try:
        doc = load()
        table_file = vref.table_path()
        require(table_file, vref.load_table(table_file))
    except (LedgerError, vref.TableError) as exc:
        print(f"NO REFERENCE: {exc}")
        return 5
    print(json.dumps(doc, indent=1, sort_keys=True) if getattr(args, "json", False) else format_report(doc))
    return 0
