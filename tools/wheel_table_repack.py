#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DATA-ONLY REPACK of a built release wheel with the admitted reference table (Andrew 2026-11-05: one
identity run per release, on the built wheels; the admitted table ships without rebuilding any binary).

    python3 tools/wheel_table_repack.py WHEEL --table TABLE.json --out DIR [--receipt FILE]

Writes DIR/<same wheel file name>: every member byte-for-byte the input's (same order, compression and
timestamps) except `mojolearn/verify_reference/table.json`, which becomes TABLE.json, and the matching line of
`*.dist-info/RECORD` (its sha256 and size). Then it reopens both wheels and checks, by sha256, that every other
member is unchanged, so no binding, payload or Python file moved, and writes a receipt
(schema mojolearn.wheel-table-repack.v1) naming the input and output wheel digests, the old and new table
digests and the digest of every native member (.so, .dylib, .metallib, .ptx, .hsaco, .cubin, .bin).
A wheel without the table (the GPU plugins) is refused: it needs no repack, its bytes ship as built.
`--member NAME=FILE` (repeatable) replaces one more existing data member the same way: the admitted reference reports
of the single-device verify commands, `mojolearn/verify_reference/extended/<profile>.json` (tools/
admit_extended_references.py), and the two generated public reference modules `mojolearn/_verification_light_reference.py`
and `mojolearn/_verification_api_reference.py` (tools/admit_public_references.py; REFERENCE_MODULES, checked to hold
data only); a NAME the wheel does not carry is refused, so nothing is ever added.
VERIFY FIXTURE MODULES (lane verify-getstate-timing, 2026-12-02; Andrew: "patch verify, repack", no refreeze): the
explicit list VERIFY_FIXTURE_MODULES names the only pure-Python verify fixture modules a repack may also replace
(`--member NAME=FILE` as above), each checked to parse and to import no binding; any other Python member is refused.
Without `--table` the table member is kept byte for byte (a verify-fixture-only repack of the frozen wheels for the
public reference captures: tools/verify_fixture_wheels.py).
THE IDENTITY LEDGER, THE TRAINING COLUMNS AND THE K-MEANS CARD (lane verify-ships, 2026-12-02): `--member` also replaces
`mojolearn/identity_columns/<record>/<class>.json` (the release's training GPU columns, tools/identity_ledger.py) and
`mojolearn/reference_cards/<name>.card` (the card tools/admit_public_references.py admits); the ledger is a
verify_reference JSON like the others. Whenever the table or the ledger is replaced, the output's ledger must cover
its table (bindings/mojolearn/_verify_ledger.py `check`, the one `verify` applies): a table the ledger does not name
record for record is refused, nothing is written.
Nothing here builds, installs or runs a lane. Tests: tools/test_wheel_table_repack.py.
"""
import argparse
import base64
import hashlib
import json
import sys
import zipfile
from pathlib import Path

SCHEMA = "mojolearn.wheel-table-repack.v1"
TABLE_MEMBER = "mojolearn/verify_reference/table.json"
LEDGER_MEMBER = "mojolearn/verify_reference/ledger.json"
ROOT = Path(__file__).resolve().parent.parent
NATIVE = (".so", ".dylib", ".metallib", ".ptx", ".hsaco", ".cubin", ".bin")
#: THE PUBLIC TAPE AND ENDPOINT REFERENCES (lane admit-tamper-owed, 2026-12-02): generated data modules
#: (tools/admit_public_references.py writes them at identity-admit), the only Python members a repack may replace.
#: Each must be exactly the generator's form: a docstring, stdlib decoding imports and one DATA dict, nothing else.
REFERENCE_MODULES = ("mojolearn/_verification_light_reference.py", "mojolearn/_verification_api_reference.py")
#: THE VERIFY FIXTURE MODULES a repack may replace (lane verify-getstate-timing, 2026-12-02): pure-Python modules of
#: `python -m mojolearn verify` that no product operation imports. Exactly the files patched after the 0.9.0 freeze:
#: _verify_api_estimators.py (the `__getstate__` endpoint output drops _digest_fields.NOT_STATE, i.e. fit_loop_'s
#: wall seconds); round 2: _verify_api_runner.py (the CPU column judged against its own witness). Never a binding,
#: a product module or a generated reference: a new entry needs the same review.
VERIFY_FIXTURE_MODULES = ("mojolearn/_verify_api_estimators.py", "mojolearn/_verify_api_runner.py")


def reference_module_data(name, data):
    """The DATA dict of one generated reference module, checked to be nothing but data (RepackError otherwise)."""
    import ast
    try:
        tree = ast.parse(data.decode())
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise RepackError("%s is not a generated reference module: %s" % (name, exc))
    allowed_imports = {"json", "base64", "zlib"}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.Import) and all(a.name in allowed_imports for a in node.names):
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("DATA", "_PAYLOAD"):
            continue
        if isinstance(node, ast.Delete) and [getattr(t, "id", None) for t in node.targets] == ["_PAYLOAD"]:
            continue
        raise RepackError("%s carries more than generated data (line %s)" % (name, getattr(node, "lineno", "?")))
    scope = {}
    exec(compile(tree, name, "exec"), scope)   # stdlib json/base64/zlib decoding of a literal only (checked above)
    if not isinstance(scope.get("DATA"), dict):
        raise RepackError("%s defines no DATA dict" % name)
    return scope["DATA"]


class RepackError(RuntimeError):
    pass


def verify_fixture_module(name, data):
    """Check one replacement verify fixture module: listed, Python that parses, and reaching the package only through
    its public names, sibling verify modules (`_verify*`, `_verification*`) and `_digest_fields`: an import of any other private module
    (a binding, a native door, a product internal) is refused."""
    import ast
    if name not in VERIFY_FIXTURE_MODULES:
        raise RepackError("%s is not a listed verify fixture module" % name)
    try:
        tree = ast.parse(data.decode())
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise RepackError("%s does not parse: %s" % (name, exc))
    allowed = ("_verify", "_verification", "_digest_fields")
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.ImportFrom) and node.level:
            mods = node.module.split(".") if node.module else [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "mojolearn":
            mods = node.module.split(".")[1:] + [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            mods = [part for a in node.names if a.name.split(".")[0] == "mojolearn" for part in a.name.split(".")[1:]]
        bad = [m for m in mods if m.startswith("_") and not m.startswith(allowed + ("__",))]   # `__version__` is public
        if bad:
            raise RepackError("%s imports %s (line %d): a verify fixture module reaches only public names and "
                              "verify modules" % (name, ", ".join(bad), node.lineno))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def ledger_problems(wheel):
    """Why WHEEL's ledger does not cover its table ([] when it does), by bindings/mojolearn/_verify_ledger.py of this
    checkout, loaded by path."""
    import importlib.util
    import tempfile
    spec = importlib.util.spec_from_file_location("_repack_ledger", str(ROOT / "bindings" / "mojolearn" / "_verify_ledger.py"))
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        if LEDGER_MEMBER not in names:
            return ["%s carries no %s" % (Path(wheel).name, LEDGER_MEMBER)]
        table_bytes, ledger_bytes = z.read(TABLE_MEMBER), z.read(LEDGER_MEMBER)
    try:
        ledger = json.loads(ledger_bytes)
    except ValueError as exc:
        return ["the ledger is unreadable: %s" % exc]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "table.json"
        path.write_bytes(table_bytes)
        return L.check(str(path), json.loads(table_bytes), ledger)


def record_hash(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def members(path):
    with zipfile.ZipFile(path) as z:
        return {i.filename: sha256(z.read(i.filename)) for i in z.infolist() if not i.filename.endswith("/")}


def new_record(text, table, extra=None):
    """RECORD with only the replaced members' lines rewritten (the table, and EXTRA {member: bytes}); every other
    line kept byte-for-byte."""
    replaced = dict(extra or {}, **{TABLE_MEMBER: table})
    out, hits = [], {name: 0 for name in replaced}
    for line in text.splitlines(keepends=True):
        name = line.split(",", 1)[0]
        if name in replaced:
            end = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            out.append("%s,%s,%d%s" % (name, record_hash(replaced[name]), len(replaced[name]), end))
            hits[name] += 1
        else:
            out.append(line)
    bad = {n: h for n, h in hits.items() if h != 1}
    if bad:
        raise RepackError("RECORD names %s" % ", ".join("%s %d time(s), not once" % kv for kv in sorted(bad.items())))
    return "".join(out)


def repack(wheel, table_path, out_dir, extra_members=None):
    """TABLE_PATH None keeps the wheel's table byte for byte (a verify-fixture-only repack)."""
    wheel, out_dir = Path(wheel), Path(out_dir)
    if table_path is not None:
        table = Path(table_path).read_bytes()
        json.loads(table)   # an unreadable table never ships
    extra = {name: Path(path).read_bytes() for name, path in (extra_members or {}).items()}
    for name, data in extra.items():
        if name in REFERENCE_MODULES:
            reference_module_data(name, data)
            continue
        if name.endswith(".py"):
            verify_fixture_module(name, data)   # refuses every Python member not listed
            continue
        if name.startswith("mojolearn/reference_cards/") and name.endswith(".card") and name.count("/") == 2:
            data.decode("utf-8")
            continue
        if name.startswith("mojolearn/identity_columns/") and name.endswith(".json") and name.count("/") == 3:
            json.loads(data)
            continue
        if not name.startswith("mojolearn/verify_reference/") or not name.endswith(".json"):
            raise RepackError("only verify reference data members are repacked, not %s" % name)
        json.loads(data)
    out = out_dir / wheel.name
    if out.resolve() == wheel.resolve():
        raise RepackError("the output would overwrite the input wheel; use another --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as src:
        infos = src.infolist()
        names = [i.filename for i in infos]
        if TABLE_MEMBER not in names:
            raise RepackError("%s carries no %s: ship it as built" % (wheel.name, TABLE_MEMBER))
        missing = sorted(set(extra) - set(names))
        if missing:
            raise RepackError("%s carries no %s (a repack replaces members, never adds one)" % (wheel.name,
                                                                                               ", ".join(missing)))
        records = [n for n in names if n.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise RepackError("%s has %d RECORD files" % (wheel.name, len(records)))
        old_table = src.read(TABLE_MEMBER)
        if table_path is None:
            table = old_table
        tmp = out.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w") as dst:
            for info in infos:
                data = src.read(info.filename)
                if info.filename == TABLE_MEMBER:
                    data = table
                elif info.filename in extra:
                    data = extra[info.filename]
                elif info.filename == records[0]:
                    data = new_record(data.decode(), table, extra).encode()
                clone = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                clone.compress_type, clone.external_attr = info.compress_type, info.external_attr
                clone.create_system, clone.comment, clone.extra = info.create_system, info.comment, info.extra
                dst.writestr(clone, data)
        tmp.replace(out)
    before, after = members(wheel), members(out)
    moved = sorted(n for n in set(before) | set(after)
                   if before.get(n) != after.get(n) and n not in (TABLE_MEMBER, records[0], *extra))
    if moved or set(before) != set(after):
        out.unlink()
        raise RepackError("a member other than the table, the named references and RECORD changed: %s"
                          % ", ".join(moved[:10]))
    if after[TABLE_MEMBER] != sha256(table) or any(after[n] != sha256(d) for n, d in extra.items()):
        out.unlink()
        raise RepackError("the repacked table or a reference is not the admitted one")
    if table_path is not None or LEDGER_MEMBER in extra:
        problems = ledger_problems(out)
        if problems:
            out.unlink()
            raise RepackError("the identity ledger does not cover the repacked table: %s" % "; ".join(problems[:5]))
    return dict(schema=SCHEMA, input=dict(file=wheel.name, path=str(wheel.resolve()), sha256=sha256(wheel.read_bytes())),
                output=dict(file=out.name, path=str(out), sha256=sha256(out.read_bytes())),
                table=dict(member=TABLE_MEMBER, old_sha256=sha256(old_table), new_sha256=sha256(table),
                           source=str(Path(table_path).resolve()) if table_path is not None else "kept as built"),
                references={n: dict(old_sha256=before[n], new_sha256=sha256(d)) for n, d in sorted(extra.items())},
                unchanged_members=len(before) - 2 - len(extra),
                native_members={n: d for n, d in sorted(before.items()) if n.endswith(NATIVE)})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("wheel")
    ap.add_argument("--table", default=None, help="the admitted table (omitted: the wheel's table is kept as built)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt", default="")
    ap.add_argument("--member", action="append", default=[], metavar="NAME=FILE",
                    help="also replace this existing verify reference, ledger, training column, reference card or "
                         "listed verify fixture member (repeatable)")
    a = ap.parse_args(argv)
    try:
        doc = repack(a.wheel, a.table, a.out, dict(m.split("=", 1) for m in a.member))
    except (RepackError, OSError, ValueError, zipfile.BadZipFile) as exc:
        print("wheel_table_repack: REFUSED %s" % exc, file=sys.stderr)
        return 1
    receipt = Path(a.receipt or (Path(a.out) / (Path(a.wheel).name + ".repack.json")))
    receipt.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print("REPACKED %s table %s -> %s, %d member(s) unchanged (%d native); receipt %s" % (
        doc["output"]["file"], doc["table"]["old_sha256"][:12], doc["table"]["new_sha256"][:12],
        doc["unchanged_members"], len(doc["native_members"]), receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
