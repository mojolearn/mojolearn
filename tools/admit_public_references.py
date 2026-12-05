#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ADMIT THE PUBLIC TAPE AND ENDPOINT REFERENCES at identity-admit (lane admit-tamper-owed, 2026-12-02).

`verify --tamper-test` (the admission's SELFTEST) runs the public checks against two references shipped in the
wheel: `mojolearn/_verification_light_reference.py` (the tape) and `mojolearn/_verification_api_reference.py` (the
endpoints). Each fingerprints the fixture source it was captured from, so a fixture change makes it stale on every
device and the self-test reads OWED ("reference fixture source is stale", "endpoint fixtures changed; current
reference is stale"). No release step recorded them (the last were 0.8.63 / 0.8.67.dev0); 0.9.0's admission refused
on exactly that. This tool admits fresh ones from captures of THIS release's wheels
(tools/public_reference_capture.py: <root>/public-references/<column>/{tape,tape-cpu,endpoints,endpoints-cpu}.json):

    python3 tools/admit_public_references.py --from DIR [--from ...] --tree TREE

Fail closed, nothing weakened:
  tape       witnesses metal (apple), cuda (nvidia), hip (amd), all three required, admitted by the verifier's own
             `_verify_light_command.reference_errors` (same release, complete scope, equal bits, fixture fingerprints
             equal to TREE's); every CPU-side capture must equal the metal witness under `_verify_light.compare`
             (verify holds the CPU side to it);
  endpoints  columns cpu, metal, cuda, hip, all four required, admitted by `_verify_api_runner.admit` of TREE (the
             canonical NVIDIA capture executes every endpoint, every column equal to it, fixture sources equal to
             TREE's); every other CPU-side capture must equal the admitted CPU column on the endpoints both executed.
  card       (lane verify-ships, 2026-12-02) the pinned k-means stage card `verify --emit-reference` writes, from the
             apple, nvidia and amd columns, all three required: each an identical-mode card with provenance and no
             FILL-IN token, the three at ONE known commit and profile, and the nvidia and amd cards IDENTICAL to the
             apple one under TREE's comparator (tools/identity_trace_diff.py, the one `install-reference` uses). The
             apple card is written to mojolearn/reference_cards/kmeans.identical.fp32.v1.card with the two
             confirmations appended, replacing the placeholder; the repack ships it.
  Two captures of one column must agree too. A missing column leaves that reference OWED (nothing written, exit 3,
  the self-test then still reads OWED); a disagreement is a bug to fix in code: exit 1, nothing written.
TREE's modules are loaded by path under a bare package stub (no bindings: admission is a pure function of the
captures). Called by tools/release_identity_wheels.py admit_records BEFORE tools/admit_identity_columns.sh, so its
SELFTEST reads the admitted references; the paths are committed with the admission and repacked into the wheels.
"""
import argparse
import importlib
import importlib.util
import json
import sys
import textwrap
import base64
import zlib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = Path("bindings") / "mojolearn"
TAPE_FILE = PACKAGE / "_verification_light_reference.py"
API_FILE = PACKAGE / "_verification_api_reference.py"
CARD_FILE = PACKAGE / "reference_cards" / "kmeans.identical.fp32.v1.card"
#: what `python -m mojolearn verify` refuses a card for (bindings/mojolearn/_verify.py PLACEHOLDER_TOKEN)
PLACEHOLDER_TOKEN = "FILL-IN"
CARD_KEYS = ("profile", "produced-at", "commit", "numeric-mode", "host", "device", "mojolearn-version")
#: column -> the vendor key of the GPU-side captures
VENDOR = dict(apple="metal", nvidia="cuda", amd="hip")
COLUMN_ORDER = ("cpu", "nvidia", "amd", "apple")


class AdmitError(RuntimeError):
    pass


class Owed(RuntimeError):
    pass


def tree_modules(tree):
    """(light, light_command, api_runner) of TREE, under a bare `mojolearn` package stub."""
    package = Path(tree) / PACKAGE
    existing = sys.modules.get("mojolearn")
    if existing is None:
        stub = ModuleType("mojolearn")
        stub.__path__ = [str(package)]
        sys.modules["mojolearn"] = stub
    elif [str(package)] != list(getattr(existing, "__path__", [])):
        raise AdmitError("a different mojolearn package is already loaded in this process: %s" % existing)
    return (importlib.import_module("mojolearn._verify_light"),
            importlib.import_module("mojolearn._verify_light_command"),
            importlib.import_module("mojolearn._verify_api_runner"))


def all_captures(dirs):
    """{name: {column: [(path, report), ...]}} for every <...>/public-references/<column>/<name>.json under DIRS
    (copies inside a staged evidence part left out)."""
    out = {}
    for d in dirs:
        for path in sorted(Path(d).rglob("public-references/*/*.json")):
            if path.name == "capture.json" or "evidence" in path.relative_to(d).parts:
                continue
            column = path.parent.name
            if column not in COLUMN_ORDER:
                continue
            out.setdefault(path.stem, {}).setdefault(column, []).append((path, json.loads(path.read_text())))
    return out


def _same(rows, differ, what):
    """The first report of ROWS; every other must not differ from it."""
    first_path, first = rows[0]
    for path, report in rows[1:]:
        words = differ(report, first)
        if words:
            raise AdmitError("%s: two captures differ (%s vs %s: %s); a mismatch is a bug to fix in code, nothing is "
                             "admitted" % (what, path, first_path, "; ".join(words[:3])))
    return first


def admit_tape(caps, light, command):
    gpu = caps.get("tape", {})
    missing = sorted(c for c in VENDOR if c not in gpu)
    if missing:
        raise Owed("tape: no capture of the %s column(s)" % ", ".join(missing))
    witnesses = {VENDOR[c]: _same(gpu[c], light.compare, "tape " + c) for c in VENDOR}
    data = dict(witnesses=witnesses)
    errors = command.reference_errors(data, light)
    if errors:
        raise AdmitError("tape: " + "; ".join(errors[:5]))
    for column, rows in sorted(caps.get("tape-cpu", {}).items()):
        for path, report in rows:
            errors = light.compare(report, witnesses["metal"])
            if errors:
                raise AdmitError("tape: the CPU side on the %s column differs from the metal witness (%s: %s)"
                                 % (column, path, "; ".join(errors[:3])))
    return data


def _api_differ(api):
    def differ(a, b):
        both = sorted(e for e in set(a.get("endpoints", {})) & set(b.get("endpoints", {}))
                      if a["endpoints"][e].get("status") == "captured" and b["endpoints"][e].get("status") == "captured")
        return api.differences(dict(a, expected=both, pending=[]), dict(b, expected=both))
    return differ


def current_only(caps, api, say=print):
    """CAPS without the endpoint captures of OTHER fixture bytes than TREE's (their `sources` differ from
    `_verify_api_runner.sources()`): a capture of an earlier fixture is no evidence for this tree and `api.admit` would
    refuse it anyway (lane verify-getstate-timing, 2026-12-02: 0.9.0's first captures, of the `__getstate__` fixture
    that captured fit_loop_'s wall seconds, stay beside the new ones). Each one set aside is said; a column left
    with none is OWED, so nothing is admitted from fewer columns."""
    current = api.sources()
    out = dict(caps)
    for name in ("endpoints", "endpoints-cpu"):
        kept = {}
        for column, rows in (caps.get(name) or {}).items():
            fresh = [(p, r) for p, r in rows if r.get("sources") == current]
            for p, _ in rows:
                if all(p is not q for q, _ in fresh):
                    say("admit-public: set aside %s (captured from other fixture sources than the tree's)" % p)
            if fresh:
                kept[column] = fresh
        out[name] = kept
    return out


def admit_endpoints(caps, api):
    differ = _api_differ(api)
    gpu, cpu = caps.get("endpoints", {}), caps.get("endpoints-cpu", {})
    missing = sorted(c for c in VENDOR if c not in gpu) + ([] if cpu else ["cpu (any CPU side)"])
    if missing:
        raise Owed("endpoints: no capture of the %s column(s)" % ", ".join(missing))
    columns = {VENDOR[c]: _same(gpu[c], differ, "endpoints " + c) for c in VENDOR}
    # the CPU column: the CPU-only installation's capture when there is one (it runs the installation-side
    # endpoints too), else the first GPU box's CPU side; every other CPU side must agree with it
    order = sorted(cpu, key=lambda c: COLUMN_ORDER.index(c))
    cpu_rows = [row for c in order for row in cpu[c]]
    columns["cpu"] = cpu_rows[0][1]
    for path, report in cpu_rows[1:]:
        words = differ(report, columns["cpu"])
        if words:
            raise AdmitError("endpoints: two CPU-side captures differ (%s vs %s: %s); a mismatch is a bug to fix in "
                             "code, nothing is admitted" % (path, cpu_rows[0][0], "; ".join(words[:3])))
    try:
        return api.admit(columns)
    except ValueError as exc:
        raise AdmitError("endpoints: " + str(exc)[:600])


def card_fields(text):
    """({key: value} of the `# key: value` comment lines, record lines) of one card (the parse of
    bindings/mojolearn/_verify.py parse_card_comments)."""
    kv, records = {}, []
    for ln in text.split("\n"):
        if ln.startswith("#"):
            key, sep, value = ln[1:].strip().partition(":")
            if sep and key.strip() and " " not in key.strip():
                kv[key.strip()] = value.strip()
        elif ln.strip():
            records.append(ln)
    return kv, records


def admit_card(caps, tree):
    """The admitted card text from the apple, nvidia and amd captures (Owed when a column is missing, AdmitError on any
    refusal or disagreement)."""
    import contextlib
    import io
    import tempfile
    rows = caps.get("card", {})
    missing = sorted(c for c in VENDOR if c not in rows)
    if missing:
        raise Owed("card: no capture of the %s column(s)" % ", ".join(missing))
    cards = {}
    for column in VENDOR:
        for path, report in rows[column]:
            text = report.get("text") or ""
            if report.get("rc") != 0 or not text:
                raise AdmitError("card: the %s capture did not write a card (%s, rc %s)" % (column, path, report.get("rc")))
            if PLACEHOLDER_TOKEN in text:
                raise AdmitError("card: the %s capture carries the placeholder token (%s)" % (column, path))
            kv, records = card_fields(text)
            absent = [k for k in CARD_KEYS if not kv.get(k)]
            if absent or kv["numeric-mode"] != "identical" or not records or kv["commit"].startswith("unknown"):
                raise AdmitError("card: the %s capture %s is not an identical-mode card with provenance and records "
                                 "(missing %s, numeric-mode %s)" % (column, path, absent, kv.get("numeric-mode")))
            if column in cards and card_fields(cards[column])[1] != records:
                raise AdmitError("card: two captures of the %s column differ (%s); a mismatch is a bug to fix in code"
                                 % (column, path))
            cards.setdefault(column, text)
    fields = {c: card_fields(t)[0] for c, t in cards.items()}
    for key in ("commit", "profile"):
        values = {c: f[key] for c, f in fields.items()}
        if len(set(values.values())) != 1:
            raise AdmitError("card: the columns' %s lines differ (%s): the three cards must come from one program"
                             % (key, values))
    spec = importlib.util.spec_from_file_location("_admit_card_differ", str(Path(tree) / "tools" / "identity_trace_diff.py"))
    differ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(differ)
    work = Path(tempfile.mkdtemp(prefix="admit-card-"))
    for column, text in cards.items():
        (work / (column + ".card")).write_text(text)
    footer = []
    for column in ("nvidia", "amd"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = differ.run([str(work / "apple.card"), str(work / (column + ".card")),
                             "--labels", "APPLE," + column.upper(), "--no-verify-dumps"])
        if rc != 0:
            raise AdmitError("card: the %s card is not IDENTICAL to the apple card (differ exit %s): %s; a mismatch is "
                             "a bug to fix in code, nothing is admitted" % (column, rc, out.getvalue()[-600:]))
        f = fields[column]
        footer += ["#", "# confirmed-at: %s" % f["produced-at"], "# confirmed-on-device: %s" % f["device"],
                   "# confirmed-on-host: %s" % f["host"], "# confirmed-commit: %s" % f["commit"],
                   "# confirmed-with: tools/identity_trace_diff.py (the admission tree's)",
                   "# confirmed-result: IDENTICAL over %d stages" % len(card_fields(cards["apple"])[1])]
    footer.append("# installed-by: tools/admit_public_references.py at identity-admit (the release's one run)")
    text = cards["apple"] if cards["apple"].endswith("\n") else cards["apple"] + "\n"
    return text + "\n".join(footer) + "\n"


def write_card(path, text):
    path.write_text(text)


def write_tape(path, data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    path.write_text('"""Generated by tools/light_verifier_reference.py; eight fixtures only."""\n'
                    'import json as _json\nDATA = _json.loads(' + repr(payload) + ')\n')


def write_endpoints(path, data):
    payload = base64.b85encode(zlib.compress(json.dumps(data, sort_keys=True, separators=(",", ":")).encode(), 9)).decode()
    chunks = "\n".join("    " + repr(s) for s in textwrap.wrap(payload, 100, break_on_hyphens=False, drop_whitespace=False))
    path.write_text('"""Generated endpoint reference; DATA records the actual validated vendors."""\n'
                    'import base64 as _base64\nimport json as _json\nimport zlib as _zlib\n'
                    '_PAYLOAD = (\n' + chunks + '\n)\n'
                    'DATA = _json.loads(_zlib.decompress(_base64.b85decode(_PAYLOAD)))\ndel _PAYLOAD\n')


def admit(dirs, tree=ROOT, say=print):
    """Write every complete reference into TREE: (written relative paths, owed reasons). AdmitError on a mismatch
    (nothing written)."""
    tree = Path(tree)
    light, command, api = tree_modules(tree)
    caps = current_only(all_captures(dirs), api, say)
    staged, owed = [], []
    for rel, build, writer in ((TAPE_FILE, lambda: admit_tape(caps, light, command), write_tape),
                               (API_FILE, lambda: admit_endpoints(caps, api), write_endpoints),
                               (CARD_FILE, lambda: admit_card(caps, tree), write_card)):
        try:
            staged.append((rel, build(), writer))
        except Owed as exc:
            owed.append(str(exc))
    for rel, data, writer in staged:   # written only once both decided: a refusal writes nothing
        writer(tree / rel, data)
        say("admit-public: %s admitted" % rel)
    return [str(rel) for rel, _, _ in staged], owed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="dirs", action="append", required=True)
    ap.add_argument("--tree", default=str(ROOT))
    a = ap.parse_args(argv)
    try:
        paths, owed = admit(a.dirs, a.tree)
    except AdmitError as exc:
        print("admit-public: REFUSED %s" % exc, file=sys.stderr)
        return 1
    for reason in owed:
        print("ADMIT-PUBLIC-OWED %s" % reason)
    print("ADMIT-PUBLIC-NEXT %s" % ",".join(paths))
    return 3 if owed else 0


if __name__ == "__main__":
    sys.exit(main())
