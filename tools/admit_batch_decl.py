# SPDX-License-Identifier: Apache-2.0
"""THE BATCH DECLARATION AT THE ADMISSION (lane admit-batch-decl, 2026-12-02; release 0.9.0 was blocked on it).

A lane with no batch declaration in the harness (tools/identity_break.py BATCH) records its batch part as
`n/a:UNDECLARED` on every column, and the verifier's table build takes that value as no value at all
(bindings/mojolearn/_verify_reference.py `_SKIPPED_NA`), so the scoped admission refused the lane:
`REFUSED: fn-rankdata/base: missing parts ['batch']` (15 lanes of 87d64a5ac85b had none). Declaring the lane's batch
as an `n/a:<reason>` sentence computes nothing (recording the lane again would write that sentence and nothing else),
so the admission takes the recorded `n/a:UNDECLARED` as the lane's CURRENT declaration when, and only when:

  * the harness at the ADMITTING TOOLING commit declares the lane's batch as a plain `n/a:` string (no callable),
  * and every admitted column of the cell part carries `n/a:UNDECLARED` (or already that very sentence).

The admitted cell's batch part is then the declared sentence (no reference bits) and the build prints
`BATCH-DECL <lane>: n/a:UNDECLARED admitted as <declared text>`. A callable declaration, a column that carries anything
else (a hash, another sentence) or no declaration is refused exactly as before: nothing is rewritten and the table
build reports the part missing, or this tool refuses the cell by name.

Nothing on disk changes: the records are read as they are (their sha256 in the table is of their bytes); the
sentence is put in place in memory, inside the verifier's own table build, by wrapping its record admission.

  dump  --root DIR --out FILE     the harness declarations of the checkout DIR (the tooling): {lane: sentence or
                                  {"callable": true}}, with the checkout's commit
  emit  [--decls FILE] -- ARGS    `mojolearn verify ARGS` (the emit-reference the admission runs) with the overlay;
                                  without --decls the declarations of this checkout (the tree it runs in)

Run by tools/admit_identity_columns.sh (candidate) and tools/release_identity_wheels.py (admit_records writes the
tooling's declarations for the frozen admission tree). Tests: tools/test_admit_batch_decl.py.
"""
import argparse
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

UNDECLARED = "n/a:UNDECLARED"
SCHEMA = "mojolearn-batch-decls/1"
ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_harness(root):
    """The harness module of the checkout ROOT (tools/identity_break.py, its lane fragments loaded)."""
    path = pathlib.Path(root) / "tools" / "identity_break.py"
    spec = importlib.util.spec_from_file_location("admit_batch_decl_harness", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def declarations(root):
    """{schema, commit, lanes: {lane: "<n/a sentence>" | {"callable": true}}} of the harness at ROOT; a lane with no
    declaration is not listed."""
    h = load_harness(root)
    lanes = {}
    for lane in sorted(h.LANES):
        spec = h.BATCH.get(lane)
        if spec is None:
            continue
        lanes[lane] = spec if isinstance(spec, str) else {"callable": True}
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return dict(schema=SCHEMA, commit=commit, lanes=lanes)


def declared_na(decls):
    """{lane: sentence} of the plain `n/a:` string declarations in DECLS (a dump)."""
    if not isinstance(decls, dict) or decls.get("schema") != SCHEMA:
        raise ValueError("not a batch declaration dump (%s)" % SCHEMA)
    return {lane: spec for lane, spec in (decls.get("lanes") or {}).items()
            if isinstance(spec, str) and spec.startswith("n/a:") and len(spec) > 4 and spec != UNDECLARED}


class Overlay:
    """The in-memory declaration of `n/a:UNDECLARED` batch parts for the lanes NA ({lane: sentence})."""

    def __init__(self, na):
        self.na = dict(na)
        self.replaced = {}        # cell key -> sentence it was given in some admitted record

    def record(self, j):
        """Put the declared sentence in place of each `n/a:UNDECLARED` batch part of an ADMITTED record J."""
        for key, cell in (j.get("cells") or {}).items():
            lane = key.partition("/")[0]
            text = self.na.get(lane)
            if text is None or not isinstance(cell, dict):
                continue
            values = cell.get("batch")
            if (isinstance(values, list) and values and all(v == UNDECLARED for v in values)
                    and cell.get("batch_verdict") == "N/A"):
                cell["batch"] = [text] * len(values)
                self.replaced[key] = text

    def wrap_admit(self, admit):
        def admitted(j, path, *args, **kwargs):
            why = admit(j, path, *args, **kwargs)
            if not why:
                self.record(j)
            return why
        admitted.__wrapped__ = admit
        return admitted

    def problems(self, table):
        """[(cell key, why)] for each replaced cell whose batch part did not come out as the declared sentence on
        every column (a column carried a hash or another sentence; or the part conflicts)."""
        out = []
        for key, text in sorted(self.replaced.items()):
            ent = ((table.get("cells") or {}).get(key) or {}).get("batch")
            if ent is None:
                continue   # the cell was left out by the build for its own reasons: the merge reports it
            if ent.get("conflict") or ent.get("ref") != text:
                out.append((key, "batch reference %r, declared %r" % (ent.get("ref"), text)))
                continue
            other = sorted({c: v[1] for c, v in (ent.get("cols") or {}).items()
                            if isinstance(v, list) and len(v) == 2 and v[1] != text}.items())
            if other:
                out.append((key, "columns carry %s, declared %r" % (", ".join("%s=%s" % cv for cv in other), text)))
        return out

    def admitted_lanes(self, table):
        cells = table.get("cells") or {}
        return sorted({k.partition("/")[0] for k in self.replaced if (cells.get(k) or {}).get("batch")})


def install(vref, overlay, say=None):
    """Wrap VREF (mojolearn._verify_reference) admit and build_table with OVERLAY; refuse a disagreeing cell."""
    say = say or (lambda m: print(m, file=sys.stderr))
    build = vref.build_table
    vref.admit = overlay.wrap_admit(vref.admit)

    def build_table(*args, **kwargs):
        table = build(*args, **kwargs)
        bad = overlay.problems(table)
        if bad:
            for key, why in bad:
                say("REFUSED: BATCH-DECL %s: n/a:UNDECLARED not admitted: %s" % (key, why))
            raise SystemExit(2)
        for lane in overlay.admitted_lanes(table):
            say("BATCH-DECL %s: n/a:UNDECLARED admitted as %s" % (lane, overlay.na[lane]))
        return table

    vref.build_table = build_table


def emit(decls, argv):
    """`mojolearn verify ARGV` in this process with the overlay of DECLS; its exit code. The verify parser is the
    package's own; the thread-budget child (`run_with_budget`) is not started, since a table build fits nothing."""
    # the package comes from PYTHONPATH as for `python -m mojolearn`, never a tools/ module of the same name
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != str(ROOT / "tools")]
    from mojolearn import _verify_reference as vref
    from mojolearn import __main__ as cli
    install(vref, Overlay(declared_na(decls)))
    argv = ["verify", *argv]
    args = cli.build_parser().parse_args(argv)
    args.argv = list(argv)
    return args.func(args)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--root", default=str(ROOT))
    d.add_argument("--out", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--decls")
    e.add_argument("rest", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.cmd == "dump":
        out = declarations(a.root)
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print("batch declarations of %s at %s: %d lanes, %d n/a sentences -> %s"
              % (a.root, out["commit"][:12], len(out["lanes"]), len(declared_na(out)), a.out))
        return 0
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    decls = json.loads(pathlib.Path(a.decls).read_text()) if a.decls else declarations(ROOT)
    print("# batch declarations: %s at %s" % (a.decls or "this checkout", str(decls.get("commit"))[:12]),
          file=sys.stderr)
    return emit(decls, rest)


if __name__ == "__main__":
    sys.exit(main())
