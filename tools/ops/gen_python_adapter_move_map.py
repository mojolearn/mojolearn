#!/usr/bin/env python3
"""tools/ops/gen_python_adapter_move_map.py -- write tools/ops/python_adapter_move_map.tsv from the tree and the
destination rule of tools/ops/move_python_adapter_files.py (its docstring states the rule; this applies it).

One row per Mojo file that moves or deliberately stays: every Mojo file of bindings/ and providers/python/, every
library file that needs Python wherever it is, and every Python-naming file of tests/, bench/ and experiments/.
Columns: path, action (move / stay / split-first), destination ('-' when it stays), class, families, reason.
  class      the file sweep's class (tools/ops/python_adapter_file_sweep.py: ADAPTER / THIN / WORK) for a file that
             names Python; IMPORTS-ADAPTER for one that names none but imports a file that needs Python; PYFREE for
             a Python-free file; '?' when the sweep table has no row for it (regenerate the sweep table first).
  families   the release families whose bindings reach the file (bindings/release_families.json), '-' for none.
Read-only over the tree; writes only the map (or --out). Regenerate at the final head, after the sweep table:
  python3 -I tools/ops/python_adapter_file_sweep.py --tsv SWEEP.tsv --inventory INV --lanes DIR
  python3 tools/ops/gen_python_adapter_move_map.py --sweep SWEEP.tsv
--check exits 1 when the written map differs from what the tree gives now (a stale map), writing nothing.
Parallel: the read and parse of every Mojo file runs one process per core (move_python_adapter_files.scan_tree);
the rest is set arithmetic over the import graph.
"""
import argparse
import collections
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import move_python_adapter_files as MV  # noqa: E402

DEFAULT_SWEEP = os.path.expanduser("~/mojolearn-evidence/briefs-20261204/pyout-w6-sweep-files.tsv")


def read_sweep(path):
    """{path: (class, data-pass flag)} from a sweep table; {} when absent."""
    out = {}
    if not path or not os.path.isfile(path):
        return out, "absent"
    head = "?"
    cols = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            head = line[2:80]
            continue
        cells = line.split("\t")
        if cols is None:
            cols = {c: i for i, c in enumerate(cells)}
            continue
        passes = sum(int(cells[cols[k]].split("@")[0]) for k in ("data_copy", "scan_loops", "host_parallel")
                     if k in cols and cells[cols[k]] not in ("", "0"))
        out[cells[0]] = (cells[cols["class"]], passes)
    return out, head


def family_homes(reach, mojo):
    """{family: the directory holding the most Python-free core-side files that only that family reaches}."""
    count = collections.defaultdict(collections.Counter)
    for f in mojo:
        d = f.rsplit("/", 1)[0] if "/" in f else ""
        if not eligible_dir(d):
            continue
        fams = reach.get(f, set())
        if len(fams) == 1:
            count[next(iter(fams))][d] += 1
    return {fam: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for fam, c in count.items()}


def eligible_dir(d):
    """A directory a Python-free file may go to: a family's kernel directory (not core/, which is the shared rule;
    not the adapter, tests, checks, packaging or tools; not a checks/tests/examples subdirectory)."""
    if not d:
        return False
    parts = d.split("/")
    if parts[0] in MV.NOT_DESTINATION or parts[0] == "core":
        return False
    return not any(p in MV.SUBDIR_NOT_DESTINATION for p in parts[1:])


def core_destination(f, fams, edges, importers, reach, homes, need, taken, mojo):
    """(destination, reason) of a Python-free file leaving bindings/ or providers/python/."""
    name = f.rsplit("/", 1)[1]
    fam_list = sorted(fams)
    if len(fams) > 1 or fams == {"shared"}:
        why = ("shared core: reached by %s" % ",".join(fam_list)) if len(fams) > 1 else \
            "shared core: reached only by the shared family's bindings"
        return "core/" + name, why
    fam = fam_list[0] if fam_list else None
    votes = collections.Counter()
    for g in set(edges.get(f, ())) | importers.get(f, set()):
        if g in need or g == f:
            continue
        d = g.rsplit("/", 1)[0] if "/" in g else ""
        if not eligible_dir(d):
            continue
        gf = reach.get(g, set())
        if fam is None or fam in gf or not gf:
            votes[d] += 1
    ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0] != homes.get(fam), kv[0]))
    tried = []
    for d, n in ranked:
        dest = d + "/" + name
        if dest in mojo or dest in taken:
            tried.append(dest)
            continue
        who = ("only family %s reaches it" % fam) if fam else "no binding reaches it (tests or tools only)"
        return dest, "%s; %d Python-free neighbours in %s/" % (who, n, d)
    if fam and homes.get(fam):
        dest = homes[fam] + "/" + name
        if dest not in mojo and dest not in taken:
            return dest, "only family %s reaches it; no neighbour directory free, the family's home %s/" % (
                fam, homes[fam])
        tried.append(dest)
    why = ("only family %s reaches it but no family directory is free (%s): core/" % (fam, ",".join(tried))
           if fam else "no binding reaches it and no Python-free neighbour directory: core/")
    return "core/" + name, why


def build_rows(sweep):
    present = MV.present_files()
    workers = MV.cores()
    roots = MV.build_roots()
    scan = MV.scan_tree(present, workers)
    mojo = set(scan)
    resolver = MV.Resolver(mojo, roots, MV.external_top())
    edges, _ = MV.import_edges(scan, resolver)
    need = MV.needs_python(scan, edges)
    reached = MV.core_reached(scan, edges, need)
    reach = MV.family_reach(edges, MV.release_families(), mojo)
    importers = collections.defaultdict(set)
    for f, ts in edges.items():
        for t in ts:
            importers[t].add(f)
    homes = family_homes({f: s for f, s in reach.items() if f not in need}, mojo - need)
    rows, taken = [], set()

    def cls_of(f):
        if scan[f][0]:
            c = sweep.get(f)
            return c[0] if c else "?"
        return "IMPORTS-ADAPTER" if f in need else "PYFREE"

    def fams_of(f):
        return ",".join(sorted(reach.get(f, ()))) or "-"

    for f in sorted(mojo):
        top = MV.top_of(f)
        in_adapter = f.startswith(MV.ADAPTER + "/")
        folding = MV.in_fold(f)
        cls = cls_of(f)
        passes = sweep.get(f, (None, 0))[1]
        thin_note = "; THIN with a typed data pass (%d): its pass belongs in RUN" % passes if (
            cls == "THIN" and passes) else ""
        if top in MV.STAY_TOPS:
            if scan[f][0]:
                rows.append((f, "stay", "-", cls, fams_of(f), "not the library (%s/): stays; its imports follow" % top))
            continue
        if in_adapter:
            if MV.is_publish(f):
                why = ("image root: the build reads it only here (merged_bindings.binding_names, the generated "
                       "entry `from <name> import build_<name>` under -I bindings)" if "/entry/" not in f
                       else "a PUBLISH entry under bindings/entry/ (python_free_dirs boundary pattern)")
                rows.append((f, "stay", "-", cls, fams_of(f), why))
            elif f not in need and f not in reached:
                rows.append((f, "stay", "-", cls, fams_of(f),
                             "Python-free adapter plumbing: no core or checks file reaches it; stays in the adapter"))
            elif f in need:
                if cls == "WORK":
                    rows.append((f, "split-first", "-", cls, fams_of(f),
                                 "needs Python and computes (sweep WORK): its work leaves first; stays in the adapter"))
                else:
                    rows.append((f, "stay", "-", cls, fams_of(f), "needs Python: already in the adapter tree" + thin_note))
            else:
                dest, why = core_destination(f, reach.get(f, set()), edges, importers, reach, homes, need, taken, mojo)
                taken.add(dest)
                rows.append((f, "move", dest, cls, fams_of(f), "Python-free: leaves the adapter tree; " + why))
            continue
        if folding:
            name = f.split("/", 2)[2]
            if f.endswith("/__init__.mojo"):
                rows.append((f, "stay", "-", cls, fams_of(f),
                             "package marker of providers.python (Python-free; nothing imports through it after the move)"))
            elif f in need:
                dest = MV.ADAPTER + "/" + name
                if dest in mojo or dest in taken:
                    rows.append((f, "split-first", "-", cls, fams_of(f), "needs Python but %s exists: rename first" % dest))
                    continue
                taken.add(dest)
                action = "split-first" if cls == "WORK" else "move"
                why = ("needs Python and computes (sweep WORK): its work leaves first, then it folds into bindings/"
                       if cls == "WORK" else "needs Python: folds into the adapter tree" + thin_note)
                rows.append((f, action, dest, cls, fams_of(f), why))
            elif f not in reached:
                dest = MV.ADAPTER + "/" + name
                if dest in mojo or dest in taken:
                    rows.append((f, "split-first", "-", cls, fams_of(f), "Python-free adapter plumbing but %s exists: "
                                 "rename first" % dest))
                    continue
                taken.add(dest)
                rows.append((f, "move", dest, cls, fams_of(f), "Python-free adapter plumbing: no core or checks file "
                             "reaches it; folds into the adapter tree"))
            else:
                dest, why = core_destination(f, reach.get(f, set()), edges, importers, reach, homes, need, taken, mojo)
                taken.add(dest)
                rows.append((f, "move", dest, cls, fams_of(f), "Python-free: leaves providers/python; " + why))
            continue
        if f in need:
            chain = sorted(t for t in edges.get(f, ()) if t in need)[:3]
            rows.append((f, "split-first", "-", cls, fams_of(f),
                         "a core-directory file that needs Python (%s): split or move it by hand"
                         % ("names Python" if scan[f][0] else "imports " + ",".join(chain))))
    return rows, len(mojo), sum(1 for f in mojo if scan[f][0])


def render(rows, head, sweep_head, n_mojo, n_py):
    counts = collections.Counter((r[0].split("/")[0] if not MV.in_fold(r[0]) else "providers/python", r[1])
                                 for r in rows)
    lines = ["# python adapter move map at %s; %d Mojo files, %d name Python; sweep table: %s"
             % (head, n_mojo, n_py, sweep_head),
             "# written by tools/ops/gen_python_adapter_move_map.py (rule: tools/ops/move_python_adapter_files.py); "
             "never edit by hand",
             "# counts: " + "; ".join("%s %s %d" % (d, a, n) for (d, a), n in sorted(counts.items())),
             "path\taction\tdestination\tclass\tfamilies\treason"]
    lines += ["\t".join(r) for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sweep", default=DEFAULT_SWEEP, help="the file sweep's TSV (for the class column)")
    ap.add_argument("--out", default=str(MV.ROOT / MV.DEFAULT_MAP))
    ap.add_argument("--check", action="store_true", help="exit 1 if the map on disk differs from the tree's")
    args = ap.parse_args()
    sweep, sweep_head = read_sweep(args.sweep)
    rows, n_mojo, n_py = build_rows(sweep)
    text = render(rows, MV.head_commit(), sweep_head, n_mojo, n_py)
    unknown = [r[0] for r in rows if r[3] == "?"]
    by = collections.Counter((r[0].split("/")[0] if not MV.in_fold(r[0]) else "providers/python", r[1], r[3])
                             for r in rows)
    print("rows: %d (Mojo files %d, naming Python %d)" % (len(rows), n_mojo, n_py))
    for (d, a, c), n in sorted(by.items()):
        print("  %-18s %-12s %-16s %d" % (d, a, c, n))
    if unknown:
        print("rows with no sweep class (%d; regenerate the sweep table): %s" % (len(unknown), ", ".join(unknown[:8])))
    if args.check:
        old = Path(args.out).read_text() if os.path.isfile(args.out) else ""
        strip = lambda t: [l for l in t.splitlines() if not l.startswith("#")]
        if strip(old) != strip(text):
            print("STALE: %s differs from the tree; regenerate it" % args.out)
            return 1
        print("the map agrees with the tree")
        return 0
    Path(args.out).write_text(text)
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
