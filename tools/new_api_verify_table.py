#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The new-API verification table (lane verify-new-api, 2026-12-02): every public name new since 0.8.66 x {cpu, gpu,
digest} x {lane, sabotage}, with no blank cell.

Andrew, 2026-12-02: every exposed API endpoint is verified on its CPU, GPU and digest paths, each with a fault
injection arm that verify catches. This table is the decide test of lane verify-new-api for the NEW names: the public
names of tools/coverage_four.py's table that the endpoint census of the v0.8.66 tag
(bindings/mojolearn/_verification_endpoint_data.py at that tag) does not hold, plus the names of the 0.8.66 tag's
public submodules that were added since (read the same way, from the tree). It READS files only (coverage_four's
build, git show of the tag's census): it imports nothing of the product, compiles nothing and runs no lane.

THE OWED FILE tools/identity_lanes/new_api_owed.tsv: TAB separated `name`, `column`, `reason`: a known gap with its
owner or the run that closes it; --check fails on a gap it does not list and on a row whose cell is no longer a gap.

THE CELLS, per name:
  cpu_lane, gpu_lane   the name's verifier lanes when the side runs (coverage_four `lanes` and `cpu` / `gpu`), else the
                       side's `cannot:` / `owed:` reason (a declared one-sided reason or a named owner)
  cpu_arm, gpu_arm     the arms of tools/identity_lanes/coverage_sabotage.tsv on those lanes that fault that side, else
                       the reason (`owed:` with its owner, `cannot:` with why)
  digest_lane          the digest path (coverage_four `digest`: the class's `digest_`, the results object's `digest_`,
                       or `mojolearn.digest(result)`) and the lanes that read it: the name's lanes that read
                       `digest_` themselves; for `mojolearn.digest(...)` (one native walk over any value: the answers
                       the name's lanes digest) the lanes that call `ml.digest(...)` (DIGEST_FN_LANES, found in the
                       lane fragments' source)
  digest_arm           the arms on those digest lanes (either side): the walk's own fault vna-core-digest-chunk-tail
                       (core/fitted_digest.mojo) and the faults that move the hashed state
  A name whose every property is `n/a` (a constant, a configuration container, an exception) reads n/a in every cell.

OUTPUT docs/plans/NEW_API_VERIFY_2026-12-02.tsv.
    python3 tools/new_api_verify_table.py            # write the table, print the counts
    python3 tools/new_api_verify_table.py --check    # exit 1 on a cell that is blank or an unlisted gap

Serial by nature: one pass over a few hundred rows after coverage_four's build (seconds, dominated by that build).
"""
import argparse
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import coverage_four as c4  # noqa: E402  (tools/coverage_four.py: reads files only)

TAG = "v0.8.66"
OUT = ROOT / "docs" / "plans" / "NEW_API_VERIFY_2026-12-02.tsv"
OWED = HERE / "identity_lanes" / "new_api_owed.tsv"
COLS = ("name", "family", "kind", "cpu_lane", "cpu_arm", "gpu_lane", "gpu_arm", "digest_lane", "digest_arm")


def old_names(tag=TAG):
    """The public names of the tag's endpoint census."""
    text = subprocess.run(["git", "show", f"{tag}:bindings/mojolearn/_verification_endpoint_data.py"], cwd=ROOT,
                          check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "census.py"
        path.write_text(text, encoding="utf-8")
        data = runpy.run_path(str(path))["DATA"]
    return {row["public"] for row in data["endpoints"]}


def digest_fn_lanes():
    """Lanes that call `ml.digest(...)` / `mojolearn.digest(...)`, directly or through a module-level helper."""
    import ast
    helpers, lanes, bodies = set(), set(), {}
    for path in [ROOT / "tools" / "identity_break.py"] + sorted((HERE / "identity_lanes").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:  # top-level functions
            if not isinstance(node, ast.FunctionDef):
                continue
            names = [d.args[0].value for d in node.decorator_list if isinstance(d, ast.Call)
                     and getattr(d.func, "id", None) == "lane" and d.args and isinstance(d.args[0], ast.Constant)]
            calls = any(isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute) and s.func.attr == "digest"
                        and isinstance(s.func.value, ast.Name) and s.func.value.id in ("ml", "mojolearn")
                        for s in ast.walk(node))
            used = {s.id for s in ast.walk(node) if isinstance(s, ast.Name)}
            if names:
                for n in names:
                    bodies[n] = (calls, used)
            elif calls:
                helpers.add(node.name)
    for lane, (calls, used) in bodies.items():
        if calls or used & helpers:
            lanes.add(lane)
    return sorted(lanes)


def load_owed(path=None):
    """(name, column) -> reason: a known gap with its owner (tools/identity_lanes/new_api_owed.tsv)."""
    path = path or OWED
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, col, reason = line.split("\t")
        if col not in COLS[3:] or (name, col) in out:
            raise SystemExit(f"{path}: bad or repeated row {name} {col}")
        out[(name, col)] = reason
    return out


def cells(row, digest_lanes, idents, arms, reach, refused):
    if all(row[p].startswith("n/a") for p in ("fault", "lanes", "cpu", "gpu", "digest")):
        why = row["lanes"]
        return {c: why for c in COLS[3:]}
    lanes = row.get("_lanes") or []
    side_arms = row.get("_arms") or {"cpu": [], "gpu": []}
    out = {}
    for side in ("cpu", "gpu"):
        if row[side].startswith("had"):
            out[f"{side}_lane"] = ",".join(lanes) if lanes else row["lanes"]
            fault = row["fault"]
            gap_sides = (fault.split("no arm on ", 1)[1].split()[0].rstrip("]").split("+") if "no arm on " in fault
                         else ("cpu", "gpu") if "no lane" in fault else ())
            out[f"{side}_arm"] = ",".join(side_arms[side]) if side_arms[side] and side not in gap_sides else fault
        else:
            out[f"{side}_lane"] = row[side]
            out[f"{side}_arm"] = row[side]
    digest = row["digest"]
    short = row["name"].rsplit(".", 1)[-1]
    if short in refused:
        # digest_ refuses in words by design (no fitted state): the digest path of its answers is mojolearn.digest
        digest = "had:digest_ refused by design (no fitted state: _digest_rows_*.py REFUSED_BY_NAME); mojolearn.digest(answers)"
    if digest.startswith("had"):
        named = set(lanes) | set(reach.get(short, ()))
        own = sorted(lane for lane in named if "digest_" in idents.get(lane, ()) or lane in digest_lanes)
        via = own if (own or "mojolearn.digest(" not in digest) else digest_lanes
        out["digest_lane"] = digest + " | " + ",".join(via) if via else "gap:no lane reads the digest"
        darms = sorted({a for lane in via for a, _side, _patch, exists in arms.get(lane, ()) if exists})
        out["digest_arm"] = ",".join(darms) if darms else "gap:no arm on the digest lanes"
    else:
        out["digest_lane"] = digest
        out["digest_arm"] = digest
    return out


def build():
    rows = c4.build()
    c4.apply_owed(rows)
    old = old_names()
    idents = c4.fragment_reach()
    arms = c4.load_arms()
    digest_lanes = digest_fn_lanes()
    reach = c4.reach_index(idents)
    refused = c4.refused_rows()
    table = []
    for row in rows:
        if row["name"] in old:
            continue
        rec = {"name": row["name"], "family": row["family"], "kind": row["kind"]}
        rec.update(cells(row, digest_lanes, idents, arms, reach, refused))
        table.append(rec)
    return table


def write(table, path=OUT):
    lines = ["# New public names since " + TAG + " x {cpu, gpu, digest} x {lane, sabotage} (tools/new_api_verify_table.py "
             "writes this file; do not edit).",
             "# lanes and arms by name | had:<detail> | cannot:<why> (one-sided, declared) | owed:<reason> (owner) | "
             "n/a:<why>; RECORD OWED: the release's one verification records every lane",
             "\t".join(COLS)]
    for rec in table:
        lines.append("\t".join(str(rec[c]).replace("\t", " ").replace("\n", " ") for c in COLS))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail on a blank cell or an unlisted gap")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    table = build()
    owed = load_owed()
    used = set()
    bad = []
    for rec in table:
        for c in COLS[3:]:
            gap = not rec[c].strip() or rec[c].startswith("gap") or " | gap" in rec[c]
            if gap and (rec["name"], c) in owed:
                used.add((rec["name"], c))
                rec[c] = "owed:" + owed[(rec["name"], c)] + " [" + rec[c][:80] + "]"
            elif gap:
                bad.append((rec["name"], c, rec[c]))
    stale = sorted(set(owed) - used)
    bad += [(name, col, "stale owed row: the cell is no longer a gap") for name, col in stale]
    if args.check:
        for name, col, value in bad:
            print(f"GAP\t{name}\t{col}\t{value[:160]}")
    else:
        write(table, args.out)
    counts = {"names": len(table), "gaps": len(bad)}
    for c in COLS[3:]:
        for state in ("n/a", "cannot", "owed"):
            n = sum(1 for rec in table if rec[c].startswith(state))
            if n:
                counts[f"{c}.{state}"] = n
    print(json.dumps(counts, sort_keys=True))
    return 1 if (args.check and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
