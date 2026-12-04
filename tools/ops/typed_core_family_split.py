#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed-core follow-up lanes: every binding family (by file prefix) with its file count and code lines, packed
into balanced lanes (lane typed-core-pilot, 2026-12-04; docs/plans/TYPED_CORE.md "The follow-up lanes").

    python3 tools/ops/typed_core_family_split.py [--lanes 8] [--out DIR]

A family is the file stem's first `_` word (the boundary-measure rule, measure.py `family_of`): `scaler_native_door`
is `scaler`; an entry binding `_mojolearn_x_prep_host` is its own family `mojolearn_x_prep_host`. Code lines are the
physical lines that are not blank, not a `#` comment and not inside a docstring. The entry bindings (B5/B7: trivia
and GPU/host twins, mechanical) and the shared `py_*` primitives are one lane of their own; the other families are
packed largest first onto the lightest lane (longest-processing-time), a GROUPS entry as one unit, so no family and no
group is split across lanes.

Writes `families.tsv` (family, files, code lines, lane) and `lanes.tsv` (lane, families, files, code lines) in DIR
(default: the current directory). One worker per file across the host's cores.
"""
import argparse
import collections
import os
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: Families that share one route owner or one set of helpers go to the same lane (packed as one unit), so two lanes
#: never edit the same shared file. `maxabs` is the template (converted by lane typed-core-pilot); its group's lane
#: converts the other scalers onto the same blocks.
GROUPS = {
    "scalers": ("scaler", "minmax", "robust", "standard", "maxabs"),
}
#: The shared CPython primitives (`bindings/py_*.mojo`) and the entry bindings: the mechanical lane (B3, B5, B6, B7,
#: B10 across every entry), never a family lane.
MECHANICAL = ("py",)


def family_of(path):
    stem = os.path.basename(path)[:-5].lstrip("_")
    if stem.startswith("mojolearn"):
        return stem
    return stem.split("_")[0]


def code_lines(path):
    """(path, code lines) of one Mojo file."""
    count, quote = 0, None
    with open(REPO / path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if quote:
                if quote in text:
                    quote = None
                continue
            if not text or text.startswith("#"):
                continue
            for q in ('"""', "'''"):
                if text.startswith(q) or text.startswith("r" + q):
                    body = text[text.index(q) + 3:]
                    if q not in body:
                        quote = q
                    break
            else:
                count += 1
    return path, count


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    files = sorted(str(p.relative_to(REPO)) for top in ("bindings", "providers") for p in (REPO / top).rglob("*.mojo"))
    with Pool(os.cpu_count() or 1) as pool:
        counted = pool.map(code_lines, files, chunksize=16)
    fam_files, fam_code = collections.Counter(), collections.Counter()
    for path, n in counted:
        f = family_of(path)
        fam_files[f] += 1
        fam_code[f] += n
    entries = sorted(f for f in fam_code if f.startswith("mojolearn") or f in MECHANICAL)
    grouped = {f for fs in GROUPS.values() for f in fs}
    units = [[f] for f in fam_code if f not in grouped and f not in entries]
    units += [[f for f in fs if f in fam_code] for fs in GROUPS.values()]
    units.sort(key=lambda u: (-sum(fam_code[f] for f in u), u[0]))
    lanes = [[] for _ in range(a.lanes - 1)]
    load = [0] * (a.lanes - 1)
    for u in units:  # longest first onto the lightest lane
        i = min(range(len(lanes)), key=lambda k: (load[k], k))
        lanes[i].extend(u)
        load[i] += sum(fam_code[f] for f in u)
    lanes.append(entries)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lane_of = {f: i + 1 for i, fs in enumerate(lanes) for f in fs}
    with open(out / "families.tsv", "w") as fh:
        fh.write("family\tfiles\tcode\tlane\n")
        for f in sorted(fam_code, key=lambda f: (lane_of[f], -fam_code[f], f)):
            fh.write(f"{f}\t{fam_files[f]}\t{fam_code[f]}\t{lane_of[f]}\n")
    with open(out / "lanes.tsv", "w") as fh:
        fh.write("lane\tfamilies\tfiles\tcode\tlargest\n")
        for i, fs in enumerate(lanes, 1):
            top = ",".join(sorted(fs, key=lambda f: -fam_code[f])[:8])
            fh.write(f"{i}\t{len(fs)}\t{sum(fam_files[f] for f in fs)}\t{sum(fam_code[f] for f in fs)}\t{top}\n")
    print(f"families {len(fam_code)} files {len(files)} code {sum(fam_code.values())} lanes {len(lanes)}")


if __name__ == "__main__":
    main()
