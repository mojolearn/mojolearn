#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Write `tools/keys_tables/<family>.keys` from a hand-written `bindings/<family>_keys_unpack.mojo` (lane typed-core-L6,
2026-12-04; docs/plans/TYPED_CORE.md B6).

    python3 tools/ops/keys_table_spec_from_unpack.py bindings/mcd_keys_unpack.mojo ...

For each table: read its struct, slot, operation codes, `k_<field>` -> `py_key("<name>")` pairs and `py_op_add` lines;
refuse (exit 1, naming the table and the reason) unless the table is exactly what tools/gen_keys_table.py can write
(every field named as its key, operation codes 0..n-1 in `py_op_add` order, every op name `<PREFIX>_OPN_<NAME upper>`,
no other definitions); then write the spec. Running tools/gen_keys_table.py afterwards regenerates the table; the
held names, the slot and every operation's code are the same, so no reader changes. Tables are independent units:
one worker per table across the host's cores.
"""
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

OPN = re.compile(r"^comptime (\w+)_OPN_(\w+) = (\d+)\s*$")
STRUCT = re.compile(r"^struct (\w+)\(Defaultable, Movable\):")
SLOT = re.compile(r'^comptime _\w+_KEYS = SharedSlot\[(\w+), "(\w+)"\]')
FILL = re.compile(r'^    nk\[\]\.k_(\w+) = py_key\("([^"]+)"\)\s*$')
OPADD = re.compile(r'^    py_op_add\(ops, "([^"]+)", (\w+)_OPN_(\w+)\)\s*$')
DEF = re.compile(r"^def (\w+)\(")


def convert(path_text):
    path = REPO / path_text
    fam = path.name[: -len("_keys_unpack.mojo")]
    text = path.read_text()
    codes, fields, ops, struct, slot, prefix, defs = {}, [], [], None, None, None, []
    for line in text.splitlines():
        if m := OPN.match(line):
            prefix = prefix or m.group(1)
            if m.group(1) != prefix:
                return path_text, f"two operation prefixes {prefix} {m.group(1)}"
            codes[m.group(2)] = int(m.group(3))
        elif m := STRUCT.match(line):
            struct = m.group(1)
        elif m := SLOT.match(line):
            slot = m.group(2)
        elif m := FILL.match(line):
            if m.group(1) != m.group(2):
                return path_text, f"field k_{m.group(1)} holds key {m.group(2)!r}"
            fields.append(m.group(1))
        elif m := OPADD.match(line):
            if m.group(2) != prefix or m.group(3) != m.group(1).upper():
                return path_text, f"operation {m.group(1)!r} has code name {m.group(2)}_OPN_{m.group(3)}"
            ops.append(m.group(1))
        elif m := DEF.match(line):
            defs.append(m.group(1))
    if not struct or not slot or (codes and not prefix):
        return path_text, "struct, slot or prefix not found"
    if sorted(defs) != sorted([f"_{fam}_keys_fill", f"{fam}_keys"]):
        return path_text, f"other definitions {defs}"
    if [codes.get(op.upper()) for op in ops] != list(range(len(ops))) or len(codes) != len(ops):
        return path_text, "operation codes are not 0..n-1 in py_op_add order"
    declared = re.findall(r"^    var k_(\w+): PythonObject", text, re.M)
    if sorted(declared) != sorted(fields):
        return path_text, "declared fields differ from the filled ones"
    spec = [f"# {path_text}: every name its family reads or writes, once (from the hand-written table, lane typed-core-L6).",
            f"family  {fam}", f"struct  {struct}", f"slot    {slot}", f"prefix  {prefix or fam.upper()}"]
    spec += [f"key     {k}" for k in sorted(fields)]
    spec += [f"op      {op}" for op in ops]
    out = REPO / "tools" / "keys_tables" / f"{fam}.keys"
    out.write_text("\n".join(spec) + "\n")
    return path_text, f"written {out.relative_to(REPO)} keys={len(fields)} ops={len(ops)}"


def main(argv):
    with Pool(max(1, min(len(argv), os.cpu_count() or 1))) as pool:
        results = pool.map(convert, argv)
    bad = 0
    for table, status in results:
        print(f"{table}: {status}")
        bad += not status.startswith("written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
