#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Lower tools/check_admitted_call.py DEBT for the named files only (lane typed-core-L4, 2026-12-04): each named
file's row takes its `--baseline` count, or goes when the file reaches zero. Rows of other files are left as they are,
so parallel lanes touch disjoint lines.

    python3 tools/ops/typed_core_debt_lower.py FILE...
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "tools/check_admitted_call.py"


def main(argv):
    names = set(argv)
    base = subprocess.run([sys.executable, str(CHECK), "--baseline"], capture_output=True, text=True, check=True).stdout
    now = {}
    for line in base.splitlines():
        m = re.match(r"\s*'([^']+)':", line)
        if m:
            now[m.group(1)] = line.rstrip("\n")
    out, changed = [], 0
    for line in CHECK.read_text().splitlines(keepends=True):
        m = re.match(r"\s*'([^']+)': \{", line)
        if m and m.group(1) in names:
            new = now.get(m.group(1))
            if new is None:
                changed += 1
                continue
            new = new + "\n"
            changed += new != line
            line = new
        out.append(line)
    CHECK.write_text("".join(out))
    print(f"DEBT rows changed or removed: {changed}")


if __name__ == "__main__":
    main(sys.argv[1:])
