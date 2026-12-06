#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""CLASS VALUE READ AUDIT: a class constant read through the instance attribute door.

    python3 tools/class_value_read_audit.py [--commit <sha>] [--root DIR]

`classical_getattribute(model, name, context)` (bindings/classical_attributes_door.mojo) answers an INSTANCE read
through the class's connected public layout, which only a context whose bridge installed `classical_public_layouts`
holds; elsewhere it refuses ("native public model metadata was not connected"). A class constant needs no layout:
it is read from the class (`_class_attr`, bindings/x_linear_common_unpack.mojo, or the class dictionary). On
2026-12-05 `_xl_public_plan` read `_mojolearn_member` through the door in the x_linear context, which installs no
layouts, so every XLinear and Sgd fit refused; its sibling `_cd_public_plan` did the same inside try / except and
planned every Lasso as ElasticNet (TFIX-B, 9baa330776).

THE RULE. A call `classical_getattribute(..., "<name>" | PythonObject("<name>"), ...)` whose name is a class marker
(`_mojolearn_*`) or a class constant (`_` then upper case: `_HOST_ARRAYS`, `_KIND`) fails. Fix: read it from the
class. A read in a context proven to hold the layouts gets one line in tools/class_value_read_allow.txt:
`<path>:<name>  # <reason>`; allow lines that match nothing are STALE. Seconds, one process (a text scan of the
.mojo files of the tree or of --commit). tools/prebuild_check.py runs it in its `audits` part (lane PYFIX-E).
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = "tools/class_value_read_allow.txt"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mojo_lastuse_audit as lu  # noqa: E402  (read_files)

_READ = re.compile(r'classical_getattribute\(\s*[^,()]+(?:\([^()]*\))?\s*,\s*(?:PythonObject\(\s*)?"'
                   r'(_mojolearn_\w+|_[A-Z][A-Z0-9_]*)"')


def scan(files):
    """[(path, line, name, text)] of the class value reads in FILES [(path, text)] (comments skipped)."""
    hits = []
    for path, text in files:
        if "classical_getattribute" not in text:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            code = line.split("#", 1)[0]
            for m in _READ.finditer(code):
                hits.append((path, n, m.group(1), line.strip()[:160]))
    return hits


def audit(root=ROOT, commit=None, out=print):
    files = lu.read_files(root, commit)
    if commit is None:
        p = Path(root) / ALLOW
        allow_text = p.read_text() if p.is_file() else ""
    else:
        r = subprocess.run(["git", "show", f"{commit}:{ALLOW}"], cwd=str(root), capture_output=True, text=True)
        allow_text = r.stdout if r.returncode == 0 else ""
    allow, errors = {}, []
    for n, line in enumerate(allow_text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, reason = line.partition("#")
        if key.strip().count(":") != 1 or not reason.strip():
            errors.append(f"{ALLOW}:{n}: want '<path>:<name>  # <reason>'")
            continue
        allow[key.strip()] = reason.strip()
    hits = scan(files)
    used, failing = set(), []
    for path, n, name, text in hits:
        key = f"{path}:{name}"
        if key in allow:
            used.add(key)
        else:
            failing.append((path, n, name, text))
    for e in errors:
        out(f"CLASSREAD FAIL {e}")
    for path, n, name, text in failing:
        out(f"CLASSREAD FAIL {path}:{n}: class value {name} read through the instance attribute door (needs the "
            f"context's connected layouts): {text}; read it from the class")
    stale = sorted(set(allow) - used)
    for key in stale:
        out(f"CLASSREAD STALE allow line matches nothing: {key}")
    bad = len(failing) + len(errors)
    out(f"CLASSREAD {'FAIL' if bad else 'PASS'} {len(files)} .mojo files, {len(hits)} class value read(s), "
        f"{len(failing)} unfixed, {len(hits) - len(failing)} allow-listed, {len(stale)} stale allow line(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    return audit(Path(a.root), a.commit)


if __name__ == "__main__":
    sys.exit(main())
