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

THE RULE. A call `classical_getattribute(..., "<name>" | PythonObject("<name>"), ...)` fails when the name is a
CLASS VALUE:
  * a class marker (`_mojolearn_*`) or a class constant spelled `_` then upper case (`_HOST_ARRAYS`, `_KIND`);
  * a CLASS-ONLY CONSTANT of the Python package: a name a class body of bindings/mojolearn/ assigns a literal
    (`lbfgs_memory = 5`) that no code assigns on an instance (`self.<name> =`, an `__init__` parameter, a Mojo
    `py_setattr(..., "<name>"` / `family_setattr`);
the read is found across line breaks (the call is matched on the file's text with comments blanked, AUDIT-PYE
2026-12-05: the first version read line by line and missed a call split after its first argument), and through
ONE WRAPPER: a function that hands its own String parameter to `classical_getattribute` (`_class_constant(model,
fields, name, context)`, bindings/logistic_native_door.mojo) fails at each call that passes it a class value
literal. Fix: read it from the class. A read in a context proven to hold the layouts gets one line in
tools/class_value_read_allow.txt: `<path>:<name>  # <reason>` (the path of the call that names the literal); allow
lines that match nothing are STALE. Seconds, one process (a text scan of the .mojo and the package's .py files of
the tree or of --commit). tools/prebuild_check.py runs it in its `audits` part (lane PYFIX-E).
"""
import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOW = "tools/class_value_read_allow.txt"
PACKAGE = "bindings/mojolearn/"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mojo_lastuse_audit as lu  # noqa: E402  (read_files, functions)

_MARK = re.compile(r"_mojolearn_\w+|_[A-Z][A-Z0-9_]*")
#: one argument before the name: a word, a dotted or subscripted expression, or a call with flat parentheses
_ARG = r"[^,()\"]+(?:\([^()]*\))?[^,()\"]*"
_READ = re.compile(r"classical_getattribute\(\s*(?:" + _ARG + r"\s*,\s*){1,2}(?:PythonObject\(\s*)?\"(\w+)\"")
_PARAM_READ = r"classical_getattribute\(\s*(?:" + _ARG + r"\s*,\s*){1,2}(?:PythonObject\(\s*)?{p}\s*\)?\s*,"
_DEF = re.compile(r"^\s*def\s+(\w+)\s*(?:\[[^\]]*\])?\(([^)]*)\)", re.M)
_SETATTR = re.compile(r"(?:py_setattr|family_setattr|setattr)\(\s*[^,]+,\s*(?:PythonObject\(\s*)?\"(\w+)\"")


_STRING_OR_COMMENT = re.compile(r'("(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\')|#[^\n]*')


def blank_comments(text):
    """TEXT with every `#` comment replaced by spaces (strings kept, newlines kept: offsets map to lines)."""
    return _STRING_OR_COMMENT.sub(lambda m: m.group(1) or " " * len(m.group(0)), text)


def class_only_constants(py_files, mojo_files):
    """The names a class body of the package assigns a literal that nothing assigns on an instance."""
    consts, instance = set(), set()
    for _, text in py_files:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.Assign) and _literal(item.value):
                        consts |= {t.id for t in item.targets if isinstance(t, ast.Name)}
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                if isinstance(node.value, ast.Name) and node.value.id == "self":
                    instance.add(node.attr)
            elif isinstance(node, ast.FunctionDef) and node.name == "__init__":
                instance |= {a.arg for a in node.args.args + node.args.kwonlyargs}
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "setattr" and len(node.args) >= 2:
                if isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    instance.add(node.args[1].value)
    for _, text in mojo_files:
        if "setattr" in text:
            instance |= set(_SETATTR.findall(text))
    return {c for c in consts - instance if not c.startswith("__")}


def _literal(value):
    if isinstance(value, ast.Constant):
        return True
    if isinstance(value, (ast.Tuple, ast.List)):
        return all(_literal(v) for v in value.elts)
    return False


def _is_class_value(name, extra):
    return bool(_MARK.fullmatch(name)) or name in extra


def scan(files, extra=frozenset()):
    """[(path, line, name, text)] of the class value reads in FILES [(path, text)] (comments skipped): direct reads,
    and the class value literals handed to a one-level wrapper. EXTRA: the package's class-only constants."""
    hits, wrappers = [], {}
    for path, text in files:
        if "classical_getattribute" not in text:
            continue
        code = blank_comments(text)
        for m in _READ.finditer(code):
            if _is_class_value(m.group(1), extra):
                n = code.count("\n", 0, m.start()) + 1
                hits.append((path, n, m.group(1), text.splitlines()[n - 1].strip()[:160]))
        for d in _DEF.finditer(code):  # a wrapper: a String parameter handed to the door
            params = [p.split(":")[0].strip().replace("var ", "").replace("mut ", "") for p in d.group(2).split(",")]
            body_end = code.find("\ndef ", d.end())
            body = code[d.end():body_end if body_end >= 0 else len(code)]
            for k, p in enumerate(params):
                if p and re.search(_PARAM_READ.replace("{p}", re.escape(p)), body):
                    wrappers.setdefault(d.group(1), set()).add(k)
    for name in wrappers:
        call = re.compile(r"(?<![\w.])" + re.escape(name) + r"\(")
        for path, text in files:
            if name + "(" not in text:
                continue
            code = blank_comments(text)
            for m in call.finditer(code):
                if code[max(0, m.start() - 4):m.start()].endswith("def "):
                    continue
                args = _split_args(code[m.end():lu._close(code, m.end() - 1) - 1])
                for k in sorted(wrappers[name]):
                    lit = re.fullmatch(r"\s*\"(\w+)\"\s*", args[k]) if k < len(args) else None
                    if lit is not None and _is_class_value(lit.group(1), extra):
                        lit = lit.group(1)
                        n = code.count("\n", 0, m.start()) + 1
                        hits.append((path, n, lit, text.splitlines()[n - 1].strip()[:160]))
    return sorted(set(hits))


def _split_args(text):
    """The top-level comma-separated arguments of a call's argument TEXT."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return out


def _python_files(root, commit):
    if commit is None:
        return [(str(p.relative_to(root)), p.read_text(errors="replace"))
                for p in sorted((Path(root) / PACKAGE).rglob("*.py")) if "/tests/" not in p.as_posix()]
    listing = subprocess.run(["git", "ls-tree", "-r", "-z", commit, "--", PACKAGE], cwd=str(root),
                             capture_output=True, check=True).stdout.decode().split("\0")
    rows = [r.split("\t", 1) for r in listing if r.endswith(".py") and " blob " in r and "/tests/" not in r]
    shas = [(meta.split()[2], path) for meta, path in rows]
    proc = subprocess.run(["git", "cat-file", "--batch"], cwd=str(root), check=True, capture_output=True,
                          input="".join(f"{sha}\n" for sha, _ in shas).encode())
    data, pos, out = proc.stdout, 0, []
    for _, path in shas:
        header_end = data.index(b"\n", pos)
        size = int(data[pos:header_end].split()[2])
        out.append((path, data[header_end + 1:header_end + 1 + size].decode(errors="replace")))
        pos = header_end + 1 + size + 1
    return out


def audit(root=ROOT, commit=None, out=print):
    files = lu.read_files(root, commit)
    extra = class_only_constants(_python_files(root, commit), files)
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
    hits = scan(files, extra)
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
    out(f"CLASSREAD {'FAIL' if bad else 'PASS'} {len(files)} .mojo files, {len(extra)} class-only constant(s), "
        f"{len(hits)} class value read(s), {len(failing)} unfixed, {len(hits) - len(failing)} allow-listed, "
        f"{len(stale)} stale allow line(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    return audit(Path(a.root), a.commit)


if __name__ == "__main__":
    sys.exit(main())
