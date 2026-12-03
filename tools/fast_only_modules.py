#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHICH MOJO MODULES AN IDENTICAL BUILD CANNOT FEEL (lane tier-sep-classical, 2026-12-02; Andrew 2026-12-03: "did
we separate fast from identical everywhere so that if fast changes identical doesn't need to be verified again?").

The `fast` decisions of the NVIDIA and AMD columns live in decision modules (core/classical_fast_nvamd.mojo CF_*,
core/neural_fast_nvamd.mojo NF_*, gbdt/xtrees/ensemble fast_pass_switches.mojo): every constant in them is
`FAST_BUILD and ...` (checks/mode_policy.mojo), and the shared files they open carry `or CF_<NAME>` on an
existing gate. In a build where FAST_BUILD is False (every identical tier and host binding, every identity lane)
each such constant is False whatever else the module says, so an edit confined to the module cannot reach an
identical binary. Without a proof the release tools put the module in every identical closure that imports it
(most of the classical tree), and a fast-only edit rebuilt the identical bindings and owed their identity lanes.

`proof(text)` proves it from the text alone, and FAILS CLOSED: a module is fast-only only when every statement,
outside comments and string-only statements (docstrings), is one of
  * `from <module> import <names>` with module and names in ALLOWED_IMPORTS (the build predicates only);
  * `comptime NAME = EXPR` or `comptime NAME: Bool = EXPR`, NAME new and not an imported name, and EXPR, read as
    a Boolean expression of names, `True`, `False`, `not`, `and`, `or`, parentheses, `a == b` / `a != b`
    (unknown) and `is_defined["DEFINE"]()` (unknown), evaluates to False under Kleene logic with FAST_BUILD
    False, every earlier constant of the module False and every other name unknown.
Anything else (a def, a struct, an Int constant, another import, a string elsewhere, text it cannot parse) means
"not proven": the module stays in every closure, exactly as before. The predicate FAST_BUILD itself lives in
checks/mode_policy.mojo, which is never fast-only, so a change to what FAST_BUILD means still reaches every lane.

Users: tools/lane_select.py `select` (a changed module proven fast-only before and after selects no identity
lane: identity lanes run identical builds only) and tools/release_reuse.py `tree_facts` (an identical or host
binding's closure digest leaves out proven fast-only modules, so a fast-only edit reuses the published identical
bytes; a build with candidate defines is still decided by `apply_defines`). Tests: tools/test_fast_only_modules.py.
"""
import re

#: The only imports a fast-only decision module may make: the build predicates, nothing that brings code.
ALLOWED_IMPORTS = {
    "std.sys.compile": frozenset({"is_defined"}),
    "std.sys": frozenset({"is_defined"}),
    "checks.mode_policy": frozenset({"FAST_BUILD"}),
    "core.accelerator_target": frozenset({"TARGET_HAS_NVIDIA_GPU", "TARGET_HAS_AMD_GPU", "TARGET_HAS_APPLE_GPU"}),
}

_TRIPLE = re.compile(r'"""[\s\S]*?"""')
_IS_DEFINED = re.compile(r'is_defined\s*\[\s*"[A-Za-z0-9_]+"\s*\]\s*\(\s*\)')
_TOKEN = re.compile(r"\s*(?:(?P<isdef>@ISDEF@)|(?P<op>==|!=|\(|\))|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<int>\d+))")
_COMPTIME = re.compile(r"comptime\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*Bool\s*)?=\s*([\s\S]+)$")
_FROM = re.compile(r"from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\s+\(?\s*([A-Za-z0-9_,\s]+?)\s*,?\s*\)?$")

UNKNOWN = None   # Kleene's third value


class NotProven(Exception):
    pass


def _statements(text):
    """The module's statements outside comments and string-only statements, joined across bracketed lines."""
    body = []
    pos = 0
    for m in _TRIPLE.finditer(text):
        before = text[pos:m.start()]
        # a triple-quoted string is allowed only as a statement of its own (a docstring)
        line_start = before.rsplit("\n", 1)[-1]
        if line_start.split("#", 1)[0].strip():
            raise NotProven("a string inside a statement")
        body.append(before)
        pos = m.end()
        tail = text[pos:].split("\n", 1)[0]
        if tail.split("#", 1)[0].strip():
            raise NotProven("text after a string on its line")
    body.append(text[pos:])
    code = "".join(body)
    out, cur, depth = [], [], 0
    for raw in code.splitlines():
        line = _IS_DEFINED.sub("@ISDEF@", raw).split("#", 1)[0].rstrip()
        if '"' in line or "'" in line:
            raise NotProven("a string outside a docstring or is_defined")
        if line.rstrip().endswith("\\"):
            raise NotProven("a backslash continuation")
        if not line.strip():
            continue
        if depth == 0 and line[:1] in (" ", "\t"):
            raise NotProven("an indented statement (a body)")
        cur.append(line.strip())
        depth += line.count("(") + line.count("[") - line.count(")") - line.count("]")
        if depth < 0:
            raise NotProven("unbalanced brackets")
        if depth == 0:
            out.append(" ".join(cur))
            cur = []
    if cur:
        raise NotProven("an unclosed bracket")
    return out


def _tokens(expr):
    pos, out = 0, []
    while pos < len(expr):
        if not expr[pos:].strip():
            break
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise NotProven("an expression it cannot read: %r" % expr[pos:pos + 40])
        pos = m.end()
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
    return out


def _and(a, b):
    if a is False or b is False:
        return False
    if a is True and b is True:
        return True
    return UNKNOWN


def _or(a, b):
    if a is True or b is True:
        return True
    if a is False and b is False:
        return False
    return UNKNOWN


def _not(a):
    return UNKNOWN if a is UNKNOWN else (not a)


def evaluate(expr, env):
    """Kleene value of `expr` (True, False or UNKNOWN) under `env` ({name: value}; a missing name is UNKNOWN).
    Raises NotProven for anything outside the grammar of the module docstring."""
    toks = _tokens(expr)
    i = 0

    def peek():
        return toks[i] if i < len(toks) else (None, None)

    def take():
        nonlocal i
        i += 1
        return toks[i - 1]

    def atom():
        kind, val = take() if i < len(toks) else (None, None)
        if kind == "op" and val == "(":
            v = disj()
            if take() != ("op", ")"):
                raise NotProven("a missing closing parenthesis")
        elif kind == "isdef":
            v = UNKNOWN
        elif kind == "name" and val not in ("and", "or", "not"):
            v = True if val == "True" else False if val == "False" else env.get(val, UNKNOWN)
        elif kind == "int":
            v = UNKNOWN
        else:
            raise NotProven("an unexpected token %r" % (val,))
        if peek()[0] == "op" and peek()[1] in ("==", "!="):
            take()
            atom()
            v = UNKNOWN
        return v

    def neg():
        if peek() == ("name", "not"):
            take()
            return _not(neg())
        return atom()

    def conj():
        v = neg()
        while peek() == ("name", "and"):
            take()
            v = _and(v, neg())
        return v

    def disj():
        v = conj()
        while peek() == ("name", "or"):
            take()
            v = _or(v, conj())
        return v

    v = disj()
    if i != len(toks):
        raise NotProven("trailing tokens in %r" % expr)
    return v


def proof(text):
    """(True, why) when `text` is a fast-only decision module by the rule of the module docstring, else
    (False, the first reason it is not)."""
    if text is None:
        return False, "no text"
    try:
        stmts = _statements(text)
        imported, constants = {}, []
        env = {}
        for s in stmts:
            m = _FROM.match(s)
            if m:
                module = m.group(1)
                names = [n.strip() for n in m.group(2).split(",") if n.strip()]
                allowed = ALLOWED_IMPORTS.get(module)
                if allowed is None or not names or any(n not in allowed for n in names):
                    raise NotProven("an import outside the build predicates: %s" % s[:120])
                for n in names:
                    imported[n] = module
                continue
            m = _COMPTIME.match(s)
            if not m:
                raise NotProven("a statement that is not a Boolean comptime constant: %s" % s[:120])
            name, expr = m.group(1), m.group(2)
            if name in imported or name in env:
                raise NotProven("%s is bound twice" % name)
            scope = dict(env)
            scope["FAST_BUILD"] = False if imported.get("FAST_BUILD") == "checks.mode_policy" else UNKNOWN
            if evaluate(expr, scope) is not False:
                raise NotProven("%s is not False when FAST_BUILD is False" % name)
            env[name] = False
            constants.append(name)
        if not constants:
            raise NotProven("no constant")
    except NotProven as exc:
        return False, str(exc)
    return True, "%d constant(s), each False when FAST_BUILD is False" % len(constants)


def is_fast_only(text):
    return proof(text)[0]


def fast_only_change(old_text, new_text):
    """Why an edit from `old_text` to `new_text` of one Mojo file cannot reach an identical build, or None.
    Both sides must be read and proven: a new or deleted file, or one whose old text could not be read, is left
    to the ordinary rules (its importers changed too and are attributed on their own)."""
    if new_text is None or old_text is None:
        return None
    ok_new, why_new = proof(new_text)
    if not ok_new or not proof(old_text)[0]:
        return None
    return ("a fast-only decision module before and after the edit (tools/fast_only_modules.py: %s): every "
            "identical build compiles the same False constants, so no identity lane can move" % why_new)
