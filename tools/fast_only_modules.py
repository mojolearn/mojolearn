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


# ------------------------------------------------------------------------------------------------------------
# THE IDENTICAL VIEW OF ANY MOJO FILE (lane tier-sep-classical, 2026-12-03, the orchestrator's d64_words case:
# fast-4-classical added the fast-only core/d64_words_fast.mojo and, in the shared core/d64_words.mojo, only a
# `comptime if CF_D64_DEVICE_NATIVE and is_gpu():` branch ahead of `elif is_gpu():`; the identical bodies are
# byte-equal, and the file's bytes still moved 23 build scripts' closures).
#
# `identical_view(text, false)` rewrites a file the way an identical build reads it, given `false`, the names the
# file imports that are proven False when FAST_BUILD is False (`false_names_for`: a top-level
# `comptime NAME = EXPR` of the module it is imported from whose EXPR folds to False, recursively through the
# decision modules, seeded by checks.mode_policy's FAST_BUILD). Only these rewrites, each exact in such a build:
#   * comments and blank lines go (docstrings stay byte for byte);
#   * a `comptime if C:` / `elif C:` branch of a comptime chain whose C folds to False goes with its body; when it
#     was the chain's head the next `elif` becomes `comptime if` (a following `else:` instead: not rewritten,
#     fail closed);
#   * the condition of every kept comptime branch and the value of every `comptime NAME = EXPR` is folded
#     (`X or False` is X, `False and Y` is False) and printed in one canonical form (Python's ast, which reads
#     these Boolean expressions the same way; an expression it cannot read is kept as text);
#   * an imported name no kept line uses is dropped from its import (an import left empty goes); the module it
#     came from must then be inert when unused (`inert_text`), or the caller does not take the view.
# A false name that the file binds again (a constant, a variable, a parameter, a keyword) is not taken as False.
# Anything it cannot read returns None, and the caller keeps the raw bytes (fail closed). Positions are not kept:
# reused identical bytes may carry the old line numbers in a message, never other arithmetic.
# ------------------------------------------------------------------------------------------------------------
import ast  # noqa: E402

_CODE_HEAD = re.compile(r"^comptime\s+if\s+(.+):$")
_ELIF = re.compile(r"^elif\s+(.+):$")
_CONST = re.compile(r"^comptime\s+([A-Za-z_][A-Za-z0-9_]*)\s*(:[^=]+)?=(?!=)\s*(.+)$")
_FROM_LINE = re.compile(r"^from\s+(\.*[A-Za-z_][A-Za-z0-9_.]*|\.+)\s+import\s+(.+)$")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INERT_TOP = re.compile(r"^(from\s|import\s|comptime\s+(?!assert\b)[A-Za-z_]|def\s|fn\s|struct\s|trait\s|@(?!export\b))")


class _Opaque(Exception):
    pass


def _code_part(raw):
    """(code without its comment, bracket depth change). Raises _Opaque on a string left open on the line."""
    q, d, i, out = None, 0, 0, []
    while i < len(raw):
        c = raw[i]
        if q:
            if c == "\\":
                out.append(raw[i:i + 2])
                i += 2
                continue
            if c == q:
                q = None
        elif c in "\"'":
            q = c
        elif c == "#":
            break
        elif c in "([{":
            d += 1
        elif c in ")]}":
            d -= 1
        out.append(c)
        i += 1
    if q:
        raise _Opaque("a string left open")
    code = "".join(out).rstrip()
    if code.endswith("\\"):
        raise _Opaque("a backslash continuation")
    return code, d


def _logical(text):
    """[('raw', line) | ('code', indent, statement)]: docstring lines raw, code joined across brackets."""
    out, in_doc, buf, depth, indent = [], False, None, 0, 0
    for raw in text.splitlines():
        n = raw.count('"""')
        if buf is None and (in_doc or n):
            if n % 2 == 1:
                in_doc = not in_doc
            out.append(("raw", raw.rstrip()))
            continue
        if n:
            raise _Opaque("a docstring inside a bracketed statement")
        code, d = _code_part(raw)
        if buf is None:
            if not code.strip():
                continue
            indent, buf, depth = len(code) - len(code.lstrip()), [code.strip()], d
        else:
            buf.append(code.strip())
            depth += d
        if depth < 0:
            raise _Opaque("unbalanced brackets")
        if depth == 0:
            out.append(("code", indent, " ".join(x for x in buf if x)))
            buf = None
    if buf is not None or in_doc:
        raise _Opaque("an unclosed bracket or docstring")
    return out


#: In `false`: the file reads GLOBAL_NUMERIC_MODE, NUMERIC_FAST and NUMERIC_IDENTICAL from checks.numerics, so
#: `GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL` is True and `== NUMERIC_FAST` False in an identical build (every
#: identical and host binding is compiled with -D MOJOLEARN_NUMERIC_IDENTICAL: checks/numerics.mojo
#: `_checked_numeric_mode`; a build with defines is decided elsewhere).
IDENTICAL_NUMERIC = "@GLOBAL_NUMERIC_MODE==NUMERIC_IDENTICAL"
_NUMERIC_NAMES = ("GLOBAL_NUMERIC_MODE", "NUMERIC_FAST", "NUMERIC_IDENTICAL")


def _fold_node(node, false):
    if isinstance(node, ast.Name) and node.id in false:
        return ast.Constant(False)
    if (IDENTICAL_NUMERIC in false and isinstance(node, ast.Compare) and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
            and isinstance(node.left, ast.Name) and isinstance(node.comparators[0], ast.Name)):
        a, b = node.left.id, node.comparators[0].id
        if a == "GLOBAL_NUMERIC_MODE" and b in _NUMERIC_NAMES[1:] or b == "GLOBAL_NUMERIC_MODE" and a in _NUMERIC_NAMES[1:]:
            mode = b if a == "GLOBAL_NUMERIC_MODE" else a
            return ast.Constant((mode == "NUMERIC_IDENTICAL") == isinstance(node.ops[0], ast.Eq))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        v = _fold_node(node.operand, false)
        if isinstance(v, ast.Constant) and isinstance(v.value, bool):
            return ast.Constant(not v.value)
        return ast.UnaryOp(ast.Not(), v)
    if isinstance(node, ast.BoolOp):
        vals, is_and = [], isinstance(node.op, ast.And)
        for v in (_fold_node(x, false) for x in node.values):
            if isinstance(v, ast.Constant) and isinstance(v.value, bool):
                if v.value is (not is_and):          # True in an `or`, False in an `and`: decides it
                    return ast.Constant(v.value)
                continue                             # False in an `or`, True in an `and`: drops out
            if isinstance(v, ast.BoolOp) and type(v.op) is type(node.op):
                vals.extend(v.values)
            else:
                vals.append(v)
        if not vals:
            return ast.Constant(is_and)
        return vals[0] if len(vals) == 1 else ast.BoolOp(node.op, vals)
    return node


def fold(src, false):
    """(canonical text, value or None) of one comptime expression; value is True/False when it folds to one."""
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except SyntaxError:
        return " ".join(src.split()), None
    node = ast.fix_missing_locations(_fold_node(tree.body, false))
    value = node.value if isinstance(node, ast.Constant) and isinstance(node.value, bool) else None
    return ast.unparse(node), value


def _import_names(spec):
    """[(name, local)] of `a, b as c` / `(a, b)`; raises _Opaque on anything else."""
    out = []
    for part in spec.strip().strip("()").split(","):
        bits = part.split()
        if not bits:
            continue
        if len(bits) == 1 and (_IDENT.fullmatch(bits[0]) or bits[0] == "*"):
            out.append((bits[0], bits[0]))
        elif len(bits) == 3 and bits[1] == "as" and _IDENT.fullmatch(bits[0]) and _IDENT.fullmatch(bits[2]):
            out.append((bits[0], bits[2]))
        else:
            raise _Opaque("an import it cannot read: %s" % spec[:80])
    return out


def _local_false(items, false):
    """The file's own comptime constants that fold to False (in any order: module scope allows a use before the
    definition), each bound exactly once in the file and not imported."""
    counts = {}
    for item in items:
        if item[0] != "code":
            continue
        m = _CONST.match(item[2])
        if m and not re.match(r"^comptime\s+(if|for|assert)\b", item[2]):
            counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    names = {n for n, c in counts.items() if c == 1}
    names -= _rebound([i for i in items if not (i[0] == "code" and _CONST.match(i[2]))], names)
    out, grew = set(), True
    while grew:
        grew = False
        for item in items:
            if item[0] != "code":
                continue
            m = _CONST.match(item[2])
            if m and m.group(1) in names and m.group(1) not in out and not re.match(
                    r"^comptime\s+(if|for|assert)\b", item[2]):
                if fold(m.group(3), set(false) | out)[1] is False:
                    out.add(m.group(1))
                    grew = True
    return out


def _rebound(text_items, names):
    """The names among `names` that the file binds itself (outside its imports)."""
    code = " \n".join(s for item in text_items if item[0] == "code" for s in [item[2]]
                      if not s.startswith(("from ", "import ")))
    out = set()
    for n in names:
        if re.search(r"(?<![A-Za-z0-9_.])(comptime|var|def|fn|struct|trait|alias|for)\s+%s(?![A-Za-z0-9_])" % n, code) \
                or re.search(r"(?<![A-Za-z0-9_.])%s[ \t]*(:[ \t]*[A-Za-z_][\w\[\]., \t]*)?=(?!=)" % n, code):
            out.add(n)
    return out


def identical_view(text, false, drop_imports=True):
    """(view text, [(module, [names])] kept imports, [(module, name, proven False)] dropped imports), or None
    (fail closed). `drop_imports=False` keeps every import (a package `__init__.mojo` re-exports its imports).
    A dropped name that is not proven False may still be re-exported to another file (`from <this module>
    import name`): the caller checks that no file does (release_reuse.identical_view, lane_select)."""
    try:
        items = _logical(text)
        false = set(false) - _rebound(items, false)
        false |= _local_false(items, false)
        emitted, imports, chain, skip = [], [], {}, None
        dedent, pending = [], None     # inlined `else:` bodies: [raw indent of the else, columns removed]
        for item in items:
            if item[0] == "raw":
                if skip is None:
                    line, tot = item[1], sum(b for _, b in dedent)
                    if tot and line.strip():
                        if len(line) - len(line.lstrip()) < tot:
                            raise _Opaque("a docstring left of an inlined body")
                        line = line[tot:]
                    emitted.append(("raw", line if line.strip() else ""))
                continue
            _, rind, s = item
            if pending is not None:
                if rind <= pending:
                    raise _Opaque("an empty else")
                dedent.append((pending, rind - pending))
                pending = None
            while dedent and rind <= dedent[-1][0]:
                dedent.pop()
            ind = rind - sum(b for _, b in dedent)
            if skip is not None:
                if ind > skip:
                    continue
                skip = None
            for k in [k for k in chain if k > ind]:
                del chain[k]
            is_elif, is_else = s.startswith("elif ") or s.startswith("elif("), s.startswith("else:")
            if ind in chain and not (is_elif or is_else):
                del chain[ind]
            m = _CODE_HEAD.match(s)
            if m:
                text_c, value = fold(m.group(1), false)
                chain[ind] = {"kind": "comptime", "promote": value is False}
                if value is False:
                    skip = ind
                    continue
                emitted.append(("code", ind, "comptime if %s:" % text_c))
                continue
            if is_elif and chain.get(ind, {}).get("kind") == "comptime":
                m = _ELIF.match(s)
                if not m:
                    raise _Opaque("an elif it cannot read")
                text_c, value = fold(m.group(1), false)
                if value is False:
                    skip = ind
                    continue
                head = "comptime if" if chain[ind]["promote"] else "elif"
                chain[ind]["promote"] = False
                emitted.append(("code", ind, "%s %s:" % (head, text_c)))
                continue
            if is_else and chain.get(ind, {}).get("kind") == "comptime":
                if chain[ind]["promote"]:
                    # every branch above it is dropped: an identical build compiles the else body in place
                    if s != "else:":
                        raise _Opaque("an else with a statement on its line")
                    del chain[ind]
                    pending = rind
                    continue
                emitted.append(("code", ind, s))
                continue
            if re.match(r"^(if|while)[\s(]", s):
                chain[ind] = {"kind": "runtime"}
            m = _CONST.match(s)
            if m and not re.match(r"^comptime\s+(if|for|assert)\b", s):
                text_c, _ = fold(m.group(3), false)
                emitted.append(("code", ind, "comptime %s%s = %s" % (m.group(1), (m.group(2) or "").rstrip(),
                                                                     text_c)))
                continue
            m = _FROM_LINE.match(s)
            if m:
                imports.append((len(emitted), ind, m.group(1), _import_names(m.group(2))))
                emitted.append(None)
                continue
            emitted.append(("code", ind, s))
        raw_used = set()
        for item in items:
            if item[0] == "code" and not _FROM_LINE.match(item[2]):
                raw_used.update(_IDENT.findall(item[2]))
        used = set()
        for e in emitted:
            if e is not None:
                used.update(_IDENT.findall(e[-1]))
        kept, dropped = [], []
        for pos, ind, module, names in imports:
            # a name the raw file never uses is a re-export: kept; only a name whose every use was dropped goes
            keep = [(n, loc) for n, loc in names if n == "*" or loc in used or loc not in raw_used
                    or not drop_imports]
            dropped.extend((module, n, loc in false) for n, loc in names if (n, loc) not in keep)
            if keep:
                kept.append((module, [n for n, _ in keep]))
                emitted[pos] = ("code", ind, "from %s import %s" % (module, ", ".join(
                    n if n == loc else "%s as %s" % (n, loc) for n, loc in keep)))
        lines = []
        for e in emitted:
            if e is None:
                continue
            lines.append(e[1] if e[0] == "raw" else " " * e[1] + e[2])
        return "\n".join(lines) + "\n", kept, dropped
    except _Opaque as exc:
        VIEW_WHY[0] = str(exc)
        return None


#: Why the last identical_view call returned None (diagnostics only).
VIEW_WHY = [""]


def module_false_names(text, imported_text, _seen=None):
    """The top-level constants of a module proven False when FAST_BUILD is False. `imported_text(module)` gives
    the text of a module this one imports from (or None)."""
    _seen = set() if _seen is None else _seen
    try:
        items = _logical(text)
    except _Opaque:
        return frozenset()
    env, bound = set(), {}
    for item in items:
        if item[0] != "code" or item[1] != 0:
            continue
        s = item[2]
        m = _FROM_LINE.match(s)
        if m:
            module = m.group(1)
            try:
                names = _import_names(m.group(2))
            except _Opaque:
                continue
            if module == "checks.numerics":
                for n, loc in names:
                    if n == loc and n in _NUMERIC_NAMES:
                        env.add("@" + n)
            if module == "checks.mode_policy":
                src = {"FAST_BUILD"}
            elif module in _seen or module.startswith("."):
                src = set()
            else:
                src = _module_false(module, imported_text, _seen | {module})
            for n, loc in names:
                bound[loc] = bound.get(loc, 0) + 1
                if n in src:
                    env.add(loc)
            continue
        m = _CONST.match(s)
        if m and not re.match(r"^comptime\s+(if|for|assert)\b", s):
            name = m.group(1)
            bound[name] = bound.get(name, 0) + 1
            scope = set(env)
            if "@GLOBAL_NUMERIC_MODE" in env and ("@NUMERIC_FAST" in env or "@NUMERIC_IDENTICAL" in env):
                scope.add(IDENTICAL_NUMERIC)
            if fold(m.group(3), scope)[1] is False:
                env.add(name)
    return frozenset(n for n in env if bound.get(n) == 1 and not n.startswith("@"))


def _module_false(module, imported_text, seen):
    """module_false_names of a dotted module, memoized on the reader (`false_memo`) so each module is read once.
    A module met again inside its own import chain proves nothing there (fail closed)."""
    memo = getattr(imported_text, "false_memo", None)
    if memo is not None and module in memo:
        return memo[module]
    t = imported_text(module)
    out = module_false_names(t, imported_text, seen) if t else frozenset()
    if memo is not None:
        memo[module] = out
    return out


def false_names_for(text, imported_text):
    """The names `text` imports that are proven False when FAST_BUILD is False."""
    try:
        items = _logical(text)
    except _Opaque:
        return frozenset()
    out, numeric = set(), set()
    for item in items:
        if item[0] != "code":
            continue
        m = _FROM_LINE.match(item[2])
        if not m or m.group(1).startswith("."):
            continue
        try:
            names = _import_names(m.group(2))
        except _Opaque:
            continue
        if m.group(1) == "checks.numerics":
            numeric.update(n for n, loc in names if n == loc and n in _NUMERIC_NAMES)
        if m.group(1) == "checks.mode_policy":
            src = {"FAST_BUILD"}
        else:
            src = _module_false(m.group(1), imported_text, {m.group(1)})
        out.update(loc for n, loc in names if n in src and n == loc)
    if "GLOBAL_NUMERIC_MODE" in numeric and len(numeric) >= 2 and not _rebound(items, _NUMERIC_NAMES):
        out.add(IDENTICAL_NUMERIC)
    return frozenset(out)


def inert_text(text):
    """True when a module leaves nothing in a binary that does not call it: at top level only imports, comptime
    constants, defs, structs, traits and decorators (no `@export`, no global `var`, no `comptime assert`)."""
    try:
        items = _logical(text)
    except _Opaque:
        return False
    for item in items:
        if item[0] == "code" and item[1] == 0 and not _INERT_TOP.match(item[2]):
            return False
        if item[0] == "code" and re.search(r"@export\b", item[2]):
            return False
    return True


def dotted_text_reader(read_rel):
    """imported_text for a tree: `read_rel(rel)` gives a file's text or None; a dotted module is read from
    <a/b>.mojo or <a/b>/__init__.mojo, then from bindings/ (the build's include roots)."""
    memo = {}

    def imported_text(module):
        if module not in memo:
            base = module.replace(".", "/")
            memo[module] = None
            for rel in (base + ".mojo", base + "/__init__.mojo", "bindings/" + base + ".mojo"):
                t = read_rel(rel)
                if t is not None:
                    memo[module] = t
                    break
        return memo[module]
    imported_text.false_memo = {}
    return imported_text
