#!/usr/bin/env python3
"""Light source check: every name a .mojo file USES is defined, imported or a Mojo prelude name.

Reads source text only (imports nothing of the package, compiles nothing). The companion of
`check_imports_defined.py`, which lists imports of names their module does not define; this one sees the
opposite break: a name still used in a file after its import line or its definition was removed.

Kinds (one line per finding, `file:line: kind name detail`):
  a  a name used in the file that is neither defined in it (module level, or bound in the enclosing top-level
     def / struct / trait), nor imported, nor a prelude name (PRELUDE below);
  b  an imported name the file never uses (NOT a compile break). Printed as one count line per file, kind `b`;
     an import that another file imports back from this one (a re-export) is not counted;
  c  a name defined twice at module level in one file: two non-function definitions, a function and a
     non-function, two functions whose parameter lists are the same text, or a definition that also imports
     the same name;
  d  a call whose arguments cannot match the one definition the callee resolves to (only callees that resolve
     to exactly ONE module-level `def` in the tree; the summary says how many call sites were checked);
  e  an orphan body: a line opening with a closing bracket, or indented under no block (a def header deleted
     with its body left);
  f  a member (field, method, comptime member) reached through a value whose struct is KNOWN, that the struct
     does not have: in `x.a`, `x.a.b`, `p[].a`, x is a parameter or `var` annotated `S` (or a std pointer
     `UnsafePointer[S, ...]` / `MutPointer[S, ...]`, after which `p[]` is an S), `var x = S(...)`, `self` /
     `Self` inside struct S, or S itself (`S.member`); a module-level type alias (`comptime _Call =
     MutPointer[MemberCall, ...]`) is followed; after `.a` the chain continues with field a's declared type.
     S must resolve to exactly one top-level struct of the tree; its members are its own declarations plus
     those of every trait of the tree it conforms to (std traits add only `__*__` names and STD_MEMBERS); a
     struct with `__getattr__` or defined twice in its file is not checked. A block-local x counts only when
     every binding of it in its top-level block declares the same type. The summary says how many member
     tests ran.

How a name resolves (two scopes, conservative): a top-level `def`/`struct`/`trait` block is ONE scope holding
every name bound anywhere inside it (parameters of it and of nested defs, `var`/`comptime`/`alias`/`ref`
locals, plain `x =` targets, `for` targets, `as` names, `except e`, nested def names, struct fields and
methods); the module scope holds every module-level definition and every imported name (`from M import a as b`
binds `b`; `import M.N as D` binds `D`; `import M.N` binds `M`; `from M import *` binds every name module M
defines or imports, and a `*` import of a module this tool cannot read turns kind (a) off for that file). A
use is a name token that is not an attribute (`.name`), not a keyword argument (`f(name=...)`), not a
decorator and not in a binding position. Module files resolve as the C library build does (`-I .`; the old
second root `-I bindings` went with the old package, 2026-12-08) plus the importer's own directory, and leading dots are relative; a module that resolves to several files counts a
name as defined if ANY of them defines it. Every shortcut errs toward FEWER findings: a name bound anywhere
in a block is taken as bound in all of it, so a use that a local of the same name shadows elsewhere in the
block is not seen (`--stats` counts those shadowed uses).

PRELUDE: the names a Mojo 1.2 file may use without an import. Built from the tree itself: every name used,
and neither defined nor imported, in the Python-free files of core/ at the last compiled commit (f2ed0dbf1e;
`--learn core` prints that list with counts), read by hand (every one is a Mojo builtin, prelude type, trait,
function or MLIR escape); then the names the compiled tree used elsewhere without import that are prelude
names too (the calibration step of lane UN, wave 6: each is listed in PRELUDE_CALIBRATED with where it was
seen). Names starting `__mlir` are MLIR escapes and always resolve.

Usage:
  python3 tools/ops/check_names_used_defined.py [ROOT] [--kinds acdef] [--base FILE] [--stats] [--learn DIR]
          [--jobs N] [--files F ...]
ROOT defaults to the repository holding this file; modules resolve under its import root ROOT/src first. Files are
`git ls-files '*.mojo'` when ROOT is a git
checkout, else every .mojo under ROOT. --kinds defaults to abcdef. With --base, findings of kinds a, c, d,
e and f that are in FILE (lines compared without their line number) are not printed and do not fail; rc is
1 when any other finding of the selected kinds is printed, else 0. Kind b never fails. Work is split per file over --jobs workers (default:
every core of the machine)."""
import argparse
import multiprocessing
import os
import re
import subprocess
import sys

#: The Mojo import root, relative to ROOT (2026-12-09, the move under src/). Files keep their repository paths
#: inside the tool; a file under it is PRINTED import-root-relative (`core/x.mojo`), as the base file lists it.
SRC = 'src'


def shown(path):
    return path[len(SRC) + 1:] if path.startswith(SRC + '/') else path

# ---------------------------------------------------------------------------------------------- lexing

_TOKEN = re.compile(r'''
 (?P<tstr>(?<![\w])(?:[rRbBtTfFuU]{1,2})?(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'))
|(?P<str>(?<![\w])(?:[rRbBtTfFuU]{1,2})?(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))
|(?P<com>\#[^\n]*)
|(?P<bt>`[^`\n]*`)
|(?P<cont>\\\r?\n)
|(?P<nl>\r?\n)
|(?P<ws>[ \t\f\r]+)
|(?P<num>\d[\w.]*|\.\d\w*)
|(?P<name>[A-Za-z_]\w*)
|(?P<op>->|\*\*=?|//=?|==|!=|<=|>=|:=|<<=?|>>=?|[-+*/%&|^@~]=|\.\.\.|[^\s\w])
''', re.X)

KEYWORDS = frozenset('''
def fn struct trait comptime var alias let ref mut out read owned inout deinit raises return if elif else for
while in not and or is pass break continue try except finally raise with as from import del global nonlocal
lambda yield assert True False None async await match case where capturing escaping imm thin abi unified
'''.split())
CONVENTIONS = frozenset('out mut read owned inout var ref deinit imm'.split())
OPEN = {'(': ')', '[': ']', '{': '}'}
CLOSE = frozenset(')]}')


class Tok:
    __slots__ = ('k', 't', 'ln')

    def __init__(self, k, t, ln):
        self.k, self.t, self.ln = k, t, ln


def logical_lines(text):
    """[(indent, [Tok])]: the file's logical lines (a newline inside brackets or after a backslash continues
    the line). Strings, docstrings, comments and backtick names are dropped as code (a string is kept as one
    `s` token so bracket and argument structure stays intact)."""
    out = []
    cur = []
    depth = 0
    ln = 1
    line_start = 0
    indent = 0
    for m in _TOKEN.finditer(text):
        kind = m.lastgroup
        s = m.group()
        if kind in ('nl', 'cont'):
            if kind == 'nl' and depth == 0 and cur:
                out.append((indent, cur))
                cur = []
            ln += 1
            line_start = m.end()
            continue
        if kind in ('ws', 'com'):
            continue
        if not cur:
            pre = text[line_start:m.start()]
            indent = len(pre.expandtabs(4)) if pre.strip() == '' else indent
        if kind in ('tstr', 'str', 'bt'):
            cur.append(Tok('s', '', ln))
            ln += s.count('\n')
            if '\n' in s:
                line_start = m.start() + s.rfind('\n') + 1
            continue
        if kind == 'op':
            if s in OPEN:
                depth += 1
            elif s in CLOSE:
                depth = max(0, depth - 1)
        cur.append(Tok({'name': 'n', 'num': 'd', 'op': 'o'}[kind], s, ln))
    if cur:
        out.append((indent, cur))
    return out


def group_end(toks, i):
    """Index of the bracket closing toks[i] (an opener), or len(toks)-1."""
    d = 0
    for j in range(i, len(toks)):
        t = toks[j].t
        if toks[j].k == 'o':
            if t in OPEN:
                d += 1
            elif t in CLOSE:
                d -= 1
                if d == 0:
                    return j
    return len(toks) - 1


def split_items(toks, i, j):
    """The comma-separated items between toks[i] (opener) and toks[j] (closer), as index lists."""
    items, cur, d = [], [], 0
    for k in range(i + 1, j):
        t = toks[k]
        if t.k == 'o':
            if t.t in OPEN:
                d += 1
            elif t.t in CLOSE:
                d -= 1
            elif t.t == ',' and d == 0:
                items.append(cur)
                cur = []
                continue
        cur.append(k)
    if cur:
        items.append(cur)
    return items


# ---------------------------------------------------------------------------------------------- parsing

def parse_params(toks, i, j):
    """Parameters of a def's (...) group between toks[i] and toks[j]: [(name, has_default, kind)] with kind in
    pos, kw (keyword-only), var (*args), varkw (**kwargs), out (the result slot: never passed), and the
    set of token indices that are binding positions."""
    params, binds = [], set()
    kwonly = False
    for it in split_items(toks, i, j):
        if not it:
            continue
        ts = [toks[k] for k in it]
        if len(ts) == 1 and ts[0].t in ('/', '//'):
            continue
        if len(ts) == 1 and ts[0].t == '*':
            kwonly = True
            continue
        p = 0
        star = ''
        conv = None
        while p < len(ts) and ts[p].k == 'n' and ts[p].t in CONVENTIONS and p + 1 < len(ts) and \
                ts[p + 1].t in ('*', '**'):
            conv = ts[p].t      # var **kwargs
            p += 1
        if p < len(ts) and ts[p].t in ('*', '**'):
            star = ts[p].t
            p += 1
        while p < len(ts) and ts[p].k == 'n' and ts[p].t in CONVENTIONS and p + 1 < len(ts) and \
                (ts[p + 1].k == 'n' or ts[p + 1].t == '['):
            conv = ts[p].t
            p += 1
            if p < len(ts) and ts[p].t == '[':
                p = group_end(ts, p) + 1
        if p >= len(ts) or ts[p].k != 'n':
            continue
        name = ts[p].t
        binds.add(it[p])
        has_def = any(t.t == '=' for t in ts[p + 1:] if t.k == 'o') and _top_level_eq(ts, p + 1)
        if conv == 'out':
            kind = 'out'
        elif star == '*':
            kind = 'var'
            kwonly = True
        elif star == '**':
            kind = 'varkw'
        else:
            kind = 'kw' if kwonly else 'pos'
        params.append((name, has_def, kind, _annotation(ts, p, len(ts)) or ('Self' if name == 'self' and
                                                                           p + 1 >= len(ts) else None)))
    return params, binds


# std pointer types whose `p[]` is a value of their first parameter
PTR_TYPES = frozenset('UnsafePointer Pointer MutPointer ImmPointer OwnedPointer ArcPointer'.split())


def _type_expr(ts, r, n):
    """(descriptor, end) of the type expression at ts[r]: 'S' for `S` / `S[...]`, '*S' for a std pointer type
    whose first parameter is `S` / `S[...]`, None for anything else (dotted, a parameter expression, ...)."""
    if r >= n or ts[r].k != 'n':
        return None, r
    name = ts[r].t
    e = r + 1
    if e < n and ts[e].t == '[':
        g = group_end(ts, e)
        if name in PTR_TYPES:
            items = split_items(ts, e, g)
            first = [ts[k] for k in items[0]] if items else []
            if first and first[0].k == 'n' and (len(first) == 1 or (first[1].t == '[' and
                                                                    group_end(first, 1) == len(first) - 1)):
                return '*' + first[0].t, g + 1
            return None, g + 1
        return name, g + 1
    if name in PTR_TYPES:
        return None, e
    return name, e


def _annotation(ts, q, n):
    """The type descriptor (`_type_expr`) of `x: T` (optionally `= ...` after it) with x at ts[q], else None."""
    if q + 2 >= n or ts[q + 1].t != ':':
        return None
    desc, e = _type_expr(ts, q + 2, n)
    return desc if e >= n or ts[e].t == '=' else None


def _decl_type(ts, q, n):
    """The type name a `var x: T [= ...]` or `var x = T(...)` / `var x = T[...](...)` (the whole right-hand side
    one call) declares for x at ts[q], else None."""
    if q + 1 < n and ts[q + 1].t == ':':
        return _annotation(ts, q, n)
    if q + 2 < n and ts[q + 1].t == '=' and ts[q + 2].k == 'n':
        r = q + 3
        if r < n and ts[r].t == '[':
            r = group_end(ts, r) + 1
        if r < n and ts[r].t == '(' and group_end(ts, r) == n - 1:
            return ts[q + 2].t
    return None


def _top_level_eq(ts, start):
    d = 0
    for t in ts[start:]:
        if t.k == 'o':
            if t.t in OPEN:
                d += 1
            elif t.t in CLOSE:
                d -= 1
            elif t.t == '=' and d == 0:
                return True
    return False


def bracket_param_binds(toks, i, j):
    """Binding positions in a def's or struct's [...] parameter group."""
    binds = set()
    for it in split_items(toks, i, j):
        ts = [toks[k] for k in it]
        p = 0
        while p < len(ts) and ts[p].t in ('*', '**'):
            p += 1
        while p < len(ts) and ts[p].k == 'n' and ts[p].t in CONVENTIONS and p + 1 < len(ts) and ts[p + 1].k == 'n':
            p += 1
        if p < len(ts) and ts[p].k == 'n' and ts[p].t not in KEYWORDS:
            nxt = ts[p + 1].t if p + 1 < len(ts) else ''
            if nxt in (':', '', '='):
                binds.add(it[p])
    return binds


def call_args(toks, i, j):
    """(positional count, [keyword names]) of a call's (...) group, or None if it unpacks (*x, **x)."""
    pos, kws = 0, []
    for it in split_items(toks, i, j):
        if not it:
            continue
        ts = [toks[k] for k in it]
        if ts[0].t in ('*', '**'):
            return None
        if len(ts) >= 2 and ts[0].k == 'n' and ts[1].t == '=':
            kws.append(ts[0].t)
        else:
            pos += 1
    return pos, kws


def parse_file(path, text):
    """Everything kind a-d needs from one file, as plain data."""
    lines = logical_lines(text)
    module_defs = []          # (name, kind, line, sigtext, params or None)
    imports = []              # (module, name, alias, line)   name '*' for star; plain import: name None
    scopes = {0: set()}       # scope id -> bound names (0: module-level statements' own names)
    uses = []                 # (name, line, scope, call) call = (pos, kws) / None / False (not a call)
    attrs = []                # (name, attribute, line, scope) of every `name.attribute`
    chains = []               # (name, steps, line, scope) of every `name.a[].b...` (kind f)
    stack = []                # (indent, kind, scope, tag): tag = struct/trait name (top level), 'fn' (nested def)
    decls = {}                # scope -> name -> {declared type name, or None (any binding whose type is not read)}
    structs = {}              # top-level struct/trait name -> dict(kind, members, traits, params)
    scope_struct = {}         # scope of a top-level struct -> its name
    aliases = {}              # module-level `comptime X = <type>` -> the type's descriptor (None: not a type)
    pending = []              # uses on decorator lines, given the scope of the def they decorate
    next_scope = 1
    structure = []            # (line, what): kind e
    prev_orphan = False
    for indent, toks in lines:
        while stack and stack[-1][0] >= indent:
            stack.pop()
        orphan = (indent > 0 and not stack) or (toks[0].k == 'o' and toks[0].t in CLOSE)
        if orphan and not prev_orphan:
            structure.append((toks[0].ln, 'a closing bracket opens the line' if toks[0].t in CLOSE else
                              'an indented line under no block (a body whose header was deleted?)'))
        prev_orphan = orphan
        owner = next((s for s in stack if s[1] == 'def'), None)
        scope = owner[2] if owner else 0
        first = toks[0]
        # --- imports
        if first.t == 'from' and first.k == 'n':
            k = 1
            mod = ''
            while k < len(toks) and toks[k].t != 'import':
                mod += toks[k].t
                k += 1
            for it in (split_items(toks, k + 1, group_end(toks, k + 1)) if k + 1 < len(toks) and
                       toks[k + 1].t == '(' else split_items(toks, k, len(toks))):
                ts = [toks[q] for q in it]
                if not ts:
                    continue
                if ts[0].t == '*':
                    imports.append((mod, '*', None, first.ln))
                elif ts[0].k == 'n':
                    alias = ts[2].t if len(ts) >= 3 and ts[1].t == 'as' else ts[0].t
                    imports.append((mod, ts[0].t, alias, ts[0].ln))
            continue
        if first.t == 'import' and first.k == 'n':
            for it in split_items(toks, 0, len(toks)):
                ts = [toks[q] for q in it]
                if not ts:
                    continue
                mod = ''
                q = 0
                while q < len(ts) and ts[q].t != 'as':
                    mod += ts[q].t
                    q += 1
                alias = ts[q + 1].t if q + 1 < len(ts) else mod.split('.')[0]
                imports.append((mod, None, alias, first.ln))
            continue
        binds = set()          # token indices in binding positions
        typed = {}             # binding token index -> declared type name (var x: T / var x = T(...))
        skip = set()           # token indices that are not uses
        is_header = None
        p = 0
        if first.t == '@':
            # a decorator: its own name is not a use; its arguments are
            skip.update((0, 1))
            p = len(toks)
        head = toks[0].t if toks[0].k == 'n' else ''
        if head in ('def', 'fn') and len(toks) > 1 and toks[1].k == 'n':
            name = toks[1].t
            binds.add(1)
            q = 2
            sig_params = None
            if q < len(toks) and toks[q].t == '[':
                e = group_end(toks, q)
                binds |= bracket_param_binds(toks, q, e)
                q = e + 1
            if q < len(toks) and toks[q].t == '(':
                e = group_end(toks, q)
                sig_params, b2 = parse_params(toks, q, e)
                binds |= b2
                sigtext = ' '.join(t.t for t in toks[q:e + 1])
            else:
                sigtext = ''
            is_header = ('def', name, sigtext, sig_params)
        elif head in ('struct', 'trait') and len(toks) > 1 and toks[1].k == 'n':
            binds.add(1)
            q = 2
            sparams = set()
            if len(toks) > 2 and toks[2].t == '[':
                e = group_end(toks, 2)
                b3 = bracket_param_binds(toks, 2, e)
                binds |= b3
                sparams = {toks[k].t for k in b3}
                q = e + 1
            traits = []
            if q < len(toks) and toks[q].t == '(':
                traits = [t.t for t in toks[q + 1:group_end(toks, q)] if t.k == 'n']
            is_header = (head, toks[1].t, '', None)
            if not stack:
                if toks[1].t in structs:
                    structs[toks[1].t]['dup'] = True      # two definitions (comptime arms): not checked
                else:
                    structs[toks[1].t] = dict(kind=head, members=set(), traits=traits, params=sparams, dup=False,
                                              fields={})
        # --- generic binding positions inside the line
        n = len(toks)
        depth = 0
        stmt_start = True
        i = 0
        while i < n:
            t = toks[i]
            if t.k == 'o':
                if t.t in OPEN:
                    depth += 1
                elif t.t in CLOSE:
                    depth -= 1
                elif t.t == ':=' and i > 0 and toks[i - 1].k == 'n':
                    binds.add(i - 1)
                i += 1
                continue
            if t.k != 'n':
                i += 1
                continue
            w = t.t
            if w in ('var', 'comptime', 'alias', 'let', 'ref') and i + 1 < n:
                # var a, b: T = ...; comptime X = ...; ref x = ...; not `comptime if/for/assert`
                q = i + 1
                if w == 'ref' and q < n and toks[q].t == '[':
                    q = group_end(toks, q) + 1
                while q < n and toks[q].k == 'n' and toks[q].t not in KEYWORDS:
                    nxt = toks[q + 1].t if q + 1 < n else ''
                    if nxt in ('=', ':', ',', '', ')', ']', 'in', '['):
                        if nxt == '[' and w != 'comptime':
                            break
                        binds.add(q)
                        if w == 'var' and q == i + 1 and nxt in ('=', ':'):
                            typed[q] = _decl_type(toks, q, n)
                    if nxt == ',':
                        q += 2
                        continue
                    break
            elif w == 'for':
                q = i + 1
                while q < n and toks[q].t != 'in':
                    if toks[q].k == 'n' and toks[q].t not in KEYWORDS:
                        binds.add(q)
                    q += 1
            elif w == 'as' and i + 1 < n and toks[i + 1].k == 'n':
                binds.add(i + 1)
            elif w == 'except' and i + 2 < n + 1 and i + 1 < n and toks[i + 1].k == 'n' and \
                    (i + 2 >= n or toks[i + 2].t == ':'):
                binds.add(i + 1)
            elif w in ('global', 'nonlocal'):
                q = i + 1
                while q < n:
                    if toks[q].k == 'n':
                        skip.add(q)
                    q += 1
            i += 1
        # statement-level assignment targets: a, b = ...; x: T = ...; x += ...
        if not is_header and toks[0].k == 'n' and toks[0].t not in KEYWORDS:
            q = 0
            names = []
            while q < n and toks[q].k == 'n' and toks[q].t not in KEYWORDS:
                names.append(q)
                if q + 1 < n and toks[q + 1].t == ',':
                    q += 2
                    continue
                q += 1
                break
            if q < n and toks[q].t in ('=', ':') and names:
                binds.update(names)
        # --- uses (a top-level header's own uses, its parameter types and defaults, resolve in its new scope)
        use_scope = scope
        if is_header and owner is None:
            use_scope = next_scope
        # a parametric alias (`comptime Words[W: DType] = MutPointer[Scalar[W], ...]`): its parameters are names of its
        # own statement. At module level they get a scope of that one statement, never the module's (a W used elsewhere
        # in the file is still a finding); inside a block they are bound in the block, as a nested def's are.
        if head in ('comptime', 'alias') and n > 2 and toks[1].k == 'n' and toks[1].t not in KEYWORDS and \
                toks[2].t == '[':
            given = bracket_param_binds(toks, 2, group_end(toks, 2))
            skip |= given
            if owner is None:
                use_scope = next_scope
                next_scope += 1
                scopes[use_scope] = {toks[k].t for k in given}
            else:
                scopes[scope] |= {toks[k].t for k in given}
        if is_header:
            # a decorator's arguments name the decorated def's parameters (`@__llvm_metadata(...WM * WN...)`)
            uses.extend((nm, ln, use_scope, c) for nm, ln, c in pending)
            pending = []
        elif first.t != '@' and pending:
            uses.extend((nm, ln, scope, c) for nm, ln, c in pending)
            pending = []
        line_uses = pending if first.t == '@' else None
        for i, t in enumerate(toks):
            if t.k != 'n' or i in binds or i in skip or t.t in KEYWORDS:
                continue
            prev = toks[i - 1].t if i > 0 else ''
            if prev == '.' and toks[i - 1].k == 'o':
                continue
            if prev == '@':
                continue
            nxt = toks[i + 1].t if i + 1 < n else ''
            if nxt == '=' and prev in ('(', ',', '['):
                continue      # a keyword argument / parameter
            if nxt == '.' and i + 2 < n and toks[i + 2].k == 'n':
                attrs.append((t.t, toks[i + 2].t, t.ln, use_scope))
            if nxt in ('.', '['):
                # kind f: the member chain after the name: `.member` and empty-subscript dereference `[]` steps
                steps = []
                q = i + 1
                while q + 1 < n:
                    if toks[q].k == 'o' and toks[q].t == '.' and toks[q + 1].k == 'n':
                        steps.append(toks[q + 1].t)
                    elif toks[q].t == '[' and toks[q + 1].t == ']':
                        steps.append('[]')
                    else:
                        break
                    q += 2
                if any(s != '[]' for s in steps):
                    chains.append((t.t, tuple(steps), t.ln, use_scope))
            call = False
            q = i + 1
            if q < n and toks[q].t == '[':
                q = group_end(toks, q) + 1
            if q < n and toks[q].t == '(':
                call = call_args(toks, q, group_end(toks, q))
            if line_uses is not None:
                line_uses.append((t.t, t.ln, call))
            else:
                uses.append((t.t, t.ln, use_scope, call))
        # --- record bindings
        bound = {toks[k].t for k in binds}
        # --- kind f: declared types of block-local names, and the members of a top-level struct / trait
        # (its fields, methods and comptime members: names declared at its own level, under no method)
        ptypes = {p[0]: p[3] for p in is_header[3]} if is_header and is_header[3] else {}
        decl_scope = (next_scope if owner is None else scope) if is_header else scope
        if decl_scope:
            dl = decls.setdefault(decl_scope, {})
            for k in binds:
                if is_header and k == 1:
                    continue
                nm = toks[k].t
                dl.setdefault(nm, set()).add(ptypes.get(nm) if is_header else typed.get(k))
        if stack and stack[0][3] in structs and all(s[3] != 'fn' for s in stack[1:]):
            st = structs[stack[0][3]]
            if is_header and head in ('def', 'fn'):
                st['members'].add(toks[1].t)
            elif head in ('var', 'comptime', 'alias', 'let'):
                st['members'] |= bound
                if len(toks) > 2 and toks[1].k == 'n' and toks[2].t in (':', '=', ','):
                    st['members'].add(toks[1].t)      # a field named like a keyword (`var owned: Bool`)
                    if head == 'var' and toks[2].t == ':':
                        ft = st['fields']
                        # a field declared twice (comptime arms) with two types has no known type
                        a_t = _annotation(toks, 1, len(toks))
                        ft[toks[1].t] = a_t if ft.get(toks[1].t, a_t) == a_t else None
        if not stack and head in ('comptime', 'alias') and len(toks) > 3 and toks[1].k == 'n' and toks[2].t == '=':
            a_t, e = _type_expr(toks, 3, len(toks))
            nm = toks[1].t
            # a type alias: the whole right-hand side one type; defined twice with two meanings: unknown
            a_t = a_t if e == len(toks) else None
            aliases[nm] = a_t if aliases.get(nm, a_t) == a_t else None
        if is_header:
            kind, name, sigtext, params = is_header
            if owner is None:
                module_defs.append((name, kind, toks[1].ln, sigtext, params if kind == 'def' else None))
                if kind == 'struct' or kind == 'trait' or kind == 'def':
                    sc = next_scope
                    next_scope += 1
                    scopes[sc] = bound - {name}
                    if kind == 'struct' and not structs[name]['dup']:
                        scope_struct[sc] = name
                    stack.append((indent, 'def', sc, name if kind != 'def' else None))
                    continue
            else:
                scopes[scope] |= bound
                stack.append((indent, 'blk', scope, 'fn' if kind == 'def' else None))
                continue
        if owner is None and not is_header and head in ('comptime', 'var', 'alias', 'let') and \
                not (len(toks) > 1 and toks[1].t in ('if', 'for', 'assert', 'elif')):
            for k in sorted(binds):
                if k == 1 or (k > 1 and toks[k - 1].t == ','):
                    module_defs.append((toks[k].t, head, toks[k].ln, '', None))
                    break
            scopes[0] |= bound
        else:
            scopes[scope] |= bound
        if toks[-1].t == ':' or (head in ('else', 'try', 'finally') and len(toks) >= 2):
            stack.append((indent, 'blk', scope, None))
    uses.extend((nm, ln, 0, c) for nm, ln, c in pending)
    return dict(defs=module_defs, imports=imports, scopes=scopes, uses=uses, structure=structure, attrs=attrs,
                decls=decls, structs=structs, scope_struct=scope_struct, chains=chains,
                aliases=aliases)


# ---------------------------------------------------------------------------------------------- resolution

def module_files(module, importer, known):
    """Tracked files MODULE can mean from IMPORTER (as tools/metal_float64_lint.py: roots `.`, the
    importer's directory; leading dots are relative)."""
    if module.startswith('.'):
        dots = len(module) - len(module.lstrip('.'))
        base = os.path.dirname(importer)
        for _ in range(dots - 1):
            base = os.path.dirname(base)
        bases = [base + '/' if base else '']
        parts = [p for p in module.lstrip('.').split('.') if p]
    else:
        parts = module.split('.')
        d = os.path.dirname(importer)
        # the import root src/ first (2026-12-09, the move under src/: the build's `-I src`), then the repository
        # root (experiments/, bench/, tests/ import their own trees), then the importer's directory
        bases = [SRC + '/', ''] + ([d + '/'] if d else [])
    out = []
    for b in bases:
        stem = b + '/'.join(parts)
        for cand in (stem + '.mojo', stem + '/__init__.mojo'):
            if cand in known and cand not in out:
                out.append(cand)
        if not parts:
            cand = b + '__init__.mojo'
            if cand in known and cand not in out:
                out.append(cand)
    return out


# `--learn core` over f2ed0dbf1e: the 60 names the 491 Python-free core files use without import.
PRELUDE = frozenset('''
AnyType Array Bool Copyable DType Defaultable Deinitable Dict Error Float16 Float32 Float64
Boolable ImmUntrackedOrigin ImplicitlyCopyable Int IntLiteral Int16 Int32 Int64 Int8 List Movable MutAnyOrigin MutOrigin
MutPointer MutUntrackedOrigin NoneType Optional Origin Pointer SIMD Scalar Self Sized Some Span StaticString
String StringSlice TrivialRegisterPassable Tuple UInt UInt128 UInt16 UInt32 UInt64 UInt8 UnsafePointer
Writable Writer abs atol chr hex len max min open ord print range rebind swap
'''.split())

# Calibration on f2ed0dbf1e (lane UN): prelude names the compiled tree uses without import outside core/.
#   _                      the discard target (`_ = f()`), any file
#   alloc                  autograd/import_reader.mojo:1627 (`alloc[OnnxGraph](1)`)
#   __functions_in_module  the TestSuite discovery builtin, checks/batch_invariance_main.mojo:35 and 858 others
#   sort                   gbdt/grid_creator/binarization.mojo:367 and 8 other compiled files (`sort(span)`)
#   debug_assert           gbdt/host/gbdt_oracle.mojo:2474
#   type_of                gbdt/methods/greedy_subsets_searcher/greedy_search_helper.mojo:5087
#   Equatable              extratrees/impl/decisiontree/flatnode.mojo:114 (a trait conformance)
#   Int128                 extratrees/checks/fixed_point.mojo:239 (beside UInt128 of the core list)
#   atof                   ensemble/checks/philox_check.mojo:513 (beside atol of the core list)
#   SIMDLength             cholesky/checks/fast_trsm.mojo:331 (a SIMD width parameter's type)
#   materialize            dbscan/checks/dbscan_check.mojo:438 (`materialize[_SB_XY]()`)
#   BFloat16               tests/native/parity_b_common.mojo:59 (w406, 2026-12-16): the std scalar alias beside Float16 of
#                          the core list (std builtin simd, in the prelude); the file is compiled by the linked checks
#                          (tools/ops/native_testsuite.sh link, package `native`) with no import of it
# NOT prelude: InlineArray. Mojo 1.2 spells it Array (1346f25b45 'Use current Mojo array and origin type names',
# 521990e4c4 'nlme InlineArray -> Array'); no code line of f2ed0dbf1e uses InlineArray, so a use is a break.
PRELUDE_CALIBRATED = frozenset('''
_ alloc __functions_in_module sort debug_assert type_of Equatable Int128 atof SIMDLength materialize BFloat16
'''.split())

_G = {}


def _init_worker(g):
    _G.update(g)


def _parse_job(path):
    try:
        with open(os.path.join(_G['root'], path), encoding='utf-8', errors='replace') as fh:
            text = fh.read()
    except OSError:
        return path, None
    return path, parse_file(path, text)


def _exports(f, parsed, known, seen=None):
    """Names module file f makes importable: its module-level definitions and its imports (and, through a
    `*` import, those of the module it names)."""
    seen = seen if seen is not None else set()
    if f in seen or f not in parsed or parsed[f] is None:
        return set()
    seen.add(f)
    pf = parsed[f]
    out = {d[0] for d in pf['defs']}
    for mod, name, alias, _ln in pf['imports']:
        if name == '*':
            for g in module_files(mod, f, known):
                out |= _exports(g, parsed, known, seen)
        else:
            out.add(alias)
    return out


def _resolve_def(f, name, parsed, known, seen=None):
    """The ONE module-level def `name` resolves to from file f ([(file, params)] of every candidate)."""
    seen = seen if seen is not None else set()
    if (f, name) in seen or f not in parsed or parsed[f] is None:
        return []
    seen.add((f, name))
    pf = parsed[f]
    # a local def and an imported def of the same name do not compile (check c reports it); both are
    # collected here so a call still resolves to some candidate while that error stands
    out = [(f, d[1], d[4]) for d in pf['defs'] if d[0] == name]
    for mod, iname, alias, _ln in pf['imports']:
        if iname == '*':
            for g in module_files(mod, f, known):
                out += _resolve_def(g, name, parsed, known, seen)
        elif alias == name and iname:
            files = module_files(mod, f, known)
            if not files:
                return [('?', 'unknown', None)]
            for g in files:
                out += _resolve_def(g, iname, parsed, known, seen)
    return out


def _arity_problem(params, call):
    pos_n, kws = call
    pos = [p for p in params if p[2] == 'pos']
    kwo = [p for p in params if p[2] == 'kw']
    has_var = any(p[2] == 'var' for p in params)
    has_varkw = any(p[2] == 'varkw' for p in params)
    if pos_n > len(pos) and not has_var:
        return 'takes at most %d positional, given %d' % (len(pos), pos_n)
    filled = {p[0] for p in pos[:pos_n]}
    names = {p[0] for p in pos} | {p[0] for p in kwo}
    for k in kws:
        if k in filled:
            return 'keyword %s also given positionally' % k
        if k not in names and not has_varkw:
            return 'no parameter named %s' % k
    for p in pos + kwo:
        if not p[1] and p[0] not in filled and p[0] not in kws:
            return 'parameter %s not given (%d positional, keywords %s)' % (p[0], pos_n, ','.join(kws) or '-')
    return None


# Kind f: members a struct has without declaring them. Names starting `__` (lifecycle and operator methods,
# those decorators and std traits supply) are never checked; these are the non-dunder default methods of the
# std traits the tree conforms to (Copyable.copy; Writable).
STD_MEMBERS = frozenset('copy write_to write_repr_to'.split())


def _struct_members(f, name, parsed, known, memo, seen=frozenset()):
    """Every member name of the top-level struct or trait `name` of file f (fields, methods, comptime members,
    its [...] parameters), with the members of each conformed trait the tree defines; None when that cannot be
    known (a conformance resolving to something other than one trait of the tree; std traits, which the tree
    does not define, add only dunders and STD_MEMBERS), the struct defines `__getattr__`, or it is defined
    twice in its file."""
    key = (f, name)
    if key in memo:
        return memo[key]
    if key in seen:
        return set()
    pf = parsed.get(f)
    st = pf['structs'].get(name) if pf else None
    if not st or st['dup']:
        memo[key] = None
        return None
    mem = set(st['members']) | st['params']
    res = mem
    if '__getattr__' in mem:
        res = None
    else:
        for tr in st['traits']:
            c = _resolve_def(f, tr, parsed, known)
            if not c or (len(c) == 1 and c[0][0] == '?'):
                continue          # not defined in the tree: a std trait
            if len(c) != 1 or c[0][1] != 'trait':
                res = None
                break
            sub = _struct_members(c[0][0], tr, parsed, known, memo, seen | {key})
            if sub is None:
                res = None
                break
            mem |= sub
    memo[key] = res
    return res


def _through_aliases(desc, ctx, parsed, known):
    """(desc, ctx) with a module-level type alias (`comptime _Call = MutPointer[MemberCall, ...]`) replaced by
    the type it names, resolved in the alias's own file; (None, ctx) when the alias is not a plain type."""
    for _ in range(8):
        star = desc.startswith('*')
        name = desc.lstrip('*')
        c = _resolve_def(ctx, name, parsed, known)
        if len(c) != 1 or c[0][1] not in ('comptime', 'alias'):
            return desc, ctx
        a = parsed[c[0][0]]['aliases'].get(name)
        if a is None or (star and a.startswith('*')):
            return None, ctx
        desc, ctx = ('*' if star else '') + a, c[0][0]
    return None, ctx


def _member_findings(path, pf, module_names, out, stats):
    """Kind f: in `x.a`, `x.a.b`, `p[].a` (a chain of members and pointer dereferences), a member the struct
    at that point of the chain does not have. The struct is known only from declarations: x a parameter or
    `var` annotated `S` (or a std pointer `UnsafePointer[S, ...]`, then `x[]` is an S), `var x = S(...)`,
    `self` / `Self` inside struct S, `S.member` with S the struct itself; after `.a`, the type of field a as
    S declares it. S must resolve to exactly one struct of the tree, and its members must be knowable
    (`_struct_members`). A block-local name counts only when EVERY binding of it in its top-level block
    declares the same type (any other binding, `for`, `as`, a plain `x =`, makes it unknown). The chain stops
    at the first step whose type is not known."""
    parsed, known = _G['parsed'], _G['known']
    memo = _G.setdefault('member_memo', {})
    record = _G.get('record')
    for base_name, steps, ln, scope in pf.get('chains', ()):
        desc = None
        static = False
        local = scope and base_name in pf['scopes'].get(scope, ())
        here = pf['scope_struct'].get(scope)
        if base_name == 'Self' and not local:
            desc, static = here, True
        elif local:
            types = pf['decls'].get(scope, {}).get(base_name)
            if not types or len(types) != 1:
                continue
            desc = next(iter(types))
        elif base_name in module_names:
            desc, static = base_name, True
        ctx = path
        for k, step in enumerate(steps):
            if desc is None:
                break
            if desc in ('Self', '*Self'):
                if not here:
                    break
                desc = desc[:-4] + here
            desc, ctx = _through_aliases(desc, ctx, parsed, known)
            if desc is None:
                break
            if step == '[]':
                if not desc.startswith('*'):
                    break
                desc = desc[1:]
                continue
            if desc.startswith('*') or step.startswith('__') or step in STD_MEMBERS:
                break
            cands = _resolve_def(ctx, desc, parsed, known)
            if len(cands) != 1 or cands[0][1] != 'struct':
                break
            sfile = cands[0][0]
            mem = _struct_members(sfile, desc, parsed, known, memo)
            if mem is None:
                break
            stats['member_checked'] = stats.get('member_checked', 0) + 1
            if record is not None:      # calibration (in process): every member test, with its chain depth
                record.append((path, ln, base_name, k, sfile, desc, step))
            if step not in mem:
                shown = base_name + ''.join('[]' if s == '[]' else '.' + s for s in steps[:k + 1])
                out.append((ln, 'f', shown, 'struct %s (%s) has no member %s' % (desc, sfile, step)))
                break
            if static:
                break
            here = desc
            desc = parsed[sfile]['structs'][desc]['fields'].get(step)
            ctx = sfile


def _check_job(path):
    parsed, known, reexported = _G['parsed'], _G['known'], _G['reexported']
    pf = parsed.get(path)
    if pf is None:
        return path, [], {}
    out = []
    problem = _G.get('gen_problems', {}).get(path)
    if problem:
        out.append((0, 'a', '-', 'its generator refuses it: ' + problem))
    stats = dict(uses=0, shadow=0, calls_checked=0, star_off=0, mod_unresolved=0)
    imported = {}
    star_ok = True
    for mod, name, alias, ln in pf['imports']:
        if name == '*':
            files = module_files(mod, path, known)
            if not files:
                star_ok = False
            for g in files:
                for e in _exports(g, parsed, known):
                    imported.setdefault(e, ln)
        else:
            imported.setdefault(alias, ln)
    defs = {}
    for d in pf['defs']:
        defs.setdefault(d[0], []).append(d)
    module_names = set(defs) | set(imported) | pf['scopes'][0]
    used = set()
    for name, ln, scope, call in pf['uses']:
        stats['uses'] += 1
        used.add(name)
        local = scope and name in pf['scopes'].get(scope, ())
        if local:
            if name in defs or name in imported:
                stats['shadow'] += 1
            continue
        if name in module_names:
            if call and call is not None and 'd' in _G['kinds']:
                cands = _resolve_def(path, name, parsed, known)
                if len(cands) == 1 and cands[0][1] == 'def' and cands[0][2] is not None:
                    stats['calls_checked'] += 1
                    prob = _arity_problem(cands[0][2], call)
                    if prob:
                        out.append((ln, 'd', name, '%s (def in %s)' % (prob, shown(cands[0][0]))))
            continue
        if name in PRELUDE or name in PRELUDE_CALIBRATED or name.startswith('__mlir') or name == 'self':
            continue
        if not star_ok:
            stats['star_off'] += 1
            continue
        out.append((ln, 'a', name, 'used, not defined or imported'))
    # `D.name` where D is a module alias (`import M as D`, `import M`, `from P import module`): M defines name
    mod_alias = {}
    for mod, name, alias, ln in pf['imports']:
        if name is None and (alias != mod.split('.')[0] or '.' not in mod):
            mod_alias[alias] = module_files(mod, path, known)
        elif name and name != '*':
            sub = module_files(mod.rstrip('.') + '.' + name if mod.strip('.') else mod + name, path, known)
            if sub and not any(name in _exports(g, parsed, known) for g in module_files(mod, path, known)):
                mod_alias[alias] = sub
    for base_name, attr, ln, scope in pf.get('attrs', ()):
        files = mod_alias.get(base_name)
        if not files or (scope and base_name in pf['scopes'].get(scope, ())):
            continue
        if not any(attr in _exports(g, parsed, known) for g in files):
            stats['attr_checked'] = stats.get('attr_checked', 0) + 1
            out.append((ln, 'a', base_name + '.' + attr, 'module %s defines no %s' % (files[0], attr)))
        else:
            stats['attr_checked'] = stats.get('attr_checked', 0) + 1
    if 'f' in _G['kinds']:
        _member_findings(path, pf, module_names, out, stats)
    for ln, what in pf['structure']:
        out.append((ln, 'e', '-', what))
    # c: module-level redefinitions
    for name, ds in defs.items():
        if len(ds) > 1:
            nondef = [d for d in ds if d[1] != 'def']
            sigs = {}
            dup = None
            if nondef and len(ds) > 1:
                dup = ds[1]
            else:
                for d in ds:
                    if d[3] in sigs:
                        dup = d
                        break
                    sigs[d[3]] = d
            if dup:
                out.append((dup[2], 'c', name, 'defined again (first at line %d)' % ds[0][2]))
        # a module-level name defined beside an import of the same name is an error, a def included: the first
        # -O0 compile (2026-12-05) rejected bindings/host_svc_native_door.mojo host_svc_probability with
        # "invalid redefinition ... cannot overload with this non-function definition"
        if name in imported:
            out.append((ds[0][2], 'c', name, 'defined and also imported (line %d)' % imported[name]))
    # b: imports never used
    unused = 0
    for mod, name, alias, ln in pf['imports']:
        if name == '*' or name is None:
            if name is None and alias not in used:
                unused += 1
            continue
        if alias in used or (path, alias) in reexported:
            continue
        unused += 1
    if unused:
        out.append((0, 'b', str(unused), 'imported names never used'))
    return path, sorted(set(out)), stats      # one line per (line, kind, name)


#: FILES A GENERATOR COMPLETES AT BUILD TIME (lane w406-merge-checks, 2026-12-16): the tracked file is an engine with
#: marker lines, and the build compiles the generator's output, which writes definitions at the markers. The check
#: reads the names the generator writes (never a blanket skip): a name the engine uses that the generator does not
#: write is still a finding, and a generator that refuses the engine is one finding of its own. Before this, the 257
#: H_<NAME> header words of the stand-in were findings of every run. path -> function(root, path) -> generated text.
def _stand_in_text(root, path):
    """tools/ops/gen_stand_in.py `build` over the checked tree's header, engine and data (its own default paths, read
    under `root`)."""
    ops = os.path.dirname(os.path.abspath(__file__))
    if ops not in sys.path:
        sys.path.insert(0, ops)
    import gen_stand_in

    def at(p):
        return os.path.join(root, os.path.relpath(p, gen_stand_in.ROOT))
    try:
        text, _summary = gen_stand_in.build(at(gen_stand_in.HEADER), os.path.join(root, path), at(gen_stand_in.CANNED),
                                            at(gen_stand_in.EXPECTED), at(gen_stand_in.SHELLS))
    except Exception as e:  # its Problem, a missing input, a malformed canned value: each a refusal of this engine
        raise ValueError('tools/ops/gen_stand_in.py: %s' % e)
    return text


GENERATED_INTO = {SRC + '/capi/tests/stand_in/stand_in.mojo': _stand_in_text}


def complete_generated(root, parsed):
    """Adds to each GENERATED_INTO file's module scope the definitions its generator writes (those the engine does not
    define itself). Returns {path: problem} for a generator that refuses its engine."""
    problems = {}
    for path, render in GENERATED_INTO.items():
        pf = parsed.get(path)
        if pf is None:
            continue
        try:
            gp = parse_file(path, render(root, path))
        except ValueError as e:
            problems[path] = str(e)
            continue
        own = {d[0] for d in pf['defs']}
        written = [d for d in gp['defs'] if d[0] not in own]
        pf['defs'] = pf['defs'] + written
        pf['scopes'][0] |= {d[0] for d in written}
    return problems


def build_closure(root, parsed, known):
    """Files some build compiles: the import closure of the C library's root (capi/mojolearn_core_capi.mojo; the old
    Python package's image entry bindings, bindings/_mojolearn_*.mojo, were the roots until old-python-core r3)
    and of every native check file (checks/, checks/native_tests/ and capi/tests/ files whose second line is
    `# native-check: ...`, as tools/ops/native_checks_report.py lists them). A finding outside it is marked:
    no build compiles that file (it is still a break of that file)."""
    roots = [f for f in known if f == SRC + '/capi/mojolearn_core_capi.mojo']
    for f in known:
        if re.match(r'^' + SRC + r'/(checks/(native_tests/)?|capi/tests/)[^/]*\.mojo$', f):
            try:
                with open(os.path.join(root, f), encoding='utf-8', errors='replace') as fh:
                    fh.readline()
                    second = fh.readline()
                    if second.startswith('# Copyright'):  # the marker follows a copyright line
                        second = fh.readline()
                    if second.startswith('# native-check:'):
                        roots.append(f)
            except OSError:
                pass
    seen = set(roots)
    todo = list(roots)
    while todo:
        f = todo.pop()
        pf = parsed.get(f)
        if not pf:
            continue
        for mod, name, _alias, _ln in pf['imports']:
            mods = [mod] + ([mod.rstrip('.') + '.' + name] if name and name != '*' else [])
            for g in (g for m in mods for g in module_files(m, f, known)):
                if g not in seen:
                    seen.add(g)
                    todo.append(g)
    return seen


#: the switch that cuts the shared core files into topics (audit w1185a): it writes fields into core structs, and the split
#: forms that read them are in the tree before it is run
SWITCH = 'tools/ops/abi_split_apply.py'
SWITCH_FIELDS = (('MemberSchemaRecord', 'door'),)


def switch_members(root):
    """Those of SWITCH_FIELDS the switch still declares, as "Struct.field". A file no build compiles may read one before the
    switch is run; a file some build compiles may not. Empty without the tool."""
    try:
        with open(os.path.join(root, SWITCH), encoding='utf-8') as fh:
            text = fh.read()
    except OSError:
        return set()
    return {'%s.%s' % (struct, field) for struct, field in SWITCH_FIELDS if '"    var %s: ' % field in text}


def list_files(root, only):
    if only:
        return sorted(only)
    try:
        r = subprocess.run(['git', '-C', root, 'ls-files', '*.mojo'], capture_output=True, text=True, check=True)
        files = r.stdout.split()
        if files:
            return files
    except (OSError, subprocess.CalledProcessError):
        pass
    out = []
    for d, _dirs, fs in os.walk(root):
        for f in fs:
            if f.endswith('.mojo'):
                out.append(os.path.relpath(os.path.join(d, f), root))
    return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('root', nargs='?', default=os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    ap.add_argument('--kinds', default='abcdef')
    ap.add_argument('--base')
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--learn', help='print the unresolved names (kind a) of the Python-free files under DIR, '
                    'with file counts, ignoring PRELUDE (how PRELUDE was built)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--files', nargs='*')
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    files = list_files(root, a.files)
    allfiles = list_files(root, None)
    known = set(allfiles)
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(a.jobs, initializer=_init_worker, initargs=({'root': root},)) as pool:
        parsed = dict(pool.imap_unordered(_parse_job, allfiles, chunksize=16))
    reexported = set()
    for f, pf in parsed.items():
        if pf is None:
            continue
        for mod, name, alias, _ln in pf['imports']:
            if name and name != '*':
                for g in module_files(mod, f, known):
                    reexported.add((g, name))
    gen_problems = complete_generated(root, parsed)
    closure = build_closure(root, parsed, known)
    global PRELUDE
    if a.learn:
        PRELUDE = frozenset()
        pyre = re.compile(r'^[ \t]*(from|import)[ \t]+((std\.)?python|providers\.python)([.\s]|$)|PythonObject', re.M)
        sel = []
        for f in files:
            if not shown(f).startswith(a.learn.rstrip('/') + '/'):
                continue
            with open(os.path.join(root, f), encoding='utf-8', errors='replace') as fh:
                if pyre.search(fh.read()):
                    continue
            sel.append(f)
        files = sel
        a.kinds = 'a'
    g = {'root': root, 'parsed': parsed, 'known': known, 'reexported': reexported, 'kinds': a.kinds,
         'gen_problems': gen_problems}
    with ctx.Pool(a.jobs, initializer=_init_worker, initargs=(g,)) as pool:
        results = sorted(pool.imap_unordered(_check_job, files, chunksize=16))
    if a.learn:
        cnt = {}
        for path, out, _st in results:
            for name in {o[2] for o in out if o[1] == 'a'}:
                cnt.setdefault(name, []).append(path)
        for name in sorted(cnt, key=lambda x: (-len(cnt[x]), x)):
            print('%5d %s %s' % (len(cnt[name]), name, cnt[name][0]))
        print('learn: %d files, %d names' % (len(files), len(cnt)), file=sys.stderr)
        return 0
    base = set()
    if a.base:
        with open(a.base, encoding='utf-8') as fh:
            for line in fh:
                if line.strip() and not line.startswith('#'):
                    base.add(_baseline_key(line.rstrip('\n')))
    counts = {}
    new = 0
    tot = dict(uses=0, shadow=0, calls_checked=0, star_off=0, attr_checked=0, member_checked=0)
    b_files = 0
    b_total = 0
    waits = switch_members(root)
    switched = 0
    for path, out, st in results:
        for k in tot:
            tot[k] += st.get(k, 0)
        for ln, kind, name, det in sorted(out):
            if kind not in a.kinds:
                continue
            # (det: `struct S (its file) has no member m`)
            if kind == 'f' and path not in closure and '%s.%s' % (det.split(' ')[1], det.split(' ')[-1]) in waits:
                switched += 1
                continue
            line = '%s:%d: %s %s %s%s' % (shown(path), ln, kind, name, det,
                                          '' if path in closure or kind == 'b' else ' [no build compiles this file]')
            if kind == 'b':
                b_files += 1
                b_total += int(name)
                print(line)
                continue
            counts[kind] = counts.get(kind, 0) + 1
            if _baseline_key(line) in base:
                continue
            new += 1
            print(line)
    summary = 'check_names_used_defined: %d files; a=%d c=%d d=%d e=%d f=%d (not in base: %d); b=%d unused ' \
              'imports in %d files; calls checked for arity: %d; members checked: %d' % (
                  len(files), counts.get('a', 0), counts.get('c', 0), counts.get('d', 0), counts.get('e', 0),
                  counts.get('f', 0), new, b_total, b_files, tot['calls_checked'], tot['member_checked'])
    print(summary)
    if switched:
        print('switch: %d uses, in files no build compiles, of a field that %s declares when it is run (%s)' % (
            switched, SWITCH, ', '.join(sorted(waits))))
    if a.stats:
        print('stats: uses %d, uses of a module name shadowed by a block-local of the same name %d, uses skipped '
              'by an unreadable * import %d, module-alias attributes checked %d' %
              (tot['uses'], tot['shadow'], tot['star_off'], tot['attr_checked']))
    return 1 if new else 0


def _baseline_key(line):
    """A finding without its line number (base lines survive edits above them)."""
    m = re.match(r'^([^:]+):\d+: (.*)$', line)
    return (m.group(1), m.group(2)) if m else (line, '')


if __name__ == '__main__':
    sys.exit(main())
