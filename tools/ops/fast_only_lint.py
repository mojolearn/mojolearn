#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The fast-only lint: a file marked fast-only gives no code to an identical build (2026-12-16).

THE CONVENTION. A Mojo module that only a `fast` build compiles carries, as its first comment line after the SPDX line
(its first line when it has no SPDX line), exactly

    # fast-only: imported only inside a fast branch; no identical build reads this file

and is imported only
  (a) function-locally, directly under that function's own `comptime if`, or an `elif` / `else` of it (Mojo continues a
      `comptime if` with a plain `elif` and `else`; `comptime elif` is read too), whose branch is not taken in any
      identical build (THE CONDITIONS below), or
  (b) by another marked module (at any place in it), or
  (c) by a check program: a file under src/checks/, src/<package>/checks/ or tests/native/. Each check program is its
      own build and part of no shipped unit, so it may import a marked module at module level and needs no marker.

Measured on the CPU machine (Mojo 1.2.0, 2026-12-16): an import under an untaken `comptime if` is still located and
parsed (the file must exist and parse in every build) and no code is taken from it; an import directly under a
function's or a method's own `comptime if` or `comptime elif` compiles, also inside an `@always_inline` function and a
generic one; the same import nested deeper (inside a loop or a run-time `if`) is refused by the compiler.

WHAT IS REFUSED, one line each, `FASTONLY REFUSE <file>:<line> <what>`:
  - an import of a marked module that is none of (a), (b), (c): at module level of an unmarked file, outside a
    function, under a statement that is not a `comptime if` chain, under a condition not shown False, or on one line
    after a `:` or a `;` (this reader and tools/bincache.py parse_imports read an import only as its own line);
  - an import whose condition names a word the function binds itself (a parameter or a local of the row's name);
  - a line `# fast-only:` that is not the exact marker text at the exact place (such a file is NOT marked);
  - a marked module and a module it imports that import each other (the module it was cut from: a cycle);
  - a row of THE CONDITIONS that an import relies on and whose proof no longer holds in this tree.
An unmarked file named `*_fast.mojo` or `fast_*.mojo` is a `FASTONLY NOTE` only (many are shared by design), as is a
row of the table that names no file of this tree.

THE CONDITIONS (the one table, `CONDITIONS`). Each row is a condition text that is False in every identical build,
with the file that proves it. A row is either
  - a BASE row: the facts it stands on are exact source lines (`facts`); the lint refuses the row when one of them
    is no longer in its file, so a changed definition cannot keep a stale proof; or
  - a DERIVED row: a `comptime NAME = <expression>` of one of the row's files (`homes`); the lint reads that
    definition in this tree and evaluates the expression with the same table (`and`, `or`, `not`, parentheses;
    anything else is unknown). The row holds only when every definition of the name in those files evaluates False,
    and the refusal or the `--conditions` listing prints the file:line it read.
A name is taken for the row's only when the importing file gets it from one of the row's files (it is that file, or it
imports the name from it, through at most a few modules that pass it on): another constant of the same name proves
nothing. A branch is dead when its own condition is False or an earlier condition of the same chain is True (`==` and
`!=` of one pair are each other's negation). An import under any other condition is refused until its condition has a
row with its proof.

WHAT AN IDENTICAL KEY MAY DO WITH THIS (`key_skip`, read by tools/ops/capi_split.py `identical_key_skip`). When this
lint passes on the STAGED tree of the shipped libraries with rule (c) off (every staged file is compiled into a
library, so every import of a marked file there must be a dead branch), no identical library takes code from a marked
file, and the marked files may be left out of an identical library's key. When it finds one problem, nothing is left
out.

Parallel plan (AGENTS.md hard rules): the files are read across a thread pool sized from the cores; only the files
whose text names a marked module's file name are parsed (a few hundred of several thousand), one pass each.

Usage (stdlib only, nothing compiled):
  python3 tools/ops/fast_only_lint.py                the checkout: refusals, then one summary line; exit 1 if any
  python3 tools/ops/fast_only_lint.py --notes        also print the NOTE lines
  python3 tools/ops/fast_only_lint.py --conditions   the table, each row with the file:line that proves it here
  python3 tools/ops/fast_only_lint.py --staged DIR   a staged tree (modules at DIR/<package>/...), rule (c) off
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

MARKER = "# fast-only: imported only inside a fast branch; no identical build reads this file"
MARKER_HEAD = "# fast-only:"
SPDX_HEAD = "# SPDX-License-Identifier"

T, F, U = "T", "F", "U"

_NUMERIC_FACTS = (
    ("checks/numerics.mojo", "comptime GLOBAL_NUMERIC_MODE = _checked_numeric_mode()"),
    ("checks/numerics.mojo", "    comptime if identical_mode_enabled():"),
    ("checks/numerics.mojo", "        return NUMERIC_IDENTICAL"),
    ("checks/numerics.mojo", "comptime NUMERIC_FAST = 0"),
    ("checks/numerics.mojo", "comptime NUMERIC_IDENTICAL = 1"),
    ("core/package_profile.mojo", '    return is_defined["MOJOLEARN_NUMERIC_IDENTICAL"]()'),
)
_NUMERIC_WHY = ("checks/numerics.mojo:16-23 `_checked_numeric_mode` returns NUMERIC_IDENTICAL whenever "
                "core/package_profile.mojo:41-45 `identical_mode_enabled` is true, which is -D "
                "MOJOLEARN_NUMERIC_IDENTICAL: every identical build passes it (tools/ops/capi_build.sh)")
_ROUTE_FACTS = (("core/member_route_rule.mojo", "comptime MEMBER_ROUTE_MODE = Int(GLOBAL_NUMERIC_MODE)"),) + _NUMERIC_FACTS
_ROUTE_WHY = "core/member_route_rule.mojo:52: the numeric mode as an Int (NUMERIC_FAST is 0, NUMERIC_IDENTICAL is 1)"


def _base(name, homes, facts, why):
    return {"name": name, "homes": tuple(homes), "facts": tuple(facts), "why": why}


def _derived(names, *homes):
    return [{"name": n, "homes": tuple(homes), "facts": (), "why": ""} for n in names.split()]


#: THE CONDITIONS (module note): every condition text accepted as False in every identical build. Paths are relative
#: to src/. A name ending in `*` is every name with that start. The line numbers in `why` are those of 2026-12-16;
#: the lint reads the live line.
CONDITIONS = [
    _base("FAST_BUILD", ["checks/mode_policy.mojo"],
          [("checks/mode_policy.mojo", "comptime FAST_BUILD = POLICY_BUILD != POLICY_BUILD_IDENTICAL"),
           ("checks/mode_policy.mojo", "comptime POLICY_BUILD = _policy_build()"),
           ("checks/mode_policy.mojo", "        return POLICY_BUILD_IDENTICAL")],
          "checks/mode_policy.mojo:252, :228 and `_policy_build` :210-215: POLICY_BUILD_IDENTICAL whenever -D "
          "MOJOLEARN_NUMERIC_IDENTICAL is given without -D MOJOLEARN_MODE_FAST_ROWS (an identical build gives no "
          "other define: tools/ops/capi_split.py identical_key_skip reads the flags)"),
    _base("GLOBAL_NUMERIC_MODE == NUMERIC_FAST", ["checks/numerics.mojo"], _NUMERIC_FACTS, _NUMERIC_WHY),
    _base("GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL", ["checks/numerics.mojo"], _NUMERIC_FACTS, _NUMERIC_WHY),
    _base("MEMBER_ROUTE_MODE == 0", ["core/member_route_rule.mojo"], _ROUTE_FACTS, _ROUTE_WHY),
    _base("MEMBER_ROUTE_MODE != 1", ["core/member_route_rule.mojo"], _ROUTE_FACTS, _ROUTE_WHY),
    *_derived("CLASSICAL_FAST_NVAMD CF_*", "core/classical_fast_nvamd.mojo"),
    *_derived("NEURAL_FAST_NVAMD NF_*", "autograd/neural_fast_nvamd.mojo"),
    *_derived("ROUTE_GEMM_MATRIX_UNITS", "checks/mode_policy.mojo"),
    *_derived("GEMM_FAST_MATRIX_UNITS GEMM_FAST_MAX_MATMUL", "gemm/fast_matrix_units.mojo"),
    *_derived("AMP_HALF_KERNELS", "autograd/amp_half.mojo"),
    *_derived("SEQ_GEMM_MATRIX_UNITS", "sequence/gemm_matrix_units_route.mojo"),
    *_derived("_TSA2_FAST_APPLE TSA2_VAR TSA2_STL", "sequence/ops.mojo"),
    *_derived("MEMBER_ROUTE_F64_OPEN", "core/member_route_rule.mojo"),
    *_derived("LINALG_FN_F64_OPEN", "gemm/linalg_fn_entry.mojo"),
    *_derived("AFN_GEMM_APPLE AFN_GEMM_BF16_MMA AFN_GEMM_FAST_RAGGED_K", "gemm/afn_apple_gate.mojo",
              "gemm/afn_apple_fast.mojo"),
    *_derived("CHOL_FAST_TALL", "cholesky/checks/chol_fast_tall_gate.mojo", "cholesky/checks/chol_fast_tall.mojo"),
    *_derived("FAST_MMA_EPS_ENABLED", "dbscan/impl/neighbors/fast_mma_eps_gate.mojo",
              "dbscan/impl/neighbors/fast_mma_eps.mojo"),
    *_derived("ET_BINNED_REG", "extratrees/impl/decisiontree/batched_levelalgo/builder.mojo"),
    *_derived("FAST_MC_HESSIAN_BATCH", "gbdt/fast_pass_switches.mojo"),
    *_derived("FAST_DART_LEAF_ATOMIC", "xtrees/fast_pass_switches.mojo"),
    *_derived("QN_FAST_XTDZ QN_FAST_APPLE QN_FAST_SLIM QN_FAST_LS_BATCH QN_LSVR_ALL QN_FAST_DCONV",
              "glm/impl/qn/glm_base.mojo"),
    *_derived("FAST_MMA_BORUVKA_ENABLED", "hierarchy/impl/cluster/detail/fast_mma_boruvka.mojo"),
    *_derived("SL_FAST_BORUVKA", "hierarchy/impl/cluster/detail/single_linkage.mojo"),
    *_derived("IVF_FAST_SEED IVF_FAST_RANDOM_INIT IVF_FAST_DEVICE_VALIDATE",
              "ivf/impl/neighbors/ivf_flat/ivf_flat_build.mojo"),
    *_derived("KM_FAST_RBF_RESIDENT", "kernel_methods/rbf_resident_gate.mojo", "kernel_methods/rbf_resident.mojo"),
    *_derived("FAST_MMA_KNN_ENABLED", "neighbors/impl/detail/fast_mma_knn.mojo"),
    *_derived("FAST_TOPK_KNN_ENABLED", "neighbors/impl/detail/fast_topk_knn_gate.mojo",
              "neighbors/impl/detail/fast_topk_knn.mojo"),
    *_derived("PREP_FAST_MINMAX", "preprocessing/minmax.mojo"),
    *_derived("RESAMPLE_FAST_APPLE", "resample/fast_apple_switch.mojo", "resample/fast_apple.mojo"),
    *_derived("RESAMPLE_FAST_PERM_SELECT", "resample/estimator.mojo"),
    *_derived("CD_FAST_GRAM", "solver/impl/cd.mojo"),
    *_derived("SVM_FUSED_UPDATE_F", "svm/impl/smosolver.mojo"),
    *_derived("ANN_FAST_APPLE FAST_KNN_BIGD CAGRA_FAST_IVFG", "x_ann/fast_env.mojo"),
    *_derived("BISECT_FAST_ZEROCOPY", "x_cluster/bisect_fast_gate.mojo", "x_cluster/bisect_fast.mojo"),
    *_derived("MEANSHIFT_FAST_GRID", "x_cluster/meanshift_fast_gate.mojo", "x_cluster/meanshift_fast.mojo"),
    *_derived("MINIBATCH_FAST_DEV", "x_cluster/minibatch_fast_gate.mojo", "x_cluster/minibatch_fast.mojo"),
    *_derived("MBK_ZEROCOPY", "x_cluster/minibatch_ptr.mojo"),
    *_derived("XD_FAST_APPLE", "x_decomp/device.mojo"),
    *_derived("DECOMP_FAST_GEMM_MMA", "x_decomp/fast_gates.mojo", "x_decomp/device.mojo"),
    *_derived("LU_QFIX", "x_decomp/qfix.mojo"),
    *_derived("_CLS2_FAST_APPLE GRP_FAST_FUSED", "x_decomp/resident.mojo"),
    *_derived("DECOMP_FAST_DICT_DEV", "x_decomp/fast_gates.mojo", "x_decomp/dict_fast.mojo"),
    *_derived("LDA_FUSED_SS", "x_decomp/fast_gates.mojo", "x_decomp/lda_fast.mojo"),
    *_derived("MCD_BATCH_MMA MCD_BATCH_COMPAT MCD_DEVICE_CSTEPS", "x_decomp/fast_gates.mojo", "x_decomp/mcd_fast.mojo"),
    *_derived("LU_FAST_MMA", "x_decomp/lu_fast.mojo", "x_decomp/lu_fast_mma.mojo"),
    *_derived("PCA_FAST_GRAM_MMA", "x_decomp/pca.mojo"),
    *_derived("DECOMP_FAST_ORTH_WS", "x_decomp/s_linalg_fast.mojo"),
    *_derived("HUBER_DEVICE_LBFGS", "x_linear/huber_fast_switch.mojo", "x_linear/huber_fast.mojo"),
    *_derived("SELECT_FAST_APPLE SELECT_FREG SELECT_FCLS", "x_prep/select_fast_switch.mojo", "x_prep/select_fast.mojo"),
    *_derived("X0_FAST_LS", "arima/impl/estimate_x0.mojo"),
]

_IDENT = re.compile(r"^[A-Za-z_]\w*$")
_COMPARE = re.compile(r"^(.+?) (==|!=) (.+)$")
_OPERATOR = re.compile(r"(and|or|not)(?!\w)")
_FROM = re.compile(r"^from\s+(\.*[A-Za-z_][\w.]*|\.+)\s+import\s+(.*)$")
_IMPORT = re.compile(r"^import\s+(.+)$")
_HEADER = re.compile(r"^(?:comptime (?=if |elif )|(?=elif ))(if|elif) (.+):$")
_ONE_LINE = re.compile(r"[:;] *(?:from +[\w.]+ +import\b|import +[A-Za-z_])")
_STRINGS = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_PARAMETER = re.compile(r"\b(\w+) ?:")
_LOCAL = re.compile(r"^(?:comptime|var|alias|ref) (\w+)\b")
_WORD = re.compile(r"\w+")
_BIND_DEPTH = 6


# ---------------------------------------------------------------- reading a Mojo file

def marker_state(text: str) -> tuple[str, int]:
    """("marked", line) when the exact marker is the first line after the SPDX line (line 1 without one);
    ("misplaced", line) when a `# fast-only:` line is anywhere else or has another text; ("none", 0)."""
    if MARKER_HEAD not in text:
        return "none", 0
    lines = text.split("\n")
    at = 1 if lines and lines[0].startswith(SPDX_HEAD) else 0
    if len(lines) > at and lines[at].rstrip("\r") == MARKER:
        return "marked", at + 1
    for i, line in enumerate(lines):
        if line.lstrip().startswith(MARKER_HEAD):
            return "misplaced", i + 1
    return "none", 0


def is_marked(text: str) -> bool:
    return marker_state(text)[0] == "marked"


def logical_lines(text: str) -> list[tuple[int, int, str]]:
    """[(first line, indent, code)] of every statement: comments and docstrings dropped, a statement that runs over
    several lines (open brackets, a trailing backslash) joined into one, runs of blanks made one blank."""
    out = []
    buf: list[str] = []
    start = 0
    depth = 0
    line = 1
    i, n = 0, len(text)

    def flush():
        nonlocal buf, start
        raw = "".join(buf)
        code = " ".join(raw.split())
        if code and code != '""':
            out.append((start, len(raw) - len(raw.lstrip(" \t")), code))
        buf = []
        start = 0

    while i < n:
        c = text[i]
        if not buf:
            start = line
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c in "\"'":
            if text.startswith(c * 3, i):
                end = text.find(c * 3, i + 3)
                end = n if end < 0 else end + 3
                line += text.count("\n", i, end)
                buf.append('""')
                i = end
                continue
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n) if j < n and text[j] == c else j
            buf.append(text[i:j])
            i = j
            continue
        if c == "\n":
            line += 1
            i += 1
            if depth > 0:
                buf.append(" ")
            elif buf and buf[-1] == "\\":
                buf[-1] = " "
            else:
                flush()
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        buf.append(c)
        i += 1
    flush()
    return out


def imports_of(lines) -> list[tuple[int, int, int, str, list[str]]]:
    """[(index into `lines`, line, indent, module, names)] of every import statement, at any indentation."""
    out = []
    for at, (line, indent, code) in enumerate(lines):
        m = _FROM.match(code)
        if m:
            names = [p.split()[0] for p in m.group(2).strip("() ").split(",") if p.strip()]
            out.append((at, line, indent, m.group(1), names))
            continue
        m = _IMPORT.match(code)
        if m:
            for part in m.group(1).split(","):
                if part.strip():
                    out.append((at, line, indent, part.split()[0], []))
    return out


# ---------------------------------------------------------------- the condition logic

def _skip_group(text: str, i: int) -> int:
    """The index after the bracket group that opens at `i` (strings inside it skipped)."""
    depth = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def tokens(text: str) -> list[tuple[str, str]]:
    """The condition as ("(" | ")" | "and" | "or" | "not" | "atom", text): a subscript and a call's parentheses
    belong to their atom."""
    out: list[tuple[str, str]] = []
    atom: list[str] = []

    def end_atom():
        word = " ".join("".join(atom).split())
        if word:
            out.append(("atom", word))
        atom.clear()

    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            atom.append(text[i:j + 1])
            i = j + 1
            continue
        if c == "[" or (c == "(" and "".join(atom).strip()):
            j = _skip_group(text, i)
            atom.append(text[i:j])
            i = j
            continue
        if c in "()":
            end_atom()
            out.append((c, c))
            i += 1
            continue
        m = _OPERATOR.match(text, i)
        if m and not (i > 0 and (text[i - 1].isalnum() or text[i - 1] in "_.")):
            end_atom()
            out.append((m.group(1), m.group(1)))
            i = m.end()
            continue
        atom.append(c)
        i += 1
    end_atom()
    return out


def evaluate(text: str, atom_value) -> str:
    """T, F or U for the condition `text` in every identical build; `atom_value(atom)` gives each atom's. Anything
    this grammar does not read (a conditional expression, an operator between groups) is U."""
    toks = tokens(text)
    at = 0

    def peek():
        return toks[at][0] if at < len(toks) else ""

    def take():
        nonlocal at
        at += 1
        return toks[at - 1]

    def p_or():
        vals = [p_and()]
        while peek() == "or":
            take()
            vals.append(p_and())
        if T in vals:
            return T
        return F if all(v == F for v in vals) else U

    def p_and():
        vals = [p_not()]
        while peek() == "and":
            take()
            vals.append(p_not())
        if F in vals:
            return F
        return T if all(v == T for v in vals) else U

    def p_not():
        kind = peek()
        if kind == "not":
            take()
            v = p_not()
            return {T: F, F: T}.get(v, U)
        if kind == "(":
            take()
            v = p_or()
            if peek() != ")":
                raise ValueError(text)
            take()
            return v
        if kind == "atom":
            return atom_value(take()[1])
        raise ValueError(text)

    try:
        v = p_or()
    except ValueError:
        return U
    return v if at == len(toks) else U


# ---------------------------------------------------------------- the lint

def is_check_program(rel: str) -> bool:
    """Rule (c): a file under src/checks/, src/<package>/checks/ or tests/native/ (a repository path)."""
    parts = rel.split("/")
    if parts[:2] == ["tests", "native"]:
        return True
    return parts[0] == "src" and "checks" in parts[1:-1]


def _fast_named(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return name.endswith("_fast.mojo") or name.startswith("fast_")


class Lint:
    """One tree. `files`: {path: text} of its Mojo files; `staged`: the paths are a staged tree's (modules at
    <package>/..., rule (c) off), else a checkout's (src/<package>/..., tests/...). `table`: THE CONDITIONS."""

    def __init__(self, files: dict[str, str], staged: bool = False, table=None):
        self.files = files
        self.staged = staged
        self.src = "" if staged else "src/"
        self.roots = ("",) if staged else ("src/", "tests/", "")
        self.table = CONDITIONS if table is None else table
        self.exact = {r["name"]: r for r in self.table if not r["name"].endswith("*")}
        self.starts = [(r["name"][:-1], r) for r in self.table if r["name"].endswith("*")]
        self._lines: dict[str, list] = {}
        self._imports: dict[str, list] = {}
        self._holds: dict[str, tuple[bool, str]] = {}
        self._busy: set[str] = set()
        self.used_rows: set[str] = set()
        self.module_file: dict[str, str] = {}
        for rel in sorted(files):
            if not rel.endswith(".mojo"):
                continue
            for root in self.roots:
                if rel.startswith(root):
                    stem = rel[len(root):-5]
                    if stem.endswith("/__init__"):
                        stem = stem[:-9]
                    self.module_file.setdefault(stem.replace("/", "."), rel)
        states = {rel: marker_state(text) for rel, text in files.items() if rel.endswith(".mojo")}
        self.marked = {rel: st[1] for rel, st in states.items() if st[0] == "marked"}
        self.misplaced = {rel: st[1] for rel, st in states.items() if st[0] == "misplaced"}

    # -- reading
    def lines(self, rel):
        if rel not in self._lines:
            self._lines[rel] = logical_lines(self.files[rel])
        return self._lines[rel]

    def imports(self, rel):
        if rel not in self._imports:
            self._imports[rel] = imports_of(self.lines(rel))
        return self._imports[rel]

    def module_name(self, rel):
        for root in self.roots:
            if rel.startswith(root):
                return rel[len(root):-5].replace("/", ".")
        return rel[:-5].replace("/", ".")

    def resolve(self, importer: str, module: str, names=()) -> list[str]:
        """The files of this tree the import names: the module, and each imported name that is itself a module."""
        package = self.module_name(importer).split(".")[:-1]
        if module.startswith("."):
            dots = len(module) - len(module.lstrip("."))
            base = package[:len(package) - (dots - 1)] if dots > 1 else package
            rest = [p for p in module.lstrip(".").split(".") if p]
            candidates = [".".join(base + rest)]
        else:
            candidates = [module, ".".join(package + [module])]
        found = []
        for cand in candidates:
            for dotted in [cand] + [(cand + "." + n).strip(".") for n in names]:
                hit = self.module_file.get(dotted)
                if hit and hit not in found:
                    found.append(hit)
        return found

    def home(self, rel):
        """`rel` as THE CONDITIONS name it (relative to src/)."""
        return rel[len(self.src):] if rel.startswith(self.src) else rel

    # -- the table
    def row_of(self, text):
        if text in self.exact:
            return self.exact[text]
        if _IDENT.match(text):
            for start, row in self.starts:
                if text.startswith(start):
                    return row
        return None

    def binds(self, rel, name, homes, depth=0, seen=None) -> bool:
        """`name` in file `rel` is the row's: `rel` is one of its files, or imports the name from one (through at
        most _BIND_DEPTH modules that pass it on)."""
        if self.home(rel) in homes:
            return True
        if depth >= _BIND_DEPTH:
            return False
        seen = seen if seen is not None else set()
        seen.add(rel)
        for _at, _line, _indent, module, names in self.imports(rel):
            if name not in names:
                continue
            for target in self.resolve(rel, module):
                if target not in seen and self.binds(target, name, homes, depth + 1, seen):
                    return True
        return False

    def definitions(self, rel, name):
        """[(line, expression)] of every module-level `comptime name = expression` of `rel`."""
        pat = re.compile(r"^comptime %s(?:\s*:\s*[^=]+?)?\s*=\s*(.+)$" % re.escape(name))
        return [(line, m.group(1)) for line, indent, code in self.lines(rel) if indent == 0
                for m in [pat.match(code)] if m]

    def holds(self, row, name) -> tuple[bool, str]:
        """(the row's proof holds in this tree, where or why not) for `name` (the row's name, or one a `*` row takes)."""
        key = name
        if key in self._holds:
            return self._holds[key]
        if key in self._busy:
            return False, "its definition leads back to itself"
        self._busy.add(key)
        try:
            if row["facts"]:
                got = self._facts(row)
            else:
                got = self._derivation(row, name)
        finally:
            self._busy.discard(key)
        self._holds[key] = got
        return got

    def _facts(self, row):
        where = []
        for home, text in row["facts"]:
            rel = self.src + home
            if rel not in self.files:
                return False, "%s is not in this tree" % home
            lines = self.files[rel].split("\n")
            hits = [i + 1 for i, line in enumerate(lines) if line.rstrip("\r") == text]
            if not hits:
                return False, "%s no longer holds the line `%s`" % (home, text.strip())
            where.append("%s:%d" % (home, hits[0]))
        return True, where[0]

    def _derivation(self, row, name):
        where = []
        for home in row["homes"]:
            rel = self.src + home
            if rel not in self.files:
                continue
            for line, expression in self.definitions(rel, name):
                unknown: list[str] = []
                value = evaluate(expression, lambda atom, rel=rel: self.atom(rel, atom, unknown))
                if value != F:
                    return False, "%s:%d `%s = %s` is not shown False (%s)" % (
                        home, line, name, expression, "; ".join(unknown) or "not read")
                where.append("%s:%d" % (home, line))
        if not where:
            return False, "no `comptime %s = ...` in %s" % (name, ", ".join(row["homes"]))
        return True, where[0]

    def atom(self, rel, text, unknown) -> str:
        """T, F or U for one atom read in file `rel`; a reason is appended to `unknown` when it is U."""
        if text == "False":
            return F
        if text == "True":
            return T
        tries = [(text, F)]
        m = _COMPARE.match(text)
        if m:
            tries.append(("%s %s %s" % (m.group(1), "!=" if m.group(2) == "==" else "==", m.group(3)), T))
        for form, value in tries:
            row = self.row_of(form)
            if row is None:
                continue
            ok, why = self.holds(row, form)
            if not ok:
                unknown.append("`%s`: the proof of its row does not hold: %s" % (form, why))
                return U
            bound = form if _IDENT.match(form) else form.split(" ", 1)[0]
            if not self.binds(rel, bound, row["homes"]):
                unknown.append("`%s` here is not taken from %s" % (bound, " or ".join(row["homes"])))
                return U
            self.used_rows.add(row["name"])
            return value
        unknown.append("`%s` has no row in the table" % text)
        return U

    # -- one import site
    def site_problem(self, rel, at, indent) -> str:
        """"" when the import at `lines(rel)[at]` sits in a branch no identical build takes; else what is wrong."""
        lines = self.lines(rel)
        if indent == 0:
            return "imported at module level by a file that is neither marked nor a check program"
        levels = []
        level = indent
        j = at - 1
        inside = False
        bound: set[str] = set()  # the names the function binds itself: one of them proves nothing about a row
        while j >= 0:
            line, ind, code = lines[j]
            if ind < level:
                level = ind
                if code.startswith("def ") or code.startswith("async def "):
                    inside = True
                    bound.update(_PARAMETER.findall(code))
                    break
                levels.append(j)
            m = _LOCAL.match(code)
            if m:
                bound.add(m.group(1))
            j -= 1
        if not inside:
            return "imported outside a function"
        if not levels:
            return "imported in a function body under no `comptime if`"
        reasons = []
        dead = False
        for j in levels:
            line, ind, code = lines[j]
            chain = self._chain(rel, j)
            if chain is None:
                return ("nested under `%s` (line %d), which is not a `comptime if` branch: the compiler refuses an "
                        "import there" % (code[:60], line))
            earlier, own = chain
            unknown: list[str] = []

            def value(a, unknown=unknown):
                own_names = sorted(bound & set(_WORD.findall(a)))
                if own_names:
                    unknown.append("`%s`: the function binds %s itself" % (a, ", ".join(own_names)))
                    return U
                return self.atom(rel, a, unknown)
            if own is not None and evaluate(own, value) == F:
                dead = True
            elif any(evaluate(c, value) == T for c in earlier):
                dead = True
            else:
                reasons.append("line %d `%s`: %s" % (line, code[:80], "; ".join(dict.fromkeys(unknown)) or "not read"))
        if dead:
            return ""
        return "its branch is not shown False in every identical build (" + " | ".join(reasons) + ")"

    def _chain(self, rel, j):
        """(the conditions of the earlier branches, this branch's own or None for `else`) of the `comptime if` chain
        whose branch header is `lines(rel)[j]`; None when it is not such a header."""
        lines = self.lines(rel)
        _line, ind, code = lines[j]
        m = _HEADER.match(code)
        if m and m.group(1) == "if":
            return [], m.group(2)
        if not m and code not in ("else:", "comptime else:"):
            return None
        own = m.group(2) if m else None
        earlier = []
        k = j - 1
        while k >= 0:
            _l, ind_k, code_k = lines[k]
            if ind_k < ind:
                return None
            if ind_k == ind:
                mk = _HEADER.match(code_k)
                if not mk:
                    return None
                earlier.append(mk.group(2))
                if mk.group(1) == "if":
                    return earlier, own
            k -= 1
        return None

    # -- the whole tree
    def run(self) -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]], int]:
        """(refusals, notes, imports of marked files read): each (file, line, text), sorted."""
        refuse: list[tuple[str, int, str]] = []
        notes: list[tuple[str, int, str]] = []
        for rel, line in self.misplaced.items():
            refuse.append((rel, line, "a `# fast-only:` line that is not the exact marker as the first line after the "
                                      "SPDX line: this file is not marked"))
        stems = sorted({rel.rsplit("/", 1)[-1][:-5] for rel in self.marked} - {"__init__"})
        mentions = re.compile(r"\b(?:%s)\b" % "|".join(re.escape(s) for s in stems)) if stems else None
        read = 0
        for rel in sorted(self.files):
            if not rel.endswith(".mojo") or mentions is None:
                continue
            if rel not in self.marked and not mentions.search(self.files[rel]):
                continue
            if rel not in self.marked and (self.staged or not is_check_program(rel)):
                for line, _indent, code in self.lines(rel):
                    if mentions.search(code) and _ONE_LINE.search(_STRINGS.sub('""', code)):
                        refuse.append((rel, line, "an import on one line after a `:` or a `;` that may name a fast-only "
                                                  "module: give it its own line"))
            for at, line, indent, module, names in self.imports(rel):
                targets = [t for t in self.resolve(rel, module, names) if t in self.marked and t != rel]
                if not targets:
                    continue
                read += 1
                if rel in self.marked:
                    for target in targets:
                        back = [ln for _a, ln, _i, mod, nms in self.imports(target)
                                if rel in self.resolve(target, mod, nms)]
                        if back and (target not in self.marked or rel < target):
                            refuse.append((rel, line, "imports %s, which imports it back (%s:%d): a cycle"
                                           % (target, target, back[0])))
                    continue
                if not self.staged and is_check_program(rel):
                    continue
                why = self.site_problem(rel, at, indent)
                if why:
                    refuse.append((rel, line, "import of the fast-only %s: %s" % (", ".join(targets), why)))
            if rel in self.marked:
                # the module a marked file was cut from importing it back is caught from the marked side
                for at, line, indent, module, names in self.imports(rel):
                    for target in self.resolve(rel, module, names):
                        if target in self.marked or target == rel:
                            continue
                        back = [ln for _a, ln, _i, mod, nms in self.imports(target)
                                if rel in self.resolve(target, mod, nms)]
                        if back:
                            refuse.append((rel, line, "imports %s, which imports it back (%s:%d): a cycle; move what "
                                                      "it needs into a shared leaf" % (target, target, back[0])))
        for rel in sorted(self.files):
            if rel.endswith(".mojo") and rel not in self.marked and rel not in self.misplaced and _fast_named(rel):
                notes.append((rel, 1, "named as a fast file and not marked (shared by design, or to be marked)"))
        for row in self.table:
            homes = [h for h in ([f for f, _t in row["facts"]] or row["homes"]) if self.src + h in self.files]
            if not homes:
                notes.append(("tools/ops/fast_only_lint.py", 1, "table row `%s` names no file of this tree" % row["name"]))
        return sorted(set(refuse)), sorted(set(notes)), read


def lint_files(files: dict[str, str], staged: bool = False, table=None):
    """(refusals, notes, marked files, imports read) of a tree given as {path: text} (the pure form the tests use)."""
    lint = Lint(files, staged=staged, table=table)
    refuse, notes, read = lint.run()
    return refuse, notes, sorted(lint.marked), read


# ---------------------------------------------------------------- reading a tree from disk

def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def read_tree(root: Path, rels) -> dict[str, str]:
    rels = sorted(rels)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 1)) as pool:
        return dict(zip(rels, pool.map(lambda r: _read(root / r), rels)))


def checkout_files(root: Path) -> dict[str, str]:
    """The tracked Mojo files of the checkout `root` (git's list; the files under src/ and tests/ when git gives none)."""
    rels: list[str] = []
    try:
        got = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", "*.mojo"], capture_output=True, timeout=120)
        if got.returncode == 0:
            rels = [r for r in got.stdout.decode("utf-8", "replace").split("\0") if r and (root / r).is_file()]
    except (OSError, subprocess.SubprocessError):
        rels = []
    if not rels:
        rels = [p.relative_to(root).as_posix() for top in ("src", "tests") if (root / top).is_dir()
                for p in (root / top).rglob("*.mojo")]
    return read_tree(root, rels)


def staged_files(tree: Path) -> dict[str, str]:
    tree = Path(tree)
    return read_tree(tree, [p.relative_to(tree).as_posix() for p in tree.rglob("*.mojo")])


def key_skip(tree: Path) -> tuple[frozenset, list[str]]:
    """(the marked files of the staged `tree` an identical library's key may leave out, the lint's refusals there).
    The files are tree-relative. One refusal and the set is empty: a reuse must never hide a real difference, so the
    key leaves a marked file out only when this tree's every import of every marked file is shown dead (rule (c)
    off: every staged file is compiled into a shipped library)."""
    refuse, _notes, marked, _read_count = lint_files(staged_files(tree), staged=True)
    lines = ["%s:%d %s" % r for r in refuse]
    return (frozenset() if lines else frozenset(marked)), lines


def conditions_report(files: dict[str, str], staged: bool = False) -> list[str]:
    """One line per row of THE CONDITIONS: its name, whether its proof holds in this tree and the file:line read."""
    lint = Lint(files, staged=staged)
    out = []
    for row in lint.table:
        name = row["name"]
        if name.endswith("*"):
            names = sorted({n for home in row["homes"] if lint.src + home in files
                            for _l, ind, code in lint.lines(lint.src + home) if ind == 0
                            for m in [re.match(r"^comptime (%s\w*)\b" % re.escape(name[:-1]), code)] if m
                            for n in [m.group(1)]})
            bad = [(n, lint.holds(row, n)) for n in names]
            bad = [(n, why) for n, (ok, why) in bad if not ok]
            out.append("%-44s %s (%d names in %s)%s" % (name, "FAILS" if bad or not names else "holds", len(names),
                                                       ", ".join(row["homes"]),
                                                       "".join("; %s: %s" % b for b in bad[:3])))
            continue
        ok, why = lint.holds(row, name)
        out.append("%-44s %s %s%s" % (name, "holds" if ok else "FAILS", why, ("  [" + row["why"] + "]") if row["why"] else ""))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(REPO), help="the checkout (default: this one)")
    ap.add_argument("--staged", help="lint a staged tree instead (rule (c) off)")
    ap.add_argument("--notes", action="store_true", help="print the NOTE lines too")
    ap.add_argument("--conditions", action="store_true", help="print the table with each row's proof in this tree")
    ap.add_argument("--check", action="store_true", help="accepted and ignored: the lint always only reads")
    a = ap.parse_args(argv)
    staged = a.staged is not None
    files = staged_files(Path(a.staged)) if staged else checkout_files(Path(a.root))
    if a.conditions:
        print("\n".join(conditions_report(files, staged)))
        return 0
    refuse, notes, marked, read = lint_files(files, staged=staged)
    for rel, line, text in refuse:
        print("FASTONLY REFUSE %s:%d %s" % (rel, line, text))
    if a.notes:
        for rel, line, text in notes:
            print("FASTONLY NOTE %s:%d %s" % (rel, line, text))
    print("fast_only_lint: %d Mojo files, %d marked, %d imports of marked files read, %d refused, %d notes, %d table rows"
          % (len(files), len(marked), read, len(refuse), len(notes), len(CONDITIONS)))
    return 1 if refuse else 0


if __name__ == "__main__":
    sys.exit(main())
