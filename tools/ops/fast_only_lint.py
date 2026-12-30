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
  - a marked `__init__.mojo`: every import of a module of its package compiles it, and no import names it;
  - a marked module with an `@export`: an exported function may be emitted wherever its file is read, taken branch or
    not;
  - a marked module reached through its package's name (`import pkg`, `from a import pkg`, then `pkg.mod_fast.go()`) or
    by `from pkg import *` beside a use of its name: name the module in an import of its own, in the branch;
  - an import line this reader cannot read in a file that names a marked module;
  - a marked module and a module it imports that import each other (the module it was cut from: a cycle);
  - a row of THE CONDITIONS that an import relies on and whose proof no longer holds in this tree.
With --staged, also a file that cannot be read: an importer nobody read proves nothing.
An unmarked file named `*_fast.mojo` or `fast_*.mojo` is a `FASTONLY NOTE` only (many are shared by design), as is a
row of the table that names no file of this tree.

THE CONDITIONS (the one table, `CONDITIONS`). Each row is a condition text that is False in every identical build,
with the file that proves it. A row is either
  - a BASE row: the facts it stands on are exact source statements (`facts`), a function given as its whole body in
    order; the lint refuses the row when one of them is no longer in its file, so a changed definition cannot keep a
    stale proof (a `comptime assert`, a comment or a docstring between two of them changes no value and is passed over); or
  - a DERIVED row: a `comptime NAME = <expression>` of one of the row's files (`homes`); the lint reads that
    definition in this tree and evaluates the expression with the same table (`and`, `or`, `not`, parentheses,
    `a if c else b`; anything else is unknown). The row holds only when every definition of the name in those files
    evaluates False, and the refusal or the `--conditions` listing prints the file:line it read.
A name is taken for the row's only when the importing file gets it from one of the row's files (it is that file and
defines the name, or every import of the name in it leads to one, through at most a few modules that pass it on, under
its own name): another constant of the same name, or another constant renamed to it with `as`, proves nothing. Both
names of a comparison are held to this. A branch is dead when its own condition is False or an earlier condition of the
same chain is True (`==` and `!=` of one pair are each other's negation). An import under any other condition is refused
until its condition has a row with its proof.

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

#: the identical mode is the define: the whole body of the one function that says so
_PROFILE_FACTS = (
    ("core/package_profile.mojo", "from std.sys.compile import is_defined"),
    ("core/package_profile.mojo", "def identical_mode_enabled() -> Bool:\n"
                                  '    return is_defined["MOJOLEARN_NUMERIC_IDENTICAL"]()'),
)
_NUMERIC_FACTS = (
    ("checks/numerics.mojo", "comptime GLOBAL_NUMERIC_MODE = _checked_numeric_mode()"),
    ("checks/numerics.mojo", "from core.package_profile import identical_mode_enabled"),
    ("checks/numerics.mojo", "def _checked_numeric_mode() -> Int:\n    comptime if identical_mode_enabled():\n"
                             "        return NUMERIC_IDENTICAL\n    return NUMERIC_FAST"),
    ("checks/numerics.mojo", "comptime NUMERIC_FAST = 0"),
    ("checks/numerics.mojo", "comptime NUMERIC_IDENTICAL = 1"),
) + _PROFILE_FACTS
_NUMERIC_WHY = ("checks/numerics.mojo:16-23 `_checked_numeric_mode` returns NUMERIC_IDENTICAL whenever "
                "core/package_profile.mojo:41-45 `identical_mode_enabled` is true, which is -D "
                "MOJOLEARN_NUMERIC_IDENTICAL: every identical build passes it (tools/ops/capi_build.sh)")
_ROUTE_FACTS = (("core/member_route_rule.mojo", "comptime MEMBER_ROUTE_MODE = Int(GLOBAL_NUMERIC_MODE)"),
                ("core/member_route_rule.mojo", "from checks.numerics import GLOBAL_NUMERIC_MODE")) + _NUMERIC_FACTS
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
           ("checks/mode_policy.mojo", "from core.package_profile import identical_mode_enabled"),
           ("checks/mode_policy.mojo", "def _policy_build() -> Int:\n    comptime if identical_mode_enabled():\n"
                                       '        comptime if is_defined["MOJOLEARN_MODE_FAST_ROWS"]():\n'
                                       "            return POLICY_BUILD_FAST_ROWS\n        return POLICY_BUILD_IDENTICAL"),
           *_PROFILE_FACTS],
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
    *_derived("SVM_FUSED_UPDATE_F SVM_FAST_BLOCK_SOLVE", "svm/impl/smosolver.mojo"),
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
    # lane w491 (2026-12-18): Nystroem's fp32 products on a TF32 column, and the MAX convolution's cuDNN probe
    *_derived("NYS_FAST_FP32_PRODUCTS", "kernel_methods/estimator.mojo"),
    *_derived("CNN_FAST_MAX_CONV", "x_cnn/max_conv_arm.mojo"),
    # lane w493 (2026-12-18): the Monte Carlo family's expm1 / log1p series under vendor math
    *_derived("MC_FAST_SERIES", "mcrisk/arith.mojo", "mcrisk/arith_fast.mojo"),
    # lane w495, audit w495a (2026-12-18): the Lanczos solver's fp32 products on a TF32 column
    *_derived("LZ_FAST_FP32_PRODUCTS", "spectral/impl/sparse/solver/detail/lanczos.mojo"),
    # lane w1090 (2026-12-29): MultiOutputRegressor's Ridge in one program (ensemble/ensemble_member.mojo `_fit_multi`,
    # capi/split/unit_linear.mojo): `fast` on Apple, or CF_MULTIOUT_RIDGE, a row above
    *_derived("MULTIOUT_RIDGE", "glm/impl/ridge_multi_route.mojo"),
]

_IDENT = re.compile(r"^[A-Za-z_]\w*$")
_COMPARE = re.compile(r"^(.+?) (==|!=) (.+)$")
_OPERATOR = re.compile(r"(and|or|not|if|else)(?!\w)")
_FROM = re.compile(r"^from\s+(\.*[A-Za-z_][\w.]*|\.+)\s+import\s+(.*)$")
_IMPORT = re.compile(r"^import\s+(.+)$")
_HEADER = re.compile(r"^(?:comptime (?=if |elif )|(?=elif ))(if|elif) (.+):$")
_ONE_LINE = re.compile(r"[:;] *(?:from +[\w.]+ +import\b|import +[A-Za-z_])")
_STRINGS = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_PARAMETER = re.compile(r"\b(\w+) ?:")
_LOCAL = re.compile(r"^(?:(?:comptime for|comptime|var|alias|ref|for) )?(\w+) ?(?:=(?!=)|:|,|in\b)")
_WORD = re.compile(r"\w+")
_NAME = re.compile(r"\b[A-Za-z_]\w*\b")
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
                end = i + 3
                while end < n and not text.startswith(c * 3, end):
                    end += 2 if text[end] == "\\" else 1  # a quoted `\"""` closes nothing
                end = min(n, end + 3)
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


def import_names(code: str) -> list[tuple[str, str]]:
    """[(the name as its module defines it, the name this file reads it by)] of one `from ... import ...` statement."""
    m = _FROM.match(code)
    if not m:
        return []
    words = [p.split() for p in m.group(2).strip("() ").split(",") if p.strip()]
    return [(w[0], w[2] if len(w) == 3 and w[1] == "as" else w[0]) for w in words]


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
    """The condition as ("(" | ")" | "and" | "or" | "not" | "if" | "else" | "atom", text): a subscript and a call's
    parentheses belong to their atom."""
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
    this grammar does not read (an operator between groups) is U. `a if c else b` binds looser than `or`: read as part of
    an atom, `FAST and x if c else y` was False from its first word, whatever `y` is."""
    toks = tokens(text)
    at = 0

    def peek():
        return toks[at][0] if at < len(toks) else ""

    def take():
        nonlocal at
        at += 1
        return toks[at - 1]

    def p_choice():
        one = p_or()
        if peek() != "if":
            return one
        take()
        chosen = p_or()
        if peek() != "else":
            raise ValueError(text)
        take()
        other = p_choice()
        if chosen == U:
            return one if one == other else U
        return one if chosen == T else other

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
            v = p_choice()
            if peek() != ")":
                raise ValueError(text)
            take()
            return v
        if kind == "atom":
            return atom_value(take()[1])
        raise ValueError(text)

    try:
        v = p_choice()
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

    def dotted(self, importer: str, module: str) -> list[str]:
        """The full dotted names `module` can have in an import of the file `importer`."""
        package = self.module_name(importer).split(".")[:-1]
        if module.startswith("."):
            dots = len(module) - len(module.lstrip("."))
            base = package[:len(package) - (dots - 1)] if dots > 1 else package
            rest = [p for p in module.lstrip(".").split(".") if p]
            return [".".join(base + rest)]
        return [module, ".".join(package + [module])]

    def resolve(self, importer: str, module: str, names=()) -> list[str]:
        """The files of this tree the import names: the module, and each imported name that is itself a module."""
        found = []
        for cand in self.dotted(importer, module):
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

    def binds(self, rel, name, homes, depth=0, seen=frozenset()) -> bool:
        """`name` in file `rel` is the row's: `rel` is one of its files and defines it, or every import that gives `rel`
        the name takes it, under its own name, from one (through at most _BIND_DEPTH modules that pass it on). A file
        that defines the name itself and is none of the row's, or that renames another constant to it, has its own."""
        if self.definitions(rel, name):
            return self.home(rel) in homes
        if depth >= _BIND_DEPTH:
            return False
        seen = seen | {rel}
        found = False
        for at, _line, _indent, module, _names in self.imports(rel):
            for original, local in import_names(self.lines(rel)[at][2]):
                if local != name:
                    continue
                if original != name or not any(t not in seen and self.binds(t, name, homes, depth + 1, seen)
                                               for t in self.resolve(rel, module)):
                    return False
                found = True
        return found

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
            # whole statements, one after the other, at their own indentation (a `comptime assert` changes no value)
            wanted = [(len(t) - len(t.lstrip(" ")), t.strip()) for t in text.split("\n")]
            lines = [entry for entry in self.lines(rel) if not entry[2].startswith("comptime assert ")]
            hits = [lines[i][0] for i in range(len(lines) - len(wanted) + 1)
                    if [entry[1:] for entry in lines[i:i + len(wanted)]] == wanted]
            if not hits:
                return False, "%s no longer holds %s" % (home, "the line `%s`" % text.strip() if len(wanted) == 1 else
                                                         "the body of `%s` the row was proven with" % wanted[0][1])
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
            # every name of the form is the row's: the other side of a comparison too (a NUMERIC_FAST of another file)
            other = [n for n in _NAME.findall(form) if not self.binds(rel, n, row["homes"])]
            if other:
                unknown.append("`%s` here is not taken from %s" % (other[0], " or ".join(row["homes"])))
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
        # the names the function binds itself, or a function or struct around it: one of them proves nothing about a row
        bound: set[str] = set()
        while j >= 0 and not (inside and level == 0):
            line, ind, code = lines[j]
            if ind < level:
                level = ind
                if code.startswith(("def ", "async def ", "struct ")):
                    inside = inside or not code.startswith("struct ")
                    bound.update(_PARAMETER.findall(code))
                elif not inside:
                    levels.append(j)
            # (past the function's own header only the lines of the scopes around it)
            m = _LOCAL.match(code) if not inside or ind <= level else None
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

    # -- the ways to a marked module that are no import of it by name
    def hidden_ways(self, rel, dotted_marked) -> list[tuple[int, str]]:
        """[(line, what)] of an unmarked file `rel`: an import line this reader cannot read, and a marked module used
        through its package's name (bound by `import pkg`, `from a import pkg` or a `from pkg import *`)."""
        out = []
        ways: dict[str, str] = {}  # the text a use of a marked module starts with -> the module
        for line, _indent, code in self.lines(rel):
            if not code.startswith(("from ", "import ")):
                continue
            if "`" in code or (code.startswith("from ") and not _FROM.match(code)):
                out.append((line, "an import line this lint cannot read (`%s`) in a file that names a fast-only module"
                            % code[:60]))
                continue
            bound = []  # (the name this file reads a package by, the package)
            m = _FROM.match(code)
            if m:
                for base in self.dotted(rel, m.group(1)):
                    for original, local in import_names(code):
                        bound.append(("", base) if original == "*" else (local, (base + "." + original).strip(".")))
            else:
                for part in _IMPORT.match(code).group(1).split(","):
                    words = part.split()
                    if words:
                        bound.append((words[2] if len(words) == 3 else words[0], words[0]))
            for local, package in bound:
                for module in dotted_marked:
                    if module.startswith(package + "."):
                        ways[(local + "." if local else "") + module[len(package) + 1:]] = module
        if ways:
            use = re.compile(r"(?<![\w.])(%s)\s*\." % "|".join(re.escape(w) for w in sorted(ways, key=len, reverse=True)))
            for line, _indent, code in self.lines(rel):
                if code.startswith(("from ", "import ")):
                    continue
                for m in use.finditer(_STRINGS.sub('""', code)):
                    out.append((line, "uses the fast-only module %s through its package (`%s`): import the module by its "
                                      "own name, in the branch" % (ways[m.group(1)], m.group(0))))
        return out

    # -- the whole tree
    def run(self) -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]], int]:
        """(refusals, notes, imports of marked files read): each (file, line, text), sorted."""
        refuse: list[tuple[str, int, str]] = []
        notes: list[tuple[str, int, str]] = []
        # WHICH MARKED FILES A REFUSAL CONCERNS (lane w506, 2026-12-18; `key_skip`). One refusal anywhere in the tree used
        # to put EVERY marked file back into every identical key, so a single live import in one family made every
        # fast-only edit of every other family rebuild and re-verify `identical`. Each refusal now names the marked
        # files it says something about (`unsafe`: marked file -> the refusal), and a marked file that another marked
        # file imports is unsafe when its importer is (`marked_edges`: no site is checked between two marked files).
        # A refusal that cannot be read down to a file (an import line the lint cannot read, a one-line import) concerns
        # every marked file whose name the line or the file mentions. Only the marked files no refusal concerns are left
        # out of the identical keys
        unsafe: dict[str, str] = {}
        marked_edges: dict[str, set[str]] = {}

        def taint(targets, why):
            for t in targets:
                if t in self.marked:
                    unsafe.setdefault(t, why)

        def named(text):
            return [m for m in self.marked if m.rsplit("/", 1)[-1][:-5] != "__init__"
                    and re.search(r"\b%s\b" % re.escape(m.rsplit("/", 1)[-1][:-5]), text)]
        for rel, line in self.misplaced.items():
            refuse.append((rel, line, "a `# fast-only:` line that is not the exact marker as the first line after the "
                                      "SPDX line: this file is not marked"))
        for rel, marker_line in self.marked.items():
            if rel.rsplit("/", 1)[-1] == "__init__.mojo":
                refuse.append((rel, marker_line, "a package's __init__.mojo cannot be fast-only: every import of a module "
                                                 "of the package compiles it"))
                taint([rel], "%s:%d a package's __init__.mojo cannot be fast-only" % (rel, marker_line))
            if "@export" in self.files[rel]:
                refuse += [(rel, line, "an `@export` in a fast-only file: an exported function may be emitted wherever "
                                       "its file is read")
                           for line, _indent, code in self.lines(rel) if code.startswith("@export")]
                taint([rel], "%s an `@export` in a fast-only file" % rel)
        stems = sorted({rel.rsplit("/", 1)[-1][:-5] for rel in self.marked} - {"__init__"})
        dotted_marked = sorted(name for name, rel in self.module_file.items() if rel in self.marked)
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
                        taint(named(code), "%s:%d an import on one line that may name it" % (rel, line))
                hidden = self.hidden_ways(rel, dotted_marked)
                refuse += [(rel, line, text) for line, text in hidden]
                if hidden:
                    # (a way to a marked module this reader cannot follow: every marked file the file names)
                    taint(named(self.files[rel]), "%s:%d %s" % (rel, hidden[0][0], hidden[0][1][:80]))
            for at, line, indent, module, names in self.imports(rel):
                targets = [t for t in self.resolve(rel, module, names) if t in self.marked and t != rel]
                if not targets:
                    continue
                read += 1
                if rel in self.marked:
                    marked_edges.setdefault(rel, set()).update(targets)
                    for target in targets:
                        back = [ln for _a, ln, _i, mod, nms in self.imports(target)
                                if rel in self.resolve(target, mod, nms)]
                        if back and (target not in self.marked or rel < target):
                            refuse.append((rel, line, "imports %s, which imports it back (%s:%d): a cycle"
                                           % (target, target, back[0])))
                            taint([rel, target], "%s:%d a cycle with %s" % (rel, line, target))
                    continue
                if not self.staged and is_check_program(rel):
                    continue
                why = self.site_problem(rel, at, indent)
                if why:
                    refuse.append((rel, line, "import of the fast-only %s: %s" % (", ".join(targets), why)))
                    taint(targets, "%s:%d imports it where an identical build may read it" % (rel, line))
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
                            taint([rel], "%s:%d a cycle with %s" % (rel, line, target))
        # a marked file an unsafe marked file imports is read wherever its importer is
        todo = sorted(unsafe)
        while todo:
            here = todo.pop()
            for nxt in sorted(marked_edges.get(here, ())):
                if nxt not in unsafe:
                    unsafe[nxt] = "%s imports it, and that file stays in the identical keys (%s)" % (here, unsafe[here])
                    todo.append(nxt)
        self.unsafe = unsafe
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
    """The file's text. One that cannot be read raises: taken for empty, its imports would prove nothing live."""
    return path.read_text(encoding="utf-8", errors="replace")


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
    The files are tree-relative. A reuse must never hide a real difference, so the key leaves a marked file out only
    when every import of THAT file in this tree is shown dead (rule (c) off: every staged file is compiled into a
    shipped library). PER FILE (lane w506, 2026-12-18): a refusal puts back into the keys the marked files it concerns
    (`Lint.run` unsafe: the file a live import names, a marked file with an @export, every marked file a line the lint
    cannot read may name, and every marked file one of those imports), not every marked file of the tree. Before, one
    refusal in one family made every fast-only edit of every family move every identical key. A tree that cannot be
    read leaves nothing out."""
    try:
        files = staged_files(tree)
    except OSError as e:
        return frozenset(), ["a staged file could not be read: %s" % e]
    lint = Lint(files, staged=True)
    refuse, _notes, _read_count = lint.run()
    lines = ["%s:%d %s" % r for r in refuse]
    return frozenset(lint.marked) - frozenset(lint.unsafe), lines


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
