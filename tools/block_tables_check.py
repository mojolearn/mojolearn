#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Every table that lists Sequential layer codes or layer names agrees, for EVERY code (lanes mamba2-nan and
layer-tables, 2026-11-23).

Where a layer code or name must appear for a layer to work end to end. Each place is checked below; "generic"
means the place reads the code through `is_block` and the model_blocks tables, so it needs no line per code, and
the check proves it still does (a literal code list there is how 42 to 46 went missing from load_state_dict).

  autograd/model_blocks.mojo (block layers, BLOCK_FIRST .. BLOCK_LAST: each code defined here, by a delegated
                              module, or in the never-assigned BLOCK_UNUSED_FIRST .. BLOCK_UNUSED_LAST)
    LAYER_* constants         the code itself; one constant per code, no gap, no value shared with model_description.mojo
    block_shape               construct and shape: argument validation and the output shape
    block_param_sizes         parameter layout: the tensors of the flat params_ vector
    block_param_names         state_dict / load_state_dict / checkpoint names of those tensors
    block_init_bounds         seeded init of each tensor
    block_tensor_dims         each tensor's shape for import, export and state_dict (a branch iff it has tensors)
    block_forward             forward (backward is the tape of the ops it records)
    block_reads               the codes that read an earlier layer's output (their reference is renumbered)
  delegated modules (DELEGATES below: autograd/nn_attention.mojo, nn_conv_blocks.mojo, ...): codes in
                              BLOCK_FIRST..BLOCK_LAST that a lane's own module defines and model_blocks' tables call
                              behind its admission function; the module's tables are checked like model_blocks'
  autograd/model_description.mojo  core codes 1..20 (LAYER_*); parse_model_v2 (block_shape, block_param_sizes)
  autograd/model.mojo         model_init_params (block_init_bounds), _model_forward_v2 (block_forward), _absorbed_activation
                              (block_reads):
                              generic over block codes
  autograd/model_checkpoint.mojo  checkpoint save and load names: generic (block_param_sizes, block_param_names)
  autograd/weight_import.mojo     import, export, state_dict layouts: generic (block_param_sizes, block_tensor_dims)
  (the old doors bindings/sequential_weights_pack.mojo and sequential_description_pack.mojo were checked here while
  they existed; they went with the old package, and their checks with them in old-python-core r4 C1, 2026-12-08)
  core/sequential_layers_result.mojo
    sequential_layer_name     code -> the name `model.layers` reports (the core's layer-name table); one non-empty,
                              unique name per code; name -> code is its inverse
  core/schema/nn_sequential.json
    Sequential.methods        a public method per name (the schema every adapter's Sequential is generated from)
  Generic, nothing per code: the checkpoint and export files (they store codes).
  Lane old-python-tools (2026-12-08): the names were read from the old package (bindings/mojolearn/_x_sequence_model.py
  `_LAYER`, `layer_names`, Sequential's methods and add() docstring; bindings/mojolearn/_verify_api_neural.py
  `SEQUENTIAL_LAYER_FIXTURES`), which nothing reads now; they come from the core's table and schema. The per-layer
  verify fixture check moves with verification into the core verify table (lane verify-in-core).

For model_blocks.mojo, per code: the number of tensors in block_param_sizes, block_param_names and block_init_bounds
is the same; block_tensor_dims has a branch exactly when the layer has parameters; no branch of the four tables is
empty; block_shape and block_forward name the code. An append counts on the list the table returns, whatever its name.
A `for _ in range(K):` around an append counts K appends. K is a number, or a number less tensors an argument word
leaves out (`range(4 - 2 * _x(xargs, i, 5))`, the word 0 or 1 by block_shape): then the largest count is taken, and the
three tables must also agree on how many tensors that word leaves out (`if _x(xargs, i, 5) == 0:` around two appends
says the same). A loop of any other count around an append is a problem, never a guess.
Source reading only: no build, no binding, no import of the package.

    python3 tools/block_tables_check.py [--root DIR | --tree SHA]    exit 0 when consistent, 1 with the list
    python3 tools/block_tables_check.py path/to/model_blocks.mojo    the model_blocks tables only
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# src/ is the Mojo import root (2026-12-09): the relative paths below are import-root-relative and are read under it.
SRC_DIR = "src"
SRC = ROOT / SRC_DIR
SOURCE = SRC / "autograd/model_blocks.mojo"
BLOCKS = "autograd/model_blocks.mojo"
MODEL = "autograd/model.mojo"
DESCRIPTION = "autograd/model_description.mojo"  # lane w1421: the codes and the parser, out of MODEL
CHECKPOINT = "autograd/model_checkpoint.mojo"
IMPORT = "autograd/weight_import.mojo"
PYMODEL = "autograd/sequential_layers_result.mojo"
SCHEMA = "core/schema/nn_sequential.json"
TABLES = ("block_param_sizes", "block_param_names", "block_init_bounds", "block_tensor_dims")
NAMED = ("block_shape", "block_forward")
#: (file, function, the calls it must make): the generic consumers of the block tables
GENERIC = (
    (DESCRIPTION, "parse_model_v2", ("is_block(", "block_shape(", "block_param_sizes(")),
    (MODEL, "model_init_params", ("is_block(", "block_init_bounds(")),
    (MODEL, "_model_forward_v2", ("is_block(", "block_forward(")),
    (MODEL, "_absorbed_activation", ("is_block(", "block_reads(")),
    (CHECKPOINT, None, ("is_block(", "block_param_sizes(", "block_param_names(")),
    (IMPORT, None, ("is_block(", "block_param_sizes(", "block_tensor_dims(")),
)
#: delegated block codes (lane nn-integrate, 2026-11-23): a module that defines its own LAYER_* codes and tables,
#: which model_blocks' tables call behind its admission function. Per module: the file, the admission function
#: (its codes lie in BLOCK_FIRST..BLOCK_LAST, which is_block admits), and for each model_blocks table the module's function (None: not delegated). The
#: module's tables are checked like model_blocks' own: per code the same tensor count in sizes, names and inits, a
#: dims branch exactly when it has tensors, and the shape (and forward, when named) function names the code.
DELEGATES = (
    ("autograd/nn_attention.mojo", "nn_attention_is", {
        "block_param_sizes": "nn_attention_param_sizes", "block_param_names": "nn_attention_param_names",
        "block_init_bounds": "nn_attention_init_bounds", "block_tensor_dims": "nn_attention_tensor_dims",
        "block_shape": "nn_attention_shape", "block_forward": None}),
    ("autograd/nn_activations.mojo", "is_nn_activation", {
        "block_param_sizes": "nn_act_param_sizes", "block_param_names": "nn_act_param_names",
        "block_init_bounds": "nn_act_init_bounds", "block_tensor_dims": "nn_act_tensor_dims",
        "block_shape": "nn_act_shape", "block_forward": "nn_act_forward"}),
    ("autograd/nn_conv3d_layers.mojo", "is_conv3d_layer", {
        "block_param_sizes": "conv3d_layer_sizes", "block_param_names": "conv3d_layer_names",
        "block_init_bounds": "conv3d_layer_bounds", "block_tensor_dims": "conv3d_layer_dims",
        "block_shape": "conv3d_layer_shape", "block_forward": "conv3d_layer_forward"}),
    # lane nn-layers-3d (2026-11-29): conv_transpose3d (79), upsample3d (80)
    ("autograd/nn_layers3d.mojo", "is_nn_layers3d", {
        "block_param_sizes": "nn_layers3d_sizes", "block_param_names": "nn_layers3d_names",
        "block_init_bounds": "nn_layers3d_bounds", "block_tensor_dims": "nn_layers3d_dims",
        "block_shape": "nn_layers3d_shape", "block_forward": "nn_layers3d_forward"}),
    # lane fft-3 (2026-11-29): afno2d (82)
    ("autograd/nn_afno.mojo", "is_nn_afno", {
        "block_param_sizes": "nn_afno_sizes", "block_param_names": "nn_afno_names",
        "block_init_bounds": "nn_afno_bounds", "block_tensor_dims": "nn_afno_dims",
        "block_shape": "nn_afno_shape", "block_forward": "nn_afno_forward"}),
    # lane post090-neural-1 (2026-12-01): relu6 .. glu (83..94); no parameters, so the four parameter tables are
    # not delegated (model_blocks' own empty lists answer for these codes)
    ("autograd/nn_extra.mojo", "is_nn_extra", {
        "block_param_sizes": None, "block_param_names": None,
        "block_init_bounds": None, "block_tensor_dims": None,
        "block_shape": "nn_extra_shape", "block_forward": "nn_extra_forward"}),
    # lane p090n-blocks (2026-12-01): mamba1_block .. transformer_block (95..98); the tables are computed from the
    # block's packed layout (block_step_ops.block_weight_sizes), one entry per present piece
    ("autograd/nn_block_kinds.mojo", "is_nn_block_kind", {
        "block_param_sizes": "nbk_sizes", "block_param_names": "nbk_names",
        "block_init_bounds": "nbk_bounds", "block_tensor_dims": "nbk_dims",
        "block_shape": "nbk_shape", "block_forward": "nbk_forward"}),
    # lane p090n-kinds2 (2026-12-01): moe (99), MoEBlock's block; its VJPs are route_ops' MoeRules (ModelRules)
    ("autograd/nn_moe.mojo", "is_nn_moe", {
        "block_param_sizes": "nn_moe_sizes", "block_param_names": "nn_moe_names",
        "block_init_bounds": "nn_moe_bounds", "block_tensor_dims": "nn_moe_dims",
        "block_shape": "nn_moe_shape", "block_forward": "nn_moe_forward"}),
    # lane nf-leftovers-2 (2026-12-02): gcn_conv .. spectral_conv1d (100..104), mojolearn.neuralops' programs; their
    # VJPs are NgkRules (ModelRules)
    ("autograd/nn_graph_kinds.mojo", "is_nn_graph_kind", {
        "block_param_sizes": "ngk_sizes", "block_param_names": "ngk_names",
        "block_init_bounds": "ngk_bounds", "block_tensor_dims": "ngk_dims",
        "block_shape": "ngk_shape", "block_forward": "ngk_forward"}),
    # audit w1306 (2026-12-31): sparsemax (105); no parameters; its VJP is NnSparsemaxRules (ModelRules)
    ("autograd/nn_sparsemax.mojo", "is_nn_sparsemax", {
        "block_param_sizes": None, "block_param_names": None,
        "block_init_bounds": None, "block_tensor_dims": None,
        "block_shape": "nn_sparsemax_shape", "block_forward": "nn_sparsemax_forward"}),
    # lane w1354 (2026-12-31): quadratic_program (106); its VJP is NnQuadraticRules (ModelRules)
    ("autograd/nn_quadratic.mojo", "is_nn_quadratic", {
        "block_param_sizes": "nn_quadratic_sizes", "block_param_names": "nn_quadratic_names",
        "block_init_bounds": "nn_quadratic_bounds", "block_tensor_dims": "nn_quadratic_dims",
        "block_shape": "nn_quadratic_shape", "block_forward": "nn_quadratic_forward"}),
    # lane w1354 (2026-12-31): equilibrium (107); its VJP is NnEquilibriumRules (ModelRules)
    ("autograd/nn_equilibrium.mojo", "is_nn_equilibrium", {
        "block_param_sizes": "nn_equilibrium_sizes", "block_param_names": "nn_equilibrium_names",
        "block_init_bounds": "nn_equilibrium_bounds", "block_tensor_dims": "nn_equilibrium_dims",
        "block_shape": "nn_equilibrium_shape", "block_forward": "nn_equilibrium_forward"}),
    ("autograd/nn_conv_blocks.mojo", "is_nn_conv", {
        "block_param_sizes": "nnc_param_sizes", "block_param_names": "nnc_param_names",
        "block_init_bounds": "nnc_init_bounds", "block_tensor_dims": "nnc_tensor_dims",
        "block_shape": "nnc_shape", "block_forward": "nnc_forward"}),
)
#: the Sequential methods a core layer name is added by, where they are not the name itself or a dimension form of it
METHOD_FORMS = {"projected_lstm": ("lstm",), "recurrent": ("rnn", "lstm", "gru"),
                # (lane w685: the 3-D upsampling record's name; upsample adds it for a call stating three axes)
                "upsample3d": ("upsample",)}
#: the dimension suffixes of a method form (batch_norm -> batch_norm1d)
DIM_SUFFIXES = ("1d", "2d", "3d")
_CODE = re.compile(r"\bcode == (LAYER_[A-Z0-9_]+)")
_HEADER = re.compile(r"^\s*(?:el)?if\b.*\bcode == LAYER_")
_LOOP = re.compile(r"^\s*for _ in range\((.*)\):$")
#: a loop's count: a number, then the tensors an argument word leaves out (or adds)
_PASSES = re.compile(r"(\d+)((?:\s*[-+]\s*(?:\d+\s*\*\s*)?_x\(xargs, i, \d+\))*)")
_TERM = re.compile(r"([-+])\s*(?:(\d+)\s*\*\s*)?_x\(xargs, i, (\d+)\)")
#: the same said by a condition: the appends under it are there when the word is 0 (or 1)
_GUARD = re.compile(r"^\s*if _x\(xargs, i, (\d+)\) == ([01]):$")


def constants(text):
    """{name: value} of the module's `comptime LAYER_* = <int>` lines, and BLOCK_FIRST / BLOCK_LAST."""
    out = {}
    for m in re.finditer(r"^comptime ((?:LAYER|BLOCK)_[A-Z0-9_]+) = (\d+)\b", text, re.M):
        out[m.group(1)] = int(m.group(2))
    return out


def function_body(text, name, required=True):
    """The lines of `def name(...)` up to the next top-level statement."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"def {name}(") or line.startswith(f"def {name}["):
            body = []
            for nxt in lines[i + 1:]:
                # a multi-line signature closes with `) raises -> T:` at column 0
                if nxt and not nxt[0].isspace() and not nxt.startswith(("#", ")")):
                    break
                body.append(nxt)
            return body
    if required:
        raise SystemExit(f"block_tables_check: {name} not found in the source")
    return None


def _passes(expr):
    """(the largest count, {argument word: passes fewer when the word is 1}) of a loop's range, or None when it is
    neither a number nor a number and argument words."""
    m = _PASSES.fullmatch(expr.strip())
    if m is None:
        return None
    most, fewer = int(m.group(1)), {}
    for sign, times, word in _TERM.findall(m.group(2)):
        n = int(times or 1)
        if sign == "+":
            most += n
        fewer[word] = fewer.get(word, 0) + (n if sign == "-" else -n)
    return most, fewer


class Count:
    """The appends of one branch to the list its function returns: how many at most; per argument word, how many fewer
    when the word is 1 (below 0: more); whether it has a counted loop; the loops around an append that no rule reads."""

    def __init__(self):
        self.appends, self.fewer, self.looped, self.unread = 0, {}, False, []


def returned_lists(body):
    """The names of the lists a table function returns (`return sizes^`); `out` where it returns none by name."""
    return set(re.findall(r"^\s*return (\w+)\^", "\n".join(body), re.M)) or {"out"}


def count_branch(body, start, indent, lists):
    """(Count, the line after it) of the branch whose lines begin at START under a header indented INDENT."""
    count = Count()
    append = re.compile(r"\b(?:" + "|".join(sorted(lists)) + r")\.append\(")
    scopes = []  # the enclosing loops and conditions on a word: (indent, passes, {word: passes fewer}, unread range)
    j = start
    while j < len(body):
        line = body[j].split("#")[0].rstrip()
        if line:
            ind = len(line) - len(line.lstrip())
            if ind <= indent:
                break
            while scopes and ind <= scopes[-1][0]:
                scopes.pop()
            loop, guard = _LOOP.match(line), _GUARD.match(line)
            if loop:
                passes = _passes(loop.group(1))
                if passes is None:
                    scopes.append((ind, 1, {}, loop.group(1)))
                else:
                    scopes.append((ind, passes[0], passes[1], None))
                count.looped = True
            elif guard:
                scopes.append((ind, 1, {guard.group(1): 1 if guard.group(2) == "0" else -1}, None))
            elif append.search(line):
                total = 1
                for _, n, _, _ in scopes:
                    total *= n
                count.appends += total
                for _, n, fewer, unread in scopes:
                    for word, less in fewer.items():
                        count.fewer[word] = count.fewer.get(word, 0) + (total // n * less if n else 0)
                    if unread is not None:
                        count.unread.append(unread)
        j += 1
    return count, j


def word_problems(code, found):
    """Where one of the sizes, names and inits (FOUND: their Counts) is written with a counted loop: the argument words
    on which the three disagree."""
    out = []
    if not any(c.looped for c in found):
        return out
    for word in sorted(set().union(*(c.fewer for c in found))):
        less = [c.fewer.get(word, 0) for c in found]
        if len(set(less)) > 1:
            out.append(f"{code}: argument word {word} leaves out {less[0]} parameter sizes, {less[1]} names and "
                       f"{less[2]} inits")
    return out


def branches(body):
    """[(codes, Count)] per `if/elif code == LAYER_*` branch of a table function, in order. A branch ends at the
    next line indented at or left of its header (another header, an else, the return)."""
    out = []
    lists = returned_lists(body)
    i = 0
    while i < len(body):
        line = body[i]
        if not _HEADER.match(line):
            i += 1
            continue
        indent = len(line) - len(line.lstrip())
        codes = _CODE.findall(line)
        count, i = count_branch(body, i + 1, indent, lists)
        out.append((codes, count))
    return out


def unused_codes(values):
    """The codes BLOCK_UNUSED_FIRST..BLOCK_UNUSED_LAST (never assigned, not layers)."""
    lo, hi = values.get("BLOCK_UNUSED_FIRST"), values.get("BLOCK_UNUSED_LAST")
    return set(range(lo, hi + 1)) if lo is not None and hi is not None else set()


def delegated_values(read=None):
    """The codes the DELEGATES modules define: {value: name}."""
    read = read or reader()
    out = {}
    for rel, _, _ in DELEGATES:
        text = read(rel)
        if text is not None:
            for k, v in constants(text).items():
                if k.startswith("LAYER_"):
                    out[v] = k
    return out


def check_text(text, delegated=None):
    """check() over model_blocks.mojo's TEXT; DELEGATED {value: name} are the codes the lanes' own modules define
    (None: read them from the tree)."""
    if delegated is None:
        delegated = delegated_values()
    values = constants(text)
    first, last = values.get("BLOCK_FIRST"), values.get("BLOCK_LAST")
    if first is None or last is None:
        return ["BLOCK_FIRST / BLOCK_LAST not found"], {}
    unused = unused_codes(values)
    names = {v: k for k, v in values.items() if k.startswith("LAYER_") and first <= v <= last}
    problems = []
    for k, v in values.items():
        if k.startswith("LAYER_") and v > last:
            problems.append(f"{k} = {v} lies above BLOCK_LAST = {last} (is_block refuses it)")
    for v, k in delegated.items():
        if v > last:
            problems.append(f"{k} = {v} (a delegated module's) lies above BLOCK_LAST = {last} (is_block refuses it)")
    for v in range(first, last + 1):
        here, there = v in names, v in delegated
        if v in unused:
            if here or there:
                problems.append(f"code {v}: lies in BLOCK_UNUSED_FIRST..BLOCK_UNUSED_LAST but is "
                                f"{names.get(v) or delegated.get(v)}")
        elif here and there:
            problems.append(f"code {v}: {names[v]} here and {delegated[v]} in a delegated module")
        elif not here and not there:
            problems.append(f"code {v}: no LAYER_ constant between BLOCK_FIRST and BLOCK_LAST (here, in a "
                            f"delegated module, or BLOCK_UNUSED)")
    counts = {name: [0, 0, 0, 0] for name in names.values()}
    seen = {name: [0, 0, 0, 0] for name in names.values()}
    found = {name: [Count() for _ in TABLES] for name in names.values()}
    for t, table in enumerate(TABLES):
        for codes, count in branches(function_body(text, table)):
            for code in codes:
                if code not in counts:
                    problems.append(f"{table}: {code} is not a block layer code")
                    continue
                seen[code][t] += 1
                counts[code][t] = count.appends
                found[code][t] = count
                if count.appends == 0:
                    problems.append(f"{table}: the {code} branch is empty")
                for expr in count.unread:
                    problems.append(f"{table}: the {code} branch appends in a loop over range({expr}), which has no "
                                    f"rule here")
    for code, (n_sizes, n_names, n_inits, n_dims) in counts.items():
        for t, table in enumerate(TABLES):
            if seen[code][t] > 1:
                problems.append(f"{table}: {code} has {seen[code][t]} branches")
        if not (n_sizes == n_names == n_inits):
            problems.append(f"{code}: {n_sizes} parameter sizes, {n_names} names and {n_inits} inits")
        problems += word_problems(code, found[code][:3])
        if (n_sizes > 0) != (seen[code][3] > 0):
            problems.append(f"{code}: {n_sizes} parameter tensors but "
                            f"{'a' if seen[code][3] else 'no'} block_tensor_dims branch")
    for fn in NAMED:
        named = set(_CODE.findall("\n".join(function_body(text, fn))))
        for code in counts:
            if code not in named:
                problems.append(f"{fn}: no rule for {code}")
    return problems, {c: tuple(n) for c, n in counts.items()}


def check(path=SOURCE):
    """The list of disagreements of model_blocks.mojo's four tables (empty: consistent) and the per-code table
    {code name: (sizes, names, inits, dims)}: the tensor counts of the first three tables, and the appends of the
    code's block_tensor_dims branch (the axes it can give a shape; 0 without a branch)."""
    return check_text(Path(path).read_text(encoding="utf-8"))


def _cond_codes(text, cond, consts):
    """The LAYER_* names a branch condition admits: named in it, or in the body of a helper it calls."""
    found = set(re.findall(r"\b(LAYER_[A-Z0-9_]+)\b", cond))
    for helper in re.findall(r"\b(_?[a-z][a-z0-9_]*)\(code\b", cond):
        body = function_body(text, helper, required=False) or []
        found |= set(re.findall(r"\b(LAYER_[A-Z0-9_]+)\b", "\n".join(body)))
        joined = "\n".join(body)
        m = re.search(r"code >= ([A-Z0-9_]+) and code <= ([A-Z0-9_]+)", joined)
        allc = {k.group(1): int(k.group(2)) for k in re.finditer(r"^comptime ([A-Z0-9_]+) = (\d+)\b", text, re.M)}
        # a bound named by another constant (nn_block_kinds: `comptime NBK_FIRST = LAYER_MAMBA1_BLOCK`)
        for k in re.finditer(r"^comptime ([A-Z0-9_]+) = ([A-Z][A-Z0-9_]*)\s*(?:#.*)?$", text, re.M):
            if k.group(2) in allc:
                allc[k.group(1)] = allc[k.group(2)]
        if m and m.group(1) in allc and m.group(2) in allc:
            lo, hi = allc[m.group(1)], allc[m.group(2)]
            found |= {k for k, v in consts.items() if k.startswith("LAYER_") and lo <= v <= hi}
    return {c for c in found if c in consts}


def _delegate_branches(text, fn, consts):
    """[(codes, Count)] per top-level `if` branch of a delegated table function (any admitting condition)."""
    body = function_body(text, fn, required=False)
    if body is None:
        return None
    lists = returned_lists(body)
    out = []
    i = 0
    while i < len(body):
        line = body[i]
        m = re.match(r"^(\s{4})(?:el)?if\b(.*):\s*(#.*)?$", line)
        if not m:
            i += 1
            continue
        codes = _cond_codes(text, m.group(2), consts)
        count, i = count_branch(body, i + 1, 4, lists)
        out.append((codes, count))
    return out


def check_delegate(path, text, admit, tables, blocks_text):
    """(problems, {code name: (sizes, names, inits, dims)}, {code name: value}) of one delegated module."""
    consts = {k: v for k, v in constants(text).items() if k.startswith("LAYER_")}
    problems = []
    if not consts:
        return [f"{path}: no LAYER_ constants"], {}, {}
    admitted = _cond_codes(text, f"{admit}(code)", consts)
    for c in sorted(set(consts) - admitted):
        problems.append(f"{path}: {c} is not admitted by {admit}")
    bvals = constants(blocks_text)
    first, last, unused = bvals.get("BLOCK_FIRST"), bvals.get("BLOCK_LAST"), unused_codes(bvals)
    for c in sorted(admitted):
        v = consts[c]
        if first is None or not (first <= v <= last) or v in unused:
            problems.append(f"{path}: {c} = {v} lies outside model_blocks' BLOCK_FIRST..BLOCK_LAST (is_block refuses it)")
    counts = {c: [0, 0, 0, 0] for c in admitted}
    seen = {c: [0, 0, 0, 0] for c in admitted}
    found = {c: [Count() for _ in TABLES] for c in admitted}
    for t, table in enumerate(TABLES):
        fn = tables.get(table)
        if fn is None:
            continue
        if fn + "(" not in "\n".join(function_body(blocks_text, table, required=False) or []):
            problems.append(f"{BLOCKS} {table}: does not call {fn}")
        branches_ = _delegate_branches(text, fn, consts)
        if branches_ is None:
            problems.append(f"{path}: {fn} not found")
            continue
        for codes, count in branches_:
            for code in codes:
                if code in counts:
                    seen[code][t] += 1
                    counts[code][t] = count.appends
                    found[code][t] = count
                    if count.appends == 0:
                        problems.append(f"{path} {fn}: the {code} branch is empty")
                    for expr in count.unread:
                        problems.append(f"{path} {fn}: the {code} branch appends in a loop over range({expr}), which "
                                        f"has no rule here")
    for code, (n_sizes, n_names, n_inits, _) in counts.items():
        if not (n_sizes == n_names == n_inits):
            problems.append(f"{path} {code}: {n_sizes} parameter sizes, {n_names} names and {n_inits} inits")
        problems += word_problems(f"{path} {code}", found[code][:3])
        if (n_sizes > 0) != (seen[code][3] > 0):
            problems.append(f"{path} {code}: {n_sizes} parameter tensors but "
                            f"{'a' if seen[code][3] else 'no'} tensor_dims branch")
    for table in NAMED:
        fn = tables.get(table)
        if fn is None:
            continue
        body = function_body(text, fn, required=False)
        if body is None:
            problems.append(f"{path}: {fn} not found")
            continue
        joined = "\n".join(body)
        code_lines = [l.strip() for l in body if l.strip() and not l.strip().startswith("#")]
        if table == "block_shape" and code_lines and code_lines[-1] == "return cur":
            continue  # every code the module admits keeps its input's shape unless a branch says otherwise
        named = set(re.findall(r"\b(LAYER_[A-Z0-9_]+)\b", joined))
        for line in body:
            m = re.match(r"^\s*(?:el)?if\b(.*):", line)
            if m:
                named |= _cond_codes(text, m.group(1), consts)
            # a body generic over its codes dispatches through a helper of the code (nn_block_kinds' nbk_forward:
            # `var scode = nbk_step_code(code)`): the codes that helper maps are the rules
            a = re.match(r"^\s*var\s+\w+(?:\s*:\s*\w+)?\s*=\s*(_?[a-z][a-z0-9_]*\(code\b.*)$", line)
            if a:
                named |= _cond_codes(text, a.group(1), consts)
        for code in counts:
            if code not in named:
                problems.append(f"{path} {fn}: no rule for {code}")
    return problems, {c: tuple(n) for c, n in counts.items()}, {c: consts[c] for c in admitted}


# ------------------------------------------------------------------ the other files
def _core_layer_names(text):
    """The core's code -> name table (autograd/sequential_layers_result.mojo `sequential_layer_name`, the list literal
    `names`), or None when the function or its list is not found."""
    body = "\n".join(function_body(text, "sequential_layer_name", required=False) or [])
    m = re.search(r"var\s+names\s*:\s*List\[String\]\s*=\s*\[(.*?)\]", body, re.S)
    if m is None:
        return None
    return tuple(re.findall(r'"([^"]*)"', m.group(1)))


def _schema_methods(text):
    """The method names of the Sequential estimator in core/schema/nn_sequential.json."""
    import json
    for est in json.loads(text).get("estimators", []):
        if est.get("name") == "Sequential":
            return {m.get("name") for m in est.get("methods", [])}
    return set()


def _core_tables(names_text, schema_text):
    """({name: code}, the code -> name tuple, Sequential's method names): the core's table and schema in the shape the
    checks below read. A name names one code (the projected LSTM is selected by lstm(proj_size=...))."""
    layer_names = _core_layer_names(names_text)
    layer = {} if layer_names is None else {n: v for v, n in enumerate(layer_names) if n}
    methods = _schema_methods(schema_text) if schema_text is not None else set()
    return layer, layer_names, methods


def check_files(read):
    """The disagreements across every place of the module docstring. READ(relative path) -> text or None."""
    problems = []
    texts = {}
    for rel in (BLOCKS, MODEL, DESCRIPTION, CHECKPOINT, IMPORT, PYMODEL, SCHEMA):
        texts[rel] = read(rel)
        if texts[rel] is None:
            problems.append(f"{rel}: missing")
    if any(texts[rel] is None for rel in (BLOCKS, MODEL, DESCRIPTION, PYMODEL)):
        return problems, {}
    block_problems, table = check_text(texts[BLOCKS], delegated_values(read))
    problems += [f"{BLOCKS}: {p}" for p in block_problems]
    bvals, mvals = constants(texts[BLOCKS]), constants(texts[DESCRIPTION])
    first, last = bvals.get("BLOCK_FIRST"), bvals.get("BLOCK_LAST")
    codes = {}
    for rel, vals in ((DESCRIPTION, mvals), (BLOCKS, bvals)):
        for name, v in vals.items():
            if not name.startswith("LAYER_"):
                continue
            if v in codes and codes[v] != name:
                problems.append(f"{rel}: {name} = {v} is also {codes[v]}")
            codes[v] = name
            if rel == DESCRIPTION and first is not None and v >= first:
                problems.append(f"{DESCRIPTION}: core {name} = {v} lies in the block range {first}..{last}")
    for rel, admit, tables in DELEGATES:
        dtext = read(rel)
        if dtext is None:
            problems.append(f"{rel}: missing")
            continue
        dprob, dtable, dvals = check_delegate(rel, dtext, admit, tables, texts[BLOCKS])
        problems += dprob
        for name, v in dvals.items():
            if v in codes and codes[v] != name:
                problems.append(f"{rel}: {name} = {v} is also {codes[v]}")
            bvals.setdefault(name, v)
            codes[v] = name
        table.update(dtable)

    # generic consumers: no per-code line, the model_blocks tables instead
    for rel, fn, calls in GENERIC:
        text = texts.get(rel)
        if text is None:
            continue
        body = text if fn is None else "\n".join(function_body(text, fn, required=False) or [])
        where = f"{rel}" + (f" {fn}" if fn else "")
        if fn is not None and not body:
            problems.append(f"{where}: function not found")
            continue
        for call in calls:
            if call not in body:
                problems.append(f"{where}: does not call {call[:-1]} (a layer's tables are read through it)")
        if first is not None:
            for m in re.finditer(r"\bcode\s*(==|>=|>|<=|<)\s*(\d+)", body):
                v = int(m.group(2))
                if v >= first or (m.group(1) in (">=", ">") and v >= first - 1):
                    problems.append(f"{where}: compares a code with the literal {v}; read block codes through "
                                    f"is_block and the model_blocks tables")

    # autograd/sequential_layers_result.mojo (the layer-name table) and core/schema/nn_sequential.json (the methods)
    layer, layer_names, methods = _core_tables(texts[PYMODEL], texts.get(SCHEMA))
    named_codes = {}
    for name, v in layer.items():
        if v == 0:
            continue
        if v not in codes:
            problems.append(f"{PYMODEL} sequential_layer_name: {name!r} -> {v} is no LAYER_ code")
        named_codes.setdefault(v, []).append(name)
    for v, cname in sorted(codes.items()):
        if v not in named_codes:
            problems.append(f"{PYMODEL} sequential_layer_name: no name for {cname} ({v})")
    for name in layer:
        # The core's table holds the name `model.layers` reports; the public method that adds the layer is that name,
        # a dimension form of it (batch_norm -> batch_norm1d / 2d / 3d, constant_pad -> constant_pad1d / 2d) or, for the
        # names METHOD_FORMS lists, one of its methods (the projected layer is lstm(proj_size=...), recurrent is rnn /
        # lstm / gru).
        if texts.get(SCHEMA) is None:
            continue
        forms = METHOD_FORMS.get(name, (name,))
        if not any(m in methods or any(x.startswith(m) and x[len(m):] in DIM_SUFFIXES for x in methods)
                   for m in forms):
            problems.append(f"{SCHEMA} Sequential: no method {forms[0]}()")
    if layer_names is None:
        problems.append(f"{PYMODEL}: no names list in sequential_layer_name")
    else:
        top = max(codes) if codes else 0
        if len(layer_names) != top + 1:
            problems.append(f"{PYMODEL} layer_names: {len(layer_names)} entries for codes 0..{top}")
        for v, cname in sorted(codes.items()):
            if v >= len(layer_names) or not layer_names[v]:
                problems.append(f"{PYMODEL} layer_names: no name for {cname} ({v})")
        for v, n in enumerate(layer_names):
            if n and v not in codes:
                problems.append(f"{PYMODEL} layer_names: {n!r} at {v}, which is no LAYER_ code")
        given = [n for n in layer_names if n]
        for n in sorted({n for n in given if given.count(n) > 1}):
            problems.append(f"{PYMODEL} layer_names: {n!r} names more than one code")

    return problems, table


def reader(root=None, tree=None):
    """READ(import-root-relative path) -> text or None, from the src/ of repository ROOT or of git commit TREE."""
    if tree is not None:
        def read(rel):
            p = subprocess.run(["git", "show", f"{tree}:{SRC_DIR}/{rel}"], cwd=root or ROOT, capture_output=True)
            return p.stdout.decode("utf-8") if p.returncode == 0 else None
        return read
    base = Path(root or ROOT) / SRC_DIR

    def read(rel):
        path = base / rel
        return path.read_text(encoding="utf-8") if path.is_file() else None
    return read


def main(argv):
    args = argv[1:]
    if args and not args[0].startswith("--"):
        problems, table = check(Path(args[0]))
    else:
        root = tree = None
        if "--root" in args:
            root = args[args.index("--root") + 1]
        if "--tree" in args:
            tree = args[args.index("--tree") + 1]
        problems, table = check_files(reader(root, tree))
    for code, (s, n, i, d) in sorted(table.items()):
        print(f"{code:<26} sizes {s} names {n} inits {i} dims {'yes' if d else 'no'}")
    for p in problems:
        print("DISAGREE", p)
    print(f"BLOCK_TABLES {'consistent' if not problems else 'INCONSISTENT'}: {len(table)} block codes, "
          f"{len(problems)} problems")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
