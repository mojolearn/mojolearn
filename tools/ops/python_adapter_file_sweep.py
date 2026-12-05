#!/usr/bin/env python3
"""Python out of the core, the FILE-LEVEL sweep: for every Mojo file that names Python, what work is still in it.

Read-only over source text (no import of mojolearn, no compile, no network). The status tool
(tools/ops/python_out_of_core_status.py) counts progress by PUBLIC NAME; this counts it by FILE, so it also sees work
that hangs off no public name, or a door that became one call for its public methods while helpers in it, or in a
neighbouring file, still compute. Lane FS of wave 6 (pyout-w6-sweep-files.md).

A file "names Python" by the status tool's own test (its `PY_RE`, read from that module, so the counts agree). For
each such file one TSV row: path, code lines (the status tool's count: non-blank, non-`#` lines), the public family
and names that reach it, the SIGNALS below (each a count and the first line), the class, and the function holding the
most work points. Signals are read from the code with docstrings, string literals and comments blanked out.

WORK signals
  data_loops   a `for`/`while` loop whose bound is a data size (rows, n, samples, nnz, elements, iterations, a
               `len()` of a buffer, ...) and whose body does arithmetic on values: an assignment or accumulation whose
               right side (outside `[...]`) carries + - * / % min max or a math call, or a compare-and-keep of buffer
               values. Not arithmetic: counter / cursor / address updates (`offset += stride`), text building (a
               string literal or `String(` on the line), address computations, and a compare whose branch only
               raises (a refusal). A call of a typed function imported from a Python-free module (not a type,
               pointer, address, word, key or check helper, nor a read / store / copy / cast / gather helper) counts
               as arithmetic: per-element compute through a typed
               callee (`normal_p(s, ...)` per (row, gene)), only in a loop with a strong data bound (a task's chunk
               `range(lo, hi)` is one). Python calls in the body count against it (the loop counts when its arithmetic
               lines are at least its Python lines). A bound that is a size of the MODEL (features, classes,
               components, members, trees, bins, folds, outputs, lags: what a PACK of fitted tables loops over) or
               any other non-structural bound needs two arithmetic lines; a structural bound (rank, shape words, axes,
               names, keys, a constant) never counts. Nested loops count once. A `# driver-loop:` tag does not excuse
               a loop (tagged ones are counted apart, `data_loops_tagged`).
  copy_loops   a data-bound loop whose body only moves values (indexed assignment): a typed copy or conversion;
               `data_copy` the subset whose bound is unmistakably the data's size (rows, samples, nnz, elements,
               cells, tokens, documents, a task chunk's `hi`: PASS_BOUND): a pass over the data.
  pyval_loops  a data-bound loop whose body is mostly Python calls (a per-element Python crossing). Glue, per element.
  device_strong  kernel launches and device buffers: enqueue_*(, `DeviceContext(`, create_buffer, compile_function,
               thread / block indices (a binding entry's `ctx.synchronize()` after its one typed call is not counted).
  device_weak  uploads, downloads, device allocation (`device_allocate(`, `.dev_alloc(`), `.adopt(`, a kit's `.dev_*(`
               calls, plan builders, stages, runners, launches: device handling started here.
  resident     arena / lease / scope words (information only: the arena doors are a slot read, one typed run, unpins).
  host_parallel  host_parallelize / parallelize / vectorize called here: a data pass split over the host's cores.
  scan_loops   a loop over the data (PASS_BOUND) whose body only compares buffer values and raises: a refusal
               scan over the data (a data pass that belongs in RUN, the inventory's "value loops").
  dispatch     work sent elsewhere through Python objects: a process-pool wave, a shard map, a device-plan entry around
               a plain public door (`plan_enter_all`).
  process      worker-process management and peer transport (fork / spawn / kill / reap / sockets, transport_accept /
               receive / send / connect).
  program      a program assembled here from typed stage builders (`*_stages(`, `*_stage(`, `.stage(`); pinning the
               inputs of a program a typed entry builds (`prog.pin_arg`) is UNPACK, not counted.
  state_strong a module-level slot (`comptime X = SharedSlot[T, ...]`) whose type T keeps typed buffers or owners (T's
               fields anywhere in the tree) or is an export registry / resident / arena / store; `state_weak`: a slot
               of Python objects, names, API tables, connections or words (hoisted admission: glue). `locks`.
  owner_structs  structs this file defines that hold typed buffers or owners (information: request structs and pins
               of UNPACK are such structs too, so it decides nothing).
  numerics     math calls on values (sqrt, exp, log, ...; NaN checks excluded), sort / argsort, exact linear algebra
               names (cholesky, solve, gemm, matmul, qr, svd, eig, lstsq, dot, norm), random draws, reductions.
  compose      a public estimator method of a Python object called from here (`est_call(clone, "fit", ...)`,
               `meta_member_call(member, "predict", ...)`, `py_attr(est, "fit")`), a Python estimator class
               instantiated (`py_call(cause_class)`), a member set built (`MemberSet(`: the door drives member fits
               in waves), or another door's public operation called (`survival_cox_fit(` from a `*_door` module),
               these three counted only inside a loop (per wave, member or cause). Cloning candidate estimators
               (UNPACK of a meta model's members) is not counted.
  multi_run    a function calling two or more distinct typed RUN entries (`*_run(`, `run_*(`): RUN composed here.
  byname       a compiled export called by name with boxed Python values (the status tool's own crossing lines).
  boxed_entry  a compiled entry held in a variable called with boxed ints or addresses (`py_call(entry, Int(...))`),
               or a compiled entry fetched by name from a model's `_native_entries` (then called with boxed values).
  compute_loops  the data loops over the data (PASS_BOUND) whose body calls a typed numeric callee per row or element
               (`argmax_rows_f32(...)` per batch row): computation in the door even when it is one loop.
  owed         `# py-out-owed:` markers.
ADAPTER signals (for contrast): arg_reads, type_checks (admission), refusals raised, wrapping (arrays, tuples, lists,
setitem / setattr). typed_calls: distinct names imported from a Python-free module that the file calls (information).

THE RULE (the class of a file; calibrated by reading, pyout-w6-sweep-files-RESULT.md):
  WORK    data_loops >= 2, or compute_loops >= 1, or device_strong >= 1, or byname >= 1, or boxed_entry >= 1, or state_strong >= 1, or
          numerics >= 8, or compose >= 2, or (multi_run >= 1 and device_weak >= 2), or device_weak >= 4, or
          (host_parallel >= 1 and data_loops >= 1), or program >= 3, or dispatch >= 1, or process >= 3: it
          computes on values, drives the device, holds state, composes public operations or sends work elsewhere
          through Python objects.
  ADAPTER no work signal and no data pass: data_loops, device_weak, numerics, program, process, owed, compose,
          multi_run and data_pass are 0 (loops over Python objects, model-size copies, weak slots and request
          structs are adapter glue).
  THIN    what is left with small glue: data_loops <= 1, numerics <= 7, device_weak <= 3, compose <= 1, no owed
          marker. `data_pass` (data_copy + scan_loops + host_parallel) > 0 marks a THIN file that still holds a
          typed pass over the data (a gather, a dtype conversion, a refusal scan): no computation, but code that
          compiles without Python and belongs in RUN.
  UNSURE  the rest.
  REVIEWED-ADAPTER  a file THE RULE classes WORK whose every hit of every WORK-rule signal is a reviewed site: a row
          of tools/ops/python_adapter_reviewed_sites.tsv (path, function, signal, the standard's adapter bullet, the
          commit it was read at, the function's text hash) whose hash is the function's CURRENT hash. The rule itself
          is unchanged; a reviewed function that changes matches no row and its sites count again; `byname` and
          `state_strong` hits are never reviewed. `--review-stub FILE...` prints candidate rows for a reader to judge.

Name link (does a public name the status tool or the inventory lists reach this file?):
  DOOR    the file is a door a public name's trace reaches (status tool trace, member family boundary doors) or that
          the inventory (pyout-w5-inventory.tsv) cites;
  REACHED the file is imported (transitively, through Python-naming files) by such a door: the name is known, the
          work in THIS file is not named;
  ROOT    a binding image's root file (`bindings/_mojolearn_*.mojo`) whose imported doors are DOOR or REACHED;
  NONE    no listed public name reaches it.

The file scan is split over every core of the host (one unit per file, worker count from os.cpu_count()); the
name trace and the import closure are a few small tables.

  python3 -I tools/ops/python_adapter_file_sweep.py [--repo DIR] [--tsv OUT.tsv] [--inventory TSV]
                                                    [--lanes DIR] [--summary] [--explain FILE ...]
"""
import argparse
import collections
import concurrent.futures
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


# the status tool, imported by path (a sibling tool, not the package): its Python test, file list, scan and trace
sys.path.insert(0, HERE)
import python_out_of_core_status as ST  # noqa: E402

# ------------------------------------------------------------------ text preparation


def blank_strings(text):
    """The text with docstrings, string literals and comments replaced by spaces (newlines kept, so line numbers
    hold). Mojo's string forms: '...', "...", triple-quoted of either quote, with backslash escapes."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "#":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
            continue
        if c in "\"'":
            q3 = text[i:i + 3]
            if q3 in ('"""', "'''"):
                j = text.find(q3, i + 3)
                j = n if j < 0 else j + 3
                seg = text[i:j]
                out.append(q3[0] + "".join("\n" if ch == "\n" else " " for ch in seg[1:-1]) + q3[0])
                i = j
                continue
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(c + " " * max(0, j - i - 2) + (c if j - i >= 2 else ""))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def strip_brackets(s):
    """`s` with the contents of every [...] removed (index arithmetic is addressing, not arithmetic on values)."""
    out, depth = [], 0
    for ch in s:
        if ch == "[":
            depth += 1
            out.append("[")
        elif ch == "]":
            depth = max(0, depth - 1)
            out.append("]")
        elif depth == 0:
            out.append(ch)
    return "".join(out)


# ------------------------------------------------------------------ signal patterns

#: a loop bound that is a data size
DATA_BOUND = re.compile(
    r"(?<!\.)\b(?:hi|upper|stop|n|m|k|p|d|nr|nc|nn|nk|nf|ns|nt|nb|nx|ny|nz|ncol|nrow|rows?|cols?|columns|n_\w+|\w+_n|\w*_rows|\w*_cols|"
    r"\w*samples?\w*|\w*features?\w*|nnz|\w*classes\w*|\w*trees?\b|\w*folds?\b|\w*iter\w*|\w*epochs?\w*|"
    r"\w*rounds?\b|\w*steps?\b|\w*count\w*|\w*size\b|\w*length\b|\w*_len\b|total\w*|width|height|batch\w*|"
    r"\w*elements?\b|\w*values?\b|\w*points?\b|\w*nodes?\b|\w*leaves\b|\w*bins?\b|\w*members?\b|\w*components?\b|"
    r"\w*clusters?\b|\w*targets?\b|\w*outputs?\b|\w*tokens?\b|\w*vocab\w*|\w*seq\w*|\w*series\b|\w*lags?\b|"
    r"\w*knots?\b|\w*draws?\b|\w*chains?\b|\w*particles?\b|\w*subjects?\b|\w*obs\b|\w*time\w*|horizon|dim\b|"
    r"num_\w+)\b"
    r"|\blen\(\s*(?!shape|dims|self\.dims|axes|names|keys|args|kwargs|fields|params|options|words|codes)[\w.]+\s*\)"
    r"|\.(?:num_elements|size|rows|length)\b")
#: a bound over model structure or metadata (excused even when DATA_BOUND would match a word in it)
STRUCT_BOUND = re.compile(r"^\s*(?:\d+|len\(\s*(?:[\w.]*\.)?(?:shape|dims|\w*shape|\w*dims|strides|\w*strides|"
                          r"suboffsets|axes|\w*axes|names|keys|args|kwargs|fields|params|options|\w*names|\w*keys|"
                          r"mro|ancestry|\w*ancestry|types|\w*types)\s*\)|(?:[\w.]*\.)?(?:rank|ndim|\w*rank|\w*ndim|axis|"
                          r"\w*axes)|SIG_WORDS|[A-Z_][A-Z0-9_]*|\w+\s*-\s*\d|len\(\s*[\w.]*\.(?:shape|dims|strides)\s*\)\s*-\s*\d+)"
                          r"\s*$")
#: a bound that is a size of the MODEL rather than of the data (features, classes, components, members, trees, bins,
#: folds, outputs, lags, ...: what a PACK of fitted tables loops over): such a loop counts only with two or more
#: arithmetic lines in its body
LIGHT_BOUND = re.compile(r"^\s*(?:d|p|k|nf|nc|nk|ncol|cols?|columns|"
                         r"n_(?!rows|samples|obs|elements|values|points|tokens|docs|cells|nnz|items|records|draws)\w+|"
                         r"\w*features?|\w*classes|\w*components?|\w*members?|\w*trees?|\w*nodes?|\w*leaves|\w*bins?|"
                         r"\w*folds?|\w*outputs?|\w*targets?|\w*lags?|\w*knots?|\w*chains?|\w*clusters?|\w*series|"
                         r"\w*layers?|\w*heads?|\w*blocks?|\w*groups?|\w*levels?|width|height|dim|"
                         r"len\(\s*[\w.]+\s*\))(?:\s*[-+]\s*\d+)?\s*$")
#: a bound that is unmistakably the data's size (rows, samples, nnz, elements, cells, tokens, documents, a task's
#: chunk `hi`): what makes a copy or a refusal scan a pass over the DATA (`data_copy`, `scan_loops`) rather than over
#: a model-size vector
PASS_BOUND = re.compile(r"\b(?:rows?|n_rows|nrows?|\w*_rows|\w*samples?\w*|nnz|\w*elements?|\w*cells|\w*tokens?|batch\w*|"
                        r"\w*docs?|\w*documents?|hi|n_obs|\w*records?)\b|\.rows\b|\.num_elements\b")
FOR_RE = re.compile(r"^(\s*)for\s+[\w, ]+\s+in\s+(?:range\((.*)\)|(.+?))\s*:\s*$")
WHILE_RE = re.compile(r"^(\s*)while\s+(.+?)\s*:\s*$")
PY_TOK = re.compile(r"\bpy_\w+\(|\bPython\b|\bPythonObject\b|\bPyObject\w*|\bcpy\.|\bcpython\b|\(py=|\bto_python\w*|"
                    r"\b_py_\w+\(|\.__\w+__\b|\bpy\w*_(?:item|attr|call|get|set)\w*\(")
MATH_CALL = re.compile(r"\b(?:sqrt|rsqrt|exp|exp2|expm1|log|log2|log10|log1p|pow|sin|cos|tan|asin|acos|atan|atan2|"
                       r"sinh|cosh|tanh|erf|erfc|erfinv|lgamma|tgamma|gamma|digamma|floor|ceil|trunc|round|fma|"
                       r"isnan|isinf|isfinite|hypot|cbrt|copysign|abs|clamp|sigmoid|softmax|logsumexp)\(")
#: value checks (a refusal of a NaN parameter): arithmetic inside a data loop, but no numerics of their own
CHECK_CALL = re.compile(r"\b(?:isnan|isinf|isfinite)\(")
ARITH_ASSIGN = re.compile(r"^\s*[\w.]+(?:\[[^\]]*\])*\s*(?:\+=|-=|\*=|/=|//=|%=|<<=|>>=|\^=)")
class _Assign:
    """`target = value` of one code line (nested brackets in the target allowed), as a regex match would give it."""

    def __init__(self, lhs, rhs):
        self._g = (lhs, rhs)

    def group(self, k):
        return self._g[k - 1]


class _PlainAssign:
    """A plain assignment (`var x = ...`, `x[i, j[k]] = ...`, `var x: T = ...`): the first top-level `=` that is not
    part of `==`, `<=`, `>=`, `!=` or an augmented operator."""
    HEAD = re.compile(r"^\s*(?:var\s+)?([\w.]+)")

    def match(self, line):
        m = self.HEAD.match(line)
        if not m or line.lstrip().startswith(("if ", "elif ", "while ", "for ", "return ", "def ", "raise ")):
            return None
        depth, i = 0, m.end(1)
        target_end = None
        while i < len(line):
            ch = line[i]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif depth == 0:
                if ch == "[" or ch == ".":
                    pass
                elif ch == "=" and line[i + 1:i + 2] != "=" and line[i - 1:i] not in "<>!=+-*/%&|^":
                    target_end = i
                    break
                elif ch == ":" and target_end is None:
                    pass  # a type annotation follows
                elif not (ch.isspace() or ch.isalnum() or ch in "_:"):
                    return None
            i += 1
        if target_end is None:
            return None
        lhs = line[len(line) - len(line.lstrip()):target_end].strip()
        lhs = lhs[4:].strip() if lhs.startswith("var ") else lhs
        lhs = lhs.split(":")[0].strip() if ":" in lhs and "[" not in lhs.split(":")[0] else lhs
        return _Assign(lhs, line[target_end + 1:].strip())


PLAIN_ASSIGN = _PlainAssign()
VALUE_OPS = re.compile(r"(?<![<>=!])[-+*/%](?![=>])|\b(?:min|max)\(")
COMPARE_KEEP = re.compile(r"^\s*if\s+.*[<>]=?\s*.*:\s*$")

DEVICE_STRONG = re.compile(r"\benqueue_\w+\(|\bDeviceContext\(|\bcreate_buffer\w*\(|"
                           r"\bcompile_function\w*\b|\bblock_dim\b|\bgrid_dim\b|\bthread_idx\b|\bblock_idx\b")
DEVICE_WEAK = re.compile(r"\b\w*(?:upload|download)\w*\(|\b(?:dev_alloc|_?device_allocate|\w+_alloc_op)\w*\(|\.adopt\(|"
                         r"\b\w*_plan_(?:build|new|make)\w*\(|\b(?:build|make|new)_\w*plan\w*\(|\bProgram(?:Builder|Words)?\(|"
                         r"\bstage_\w+\(|"
                         r"\b\w*launch\w*\(|\.dev_\w+\(")
#: resident-state handling (arena, lease, scope words): information, not work by itself (the arena doors are UNPACK
#: of a slot, one typed run, PACK of the unpins; calibration round 1)
RESIDENT = re.compile(r"\b\w*arena\w*\b|\b\w*lease\w*\b|\b(?:open|close|enter|exit)_scope\w*\(|\bscope_\w+\(")
SLOT_RE = re.compile(r"^comptime\s+(\w+)\s*=\s*(SharedSlot|\w*Global\w*|StateRegistry|\w*Registry)\[\s*(\w+)")
SLOT_WEAK_TYPE = re.compile(r"(?:Names?|API|Api|Pins?|Types?|TypeWords|Words|Connections?|Bindings?|Entries|"
                            r"Capabilities|Keys|Route|Sabotage|Verdicts|Codes?|Table|Tier)$")
HOST_PARALLEL = re.compile(r"\b(?:host_parallelize|sync_parallelize|parallelize|vectorize|elementwise)\b\s*[\[(]")
LOCK_RE = re.compile(r"\b(?:BlockingSpinLock|SpinLock|Mutex|\w*Lock)\b(?!\w)")
STRUCT_RE = re.compile(r"^struct\s+(\w+)")
BUFFER_FIELD = re.compile(r"^\s+var\s+\w+\s*:\s*(?:List\[(?:Float|Scalar|SIMD|UInt8|Int8|Int16|Int32|UInt32|Int64|UInt64|"
                          r"BFloat|List\[Float)|UnsafePointer|OwnedPointer|DeviceBuffer|HostBuffer|ArcPointer|\w*Buffer\b|"
                          r"\w*Arena\b|\w*Owner\b|\w*Model\b|\w*State\b)")
NUMERICS = re.compile(r"\b(?:sort|argsort|quick_sort|partial_sort|nth_element|cholesky|solve|gemm|matmul|qr|svd|eig|eigh|"
                      r"lstsq|inverse|det|dot|norm|random_float64|random_ui64|random_si64|randn|randint|rand|sum|mean|"
                      r"variance|argmax|argmin|cumsum|prod|median|quantile|percentile)\(")
#: a device or host program assembled here from typed stage builders (`mc_sums_stages(prog.plan, ...)`,
#: `prog.stage("bin_curve", ...)`, `MetricDoorProg()`): the brief's "program / plan / stage builders"
PROGRAM = re.compile(r"\b\w+_stages?\(|\.stage\(|\bprog\.(?:stage|add_\w*|emit)\(")
#: work sent elsewhere through Python objects: a process-pool wave, a shard map, a family's parallel route that runs
#: the plain public door under a device plan (the inventory's multi-GPU class-C drivers)
DISPATCH = re.compile(r"\b(?:process_pool_map\w*|shard_map|plan_enter_all)\(")
#: process management (worker processes, their sockets and reaping)
PROCESS = re.compile(r"\b(?:waitpid|kill|fork|execv\w*|posix_spawn\w*|socket\w*|_reap\w*|sendall|recv\w*|accept)\(|"
                     r"\btransport_(?:accept|receive|send|connect|listen)\w*\(")
#: a compiled entry called with boxed addresses or ints (`py_call(g_entry, Int(arena.unsafe_ptr()), ...)`): the
#: boxed crossing form of the status tool's BY-NAME, with the entry held in a variable
BOXED_ENTRY = re.compile(r"\bpy_call\(\s*\w*entry\w*\s*,\s*(?:Int\(|classical_address\(|\w+\.unsafe_ptr\(|Python\.tuple\()|"
                         r"\bpy_(?:get|item)\(\s*[\w.]*_native_entries\s*,|_native_entries\[")
OWED_RE = re.compile(r"#\s*py-out-owed:")
#: a public estimator method of a Python object called from here (`est_call(clone, "fit", ...)`,
#: `py_attr(est, "predict")`): composition of public operations through Python objects, a call back into Python
PUBLIC_METHODS = r"(?:fit|predict|predict_proba|predict_log_proba|decision_function|transform|inverse_transform|" \
                 r"fit_transform|fit_predict|partial_fit|score|score_samples|set_params|get_params|split)"
#: a Python estimator class instantiated here (`py_call(cause_class)`): a public object built to run its operation
CONSTRUCT_RE = re.compile(r"\bpy_call\(\s*\w*(?:_class|_cls|cls)\s*\)|\bMemberSet\(")
#: a typed RUN entry called (`ld_dev_gesv_run(...)`, `run_program(...)`): a function calling two or more distinct ones
#: composes RUN steps in the door (`multi_run`)
RUN_CALL = re.compile(r"\b(\w*_run|\w*_run_\w+|run_\w+)\(")
COMPOSE_RE = re.compile(r"\b(?:\w*member_call|\w*estimator_call|est_call|\w*_member_scores|py_attr|getattr|py_getattr|"
                        r"call_method|\w*_method_call)\(\s*[^,()]+(?:\([^()]*\))?\s*,\s*\"" + PUBLIC_METHODS + r"\"")
ARG_READ = re.compile(r"\bpy_(?:item|attr|get|getattr|getitem|contains)\(|\bargs\[|\bkwargs\b|\(py=|\bInt\(py|"
                      r"\bFloat64\(py|\bString\(py")
TYPE_CHECK = re.compile(r"\bpy_type\(|\bisinstance\b|\bPyType\w*|\bPy\w+_Check\w*\(|\badmit\w*\(|\b\w+_admit\w*\(|"
                        r"\bexact_type\w*\(|\btype_of\w*\(")
REFUSAL = re.compile(r"^\s*raise\b")
WRAPPING = re.compile(r"\bPython\.(?:list|tuple|dict|none)\(|\bPythonObject\(|\bwrap\w*\(|\b\w*_pack\w*\(|"
                      r"\bpack_\w+\(|\bArray\w*\(|\bpy_setitem\(|\bpy_setattr\(")
DEF_RE = re.compile(r"^(\s*)def\s+(\w+)")
IMPORT_LINE = re.compile(r"^\s*from\s+([\w.]+)\s+import\s+(.+)$")
IMPORT_MOD = re.compile(r"^\s*import\s+([\w.]+)")
DRIVER_TAG = re.compile(r"#\s*driver-loop\b")


def _imports(lines):
    """[(module, [names])] of a file's `from X import (a, b)` forms, multi-line parentheses joined."""
    out, i = [], 0
    while i < len(lines):
        m = IMPORT_LINE.match(lines[i])
        if m:
            mod, rest = m.group(1), m.group(2)
            if rest.strip().startswith("(") and ")" not in rest:
                j = i + 1
                while j < len(lines) and ")" not in lines[j]:
                    rest += " " + lines[j]
                    j += 1
                if j < len(lines):
                    rest += " " + lines[j]
                i = j
            names = [w.split(" as ")[-1].strip() for w in rest.replace("(", " ").replace(")", " ").split(",")]
            out.append((mod, [n for n in names if re.match(r"^\w+$", n)]))
        else:
            m2 = IMPORT_MOD.match(lines[i])
            if m2:
                out.append((m2.group(1), []))
        i += 1
    return out


def _block_end(lines, i, indent):
    j = i + 1
    while j < len(lines):
        s = lines[j]
        if s.strip() and len(s) - len(s.lstrip()) <= indent:
            break
        j += 1
    return j


# ------------------------------------------------------------------ reviewed sites

#: The reviewed-sites table (lane FS2, wave 6): flagged sites a reader judged ADAPTER by the standard, one row per
#: (path, function, signal) with the function's text hash at the commit it was read. Columns: path, function, signal,
#: bullet (the standard's adapter bullet), commit, hash, note. See `reviewed_hits` and `site_function`.
REVIEWED_TSV = os.path.join("tools", "ops", "python_adapter_reviewed_sites.tsv")
#: the signals of THE RULE whose sites are read in a function (`byname` and `state_strong` are not: a by-name crossing
#: or a module slot is never excused by a review)
REVIEW_SIGNALS = ("data_loops", "compute_loops", "device_strong", "device_weak", "host_parallel", "program",
                  "dispatch", "process", "numerics", "compose", "multi_run", "boxed_entry")
WORK_RULE_SIGNALS = REVIEW_SIGNALS + ("byname", "state_strong")
_REVIEWED = {}


def reviewed_table(repo):
    """{path: {(function, signal): {hash: (bullet, commit)}}} read from REVIEWED_TSV under `repo` ({} when absent).
    Read once per process (each worker of the file pass reads the small table once)."""
    if repo in _REVIEWED:
        return _REVIEWED[repo]
    table = {}
    p = os.path.join(repo, REVIEWED_TSV)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip() or line.startswith("#"):
                    continue
                cells = line.rstrip("\n").split("\t")
                if cells[0] == "path" or len(cells) < 6:
                    continue
                path, function, signal, bullet, commit, digest = cells[:6]
                table.setdefault(path, {}).setdefault((function, signal), {})[digest] = (bullet, commit)
    _REVIEWED[repo] = table
    return table


def site_function(funcs, rawl, i):
    """(function name, text hash) of the innermost function holding line index `i`: sha256 of the function's raw
    lines (comments and strings included) with its trailing blank and comment-only lines dropped, so the hash moves
    when anything in the function changes and only then; `<module>` and the line's own hash outside any function."""
    best = None
    for s, e, name in funcs:
        if s <= i < e and (best is None or s > best[0]):
            best = (s, e, name)
    if best is None:
        return "<module>", hashlib.sha256(rawl[i].strip().encode("utf-8")).hexdigest()[:16]
    s, e, name = best
    while e > s + 1 and (not rawl[e - 1].strip() or rawl[e - 1].lstrip().startswith("#")):
        e -= 1
    return name, hashlib.sha256("\n".join(rawl[s:e]).encode("utf-8")).hexdigest()[:16]


def reviewed_hits(path, repo, rawl, funcs, where, where_n):
    """{signal: [count, [lines]]} of this file's hits that the reviewed-sites table lists for their function with
    the function's current text hash (a function changed since its review matches no row: its sites count again)."""
    table = reviewed_table(repo).get(path)
    out = {}
    if not table:
        return out
    for key in REVIEW_SIGNALS:
        for line, n in zip(where.get(key, ()), where_n.get(key, ())):
            name, digest = site_function(funcs, rawl, line - 1)
            if digest in table.get((name, key), {}):
                got = out.setdefault(key, [0, []])
                got[0] += n
                got[1].append(line)
    return out


def reviewed_class(cls, sig, reviewed):
    """THE RULE's class, unchanged, except that a WORK file whose every hit of every WORK-rule signal is a reviewed
    site is REVIEWED-ADAPTER. One unreviewed hit of any such signal (below its threshold or not) keeps it WORK."""
    if cls != "WORK":
        return cls
    for key in WORK_RULE_SIGNALS:
        if sig[key][0] - reviewed.get(key, [0])[0] > 0:
            return cls
    return "REVIEWED-ADAPTER"


def _bound_kind(expr):
    expr = expr.strip()
    args = [a.strip() for a in _split_args(expr)]
    upper = args[1] if len(args) >= 2 else (args[0] if args else "")
    if not upper or STRUCT_BOUND.match(upper):
        return "struct"
    if DATA_BOUND.search(upper):
        return "light" if LIGHT_BOUND.match(upper) else "data"
    return "other"


def _split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


#: an augmented assignment to a counter, cursor or address (`offset += strides[axis]`, `count -= 1`): addressing, not
#: arithmetic on values
COUNTER = re.compile(r"^\s*(?:offset|off|index|idx|pos|position|cursor|count|n|i|j|k|l|m|r|c|s|e|start|end|stop|row|col|"
                     r"at|p|q|t|written|filled|used|size|length|width|step|base|axis|depth|level|\w*_?offsets?|"
                     r"\w*_index|\w*_idx|\w*_pos|\w*_count|\w*_at|\w*_start|\w*_end|\w*_cursor|\w*_size|\w*stride\w*|"
                     r"address\w*|\w*_address|addr\w*|ptr\w*|\w*_ptr)\s*(?:\+=|-=|\*=|//=|<<=|>>=)")


BOOKKEEPING = re.compile(r"^(?:\w*_)?(?:sizes?|counts?|offsets?|offs|strides?|shapes?|dims|starts?|ends?|lengths?|widths?|"
                         r"totals?|positions?|indices|index|cursor|at|pos)(?:\[|$)")


def _line_arith(line):
    """Does this code line do arithmetic on values (outside any [...])? Text building (`text += ", "`, a string
    literal or `String(` on the line) is not."""
    if '"' in line or "String(" in line or "repr(" in line or "address" in line or "_addr" in line:
        return False  # text building, or an address computed for a view
    if ARITH_ASSIGN.match(line):
        # a counter, cursor or address, or any `x += 1` (a count), is not arithmetic on values
        return not (COUNTER.match(line) or re.match(r"^\s*[\w.]+\s*[-+]=\s*1\s*$", line)
                    or BOOKKEEPING.match(line.strip().split()[0]))
    m = PLAIN_ASSIGN.match(line)
    if m and BOOKKEEPING.match(m.group(1)):
        return False  # sizes, counts, offsets, strides, shapes: layout bookkeeping
    if m:
        rhs = strip_brackets(m.group(2))
        rhs = re.sub(r"\b(?:Int|UInt|Float32|Float64|Scalar|SIMD|Bool|UInt8|Int64|UInt64|Int32)\(", "(", rhs)
        if MATH_CALL.search(rhs) or VALUE_OPS.search(rhs):
            # a pure index computation (`var j = i * d + k`) on loop counters is addressing; the value is read from
            # or written to a buffer when either side carries [...]
            if "[" in m.group(1) or "[" in m.group(2) or MATH_CALL.search(rhs):
                return True
    return bool(re.match(r"^\s*(?:el)?if\s+[^:]*\w\[[^\]]+\]\s*(?:==|!=)\s*[\w.]+\[", line))


STRUCT_FIELDS_RE = re.compile(r"^struct\s+(\w+)[^\n]*\n((?:(?:[ \t]+[^\n]*|[ \t]*)\n)*)", re.M)
#: a slot type that is a registry of fitted results whatever its fields (`ForestExportRegistry[FitResult]`)
STATE_TYPE = re.compile(r"(?:Exports?|ExportRegistry|Resident|Arena|Store|Stores)$")


def struct_table(raw):
    """{struct name: whether it holds typed buffers or owners} of the structs a file defines (a `var` field of a
    typed buffer, pointer, device buffer or owner type, BUFFER_FIELD)."""
    out = {}
    for m in STRUCT_FIELDS_RE.finditer(raw):
        out[m.group(1)] = any(BUFFER_FIELD.match(l) for l in m.group(2).split("\n"))
    return out


def slot_strength(slots, structs):
    """(strong lines, weak lines) of a file's module-level slots: strong when the held type keeps typed buffers or
    owners (its struct's fields, looked up over the whole tree) or is a registry / resident / arena / store; weak
    when it keeps only Python objects, names, API tables, connections or words (hoisted admission: glue)."""
    strong, weak = [], []
    for line, kind in slots:
        if SLOT_WEAK_TYPE.search(kind):
            weak.append(line)
        elif STATE_TYPE.search(kind) or structs.get(kind):
            strong.append(line)
        else:
            weak.append(line)
    return strong, weak


def scan_file(args):
    path, repo = args
    raw = ST.read(os.path.join(repo, path))
    names_py = bool(ST.PY_RE.search(raw))
    code = sum(1 for line in raw.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    structs = struct_table(raw)
    structs["\0imports"] = tuple(m for m, _ in _imports(raw.split("\n")))  # every file's imports (importer counts)
    if not names_py:
        return path, False, code, None, structs
    clean = blank_strings(raw)
    lines = clean.split("\n")
    rawl = raw.split("\n")
    sig = collections.OrderedDict((k, [0, 0]) for k in (
        "data_loops", "data_loops_tagged", "compute_loops", "copy_loops", "data_copy", "pyval_loops", "device_strong", "device_weak", "resident",
        "state_strong", "state_weak", "locks", "owner_structs", "host_parallel", "program", "dispatch", "process",
        "scan_loops", "numerics", "compose",
        "multi_run",
        "byname", "boxed_entry", "owed",
        "arg_reads", "type_checks", "refusals", "wrapping", "typed_calls"))

    where = collections.defaultdict(list)  # signal -> its lines (for --explain)
    where_n = collections.defaultdict(list)  # signal -> the count each of those lines added (reviewed sites)

    def hit(key, line_no, n=1):
        s = sig[key]
        if s[0] == 0:
            s[1] = line_no
        s[0] += n
        where[key].append(line_no)
        where_n[key].append(n)

    # functions: (start, end, name) for attribution
    funcs = []
    for i, line in enumerate(lines):
        m = DEF_RE.match(line)
        if m:
            funcs.append((i, _block_end(lines, i, len(m.group(1))), m.group(2)))
    points = collections.Counter()

    def owner_of(i):
        best = None
        for s, e, name in funcs:
            if s <= i < e and (best is None or s > best[0]):
                best = (s, name)
        return "%s:%d" % (best[1], best[0] + 1) if best else "<module>"

    imports = _imports(lines)
    # the public operations of OTHER doors this file imports (`survival_cox_fit` from bindings.survival_cox_door);
    # one called, or a Python estimator class instantiated, inside a loop composes public operations per item
    door_ops = {nm for mod, names in imports if mod.split(".")[-1].endswith("_door") for nm in names
                if re.search(r"_(?:fit|predict|predict_proba|transform|fit_transform|score|decision_function)$", nm)}
    typed_names = set()
    for mod, names in imports:
        top = mod.split(".")[0]
        if top in ("std", "bindings", "providers", "python", "builtin", "memory", "collections", "sys", "os",
                   "math", "gpu", "algorithm", "utils", "bit", "testing", "time", "random", "checks"):
            continue
        for nm in names:
            if not re.match(r"^[A-Z][A-Z0-9_]*$", nm):  # constants are ABI words, not calls
                typed_names.add(nm)
    # typed functions computing per element when called inside a data loop (`normal_p(s, ...)` per (row, gene)):
    # not types, pointers, addresses or words
    compute_fns = {nm for nm in typed_names if nm[:1].islower() and not re.search(
        r"(?:ptr|_addr|address|_words?|_word|_key|_keys|_code|_kind|_view|_check\w*|_refus\w*|_error|_text|_name)$",
        nm) and not re.search(r"copy|store|load|read|write|cast|widen|raw|put|get|take|fill|pack|scatter|gather|"
                              r"append|resize|convert|_at$|^at_|byte|bits", nm)}
    # loops
    covered = set()
    composed = set()
    for i, line in enumerate(lines):
        if i in covered:
            continue
        m = FOR_RE.match(line)
        kind = None
        if m:
            indent = len(m.group(1))
            kind = _bound_kind(m.group(2)) if m.group(2) is not None else (
                "data" if DATA_BOUND.search(m.group(3) or "") else "struct")
            bound = m.group(2) if m.group(2) is not None else (m.group(3) or "")
        else:
            w = WHILE_RE.match(line)
            if w:
                indent = len(w.group(1))
                cond = w.group(2)
                bound = cond
                kind = "data" if re.search(r"[<>]", cond) and DATA_BOUND.search(cond) else "struct"
        if kind is None or kind == "struct":
            continue
        end = _block_end(lines, i, indent)
        for k in range(i + 1, end):
            if k not in composed and (CONSTRUCT_RE.search(lines[k]) or (door_ops and any(
                    nm in door_ops for nm in re.findall(r"\b(\w+)\(", lines[k])))):
                composed.add(k)
                hit("compose", k + 1, 2)
                points[owner_of(k)] += 2
        body = [l for l in lines[i + 1:end] if l.strip()]
        py = sum(1 for l in body if PY_TOK.search(l))
        # a compare whose branch only raises is a check (a refusal), not arithmetic on values; a compare of buffer
        # values whose branch assigns a value (not layout bookkeeping) is a compare-and-keep
        arith = 0
        typed_compute = 0
        for k, l in enumerate(body):
            nxt = body[k + 1] if k + 1 < len(body) else ""
            if l.lstrip().startswith(("if ", "elif ")) and nxt.lstrip().startswith("raise"):
                continue
            if _line_arith(l):
                arith += 1
            elif kind == "data" and compute_fns and any(nm in compute_fns for nm in re.findall(r"\b(\w+)\(", l)):
                arith += 1  # a typed compute function called per element
                typed_compute += 1
            elif COMPARE_KEEP.match(l) and "[" in l:
                a = PLAIN_ASSIGN.match(nxt)
                if a and not BOOKKEEPING.match(a.group(1)):
                    arith += 1
        assigns = sum(1 for l in body if PLAIN_ASSIGN.match(l) and "[" in l)
        tagged = bool(DRIVER_TAG.search(rawl[i]))
        if kind in ("other", "light") and arith < 2:
            continue
        checks = sum(1 for k, l in enumerate(body) if l.lstrip().startswith(("if ", "elif ")) and "[" in l
                     and k + 1 < len(body) and body[k + 1].lstrip().startswith("raise"))
        if checks and not arith and kind == "data" and py <= checks and PASS_BOUND.search(bound):
            hit("scan_loops", i + 1)  # a refusal scan over the data: a data pass, no result
            points[owner_of(i)] += 1
            continue
        if arith and arith >= py:
            hit("data_loops", i + 1)
            if typed_compute and PASS_BOUND.search(bound):
                hit("compute_loops", i + 1)  # a typed numeric callee per row / element: computation here
            if tagged:
                hit("data_loops_tagged", i + 1)
            points[owner_of(i)] += 3
            covered.update(range(i + 1, end))  # nested loops count once
        elif py and py > arith:
            hit("pyval_loops", i + 1)
        elif assigns:
            hit("copy_loops", i + 1)
            if kind == "data" and PASS_BOUND.search(bound):
                hit("data_copy", i + 1)  # a typed copy / gather / conversion over the data

    # module level: slots, structs; line signals
    struct_name, struct_buf = None, 0
    slots = []
    called_typed = set()
    in_import = False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        if in_import:
            in_import = ")" not in line
            continue
        if IMPORT_LINE.match(line) or IMPORT_MOD.match(line):
            in_import = "(" in line and ")" not in line  # a parenthesized import's continuation lines follow
            continue
        m = SLOT_RE.match(line)
        if m:
            slots.append((i + 1, m.group(3)))  # strong or weak: decided over the whole tree's structs (main)
        sm = STRUCT_RE.match(line)
        if sm or (struct_name and line.strip() and not line.startswith((" ", "\t"))):
            if struct_name and struct_buf:
                hit("owner_structs", struct_line)
            struct_name, struct_buf = (sm.group(1), 0) if sm else (None, 0)
            struct_line = i + 1
        elif struct_name and BUFFER_FIELD.match(line):
            struct_buf += 1
        if HOST_PARALLEL.search(line) and not line.lstrip().startswith("def "):
            hit("host_parallel", i + 1)
            points[owner_of(i)] += 2
        if LOCK_RE.search(line):
            hit("locks", i + 1)
        if line.lstrip().startswith(("def ", "struct ", "trait ")):
            continue  # a definition's name is no call
        n = len(DEVICE_STRONG.findall(line))
        if n:
            hit("device_strong", i + 1, n)
            points[owner_of(i)] += 2 * n
        n = len(DEVICE_WEAK.findall(line))
        if n:
            hit("device_weak", i + 1, n)
            points[owner_of(i)] += n
        if RESIDENT.search(line):
            hit("resident", i + 1)
        n = len(MATH_CALL.findall(line)) - len(CHECK_CALL.findall(line)) + len(NUMERICS.findall(line))
        if n and not line.lstrip().startswith("def "):
            hit("numerics", i + 1, n)
            points[owner_of(i)] += n
        if DISPATCH.search(line):
            hit("dispatch", i + 1)
            points[owner_of(i)] += 3
        if PROCESS.search(line):
            hit("process", i + 1)
            points[owner_of(i)] += 1
        n = len(PROGRAM.findall(line))
        if n:
            hit("program", i + 1, n)
            points[owner_of(i)] += n
        if BOXED_ENTRY.search(line):
            hit("boxed_entry", i + 1)
            points[owner_of(i)] += 3
        if ARG_READ.search(line):
            hit("arg_reads", i + 1)
        if TYPE_CHECK.search(line):
            hit("type_checks", i + 1)
        if REFUSAL.match(line):
            hit("refusals", i + 1)
        if WRAPPING.search(line):
            hit("wrapping", i + 1)
        for nm in re.findall(r"\b(\w+)\(", line):
            if nm in typed_names and nm not in called_typed:
                called_typed.add(nm)
                hit("typed_calls", i + 1)
    if struct_name and struct_buf:
        hit("owner_structs", struct_line)
    for start, end, name in funcs:
        runs = set()
        for i in range(start + 1, end):
            for nm in RUN_CALL.findall(lines[i]):
                # typed checks, counts and sizes named after their run module (`xseq_run_rnn_dims_check`) are no
                # RUN step
                if not lines[i].lstrip().startswith("def ") and not re.search(
                        r"check|count|dims|size|shape|words?$|_key|_live|handle", nm):
                    runs.add(nm)
        if len(runs) >= 2:
            hit("multi_run", start + 1)
            points["%s:%d" % (name, start + 1)] += len(runs)
    for i, line in enumerate(rawl):
        if OWED_RE.search(line):
            hit("owed", i + 1)
        code_part = line[:len(lines[i].rstrip())]  # the comment tail dropped (blanked in the clean text)
        if COMPOSE_RE.search(code_part) and lines[i].strip() and not lines[i].lstrip().startswith(("raise", "\"\"\"")):
            hit("compose", i + 1)
            points[owner_of(i)] += 2
    top = points.most_common(1)[0] if points else ("-", 0)
    deps = []
    for mod, _ in imports:
        deps.append(mod)
    reviewed = reviewed_hits(path, repo, rawl, funcs, where, where_n)
    return path, True, code, (sig, "%s(%d)" % top if top[1] else "-", deps, dict(where), slots, reviewed), structs


def data_pass(sig):
    """The typed data passes of a file that compute nothing (a gather, copy or dtype conversion over the data, a
    refusal scan, a host_parallelize split): not adapter work, not computation either; THIN with a flag."""
    return sig["data_copy"][0] + sig["scan_loops"][0] + sig["host_parallel"][0]


def classify(sig):
    g = {k: v[0] for k, v in sig.items()}
    work = (g["data_loops"] >= 2 or g["compute_loops"] >= 1 or g["device_strong"] >= 1 or g["byname"] >= 1 or g["boxed_entry"] >= 1
            or g["state_strong"] >= 1 or g["numerics"] >= 8 or g["compose"] >= 2
            or (g["multi_run"] >= 1 and g["device_weak"] >= 2) or g["device_weak"] >= 4
            or (g["host_parallel"] >= 1 and g["data_loops"] >= 1) or g["program"] >= 3 or g["dispatch"] >= 1
            or g["process"] >= 3)
    if work:
        return "WORK"
    if (g["data_loops"] == 0 and g["device_weak"] == 0 and g["numerics"] == 0 and g["program"] == 0
            and data_pass(sig) == 0 and g["process"] == 0
            and g["owed"] == 0 and g["compose"] == 0 and g["multi_run"] == 0):
        return "ADAPTER"
    if (g["data_loops"] <= 1 and g["numerics"] <= 7 and g["device_weak"] <= 3 and g["owed"] == 0
            and g["compose"] <= 1):
        return "THIN"
    return "UNSURE"


# ------------------------------------------------------------------ public names and the import closure


def resolve_module(repo, importer, mod, exists):
    """The .mojo file a `from <mod> import` resolves to (roots `.`, `bindings`, the importer's directory: the
    resolution of tools/bincache.py), or None."""
    rel = mod.replace(".", "/")
    for root in ("", "bindings/", os.path.dirname(importer) + "/" if os.path.dirname(importer) else ""):
        for cand in (root + rel + ".mojo", root + rel + "/__init__.mojo"):
            if cand in exists:
                return cand
    return None


#: an operation name dispatched by more door files than this is generic (see name_links)
GENERIC_DOORS = 6


def name_links(repo, rows_scanned, inventory):
    """{file: {(public name, family)}} of the door files each public name of tools/oracle/endpoint_map.tsv reaches
    (the status tool's own trace: candidate operation names, registered entries, the module's connected entries;
    and for a member class, the boundary doors that name its member family), plus the files the inventory cites."""
    out = collections.defaultdict(set)
    rows = [l.rstrip("\n").split("\t") for l in ST.read(os.path.join(repo, "tools/oracle/endpoint_map.tsv"))
            .splitlines() if l and not l.startswith("#")]
    if rows and rows[0][0] == "name":
        rows = rows[1:]
    fams = ST.member_families(repo)
    functions, infos, method_ops = {}, {}, {}
    classes, by_name = ST.python_classes(repo, functions, infos, method_ops)
    # an operation name dispatched by many door files (`transform`, `fit`, `predict`: the generic method words of
    # `operation == "..."` chains) links a name to every such door; only names specific to a few doors trace here
    doors = {op: files for op, files in ST.door_operations(rows_scanned).items() if len(files) <= GENERIC_DOORS}
    by_entry = ST.entry_doors(rows_scanned)
    cache = {}
    fam_files = collections.defaultdict(set)
    for path, *_ in rows_scanned:
        if path.startswith(("bindings/", "providers/")):
            text = ST.read(os.path.join(repo, path))
            for f in set(re.findall(r"MEMBER_FAMILY_(\w+)", text)):
                fam_files[f].add(path)
    for r in rows:
        if len(r) < 5:
            continue
        name, kind, family, at = r[0], r[2], r[3], r[4]
        path = at.partition(":")[0]
        short = name.split(".")[-1]
        traced = {}
        if kind == "function":
            cand = set(functions.get((path, short), set()))
            info = infos.get((path, short))
            rel = set()
            if info is not None:
                rel |= info[4]
                for g in info[2]:
                    cand |= functions.get((path, g), set())
                    rel |= infos.get((path, g), (None, None, None, None, set()))[4]
                cand |= {c for c in info[0] if c in by_entry}
            traced = ST._trace(repo, path, cand, doors, by_entry, cache, (path, short) in functions)
            if not traced:
                for m in sorted(rel):
                    for entry in ST.module_entries(repo, m, by_entry, cache):
                        traced.update(by_entry[entry])
        elif kind == "class":
            cands = [k for k in classes if k[0] == path and k[1] == short] or by_name.get(short, [])
            if cands:
                methods, mark, _ = ST.class_view(cands[0], classes, by_name)
                cand, _ = ST.class_info(cands[0], classes, by_name, infos)
                traced = ST._trace(repo, cands[0][0], cand, doors, by_entry, cache, True)
                for m in methods:
                    owner = ST._method_owner(cands[0], m, classes, by_name)
                    if owner is not None:
                        traced.update(ST._trace(repo, owner[0], ST.METHOD_CANDS.get(owner, set()), doors, by_entry,
                                                cache, False))
                if mark and len(mark) == 2 and isinstance(mark[0], int):
                    fam = fams.get(mark[0])
                    for f in fam_files.get(fam, ()):
                        traced[f] = ()
        for f in traced:
            out[f].add((name, family))
    for name, family, cited in inventory:
        for f in cited:
            out[f].add((name, family))
    return out


def read_inventory(path):
    out = []
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            r = line.rstrip("\n").split("\t")
            row = dict(zip(head, r))
            # an inventory written before lane SPLIT (2026-12-05) cites providers/python/<x>.mojo: that file is
            # bindings/<x>.mojo now (the fold keeps the name)
            cited = set(re.sub(r"^providers/python/", "bindings/", c) for c in re.findall(
                r"((?:bindings|providers/python|tests|bench|experiments)/[\w/]+\.mojo)",
                row.get("door file:line", "") + " " + row.get("member or entry file:line", "")
                + " " + row.get("gap", "")))
            out.append((row.get("name", ""), row.get("family", ""), cited))
    return out


def inventory_lanes(path):
    """{file: {lane}} from the inventory's `lane` column, for the files its door column cites."""
    out = collections.defaultdict(set)
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            row = dict(zip(head, line.rstrip("\n").split("\t")))
            lane = row.get("lane", "-").strip()
            if lane in ("", "-"):
                continue
            for f in re.findall(r"((?:bindings|providers/python)/[\w/]+\.mojo)", row.get("door file:line", "")):
                out[re.sub(r"^providers/python/", "bindings/", f)].add(lane.split()[0])
    return out


def brief_lanes(directory, files):
    """{file: {brief or RESULT file}} of the wave-5 and wave-6 lane briefs and RESULTs that name the file's path."""
    out = collections.defaultdict(set)
    if not directory or not os.path.isdir(directory):
        return out
    texts = {}
    for f in sorted(os.listdir(directory)):
        if re.match(r"^(pyout-w[56]|w[56]-audit)-.*\.md$", f) and "sweep-files" not in f:
            texts[f] = ST.read(os.path.join(directory, f))
    for path in files:
        for f, t in texts.items():
            if path in t:
                out[path].add(re.sub(r"(-RESULT)?\.md$", "", f))
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument("--tsv", help="write the per-file table here")
    ap.add_argument("--inventory", help="pyout-w5-inventory.tsv (names, families, cited doors, lanes)")
    ap.add_argument("--lanes", help="the briefs directory: lane briefs and RESULTs that name a file")
    ap.add_argument("--summary", action="store_true", help="print the per-directory and per-family class tables")
    ap.add_argument("--explain", nargs="+", help="print each signal's lines (with the source line) of these files")
    ap.add_argument("--review-stub", nargs="+", metavar="FILE",
                    help="print reviewed-sites table rows (path, function, signal, bullet '-', HEAD, hash, lines) for "
                         "every WORK-rule hit of these files, for a reader to judge and copy into " + REVIEWED_TSV)
    args = ap.parse_args(argv)
    repo = os.path.abspath(args.repo)
    files = ST.mojo_files(repo)
    workers = max(1, os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        mine = list(pool.map(scan_file, [(f, repo) for f in files], chunksize=max(1, len(files) // (workers * 8))))
    structs = {}
    all_imports = {r[0]: r[4].pop("\0imports", ()) for r in mine}
    for r in mine:
        for name, has in r[4].items():
            structs[name] = structs.get(name, False) or has
    for r in mine:  # the module slots, strong or weak by the held type's fields anywhere in the tree
        if r[1]:
            sig, where, slots = r[3][0], r[3][3], r[3][4]
            strong, weak = slot_strength(slots, structs)
            sig["state_strong"] = [len(strong), strong[0] if strong else 0]
            sig["state_weak"] = [len(weak), weak[0] if weak else 0]
            where["state_strong"], where["state_weak"] = strong, weak
    if args.review_stub:
        by_path = {r[0]: r for r in mine}
        head = _head(repo)[:10]
        print("\t".join(("path", "function", "signal", "bullet", "commit", "hash", "note")))
        for path in args.review_stub:
            _, py, _, extra, _ = by_path.get(path, (path, False, 0, None, {}))
            if not py:
                continue
            where = extra[3]
            raw = ST.read(os.path.join(repo, path))
            rawl = raw.split("\n")
            lines = blank_strings(raw).split("\n")
            funcs = []
            for i, line in enumerate(lines):
                m = DEF_RE.match(line)
                if m:
                    funcs.append((i, _block_end(lines, i, len(m.group(1))), m.group(2)))
            rows = collections.OrderedDict()
            for key in REVIEW_SIGNALS:
                for ln in where.get(key, ()):
                    name, digest = site_function(funcs, rawl, ln - 1)
                    rows.setdefault((name, key, digest), []).append(str(ln))
            for (name, key, digest), lns in rows.items():
                print("\t".join((path, name, key, "-", head, digest, "lines " + ",".join(lns))))
        return 0
    if args.explain:
        by_path = {r[0]: r for r in mine}
        for path in args.explain:
            _, py, code, extra, _ = by_path.get(path, (path, False, 0, None, {}))
            if not py:
                print("%s: names no Python (or no such file)" % path)
                continue
            sig, top, _, where, _, reviewed = extra
            src = ST.read(os.path.join(repo, path)).split("\n")
            print("== %s  %d code lines  class %s  top %s" % (path, code, reviewed_class(classify(sig), sig, reviewed),
                                                             top))
            for key, lines in where.items():
                if not lines:
                    continue
                if key in ("arg_reads", "type_checks", "refusals", "wrapping", "typed_calls"):
                    print("  %s %d (first %s)" % (key, len(lines), lines[0]))
                    continue
                done = set(reviewed.get(key, [0, []])[1])
                for ln in lines[:12]:
                    print("  %-14s %5d%s %s" % (key, ln, " R" if ln in done else "  ", src[ln - 1].strip()[:150]))
                if len(lines) > 12:
                    print("  %-14s ... %d more (%d reviewed)" % (key, len(lines) - 12,
                                                                 sum(1 for ln in lines[12:] if ln in done)))
        return 0
    status_rows = ST.resolve_attr_calls(ST.scan(repo, files))
    byname = {path: sites for path, _, _, _, _, _, sites, _ in status_rows}
    py_files = [r for r in mine if r[1]]
    status_py = sum(1 for r in status_rows if r[1])
    assert status_py == len(py_files), "the Python test disagrees with the status tool's"

    inv = read_inventory(args.inventory)
    links = name_links(repo, status_rows, inv)
    exists = set(files)
    # import closure: a door's Python-naming imports are REACHED by its names
    deps = {}
    for path, _, _, extra, _ in py_files:
        deps[path] = [d for d in (resolve_module(repo, path, m, exists) for m in extra[2]) if d]
    pyset = {r[0] for r in py_files}
    reached = collections.defaultdict(set)
    frontier = [f for f in links if f in pyset]
    for f in frontier:
        reached[f] |= links[f]
    seen_from = {f: set(links[f]) for f in frontier}
    while frontier:
        nxt = []
        for f in frontier:
            for g in deps.get(f, ()):
                if g not in pyset:
                    continue
                before = len(reached[g])
                reached[g] |= seen_from[f]
                if len(reached[g]) != before:
                    seen_from[g] = reached[g]
                    nxt.append(g)
        frontier = nxt
    inv_lane = inventory_lanes(args.inventory)
    importers = collections.Counter()
    for f, mods in all_imports.items():
        for g in {resolve_module(repo, f, m, exists) for m in mods}:
            if g and g != f:
                importers[g] += 1

    # a binding image's root file (`bindings/_mojolearn_*.mojo`) compiles the doors it imports: it serves their names
    roots = {}
    for path in pyset:
        if os.path.basename(path).startswith("_mojolearn") and path not in links and path not in reached:
            got = set()
            for g in deps.get(path, ()):
                got |= links.get(g, set()) | reached.get(g, set())
            if got:
                roots[path] = got

    table = []
    for path, _, code, (sig, top, _, _, _, reviewed), _ in py_files:
        sites = byname.get(path, ())
        if sites:
            sig["byname"] = [len(sites), sites[0]]
        cls = reviewed_class(classify(sig), sig, reviewed)
        if path in links:
            link, names = "DOOR", links[path]
        elif path in reached:
            link, names = "REACHED", reached[path]
        elif path in roots:
            link, names = "ROOT", roots[path]
        else:
            link, names = "NONE", set()
        families = sorted({f for _, f in names if f})
        if len(families) > (3 if link == "DOOR" else 2):
            families = ["shared (%d families)" % len(families)]
        top_dir = "providers/python" if path.startswith("providers/python/") else path.split("/", 1)[0]
        table.append([path, top_dir, code, cls, link, families, sorted(n for n, _ in names), sig, top,
                      importers.get(path, 0)])
    lanes = brief_lanes(args.lanes, [r[0] for r in table if r[3] == "WORK"])
    table.sort(key=lambda r: (-r[2], r[0]))
    cols = ["path", "dir", "code_lines", "class", "name_link", "families", "names"] + list(table[0][7].keys()) + [
        "top_function", "importers", "inventory_lane", "lane_docs"]
    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as fh:
            fh.write("# python_adapter_file_sweep at %s; %d Mojo files, %d name Python\n"
                     % (_head(repo), len(files), len(py_files)))
            fh.write("\t".join(cols) + "\n")
            for path, d, code, cls, link, fams, names, sig, top, nimp in table:
                cells = [path, d, str(code), cls, link, ";".join(fams) or "-",
                         ";".join(names[:6]) + (";+%d" % (len(names) - 6) if len(names) > 6 else "") or "-"]
                cells += ["%d@%d" % (v[0], v[1]) if v[0] else "0" for v in sig.values()]
                cells += [top, str(nimp), ",".join(sorted(inv_lane.get(path, ()))) or "-",
                          ",".join(sorted(lanes.get(path, ()))) or "-"]
                fh.write("\t".join(cells) + "\n")
    print("# python_adapter_file_sweep: %d Mojo files, %d name Python (status tool: %d), %d code lines in them"
          % (len(files), len(py_files), status_py, sum(r[2] for r in table)))
    classes = ["ADAPTER", "THIN", "WORK", "REVIEWED-ADAPTER", "UNSURE"]
    if args.summary:
        for label, key in (("directory", lambda r: [r[1]]), ("family", lambda r: r[5] or ["(no public name)"])):
            agg = collections.defaultdict(lambda: collections.Counter())
            for r in table:
                for k in key(r):
                    agg[k][r[3]] += 1
                    agg[k][r[3] + "_lines"] += r[2]
            print("\n## per %s (files / code lines)\n%s\t%s" % (label, label, "\t".join(classes)))
            for k in sorted(agg, key=lambda k: -agg[k]["WORK_lines"]):
                print("%s\t%s" % (k, "\t".join("%d/%d" % (agg[k][c], agg[k][c + "_lines"]) for c in classes)))
        tot = collections.Counter()
        for r in table:
            tot[r[3]] += 1
            tot[r[3] + "_lines"] += r[2]
            if r[3] == "WORK":
                tot["WORK_" + r[4]] += 1
                tot["WORK_" + r[4] + "_lines"] += r[2]
        print("\n## total\n" + "\t".join("%s %d/%d" % (c, tot[c], tot[c + "_lines"]) for c in classes))
        print("WORK by name link: " + "\t".join("%s %d/%d" % (l, tot["WORK_" + l], tot["WORK_" + l + "_lines"])
                                                 for l in ("DOOR", "REACHED", "ROOT", "NONE")))
    return 0


def _head(repo):
    """The commit the table was taken at (git, read-only)."""
    try:
        out = subprocess.run(["git", "-C", repo, "log", "-1", "--format=%H %s"], capture_output=True, text=True,
                             check=False).stdout.strip()
        return out[:10] + " (" + out[41:120] + ")" if out else "?"
    except OSError:
        return "?"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
