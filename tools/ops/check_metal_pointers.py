#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""METAL POINTERS: the two kernel forms that read zeros on an Apple GPU and are right everywhere else.

    python3 tools/ops/check_metal_pointers.py

WHY (2026-12-17). NVIDIA and AMD run both forms, the CPU column runs them too, so only a run on a Mac shows them: the graph and
spectral layers answered zeros, the float16 models differed and no gated GradScaler step stored, each found by one Mac verify.
  address   a kernel, or a function it reaches, makes a pointer from an integer (`unsafe_from_address=`): hand the pointer
            itself (a recast is `bitcast` / `unsafe_origin_cast`), or a distance from a pointer argument.
  args-copy a kernel copies its argument struct and changes a field of the copy (`var b = a`, `b.f5 = ..`): give the changed
            value to the body as its own parameter.
Kernels are the functions named in enqueue_function[..] / compile_function[..]; the functions they reach are followed by name
through each file's own definitions and imports. A function that `raises` is host code. src/ only, checks and tests apart.
ALLOWED below: one line each with its reason (name `*`: the whole file); a line that matches nothing is stale and fails.

Parallel plan: reading and parsing are per file over the host's cores; the walk is one graph search, serial by nature (seconds)."""
import collections
import concurrent.futures
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {
    ("core/device_lent.mojo", "device_view"): "host: THE view of a lent array, a DeviceBuffer over a DeviceContext, which no kernel "
                                              "holds; a kernel is handed the view's own pointer, and the view is of its context's memory",
    ("core/device_work_lock.mojo", "*"): "host: the lock table, reached through process_ctx by name only",
    ("x_neighbors/csgraph_run.mojo", "_ip"): "host: the host column's view of a List (a recast of its own pointer), called by the host passes only",
    ("x_neighbors/csgraph_run.mojo", "_fp"): "host: the host column's view of a List (a recast of its own pointer), called by the host passes only",
    ("survival/cox.mojo", "flags"): "host: a host closure of cox_host_prepare; reached because kernels' locals are called `flags`",
    ("survival/scan.mojo", "flag_starts32"): "host: reached through cox.mojo `flags`, a name (its callers all raise or are host passes)",
    ("survival/cox.mojo", "descending_order"): "host: reached because a kernel's local is called `count`",
    ("survival/cox_tv_long.mojo", "count"): "host: a kernel's local has its name",
    ("survival/w64.mojo", "bp"): "host: reached through cox_tv_long.mojo `count`, a name",
    ("survival/w64.mojo", "ip"): "host: reached through cox_tv_long.mojo `count`, a name",
    ("survival/w64.mojo", "wp"): "host: reached through cox_tv_long.mojo `count`, a name",
    ("x_decomp/device.mojo", "_p"): "host: a kernel's local is called `lu`",
    ("isolation_forest/impl/isolation_tree_builder.mojo", "build_isolation_trees_global_kernel"): "the null default",
    ("seqmc/arith.mojo", "f32p"): "the host arm of pf.mojo _fp (comptime is_gpu)",
    ("seqmc/arith.mojo", "i32p"): "the host arm of pf.mojo _ip (comptime is_gpu)",
    ("sequence/recurrent_scan.mojo", "fwd_step"): "the scan never runs on Apple (SEQ_RNN_SCAN_ON_THIS_TARGET)",
    ("autograd/kernels/recurrent_scan.mojo", "bwd_step"): "the scan never runs on Apple (SEQ_RNN_SCAN_ON_THIS_TARGET)",
    ("optimize/lsq_products.mojo", "lm_go"): "host: the comptime BLOCKS arm, which `_iterate_host` alone instantiates; lm_whole_kernel's "
                                             "lm_start / lm_next are of BLOCKS False, and blocks on a GPU go by `_stage`, whose kernel takes the pointer",
}
PLAIN = {"Int", "Bool", "UInt", "SIMD", "Scalar", "Float16", "Float32", "Float64"} | {
    s + "Int" + w for s in ("", "U") for w in ("8", "16", "32", "64")}


def read(path):
    """One file: (its path under src/, {function: [(line, body)]}, {name: (module file, name)}, the kernels it names)."""
    text = re.sub(r'"""(.|\n)*?"""', lambda m: "\n" * m[0].count("\n"), path.read_text(encoding="utf-8"))
    text = re.sub(r"#[^\n]*", "", text)
    lines = text.split("\n")
    starts = [k for k, line in enumerate(lines) if re.match(r"(    )?def \w+", line)] + [len(lines)]
    defs = collections.defaultdict(list)
    for a, b in zip(starts, starts[1:]):
        defs[re.match(r"\s*def (\w+)", lines[a])[1]].append((a + 1, "\n".join(lines[a:b])))
    imports = {}
    for m in re.finditer(r"^\s*from ([\w.]+) import (\([^)]*\)|[^\n]*)", text, re.M):
        for name, alias in re.findall(r"(\w+)(?:\s+as\s+(\w+))?", m[2].strip("()")):
            if name != "as":
                imports[alias or name] = (m[1].replace(".", "/") + ".mojo", name)
    kernels = re.findall(r"(?:enqueue_function|compile_function)\w*\[\s*([A-Za-z_]\w*)", text)
    return str(path.relative_to(ROOT / "src")), dict(defs), imports, kernels


def findings(files):
    defs = {f: d for f, d, _, _ in files}
    imports = {f: i for f, _, i, _ in files}

    def resolve(f, name, depth=0):
        if name in defs.get(f, ()):
            return f, name
        if depth < 4 and name in imports.get(f, ()):
            module, original = imports[f][name]
            return resolve(module, original, depth + 1)
        return None

    todo = [r for f, _, _, kernels in files for r in (resolve(f, k) for k in kernels) if r]
    seen = set(todo)
    while todo:
        f, name = todo.pop()
        for _, body in defs[f][name]:
            for word in set(re.findall(r"\b[A-Za-z_]\w*\b", body)):
                r = resolve(f, word)
                if r and r not in seen:
                    seen.add(r)
                    todo.append(r)
    for f, name in sorted(seen):
        for line, body in defs[f][name]:
            signature = body.split(":\n")[0]
            if re.search(r"\braises\b", signature):
                continue
            if any("unsafe_from_address" in t and "Int(" + "out.unsafe_ptr" not in t
                   and not re.search(r"unsafe_from_address=(0|1|4|8|16|64)\)", t) for t in body.split("\n")):
                yield f, line, name, "address"
            types = dict(re.findall(r"(\w+): ([A-Z]\w*)", signature))
            for copy, source in re.findall(r"\n\s+var (\w+) = (\w+)(?:\.copy\(\))?[ ]*(?=\n)", body):
                if types.get(source, "Int") not in PLAIN and re.search(r"\n\s+" + copy + r"\.\w+ [-+*]?= ", body):
                    yield f, line, name, "args-copy"


def main():
    paths = [p for p in sorted((ROOT / "src").rglob("*.mojo"))
             if not {"checks", "tests", "host"} & set(p.relative_to(ROOT / "src").parts)]
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        files = list(pool.map(read, paths, chunksize=32))
    used, bad = set(), 0
    for f, line, name, rule in findings(files):
        row = (f, name) if (f, name) in ALLOWED else (f, "*")
        if row in ALLOWED:
            used.add(row)
            continue
        bad += 1
        print("METALPTR FAIL src/%s:%d %s %s" % (f, line, rule, name))
    for f, name in sorted(set(ALLOWED) - used):
        bad += 1
        print("METALPTR FAIL stale ALLOWED line: %s %s" % (f, name))
    print("check_metal_pointers: %d files, %d problems" % (len(files), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
