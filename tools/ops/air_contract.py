#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""IDENTICAL-tier Apple GPU code (AIR): fast math off, no approximate math intrinsic.

RESTORED (lane lost-mechanisms, 2026-12-09) from the old package's bindings/macos/air_contract.py (deleted with
bindings/ in e8b04101e1), which the old Apple build ran on the IDENTICAL set. tools/ops/capi_build.sh runs it again on
the C library's Metal `identical` library after its compile (and tools/ops/capi_split.py on each library of a split
Metal build). Only the paths and the define source changed.

WHY (lane fb13-identity-audit, 2026-11-17). The Apple half of the compiled-
kernel audits (NVIDIA: tools/ops/ptx_contract.py, AMD: tools/ops/
hip_contract.py). The Metal compiler runs in the user's driver, on the AIR
(LLVM bitcode) the wheel embeds, so what decides Apple's arithmetic is in
that bitcode and can be read from it:

  * `!air.compile_options` must carry `air.compile.fast_math_disable`. With
    fast math on, the driver may pick `fast_` variants of every math call and
    reassociate (Metal Shading Language spec, "Math Functions": precise vs fast
    math). Every module of the 0.8.67-dev Apple build carries it, beside
    `air.compile.denorms_disable` (Apple flushes subnormals; the identical
    seams model that flush on every column).
  * No instruction may carry a fast-math flag other than `contract` (`fast`,
    `afn`, `arcp`, `reassoc`, `nnan`, `ninf`, `nsz` would license the driver
    to change results). `contract` is the build's contraction mode, the same
    on every backend (IDENTITY_PATHS row 9; tools/contraction_census.py).
  * No call to an `air.fast_*` intrinsic, and none to a precise transcendental
    (`air.exp*`, `air.log*`, `air.sin`, `air.cos`, `air.tan*`, `air.pow*`,
    `air.rsqrt`, ...): the MSL spec states those to a few ulp, not correctly
    rounded, so their bits are Apple's own. IDENTICAL routes through
    checks/numerics.mojo. `air.sqrt` is allowed: precise sqrt measured
    correctly rounded on normals on Apple silicon (checks/ieee_arith_check.mojo
    arm 2, M4, 0 mismatches; IDENTITY_PATHS row 10), with subnormals flushed
    exactly as `portable_sqrtf` returns them. `air.fmin`/`air.fmax` are exact.

The kernels named in tools/ops/ptx_contract.APPROX_ALLOW (verify
sabotage kernels) may carry anything. Every AIR module is disassembled with
an LLVM `llvm-dis`, one worker per module across every core.

    python3 tools/ops/air_contract.py audit [--defines "-D A ..."] <.dylib> [...]   # exit 1 on a refusal
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptx_contract import approx_allowed, vendor_math_build  # noqa: E402

#: The LLVM bitcode wrapper header (0x0B17C0DE): magic, version, offset, size, cputype.
WRAPPER = b"\xde\xc0\x17\x0b"
REQUIRED_OPTION = "air.compile.fast_math_disable"
_FLAGS = re.compile(r"=\s*(?:fadd|fsub|fmul|fdiv|frem|fneg|call|select|phi)((?:\s+(?:fast|afn|arcp|contract|reassoc|"
                    r"nnan|ninf|nsz))+)\b")
_CALL = re.compile(r"\bcall\b[^@\n]*@(air\.[\w.]+)\(")
_APPROX_CALL = re.compile(r"^air\.(?:fast_\w+|exp\w*|log\w*|sin\w*|cos\w*|tan\w*|pow\w*|rsqrt|cbrt|erf\w*|"
                          r"atan\w*|asin\w*|acos\w*|hypot|divide|recip\w*)\.")
_DEFINE = re.compile(r"^define\b[^@\n]*@([\w$.]+)\(", re.M)
_OPTIONS = re.compile(r'!"(air\.compile\.\w+)"')


def modules(data):
    """Every wrapped bitcode module embedded in `data` (the metallibs' AIR)."""
    out, pos = [], 0
    while True:
        i = data.find(WRAPPER, pos)
        if i < 0 or i + 20 > len(data):
            return out
        _, _, off, size, _ = struct.unpack_from("<IIIII", data, i)
        out.append(data[i:i + off + size])
        pos = i + max(off + size, 4)


def audit_text(ll):
    """(refused: [(kernel, what)], options) for one disassembled AIR module."""
    options = sorted(set(_OPTIONS.findall(ll)))
    refused = []
    kernels = _DEFINE.findall(ll) or ["<no definition>"]
    kernel = kernels[0]
    if REQUIRED_OPTION not in options:
        refused.append((kernel, "module lacks " + REQUIRED_OPTION))
    starts = [(m.start(), m.group(1)) for m in _DEFINE.finditer(ll)]

    def owner(pos):
        name = kernel
        for start, n in starts:
            if start > pos:
                break
            name = n
        return name

    for m in _FLAGS.finditer(ll):
        bad = sorted(set(m.group(1).split()) - {"contract"})
        if bad:
            refused.append((owner(m.start()), "fast-math flag " + " ".join(bad)))
    for m in _CALL.finditer(ll):
        if _APPROX_CALL.match(m.group(1)):
            refused.append((owner(m.start()), m.group(1)))
    return refused, options


def find_llvm_dis():
    for name in [os.environ.get("MOJOLEARN_LLVM_DIS", ""), "/opt/homebrew/opt/llvm/bin/llvm-dis",
                 "/usr/local/opt/llvm/bin/llvm-dis", "llvm-dis"]:
        path = shutil.which(name) if name else None
        if path:
            return path
    return None


def _disassemble(job):
    tool, blob = job
    r = subprocess.run([tool, "-", "-o", "-"], input=blob, capture_output=True)
    if r.returncode:
        return None, r.stderr.decode("utf8", "replace").strip()[:200]
    return audit_text(r.stdout.decode("utf8", "replace")), ""


def pinned(target, mode):
    """True for the builds this audit owns: the `identical` Metal library."""
    return mode == "identical" and target == "metal"


def errors_of(report):
    """The refusal lines of one library's report ([] when it passes)."""
    name = Path(report["file"]).name
    out = [f"{name}: {e}" for e in report["errors"]]
    if report["refused"]:
        out.append(f"{name}: {len(report['refused'])} identical Metal kernel(s) refused (fast math or an approximate "
                   f"intrinsic; route through checks/numerics.mojo): {report['refused'][:5]}")
    return out


def audit_file(path, tool, pool=None, flags=""):
    blobs = modules(Path(path).read_bytes())
    report = {"file": str(path), "air_modules": len(blobs), "refused": [], "allowed": {}, "errors": []}
    if not blobs:
        report["errors"].append("no AIR module embedded")
        return report
    vendor_math = vendor_math_build(flags)  # the vendor-math measurement row, as ptx_contract / hip_contract
    jobs = [(tool, b) for b in blobs]
    for result, err in (pool.map(_disassemble, jobs, chunksize=8) if pool else map(_disassemble, jobs)):
        if result is None:
            report["errors"].append("llvm-dis failed: " + err)
            continue
        for kernel, what in result[0]:
            why = approx_allowed(kernel, vendor_math)
            if why:
                report["allowed"][kernel] = why
            elif f"{kernel}: {what}" not in report["refused"]:
                report["refused"].append(f"{kernel}: {what}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("audit", "embedded", "find-disassembler"))
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--defines", default="", help="the build's defines (a comma list or `-D` flags)")
    a = ap.parse_args(argv)
    if a.mode == "embedded":
        # every Metal library, either mode: its AIR is in it (the old bindings/macos/check_gpu_embedded.py's question:
        # 0.1.0a2 was built on a hosted runner that emitted no Metal code, `mojo build` exited 0, and the first fit
        # failed on the user's Mac)
        empty = [str(p) for p in a.paths if not modules(Path(p).read_bytes())]
        for p in empty:
            print("air_contract: REFUSING: %s embeds no AIR module: no Metal kernel was compiled into it" % p,
                  file=sys.stderr)
        return 1 if empty else 0
    if a.mode == "find-disassembler":
        tool = find_llvm_dis()
        print(tool or "no llvm-dis (set MOJOLEARN_LLVM_DIS; `brew install llvm`)")
        return 0 if tool else 1
    tool = find_llvm_dis()
    if not tool:
        print(json.dumps({"error": "no llvm-dis (set MOJOLEARN_LLVM_DIS; `brew install llvm`)"}))
        return 1
    rc = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        for p in a.paths:
            r = audit_file(p, tool, pool, a.defines)
            print(json.dumps(r))
            for e in errors_of(r):
                print("air_contract: REFUSING: " + e, file=sys.stderr)
            rc |= bool(r["refused"]) or bool(r["errors"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
