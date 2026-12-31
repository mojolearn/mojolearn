#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`identical` CUDA machine code of the C library's native NVIDIA libraries: every embedded PTX module replaced by a
compressed fatbin holding the cubin `ptxas --fmad=false` makes of it, and audited.

    python3 tools/ops/cubin_contract.py tools [--dir DIR]     # fetch the pinned CUDA 12.5.82 ptxas + fatbinary; prints DIR
    python3 tools/ops/cubin_contract.py patch --arch sm_89 --ptxas P --fatbinary F LIB.so...
    python3 tools/ops/cubin_contract.py audit --arch sm_89 LIB.so...   # the libraries named are one set

RESTORED (audit of lane lost-mechanisms, 2026-12-09, item P1) from the old package's bindings/linux/cubin_contract.py
(deleted with bindings/ in e8b04101e1; text at e8b04101e1^), which bindings/linux/build_sets.sh ran on every
`identical` CUDA binary of a native set (MOJOLEARN_CUDA_CODE_FORMAT=native, the default; sm_80 was the PTX set) right
after the `.rn` pass, with the pinned toolkit fetched and checked there (build_sets.sh:865-911). The module compile,
the in-place / moved placement, the lea repointing with its objdump cross-check and the audit are the old ones, line
for line. What changed: the inputs (each C library of an `identical` sm_89 build: tools/ops/capi_build.sh on the
single library, tools/ops/capi_split.py on the front and every unit, AFTER the architecture read-back, which reads
the `.target` of the PTX this pass removes), the fetch of the pinned tools (here, `tools`, once per build, instead of
inline shell), and the audit's old-wheel delegation (device_glue / merged_layout: the old per-binding layout) is
gone; a library that carries no device code at all (no PTX module, no fatbin: the split front and its host-only
units) passes, and the SET of them must embed fatbins (set_errors; the split build's whole-build read-back also asks
that some library carries the target).

WHY. The C library's NVIDIA libraries embed PTX text, and on the user's box the
Mojo runtime hands those bytes to `cuModuleLoadDataEx` (libAsyncRTMojoBindings;
its bundled nvPTXCompiler serves only compile-only mode, and the package does not
ship libNVPTX.so), so the DRIVER's JIT compiles our `identical` kernels with
whatever ptxas that driver carries, fmad on. tools/ops/ptx_contract.py
pins the rounding in the PTX (`.rn`, never contracted); this pass removes the
JIT itself: the machine code is made once, at build time, by a pinned ptxas
with contraction off, and the driver only loads it (and inflates it).
Measured on an RTX 4090 (2026-09-26): the
0.8.19 release column JIT-compiled 794 modules from PTX; the same column from
fatbins reads the same bits in every cell.

THE TOOLKIT IS 12.5, ON PURPOSE (the old build_sets.sh): the oldest ptxas that accepts our PTX (sm_90a is PTX ISA
8.5). A CUDA 13 cubin (ELF ABI 8) and a zstd fatbin load only on a 580+ driver; 12.5 cubins with LZ4 compression
load on the same drivers the PTX library does (measured on driver 570, 2026-09-26), so the driver floor does not
rise. ptxas and fatbinary come from NVIDIA's cuda_nvcc redist archive, pinned by sha256 (the pip wheel
nvidia-cuda-nvcc-cu12 carries no fatbinary).

HOW, IN PLACE. `cuModuleLoadDataEx` takes PTX, a cubin or a fatbin and tells
them apart by content (the binary forms carry their own size), and Mojo passes
the embedded bytes through unchanged. So a fatbin written over the PTX string,
NUL-padded to the PTX length, loads, and nothing is relinked: the same in-place
discipline as the `.rn` pass. A bare cubin rarely fits (sm_89: 337 of 1,108
distinct modules; the ELF skeleton and the long Mojo symbol names), a
zstd-compressed fatbin (`fatbinary --compress-all --compress-mode=size`)
almost always does (1,087 of 1,108).

HOW, FOR THE REST. A module whose fatbin is longer than its PTX (tiny kernels,
765 to 2,949 bytes of PTX, where the ELF skeleton dominates) is MOVED: its
fatbin goes into the NUL padding a converted module of the same binary left
behind, and every host-code reference to the PTX string is repointed. Mojo
reaches the string only through RIP-relative `lea` (measured on every IDENTICAL
binding of 0.8.19: 100% of references, no relocations), so a reference is the
7-byte `REX.W 8D modrm(rip) disp32` whose target is the string's address, and
repointing rewrites its disp32. Every candidate is decoded again by objdump
before it is touched. The old PTX is then zeroed, so a reference this missed
fails loudly (an invalid image) instead of quietly JIT-compiling.

A module that can be neither converted in place nor moved stays PTX only if it
is JIT-invariant (jit_invariant: small, no approximate instruction, every float
op rounding-pinned), so whatever ptxas the driver carries makes the same
arithmetic of it; it is reported by name. One such module per set in 0.8.19.

THE AUDIT refuses an `identical` CUDA library that embeds a PTX module
outside that rule, PTX with no fatbin beside it, a fatbin for another
architecture, or a fatbin carrying a non-ELF (PTX) image; and a SET (a front
and its units) in which no library embeds a fatbin (set_errors). A library with
no device code at all passes alone.

Build tooling; nothing here runs in the product.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptx_contract import _LLVM_HEADER, APPROX, KEPT_HEADER, modules, plain_ops  # noqa: E402
import release_targets  # noqa: E402  (THE ONE LIST of GPU targets: which NVIDIA targets are native, `pinned`)

_TARGET = re.compile(rb"^\s*\.target\s+(sm_\w+)", re.M)
_FATBIN_MAGIC = struct.pack("<I", 0xBA55ED50)
#: fatbin entry flag: the image was declared for the architecture-specific
#: target (`sm=90a`), measured with fatbinary 13.0 (sm=90 and sm=90a images of
#: the same cubin differ only in this bit).
_FATBIN_ARCH_SPECIFIC = 0x100000
_FATBIN_KIND_ELF = 2
#: The ptxas contract. -O3 is ptxas's default and its maximum.
PTXAS_FLAGS = ("--fmad=false", "-O3")
#: `--compress-all` with the pinned 12.5 fatbinary is LZ4, which pre-580
#: drivers load; CUDA 13's zstd (`--compress-mode=size`) is smaller but, like
#: a CUDA 13 cubin, raises the driver floor to 580.
FATBIN_FLAGS = tuple(os.environ.get("MOJOLEARN_FATBIN_FLAGS", "--compress-all").split())
#: A moved fatbin starts on this boundary (the fatbin header is u64 fields).
_ALIGN = 16
#: x86-64 `lea r64, [rip + disp32]`: REX.W (+R) 8D, ModRM mod=00 rm=101.
_LEA = re.compile(rb"[\x48\x4c]\x8d(?=[\x05\x0d\x15\x1d\x25\x2d\x35\x3d])", re.S)
_SHF_EXECINSTR = 0x4


def ptx_arch(text):
    m = _TARGET.search(text, 0, 4096)
    if not m:
        raise ValueError("PTX module without a .target sm_* line")
    return m.group(1).decode()


def fatbin_images(data, start):
    """[(kind, arch)] of the fatbin at `start`, or None if there is none there."""
    if data[start:start + 4] != _FATBIN_MAGIC or len(data) < start + 16:
        return None
    _ver, hsize, fsize = struct.unpack_from("<HHQ", data, start + 4)
    off, end, images = start + hsize, start + hsize + fsize, []
    if end > len(data) or hsize != 16:
        return None
    while off + 64 <= end:
        kind, _v, ehsize, payload = struct.unpack_from("<HHIQ", data, off)
        (sm,) = struct.unpack_from("<I", data, off + 28)
        (flags,) = struct.unpack_from("<Q", data, off + 40)
        if ehsize < 64 or payload == 0:
            return None
        images.append((kind, f"sm_{sm}" + ("a" if flags & _FATBIN_ARCH_SPECIFIC else "")))
        off += ehsize + payload
    return images or None


def fatbins(data):
    """(start, [(kind, arch)]) of every fatbin embedded in `data`."""
    out, i = [], data.find(_FATBIN_MAGIC)
    while i >= 0:
        imgs = fatbin_images(data, i)
        if imgs:
            out.append((i, imgs))
        i = data.find(_FATBIN_MAGIC, i + 1)
    return out


# ------------------------------------------------------------------ ELF
def _segments(data):
    """[(file offset, vaddr, filesz)] of the PT_LOAD segments of an ELF64 LE file."""
    (e_phoff,) = struct.unpack_from("<Q", data, 32)
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    out = []
    for i in range(e_phnum):
        p_type, _f, p_offset, p_vaddr, _pa, p_filesz = struct.unpack_from("<IIQQQQ", data, e_phoff + i * e_phentsize)
        if p_type == 1:
            out.append((p_offset, p_vaddr, p_filesz))
    return out


def _exec_sections(data):
    """[(file offset, vaddr, size)] of the executable sections."""
    (e_shoff,) = struct.unpack_from("<Q", data, 40)
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    out = []
    for i in range(e_shnum):
        o = e_shoff + i * e_shentsize
        _name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", data, o)
        if sh_type == 1 and sh_flags & _SHF_EXECINSTR:
            out.append((sh_offset, sh_addr, sh_size))
    return out


def _vaddr(segs, off):
    for po, pv, pf in segs:
        if po <= off < po + pf:
            return pv + off - po
    return None


def _segment_end(segs, off):
    for po, _pv, pf in segs:
        if po <= off < po + pf:
            return po + pf
    return None


def lea_refs(data, targets):
    """{target vaddr: [file offset of each `lea r64, [rip+disp32]` that computes it]}."""
    hits = {}
    for so, sa, sz in _exec_sections(data):
        for m in _LEA.finditer(data, so, so + sz):
            i = m.start()
            if i + 7 > so + sz:
                continue
            (disp,) = struct.unpack_from("<i", data, i + 3)
            t = sa + (i - so) + 7 + disp
            if t in targets:
                hits.setdefault(t, []).append(i)
    return hits


def _objdump_says_lea(path, data, off, objdump):
    """Decode 7 bytes at `off` independently: the candidate must be one whole lea."""
    segs = _segments(data)
    va = _vaddr(segs, off)
    r = subprocess.run([objdump, "-d", "--no-show-raw-insn", f"--start-address={va:#x}",
                        f"--stop-address={va + 7:#x}", str(path)], capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if re.match(rf"\s*{va:x}:", ln)]
    return len(lines) == 1 and "lea" in lines[0]


# ------------------------------------------------------------------ build
def tool_version(tool):
    r = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True)
    return r.stdout.strip().splitlines()[-1]


def _file_identity(path):
    path = Path(path)
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def tool_identities(ptxas, fatbinary):
    result = {}
    for name, invocation in (("ptxas", ptxas), ("fatbinary", fatbinary)):
        path = Path(shutil.which(str(invocation)) or invocation).resolve()
        result[name] = dict(_file_identity(path), path=str(path), invocation=str(invocation),
                            version=tool_version(str(path)))
    return result


def module_commands(arch, tools):
    return [[tools["ptxas"]["invocation"], f"-arch={arch}", *PTXAS_FLAGS, "m.ptx", "-o", "m.cubin"],
            [tools["fatbinary"]["invocation"], "--create=m.fatbin",
             f"--image3=kind=elf,sm={arch[3:]},file=m.cubin", *FATBIN_FLAGS]]


def retained_module(directory, text, arch, tools):
    """Read an exact prior assembler execution, never infer it from output hashes."""
    directory = Path(directory) / hashlib.sha256(text).hexdigest()
    receipt = json.loads((directory / "receipt.json").read_text())
    expected = {"schema": "mojolearn.cuda.module-compile.v1", "arch": arch,
                "ptx_sha256": hashlib.sha256(text).hexdigest(), "tools": tools,
                "commands": module_commands(arch, tools), "exit_codes": [0, 0]}
    if any(receipt.get(k) != value for k, value in expected.items()):
        raise ValueError("retained CUDA module compiler/recipe/source differs")
    names = {"m.ptx", "m.cubin", "m.fatbin", "ptxas.stdout", "ptxas.stderr", "fatbinary.stdout", "fatbinary.stderr"}
    if set(receipt.get("files", {})) != names:
        raise ValueError("retained CUDA module output/log coverage differs")
    for name, identity in receipt["files"].items():
        if _file_identity(directory / name) != identity:
            raise ValueError("retained CUDA module bytes differ: " + name)
    if (directory / "m.ptx").read_bytes() != text:
        raise ValueError("retained CUDA module PTX differs")
    return (directory / "m.fatbin").read_bytes()


def _retain_module(directory, text, arch, tools, executions, scratch):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    target = directory / hashlib.sha256(text).hexdigest()
    pending = Path(tempfile.mkdtemp(prefix="pending-", dir=directory))
    try:
        for name in ("m.ptx", "m.cubin", "m.fatbin"):
            shutil.copyfile(Path(scratch) / name, pending / name)
        for name, execution in zip(("ptxas", "fatbinary"), executions):
            (pending / (name + ".stdout")).write_text(execution.stdout)
            (pending / (name + ".stderr")).write_text(execution.stderr)
        receipt = dict(schema="mojolearn.cuda.module-compile.v1", arch=arch,
                       ptx_sha256=hashlib.sha256(text).hexdigest(), tools=tools,
                       commands=[r.args for r in executions], exit_codes=[r.returncode for r in executions],
                       files={f.name: _file_identity(f) for f in pending.iterdir()})
        (pending / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
        pending.rename(target)
    finally:
        if pending.exists(): shutil.rmtree(pending)


def compile_ptx(text, arch, ptxas, fatbinary, diagnostics_dir=None, retention_dir=None, tools=None):
    """PTX bytes -> compressed fatbin bytes holding the fmad=false cubin.

    ptxas and fatbinary run in a scratch directory on FIXED relative names, so
    no path reaches the image (the cubin's .note.nv.tkinfo records the command
    line) and the output depends on the PTX and the tools alone."""
    if retention_dir is not None:
        tools = tools or tool_identities(ptxas, fatbinary)
        target = Path(retention_dir) / hashlib.sha256(text).hexdigest()
        if target.exists():
            return retained_module(retention_dir, text, arch, tools)
    executions = []
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "m.ptx"), "wb") as f:
            f.write(text)
        command = [ptxas, f"-arch={arch}", *PTXAS_FLAGS, "m.ptx", "-o", "m.cubin"]
        r = subprocess.run(command,
                           capture_output=True, text=True, cwd=d)
        if r.returncode:
            _retain_tool_failure(diagnostics_dir, text, arch, command, r, d)
            raise RuntimeError(f"ptxas -arch={arch} failed (exit {r.returncode}, "
                               f"PTX sha256 {hashlib.sha256(text).hexdigest()}): {r.stderr[-800:]}")
        executions.append(r)
        command = [fatbinary, "--create=m.fatbin", f"--image3=kind=elf,sm={arch[3:]},file=m.cubin",
                   *FATBIN_FLAGS]
        r = subprocess.run(command, capture_output=True, text=True, cwd=d)
        if r.returncode:
            _retain_tool_failure(diagnostics_dir, text, arch, command, r, d)
            raise RuntimeError(f"fatbinary failed (exit {r.returncode}): {r.stderr[-800:]}")
        executions.append(r)
        if retention_dir is not None:
            _retain_module(retention_dir, text, arch, tools, executions, d)
        with open(os.path.join(d, "m.fatbin"), "rb") as f:
            return f.read()


def _retain_tool_failure(directory, text, arch, command, result, scratch):
    """Retain the unmodified failed input before its scratch directory goes away."""
    if directory is None:
        return
    target = Path(directory) / (arch + '-' + hashlib.sha256(text).hexdigest())
    target.mkdir(parents=True, exist_ok=True)
    for name in ('m.ptx', 'm.cubin', 'm.fatbin'):
        source = Path(scratch) / name
        if source.exists():
            shutil.copyfile(source, target / name)
    (target / 'stdout.log').write_text(result.stdout)
    (target / 'stderr.log').write_text(result.stderr)
    (target / 'failure.json').write_text(json.dumps(dict(
        command=command, returncode=result.returncode, arch=arch,
        ptx_sha256=hashlib.sha256(text).hexdigest()), indent=2) + '\n')


#: The largest PTX module the audit lets stay PTX, and only when it is
#: JIT-invariant. The one measured case (0.8.19, both arches): the
#: 2,949-byte integer-only `embedding_checks_embedding_ide*` kernel in
#: _mojolearn_embedding.so, whose fatbin (5.7 KB; ptxas unrolls it to 15.8 KB of
#: SASS) fits no free region of that binary, whose largest PTX span is 3.9 KB.
#: No release lane loads it (the 0.8.19 column passes with the JIT disabled).
MAX_LEFTOVER = 4096


def jit_invariant(text):
    """A PTX module any ptxas compiles to the same arithmetic: small, no
    approximate instruction, every float mul/add/sub/fma rounding-pinned."""
    return len(text) <= MAX_LEFTOVER and not APPROX.search(text) and not plain_ops(text)


def _patch_one(path, data, built, objdump):
    """In place where the fatbin fits, moved where it does not; returns (bytes, row)."""
    buf = bytearray(data)
    segs = _segments(data)
    row = {"file": str(path), "modules": 0, "in_place": 0, "moved": 0, "ptx_bytes": 0, "image_bytes": 0,
           "unplaced": []}
    free, pending = [], []
    for s, e in modules(data):
        text = data[s:e]
        img = built[hashlib.sha256(text).hexdigest()]
        row["modules"] += 1
        row["ptx_bytes"] += e - s
        row["image_bytes"] += len(img)
        if len(img) <= e - s:
            buf[s:e] = img + b"\0" * (e - s - len(img))
            row["in_place"] += 1
            lo = -(-(s + len(img) + 1) // _ALIGN) * _ALIGN
            if e - lo > 0:
                free.append([lo, e])
        else:
            pending.append((s, e, img, text))
    if pending:
        refs = lea_refs(data, {_vaddr(segs, s) for s, _e, _i, _t in pending})
        free.sort(key=lambda r: r[1] - r[0])
        moved_old, moved_new, moved_n = [], [], []
        for s, e, img, text in pending:
            old_va = _vaddr(segs, s)
            sites = refs.get(old_va, [])
            why = None
            if not sites:
                why = "no RIP-relative lea reaches it"
            elif objdump and not all(_objdump_says_lea(path, data, i, objdump) for i in sites):
                why = "a candidate reference is not a whole lea by objdump"
            slot = None
            if why is None:
                for r in free:  # best fit: the smallest region that holds it
                    if r[1] - r[0] >= len(img) and (_segment_end(segs, r[0]) or 0) >= r[0] + (e - s):
                        slot = r
                        break
                if slot is None:
                    why = f"no free region of {len(img)} bytes"
            if why:
                row["unplaced"].append({"sha256": hashlib.sha256(text).hexdigest()[:16], "ptx": e - s,
                                        "fatbin": len(img), "why": why, "jit_invariant": jit_invariant(text)})
                if jit_invariant(text) and text.startswith(_LLVM_HEADER):
                    buf[s:s + len(KEPT_HEADER)] = KEPT_HEADER  # read and left: the audit's mark
                continue
            dest = slot[0]
            buf[dest:dest + len(img)] = img
            slot[0] = -(-(dest + len(img)) // _ALIGN) * _ALIGN
            free.sort(key=lambda r: r[1] - r[0])
            new_va = _vaddr(segs, dest)
            for i in sites:
                insn_va = _vaddr(segs, i)
                struct.pack_into("<i", buf, i + 3, new_va - (insn_va + 7))
            buf[s:e] = b"\0" * (e - s)
            row["moved"] += 1
            moved_old.append(old_va); moved_new.append(new_va); moved_n.append(len(sites))
        # the repointing, read back: nothing reaches a moved module's old
        # start any more, and each new home is reached exactly as often
        back = lea_refs(bytes(buf), set(moved_old) | set(moved_new))
        for old_va, new_va, n in zip(moved_old, moved_new, moved_n):
            if back.get(old_va) or len(back.get(new_va, [])) != n:
                raise AssertionError(f"{path}: the references to the module at {old_va:#x} did not all move")
    return bytes(buf), row


def patch_files(paths, ptxas, fatbinary, jobs=None, arch=None, objdump=None, diagnostics_dir=None, retention_dir=None):
    """Convert every PTX module of every file; one JSON row per file.

    Distinct modules are compiled once across all files. `arch`, when given,
    must equal every module's .target (a set is one architecture)."""
    datas = {p: Path(p).read_bytes() for p in paths}
    todo = {}
    for p, data in datas.items():
        for s, e in modules(data):
            text = data[s:e]
            a = ptx_arch(text)
            if arch and a != arch:
                raise ValueError(f"{p}: a module targets {a}, the set is {arch}")
            todo.setdefault(hashlib.sha256(text).hexdigest(), (text, a))
    tools = tool_identities(ptxas, fatbinary) if retention_dir is not None else None
    extra = (retention_dir, tools) if retention_dir is not None else ()
    with cf.ThreadPoolExecutor(jobs or os.cpu_count() or 1) as ex:
        futs = {k: ex.submit(compile_ptx, t, a, ptxas, fatbinary, diagnostics_dir, *extra)
                for k, (t, a) in todo.items()}
        built = {k: f.result() for k, f in futs.items()}
    if tools is not None and tool_identities(ptxas, fatbinary) != tools:
        raise ValueError("CUDA assembler tools changed during execution")
    rows = []
    for p, data in datas.items():
        new, row = _patch_one(p, data, built, objdump)
        if new != data:
            Path(p).write_bytes(new)
        rows.append(row)
    return rows


def replay_retained(path, directory, tools, arch, objdump):
    """Replay the standard placement using retained exact compiler executions.

    No assembler runs here. The caller validates the pinned tool archive and
    retains the successful whole postcompile execution separately.
    """
    data = Path(path).read_bytes()
    built = {}
    for start, end in modules(data):
        text = data[start:end]
        if ptx_arch(text) != arch:
            raise ValueError("retained placement target differs")
        key = hashlib.sha256(text).hexdigest()
        built[key] = retained_module(directory, text, arch, tools)
    result, report = _patch_one(path, data, built, objdump)
    if any(not row["jit_invariant"] for row in report["unplaced"]):
        raise ValueError("retained placement leaves JIT-dependent modules")
    if audit_bytes(result, arch)["errors"]:
        raise ValueError("retained placement fails native CUDA audit")
    return result, report


# ------------------------------------------------------------------ audit
def audit_bytes(data, arch=None):
    """{ptx_modules, jit_invariant_ptx, fatbins, arches, errors, device_code}.

    A LIBRARY WITH NO DEVICE CODE PASSES (2026-12-16). In the split set the front and the host-only units
    (libmojolearn_core_sm_89_identical.so itself, evidence, formats, lmbyte, nnscvi, prepsel, recipe in the 0.9.1
    release build) carry no PTX module and no fatbin; nothing in them reaches the driver's JIT, so "no fatbin" is no
    fault of theirs (device_code "NONE"). A library that still carries PTX and no fatbin is refused as before: the pass
    did not run on it. That the SET as a whole carries its machine code is set_errors' rule, over every library of it."""
    errors = []
    ptx = modules(data)
    loose = [(s, e) for s, e in ptx if not jit_invariant(data[s:e])]
    fbs = fatbins(data)
    arches = sorted({a for _, imgs in fbs for _, a in imgs})
    kinds = sorted({k for _, imgs in fbs for k, _ in imgs})
    if loose:
        errors.append(f"{len(loose)} PTX module(s) the driver would JIT that are not JIT-invariant"
                      f" (first {loose[0][1] - loose[0][0]} bytes, .target {ptx_arch(data[loose[0][0]:loose[0][1]])})")
    # (a module the pass read and left carries its mark, and `loose` above still refuses one that is not JIT-invariant;
    # a library with PTX, no fatbin and an unmarked module is one the pass did not run on)
    if ptx and not fbs and not all(data.startswith(KEPT_HEADER, s) for s, _e in ptx):
        errors.append(f"no fatbin embedded beside {len(ptx)} PTX module(s)")
    if any(k != _FATBIN_KIND_ELF for k in kinds):
        errors.append(f"a fatbin carries a non-ELF image (kinds {kinds}); PTX inside a fatbin is JIT too")
    if arch and any(a != arch for a in arches):
        errors.append(f"fatbin architecture(s) {arches}, the set is {arch}")
    return {"ptx_modules": len(ptx), "jit_invariant_ptx": len(ptx) - len(loose), "fatbins": len(fbs),
            "arches": arches, "errors": errors, "device_code": "NONE" if not ptx and not fbs else "present"}


def set_errors(rows, set_name):
    """THE SET HOLDS ITS MACHINE CODE: `rows` is {library name: audit_bytes row} of every library of one `identical`
    native set (a front and its units). A set in which no library embeds a fatbin is refused, naming it: each library
    alone may be host-only, the set never is (a pass that ran on nothing, or a set packed without its device units)."""
    if sum(r.get("fatbins", 0) for r in rows.values()) == 0:
        return [f"the set {set_name} embeds no fatbin in any of its {len(rows)} libraries"]
    return []


def audit_file(path, arch=None):
    """audit_bytes of one library on disk."""
    return audit_bytes(Path(path).read_bytes(), arch)


# ------------------------------------------------------------------ the pinned tools
CUDA_TOOLS_VERSION = "12.5.82"
CUDA_TOOLS_SHA256 = "ded05fe3c8d075c6c1bf892005d3c50bde3eceaa049b879fcdff6158e068e3be"
CUDA_TOOLS_URL = ("https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/"
                  "cuda_nvcc-linux-x86_64-%s-archive.tar.xz" % CUDA_TOOLS_VERSION)


def fetch_tools(directory):
    """(ptxas, fatbinary) of the pinned CUDA tools in `directory`, fetched and sha256-checked when absent (the old
    build_sets.sh: curl, sha256sum -c, tar of */bin/ptxas and */bin/fatbinary); raises with the refusal text."""
    import tarfile
    import urllib.request
    directory = Path(directory)
    ptxas, fatbinary = directory / "bin" / "ptxas", directory / "bin" / "fatbinary"
    if not (os.access(ptxas, os.X_OK) and os.access(fatbinary, os.X_OK)):
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / "nvcc.tar.xz"
        last = None
        for _attempt in range(3):  # --retry 3, as the old curl
            try:
                urllib.request.urlretrieve(CUDA_TOOLS_URL, archive)
                last = None
                break
            except OSError as exc:
                last = exc
        if last is not None:
            raise RuntimeError("could not download the pinned CUDA tools (%s): %s" % (CUDA_TOOLS_URL, last))
        if hashlib.sha256(archive.read_bytes()).hexdigest() != CUDA_TOOLS_SHA256:
            raise RuntimeError("%s does not have the pinned sha256" % CUDA_TOOLS_URL)
        with tarfile.open(archive, "r:xz") as tar:
            members = [m for m in tar.getmembers() if m.isfile() and m.name.split("/", 1)[-1] in
                       ("bin/ptxas", "bin/fatbinary")]
            if len(members) != 2:
                raise RuntimeError("the CUDA tools archive has no bin/ptxas + bin/fatbinary")
            for m in members:
                m.name = m.name.split("/", 1)[-1]  # --strip-components=1
                tar.extract(m, directory)
        archive.unlink()
    if ("V" + CUDA_TOOLS_VERSION) not in subprocess.run([str(ptxas), "--version"], capture_output=True, text=True).stdout:
        raise RuntimeError("%s is not ptxas V%s" % (ptxas, CUDA_TOOLS_VERSION))
    return str(ptxas), str(fatbinary)


def default_tools_dir():
    """MOJOLEARN_CUDA_TOOLS_DIR, else ~/.cache/mojolearn/cuda-tools-<version> (a cache: kept across builds)."""
    return os.environ.get("MOJOLEARN_CUDA_TOOLS_DIR") or str(
        Path.home() / ".cache" / "mojolearn" / ("cuda-tools-" + CUDA_TOOLS_VERSION))


def pinned(target, mode):
    """True for the builds this pass owns: an `identical` NATIVE NVIDIA library, one whose device code is `cubin` in
    the one list of targets (tools/ops/release_targets.py: sm_89; an NVIDIA target that is not in the list, built by
    hand, is native too, as before). The PTX targets (sm_80, sm_75; docs/NVIDIA_PTX_IDENTITY.md) ship the `.rn`-pinned
    PTX the driver compiles, as the old build's PTX set did."""
    return mode == "identical" and str(target).startswith("sm_") and release_targets.device_code(str(target)) == "cubin"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("tools", "patch", "audit"))
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--dir", default=None, help="tools: where the pinned CUDA tools are kept (default: a cache)")
    ap.add_argument("--ptxas", default=os.environ.get("MOJOLEARN_PTXAS", "ptxas"))
    ap.add_argument("--fatbinary", default=os.environ.get("MOJOLEARN_FATBINARY", "fatbinary"))
    ap.add_argument("--objdump", default=shutil.which("objdump"),
                    help="cross-checks every repointed lea (default: objdump on PATH; required)")
    ap.add_argument("--arch", help="the library's architecture; every module must target it")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--diagnostics-dir", type=Path,
                    help="retain failed assembler inputs, exit codes and complete tool output")
    ap.add_argument("--retention-dir", type=Path,
                    help="retain/reuse exact successful module inputs, cubins, fatbins and tool receipts")
    a = ap.parse_args()
    if a.mode == "tools":
        directory = a.dir or default_tools_dir()
        try:
            fetch_tools(directory)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            print("REFUSING: %s" % exc, file=sys.stderr)
            return 2
        print(directory)
        return 0
    if a.mode == "patch":
        if not a.objdump:
            print("REFUSING: no objdump to cross-check the repointed references", file=sys.stderr)
            return 2
        print(json.dumps({"ptxas": tool_version(a.ptxas), "fatbinary": tool_version(a.fatbinary),
                          "ptxas_flags": PTXAS_FLAGS, "fatbinary_flags": FATBIN_FLAGS}))
        rows = patch_files(a.paths, a.ptxas, a.fatbinary, a.jobs, a.arch, a.objdump, a.diagnostics_dir, a.retention_dir)
        for r in rows:
            print(json.dumps(r))
        return int(any(not u["jit_invariant"] for r in rows for u in r["unplaced"]))
    # the libraries named are one set (capi_build.sh: the single library): each audited, then the set's machine code
    rc, rows = 0, {}
    for p in a.paths:
        r = audit_file(p, a.arch)
        rows[Path(p).name] = r
        print(json.dumps(dict(r, file=str(p))))
        rc |= bool(r["errors"])
    for e in set_errors(rows, a.arch or "named") if rows else ():
        print(json.dumps({"set": a.arch, "files": sorted(rows), "errors": [e]}))
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
