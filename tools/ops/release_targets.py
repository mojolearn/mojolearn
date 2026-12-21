#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE'S GPU TARGETS: the one list (2026-12-20; Andrew: "investigate what we need to do to support more
devices? how can we do that without our wheel size exploding?" and "WE ONLY VERIFY NVIDIA ONCE NO MATTER HOW MANY
DEVICES WE SUPPORT and same for AMD.").

Every tool that needs to know which GPU libraries a release builds, which wheel carries each, what form their device
code has, and which ONE library of a vendor the release's verification runs, reads it here:

    TARGETS      one row per GPU target: its platform, its vendor word (cuda, hip, metal: the word of columns.json and of
                 the selector, adapters/select/mojolearn_select.c), the modes the release builds it in, and the form of
                 its device code (DEVICE CODE below). ADDING A GPU ARCHITECTURE IS ADDING A ROW HERE.
    VERIFY       vendor word -> the ONE target whose `identical` library the release's verification runs (AGENTS.md
                 "One verification per vendor, however many devices it supports"). A row added to TARGETS adds no
                 verification, no column and no box: the verify columns are computed from VERIFY alone.
                 WHAT LETS ONE STAND FOR ALL (audit w521a): every other NVIDIA `identical` library must be the SAME
                 DEVICE PROGRAM as the verified one, unit for unit, read from the bytes at pack and at the audit
                 (tools/ops/capi_wheel.py same_program_problems; tools/ops/ptx_contract.py program_digest). A row whose
                 kernels differ from the verified library's fails the pack: it never ships unverified. AMD has no
                 such text to compare: a second AMD row needs its own proof first (it has one row today).
    GATE         vendor word -> the target of the GPU the release's gate machine has (the library the installed package
                 must choose there with no MOJOLEARN_LIB_NAME: the gate's import check) and the target of the vendor's
                 one `fast` library the fast checks run beside.
    PROJECT      (platform, vendor word) -> the PyPI project whose wheel carries that vendor's libraries.
    CPU_COLUMNS  column word -> the platform and architecture of the CPU (host) library that column verifies, and where
                 it runs (AGENTS.md "Two CPU architectures at the release", Andrew 2026-12-21: "adding an Apple Arm CPU
                 verification run alongside the existing x86 CPU run at release time. Both should compare against the
                 same references"). `cpu` is the x86-64 Linux host library on the release's CPU box, the column the
                 references are recorded from (REFERENCE_COLUMN); `cpu-arm64-macos` is the macOS package's host library
                 on a free GitHub Apple Arm runner, checked against the SAME references and recording none. ADDING A CPU
                 COLUMN IS ADDING A ROW HERE: every reader of the release's columns (release_columns) takes it; a row
                 whose `runs` is "github" is run by the release step cpu-runners and .github/workflows/cpu-column.yml.
                 Every table for a person names each CPU column's machine (column_machine: x86-64 Linux, Arm macOS).

DEVICE CODE (the "code" of a row; written into each library's row of columns.json, where the selector reads it):
    ptx        NVIDIA PTX text, pinned (`.rn`) in `identical`; the DRIVER compiles it for the card it is on. A PTX
               library built for `.target sm_NN` serves every NVIDIA card of that compute capability OR NEWER, so the
               selector takes, for a card with no library of its own target, the PTX library of the highest target at
               or below the card's capability.
    cubin      NVIDIA machine code made at build time by the pinned ptxas (tools/ops/cubin_contract.py): it serves the
               cards of exactly its target.
    hip        AMD code objects: they serve the cards of exactly their target (AMD has nothing like PTX).
    metallib   Apple Metal libraries: every Apple silicon GPU.

WHY THESE ROWS (the numbers and the reasoning: docs/plans/WHEEL_SIZE_AND_DEVICES_2026-12-20.md):
    sm_75   PTX. Turing (T4, RTX 20, GTX 16) is below sm_80's PTX. In the NVIDIA wheel's one xz archive a second PTX
            set costs almost nothing: its host code is the sm_80 set's and its PTX text differs in little but the
            `.target` line.
    sm_80   PTX: every NVIDIA card of compute capability 8.0 or newer (Ampere, Ada, Hopper, Blackwell). NVIDIA's
            verified library, because it is the one most NVIDIA cards run (Andrew, 2026-11-05).
    sm_89   cubin, `identical` only: Ada cards load machine code made by the pinned ptxas; `fast` on every NVIDIA card
            is a PTX library (measured 2026-12-16: the sm_89 fast set was the sm_80 one's PTX module for module).
    gfx942  MI300X / MI300A.
A target of another vendor family, or one the pinned Mojo toolchain cannot build, is not worked around (AGENTS.md
"Wait for Mojo and Modular"): the plan file lists what each needs.

    release_targets.py list [--platform linux|macos] [--host]   the targets, comma-separated (--host: `host` first)
    release_targets.py modes TARGET                             the modes TARGET is built in, comma-separated
    release_targets.py code TARGET                              the form of TARGET's device code
    release_targets.py verify VENDOR                            the library the release verifies for VENDOR
    release_targets.py verify-target VENDOR                     that library's target
    release_targets.py fast-gate                                the target of each rented vendor's one fast library
    release_targets.py columns                                  the release's verify columns, comma-separated
    release_targets.py table                                    every row, for a person

WHY A FILE OF ITS OWN, AND NOT IN ANY BUILD KEY: the list decides WHICH libraries exist, never a byte of one. Adding a
row must rebuild and re-verify nothing that already exists, so no key hashes this file. The one fact here that decides
a library's bytes, the form of a target's device code, is keyed by its VALUE for that target (tools/ops/capi_split.py
`verify_keys` and tools/ops/core_reach.py `build_common`: "code"), so changing sm_89 from cubin to ptx moves sm_89's
keys and no other target's.

Pure data and pure functions, standard library only; serial by nature (a table of a few rows).
"""
import sys

#: THE ONE LIST of GPU targets. Order: the order of build, of columns and of every printed list.
TARGETS = (
    {"target": "metal", "platform": "macos", "vendor": "metal", "modes": ("identical", "fast"), "code": "metallib"},
    {"target": "sm_75", "platform": "linux", "vendor": "cuda", "modes": ("identical", "fast"), "code": "ptx"},
    {"target": "sm_80", "platform": "linux", "vendor": "cuda", "modes": ("identical", "fast"), "code": "ptx"},
    {"target": "sm_89", "platform": "linux", "vendor": "cuda", "modes": ("identical",), "code": "cubin"},
    {"target": "gfx942", "platform": "linux", "vendor": "hip", "modes": ("identical", "fast"), "code": "hip"},
)
#: THE ONE VERIFICATION OF EACH VENDOR: vendor word -> the target whose `identical` library the release verifies.
VERIFY = {"metal": "metal", "cuda": "sm_80", "hip": "gfx942"}
#: THE GATE MACHINE OF EACH RENTED VENDOR: the target of its GPU (the L40S is sm_89, the MI300X gfx942) and the target of
#: the vendor's one `fast` library the fast checks run beside.
GATE = {"cuda": {"device": "sm_89", "fast": "sm_80"}, "hip": {"device": "gfx942", "fast": "gfx942"}}
#: the PyPI project whose wheel carries a vendor's libraries
PROJECT = {("macos", "metal"): "mojolearn", ("linux", "cuda"): "mojolearn-nvidia", ("linux", "hip"): "mojolearn-amd"}
#: the forms of device code (DEVICE CODE, the module note) and the vendor each belongs to
CODES = {"ptx": "cuda", "cubin": "cuda", "hip": "hip", "metallib": "metal"}
MODES = ("identical", "fast")
#: THE CPU COLUMNS of the release's verification (CPU_COLUMNS, the module note), in column order. Each runs the host
#: library `mojolearn_core` of its platform's wheel. `runs`: "box" (the release's CPU box, step build-linux) or
#: "github" (a free GitHub runner, step cpu-runners: the runner label is the one of the wheel's platform tag floor,
#: tools/ops/release_channels.py macos_runners). `arch` is what `uname -m` says on that machine (the step refuses a
#: run whose machine says another). A Linux arm64 column would be a row {"platform": "linux", "arch": "aarch64",
#: "runs": "github"} once a Linux arm64 CPU library ships (none does today).
CPU_COLUMNS = {
    "cpu": {"platform": "linux", "arch": "x86_64", "runs": "box"},
    "cpu-arm64-macos": {"platform": "macos", "arch": "arm64", "runs": "github"},
}
#: the CPU column the references are recorded from (tools/ops/gen_verify_table.py --record); every other column, the
#: other CPU columns included, is checked against them and records none
REFERENCE_COLUMN = "cpu"

_BY_TARGET = {row["target"]: row for row in TARGETS}


def problems(targets=None, verify=None, gate=None, cpu_columns=None):
    """What is wrong with the list itself (a list of strings; empty when it is consistent): the checks a person adding
    a row would otherwise learn from a failed build. The arguments stand for TARGETS, VERIFY, GATE and CPU_COLUMNS (the
    tests plant a wrong row with them)."""
    targets = TARGETS if targets is None else targets
    verify = VERIFY if verify is None else verify
    gate = GATE if gate is None else gate
    cpu_columns = CPU_COLUMNS if cpu_columns is None else cpu_columns
    by_target = {row["target"]: row for row in targets}
    prefixes = {"cuda": "sm_", "hip": "gfx", "metal": "metal"}
    out, seen = [], set()
    for row in targets:
        t = row["target"]
        if t in seen:
            out.append("%s is listed twice" % t)
        seen.add(t)
        if row["platform"] not in ("linux", "macos"):
            out.append("%s: platform %r" % (t, row["platform"]))
        if CODES.get(row["code"]) != row["vendor"]:
            out.append("%s: device code %r is not a form of vendor %r" % (t, row["code"], row["vendor"]))
        if not row["modes"] or set(row["modes"]) - set(MODES) or "identical" not in row["modes"]:
            out.append("%s: modes %r (identical, or identical and fast)" % (t, row["modes"]))
        if (row["platform"], row["vendor"]) not in PROJECT:
            out.append("%s: no project carries %s on %s" % (t, row["vendor"], row["platform"]))
        prefix = prefixes.get(row["vendor"])
        if prefix is None or not t.startswith(prefix):
            out.append("%s: a %s target is named %s..." % (t, row["vendor"], prefix or "?"))
    vendors_listed = {row["vendor"] for row in targets}
    for vendor in sorted(vendors_listed):
        t = verify.get(vendor)
        if t is None:
            out.append("vendor %s has no verify target (VERIFY)" % vendor)
        elif t not in by_target or by_target[t]["vendor"] != vendor:
            out.append("VERIFY names %s for %s, which is no %s target of the list" % (t, vendor, vendor))
        elif "identical" not in by_target[t]["modes"]:
            out.append("VERIFY names %s for %s, which is not built in identical" % (t, vendor))
    for vendor in sorted(set(verify) - vendors_listed):
        out.append("VERIFY names the vendor %s, which has no target" % vendor)
    for vendor, words in sorted(gate.items()):
        for what in ("device", "fast"):
            t = words.get(what)
            if t not in by_target or by_target[t]["vendor"] != vendor:
                out.append("GATE %s %s names %s, which is no %s target of the list" % (vendor, what, t, vendor))
        if words.get("fast") in by_target and "fast" not in by_target[words["fast"]]["modes"]:
            out.append("GATE %s fast names %s, which is not built in fast" % (vendor, words["fast"]))
    # THE CPU COLUMNS: the reference column is one of them, on the CPU box; each word names its CPU, architecture and
    # system (cpu-<arch>-<system>) but the reference column's own `cpu`; no word is also a vendor's
    ref = cpu_columns.get(REFERENCE_COLUMN)
    if not ref or ref.get("runs") != "box":
        out.append("CPU_COLUMNS has no reference column %r run on the CPU box" % REFERENCE_COLUMN)
    for word, row in cpu_columns.items():
        if word in vendors_listed or word in verify:
            out.append("CPU column %s is also a vendor's word" % word)
        if row.get("platform") not in ("linux", "macos"):
            out.append("CPU column %s: platform %r" % (word, row.get("platform")))
        if row.get("runs") not in ("box", "github"):
            out.append("CPU column %s: runs %r (box or github)" % (word, row.get("runs")))
        if not row.get("arch"):
            out.append("CPU column %s: no arch" % word)
        if word != REFERENCE_COLUMN and word != "cpu-%s-%s" % (row.get("arch"), row.get("platform")):
            out.append("CPU column %s: its word must be cpu-%s-%s (the CPU, its architecture, its system)" % (
                word, row.get("arch"), row.get("platform")))
    return out


def row_of(target):
    """The row of TARGET; KeyError naming this file for a target that is not in the list."""
    try:
        return _BY_TARGET[target]
    except KeyError:
        raise KeyError("%s is not a GPU target of the release (tools/ops/release_targets.py TARGETS: %s)"
                       % (target, ", ".join(_BY_TARGET))) from None


def targets(platform=None):
    """The GPU targets (of PLATFORM when given), in list order."""
    return tuple(row["target"] for row in TARGETS if platform is None or row["platform"] == platform)


def platform_of(target):
    return row_of(target)["platform"]


def vendor_of(target):
    """The vendor word of TARGET (cuda, hip, metal)."""
    return row_of(target)["vendor"]


def modes_of(target):
    """The modes the release builds TARGET in."""
    return tuple(row_of(target)["modes"])


def device_code(target):
    """The form of TARGET's device code (DEVICE CODE, the module note). A target that is not in the list (a build by
    hand of another architecture) reads as the build always treated it: an NVIDIA one as a native set (cubin), an AMD
    one as hip, `metal` as metallib; the CPU column (`host`) and anything else has none ("none")."""
    row = _BY_TARGET.get(target)
    if row is not None:
        return row["code"]
    text = str(target)
    return ("cubin" if text.startswith("sm_") else "hip" if text.startswith("gfx")
            else "metallib" if text == "metal" else "none")


def vendors(platform=None):
    """The vendor words with a target (of PLATFORM when given), in list order."""
    out = []
    for row in TARGETS:
        if (platform is None or row["platform"] == platform) and row["vendor"] not in out:
            out.append(row["vendor"])
    return tuple(out)


def vendor_targets(platform, vendor):
    """The targets of VENDOR on PLATFORM, in list order."""
    return tuple(row["target"] for row in TARGETS if row["platform"] == platform and row["vendor"] == vendor)


def release_libraries(platform, modes=MODES):
    """[(target, mode)] of the GPU libraries a release of PLATFORM builds and ships, in the MODES asked."""
    return [(row["target"], m) for row in TARGETS if row["platform"] == platform for m in row["modes"] if m in modes]


def library(target, mode="identical"):
    """The core library's name of (TARGET, MODE): mojolearn_core_<target>_<mode> (host: mojolearn_core)."""
    return "mojolearn_core" if target == "host" else "mojolearn_core_%s_%s" % (target, mode)


def verify_target(vendor):
    """THE ONE VERIFICATION OF A VENDOR: the target whose `identical` library the release verifies (VERIFY)."""
    return VERIFY[vendor]


def verify_library(vendor):
    return library(VERIFY[vendor], "identical")


def verify_columns():
    """{column word: (target, library)} of the columns tools/release_core_columns.py's doors run (the box's column job,
    the by-hand `record`): the reference CPU column (REFERENCE_COLUMN `cpu`, the x86-64 Linux host library) and one word
    per vendor, the vendor's word, with its ONE library. However many rows TARGETS holds, this has one entry a vendor.
    The release's verification is release_columns(): these and the other CPU columns. (Audit w525a: the Arm column is
    not added HERE because every byte of tools/release_core_columns.py, which builds its COLUMNS from this, is in every
    column's carry key, base.py COLUMN_RUNNER; a word it did not know would have needed an edit there, and every column
    would have run again for it.)"""
    out = {REFERENCE_COLUMN: ("host", library("host"))}
    for vendor in vendors():
        out[vendor] = (VERIFY[vendor], verify_library(vendor))
    return out


def release_columns():
    """{column word: (target, library)} of THE RELEASE'S VERIFICATION, every column admitted together: the CPU columns
    (CPU_COLUMNS, in column order: `cpu`, the x86-64 Linux host library; `cpu-arm64-macos`, the macOS package's host
    library on Apple Arm; each `host`, `mojolearn_core`), then one word per vendor with its ONE library
    (verify_columns)."""
    out = {word: ("host", library("host")) for word in CPU_COLUMNS}
    out.update((w, v) for w, v in verify_columns().items() if w not in out)
    return out


def column_machine(word):
    """The machine a CPU column runs on, in words for a person (every table that lists the columns says it): "x86-64
    Linux", "Arm macOS". "" for a GPU column (its vendor's word says it)."""
    row = CPU_COLUMNS.get(word)
    if not row:
        return ""
    arch = {"x86_64": "x86-64", "arm64": "Arm", "aarch64": "Arm"}.get(row["arch"], row["arch"])
    return "%s %s" % (arch, {"linux": "Linux", "macos": "macOS"}.get(row["platform"], row["platform"]))


def is_cpu_column(word):
    """True for a CPU column's word (CPU_COLUMNS): its evidence document is of the host library (device_code 1)."""
    return word in CPU_COLUMNS


def column_platform(word):
    """The platform whose wheels hold the library column WORD verifies: a CPU column's own (CPU_COLUMNS), a vendor's
    that of its verified target (metal: macos; cuda, hip: linux). KeyError for another word."""
    if word in CPU_COLUMNS:
        return CPU_COLUMNS[word]["platform"]
    return platform_of(VERIFY[word])


def runner_columns():
    """The CPU columns run on a free GitHub runner (CPU_COLUMNS `runs` github), in column order: the step cpu-runners
    runs each with .github/workflows/cpu-column.yml."""
    return tuple(w for w, row in CPU_COLUMNS.items() if row.get("runs") == "github")


def gate_libraries(vendor):
    """The libraries the release's gate machine of VENDOR loads, in this order: the `identical` library of its own GPU
    (FIRST: the one the installed package must choose there with no MOJOLEARN_LIB_NAME), the vendor's verified library
    when it is another, and LAST the vendor's one `fast` library (the fast checks run beside it). Its length does not
    grow with TARGETS."""
    gate = GATE[vendor]
    out = [library(gate["device"], "identical")]
    if verify_library(vendor) not in out:
        out.append(verify_library(vendor))
    out.append(library(gate["fast"], "fast"))
    return tuple(out)


def fast_gate_targets(platform="linux"):
    """The target of each rented vendor's one `fast` library (the fast checks' programs are built for these)."""
    return tuple(GATE[v]["fast"] for v in vendors(platform) if v in GATE)


def project_of(platform, vendor):
    return PROJECT[(platform, vendor)]


def table():
    lines = ["%-8s %-6s %-6s %-9s %-16s %-17s %s" % ("target", "os", "vendor", "code", "modes", "project", "role")]
    for row in TARGETS:
        role = []
        if VERIFY.get(row["vendor"]) == row["target"]:
            role.append("the vendor's ONE verified library")
        if GATE.get(row["vendor"], {}).get("device") == row["target"]:
            role.append("the gate machine's GPU")
        if GATE.get(row["vendor"], {}).get("fast") == row["target"]:
            role.append("the fast checks' library")
        lines.append("%-8s %-6s %-6s %-9s %-16s %-17s %s" % (
            row["target"], row["platform"], row["vendor"], row["code"], ",".join(row["modes"]),
            PROJECT[(row["platform"], row["vendor"])], "; ".join(role)))
    lines.append("")
    lines.append("%-16s %-13s %-7s %s" % ("cpu column", "machine", "arch", "runs on"))
    for word, row in CPU_COLUMNS.items():
        lines.append("%-16s %-13s %-7s %s%s" % (word, column_machine(word), row["arch"], {
            "box": "the release's CPU box", "github": "a free GitHub runner"}.get(row["runs"], row["runs"]),
            "; the references are recorded from it" if word == REFERENCE_COLUMN else "; checked against them"))
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    bad = problems()
    if bad:
        for p in bad:
            print("release_targets: " + p, file=sys.stderr)
        return 2
    if not argv:
        print(__doc__.split("\n\n")[0])
        return 2
    command, rest = argv[0], argv[1:]
    try:
        if command == "list":
            platform, host = None, False
            it = iter(rest)
            for a in it:
                if a == "--platform":
                    platform = next(it, None)
                elif a == "--host":
                    host = True
                else:
                    raise SystemExit("release_targets list: unknown argument %r" % a)
            print(",".join((("host",) if host else ()) + targets(platform)))
        elif command == "modes" and len(rest) == 1:
            print("identical" if rest[0] == "host" else ",".join(modes_of(rest[0])))
        elif command == "code" and len(rest) == 1:
            print(row_of(rest[0])["code"])
        elif command == "verify" and len(rest) == 1:
            print(verify_library(rest[0]))
        elif command == "verify-target" and len(rest) == 1:
            print(verify_target(rest[0]))
        elif command == "fast-gate" and not rest:
            print(",".join(fast_gate_targets("linux")))
        elif command == "columns" and not rest:
            print(",".join(release_columns()))
        elif command == "table" and not rest:
            print(table())
        else:
            print("usage: release_targets.py list [--platform P] [--host] | modes TARGET | code TARGET | "
                  "verify VENDOR | verify-target VENDOR | fast-gate | columns | table", file=sys.stderr)
            return 2
    except KeyError as e:
        print("release_targets: %s" % (e.args[0] if e.args else e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
