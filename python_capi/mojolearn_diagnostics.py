# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`mojolearn doctor` and `mojolearn bug-report`: the installation diagnostics of the Python adapter; and `mojolearn
unpack`, which unpacks the packed GPU libraries ahead of their first use (mojolearn/_packed.py). Every other `mojolearn`
command (search, describe, verify, ...) is the native command line's, the program lib/mojolearn (`command_native`).

What an installation is and whether its core library loads. Moved from the old package's console script
(bindings/mojolearn_diagnostics.py, last held at 78147d0095) by lane old-python-core, 2026-12-08: the old one read the
old package's per-family extension sets and tiers; this one reads the adapter's core library and asks the CORE what it
is (`verification.env`, core/verify_commands_entry.mojo), so nothing about the library is decided here.

It lives OUTSIDE the package on purpose: importing the package loads the core library, and a diagnostic that cannot
run when that load fails is not a diagnostic for the failure users most often meet. Everything that loads the library
runs in a child process (the import probe); this module imports nothing of the package.

Privacy: an allowlist. Paths the caller chose (MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR) are reported as set or
not, never their value; the probe keeps the exception class, never a loader message (they carry home paths).

The probes (the import probe, the GPU utilities, `mojo --version`) are independent: they run side by side, one
thread each, so the command waits for the slowest probe, not their sum.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _datetime
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = 2
# the importable names of the adapter package, in the order looked for: `mojolearn` as the wheels install it
# (tools/ops/capi_wheel.py IMPORT), `mojolearn_capi` in a checkout (python_capi/ on the path). Only `mojolearn_capi`
# was looked for, so on an installed wheel the import probe always failed and no library file was listed.
PACKAGES = ("mojolearn", "mojolearn_capi")


def _package() -> tuple[str, Any]:
    """(importable name, spec) of the installed adapter package, found without running its __init__ (no library is
    loaded); (PACKAGES[0], None) when there is none."""
    for name in PACKAGES:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is not None and spec.submodule_search_locations:
            return name, spec
    return PACKAGES[0], None
# values safe to report: names, never paths
SAFE_ENVIRONMENT_KEYS = ("MOJOLEARN_LIB_NAME", "PYTHONHASHSEED")
# paths the caller chose: set or not, never the value (a username or home directory is exactly what is omitted)
PRESENCE_ONLY_ENVIRONMENT_KEYS = ("MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR")
RELEVANT_DISTRIBUTIONS = ("mojolearn", "mojolearn-capi", "mojolearn-nvidia", "mojolearn-amd", "numpy", "mojo", "max")
COMMAND_TIMEOUT_SECONDS = 12
_LIBRARY_SUFFIXES = (".so", ".dylib", ".dll")


def _run(command: Sequence[str]) -> dict[str, Any]:
    executable = shutil.which(command[0])
    if executable is None:
        return {"available": False}
    try:
        completed = subprocess.run([executable, *command[1:]], check=False, capture_output=True, text=True,
                                   timeout=COMMAND_TIMEOUT_SECONDS, env=os.environ.copy())
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": True, "error": type(exc).__name__}
    return {"available": True, "returncode": completed.returncode, "stdout": completed.stdout.strip()[:12000],
            "stderr": completed.stderr.strip()[:4000]}


def _distribution_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in RELEVANT_DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _library_files() -> dict[str, Any]:
    """The core libraries the package ships in its lib/ directory: names and sizes, never paths. Found with
    importlib.util.find_spec, which locates the package without running its __init__ (no library is loaded)."""
    _name, spec = _package()
    if spec is None:
        return {"package_found": False, "files": []}
    files = []
    for location in spec.submodule_search_locations:
        lib = Path(location) / "lib"
        if not lib.is_dir():
            continue
        for path in sorted(lib.iterdir()):
            # the libraries, and a vendor's archive of packed sets (libmojolearn_sets_<vendor>.tar.xz: _packed.py)
            if path.is_file() and (path.suffix in _LIBRARY_SUFFIXES or path.name.endswith(".tar.xz")):
                files.append({"name": path.name, "size": path.stat().st_size})
    return {"package_found": True, "files": files}


def _gpu_facts() -> dict[str, Any]:
    """The GPU utilities' own answers, each probe in its own thread. A utility's presence is not evidence that this
    installation's library runs on that GPU: the import probe says what loaded."""
    probes = {"nvidia": ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                         "--format=csv,noheader"],
              "rocm": ["rocm-smi", "--showproductname", "--showdriverversion"],
              "amd_smi": ["amd-smi", "static", "--asic", "--driver"]}
    if platform.system() == "Darwin":
        # system_profiler's hardware JSON also holds the serial, hardware UUID and provisioning UDID: only these
        probes.update({"apple_model": ["sysctl", "-n", "hw.model"],
                       "apple_chip": ["sysctl", "-n", "machdep.cpu.brand_string"],
                       "apple_cpu_count": ["sysctl", "-n", "hw.ncpu"],
                       "apple_memory_bytes": ["sysctl", "-n", "hw.memsize"],
                       "apple_macos": ["sw_vers", "-productVersion"]})
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(probes)) as pool:
        answers = dict(zip(probes, pool.map(_run, probes.values())))
    facts: dict[str, Any] = {"nvidia": answers["nvidia"]}
    facts["amd"] = answers["rocm"] if answers["rocm"].get("available") else answers["amd_smi"]
    if platform.system() == "Darwin":
        facts["apple"] = {k[len("apple_"):]: v for k, v in answers.items() if k.startswith("apple_")}
    return facts


def _import_probe() -> dict[str, Any]:
    """Load the package in a child process and ask the CORE what it is: its version, its column (device, vendor,
    numeric mode, library name) and the core's own description (`verification.env`). The child prints one JSON line."""
    code = textwrap.dedent(
        """
        import json, sys
        try:
            import %s as m
        except BaseException as exc:
            print(json.dumps({"ok": False, "type": type(exc).__name__}))
            raise SystemExit(1)
        out = {"ok": True, "version": getattr(m, "__version__", None)}
        for key, read in (("core_version", lambda: m.core_version()), ("column", lambda: m.column()),
                          ("env", lambda: m.verification.env())):
            try:
                out[key] = read()
            except BaseException as exc:
                out[key] = "unreadable: " + type(exc).__name__
        env = out.get("env")
        if isinstance(env, (str, bytes, bytearray)):
            try:
                env = json.loads(env)
            except ValueError:
                env = "unreadable: not JSON"
        if isinstance(env, dict):
            out["env"] = {"lines": env.get("lines"), "exit": env.get("exit")}
        print(json.dumps(out, default=str))
        """ % _package()[0])
    raw = _run([sys.executable, "-c", code])
    result: dict[str, Any] = {"available": raw.get("available", False), "returncode": raw.get("returncode")}
    # a loader message carries absolute installation and home paths: keep the class, never the message or stderr
    stdout = raw.get("stdout", "")
    if stdout:
        try:
            payload = json.loads(stdout.splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            result["result"] = {"ok": False, "type": "UnparsedProbeFailure"}
        else:
            result["result"] = {key: payload[key] for key in ("ok", "type", "version", "core_version", "column", "env")
                                if key in payload}
    elif raw.get("error"):
        result["result"] = {"ok": False, "type": raw["error"]}
    return result


def _support_classification(probe: dict[str, Any]) -> dict[str, str]:
    """A published wheel platform is one fact, a library that loaded another."""
    system = platform.system()
    machine = platform.machine().lower()
    wheel_platform = {("Darwin", "arm64"): "macOS arm64", ("Linux", "x86_64"): "Linux x86-64"}.get((system, machine))
    if wheel_platform is None:
        return {"level": "compatibility-report",
                "reason": "no published wheel platform matches this OS and architecture; consult the release support "
                          "matrix for source builds"}
    result = probe.get("result", {})
    if probe.get("returncode") != 0 or not result.get("ok"):
        return {"level": "load-failed",
                "reason": f"{wheel_platform} wheels are published, but this installation's core library did not load "
                          "in the import probe; check MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR, MOJOLEARN_LIB_NAME "
                          "and the driver / runtime requirements"}
    column = result.get("column")
    vendor = column.get("vendor") if isinstance(column, dict) else None
    backend = {"cuda": "NVIDIA CUDA", "hip": "AMD HIP", "metal": "Apple Metal", "cpu": "CPU"}.get(vendor)
    if backend is None:
        return {"level": "backend-unconfirmed",
                "reason": f"{wheel_platform} wheels are published and the core library loads, but its column could "
                          "not be read"}
    return {"level": "imported",
            "reason": f"{wheel_platform} wheels are published; the {backend} core library loaded. A load does not "
                      "certify every algorithm or numerical result; run verify for the selected checks"}


def collect_diagnostics() -> dict[str, Any]:
    # the import probe and `mojo --version` run beside the GPU probes (independent child processes)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        probe_f = pool.submit(_import_probe)
        mojo_f = pool.submit(_run, ["mojo", "--version"])
        gpu_f = pool.submit(_gpu_facts)
        probe, mojo, gpu = probe_f.result(), mojo_f.result(), gpu_f.result()
    return {
        "schema_version": SCHEMA_VERSION,
        "recorded_at_utc": _datetime.datetime.now(_datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                     "python_implementation": platform.python_implementation(),
                     "python_version": platform.python_version()},
        "environment": dict({k: os.environ[k] for k in SAFE_ENVIRONMENT_KEYS if k in os.environ},
                            **{k + "_set": True for k in PRESENCE_ONLY_ENVIRONMENT_KEYS
                               if os.environ.get(k, "").strip()}),
        "distributions": _distribution_versions(),
        "library_files": _library_files(),
        "gpu": gpu,
        "support": _support_classification(probe),
        "mojo_version": mojo,
        "import_probe": probe,
        "privacy": {"policy": "allowlist",
                    "omitted": ["username", "home_directory", "working_directory", "network_configuration",
                                "arbitrary_environment_variables", "credentials", "library_paths"]},
    }


def _summary(report: dict[str, Any]) -> str:
    versions = report["distributions"]
    support = report["support"]
    probe = report["import_probe"]
    result = probe.get("result", {})
    column = result.get("column") if isinstance(result.get("column"), dict) else {}
    files = report["library_files"]
    lines = [
        "Mojolearn doctor",
        f"recorded: {report['recorded_at_utc']}",
        "platform: {system} {release} {machine}".format(**report["platform"]),
        f"python: {report['platform']['python_version']}",
    ]
    lines += [f"{name}: {versions.get(name) or 'not installed'}"
              for name in ("mojolearn", "mojolearn-capi", "mojolearn-nvidia", "mojolearn-amd")]
    lines += [
        "core libraries shipped: {}".format(", ".join(f["name"] for f in files["files"]) or
                                            ("none" if files["package_found"] else "package not found")),
        f"library requested: {report['environment'].get('MOJOLEARN_LIB_NAME', 'mojolearn_core (default: CPU, identical)')}",
        f"library loaded: {column.get('library') or 'unknown (the import probe did not report one)'}",
        f"core version: {result.get('core_version') or 'unknown'}",
        f"device: {column.get('device') or 'unknown'}",
        f"vendor: {column.get('vendor') or 'unknown'}",
        f"numeric mode: {column.get('numeric_mode') or 'unknown'}",
        f"support classification: {support['level']}",
        f"support note: {support['reason']}",
        f"import probe: {'passed' if probe.get('returncode') == 0 else 'failed'}",
    ]
    env = result.get("env")
    if isinstance(env, dict) and env.get("lines"):
        lines.append("the core's description (verification.env):")
        lines += ["  " + str(x) for x in env["lines"]]
    if not result.get("ok") and result.get("type"):
        lines.append(f"import error type: {result['type']}")
    lines.append("privacy: allowlisted facts only; review every bundle before uploading")
    return "\n".join(lines) + "\n"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def command_doctor(args: argparse.Namespace) -> int:
    report = collect_diagnostics()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_summary(report), end="")
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(output, report)
    return 0 if report["import_probe"].get("returncode") == 0 else 1


def command_bug_report(args: argparse.Namespace) -> int:
    reproducer = Path(args.reproducer).expanduser()
    if not reproducer.is_file():
        raise SystemExit(f"reproducer does not exist or is not a file: {reproducer}")
    attachments = [Path(a).expanduser() for a in (args.attach or ())]
    for attachment in attachments:
        if not attachment.is_file():
            raise SystemExit(f"attachment does not exist or is not a file: {attachment}")
    stamp = _datetime.datetime.now(_datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = Path(args.output or f"mojolearn-bug-{stamp}.zip")
    if destination.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite {destination}; pass --force")
    report = collect_diagnostics()
    with tempfile.TemporaryDirectory(prefix="mojolearn-report-") as temporary:
        root = Path(temporary) / "mojolearn-bug-report"
        root.mkdir()
        _write_json(root / "doctor.json", report)
        (root / "doctor.txt").write_text(_summary(report), encoding="utf-8")
        shutil.copyfile(reproducer, root / ("reproducer" + reproducer.suffix))
        names = []
        for index, attachment in enumerate(attachments, start=1):
            safe_name = f"attachment-{index}{attachment.suffix}"
            shutil.copyfile(attachment, root / safe_name)
            names.append(safe_name)
        _write_json(root / "manifest.json", {"schema_version": SCHEMA_VERSION,
                                             "reproducer": "reproducer" + reproducer.suffix,
                                             "attachments": names, "user_review_required": True})
        (root / "README.txt").write_text(
            "Review every file before uploading this archive. The diagnostic collector uses an allowlist, but the "
            "reproducer and attachments are user-provided and may contain private data.\n", encoding="utf-8")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.iterdir()):
                archive.write(path, path.relative_to(root.parent))
    print(f"wrote {destination}")
    print("Review the archive before attaching it to a public issue.")
    return 0


def _packed_module(package_dir: Path) -> Any:
    """The package's _packed.py, loaded by its path: importing the package would load a core library."""
    spec = importlib.util.spec_from_file_location("mojolearn_packed_sets", package_dir / "_packed.py")
    if spec is None or spec.loader is None:
        raise SystemExit("mojolearn unpack: %s has no _packed.py (an older package)" % package_dir)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command_unpack(args: argparse.Namespace) -> int:
    """Unpack the GPU libraries of the installed package ahead of their first use (container images, read-only
    installs): every packed set, or with --library the sets of the libraries named and what they need beside them;
    into the package's lib/ when it is writable, else the per-user cache; --dir (or MOJOLEARN_UNPACK_DIR) names the
    place instead, which MOJOLEARN_UNPACK_DIR must then name when the library is used. --check re-reads every unpacked
    file against its sha256."""
    _name, spec = _package()
    if spec is None:
        print("mojolearn unpack: no installed mojolearn package", file=sys.stderr)
        return 1
    package_dir = Path(list(spec.submodule_search_locations)[0])
    lib = Path(os.environ.get("MOJOLEARN_LIB_DIR") or package_dir / "lib")
    packed = _packed_module(package_dir)
    given = args.dir or os.environ.get(packed.ENV_DIR)
    try:
        rows = packed.unpack_all(str(lib), unpack_dir=given, check=args.check, libraries=args.library or None)
    except packed.PackedLibraryError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not rows:
        print("mojolearn unpack: no packed library is installed in %s" % lib)
        return 0
    bad = 0
    for archive, place, sets, problems in rows:
        print("mojolearn unpack: %s (%s) -> %s" % (archive, ", ".join(sets), place))
        for problem in problems:
            print("mojolearn unpack: %s" % problem, file=sys.stderr)
            bad += 1
    if args.dir and os.environ.get(packed.ENV_DIR) != args.dir:
        print("mojolearn unpack: set %s=%s where the library is used" % (packed.ENV_DIR, args.dir))
    return 1 if bad else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mojolearn", description="Mojolearn diagnostics and support-bundle tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser("doctor", help="inspect an installation without exposing private environment data")
    doctor.add_argument("--json", action="store_true", help="print the full JSON report")
    doctor.add_argument("--output", help="also write the JSON report to this path")
    doctor.set_defaults(handler=command_doctor)
    bug_report = subparsers.add_parser("bug-report", help="create a review-before-upload support bundle")
    bug_report.add_argument("reproducer", help="minimal reproducer file to include")
    bug_report.add_argument("--attach", action="append", help="a trace or log to include; may be repeated")
    bug_report.add_argument("--output", help="archive path (default: timestamped zip in the current directory)")
    bug_report.add_argument("--force", action="store_true", help="overwrite an existing output archive")
    bug_report.set_defaults(handler=command_bug_report)
    unpack = subparsers.add_parser("unpack", help="unpack the packed GPU libraries ahead of their first use")
    unpack.add_argument("--dir", help="unpack here (then set MOJOLEARN_UNPACK_DIR to it where the library is used)")
    unpack.add_argument("--library", action="append",
                        help="unpack only this library's files and what it needs beside it, e.g. "
                             "mojolearn_core_sm_80_identical; may be repeated (default: every packed library)")
    unpack.add_argument("--check", action="store_true", help="re-read every unpacked file against its sha256")
    unpack.set_defaults(handler=command_unpack)
    return parser


#: the commands of this module, the one list (the native command line's table reads it and each one's help below: tools/ops/
#: adapter_templates/cli_template.py); every other word is the native command line's
OWN_COMMANDS = ("doctor", "bug-report", "unpack")
#: the native command line's status for a GPU library that is still packed (src/cli/cli_args.mojo CLI_PACKED_STATUS)
PACKED_STATUS = 78


def _status(command: Sequence[str], environment: dict[str, str]) -> int:
    """Run `command` on this terminal; its exit status (128 + the signal's number when a signal ended it)."""
    code = subprocess.call(list(command), env=environment)
    return code if code >= 0 else 128 - code


def command_native(argv: Sequence[str]) -> int:
    """`mojolearn search`, `describe`, `verify`, ...: the package's native command line (lib/mojolearn, the same program
    every language's package has), run with these words. A command that needs a GPU library still packed in its archive
    unpacks it first, as importing the package does. A checkout, which has no lib/mojolearn, runs `python -m`, whose
    lines are the same."""
    name, spec = _package()
    if spec is None:
        print("mojolearn: the package is not installed for this Python", file=sys.stderr)
        return 1
    package_dir = Path(next(iter(spec.submodule_search_locations)))
    libdir = package_dir / "lib"
    program = libdir / "mojolearn"
    environment = dict(os.environ)
    if not program.is_file():
        return _status([sys.executable, "-m", name, *argv], environment)
    environment.setdefault("MOJOLEARN_MODELS_DIR", str(package_dir / "models"))
    if not environment.get("MOJOLEARN_LIB_DIR"):
        # (this script unpacks and runs the command again, so the first run gives its status and prints nothing)
        environment["MOJOLEARN_CLI_PACKED_QUIET"] = "1"
    status = _status([str(program), *argv], environment)
    if status != PACKED_STATUS or "MOJOLEARN_CLI_PACKED_QUIET" not in environment:
        return status
    del environment["MOJOLEARN_CLI_PACKED_QUIET"]
    chosen = subprocess.run([str(libdir / "mojolearn_select"), str(libdir)], check=False, capture_output=True, text=True)
    library = chosen.stdout.strip()
    if chosen.returncode != 0 or not library:
        print(chosen.stderr.strip(), file=sys.stderr)
        return 1
    print("mojolearn: unpacking %s now" % library, file=sys.stderr)
    try:
        environment["MOJOLEARN_LIB_DIR"] = str(_packed_module(package_dir).place_of(str(libdir), library))
    except ImportError as exc:  # (_packed.PackedLibraryError: its text names the place and the remedy)
        print(exc, file=sys.stderr)
        return 1
    environment["MOJOLEARN_LIB_NAME"] = library
    return _status([str(program), *argv], environment)


def main(argv: Sequence[str] | None = None) -> int:
    words = list(sys.argv[1:] if argv is None else argv)
    if words and words[0] in OWN_COMMANDS:
        args = build_parser().parse_args(words)
        return int(args.handler(args))
    if not words or words[0] in ("--help", "-h"):
        build_parser().print_help(sys.stdout if words else sys.stderr)
        print("", flush=True, file=sys.stdout if words else sys.stderr)
    return command_native(words)


if __name__ == "__main__":
    raise SystemExit(main())
