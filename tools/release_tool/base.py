# SPDX-License-Identifier: Apache-2.0
"""What every part of the release tool shares (tools/release_tool/; the command is tools/release_capi.py): the paths,
the step names, the names of the files each carried part runs with, the two exceptions a step ends with, and the small
helpers (git, run, sha256, the box jobs' tags, the version files, cargo's credential).

Every other module of the package starts with `from .base import *`, so a name defined here is one name in the whole
tool. The tests patch a name through the facade tools/release_capi.py, which sets it in every module that holds it.
Nothing here decides a step, a key or a verdict.
"""

import argparse
import concurrent.futures
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
#: the files of this package, repository-relative: what the evidence set names as the tool that made it
TOOL_FILES = ("tools/release_capi.py", "tools/release_tool/")
PY = sys.executable
EVIDENCE = Path(os.environ.get("MOJOLEARN_EVIDENCE_ROOT", str(Path.home() / "mojolearn-evidence")))
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+((a|b|rc)\d+)?$")
REPO = os.environ.get("MOJOLEARN_REPO", "mojolearn/mojolearn")
GATE_LANE = "release-gate"
# THE ONE VERIFICATION's comparison: lane verify-in-core's tool (WIRING, old-python-release RESULT): it takes the core
# verify reports of the columns and exits 0 when every identical lane has one digest across them
ADMIT_TOOL = ROOT / "tools" / "ops" / "core_verify_admit.py"
sys.path.insert(0, str(ROOT / "tools"))
import release_core_columns as CC  # noqa: E402  (the columns, the ledger over the new records, the box job)
import release_changed as CHANGED  # noqa: E402  (THE ONE DECISION of which verify units changed; the column records)
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_wheel as CW  # noqa: E402  (the shipped library names: a column's front, its units, the shared libraries)
import check_tiers as CT  # noqa: E402  (the adapters)
import check_versions as CV  # noqa: E402  (the version in Cargo's form: the crates step)
import native_archive as NA  # noqa: E402  (the release manifest's name and its lines: the record step, the R channel)
import r_package as RP  # noqa: E402  (has r/mojolearn changed since the last R publication: the readiness gate's row)
import release_channels  # noqa: E402  (GitHub's free macOS runner labels: CPU_COLUMN_RUNNERS)
import security_inbox  # noqa: E402
import release_sbom  # noqa: E402
import verdict_table as VT  # noqa: E402  (THE RELEASE GATE: the evidence table of exactly the commit; docs/tests/latest/)
from . import fast_rows as FR  # noqa: E402  (lane w506: a gate's fast rows kept per check)
from . import status as STATUS  # noqa: E402  (lane w506: --status, the cost lines of --plan, the kinds; it only reads)
COLUMN_JOB = "tools/release_core_columns.py"
#: (lane w501) the gate job alone: submitted when every column of the vendor is carried and some other part runs
GATE_JOB = "tools/ops/capi_gpu_gate_job.sh"
# ONE VERIFICATION PER VENDOR, HOWEVER MANY DEVICES IT SUPPORTS (AGENTS.md, Andrew 2026-12-20: "WE ONLY VERIFY NVIDIA
# ONCE NO MATTER HOW MANY DEVICES WE SUPPORT and same for AMD"). The columns and the gates' libraries are read from THE
# ONE LIST (tools/ops/release_targets.py, lane w521): `cpu` and one column per vendor, each running the ONE library
# VERIFY names for it. A target added to that list adds no column, no gate library and no box. (Until this change
# NVIDIA had two columns, `cuda` on sm_89 and `ptx` on sm_80; its one column, `cuda`, now runs the PTX library, the one
# most NVIDIA cards run.)
# the columns of the release's verification: column word -> (where its report comes from, its core library)
# TWO CPU ARCHITECTURES (lane w525; AGENTS.md "Two CPU architectures at the release"): the CPU columns of THE ONE LIST
# (release_targets.CPU_COLUMNS): `cpu`, run on the CPU box by build-linux, and every column run on a free GitHub runner
# (cpu-arm64-macos), all of which the step cpu-runners runs (tools/release_tool/cpu_runners.py)
COLUMN_STEP = dict({w: ("build-linux" if row["runs"] == "box" else "cpu-runners")
                    for w, row in CW.RT.CPU_COLUMNS.items()}, metal="smoke-macos", cuda="gate-nvidia", hip="gate-amd")
COLUMNS = {word: (COLUMN_STEP[word], library) for word, (_target, library) in CW.RT.release_columns().items()}
# the libraries a vendor's gate machine loads (release_targets.gate_libraries): FIRST the `identical` library of its own
# GPU (the one the installed package must choose there with no MOJOLEARN_LIB_NAME: the L40S is sm_89), then the vendor's
# verified library when it is another, and LAST the vendor's one `fast` library (NVIDIA's is sm_80's, on the L40S too;
# the gate runs the fast checks beside it, tools/ops/capi_gpu_gate_job.sh). Its length does not grow with the targets.
GATE_COLUMNS = {
    "nvidia": CW.RT.gate_libraries("cuda"),
    "amd": CW.RT.gate_libraries("hip"),
}
#: the linked languages' install checks on a GPU gate (tools/ops/capi_gpu_gate_job.sh CAPI_INSTALL_LINKED): the
#: directory of their results under the job's, and the languages whose rows (<language>-<vendor>) the gate step wants
LINKED_DIR = "install-linked"
LINKED_LANGUAGES = VT.LINKED_LANGUAGES
#: a gate's vendor -> the vendor word of its linked rows (tools/ops/verdict_table.py THE LINKED ROWS)
LINKED_WORD = {step[len("gate-"):]: word for word, step in VT.LINKED_VENDORS.items()}
#: the directory of the fast checks' results under a gate job's (tools/ops/capi_gpu_gate_job.sh CAPI_FAST_CHECKS)
#: and of their programs under the release build's (capi_release_build_job.sh CAPI_FAST_CHECKS), with the digests' file
FAST_DIR = "fast-checks"
FAST_SUMS = "FAST-SHA256SUMS"
#: (lane w507) the directory of THE DEVICE COLUMN'S CHECKS under a gate job's (tools/ops/capi_gpu_gate_job.sh
#: CAPI_DEVICE_CHECKS) and under smoke-macos's (the Metal column, on this Mac)
DEVICE_DIR = "device-checks"
#: the job directories under a gate's results that hold a SUMMARY.md of their own (never the gate's)
PART_DIRS = (LINKED_DIR, FAST_DIR, DEVICE_DIR)
#: (lane w501) the gates come right after stage-linux, before the Mac steps: one run submits both box jobs and goes on to
#: the Mac work while the boxes run (they need only the Linux packages); the candidate still seals every wheel, the
#: formula and the MATLAB input before admit and publish.
#: (lane w505) fast-pass (optional, --fast-pass) comes before freeze-commit: the fast checks run on the GPUs at the
#: commit about to be frozen, so a fast failure stops the freeze, not a gate. build-macos starts the Apple build in the
#: background (tools/ops/apple_release_build.sh) right after the CPU box's job is submitted and is read on a rerun: it
#: needs only the frozen commit, and the AMD gate's submit holds its run to the job's end, so the Apple build starts
#: before it (it then overlaps build-linux and both gates). candidate needs only the audit, so it comes before
#: smoke-macos, and toolbox (the MATLAB workflow on the candidate's tag, on GitHub's runners) is dispatched before this
#: Mac's Apple column runs: the two overlap
#: (lane w525; audit w525a) cpu-runners comes RIGHT AFTER candidate, the first step after the sealed macOS package
#: exists (the Arm CPU column runs the sealed file, so it cannot start before candidate seals it, and so it cannot
#: overlap the x86 column, which build-linux runs before the seal). It only dispatches the run on GitHub's free runner
#: (one gh call) and is owed; the run then overlaps everything after it: the GPU gates still running on their boxes,
#: toolbox, this Mac's Apple column (smoke-macos). Nothing waits on it but admit (which admits every column together)
#: and so publish; a rerun reads it
STEPS = ("freeze-version", "freeze-changelog", "fast-pass", "freeze-commit", "build-linux", "build-macos", "stage-linux",
         "gate-nvidia", "gate-amd", "audit", "candidate", "cpu-runners", "toolbox", "smoke-macos", "admit", "publish",
         "published", "crates", "record")
#: the steps that run before a commit is frozen (no frozen tree; a failure stops the run)
PRE_FREEZE = ("freeze-version", "freeze-changelog", "fast-pass", "freeze-commit")
#: the state of ONE freeze (with "commit" and "steps"): set aside by a --refreeze (refreeze), never carried as such
#: ("carried": the parts this freeze took from THE CARRY, with where they came from: admit re-hashes them, record
#: writes them into the evidence set's manifest; "fast_tables": the sha256 of each fast table this freeze's gate wrote
#: or carried, the only tables the gate counts: lane w505)
PER_FREEZE = ("commit", "gate_assets", "linux_assets", "linux_sums_sha256", "manifest_sha256", "keys_bundle_sha256",
              "native_sha256", "macos_libs", "tree_commit", "carried", "fast_tables", "fast_programs",
              # (lane w506) the checks commit a --retool moved to, the freeze as bytes (the manifest), the uploads'
              # progress, each device table this freeze's gates wrote or carried
              "checks_commit", "retools", "freeze_manifest", "upload", "uploads", "device_tables")
#: (lane w506) WHAT A --retool MAY CHANGE: the paths no shipped file is built from (check programs, the release tool,
#: the gate and box job scripts, the evidence table's tool, the workflows, the documents). A commit that changes any
#: other path is a new source: --refreeze (its unchanged libraries are copied from the store and what ran over them is
#: carried by key). Default deny: a path not named here is taken as a shipped file's input. No file of
#: capi_split.KEY_BUILD (a build key's own inputs) is ever allowed, whatever this list says (retool_refusals).
RETOOL_MAY_CHANGE = (
    "tests/", "docs/", ".github/", "tools/tests/", "tools/test_", "tools/conftest.py", "tools/release_tool/",
    "tools/release_capi.py", "tools/release_rehearsal.py",
    "tools/release_core_columns.py", "tools/release_changed.py", "tools/column_records.py", "tools/box_persist.py",
    "tools/cpu_central.sh", "tools/nvidia_central.sh", "tools/do_amd_steward.sh", "tools/dataset_store.sh",
    "tools/mac_slot.py", "tools/ops/verdict_table.py", "tools/ops/verify_times.py", "tools/ops/merge_checks.sh",
    "tools/ops/capi_gpu_gate_job.sh", "tools/ops/native_checks_gpu_job.sh", "tools/ops/native_checks_report.py",
    "tools/ops/native_testsuite.sh", "tools/ops/cpu_box_checks_job.sh", "tools/ops/core_verify_column.sh",
    "tools/ops/patched_tree.sh",
    "tools/ops/core_verify_merge.py", "tools/ops/core_verify_admit.py", "tools/ops/install_checks.sh",
    "tools/ops/release_assets_upload.sh", "tools/ops/verify_smoke_dispatch.py", "tools/ops/fast_pass.sh",
    "tools/ops/check_python_only_in_adapter.py", "AGENTS.md", "CLAUDE.md")
#: (audit w501a) THE GPU MODEL a gate part is carried for: a part that ran on another model is never carried (the
#: held NVIDIA pod is an L40S, the AMD droplet an MI300X: AGENTS.md "Boxes"). The model and the driver a carried part
#: ran on (the gate job's box.txt) are kept with it; a job of a later freeze on another model or driver refuses it
GATE_GPU = {"nvidia": "L40S", "amd": "MI300X"}
#: (audit w501a) WHAT A COLUMN'S RUN READS beside its libraries, hashed whole (every file, not only .py) into its key:
#: the box's column job and the unpack (release_core_columns.py), the column script, the merge, the catalog model and
#: its file, the probe, the slow-lane report, the cores helper, the changed-only decision, the Metal lock, the verify
#: index and references the units are listed and compared from, and the adapter the runner is (python_capi, its model
#: files included: release_changed.harness_digest hashes its .py files only)
COLUMN_RUNNER = ("tools/release_core_columns.py", "tools/release_changed.py", "tools/ops/core_verify_column.sh",
                 "tools/ops/patched_tree.sh",
                 "tools/ops/core_verify_merge.py", "tools/ops/core_verify_catalog.py", "tools/ops/core_verify_probe.py",
                 "tools/ops/verify_fixture_cost.py", "tools/ops/box_cores_lib.sh", "tools/mac_slot.py",
                 "tools/ops/verify_data.py", "tools/ops/verify_parts.py", "tools/ops/verify_inherited.py", "src/core/verify_references.json", "src/core/verify_references/",
                 "src/transformer/model_catalog.json", "python_capi/mojolearn_capi/")
#: what a GPU gate's installed smoke runs beside the wheels (the gate job, the smoke itself, the unpack)
SMOKE_RUNNER = ("tools/ops/capi_gpu_gate_job.sh", "tools/ops/capi_wheel.py", "tools/release_core_columns.py")
#: what the macOS wheel's smoke runs beside the wheel
MAC_SMOKE_RUNNER = ("tools/ops/capi_wheel.py",)
#: what the fast checks' run on a gate reads beside the fast library and the programs (the programs are rebuilt at every
#: commit, so a carried fast table also needs every source a fast check program reads unchanged since it ran:
#: verdict_table.carry_fast_table decides that from git)
FAST_RUNNER = ("tools/ops/capi_gpu_gate_job.sh", "tools/ops/native_checks_gpu_job.sh", "tools/ops/check_tiers.py",
               "tools/ops/verdict_table.py", "tools/ops/native_checks_report.py", "tools/release_core_columns.py")
#: (lane w505) THE FAST PASS's tool (tools/ops/fast_pass.sh, lane w503) and the release build's record of each fast
#: target's program keys (tools/ops/capi_release_build_job.sh: fast-checks/<target>/logs/set-key.json)
FAST_PASS_TOOL = "tools/ops/fast_pass.sh"
#: (lane w505) THE MATLAB TOOLBOX (.github/workflows/matlab-toolbox.yml; docs/release/MATLAB.md): dispatched by the
#: toolbox step on the candidate's gate-inputs tag with a run-name token, its result artifact written as the mltbx row
TOOLBOX_WORKFLOW = "matlab-toolbox.yml"
#: (audit w505a) how many times the toolbox step reruns a macOS job no hosted runner took before it FAILS (a Linux-only
#: toolbox is then the orchestrator's word: --toolbox-linux-only)
TOOLBOX_RERUNS = 3
#: (lane w525) THE CPU COLUMNS ON GITHUB'S FREE RUNNERS (.github/workflows/cpu-column.yml; tools/release_tool/
#: cpu_runners.py): dispatched by the step cpu-runners per column with these inputs (tools/release_rehearsal.py
#: workflow_inputs reads them), its artifact named cpu-column-<column>-<token>
CPU_COLUMN_WORKFLOW = "cpu-column.yml"
CPU_COLUMN_INPUTS = ("column", "runner", "ref", "release", "tag", "wheel_name", "wheel_sha256", "token")
#: (audit w525a) the runner labels the CPU columns may run on: GitHub's free STANDARD macOS labels only (Andrew,
#: 2026-11-27: never a larger label, a self-hosted runner or a rented Mac), which are THE ONE LIST of
#: tools/ops/release_channels.py MACOS_RUNNERS; cpu-column.yml's guard job refuses any other
CPU_COLUMN_RUNNERS = tuple(release_channels.MACOS_RUNNERS.values())
#: (lane w505) THE APPLE BUILD (tools/ops/apple_release_build.sh <commit> <out>, lane w504): started by build-macos in the
#: background; its out directory holds status, builds.txt and macos-libs.txt
APPLE_BUILD = "tools/ops/apple_release_build.sh"


def files_map(root, paths):
    """{path: sha256} of the files files_digest hashes ("-" for a missing one): what a carried part keeps of its runner,
    so a later freeze can name the file that moved (inputs_changed; lane w506)."""
    root = Path(root)
    files = set()
    for p in paths:
        if p.endswith("/"):
            files.update(f for f in (root / p).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                         and f.suffix != ".pyc")
        else:
            files.add(root / p)
    return {f.relative_to(root).as_posix(): (sha256(f) if f.is_file() else "-") for f in sorted(files)}


def inputs_changed(then, now_inputs):
    """": <what moved>" between the inputs a carried part ran over (THEN) and this freeze's (NOW_INPUTS), "" when either
    is not known: the library files whose bytes differ (shipped bytes, by file), the runner files, the verify harness,
    the wheels' manifests, the version. The exact reason a result is not reused (lane w506)."""
    if not isinstance(then, dict) or not isinstance(now_inputs, dict):
        return ""
    said = []
    # ("library content changed": a front or a unit by its content identity, tools/ops/content_identity.py; a helper
    # library by its file)
    for field, word in (("libraries", "libraries whose content changed"), ("runner_files", "runner files")):
        a, b = then.get(field) or {}, now_inputs.get(field) or {}
        moved = sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))
        if moved:
            said.append("%d %s (%s%s)" % (len(moved), word, ", ".join(moved[:4]), ", ..." if len(moved) > 4 else ""))
    for field, word in (("harness", "the verify harness"), ("manifests", "the wheels' columns.json or units.json rows"),
                        ("version", "the version")):
        if then.get(field) != now_inputs.get(field):
            said.append(word)
    return ": " + "; ".join(said) if said else ""


def files_digest(root, paths):
    """sha256 over PATHS of the tree ROOT (a path ending in / is every file under it, __pycache__ and .pyc aside): each
    file's path and sha256 in path order, a missing one as "-". What a carry key holds of the scripts and data a part
    runs with (audit w501a)."""
    root = Path(root)
    files = set()
    for p in paths:
        if p.endswith("/"):
            files.update(f for f in (root / p).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                         and f.suffix != ".pyc")
        else:
            files.add(root / p)
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + (sha256(f).encode() if f.is_file() else b"-")
                 + b"\n")
    return h.hexdigest()


#: the parts of a GPU gate whose verdict lines (`verdict <part>: ...`) tools/ops/capi_gpu_gate_job.sh writes
GATE_PARTS = ("downloads", "smoke", "linked", "fast", "devices")
VERDICT_RE = re.compile(r"^verdict (%s): (.*)$" % "|".join(GATE_PARTS), re.M)
#: the Rust crates (rust/), in publication order: mojolearn requires exactly its release's mojolearn-sys
CRATES = ("mojolearn-sys", "mojolearn")
#: crates.io's sparse index (https://doc.rust-lang.org/cargo/reference/registry-index.html): one file per crate, one JSON
#: line per version; read after mojolearn-sys is published until its version is there
CRATES_INDEX = "https://index.crates.io"
#: what a step's record keeps across reruns (go: the box job, its R2 tag, and build-linux's verify-smoke run-name token,
#: which the audit step's gate reads: lane w483, it was dropped when build-linux was marked done). The release run's job
#: lives in state["release_tier"] (its commit, job, tag, fetched run), outside every step's record
KEPT = ("job", "tag", "verify_smoke",
        # (lane w501) a gate's submitted record: the staged Linux inputs it ran (admit compares them with the
        # candidate's), the carry keys of the parts it was asked to run, and which parts those are
        "inputs", "keys", "parts",
        # (lane w505) the toolbox step's run-name token (matlab-toolbox.yml `token`: its dispatch finds its own run),
        # the Apple build's commit (build-macos started tools/ops/apple_release_build.sh for it), the fast pass's jobs
        "token", "apple_commit", "jobs",
        # (audit w505a) how many times the toolbox step reran a macOS job no hosted runner took
        "reruns",
        # (lane w525) the cpu-runners step's run-name token of each CPU column it dispatched (cpu-column.yml)
        "tokens")
#: the evidence table's repository copy (tools/ops/verdict_table.py LATEST): written after the freeze, committed by record
LATEST_DIR = str(VT.LATEST)


class Owed(Exception):
    """The step cannot finish yet for a stated reason (a job running, a box or an input missing): not a failure."""


class Failed(Exception):
    """The step failed. KIND (lane w506; tools/release_tool/status.py KINDS): what failed, so the next action is clear:
    `product` (what ships misbehaves: a verify column, an installed smoke, an install row), `test` (a check is red:
    read its first line to see whether the check or the code is wrong), `compilation`, `infrastructure` (a machine, a
    network or GitHub did not do its part: the inputs are unchanged, so `--retry <step>` runs it again and nothing is
    re-frozen), `dependency` (a tool this machine lacks). Left empty, the status reads it from the words."""

    def __init__(self, message, kind=""):
        super().__init__(message)
        self.kind = kind


def kind_of_gate(words):
    """The KIND of a red GPU gate job from its result line (tools/ops/capi_gpu_gate_job.sh names the red part first)."""
    words = words or ""
    if "the downloads" in words or not words:
        return "infrastructure"
    if "has no venv module" in words:
        return "dependency"
    if "the fast checks" in words:
        return "test"
    return "product"


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def asset_hashes(paths):
    # sha256 reads at most 1 MiB per worker, regardless of archive size.
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(paths), os.cpu_count() or 1)) as pool:
        return dict(zip(paths, pool.map(sha256, paths)))


#: the Go module (go/mojolearn/go.mod: module github.com/mojolearn/mojolearn/go/mojolearn) is the repository's
#: subdirectory go/mojolearn
GO_MODULE_DIR = "go/mojolearn"


def go_module_tag(version):
    """THE GO MODULE's tag of a release version (docs/release/GO.md): GO_MODULE_DIR/v<semver>, the form the go command
    reads for a module in a subdirectory. 0.9.1 -> go/mojolearn/v0.9.1; a candidate 0.9.2rc1 -> go/mojolearn/v0.9.2-rc.1
    (dotted, so rc.10 sorts after rc.2; `go get` takes it only when it is named). No alpha or beta form: no version names
    a maturity stage (AGENTS.md part 7; tools/ops/check_versions.py cargo_version refuses them the same way).
    Below v2 the module path needs no /vN suffix; a v2 release would need module
    github.com/mojolearn/mojolearn/go/mojolearn/v2."""
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:(rc)(\d+))?$", version)
    if not m:
        raise Failed("%s is not a release version the Go module can carry (X.Y.Z or X.Y.ZrcN)" % version)
    major = int(m.group(1))
    if major >= 2:
        raise Failed("version %s needs the Go module path github.com/mojolearn/mojolearn/go/mojolearn/v%d (go.mod), "
                     "which is not set" % (version, major))
    pre = "-%s.%s" % (m.group(4), int(m.group(5))) if m.group(4) else ""
    return "%s/v%d.%d.%d%s" % (GO_MODULE_DIR, major, int(m.group(2)), int(m.group(3)), pre)


def git(*args, check=True):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=check).stdout.strip()


def run(cmd, log, env=None, check=True, cwd=None):
    """Run `cmd` with its whole output in `log`; raise Failed naming the log's last lines when it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        p = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=env,
                           cwd=str(cwd or ROOT))
    if check and p.returncode != 0:
        tail = log.read_text(errors="replace").splitlines()[-5:]
        raise Failed("%s failed (rc %d, %s): %s" % (Path(str(cmd[1] if cmd[0] in ("bash", PY) else cmd[0])).name,
                                                   p.returncode, log, " | ".join(tail)))
    return p.returncode


PERSIST_HOME = Path(os.environ.get("MOJOLEARN_PERSIST_HOME", str(EVIDENCE / "box-persist")))


def tag_of_job(job_id, lane):
    """The R2 tag of a persisted box job: the newest persist directory whose job.txt names `<id>\\t<lane>\\t`
    (tools/box_persist_lib.sh bp_note_job), as tools/cpu_central.sh check finds it."""
    hits = [p for p in PERSIST_HOME.glob("*/job.txt")
            if ("%s\t%s\t" % (job_id, lane)) in p.read_text(errors="replace")]
    return max(hits, key=lambda p: p.stat().st_mtime).parent.name if hits else None


def newest_tag(prefix):
    """The newest persist tag minted with `prefix` (tools/box_persist.py new-tag <prefix>)."""
    hits = [p for p in PERSIST_HOME.glob(prefix + "*") if p.is_dir()]
    return max(hits, key=lambda p: p.stat().st_mtime).name if hits else None


def version_file():
    """The file the version is written in: capi/VERSION.txt, one line, the one tools/ops/gen_member_schema.py reads. (The
    fallback to the old package's bindings/mojolearn/_version.py went with bindings/: lane leftovers-tools,
    2026-12-09.)"""
    return ROOT / "src" / "capi" / "VERSION.txt"


def read_versions():
    src = version_file().read_text().strip()
    manifest = json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text()).get("package_version")
    consts = (ROOT / "python_capi" / "mojolearn_capi" / "_generated_constants.py").read_text()
    found = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", consts, re.M)
    return {"source": src, "manifest": manifest, "adapter": found.group(1) if found else None}


def cargo_credential_source():
    """Where `cargo publish` will find the crates.io credential, as words for a message, or None when cargo has no
    place to look. Cargo's own order: CARGO_REGISTRY_TOKEN in the environment; a credential provider named in cargo's
    configuration (`[registry] global-credential-providers`, for example cargo:macos-keychain, or
    CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS); credentials.toml in cargo's home (what `cargo login` writes under
    cargo:token). The token itself is never read here: a provider that holds none, or an expired token, is cargo's
    own refusal at the publish, which the step reports."""
    if os.environ.get("CARGO_REGISTRY_TOKEN"):
        return "CARGO_REGISTRY_TOKEN in the environment"
    home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    providers = os.environ.get("CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS", "").split()
    where = "CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS"
    if not providers:
        for name in ("config.toml", "config"):
            f = home / name
            if not f.is_file():
                continue
            try:
                import tomllib
                listed = tomllib.loads(f.read_text()).get("registry", {}).get("global-credential-providers", [])
            except (ValueError, OSError, ImportError):
                listed = []
            if isinstance(listed, list) and listed:
                providers, where = [str(x) for x in listed], str(f)
                break
    other = [x for x in providers if x != "cargo:token"]
    if other:
        return "cargo's credential provider %s (%s)" % (", ".join(other), where)
    for name in ("credentials.toml", "credentials"):
        if (home / name).is_file():
            return "cargo's %s" % (home / name)
    return None
